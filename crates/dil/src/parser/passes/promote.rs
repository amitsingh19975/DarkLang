//! `promote-allocs`: a buffer that never leaves its function lives on the stack.
//!
//! ```text
//! %b = memref.alloc() : memref<16xi32>         %b = memref.alloca() : memref<16xi32>
//! … loads, stores, calls that borrow it …  =>  …
//! memref.dealloc %b                            (gone: the frame frees it)
//! ```
//!
//! A `memref.alloc` is promoted when
//! - its shape is known, it has the identity layout, and it is at most `max_bytes` (the stack is
//!   small; a function's promoted buffers together are at most `max_total`);
//! - nothing lets it escape. It may be loaded from, stored into, measured (`dim`), copied to or
//!   from, viewed (`cast`, `subview`: the view is held to the same rule), freed, and passed to a call
//!   whose parameter is `{borrow}`, `{mut}` or `{out}`: those cannot keep it, free it or return it.
//!   Returning it, storing it into memory, passing it on a branch or to an `{own}` parameter (or a
//!   parameter with no mode, or one of a function not declared here) is an escape. A declaration's
//!   modes are its contract and are trusted.
//!
//! The `alloca` is moved to the start of the function so that one in a loop does not grow the frame
//! with each turn, and every `memref.dealloc` of the buffer is erased. A buffer never freed is
//! promoted too: the frame frees it.

use ahash::{AHashMap, AHashSet};
use dark_lang_common::{index::Index, value_store::IdentifierId};

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{BlockId, OpId, ValueId},
        module::Module,
        types::{Dim, FloatKind, Type},
        walk::ops_under,
    },
    pass::{Editor, Effect, Pass, PassCx, PassResult, UseSlot},
    passes::ownership::parameter_modes,
    rewrite::Matchers,
};

#[derive(Clone, Copy)]
pub struct PromoteAllocsPass {
    /// The most bytes one promoted buffer may have.
    pub max_bytes: u64,
    /// The most bytes of promoted buffers in one function.
    pub max_total: u64,
}

impl Default for PromoteAllocsPass {
    fn default() -> Self {
        PromoteAllocsPass {
            max_bytes: 1024,
            max_total: 8192,
        }
    }
}

impl Pass for PromoteAllocsPass {
    fn name(&self) -> &'static str {
        "promote-allocs"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let alloc = cx.module().intern_string("memref.alloc");
        // most programs allocate nothing: one look at the arena
        if !cx.module().ops.iter().any(|(_, op)| op.name == alloc) {
            return Ok(());
        }
        let ctx = cx.ctx_shared();
        let root = cx.module().root;
        let (candidates, modes) = {
            let module = cx.module();
            let candidates: Vec<OpId> = ops_under(module, target)
                .into_iter()
                .filter(|&o| module.op(o).name == alloc)
                .collect();
            let func = module.intern_string("func.func");
            let modes: AHashMap<IdentifierId, Vec<Option<&'static str>>> = ops_under(module, root)
                .into_iter()
                .filter(|&o| module.op(o).name == func && module.op(o).sym_name.is_valid())
                .filter_map(|o| Some((module.op(o).sym_name, parameter_modes(module, ctx, o)?)))
                .collect();
            (candidates, modes)
        };
        let mut ed = cx.edit()?;
        let mut promoted = 0u64;
        let mut used: AHashMap<OpId, u64> = AHashMap::new();
        for op in candidates {
            if !ed.module().ops.contains(op) {
                continue;
            }
            let Some(plan) = plan(&ed, ctx, op, &modes, self.max_bytes) else {
                continue;
            };
            let func = plan.func;
            let total = used.entry(func).or_default();
            if *total + plan.bytes > self.max_total {
                continue;
            }
            *total += plan.bytes;
            apply(&mut ed, ctx, op, &plan);
            promoted += 1;
        }
        cx.stat("promoted", promoted);
        Ok(())
    }
}

struct Plan {
    /// The function the buffer is in, and the first op of its entry block.
    func: OpId,
    entry: BlockId,
    bytes: u64,
    /// The `memref.dealloc`s of the buffer and of its casts.
    frees: Vec<OpId>,
}

fn bytes_of(module: &Module, ctx: &Context, ty: crate::parser::ir::ids::TypeId) -> Option<u64> {
    let word = u64::from(module.target.pointer_width() / 8);
    match ctx.get_type(ty)?.clone() {
        Type::Mxi8 => Some(1),
        Type::Integer(n) | Type::Signed(n) | Type::Unsigned(n) if (1..=128).contains(&n) => {
            Some(u64::from(n.div_ceil(8).next_power_of_two()))
        }
        Type::Float(FloatKind::F16 | FloatKind::BF16) => Some(2),
        Type::Float(FloatKind::F32) => Some(4),
        Type::Float(k) if k.format().is_some() => Some(u64::from(k.storage_bytes())),
        Type::Float(FloatKind::F64) => Some(8),
        Type::Index | Type::Ptr => Some(word),
        _ => None,
    }
}

/// The function an op is in, and whether it is one.
fn function_of(module: &Module, mut op: OpId) -> Option<OpId> {
    let func = module.intern_string("func.func");
    loop {
        if module.op(op).name == func {
            return Some(op);
        }
        let block = module.op(op).parent;
        if !block.is_valid() {
            return None;
        }
        op = module.region(module.block(block).parent).parent;
    }
}

/// Whether `alloc` may be promoted, and what that takes.
fn plan(
    ed: &Editor<'_>,
    ctx: &Context,
    alloc: OpId,
    modes: &AHashMap<IdentifierId, Vec<Option<&'static str>>>,
    max_bytes: u64,
) -> Option<Plan> {
    let module = ed.module();
    let data = module.op(alloc);
    let [(result, _)] = data.results.as_slice() else {
        return None;
    };
    if !data.operands.is_empty() {
        return None;
    }
    let Some(Type::Memref { elem, dims, attrs }) = ctx.get_type(module.value(*result).ty) else {
        return None;
    };
    if Index::is_valid(attrs) {
        return None;
    }
    let mut bytes = bytes_of(module, ctx, *elem)?;
    for d in dims {
        let Dim::Fixed(n) = d else { return None };
        bytes = bytes.checked_mul(*n)?;
    }
    if bytes > max_bytes {
        return None;
    }
    let func = function_of(module, alloc)?;
    let entry = *module
        .region(*module.op(func).regions.first()?)
        .blocks
        .first()?;
    let m = Matchers::new(module, ctx);

    // the buffer and the views of it, each held to the same rule
    let mut tracked: AHashSet<ValueId> = AHashSet::new();
    let mut views: AHashSet<ValueId> = AHashSet::new();
    let mut frees: Vec<OpId> = Vec::new();
    let mut work = vec![*result];
    while let Some(v) = work.pop() {
        if !tracked.insert(v) {
            continue;
        }
        for site in ed.uses().uses_of(v) {
            let UseSlot::Operand(i) = site.slot else {
                return None;
            };
            let user = site.op;
            match (module.get_string(module.op(user).name), i) {
                ("memref.load" | "affine.load" | "vector.load", 0) | ("memref.dim", 0) | ("memref.copy", _) => {}
                ("memref.store" | "affine.store" | "vector.store", 1) => {}
                ("memref.dealloc", 0) => {
                    // a view is not freed
                    if views.contains(&v) {
                        return None;
                    }
                    frees.push(user);
                }
                ("memref.cast" | "memref.subview" | "memref.view" | "memref.leak", 0) => {
                    let view = module.op(user).results.first()?.0;
                    if matches!(module.get_string(module.op(user).name), "memref.subview" | "memref.view")
                        || views.contains(&v)
                    {
                        views.insert(view);
                    }
                    work.push(view);
                }
                ("func.call", i) => {
                    let callee = match m.attr(user, "callee")? {
                        AttrValue::SymbolRef(path, _) => path.last().copied()?,
                        _ => return None,
                    };
                    // the callee must be defined here and say it cannot keep what it borrows
                    let mode = modes.get(&callee)?.get(i as usize).copied().flatten()?;
                    if mode == "own" {
                        return None;
                    }
                }
                _ => return None,
            }
        }
    }
    Some(Plan {
        func,
        entry,
        bytes,
        frees,
    })
}

fn apply(ed: &mut Editor<'_>, ctx: &Context, alloc: OpId, plan: &Plan) {
    ed.rename_op(ctx, alloc, "memref.alloca");
    // the start of the function: an alloca in a loop would grow the frame each time round
    let head = ed.module().block(plan.entry).head;
    if head.is_valid() && head != alloc {
        ed.move_before(alloc, head);
    }
    for &free in &plan.frees {
        ed.erase_op(free);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    use crate::{
        parser::{
            pass::{PassManager, PassRegistry, Pipeline},
            passes::register_standard,
        },
        testing::convert::run,
    };

    fn after(src: &str, passes: &str) -> String {
        let mut c = run(src);
        assert!(
            !c.has_error,
            "the source itself converts: {}",
            c.diagnostics
        );
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let pipeline = Pipeline::parse(passes, &registry).expect("a known pipeline");
        let mut manager = PassManager::new();
        manager.set_pipeline(pipeline).keep_going(true);
        let ok = manager
            .run(&c.ctx, &mut c.module, &consumer, &codes)
            .is_ok();
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text)
            .write_module(&c.ctx, &c.module)
            .expect("prints");
        assert!(ok, "{}\n{text}", capture.take());
        text
    }

    const CHECKED: &str = "promote-allocs, verify-structure, verify-types";
    const DECLS: &str = "func.func private @peek(memref<8xi32> {borrow}, index) -> i32\nfunc.func private @take(memref<8xi32> {own})\nfunc.func private @unknown(memref<8xi32>)\n";

    #[test]
    fn a_local_buffer_goes_on_the_stack_and_its_free_goes() {
        let src = format!(
            "{DECLS}func.func @f(%x: i32, %i: index) -> i32 {{\n %m = memref.alloc() : memref<8xi32>\n memref.store %x, %m[%i] : memref<8xi32>\n \
            %v = func.call @peek(%m, %i) : (memref<8xi32>, index) -> i32\n memref.dealloc %m : memref<8xi32>\n func.return %v : i32\n}}"
        );
        let text = after(&src, CHECKED);
        assert!(
            text.contains("memref.alloca")
                && !text.contains("memref.alloc()")
                && !text.contains("memref.dealloc"),
            "{text}"
        );
    }

    #[test]
    fn a_buffer_that_escapes_stays_on_the_heap() {
        for body in [
            // returned
            "func.func @f() -> memref<8xi32> {\n %m = memref.alloc() : memref<8xi32>\n func.return %m : memref<8xi32>\n}",
            // given away
            "func.func @f() {\n %m = memref.alloc() : memref<8xi32>\n func.call @take(%m) : (memref<8xi32>) -> ()\n func.return\n}",
            // to a function that says nothing about it
            "func.func @f() {\n %m = memref.alloc() : memref<8xi32>\n func.call @unknown(%m) : (memref<8xi32>) -> ()\n memref.dealloc %m : memref<8xi32>\n func.return\n}",
            // stored away
            "func.func @f(%s: memref<memref<8xi32>>) {\n %m = memref.alloc() : memref<8xi32>\n memref.store %m, %s[] : memref<memref<8xi32>>\n func.return\n}",
        ] {
            let text = after(&format!("{DECLS}{body}"), CHECKED);
            assert!(
                text.contains("memref.alloc()") && !text.contains("memref.alloca"),
                "{text}"
            );
        }
    }

    #[test]
    fn a_size_that_is_not_known_or_is_too_big_stays() {
        let text = after(
            "func.func @f(%n: index) {\n %m = memref.alloc(%n) : memref<?xi32>\n memref.dealloc %m : memref<?xi32>\n func.return\n}",
            CHECKED,
        );
        assert!(text.contains("memref.alloc(%n)"), "{text}");
        let text = after(
            "func.func @f() {\n %m = memref.alloc() : memref<100000xi32>\n memref.dealloc %m : memref<100000xi32>\n func.return\n}",
            CHECKED,
        );
        assert!(
            text.contains("memref.alloc()") && !text.contains("memref.alloca"),
            "{text}"
        );
    }

    #[test]
    fn a_buffer_made_in_a_loop_is_made_once_at_the_start() {
        let src = "func.func @f(%n: index) {\n %z = arith.constant 0 : index\n cf.br ^head(%z : index)\n^head(%i: index):\n %go = arith.cmpi slt, %i, %n : index\n cf.cond_br %go, ^body, ^done\n^body:\n \
            %m = memref.alloc() : memref<4xi32>\n %c = arith.constant 0 : i32\n memref.store %c, %m[%z] : memref<4xi32>\n memref.dealloc %m : memref<4xi32>\n %one = arith.constant 1 : index\n %next = arith.addi %i, %one : index\n cf.br ^head(%next : index)\n^done:\n func.return\n}";
        let text = after(src, CHECKED);
        let alloca = text.find("memref.alloca").expect("promoted");
        assert!(
            alloca < text.find("^head").expect("a loop"),
            "the alloca is before the loop: {text}"
        );
        assert!(!text.contains("memref.dealloc"), "{text}");
    }

    #[test]
    fn a_view_of_the_buffer_is_held_to_the_same_rule() {
        let src = format!(
            "{DECLS}func.func @f(%i: index) -> i32 {{\n %m = memref.alloc() : memref<8xi32>\n %w = memref.cast %m : memref<8xi32> to memref<?xi32>\n %v = memref.load %w[%i] : memref<?xi32>\n \
            memref.dealloc %m : memref<8xi32>\n func.return %v : i32\n}}"
        );
        let text = after(&src, CHECKED);
        assert!(
            text.contains("memref.alloca") && !text.contains("memref.dealloc"),
            "{text}"
        );
    }
}
