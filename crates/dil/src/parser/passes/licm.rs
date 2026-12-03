//! `licm`: what a loop does again and again without it changing is done once, before the loop.
//!
//! Over `scf.for` and `affine.for` (before they are lowered to blocks), innermost first:
//!
//! - **ops**: a pure op whose operands are all defined outside the loop is moved before it. An op
//!   that may trap (a division) moves only if the loop certainly runs, which is known when its
//!   bounds are constants with the lower below the upper;
//! - **loads**: a `memref.load` whose buffer and indices are defined outside the loop, when nothing
//!   in the loop may write the place (a store that may alias, a copy, a free, a call that may reach
//!   the buffer, any other op with effects: see [`mem_opt`](super::mem_opt) for what may alias),
//!   moves before it under the same rule for trapping;
//! - **buffers**: a `memref.alloc` in the body, with sizes defined outside, that never leaves its
//!   turn of the loop (it is not yielded, stored out or given to an `{own}` parameter) and is freed
//!   in the body, is made once before the loop and freed once after it. The same buffer is then
//!   used each turn; its contents are not defined at the start of a turn either way.

use ahash::AHashMap;
use dark_lang_common::{index::Index, value_store::IdentifierId};

use crate::parser::{
    ir::{
        context::Context,
        flags::OpFlags,
        ids::{OpId, ValueId},
        module::Module,
        value::ValueDef,
        walk::ops_under,
    },
    pass::{Editor, Effect, Pass, PassCx, PassResult, Place},
    passes::{
        mem_opt::{Alias, Key, escapes, key_of, roots_of},
        ownership::parameter_modes,
        purity::{callee_name, points_at_memory, pure_functions},
    },
    rewrite::Matchers,
};

#[derive(Clone, Copy, Default)]
pub struct LicmPass;

impl Pass for LicmPass {
    fn name(&self) -> &'static str {
        "licm"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx_shared();
        let (for_, affine) = (
            cx.module().intern_string("scf.for"),
            cx.module().intern_string("affine.for"),
        );
        // most programs have no loop: one look at the arena
        if !cx
            .module()
            .ops
            .iter()
            .any(|(_, op)| op.name == for_ || op.name == affine)
        {
            return Ok(());
        }
        let root = cx.module().root;
        let (loops, modes, pure) = {
            let module = cx.module();
            let pure = pure_functions(module, ctx, root);
            // innermost first: what an inner loop gives up may be moved again by the one around it
            let mut loops: Vec<OpId> = ops_under(module, target)
                .into_iter()
                .filter(|&o| module.op(o).name == for_ || module.op(o).name == affine)
                .collect();
            loops.reverse();
            let func = module.intern_string("func.func");
            let modes: AHashMap<IdentifierId, Vec<Option<&'static str>>> = ops_under(module, root)
                .into_iter()
                .filter(|&o| module.op(o).name == func && module.op(o).sym_name.is_valid())
                .filter_map(|o| Some((module.op(o).sym_name, parameter_modes(module, ctx, o)?)))
                .collect();
            (loops, modes, pure)
        };
        let mut ed = cx.edit()?;
        let mut moved = 0u64;
        for l in loops {
            if ed.module().ops.contains(l) {
                moved += hoist(&mut ed, ctx, l, &modes, &pure);
            }
        }
        cx.stat("hoisted", moved);
        Ok(())
    }
}

/// Whether `v` is defined inside `loop_op`.
fn inside(module: &Module, v: ValueId, loop_op: OpId) -> bool {
    let mut op = match module.value(v).def {
        ValueDef::OpResult { op } => op,
        ValueDef::BlockArg { block, .. } => {
            let region = module.block(block).parent;
            module.region(region).parent
        }
        _ => return false,
    };
    loop {
        if op == loop_op {
            return true;
        }
        let block = module.op(op).parent;
        if !block.is_valid() {
            return false;
        }
        op = module.region(module.block(block).parent).parent;
    }
}

/// Whether the loop certainly runs: constant bounds, the lower below the upper.
fn runs(module: &Module, ctx: &Context, l: OpId) -> bool {
    let m = Matchers::new(module, ctx);
    let data = module.op(l);
    if module.get_string(data.name) == "scf.for" {
        return match (data.operands.first(), data.operands.get(1)) {
            (Some(lb), Some(ub)) => {
                matches!((m.const_int(lb.value), m.const_int(ub.value)), (Some(a), Some(b)) if a < b)
            }
            _ => false,
        };
    }
    let bound = |key: &str| m.int_attr(l, key).and_then(|i| i.to_i64());
    matches!((bound("lower_bound"), bound("upper_bound")), (Some(a), Some(b)) if a < b)
}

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

fn hoist(
    ed: &mut Editor<'_>,
    ctx: &Context,
    l: OpId,
    modes: &AHashMap<IdentifierId, Vec<Option<&'static str>>>,
    pure: &ahash::AHashSet<IdentifierId>,
) -> u64 {
    let Some(&region) = ed.module().op(l).regions.first() else {
        return 0;
    };
    let Some(&body) = ed.module().region(region).blocks.first() else {
        return 0;
    };
    if ed.module().region(region).blocks.len() != 1 {
        return 0;
    }
    let certain = runs(ed.module(), ctx, l);
    let Some(func) = function_of(ed.module(), l) else {
        return 0;
    };
    let Some(&fregion) = ed.module().op(func).regions.first() else {
        return 0;
    };
    let roots = roots_of(ed, ctx, func, fregion, modes);
    let mut moved = 0u64;
    loop {
        let mut again = false;
        let ops: Vec<OpId> = ed.module().block_ops(body).collect();
        for op in ops {
            if !ed.module().ops.contains(op) || ed.module().op(op).parent != body {
                continue;
            }
            if movable(ed, ctx, l, op, certain, &roots, pure) {
                ed.move_before(op, l);
                moved += 1;
                again = true;
            }
        }
        if !again {
            break;
        }
    }
    moved
        + hoist_buffers(ed, ctx, l, body, &roots, modes)
        + hoist_dyn_lookups(ed, ctx, l, body)
}

/// Hoists loop-invariant vtable function-pointer loads out of `dyn.call` ops inside `body`,
/// leaving a direct register `func.call_indirect` inside the loop and deduplicating repeated
/// `(vt, slot, fn_ty)` loads within the same loop.
fn hoist_dyn_lookups(
    ed: &mut Editor<'_>,
    ctx: &Context,
    l: OpId,
    body: crate::parser::ir::ids::BlockId,
) -> u64 {
    use crate::parser::{
        dialects::dyn_::slot_of,
        ir::{
            attr::AttrValue,
            ids::TypeId,
            loc::TokenSpanIndex,
            types::{Type, TypeSig},
        },
    };
    use smallvec::SmallVec;

    let dyn_call = ed.module().intern_string("dyn.call");
    let ops: Vec<OpId> = ed
        .module()
        .block_ops(body)
        .filter(|&op| ed.module().op(op).name == dyn_call)
        .collect();
    if ops.is_empty() {
        return 0;
    }

    let ptr_ty = ctx.intern_type(Type::Ptr);
    let elem_attr = ctx.intern_attr(AttrValue::Type(ptr_ty, TokenSpanIndex::INVALID));
    let mut hoisted_fns: AHashMap<(ValueId, u32, TypeId), ValueId> = AHashMap::new();
    let mut moved = 0u64;

    for op in ops {
        if !ed.module().ops.contains(op) || ed.module().op(op).parent != body {
            continue;
        }
        let Some(slot) = slot_of(ctx, ed.module(), op) else {
            continue;
        };
        let (data_ptr, vt_ptr, extra_args, old_results, res_tys, loc) = {
            let d = ed.module().op(op);
            if d.operands.len() < 2 {
                continue;
            }
            let vt = d.operands[1].value;
            if inside(ed.module(), vt, l) {
                continue;
            }
            let extra: SmallVec<[ValueId; 8]> = d.operands[2..].iter().map(|u| u.value).collect();
            let old_res: SmallVec<[ValueId; 2]> = d.results.iter().map(|&(v, _)| v).collect();
            let rtys: SmallVec<[TypeId; 2]> = old_res
                .iter()
                .map(|&v| ed.module().value(v).ty)
                .collect();
            (d.operands[0].value, vt, extra, old_res, rtys, d.loc)
        };

        let mut inputs = Vec::with_capacity(1 + extra_args.len());
        inputs.push(ptr_ty);
        for &arg in &extra_args {
            inputs.push(ed.module().value(arg).ty);
        }
        let fn_ty = ctx.intern_type(Type::Func(TypeSig {
            inputs: inputs.into(),
            outputs: res_tys.iter().copied().collect(),
        }));

        let fn_val = if let Some(&cached) = hoisted_fns.get(&(vt_ptr, slot, fn_ty)) {
            cached
        } else {
            let slot_int = ed.module().intern_int(i128::from(slot));
            let idx_list = ctx.intern_attr(AttrValue::List(
                vec![AttrValue::Int(slot_int, TokenSpanIndex::INVALID)],
                TokenSpanIndex::INVALID,
            ));
            ed.set_loc(loc);
            let gep = ed.create_op_before(
                ctx,
                l,
                "llvm.getelementptr",
                &[vt_ptr],
                &[ptr_ty],
                &[("elem_type", elem_attr), ("rawConstantIndices", idx_list)],
            );
            let slot_ptr = ed.module().op(gep).results[0].0;
            let load = ed.create_op_before(ctx, l, "llvm.load", &[slot_ptr], &[ptr_ty], &[]);
            let raw_fn = ed.module().op(load).results[0].0;
            let cast = ed.create_op_before(
                ctx,
                l,
                "builtin.unrealized_conversion_cast",
                &[raw_fn],
                &[fn_ty],
                &[],
            );
            let fval = ed.module().op(cast).results[0].0;
            hoisted_fns.insert((vt_ptr, slot, fn_ty), fval);
            fval
        };

        let mut call_operands: SmallVec<[ValueId; 8]> =
            SmallVec::with_capacity(2 + extra_args.len());
        call_operands.push(fn_val);
        call_operands.push(data_ptr);
        call_operands.extend_from_slice(&extra_args);
        ed.set_loc(loc);
        let call = ed.create_op_before(ctx, op, "func.call_indirect", &call_operands, &res_tys, &[]);
        let new_res: SmallVec<[ValueId; 2]> =
            ed.module().op(call).results.iter().map(|&(v, _)| v).collect();
        for (&old_v, &new_v) in old_results.iter().zip(new_res.iter()) {
            ed.replace_all_uses(old_v, new_v);
        }
        ed.erase_op(op);
        moved += 1;
    }

    moved
}

/// Whether `op` of the body can move before the loop.
fn movable(
    ed: &Editor<'_>,
    ctx: &Context,
    l: OpId,
    op: OpId,
    certain: bool,
    roots: &AHashMap<ValueId, crate::parser::passes::mem_opt::Root>,
    pure: &ahash::AHashSet<IdentifierId>,
) -> bool {
    let module = ed.module();
    let data = module.op(op);
    let flags = data.flags;
    if !data.regions.is_empty()
        || !data.successors.is_empty()
        || flags.intersects(OpFlags::TERMINATOR | OpFlags::BRANCH)
    {
        return false;
    }
    if data.operands.iter().any(|u| inside(module, u.value, l)) {
        return false;
    }
    let traps = flags.contains(OpFlags::MAY_TRAP);
    if traps && !certain {
        return false;
    }
    if flags.contains(OpFlags::PURE) {
        return true;
    }
    // an op whose only effect is to trap (a division): the loop certainly runs, so it is done anyway
    if traps
        && !flags.intersects(
            OpFlags::MAY_STORE
                | OpFlags::MAY_LOAD
                | OpFlags::WRITES_FLAGS
                | OpFlags::NORETURN
                | OpFlags::CALL,
        )
    {
        return true;
    }
    // a call to a pure function reads only what it is given: it moves if the loop writes none of that
    if module.get_string(data.name) == "func.call"
        && callee_name(module, ctx, op).is_some_and(|c| pure.contains(&c))
    {
        let m = Matchers::new(module, ctx);
        let alias = Alias { module, roots };
        return data
            .operands
            .iter()
            .filter(|u| points_at_memory(module, ctx, u.value))
            .all(|u| !written_in(module, &m, &alias, l, &Key(u.value, Vec::new())));
    }
    // a load whose place nothing in the loop may write
    if module.get_string(data.name) == "memref.load"
        && !data.operands.is_empty()
        && data.results.len() == 1
    {
        let operands: Vec<ValueId> = data.operands.iter().map(|u| u.value).collect();
        let m = Matchers::new(module, ctx);
        let key = key_of(&m, operands[0], &operands[1..]);
        let alias = Alias { module, roots };
        return !written_in(module, &m, &alias, l, &key);
    }
    false
}

/// Whether something in the loop may write `key`, or does something unknown.
fn written_in(module: &Module, m: &Matchers<'_>, alias: &Alias<'_>, l: OpId, key: &Key) -> bool {
    for op in ops_under(module, l) {
        if op == l {
            continue;
        }
        let data = module.op(op);
        let operands: Vec<ValueId> = data.operands.iter().map(|u| u.value).collect();
        match module.get_string(data.name) {
            "memref.load" | "memref.dim" => {}
            "memref.store" if operands.len() >= 2 => {
                if alias.may_alias(&key_of(m, operands[1], &operands[2..]), key) {
                    return true;
                }
            }
            "memref.copy" if operands.len() == 2 => {
                if alias.may_alias_buffer(key, &Key(operands[1], Vec::new())) {
                    return true;
                }
            }
            "memref.dealloc" if operands.len() == 1 => {
                if alias.may_alias_buffer(key, &Key(operands[0], Vec::new())) {
                    return true;
                }
            }
            "func.call" => {
                if !alias.survives_call(alias.root(key.0), &operands) {
                    return true;
                }
            }
            _ => {
                let flags = data.flags;
                let structure = !data.regions.is_empty()
                    || flags.intersects(OpFlags::TERMINATOR | OpFlags::BRANCH);
                if !structure && (flags.may_access_memory() || flags.has_side_effects()) {
                    return true;
                }
            }
        }
    }
    false
}

/// An `alloc` of the body that is freed in it and never leaves a turn is made once, outside.
fn hoist_buffers(
    ed: &mut Editor<'_>,
    ctx: &Context,
    l: OpId,
    body: crate::parser::ir::ids::BlockId,
    _roots: &AHashMap<ValueId, crate::parser::passes::mem_opt::Root>,
    modes: &AHashMap<IdentifierId, Vec<Option<&'static str>>>,
) -> u64 {
    let alloc = ed.module().intern_string("memref.alloc");
    let dealloc = ed.module().intern_string("memref.dealloc");
    let candidates: Vec<OpId> = ed
        .module()
        .block_ops(body)
        .filter(|&o| ed.module().op(o).name == alloc)
        .collect();
    let mut moved = 0u64;
    for a in candidates {
        let module = ed.module();
        let data = module.op(a);
        let Some(&(buf, _)) = data.results.first() else {
            continue;
        };
        if data.operands.iter().any(|u| inside(module, u.value, l)) || escapes(ed, ctx, buf, modes)
        {
            continue;
        }
        // freed in the body, directly: the uses that are not loads and stores are the frees
        let frees: Vec<OpId> = ed
            .uses()
            .uses_of(buf)
            .iter()
            .map(|s| s.op)
            .filter(|&o| module.op(o).name == dealloc)
            .collect();
        if frees.is_empty() || frees.iter().any(|&f| module.op(f).parent != body) {
            continue;
        }
        let Some(&after) = Some(&module.op(l).next).filter(|n| n.is_valid()) else {
            continue;
        };
        ed.move_before(a, l);
        for f in frees {
            ed.erase_op(f);
        }
        ed.create_op_at(
            ctx,
            Place::Before(after),
            "memref.dealloc",
            &[buf],
            &[],
            &[],
            &[],
        );
        moved += 1;
    }
    moved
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

    fn after(src: &str) -> String {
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
        let pipeline = Pipeline::parse("licm, verify-structure, verify-types", &registry)
            .expect("a known pipeline");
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

    /// Where `what` is, relative to the loop: before it, or inside.
    fn before_loop(text: &str, what: &str) -> bool {
        text.find(what).expect("present") < text.find("scf.for").expect("a loop")
    }

    const HEAD: &str = " %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n";

    #[test]
    fn an_op_that_does_not_depend_on_the_loop_is_done_before_it_chains_included() {
        let text = after(&format!(
            "func.func @f(%n: index, %a: i32, %b: i32) {{\n{HEAD} scf.for %i = %c0 to %n step %c1 {{\n %x = arith.muli %a, %b : i32\n %y = arith.addi %x, %a : i32\n %z = arith.index_cast %i : index to i32\n %w = arith.addi %y, %z : i32\n }}\n func.return\n}}"
        ));
        assert!(
            before_loop(&text, "arith.muli") && before_loop(&text, "%y = arith.addi"),
            "{text}"
        );
        // what reads the counter stays
        assert!(
            !before_loop(&text, "arith.index_cast") && !before_loop(&text, "%w = arith.addi"),
            "{text}"
        );
    }

    #[test]
    fn an_op_that_may_trap_moves_only_if_the_loop_certainly_runs() {
        let body = |ub: &str| {
            format!(
                "func.func @f(%n: index, %a: i32, %b: i32) {{\n{HEAD} %c8 = arith.constant 8 : index\n scf.for %i = %c0 to {ub} step %c1 {{\n %q = arith.divsi %a, %b : i32\n }}\n func.return\n}}"
            )
        };
        assert!(!before_loop(&after(&body("%n")), "arith.divsi"));
        assert!(before_loop(&after(&body("%c8")), "arith.divsi"));
    }

    #[test]
    fn a_load_moves_when_nothing_in_the_loop_writes_its_place() {
        let text = after(&format!(
            "func.func @f(%n: index, %m: memref<4xi32> {{borrow}}, %k: index) {{\n{HEAD} %c8 = arith.constant 8 : index\n scf.for %i = %c0 to %c8 step %c1 {{\n %v = memref.load %m[%k] : memref<4xi32>\n }}\n func.return\n}}"
        ));
        assert!(before_loop(&text, "memref.load"), "{text}");
        // a store that may alias keeps it
        let text = after(&format!(
            "func.func @f(%n: index, %m: memref<4xi32>, %o: memref<4xi32>, %k: index, %x: i32) {{\n{HEAD} %c8 = arith.constant 8 : index\n scf.for %i = %c0 to %c8 step %c1 {{\n \
            %v = memref.load %m[%k] : memref<4xi32>\n memref.store %x, %o[%i] : memref<4xi32>\n }}\n func.return\n}}"
        ));
        assert!(!before_loop(&text, "memref.load"), "{text}");
        // a store to a buffer nothing else reaches does not
        let text = after(&format!(
            "func.func @f(%n: index, %m: memref<4xi32>, %o: memref<4xi32> {{mut}}, %k: index, %x: i32) {{\n{HEAD} %c8 = arith.constant 8 : index\n scf.for %i = %c0 to %c8 step %c1 {{\n \
            %v = memref.load %m[%k] : memref<4xi32>\n memref.store %x, %o[%i] : memref<4xi32>\n }}\n func.return\n}}"
        ));
        assert!(before_loop(&text, "memref.load"), "{text}");
    }

    #[test]
    fn a_pure_call_moves_out_of_a_loop_that_does_not_write_what_it_reads() {
        let decls = "func.func private @norm(i32, i32) -> i32 attributes {pure}\nfunc.func private @get(memref<4xi32> {borrow}, index) -> i32 attributes {pure}\nfunc.func private @mystery(i32, i32) -> i32\n";
        let text = after(&format!(
            "{decls}func.func @f(%n: index, %a: i32, %b: i32) {{\n{HEAD} scf.for %i = %c0 to %n step %c1 {{\n %x = func.call @norm(%a, %b) : (i32, i32) -> i32\n %y = func.call @mystery(%a, %b) : (i32, i32) -> i32\n }}\n func.return\n}}"
        ));
        assert!(
            before_loop(&text, "func.call @norm") && !before_loop(&text, "func.call @mystery"),
            "{text}"
        );
        // one that reads a buffer the loop writes stays; one that reads another buffer moves
        let text = after(&format!(
            "{decls}func.func @f(%n: index, %m: memref<4xi32> {{mut}}, %r: memref<4xi32> {{borrow}}, %k: index, %x: i32) {{\n{HEAD} scf.for %i = %c0 to %n step %c1 {{\n \
            %g = func.call @get(%m, %k) : (memref<4xi32>, index) -> i32\n %h = func.call @get(%r, %k) : (memref<4xi32>, index) -> i32\n memref.store %x, %m[%i] : memref<4xi32>\n }}\n func.return\n}}"
        ));
        let first = text.find("func.call @get(%r").expect("present");
        assert!(first < text.find("scf.for").unwrap(), "{text}");
        assert!(
            text.find("func.call @get(%m").unwrap() > text.find("scf.for").unwrap(),
            "{text}"
        );
    }

    #[test]
    fn a_buffer_made_and_freed_in_every_turn_is_made_once() {
        let text = after(&format!(
            "func.func @f(%n: index, %len: index, %x: i32) {{\n{HEAD} scf.for %i = %c0 to %n step %c1 {{\n %b = memref.alloc(%len) : memref<?xi32>\n \
            memref.store %x, %b[%c0] : memref<?xi32>\n memref.dealloc %b : memref<?xi32>\n }}\n func.return\n}}"
        ));
        assert!(before_loop(&text, "memref.alloc"), "{text}");
        assert_eq!(text.matches("memref.dealloc").count(), 1, "{text}");
        assert!(
            text.find("memref.dealloc").unwrap() > text.rfind("memref.store").unwrap(),
            "the free is after the loop: {text}"
        );
    }

    #[test]
    fn a_buffer_that_leaves_its_turn_or_is_sized_by_the_loop_stays() {
        // given away
        let text = after(&format!(
            "func.func private @take(memref<?xi32> {{own}})\nfunc.func @f(%n: index, %len: index) {{\n{HEAD} scf.for %i = %c0 to %n step %c1 {{\n %b = memref.alloc(%len) : memref<?xi32>\n \
            func.call @take(%b) : (memref<?xi32>) -> ()\n }}\n func.return\n}}"
        ));
        assert!(!before_loop(&text, "memref.alloc"), "{text}");
        // sized by the counter
        let text = after(&format!(
            "func.func @f(%n: index) {{\n{HEAD} scf.for %i = %c0 to %n step %c1 {{\n %b = memref.alloc(%i) : memref<?xi32>\n memref.dealloc %b : memref<?xi32>\n }}\n func.return\n}}"
        ));
        assert!(!before_loop(&text, "memref.alloc"), "{text}");
    }

    #[test]
    fn licm_hoists_and_deduplicates_invariant_dyn_call_and_slot_word_out_of_loop() {
        use crate::vm::{Value, Vm};
        let src = "\
func.func private @inc(%d: !llvm.ptr, %x: i64) -> i64 {
  %c1 = arith.constant 1 : i64
  %r = arith.addi %x, %c1 : i64
  func.return %r : i64
}
llvm.mlir.global private constant @vt(
  dense<[8, 0, 0, 0, 0, 0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]> : tensor<24xi8>
) {
  relocs = [{offset = 16 : i64, symbol = @inc, addend = 0 : i64}],
  vtable_trait = \"Counter\"
} : array<24xi8>
func.func @sum_loop(%data: !llvm.ptr, %vt: !llvm.ptr, %n: index) -> i64 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %z0 = arith.constant 0 : i64
  %res = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %z0) -> (i64) {
    %sz = dyn.slot_word %vt, \"Counter\"[0] : index
    %szi = arith.index_cast %sz : index to i64
    %a = dyn.call %data, %vt, \"Counter\"[2](%acc) : (i64) -> i64
    %b = dyn.call %data, %vt, \"Counter\"[2](%a) : (i64) -> i64
    %next = arith.addi %b, %szi : i64
    scf.yield %next : i64
  }
  func.return %res : i64
}
func.func @main(%n: index) -> i64 {
  %z = llvm.mlir.zero : !llvm.ptr
  %vt = llvm.mlir.addressof @vt : !llvm.ptr
  %r = func.call @sum_loop(%z, %vt, %n) : (!llvm.ptr, !llvm.ptr, index) -> i64
  func.return %r : i64
}";
        let text = after(src);
        // Both `dyn.slot_word` AND the vtable slot load (`llvm.load`) are hoisted before `scf.for`,
        // deduplicated across both `dyn.call`s, and the loop body executes `func.call_indirect`!
        assert!(before_loop(&text, "dyn.slot_word"), "slot_word hoisted:\n{text}");
        assert!(before_loop(&text, "llvm.load"), "vtable fn ptr load hoisted:\n{text}");
        assert_eq!(text.matches("llvm.load").count(), 1, "deduplicated across 2 dyn.calls:\n{text}");
        assert!(!text.contains("dyn.call"), "dyn.call rewritten to call_indirect:\n{text}");
        assert_eq!(text.matches("func.call_indirect").count(), 2, "{text}");

        // Verify runtime behavior on VM: 4 iterations * (2 + 8) = 40.
        let vm = Vm::new();
        vm.add_source(&text).unwrap();
        assert_eq!(vm.call("main", &[Value::Int(4)]).unwrap(), Value::Int(40));
    }
}
