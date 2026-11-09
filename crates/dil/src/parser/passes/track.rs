//! `track-allocations`: next to each call of a function that makes or frees blocks, the `dbg` ops that tell the debugging runtime about it. What a
//! function does is said by its declaration, so the pass knows nothing of `malloc`: anything with a name and a signature can be tracked, a function of the
//! program, a library's, or one the host provides.
//!
//! ```text
//! func.func private @pool_get(index) -> ptr attributes {res_attrs = [{track, size = 0}]}    the result is a new block; its size is parameter 0
//! func.func private @pool_put(ptr {untrack})                                               the function frees that argument
//! func.func private @strdup(ptr) -> ptr attributes {res_attrs = [{track}]}                 a new block of a size nobody says (recorded as 0 bytes)
//! func.func private @calloc(index, index) -> ptr attributes {res_attrs = [{track, size = [0, 1]}]}   the size is the product of two parameters
//! ```
//!
//! ```text
//! %p = func.call @pool_get(%n)           %p = func.call @pool_get(%n)
//!                                  =>    dbg.mem.track %p, %n : index
//!
//! func.call @pool_put(%p)                dbg.mem.untrack %p
//!                                  =>    func.call @pool_put(%p)
//! ```
//!
//! An `{untrack}` argument is untracked before the call (so a free that makes no sense can be dropped), the `{track}` result is tracked after it. The
//! ops stand where the call was written, so the report of a leak points at the allocation. A function with bodies of its own needs none of this: the
//! calls it makes to the functions that allocate carry the ops already. The declarations are the program's word, like `{unchecked}`; `audit-ownership`
//! lists them.
//!
//! The VM's own heap functions (`malloc`, `calloc`, `aligned_alloc`, `realloc`, `free`) are declared with these attributes when the program does not say
//! anything itself (the declarations a program writes for them need none), see [`implicit`]. A call that has its ops already is left alone: the pass can
//! run twice.

use dark_lang_common::index::Index;

use crate::parser::{
    ir::{
        attr::AttrValue,
        ids::{OpId, ValueId},
        loc::TokenSpanIndex,
        types::{Dim, Type},
    },
    rewrite::{GreedyConfig, OpSpec, PatternPass, PatternSet, Rewriter},
};

pub const TRACK: &str = "dbg.mem.track";
pub const UNTRACK: &str = "dbg.mem.untrack";

/// What a call does to blocks, from the declaration of the function.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Effects {
    /// The arguments (by position) the function frees.
    pub untrack: Vec<usize>,
    /// The result is a new block: `None` for a call that makes none, `Some(None)` for one of a size nobody says, `Some(Some(parameters))` for one whose
    /// size is the product of those parameters (one or two).
    pub track: Option<Option<Vec<usize>>>,
}

impl Effects {
    fn is_empty(&self) -> bool {
        self.untrack.is_empty() && self.track.is_none()
    }
}

/// What the VM's heap functions do when their declaration says nothing.
pub fn implicit(name: &str) -> Effects {
    match name {
        "malloc" => Effects { untrack: vec![], track: Some(Some(vec![0])) },
        "calloc" => Effects { untrack: vec![], track: Some(Some(vec![0, 1])) },
        "aligned_alloc" => Effects { untrack: vec![], track: Some(Some(vec![1])) },
        "realloc" => Effects { untrack: vec![0], track: Some(Some(vec![1])) },
        "free" => Effects { untrack: vec![0], track: None },
        _ => Effects::default(),
    }
}

fn callee(rw: &Rewriter<'_, '_>, op: OpId) -> Option<String> {
    if rw.m().name(op) != "func.call" {
        return None;
    }
    match rw.m().attr(op, "callee") {
        Some(AttrValue::SymbolRef(path, _)) => path.last().map(|id| rw.module().get_ident(*id).to_owned()),
        _ => None,
    }
}

/// The numbers an attribute holds: one, or a list of them.
fn numbers(module: &crate::parser::ir::module::Module, ctx: &crate::parser::ir::context::Context, value: &AttrValue) -> Option<Vec<usize>> {
    let one = |a: &AttrValue| match a {
        AttrValue::Int(id, _) => module.integer(*id).and_then(|n| n.to_i64()).and_then(|n| usize::try_from(n).ok()),
        AttrValue::Typed { value, .. } => match ctx.get_attr(*value) {
            Some(AttrValue::Int(id, _)) => module.integer(*id).and_then(|n| n.to_i64()).and_then(|n| usize::try_from(n).ok()),
            _ => None,
        },
        _ => None,
    };
    match value {
        AttrValue::List(items, _) => items.iter().map(one).collect(),
        single => one(single).map(|n| vec![n]),
    }
}

/// What the declaration of `function` says about blocks (parameters marked `untrack`, a result marked `track` with its `size`).
pub fn declared_effects(module: &crate::parser::ir::module::Module, ctx: &crate::parser::ir::context::Context, function: OpId) -> Effects {
    let m = crate::parser::rewrite::Matchers::new(module, ctx);
    let mut effects = Effects::default();
    let has = |dict: &AttrValue, key: &str| match dict {
        AttrValue::Dict(items, _) => items.iter().any(|(k, _)| module.get_string(*k) == key),
        _ => false,
    };
    if let Some(AttrValue::List(args, _)) = m.attr(function, "arg_attrs") {
        for (i, dict) in args.iter().enumerate() {
            if has(dict, "untrack") {
                effects.untrack.push(i);
            }
        }
    }
    if let Some(AttrValue::List(results, _)) = m.attr(function, "res_attrs") {
        if let Some(dict @ AttrValue::Dict(items, _)) = results.first() {
            if has(dict, "track") {
                let size = items.iter().find(|(k, _)| module.get_string(*k) == "size").and_then(|(_, v)| ctx.get_attr(*v)).and_then(|v| numbers(module, ctx, v));
                effects.track = Some(size);
            }
        }
    }
    effects
}

/// The function of the module that `call` names, if it has a declaration here.
fn declaration(rw: &Rewriter<'_, '_>, call: OpId) -> Option<OpId> {
    let AttrValue::SymbolRef(path, _) = rw.m().attr(call, "callee")? else { return None };
    let name = rw.module().get_ident(*path.last()?);
    let module = rw.module();
    module
        .block_ops(module.module_block())
        .find(|&f| module.get_string(module.op(f).name) == "func.func" && module.op(f).sym_name.is_valid() && module.get_ident(module.op(f).sym_name) == name)
}

fn effects_of(rw: &Rewriter<'_, '_>, call: OpId, name: &str) -> Effects {
    let said = declaration(rw, call).map(|f| declared_effects(rw.module(), rw.ctx(), f)).unwrap_or_default();
    if said.is_empty() { implicit(name) } else { said }
}

/// What a value is, for the two stages of the pass.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Ptr,
    Memref,
    Other,
}

fn kind_of(rw: &Rewriter<'_, '_>, value: ValueId) -> Kind {
    let ty = rw.module().value(value).ty;
    match rw.ctx().get_type(ty.base()) {
        Some(Type::Ptr) => Kind::Ptr,
        Some(Type::Memref { .. }) => Kind::Memref,
        _ => Kind::Other,
    }
}

/// The address of the first element of a buffer (what the allocator gave out, for a buffer that is whole).
fn address_of(rw: &mut Rewriter<'_, '_>, anchor: OpId, memref: ValueId, after: bool) -> (ValueId, OpId) {
    let ptr = rw.ctx().intern_type(Type::Ptr);
    let spec = OpSpec::new("ptr.from_memref").operand(memref).result(ptr);
    let made = if after { rw.create_after(anchor, spec) } else { rw.create_before(anchor, spec) };
    (rw.results(made)[0], made)
}

/// The buffer `given` again, on the address `answer`: `ptr.to_memref` with the sizes it has. Only for a buffer laid out plainly (a contiguous
/// whole), which is what a block is; `None` for a view with a layout, which stays as it is.
fn rebuild(rw: &mut Rewriter<'_, '_>, anchor: OpId, given: ValueId, answer: ValueId) -> Option<ValueId> {
    let ty = rw.module().value(given).ty;
    let Some(Type::Memref { dims, attrs, .. }) = rw.ctx().get_type(ty.base()).cloned() else { return None };
    let plain = match rw.ctx().get_attr(attrs) {
        None => true,
        Some(AttrValue::Dict(items, _)) => items.is_empty(),
        Some(_) => false,
    };
    if !plain || dims.iter().any(|d| matches!(d, Dim::Param(_))) {
        return None;
    }
    let index = rw.ctx().intern_type(Type::Index);
    let mut operands = vec![answer];
    for (d, dim) in dims.iter().enumerate() {
        if matches!(dim, Dim::Dynamic) {
            let n = rw.module().intern_int(d as i128);
            let inner = rw.ctx().intern_attr(AttrValue::Int(n, TokenSpanIndex::INVALID));
            let attr = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: index, span: TokenSpanIndex::INVALID });
            let at = rw.constant(anchor, attr, index);
            let size = rw.create_before(anchor, OpSpec::new("memref.dim").operands(&[given, at]).result(index));
            operands.push(rw.results(size)[0]);
        }
    }
    let made = rw.create_before(anchor, OpSpec::new("ptr.to_memref").operands(&operands).result(ty));
    Some(rw.results(made)[0])
}

/// Whether `value` is a buffer rebuilt on the answer of a `dbg.mem.untrack`.
fn is_guarded(rw: &Rewriter<'_, '_>, value: ValueId) -> bool {
    match rw.module().value(value).def {
        crate::parser::ir::value::ValueDef::OpResult { op } if rw.m().name(op) == "ptr.to_memref" => {
            rw.module().op(op).operands.first().is_some_and(|o| is_untracked(rw, o.value))
        }
        _ => false,
    }
}

/// Whether the runtime has been told of the block `value` (directly, or through the address of a buffer).
fn is_tracked(rw: &Rewriter<'_, '_>, value: ValueId) -> bool {
    rw.user_ops(value).into_iter().any(|u| {
        rw.m().name(u) == TRACK
            || (rw.m().name(u) == "ptr.from_memref" && rw.results(u).first().is_some_and(|&a| rw.user_ops(a).into_iter().any(|t| rw.m().name(t) == TRACK)))
    })
}

/// Whether `value` is the answer of a `dbg.mem.untrack`.
fn is_untracked(rw: &Rewriter<'_, '_>, value: ValueId) -> bool {
    matches!(rw.module().value(value).def, crate::parser::ir::value::ValueDef::OpResult { op } if rw.m().name(op) == UNTRACK)
}

/// `track-allocations` for the pointers: the pass runs when `memref` has become pointers and descriptors.
pub fn track_allocations() -> PatternPass {
    pass("track-allocations", Kind::Ptr)
}

/// `track-memrefs`: the same for a function whose declaration says a `memref` is made or freed. It runs while `memref` is still there: the address of
/// the buffer is `ptr.from_memref` of it, which is the block's own address for a buffer that is whole (a view is not a block).
pub fn track_memrefs() -> PatternPass {
    pass("track-memrefs", Kind::Memref)
}

fn pass(name: &'static str, stage: Kind) -> PatternPass {
    let mut set = PatternSet::new();
    set.on_any().named("track-allocation").run(move |rw, op| {
        let name = callee(rw, op)?;
        let effects = effects_of(rw, op, &name);
        if effects.is_empty() {
            return None;
        }
        let operands: Vec<ValueId> = rw.module().op(op).operands.iter().map(|o| o.value).collect();
        let (prev, next) = (rw.module().op(op).prev, rw.module().op(op).next);
        let mut changed = false;
        // the blocks that go before the call: freed on the answer of the runtime, which is null when freeing makes no sense
        for &i in &effects.untrack {
            let &given = operands.get(i)?;
            let kind = kind_of(rw, given);
            if kind != stage || is_untracked(rw, given) {
                continue;
            }
            match kind {
                Kind::Ptr => {
                    let ptr = rw.ctx().intern_type(Type::Ptr);
                    let answer = rw.create_before(op, OpSpec::new(UNTRACK).operand(given).result(ptr));
                    let answer = rw.results(answer)[0];
                    rw.modify(op, |m| m.set_operand(i, answer));
                }
                // a buffer: its address is asked, and the buffer the call gets is the same one rebuilt on the answer (null when freeing makes no sense,
                // so the free has nothing to free)
                _ => {
                    if is_guarded(rw, given) || (prev.is_valid() && rw.m().name(prev) == UNTRACK) {
                        continue;
                    }
                    let (address, _) = address_of(rw, op, given, false);
                    let ptr = rw.ctx().intern_type(Type::Ptr);
                    let answer = rw.create_before(op, OpSpec::new(UNTRACK).operand(address).result(ptr));
                    let answer = rw.results(answer)[0];
                    if let Some(rebuilt) = rebuild(rw, op, given, answer) {
                        rw.modify(op, |m| m.set_operand(i, rebuilt));
                    }
                }
            }
            changed = true;
        }
        // the block that comes out of it
        if let Some(size) = &effects.track {
            let &result = rw.results(op).first()?;
            if kind_of(rw, result) == stage && next.is_valid() && !is_tracked(rw, result) {
                // right after the call (after the product of two counts, which is made there)
                let mut after = op;
                let size = match size.as_deref() {
                    Some([i]) => *operands.get(*i)?,
                    Some([i, j]) => {
                        let (&count, &each) = (operands.get(*i)?, operands.get(*j)?);
                        let ty = rw.module().value(count).ty;
                        after = rw.create_after(op, OpSpec::new("arith.muli").operands(&[count, each]).result(ty));
                        rw.results(after)[0]
                    }
                    // a size nobody says: 0
                    _ => {
                        let index = rw.ctx().intern_type(Type::Index);
                        let zero = rw.module().intern_int(0);
                        let inner = rw.ctx().intern_attr(AttrValue::Int(zero, TokenSpanIndex::INVALID));
                        let attr = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: index, span: TokenSpanIndex::INVALID });
                        rw.constant(op, attr, index)
                    }
                };
                let pointer = if stage == Kind::Memref {
                    let (address, made) = address_of(rw, after, result, true);
                    after = made;
                    address
                } else {
                    result
                };
                rw.create_after(after, OpSpec::new(TRACK).operands(&[pointer, size]));
                changed = true;
            }
        }
        changed.then_some(())
    });
    PatternPass::new(name, set).with_config(GreedyConfig { reseed: false, erase_trivially_dead: false, ..GreedyConfig::default() })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    use crate::parser::{
        ir::dumper::Writer,
        pass::{PassManager, PassRegistry, Pipeline},
        passes::register_standard,
    };

    /// The program after the two stages of the pass.
    fn tracked(src: &str) -> String {
        let mut c = crate::testing::convert::run(src);
        assert!(!c.has_error, "{}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let pipeline = Pipeline::parse("track-memrefs, track-allocations", &registry).expect("known passes");
        let mut manager = PassManager::new();
        manager.set_pipeline(pipeline).keep_going(true);
        assert!(manager.run(&c.ctx, &mut c.module, &consumer, &codes).is_ok(), "{}", capture.take());
        let mut out = String::new();
        Writer::new(&mut out).write_module(&c.ctx, &c.module).expect("writing to a string");
        out
    }

    const DECLARATIONS: &str = "func.func private @get(index) -> ptr attributes {res_attrs = [{track, size = 0}]}\n\
        func.func private @put(ptr {untrack})\n\
        func.func private @get_buffer(index) -> memref<?xi32> attributes {res_attrs = [{own, track}]}\n\
        func.func private @put_buffer(memref<?xi32> {own, untrack})\n";

    #[test]
    fn a_freed_pointer_is_swapped_for_the_answer_of_the_runtime() {
        let text = tracked(&format!("{DECLARATIONS}func.func @f(%p: ptr) {{\n func.call @put(%p) : (ptr) -> ()\n func.return\n}}"));
        // the call frees what `untrack` answers, which is null when freeing makes no sense
        let untrack = text.find("dbg.mem.untrack %p").unwrap_or_else(|| panic!("{text}"));
        let call = text.find("func.call @put(%").unwrap_or_else(|| panic!("{text}"));
        assert!(untrack < call && !text.contains("func.call @put(%p)"), "{text}");
    }

    #[test]
    fn a_buffer_is_told_by_the_address_of_its_first_element() {
        let text = tracked(&format!(
            "{DECLARATIONS}func.func @f(%n: index) {{\n %b = func.call @get_buffer(%n) : (index) -> memref<?xi32>\n func.call @put_buffer(%b) : (memref<?xi32>) -> ()\n func.return\n}}"
        ));
        // `ptr.from_memref` of the result, then `track`; `ptr.from_memref` of the argument, then `untrack`
        let lines: Vec<&str> = text.lines().map(str::trim).collect();
        let at = |needle: &str| lines.iter().position(|l| l.contains(needle)).unwrap_or_else(|| panic!("`{needle}` in\n{text}"));
        let call = at("func.call @get_buffer");
        assert!(lines[call + 1].contains("ptr.from_memref %") && lines[call + 2].contains("dbg.mem.track"), "{text}");
        let put = at("func.call @put_buffer");
        let untrack = at("dbg.mem.untrack");
        assert!(lines[untrack - 1].contains("ptr.from_memref") && untrack < put, "{text}");
    }

    #[test]
    fn a_freed_buffer_is_rebuilt_on_the_answer_of_the_runtime() {
        let text = tracked(&format!("{DECLARATIONS}func.func @f(%b: memref<?xi32>) {{\n func.call @put_buffer(%b) : (memref<?xi32>) -> ()\n func.return\n}}"));
        let lines: Vec<&str> = text.lines().map(str::trim).collect();
        let at = |needle: &str| lines.iter().position(|l| l.contains(needle)).unwrap_or_else(|| panic!("`{needle}` in\n{text}"));
        // the sizes are read from the buffer, the buffer is made again on the answer, and that is what the call gets
        let (untrack, dim, rebuilt, call) = (at("dbg.mem.untrack"), at("memref.dim %b"), at("ptr.to_memref"), at("func.call @put_buffer"));
        assert!(untrack < rebuilt && dim < rebuilt && rebuilt < call, "{text}");
        assert!(!lines[call].contains("(%b)"), "the call still gets the original buffer:\n{text}");
        // a second run leaves it alone
        assert_eq!(text.matches("ptr.to_memref").count(), 1, "{text}");
    }

    #[test]
    fn running_the_pass_twice_changes_nothing() {
        let once = tracked(&format!("{DECLARATIONS}func.func @f(%n: index, %p: ptr) {{\n %q = func.call @get(%n) : (index) -> ptr\n func.call @put(%q) : (ptr) -> ()\n func.call @put(%p) : (ptr) -> ()\n func.return\n}}"));
        let mut c = crate::testing::convert::run(&once);
        assert!(!c.has_error, "{}\n{once}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let pipeline = Pipeline::parse("track-memrefs, track-allocations", &registry).expect("known passes");
        let mut manager = PassManager::new();
        manager.set_pipeline(pipeline).keep_going(true);
        assert!(manager.run(&c.ctx, &mut c.module, &consumer, &codes).is_ok());
        let mut twice = String::new();
        Writer::new(&mut twice).write_module(&c.ctx, &c.module).expect("writing to a string");
        assert_eq!(once.matches("dbg.mem.").count(), twice.matches("dbg.mem.").count(), "{once}\n---\n{twice}");
    }
}
