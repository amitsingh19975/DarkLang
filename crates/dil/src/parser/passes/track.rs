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
        types::Type,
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

/// Whether `op` is `name` and reads `value` first.
fn is_op_on(rw: &Rewriter<'_, '_>, op: OpId, name: &str, value: ValueId) -> bool {
    op.is_valid() && rw.m().name(op) == name && rw.module().op(op).operands.first().is_some_and(|o| o.value == value)
}

pub fn track_allocations() -> PatternPass {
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
        // the blocks that go before the call
        for &i in &effects.untrack {
            let &pointer = operands.get(i)?;
            if !is_op_on(rw, prev, UNTRACK, pointer) {
                rw.create_before(op, OpSpec::new(UNTRACK).operand(pointer));
                changed = true;
            }
        }
        // the block that comes out of it
        if let Some(size) = &effects.track {
            let &result = rw.results(op).first()?;
            if next.is_valid() && !is_op_on(rw, next, TRACK, result) {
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
                rw.create_after(after, OpSpec::new(TRACK).operands(&[result, size]));
                changed = true;
            }
        }
        changed.then_some(())
    });
    PatternPass::new("track-allocations", set).with_config(GreedyConfig { reseed: false, erase_trivially_dead: false, ..GreedyConfig::default() })
}
