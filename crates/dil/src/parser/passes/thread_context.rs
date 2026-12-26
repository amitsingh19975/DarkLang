//! `thread-context`: gives every Dark function the context as a hidden last parameter, and passes it at every call.
//!
//! A front end writes `func.call @dark_context() : () -> !llvm.ptr` where a program reads the current context. A module
//! with no such call is left as it is, so a program that never looks at the context is not changed by having one.
//! Otherwise every function with a body takes a trailing `!llvm.ptr`, except a contextless one (a `contextless`
//! attribute, or a `cc` that is not `dark`) and one that already declares its context parameter (`swiftself`). A contextless
//! function may not read the context, or call what does, before it has set one. Each read becomes that parameter, and
//! every call passes it on, a call through a function value included, unless that call says it calls a C or contextless
//! function (a `cc` or `contextless` attribute).
//!
//! `func.call @dark_context_set(%p) : (!llvm.ptr) -> ()` makes `%p` the context of what comes after it. A function with one
//! keeps its context in a local slot; a block that overrides the context stores the one before back when it ends. A
//! contextless function has no context to read until it has set one, and what it passes on is null.
//!
//! Given the name of the function that makes the default context, an entry point (a name the caller of the compiler runs, or
//! a function with a `context_root` attribute) takes no parameter and makes its own with it.
//!
//! **Ambient** is for a VM that is given one module at a time, where a function of an earlier module is only a declaration in
//! a later one, so no signature may change: the current context is a cell of the host's instead. A read is
//! `__ct_context_get()`, a change `__ct_context_set(p)`, and an entry point sets the default and puts back what was there.
//! The host may also call any other function directly, with the cell empty: a function that reads the context does as an
//! entry point does, but keeps a current context there is (`__ct_context_or(own)`, the cell or else its own default).

use dark_lang_common::index::Index as _;
use smallvec::SmallVec;

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{BlockId, OpId, TypeId, ValueId},
        loc::TokenSpanIndex,
        module::Module,
        types::{Type, TypeSig},
        walk::ops_under,
    },
    pass::{Editor, Effect, Pass, PassCx, PassFailure, PassResult},
};

use dark_lang_common::value_store::IdentifierId;
use dark_lang_diagnostics::errors::diganostic_error::NoContextYet;

use super::purity::{callee_name, func_uses_context};

/// The call a front end writes for the current context.
pub const CURRENT: &str = "dark_context";
/// The library's function that reads it, which a change of the context calls to keep what was there.
const CURRENT_FN: &str = "currentContext";
/// The library's function that runs the context's panic handler.
const PANIC_HOOK: &str = "runPanicHandler";
/// The call a front end writes to make another context current.
pub const SET: &str = "dark_context_set";

#[derive(Default)]
pub struct ThreadContextPass {
    /// The entry points, by symbol.
    pub roots: Vec<String>,
    /// The symbol of the contextless function that returns a default context.
    pub default: Option<String>,
    /// Keep the context in the host's cell; no signature changes.
    pub ambient: bool,
}

/// The host's cell of the current context, in ambient mode.
pub const GET_CELL: &str = "__ct_context_get";
pub const SET_CELL: &str = "__ct_context_set";
/// The cell, or the address it is given when the cell is empty.
pub const CELL_OR: &str = "__ct_context_or";

/// How a function has its context.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Has {
    /// Not at all: a `@contextless` function, one with no body, or a C function when there is no default to give it.
    No,
    /// An entry point: it makes a default context, and its callers pass nothing.
    Root,
    /// It declares the parameter, and its callers write the argument.
    Declared,
    /// It is given the parameter here, and its callers pass it.
    Hidden,
}

fn has_attr(module: &Module, ctx: &Context, op: OpId, key: &str) -> bool {
    let key = module.attr_key(key);
    matches!(ctx.get_attr(module.op(op).attrs), Some(AttrValue::Dict(items, _)) if items.iter().any(|(k, _)| *k == key))
}

/// Whether the function `op` is given no context by whoever calls it.
fn is_contextless(module: &Module, ctx: &Context, op: OpId) -> bool {
    has_attr(module, ctx, op, "contextless")
        || matches!(attr(module, ctx, op, "cc"), Some(AttrValue::Str(cc, _)) if module.get_string(*cc) != "dark")
}

/// What is wrong with a use of the context.
enum Wrong {
    /// Something that needs the context, where there is none.
    Needs(String),
}

/// Whether `op` reads the context: the marker, or the library's function for it, which is what a front end calls.
fn reads(module: &Module, ctx: &Context, op: OpId) -> bool {
    use crate::parser::ir::dialect::op_id::FuncOp;
    calls(module, ctx, op, CURRENT)
        || (module.op(op).op_id == FuncOp::CALL
            && callee_name(module, ctx, op).is_some_and(|c| written(module.get_ident(c)) == CURRENT_FN))
}

/// A function's name as it was written.
fn written(name: &str) -> &str {
    name.split('$').next().unwrap_or(name)
}

/// The functions that read the context, themselves or through what they call. A call through a value may do either.
fn needing(module: &Module, ctx: &Context, functions: &[(OpId, Has)], by_name: &ahash::AHashMap<IdentifierId, Has>) -> ahash::AHashSet<IdentifierId> {
    let mut needs: ahash::AHashSet<IdentifierId> = Default::default();
    let mut calls_of: Vec<(IdentifierId, Vec<IdentifierId>)> = Vec::new();
    for &(func, has) in functions {
        if has != Has::Hidden {
            continue;
        }
        let name = module.op(func).sym_name;
        // run by `panic`, which anything may call: it does nothing where there is no context
        if written(module.get_ident(name)) == PANIC_HOOK {
            continue;
        }
        let mut callees = Vec::new();
        for op in ops_under(module, func) {
            use crate::parser::ir::dialect::op_id::{DynOp, FuncOp};
            match module.op(op).op_id {
                FuncOp::CALL if calls(module, ctx, op, CURRENT) => {
                    needs.insert(name);
                }
                FuncOp::CALL => callees.extend(callee_name(module, ctx, op).filter(|c| by_name.get(c) == Some(&Has::Hidden))),
                FuncOp::CALL_INDIRECT | DynOp::CALL if !has_attr(module, ctx, op, "cc") && !has_attr(module, ctx, op, "contextless") => {
                    needs.insert(name);
                }
                _ => {}
            }
        }
        calls_of.push((name, callees));
    }
    loop {
        let before = needs.len();
        for (name, callees) in &calls_of {
            if callees.iter().any(|c| needs.contains(c)) {
                needs.insert(*name);
            }
        }
        if needs.len() == before {
            return needs;
        }
    }
}

/// Every use of the context that has none to use, in contextless functions.
fn check(module: &Module, ctx: &Context, functions: &[(OpId, Has)], by_name: &ahash::AHashMap<IdentifierId, Has>) -> Vec<(OpId, Wrong)> {
    let mut errors = Vec::new();
    let needs = needing(module, ctx, functions, by_name);
    for &(func, has) in functions {
        let ops = ops_under(module, func);
        if has != Has::No || !is_contextless(module, ctx, func) {
            continue;
        }
        let Some(blocks) = module.op(func).regions.first().map(|&r| module.region(r).blocks.clone()) else { continue };
        // (the blocks' own lists of predecessors are not kept up to date for a module just built)
        let mut preds: ahash::AHashMap<BlockId, Vec<BlockId>> = Default::default();
        for &block in &blocks {
            for op in module.block_ops(block) {
                for successor in &module.op(op).successors {
                    preds.entry(successor.block).or_default().push(block);
                }
            }
        }
        // whether a context is set at the start of each block: on every way there
        let mut set_at: ahash::AHashMap<BlockId, bool> = blocks.iter().enumerate().map(|(i, &b)| (b, i != 0)).collect();
        loop {
            let mut changed = false;
            let mut out: ahash::AHashMap<BlockId, bool> = Default::default();
            // what a read saw, which is what a `set` of it puts back
            let mut read: ahash::AHashMap<ValueId, bool> = Default::default();
            for &block in &blocks {
                let mut set = set_at[&block];
                for op in module.block_ops(block) {
                    if reads(module, ctx, op) {
                        read.insert(module.op(op).results[0].0, set);
                    } else if calls(module, ctx, op, SET) {
                        set = read.get(&module.op(op).operands[0].value).copied().unwrap_or(true);
                    }
                }
                out.insert(block, set);
            }
            for &block in blocks.iter().skip(1) {
                let now = preds.get(&block).is_none_or(|from| from.iter().all(|p| out.get(p).copied().unwrap_or(true)));
                if set_at.insert(block, now) != Some(now) {
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        // a read that only puts the context back needs none
        let mut used: ahash::AHashSet<ValueId> = Default::default();
        for &op in &ops {
            if !calls(module, ctx, op, SET) {
                used.extend(module.op(op).operands.iter().map(|u| u.value));
                used.extend(module.op(op).successors.iter().flat_map(|s| s.args.iter().map(|u| u.value)));
            }
        }
        let mut read: ahash::AHashMap<ValueId, bool> = Default::default();
        for &block in &blocks {
            let mut set = set_at[&block];
            for op in module.block_ops(block) {
                if calls(module, ctx, op, SET) {
                    set = read.get(&module.op(op).operands[0].value).copied().unwrap_or(true);
                    continue;
                }
                if reads(module, ctx, op) {
                    let value = module.op(op).results[0].0;
                    read.insert(value, set);
                    if !set && used.contains(&value) {
                        errors.push((op, Wrong::Needs("reading `context`".to_owned())));
                    }
                } else if !set
                    && module.op(op).op_id == crate::parser::ir::dialect::op_id::FuncOp::CALL
                    && let Some(callee) = callee_name(module, ctx, op)
                    && needs.contains(&callee)
                {
                    errors.push((op, Wrong::Needs(format!("`{}`", written(module.get_ident(callee))))));
                }
            }
        }
    }
    errors
}

/// The value of the attribute `key` of `op`.
fn attr<'a>(module: &Module, ctx: &'a Context, op: OpId, key: &str) -> Option<&'a AttrValue> {
    let key = module.attr_key(key);
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(op).attrs)? else { return None };
    ctx.get_attr(items.iter().find(|(k, _)| *k == key)?.1)
}

/// Whether `op` is a direct call of `callee`.
fn calls(module: &Module, ctx: &Context, op: OpId, callee: &str) -> bool {
    module.op(op).op_id == crate::parser::ir::dialect::op_id::FuncOp::CALL
        && callee_name(module, ctx, op).is_some_and(|c| module.get_ident(c) == callee)
}

/// Ambient mode: reads and changes go through the host's cell, and no signature changes.
fn ambient(ed: &mut Editor<'_>, ctx: &Context, functions: &[(OpId, Has)], default: Option<(IdentifierId, TypeId)>, ptr: TypeId, target: OpId) {
    let symbol = |ed: &mut Editor<'_>, name: &str| {
        let id = ed.module().intern_ident(name);
        ctx.intern_attr(AttrValue::SymbolRef(smallvec::smallvec![id], TokenSpanIndex::INVALID))
    };
    let get = symbol(ed, GET_CELL);
    let set = symbol(ed, SET_CELL);
    let or = symbol(ed, CELL_OR);
    // found before the reads are rewritten. `currentContext` hands out the address, which must outlive it: its callers see to it
    let readers: ahash::AHashSet<OpId> = functions
        .iter()
        .filter(|&&(func, has)| {
            let module: &Module = ed.module();
            matches!(has, Has::Hidden | Has::Declared)
                && written(module.get_ident(module.op(func).sym_name)) != CURRENT_FN
                && ops_under(module, func).into_iter().any(|op| reads(module, ctx, op))
        })
        .map(|&(func, _)| func)
        .collect();
    for op in ops_under(ed.module(), target) {
        if calls(ed.module(), ctx, op, CURRENT) {
            let result = ed.module().op(op).results[0].0;
            let read = ed.create_op_before(ctx, op, "func.call", &[], &[ptr], &[("callee", get)]);
            let value = ed.module().op(read).results[0].0;
            ed.replace_all_uses(result, value);
            ed.erase_op(op);
        } else if calls(ed.module(), ctx, op, SET) {
            let value = ed.module().op(op).operands[0].value;
            ed.create_op_before(ctx, op, "func.call", &[value], &[], &[("callee", set)]);
            ed.erase_op(op);
        }
    }
    for &(func, has) in functions {
        let Some((name, ty)) = default else { continue };
        if has != Has::Root && !readers.contains(&func) {
            continue;
        }
        let module = ed.module();
        let Some(entry) = module.op(func).regions.first().and_then(|&r| module.region(r).blocks.first().copied()) else { continue };
        let start = module.block(entry).head;
        let returns: Vec<OpId> = ops_under(module, func)
            .into_iter()
            .filter(|&op| module.op(op).op_id == crate::parser::ir::dialect::op_id::FuncOp::RETURN)
            .collect();
        let before = ed.create_op_before(ctx, start, "func.call", &[], &[ptr], &[("callee", get)]);
        let before = ed.module().op(before).results[0].0;
        let mut own = root_context(ed, ctx, start, name, ty, ptr);
        if has != Has::Root {
            let chosen = ed.create_op_before(ctx, start, "func.call", &[own], &[ptr], &[("callee", or)]);
            own = ed.module().op(chosen).results[0].0;
        }
        ed.create_op_before(ctx, start, "func.call", &[own], &[], &[("callee", set)]);
        for back in returns {
            ed.create_op_before(ctx, back, "func.call", &[before], &[], &[("callee", set)]);
        }
    }
}

/// The context of an entry point: a local one, made at the start of its body with the default.
fn root_context(ed: &mut Editor<'_>, ctx: &Context, first: OpId, default: IdentifierId, ty: TypeId, ptr: TypeId) -> ValueId {
    let callee = ctx.intern_attr(AttrValue::SymbolRef(smallvec::smallvec![default], TokenSpanIndex::INVALID));
    let made = ed.create_op_before(ctx, first, "func.call", &[], &[ty], &[("callee", callee)]);
    let made = ed.module().op(made).results[0].0;
    let at = context_slot(ed, ctx, first, None, ty, ptr);
    ed.create_op_before(ctx, first, "llvm.store", &[made, at], &[], &[]);
    at
}

/// A local slot of an `elem`, made before `first`, holding `own` if there is one.
fn context_slot(ed: &mut Editor<'_>, ctx: &Context, first: OpId, own: Option<ValueId>, elem: TypeId, ptr: TypeId) -> ValueId {
    let int = ctx.intern_type(Type::Integer(64));
    let id = ed.module().buf.value_store.intern_int(rug::Integer::from(1));
    let inner = ctx.intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
    let one = ctx.intern_attr(AttrValue::Typed { value: inner, ty: int, span: TokenSpanIndex::INVALID });
    let count = ed.create_op_before(ctx, first, "arith.constant", &[], &[int], &[("value", one)]);
    let count = ed.module().op(count).results[0].0;
    let elem = ctx.intern_attr(AttrValue::Type(elem, TokenSpanIndex::INVALID));
    let slot = ed.create_op_before(ctx, first, "llvm.alloca", &[count], &[ptr], &[("elem_type", elem)]);
    let slot = ed.module().op(slot).results[0].0;
    if let Some(own) = own {
        ed.create_op_before(ctx, first, "llvm.store", &[own, slot], &[], &[]);
    }
    slot
}

/// `ty`, a function type, with one more input of type `extra`.
fn with_input(ctx: &Context, ty: TypeId, extra: TypeId) -> Option<TypeId> {
    let Some(Type::Func(sig)) = ctx.get_type(ty.base()).cloned() else { return None };
    let mut inputs = sig.inputs.clone();
    inputs.push(extra);
    Some(ctx.intern_type(Type::Func(TypeSig { inputs, outputs: sig.outputs })))
}

impl Pass for ThreadContextPass {
    fn name(&self) -> &'static str {
        "thread-context"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx_shared();
        let module = cx.module();
        let all = ops_under(module, target);
        let named = |module: &Module, op: OpId| module.get_string(module.op(op).name).to_owned();
        let uses = all.iter().any(|&op| calls(module, &ctx, op, CURRENT) || calls(module, &ctx, op, SET));
        if !uses && !(self.ambient && self.default.is_some()) {
            return Ok(());
        }
        // the default's symbol and the type it returns, when the module has it
        let default = self.default.as_deref().and_then(|name| {
            all.iter().copied().find(|&op| named(module, op) == "func.func" && module.op(op).sym_name.is_valid() && module.get_ident(module.op(op).sym_name) == name)
        });
        let default = default.and_then(|op| match attr(module, &ctx, op, "function_type") {
            Some(AttrValue::Type(ty, _)) => match ctx.get_type(ty.base()) {
                Some(Type::Func(sig)) => Some((op, sig.outputs.first().copied()?)),
                _ => None,
            },
            _ => None,
        });
        let mut functions: Vec<(OpId, Has)> = Vec::new();
        for &op in &all {
            if named(module, op) != "func.func" || !module.op(op).sym_name.is_valid() {
                continue;
            }
            let body = module.op(op).regions.first().is_some_and(|&r| !module.region(r).blocks.is_empty());
            let is_default = default.is_some_and(|(d, _)| d == op);
            let contextless = is_contextless(module, &ctx, op);
            let entry = !contextless && self.roots.iter().any(|r| module.get_ident(module.op(op).sym_name) == r);
            let has = if !body || is_default {
                Has::No
            } else if (entry || has_attr(module, &ctx, op, "context_root")) && default.is_some() {
                Has::Root
            } else if contextless {
                Has::No
            } else if func_uses_context(module, &ctx, op) {
                Has::Declared
            } else {
                Has::Hidden
            };
            functions.push((op, has));
        }
        let by_name: ahash::AHashMap<_, _> = functions.iter().map(|&(f, has)| (module.op(f).sym_name, has)).collect();
        let errors = check(module, &ctx, &functions, &by_name);
        if !errors.is_empty() {
            for (op, error) in errors {
                let diagnostic = match &error {
                    Wrong::Needs(what) => NoContextYet::diag(what),
                };
                cx.diagnostics().error_at(op, diagnostic);
            }
            return Err(PassFailure);
        }

        let ptr = ctx.intern_type(Type::Ptr);
        let default = default.map(|(op, ty)| (module.op(op).sym_name, ty));
        let mut ed = cx.edit()?;
        if self.ambient {
            ambient(&mut ed, &ctx, &functions, default, ptr, target);
            return Ok(());
        }
        // a function taken as a value has the longer type now
        let constants: SmallVec<[(ValueId, TypeId); 8]> = {
            let module = ed.module();
            ops_under(module, target)
                .into_iter()
                .filter(|&op| named(module, op) == "func.constant")
                .filter_map(|op| {
                    let AttrValue::SymbolRef(path, _) = attr(module, &ctx, op, "value")? else { return None };
                    let value = module.op(op).results.first()?.0;
                    (by_name.get(path.last()?) == Some(&Has::Hidden))
                        .then(|| with_input(&ctx, module.value(value).ty, ptr))?
                        .map(|ty| (value, ty))
                })
                .collect()
        };
        for (value, ty) in constants {
            ed.parts().0.value_mut(value).ty = ty;
        }
        for &(func, has) in &functions {
            let module = ed.module();
            let Some(entry) = module.op(func).regions.first().and_then(|&r| module.region(r).blocks.first().copied()) else {
                continue;
            };
            // what is made at the start of the body goes before this, in the order it is made
            let start = module.block(entry).head;
            let own: Option<ValueId> = match has {
                Has::No => None,
                Has::Root => {
                    let (name, ty) = default.expect("a root has a default");
                    Some(root_context(&mut ed, &ctx, start, name, ty, ptr))
                }
                Has::Declared => module.block(entry).args.last().copied(),
                Has::Hidden => {
                    let signature = match attr(module, &ctx, func, "function_type") {
                        Some(AttrValue::Type(ty, _)) => with_input(&ctx, *ty, ptr),
                        _ => None,
                    };
                    let arg_attrs = match attr(module, &ctx, func, "arg_attrs") {
                        Some(AttrValue::List(items, _)) => Some(items.clone()),
                        _ => None,
                    };
                    let value = ed.add_block_arg(entry, ptr);
                    if let Some(ty) = signature {
                        let id = ctx.intern_attr(AttrValue::Type(ty, TokenSpanIndex::INVALID));
                        ed.set_attr(&ctx, func, "function_type", id);
                    }
                    if let Some(mut items) = arg_attrs {
                        items.push(AttrValue::Dict(Default::default(), TokenSpanIndex::INVALID));
                        let id = ctx.intern_attr(AttrValue::List(items, TokenSpanIndex::INVALID));
                        ed.set_attr(&ctx, func, "arg_attrs", id);
                    }
                    Some(value)
                }
            };
            // the context is the function's last parameter: a pass that follows what a call may hand on needs to know which one
            if matches!(has, Has::Declared | Has::Hidden) {
                let unit = ctx.intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID));
                ed.set_attr(&ctx, func, "context_param", unit);
            }
            let ops = ops_under(ed.module(), func);
            let slot = ops.iter().any(|&op| calls(ed.module(), &ctx, op, SET)).then(|| {
                context_slot(&mut ed, &ctx, start, own, ptr, ptr)
            });
            let mut none = None;
            for op in ops {
                let module = ed.module();
                if calls(module, &ctx, op, SET) {
                    let value = module.op(op).operands[0].value;
                    let slot = slot.expect("a function that sets the context has a slot");
                    ed.create_op_before(&ctx, op, "llvm.store", &[value, slot], &[], &[]);
                    ed.erase_op(op);
                    continue;
                }
                let read = calls(module, &ctx, op, CURRENT);
                let passes = match named(module, op).as_str() {
                    "func.call" => callee_name(module, &ctx, op).and_then(|c| by_name.get(&c)) == Some(&Has::Hidden),
                    // what is called through a value is a Dark function, which takes the context
                    "func.call_indirect" | "dyn.call" => !has_attr(module, &ctx, op, "cc") && !has_attr(module, &ctx, op, "contextless"),
                    // what drops the value is a Dark function too, known only once the body is instantiated
                    "gen.drop" => true,
                    _ => false,
                };
                if !read && !passes {
                    continue;
                }
                let value = match slot {
                    Some(slot) => {
                        let load = ed.create_op_before(&ctx, op, "llvm.load", &[slot], &[ptr], &[]);
                        ed.module().op(load).results[0].0
                    }
                    None => match own {
                        Some(own) => own,
                        // a read where there is no context is left for the front end to have reported
                        None if read => continue,
                        None => *none.get_or_insert_with(|| {
                            let zero = ed.create_op_before(&ctx, start, "llvm.mlir.zero", &[], &[ptr], &[]);
                            ed.module().op(zero).results[0].0
                        }),
                    },
                };
                if read {
                    let result = ed.module().op(op).results[0].0;
                    ed.replace_all_uses(result, value);
                    ed.erase_op(op);
                } else {
                    ed.append_operand(op, value);
                    // a function value called here (a pointer cast to its type) takes one more input now
                    if named(ed.module(), op) == "func.call_indirect" {
                        let callee = ed.module().op(op).operands[0].value;
                        let ty = ed.module().value(callee).ty;
                        let short = matches!(ctx.get_type(ty.base()), Some(Type::Func(sig)) if sig.inputs.len() + 1 < ed.module().op(op).operands.len());
                        if short && let Some(longer) = with_input(&ctx, ty, ptr) {
                            ed.parts().0.value_mut(callee).ty = longer;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    use super::ThreadContextPass;
    use crate::{
        parser::{
            pass::{PassManager, PassRegistry, Pipeline},
            passes::register_standard,
        },
        testing::convert::run,
    };

    #[test]
    fn an_entry_point_makes_the_default_and_takes_nothing() {
        let pass = ThreadContextPass { roots: vec!["main".into()], default: Some("make".into()), ambient: false };
        let text = after_with(&format!(
            "{DECL}func.func private @make() -> i64 {{\n %z = arith.constant 7 : i64\n func.return %z : i64\n}}\nfunc.func private @leaf() -> !llvm.ptr {{\n %c = func.call @dark_context() : () -> !llvm.ptr\n func.return %c : !llvm.ptr\n}}\nfunc.func @main() -> !llvm.ptr {{\n %r = func.call @leaf() : () -> !llvm.ptr\n func.return %r : !llvm.ptr\n}}"
        ), pass);
        assert!(text.contains("@main() -> !llvm.ptr") && text.contains("func.call @make()"), "{text}");
        assert!(text.contains("llvm.alloca") && text.contains("func.call @leaf(%"), "{text}");
    }

    fn after(src: &str) -> String {
        after_with(src, ThreadContextPass::default())
    }

    /// `src` after `pass`, which must leave a module that verifies.
    fn after_with(src: &str, pass: ThreadContextPass) -> String {
        let mut c = run(src);
        assert!(!c.has_error, "the source itself converts: {}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let checks = Pipeline::parse("verify-structure, verify-types", &registry).expect("a known pipeline");
        let mut manager = PassManager::new();
        manager.add(pass).nest(crate::parser::pass::PassTarget::Module).append(checks);
        manager.keep_going(true);
        let ok = manager.run(&c.ctx, &mut c.module, &consumer, &codes).is_ok();
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text).write_module(&c.ctx, &c.module).expect("prints");
        assert!(ok, "{}\n{text}", capture.take());
        text
    }

    const DECL: &str = "func.func private @dark_context() -> !llvm.ptr\n";

    #[test]
    fn a_module_that_never_reads_the_context_is_left_alone() {
        let text = after("func.func @f(%x: i64) -> i64 {\n func.return %x : i64\n}");
        assert!(text.contains("@f(%x: i64) -> i64"), "{text}");
    }

    #[test]
    fn a_read_is_the_parameter_and_every_call_passes_it_on() {
        let text = after(&format!(
            "{DECL}func.func private @leaf() -> !llvm.ptr {{\n %c = func.call @dark_context() : () -> !llvm.ptr\n func.return %c : !llvm.ptr\n}}\nfunc.func @top(%x: i64) -> !llvm.ptr {{\n %r = func.call @leaf() : () -> !llvm.ptr\n func.return %r : !llvm.ptr\n}}"
        ));
        assert_eq!(text.matches("func.call @dark_context").count(), 0, "{text}");
        assert!(text.contains("func.call @leaf(%"), "{text}");
    }

    #[test]
    fn a_contextless_function_takes_none() {
        let text = after(&format!(
            "{DECL}func.func @c() -> i64 attributes {{cc = \"c\"}} {{\n %z = arith.constant 0 : i64\n func.return %z : i64\n}}\nfunc.func @f() -> !llvm.ptr {{\n %n = func.call @c() : () -> i64\n %c = func.call @dark_context() : () -> !llvm.ptr\n func.return %c : !llvm.ptr\n}}"
        ));
        assert!(text.contains("@c() -> i64"), "{text}");
        assert!(text.contains("func.call @c() : () -> (i64)"), "{text}");
    }

    #[test]
    fn an_entry_point_that_sets_the_context_makes_the_default_first() {
        let pass = ThreadContextPass { roots: vec!["main".into()], default: Some("make".into()), ambient: false };
        after_with(&format!(
            "{DECL}func.func private @dark_context_set(!llvm.ptr) -> ()\nfunc.func private @make() -> i64 {{\n %z = arith.constant 7 : i64\n func.return %z : i64\n}}\nfunc.func @main(%p: !llvm.ptr) {{\n %c = func.call @dark_context() : () -> !llvm.ptr\n func.call @dark_context_set(%p) : (!llvm.ptr) -> ()\n func.return\n}}"
        ), pass);
    }

    #[test]
    fn what_is_set_is_passed_on_until_it_is_set_back() {
        let text = after(&format!(
            "{DECL}func.func private @dark_context_set(!llvm.ptr) -> ()\nfunc.func private @leaf() {{\n func.return\n}}\nfunc.func @c(%p: !llvm.ptr) attributes {{cc = \"c\"}} {{\n func.call @dark_context_set(%p) : (!llvm.ptr) -> ()\n func.call @leaf() : () -> ()\n func.return\n}}"
        ));
        assert!(text.contains("llvm.store %p") && text.contains("llvm.load"), "{text}");
        assert!(text.contains("func.call @leaf(%"), "{text}");
        assert!(!text.contains("func.call @dark_context"), "{text}");
    }

    #[test]
    fn a_function_taken_as_a_value_is_called_with_it() {
        let text = after(&format!(
            "{DECL}func.func private @leaf() -> !llvm.ptr {{\n %c = func.call @dark_context() : () -> !llvm.ptr\n func.return %c : !llvm.ptr\n}}\nfunc.func @top() -> !llvm.ptr {{\n %f = func.constant @leaf : () -> !llvm.ptr\n %r = func.call_indirect %f() : () -> !llvm.ptr\n func.return %r : !llvm.ptr\n}}"
        ));
        assert!(text.contains("func.call_indirect") && text.contains("@leaf : (!llvm.ptr) -> (!llvm.ptr)") && text.contains(") : (!llvm.ptr) -> (!llvm.ptr)"), "{text}");
    }
}
