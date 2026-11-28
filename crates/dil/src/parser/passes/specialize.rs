//! `specialize`: a generic function called with real types becomes a function of its own.
//!
//! ```text
//! func.func @mix<T>(%a: T, %b: T) -> T { type.if {T = "integer"} -> (T) { … } else { … } … }
//! %p = func.call @mix(%x, %x) : (i32, i32) -> i32        becomes   func.call @mix$i32
//! ```
//!
//! Each call of a generic function whose parameters are all given types that mention no
//! parameter is answered by an *instance*: a copy of the function with the parameters replaced by
//! those types, named `mix$i32`. The copy has no parameters, and a `type.if` in it is gone: the
//! arm its types select is spliced in place and its `type.yield` values replace the results, so
//! what the instance holds is plain code that the passes after this one (target selection,
//! constant folding, the dialect checks) treat as any other function.
//!
//! One instance serves every call with the same types: instances are found by function and
//! types, so a hundred calls with `i32` make one copy. Calls inside an instance are specialized in
//! turn. The generic function itself stays, for other modules and for calls this pass cannot
//! answer yet (a call made from another generic function that is not instantiated).

use ahash::AHashMap;
use dark_lang_common::{index::Index as _, value_store::IdentifierId};

use crate::parser::{
    dialects::{func::instantiate::bindings_for_call, typedef::guard},
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{AttrId, BlockId, OpId, RegionId, TypeId, ValueId},
        loc::TokenSpanIndex,
        module::Module,
        op::{Block, Op, Region, Use},
        symbols::SymbolUse,
        types::{Binding, Bindings, GenericVar, is_generic, subst},
        value::{Value, ValueDef},
    },
    pass::{ChangeSet, Effect, MutationEvent, Pass, PassCx, PassResult},
};

/// Specializes the generic functions the module calls with real types.
#[derive(Clone, Copy, Default)]
pub struct SpecializePass;

impl Pass for SpecializePass {
    fn name(&self) -> &'static str {
        "specialize"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx_shared();

        // a generic function is defined at the top of the module or in a nested one, not inside a
        // body: look there first, and only if there is one look at every call
        let generics = cx.module().keys.generics;
        let call_name = cx.module().intern_string("func.call");
        let func_name = cx.module().intern_string("func.func");
        let any_generic = {
            let module = cx.module();
            let mut tables = vec![target];
            let mut any = false;
            while let Some(table) = tables.pop() {
                for region in module.op(table).regions.iter() {
                    for &block in &module.region(*region).blocks {
                        for op in module.block_ops(block) {
                            let o = module.op(op);
                            if o.name == func_name {
                                any |= has_attr(module, ctx, op, generics);
                            } else if o
                                .flags
                                .contains(crate::parser::ir::flags::OpFlags::SYMBOL_TABLE)
                            {
                                tables.push(op);
                            }
                        }
                    }
                }
                if any {
                    break;
                }
            }
            any
        };
        if !any_generic {
            return Ok(());
        }
        let found: Vec<(OpId, bool)> = {
            let module = cx.module();
            crate::parser::ir::walk::collect(module, target, false, |op, out| {
                let name = module.op(op).name;
                if name == call_name {
                    out.push((op, false));
                } else if name == func_name && has_attr(module, ctx, op, generics) {
                    out.push((op, true));
                }
            })
        };

        let (mut made, mut calls) = (0u64, 0u64);
        let mut instances: Vec<OpId> = Vec::new();
        {
            let mut ed = cx.edit()?;
            // a call from a generic function names the function's own parameters, which no instance
            // answers: only the ones that give real types are looked at. Instances add their own.
            let mut work: Vec<OpId> = found
                .iter()
                .filter(|&&(_, generic)| !generic)
                .map(|&(op, _)| op)
                .collect();
            let mut cache: AHashMap<(OpId, Bindings), OpId> = AHashMap::new();
            let mut names: AHashMap<String, u32> = AHashMap::new();
            // what each instance holds, as a list of numbers that does not depend on how its values
            // were named or numbered: two instances with the same list are one function
            let mut by_content: AHashMap<Vec<u64>, OpId> = AHashMap::new();

            while let Some(call) = work.pop() {
                let Some((callee, bindings)) = answerable(ed.module(), ctx, call, generics) else {
                    continue;
                };
                let instance = match cache.get(&(callee, bindings.clone())) {
                    Some(&known) => known,
                    None => {
                        let name = instance_name(ed.module(), ctx, callee, &bindings, &mut names);
                        let Some(new) = clone_instance(&mut ed, ctx, callee, &bindings, &name)
                        else {
                            continue;
                        };
                        // what the body does to its parameters becomes the ops it means for these types, before the content is
                        // compared, so two types whose code comes out the same share one function
                        crate::parser::dialects::generic::lower(&mut ed, ctx, new);
                        let content = fingerprint(ed.module(), ctx, new);
                        let kept = match by_content.get(&content) {
                            // the same function under another set of types (a parameter the body does not use)
                            Some(&same) => {
                                ed.erase_op(new);
                                same
                            }
                            None => {
                                by_content.insert(content, new);
                                // its calls are answered in turn
                                let module = ed.module();
                                work.extend(
                                    crate::parser::ir::walk::ops_under(module, new)
                                        .into_iter()
                                        .filter(|&op| module.op(op).name == call_name),
                                );
                                made += 1;
                                instances.push(new);
                                new
                            }
                        };
                        cache.insert((callee, bindings.clone()), kept);
                        kept
                    }
                };
                point_call_at(&mut ed, ctx, call, instance);
                calls += 1;
            }
        }
        // the instances that were kept (a copy that came out identical was erased), for round two
        if made > 0 {
            let mut ed = cx.edit()?;
            let module = ed.parts().0;
            let kept: Vec<OpId> = instances
                .iter()
                .copied()
                .filter(|&op| module.ops.contains(op))
                .collect();
            module.instances.extend(kept);
        }
        cx.stat("instances", made);
        cx.stat("calls", calls);
        Ok(())
    }
}

fn is_function(module: &Module, op: OpId) -> bool {
    module.get_string(module.op(op).name) == "func.func"
}

fn has_attr(
    module: &Module,
    ctx: &Context,
    op: OpId,
    key: dark_lang_common::value_store::StringLiteralId,
) -> bool {
    matches!(ctx.get_attr(module.op(op).attrs), Some(AttrValue::Dict(items, _)) if items.iter().any(|(k, _)| *k == key))
}

/// The generic function `call` calls and the types it gives its parameters, when every parameter
/// has one and none of them mentions a parameter.
fn answerable(
    module: &Module,
    ctx: &Context,
    call: OpId,
    generics: dark_lang_common::value_store::StringLiteralId,
) -> Option<(OpId, Bindings)> {
    let key = module.keys.callee;
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(call).attrs)? else {
        return None;
    };
    let (_, value) = items.iter().find(|(k, _)| *k == key)?;
    let AttrValue::SymbolRef(path, _) = ctx.get_attr(*value)? else {
        return None;
    };
    let use_ = SymbolUse {
        block: module.op(call).parent,
        op: call,
        path: path.iter().copied().collect(),
        at: dark_lang_common::lexer::token_buffer::TokenIndex::INVALID,
        ends: Default::default(),
    };
    let callee = module.symbols.resolve(module, &use_).ok()?;
    if !is_function(module, callee) {
        return None;
    }
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(callee).attrs)? else {
        return None;
    };
    let (_, list) = items.iter().find(|(k, _)| *k == generics)?;
    let AttrValue::List(params, _) = ctx.get_attr(*list)? else {
        return None;
    };
    let bindings = bindings_for_call(module, ctx, call, callee)?;
    for i in 0..params.len() {
        match bindings.get(GenericVar { index: i as u32,
        })? {
            Binding::Type(ty) if !is_generic(ctx, ty) => {}
            Binding::Extent(_) | Binding::Dynamic => {}
            _ => return None,
        }
    }
    Some((callee, bindings))
}

/// `mix$i32`: the function's name and the types, in characters a name may hold; a second instance
/// that would get the same name is numbered.
fn instance_name(
    module: &Module,
    ctx: &Context,
    callee: OpId,
    bindings: &Bindings,
    used: &mut AHashMap<String, u32>,
) -> String {
    let mut name = format!("{}", module.get_ident(module.op(callee).sym_name));
    let params = match ctx.get_attr(module.op(callee).attrs) {
        Some(AttrValue::Dict(items, _)) => {
            let key = module.keys.generics;
            items
                .iter()
                .find(|(k, _)| *k == key)
                .and_then(|(_, v)| ctx.get_attr(*v))
                .and_then(|v| match v {
                    AttrValue::List(p, _) => Some(p.len()),
                    _ => None,
                })
        }
        _ => None,
    }
    .unwrap_or(0);
    for i in 0..params {
        name.push('$');
        match bindings.get(GenericVar { index: i as u32,
        }) {
            Some(Binding::Type(ty)) => {
                let mut text = String::new();
                let _ =
                    crate::parser::ir::dumper::Writer::new(&mut text).write_type(ctx, module, ty);
                name.extend(
                    text.chars()
                        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }),
                );
            }
            Some(Binding::Extent(n)) => name.push_str(&n.to_string()),
            _ => name.push('_'),
        }
    }
    let count = used.entry(name.clone()).or_insert(0);
    *count += 1;
    if *count > 1 {
        name.push_str(&format!("${count}"));
    }
    name
}

// MARK: Copying a function

/// What copying one function needs to remember.
struct Copy<'a> {
    ctx: &'a Context,
    bindings: &'a Bindings,
    values: AHashMap<ValueId, ValueId>,
    /// A `type.if` result is the value its selected arm yields.
    alias: AHashMap<ValueId, ValueId>,
    blocks: AHashMap<BlockId, BlockId>,
    /// The copies of the ops that have operands or successors to fill in once every value exists.
    fill: Vec<(OpId, OpId)>,
    /// Values defined by the original that a copy must not use because they belong to a spliced `type.if`.
    failed: bool,
}

/// Makes the instance of `callee` for `bindings` named `name`, next to it, and defines the symbol.
/// A copy of the function `callee` for `bindings`, not yet in the module: its values, blocks and
/// regions are made and its ops read the copies. The caller links it in (`insert_op_after`) or takes
/// its blocks (inlining), and tells the use index (`add_tree`).
pub(super) fn copy_detached(
    module: &mut Module,
    ctx: &Context,
    callee: OpId,
    bindings: &Bindings,
) -> Option<OpId> {
    // an arm that is not one block cannot be spliced: leave such a function generic
    if !splices_cleanly(module, ctx, callee, bindings) {
        return None;
    }
    let mut cp = Copy {
        ctx,
        bindings,
        values: AHashMap::new(),
        alias: AHashMap::new(),
        blocks: AHashMap::new(),
        fill: Vec::new(),
        failed: false,
    };

    let new = copy_op(module, &mut cp, callee, BlockId::INVALID, None)?;
    // operands and branch arguments, now that every value has a copy
    for (old, copy) in std::mem::take(&mut cp.fill) {
        let operands: Vec<Use> = module
            .op(old)
            .operands
            .iter()
            .map(|u| Use {
                value: resolve(&cp, u.value),
                span: u.span,
            })
            .collect();
        let successors: Vec<_> = module
            .op(old)
            .successors
            .iter()
            .map(|s| crate::parser::ir::op::Successor {
                block: cp.blocks.get(&s.block).copied().unwrap_or(s.block),
                args: s
                    .args
                    .iter()
                    .map(|u| Use {
                        value: resolve(&cp, u.value),
                        span: u.span,
                    })
                    .collect(),
                span: s.span,
            })
            .collect();
        let o = module.op_mut(copy);
        o.operands = operands.into();
        o.successors = successors.into();
    }
    if cp.failed {
        return None;
    }
    Some(new)
}

fn clone_instance(
    ed: &mut crate::parser::pass::Editor<'_>,
    ctx: &Context,
    callee: OpId,
    bindings: &Bindings,
    name: &str,
) -> Option<OpId> {
    let (module, uses, log) = ed.parts();
    let new = copy_detached(module, ctx, callee, bindings)?;
    // the copy is not generic and has its own name
    let ident = module.intern_ident(name);
    {
        let sym = module.keys.sym_name;
        let gen_key = module.keys.generics;
        let text = module.intern_string(name);
        let name_attr = ctx.intern_attr(AttrValue::Str(text, TokenSpanIndex::INVALID));
        let items = match ctx.get_attr(module.op(new).attrs) {
            Some(AttrValue::Dict(items, _)) => items
                .iter()
                .filter(|(k, _)| *k != gen_key && *k != sym)
                .cloned()
                .chain(std::iter::once((sym, name_attr)))
                .collect(),
            _ => vec![(sym, name_attr)],
        };
        module.op_mut(new).attrs = ctx.intern_attr(AttrValue::Dict(items, TokenSpanIndex::INVALID));
        module.op_mut(new).sym_name = ident;
    }

    module.insert_op_after(callee, new);
    uses.add_tree(module, new);
    let table = module.enclosing_table(module.op(new).parent);
    if let Some(table) = table {
        module.symbols.define(
            table,
            ident,
            new,
            dark_lang_common::lexer::token_buffer::TokenIndex::INVALID,
        );
    }
    log.push(MutationEvent {
        changes: ChangeSet::STRUCTURE
            | ChangeSet::SSA
            | ChangeSet::CFG
            | ChangeSet::TYPES
            | ChangeSet::SYMBOLS
            | ChangeSet::EFFECTS,
        op: module.root,
    });
    Some(new)
}

/// Whether every `type.if` in `func` selects, for `bindings`, an arm of one block (or none).
fn splices_cleanly(module: &Module, ctx: &Context, func: OpId, bindings: &Bindings) -> bool {
    crate::parser::ir::walk::ops_under(module, func)
        .into_iter()
        .all(|op| {
            if module.get_string(module.op(op).name) != "type.if" {
                return true;
            }
            let k = guard::selected_region(module, ctx, op, bindings);
            match module.op(op).regions.get(k) {
                Some(&region) => module.region(region).blocks.len() == 1,
                None => module.op(op).results.is_empty(),
            }
        })
}

/// The copy of `value`, following a `type.if` result to what its arm yields.
fn resolve(cp: &Copy<'_>, mut value: ValueId) -> ValueId {
    while let Some(&yielded) = cp.alias.get(&value) {
        value = yielded;
    }
    cp.values.get(&value).copied().unwrap_or(value)
}

fn subst_attr(ctx: &Context, id: AttrId, bindings: &Bindings) -> AttrId {
    let Some(value) = ctx.get_attr(id) else {
        return id;
    };
    let changed = match value {
        AttrValue::Type(ty, span) => {
            let new = subst(ctx, *ty, bindings);
            if new == *ty {
                return id;
            }
            AttrValue::Type(new, *span)
        }
        AttrValue::List(items, span) => {
            let items: Vec<_> = items
                .iter()
                .map(|v| subst_value(ctx, v, bindings))
                .collect();
            AttrValue::List(items, *span)
        }
        AttrValue::Dict(items, span) => {
            let items: Vec<_> = items
                .iter()
                .map(|(k, v)| (*k, subst_attr(ctx, *v, bindings)))
                .collect();
            AttrValue::Dict(items, *span)
        }
        AttrValue::Typed { value, ty, span } => AttrValue::Typed {
            value: subst_attr(ctx, *value, bindings),
            ty: subst(ctx, *ty, bindings),
            span: *span,
        },
        _ => return id,
    };
    ctx.intern_attr(changed)
}

fn subst_value(ctx: &Context, value: &AttrValue, bindings: &Bindings) -> AttrValue {
    match value {
        AttrValue::Type(ty, span) => AttrValue::Type(subst(ctx, *ty, bindings), *span),
        AttrValue::List(items, span) => AttrValue::List(
            items
                .iter()
                .map(|v| subst_value(ctx, v, bindings))
                .collect(),
            *span,
        ),
        AttrValue::Dict(items, span) => AttrValue::Dict(
            items
                .iter()
                .map(|(k, v)| (*k, subst_attr(ctx, *v, bindings)))
                .collect(),
            *span,
        ),
        other => other.clone(),
    }
}

fn copy_value(module: &mut Module, cp: &mut Copy<'_>, old: ValueId, def: ValueDef) -> ValueId {
    let v = module.value(old).clone();
    let new = module.add_value(Value {
        ty: subst(cp.ctx, v.ty, cp.bindings),
        def,
        ..v
    });
    cp.values.insert(old, new);
    new
}

/// Copies `op` and what is nested in it. Returns the copy, which is not yet linked into a block.
/// A `type.if` is not copied: see [`splice_type_if`].
fn copy_op(
    module: &mut Module,
    cp: &mut Copy<'_>,
    op: OpId,
    parent: BlockId,
    _at: Option<()>,
) -> Option<OpId> {
    let old = module.op(op).clone();
    let mut new = Op {
        operands: Default::default(),
        results: Default::default(),
        successors: Default::default(),
        regions: Default::default(),
        parent: BlockId::INVALID,
        prev: OpId::INVALID,
        next: OpId::INVALID,
        ..old.clone()
    };
    new.attrs = if old.attrs.is_valid() {
        subst_attr(cp.ctx, old.attrs, cp.bindings)
    } else {
        old.attrs
    };
    let id = module.add_op(new);
    for &(result, span) in &old.results {
        let value = copy_value(module, cp, result, ValueDef::OpResult { op: id });
        module.op_mut(id).results.push((value, span));
    }
    for &region in &old.regions {
        let r = copy_region(module, cp, region, id)?;
        module.op_mut(id).regions.push(r);
    }
    cp.fill.push((op, id));
    let _ = parent;
    Some(id)
}

fn copy_region(
    module: &mut Module,
    cp: &mut Copy<'_>,
    region: RegionId,
    owner: OpId,
) -> Option<RegionId> {
    let old = module.region(region).clone();
    let new = module.add_region(Region {
        blocks: Default::default(),
        kind: old.kind,
        parent: owner,
        params: Vec::new(),
        ret_span: old.ret_span,
    });
    // every block first, so a branch can name one that comes later
    for &block in &old.blocks {
        let b = module.block(block).clone();
        let nb = module.add_block(Block {
            label: b.label,
            label_span: b.label_span,
            args: Default::default(),
            head: OpId::INVALID,
            tail: OpId::INVALID,
            preds: Vec::new(),
            attrs: b.attrs,
            parent: new,
        });
        for (i, &arg) in b.args.iter().enumerate() {
            let value = copy_value(
                module,
                cp,
                arg,
                ValueDef::BlockArg {
                    block: nb,
                    index: i as u32,
                },
            );
            module.block_mut(nb).args.push(value);
        }
        cp.blocks.insert(block, nb);
        module.region_mut(new).blocks.push(nb);
    }
    for p in &old.params {
        let mut param = p.clone();
        param.ty = subst(cp.ctx, p.ty, cp.bindings);
        param.value = cp.values.get(&p.value).copied().unwrap_or(p.value);
        module.region_mut(new).params.push(param);
    }
    for &block in &old.blocks {
        let nb = cp.blocks[&block];
        copy_block_ops(module, cp, block, nb)?;
    }
    // predecessors, for the analyses that read them
    for &block in &old.blocks {
        let nb = cp.blocks[&block];
        let preds: Vec<BlockId> = module
            .block(block)
            .preds
            .iter()
            .filter_map(|p| cp.blocks.get(p).copied())
            .collect();
        module.block_mut(nb).preds = preds;
    }
    Some(new)
}

/// The ops of `from`, copied to the end of `to`; a `type.if` among them is replaced by its arm.
fn copy_block_ops(
    module: &mut Module,
    cp: &mut Copy<'_>,
    from: BlockId,
    to: BlockId,
) -> Option<()> {
    let ops: Vec<OpId> = module.block_ops(from).collect();
    for op in ops {
        if module.get_string(module.op(op).name) == "type.if" {
            splice_type_if(module, cp, op, to)?;
            continue;
        }
        let new = copy_op(module, cp, op, to, None)?;
        module.append_op(to, new);
    }
    Some(())
}

/// Replaces `type.if` `op` by the arm the instance's types select: its ops are copied to the end of
/// `to`, and each result is the value the arm yields. No arm and no `else` leaves nothing.
fn splice_type_if(module: &mut Module, cp: &mut Copy<'_>, op: OpId, to: BlockId) -> Option<()> {
    let k = guard::selected_region(module, cp.ctx, op, cp.bindings);
    let Some(&region) = module.op(op).regions.get(k) else {
        return Some(());
    };
    let &[block] = module.region(region).blocks.as_slice() else {
        return None;
    };
    let ops: Vec<OpId> = module.block_ops(block).collect();
    let mut yielded: Vec<ValueId> = Vec::new();
    for inner in ops {
        if module.get_string(module.op(inner).name) == "type.yield" {
            yielded = module.op(inner).operands.iter().map(|u| u.value).collect();
            continue;
        }
        if module.get_string(module.op(inner).name) == "type.if" {
            splice_type_if(module, cp, inner, to)?;
            continue;
        }
        let new = copy_op(module, cp, inner, to, None)?;
        module.append_op(to, new);
    }
    let results: Vec<ValueId> = module.op(op).results.iter().map(|(v, _)| *v).collect();
    if results.len() != yielded.len() {
        cp.failed = true;
        return Some(());
    }
    for (result, value) in results.into_iter().zip(yielded) {
        cp.alias.insert(result, value);
    }
    Some(())
}

/// What `func` holds, as numbers: the ops in order, their names and attributes, the types of what
/// they define, and what they read as a position among the values defined so far, so two functions
/// that differ only in names and in the ids their values happen to have give the same list. The
/// function's own name is not in it.
fn fingerprint(module: &Module, ctx: &Context, func: OpId) -> Vec<u64> {
    let mut out: Vec<u64> = Vec::new();
    let mut values: AHashMap<ValueId, u64> = AHashMap::new();
    let mut blocks: AHashMap<BlockId, u64> = AHashMap::new();
    let sym = module.keys.sym_name;
    let function_type = module.keys.function_type;
    // the function's own signature
    if let Some(AttrValue::Dict(items, _)) = ctx.get_attr(module.op(func).attrs) {
        for (k, v) in items.iter().filter(|(k, _)| *k != sym) {
            out.push(k.value() as u64);
            if *k == function_type {
                out.push(v.value() as u64);
            }
        }
    }
    let mut stack: Vec<RegionId> = module.op(func).regions.to_vec();
    let mut order: Vec<RegionId> = Vec::new();
    while let Some(r) = stack.pop() {
        order.push(r);
        for &block in module.region(r).blocks.iter() {
            for op in module.block_ops(block) {
                stack.extend(module.op(op).regions.iter().copied());
            }
        }
    }
    // blocks and values get their positions first, in order, so a use before a definition still has one
    for &r in &order {
        for &block in &module.region(r).blocks {
            let n = blocks.len() as u64;
            blocks.insert(block, n);
            for &arg in &module.block(block).args {
                let n = values.len() as u64;
                values.insert(arg, n);
                out.push(module.value(arg).ty.value() as u64);
            }
            for op in module.block_ops(block) {
                for &(r, _) in module.op(op).results.iter() {
                    let n = values.len() as u64;
                    values.insert(r, n);
                }
            }
        }
    }
    for &r in &order {
        out.push(u64::MAX);
        for &block in &module.region(r).blocks {
            out.push(u64::MAX - 1);
            for op in module.block_ops(block) {
                let o = module.op(op);
                out.push(o.name.value() as u64);
                out.push(o.attrs.value() as u64);
                for u in &o.operands {
                    out.push(values.get(&u.value).copied().unwrap_or(u64::MAX - 2));
                }
                out.push(u64::MAX - 3);
                for (v, _) in o.results.iter() {
                    out.push(module.value(*v).ty.value() as u64);
                }
                for s in &o.successors {
                    out.push(blocks.get(&s.block).copied().unwrap_or(u64::MAX - 4));
                    for u in &s.args {
                        out.push(values.get(&u.value).copied().unwrap_or(u64::MAX - 2));
                    }
                }
            }
        }
    }
    out
}

/// Makes `call` call `instance`: the symbol it names, and no generic arguments.
fn point_call_at(
    ed: &mut crate::parser::pass::Editor<'_>,
    ctx: &Context,
    call: OpId,
    instance: OpId,
) {
    let module = ed.module();
    let key = module.keys.callee;
    let instance_name: IdentifierId = module.op(instance).sym_name;
    let new = match ctx.get_attr(module.op(call).attrs) {
        Some(AttrValue::Dict(items, _)) => items
            .iter()
            .find(|(k, _)| *k == key)
            .and_then(|(_, v)| ctx.get_attr(*v))
            .and_then(|v| match v {
                AttrValue::SymbolRef(path, span) => {
                    let mut path = path.clone();
                    if let Some(last) = path.last_mut() {
                        *last = instance_name;
                    }
                    Some(AttrValue::SymbolRef(path, *span))
                }
                _ => None,
            }),
        _ => None,
    };
    if let Some(new) = new {
        let attr = ctx.intern_attr(new);
        ed.set_attr(ctx, call, "callee", attr);
        ed.remove_attr(ctx, call, "bindings");
    }
}

fn _types(_: TypeId, _: TokenSpanIndex) {}
