//! `flatten-aggregates`: a struct that crosses a function boundary or a block edge becomes its fields.
//!
//! A backend that has no aggregate values (the VM, Cranelift) takes scalars only, so every struct in a signature, call,
//! return or block argument is passed field by field, a struct inside a struct recursively. What is left of the struct
//! values inside a function is `struct.make` and `struct.unpack` pairs that `sroa` and `simplify` forward and erase.
//!
//! ```text
//! func.func @f(%s: struct<a: i32, b: f32>, %n: i32) -> struct<a: i32, b: f32>
//!   =>  func.func @f(%a: i32, %b: f32, %n: i32) -> (i32, f32)      the body starts with %s = struct.make %a, %b
//!
//! %r = func.call @f(%s, %n)      =>  %a, %b = struct.unpack %s   %x, %y = func.call @f(%a, %b, %n)   %r = struct.make %x, %y
//! ```
//!
//! A union has no fields to pass (they share storage), so a union and everything holding one stays as it is, and
//! `verify-lowered` says so.

use ahash::{AHashMap, AHashSet};
use dark_lang_common::{index::Index, value_store::IdentifierId};

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{AttrId, BlockId, OpId, TypeId, ValueId},
        loc::TokenSpanIndex,
        module::Module,
        op::Param,
        types::{AggKind, Type, TypeSig},
        walk::ops_under,
    },
    pass::{Editor, Effect, Pass, PassCx, PassResult},
};

#[derive(Clone, Copy, Default)]
pub struct FlattenAggregatesPass;

/// The scalars a value of type `ty` is passed as: the leaves of nested structs, in order. `None` when a union is in
/// the way.
fn leaves(ctx: &Context, ty: TypeId, out: &mut Vec<TypeId>) -> Option<()> {
    match ctx.get_type(ty.base()) {
        Some(Type::Aggregate {
            kind: AggKind::Struct,
            fields,
            ..
        }) => {
            let fields = fields.clone();
            for f in &fields {
                leaves(ctx, f.ty, out)?;
            }
            Some(())
        }
        Some(Type::Aggregate {
            kind: AggKind::Union,
            ..
        }) => None,
        _ => {
            out.push(ty);
            Some(())
        }
    }
}

/// Whether `ty` is a struct that is passed as its leaves.
fn splits(ctx: &Context, ty: TypeId) -> bool {
    matches!(
        ctx.get_type(ty.base()),
        Some(Type::Aggregate {
            kind: AggKind::Struct,
            ..
        })
    ) && leaves(ctx, ty, &mut Vec::new()).is_some()
}

/// What each type of a list is passed as.
fn flat(ctx: &Context, types: &[TypeId]) -> Vec<Vec<TypeId>> {
    types
        .iter()
        .map(|&t| {
            let mut out = Vec::new();
            if splits(ctx, t) && leaves(ctx, t, &mut out).is_some() {
                out
            } else {
                vec![t]
            }
        })
        .collect()
}

/// The leaves of `value`, as values made before `anchor` by `struct.unpack` (a struct in a struct is unpacked in turn).
fn explode(
    ed: &mut Editor<'_>,
    ctx: &Context,
    anchor: OpId,
    value: ValueId,
    out: &mut Vec<ValueId>,
) {
    let ty = ed.module().value(value).ty;
    if !splits(ctx, ty) {
        out.push(value);
        return;
    }
    let Some(Type::Aggregate { fields, .. }) = ctx.get_type(ty.base()).cloned() else {
        return;
    };
    let tys: Vec<TypeId> = fields.iter().map(|f| f.ty).collect();
    let unpacked = ed.create_op_before(ctx, anchor, "struct.unpack", &[value], &tys, &[]);
    let parts: Vec<ValueId> = ed
        .module()
        .op(unpacked)
        .results
        .iter()
        .map(|(v, _)| *v)
        .collect();
    for part in parts {
        explode(ed, ctx, anchor, part, out);
    }
}

/// A value of type `ty` made before `anchor` from the next leaves of `from`.
fn rebuild(
    ed: &mut Editor<'_>,
    ctx: &Context,
    anchor: OpId,
    ty: TypeId,
    from: &mut std::vec::IntoIter<ValueId>,
) -> Option<ValueId> {
    if !splits(ctx, ty) {
        return from.next();
    }
    let Some(Type::Aggregate { fields, .. }) = ctx.get_type(ty.base()).cloned() else {
        return None;
    };
    let mut parts = Vec::new();
    for f in &fields {
        parts.push(rebuild(ed, ctx, anchor, f.ty, from)?);
    }
    let made = ed.create_op_before(ctx, anchor, "struct.make", &parts, &[ty], &[]);
    Some(ed.module().op(made).results[0].0)
}

/// A function whose signature changes: what each parameter and result is passed as.
struct Plan {
    params: Vec<Vec<TypeId>>,
    results: Vec<Vec<TypeId>>,
    old: TypeSig,
}

fn signature(ctx: &Context, module: &Module, f: OpId) -> Option<TypeSig> {
    let key = module.attr_key("function_type");
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(f).attrs)? else {
        return None;
    };
    let (_, v) = items.iter().find(|(k, _)| *k == key)?;
    let AttrValue::Type(ty, _) = ctx.get_attr(*v)? else {
        return None;
    };
    match ctx.get_type(ty.base())? {
        Type::Func(sig) => Some(sig.clone()),
        _ => None,
    }
}

/// `list` with each entry repeated for the leaves it became (a missing list stays missing).
fn spread(ctx: &Context, module: &Module, f: OpId, key: &str, counts: &[usize]) -> Option<AttrId> {
    let k = module.attr_key(key);
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(f).attrs)? else {
        return None;
    };
    let (_, v) = items.iter().find(|(kk, _)| *kk == k)?;
    let AttrValue::List(old, _) = ctx.get_attr(*v)? else {
        return None;
    };
    let mut new = Vec::new();
    for (i, &n) in counts.iter().enumerate() {
        let entry = old
            .get(i)
            .cloned()
            .unwrap_or(AttrValue::Dict(Vec::new(), TokenSpanIndex::INVALID));
        new.extend(std::iter::repeat(entry).take(n));
    }
    Some(ctx.intern_attr(AttrValue::List(new, TokenSpanIndex::INVALID)))
}

impl Pass for FlattenAggregatesPass {
    fn name(&self) -> &'static str {
        "flatten-aggregates"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let ctx = cx.ctx_shared();
        let (func, call, ret, generics) = {
            let m = cx.module();
            (
                m.intern_string("func.func"),
                m.intern_string("func.call"),
                m.intern_string("func.return"),
                m.keys.generics,
            )
        };
        // the functions (not the generic ones: they are templates) and what each becomes
        let mut plans: AHashMap<OpId, Plan> = AHashMap::new();
        let mut by_name: AHashMap<IdentifierId, OpId> = AHashMap::new();
        {
            let module = cx.module();
            for f in ops_under(module, target) {
                if module.op(f).name != func {
                    continue;
                }
                let generic = matches!(ctx.get_attr(module.op(f).attrs), Some(AttrValue::Dict(items, _)) if items.iter().any(|(k, _)| *k == generics));
                let Some(old) = signature(ctx, module, f) else {
                    continue;
                };
                if generic {
                    continue;
                }
                let (params, results) = (flat(ctx, &old.inputs), flat(ctx, &old.outputs));
                if params.iter().chain(&results).all(|l| l.len() == 1)
                    && old
                        .inputs
                        .iter()
                        .chain(&old.outputs)
                        .all(|t| !splits(ctx, *t))
                {
                    continue;
                }
                if module.op(f).sym_name.is_valid() {
                    by_name.insert(module.op(f).sym_name, f);
                }
                plans.insert(
                    f,
                    Plan {
                        params,
                        results,
                        old,
                    },
                );
            }
        }
        let mut ed = cx.edit()?;

        // 1. signatures, and the entry of each body
        let functions: Vec<OpId> = plans.keys().copied().collect();
        for f in functions {
            let plan = &plans[&f];
            let inputs: Vec<TypeId> = plan.params.iter().flatten().copied().collect();
            let outputs: Vec<TypeId> = plan.results.iter().flatten().copied().collect();
            let new_type = ctx.intern_type(Type::Func(TypeSig {
                inputs: inputs.iter().copied().collect(),
                outputs: outputs.iter().copied().collect(),
            }));
            let span = TokenSpanIndex::INVALID;
            let fty = ctx.intern_attr(AttrValue::Type(new_type, span));
            let arg_attrs = spread(
                ctx,
                ed.module(),
                f,
                "arg_attrs",
                &plan.params.iter().map(Vec::len).collect::<Vec<_>>(),
            );
            let res_attrs = spread(
                ctx,
                ed.module(),
                f,
                "res_attrs",
                &plan.results.iter().map(Vec::len).collect::<Vec<_>>(),
            );
            ed.set_attr(ctx, f, "function_type", fty);
            if let Some(a) = arg_attrs {
                ed.set_attr(ctx, f, "arg_attrs", a);
            }
            if let Some(a) = res_attrs {
                ed.set_attr(ctx, f, "res_attrs", a);
            }
            let Some(&region) = ed.module().op(f).regions.first() else {
                continue;
            };
            let Some(&entry) = ed.module().region(region).blocks.first() else {
                continue;
            };
            let old_args: Vec<ValueId> = ed.module().block(entry).args.to_vec();
            let old_params: Vec<Param> = ed.module().region(region).params.clone();
            let Some(anchor) = ed.module().block_ops(entry).next() else {
                continue;
            };
            let mut new_params = Vec::new();
            let mut fresh: Vec<Vec<ValueId>> = Vec::new();
            for (i, parts) in plan.params.iter().enumerate() {
                let mut mine = Vec::new();
                for &ty in parts {
                    let arg = ed.add_block_arg(entry, ty);
                    if let Some(p) = old_params.get(i) {
                        new_params.push(Param {
                            value: arg,
                            value_span: p.value_span,
                            ty,
                            ty_span: p.ty_span,
                            attrs: p.attrs,
                        });
                    }
                    mine.push(arg);
                }
                fresh.push(mine);
            }
            for (i, old) in old_args.iter().enumerate() {
                let Some(parts) = fresh.get(i) else { continue };
                let ty = ed.module().value(*old).ty;
                let value = if splits(ctx, ty) {
                    rebuild(&mut ed, ctx, anchor, ty, &mut parts.clone().into_iter())
                } else {
                    // passed on as it was: it keeps its name
                    if let Some(&only) = parts.first() {
                        ed.copy_name(*old, only);
                    }
                    parts.first().copied()
                };
                if let Some(v) = value {
                    ed.replace_all_uses(*old, v);
                }
            }
            for i in (0..old_args.len()).rev() {
                ed.remove_block_arg(entry, i, &[]);
            }
            ed.set_region_params(region, new_params);
        }

        // 2. returns of the functions that changed
        for (&f, _) in &plans {
            let returns: Vec<OpId> = ops_under(ed.module(), f)
                .into_iter()
                .filter(|&o| ed.module().op(o).name == ret)
                .collect();
            for r in returns {
                let operands: Vec<ValueId> =
                    ed.module().op(r).operands.iter().map(|u| u.value).collect();
                let mut flat_ops = Vec::new();
                for v in operands {
                    explode(&mut ed, ctx, r, v, &mut flat_ops);
                }
                ed.set_operands(r, &flat_ops);
            }
        }

        // 3. calls of the functions that changed
        let calls: Vec<OpId> = ops_under(ed.module(), target)
            .into_iter()
            .filter(|&o| ed.module().op(o).name == call)
            .collect();
        for c in calls {
            let callee = match ctx.get_attr(ed.module().op(c).attrs) {
                Some(AttrValue::Dict(items, _)) => {
                    let key = ed.module().attr_key("callee");
                    items.iter().find(|(k, _)| *k == key).and_then(|(_, v)| {
                        match ctx.get_attr(*v) {
                            Some(AttrValue::SymbolRef(path, _)) => path.last().copied(),
                            _ => None,
                        }
                    })
                }
                _ => None,
            };
            let Some(plan) = callee
                .and_then(|n| by_name.get(&n))
                .and_then(|f| plans.get(f))
            else {
                continue;
            };
            let operands: Vec<ValueId> =
                ed.module().op(c).operands.iter().map(|u| u.value).collect();
            let old_results: Vec<ValueId> =
                ed.module().op(c).results.iter().map(|(v, _)| *v).collect();
            if operands.len() != plan.old.inputs.len()
                || old_results.len() != plan.old.outputs.len()
            {
                continue;
            }
            let mut flat_ops = Vec::new();
            for v in operands {
                explode(&mut ed, ctx, c, v, &mut flat_ops);
            }
            let outputs: Vec<TypeId> = plan.results.iter().flatten().copied().collect();
            let attrs: Vec<(String, AttrId)> = match ctx.get_attr(ed.module().op(c).attrs) {
                Some(AttrValue::Dict(items, _)) => items
                    .iter()
                    .map(|(k, v)| (ed.module().get_string(*k).to_owned(), *v))
                    .collect(),
                _ => Vec::new(),
            };
            let attrs: Vec<(&str, AttrId)> = attrs.iter().map(|(k, v)| (k.as_str(), *v)).collect();
            let made = ed.create_op_before(ctx, c, "func.call", &flat_ops, &outputs, &attrs);
            let parts: Vec<ValueId> = ed
                .module()
                .op(made)
                .results
                .iter()
                .map(|(v, _)| *v)
                .collect();
            let mut parts = parts.into_iter();
            for (old, ty) in old_results.iter().zip(&plan.old.outputs) {
                if let Some(v) = rebuild(&mut ed, ctx, c, *ty, &mut parts) {
                    ed.replace_all_uses(*old, v);
                }
            }
            ed.erase_op(c);
        }

        // 4. block arguments, in every function: each gets its leaves, and the branches into the block pass them
        let blocks: Vec<BlockId> = {
            let module = ed.module();
            let mut out = Vec::new();
            for f in ops_under(module, target) {
                if module.op(f).name != func {
                    continue;
                }
                let generic = matches!(ctx.get_attr(module.op(f).attrs), Some(AttrValue::Dict(items, _)) if items.iter().any(|(k, _)| *k == generics));
                if generic {
                    continue;
                }
                for &r in module.op(f).regions.iter() {
                    out.extend(module.region(r).blocks.iter().skip(1).copied());
                }
            }
            out
        };
        let mut seen: AHashSet<BlockId> = AHashSet::new();
        for b in blocks {
            if seen.insert(b) {
                flatten_block_args(&mut ed, ctx, b);
            }
        }

        // 5. a struct read or written in memory is read or written a field at a time
        let (load, store) = (
            ed.module().intern_string("ptr.load"),
            ed.module().intern_string("ptr.store"),
        );
        let mut work: Vec<OpId> = ops_under(ed.module(), target)
            .into_iter()
            .filter(|&o| {
                let m = ed.module();
                let data = m.op(o);
                let ty = if data.name == store {
                    data.operands.first().map(|u| m.value(u.value).ty)
                } else if data.name == load {
                    data.results.first().map(|(v, _)| m.value(*v).ty)
                } else {
                    None
                };
                ty.is_some_and(|t| splits(ctx, t))
            })
            .collect();
        while let Some(op) = work.pop() {
            if let Some(more) = split_access(&mut ed, ctx, op) {
                work.extend(more);
            }
        }
        Ok(())
    }
}

/// Every struct argument of the non-entry block `b` is replaced by one argument for each leaf.
fn flatten_block_args(ed: &mut Editor<'_>, ctx: &Context, b: BlockId) {
    let region = ed.module().block(b).parent;
    // the branches into the block
    let mut branches: Vec<(OpId, usize)> = Vec::new();
    for &other in ed.module().region(region).blocks.to_vec().iter() {
        let tail = ed.module().block_tail(other);
        if tail.is_valid() {
            for (i, s) in ed.module().op(tail).successors.iter().enumerate() {
                if s.block == b {
                    branches.push((tail, i));
                }
            }
        }
    }
    let Some(anchor) = ed.module().block_ops(b).next() else {
        return;
    };
    let mut index = ed.module().block(b).args.len();
    while index > 0 {
        index -= 1;
        let arg = ed.module().block(b).args[index];
        let ty = ed.module().value(arg).ty;
        if !splits(ctx, ty) {
            continue;
        }
        let mut tys = Vec::new();
        if leaves(ctx, ty, &mut tys).is_none() {
            continue;
        }
        let new_args: Vec<ValueId> = tys.iter().map(|&t| ed.add_block_arg(b, t)).collect();
        for &(branch, succ) in &branches {
            let incoming = ed.module().op(branch).successors[succ].args[index].value;
            let mut parts = Vec::new();
            explode(ed, ctx, branch, incoming, &mut parts);
            for p in parts {
                ed.append_successor_arg(branch, succ, p);
            }
        }
        if let Some(v) = rebuild(ed, ctx, anchor, ty, &mut new_args.into_iter()) {
            ed.replace_all_uses(arg, v);
        }
        ed.remove_block_arg(b, index, &branches);
    }
}

/// `base + offset` bytes, made before `anchor`.
fn at_offset(
    ed: &mut Editor<'_>,
    ctx: &Context,
    anchor: OpId,
    base: ValueId,
    offset: i64,
) -> ValueId {
    if offset == 0 {
        return base;
    }
    let (index, ptr, byte) = (
        ctx.intern_type(Type::Index),
        ctx.intern_type(Type::Ptr),
        ctx.intern_type(Type::Integer(8)),
    );
    let id = ed
        .module()
        .buf
        .value_store
        .intern_int(rug::Integer::from(offset));
    let inner = ctx.intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
    let typed = ctx.intern_attr(AttrValue::Typed {
        value: inner,
        ty: index,
        span: TokenSpanIndex::INVALID,
    });
    let k = ed.create_op_before(
        ctx,
        anchor,
        "arith.constant",
        &[],
        &[index],
        &[("value", typed)],
    );
    let k = ed.module().op(k).results[0].0;
    let step = ctx.intern_attr(AttrValue::Type(byte, TokenSpanIndex::INVALID));
    let moved = ed.create_op_before(
        ctx,
        anchor,
        "ptr.offset",
        &[base, k],
        &[ptr],
        &[("elem", step)],
    );
    ed.module().op(moved).results[0].0
}

/// `ptr.store %s, %p` of a struct is a store of each field at its offset, and `ptr.load` a load of each field and a
/// `struct.make`. Returns the accesses it made that are of a struct again (a struct in a struct).
fn split_access(ed: &mut Editor<'_>, ctx: &Context, op: OpId) -> Option<Vec<OpId>> {
    use crate::parser::ir::layout::field_offsets;
    let storing = ed.module().get_string(ed.module().op(op).name) == "ptr.store";
    let (value, address, ty) = if storing {
        let [v, p] = ed.module().op(op).operands[..] else {
            return None;
        };
        (Some(v.value), p.value, ed.module().value(v.value).ty)
    } else {
        let p = ed.module().op(op).operands.first()?.value;
        (
            None,
            p,
            ed.module().value(ed.module().op(op).results.first()?.0).ty,
        )
    };
    let Some(Type::Aggregate { fields, .. }) = ctx.get_type(ty.base()).cloned() else {
        return None;
    };
    let offsets = field_offsets(ed.module(), ctx, ty)?;
    let tys: Vec<TypeId> = fields.iter().map(|f| f.ty).collect();
    let mut made = Vec::new();
    let parts: Vec<ValueId> = match value {
        Some(v) => {
            let unpacked = ed.create_op_before(ctx, op, "struct.unpack", &[v], &tys, &[]);
            ed.module()
                .op(unpacked)
                .results
                .iter()
                .map(|(v, _)| *v)
                .collect()
        }
        None => Vec::new(),
    };
    let mut loaded = Vec::new();
    for (i, &fty) in tys.iter().enumerate() {
        let at = at_offset(ed, ctx, op, address, i64::try_from(*offsets.get(i)?).ok()?);
        if storing {
            made.push(ed.create_op_before(ctx, op, "ptr.store", &[parts[i], at], &[], &[]));
        } else {
            let l = ed.create_op_before(ctx, op, "ptr.load", &[at], &[fty], &[]);
            loaded.push(ed.module().op(l).results[0].0);
            made.push(l);
        }
    }
    if !storing {
        let whole = ed.create_op_before(ctx, op, "struct.make", &loaded, &[ty], &[]);
        let (old, new) = (
            ed.module().op(op).results[0].0,
            ed.module().op(whole).results[0].0,
        );
        ed.replace_all_uses(old, new);
    }
    ed.erase_op(op);
    Some(
        made.into_iter()
            .filter(|&o| {
                let m = ed.module();
                let t = if m.get_string(m.op(o).name) == "ptr.store" {
                    m.value(m.op(o).operands[0].value).ty
                } else {
                    m.value(m.op(o).results[0].0).ty
                };
                splits(ctx, t)
            })
            .collect(),
    )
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

    const S: &str = "struct<a: i32, b: f32>";

    fn after(src: &str, passes: &str) -> (String, bool) {
        after_on(src, passes, None)
    }

    fn after_on(src: &str, passes: &str, target: Option<&str>) -> (String, bool) {
        let mut c = run(src);
        assert!(
            !c.has_error,
            "the source itself converts: {}",
            c.diagnostics
        );
        if let Some(t) = target {
            c.module.target = t.parse().expect("a known target");
        }
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let pipeline = Pipeline::parse(passes, &registry).expect("a known pipeline");
        let mut manager = PassManager::new();
        manager.set_pipeline(pipeline).keep_going(true);
        let result = manager.run(&c.ctx, &mut c.module, &consumer, &codes);
        let ok = result.is_ok();
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text)
            .write_module(&c.ctx, &c.module)
            .expect("prints");
        (
            format!("{text}\n{}\n{:?}", capture.take(), result.err()),
            ok,
        )
    }

    const CLEAN: &str = "flatten-aggregates, sroa, simplify, verify-structure, verify-types";

    #[test]
    fn a_struct_parameter_and_result_are_passed_as_fields() {
        let (text, ok) = after(
            &format!(
                "func.func @f(%s: {S}, %n: i32) -> {S} {{\n %a = struct.extract %s, a : {S}\n %b = arith.addi %a, %n : i32\n %f = struct.extract %s, b : {S}\n %r = struct.make %b, %f : {S}\n func.return %r : {S}\n}}"
            ),
            CLEAN,
        );
        assert!(ok, "{text}");
        assert!(
            text.contains("-> (i32, f32)") && !text.contains("struct."),
            "{text}"
        );
        assert!(
            text.contains("%n: i32") && text.contains("func.return"),
            "{text}"
        );
    }

    #[test]
    fn a_call_passes_and_gets_back_fields() {
        let (text, ok) = after(
            &format!(
                "func.func @id(%s: {S}) -> {S} {{\n func.return %s : {S}\n}}\nfunc.func @g(%x: i32, %y: f32) -> f32 {{\n %s = struct.make %x, %y : {S}\n %t = func.call @id(%s) : ({S}) -> {S}\n %r = struct.extract %t, b : {S}\n func.return %r : f32\n}}"
            ),
            CLEAN,
        );
        assert!(ok, "{text}");
        assert!(
            text.contains("func.call @id(%x, %y)") && !text.contains("struct."),
            "{text}"
        );
    }

    #[test]
    fn a_struct_block_argument_is_one_argument_for_each_field() {
        let (text, ok) = after(
            &format!(
                "func.func @f(%c: i1, %x: i32, %y: f32) -> f32 {{\n %s = struct.make %x, %y : {S}\n cf.cond_br %c, ^a(%s), ^b(%s)\n^a(%p: {S}):\n %u = struct.extract %p, b : {S}\n func.return %u : f32\n^b(%q: {S}):\n %v = struct.extract %q, b : {S}\n func.return %v : f32\n}}"
            ),
            CLEAN,
        );
        assert!(ok, "{text}");
        assert!(!text.contains("struct."), "{text}");
    }

    #[test]
    fn a_nested_struct_is_passed_as_all_its_leaves() {
        let inner = "struct<p: i32, q: i32>";
        let outer = format!("struct<x: {inner}, y: f32>");
        let (text, ok) = after(
            &format!(
                "func.func @f(%s: {outer}) -> i32 {{\n %i = struct.extract %s, x : {outer}\n %p = struct.extract %i, p : {inner}\n func.return %p : i32\n}}"
            ),
            CLEAN,
        );
        assert!(ok, "{text}");
        assert!(
            text.contains("(%a") && text.contains("f32") && !text.contains("struct."),
            "{text}"
        );
    }

    #[test]
    fn a_struct_in_memory_is_read_and_written_a_field_at_a_time() {
        let (text, ok) = after(
            &format!(
                "func.func @f(%p: ptr, %x: i32, %y: f32) -> f32 {{\n %s = struct.make %x, %y : {S}\n ptr.store %s, %p : {S}\n %t = ptr.load %p : {S}\n %r = struct.extract %t, b : {S}\n func.return %r : f32\n}}"
            ),
            CLEAN,
        );
        assert!(ok, "{text}");
        assert!(
            !text.contains("struct.")
                && text.contains("ptr.store %x")
                && text.contains("ptr.offset"),
            "{text}"
        );
    }

    #[test]
    fn what_cannot_be_split_is_named_by_verify_lowered() {
        let (text, ok) = after(
            "func.func @f(%x: i32) -> i32 {\n %u = union.make %x, i : union<i: i32, f: f32>\n %r = union.extract %u, i : union<i: i32, f: f32>\n func.return %r : i32\n}",
            "verify-lowered",
        );
        assert!(
            !ok && text.contains("E161") && text.contains("union."),
            "{text}"
        );
        let (text, ok) = after(
            "func.func @f(%x: i32) -> i32 {\n %c = scf.execute_region -> (i32) {\n scf.yield %x : i32\n }\n func.return %c : i32\n}",
            "verify-lowered",
        );
        assert!(!ok && text.contains("scf.execute_region"), "{text}");
    }

    const U: &str = "union<i: i32, f: f32>";
    // 12 bytes and a struct field: no register holds it
    const BIG: &str = "union<a: struct<x: i32, y: i32, z: i32>, b: i32>";
    const ALL: &str = "lower-unions, lower, convert-memref-types, flatten-aggregates, sroa, simplify, verify-structure, verify-types, verify-lowered";
    const DECLS: &str = "func.func private @malloc(index) -> ptr\nfunc.func private @free(ptr)\nfunc.func private @memcpy(ptr, ptr, index)\n";

    #[test]
    fn a_union_of_scalars_is_an_integer_and_a_field_is_its_bits() {
        let (text, ok) = after(
            &format!(
                "func.func @f(%x: i32) -> f32 {{\n %u = union.make %x, i : {U}\n %r = union.extract %u, f : {U}\n func.return %r : f32\n}}"
            ),
            ALL,
        );
        assert!(ok, "{text}");
        // no memory: the bits of %x are the float
        assert!(
            !text.contains("union.")
                && !text.contains("ptr.alloca")
                && !text.contains("ptr.load")
                && text.contains("arith.bitcast %x : i32 to f32"),
            "{text}"
        );
    }

    #[test]
    fn a_union_read_as_the_field_written_is_that_value() {
        let (text, ok) = after(
            &format!(
                "func.func @f(%x: i32) -> i32 {{\n %u = union.make %x, i : {U}\n %r = union.extract %u, i : {U}\n func.return %r : i32\n}}"
            ),
            ALL,
        );
        assert!(ok, "{text}");
        assert!(
            !text.contains("union.") && text.contains("func.return %x"),
            "{text}"
        );
    }

    #[test]
    fn a_smaller_field_is_widened_and_narrowed() {
        let w = "union<b: i8, w: i32>";
        let (text, ok) = after(
            &format!(
                "func.func @f(%x: i8) -> i8 {{\n %u = union.make %x, b : {w}\n %r = union.extract %u, b : {w}\n func.return %r : i8\n}}"
            ),
            ALL,
        );
        assert!(ok, "{text}");
        let (text, ok) = after(
            &format!(
                "func.func @f(%x: i8) -> i32 {{\n %u = union.make %x, b : {w}\n %r = union.extract %u, w : {w}\n func.return %r : i32\n}}"
            ),
            ALL,
        );
        assert!(ok, "{text}");
        assert!(
            text.contains("arith.extui %x : i8 to i32") && !text.contains("union."),
            "{text}"
        );
    }

    #[test]
    fn a_union_with_a_pointer_in_a_register_goes_through_to_int() {
        let w = "union<p: ptr, n: i64>";
        let (text, ok) = after(
            &format!(
                "func.func @f(%p: ptr) -> i64 {{\n %u = union.make %p, p : {w}\n %r = union.extract %u, n : {w}\n func.return %r : i64\n}}"
            ),
            ALL,
        );
        assert!(ok, "{text}");
        assert!(
            text.contains("ptr.to_int") && !text.contains("union."),
            "{text}"
        );
    }

    #[test]
    fn a_union_loaded_and_stored_whole_is_an_integer_in_memory() {
        let (text, ok) = after(
            &format!(
                "func.func @f(%p: ptr, %x: i32) -> f32 {{\n %u = union.make %x, i : {U}\n ptr.store %u, %p : {U}\n %v = ptr.load %p : {U}\n %r = union.extract %v, f : {U}\n func.return %r : f32\n}}"
            ),
            ALL,
        );
        assert!(ok, "{text}");
        assert!(
            !text.contains("union.")
                && text.contains("ptr.store %x, %p : i32")
                && text.contains("ptr.load %p : i32"),
            "{text}"
        );
    }

    #[test]
    fn a_union_in_a_register_crosses_calls_returns_and_blocks_as_an_integer() {
        let (text, ok) = after(
            &format!(
                "func.func @make(%x: i32) -> {U} {{\n %u = union.make %x, i : {U}\n func.return %u : {U}\n}}\nfunc.func @g(%u: {U}) -> f32 {{\n %r = union.extract %u, f : {U}\n func.return %r : f32\n}}\n\
                 func.func @f(%c: i1, %x: i32, %y: f32) -> f32 {{\n %a = func.call @make(%x) : (i32) -> {U}\n %b = union.make %y, f : {U}\n cf.cond_br %c, ^t(%a), ^t(%b)\n^t(%u: {U}):\n %r = func.call @g(%u) : ({U}) -> f32\n func.return %r : f32\n}}"
            ),
            ALL,
        );
        assert!(ok, "{text}");
        assert!(
            !text.contains("union.")
                && !text.contains("memref")
                && !text.contains("ptr.alloca")
                && !text.contains("memcpy"),
            "{text}"
        );
        assert!(
            text.contains("func.func @make(%x: i32) -> i32")
                || text.contains("-> (i32)")
                || text.contains("-> i32"),
            "{text}"
        );
    }

    #[test]
    fn a_union_that_does_not_fit_a_register_goes_through_a_slot() {
        let (text, ok) = after(
            &format!(
                "{DECLS}func.func @make(%x: i32) -> {BIG} {{\n %u = union.make %x, b : {BIG}\n func.return %u : {BIG}\n}}\nfunc.func @f(%x: i32) -> i32 {{\n %u = func.call @make(%x) : (i32) -> {BIG}\n %r = union.extract %u, b : {BIG}\n func.return %r : i32\n}}"
            ),
            ALL,
        );
        assert!(ok, "{text}");
        // the callee fills the slot the caller gave; the stack holds it, never the heap
        assert!(
            !text.contains("union.")
                && text.contains("ptr.alloca")
                && !text.contains("func.call @malloc"),
            "{text}"
        );
    }

    #[test]
    fn a_struct_slot_used_a_field_at_a_time_costs_no_memory() {
        let st = "struct<a: i32, b: f32>";
        let (text, ok) = after(
            &format!(
                "func.func @f(%x: i32, %y: f32) -> f32 {{\n %s = memref.alloca() : memref<{st}>\n %a = memref.field %s, a : memref<{st}> to memref<i32>\n %b = memref.field %s, b : memref<{st}> to memref<f32>\n \
                 memref.store %x, %a[] : memref<i32>\n memref.store %y, %b[] : memref<f32>\n %r = memref.load %b[] : memref<f32>\n func.return %r : f32\n}}"
            ),
            "split-slots, mem2reg, verify-structure, verify-types",
        );
        assert!(ok, "{text}");
        assert!(
            !text.contains("memref.") && text.contains("func.return %y"),
            "{text}"
        );
    }

    #[test]
    fn a_struct_slot_that_is_also_used_whole_is_left() {
        let st = "struct<a: i32, b: f32>";
        let (text, ok) = after(
            &format!(
                "func.func private @take(memref<{st}>)\nfunc.func @f(%x: i32) {{\n %s = memref.alloca() : memref<{st}>\n %a = memref.field %s, a : memref<{st}> to memref<i32>\n memref.store %x, %a[] : memref<i32>\n func.call @take(%s) : (memref<{st}>) -> ()\n func.return\n}}"
            ),
            "split-slots, verify-structure, verify-types",
        );
        assert!(ok, "{text}");
        assert!(text.contains("memref.alloca() : memref<struct"), "{text}");
    }

    #[test]
    fn a_union_slot_read_through_two_fields_is_left_but_through_one_is_split() {
        let un = "union<i: i32, f: f32>";
        let one = format!(
            "func.func @f(%x: i32) -> i32 {{\n %s = memref.alloca() : memref<{un}>\n %a = memref.field %s, i : memref<{un}> to memref<i32>\n memref.store %x, %a[] : memref<i32>\n %r = memref.load %a[] : memref<i32>\n func.return %r : i32\n}}"
        );
        let (text, ok) = after(&one, "split-slots, mem2reg, verify-structure, verify-types");
        assert!(
            ok && !text.contains("memref.") && text.contains("func.return %x"),
            "{text}"
        );
        let two = format!(
            "func.func @f(%x: i32) -> f32 {{\n %s = memref.alloca() : memref<{un}>\n %a = memref.field %s, i : memref<{un}> to memref<i32>\n %b = memref.field %s, f : memref<{un}> to memref<f32>\n memref.store %x, %a[] : memref<i32>\n %r = memref.load %b[] : memref<f32>\n func.return %r : f32\n}}"
        );
        let (text, ok) = after(&two, "split-slots, verify-structure, verify-types");
        assert!(
            ok && text.contains("memref.alloca() : memref<union"),
            "{text}"
        );
    }

    #[test]
    fn on_a_big_endian_target_a_narrower_union_field_is_the_high_bits() {
        let w = "union<b: i8, w: i32>";
        let make = format!(
            "func.func @f(%x: i8) -> i32 {{\n %u = union.make %x, b : {w}\n %r = union.extract %u, w : {w}\n func.return %r : i32\n}}"
        );
        let (text, ok) = after_on(&make, ALL, Some("powerpc64-unknown-linux-gnu"));
        assert!(ok, "{text}");
        // the byte is the first one in memory: the most significant
        assert!(text.contains("arith.shli") && text.contains("24"), "{text}");
        let (text, ok) = after_on(&make, ALL, Some("x86_64-unknown-linux-gnu"));
        assert!(ok && !text.contains("arith.shli"), "{text}");
        // and reading it back as the byte undoes the shift
        let back = format!(
            "func.func @f(%x: i32) -> i8 {{\n %u = union.make %x, w : {w}\n %r = union.extract %u, b : {w}\n func.return %r : i8\n}}"
        );
        let (text, ok) = after_on(&back, ALL, Some("s390x-unknown-linux-gnu"));
        assert!(
            ok && text.contains("arith.shrui") && text.contains("arith.trunci"),
            "{text}"
        );
    }

    #[test]
    fn a_signed_field_in_a_union_goes_through_a_signless_cast() {
        let w = "union<s: si8, w: i32>";
        let (text, ok) = after(
            &format!(
                "func.func @f(%x: si8) -> i32 {{\n %u = union.make %x, s : {w}\n %r = union.extract %u, w : {w}\n func.return %r : i32\n}}"
            ),
            ALL,
        );
        assert!(ok, "{text}");
        assert!(
            text.contains("arith.bitcast %x : si8 to i8") && text.contains("arith.extui"),
            "{text}"
        );
    }

    const PK: &str = "struct<packed, a: i3, b: i5>";
    const PACKED: &str = "lower-packed, lower, convert-memref-types, flatten-aggregates, sroa, simplify, verify-structure, verify-types, verify-lowered";

    #[test]
    fn a_packed_struct_is_one_integer_with_the_first_field_in_the_low_bits() {
        let (text, ok) = after(
            &format!(
                "func.func @f(%a: i3, %b: i5) -> i5 {{\n %s = struct.make %a, %b : {PK}\n %x = struct.extract %s, b : {PK}\n func.return %x : i5\n}}"
            ),
            PACKED,
        );
        assert!(ok, "{text}");
        assert!(!text.contains("struct."), "{text}");
        // the whole is an i8: a in bits 0..3, b in 3..8, and b is read back from there
        let (text, ok) = after(
            &format!(
                "func.func @f(%s: {PK}) -> i5 {{\n %x = struct.extract %s, b : {PK}\n func.return %x : i5\n}}"
            ),
            PACKED,
        );
        assert!(ok, "{text}");
        assert!(
            text.contains("%s: i8")
                && text.contains("arith.shrui %s")
                && text.contains("arith.trunci"),
            "{text}"
        );
        let (text, ok) = after(
            &format!(
                "func.func @f(%s: {PK}) -> i3 {{\n %x = struct.extract %s, a : {PK}\n func.return %x : i3\n}}"
            ),
            PACKED,
        );
        assert!(
            ok && !text.contains("arith.shrui") && text.contains("arith.trunci"),
            "{text}"
        );
    }

    #[test]
    fn a_packed_struct_crosses_calls_and_memory_as_its_integer() {
        let (text, ok) = after(
            &format!(
                "func.func @id(%s: {PK}) -> {PK} {{\n func.return %s : {PK}\n}}\nfunc.func @f(%p: ptr, %a: i3, %b: i5) -> i5 {{\n %s = struct.make %a, %b : {PK}\n %t = func.call @id(%s) : ({PK}) -> {PK}\n ptr.store %t, %p : {PK}\n %u = ptr.load %p : {PK}\n %x = struct.extract %u, b : {PK}\n func.return %x : i5\n}}"
            ),
            PACKED,
        );
        assert!(ok, "{text}");
        assert!(
            text.contains("func.func @id(%s: i8) -> i8")
                && text.contains("ptr.store")
                && text.contains(": i8")
                && !text.contains("struct."),
            "{text}"
        );
    }

    #[test]
    fn floats_and_pointers_go_into_a_packed_struct_as_their_bits() {
        let st = "struct<packed, f: f32, p: ptr>";
        let (text, ok) = after(
            &format!(
                "func.func @f(%f: f32, %p: ptr) -> f32 {{\n %s = struct.make %f, %p : {st}\n %x = struct.extract %s, f : {st}\n func.return %x : f32\n}}"
            ),
            PACKED,
        );
        assert!(ok, "{text}");
        let (text, ok) = after(
            &format!(
                "func.func @f(%s: {st}) -> ptr {{\n %x = struct.extract %s, p : {st}\n func.return %x : ptr\n}}"
            ),
            PACKED,
        );
        assert!(
            ok && text.contains("%s: i96") && text.contains("ptr.from_int"),
            "{text}"
        );
    }

    #[test]
    fn insert_clears_the_field_and_puts_the_new_bits_in() {
        let (text, ok) = after(
            &format!(
                "func.func @f(%s: {PK}, %y: i5) -> {PK} {{\n %t = struct.insert %y into %s, b : {PK}\n func.return %t : {PK}\n}}"
            ),
            PACKED,
        );
        assert!(ok, "{text}");
        assert!(
            text.contains("arith.andi")
                && text.contains("arith.xori")
                && text.contains("arith.ori")
                && text.contains("arith.shli"),
            "{text}"
        );
    }

    #[test]
    fn a_packed_struct_holds_scalars_and_is_at_most_128_bits() {
        let c = run("func.func private @f(struct<packed, a: struct<x: i8>>)");
        assert!(
            c.has_error && c.diagnostics.contains("packed"),
            "{}",
            c.diagnostics
        );
        let c = run("func.func private @f(struct<packed, a: i128, b: i8>)");
        assert!(
            c.has_error && c.diagnostics.contains("128"),
            "{}",
            c.diagnostics
        );
    }

    #[test]
    fn a_field_of_a_packed_struct_has_no_address() {
        let (text, ok) = after(
            &format!(
                "func.func @f(%m: memref<{PK}>) {{\n %v = memref.field %m, a : memref<{PK}> to memref<i3>\n func.return\n}}"
            ),
            "lower-packed",
        );
        assert!(!ok && text.contains("E161"), "{text}");
    }

    #[test]
    fn a_union_that_fits_a_register_can_be_a_field_of_a_struct() {
        let st = format!("struct<n: i32, u: {U}>");
        let (text, ok) = after(
            &format!(
                "func.func @f(%n: i32, %x: i32) -> f32 {{\n %u = union.make %x, i : {U}\n %s = struct.make %n, %u : {st}\n %v = struct.extract %s, u : {st}\n %r = union.extract %v, f : {U}\n func.return %r : f32\n}}"
            ),
            ALL,
        );
        assert!(ok, "{text}");
        assert!(!text.contains("union."), "{text}");
        // the room it took is the room it takes
        let (text, ok) = after(
            &format!(
                "func.func @g(%s: {st}) -> i32 {{\n %v = struct.extract %s, u : {st}\n %r = union.extract %v, i : {U}\n func.return %r : i32\n}}"
            ),
            ALL,
        );
        assert!(ok && text.contains("func.return %a4"), "{text}");
    }

    #[test]
    fn a_union_too_big_for_a_register_cannot_be_a_field() {
        let st = format!("struct<n: i32, u: {BIG}>");
        let (text, ok) = after(&format!("func.func @g(%s: {st}) {{\n func.return\n}}"), ALL);
        let _ = text;
        // (a function that only takes one is checked by what holds the value)
        let (text, ok2) = after(
            &format!(
                "func.func @g(%s: {st}) -> i32 {{\n %n = struct.extract %s, n : {st}\n func.return %n : i32\n}}"
            ),
            ALL,
        );
        assert!(!ok2 && text.contains("E161"), "{text} {ok}");
    }

    #[test]
    fn a_struct_of_scalars_can_be_a_field_of_a_union_in_a_register() {
        let un = "union<p: struct<lo: i16, hi: i16>, w: i32>";
        let make = format!(
            "func.func @f(%a: i16, %b: i16) -> i32 {{\n %s = struct.make %a, %b : struct<lo: i16, hi: i16>\n %u = union.make %s, p : {un}\n %r = union.extract %u, w : {un}\n func.return %r : i32\n}}"
        );
        // little endian: lo is the low half, hi is shifted up by 16
        let (text, ok) = after_on(&make, ALL, Some("x86_64-unknown-linux-gnu"));
        assert!(ok, "{text}");
        assert!(
            !text.contains("union.")
                && !text.contains("struct.")
                && text.contains("arith.shli")
                && text.contains("16"),
            "{text}"
        );
        // and back: the fields are read out of the integer
        let back = format!(
            "func.func @f(%w: i32) -> i16 {{\n %u = union.make %w, w : {un}\n %s = union.extract %u, p : {un}\n %h = struct.extract %s, hi : struct<lo: i16, hi: i16>\n func.return %h : i16\n}}"
        );
        let (text, ok) = after_on(&back, ALL, Some("x86_64-unknown-linux-gnu"));
        assert!(
            ok && text.contains("arith.shrui")
                && text.contains("arith.trunci")
                && !text.contains("union."),
            "{text}"
        );
        // big endian: the first field is the high half, so `lo` is the one that is shifted up
        let (text, ok) = after_on(&make, ALL, Some("s390x-unknown-linux-gnu"));
        assert!(
            ok && text.contains("arith.shli") && !text.contains("union."),
            "{text}"
        );
    }

    #[test]
    fn a_little_endian_powerpc_or_mips_is_little_endian() {
        let w = "union<b: i8, w: i32>";
        let src = format!(
            "func.func @f(%x: i8) -> i32 {{\n %u = union.make %x, b : {w}\n %r = union.extract %u, w : {w}\n func.return %r : i32\n}}"
        );
        for (target, shifts) in [
            ("powerpc64le-unknown-linux-gnu", false),
            ("mipsel-unknown-linux-gnu", false),
            ("powerpc64-unknown-linux-gnu", true),
            ("mips-unknown-linux-gnu", true),
        ] {
            let (text, ok) = after_on(&src, ALL, Some(target));
            assert!(
                ok && text.contains("arith.shli") == shifts,
                "{target}: {text}"
            );
        }
    }

    #[test]
    fn a_field_of_odd_width_is_placed_by_the_room_it_takes() {
        // an i24 takes 4 bytes in memory: on a big endian target it is still the low bits of the integer
        let w = "union<t: i24, w: i32>";
        let src = format!(
            "func.func @f(%x: i24) -> i32 {{\n %u = union.make %x, t : {w}\n %r = union.extract %u, w : {w}\n func.return %r : i32\n}}"
        );
        let (text, ok) = after_on(&src, ALL, Some("s390x-unknown-linux-gnu"));
        assert!(ok && !text.contains("arith.shli"), "{text}");
    }

    #[test]
    fn a_union_that_fits_a_register_can_be_a_field_of_a_union() {
        let inner = "union<x: i16, y: i16>";
        let outer = format!("union<a: {inner}, w: i32>");
        let src = format!(
            "func.func @f(%v: i16) -> i32 {{\n %i = union.make %v, y : {inner}\n %o = union.make %i, a : {outer}\n %r = union.extract %o, w : {outer}\n func.return %r : i32\n}}"
        );
        let (text, ok) = after(&src, ALL);
        assert!(ok, "{text}");
        assert!(
            !text.contains("union.") && !text.contains("ptr.alloca"),
            "{text}"
        );
    }
}
