//! `bufferize`: tensors become memrefs.
//!
//! A tensor is a value: it has no address and nobody owns it. A `memref` is a buffer that has an owner, so
//! turning one into the other is where ownership starts. This pass gives every tensor the `memref` of its shape
//! and rewrites the `tensor` ops to `memref` ops. The buffers it makes are owned and not freed here: the
//! `ownership` pass that follows drops them at their last use.
//!
//! ```text
//! %t = tensor.empty(%n) : tensor<?xf32>          %t = memref.alloc(%n) : memref<?xf32>
//! %v = tensor.extract %t[%i] : tensor<?xf32>     %v = memref.load %t[%i] : memref<?xf32>
//! %u = tensor.insert %v into %t[%i]              memref.store %v, %t[%i]       (in place; %u is %t)
//! ```
//!
//! * **Signatures.** A tensor parameter is a `{borrow}`ed memref: the caller keeps it. A tensor result is an
//!   `{own}` memref: the caller gets a buffer of its own.
//! * **Insert.** `tensor.insert` makes a new tensor. It writes in place when the tensor it starts from is a
//!   buffer this function made (`empty`, `from_elements`, `splat`, an earlier `insert`, a call result) and that
//!   nothing else uses; otherwise it copies first, so no one sees the write that should not.
//! * **Return.** A returned tensor has to be a buffer the caller can own: one made here that nothing else
//!   keeps. A parameter, or a tensor that is also passed on, is copied.
//! * **Slices.** `extract_slice` copies the slice into a buffer of its own (a view would give the result another
//!   layout than every other tensor has); `insert_slice` copies the source into a view of the destination,
//!   which is the destination itself when it may be written in place; `concat` copies each operand into its place
//!   in a new buffer (a `?` size is read with `memref.dim`); `rank` is a constant.
//! * **Not yet.** An op on tensors other than the ones above (`arith` on a tensor, a constant tensor) is
//!   `E184`; `tensor.splat` is written out one element at a time, so its shape has to be known and small.

use std::sync::Arc;

use ahash::{AHashMap, AHashSet};
use dark_lang_diagnostics::errors::diganostic_error::CannotBufferize;

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{AttrId, OpId, TypeId, ValueId},
        loc::TokenSpanIndex,
        module::Module,
        types::{Type, TypeSig},
        walk::ops_under,
    },
    pass::{Effect, Pass, PassCx, PassFailure, PassResult},
    rewrite::{OpSpec, PatternSet, apply_patterns_once},
};

/// The most elements `tensor.splat` is written out for.
const SPLAT_LIMIT: i64 = 256;

#[derive(Clone, Copy, Default)]
pub struct BufferizePass;

/// What the analysis decided, for the patterns.
#[derive(Default)]
struct Plan {
    /// `tensor.insert` ops that write into the buffer they start from.
    in_place: AHashSet<OpId>,
    /// `(func.return, operand)` pairs that return a copy.
    copy_return: std::sync::Mutex<AHashSet<(OpId, usize)>>,
}

impl Pass for BufferizePass {
    fn name(&self) -> &'static str {
        "bufferize"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        let (module, ctx) = (cx.module(), cx.ctx());
        // most programs have no tensor: one look at the values
        if !module.values.iter().any(|(_, v)| has_tensor(ctx, v.ty)) && !module.regions.iter().any(|(_, r)| r.params.iter().any(|p| has_tensor(ctx, p.ty))) {
            return Ok(());
        }
        let plan = match analyse(module, ctx, target) {
            Ok(plan) => plan,
            Err(found) => {
                for (op, why) in found {
                    let name = module.get_string(module.op(op).name);
                    cx.diagnostics().error_at(op, CannotBufferize::diag(name, &why));
                }
                return Err(PassFailure);
            }
        };

        // every type to change, and the attributes that hold one, found before the editor holds the module
        let mut conv = Converter::default();
        for (_, v) in module.values.iter() {
            if has_tensor(ctx, v.ty) {
                conv.convert(ctx, v.ty);
            }
        }
        for (_, region) in module.regions.iter() {
            for param in &region.params {
                if has_tensor(ctx, param.ty) {
                    conv.convert(ctx, param.ty);
                }
            }
        }
        let mut attr_edits: Vec<(OpId, &'static str, AttrId)> = Vec::new();
        for f in ops_under(module, target).into_iter().filter(|&f| module.get_string(module.op(f).name) == "func.func") {
            let m = crate::parser::rewrite::Matchers::new(module, ctx);
            let Some(AttrValue::Type(fty, span)) = m.attr(f, "function_type") else { continue };
            let Some(Type::Func(sig)) = ctx.get_type(fty.base()) else { continue };
            if !has_tensor(ctx, *fty) {
                continue;
            }
            let new = conv.convert(ctx, *fty);
            attr_edits.push((f, "function_type", ctx.intern_attr(AttrValue::Type(new, *span))));
            // a tensor is lent in and given out
            let args = modes(module, ctx, m.attr(f, "arg_attrs"), sig.inputs.iter().map(|t| has_tensor(ctx, *t).then_some("borrow")).collect());
            let results = modes(module, ctx, m.attr(f, "res_attrs"), sig.outputs.iter().map(|t| has_tensor(ctx, *t).then_some("own")).collect());
            if sig.inputs.iter().any(|t| has_tensor(ctx, *t)) {
                attr_edits.push((f, "arg_attrs", ctx.intern_attr(args)));
            }
            if sig.outputs.iter().any(|t| has_tensor(ctx, *t)) {
                attr_edits.push((f, "res_attrs", ctx.intern_attr(results)));
            }
        }
        let ctx_shared = cx.ctx_shared();
        {
            let mut editor = cx.edit()?;
            editor.retype_values(&mut |ty| conv.done.get(&ty).copied().unwrap_or(ty));
            for (op, key, value) in attr_edits {
                editor.set_attr(ctx_shared, op, key, value);
            }
        }

        let plan = Arc::new(plan);
        let mut set = PatternSet::new();
        rewrite_ops(&mut set, &plan);
        apply_patterns_once(cx, target, set)?;
        Ok(())
    }
}

fn has_tensor(ctx: &Context, ty: TypeId) -> bool {
    match ctx.get_type(ty.base()) {
        Some(Type::Tensor { .. }) => true,
        Some(Type::Func(sig)) => sig.inputs.iter().chain(&sig.outputs).any(|t| has_tensor(ctx, *t)),
        _ => false,
    }
}

/// The ops allowed to take or give a tensor.
fn bufferizable(name: &str) -> bool {
    name.starts_with("tensor.") || matches!(name, "func.call" | "func.return" | "cf.br" | "cf.cond_br" | "scf.yield" | "scf.for" | "affine.for" | "affine.yield")
}

/// Decides, for each insert and return, whether it may use the buffer it is given; or says which ops cannot be bufferized.
fn analyse(module: &Module, ctx: &Context, root: OpId) -> Result<Plan, Vec<(OpId, String)>> {
    let ops = ops_under(module, root);
    let mut bad: Vec<(OpId, String)> = Vec::new();
    let mut uses: AHashMap<ValueId, Vec<OpId>> = AHashMap::new();
    for &op in &ops {
        let d = module.op(op);
        let name = module.get_string(d.name);
        let touches = d.operands.iter().map(|u| module.value(u.value).ty).chain(d.results.iter().map(|(r, _)| module.value(*r).ty)).any(|t| has_tensor(ctx, t));
        if touches && !bufferizable(name) {
            bad.push((op, "an op on tensors that has no buffer form yet".to_owned()));
        }
        if name == "tensor.splat" || name == "tensor.from_elements" {
            let ty = d.results.first().map(|(r, _)| module.value(*r).ty);
            if elements(ctx, ty).is_none_or(|n| n > SPLAT_LIMIT) {
                bad.push((op, format!("its shape has to be known and at most {SPLAT_LIMIT} elements")));
            }
        }
        for u in d.operands.iter().chain(d.successors.iter().flat_map(|s| s.args.iter())) {
            uses.entry(u.value).or_default().push(op);
        }
    }
    if !bad.is_empty() {
        return Err(bad);
    }
    // a buffer this function made, and that nobody else holds yet
    let fresh = |v: ValueId| -> bool {
        use crate::parser::ir::value::ValueDef;
        match module.value(v).def {
            ValueDef::OpResult { op } => {
                matches!(
                    module.get_string(module.op(op).name),
                    "tensor.empty" | "tensor.from_elements" | "tensor.splat" | "tensor.insert" | "tensor.insert_slice" | "tensor.extract_slice" | "tensor.concat" | "tensor.collapse_shape" | "tensor.expand_shape" | "tensor.reshape" | "func.call"
                )
            }
            _ => false,
        }
    };
    let mut plan = Plan::default();
    for &op in &ops {
        let d = module.op(op);
        match module.get_string(d.name) {
            "tensor.insert" | "tensor.insert_slice" => {
                if let Some(t) = d.operands.get(1).map(|u| u.value) {
                    if fresh(t) && uses.get(&t).is_some_and(|u| u.len() == 1) {
                        plan.in_place.insert(op);
                    }
                }
            }
            "func.return" => {
                for (i, u) in d.operands.iter().enumerate().filter(|(_, u)| has_tensor(ctx, module.value(u.value).ty)) {
                    // others may read it before the function returns, but not keep it
                    let kept = uses.get(&u.value).is_some_and(|all| {
                        all.iter().any(|&o| o != op && !matches!(module.get_string(module.op(o).name), "tensor.extract" | "tensor.dim" | "func.call"))
                            || d.operands.iter().filter(|x| x.value == u.value).count() > 1
                    });
                    if !fresh(u.value) || kept {
                        plan.copy_return.get_mut().expect("not shared yet").insert((op, i));
                    }
                }
            }
            _ => {}
        }
    }
    Ok(plan)
}

/// The number of elements of a tensor type of known shape.
fn elements(ctx: &Context, ty: Option<TypeId>) -> Option<i64> {
    let Some(Type::Tensor { dims, .. }) = ctx.get_type(ty?.base()) else { return None };
    dims.iter().try_fold(1i64, |n, d| d.value().and_then(|k| n.checked_mul(i64::try_from(k).ok()?)))
}

#[derive(Default)]
struct Converter {
    done: AHashMap<TypeId, TypeId>,
}

impl Converter {
    fn convert(&mut self, ctx: &Context, ty: TypeId) -> TypeId {
        if let Some(&done) = self.done.get(&ty) {
            return done;
        }
        let base = ty.base();
        let new = match ctx.get_type(base).cloned() {
            Some(Type::Tensor { elem, dims, .. }) => ctx.intern_type(Type::Memref { elem, dims, attrs: AttrId::INVALID }),
            Some(Type::Func(sig)) if has_tensor(ctx, base) => ctx.intern_type(Type::Func(TypeSig {
                inputs: sig.inputs.iter().map(|t| self.convert(ctx, *t)).collect(),
                outputs: sig.outputs.iter().map(|t| self.convert(ctx, *t)).collect(),
            })),
            _ => base,
        };
        let new = if ty.is_const() { new.with_const() } else { new };
        self.done.insert(ty, new);
        new
    }
}

/// `existing` (a list of one dictionary per position) with `mode` added where one is given.
fn modes(module: &Module, ctx: &Context, existing: Option<&AttrValue>, wanted: Vec<Option<&'static str>>) -> AttrValue {
    let old: Vec<AttrValue> = match existing {
        Some(AttrValue::List(items, _)) => items.clone(),
        _ => Vec::new(),
    };
    let unit = ctx.intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID));
    let items = wanted
        .into_iter()
        .enumerate()
        .map(|(i, mode)| {
            let mut entries = match old.get(i) {
                Some(AttrValue::Dict(entries, _)) => entries.clone(),
                _ => Vec::new(),
            };
            if let Some(mode) = mode {
                let key = module.attr_key(mode);
                if !entries.iter().any(|(k, _)| *k == key) {
                    entries.push((key, unit));
                }
            }
            AttrValue::Dict(entries, TokenSpanIndex::INVALID)
        })
        .collect();
    AttrValue::List(items, TokenSpanIndex::INVALID)
}

fn rewrite_ops(set: &mut PatternSet, plan: &Arc<Plan>) {
    set.on("tensor.empty").named("bufferize-empty").run(|rw, op| {
        let ty = rw.module().value(rw.results(op)[0]).ty;
        let sizes: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
        rw.replace_with(op, OpSpec::new("memref.alloc").operands(&sizes).result(ty))
    });
    set.on("tensor.extract").named("bufferize-extract").run(|rw, op| {
        let ty = rw.module().value(rw.results(op)[0]).ty;
        let ops: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
        rw.replace_with(op, OpSpec::new("memref.load").operands(&ops).result(ty))
    });
    set.on("tensor.dim").named("bufferize-dim").run(|rw, op| {
        let ty = rw.module().value(rw.results(op)[0]).ty;
        let ops: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
        rw.replace_with(op, OpSpec::new("memref.dim").operands(&ops).result(ty))
    });
    set.on("tensor.cast").named("bufferize-cast").run(|rw, op| {
        let ty = rw.module().value(rw.results(op)[0]).ty;
        let ops: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
        rw.replace_with(op, OpSpec::new("memref.cast").operands(&ops).result(ty))
    });
    set.on("tensor.from_elements").named("bufferize-from-elements").run(|rw, op| {
        let ty = rw.module().value(rw.results(op)[0]).ty;
        let values: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
        let buffer = alloc_for(rw, op, ty, &[]);
        let shape = static_shape(rw.ctx(), ty)?;
        for (n, v) in values.iter().enumerate() {
            let at = coords(&shape, n as i64);
            store_at(rw, op, *v, buffer, &at);
        }
        rw.replace(op, &[buffer])
    });
    set.on("tensor.splat").named("bufferize-splat").run(|rw, op| {
        let ty = rw.module().value(rw.results(op)[0]).ty;
        let v = rw.module().op(op).operands.first()?.value;
        let buffer = alloc_for(rw, op, ty, &[]);
        let shape = static_shape(rw.ctx(), ty)?;
        let total: i64 = shape.iter().product();
        for n in 0..total {
            let at = coords(&shape, n);
            store_at(rw, op, v, buffer, &at);
        }
        rw.replace(op, &[buffer])
    });
    let p = Arc::clone(plan);
    set.on("tensor.insert").named("bufferize-insert").run(move |rw, op| {
        let ops: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
        let (v, t) = (*ops.first()?, *ops.get(1)?);
        let indices = &ops[2..];
        let into = if p.in_place.contains(&op) { t } else { copy_of(rw, op, t) };
        let mut store = vec![v, into];
        store.extend_from_slice(indices);
        rw.create_before(op, OpSpec::new("memref.store").operands(&store));
        rw.replace(op, &[into])
    });
    set.on("tensor.rank").named("bufferize-rank").run(|rw, op| {
        let t = rw.module().op(op).operands.first()?.value;
        let ty = rw.module().value(t).ty;
        let rank = static_rank(rw.ctx(), ty)?;
        let c = index_const(rw, op, rank as i64);
        rw.replace(op, &[c])
    });
    set.on("tensor.extract_slice").named("bufferize-extract-slice").run(|rw, op| {
        let src = rw.module().op(op).operands.first()?.value;
        let ty = rw.module().value(rw.results(op)[0]).ty;
        let entries = slice_entries(rw, op, 1)?;
        let dynamic: Vec<ValueId> = entries[1].iter().filter_map(|e| if let Entry::Value(v) = e { Some(*v) } else { None }).collect();
        let buffer = alloc_for(rw, op, ty, &dynamic);
        let view = view_of(rw, op, src, &entries);
        rw.create_before(op, OpSpec::new("memref.copy").operands(&[view, buffer]));
        rw.replace(op, &[buffer])
    });
    let p = Arc::clone(plan);
    set.on("tensor.insert_slice").named("bufferize-insert-slice").run(move |rw, op| {
        let ops: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
        let (src, dst) = (*ops.first()?, *ops.get(1)?);
        let entries = slice_entries(rw, op, 2)?;
        let target = if p.in_place.contains(&op) { dst } else { copy_of(rw, op, dst) };
        let view = view_of(rw, op, target, &entries);
        rw.create_before(op, OpSpec::new("memref.copy").operands(&[src, view]));
        rw.replace(op, &[target])
    });
    set.on("tensor.concat").named("bufferize-concat").run(|rw, op| {
        let ops: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
        let ty = rw.module().value(rw.results(op)[0]).ty;
        let dim = match rw.m().attr(op, "dim") {
            Some(AttrValue::Int(id, _)) => rw.module().get_int(*id).and_then(|n| usize::try_from(n).ok())?,
            _ => return None,
        };
        let result_dims = memref_dims(rw.ctx(), ty)?;
        let first = *ops.first()?;
        // the sizes of the result a `?` leaves open: along the dimension all the operands' together, elsewhere the first's
        let mut dynamic = Vec::new();
        for (k, d) in result_dims.iter().enumerate() {
            if d.is_fixed() {
                continue;
            }
            dynamic.push(if k == dim {
                let mut total: Option<ValueId> = None;
                for &v in &ops {
                    let size = extent(rw, op, v, k)?;
                    total = Some(match total {
                        Some(sum) => index_binary(rw, op, "arith.addi", sum, size),
                        None => size,
                    });
                }
                total?
            } else {
                extent(rw, op, first, k)?
            });
        }
        let buffer = alloc_for(rw, op, ty, &dynamic);
        // each operand goes after the ones before it along the dimension
        let mut running = Entry::Static(0);
        for v in ops {
            let dims = memref_dims(rw.ctx(), rw.module().value(v).ty)?;
            let (mut offsets, mut sizes) = (Vec::new(), Vec::new());
            for (k, d) in dims.iter().enumerate() {
                offsets.push(if k == dim { running } else { Entry::Static(0) });
                sizes.push(match d.value().and_then(|n| i64::try_from(n).ok()) {
                    Some(n) => Entry::Static(n),
                    None => Entry::Value(extent(rw, op, v, k)?),
                });
            }
            let strides = dims.iter().map(|_| Entry::Static(1)).collect();
            let along = sizes[dim];
            let view = view_of(rw, op, buffer, &[offsets, sizes, strides]);
            rw.create_before(op, OpSpec::new("memref.copy").operands(&[v, view]));
            running = match (running, along) {
                (Entry::Static(a), Entry::Static(b)) => Entry::Static(a + b),
                (a, b) => {
                    let (a, b) = (entry_value(rw, op, a), entry_value(rw, op, b));
                    Entry::Value(index_binary(rw, op, "arith.addi", a, b))
                }
            };
        }
        rw.replace(op, &[buffer])
    });
    // a reshape is a view of the buffer with another shape; the tensor it gives is a buffer of its own, so it is copied
    for (from, to) in [
        ("tensor.collapse_shape", "memref.collapse_shape"),
        ("tensor.expand_shape", "memref.expand_shape"),
        ("tensor.reshape", "memref.reshape"),
    ] {
        set.on(from).named("bufferize-reshape").run(move |rw, op| {
            let ops: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
            let ty = rw.module().value(rw.results(op)[0]).ty;
            let mut spec = OpSpec::new(to).operands(&ops).result(ty);
            for key in ["reassociation", "static_output_shape"] {
                if let Some(value) = rw.m().attr(op, key).cloned() {
                    let id = rw.ctx().intern_attr(value);
                    spec = spec.attr(key, id);
                }
            }
            let made = rw.create_before(op, spec);
            let view = rw.results(made)[0];
            let mut dynamic = Vec::new();
            for (k, d) in memref_dims(rw.ctx(), ty)?.iter().enumerate() {
                if !d.is_fixed() {
                    dynamic.push(extent(rw, op, view, k)?);
                }
            }
            let buffer = alloc_for(rw, op, ty, &dynamic);
            rw.create_before(op, OpSpec::new("memref.copy").operands(&[view, buffer]));
            rw.replace(op, &[buffer])
        });
    }
    let p = Arc::clone(plan);
    set.on("func.return").named("bufferize-return").run(move |rw, op| {
        let mut changed = false;
        let n = rw.module().op(op).operands.len();
        for i in 0..n {
            // each copy is made once: the op is looked at again after it is edited
            if p.copy_return.lock().expect("not poisoned").remove(&(op, i)) {
                let v = rw.module().op(op).operands[i].value;
                let copy = copy_of(rw, op, v);
                rw.modify(op, |m| m.set_operand(i, copy))?;
                changed = true;
            }
        }
        changed.then_some(())
    });
}

fn memref_dims(ctx: &Context, ty: TypeId) -> Option<Vec<crate::parser::ir::types::Dim>> {
    match ctx.get_type(ty.base())? {
        Type::Memref { dims, .. } => Some(dims.to_vec()),
        _ => None,
    }
}

/// The size of dimension `k` of `v` as a value: a constant for a fixed one, `memref.dim` for a `?`.
fn extent(rw: &mut crate::parser::rewrite::Rewriter<'_, '_>, before: OpId, v: ValueId, k: usize) -> Option<ValueId> {
    let dims = memref_dims(rw.ctx(), rw.module().value(v).ty)?;
    match dims.get(k)?.value().and_then(|n| i64::try_from(n).ok()) {
        Some(n) => Some(index_const(rw, before, n)),
        None => {
            let at = index_const(rw, before, k as i64);
            let index = rw.ctx().intern_type(Type::Index);
            let made = rw.create_before(before, OpSpec::new("memref.dim").operands(&[v, at]).result(index));
            Some(rw.results(made)[0])
        }
    }
}

fn index_binary(rw: &mut crate::parser::rewrite::Rewriter<'_, '_>, before: OpId, name: &'static str, a: ValueId, b: ValueId) -> ValueId {
    let index = rw.ctx().intern_type(Type::Index);
    let made = rw.create_before(before, OpSpec::new(name).operands(&[a, b]).result(index));
    rw.results(made)[0]
}

/// An entry as a value.
fn entry_value(rw: &mut crate::parser::rewrite::Rewriter<'_, '_>, before: OpId, e: Entry) -> ValueId {
    match e {
        Entry::Static(n) => index_const(rw, before, n),
        Entry::Value(v) => v,
    }
}

fn static_rank(ctx: &Context, ty: TypeId) -> Option<usize> {
    match ctx.get_type(ty.base())? {
        Type::Memref { dims, .. } => Some(dims.len()),
        _ => None,
    }
}

/// One entry of a slice list: a number, or a value only known when the program runs.
#[derive(Clone, Copy)]
enum Entry {
    Static(i64),
    Value(ValueId),
}

/// The offsets, sizes and strides of a slice op whose values start at operand `first`.
fn slice_entries(rw: &crate::parser::rewrite::Rewriter<'_, '_>, op: OpId, first: usize) -> Option<[Vec<Entry>; 3]> {
    let operands: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
    let mut next = first;
    let mut lists: [Vec<Entry>; 3] = Default::default();
    for (list, key) in lists.iter_mut().zip(["static_offsets", "static_sizes", "static_strides"]) {
        let Some(AttrValue::List(items, _)) = rw.m().attr(op, key) else { return None };
        for item in items {
            match item {
                AttrValue::Int(id, _) => list.push(Entry::Static(rw.module().get_int(*id).and_then(|n| i64::try_from(n).ok())?)),
                _ => {
                    list.push(Entry::Value(*operands.get(next)?));
                    next += 1;
                }
            }
        }
    }
    Some(lists)
}

/// A view of `source` for a slice: a `memref.subview` whose layout has the source's strides times the steps.
fn view_of(rw: &mut crate::parser::rewrite::Rewriter<'_, '_>, before: OpId, source: ValueId, entries: &[Vec<Entry>; 3]) -> ValueId {
    let src_ty = rw.module().value(source).ty;
    let (elem, src_dims) = match rw.ctx().get_type(src_ty.base()) {
        Some(Type::Memref { elem, dims, .. }) => (*elem, dims.clone()),
        _ => (src_ty, Default::default()),
    };
    // the strides of a row-major buffer: what follows each dimension, when all of it is known
    let mut row_major: Vec<Option<i64>> = vec![None; src_dims.len()];
    let mut following = Some(1i64);
    for k in (0..src_dims.len()).rev() {
        row_major[k] = following;
        following = following.zip(src_dims[k].value().and_then(|n| i64::try_from(n).ok())).and_then(|(a, b)| a.checked_mul(b));
    }
    let strides: Vec<Option<i64>> = row_major
        .iter()
        .zip(&entries[2])
        .map(|(base, step)| match (base, step) {
            (Some(b), Entry::Static(s)) => b.checked_mul(*s),
            _ => None,
        })
        .collect();
    let dims = entries[1]
        .iter()
        .map(|e| match e {
            Entry::Static(n) => crate::parser::ir::types::Dim::Fixed(*n as u64),
            Entry::Value(_) => crate::parser::ir::types::Dim::Dynamic,
        })
        .collect();
    let ty = crate::parser::dialects::memref::strided_memref(rw.ctx(), rw.module(), elem, dims, strides, None);
    let mut operands = vec![source];
    let mut attrs = Vec::new();
    for (list, key) in entries.iter().zip(["static_offsets", "static_sizes", "static_strides"]) {
        let mut items = Vec::new();
        for e in list {
            match e {
                Entry::Static(n) => items.push(AttrValue::Int(rw.module().intern_int(i128::from(*n)), TokenSpanIndex::INVALID)),
                Entry::Value(v) => {
                    operands.push(*v);
                    items.push(AttrValue::Unit(TokenSpanIndex::INVALID));
                }
            }
        }
        attrs.push((key, rw.ctx().intern_attr(AttrValue::List(items, TokenSpanIndex::INVALID))));
    }
    let mut spec = OpSpec::new("memref.subview").operands(&operands).result(ty);
    for (key, attr) in attrs {
        spec = spec.attr(key, attr);
    }
    let made = rw.create_before(before, spec);
    rw.results(made)[0]
}

fn static_shape(ctx: &Context, ty: TypeId) -> Option<Vec<i64>> {
    let Some(Type::Memref { dims, .. }) = ctx.get_type(ty.base()) else { return None };
    dims.iter().map(|d| d.value().and_then(|k| i64::try_from(k).ok())).collect()
}

/// The position of the `n`th element of a row-major shape.
fn coords(shape: &[i64], mut n: i64) -> Vec<i64> {
    let mut at = vec![0; shape.len()];
    for (k, d) in shape.iter().enumerate().rev() {
        at[k] = n % d.max(&1);
        n /= d.max(&1);
    }
    at
}

fn index_const(rw: &mut crate::parser::rewrite::Rewriter<'_, '_>, before: OpId, n: i64) -> ValueId {
    let index = rw.ctx().intern_type(Type::Index);
    let id = rw.module().intern_int(i128::from(n));
    let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
    let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: index, span: TokenSpanIndex::INVALID });
    let made = rw.create_before(before, OpSpec::new("arith.constant").result(index).attr("value", typed));
    rw.results(made)[0]
}

fn store_at(rw: &mut crate::parser::rewrite::Rewriter<'_, '_>, before: OpId, value: ValueId, buffer: ValueId, at: &[i64]) {
    let mut operands = vec![value, buffer];
    for &k in at {
        operands.push(index_const(rw, before, k));
    }
    rw.create_before(before, OpSpec::new("memref.store").operands(&operands));
}

fn alloc_for(rw: &mut crate::parser::rewrite::Rewriter<'_, '_>, before: OpId, ty: TypeId, sizes: &[ValueId]) -> ValueId {
    let made = rw.create_before(before, OpSpec::new("memref.alloc").operands(sizes).result(ty));
    rw.results(made)[0]
}

/// A new buffer holding what `source` holds.
fn copy_of(rw: &mut crate::parser::rewrite::Rewriter<'_, '_>, before: OpId, source: ValueId) -> ValueId {
    let ty = rw.module().value(source).ty;
    let dynamic: Vec<usize> = match rw.ctx().get_type(ty.base()) {
        Some(Type::Memref { dims, .. }) => dims.iter().enumerate().filter(|(_, d)| !d.is_fixed()).map(|(k, _)| k).collect(),
        _ => Vec::new(),
    };
    let index = rw.ctx().intern_type(Type::Index);
    let mut sizes = Vec::new();
    for k in dynamic {
        let c = index_const(rw, before, k as i64);
        let dim = rw.create_before(before, OpSpec::new("memref.dim").operands(&[source, c]).result(index));
        sizes.push(rw.results(dim)[0]);
    }
    let new = alloc_for(rw, before, ty, &sizes);
    rw.create_before(before, OpSpec::new("memref.copy").operands(&[source, new]));
    new
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    use crate::parser::{
        pass::{PassManager, PassRegistry, Pipeline},
        passes::register_standard,
    };
    use crate::testing::convert::run;

    /// The program after `pipeline`, and whether it passed (the text then holds the report instead).
    fn through(src: &str, pipeline: &str) -> (String, bool) {
        let mut c = run(src);
        assert!(!c.has_error, "{}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let mut manager = PassManager::new();
        manager.set_pipeline(Pipeline::parse(pipeline, &registry).unwrap()).keep_going(true);
        let ok = manager.run(&c.ctx, &mut c.module, &consumer, &codes).is_ok();
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text).write_module(&c.ctx, &c.module).expect("prints");
        (if ok { text } else { format!("{text}\n{}", capture.take()) }, ok)
    }

    const PIPELINE: &str = "verify-structure, verify-types, bufferize, verify-types, ownership";

    fn lines<'a>(text: &'a str, needle: &str) -> usize {
        text.lines().filter(|l| l.contains(needle)).count()
    }

    #[test]
    fn a_tensor_built_here_is_written_in_place_and_returned_as_the_buffer() {
        let (text, ok) = through(
            "func.func @f(%x: f32) -> tensor<4xf32> {\n %c0 = arith.constant 0 : index\n %t = tensor.empty() : tensor<4xf32>\n \
             %u = tensor.insert %x into %t[%c0] : tensor<4xf32>\n func.return %u : tensor<4xf32>\n}",
            PIPELINE,
        );
        assert!(ok, "{text}");
        assert!(text.contains("res_attrs = [{own}]") && !text.contains("tensor"), "{text}");
        assert_eq!((lines(&text, "memref.alloc"), lines(&text, "memref.copy"), lines(&text, "memref.dealloc")), (1, 0, 0), "{text}");
    }

    #[test]
    fn a_tensor_that_is_kept_is_copied_before_it_is_written() {
        let (text, ok) = through(
            "func.func @f(%x: f32, %n: index) -> f32 {\n %c0 = arith.constant 0 : index\n %t = tensor.empty(%n) : tensor<?xf32>\n \
             %u = tensor.insert %x into %t[%c0] : tensor<?xf32>\n %a = tensor.extract %t[%c0] : tensor<?xf32>\n %b = tensor.extract %u[%c0] : tensor<?xf32>\n \
             %s = arith.addf %a, %b : f32\n func.return %s : f32\n}",
            PIPELINE,
        );
        assert!(ok, "{text}");
        // %t is read after %u is made, so %u is a copy; both are freed
        assert_eq!((lines(&text, "memref.alloc"), lines(&text, "memref.copy"), lines(&text, "memref.dealloc")), (2, 1, 2), "{text}");
    }

    #[test]
    fn a_parameter_is_lent_and_a_returned_parameter_is_copied() {
        let (text, ok) = through(
            "func.func @f(%t: tensor<?xf32>) -> tensor<?xf32> {\n func.return %t : tensor<?xf32>\n}\n\
             func.func @g(%t: tensor<?xf32>) -> f32 {\n %c0 = arith.constant 0 : index\n %v = tensor.extract %t[%c0] : tensor<?xf32>\n func.return %v : f32\n}",
            PIPELINE,
        );
        assert!(ok, "{text}");
        assert!(text.contains("%t: memref<?xf32> {borrow}") && lines(&text, "memref.copy") == 1, "{text}");
    }

    #[test]
    fn from_elements_and_calls_become_buffers_the_caller_frees() {
        let (text, ok) = through(
            "func.func @make(%a: f32, %b: f32) -> tensor<2xf32> {\n %t = tensor.from_elements %a, %b : tensor<2xf32>\n func.return %t : tensor<2xf32>\n}\n\
             func.func @use(%a: f32) -> f32 {\n %c1 = arith.constant 1 : index\n %t = func.call @make(%a, %a) : (f32, f32) -> tensor<2xf32>\n \
             %v = tensor.extract %t[%c1] : tensor<2xf32>\n func.return %v : f32\n}",
            PIPELINE,
        );
        assert!(ok, "{text}");
        assert_eq!((lines(&text, "memref.store"), lines(&text, "memref.dealloc")), (2, 1), "{text}");
    }

    #[test]
    fn an_op_with_no_buffer_form_is_reported() {
        let (text, ok) = through("func.func @f(%t: tensor<4xf32>) -> tensor<4xf32> {\n %u = arith.addf %t, %t : tensor<4xf32>\n func.return %u : tensor<4xf32>\n}", PIPELINE);
        assert!(!ok && text.contains("E184"), "{text}");
    }

    #[test]
    fn a_program_with_no_tensor_is_left_alone() {
        let src = "func.func @f(%n: index) {\n %a = memref.alloc(%n) : memref<?xi32>\n memref.dealloc %a : memref<?xi32>\n func.return\n}";
        let (text, ok) = through(src, PIPELINE);
        assert!(ok && lines(&text, "memref.dealloc") == 1, "{text}");
    }

    const SLICES: &str = "func.func @f(%t: tensor<8x16xf32>, %i: index, %n: index) -> tensor<8x16xf32> {\n \
        %r = tensor.rank %t : tensor<8x16xf32>\n \
        %s = tensor.extract_slice %t[%i, 0][4, %n][1, 2] : tensor<8x16xf32> to tensor<4x?xf32>\n \
        %u = tensor.insert_slice %s into %t[%i, 0][4, %n][1, 2] : tensor<4x?xf32> into tensor<8x16xf32>\n \
        func.return %u : tensor<8x16xf32>\n}";

    #[test]
    fn the_slice_ops_print_and_read_back() {
        let (text, ok) = through(SLICES, "verify-structure, verify-types");
        assert!(ok && text.contains("tensor.extract_slice %t[%i, 0][4, %n][1, 2]") && text.contains("tensor.insert_slice %s into %t[%i, 0]"), "{text}");
        crate::testing::convert::round_trip(&text);
        let join = "func.func @j(%a: tensor<2x4xf32>, %b: tensor<3x4xf32>) -> tensor<5x4xf32> {\n \
            %k = tensor.concat dim(0) %a, %b : (tensor<2x4xf32>, tensor<3x4xf32>) -> tensor<5x4xf32>\n func.return %k : tensor<5x4xf32>\n}";
        let (text, ok) = through(join, "verify-structure, verify-types");
        assert!(ok && text.contains("tensor.concat dim(0) %a, %b : (tensor<2x4xf32>, tensor<3x4xf32>) -> tensor<5x4xf32>"), "{text}");
        crate::testing::convert::round_trip(&text);
    }

    #[test]
    fn a_concat_must_add_up_along_its_dimension() {
        let mut c = run("func.func @j(%a: tensor<2x4xf32>, %b: tensor<3x4xf32>) -> tensor<6x4xf32> {\n \
            %k = tensor.concat dim(0) %a, %b : (tensor<2x4xf32>, tensor<3x4xf32>) -> tensor<6x4xf32>\n func.return %k : tensor<6x4xf32>\n}");
        assert!(c.has_error && c.diagnostics.contains("E059"), "{}", c.diagnostics);
        let _ = &mut c;
    }

    #[test]
    fn a_slice_is_copied_out_and_a_slice_is_copied_in_place_when_the_destination_may_be_written() {
        let (text, ok) = through(SLICES, PIPELINE);
        assert!(ok, "{text}");
        // the parameter is not ours to write: the destination is copied first
        assert_eq!((lines(&text, "memref.subview"), lines(&text, "memref.copy")), (2, 3), "{text}");
        assert!(text.contains("arith.constant 2 : index") && !text.contains("tensor"), "{text}");
        // a destination made here and used once is written in place
        let (text, ok) = through(
            "func.func @f(%x: tensor<2xf32>) -> tensor<4xf32> {\n %d = tensor.empty() : tensor<4xf32>\n \
             %u = tensor.insert_slice %x into %d[1][2][1] : tensor<2xf32> into tensor<4xf32>\n func.return %u : tensor<4xf32>\n}",
            PIPELINE,
        );
        assert!(ok, "{text}");
        assert_eq!((lines(&text, "memref.alloc"), lines(&text, "memref.copy")), (1, 1), "{text}");
    }

    #[test]
    fn concat_copies_each_operand_into_its_place() {
        let (text, ok) = through(
            "func.func @j(%a: tensor<2x4xf32>, %b: tensor<3x4xf32>) -> tensor<5x4xf32> {\n \
             %k = tensor.concat dim(0) %a, %b : (tensor<2x4xf32>, tensor<3x4xf32>) -> tensor<5x4xf32>\n func.return %k : tensor<5x4xf32>\n}",
            PIPELINE,
        );
        assert!(ok, "{text}");
        assert!(text.contains("subview %r") && text.contains("[0, 0][2, 4][1, 1]") && text.contains("[2, 0][3, 4][1, 1]"), "{text}");
        assert_eq!((lines(&text, "memref.alloc"), lines(&text, "memref.copy"), lines(&text, "memref.dealloc")), (1, 2, 0), "{text}");
    }

    #[test]
    fn concat_of_unknown_sizes_reads_them_with_dim() {
        let (text, ok) = through(
            "func.func @j(%a: tensor<?x4xf32>, %b: tensor<?x4xf32>) -> tensor<?x4xf32> {\n \
             %k = tensor.concat dim(0) %a, %b : (tensor<?x4xf32>, tensor<?x4xf32>) -> tensor<?x4xf32>\n func.return %k : tensor<?x4xf32>\n}",
            PIPELINE,
        );
        assert!(ok, "{text}");
        // the rows add up, and the second goes after the first
        assert_eq!((lines(&text, "memref.alloc"), lines(&text, "memref.copy")), (1, 2), "{text}");
        assert!(text.contains("arith.addi") && lines(&text, "memref.dim") >= 3, "{text}");
        assert!(text.contains("memref.subview %r") || text.contains("subview"), "{text}");
    }

    #[test]
    fn a_reshaped_tensor_is_a_copy_of_a_view() {
        let (text, ok) = through(
            "func.func @r(%t: tensor<2x3x4xf32>, %u: tensor<6x4xf32>, %s: tensor<2xindex>, %w: tensor<4x4xf32>) -> tensor<6x4xf32> {\n \
             %a = tensor.collapse_shape %t [[0, 1], [2]] : tensor<2x3x4xf32> into tensor<6x4xf32>\n \
             %b = tensor.expand_shape %u [[0, 1], [2]] [2, 3, 4] : tensor<6x4xf32> into tensor<2x3x4xf32>\n \
             %c = tensor.reshape %w(%s) : (tensor<4x4xf32>, tensor<2xindex>) -> tensor<?x?xf32>\n func.return %a : tensor<6x4xf32>\n}",
            PIPELINE,
        );
        assert!(ok, "{text}");
        assert!(!text.contains("tensor"), "{text}");
        assert_eq!((lines(&text, "memref.copy"), lines(&text, "memref.collapse_shape"), lines(&text, "memref.expand_shape"), lines(&text, "memref.reshape")), (3, 1, 1, 1), "{text}");
        crate::testing::convert::round_trip("func.func @r(%t: tensor<2x3x4xf32>) {\n %a = tensor.collapse_shape %t [[0, 1], [2]] : tensor<2x3x4xf32> into tensor<6x4xf32>\n}");
    }
}
