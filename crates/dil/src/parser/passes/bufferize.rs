//! `bufferize`: tensors become memrefs.
//!
//! A tensor is a value: it has no address and nobody owns it. A `memref` is a buffer that has an owner, so
//! turning one into the other is where ownership starts. This pass gives every tensor the `memref` of its shape,
//! rewrites the `tensor` ops to `memref` ops, and inserts `memref.dealloc` at the last use of every buffer
//! created by bufferization that is not returned or transferred out.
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
//! * **Reductions.** `scf.parallel` starts from a buffer of its own like a `for` does; `scf.reduce` then combines
//!   buffers, and its region is bufferized as any other.
//! * **Not yet.** An op on tensors other than the ones above (`arith` on a tensor, a constant tensor) is
//!   `E184`; `tensor.from_elements` and `tensor.splat` need a shape that is known (a splat of more than `SPLAT_LIMIT` elements is a loop).

use std::sync::Arc;

use ahash::{AHashMap, AHashSet};
use dark_lang_diagnostics::errors::diganostic_error::CannotBufferize;

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{AttrId, BlockId, OpId, RegionId, TypeId, ValueId},
        loc::TokenSpanIndex,
        module::Module,
        types::{Type, TypeSig},
        value::ValueDef,
        walk::ops_under,
    },
    pass::{Effect, Pass, PassCx, PassFailure, PassResult, Place},
    rewrite::{OpSpec, PatternSet, apply_patterns_once},
};

/// The most elements `tensor.splat` is written out one by one for (more is a loop).
const SPLAT_LIMIT: i64 = 256;

#[derive(Clone, Copy, Default)]
pub struct BufferizePass;

/// What the analysis decided, for the patterns.
#[derive(Default)]
struct Plan {
    /// `tensor.insert` ops that write into the buffer they start from.
    in_place: AHashSet<OpId>,
    /// `(scf.for, operand)` pairs: a tensor a loop starts from that is not the loop's to write, copied first.
    for_copy: dark_lang_adt::map::ConcurrentSet<(OpId, usize)>,
    /// `(scf.forall, shared out)` pairs whose tensor is written in place.
    forall_in_place: AHashSet<(OpId, usize)>,
    /// `(func.return, operand)` pairs that return a copy.
    copy_return: dark_lang_adt::map::ConcurrentSet<(OpId, usize)>,
}

impl Pass for BufferizePass {
    fn name(&self) -> &'static str {
        "bufferize"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        // Single pre-scan over module ops to discover which high-level tensor/bufferization dialects are present.
        let (
            mut has_dealloc,
            mut tosa_ops,
            mut shape_ops,
            mut has_buf_tensor,
            mut has_shard,
            mut has_pack,
            mut has_quant,
            mut has_sparse_op,
        ) = (false, false, false, false, false, false, false, false);
        {
            let m = cx.module();
            for (_, op) in m.ops.iter() {
                let name = m.get_string(op.name);
                if name == "bufferization.dealloc_tensor" {
                    has_dealloc = true;
                } else if matches!(name, "bufferization.to_tensor" | "bufferization.alloc_tensor") {
                    has_buf_tensor = true;
                } else if name.starts_with("tosa.") {
                    tosa_ops = true;
                } else if name.starts_with("shape.") {
                    shape_ops = true;
                } else if name.starts_with("shard.") {
                    has_shard = true;
                } else if matches!(name, "linalg.pack" | "linalg.unpack") {
                    has_pack = true;
                } else if name.starts_with("quant.") {
                    has_quant = true;
                } else if name.starts_with("sparse_tensor.") {
                    has_sparse_op = true;
                }
            }
        }
        let any_pre_pass =
            has_dealloc || has_buf_tensor || has_shard || has_pack || has_quant || tosa_ops || shape_ops || has_sparse_op;
        let has_any_tensor = {
            let (module, ctx) = (cx.module(), cx.ctx());
            module.values.iter().any(|(_, v)| has_tensor(ctx, v.ty))
                || module
                    .regions
                    .iter()
                    .any(|(_, r)| r.params.iter().any(|p| has_tensor(ctx, p.ty)))
        };
        // Fast path for non-tensor modules: zero `ops_under` walks, zero hash sets, zero dealloc scans.
        if !any_pre_pass && !has_any_tensor {
            return Ok(());
        }

        // Snapshot pre-existing `memref.alloc` and `memref.cast` ops in a single pass BEFORE any
        // tensor/sparse/shape/tosa lowering runs so `dealloc_bufferized_temps` only frees buffers
        // created by bufferization itself.
        let mut pre_allocs: AHashSet<OpId> = AHashSet::new();
        let mut pre_casts: AHashSet<OpId> = AHashSet::new();
        {
            let m = cx.module();
            for op in ops_under(m, target) {
                let name = m.get_string(m.op(op).name);
                if name == "memref.alloc" {
                    pre_allocs.insert(op);
                } else if name == "memref.cast" {
                    pre_casts.insert(op);
                }
            }
        }
        // a tensor is a value here, so freeing one is nothing
        if has_dealloc {
            let mut gone = PatternSet::new();
            gone.on("bufferization.dealloc_tensor").named("dealloc-tensor-is-nothing").run(|rw, op| rw.erase(op));
            apply_patterns_once(cx, target, gone)?;
        }
        if has_buf_tensor {
            apply_patterns_once(cx, target, crate::parser::dialects::tables::bufferization::lowering())?;
        }
        if has_shard {
            apply_patterns_once(cx, target, crate::parser::dialects::tables::shard::lowering())?;
        }
        if has_pack {
            apply_patterns_once(cx, target, memref_pack())?;
            apply_patterns_once(cx, target, crate::parser::dialects::linalg::tensor_lowering())?;
        }
        if has_quant {
            apply_patterns_once(cx, target, crate::parser::dialects::tables::quant::lowering())?;
        }
        if tosa_ops {
            // a custom operator is a backend's own: it has no meaning here
            let custom: Vec<(OpId, String, String)> = {
                let m = cx.module();
                let word = |op: OpId, key: &str| -> String {
                    let found = cx.ctx().get_attr(m.op(op).attrs).and_then(|a| match a {
                        AttrValue::Dict(items, _) => items.iter().find(|(k, _)| m.get_string(*k) == key).and_then(|(_, v)| cx.ctx().get_attr(*v)),
                        _ => None,
                    });
                    match found {
                        Some(AttrValue::Str(id, _)) => m.get_string(*id).to_owned(),
                        Some(AttrValue::Id(id, _)) => m.get_ident(*id).to_owned(),
                        _ => "?".to_owned(),
                    }
                };
                m.ops
                    .iter()
                    .filter(|(_, op)| m.get_string(op.name) == "tosa.custom")
                    .map(|(id, _)| (id, word(id, "operator_name"), word(id, "domain_name")))
                    .collect()
            };
            if !custom.is_empty() {
                for (op, name, domain) in custom {
                    cx.diagnostics().error_at(op, dark_lang_diagnostics::errors::diganostic_error::TosaCustomOperator::diag(&name, &domain));
                }
                return Err(PassFailure);
            }
            apply_patterns_once(cx, target, crate::parser::dialects::tables::tosa::lowering())?;
        }
        if shape_ops {
            apply_patterns_once(cx, target, crate::parser::dialects::tables::shape::lowering())?;
        }
        let ran_sparse = (has_sparse_op || has_any_tensor)
            && crate::parser::dialects::tables::sparse::has_sparse(cx.module(), cx.ctx());
        if ran_sparse {
            crate::parser::dialects::tables::sparse::run(cx, target)?;
        }
        let ran_allocating_pre = has_buf_tensor || has_shard || has_pack || has_quant || tosa_ops || shape_ops || ran_sparse;
        let (module, ctx) = (cx.module(), cx.ctx());
        // most programs have no tensor: one look at the values
        if !module.values.iter().any(|(_, v)| has_tensor(ctx, v.ty))
            && !module
                .regions
                .iter()
                .any(|(_, r)| r.params.iter().any(|p| has_tensor(ctx, p.ty)))
        {
            if ran_allocating_pre {
                dealloc_bufferized_temps(cx, target, &pre_allocs, &pre_casts, &AHashSet::new())?;
            }
            return Ok(());
        }
        let plan = match analyse(module, ctx, target) {
            Ok(plan) => plan,
            Err(found) => {
                for (op, why) in found {
                    let name = module.get_string(module.op(op).name);
                    cx.diagnostics()
                        .error_at(op, CannotBufferize::diag(name, &why));
                }
                return Err(PassFailure);
            }
        };

        // every type to change, and the attributes that hold one, found before the editor holds the module
        let mut conv = Converter::default();
        let mut tensor_vals: AHashSet<ValueId> = AHashSet::new();
        for (vid, v) in module.values.iter() {
            if has_tensor(ctx, v.ty) {
                tensor_vals.insert(vid);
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
        for f in ops_under(module, target)
            .into_iter()
            .filter(|&f| module.get_string(module.op(f).name) == "func.func")
        {
            let m = crate::parser::rewrite::Matchers::new(module, ctx);
            let Some(AttrValue::Type(fty, span)) = m.attr(f, "function_type") else {
                continue;
            };
            let Some(Type::Func(sig)) = ctx.get_type(fty.base()) else {
                continue;
            };
            if !has_tensor(ctx, *fty) {
                continue;
            }
            let new = conv.convert(ctx, *fty);
            attr_edits.push((
                f,
                "function_type",
                ctx.intern_attr(AttrValue::Type(new, *span)),
            ));
            // a tensor is lent in and given out
            let args = modes(
                module,
                ctx,
                m.attr(f, "arg_attrs"),
                sig.inputs
                    .iter()
                    .map(|t| has_tensor(ctx, *t).then_some("borrow"))
                    .collect(),
            );
            let results = modes(
                module,
                ctx,
                m.attr(f, "res_attrs"),
                sig.outputs
                    .iter()
                    .map(|t| has_tensor(ctx, *t).then_some("own"))
                    .collect(),
            );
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
        dealloc_bufferized_temps(cx, target, &pre_allocs, &pre_casts, &tensor_vals)?;
        Ok(())
    }
}

/// Inserts `memref.dealloc` at the last use of every `memref` buffer created by tensor bufferization
/// that is not returned, yielded, passed to a loop's `iter_args`, or otherwise transferred out.
fn dealloc_bufferized_temps(
    cx: &mut PassCx<'_>,
    target: OpId,
    pre_allocs: &AHashSet<OpId>,
    pre_casts: &AHashSet<OpId>,
    tensor_vals: &AHashSet<ValueId>,
) -> PassResult {
    #[derive(Clone, Copy)]
    enum Anchor {
        Before(OpId),
        Edge { term: OpId, succ: usize },
    }

    let (module, ctx) = (cx.module(), cx.ctx());
    let mut functions: Vec<OpId> = Vec::new();
    if module.get_string(module.op(target).name) == "func.func" {
        functions.push(target);
    } else {
        for &r in &module.op(target).regions {
            for &b in &module.region(r).blocks {
                for op in module.block_ops(b) {
                    if module.get_string(module.op(op).name) == "func.func" {
                        functions.push(op);
                    }
                }
            }
        }
    }

    let mut sites: Vec<(Anchor, ValueId)> = Vec::new();
    for f in functions {
        let ops = ops_under(module, f);
        let entry_block = module
            .op(f)
            .regions
            .first()
            .and_then(|&r| module.region(r).blocks.first().copied());

        // Collect all owned buffers created by bufferization inside `f`.
        let mut cands: Vec<ValueId> = Vec::new();
        let mut seen: AHashSet<ValueId> = AHashSet::new();
        let is_memref = |v: ValueId| {
            matches!(
                ctx.get_type(module.value(v).ty.base()),
                Some(Type::Memref { .. } | Type::Unranked { memref: true, .. })
            )
        };
        for &op in &ops {
            let d = module.op(op);
            let name = module.get_string(d.name);
            let is_new_alloc = name == "memref.alloc" && !pre_allocs.contains(&op);
            let is_new_cast = name == "memref.cast" && !pre_casts.contains(&op);
            let produces_owned = is_new_alloc
                || is_new_cast
                || matches!(
                    name,
                    "func.call"
                        | "scf.for"
                        | "scf.while"
                        | "scf.parallel"
                        | "scf.forall"
                );
            if produces_owned {
                for &(r, _) in &d.results {
                    let from_buf = is_new_alloc
                        || (is_new_cast && d.operands.first().is_some_and(|u| seen.contains(&u.value)))
                        || tensor_vals.contains(&r);
                    if from_buf && is_memref(r) && seen.insert(r) {
                        cands.push(r);
                    }
                }
            }
            // Loop / branch block arguments that were originally tensors carry owned buffers
            // (excluding function entry params, which are `{borrow}`, and `scf.forall` shared_outs,
            // which are borrowed views of the caller's output buffer).
            for &r in &d.regions {
                if name == "scf.forall" {
                    continue;
                }
                for &b in &module.region(r).blocks {
                    if Some(b) == entry_block {
                        continue;
                    }
                    for &arg in &module.block(b).args {
                        if tensor_vals.contains(&arg) && is_memref(arg) && seen.insert(arg) {
                            cands.push(arg);
                        }
                    }
                }
            }
        }
        // Also check non-entry blocks directly in `f`'s body region (CFG block args from tensor phis).
        if let Some(&body_reg) = module.op(f).regions.first() {
            for &b in module.region(body_reg).blocks.iter().skip(1) {
                for &arg in &module.block(b).args {
                    if tensor_vals.contains(&arg) && is_memref(arg) && seen.insert(arg) {
                        cands.push(arg);
                    }
                }
            }
        }
        if cands.is_empty() {
            continue;
        }

        // Build use map (memref values only) and per-block op positions for `f`.
        let mut users: AHashMap<ValueId, Vec<OpId>> = AHashMap::new();
        for &op in &ops {
            let d = module.op(op);
            for u in d
                .operands
                .iter()
                .chain(d.successors.iter().flat_map(|s| s.args.iter()))
            {
                if !is_memref(u.value) {
                    continue;
                }
                let list = users.entry(u.value).or_default();
                if list.last() != Some(&op) {
                    list.push(op);
                }
            }
        }
        let mut pos: AHashMap<OpId, usize> = AHashMap::new();
        for &op in std::iter::once(&f).chain(&ops) {
            for &r in &module.op(op).regions {
                for &b in &module.region(r).blocks {
                    for (i, bop) in module.block_ops(b).enumerate() {
                        pos.insert(bop, i);
                    }
                }
            }
        }

        // Whether `op` consumes (transfers ownership of) `v` (where `def_region` is `v`'s defining region).
        let consumes = |op: OpId, v: ValueId, def_region: RegionId| -> bool {
            let d = module.op(op);
            let name = module.get_string(d.name);
            match name {
                "memref.dealloc"
                | "memref.leak"
                | "memref.cast"
                | "func.return"
                | "scf.reduce.return"
                | "scf.reduce" => d.operands.iter().any(|u| u.value == v),
                "scf.yield" | "scf.condition" => {
                    module.block(d.parent).parent == def_region
                        && d.operands.iter().any(|u| u.value == v)
                }
                "cf.br" | "cf.cond_br" => d
                    .successors
                    .iter()
                    .any(|s| s.args.iter().any(|u| u.value == v)),
                "scf.for" => d.operands.iter().skip(3).any(|u| u.value == v),
                "scf.while" | "scf.forall" => d.operands.iter().any(|u| u.value == v),
                "scf.parallel" => {
                    let axes = d.operands.len().saturating_sub(d.results.len());
                    d.operands.iter().skip(axes).any(|u| u.value == v)
                }
                _ => false,
            }
        };

        let mut preds_cache: AHashMap<RegionId, AHashMap<BlockId, Vec<BlockId>>> = AHashMap::new();

        for v in cands {
            let (def_block, def_op) = match module.value(v).def {
                ValueDef::BlockArg { block, .. } => (block, None),
                ValueDef::OpResult { op, .. } => (module.op(op).parent, Some(op)),
                _ => continue,
            };
            let region = module.block(def_block).parent;

            // If `v` is directly consumed by any op in its defining region, check per-path.
            // Collect dependent views (`memref.subview`, `memref.cast`, etc.).
            let mut dep: AHashSet<ValueId> = AHashSet::new();
            dep.insert(v);
            let mut work = vec![v];
            while let Some(x) = work.pop() {
                for &op in users.get(&x).map_or(&[][..], |u| u.as_slice()) {
                    let d = module.op(op);
                    let name = module.get_string(d.name);
                    if matches!(
                        name,
                        "memref.subview"
                            | "memref.reinterpret_cast"
                            | "memref.reshape"
                            | "memref.transpose"
                            | "memref.collapse_shape"
                            | "memref.expand_shape"
                    ) {
                        for &(r, _) in &d.results {
                            if dep.insert(r) {
                                work.push(r);
                            }
                        }
                    }
                }
            }

            // Climb an op to the top-level op inside `region`.
            let climb = |op: OpId, reg: RegionId| -> Option<(BlockId, OpId)> {
                let mut cur = op;
                loop {
                    let b = module.op(cur).parent;
                    if !b.is_valid() {
                        return None;
                    }
                    let r = module.block(b).parent;
                    if r == reg {
                        return Some((b, cur));
                    }
                    let owner = module.region(r).parent;
                    if !owner.is_valid() || owner == cur {
                        return None;
                    }
                    cur = owner;
                }
            };

            let mut mentions: AHashMap<BlockId, Vec<OpId>> = AHashMap::new();
            let mut consumed_blocks: AHashSet<BlockId> = AHashSet::new();
            for &y in &dep {
                for &op in users.get(&y).map_or(&[][..], |u| u.as_slice()) {
                    if let Some((b, top)) = climb(op, region) {
                        mentions.entry(b).or_default().push(top);
                        if y == v && consumes(op, v, region) {
                            consumed_blocks.insert(b);
                        }
                    }
                }
            }
            if let Some(op) = def_op
                && module.op(op).parent == def_block
            {
                mentions.entry(def_block).or_default().push(op);
            }

            let region_preds = preds_cache.entry(region).or_insert_with(|| {
                let mut map: AHashMap<BlockId, Vec<BlockId>> = AHashMap::new();
                for &b in &module.region(region).blocks {
                    let tail = module.block_tail(b);
                    if tail.is_valid() {
                        for s in &module.op(tail).successors {
                            map.entry(s.block).or_default().push(b);
                        }
                    }
                }
                map
            });

            let mut live_in: AHashSet<BlockId> = AHashSet::new();
            let mut stack: Vec<BlockId> = Vec::new();
            for b in mentions.keys().copied().filter(|b| *b != def_block) {
                if live_in.insert(b) {
                    stack.push(b);
                }
            }
            while let Some(b) = stack.pop() {
                for &p in region_preds.get(&b).map_or(&[][..], |p| p.as_slice()) {
                    if p != def_block && live_in.insert(p) {
                        stack.push(p);
                    }
                }
            }

            let mut scope: Vec<BlockId> = live_in.iter().copied().collect();
            scope.push(def_block);
            for b in scope {
                if consumed_blocks.contains(&b) {
                    continue;
                }
                let tail = module.block_tail(b);
                let succs = if tail.is_valid() {
                    module.op(tail).successors.len()
                } else {
                    0
                };
                let live_out = tail.is_valid()
                    && module
                        .op(tail)
                        .successors
                        .iter()
                        .any(|s| live_in.contains(&s.block));
                let here = mentions.get(&b);
                if !live_out {
                    let last = here.and_then(|m| {
                        m.iter()
                            .copied()
                            .max_by_key(|o| pos.get(o).copied().unwrap_or(0))
                    });
                    // If the last use is a multi-arm region op (`scf.index_switch` / `scf.execute_region`)
                    // where at least one arm consumes `v` via `scf.yield`, deallocate `v` inside each arm
                    // that does NOT consume `v` (instead of after the op, which would double-use on the moving arm).
                    if let Some(last_op) = last
                        && matches!(
                            module.get_string(module.op(last_op).name),
                            "scf.index_switch" | "scf.execute_region"
                        )
                        && !module.op(last_op).regions.is_empty()
                    {
                        let regions = &module.op(last_op).regions;
                        let arm_consumed: Vec<bool> = regions
                            .iter()
                            .map(|&arm| {
                                module.region(arm).blocks.iter().any(|&ab| {
                                    module.block_ops(ab).any(|aop| consumes(aop, v, arm))
                                })
                            })
                            .collect();
                        if arm_consumed.iter().any(|&c| c) {
                            for (&arm, &was_consumed) in regions.iter().zip(&arm_consumed) {
                                if was_consumed {
                                    continue;
                                }
                                let Some(&entry) = module.region(arm).blocks.first() else {
                                    continue;
                                };
                                // Find last use of `dep` (including inside nested loops/regions) in this arm's entry block.
                                let mut last_in_arm: Option<OpId> = None;
                                for &y in &dep {
                                    for &uop in users.get(&y).map_or(&[][..], |u| u.as_slice()) {
                                        if let Some((ab, top)) = climb(uop, arm)
                                            && ab == entry
                                        {
                                            let p = pos.get(&top).copied().unwrap_or(0);
                                            if last_in_arm.is_none_or(|prev| p > pos.get(&prev).copied().unwrap_or(0)) {
                                                last_in_arm = Some(top);
                                            }
                                        }
                                    }
                                }
                                let anchor = match last_in_arm {
                                    Some(lo) => {
                                        let next = module.op(lo).next;
                                        if next.is_valid() { next } else { continue }
                                    }
                                    None => {
                                        let head = module.block(entry).head;
                                        if head.is_valid() { head } else { continue }
                                    }
                                };
                                sites.push((Anchor::Before(anchor), v));
                            }
                            continue;
                        }
                    }
                    let anchor = match last {
                        Some(last) => {
                            let next = module.op(last).next;
                            if !next.is_valid() {
                                continue;
                            }
                            next
                        }
                        None => {
                            let head = module.block(b).head;
                            if !head.is_valid() {
                                continue;
                            }
                            head
                        }
                    };
                    sites.push((Anchor::Before(anchor), v));
                } else {
                    if here.is_some_and(|m| m.contains(&tail)) {
                        continue;
                    }
                    for (i, s) in module.op(tail).successors.iter().enumerate() {
                        if live_in.contains(&s.block) {
                            continue;
                        }
                        let anchor = if succs == 1 {
                            Anchor::Before(tail)
                        } else {
                            Anchor::Edge { term: tail, succ: i }
                        };
                        sites.push((anchor, v));
                    }
                }
            }
        }
    }

    if sites.is_empty() {
        return Ok(());
    }
    let ctx_shared = cx.ctx_shared();
    let mut ed = cx.edit()?;
    sites.sort_by(|a, b| {
        ed.module()
            .value(b.1)
            .name_span
            .cmp(&ed.module().value(a.1).name_span)
    });
    let mut edges: Vec<((OpId, usize), Vec<ValueId>)> = Vec::new();
    let mut edge_idx: AHashMap<(OpId, usize), usize> = AHashMap::new();
    for (anchor, v) in sites {
        match anchor {
            Anchor::Before(op) => {
                ed.create_op_at(ctx_shared, Place::Before(op), "memref.dealloc", &[v], &[], &[], &[]);
            }
            Anchor::Edge { term, succ } => {
                let key = (term, succ);
                if let Some(&i) = edge_idx.get(&key) {
                    edges[i].1.push(v);
                } else {
                    let i = edges.len();
                    edge_idx.insert(key, i);
                    edges.push((key, vec![v]));
                }
            }
        }
    }
    for ((term, succ), list) in edges {
        let pred = ed.module().op(term).parent;
        let region = ed.module().block(pred).parent;
        let (to, args): (BlockId, Vec<ValueId>) = {
            let s = &ed.module().op(term).successors[succ];
            (s.block, s.args.iter().map(|u| u.value).collect())
        };
        let block = ed.create_block(region, Some(pred), &[]);
        for v in list {
            ed.create_op_at(ctx_shared, Place::End(block), "memref.dealloc", &[v], &[], &[], &[]);
        }
        ed.create_op_at(ctx_shared, Place::End(block), "cf.br", &[], &[], &[], &[(to, args.as_slice())]);
        ed.retarget_successor(term, succ, block, &[]);
    }
    Ok(())
}

fn has_tensor(ctx: &Context, ty: TypeId) -> bool {
    match ctx.get_type(ty.base()) {
        Some(Type::Tensor { .. }) => true,
        Some(Type::Func(sig)) => sig
            .inputs
            .iter()
            .chain(&sig.outputs)
            .any(|t| has_tensor(ctx, *t)),
        _ => false,
    }
}

/// The ops allowed to take or give a tensor.
fn bufferizable(name: &str) -> bool {
    name.starts_with("tensor.")
        || name.starts_with("linalg.")
        || matches!(
            name,
            "bufferization.to_buffer"
                | "scf.forall"
                | "scf.forall.in_parallel"
                | "func.call"
                | "func.return"
                | "cf.br"
                | "cf.cond_br"
                | "scf.yield"
                | "scf.index_switch"
                | "scf.while"
                | "scf.condition"
                | "scf.for"
                | "scf.parallel"
                | "scf.reduce"
                | "scf.reduce.return"
                | "affine.for"
                | "affine.yield"
        )
}

/// Decides, for each insert and return, whether it may use the buffer it is given; or says which ops cannot be bufferized.
fn analyse(module: &Module, ctx: &Context, root: OpId) -> Result<Plan, Vec<(OpId, String)>> {
    let ops = ops_under(module, root);
    let mut bad: Vec<(OpId, String)> = Vec::new();
    let mut uses: AHashMap<ValueId, Vec<OpId>> = AHashMap::new();
    for &op in &ops {
        let d = module.op(op);
        let name = module.get_string(d.name);
        let touches = d
            .operands
            .iter()
            .map(|u| module.value(u.value).ty)
            .chain(d.results.iter().map(|(r, _)| module.value(*r).ty))
            .any(|t| has_tensor(ctx, t));
        if touches && !bufferizable(name) {
            bad.push((
                op,
                "an op on tensors that has no buffer form yet".to_owned(),
            ));
        }
        if name == "tensor.pack" && d.operands.len() == 2 {
            // without a padding value only whole tiles: a static dimension has to be a multiple of its tile
            let (plain, tiles, positions) = (
                if name == "tensor.pack" {
                    d.operands.first()
                } else {
                    d.operands.get(1)
                }
                .map(|u| module.value(u.value).ty),
                crate::parser::dialects::shaped::list_attr(ctx, module, d, "inner_tiles")
                    .unwrap_or_default(),
                crate::parser::dialects::shaped::list_attr(ctx, module, d, "inner_dims_pos")
                    .unwrap_or_default(),
            );
            let int = |a: &AttrValue| match a {
                AttrValue::Int(id, _) => module.get_int(*id).and_then(|n| i64::try_from(n).ok()),
                _ => None,
            };
            if let Some(Type::Tensor { dims, .. }) = plain.and_then(|t| ctx.get_type(t.base())) {
                for (pos, tile) in positions.iter().zip(&tiles) {
                    if let (Some(p), Some(t)) = (int(pos), int(tile)) {
                        if dims
                            .get(p as usize)
                            .and_then(|d| d.value())
                            .is_some_and(|n| t == 0 || n as i64 % t != 0)
                        {
                            bad.push((op, "a dimension that is not a whole number of tiles has no buffer form yet".to_owned()));
                        }
                    }
                }
            }
        }
        // (a splat that is given its sizes is a loop, whatever the shape: only the ones written out element by element have a limit)
        let sized_splat = name == "tensor.splat" && d.operands.len() > 1;
        if (name == "tensor.splat" && !sized_splat) || name == "tensor.from_elements" {
            let ty = d.results.first().map(|(r, _)| module.value(*r).ty);
            if elements(ctx, ty).is_none() {
                bad.push((op, "its shape has to be known".to_owned()));
            }
        }
        for u in d
            .operands
            .iter()
            .chain(d.successors.iter().flat_map(|s| s.args.iter()))
        {
            uses.entry(u.value).or_default().push(op);
        }
    }
    if !bad.is_empty() {
        return Err(bad);
    }
    // a buffer this function made, and that nobody else holds yet
    let made_here = |v: ValueId| -> bool {
        use crate::parser::ir::value::ValueDef;
        match module.value(v).def {
            ValueDef::OpResult { op } => module.get_string(module.op(op).name).starts_with("linalg.") || matches!(
                module.get_string(module.op(op).name),
                "tensor.empty"
                    | "tensor.from_elements"
                    | "tensor.splat"
                    | "tensor.insert"
                    | "tensor.insert_slice"
                    | "tensor.extract_slice"
                    | "tensor.concat"
                    | "tensor.collapse_shape"
                    | "tensor.expand_shape"
                    | "tensor.reshape"
                    | "tensor.generate"
                    | "tensor.pad"
                    | "scf.forall"
                    | "scf.for"
                    | "scf.parallel"
                    | "func.call"
            ),
            _ => false,
        }
    };
    // a value a loop carries is ours alone when what it starts as is, and every round hands on a buffer made there: the
    // body may then write it where it is
    let carried = |v: ValueId| -> bool {
        use crate::parser::ir::value::ValueDef;
        let ValueDef::BlockArg { block, index } = module.value(v).def else {
            return false;
        };
        let region = module.block(block).parent;
        let owner = module.region(region).parent;
        if !owner.is_valid()
            || module.get_string(module.op(owner).name) != "scf.for"
            || index == 0
            || module.region(region).blocks.first() != Some(&block)
        {
            return false;
        }
        let j = index as usize - 1;
        let d = module.op(owner);
        let Some(start) = d
            .operands
            .len()
            .checked_sub(d.results.len())
            .and_then(|first| d.operands.get(first + j))
            .map(|u| u.value)
        else {
            return false;
        };
        if !made_here(start) || uses.get(&start).is_none_or(|u| u.len() != 1) {
            return false;
        }
        module.region(region).blocks.iter().all(|&b| {
            let tail = module.block_tail(b);
            !tail.is_valid()
                || module.get_string(module.op(tail).name) != "scf.yield"
                || module.op(tail).operands.get(j).is_some_and(|u| {
                    made_here(u.value) && uses.get(&u.value).is_some_and(|x| x.len() == 1)
                })
        })
    };
    let fresh = |v: ValueId| -> bool { made_here(v) || carried(v) };
    let mut plan = Plan::default();
    for &op in &ops {
        let d = module.op(op);
        match module.get_string(d.name) {
            "scf.for" | "scf.parallel" => {
                let first = d.operands.len().saturating_sub(d.results.len());
                for (j, u) in d.operands.iter().enumerate().skip(first) {
                    let _ = j;
                    if has_tensor(ctx, module.value(u.value).ty)
                        && !(made_here(u.value) && uses.get(&u.value).is_some_and(|x| x.len() == 1))
                    {
                        plan.for_copy.insert((op, j));
                    }
                }
            }
            "scf.forall" => {
                let r = d.results.len();
                let first = d.operands.len().saturating_sub(r);
                for j in 0..r {
                    if let Some(t) = d.operands.get(first + j).map(|u| u.value) {
                        if fresh(t) && uses.get(&t).is_some_and(|u| u.len() == 1) {
                            plan.forall_in_place.insert((op, j));
                        }
                    }
                }
            }
            "tensor.insert" | "tensor.insert_slice" | "tensor.scatter" => {
                if let Some(t) = d.operands.get(1).map(|u| u.value) {
                    if fresh(t) && uses.get(&t).is_some_and(|u| u.len() == 1) {
                        plan.in_place.insert(op);
                    }
                }
            }
            "func.return" => {
                for (i, u) in d
                    .operands
                    .iter()
                    .enumerate()
                    .filter(|(_, u)| has_tensor(ctx, module.value(u.value).ty))
                {
                    // others may read it before the function returns, but not keep it
                    let kept = uses.get(&u.value).is_some_and(|all| {
                        all.iter().any(|&o| {
                            o != op
                                && !matches!(
                                    module.get_string(module.op(o).name),
                                    "tensor.extract" | "tensor.dim" | "func.call"
                                )
                        }) || d.operands.iter().filter(|x| x.value == u.value).count() > 1
                    });
                    if !fresh(u.value) || kept {
                        plan.copy_return.insert((op, i));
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
    let Some(Type::Tensor { dims, .. }) = ctx.get_type(ty?.base()) else {
        return None;
    };
    dims.iter().try_fold(1i64, |n, d| {
        d.value()
            .and_then(|k| n.checked_mul(i64::try_from(k).ok()?))
    })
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
            Some(Type::Tensor { elem, dims, .. }) => ctx.intern_type(Type::Memref {
                elem,
                dims,
                attrs: AttrId::INVALID,
            }),
            Some(Type::Func(sig)) if has_tensor(ctx, base) => {
                ctx.intern_type(Type::Func(TypeSig {
                    inputs: sig.inputs.iter().map(|t| self.convert(ctx, *t)).collect(),
                    outputs: sig.outputs.iter().map(|t| self.convert(ctx, *t)).collect(),
                }))
            }
            _ => base,
        };
        let new = if ty.is_const() { new.with_const() } else { new };
        self.done.insert(ty, new);
        new
    }
}

/// `existing` (a list of one dictionary per position) with `mode` added where one is given.
fn modes(
    module: &Module,
    ctx: &Context,
    existing: Option<&AttrValue>,
    wanted: Vec<Option<&'static str>>,
) -> AttrValue {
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
    set.on("tensor.empty")
        .named("bufferize-empty")
        .run(|rw, op| {
            let ty = rw.module().value(rw.results(op)[0]).ty;
            let sizes: Vec<ValueId> = rw
                .module()
                .op(op)
                .operands
                .iter()
                .map(|u| u.value)
                .collect();
            rw.replace_with(op, OpSpec::new("memref.alloc").operands(&sizes).result(ty))
        });
    set.on("tensor.extract")
        .named("bufferize-extract")
        .run(|rw, op| {
            let ty = rw.module().value(rw.results(op)[0]).ty;
            let ops: Vec<ValueId> = rw
                .module()
                .op(op)
                .operands
                .iter()
                .map(|u| u.value)
                .collect();
            rw.replace_with(op, OpSpec::new("memref.load").operands(&ops).result(ty))
        });
    set.on("tensor.dim").named("bufferize-dim").run(|rw, op| {
        let ty = rw.module().value(rw.results(op)[0]).ty;
        let ops: Vec<ValueId> = rw
            .module()
            .op(op)
            .operands
            .iter()
            .map(|u| u.value)
            .collect();
        rw.replace_with(op, OpSpec::new("memref.dim").operands(&ops).result(ty))
    });
    // the buffer of a tensor is what the tensor became
    set.on("bufferization.to_buffer").named("bufferize-to-buffer").run(|rw, op| {
        let [buffer] = rw.operands::<1>(op)?;
        let want = rw.module().value(rw.results(op)[0]).ty;
        if rw.module().value(buffer).ty == want {
            return rw.replace(op, &[buffer]);
        }
        rw.replace_with(op, OpSpec::new("memref.cast").operand(buffer).result(want))
    });
    set.on("tensor.cast").named("bufferize-cast").run(|rw, op| {
        let ty = rw.module().value(rw.results(op)[0]).ty;
        let ops: Vec<ValueId> = rw
            .module()
            .op(op)
            .operands
            .iter()
            .map(|u| u.value)
            .collect();
        rw.replace_with(op, OpSpec::new("memref.cast").operands(&ops).result(ty))
    });
    set.on("tensor.from_elements")
        .named("bufferize-from-elements")
        .run(|rw, op| {
            let ty = rw.module().value(rw.results(op)[0]).ty;
            let values: Vec<ValueId> = rw
                .module()
                .op(op)
                .operands
                .iter()
                .map(|u| u.value)
                .collect();
            let buffer = alloc_for(rw, op, ty, &[]);
            let shape = static_shape(rw.ctx(), ty)?;
            for (n, v) in values.iter().enumerate() {
                let at = coords(&shape, n as i64);
                store_at(rw, op, *v, buffer, &at);
            }
            rw.replace(op, &[buffer])
        });
    set.on("tensor.splat")
        .named("bufferize-splat")
        .run(|rw, op| {
            let ty = rw.module().value(rw.results(op)[0]).ty;
            let v = rw.module().op(op).operands.first()?.value;
            // a `?` in the shape: the sizes come with the op, and a loop over every index stores the value
            let sizes: Vec<ValueId> = rw.module().op(op).operands.iter().skip(1).map(|u| u.value).collect();
            if !sizes.is_empty() {
                let dims = memref_dims(rw.ctx(), ty)?;
                let buffer = alloc_for(rw, op, ty, &sizes);
                let mut next = sizes.iter().copied();
                let mut bounds = Vec::new();
                for d in &dims {
                    bounds.push(match d.value().and_then(|n| i64::try_from(n).ok()) {
                        Some(n) => index_const(rw, op, n),
                        None => next.next()?,
                    });
                }
                element_loop(rw, op, &bounds, |rw, block, ivs| {
                    let mut operands = vec![v, buffer];
                    operands.extend_from_slice(ivs);
                    rw.create_at_end(block, OpSpec::new("memref.store").operands(&operands));
                    Some(())
                })?;
                return rw.replace(op, &[buffer]);
            }
            let buffer = alloc_for(rw, op, ty, &[]);
            let shape = static_shape(rw.ctx(), ty)?;
            let total: i64 = shape.iter().product();
            if total > SPLAT_LIMIT {
                // a large splat is a loop over every index, not a store each
                let bounds: Vec<ValueId> = shape.iter().map(|&n| index_const(rw, op, n)).collect();
                element_loop(rw, op, &bounds, |rw, block, ivs| {
                    let mut operands = vec![v, buffer];
                    operands.extend_from_slice(ivs);
                    rw.create_at_end(block, OpSpec::new("memref.store").operands(&operands));
                    Some(())
                })?;
                return rw.replace(op, &[buffer]);
            }
            for n in 0..total {
                let at = coords(&shape, n);
                store_at(rw, op, v, buffer, &at);
            }
            rw.replace(op, &[buffer])
        });
    let p = Arc::clone(plan);
    set.on("tensor.insert")
        .named("bufferize-insert")
        .run(move |rw, op| {
            let ops: Vec<ValueId> = rw
                .module()
                .op(op)
                .operands
                .iter()
                .map(|u| u.value)
                .collect();
            let (v, t) = (*ops.first()?, *ops.get(1)?);
            let indices = &ops[2..];
            let into = if p.in_place.contains(&op) {
                t
            } else {
                copy_of(rw, op, t)
            };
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
    set.on("tensor.extract_slice")
        .named("bufferize-extract-slice")
        .run(|rw, op| {
            let src = rw.module().op(op).operands.first()?.value;
            let ty = rw.module().value(rw.results(op)[0]).ty;
            let entries = slice_entries(rw, op, 1)?;
            if memref_dims(rw.ctx(), ty)?.len()
                != memref_dims(rw.ctx(), rw.module().value(src).ty)?.len()
            {
                let buffer = extract_reduced(rw, op, src, ty, &entries)?;
                return rw.replace(op, &[buffer]);
            }
            let dynamic: Vec<ValueId> = entries[1]
                .iter()
                .filter_map(|e| {
                    if let Entry::Value(v) = e {
                        Some(*v)
                    } else {
                        None
                    }
                })
                .collect();
            let buffer = alloc_for(rw, op, ty, &dynamic);
            let view = view_of(rw, op, src, &entries);
            rw.create_before(op, OpSpec::new("memref.copy").operands(&[view, buffer]));
            rw.replace(op, &[buffer])
        });
    let p = Arc::clone(plan);
    set.on("tensor.insert_slice")
        .named("bufferize-insert-slice")
        .run(move |rw, op| {
            let ops: Vec<ValueId> = rw
                .module()
                .op(op)
                .operands
                .iter()
                .map(|u| u.value)
                .collect();
            let (src, dst) = (*ops.first()?, *ops.get(1)?);
            let entries = slice_entries(rw, op, 2)?;
            let target = if p.in_place.contains(&op) {
                dst
            } else {
                copy_of(rw, op, dst)
            };
            let src_dims = memref_dims(rw.ctx(), rw.module().value(src).ty)?;
            if src_dims.len() != memref_dims(rw.ctx(), rw.module().value(dst).ty)?.len() {
                // a slice with fewer dimensions: its elements go where the sizes that are not 1 say
                let map = kept_dims(&entries[1], &src_dims)?;
                let bounds = extents(rw, op, src)?;
                element_loop(rw, op, &bounds, |rw, block, ivs| {
                    let at = slice_position(rw, block, &entries, &map, ivs);
                    let value = load_in(rw, block, src, ivs)?;
                    store_in(rw, block, value, target, &at);
                    Some(())
                })?;
                return rw.replace(op, &[target]);
            }
            let view = view_of(rw, op, target, &entries);
            rw.create_before(op, OpSpec::new("memref.copy").operands(&[src, view]));
            rw.replace(op, &[target])
        });
    set.on("tensor.bitcast")
        .named("bufferize-bitcast")
        .run(|rw, op| {
            let src = rw.module().op(op).operands.first()?.value;
            let ty = rw.module().value(rw.results(op)[0]).ty;
            let bounds = extents(rw, op, src)?;
            let dims = memref_dims(rw.ctx(), ty)?;
            let dynamic: Vec<ValueId> = dims
                .iter()
                .enumerate()
                .filter(|(_, d)| !d.is_fixed())
                .map(|(k, _)| bounds[k])
                .collect();
            let buffer = alloc_for(rw, op, ty, &dynamic);
            let to = element_type(rw, buffer)?;
            element_loop(rw, op, &bounds, |rw, block, ivs| {
                let value = load_in(rw, block, src, ivs)?;
                let cast = made_in(
                    rw,
                    block,
                    OpSpec::new("arith.bitcast").operand(value).result(to),
                );
                store_in(rw, block, cast, buffer, ivs);
                Some(())
            })?;
            rw.replace(op, &[buffer])
        });
    set.on("tensor.gather")
        .named("bufferize-gather")
        .run(|rw, op| {
            let given: Vec<ValueId> = rw
                .module()
                .op(op)
                .operands
                .iter()
                .map(|u| u.value)
                .collect();
            let (src, indices) = (*given.first()?, *given.get(1)?);
            let ty = rw.module().value(rw.results(op)[0]).ty;
            let gather = int_attr_list(rw, op, "gather_dims");
            let (src_rank, result_dims) = (
                memref_dims(rw.ctx(), rw.module().value(src).ty)?.len(),
                memref_dims(rw.ctx(), ty)?,
            );
            let batch = memref_dims(rw.ctx(), rw.module().value(indices).ty)?
                .len()
                .checked_sub(1)?;
            let unit_form = if result_dims.len() == batch + src_rank - gather.len() {
                false
            } else if result_dims.len() == batch + src_rank {
                true
            } else {
                return None;
            };
            // the sizes of the result: a batch dimension is the index tensor's, the others are the source's
            let (index_sizes, src_sizes) = (extents(rw, op, indices)?, extents(rw, op, src)?);
            let mut bounds = index_sizes[..batch].to_vec();
            for d in 0..src_rank {
                if !gather.iter().any(|&g| g as usize == d) || unit_form {
                    bounds.push(src_sizes[d]);
                }
            }
            let dynamic: Vec<ValueId> = result_dims
                .iter()
                .enumerate()
                .filter(|(_, d)| !d.is_fixed())
                .map(|(k, _)| bounds[k])
                .collect();
            let buffer = alloc_for(rw, op, ty, &dynamic);
            element_loop(rw, op, &bounds, |rw, block, ivs| {
                let at =
                    indexed_position(rw, block, indices, batch, &gather, src_rank, ivs, unit_form)?;
                let value = load_in(rw, block, src, &at)?;
                store_in(rw, block, value, buffer, ivs);
                Some(())
            })?;
            rw.replace(op, &[buffer])
        });
    let p = Arc::clone(plan);
    set.on("tensor.scatter")
        .named("bufferize-scatter")
        .run(move |rw, op| {
            let given: Vec<ValueId> = rw
                .module()
                .op(op)
                .operands
                .iter()
                .map(|u| u.value)
                .collect();
            let (value, dest, indices) = (*given.first()?, *given.get(1)?, *given.get(2)?);
            let scatter = int_attr_list(rw, op, "scatter_dims");
            let dest_rank = memref_dims(rw.ctx(), rw.module().value(dest).ty)?.len();
            let value_rank = memref_dims(rw.ctx(), rw.module().value(value).ty)?.len();
            let batch = memref_dims(rw.ctx(), rw.module().value(indices).ty)?
                .len()
                .checked_sub(1)?;
            let unit_form = if value_rank == batch + dest_rank - scatter.len() {
                false
            } else if value_rank == batch + dest_rank {
                true
            } else {
                return None;
            };
            let target = if p.in_place.contains(&op) {
                dest
            } else {
                copy_of(rw, op, dest)
            };
            let bounds = extents(rw, op, value)?;
            element_loop(rw, op, &bounds, |rw, block, ivs| {
                let at = indexed_position(
                    rw, block, indices, batch, &scatter, dest_rank, ivs, unit_form,
                )?;
                let element = load_in(rw, block, value, ivs)?;
                store_in(rw, block, element, target, &at);
                Some(())
            })?;
            rw.replace(op, &[target])
        });
    // a `linalg` op on tensors writes into a copy of each of its outputs; the results are the copies, and the op is then the one on buffers
    for &name in crate::parser::ir::dialect::dialect::IrDialect::valid_ops(&crate::parser::dialects::linalg::LinalgDialect::default()) {
        if matches!(name, "linalg.yield" | "linalg.index" | "linalg.pack" | "linalg.unpack") {
            continue;
        }
        set.on(name).named("bufferize-linalg").run(|rw, op| {
            let results = rw.results(op);
            if results.is_empty() {
                return None;
            }
            let given: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
            let first_out = given.len().checked_sub(results.len())?;
            let mut operands = given[..first_out].to_vec();
            let mut copies = Vec::new();
            for &out in &given[first_out..] {
                let copy = copy_of(rw, op, out);
                copies.push(copy);
                operands.push(copy);
            }
            rw.clone_op(op, &operands, &[]);
            rw.replace(op, &copies)
        });
    }
    for (op_name, packing) in [("tensor.pack", true), ("tensor.unpack", false)] {
        set.on(op_name).named("bufferize-pack").run(move |rw, op| bufferize_pack(rw, op, packing));
    }
    set.on("tensor.concat")
        .named("bufferize-concat")
        .run(|rw, op| {
            let ops: Vec<ValueId> = rw
                .module()
                .op(op)
                .operands
                .iter()
                .map(|u| u.value)
                .collect();
            let ty = rw.module().value(rw.results(op)[0]).ty;
            let dim = match rw.m().attr(op, "dim") {
                Some(AttrValue::Int(id, _)) => rw
                    .module()
                    .get_int(*id)
                    .and_then(|n| usize::try_from(n).ok())?,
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
    // a loop starts from a buffer of its own: what is not the loop's to write is copied first
    for (name, label) in [
        ("scf.for", "bufferize-for"),
        ("scf.parallel", "bufferize-parallel"),
    ] {
        let p = Arc::clone(plan);
        set.on(name).named(label).run(move |rw, op| {
            let n = rw.module().op(op).operands.len();
            let mut changed = false;
            for j in 0..n {
                if p.for_copy.remove(&(op, j)).is_some() {
                    let start = rw.module().op(op).operands[j].value;
                    let copy = copy_of(rw, op, start);
                    rw.modify(op, |m| m.set_operand(j, copy))?;
                    changed = true;
                }
            }
            changed.then_some(())
        });
    }
    let p = Arc::clone(plan);
    set.on("scf.forall")
        .named("bufferize-forall")
        .run(move |rw, op| {
            let results = rw.results(op).len();
            if results == 0 {
                return None;
            }
            let operands: Vec<ValueId> = rw
                .module()
                .op(op)
                .operands
                .iter()
                .map(|u| u.value)
                .collect();
            let region = *rw.module().op(op).regions.first()?;
            let entry = *rw.module().region(region).blocks.first()?;
            let args = rw.block_args(entry);
            let ivs = args.len().checked_sub(results)?;
            let (bounds, inits) = operands.split_at(operands.len().checked_sub(results)?);
            // each shared tensor is written where it is, if it is ours alone, and in a copy if it is not
            let mut buffers = Vec::new();
            for (i, init) in inits.iter().enumerate() {
                buffers.push(if p.forall_in_place.contains(&(op, i)) {
                    *init
                } else {
                    copy_of(rw, op, *init)
                });
            }
            let each = rw.create_before(op, OpSpec::new("scf.forall").operands(bounds));
            let region = rw.adopt_region(each, op, 0)?;
            for i in (0..results).rev() {
                rw.replace_all_uses(args[ivs + i], buffers[i]);
                rw.editor.remove_block_arg(entry, ivs + i, &[]);
            }
            // `in_parallel` holds the slices every iteration writes: each is a copy into a view of the buffer
            for block in rw.blocks_of(region) {
                let Some(term) = rw.terminator(block).filter(|&t| {
                    rw.module().get_string(rw.module().op(t).name) == "scf.forall.in_parallel"
                }) else {
                    continue;
                };
                let inner = *rw.module().op(term).regions.first()?;
                for b in rw.blocks_of(inner) {
                    let inserts: Vec<OpId> = rw.module().block_ops(b).collect();
                    for insert in inserts {
                        if rw.module().get_string(rw.module().op(insert).name)
                            != "tensor.parallel_insert_slice"
                        {
                            continue;
                        }
                        let given: Vec<ValueId> = rw
                            .module()
                            .op(insert)
                            .operands
                            .iter()
                            .map(|u| u.value)
                            .collect();
                        let (src, dest) = (*given.first()?, *given.get(1)?);
                        let entries = slice_entries(rw, insert, 2)?;
                        let view = view_of(rw, term, dest, &entries);
                        rw.create_before(term, OpSpec::new("memref.copy").operands(&[src, view]));
                    }
                }
                // what the forall gives is written in place now: it ends as one that gives nothing does
                let end = rw.create_before(term, OpSpec::new("scf.forall.in_parallel"));
                rw.create_graph_region(end);
                rw.erase(term);
            }
            rw.replace(op, &buffers)
        });
    set.on("tensor.generate")
        .named("bufferize-generate")
        .run(|rw, op| {
            let extents: Vec<ValueId> = rw
                .module()
                .op(op)
                .operands
                .iter()
                .map(|u| u.value)
                .collect();
            let ty = rw.module().value(rw.results(op)[0]).ty;
            let dims = memref_dims(rw.ctx(), ty)?;
            if dims.is_empty() {
                return None;
            }
            let buffer = alloc_for(rw, op, ty, &extents);
            let mut next = extents.iter().copied();
            let mut bounds = Vec::new();
            for d in &dims {
                bounds.push(match d.value().and_then(|n| i64::try_from(n).ok()) {
                    Some(n) => index_const(rw, op, n),
                    None => next.next()?,
                });
            }
            // the region becomes the body of a loop over every index, storing what it yields
            let each = rw.create_before(op, OpSpec::new("scf.forall").operands(&bounds));
            let region = rw.adopt_region(each, op, 0)?;
            fill_yields(rw, region, buffer)?;
            rw.replace(op, &[buffer])
        });
    set.on("tensor.pad").named("bufferize-pad").run(|rw, op| {
        let src = rw.module().op(op).operands.first()?.value;
        let ty = rw.module().value(rw.results(op)[0]).ty;
        let dims = memref_dims(rw.ctx(), ty)?;
        let src_dims = memref_dims(rw.ctx(), rw.module().value(src).ty)?;
        if dims.is_empty() || dims.len() != src_dims.len() {
            return None;
        }
        let mut lists = entry_lists(rw, op, &["static_low", "static_high"], 1)?.into_iter();
        let (low, high) = (lists.next()?, lists.next()?);
        // the size of a `?` dimension of the result: the source's with the padding on both sides
        let mut dynamic = Vec::new();
        for (k, d) in dims.iter().enumerate() {
            if d.is_fixed() {
                continue;
            }
            let mut size = extent(rw, op, src, k)?;
            for pad in [low[k], high[k]] {
                let pad = entry_value(rw, op, pad);
                size = index_binary(rw, op, "arith.addi", size, pad);
            }
            dynamic.push(size);
        }
        let buffer = alloc_for(rw, op, ty, &dynamic);
        let mut bounds = Vec::new();
        for k in 0..dims.len() {
            bounds.push(extent(rw, op, buffer, k)?);
        }
        let each = rw.create_before(op, OpSpec::new("scf.forall").operands(&bounds));
        let region = rw.adopt_region(each, op, 0)?;
        fill_yields(rw, region, buffer)?;
        // then the source goes where the low padding leaves room
        let mut sizes = Vec::new();
        for (k, d) in src_dims.iter().enumerate() {
            sizes.push(match d.value().and_then(|n| i64::try_from(n).ok()) {
                Some(n) => Entry::Static(n),
                None => Entry::Value(extent(rw, op, src, k)?),
            });
        }
        let strides = src_dims.iter().map(|_| Entry::Static(1)).collect();
        let view = view_of(rw, op, buffer, &[low, sizes, strides]);
        rw.create_before(op, OpSpec::new("memref.copy").operands(&[src, view]));
        rw.replace(op, &[buffer])
    });
    // a reshape is a view of the buffer with another shape; the tensor it gives is a buffer of its own, so it is copied
    for (from, to) in [
        ("tensor.collapse_shape", "memref.collapse_shape"),
        ("tensor.expand_shape", "memref.expand_shape"),
        ("tensor.reshape", "memref.reshape"),
    ] {
        set.on(from).named("bufferize-reshape").run(move |rw, op| {
            let ops: Vec<ValueId> = rw
                .module()
                .op(op)
                .operands
                .iter()
                .map(|u| u.value)
                .collect();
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
    set.on("func.return")
        .named("bufferize-return")
        .run(move |rw, op| {
            let mut changed = false;
            let n = rw.module().op(op).operands.len();
            for i in 0..n {
                // each copy is made once: the op is looked at again after it is edited
                if p.copy_return.remove(&(op, i)).is_some() {
                    let v = rw.module().op(op).operands[i].value;
                    let copy = copy_of(rw, op, v);
                    rw.modify(op, |m| m.set_operand(i, copy))?;
                    changed = true;
                }
            }
            changed.then_some(())
        });
}

/// `tensor.pack` and `tensor.unpack` (and `linalg.pack` and `linalg.unpack` on buffers, which write their destination): loops over the destination.
fn bufferize_pack(rw: &mut crate::parser::rewrite::Rewriter<'_, '_>, op: OpId, packing: bool) -> Option<()> {
    let given: Vec<ValueId> = rw
        .module()
        .op(op)
        .operands
        .iter()
        .map(|u| u.value)
        .collect();
    let (from, shape) = (*given.first()?, *given.get(1)?);
    let pad = given.get(2).copied();
    // a `linalg.pack` on buffers has no result: it writes the destination itself
    let in_place = rw.results(op).is_empty();
    let (positions, tiles, perm) = (
        int_attr_list(rw, op, "inner_dims_pos"),
        int_attr_list(rw, op, "inner_tiles"),
        int_attr_list(rw, op, "outer_dims_perm"),
    );
    let shape_sizes = extents(rw, op, shape)?;
    let buffer = if in_place {
        shape
    } else {
        let ty = rw.module().value(rw.results(op)[0]).ty;
        let dims = memref_dims(rw.ctx(), ty)?;
        let dynamic: Vec<ValueId> = dims
            .iter()
            .enumerate()
            .filter(|(_, d)| !d.is_fixed())
            .map(|(k, _)| shape_sizes[k])
            .collect();
        alloc_for(rw, op, ty, &dynamic)
    };
    // the outer position, on the packed side, of plain dimension `d`
    let outer_of = move |d: usize| -> usize {
        if perm.is_empty() { d } else { perm.iter().position(|&p| p as usize == d).unwrap_or(d) }
    };
    if packing {
        // the loop runs over the packed side (the destination); a tile that sticks out of the source takes the padding value
        let bounds = shape_sizes.clone();
        let plain_rank = bounds.len().checked_sub(tiles.len())?;
        let source_extents = extents(rw, op, from)?;
        let i1 = rw.ctx().intern_type(Type::Integer(1));
        let index = rw.ctx().intern_type(Type::Index);
        let ult = {
            let id = rw.module().intern_string("ult");
            rw.ctx().intern_attr(AttrValue::Str(id, TokenSpanIndex::INVALID))
        };
        element_loop(rw, op, &bounds, |rw, block, ivs| {
            let mut at = Vec::new();
            for d in 0..plain_rank {
                let o = ivs[outer_of(d)];
                at.push(match positions.iter().position(|&p| p as usize == d) {
                    Some(k) => {
                        let tile = const_in(rw, block, tiles[k]);
                        let base = bin_in(rw, block, "arith.muli", o, tile);
                        bin_in(rw, block, "arith.addi", base, ivs[plain_rank + k])
                    }
                    None => o,
                });
            }
            let Some(pad) = pad else {
                let value = load_in(rw, block, from, &at)?;
                store_in(rw, block, value, buffer, ivs);
                return Some(());
            };
            // in bounds: every index below the source's size; out of bounds the index is clamped for the load, and the padding is what is stored
            let mut inside: Option<ValueId> = None;
            let mut safe = Vec::new();
            let one = const_in(rw, block, 1);
            for d in 0..plain_rank {
                let below = made_in(rw, block, OpSpec::new("arith.cmpi").operands(&[at[d], source_extents[d]]).result(i1).attr("predicate", ult));
                let last = bin_in(rw, block, "arith.subi", source_extents[d], one);
                safe.push(made_in(rw, block, OpSpec::new("arith.select").operands(&[below, at[d], last]).result(index)));
                inside = Some(match inside {
                    None => below,
                    Some(all) => made_in(rw, block, OpSpec::new("arith.andi").operands(&[all, below]).result(i1)),
                });
            }
            let loaded = load_in(rw, block, from, &safe)?;
            let value = match inside {
                Some(all) => {
                    let elem = rw.module().value(pad).ty;
                    made_in(rw, block, OpSpec::new("arith.select").operands(&[all, loaded, pad]).result(elem))
                }
                None => loaded,
            };
            store_in(rw, block, value, buffer, ivs);
            Some(())
        })?;
    } else {
        // an unpack runs over the plain side (the destination): each element is read from its tile, so a partial tile at the edge is fine
        let bounds = shape_sizes.clone();
        let plain_rank = bounds.len();
        let packed_rank = plain_rank + tiles.len();
        element_loop(rw, op, &bounds, |rw, block, ivs| {
            let mut from_at = vec![ivs[0]; packed_rank];
            for d in 0..plain_rank {
                match positions.iter().position(|&p| p as usize == d) {
                    Some(k) => {
                        let tile = const_in(rw, block, tiles[k]);
                        from_at[outer_of(d)] = bin_in(rw, block, "arith.divui", ivs[d], tile);
                        from_at[plain_rank + k] = bin_in(rw, block, "arith.remui", ivs[d], tile);
                    }
                    None => from_at[outer_of(d)] = ivs[d],
                }
            }
            let value = load_in(rw, block, from, &from_at)?;
            store_in(rw, block, value, buffer, ivs);
            Some(())
        })?;
    }
    if in_place { rw.erase(op) } else { rw.replace(op, &[buffer]) }
}

/// `linalg.pack` and `linalg.unpack` on buffers.
pub(crate) fn memref_pack() -> PatternSet {
    let mut set = PatternSet::new();
    for (name, packing) in [("linalg.pack", true), ("linalg.unpack", false)] {
        set.on(name).named("bufferize-linalg-pack").run(move |rw, op| {
            if !rw.results(op).is_empty() {
                return None;
            }
            bufferize_pack(rw, op, packing)
        });
    }
    set
}

fn memref_dims(ctx: &Context, ty: TypeId) -> Option<Vec<crate::parser::ir::types::Dim>> {
    match ctx.get_type(ty.base())? {
        Type::Memref { dims, .. } => Some(dims.to_vec()),
        _ => None,
    }
}

/// The size of dimension `k` of `v` as a value: a constant for a fixed one, `memref.dim` for a `?`.
fn extent(
    rw: &mut crate::parser::rewrite::Rewriter<'_, '_>,
    before: OpId,
    v: ValueId,
    k: usize,
) -> Option<ValueId> {
    let dims = memref_dims(rw.ctx(), rw.module().value(v).ty)?;
    match dims.get(k)?.value().and_then(|n| i64::try_from(n).ok()) {
        Some(n) => Some(index_const(rw, before, n)),
        None => {
            let at = index_const(rw, before, k as i64);
            let index = rw.ctx().intern_type(Type::Index);
            let made = rw.create_before(
                before,
                OpSpec::new("memref.dim").operands(&[v, at]).result(index),
            );
            Some(rw.results(made)[0])
        }
    }
}

fn index_binary(
    rw: &mut crate::parser::rewrite::Rewriter<'_, '_>,
    before: OpId,
    name: &'static str,
    a: ValueId,
    b: ValueId,
) -> ValueId {
    let index = rw.ctx().intern_type(Type::Index);
    let made = rw.create_before(before, OpSpec::new(name).operands(&[a, b]).result(index));
    rw.results(made)[0]
}

/// An entry as a value.
fn entry_value(
    rw: &mut crate::parser::rewrite::Rewriter<'_, '_>,
    before: OpId,
    e: Entry,
) -> ValueId {
    match e {
        Entry::Static(n) => index_const(rw, before, n),
        Entry::Value(v) => v,
    }
}

/// A `scf.forall` over `bounds` before `before`, whose body `body` fills (it is given the block and the indices); the
/// loop's own `scf.yield` ends it.
fn element_loop(
    rw: &mut crate::parser::rewrite::Rewriter<'_, '_>,
    before: OpId,
    bounds: &[ValueId],
    body: impl FnOnce(
        &mut crate::parser::rewrite::Rewriter<'_, '_>,
        crate::parser::ir::ids::BlockId,
        &[ValueId],
    ) -> Option<()>,
) -> Option<()> {
    if bounds.is_empty() {
        return None;
    }
    let index = rw.ctx().intern_type(Type::Index);
    let each = rw.create_before(before, OpSpec::new("scf.forall").operands(bounds));
    let (_, block) = rw.create_region(each, &vec![index; bounds.len()]);
    let ivs: Vec<ValueId> = rw.block_args(block).to_vec();
    body(rw, block, &ivs)?;
    let end = rw.create_at_end(block, OpSpec::new("scf.forall.in_parallel"));
    rw.create_graph_region(end);
    Some(())
}

fn made_in(
    rw: &mut crate::parser::rewrite::Rewriter<'_, '_>,
    block: crate::parser::ir::ids::BlockId,
    spec: OpSpec,
) -> ValueId {
    let made = rw.create_at_end(block, spec);
    rw.results(made)
        .first()
        .copied()
        .unwrap_or(ValueId::INVALID)
}

fn const_in(
    rw: &mut crate::parser::rewrite::Rewriter<'_, '_>,
    block: crate::parser::ir::ids::BlockId,
    n: i64,
) -> ValueId {
    let index = rw.ctx().intern_type(Type::Index);
    let id = rw.module().intern_int(i128::from(n));
    let inner = rw
        .ctx()
        .intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
    let typed = rw.ctx().intern_attr(AttrValue::Typed {
        value: inner,
        ty: index,
        span: TokenSpanIndex::INVALID,
    });
    made_in(
        rw,
        block,
        OpSpec::new("arith.constant")
            .result(index)
            .attr("value", typed),
    )
}

fn bin_in(
    rw: &mut crate::parser::rewrite::Rewriter<'_, '_>,
    block: crate::parser::ir::ids::BlockId,
    name: &'static str,
    a: ValueId,
    b: ValueId,
) -> ValueId {
    let index = rw.ctx().intern_type(Type::Index);
    made_in(rw, block, OpSpec::new(name).operands(&[a, b]).result(index))
}

fn entry_in(
    rw: &mut crate::parser::rewrite::Rewriter<'_, '_>,
    block: crate::parser::ir::ids::BlockId,
    e: Entry,
) -> ValueId {
    match e {
        Entry::Static(n) => const_in(rw, block, n),
        Entry::Value(v) => v,
    }
}

fn element_type(rw: &crate::parser::rewrite::Rewriter<'_, '_>, memref: ValueId) -> Option<TypeId> {
    match rw.ctx().get_type(rw.module().value(memref).ty.base())? {
        Type::Memref { elem, .. } => Some(*elem),
        _ => None,
    }
}

fn load_in(
    rw: &mut crate::parser::rewrite::Rewriter<'_, '_>,
    block: crate::parser::ir::ids::BlockId,
    memref: ValueId,
    at: &[ValueId],
) -> Option<ValueId> {
    let elem = element_type(rw, memref)?;
    let mut operands = vec![memref];
    operands.extend_from_slice(at);
    Some(made_in(
        rw,
        block,
        OpSpec::new("memref.load").operands(&operands).result(elem),
    ))
}

fn store_in(
    rw: &mut crate::parser::rewrite::Rewriter<'_, '_>,
    block: crate::parser::ir::ids::BlockId,
    value: ValueId,
    memref: ValueId,
    at: &[ValueId],
) {
    let mut operands = vec![value, memref];
    operands.extend_from_slice(at);
    rw.create_at_end(block, OpSpec::new("memref.store").operands(&operands));
}

/// The sizes of every dimension of `memref` as values (constants for the fixed ones).
fn extents(
    rw: &mut crate::parser::rewrite::Rewriter<'_, '_>,
    before: OpId,
    memref: ValueId,
) -> Option<Vec<ValueId>> {
    let rank = memref_dims(rw.ctx(), rw.module().value(memref).ty)?.len();
    (0..rank).map(|k| extent(rw, before, memref, k)).collect()
}

/// For each dimension of the whole, the dimension of the part it becomes (`None` for one that is dropped, which has
/// to be a size of 1). `part` is the dimensions of what is kept.
fn kept_dims(
    sizes: &[Entry],
    part: &[crate::parser::ir::types::Dim],
) -> Option<Vec<Option<usize>>> {
    let mut next = 0;
    let mut map = Vec::new();
    for size in sizes {
        let fits = part.get(next).is_some_and(|d| match (size, d.value()) {
            (Entry::Static(n), Some(m)) => *n == m as i64,
            _ => true,
        });
        if fits {
            map.push(Some(next));
            next += 1;
        } else if matches!(size, Entry::Static(1)) {
            map.push(None);
        } else {
            return None;
        }
    }
    (next == part.len()).then_some(map)
}

/// Where an element of a slice is in the whole: each dimension starts at its offset and steps by its stride.
fn slice_position(
    rw: &mut crate::parser::rewrite::Rewriter<'_, '_>,
    block: crate::parser::ir::ids::BlockId,
    entries: &[Vec<Entry>; 3],
    map: &[Option<usize>],
    ivs: &[ValueId],
) -> Vec<ValueId> {
    let mut at = Vec::new();
    for (d, kept) in map.iter().enumerate() {
        let base = entry_in(rw, block, entries[0][d]);
        at.push(match kept {
            Some(k) => {
                let stride = entry_in(rw, block, entries[2][d]);
                let scaled = bin_in(rw, block, "arith.muli", ivs[*k], stride);
                bin_in(rw, block, "arith.addi", base, scaled)
            }
            None => base,
        });
    }
    at
}

/// A slice that drops dimensions, element by element: out of `src` into a buffer of its own.
fn extract_reduced(
    rw: &mut crate::parser::rewrite::Rewriter<'_, '_>,
    op: OpId,
    src: ValueId,
    ty: TypeId,
    entries: &[Vec<Entry>; 3],
) -> Option<ValueId> {
    let dims = memref_dims(rw.ctx(), ty)?;
    let map = kept_dims(&entries[1], &dims)?;
    // the sizes of what is kept, and the values for the ones not known
    let kept: Vec<Entry> = entries[1]
        .iter()
        .zip(&map)
        .filter(|(_, m)| m.is_some())
        .map(|(e, _)| *e)
        .collect();
    let dynamic: Vec<ValueId> = kept
        .iter()
        .zip(&dims)
        .filter(|(_, d)| !d.is_fixed())
        .filter_map(|(e, _)| {
            if let Entry::Value(v) = e {
                Some(*v)
            } else {
                None
            }
        })
        .collect();
    let buffer = alloc_for(rw, op, ty, &dynamic);
    let mut bounds = Vec::new();
    for e in &kept {
        bounds.push(entry_value(rw, op, *e));
    }
    element_loop(rw, op, &bounds, |rw, block, ivs| {
        let at = slice_position(rw, block, entries, &map, ivs);
        let value = load_in(rw, block, src, &at)?;
        store_in(rw, block, value, buffer, ivs);
        Some(())
    })?;
    Some(buffer)
}

/// Where a gathered or scattered element is: the batch indices pick a row of the index tensor, which names the
/// gathered dimensions; the others are the loop's own.
fn indexed_position(
    rw: &mut crate::parser::rewrite::Rewriter<'_, '_>,
    block: crate::parser::ir::ids::BlockId,
    indices: ValueId,
    batch: usize,
    gather_dims: &[i64],
    source_rank: usize,
    ivs: &[ValueId],
    unit_form: bool,
) -> Option<Vec<ValueId>> {
    let (batch_ivs, rest) = ivs.split_at(batch);
    let mut named = Vec::new();
    for k in 0..gather_dims.len() {
        let slot = const_in(rw, block, k as i64);
        let mut at = batch_ivs.to_vec();
        at.push(slot);
        named.push(load_in(rw, block, indices, &at)?);
    }
    let mut rest = rest.iter();
    let mut position = Vec::new();
    for d in 0..source_rank {
        if let Some(k) = gather_dims.iter().position(|&g| g as usize == d) {
            if unit_form {
                rest.next();
            }
            position.push(named[k]);
        } else {
            position.push(*rest.next()?);
        }
    }
    Some(position)
}

fn int_attr_list(rw: &crate::parser::rewrite::Rewriter<'_, '_>, op: OpId, key: &str) -> Vec<i64> {
    match rw.m().attr(op, key) {
        Some(AttrValue::List(items, _)) => items
            .iter()
            .filter_map(|e| match e {
                AttrValue::Int(id, _) => {
                    rw.module().get_int(*id).and_then(|n| i64::try_from(n).ok())
                }
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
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
fn slice_entries(
    rw: &crate::parser::rewrite::Rewriter<'_, '_>,
    op: OpId,
    first: usize,
) -> Option<[Vec<Entry>; 3]> {
    let mut lists = entry_lists(
        rw,
        op,
        &["static_offsets", "static_sizes", "static_strides"],
        first,
    )?
    .into_iter();
    Some([lists.next()?, lists.next()?, lists.next()?])
}

/// The lists of entries kept in the attributes `keys`, their values taken in turn from operand `first` on.
fn entry_lists(
    rw: &crate::parser::rewrite::Rewriter<'_, '_>,
    op: OpId,
    keys: &[&str],
    first: usize,
) -> Option<Vec<Vec<Entry>>> {
    let operands: Vec<ValueId> = rw
        .module()
        .op(op)
        .operands
        .iter()
        .map(|u| u.value)
        .collect();
    let mut next = first;
    let mut lists: Vec<Vec<Entry>> = Vec::new();
    for key in keys {
        let Some(AttrValue::List(items, _)) = rw.m().attr(op, key) else {
            return None;
        };
        let mut list = Vec::new();
        for item in items {
            match item {
                AttrValue::Int(id, _) => list.push(Entry::Static(
                    rw.module()
                        .get_int(*id)
                        .and_then(|n| i64::try_from(n).ok())?,
                )),
                _ => {
                    list.push(Entry::Value(*operands.get(next)?));
                    next += 1;
                }
            }
        }
        lists.push(list);
    }
    Some(lists)
}

/// Every `tensor.yield` of `region` (moved into a loop that has an index for each dimension) stores what it yields
/// at the indices, and the loop's own end (`scf.forall.in_parallel`) ends it.
fn fill_yields(
    rw: &mut crate::parser::rewrite::Rewriter<'_, '_>,
    region: crate::parser::ir::ids::RegionId,
    buffer: ValueId,
) -> Option<()> {
    let blocks = rw.blocks_of(region);
    let args = rw.block_args(*blocks.first()?);
    for block in blocks {
        let Some(term) = rw.terminator(block) else {
            continue;
        };
        if rw.module().get_string(rw.module().op(term).name) != "tensor.yield" {
            continue;
        }
        let value = rw.module().op(term).operands.first()?.value;
        let mut store = vec![value, buffer];
        store.extend(args.iter().copied());
        rw.create_before(term, OpSpec::new("memref.store").operands(&store));
        // (the loop is a `scf.forall`: it ends in an `in_parallel` that holds nothing, as a forall that gives nothing does)
        let end = rw.create_before(term, OpSpec::new("scf.forall.in_parallel"));
        rw.create_graph_region(end);
        rw.erase(term)?;
    }
    Some(())
}

/// A view of `source` for a slice: a `memref.subview` whose layout has the source's strides times the steps.
fn view_of(
    rw: &mut crate::parser::rewrite::Rewriter<'_, '_>,
    before: OpId,
    source: ValueId,
    entries: &[Vec<Entry>; 3],
) -> ValueId {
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
        following = following
            .zip(src_dims[k].value().and_then(|n| i64::try_from(n).ok()))
            .and_then(|(a, b)| a.checked_mul(b));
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
    // where the window starts, when it is known: a source with no layout of its own (row major from 0) and a start that is a number in every dimension
    use dark_lang_common::index::Index as _;
    let identity = !matches!(
        rw.ctx().get_type(src_ty.base()),
        Some(Type::Memref { attrs, .. }) if attrs.is_valid()
    );
    let offset = if identity {
        entries[0]
            .iter()
            .zip(&row_major)
            .try_fold(0i64, |sum, (start, stride)| match (start, stride) {
                (Entry::Static(n), Some(s)) => sum.checked_add(n.checked_mul(*s)?),
                _ => None,
            })
    } else {
        None
    };
    let ty = crate::parser::dialects::memref::strided_memref(
        rw.ctx(),
        rw.module(),
        elem,
        dims,
        strides,
        offset,
    );
    let mut operands = vec![source];
    let mut attrs = Vec::new();
    for (list, key) in entries
        .iter()
        .zip(["static_offsets", "static_sizes", "static_strides"])
    {
        let mut items = Vec::new();
        for e in list {
            match e {
                Entry::Static(n) => items.push(AttrValue::Int(
                    rw.module().intern_int(i128::from(*n)),
                    TokenSpanIndex::INVALID,
                )),
                Entry::Value(v) => {
                    operands.push(*v);
                    items.push(AttrValue::Unit(TokenSpanIndex::INVALID));
                }
            }
        }
        attrs.push((
            key,
            rw.ctx()
                .intern_attr(AttrValue::List(items, TokenSpanIndex::INVALID)),
        ));
    }
    let mut spec = OpSpec::new("memref.subview").operands(&operands).result(ty);
    for (key, attr) in attrs {
        spec = spec.attr(key, attr);
    }
    let made = rw.create_before(before, spec);
    rw.results(made)[0]
}

fn static_shape(ctx: &Context, ty: TypeId) -> Option<Vec<i64>> {
    let Some(Type::Memref { dims, .. }) = ctx.get_type(ty.base()) else {
        return None;
    };
    dims.iter()
        .map(|d| d.value().and_then(|k| i64::try_from(k).ok()))
        .collect()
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
    let inner = rw
        .ctx()
        .intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
    let typed = rw.ctx().intern_attr(AttrValue::Typed {
        value: inner,
        ty: index,
        span: TokenSpanIndex::INVALID,
    });
    rw.constant(before, typed, index)
}

fn store_at(
    rw: &mut crate::parser::rewrite::Rewriter<'_, '_>,
    before: OpId,
    value: ValueId,
    buffer: ValueId,
    at: &[i64],
) {
    let mut operands = vec![value, buffer];
    for &k in at {
        operands.push(index_const(rw, before, k));
    }
    rw.create_before(before, OpSpec::new("memref.store").operands(&operands));
}

fn alloc_for(
    rw: &mut crate::parser::rewrite::Rewriter<'_, '_>,
    before: OpId,
    ty: TypeId,
    sizes: &[ValueId],
) -> ValueId {
    let made = rw.create_before(
        before,
        OpSpec::new("memref.alloc").operands(sizes).result(ty),
    );
    rw.results(made)[0]
}

/// A new buffer holding what `source` holds.
fn copy_of(
    rw: &mut crate::parser::rewrite::Rewriter<'_, '_>,
    before: OpId,
    source: ValueId,
) -> ValueId {
    let ty = rw.module().value(source).ty;
    let dynamic: Vec<usize> = match rw.ctx().get_type(ty.base()) {
        Some(Type::Memref { dims, .. }) => dims
            .iter()
            .enumerate()
            .filter(|(_, d)| !d.is_fixed())
            .map(|(k, _)| k)
            .collect(),
        _ => Vec::new(),
    };
    let index = rw.ctx().intern_type(Type::Index);
    let mut sizes = Vec::new();
    for k in dynamic {
        let c = index_const(rw, before, k as i64);
        let dim = rw.create_before(
            before,
            OpSpec::new("memref.dim")
                .operands(&[source, c])
                .result(index),
        );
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
        manager
            .set_pipeline(Pipeline::parse(pipeline, &registry).unwrap())
            .keep_going(true);
        let ok = manager
            .run(&c.ctx, &mut c.module, &consumer, &codes)
            .is_ok();
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text)
            .write_module(&c.ctx, &c.module)
            .expect("prints");
        (
            if ok {
                text
            } else {
                format!("{text}\n{}", capture.take())
            },
            ok,
        )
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
        assert!(
            text.contains("res_attrs = [{own}]") && !text.contains("tensor"),
            "{text}"
        );
        assert_eq!(
            (
                lines(&text, "memref.alloc"),
                lines(&text, "memref.copy"),
                lines(&text, "memref.dealloc")
            ),
            (1, 0, 0),
            "{text}"
        );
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
        assert_eq!(
            (
                lines(&text, "memref.alloc"),
                lines(&text, "memref.copy"),
                lines(&text, "memref.dealloc")
            ),
            (2, 1, 2),
            "{text}"
        );
    }

    #[test]
    fn a_parameter_is_lent_and_a_returned_parameter_is_copied() {
        let (text, ok) = through(
            "func.func @f(%t: tensor<?xf32>) -> tensor<?xf32> {\n func.return %t : tensor<?xf32>\n}\n\
             func.func @g(%t: tensor<?xf32>) -> f32 {\n %c0 = arith.constant 0 : index\n %v = tensor.extract %t[%c0] : tensor<?xf32>\n func.return %v : f32\n}",
            PIPELINE,
        );
        assert!(ok, "{text}");
        assert!(
            text.contains("%t: memref<?xf32> {borrow}") && lines(&text, "memref.copy") == 1,
            "{text}"
        );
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
        assert_eq!(
            (lines(&text, "memref.store"), lines(&text, "memref.dealloc")),
            (2, 1),
            "{text}"
        );
    }

    #[test]
    fn an_op_with_no_buffer_form_is_reported() {
        let (text, ok) = through(
            "func.func @f(%t: tensor<4xf32>) -> tensor<4xf32> {\n %u = arith.addf %t, %t : tensor<4xf32>\n func.return %u : tensor<4xf32>\n}",
            PIPELINE,
        );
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
        assert!(
            ok && text.contains("tensor.extract_slice %t[%i, 0][4, %n][1, 2]")
                && text.contains("tensor.insert_slice %s into %t[%i, 0]"),
            "{text}"
        );
        crate::testing::convert::round_trip(&text);
        let join = "func.func @j(%a: tensor<2x4xf32>, %b: tensor<3x4xf32>) -> tensor<5x4xf32> {\n \
            %k = tensor.concat dim(0) %a, %b : (tensor<2x4xf32>, tensor<3x4xf32>) -> tensor<5x4xf32>\n func.return %k : tensor<5x4xf32>\n}";
        let (text, ok) = through(join, "verify-structure, verify-types");
        assert!(ok && text.contains("tensor.concat dim(0) %a, %b : (tensor<2x4xf32>, tensor<3x4xf32>) -> tensor<5x4xf32>"), "{text}");
        crate::testing::convert::round_trip(&text);
    }

    #[test]
    fn a_concat_must_add_up_along_its_dimension() {
        let mut c = run(
            "func.func @j(%a: tensor<2x4xf32>, %b: tensor<3x4xf32>) -> tensor<6x4xf32> {\n \
            %k = tensor.concat dim(0) %a, %b : (tensor<2x4xf32>, tensor<3x4xf32>) -> tensor<6x4xf32>\n func.return %k : tensor<6x4xf32>\n}",
        );
        assert!(
            c.has_error && c.diagnostics.contains("E059"),
            "{}",
            c.diagnostics
        );
        let _ = &mut c;
    }

    #[test]
    fn a_slice_is_copied_out_and_a_slice_is_copied_in_place_when_the_destination_may_be_written() {
        let (text, ok) = through(SLICES, PIPELINE);
        assert!(ok, "{text}");
        // the parameter is not ours to write: the destination is copied first
        assert_eq!(
            (lines(&text, "memref.subview"), lines(&text, "memref.copy")),
            (2, 3),
            "{text}"
        );
        assert!(
            text.contains("arith.constant 2 : index") && !text.contains("tensor"),
            "{text}"
        );
        // a destination made here and used once is written in place
        let (text, ok) = through(
            "func.func @f(%x: tensor<2xf32>) -> tensor<4xf32> {\n %d = tensor.empty() : tensor<4xf32>\n \
             %u = tensor.insert_slice %x into %d[1][2][1] : tensor<2xf32> into tensor<4xf32>\n func.return %u : tensor<4xf32>\n}",
            PIPELINE,
        );
        assert!(ok, "{text}");
        assert_eq!(
            (lines(&text, "memref.alloc"), lines(&text, "memref.copy")),
            (1, 1),
            "{text}"
        );
    }

    #[test]
    fn concat_copies_each_operand_into_its_place() {
        let (text, ok) = through(
            "func.func @j(%a: tensor<2x4xf32>, %b: tensor<3x4xf32>) -> tensor<5x4xf32> {\n \
             %k = tensor.concat dim(0) %a, %b : (tensor<2x4xf32>, tensor<3x4xf32>) -> tensor<5x4xf32>\n func.return %k : tensor<5x4xf32>\n}",
            PIPELINE,
        );
        assert!(ok, "{text}");
        assert!(
            text.contains("subview %r")
                && text.contains("[0, 0][2, 4][1, 1]")
                && text.contains("[2, 0][3, 4][1, 1]"),
            "{text}"
        );
        assert_eq!(
            (
                lines(&text, "memref.alloc"),
                lines(&text, "memref.copy"),
                lines(&text, "memref.dealloc")
            ),
            (1, 2, 0),
            "{text}"
        );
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
        assert_eq!(
            (lines(&text, "memref.alloc"), lines(&text, "memref.copy")),
            (1, 2),
            "{text}"
        );
        assert!(
            text.contains("arith.addi") && lines(&text, "memref.dim") >= 3,
            "{text}"
        );
        assert!(
            text.contains("memref.subview %r") || text.contains("subview"),
            "{text}"
        );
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
        assert_eq!(
            (
                lines(&text, "memref.copy"),
                lines(&text, "memref.collapse_shape"),
                lines(&text, "memref.expand_shape"),
                lines(&text, "memref.reshape")
            ),
            (3, 1, 1, 1),
            "{text}"
        );
        crate::testing::convert::round_trip(
            "func.func @r(%t: tensor<2x3x4xf32>) {\n %a = tensor.collapse_shape %t [[0, 1], [2]] : tensor<2x3x4xf32> into tensor<6x4xf32>\n}",
        );
    }

    #[test]
    fn generate_and_pad_move_their_region_into_a_loop() {
        let (text, ok) = through(
            "func.func @g(%n: index, %c: f32, %t: tensor<4xf32>) -> tensor<?x4xindex> {\n \
             %g = tensor.generate %n {\n ^bb0(%i: index, %j: index):\n %v = arith.addi %i, %j : index\n tensor.yield %v : index\n } : tensor<?x4xindex>\n \
             %p = tensor.pad %t low[1] high[2] {\n ^bb0(%i: index):\n tensor.yield %c : f32\n } : tensor<4xf32> to tensor<7xf32>\n \
             func.return %g : tensor<?x4xindex>\n}",
            PIPELINE,
        );
        assert!(ok, "{text}");
        assert!(!text.contains("tensor."), "{text}");
        // each region is the body of a loop over every index, storing what it yielded
        assert_eq!(lines(&text, "scf.forall"), 2, "{text}");
        assert!(
            text.contains("memref.store %v, %r") && text.contains("memref.store %c, %r"),
            "{text}"
        );
        // the padded buffer gets the source where the low padding leaves room, and is freed (it is not returned)
        assert!(
            text.contains("memref.subview")
                && text.contains("[1][4][1]")
                && lines(&text, "memref.dealloc") == 1,
            "{text}"
        );
        let lowered = through(
            "func.func private @malloc(index) -> !llvm.ptr\nfunc.func private @free(!llvm.ptr)\nfunc.func private @memcpy(!llvm.ptr, !llvm.ptr, index)\n\
             func.func @g(%n: index) -> tensor<?xindex> {\n %g = tensor.generate %n {\n ^bb0(%i: index):\n tensor.yield %i : index\n } : tensor<?xindex>\n func.return %g : tensor<?xindex>\n}",
            "verify-structure, verify-types, bufferize, verify-types, ownership, lower, convert-memref-types, verify-structure, verify-types",
        );
        assert!(lowered.1, "{}", lowered.0);
        assert!(
            !lowered.0.contains("memref.")
                && !lowered.0.contains("scf.")
                && !lowered.0.contains("tensor."),
            "{}",
            lowered.0
        );
    }

    #[test]
    fn what_a_generate_yields_is_an_element() {
        let c = run(
            "func.func @g(%n: index, %x: f32) -> tensor<?xindex> {\n %g = tensor.generate %n {\n ^bb0(%i: index):\n tensor.yield %x : f32\n } : tensor<?xindex>\n func.return %g : tensor<?xindex>\n}",
        );
        assert!(c.has_error, "{}", c.diagnostics);
        let c = run(
            "func.func @g(%x: f32) -> tensor<?xf32> {\n %g = tensor.generate {\n ^bb0(%i: index):\n tensor.yield %x : f32\n } : tensor<?xf32>\n func.return %g : tensor<?xf32>\n}",
        );
        assert!(c.has_error, "one size for the `?`: {}", c.diagnostics);
    }

    #[test]
    fn index_tile_and_reduced_slice_ops_are_loops_over_the_elements() {
        let src = "func.func @m(%src: tensor<4x4xf32>, %idx: tensor<2x1xindex>, %v: tensor<2x4xf32>, %i: tensor<4xi32>, %big: tensor<64x64xf32>, %pk: tensor<8x8x8x8xf32>, %row: tensor<4xf32>) \
            -> (tensor<2x4xf32>, tensor<4x4xf32>, tensor<4xf32>, tensor<8x8x8x8xf32>, tensor<64x64xf32>, tensor<4xf32>, tensor<4x4xf32>) {\n \
            %g = tensor.gather %src[%idx] gather_dims([0]) : (tensor<4x4xf32>, tensor<2x1xindex>) -> tensor<2x4xf32>\n \
            %s = tensor.scatter %v into %src[%idx] scatter_dims([0]) : (tensor<2x4xf32>, tensor<4x4xf32>, tensor<2x1xindex>) -> tensor<4x4xf32>\n \
            %b = tensor.bitcast %i : tensor<4xi32> to tensor<4xf32>\n \
            %p = tensor.pack %big inner_dims_pos = [0, 1] inner_tiles = [8, 8] into %pk : tensor<64x64xf32> -> tensor<8x8x8x8xf32>\n \
            %u = tensor.unpack %pk inner_dims_pos = [0, 1] inner_tiles = [8, 8] into %big : tensor<8x8x8x8xf32> -> tensor<64x64xf32>\n \
            %r = tensor.extract_slice %src[1, 0][1, 4][1, 1] : tensor<4x4xf32> to tensor<4xf32>\n \
            %w = tensor.insert_slice %row into %src[2, 0][1, 4][1, 1] : tensor<4xf32> into tensor<4x4xf32>\n \
            func.return %g, %s, %b, %p, %u, %r, %w : tensor<2x4xf32>, tensor<4x4xf32>, tensor<4xf32>, tensor<8x8x8x8xf32>, tensor<64x64xf32>, tensor<4xf32>, tensor<4x4xf32>\n}";
        let (text, ok) = through(src, PIPELINE);
        assert!(ok, "{text}");
        assert!(!text.contains("tensor."), "{text}");
        // one loop for each, none of them a copy of a view but the scatter's and the insert's copy of the parameter
        assert_eq!(lines(&text, "scf.forall"), 7, "{text}");
        assert!(
            text.contains("arith.bitcast") && text.contains("arith.muli"),
            "{text}"
        );
        // and all of it lowers
        let lowered = through(
            &format!(
                "func.func private @malloc(index) -> !llvm.ptr\nfunc.func private @free(!llvm.ptr)\nfunc.func private @memcpy(!llvm.ptr, !llvm.ptr, index)\n{src}"
            ),
            "verify-structure, verify-types, bufferize, verify-types, ownership, lower, convert-memref-types, verify-structure, verify-types",
        );
        assert!(
            lowered.1 && !lowered.0.contains("scf.") && !lowered.0.contains("memref."),
            "{}",
            lowered.0
        );
    }

    const PARALLEL: &str = "func.func @f(%t: tensor<4xf32>, %n: index, %x: f32) -> tensor<4xf32> {\n \
        %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n \
        %r = scf.parallel (%i) = (%c0) to (%n) step (%c1) init (%t) -> tensor<4xf32> {\n %s = tensor.splat %x : tensor<4xf32>\n \
        scf.reduce(%s : tensor<4xf32>) {\n ^bb0(%a: tensor<4xf32>, %b: tensor<4xf32>):\n %e = tensor.extract %b[%c0] : tensor<4xf32>\n \
        %u = tensor.insert %e into %a[%c0] : tensor<4xf32>\n scf.reduce.return %u : tensor<4xf32>\n }\n }\n func.return %r : tensor<4xf32>\n}";

    #[test]
    fn a_parallel_loop_that_reduces_tensors_starts_from_a_copy_and_combines_buffers() {
        let (text, ok) = through(PARALLEL, PIPELINE);
        assert!(
            ok && !text.contains("tensor.") && lines(&text, "memref.copy") >= 1,
            "{text}"
        );
        let lowered = through(
            &format!(
                "func.func private @malloc(index) -> !llvm.ptr\nfunc.func private @free(!llvm.ptr)\nfunc.func private @memcpy(!llvm.ptr, !llvm.ptr, index)\n{PARALLEL}"
            ),
            "verify-structure, verify-types, bufferize, verify-types, ownership, lower, convert-memref-types, verify-structure, verify-types",
        );
        assert!(
            lowered.1 && !lowered.0.contains("memref.") && !lowered.0.contains("tensor."),
            "{}",
            lowered.0
        );
    }

    #[test]
    fn a_pack_with_a_partial_tile_is_reported() {
        let (text, ok) = through(
            "func.func @f(%b: tensor<10x8xf32>, %p: tensor<2x1x8x8xf32>) -> tensor<2x1x8x8xf32> {\n \
             %x = tensor.pack %b inner_dims_pos = [0, 1] inner_tiles = [8, 8] into %p : tensor<10x8xf32> -> tensor<2x1x8x8xf32>\n func.return %x : tensor<2x1x8x8xf32>\n}",
            PIPELINE,
        );
        assert!(!ok && text.contains("E184"), "{text}");
    }

    #[test]
    fn slices_may_drop_dimensions_of_size_one() {
        let (text, _) = through(
            "func.func @f(%s: tensor<4x4xf32>, %v: tensor<4xf32>) -> tensor<4x4xf32> {\n \
             %r = tensor.extract_slice %s[0, 0][1, 4][1, 1] : tensor<4x4xf32> to tensor<4xf32>\n \
             %u = tensor.insert_slice %v into %s[1, 0][1, 4][1, 1] : tensor<4xf32> into tensor<4x4xf32>\n func.return %u : tensor<4x4xf32>\n}",
            "verify-structure, verify-types",
        );
        assert!(
            text.contains(
                "tensor.extract_slice %s[0, 0][1, 4][1, 1] : tensor<4x4xf32> to tensor<4xf32>"
            ),
            "{text}"
        );
        let c = run(
            "func.func @f(%s: tensor<4x4xf32>) {\n %r = tensor.extract_slice %s[0, 0][2, 4][1, 1] : tensor<4x4xf32> to tensor<4xf32>\n func.return\n}",
        );
        assert!(
            c.has_error,
            "dropping a dimension of size 2: {}",
            c.diagnostics
        );
    }

    #[test]
    fn index_and_tile_ops_print_as_written_and_check_their_shapes() {
        let t = crate::testing::convert::round_trip(
            "func.func @m(%src: tensor<4x4xf32>, %idx: tensor<2x1xindex>, %v: tensor<2x4xf32>, %i: tensor<4xi32>, %big: tensor<64x64xf32>, %pk: tensor<8x8x8x8xf32>) {\n \
             %g = tensor.gather %src[%idx] gather_dims([0]) : (tensor<4x4xf32>, tensor<2x1xindex>) -> tensor<2x4xf32>\n \
             %s = tensor.scatter %v into %src[%idx] scatter_dims([0]) : (tensor<2x4xf32>, tensor<4x4xf32>, tensor<2x1xindex>) -> tensor<4x4xf32>\n \
             %b = tensor.bitcast %i : tensor<4xi32> to tensor<4xf32>\n \
             %p = tensor.pack %big inner_dims_pos = [0, 1] inner_tiles = [8, 8] into %pk : tensor<64x64xf32> -> tensor<8x8x8x8xf32>\n \
             %u = tensor.unpack %pk inner_dims_pos = [0, 1] inner_tiles = [8, 8] into %big : tensor<8x8x8x8xf32> -> tensor<64x64xf32>\n}",
        );
        assert!(
            t.contains("gather_dims([0])")
                && t.contains("scatter_dims([0])")
                && t.contains("inner_tiles = [8, 8]"),
            "{t}"
        );
        // a bitcast keeps the width; a pack counts the tiles
        assert!(run("func.func @f(%i: tensor<4xi32>) {\n %b = tensor.bitcast %i : tensor<4xi32> to tensor<4xf64>\n}").has_error);
        assert!(run("func.func @f(%b: tensor<64x64xf32>, %p: tensor<7x8x8x8xf32>) {\n %x = tensor.pack %b inner_dims_pos = [0, 1] inner_tiles = [8, 8] into %p : tensor<64x64xf32> -> tensor<7x8x8x8xf32>\n}").has_error);
    }

    #[test]
    fn a_forall_with_shared_outs_writes_slices_into_buffers() {
        let src = "func.func @fill(%n: index, %t: tensor<?xf32>, %x: f32) -> tensor<?xf32> {\n \
            %r = scf.forall (%i) in (%n) shared_outs(%o = %t) -> (tensor<?xf32>) {\n %s = tensor.splat %x : tensor<1xf32>\n \
            scf.forall.in_parallel {\n tensor.parallel_insert_slice %s into %o[%i][1][1] : tensor<1xf32> into tensor<?xf32>\n }\n }\n func.return %r : tensor<?xf32>\n}";
        crate::testing::convert::round_trip(src);
        let (text, ok) = through(src, PIPELINE);
        assert!(ok, "{text}");
        assert!(
            !text.contains("tensor.")
                && !text.contains("shared_outs")
                && !text.contains("in_parallel"),
            "{text}"
        );
        // the parameter is not ours: the loop writes a copy, and each slice is copied in through a view
        assert!(
            text.contains("scf.forall (%i) in (%n) {") && lines(&text, "memref.subview") == 1,
            "{text}"
        );
        assert_eq!(lines(&text, "memref.copy"), 2, "{text}");
        // a tensor made here and given only to the loop is written where it is
        let (text, ok) = through(
            "func.func @fill(%n: index, %x: f32) -> tensor<?xf32> {\n %t = tensor.empty(%n) : tensor<?xf32>\n \
             %r = scf.forall (%i) in (%n) shared_outs(%o = %t) -> (tensor<?xf32>) {\n %s = tensor.splat %x : tensor<1xf32>\n \
             scf.forall.in_parallel {\n tensor.parallel_insert_slice %s into %o[%i][1][1] : tensor<1xf32> into tensor<?xf32>\n }\n }\n func.return %r : tensor<?xf32>\n}",
            PIPELINE,
        );
        assert!(ok, "{text}");
        assert_eq!(lines(&text, "memref.copy"), 1, "{text}");
        let lowered = through(
            &format!(
                "func.func private @malloc(index) -> !llvm.ptr\nfunc.func private @free(!llvm.ptr)\nfunc.func private @memcpy(!llvm.ptr, !llvm.ptr, index)\n{src}"
            ),
            "verify-structure, verify-types, bufferize, verify-types, ownership, lower, convert-memref-types, verify-structure, verify-types",
        );
        assert!(
            lowered.1 && !lowered.0.contains("scf.") && !lowered.0.contains("memref."),
            "{}",
            lowered.0
        );
    }

    #[test]
    fn a_tensor_a_loop_carries_is_written_in_place_when_the_loop_owns_it() {
        let loop_over = |start: &str, param: &str| {
            format!(
                "func.func @f({param}%n: index, %x: f32) -> tensor<?xf32> {{\n %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n {start}\n \
                 %r = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %t) -> (tensor<?xf32>) {{\n %u = tensor.insert %x into %acc[%i] : tensor<?xf32>\n scf.yield %u : tensor<?xf32>\n }}\n func.return %r : tensor<?xf32>\n}}"
            )
        };
        // made here and given to the loop alone: written where it is, nothing is copied
        let (text, ok) = through(
            &loop_over("%t = tensor.empty(%n) : tensor<?xf32>", ""),
            PIPELINE,
        );
        assert!(ok, "{text}");
        assert_eq!(
            (lines(&text, "memref.alloc"), lines(&text, "memref.copy")),
            (1, 0),
            "{text}"
        );
        // a parameter is not the loop's to write: each round copies
        let (text, ok) = through(&loop_over("", "%t: tensor<?xf32>, "), PIPELINE);
        assert!(ok, "{text}");
        assert!(lines(&text, "memref.copy") >= 1, "{text}");
    }
}
