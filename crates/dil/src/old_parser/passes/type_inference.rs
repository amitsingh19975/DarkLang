use core::fmt;
use std::collections::VecDeque;

use ahash::AHashMap;
use dark_lang_common::{index::Index, lexer::token_buffer::TokenIndex};
use dark_lang_diagnostics::{
    emitter::Emitter,
    errors::diganostic_error::{CannotInferType, TypeMismatch},
};
use smallvec::SmallVec;

use crate::old_parser::{
    ir::{
        block::Op,
        context::Context,
        ids::{OpId, RegionId, TypeId, ValueId},
        loc::TokenSpan,
        module::IrModule,
        operand::IrOperand,
        types::IrType,
    },
    op::{OpFlags, ParseContext},
    pass::{
        AnalysisPreservation, OpAnchor, OpRefMut, Pass, PassContext, PassResult,
        analysis::AnalysisManager, use_def::for_each_ssa_use,
    },
};

pub struct TypeInferencePass;

impl Pass for TypeInferencePass {
    fn name(&self) -> &'static str {
        "type-inference"
    }

    fn anchor(&self) -> OpAnchor {
        OpAnchor::Function
    }

    fn run(
        &mut self,
        mut op: OpRefMut<'_>,
        _am: &mut AnalysisManager,
        ctx: &mut PassContext,
        emitter: &Emitter<'_, TokenIndex>,
    ) -> PassResult {
        // This pass is function-anchored: the manager hands us one function at a
        // time. Module-anchored runs (no function) have nothing to infer.
        let Some(fid) = op.func_id() else {
            return PassResult::Success;
        };

        let module = op.module();
        let body = module.func(fid).body;

        // Forward declaration (no body) - nothing to infer.
        if !body.is_valid() {
            return PassResult::Success;
        }

        // Flat, pre-order list of every op in the function (incl. nested regions).
        let mut ops: SmallVec<[OpId; 8]> = SmallVec::new();
        collect_ops(module, body, &mut ops);

        // Working map: ValueId -> resolved TypeId. We accumulate here and commit
        // back into the arena at the end (avoids interleaving reads/writes of
        // `module.values` during the fixpoint).
        let mut types: AHashMap<ValueId, TypeId> = AHashMap::with_capacity(ops.len() * 2);

        // MARK: Seed
        // Function params and block args carry explicit type annotations written
        // at parse time (`%x : !i32`, `^bb(%a : !i32)`). Seed them so every value
        // that *enters* the function - including block params across CFG edges -
        // is typed before any op that uses it is visited. This is what makes
        // cross-block inference work without a CFG fixpoint: an op's SSA operands
        // are always already in `types` (def dominates use within the function).
        for p in &module.func(fid).params {
            if p.ty.is_valid() {
                types.insert(p.value, p.ty);
            }
        }
        seed_block_args(module, body, &mut types);

        // MARK: Pass 1 - explicit `type_sig.outputs` win
        // An op may annotate its result types directly (`%r = op ... : (...) -> !T`).
        // These are authoritative; dialect inference (Pass 2) only fills gaps.
        for &oid in &ops {
            let ir_op = module.op(oid);
            let Some(sig) = ir_op.type_sig.as_ref() else {
                continue;
            };
            for (i, &val_id) in ir_op.results.iter().enumerate() {
                if let Some(&ty) = sig.outputs.get(i) {
                    if ty.is_valid() {
                        types.insert(val_id, ty);
                    }
                }
            }
        }

        let mut failed = false;

        // MARK: Pass 2 - dialect inference hooks, demand-driven worklist
        // An op infers its result types from its operand types. Instead of
        // re-sweeping every op, we process a worklist: when an op resolves a
        // result, only the ops that *depend* on that value are re-enqueued. Two
        // dependency edges (kept complete, or an op could be missed → false
        // E060): operand uses (hook path) and region-yield → enclosing op
        // (region-result path).
        {
            // Resolve each op's hook ONCE — string dialect/hook lookup is hot.
            // Hooks are `&'static`, outliving the dropped registry guard.
            let hooks: Vec<Option<&'static dyn crate::old_parser::op::IrTypeInfer>> = {
                let registry = ctx.ir_ctx.dialects.read();
                ops.iter()
                    .map(|&oid| {
                        let name = module.get_string(module.op(oid).op_name);
                        registry
                            .lookup(name, ParseContext::Op)
                            .and_then(|d| d.get_type_infer(name))
                    })
                    .collect()
            };

            // value -> op indices to re-enqueue when that value becomes typed.
            let mut users: AHashMap<ValueId, SmallVec<[u32; 4]>> =
                AHashMap::with_capacity(ops.len() * 2);
            for (idx, &oid) in ops.iter().enumerate() {
                let ir_op = module.op(oid);
                for operand in &ir_op.operands {
                    for_each_ssa_use(operand, &mut |v| {
                        users.entry(v).or_default().push(idx as u32)
                    });
                }
                // Region-result dep: this op's results depend on the values its
                // region(s) yield.
                if !ir_op.regions.is_empty() {
                    for &rid in &ir_op.regions {
                        for &bid in &module.region(rid).blocks {
                            let last = module.block_last(bid);
                            if last.is_valid() && module.op(last).flags.contains(OpFlags::IS_YIELD)
                            {
                                for operand in &module.op(last).operands {
                                    for_each_ssa_use(operand, &mut |v| {
                                        users.entry(v).or_default().push(idx as u32)
                                    });
                                }
                            }
                        }
                    }
                }
            }

            let all_resolved = |ir_op: &Op, types: &AHashMap<ValueId, TypeId>| {
                ir_op
                    .results
                    .iter()
                    .all(|r| types.get(r).copied().unwrap_or(TypeId::INVALID).is_valid())
            };

            let mut done = vec![false; ops.len()];
            let mut in_queue = vec![true; ops.len()];
            let mut queue: VecDeque<u32> = (0..ops.len() as u32).collect();
            // Values typed during one op visit; their users get re-enqueued.
            let mut newly: SmallVec<[ValueId; 2]> = SmallVec::new();

            while let Some(idx) = queue.pop_front() {
                let idx = idx as usize;
                in_queue[idx] = false;
                if done[idx] {
                    continue;
                }
                let ir_op = module.op(ops[idx]);
                if ir_op.results.is_empty() || all_resolved(ir_op, &types) {
                    done[idx] = true;
                    continue;
                }
                newly.clear();

                let used_hook = if !ir_op.regions.is_empty() {
                    if let Some(out) = infer_from_region_yield(module, ir_op, &types) {
                        for (i, r) in ir_op.results.iter().enumerate() {
                            if types.get(r).copied().unwrap_or(TypeId::INVALID).is_valid() {
                                continue;
                            }
                            if let Some(&t) = out.get(i) {
                                if t.is_valid() {
                                    types.insert(*r, t);
                                    newly.push(*r);
                                }
                            }
                        }
                        false // region path handled it (no hook)
                    } else {
                        true // no yield (e.g. closure) — fall through to hook
                    }
                } else {
                    true
                };

                if used_hook {
                    match hooks[idx] {
                        None => {
                            // No hook + no region to yield from → inert.
                            if ir_op.regions.is_empty() {
                                done[idx] = true;
                            }
                        }
                        Some(hook) => {
                            let operand_tys: SmallVec<[TypeId; 4]> = ir_op
                                .operands
                                .iter()
                                .filter_map(|o| match o {
                                    IrOperand::Ssa(v) => types.get(v).copied(),
                                    _ => None,
                                })
                                .collect();
                            match hook.infer(ir_op, module, &operand_tys, &ctx.ir_ctx, emitter) {
                                crate::old_parser::op::InferResult::Inferred(out) => {
                                    for (i, r) in ir_op.results.iter().enumerate() {
                                        if types
                                            .get(r)
                                            .copied()
                                            .unwrap_or(TypeId::INVALID)
                                            .is_valid()
                                        {
                                            continue;
                                        }
                                        if let Some(&t) = out.get(i) {
                                            if t.is_valid() {
                                                types.insert(*r, t);
                                                newly.push(*r);
                                            }
                                        }
                                    }
                                }
                                crate::old_parser::op::InferResult::Deferred => {}
                                crate::old_parser::op::InferResult::Failed => {
                                    done[idx] = true;
                                    failed = true;
                                }
                            }
                        }
                    }
                }

                if all_resolved(module.op(ops[idx]), &types) {
                    done[idx] = true;
                }

                // Re-enqueue ops depending on values resolved this visit.
                for r in &newly {
                    if let Some(deps) = users.get(r) {
                        for &u in deps {
                            let u = u as usize;
                            if !done[u] && !in_queue[u] {
                                in_queue[u] = true;
                                queue.push_back(u as u32);
                            }
                        }
                    }
                }
            }
        }

        // MARK: Pass 3 - verify `type_sig.inputs` against resolved operand types
        // Where an op declares expected input types, check each SSA operand's
        // resolved type matches. Mismatches become E059. `is_param_vs_concrete`
        // suppresses the false positive of a generic `$T` param meeting a concrete
        // type (resolved later at the call site / monomorphization), while still
        // catching `$T` vs `$U` (two distinct params where one was expected).
        struct Mismatch {
            span: TokenSpan,
            operand_idx: usize,
            op_name: String,
            found: TypeId,
            expected: TypeId,
        }
        let mut mismatches: Vec<Mismatch> = Vec::new();

        for &oid in &ops {
            let ir_op = module.op(oid);
            let Some(sig) = ir_op.type_sig.as_ref() else {
                continue;
            };
            let op_name = module.get_string(ir_op.op_name);
            let mut sig_idx = 0usize;

            for (op_idx, operand) in ir_op.operands.iter().enumerate() {
                let IrOperand::Ssa(val_id) = operand else {
                    continue;
                };

                let Some(&expected) = sig.inputs.get(sig_idx) else {
                    sig_idx += 1;
                    continue;
                };
                sig_idx += 1;

                let found = types.get(&val_id).copied().unwrap_or(TypeId::INVALID);
                if !found.is_valid() || !expected.is_valid() {
                    continue;
                }

                if is_param_vs_concrete(&ctx.ir_ctx, found, expected) {
                    continue;
                }

                if found != expected {
                    let span_idx = ir_op
                        .operand_spans
                        .get(op_idx)
                        .copied()
                        .filter(|t| t.is_valid())
                        .unwrap_or(ir_op.src_token);
                    let span = if span_idx.is_valid() {
                        module.get_token_span(span_idx)
                    } else {
                        TokenSpan::INVALID
                    };

                    mismatches.push(Mismatch {
                        span,
                        operand_idx: op_idx,
                        op_name: op_name.to_owned(),
                        found,
                        expected,
                    });
                }
            }
        }

        for m in &mismatches {
            let found_s = fmt_ty(&ctx.ir_ctx, module, m.found);
            let exp_s = fmt_ty(&ctx.ir_ctx, module, m.expected);
            emitter
                .error(
                    m.span.start_index(),
                    TypeMismatch::message(m.operand_idx, &m.op_name, &found_s, &exp_s),
                )
                .set_primary_marker_len(m.span.len())
                .code(TypeMismatch::CODE)
                .emit()
                .ok();
            failed = true;
        }

        // MARK: Pass 4 - report unresolved results
        // Inference is function-scoped and monotonic: after the fixpoint settles,
        // no new information can arrive. Any op result still untyped is genuinely
        // unresolvable (dialect has no hook AND no explicit `type_sig`). Surface it
        // as E060 at the owning op rather than letting an INVALID type slip into
        // later passes.
        for &oid in &ops {
            let ir_op = module.op(oid);
            for &val_id in ir_op.results.iter() {
                if types
                    .get(&val_id)
                    .copied()
                    .unwrap_or(TypeId::INVALID)
                    .is_valid()
                {
                    continue;
                }

                let ir_op = module.op(oid);
                let op_name = module.get_string(ir_op.op_name);
                let val_name = module.get_ident(module.value(val_id).name);
                let span = if ir_op.src_token.is_valid() {
                    module.get_token_span(ir_op.src_token).start_index()
                } else {
                    TokenIndex::INVALID
                };
                emitter
                    .error(span, CannotInferType::message(val_name, op_name))
                    .code(CannotInferType::CODE)
                    .emit()
                    .ok();
                failed = true;
            }
        }

        // MARK: Commit
        // Write every resolved type back into the arena, keyed by its ValueId.
        // (Must index by the map key, NOT iteration order - `values` is the whole
        // module's value arena, not this function's slice.)
        let m = op.module_mut();
        for (&vid, &ty) in &types {
            if ty.is_valid() {
                m.value_mut(vid).ty = ty;
            }
        }

        if failed {
            PassResult::Failure
        } else {
            PassResult::Success
        }
    }

    fn preserved_analyses(&self) -> AnalysisPreservation {
        AnalysisPreservation::none()
    }
}

/// Collect every op in a function body, descending into nested regions, in a
/// flat pre-order list of arena `OpId`s.
fn collect_ops(m: &IrModule, region: RegionId, out: &mut SmallVec<[OpId; 8]>) {
    for &bid in m.region(region).blocks.iter() {
        for oid in m.block_ops(bid) {
            out.push(oid);
            for &rid in m.op(oid).regions.iter() {
                collect_ops(m, rid, out);
            }
        }
    }
}

/// Seed `types` with the annotated type of every block argument in `region`
/// and its nested regions. Block args carry explicit `: !type` annotations from
/// parse, so they anchor inference at every CFG edge / nested-region boundary.
/// Result types for a region-bearing op, taken from the first `ctrl.yield`
/// (`IS_YIELD` terminator) found in its regions. `None` if no yield exists or
/// any yielded operand type is not yet resolved (retry next sweep).
fn infer_from_region_yield(
    module: &IrModule,
    op: &Op,
    types: &AHashMap<ValueId, TypeId>,
) -> Option<SmallVec<[TypeId; 2]>> {
    for &rid in &op.regions {
        for &bid in module.region(rid).blocks.iter() {
            let last = module.block_last(bid);
            if !last.is_valid() {
                continue;
            }
            let term = module.op(last);
            if !term.flags.contains(OpFlags::IS_YIELD) {
                continue;
            }
            let mut out = SmallVec::new();
            for o in &term.operands {
                if let IrOperand::Ssa(v) = o {
                    match types.get(v).copied() {
                        Some(t) if t.is_valid() => out.push(t),
                        _ => return None, // yielded value not yet typed — defer
                    }
                }
            }
            return Some(out);
        }
    }
    None
}

fn seed_block_args(m: &IrModule, region: RegionId, types: &mut AHashMap<ValueId, TypeId>) {
    // Callable-region params (e.g. closure `%x`, `%y`) carry explicit annotations
    // and anchor inference inside the region body — seed them too.
    for p in &m.region(region).params {
        if p.ty.is_valid() {
            types.insert(p.value, p.ty);
        }
    }
    for &bid in m.region(region).blocks.iter() {
        for &arg in m.block(bid).args.iter() {
            let ty = m.value(arg).ty;
            if ty.is_valid() {
                types.insert(arg, ty);
            }
        }
        for oid in m.block_ops(bid) {
            for &rid in m.op(oid).regions.iter() {
                seed_block_args(m, rid, types);
            }
        }
    }
}

fn is_param_vs_concrete(ctx: &Context, a: TypeId, b: TypeId) -> bool {
    use crate::old_parser::ir::types::{IrType, IrTypeArg};

    if a == b {
        return false;
    }

    let a_ty = ctx.get_type(a);
    let b_ty = ctx.get_type(b);

    match (a_ty, b_ty) {
        // Both TypeParams but different - real error, don't skip.
        (Some(IrType::TypeParam(_)), Some(IrType::TypeParam(_))) => false,

        // One param, one concrete - skip (call-site substitution needed).
        (Some(IrType::TypeParam(_)), _) | (_, Some(IrType::TypeParam(_))) => true,

        // Compound types: recurse into args to detect mixed param/concrete inside.
        (Some(IrType::Ptr(ai)), Some(IrType::Ptr(bi))) => is_param_vs_concrete(ctx, *ai, *bi),
        (Some(IrType::Generic(_, a_args)), Some(IrType::Generic(_, b_args))) => a_args
            .iter()
            .zip(b_args.iter())
            .any(|(aa, ba)| match (aa, ba) {
                (IrTypeArg::Type(at), IrTypeArg::Type(bt)) => is_param_vs_concrete(ctx, *at, *bt),
                _ => false,
            }),
        (Some(IrType::Tuple(a_elems)), Some(IrType::Tuple(b_elems))) => a_elems
            .iter()
            .zip(b_elems.iter())
            .any(|(&at, &bt)| is_param_vs_concrete(ctx, at, bt)),
        // Different concrete types - real error, don't skip.
        _ => false,
    }
}

pub(crate) fn fmt_ty(ctx: &Context, module: &IrModule, id: TypeId) -> String {
    struct D<'a>(&'a Context, &'a IrModule, TypeId);
    impl fmt::Display for D<'_> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "!")?;
            match self.0.get_type(self.2) {
                None => write!(f, "<invalid>"),
                Some(ty) => fmt_type(f, self.0, self.1, ty),
            }
        }
    }
    format!("{}", D(ctx, module, id))
}

fn fmt_type(
    f: &mut fmt::Formatter<'_>,
    ctx: &Context,
    module: &IrModule,
    ty: &IrType,
) -> fmt::Result {
    use crate::old_parser::ir::types::{FloatKind, IrType, IrTypeArg};
    match ty {
        IrType::Unit => write!(f, "unit"),
        IrType::Bool => write!(f, "bool"),
        IrType::Never => write!(f, "never"),
        IrType::TypeVal => write!(f, "type"),
        IrType::Any => write!(f, "any"),
        IrType::Index => write!(f, "index"),
        IrType::None => write!(f, "none"),
        IrType::Integer(b) => write!(f, "i{b}"),
        IrType::Float(fk) => write!(
            f,
            "{}",
            match fk {
                FloatKind::F16 => "f16",
                FloatKind::BF16 => "bf16",
                FloatKind::F32 => "f32",
                FloatKind::F64 => "f64",
                FloatKind::F80 => "f80",
                FloatKind::F128 => "f128",
                FloatKind::PpcF128 => "ppc_f128",
            }
        ),
        IrType::Ptr(inner) => {
            write!(f, "ptr(")?;
            fmt_type_ref(f, ctx, module, *inner)?;
            write!(f, ")")
        }
        IrType::Tuple(elems) => {
            write!(f, "tuple(")?;
            for (i, &e) in elems.iter().enumerate() {
                if i > 0 {
                    write!(f, ", ")?;
                }
                fmt_type_ref(f, ctx, module, e)?;
            }
            write!(f, ")")
        }
        IrType::Named(id) => write!(f, "{}", module.get_ident(*id)),
        // Nominal aggregate: print by name (body lives at its alias definition).
        IrType::Aggregate(sid) => {
            write!(f, "{}", module.get_ident(module.aggregate_info(*sid).name))
        }
        IrType::Generic(name, args) => {
            write!(f, "{}", module.get_ident(*name))?;
            if !args.is_empty() {
                write!(f, "(")?;
                for (i, arg) in args.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    match arg {
                        IrTypeArg::Type(t) => fmt_type_ref(f, ctx, module, *t)?,
                        IrTypeArg::Attr(_) => write!(f, "#<attr>")?,
                    }
                }
                write!(f, ")")?;
            }
            Ok(())
        }
        IrType::Pending => write!(f, "<pending>"),
        IrType::Poison => write!(f, "<poison>"),
        _ => write!(f, "<type>"),
    }
}

fn fmt_type_ref(
    f: &mut fmt::Formatter<'_>,
    ctx: &Context,
    module: &IrModule,
    id: TypeId,
) -> fmt::Result {
    write!(f, "!")?;
    match ctx.get_type(id) {
        None => write!(f, "<invalid>"),
        Some(ty) => fmt_type(f, ctx, module, ty),
    }
}
