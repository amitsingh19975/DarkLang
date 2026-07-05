//! Structural verification — well-formedness checks that must hold before the IR
//! is interpreted or lowered. Function-anchored; recurses into nested regions.
//!
//! Checks: terminator presence (E067), branch-arg arity/type (E068/E069),
//! undefined SSA (E054), SSA dominance (E070), and dialect-specific op checks
//! (struct/union accessors) via `IrDialect::verify_op`.
//!
//! Dominance comes from the cached [`DominanceInfo`] analysis (one `DomTree` per
//! `SsaCfg` region) — verify is a *consumer*, not the owner. Graph regions are
//! dataflow: defined-ness checked, dominance/terminators skipped.

use ahash::AHashMap;
use dark_lang_common::{index::Index, lexer::token_buffer::TokenIndex, value_store::IdentifierId};
use dark_lang_diagnostics::{
    emitter::Emitter,
    errors::diganostic_error::{
        BranchArgArity, BranchArgType, MissingTerminator, SsaNotDominated, UndefinedSsaValue,
    },
};
use smallvec::SmallVec;

use crate::parser::{
    ir::{
        block::{Op, RegionKind},
        context::Context,
        ids::{RegionId, TypeId, ValueId},
        module::IrModule,
        operand::IrOperand,
    },
    op::OpFlags,
    pass::{
        AnalysisPreservation, OpAnchor, OpRefMut, Pass, PassContext, PassResult,
        analysis::AnalysisManager,
        dominance::DominanceInfo,
    },
    passes::{subtype::assignable, type_inference::fmt_ty},
};

pub struct VerifyPass;

impl Pass for VerifyPass {
    fn name(&self) -> &'static str {
        "verify"
    }

    fn anchor(&self) -> OpAnchor {
        OpAnchor::Function
    }

    fn run(
        &mut self,
        op: OpRefMut<'_>,
        am: &mut AnalysisManager,
        ctx: &mut PassContext,
        emitter: &Emitter<'_, TokenIndex>,
    ) -> PassResult {
        // Cached dominator trees (built once, shared with future passes).
        let dominance: &DominanceInfo = am.get_analysis::<DominanceInfo>(op.as_ref(), ctx);
        let ir_ctx = ctx.ir_ctx.clone();
        let module = op.module();
        let func = op.func();

        let body = func.body;
        if !body.is_valid() {
            return PassResult::Success; // forward declaration — no body to check
        }

        // Function params are defined "above" the body region.
        let mut outer = Scope::new(None);
        for p in &func.params {
            outer.define(p.value, Def::Above);
        }

        let mut errors = 0usize;
        verify_region(&ir_ctx, module, dominance, body, &outer, emitter, &mut errors);

        if errors == 0 {
            PassResult::Success
        } else {
            PassResult::Failure
        }
    }

    fn preserved_analyses(&self) -> AnalysisPreservation {
        AnalysisPreservation::all()
    }
}


/// Where an SSA value is defined, relative to the region being checked.
#[derive(Clone, Copy)]
enum Def {
    /// Defined in an enclosing region (or a dominating site of it) — always
    /// dominates uses in this region.
    Above,
    /// Defined in this region at `(block index, op position)`. Block/region args
    /// use position `-1` (before any op).
    Here(usize, i32),
}

struct Scope<'a> {
    parent: Option<&'a Scope<'a>>,
    current: AHashMap<ValueId, Def>,
}

impl<'a> Scope<'a> {
    fn new(parent: Option<&'a Self>) -> Self {
        Self {
            parent,
            current: Default::default(),
        }
    }

    fn get(&self, id: &ValueId) -> Option<Def> {
        if let Some(d) = self.current.get(id) {
            return Some(*d);
        }

        self.parent.and_then(|scope| scope.get(id))
    }

    fn define(&mut self, id: ValueId, def: Def) {
        self.current.insert(id, def);
    }

    fn iter<'s>(&'s self) -> ScopeIter<'s, 'a> {
        ScopeIter { next: Some(self) }
    }
}

struct ScopeIter<'s, 'a> {
    next: Option<&'s Scope<'a>>,
}

impl<'s, 'a> Iterator for ScopeIter<'s, 'a> {
    // Each item yielded will be a reference to the definitions map of the current scope level
    type Item = &'s AHashMap<ValueId, Def>;

    fn next(&mut self) -> Option<Self::Item> {
        // 1. Check if there is a next scope to look at
        let current_scope = self.next?;

        // 2. Advance the iterator to the parent scope for the subsequent call
        self.next = current_scope.parent;

        // 3. Return the definitions map of the scope we just stepped into
        Some(&current_scope.current)
    }
}

/// Verify one region (terminators, branch args, SSA dominance for SsaCfg),
/// then recurse into nested op regions. `inherited` holds values visible from
/// enclosing scopes (all `Def::Above`), threaded through `visible_at` so a
/// nested region only sees enclosing values whose def dominates its parent op.
fn verify_region<'a>(
    ctx: &Context,
    module: &IrModule,
    dominance: &DominanceInfo,
    region_id: RegionId,
    parent_scope: &'a Scope<'a>,
    emitter: &Emitter<'_, TokenIndex>,
    errors: &mut usize,
) {
    let region = module.region(region_id);
    let block_ids = &region.blocks;
    if block_ids.is_empty() {
        return;
    }
    // Graph regions are dataflow: no SSA dominance, no CFG terminators.
    let is_ssa = region.kind == RegionKind::SsaCfg;

    // Target-block parameter types, keyed by label — for branch arg checks.
    let mut block_params: AHashMap<IdentifierId, SmallVec<[TypeId; 4]>> = AHashMap::new();
    for &bid in block_ids {
        let b = module.block(bid);
        block_params.insert(
            b.label,
            b.args.iter().map(|&v| module.value(v).ty).collect(),
        );
    }

    let mut scope = Scope::new(Some(&parent_scope));

    // Definition map for this region: inherited (Above) + region params + block
    // args (pos -1) + op results (pos N).
    for p in &region.params {
        scope.define(p.value, Def::Above);
    }

    for (i, &bid) in block_ids.iter().enumerate() {
        let block = module.block(bid);
        for &a in &block.args {
            scope.define(a, Def::Here(i, -1));
        }

        for (pos, oid) in module.block_ops(bid).enumerate() {
            for &r in &module.op(oid).results {
                scope.define(r, Def::Here(i, pos as i32));
            }
        }
    }

    for (i, &bid) in block_ids.iter().enumerate() {
        let block = module.block(bid);
        let label = module.get_ident(block.label);

        // 1. Terminator presence (SsaCfg only).
        let last = module.block_last(bid);
        if is_ssa
            && !(last.is_valid()
                && module.op(last).flags.contains(OpFlags::IS_TERMINATOR))
        {
            *errors += 1;
            let span = module.get_token_span(block.label_token);
            emitter
                .error(span.start_index(), MissingTerminator::message(label))
                .code(MissingTerminator::CODE)
                .set_primary_marker_len(label.chars().count() + 1)
                .emit()
                .ok();
        }

        // Unreachable blocks have no dominance relation — skip dominance there
        // (still recurse for nested regions / branch checks).
        let reachable =
            !is_ssa || i == 0 || dominance.idom(module, region_id, i).is_some();

        for (pos, oid) in module.block_ops(bid).enumerate() {
            let op = module.op(oid);

            // 2. Branch-target arg checks.
            check_branch_args(ctx, module, op, &block_params, emitter, errors);

            // 2b. Dialect-specific op checks (struct/union accessor fields, …).
            if let Some(d) = op.dialect.and_then(|d| ctx.dialects.read().find_dialect(d)) {
                d.verify_op(op, module, ctx, emitter, errors);
            }

            // 3. Use-def: defined-ness (E054) for both region kinds; dominance
            // ordering (E070) only for SsaCfg. Unreachable SsaCfg blocks skipped.
            if reachable {
                for (idx, operand) in op.operands.iter().enumerate() {
                    match operand {
                        IrOperand::Ssa(v) => {
                            let span = op.operand_spans.get(idx).copied();
                            check_use(
                                module,
                                dominance,
                                region_id,
                                &scope,
                                is_ssa,
                                *v,
                                i,
                                pos,
                                span,
                                emitter,
                                errors,
                            );
                        }
                        IrOperand::BlockRef {
                            args, arg_spans, ..
                        } => {
                            for (j, a) in args.iter().enumerate() {
                                if let IrOperand::Ssa(v) = a {
                                    let span = arg_spans.get(j).copied();
                                    check_use(
                                module,
                                dominance,
                                region_id,
                                &scope,
                                        is_ssa,
                                        *v,
                                        i,
                                        pos,
                                        span,
                                        emitter,
                                        errors,
                                    );
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }

            // 4. Recurse into nested regions. An IsolatedFromAbove op starts a
            // fresh scope; otherwise the child inherits values that dominate this
            // op's site.
            if !op.regions.is_empty() {
                let child_inherited = if op.flags.contains(OpFlags::ISOLATED_FROM_ABOVE) {
                    Scope::new(None)
                } else {
                    visible_at(module, dominance, region_id, &scope, is_ssa, i, pos)
                };
                for &child in &op.regions {
                    verify_region(ctx, module, dominance, child, &child_inherited, emitter, errors);
                }
            }
        }
    }
}

/// Values from `defs` whose definition dominates the site `(block, pos)`,
/// re-tagged `Above` for a nested region. Graph regions (no dominance) expose
/// every value.
fn visible_at<'a>(
    module: &IrModule,
    dominance: &DominanceInfo,
    region: RegionId,
    scope: &Scope<'_>,
    is_ssa: bool,
    block: usize,
    pos: usize,
) -> Scope<'a> {
    let mut out = Scope::new(None);
    for s in scope.iter() {
        for (&v, &d) in s {
            let dominates = match d {
                Def::Above => true,
                Def::Here(db, dpos) => {
                    if !is_ssa {
                        true
                    } else if db == block {
                        dpos < pos as i32
                    } else {
                        dominance.dominates(module, region, db, block)
                    }
                }
            };
            if dominates {
                out.define(v, Def::Above);
            }
        }
    }
    out
}

/// Branch-target argument arity (E068) + type (E069) checks for one op.
fn check_branch_args(
    ctx: &Context,
    module: &IrModule,
    op: &Op,
    block_params: &AHashMap<IdentifierId, SmallVec<[TypeId; 4]>>,
    emitter: &Emitter<'_, TokenIndex>,
    errors: &mut usize,
) {
    for (idx, operand) in op.operands.iter().enumerate() {
        let IrOperand::BlockRef {
            label,
            args,
            arg_spans,
        } = operand
        else {
            continue;
        };
        let Some(expected) = block_params.get(&label) else {
            continue; // target in another region — not this region's concern
        };
        let tgt = module.get_ident(*label);
        let span = op
            .operand_spans
            .get(idx)
            .filter(|s| s.is_valid())
            .map(|&s| module.get_token_span(s))
            .unwrap_or_else(|| module.get_token_span(op.src_token));
        let marker = tgt.chars().count() + 1;

        if args.len() != expected.len() {
            *errors += 1;
            emitter
                .error(
                    span.start_index(),
                    BranchArgArity::message(tgt, args.len(), expected.len()),
                )
                .code(BranchArgArity::CODE)
                .set_primary_marker_len(marker)
                .emit()
                .ok();
            continue;
        }

        for (i, (arg, &exp_ty)) in args.iter().zip(expected.iter()).enumerate() {
            let IrOperand::Ssa(vid) = arg else { continue };
            let arg_ty = module.value(*vid).ty;
            if !arg_ty.is_valid() || !exp_ty.is_valid() {
                continue;
            }
            if !assignable(ctx, arg_ty, exp_ty, &mut Default::default()) {
                *errors += 1;
                let arg_name = format!("%{}", module.get_ident(module.value(*vid).name));
                let arg_span = arg_spans
                    .get(i)
                    .filter(|s| s.is_valid())
                    .map(|&s| module.get_token_span(s))
                    .unwrap_or(span);
                emitter
                    .error(
                        arg_span.start_index(),
                        BranchArgType::message(
                            &arg_name,
                            tgt,
                            &fmt_ty(ctx, module, exp_ty),
                            &fmt_ty(ctx, module, arg_ty),
                        ),
                    )
                    .code(BranchArgType::CODE)
                    .set_primary_marker_len(arg_span.len().max(1))
                    .emit()
                    .ok();
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn check_use(
    module: &IrModule,
    dominance: &DominanceInfo,
    region: RegionId,
    scope: &Scope<'_>,
    is_ssa: bool,
    v: ValueId,
    use_block: usize,
    use_pos: usize,
    span: Option<crate::parser::ir::loc::TokenSpanIndex>,
    emitter: &Emitter<'_, TokenIndex>,
    errors: &mut usize,
) {
    let Some(d) = scope.get(&v) else {
        // Not defined in any enclosing scope — genuinely undefined SSA.
        *errors += 1;
        let name = format!("%{}", module.get_ident(module.value(v).name));
        let span = span
            .filter(|s| s.is_valid())
            .map(|s| module.get_token_span(s))
            .unwrap_or_else(|| module.get_token_span(module.value(v).name_token));
        emitter
            .error(
                span.start_index(),
                UndefinedSsaValue::message(module.get_ident(module.value(v).name)),
            )
            .code(UndefinedSsaValue::CODE)
            .set_primary_marker_len(span.len().max(name.chars().count()))
            .emit()
            .ok();
        return;
    };
    let dominated = match d {
        Def::Above => true,
        // Graph regions: any def in the region is visible everywhere (dataflow,
        // no ordering). SsaCfg: def must come before / dominate the use.
        Def::Here(db, dpos) => {
            if !is_ssa {
                true
            } else if db == use_block {
                dpos < use_pos as i32
            } else {
                dominance.dominates(module, region, db, use_block)
            }
        }
    };
    if dominated {
        return;
    }

    *errors += 1;
    let name = format!("%{}", module.get_ident(module.value(v).name));
    let span = span
        .filter(|s| s.is_valid())
        .map(|s| module.get_token_span(s))
        .unwrap_or_else(|| module.get_token_span(module.value(v).name_token));
    emitter
        .error(span.start_index(), SsaNotDominated::message(&name))
        .code(SsaNotDominated::CODE)
        .set_primary_marker_len(span.len().max(name.chars().count()))
        .emit()
        .ok();
}
