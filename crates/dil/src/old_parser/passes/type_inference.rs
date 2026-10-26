use std::collections::VecDeque;

use ahash::AHashMap;
use dark_lang_common::index::Index;
use dark_lang_diagnostics::{
    annotated_string::AnnotatedString,
    basic::{Applicability, Fix},
    errors::diganostic_error::{
        CannotInferType, ResultArityMismatch, ResultTypeMismatch, ReturnArityMismatch,
        ReturnTypeMismatch, YieldArityMismatch, YieldTypeMismatch,
    },
};
use smallvec::{SmallVec, smallvec};

use crate::parser::{
    dialect::{InferCtx, InferOutcome},
    ir::{
        context::Context,
        ids::{OpId, RegionId, TypeId, ValueId},
        loc::TokenSpanIndex,
        module::Module,
        op::{Op, RegionKind},
        operand::Operand,
        types::{Type, TypeSig},
    },
    op_flags::OpFlags,
    pass::{
        IrDiagnosticLoc, Pass, PassDiagnostics, PassFailure, PassResult, PassSession,
        token_source_span,
    },
    passes::SymbolTable,
    type_match::{TypeMatch, TypeSubst, assignable, substitute},
};

pub struct TypeInferencePass;

impl Pass for TypeInferencePass {
    fn name(&self) -> &'static str {
        "type-inference"
    }

    fn run(&mut self, target: OpId, session: &mut PassSession<'_>) -> PassResult {
        let symbols = session.analysis::<SymbolTable>(target)?;

        let mut types = AHashMap::<ValueId, TypeId>::new();
        let mut inferred_outputs = AHashMap::<OpId, SmallVec<[TypeId; 2]>>::new();
        let mut failed = false;
        let mut ops = Vec::new();
        {
            let module = session.module();
            let ctx = session.ctx();
            let diagnostics = session.diagnostic();

            collect_ops(module, target, &mut ops);

            seed(module, target, &ops, &mut types);
            infer_to_fixed_point(
                module,
                ctx,
                &symbols,
                &diagnostics,
                &ops,
                &mut types,
                &mut inferred_outputs,
                &mut failed,
            );
            validate_parent_returns(
                module,
                ctx,
                &symbols,
                &diagnostics,
                &ops,
                &types,
                &mut failed,
            );
            report_unresolved(module, &diagnostics, &ops, &types, &mut failed);
        }

        let module = session.rewriter().module_mut();
        for (&value, &ty) in &types {
            if ty.is_valid() && module.values.contains(value) {
                module.value_mut(value).ty = ty;
            }
        }
        commit_inferred_types(module, &ops, &types, &inferred_outputs);

        if failed { Err(PassFailure) } else { Ok(()) }
    }
}

/// Write resolved result types back to the operation signature as well as the
/// result values. Inference may start from an absent or partial signature, so
/// keep existing input/output annotations and fill only the corresponding
/// resolved result slots.
fn commit_inferred_types(
    module: &mut Module,
    ops: &[OpId],
    types: &AHashMap<ValueId, TypeId>,
    inferred_outputs: &AHashMap<OpId, SmallVec<[TypeId; 2]>>,
) {
    for &op_id in ops {
        let results = module.op(op_id).results.clone();
        let resolved: Vec<_> = if results.is_empty() {
            inferred_outputs
                .get(&op_id)
                .map(|outputs| outputs.to_vec())
                .unwrap_or_default()
        } else {
            results
                .iter()
                .map(|result| types.get(result).copied().unwrap_or(TypeId::INVALID))
                .collect()
        };
        if !resolved.iter().any(|ty| ty.is_valid()) {
            continue;
        }
        let output_count = resolved.len();

        let signature = module
            .op_mut(op_id)
            .type_sig
            .get_or_insert_with(|| TypeSig {
                inputs: Vec::new(),
                outputs: vec![TypeId::INVALID; output_count],
            });
        if signature.outputs.len() < output_count {
            signature.outputs.resize(output_count, TypeId::INVALID);
        }
        for (output, ty) in signature.outputs.iter_mut().zip(resolved) {
            // An explicit annotation is a constraint, not a placeholder. Keep
            // it for dialect verification instead of silently replacing a
            // contradictory type with the inferred one.
            if !output.is_valid() && ty.is_valid() {
                *output = ty;
            }
        }
    }
}

fn collect_ops(module: &Module, root: OpId, out: &mut Vec<OpId>) {
    out.push(root);
    for &region in &module.op(root).regions {
        for &block in &module.region(region).blocks {
            for child in module.block_ops(block) {
                collect_ops(module, child, out);
            }
        }
    }
}

/// Seed the types that are already known: block args and region params (always
/// explicitly typed), function parameters, and explicit `type_sig.outputs`.
fn seed(module: &Module, root: OpId, ops: &[OpId], types: &mut AHashMap<ValueId, TypeId>) {
    for &region in &module.op(root).regions {
        seed_region(module, region, types);
    }
    for &op_id in ops {
        if let Some(func) = module.op_func(op_id) {
            for param in &func.params {
                if param.ty.is_valid() {
                    types.insert(param.value, param.ty);
                }
            }
        }
        let op = module.op(op_id);
        if let Some(signature) = &op.type_sig {
            for (index, &result) in op.results.iter().enumerate() {
                if let Some(&ty) = signature.outputs.get(index) {
                    if ty.is_valid() {
                        types.insert(result, ty);
                    }
                }
            }
        }
    }
}

fn seed_region(module: &Module, region: RegionId, types: &mut AHashMap<ValueId, TypeId>) {
    let region = module.region(region);
    for param in &region.params {
        if param.ty.is_valid() {
            types.insert(param.value, param.ty);
        }
    }
    for &block in &region.blocks {
        for &arg in &module.block(block).args {
            let ty = module.value(arg).ty;
            if ty.is_valid() {
                types.insert(arg, ty);
            }
        }
        for op in module.block_ops(block) {
            for &child in &module.op(op).regions {
                seed_region(module, child, types);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn infer_to_fixed_point(
    module: &Module,
    ctx: &Context,
    symbols: &SymbolTable,
    diagnostics: &PassDiagnostics<'_>,
    ops: &[OpId],
    types: &mut AHashMap<ValueId, TypeId>,
    inferred_outputs: &mut AHashMap<OpId, SmallVec<[TypeId; 2]>>,
    failed: &mut bool,
) {
    // value → indices of ops that consume it, so resolving a type re-fires only
    // its dependents instead of rescanning every op.
    let mut users = AHashMap::<ValueId, SmallVec<[usize; 4]>>::new();
    for (index, &op_id) in ops.iter().enumerate() {
        for value in consumed_values(module, op_id) {
            users.entry(value).or_default().push(index);
        }
    }

    let mut queue = VecDeque::from_iter(0..ops.len());
    let mut in_queue = vec![true; ops.len()];
    let mut done = vec![false; ops.len()];
    let mut operand_types = Vec::<TypeId>::new();

    while let Some(index) = queue.pop_front() {
        in_queue[index] = false;
        if done[index] {
            continue;
        }

        let op_id = ops[index];
        let op = module.op(op_id);

        let mut newly = SmallVec::<[ValueId; 2]>::new();
        let op_name = module.get_string(op.op_name);
        let mut completed = false;

        let region_yield = (!op.results.is_empty()).then(|| {
            infer_from_region_yields(
                module,
                ctx,
                symbols,
                diagnostics,
                op,
                types,
                &mut operand_types,
            )
        });

        // Structural results the engine knows without a dialect hook: a Callable
        // region makes the op a function value; yielding regions unify every
        // branch terminator before forwarding their common tuple.
        if !op.results.is_empty()
            && let Some(outputs) = infer_from_callable_region(module, ctx, op)
        {
            *failed |=
                !validate_result_annotation(module, ctx, diagnostics, op_id, op, op_name, &outputs);
            inferred_outputs.insert(op_id, outputs.clone());
            commit_outputs(op, &outputs, types, &mut newly);
            completed = true;
        } else if matches!(region_yield.as_ref(), Some(Err(()))) {
            let poison = ctx.intern_type(Type::Poison);
            for &result in &op.results {
                types.insert(result, poison);
            }
            completed = true;
            *failed = true;
        } else if let Some(Ok(Some(outputs))) = region_yield {
            *failed |=
                !validate_result_annotation(module, ctx, diagnostics, op_id, op, op_name, &outputs);
            inferred_outputs.insert(op_id, outputs.clone());
            commit_outputs(op, &outputs, types, &mut newly);
            completed = true;
        } else if let Some(dialect) = module.resolve_dialect(ctx, op.dialect) {
            if let Some(hook) = dialect.type_infer(op_name) {
                resolve_operand_types(module, ctx, symbols, op_id, op, types, &mut operand_types);
                let cx = InferCtx {
                    op_id,
                    op,
                    operands: &operand_types,
                    ctx,
                    module,
                    diagnostics,
                };
                match hook.infer(&cx) {
                    InferOutcome::Inferred { outputs } => {
                        *failed |= !validate_result_annotation(
                            module,
                            ctx,
                            diagnostics,
                            op_id,
                            op,
                            op_name,
                            &outputs,
                        );
                        inferred_outputs.insert(op_id, outputs.clone());
                        commit_outputs(op, &outputs, types, &mut newly);
                        completed = true;
                    }
                    InferOutcome::Deferred => {}
                    InferOutcome::Failed => {
                        // The hook already reported the error. Poison the results so
                        // they count as resolved (no redundant E060) and suppress
                        // cascading type errors downstream.
                        let poison = ctx.intern_type(Type::Poison);
                        for &result in &op.results {
                            types.insert(result, poison);
                        }
                        completed = true;
                        *failed = true;
                    }
                }
            } else {
                completed = op.results.is_empty() || all_results_resolved(op, types);
            }
        } else {
            completed = op.results.is_empty() || all_results_resolved(op, types);
        }

        done[index] = completed;

        for value in newly {
            if let Some(dependents) = users.get(&value) {
                for &dependent in dependents {
                    if !done[dependent] && !in_queue[dependent] {
                        in_queue[dependent] = true;
                        queue.push_back(dependent);
                    }
                }
            }
        }
    }
}

/// Compare a dialect's independently inferred semantic output tuple with the
/// op's declared output annotation. A missing/invalid annotation is an
/// inference hole and may be filled later; a valid annotation is a constraint
/// and must agree with the typing rule for every operation.
fn validate_result_annotation(
    module: &Module,
    ctx: &Context,
    diagnostics: &PassDiagnostics<'_>,
    op_id: OpId,
    op: &Op,
    op_name: &str,
    inferred: &[TypeId],
) -> bool {
    let Some(signature) = &op.type_sig else {
        return true;
    };

    if signature.outputs.len() != inferred.len() {
        diagnostics.error_with(
            IrDiagnosticLoc::OpName {
                op: op_id,
                source: op.src_token,
            },
            ResultArityMismatch::diag(op_name, inferred.len(), signature.outputs.len()),
            |builder| {
                builder
                    .found_at_loc(
                        IrDiagnosticLoc::OpName {
                            op: op_id,
                            source: op.op_name_token,
                        },
                        AnnotatedString::builder()
                            .plain("typing rule produces ")
                            .found(type_tuple(module, ctx, inferred.iter().copied()))
                            .build(),
                    )
                    .group(|group| {
                        group.note_at_loc(
                            IrDiagnosticLoc::Source(op.type_sig_token),
                            AnnotatedString::builder()
                                .plain("result annotation declares ")
                                .expected(type_tuple(
                                    module,
                                    ctx,
                                    signature.outputs.iter().copied(),
                                ))
                                .build(),
                        )
                    })
                    .help("remove or correct the result type annotation")
            },
        );
        return false;
    }

    let mut valid = true;
    let mut subst = TypeSubst::default();
    for (index, (&found, &expected)) in inferred.iter().zip(&signature.outputs).enumerate() {
        // INVALID is an inference hole, not an explicit constraint.
        if !found.is_valid()
            || !expected.is_valid()
            || assignable(ctx, found, expected, &mut subst) != TypeMatch::Mismatch
        {
            continue;
        }
        valid = false;
        let found_name = module.type_to_string(ctx, found);
        let expected_name = module.type_to_string(ctx, expected);
        // Anchor at the parsed op span. `op_name_token` is optional metadata and
        // must not force a generated-IR fallback when the source op is known.
        let loc = IrDiagnosticLoc::OpName {
            op: op_id,
            source: op.src_token,
        };
        let found_loc = inferred_output_loc(module, op_id, op, index);
        let output_token = op.output_type_tokens.get(index).copied();
        let annotation_loc = if let Some(token) = output_token.filter(|token| token.is_valid()) {
            IrDiagnosticLoc::Source(token)
        } else if op.type_sig_token.is_valid() {
            IrDiagnosticLoc::Source(op.type_sig_token)
        } else {
            loc
        };
        let context_note = contradiction_context(module, ctx, op_id, op, index);
        diagnostics.error_with(
            loc,
            ResultTypeMismatch::diag(index, op_name, &found_name, &expected_name),
            |builder| {
                let builder = builder
                    .found_at_loc(
                        found_loc,
                        AnnotatedString::builder()
                            .plain(inferred_label(op_name))
                            .found(found_name.clone())
                            .build(),
                    )
                    .expected_at_loc(
                        annotation_loc,
                        AnnotatedString::builder()
                            .plain("annotation declares ")
                            .expected(expected_name.clone())
                            .build(),
                    );
                let builder = if let Some((context_loc, message)) = context_note {
                    builder.group(|group| group.note_at_loc(context_loc, message))
                } else {
                    builder
                };
                if let Some(span) = output_token.and_then(|token| token_source_span(module, token))
                {
                    builder.fix(
                        Fix::replace(
                            span,
                            found_name.clone(),
                            Some(
                                AnnotatedString::builder()
                                    .plain("replace the annotation with ")
                                    .expected(found_name.clone())
                                    .build(),
                            ),
                        )
                        .with_applicability(Applicability::MachineApplicable),
                    )
                } else {
                    builder.help("change the annotation to the inferred type")
                }
            },
        );
    }
    valid
}

fn inferred_label(op_name: &str) -> &'static str {
    match op_name {
        "ctrl.ret" => "returned value has type ",
        "ctrl.yield" => "yielded value has type ",
        _ => "typing rule infers ",
    }
}

fn inferred_output_loc(module: &Module, op_id: OpId, op: &Op, index: usize) -> IrDiagnosticLoc {
    let name = module.get_string(op.op_name);
    if matches!(name, "ctrl.ret" | "ctrl.yield") && index < op.operands.len() {
        return IrDiagnosticLoc::Operand {
            op: op_id,
            index,
            source: op.operand_spans.get(index).copied().unwrap_or(op.src_token),
        };
    }
    if let Some(&result) = op.results.get(index) {
        let token = module.value(result).name_token;
        if token.is_valid() {
            return IrDiagnosticLoc::Source(token);
        }
    }
    IrDiagnosticLoc::OpName {
        op: op_id,
        source: op.src_token,
    }
}

/// Point at the surrounding contract that gives a terminator/region result its
/// semantic meaning. These are grouped with the primary contradiction rather
/// than rendered as detached note boxes.
fn contradiction_context(
    module: &Module,
    ctx: &Context,
    _op_id: OpId,
    op: &Op,
    index: usize,
) -> Option<(IrDiagnosticLoc, AnnotatedString)> {
    match module.get_string(op.op_name) {
        "ctrl.ret" => return enclosing_return_contract(module, ctx, op, index),
        "ctrl.yield" => return enclosing_yield_contract(module, ctx, op, index),
        _ => {}
    }

    // A region-bearing op may infer its result from a `ctrl.yield`; identify
    // that exact yielded value as the source of the inferred result type.
    for &region in &op.regions {
        for &block in &module.region(region).blocks {
            let term = module.block_last(block);
            if !term.is_valid() || !module.op(term).flags.contains(OpFlags::YIELD) {
                continue;
            }
            let yield_op = module.op(term);
            let span = yield_op
                .operand_spans
                .get(index)
                .copied()
                .unwrap_or(yield_op.src_token);
            return Some((
                IrDiagnosticLoc::Operand {
                    op: term,
                    index,
                    source: span,
                },
                AnnotatedString::builder()
                    .plain("region result is inferred from this yielded value")
                    .build(),
            ));
        }
    }
    None
}

fn enclosing_return_contract(
    module: &Module,
    ctx: &Context,
    op: &Op,
    index: usize,
) -> Option<(IrDiagnosticLoc, AnnotatedString)> {
    let mut region = module.block(op.parent).parent;
    loop {
        let owner = module.region(region).parent;
        if let Some(function) = module.op_func(owner) {
            let &ty = function.ret_ty.get(index)?;
            let token = function
                .ret_type_tokens
                .get(index)
                .copied()
                .unwrap_or(function.src_token);
            return Some((
                IrDiagnosticLoc::Source(token),
                AnnotatedString::builder()
                    .plain("parent callable requires ")
                    .expected(module.type_to_string(ctx, ty))
                    .plain(" here")
                    .build(),
            ));
        }
        let parent_block = module.op(owner).parent;
        if !parent_block.is_valid() {
            return None;
        }
        region = module.block(parent_block).parent;
    }
}

fn enclosing_yield_contract(
    module: &Module,
    ctx: &Context,
    op: &Op,
    index: usize,
) -> Option<(IrDiagnosticLoc, AnnotatedString)> {
    let region = module.block(op.parent).parent;
    let parent = module.region(region).parent;
    let &result = module.op(parent).results.get(index)?;
    let value = module.value(result);
    let loc = if value.name_token.is_valid() {
        IrDiagnosticLoc::Source(value.name_token)
    } else {
        IrDiagnosticLoc::OpName {
            op: parent,
            source: module.op(parent).src_token,
        }
    };
    Some((
        loc,
        AnnotatedString::builder()
            .plain("enclosing operation result has type ")
            .expected(module.type_to_string(ctx, value.ty))
            .build(),
    ))
}

fn type_tuple(module: &Module, ctx: &Context, types: impl IntoIterator<Item = TypeId>) -> String {
    let names: Vec<_> = types
        .into_iter()
        .map(|ty| module.type_to_string(ctx, ty))
        .collect();
    match names.as_slice() {
        [] => "()".to_owned(),
        [one] => one.clone(),
        _ => format!("({})", names.join(", ")),
    }
}

/// Resolve each operand of `op` to a type, positional and one-per-operand.
/// `TypeId::INVALID` marks an operand whose type is not (yet) known.
#[allow(clippy::too_many_arguments)]
fn resolve_operand_types(
    module: &Module,
    ctx: &Context,
    symbols: &SymbolTable,
    op_id: OpId,
    op: &Op,
    types: &AHashMap<ValueId, TypeId>,
    out: &mut Vec<TypeId>,
) {
    out.clear();
    for operand in &op.operands {
        out.push(match operand {
            Operand::Ssa(value) => types.get(value).copied().unwrap_or(TypeId::INVALID),
            Operand::Global(path) => symbols
                .symbol_type(module, ctx, op_id, path)
                .unwrap_or(TypeId::INVALID),
            Operand::IntLit { ty, .. } | Operand::RealLit { ty, .. } | Operand::TypeVal(ty) => *ty,
            Operand::BoolLit(_) => ctx.intern_type(Type::Bool),
            _ => TypeId::INVALID,
        });
    }
}

/// An op that owns a single `Callable` region (e.g. `func.closure`) produces a
/// function value whose type is that region's signature.
fn infer_from_callable_region(
    module: &Module,
    ctx: &Context,
    op: &Op,
) -> Option<SmallVec<[TypeId; 2]>> {
    let mut callable = None;
    for &region in &op.regions {
        if module.region(region).kind == RegionKind::Callable {
            if callable.is_some() {
                return None;
            }
            callable = Some(region);
        }
    }
    let region = module.region(callable?);
    let signature = TypeSig {
        inputs: region.params.iter().map(|param| param.ty).collect(),
        outputs: region.ret.clone(),
    };
    Some(smallvec![ctx.intern_type(Type::FuncType(signature))])
}

fn infer_from_region_yields(
    module: &Module,
    ctx: &Context,
    symbols: &SymbolTable,
    diagnostics: &PassDiagnostics<'_>,
    op: &Op,
    types: &AHashMap<ValueId, TypeId>,
    operand_types: &mut Vec<TypeId>,
) -> Result<Option<SmallVec<[TypeId; 2]>>, ()> {
    let mut established: Option<(OpId, SmallVec<[TypeId; 2]>)> = None;
    let mut deferred = false;
    for &region in &op.regions {
        for &block in &module.region(region).blocks {
            let term = module.block_last(block);
            if !term.is_valid() || !module.op(term).flags.contains(OpFlags::YIELD) {
                continue;
            }
            let terminator = module.op(term);
            let Some(dialect) = module.resolve_dialect(ctx, terminator.dialect) else {
                continue;
            };
            let Some(hook) = dialect.type_infer(module.get_string(terminator.op_name)) else {
                continue;
            };
            resolve_operand_types(module, ctx, symbols, term, terminator, types, operand_types);
            let infer = InferCtx {
                op_id: term,
                op: terminator,
                operands: operand_types,
                ctx,
                module,
                diagnostics,
            };
            let outputs = match hook.infer(&infer) {
                InferOutcome::Inferred { outputs } => outputs,
                InferOutcome::Deferred => {
                    let annotated = terminator
                        .type_sig
                        .as_ref()
                        .map(|signature| SmallVec::<[TypeId; 2]>::from_slice(&signature.outputs))
                        .filter(|outputs| outputs.iter().all(|ty| ty.is_valid()));
                    let Some(outputs) = annotated else {
                        deferred = true;
                        continue;
                    };
                    outputs
                }
                InferOutcome::Failed => return Err(()),
            };

            let Some((first_term, first_outputs)) = established.as_mut() else {
                established = Some((term, outputs));
                continue;
            };
            if outputs.len() != first_outputs.len() {
                emit_yield_arity_contradiction(
                    module,
                    ctx,
                    diagnostics,
                    term,
                    &outputs,
                    *first_term,
                    first_outputs,
                );
                return Err(());
            }
            for (index, (&found, expected)) in
                outputs.iter().zip(first_outputs.iter_mut()).enumerate()
            {
                let mut subst = TypeSubst::default();
                if assignable(ctx, found, *expected, &mut subst) != TypeMatch::Mismatch {
                    *expected = substitute(ctx, *expected, &subst);
                    continue;
                }
                let mut reverse = TypeSubst::default();
                if assignable(ctx, *expected, found, &mut reverse) != TypeMatch::Mismatch {
                    *expected = substitute(ctx, found, &reverse);
                    continue;
                }
                emit_yield_type_contradiction(
                    module,
                    ctx,
                    diagnostics,
                    term,
                    index,
                    found,
                    *first_term,
                    *expected,
                );
                return Err(());
            }
        }
    }
    if deferred {
        Ok(None)
    } else {
        Ok(established.map(|(_, outputs)| outputs))
    }
}

struct ReturnContract {
    owner: OpId,
    expected: SmallVec<[(TypeId, TokenSpanIndex); 2]>,
}

#[allow(clippy::too_many_arguments)]
fn validate_parent_returns(
    module: &Module,
    ctx: &Context,
    symbols: &SymbolTable,
    diagnostics: &PassDiagnostics<'_>,
    ops: &[OpId],
    types: &AHashMap<ValueId, TypeId>,
    failed: &mut bool,
) {
    let mut operands = Vec::new();
    for &op_id in ops {
        let op = module.op(op_id);
        if !op.flags.contains(OpFlags::RETURN) {
            continue;
        }
        let Some(contract) = enclosing_return_contract_for_inference(module, ctx, op) else {
            continue;
        };
        resolve_operand_types(module, ctx, symbols, op_id, op, types, &mut operands);
        if operands.iter().any(|ty| !ty.is_valid()) {
            continue;
        }
        let expected_types: SmallVec<[TypeId; 2]> =
            contract.expected.iter().map(|(ty, _)| *ty).collect();
        let expected_tuple = type_tuple(module, ctx, expected_types.iter().copied());
        if operands.len() != expected_types.len() {
            *failed = true;
            let found_tuple = type_tuple(module, ctx, operands.iter().copied());
            diagnostics.error_with(
                IrDiagnosticLoc::Source(op.src_token),
                ReturnArityMismatch::diag(&found_tuple, &expected_tuple),
                |diagnostic| {
                    diagnostic.group(|group| {
                        group.note_at_loc(
                            return_contract_loc(module, &contract, None),
                            AnnotatedString::builder()
                                .plain("the parent callable requires ")
                                .expected(expected_tuple.clone())
                                .build(),
                        )
                    })
                },
            );
            continue;
        }

        let mut subst = TypeSubst::default();
        for (index, (&found, &(expected, token))) in
            operands.iter().zip(&contract.expected).enumerate()
        {
            if assignable(ctx, found, expected, &mut subst) != TypeMatch::Mismatch {
                continue;
            }
            *failed = true;
            let found_name = module.type_to_string(ctx, found);
            let expected_name = module.type_to_string(ctx, expected);
            diagnostics.error_with(
                terminator_operand_loc(module, op_id, index),
                ReturnTypeMismatch::diag(&found_name, &expected_name),
                |diagnostic| {
                    diagnostic
                        .found_at_loc(
                            terminator_operand_loc(module, op_id, index),
                            AnnotatedString::builder()
                                .plain("returned value has type ")
                                .found(found_name.clone())
                                .build(),
                        )
                        .group(|group| {
                            group.note_at_loc(
                                return_contract_loc(module, &contract, Some(token)),
                                AnnotatedString::builder()
                                    .plain("parent callable requires ")
                                    .expected(expected_name.clone())
                                    .plain(" here")
                                    .build(),
                            )
                        })
                },
            );
        }
    }
}

fn enclosing_return_contract_for_inference(
    module: &Module,
    ctx: &Context,
    op: &Op,
) -> Option<ReturnContract> {
    if !op.parent.is_valid() {
        return None;
    }
    let mut region = module.block(op.parent).parent;
    loop {
        let region_data = module.region(region);
        let owner = region_data.parent;
        if region_data.kind == RegionKind::Callable {
            let expected = region_data
                .ret
                .iter()
                .copied()
                .filter(|ty| !matches!(ctx.get_type(*ty), Some(Type::Unit)))
                .map(|ty| (ty, TokenSpanIndex::INVALID))
                .collect();
            return Some(ReturnContract { owner, expected });
        }
        if let Some(function) = module.op_func(owner) {
            let expected = function
                .ret_ty
                .iter()
                .enumerate()
                .filter(|(_, ty)| !matches!(ctx.get_type(**ty), Some(Type::Unit)))
                .map(|(index, &ty)| {
                    (
                        ty,
                        function
                            .ret_type_tokens
                            .get(index)
                            .copied()
                            .unwrap_or(TokenSpanIndex::INVALID),
                    )
                })
                .collect();
            return Some(ReturnContract { owner, expected });
        }
        let parent_block = module.op(owner).parent;
        if !parent_block.is_valid() {
            return None;
        }
        region = module.block(parent_block).parent;
    }
}

fn return_contract_loc(
    module: &Module,
    contract: &ReturnContract,
    token: Option<TokenSpanIndex>,
) -> IrDiagnosticLoc {
    if let Some(token) = token.filter(|token| token.is_valid()) {
        IrDiagnosticLoc::Source(token)
    } else {
        let owner = module.op(contract.owner);
        IrDiagnosticLoc::OpName {
            op: contract.owner,
            source: if owner.op_name_token.is_valid() {
                owner.op_name_token
            } else {
                owner.src_token
            },
        }
    }
}

fn emit_yield_arity_contradiction(
    module: &Module,
    ctx: &Context,
    diagnostics: &PassDiagnostics<'_>,
    found_op: OpId,
    found: &[TypeId],
    expected_op: OpId,
    expected: &[TypeId],
) {
    let found_tuple = type_tuple(module, ctx, found.iter().copied());
    let expected_tuple = type_tuple(module, ctx, expected.iter().copied());
    diagnostics.error_with(
        IrDiagnosticLoc::Source(module.op(found_op).src_token),
        YieldArityMismatch::diag(&found_tuple, &expected_tuple),
        |diagnostic| {
            diagnostic.group(|group| {
                group.note_at_loc(
                    IrDiagnosticLoc::Source(module.op(expected_op).src_token),
                    AnnotatedString::builder()
                        .plain("another branch establishes the yield tuple ")
                        .expected(expected_tuple.clone())
                        .build(),
                )
            })
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_yield_type_contradiction(
    module: &Module,
    ctx: &Context,
    diagnostics: &PassDiagnostics<'_>,
    found_op: OpId,
    index: usize,
    found: TypeId,
    expected_op: OpId,
    expected: TypeId,
) {
    let found_name = module.type_to_string(ctx, found);
    let expected_name = module.type_to_string(ctx, expected);
    diagnostics.error_with(
        terminator_operand_loc(module, found_op, index),
        YieldTypeMismatch::diag(index, &found_name, &expected_name),
        |diagnostic| {
            diagnostic
                .found_at_loc(
                    terminator_operand_loc(module, found_op, index),
                    AnnotatedString::builder()
                        .plain("this branch yields ")
                        .found(found_name.clone())
                        .build(),
                )
                .group(|group| {
                    group.note_at_loc(
                        terminator_operand_loc(module, expected_op, index),
                        AnnotatedString::builder()
                            .plain("another branch establishes ")
                            .expected(expected_name.clone())
                            .build(),
                    )
                })
        },
    );
}

fn terminator_operand_loc(module: &Module, op_id: OpId, index: usize) -> IrDiagnosticLoc {
    let op = module.op(op_id);
    IrDiagnosticLoc::Operand {
        op: op_id,
        index,
        source: op.operand_spans.get(index).copied().unwrap_or(op.src_token),
    }
}

fn commit_outputs(
    op: &Op,
    outputs: &[TypeId],
    types: &mut AHashMap<ValueId, TypeId>,
    newly: &mut SmallVec<[ValueId; 2]>,
) {
    for (index, &result) in op.results.iter().enumerate() {
        if types.get(&result).copied().is_some_and(|ty| ty.is_valid()) {
            continue;
        }
        if let Some(&ty) = outputs.get(index) {
            if ty.is_valid() {
                types.insert(result, ty);
                newly.push(result);
            }
        }
    }
}

fn all_results_resolved(op: &Op, types: &AHashMap<ValueId, TypeId>) -> bool {
    op.results.iter().all(|result| {
        types
            .get(result)
            .copied()
            .unwrap_or(TypeId::INVALID)
            .is_valid()
    })
}

fn consumed_values(module: &Module, op_id: OpId) -> SmallVec<[ValueId; 8]> {
    let mut out = SmallVec::new();
    let op = module.op(op_id);
    for operand in &op.operands {
        visit_ssa_uses(operand, &mut |value| out.push(value));
    }
    // A parent op consuming a region's yield depends on the yielded values.
    for &region in &op.regions {
        for &block in &module.region(region).blocks {
            let term = module.block_last(block);
            if term.is_valid() && module.op(term).flags.contains(OpFlags::YIELD) {
                for operand in &module.op(term).operands {
                    visit_ssa_uses(operand, &mut |value| out.push(value));
                }
            }
        }
    }
    out
}

fn report_unresolved(
    module: &Module,
    diagnostics: &PassDiagnostics<'_>,
    ops: &[OpId],
    types: &AHashMap<ValueId, TypeId>,
    failed: &mut bool,
) {
    for &op_id in ops {
        let op = module.op(op_id);
        for &result in &op.results {
            if types
                .get(&result)
                .copied()
                .unwrap_or(TypeId::INVALID)
                .is_valid()
            {
                continue;
            }
            *failed = true;
            let value_name = module.get_ident(module.value(result).name);
            let op_name = module.get_string(op.op_name);
            diagnostics.error(
                IrDiagnosticLoc::OpName {
                    op: op_id,
                    source: op.op_name_token,
                },
                CannotInferType::diag(value_name, op_name),
            );
        }
    }
}

fn visit_ssa_uses(operand: &Operand, callback: &mut impl FnMut(ValueId)) {
    match operand {
        Operand::Ssa(value) => callback(*value),
        Operand::MemAddr {
            ssa_offset: Some(value),
            ..
        } => callback(*value),
        Operand::BlockRef { args, .. } => {
            for arg in args {
                visit_ssa_uses(arg, callback);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dark_lang_diagnostics::{
        code_registry,
        consumer::{Consumer, StringConsumer},
    };

    use super::TypeInferencePass;
    use crate::{
        parser::{ir::types::Type, pass::PassManager},
        testing::compile,
    };

    fn infer(source: &str) -> (crate::testing::Compiled, String) {
        let compiled = compile(source);
        assert!(
            compiled.diagnostics.is_empty(),
            "parse diagnostics before inference:\n{}",
            compiled.diagnostics
        );
        let mut module = compiled.module;
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let mut passes = PassManager::new();
        passes.add_pass(TypeInferencePass);
        let _ = passes.run(compiled.ctx.clone(), &mut module, consumer, code_registry());
        (
            crate::testing::Compiled {
                ctx: compiled.ctx,
                module,
                diagnostics: String::new(),
            },
            capture.take(),
        )
    }

    #[test]
    fn closure_result_is_typed_from_its_callable_region() {
        // `%g` has no result annotation; its type is inferred as the `FuncType`
        // of the closure's callable region.
        let (compiled, diagnostics) = infer(
            "func.def @f() -> !fn {
^entry:
  %g = func.closure (%a: !i32) -> !i32 { ^b: ctrl.ret %a : !i32 }
  ctrl.ret %g : !fn
}",
        );
        assert!(diagnostics.is_empty(), "{diagnostics}");

        let closure = compiled
            .module
            .values
            .iter()
            .map(|(_, value)| value)
            .find(|value| matches!(compiled.ctx.get_type(value.ty), Some(Type::FuncType(_))))
            .expect("a value should be typed as a function");
        let Some(Type::FuncType(sig)) = compiled.ctx.get_type(closure.ty) else {
            unreachable!()
        };
        assert_eq!(
            (
                sig.inputs.first().and_then(|&t| compiled.ctx.get_type(t)),
                sig.outputs.first().and_then(|&t| compiled.ctx.get_type(t)),
            ),
            (Some(&Type::Integer(32)), Some(&Type::Integer(32)))
        );

        let closure_op = compiled
            .module
            .ops
            .iter()
            .map(|(_, op)| op)
            .find(|op| compiled.module.get_string(op.op_name) == "func.closure")
            .expect("closure op should exist");
        let result_ty = closure_op
            .type_sig
            .as_ref()
            .and_then(|signature| signature.outputs.first())
            .copied()
            .expect("inference should add the result type to the op signature");
        assert!(matches!(
            compiled.ctx.get_type(result_ty),
            Some(Type::FuncType(_))
        ));
    }

    #[test]
    fn direct_call_result_is_inferred_from_callee() {
        let (compiled, diagnostics) = infer(
            "func.def @callee(%x: !i32) -> !i32 { ^e: ctrl.ret %x : !i32 }
func.def @caller(%x: !i32) -> !i32 {
^e:
  %r = func.call @callee(%x)
  ctrl.ret %r : !i32
}",
        );
        assert!(diagnostics.is_empty(), "{diagnostics}");
        let call = compiled
            .module
            .ops
            .iter()
            .map(|(_, op)| op)
            .find(|op| compiled.module.get_string(op.op_name) == "func.call")
            .expect("call op should exist");
        let ty = call.type_sig.as_ref().unwrap().outputs[0];
        assert_eq!(compiled.ctx.get_type(ty), Some(&Type::Integer(32)));
    }

    #[test]
    fn explicit_result_annotation_must_match_inferred_type_for_every_op() {
        let (_, diagnostics) = infer(
            "func.def @f(%x: !i32) -> !i32 {
^entry:
  %r = arith.add %x, %x : !f32
  ctrl.ret %x : !i32
}",
        );
        assert!(diagnostics.contains("E086"), "{diagnostics}");
        assert!(diagnostics.contains("typing rule infers"), "{diagnostics}");
        assert!(diagnostics.contains("annotation declares"), "{diagnostics}");
        assert!(
            diagnostics.contains("replace the annotation with !i32"),
            "{diagnostics}"
        );
        assert!(diagnostics.contains("!f32 → !i32"), "{diagnostics}");
    }

    #[test]
    fn missing_result_annotation_is_filled_but_matching_annotation_is_preserved() {
        let (compiled, diagnostics) = infer(
            "func.def @f(%x: !i32) -> !i32 {
^entry:
  %a = arith.add %x, %x
  %b = arith.add %a, %x : !i32
  ctrl.ret %b
}",
        );
        assert!(diagnostics.is_empty(), "{diagnostics}");
        for name in ["a", "b"] {
            let value = compiled
                .module
                .values
                .iter()
                .map(|(_, value)| value)
                .find(|value| compiled.module.get_ident(value.name) == name)
                .unwrap_or_else(|| panic!("%{name} should exist"));
            assert_eq!(compiled.ctx.get_type(value.ty), Some(&Type::Integer(32)));
        }
    }

    #[test]
    fn any_result_annotation_accepts_a_concrete_inferred_type() {
        let (_, diagnostics) = infer(
            "func.def @f(%x: !i32) -> !any {
^entry:
  %r = arith.add %x, %x : !any
  ctrl.ret %r : !any
}",
        );
        assert!(diagnostics.is_empty(), "{diagnostics}");
    }

    #[test]
    fn ctrl_return_and_yield_record_their_inferred_tuples() {
        let (compiled, diagnostics) = infer(
            "func.def @identity(%x: !i32) -> !i32 {
^entry:
  ctrl.ret %x
}
%a = arith.const 1 : !i32
%graph = func.graph {
^entry:
  ctrl.yield %a
}",
        );
        assert!(diagnostics.is_empty(), "{diagnostics}");

        for name in ["ctrl.ret", "ctrl.yield"] {
            let op = compiled
                .module
                .ops
                .iter()
                .map(|(_, op)| op)
                .find(|op| compiled.module.get_string(op.op_name) == name)
                .unwrap_or_else(|| panic!("{name} should exist"));
            let ty = op
                .type_sig
                .as_ref()
                .and_then(|signature| signature.outputs.first())
                .copied()
                .unwrap_or_else(|| panic!("{name} should have an inferred output tuple"));
            assert_eq!(compiled.ctx.get_type(ty), Some(&Type::Integer(32)));
        }
    }

    #[test]
    fn region_yields_unify_never_with_concrete_independent_of_branch_order() {
        for (first, second) in [("%n", "%x"), ("%x", "%n")] {
            let source = format!(
                "func.def @f(%n: !never, %x: !i32) -> !i32 {{
^entry:
  %r = func.graph {{
  ^first:
    ctrl.yield {first}
  ^second:
    ctrl.yield {second}
  }}
  ctrl.ret %r
}}"
            );
            let (compiled, diagnostics) = infer(&source);
            assert!(diagnostics.is_empty(), "{diagnostics}");
            let graph = compiled
                .module
                .ops
                .iter()
                .map(|(_, op)| op)
                .find(|op| compiled.module.get_string(op.op_name) == "func.graph")
                .expect("graph op should exist");
            let output = graph.type_sig.as_ref().unwrap().outputs[0];
            assert_eq!(compiled.ctx.get_type(output), Some(&Type::Integer(32)));
        }
    }

    #[test]
    fn annotated_deferred_yield_still_reports_branch_contradiction() {
        let (_, diagnostics) = infer(
            "%a = arith.const 1 : !i32
%graph = func.graph {
^first:
  ctrl.yield %a : !i32
^second:
  ctrl.yield %missing : !f32
}",
        );
        assert!(diagnostics.contains("E088"), "{diagnostics}");
        assert!(
            diagnostics.contains("another branch establishes"),
            "{diagnostics}"
        );
        assert!(!diagnostics.contains("E060"), "{diagnostics}");
    }

    #[test]
    fn call_argument_mismatch_emits_rich_e066() {
        let (_, diagnostics) = infer(
            "func.def @callee(%x: !i32) -> !i32 { ^e: ctrl.ret %x : !i32 }
func.def @caller(%x: !f32) -> !i32 {
^e:
  %r = func.call @callee(%x)
  ctrl.ret %r : !i32
}",
        );
        assert!(diagnostics.contains("E066"), "{diagnostics}");
        assert!(diagnostics.contains("callee signature"), "{diagnostics}");
        assert!(
            diagnostics.contains("SSA value is declared as"),
            "{diagnostics}"
        );
        assert!(
            diagnostics.contains("change the source type of the SSA value to !i32"),
            "{diagnostics}"
        );
        assert!(diagnostics.contains("!f32 → !i32"), "{diagnostics}");
        assert!(diagnostics.contains("syntax:"), "{diagnostics}");
    }

    #[test]
    fn call_arity_error_anchors_the_complete_qualified_op_name() {
        let (compiled, diagnostics) = infer(
            "func.def @callee(%x: !i32) -> !i32 { ^e: ctrl.ret %x : !i32 }
func.def @caller() -> !i32 {
^e:
  %r = func.call @callee()
  ctrl.ret %r : !i32
}",
        );
        assert!(diagnostics.contains("E065"), "{diagnostics}");
        let call = compiled
            .module
            .ops
            .iter()
            .map(|(_, op)| op)
            .find(|op| compiled.module.get_string(op.op_name) == "func.call")
            .expect("call op should exist");
        assert_eq!(
            compiled.module.get_token_span(call.op_name_token).len(),
            3,
            "func.call must retain the `func`, `.`, and `call` tokens"
        );
    }

    #[test]
    fn memory_load_infers_element_type() {
        let (compiled, diagnostics) = infer(
            "func.def @load(%p: !ptr<!i32>) -> !i32 {
^e:
  %r = mem.load %p
  ctrl.ret %r : !i32
}",
        );
        assert!(diagnostics.is_empty(), "{diagnostics}");
        let load = compiled
            .module
            .ops
            .iter()
            .map(|(_, op)| op)
            .find(|op| compiled.module.get_string(op.op_name) == "mem.load")
            .expect("load op should exist");
        let ty = load.type_sig.as_ref().unwrap().outputs[0];
        assert_eq!(compiled.ctx.get_type(ty), Some(&Type::Integer(32)));
    }

    #[test]
    fn memory_load_rejects_non_memory_base() {
        let (_, diagnostics) = infer(
            "func.def @load(%value: !i32) -> !i32 {
^e:
  %r = mem.load %value
  ctrl.ret %r : !i32
}",
        );
        assert!(diagnostics.contains("E051"), "{diagnostics}");
        assert!(diagnostics.contains("pointer or memref"), "{diagnostics}");
        assert!(diagnostics.contains("syntax:"), "{diagnostics}");
    }
}
