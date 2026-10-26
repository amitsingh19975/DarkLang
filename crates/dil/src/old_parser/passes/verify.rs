use ahash::AHashMap;
use dark_lang_common::{index::Index, value_store::IdentifierId};
use dark_lang_diagnostics::{
    annotated_string::AnnotatedString,
    basic::{Applicability, Fix},
    errors::diganostic_error::{
        BranchArgArity, BranchArgType, DuplicateBlockLabel, FirstBlockLabel, MissingTerminator,
        ResultArityMismatch, ResultTypeMismatch, SsaNotDominated, UndefinedSsaValue,
        UnknownBlockLabel,
    },
    span::Span,
};
use smallvec::SmallVec;

use crate::parser::{
    dialect::{ParseContext, VerifyCtx},
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{AttrId, BlockId, OpId, RegionId, TypeId, ValueId},
        loc::TokenSpanIndex,
        module::Module,
        op::{Op, RegionKind},
        operand::Operand,
        types::{Type, TypeArg, TypeSig},
        value::ValueDef,
    },
    op_flags::OpFlags,
    pass::{
        DominanceInfo, IrDiagnosticLoc, Pass, PassDiagnostics, PassFailure, PassResult,
        PassSession, token_source_span,
    },
    type_match::{TypeMatch, TypeSubst, assignable},
    utils::{ListKind, closest_match, humanize_list_truncated},
};

/// Checks the structural invariants expected by later passes.
///
/// This is deliberately a stub for now. Keeping it as a real pass gives the
/// pipeline a stable place for verification rules as the IR settles, without
/// baking those rules into the pass manager itself.
#[derive(Debug, Default, Clone, Copy)]
pub struct VerifyPass;

impl Pass for VerifyPass {
    fn name(&self) -> &'static str {
        "verify"
    }

    fn run(&mut self, target: OpId, session: &mut PassSession<'_>) -> PassResult {
        let dominance = session.analysis::<DominanceInfo>(target)?;
        let module = session.module();

        let mut outer = Scope::default();

        let mut verifier = Verifier {
            ctx: session.ctx(),
            module,
            dominance: &dominance,
            diagnostics: session.diagnostic(),
            errors: 0,
        };

        verifier.verify_op_types(target, module.op(target));

        let region_id = if let Some(function) = module.op_func(target) {
            if !function.body.is_valid() {
                // Forward declaration without a body.
                return Ok(());
            }

            for param in &function.params {
                outer.define(param.value, Definition::Above);
            }

            function.body
        } else if module.op(target).regions.len() == 1 {
            // module
            module.op(target).regions[0]
        } else {
            debug_assert!(
                module.op(target).regions.len() == 0,
                "multiple region is not supported: {:?}",
                module.op(target)
            );
            return Ok(());
        };

        if !region_id.is_valid() {
            return Ok(());
        }

        verifier.verify_region(region_id, &outer);

        if verifier.errors == 0 {
            Ok(())
        } else {
            Err(PassFailure)
        }
    }
}

#[derive(Clone, Copy)]
enum Definition {
    Above,
    Here { block: BlockId, position: i32 },
}

struct BlockParams {
    block: BlockId,
    types: SmallVec<[TypeId; 4]>,
}

#[derive(Default)]
struct Scope<'a> {
    parent: Option<&'a Scope<'a>>,
    definitions: AHashMap<ValueId, Definition>,
}

impl<'a> Scope<'a> {
    fn nested(parent: &'a Scope<'a>) -> Self {
        Self {
            parent: Some(parent),
            definitions: AHashMap::new(),
        }
    }

    fn define(&mut self, value: ValueId, definition: Definition) {
        self.definitions.insert(value, definition);
    }

    fn get(&self, value: ValueId) -> Option<Definition> {
        self.definitions
            .get(&value)
            .copied()
            .or_else(|| self.parent.and_then(|parent| parent.get(value)))
    }

    fn for_each(&self, callback: &mut impl FnMut(ValueId, Definition)) {
        for (&value, &definition) in &self.definitions {
            callback(value, definition);
        }
        if let Some(parent) = self.parent {
            parent.for_each(callback);
        }
    }
}

/// Region kinds have deliberately different semantic contracts. Keeping this
/// table explicit makes adding a new kind a verifier design decision.
#[derive(Clone, Copy)]
struct RegionPolicy {
    requires_terminators: bool,
    checks_branch_arguments: bool,
    checks_dominance: bool,
    allows_forward_uses: bool,
}

impl RegionPolicy {
    fn for_kind(kind: RegionKind) -> Self {
        match kind {
            RegionKind::SsaCfg | RegionKind::Callable => Self {
                requires_terminators: true,
                checks_branch_arguments: true,
                checks_dominance: true,
                allows_forward_uses: false,
            },
            RegionKind::Graph => Self {
                requires_terminators: false,
                checks_branch_arguments: false,
                checks_dominance: false,
                allows_forward_uses: true,
            },
            RegionKind::Asm => Self {
                requires_terminators: false,
                checks_branch_arguments: false,
                checks_dominance: false,
                allows_forward_uses: false,
            },
        }
    }
}

struct Verifier<'a> {
    ctx: &'a Context,
    module: &'a Module,
    dominance: &'a DominanceInfo,
    diagnostics: PassDiagnostics<'a>,
    errors: usize,
}

impl Verifier<'_> {
    fn verify_region(&mut self, region_id: RegionId, inherited: &Scope<'_>) {
        let region = self.module.region(region_id);
        let policy = RegionPolicy::for_kind(region.kind);
        if region.blocks.is_empty() {
            return;
        }

        for param in &region.params {
            self.verify_type(param.ty, param.ty_token);
            self.verify_attr_dict(param.attrs, param.name_token);
        }
        for &ty in &region.ret {
            self.verify_type(ty, TokenSpanIndex::INVALID);
        }

        let mut block_parameters: AHashMap<IdentifierId, BlockParams> = AHashMap::new();
        for &bid in &region.blocks {
            let block = self.module.block(bid);
            self.verify_attr_dict(block.attrs, block.label_token);
            for &arg in &block.args {
                if let Some(value) = self.module.values.get(arg) {
                    self.verify_type(value.ty, value.name_token);
                }
            }
            let params = BlockParams {
                block: bid,
                types: block
                    .args
                    .iter()
                    .filter_map(|&value| self.module.values.get(value).map(|value| value.ty))
                    .collect(),
            };
            if let Some(previous) = block_parameters.get(&block.label) {
                self.errors += 1;
                let label = self.module.get_ident(block.label);
                self.emit_duplicate_block_label(label, bid, block.label_token, previous.block);
            } else {
                block_parameters.insert(block.label, params);
            }
        }

        let mut scope = Scope::nested(inherited);
        for param in &region.params {
            scope.define(param.value, Definition::Above);
        }

        for &bid in &region.blocks {
            for &arg in &self.module.block(bid).args {
                scope.define(
                    arg,
                    Definition::Here {
                        block: bid,
                        position: -1,
                    },
                );
            }

            for (position, op_id) in self.module.block_ops(bid).enumerate() {
                for &result in &self.module.op(op_id).results {
                    scope.define(
                        result,
                        Definition::Here {
                            block: bid,
                            position: position as i32,
                        },
                    );
                }
            }
        }

        for &block_id in &region.blocks {
            self.verify_block(region_id, block_id, policy, &scope, &block_parameters);
        }
    }

    fn verify_block(
        &mut self,
        region: RegionId,
        block: BlockId,
        policy: RegionPolicy,
        scope: &Scope<'_>,
        block_parameters: &AHashMap<IdentifierId, BlockParams>,
    ) {
        let block_data = self.module.block(block);
        let last = self.module.block_last(block);

        if policy.requires_terminators
            && (!self.module.ops.contains(last)
                || !self.module.op(last).flags.contains(OpFlags::TERMINATOR))
        {
            self.errors += 1;
            let label = self.module.get_ident(block_data.label);
            self.emit(
                IrDiagnosticLoc::BlockLabel {
                    block,
                    source: block_data.label_token,
                },
                MissingTerminator::diag(label),
            );
        }

        let reachable = !policy.checks_dominance
            || block == self.module.region(region).blocks[0]
            || self.dominance.idom(self.module, region, block).is_some();

        for (position, op_id) in self.module.block_ops(block).enumerate() {
            let op = self.module.op(op_id);
            self.verify_op_types(op_id, op);
            if policy.checks_branch_arguments {
                self.verify_branch_arguments(op_id, op, block_parameters);
            }

            // Unreachable CFG blocks have no inter-block dominance relation.
            // Definedness and same-block ordering are still checked.
            self.verify_operands(region, block, position, policy, reachable, scope, op);

            if !op.regions.is_empty() {
                let mut visible = if op.flags.contains(OpFlags::ISOLATED_FROM_ABOVE) {
                    Scope::default()
                } else {
                    self.visible_at(region, block, position, policy, scope)
                };

                if let Some(func) = self.module.op_func(op_id) {
                    for param in &func.params {
                        visible.define(param.value, Definition::Above);
                    }
                }

                for &child in &op.regions {
                    self.verify_region(child, &visible);
                }
            }
        }
    }

    fn verify_op_types(&mut self, op_id: OpId, op: &Op) {
        self.verify_attr_dict(op.attrs, op.src_token);
        if let Some(signature) = &op.type_sig {
            self.verify_type_sig(signature, op.src_token);
        }

        if let Some(func) = self.module.op_func(op_id) {
            self.verify_attr_dict(func.attrs, op.src_token);
            for param in &func.params {
                self.verify_type(param.ty, param.ty_token);
                self.verify_attr_dict(param.attrs, param.name_token);
            }
            for &ty in &func.ret_ty {
                self.verify_type(ty, op.src_token);
            }
        }

        for (index, operand) in op.operands.iter().enumerate() {
            let span = op.operand_spans.get(index).copied().unwrap_or(op.src_token);
            self.verify_operand_types(operand, span);
        }

        for &result in &op.results {
            if let Some(value) = self.module.values.get(result) {
                self.verify_type(value.ty, value.name_token);
            }
        }

        self.verify_result_types(op_id, op);
        self.verify_dialect_op(op_id, op);
    }

    fn verify_dialect_op(&mut self, op_id: OpId, op: &Op) {
        let dialect = self.module.resolve_dialect(self.ctx, op.dialect);
        let Some(dialect) = dialect else {
            return;
        };
        let diagnostics = &self.diagnostics;
        let cx = VerifyCtx {
            position: ParseContext::Op,
            op_id,
            op,
            module: self.module,
            ctx: self.ctx,
            diagnostics,
        };
        if !dialect.verify(&cx) {
            self.errors += 1;
        }
    }

    /// Check an op's SSA results against its declared `type_sig.outputs`: the
    /// number of bound results (arity, E085) and each result's type (E086).
    /// Func-like ops are skipped — their signature describes the function type,
    /// not SSA results.
    fn verify_result_types(&mut self, op_id: OpId, op: &Op) {
        let Some(signature) = &op.type_sig else {
            return;
        };
        if self.module.op_func(op_id).is_some() || op.results.is_empty() {
            return;
        }

        let op_name = self.module.get_string(op.op_name).to_owned();
        if op.results.len() != signature.outputs.len() {
            self.errors += 1;
            self.diagnostics.error_with(
                IrDiagnosticLoc::OpName {
                    op: op_id,
                    source: op.op_name_token,
                },
                ResultArityMismatch::diag(&op_name, op.results.len(), signature.outputs.len()),
                |diagnostic| {
                    diagnostic.group(|group| {
                        group.note_at_loc(
                            IrDiagnosticLoc::Source(op.type_sig_token),
                            AnnotatedString::builder()
                                .plain("annotation declares ")
                                .expected(format!("{} output(s)", signature.outputs.len()))
                                .build(),
                        )
                    })
                },
            );
            return;
        }

        let mut subst = TypeSubst::default();
        for (index, (&result, &expected)) in op.results.iter().zip(&signature.outputs).enumerate() {
            let Some(value) = self.module.values.get(result) else {
                continue;
            };
            let found = value.ty;
            if assignable(self.ctx, found, expected, &mut subst) != TypeMatch::Mismatch {
                continue;
            }
            self.errors += 1;
            let found_name = format_type(self.module, self.ctx, found);
            let expected_name = format_type(self.module, self.ctx, expected);
            let found_loc = IrDiagnosticLoc::Source(value.name_token);
            let output_token = op.output_type_tokens.get(index).copied();
            let expected_loc = output_token
                .filter(|token| token.is_valid())
                .map(IrDiagnosticLoc::Source)
                .unwrap_or(IrDiagnosticLoc::Source(op.type_sig_token));
            self.diagnostics.error_with(
                IrDiagnosticLoc::OpName {
                    op: op_id,
                    source: op.op_name_token,
                },
                ResultTypeMismatch::diag(index, &op_name, &found_name, &expected_name),
                |diagnostic| {
                    let diagnostic = diagnostic
                        .found_at_loc(
                            found_loc,
                            AnnotatedString::builder()
                                .plain("result has type ")
                                .found(found_name.clone())
                                .build(),
                        )
                        .expected_at_loc(
                            expected_loc,
                            AnnotatedString::builder()
                                .plain("annotation declares ")
                                .expected(expected_name.clone())
                                .build(),
                        );
                    if let Some(span) =
                        output_token.and_then(|token| token_source_span(self.module, token))
                    {
                        diagnostic.fix(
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
                        diagnostic.help("change the annotation to the inferred result type")
                    }
                },
            );
        }
    }

    fn verify_operand_types(&mut self, operand: &Operand, span: TokenSpanIndex) {
        match operand {
            Operand::IntLit { ty, .. } | Operand::RealLit { ty, .. } | Operand::TypeVal(ty) => {
                self.verify_type(*ty, span);
            }
            Operand::BlockRef {
                args, arg_spans, ..
            } => {
                for (index, arg) in args.iter().enumerate() {
                    self.verify_operand_types(arg, arg_spans.get(index).copied().unwrap_or(span));
                }
            }
            _ => {}
        }
    }

    fn verify_type_sig(&mut self, signature: &TypeSig, span: TokenSpanIndex) {
        for &ty in &signature.inputs {
            self.verify_type(ty, span);
        }
        for &ty in &signature.outputs {
            self.verify_type(ty, span);
        }
    }

    fn verify_type(&mut self, ty: TypeId, span: TokenSpanIndex) {
        let Some(ty) = self.ctx.get_type(ty) else {
            return;
        };

        match ty {
            Type::Ptr(inner) | Type::Complex(inner) => self.verify_type(*inner, span),
            Type::Array(inner, _) | Type::Vec(inner, _) | Type::Tensor(inner, _) => {
                self.verify_type(*inner, span);
            }
            Type::Memref(inner, _, attrs) => {
                self.verify_type(*inner, span);
                self.verify_attr_dict(*attrs, span);
            }
            Type::Tuple(types) => {
                for &ty in types {
                    self.verify_type(ty, span);
                }
            }
            Type::Aggregate { fields, .. } => {
                for field in fields {
                    self.verify_type(field.ty, span);
                }
            }
            Type::FuncType(signature) => self.verify_type_sig(signature, span),
            Type::Named(_) => {}
            Type::Generic(_, args) => {
                for arg in args {
                    match arg {
                        TypeArg::Type(ty) => self.verify_type(*ty, span),
                        TypeArg::Attr(value) => self.verify_attr_value(value),
                    }
                }
            }
            _ => {}
        }
    }

    fn verify_attr_dict(&mut self, attrs: AttrId, span: TokenSpanIndex) {
        if !attrs.is_valid() {
            return;
        }

        let Some(attrs) = self.ctx.get_attr(attrs) else {
            return;
        };

        for (_, value) in attrs.iter() {
            self.verify_attr_value_with_fallback(value, span);
        }
    }

    fn verify_attr_value(&mut self, value: &AttrValue) {
        self.verify_attr_value_with_fallback(value, TokenSpanIndex::INVALID);
    }

    fn verify_attr_value_with_fallback(&mut self, value: &AttrValue, fallback: TokenSpanIndex) {
        match value {
            AttrValue::Type(ty, span) => self.verify_type(*ty, loc_or(*span, fallback)),
            AttrValue::Alias(_, _) => {}
            AttrValue::List(values, _) => {
                for value in values {
                    self.verify_attr_value_with_fallback(value, fallback);
                }
            }
            AttrValue::Dict(attrs, span) => self.verify_attr_dict(*attrs, loc_or(*span, fallback)),
            AttrValue::Dialect { body, .. } => self.verify_attr_dict(*body, fallback),
            _ => {}
        }
    }

    fn verify_operands(
        &mut self,
        region: RegionId,
        block: BlockId,
        position: usize,
        policy: RegionPolicy,
        reachable: bool,
        scope: &Scope<'_>,
        op: &Op,
    ) {
        for (index, operand) in op.operands.iter().enumerate() {
            let fallback = op.operand_spans.get(index).copied();

            visit_ssa_uses(operand, fallback, &mut |value, span| {
                self.verify_use(
                    region, block, position, policy, reachable, scope, value, span,
                );
            });
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_use(
        &mut self,
        region: RegionId,
        use_block: BlockId,
        use_position: usize,
        policy: RegionPolicy,
        reachable: bool,
        scope: &Scope<'_>,
        value: ValueId,
        span: Option<TokenSpanIndex>,
    ) {
        let Some(value_data) = self.module.values.get(value) else {
            self.errors += 1;
            return;
        };

        if matches!(value_data.def, ValueDef::Undefined) || scope.get(value).is_none() {
            self.errors += 1;
            let name = self.module.get_ident(value_data.name);
            self.emit(
                span.unwrap_or(value_data.name_token),
                UndefinedSsaValue::diag(name),
            );
            return;
        }

        if policy.allows_forward_uses {
            return;
        }

        let definition = scope.get(value).unwrap();
        let dominated = match definition {
            Definition::Above => true,
            Definition::Here { block, position } if block == use_block => {
                position < use_position as i32
            }
            // Unreachable CFG blocks have no useful inter-block dominance
            // relation, but same-block use-before-def was handled above.
            Definition::Here { .. } if !reachable => true,
            Definition::Here { block, .. } if policy.checks_dominance => {
                self.dominance
                    .dominates(self.module, region, block, use_block)
            }
            // Assembly regions are ordered, but their blocks do not form an
            // SSA CFG. A value from another block therefore is not implicitly
            // visible unless the region introduces that rule explicitly.
            Definition::Here { .. } => false,
        };

        if !dominated {
            self.errors += 1;
            let name = format!("%{}", self.module.get_ident(value_data.name));
            self.emit(
                span.unwrap_or(value_data.name_token),
                SsaNotDominated::diag(&name),
            );
        }
    }

    fn visible_at<'scope>(
        &self,
        region: RegionId,
        block: BlockId,
        position: usize,
        policy: RegionPolicy,
        scope: &Scope<'_>,
    ) -> Scope<'scope> {
        let mut visible = Scope::default();
        scope.for_each(&mut |value, def| {
            let dominates = match def {
                Definition::Above => true,
                Definition::Here { .. } if policy.allows_forward_uses => true,
                Definition::Here {
                    block: defined,
                    position: defined_position,
                } if defined == block => defined_position < position as i32,
                Definition::Here { block: defined, .. } if policy.checks_dominance => self
                    .dominance
                    .dominates(self.module, region, defined, block),
                Definition::Here { .. } => false,
            };

            if dominates {
                visible.define(value, Definition::Above);
            }
        });
        visible
    }

    fn verify_branch_arguments(
        &mut self,
        op_id: OpId,
        op: &Op,
        block_parameters: &AHashMap<IdentifierId, BlockParams>,
    ) {
        for (operand_index, operand) in op.operands.iter().enumerate() {
            let Operand::BlockRef {
                label,
                args,
                arg_spans,
            } = operand
            else {
                continue;
            };

            let Some(expected) = block_parameters.get(label) else {
                self.errors += 1;
                let label_name = self.module.get_ident(*label);
                let span = op.operand_spans.get(operand_index).copied();
                self.emit_unknown_block_label(
                    label_name,
                    op_id,
                    operand_index,
                    span,
                    op.src_token,
                    block_parameters,
                );
                continue;
            };

            let label_name = self.module.get_ident(*label);
            let span = op.operand_spans.get(operand_index).copied();

            if args.len() != expected.types.len() {
                self.errors += 1;
                self.emit(
                    span.unwrap_or(op.src_token),
                    BranchArgArity::diag(label_name, args.len(), expected.types.len()),
                );
                continue;
            }

            let mut subst = TypeSubst::default();
            for (index, (argument, &expected_type)) in
                args.iter().zip(expected.types.iter()).enumerate()
            {
                let Some((value, actual_type)) = operand_value_type(self.module, argument) else {
                    continue;
                };

                if assignable(self.ctx, actual_type, expected_type, &mut subst)
                    != TypeMatch::Mismatch
                {
                    continue;
                }

                self.errors += 1;
                let argument_name = format!("%{}", self.module.get_ident(value));
                let found_name = format_type(self.module, self.ctx, actual_type);
                let expected_name = format_type(self.module, self.ctx, expected_type);
                let argument_loc = IrDiagnosticLoc::Operand {
                    op: op_id,
                    index: operand_index,
                    source: arg_spans.get(index).copied().unwrap_or(op.src_token),
                };
                let parameter_loc = self
                    .module
                    .block(expected.block)
                    .args
                    .get(index)
                    .and_then(|value| self.module.values.get(*value))
                    .map(|value| IrDiagnosticLoc::Source(value.name_token))
                    .unwrap_or(IrDiagnosticLoc::BlockLabel {
                        block: expected.block,
                        source: self.module.block(expected.block).label_token,
                    });
                self.diagnostics.error_with(
                    argument_loc,
                    BranchArgType::diag(&argument_name, label_name, &expected_name, &found_name),
                    |diagnostic| {
                        diagnostic
                            .found_at_loc(
                                argument_loc,
                                AnnotatedString::builder()
                                    .plain("branch argument has type ")
                                    .found(found_name.clone())
                                    .build(),
                            )
                            .group(|group| {
                                group.note_at_loc(
                                    parameter_loc,
                                    AnnotatedString::builder()
                                        .plain("block parameter requires ")
                                        .expected(expected_name.clone())
                                        .build(),
                                )
                            })
                    },
                );
            }
        }
    }

    fn emit(
        &self,
        loc: impl Into<IrDiagnosticLoc>,
        diagnostic: impl dark_lang_diagnostics::errors::IntoDiag,
    ) {
        self.diagnostics.error(loc, diagnostic);
    }

    fn emit_duplicate_block_label(
        &self,
        label: &str,
        duplicate: BlockId,
        duplicate_source: TokenSpanIndex,
        first: BlockId,
    ) {
        self.diagnostics.error_with(
            IrDiagnosticLoc::BlockLabel {
                block: duplicate,
                source: duplicate_source,
            },
            DuplicateBlockLabel::diag(&format!("^{label}")),
            |builder| {
                builder.group(|g| {
                    g.note_at_loc(
                        IrDiagnosticLoc::BlockLabel {
                            block: first,
                            source: self.module.block(first).label_token,
                        },
                        FirstBlockLabel::diag(&format!("^{label}")).message,
                    )
                })
            },
        );
    }

    fn emit_unknown_block_label(
        &self,
        label: &str,
        op: OpId,
        operand_index: usize,
        operand_span: Option<TokenSpanIndex>,
        span: TokenSpanIndex,
        block_parameters: &AHashMap<IdentifierId, BlockParams>,
    ) {
        let mut labels: Vec<String> = block_parameters
            .keys()
            .map(|&id| format!("^{}", self.module.get_ident(id)))
            .collect();
        labels.sort();
        let label = format!("^{label}");
        let valid: Vec<_> = labels.iter().map(String::as_str).collect();
        let loc = IrDiagnosticLoc::Operand {
            op,
            index: operand_index,
            source: operand_span.unwrap_or(span),
        };
        self.diagnostics
            .error_with(loc, UnknownBlockLabel::diag(&label), |mut diagnostic| {
                if let Some((suggested, dist)) = closest_match(&label, &valid, 3) {
                    let confidence = match dist {
                        1 => "1 character off",
                        2 => "2 characters off",
                        _ => "similar name",
                    };
                    diagnostic = diagnostic.help_relative(
                        Span::new(0, label.len()),
                        AnnotatedString::builder()
                            .plain("did you mean ")
                            .expected(format!("`{suggested}`"))
                            .plain("? (")
                            .emphasis(confidence)
                            .plain(")")
                            .build(),
                    );
                } else {
                    let possible = if labels.is_empty() {
                        "none".to_owned()
                    } else {
                        humanize_list_truncated(
                            labels.iter().map(|label| format!("`{label}`")),
                            ListKind::Disjunction,
                            6,
                            3,
                            2,
                        )
                    };
                    diagnostic = diagnostic.help(
                        AnnotatedString::builder()
                            .plain("possible labels: ")
                            .expected(possible)
                            .build(),
                    );
                }

                diagnostic
            });
    }
}

fn visit_ssa_uses(
    operand: &Operand,
    fallback: Option<TokenSpanIndex>,
    callback: &mut impl FnMut(ValueId, Option<TokenSpanIndex>),
) {
    match operand {
        Operand::Ssa(value) => callback(*value, fallback),
        Operand::MemAddr {
            ssa_offset: Some(value),
            ..
        } => callback(*value, fallback),
        Operand::BlockRef {
            args, arg_spans, ..
        } => {
            for (index, argument) in args.iter().enumerate() {
                visit_ssa_uses(
                    argument,
                    arg_spans.get(index).copied().or(fallback),
                    callback,
                );
            }
        }
        _ => {}
    }
}

fn loc_or(loc: TokenSpanIndex, fallback: TokenSpanIndex) -> TokenSpanIndex {
    if loc.is_valid() { loc } else { fallback }
}

fn operand_value_type(module: &Module, operand: &Operand) -> Option<(IdentifierId, TypeId)> {
    let Operand::Ssa(value) = operand else {
        return None;
    };
    let value = module.values.get(*value)?;
    Some((value.name, value.ty))
}

fn format_type(module: &Module, ctx: &Context, ty: TypeId) -> String {
    module.type_to_string(ctx, ty)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dark_lang_diagnostics::{
        code_registry,
        consumer::{Consumer, StringConsumer},
    };

    use crate::{
        parser::{
            pass::PassManager,
            passes::{AliasResolver, SymbolResolver, TypeInferencePass, VerifyPass},
        },
        testing::compile,
    };

    /// Full front-end pipeline: alias → symbol → inference → verify. Used by the
    /// return/result checks, which need `Value.ty` filled by inference.
    fn pipeline_diagnostics(source: &str) -> String {
        let compiled = compile(source);
        assert!(
            compiled.diagnostics.is_empty(),
            "parse diagnostics before verify:\n{}",
            compiled.diagnostics
        );

        let mut module = compiled.module;
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let mut passes = PassManager::new();
        passes.add_pass(AliasResolver);
        passes.add_pass(SymbolResolver);
        passes.add_pass(TypeInferencePass);
        passes.add_pass(VerifyPass);
        let _ = passes.run(compiled.ctx, &mut module, consumer, code_registry());
        capture.take()
    }

    #[test]
    fn agg_get_infers_field_type() {
        let diagnostics = pipeline_diagnostics(
            "!Point = struct.def { x: !i32, y: !f32 }
func.def @f(%p: !Point) -> !i32 {
^entry:
  %x = agg.get %p #{ field = \"x\" }
  ctrl.ret %x : !i32
}",
        );
        assert!(diagnostics.is_empty(), "{diagnostics}");
    }

    #[test]
    fn agg_get_unknown_field_reports_e071() {
        let diagnostics = pipeline_diagnostics(
            "!Point = struct.def { x: !i32, y: !f32 }
func.def @f(%p: !Point) -> !i32 {
^entry:
  %z = agg.get %p #{ field = \"z\" }
  ctrl.ret %z : !i32
}",
        );
        assert!(diagnostics.contains("E071"), "{diagnostics}");
    }

    #[test]
    fn agg_set_field_type_mismatch_reports_e072() {
        let diagnostics = pipeline_diagnostics(
            "!Point = struct.def { x: !i32, y: !f32 }
func.def @f(%p: !Point, %v: !f64) -> !unit {
^entry:
  %p2 = agg.set %p, %v #{ field = \"x\" }
  ctrl.ret
}",
        );
        assert!(diagnostics.contains("E072"), "{diagnostics}");
    }

    #[test]
    fn agg_make_builds_a_struct_cleanly() {
        let diagnostics = pipeline_diagnostics(
            "!Point = struct.def { x: !i32, y: !f32 }
func.def @f(%a: !i32, %b: !f32) -> !Point {
^entry:
  %p = agg.make %a, %b : !Point
  ctrl.ret %p : !Point
}",
        );
        assert!(diagnostics.is_empty(), "{diagnostics}");
    }

    #[test]
    fn agg_make_wrong_field_count_reports_e092() {
        let diagnostics = pipeline_diagnostics(
            "!Point = struct.def { x: !i32, y: !f32 }
func.def @f(%a: !i32) -> !Point {
^entry:
  %p = agg.make %a : !Point
  ctrl.ret %p : !Point
}",
        );
        assert!(diagnostics.contains("E092"), "{diagnostics}");
    }

    #[test]
    fn agg_make_field_type_mismatch_reports_e072() {
        let diagnostics = pipeline_diagnostics(
            "!Point = struct.def { x: !i32, y: !f32 }
func.def @f(%a: !i32, %b: !i32) -> !Point {
^entry:
  %p = agg.make %a, %b : !Point
  ctrl.ret %p : !Point
}",
        );
        assert!(diagnostics.contains("E072"), "{diagnostics}");
    }

    #[test]
    fn agg_make_union_non_member_reports_e073() {
        let diagnostics = pipeline_diagnostics(
            "!Scalar = union.def { i: !i64, f: !f64 }
func.def @f(%b: !i32) -> !Scalar {
^entry:
  %s = agg.make %b : !Scalar
  ctrl.ret %s : !Scalar
}",
        );
        assert!(diagnostics.contains("E073"), "{diagnostics}");
    }

    #[test]
    fn return_type_mismatch_reports_e057() {
        let diagnostics = pipeline_diagnostics(
            "func.def @f() -> !i32 {
^entry:
  %c = arith.const 0 : !f32
  ctrl.ret %c : !f32
}",
        );
        assert!(diagnostics.contains("E057"), "{diagnostics}");
    }

    #[test]
    fn explicit_return_annotation_must_match_parent_signature() {
        let diagnostics = pipeline_diagnostics(
            "func.def @identity(%x: !i32) -> !i32 {
^entry:
  ctrl.ret %x : !f32
}",
        );
        assert!(diagnostics.contains("E086"), "{diagnostics}");
        assert!(
            diagnostics.contains("returned value has type"),
            "{diagnostics}"
        );
        assert!(diagnostics.contains("annotation declares"), "{diagnostics}");
        assert!(
            diagnostics.contains("parent callable requires"),
            "{diagnostics}"
        );
        assert!(diagnostics.contains("[<test>:3:1]"), "{diagnostics}");
        assert!(!diagnostics.contains("generated-ir:"), "{diagnostics}");
        assert!(
            diagnostics.contains("replace the annotation with !i32"),
            "{diagnostics}"
        );
        assert!(diagnostics.contains("!f32 → !i32"), "{diagnostics}");
    }

    #[test]
    fn concrete_inferred_result_is_assignable_to_any_annotation() {
        let diagnostics = pipeline_diagnostics(
            "func.def @f(%x: !i32) -> !any {
^entry:
  %r = arith.add %x, %x : !any
  ctrl.ret %r
}",
        );
        assert!(!diagnostics.contains("E086"), "{diagnostics}");
        assert!(!diagnostics.contains("E057"), "{diagnostics}");
    }

    #[test]
    fn return_arity_mismatch_reports_e058() {
        let diagnostics = pipeline_diagnostics(
            "func.def @f(%a: !i32) -> !i32 {
^entry:
  ctrl.ret
}",
        );
        assert!(diagnostics.contains("E058"), "{diagnostics}");
    }

    #[test]
    fn unit_return_accepts_a_bare_ctrl_ret() {
        let diagnostics = pipeline_diagnostics(
            "func.def @f(%a: !i32) -> !unit {
^entry:
  ctrl.ret
}",
        );
        assert!(!diagnostics.contains("E057"), "{diagnostics}");
        assert!(!diagnostics.contains("E058"), "{diagnostics}");
    }

    #[test]
    fn yield_type_mismatch_reports_e088() {
        let diagnostics = pipeline_diagnostics(
            "%r = func.graph {
^first:
  %a = arith.const 0 : !i32
  ctrl.yield %a : !i32
^second:
  %b = arith.const 0.0 : !f32
  ctrl.yield %b : !f32
}",
        );
        assert!(diagnostics.contains("E088"), "{diagnostics}");
        assert!(
            diagnostics.contains("another branch establishes"),
            "{diagnostics}"
        );
        assert!(!diagnostics.contains("generated-ir:"), "{diagnostics}");
    }

    #[test]
    fn yield_arity_mismatch_reports_e087() {
        let diagnostics = pipeline_diagnostics(
            "%r = func.graph {
^first:
  %a = arith.const 0 : !i32
  ctrl.yield %a : !i32
^second:
  ctrl.yield
}",
        );
        assert!(diagnostics.contains("E087"), "{diagnostics}");
        assert!(
            diagnostics.contains("all region branches must yield"),
            "{diagnostics}"
        );
        assert!(
            diagnostics.contains("another branch establishes the yield tuple"),
            "{diagnostics}"
        );
        assert!(diagnostics.contains("ctrl.yield %a"), "{diagnostics}");
        assert!(!diagnostics.contains("generated-ir:"), "{diagnostics}");
    }

    fn const_function(literal: &str, ty: &str) -> String {
        format!(
            "func.def @f() -> {ty} {{\n^entry:\n  %c = arith.const {literal} : {ty}\n  ctrl.ret %c : {ty}\n}}"
        )
    }

    #[test]
    fn signless_i8_accepts_signed_and_unsigned_boundaries() {
        for literal in ["-128", "255"] {
            let diagnostics = pipeline_diagnostics(&const_function(literal, "!i8"));
            assert!(!diagnostics.contains("E089"), "{literal}: {diagnostics}");
        }
    }

    #[test]
    fn signless_i8_rejects_values_outside_both_spellings() {
        for literal in ["-129", "256"] {
            let diagnostics = pipeline_diagnostics(&const_function(literal, "!i8"));
            assert!(diagnostics.contains("E089"), "{literal}: {diagnostics}");
            assert!(diagnostics.contains("-128"), "{literal}: {diagnostics}");
            assert!(diagnostics.contains("255"), "{literal}: {diagnostics}");
            assert!(diagnostics.contains("signless"), "{literal}: {diagnostics}");
        }
    }

    #[test]
    fn arbitrary_precision_integer_is_checked_without_i64_truncation() {
        let diagnostics = pipeline_diagnostics(&const_function(
            "340282366920938463463374607431768211456",
            "!i128",
        ));
        assert!(diagnostics.contains("E089"), "{diagnostics}");
    }

    #[test]
    fn decimal_integer_is_not_a_float_literal() {
        let diagnostics = pipeline_diagnostics(&const_function("42", "!f32"));
        assert!(diagnostics.contains("E091"), "{diagnostics}");
        assert!(diagnostics.contains("42.0"), "{diagnostics}");
        assert!(
            diagnostics.contains("floating-point syntax"),
            "{diagnostics}"
        );
    }

    #[test]
    fn hexadecimal_float_bits_support_infinity_and_nan() {
        for literal in ["0x7C00", "0x7E00"] {
            let source = const_function(literal, "!f16");
            let diagnostics = pipeline_diagnostics(&source);
            assert!(!diagnostics.contains("E090"), "{literal}: {diagnostics}");
            assert!(!diagnostics.contains("E091"), "{literal}: {diagnostics}");

            let compiled = compile(&source);
            let dumped = compiled.dump();
            assert!(
                dumped.contains(literal),
                "bit pattern did not round-trip: {dumped}"
            );
        }
    }

    #[test]
    fn hexadecimal_float_bits_must_fit_storage_width() {
        let diagnostics = pipeline_diagnostics(&const_function("0x10000", "!f16"));
        assert!(diagnostics.contains("E090"), "{diagnostics}");
        assert!(diagnostics.contains("17 bits"), "{diagnostics}");
        assert!(diagnostics.contains("16 bits"), "{diagnostics}");
    }

    #[test]
    fn constant_literal_kind_must_match_inferred_result_type() {
        let diagnostics = pipeline_diagnostics(&const_function("true", "!i8"));
        assert!(diagnostics.contains("E086"), "{diagnostics}");
        assert!(
            diagnostics.contains("typing rule infers !bool"),
            "{diagnostics}"
        );
        assert!(
            diagnostics.contains("annotation declares !i8"),
            "{diagnostics}"
        );
    }

    fn verify_diagnostics(source: &str) -> String {
        let compiled = compile(source);
        assert!(
            compiled.diagnostics.is_empty(),
            "parse diagnostics before verify:\n{}",
            compiled.diagnostics
        );

        let mut module = compiled.module;
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let mut passes = PassManager::new();
        passes.add_pass(AliasResolver);
        passes.add_pass(VerifyPass);
        let _ = passes.run(compiled.ctx, &mut module, consumer, code_registry());
        capture.take()
    }

    #[test]
    fn duplicate_type_alias_reports_grouped_diagnostic() {
        let diagnostics = verify_diagnostics(
            "!T = !i32
!T = !i64
func.def @f() { ^entry: ctrl.unreachable }",
        );
        assert!(diagnostics.contains("E080"), "{diagnostics}");
        assert!(
            diagnostics.contains("first alias !T is here"),
            "{diagnostics}"
        );
    }

    #[test]
    fn unknown_type_name_is_deferred_not_reported() {
        // An unresolved `!Name` in type position may be a dialect type or a
        // nominal type bound during type inference, so the alias resolver leaves
        // it alone rather than reporting an unknown-alias error.
        let diagnostics =
            verify_diagnostics("func.def @f(%a: !Missing) { ^entry: ctrl.unreachable }");
        assert!(!diagnostics.contains("E082"), "{diagnostics}");
    }

    #[test]
    fn type_position_rejects_attr_alias() {
        let diagnostics = verify_diagnostics(
            "#A = true
func.def @f(%a: !A) { ^entry: ctrl.unreachable }",
        );
        assert!(diagnostics.contains("E083"), "{diagnostics}");
        assert!(diagnostics.contains("!A"), "{diagnostics}");
    }

    #[test]
    fn attr_position_rejects_type_alias() {
        let diagnostics = verify_diagnostics(
            "!T = !i32
func.def @f() #{ tag = #T } { ^entry: ctrl.unreachable }",
        );
        assert!(diagnostics.contains("E083"), "{diagnostics}");
        assert!(diagnostics.contains("#T"), "{diagnostics}");
    }

    #[test]
    fn generic_alias_arity_is_checked() {
        let diagnostics = verify_diagnostics(
            "!T = !i32
func.def @f(%a: !T<!i32>) { ^entry: ctrl.unreachable }",
        );
        assert!(diagnostics.contains("E084"), "{diagnostics}");
    }

    #[test]
    fn nested_alias_may_shadow_outer_alias() {
        let diagnostics = verify_diagnostics(
            "#a = true
module @inner {
  #a = false
  func.def @f() #{ tag = #a } { ^entry: ctrl.unreachable }
}",
        );
        assert!(!diagnostics.contains("E080"), "{diagnostics}");
        assert!(!diagnostics.contains("E082"), "{diagnostics}");
    }

    #[test]
    fn qualified_alias_can_reference_nested_module_scope() {
        let diagnostics = verify_diagnostics(
            "module @inner {
  #a = true
}
func.def @f() #{ tag = #inner::a } { ^entry: ctrl.unreachable }",
        );
        assert!(!diagnostics.contains("E082"), "{diagnostics}");
    }

    #[test]
    fn absolute_alias_path_starts_at_root_scope() {
        let diagnostics = verify_diagnostics(
            "module @inner {
  #a = true
}
module @user {
  func.def @f() #{ tag = #::inner::a } { ^entry: ctrl.unreachable }
}",
        );
        assert!(!diagnostics.contains("E082"), "{diagnostics}");
    }

    #[test]
    fn relative_qualified_alias_path_does_not_climb_parent_scopes() {
        let diagnostics = verify_diagnostics(
            "module @a {
  module @b {
    #b = true
    module {
      #c = #a::b::b
    }
  }
}",
        );
        assert!(diagnostics.contains("E082"), "{diagnostics}");
        assert!(diagnostics.contains("#a::b::b"), "{diagnostics}");
    }

    #[test]
    fn relative_qualified_alias_path_suggests_root_qualified_alias() {
        let diagnostics = verify_diagnostics(
            "module @a {
  module @b {
    #b = true
    module {
      #c = #a::b::b
    }
  }
}",
        );
        assert!(diagnostics.contains("did you mean"), "{diagnostics}");
        assert!(diagnostics.contains("#::a::b::b"), "{diagnostics}");
    }

    #[test]
    fn unknown_alias_suggests_closest_visible_alias() {
        let diagnostics = verify_diagnostics(
            "#known_attr = true
func.def @f() #{ tag = #known_atr } { ^entry: ctrl.unreachable }",
        );
        assert!(diagnostics.contains("did you mean"), "{diagnostics}");
        assert!(diagnostics.contains("#known_attr"), "{diagnostics}");
    }
}
