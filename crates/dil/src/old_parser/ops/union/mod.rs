use dark_lang_common::{index::Index, lexer::token_buffer::TokenIndex};
use dark_lang_diagnostics::{emitter::Emitter, errors::diganostic_error::NotAUnionMember};
use smallvec::smallvec;

use crate::parser::{
    ir::{block::Op, context::Context, dumper::Writer, ids::TypeId, module::IrModule},
    op::{InferResult, IrCstParser, IrDialect, IrTypeInfer, MatchRule, OpFlags, ParseContext},
    passes::{
        aggregate_util::aggregate_def,
        subtype::{Subst, assignable},
        type_inference::fmt_ty,
    },
};

pub mod cst_parser;

/// The `union` dialect: ops over untagged unions (`union.def`).
///
///   `%u = union.build %v : !Member -> !MyUnion`   — wrap a member as the union
///   `%v = union.extract %u : !MyUnion -> !Member` — reinterpret union as member
///   `%y = union.cast %x : !From -> !To`           — unchecked reinterpret cast
///
/// All ops are reinterpretation only (no tag, no runtime check) — untagged
/// unions overlap members in memory, so access is the caller's responsibility.
/// They are casts: the `: !src -> !dst` sig gives the operand type (`src`,
/// verified) and the result type (`dst`).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct UnionDialect;

/// Infers an op's single result as the `dst` of its `: !src -> !dst` sig
/// (stored in `outputs`).
#[derive(Debug)]
struct UnionTypeInfer;

static INFER_ANNOTATED: UnionTypeInfer = UnionTypeInfer;

impl IrTypeInfer for UnionTypeInfer {
    fn infer(
        &self,
        op: &Op,
        _module: &IrModule,
        _operand_types: &[TypeId],
        _ctx: &Context,
        _emitter: &Emitter<'_, TokenIndex>,
    ) -> InferResult {
        let ty = op
            .type_sig
            .as_ref()
            .and_then(|s| s.outputs.first().or_else(|| s.inputs.first()))
            .copied()
            .unwrap_or(TypeId::INVALID);
        if !ty.is_valid() {
            return InferResult::Deferred;
        }
        InferResult::Inferred(smallvec![ty])
    }
}

impl IrDialect for UnionDialect {
    fn name(&self) -> &'static str {
        "union"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("union.")]
    }

    fn flags(&self, _name: &str) -> OpFlags {
        // Reinterpret-only: no side effects.
        OpFlags::PURE
    }

    fn get_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn get_type_infer(&self, _op_name: &str) -> Option<&'static dyn IrTypeInfer> {
        // build / extract / cast all take their result from the annotation.
        Some(&INFER_ANNOTATED)
    }

    /// Comptime lowering: `union.extract` (read the payload) → `vm.extract`.
    /// `union.def` is a type definition (`None`). `union.build` constructs a
    /// tagged union (set tag + store payload) — a multi-step construction, so it's
    /// left for structural lowering (`None`), not a single vm op.
    fn to_vm(
        &self,
        op: &Op,
        module: &IrModule,
        _ctx: &Context,
    ) -> Option<crate::parser::ops::vm::VmOp> {
        use crate::parser::ops::vm::VmOp;
        Some(match module.get_string(op.op_name) {
            "union.extract" => VmOp::Extract,
            _ => return None,
        })
    }

    fn aggregate_kind(
        &self,
        op_name: &str,
    ) -> Option<crate::parser::ir::block::AggregateKind> {
        (op_name == "union.def").then_some(crate::parser::ir::block::AggregateKind::Union)
    }

    fn dump_op(
        &self,
        writer: &mut Writer<'_, '_>,
        ctx: &Context,
        module: &IrModule,
        op: &Op,
    ) -> std::fmt::Result {
        writer.write_generic_op(ctx, module, op)
    }

    /// Verify union member access: the accessed type must be one of the union's
    /// declared members. `union.cast` is an unchecked reinterpret — no check.
    ///   `union.build %v : !Member -> !U`   → !Member ∈ members(!U)
    ///   `union.extract %u : !U -> !Member`  → !Member ∈ members(!U)
    fn verify_op(
        &self,
        op: &Op,
        module: &IrModule,
        ctx: &Context,
        emitter: &Emitter<'_, TokenIndex>,
        errors: &mut usize,
    ) {
        let name = module.get_string(op.op_name);
        let Some(sig) = op.type_sig.as_ref() else {
            return;
        };

        // (union type, member type) by op: build wraps a member INTO the union;
        // extract reinterprets the union AS a member.
        let (union_ty, member_ty) = match name {
            "union.build" => (sig.outputs.first().copied(), sig.inputs.first().copied()),
            "union.extract" => (sig.inputs.first().copied(), sig.outputs.first().copied()),
            _ => return, // union.cast etc. — unchecked
        };
        let (Some(union_ty), Some(member_ty)) = (union_ty, member_ty) else {
            return;
        };
        let Some(agg) = aggregate_def(ctx, module, union_ty) else {
            return;
        };
        if !member_ty.is_valid() {
            return;
        }

        // Member is valid if it matches any declared member's type.
        let ok = agg
            .fields
            .iter()
            .any(|f| f.ty.is_valid() && assignable(ctx, member_ty, f.ty, &mut Subst::default()));
        if !ok {
            *errors += 1;
            // `build` wraps an operand value → point at it; `extract`'s member is
            // the result-type annotation (no operand) → point at the op name.
            let (span, marker) = match name {
                "union.build" => op
                    .operand_spans
                    .first()
                    .filter(|s| s.is_valid())
                    .map(|&s| {
                        let sp = module.get_token_span(s);
                        (sp, sp.len().max(1))
                    })
                    .unwrap_or_else(|| {
                        let sp = module.get_token_span(op.src_token);
                        (sp, name.chars().count())
                    }),
                _ => {
                    let sp = module.get_token_span(op.src_token);
                    (sp, name.chars().count())
                }
            };
            emitter
                .error(
                    span.start_index(),
                    NotAUnionMember::message(
                        &fmt_ty(ctx, module, member_ty),
                        module.get_ident(agg.name),
                    ),
                )
                .code(NotAUnionMember::CODE)
                .set_primary_marker_len(marker)
                .emit()
                .ok();
        }
    }
}
