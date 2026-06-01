use dark_lang_common::{index::Index, lexer::token_buffer::TokenIndex};
use dark_lang_diagnostics::emitter::Emitter;
use smallvec::smallvec;

use crate::parser::{
    ir::{block::Op, context::Context, dumper::Writer, ids::TypeId, module::IrModule},
    op::{InferResult, IrCstParser, IrDialect, IrTypeInfer, MatchRule, OpFlags, ParseContext},
};

pub mod cst_parser;

/// The `struct` dialect: accessors over nominal structs (`struct.def`).
///
///   `%v = struct.extract %s #{ field = "x" } : !S -> !T`        — read a field
///   `%s2 = struct.insert %s, %v #{ field = "x" } : !S -> !S`    — functional set
///   `%s = struct.build %a, %b : !A, !B -> !S`                   — construct
///
/// Fields are addressed by name (the `field` attr); the result type is the sig
/// output. `struct.def` itself is a *type* definition (core), not an op here —
/// this dialect only owns the value-level accessors.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct StructDialect;

/// Infers an op's single result as the `dst` of its `... -> !dst` sig (stored
/// in `outputs`); falls back to a bare `: !T` sig in `inputs`.
#[derive(Debug)]
struct StructTypeInfer;

static INFER_RESULT: StructTypeInfer = StructTypeInfer;

impl IrTypeInfer for StructTypeInfer {
    fn infer(
        &self,
        op: &Op,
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

impl IrDialect for StructDialect {
    fn name(&self) -> &'static str {
        "struct"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("struct.")]
    }

    fn flags(&self, _name: &str) -> OpFlags {
        // Pure value-level field access (no memory side effects).
        OpFlags::PURE
    }

    fn get_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn get_type_infer(&self, _op_name: &str) -> Option<&'static dyn IrTypeInfer> {
        Some(&INFER_RESULT)
    }

    fn aggregate_kind(
        &self,
        op_name: &str,
    ) -> Option<crate::parser::ir::block::AggregateKind> {
        (op_name == "struct.def").then_some(crate::parser::ir::block::AggregateKind::Struct)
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
}
