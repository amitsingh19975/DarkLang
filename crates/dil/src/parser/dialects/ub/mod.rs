//! The `ub` dialect: values with no defined value.
//!
//! ```text
//! %p = ub.poison : i32        a value of that type that nothing says anything about
//! ```
//!
//! A load of memory nothing was stored to reads one. Anything computed from it may be anything, so
//! a pass may replace it by whatever suits the code around it. It is pure, and not a constant: two
//! of them are not known to be equal.

use crate::parser::{
    convert::dialect::{ConvertResult, IrConverter, OpConv},
    cst::{
        dialect::{CstParserResult, IrCstParser},
        parser::Parser,
    },
    declarative::{Constraint, Declarative, OpSpec, ResultSpec, TypeRule},
    ir::{
        dialect::{dialect::IrDialect, match_rule::MatchRule},
        flags::OpFlags,
    },
};

/// `%p = ub.poison : i32`
static POISON: OpSpec = OpSpec {
    name: "ub.poison",
    operands: &[],
    results: &[ResultSpec {
        name: "out",
        ty: TypeRule::Free,
        constraint: Constraint::Sized,
    }],
    format: "attr-dict : type($out)",
    flags: OpFlags::PURE,
    hidden: &[],
    type_attrs: &[],
};

fn find(name: &str) -> Option<&'static OpSpec> {
    (name == POISON.name).then_some(&POISON)
}

crate::define_dialect_ops!(
    UbOp,
    crate::parser::ir::dialect::op_id::DialectKind::Ub,
    "ub",
    {
        POISON => "poison",
    }
);

#[derive(Debug, Default)]
pub struct UbDialect;

impl Declarative for UbDialect {
    fn spec(&self, name: &str) -> Option<&'static OpSpec> {
        find(name)
    }
}

impl IrCstParser for UbDialect {
    fn parse_op(&self, p: &mut Parser, name: &str) -> CstParserResult {
        match find(name) {
            Some(spec) => crate::parser::declarative::parse(p, spec),
            None => CstParserResult::Skip,
        }
    }
}

impl IrConverter for UbDialect {
    fn convert_op(&self, cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
        match find(name) {
            Some(spec) => {
                crate::parser::declarative::convert(cx, spec);
                ConvertResult::Success
            }
            None => ConvertResult::Skip,
        }
    }
}

impl IrDialect for UbDialect {
    fn op_dialect_id(&self) -> u16 {
        UbOp::DIALECT
    }

    fn op_names(&self) -> &'static [&'static str] {
        UbOp::NAMES
    }

    fn lookup_op(&self, name: &str) -> crate::parser::ir::dialect::op_id::DialectOpId {
        UbOp::from_name(name).unwrap_or(crate::parser::ir::dialect::op_id::DialectOpId::CUSTOM)
    }

    /// A poison value is any value of its type, so the VM gives it the zero of the type.
    fn vm_exec(
        &self,
        frame: &mut crate::vm::VmFrame<'_>,
        op: crate::parser::ir::ids::OpId,
    ) -> Result<Option<crate::vm::Flow>, String> {
        if frame.op_name() != "ub.poison" {
            return Ok(None);
        }
        let ty = frame.result_type(op, 0)?;
        let zero = crate::vm::num::zero_value(frame.ctx, ty, frame.module.target.pointer_width())?;
        frame.set(op, 0, zero)?;
        Ok(Some(crate::vm::Flow::Next))
    }

    fn mlir_ops(&self) -> &'static [&'static str] {
        self.valid_ops()
    }

    fn name(&self) -> &'static str {
        "ub"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("ub.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        &["ub.poison"]
    }

    fn op_flags(&self, name: &str) -> OpFlags {
        find(name).map_or(OpFlags::empty(), |spec| spec.flags)
    }

    fn op_spec(&self, name: &str) -> Option<&'static OpSpec> {
        find(name)
    }

    fn as_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn as_converter(&self) -> Option<&dyn IrConverter> {
        Some(self)
    }

    fn as_lsp(&self) -> Option<&dyn crate::parser::ir::dialect::lsp::DialectLsp> {
        Some(self)
    }

    fn dump(
        &self,
        writer: &mut crate::parser::ir::dumper::Writer<'_>,
        ctx: &crate::parser::ir::context::Context,
        module: &crate::parser::ir::module::Module,
        item: crate::parser::ir::dumper::DumpItem<'_>,
    ) -> Option<std::fmt::Result> {
        crate::parser::declarative::dump_item(writer, ctx, module, item, find)
    }
}

impl crate::parser::ir::dialect::lsp::DialectLsp for UbDialect {
    fn hover_op(
        &self,
        _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        _op: crate::parser::ir::ids::OpId,
        op_name: &str,
    ) -> Option<String> {
        (op_name == "ub.poison").then(|| {
            "Materializes a poison (undefined) value of the given type. Pure, non-constant; passes may fold operations consuming it."
                .to_owned()
        })
    }
}
