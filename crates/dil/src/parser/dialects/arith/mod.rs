//! The `arith` dialect: integer and floating point arithmetic on scalars and on shaped values
//! (`vector`, `tensor`) of them. Syntax follows MLIR:
//!
//! ```text
//! %c = arith.constant 42 : i32            arith.constant dense<[1, 2]> : tensor<2xi32>
//! %r = arith.addi %a, %b : i32            (any integer binary op; also addf, mulf, ...)
//! %b = arith.cmpi slt, %a, %b : i32       -> i1 (or a shaped i1)
//! %r = arith.select %c, %a, %b : i32
//! %w = arith.extsi %a : i32 to i64        (and the other casts)
//! ```
//!
//! Every op accepts a trailing `{attrs}` dictionary before its type.

use crate::parser::{
    cst::dialect::IrCstParser,
    ir::{
        dialect::{dialect::IrDialect, match_rule::MatchRule},
        flags::OpFlags,
    },
};

mod convert;
mod cst_parser;
mod dump;
mod specs;

mod ops;
pub(crate) use ops::{OpClass, classify};

#[derive(Debug, Default)]
pub struct ArithDialect;

impl crate::parser::declarative::Declarative for ArithDialect {
    fn spec(&self, name: &str) -> Option<&'static crate::parser::declarative::OpSpec> {
        specs::find(name)
    }
}

impl IrDialect for ArithDialect {
    fn name(&self) -> &'static str {
        "arith"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("arith.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        ops::ALL
    }

    fn op_flags(&self, name: &str) -> OpFlags {
        if let Some(spec) = specs::find(name) {
            return spec.flags;
        }
        match classify(name) {
            Some(OpClass::Constant) => OpFlags::PURE | OpFlags::IS_CONST,
            Some(OpClass::IntBinary) => {
                let mut flags = match name {
                    "arith.divsi" | "arith.divui" | "arith.remsi" | "arith.remui"
                    | "arith.ceildivsi" | "arith.floordivsi" => OpFlags::MAY_TRAP,
                    _ => OpFlags::PURE,
                };
                if matches!(
                    name,
                    "arith.addi" | "arith.muli" | "arith.andi" | "arith.ori" | "arith.xori"
                        | "arith.maxsi" | "arith.maxui" | "arith.minsi" | "arith.minui"
                ) {
                    flags |= OpFlags::COMMUTATIVE;
                }
                flags
            }
            Some(_) => {
                let mut flags = OpFlags::PURE;
                if matches!(name, "arith.addf" | "arith.mulf") {
                    flags |= OpFlags::COMMUTATIVE;
                }
                flags
            }
            None => OpFlags::empty(),
        }
    }

    fn as_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn as_converter(&self) -> Option<&dyn crate::parser::convert::dialect::IrConverter> {
        Some(self)
    }

    fn dump(
        &self,
        writer: &mut crate::parser::ir::dumper::Writer<'_>,
        ctx: &crate::parser::ir::context::Context,
        module: &crate::parser::ir::module::Module,
        item: crate::parser::ir::dumper::DumpItem<'_>,
    ) -> Option<std::fmt::Result> {
        dump::dump(writer, ctx, module, item)
    }
}
