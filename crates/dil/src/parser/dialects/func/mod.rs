//! The `func` dialect: functions, calls and returns. Functions and calls are symbols.
//!
//! ```text
//! func.func @add(%a: i32, %b: i32) -> i32 {       a definition: named parameters, a body
//!   %r = arith.addi %a, %b : i32
//!   func.return %r : i32
//! }
//! func.func private @ext(i32, f32) -> i32          a declaration: types only, no body
//! %r = func.call @add(%x, %y) : (i32, i32) -> i32
//! ```
//!
//! `func.func` defines the symbol `@name`, is isolated from above (it cannot use values of the
//! enclosing region) and carries its type in the `function_type` attribute. `func.call` names
//! its callee in the `callee` attribute, which symbol resolution checks (`E063`).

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

#[derive(Debug, Default)]
pub struct FuncDialect;

impl IrDialect for FuncDialect {
    fn name(&self) -> &'static str {
        "func"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("func.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        &["func.func", "func.call", "func.return"]
    }

    fn op_flags(&self, name: &str) -> OpFlags {
        match name {
            "func.func" => OpFlags::SYMBOL | OpFlags::ISOLATED_FROM_ABOVE,
            "func.call" => OpFlags::CALL,
            "func.return" => OpFlags::TERMINATOR | OpFlags::RETURN | OpFlags::NORETURN,
            _ => OpFlags::empty(),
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
