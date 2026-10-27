//! The `any` dialect: boxed values.
//!
//! ```text
//! %b = any.box %x : i32 to any        put a value in a box, with its type kept beside it
//! %t = any.is %b : any to i32         whether the box holds an i32 (an i1)
//! %v = any.unbox %b : any to i32      take the i32 out; traps when the box holds something else
//! ```
//!
//! `any` is a real runtime value, not a top type: the IR has no subtyping, so getting a value in
//! and out is always written. It is not the same as a universal parameter (`<T>`), which is erased
//! when a function is specialized; `T` may be bound to `any`, and `any` has the trait `type` only,
//! so no arithmetic applies to it until it is unboxed. Guard an `any.unbox` with `any.is`.
//!
//! The type information a box carries, and where a box lives (inline, stack or heap), are decided
//! when the module is lowered, not here.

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
mod verify;

#[derive(Debug, Default)]
pub struct AnyDialect;

impl IrDialect for AnyDialect {
    fn name(&self) -> &'static str {
        "any"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("any.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        &["any.box", "any.is", "any.unbox"]
    }

    fn op_flags(&self, name: &str) -> OpFlags {
        match name {
            "any.box" | "any.is" => OpFlags::PURE,
            // a box that holds another type is a mistake the program made at run time
            "any.unbox" => OpFlags::MAY_TRAP,
            _ => OpFlags::empty(),
        }
    }

    fn as_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn as_converter(&self) -> Option<&dyn crate::parser::convert::dialect::IrConverter> {
        Some(self)
    }

    fn as_type_verifier(&self) -> Option<&dyn crate::parser::verify::TypeVerify> {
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
