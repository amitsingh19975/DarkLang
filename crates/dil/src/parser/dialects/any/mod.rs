//! The `any` dialect: values that carry their type.
//!
//! ```text
//! %a = any.make %x : i32 to any       an `any` made from a value, with its type kept beside it
//! %t = any.is %a : any to i32         whether it holds an i32 (an i1)
//! %v = any.extract %a : any to i32    take the i32 out; traps when it holds something else
//! ```
//!
//! `any` is a real runtime value, not a top type: the IR has no subtyping, so getting a value in
//! and out is always written. It is not the same as a universal parameter (`<T>`), which is erased
//! when a function is specialized; `T` may be bound to `any`, and `any` has the trait `type` only,
//! so no arithmetic applies to it until the value is extracted. Guard an `any.extract` with `any.is`.
//!
//! The type information an `any` carries, and where its payload lives (inline, stack or heap), are
//! decided when the module is lowered, not here: `any.make` does not allocate.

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
        &["any.make", "any.is", "any.extract"]
    }

    fn op_flags(&self, name: &str) -> OpFlags {
        match name {
            "any.make" | "any.is" => OpFlags::PURE,
            // an `any` that holds another type is a mistake the program made at run time
            "any.extract" => OpFlags::MAY_TRAP,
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
