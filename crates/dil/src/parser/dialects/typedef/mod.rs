//! The `type` dialect: named, parametric types.
//!
//! ```text
//! type.def @pair<T: type> = tuple<T, T>
//! type.def @matrix<T: type, M: index, N: index> = tensor<MxNxT>
//! type.def @list<T: type> = tuple<T, @list<T>>         recursive: stays a nominal type
//! ```
//!
//! A `type.def` defines a symbol. `@pair<i32>` in type position is the body with the arguments
//! substituted (`tuple<i32, i32>`); nothing else is stored. Definitions may be used before they
//! are written. Recursive definitions are not expanded: `@list<i32>` stays `@list<i32>`.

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
pub mod guard;

#[derive(Debug, Default)]
pub struct TypeDialect;

impl IrDialect for TypeDialect {
    fn name(&self) -> &'static str {
        "type"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("type.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        &["type.def", "type.trait", "type.if", "type.yield"]
    }

    fn op_flags(&self, name: &str) -> OpFlags {
        match name {
            "type.def" | "type.trait" => OpFlags::SYMBOL | OpFlags::PURE,
            "type.yield" => OpFlags::TERMINATOR | OpFlags::YIELD,
            _ => OpFlags::empty(),
        }
    }

    fn as_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn as_verifier(&self) -> Option<&dyn crate::parser::verify::DialectVerify> {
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
        if let crate::parser::ir::dumper::DumpItem::Operation(op) = &item {
            match module.get_string(op.name) {
                "type.if" => return guard::dump(writer, ctx, module, op),
                "type.yield" => return guard::dump_yield(writer, ctx, module, op),
                _ => {}
            }
        }
        dump::dump(writer, ctx, module, item)
    }
}
