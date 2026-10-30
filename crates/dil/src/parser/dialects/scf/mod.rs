//! The `scf` dialect: structured control flow. Regions instead of branches, with values flowing
//! out through `scf.yield`.
//!
//! ```text
//! %s = scf.for %i = %lb to %ub step %st iter_args(%acc = %init) -> (f32) {
//!   scf.yield %next : f32                          the body's arguments are %i and %acc
//! }
//! scf.for %i = %lb to %ub step %st : i32 { … }     the induction variable's type (default index)
//! %w = scf.while (%a = %x) : (i32) -> i32 {
//!   scf.condition(%go) %a : i32
//! } do {
//! ^bb0(%b: i32):
//!   scf.yield %b : i32
//! }
//! ```
//!
//! A region without results may omit its `scf.yield`; conversion adds it, so the IR is always
//! terminated. What is yielded must match what the op produces (`E087`, `E088`).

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
mod lower;

#[derive(Debug, Default)]
pub struct ScfDialect;

impl IrDialect for ScfDialect {
    fn name(&self) -> &'static str {
        "scf"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("scf.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        &["scf.for", "scf.while", "scf.condition", "scf.yield"]
    }

    fn op_flags(&self, name: &str) -> OpFlags {
        match name {
            "scf.yield" => OpFlags::TERMINATOR | OpFlags::YIELD,
            "scf.condition" => OpFlags::TERMINATOR,
            _ => OpFlags::empty(),
        }
    }

    fn as_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn as_converter(&self) -> Option<&dyn crate::parser::convert::dialect::IrConverter> {
        Some(self)
    }

    fn lowers_to(&self) -> &'static [&'static str] {
        &["cf"]
    }

    fn lowering_patterns(
        &self,
        to: &str,
        patterns: &mut crate::parser::rewrite::PatternSet,
    ) -> bool {
        if to != "cf" {
            return false;
        }
        lower::patterns(patterns);
        true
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
