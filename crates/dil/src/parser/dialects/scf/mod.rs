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
//!
//! %r = scf.execute_region -> i32 { … scf.yield %x : i32 }        a region run once, with blocks of its own
//! %r = scf.index_switch %i -> i32 case 2 { … } case 5 { … } default { … }
//! scf.parallel (%i, %j) = (%l0, %l1) to (%u0, %u1) step (%s0, %s1) { … }
//! %s = scf.parallel (%i) = (%l) to (%u) step (%st) init (%z) -> f32 {
//!   scf.reduce(%x : f32) { ^bb0(%a: f32, %b: f32): %c = arith.addf %a, %b : f32  scf.reduce.return %c : f32 }
//! }
//! scf.forall (%i, %j) in (%n, %m) { … }                          or  = (%lb) to (%ub) step (%st)
//! ```
//!
//! `parallel` and `forall` say that their iterations may run in any order, in parallel. `forall` has no
//! `shared_outs` yet. A region without results may omit its `scf.yield`; conversion adds it, so the IR is always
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
        &[
            "scf.for",
            "scf.while",
            "scf.condition",
            "scf.yield",
            "scf.execute_region",
            "scf.index_switch",
            "scf.parallel",
            "scf.forall",
            "scf.reduce",
            "scf.reduce.return",
        ]
    }

    fn op_flags(&self, name: &str) -> OpFlags {
        match name {
            "scf.yield" => OpFlags::TERMINATOR | OpFlags::YIELD,
            "scf.condition" | "scf.reduce" | "scf.reduce.return" => OpFlags::TERMINATOR,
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
