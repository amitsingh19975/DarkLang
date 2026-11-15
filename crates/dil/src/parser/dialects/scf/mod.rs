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
//! %r = scf.forall (%i) in (%n) shared_outs(%o = %t) -> (tensor<?xf32>) {
//!   scf.forall.in_parallel { tensor.parallel_insert_slice %v into %o[%i][1][1] : tensor<1xf32> into tensor<?xf32> }
//! }
//! ```
//!
//! `parallel` and `forall` say that their iterations may run in any order, in parallel. The `shared_outs` of a
//! `forall` are tensors every iteration writes a slice of; they are the results. A region without results may omit its `scf.yield`; conversion adds it, so the IR is always
//! terminated. What is yielded must match what the op produces (`E087`, `E088`).

use crate::parser::{
    cst::dialect::IrCstParser,
    ir::{
        dialect::{dialect::IrDialect, match_rule::MatchRule},
        flags::OpFlags,
    },
};

pub(crate) mod convert;
pub(crate) mod cst_parser;
pub(crate) use cst_parser::bindings as parse_bindings;
mod dump;
mod lower;
mod mlir;
mod verify;
mod vm;

/// Parallel loops: the VM runs `scf.parallel` and `scf.forall` on several threads; the JIT makes them `omp` loops (`scf.forall` through MLIR's own pass).
#[derive(Debug, Default)]
pub struct ScfDialect;

impl IrDialect for ScfDialect {
    fn vm_exec(
        &self,
        frame: &mut crate::vm::VmFrame<'_>,
        op: crate::parser::ir::ids::OpId,
    ) -> Result<Option<crate::vm::Flow>, String> {
        vm::exec(frame, op)
    }

    fn as_verifier(&self) -> Option<&dyn crate::parser::verify::DialectVerify> {
        Some(self)
    }

    fn mlir_ops(&self) -> &'static [&'static str] {
        self.valid_ops()
    }

    fn mlir_op_attrs(
        &self,
        ctx: &crate::parser::ir::context::Context,
        module: &crate::parser::ir::module::Module,
        op: crate::parser::ir::ids::OpId,
        attrs: &mut crate::parser::ir::mlir::MlirAttrs,
    ) -> Result<(), String> {
        mlir::attrs(ctx, module, op, attrs)
    }

    fn mlir_last_region_first(&self, module: &crate::parser::ir::module::Module, op: crate::parser::ir::ids::OpId) -> bool {
        module.get_string(module.op(op).name) == "scf.index_switch"
    }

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
            "scf.forall.in_parallel",
        ]
    }

    fn op_flags(&self, name: &str) -> OpFlags {
        match name {
            "scf.yield" => OpFlags::TERMINATOR | OpFlags::YIELD,
            "scf.condition" | "scf.reduce" | "scf.reduce.return" | "scf.forall.in_parallel" => {
                OpFlags::TERMINATOR
            }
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
