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

crate::define_dialect_ops!(
    ScfOp,
    crate::parser::ir::dialect::op_id::DialectKind::Scf,
    "scf",
    {
        FOR => "for",
        WHILE => "while",
        CONDITION => "condition",
        YIELD => "yield",
        EXECUTE_REGION => "execute_region",
        INDEX_SWITCH => "index_switch",
        PARALLEL => "parallel",
        FORALL => "forall",
        REDUCE => "reduce",
        REDUCE_RETURN => "reduce.return",
        FORALL_IN_PARALLEL => "forall.in_parallel",
    }
);

/// Parallel loops: the VM runs `scf.parallel` and `scf.forall` on several threads; the JIT makes them `omp` loops (`scf.forall` through MLIR's own pass).
#[derive(Debug, Default)]
pub struct ScfDialect;

impl IrDialect for ScfDialect {
    fn op_dialect_id(&self) -> u16 {
        ScfOp::DIALECT
    }

    fn op_names(&self) -> &'static [&'static str] {
        ScfOp::NAMES
    }

    fn lookup_op(&self, name: &str) -> crate::parser::ir::dialect::op_id::DialectOpId {
        ScfOp::from_name(name).unwrap_or(crate::parser::ir::dialect::op_id::DialectOpId::CUSTOM)
    }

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

    fn as_lsp(&self) -> Option<&dyn crate::parser::ir::dialect::lsp::DialectLsp> {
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

impl crate::parser::ir::dialect::lsp::DialectLsp for ScfDialect {
    fn hover_op(
        &self,
        _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        _op: crate::parser::ir::ids::OpId,
        op_name: &str,
    ) -> Option<String> {
        let doc = match op_name {
            "scf.for" => "Structured counted loop: `scf.for %i = %lb to %ub step %st [iter_args(%a = %init)] { ... }`.",
            "scf.while" => "Structured while loop with `before` (`scf.condition`) and `do` (`scf.yield`) regions.",
            "scf.condition" => "Terminates the `before` region of `scf.while`, passing loop-carried values when `%cond` is true.",
            "scf.yield" => "Yields values from an `scf` region back to its enclosing op.",
            "scf.execute_region" => "Executes an inline multi-block region once, yielding results via `scf.yield`.",
            "scf.index_switch" => "Structured switch over an `index` value with `case N { ... }` and `default { ... }` arms.",
            "scf.parallel" => "Data-parallel multi-dimensional loop with optional `init(...)` reductions via `scf.reduce`.",
            "scf.forall" => "Parallel loop over an iteration domain with `shared_outs(...)` updated via `scf.forall.in_parallel`.",
            "scf.reduce" => "Defines an associative reduction combiner inside `scf.parallel`.",
            "scf.reduce.return" => "Returns the combined value from an `scf.reduce` region.",
            "scf.forall.in_parallel" => "Terminates `scf.forall` with parallel tensor slice insertions.",
            _ => return None,
        };
        Some(doc.to_owned())
    }

    fn completions(
        &self,
        _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        _offset: usize,
        line_prefix: &str,
        token: &str,
        out: &mut Vec<crate::parser::ir::dialect::lsp::LspCompletionItem>,
    ) {
        use crate::parser::ir::dialect::lsp::{LspCompletionKind, push_matching_snippets};
        if line_prefix.contains("scf.for") && !line_prefix.contains("scf.forall") && !line_prefix.contains('{') {
            push_matching_snippets(
                &[
                    ("to", "to %${1:ub}", "loop upper bound"),
                    ("step", "step %${1:st}", "loop step"),
                    ("iter_args", "iter_args(%${1:acc} = %${2:init})", "loop-carried values"),
                ],
                LspCompletionKind::Keyword,
                token,
                out,
            );
        } else if line_prefix.contains("scf.parallel") && !line_prefix.contains('{') {
            push_matching_snippets(
                &[
                    ("to", "to (%${1:ub})", "upper bounds"),
                    ("step", "step (%${1:st})", "steps"),
                    ("init", "init (%${1:zero})", "reduction initial values"),
                ],
                LspCompletionKind::Keyword,
                token,
                out,
            );
        } else if line_prefix.contains("scf.forall") && !line_prefix.contains('{') {
            push_matching_snippets(
                &[
                    ("in", "in (%${1:n})", "iteration upper bounds"),
                    ("shared_outs", "shared_outs(%${1:out} = %${2:init})", "shared output tensors"),
                ],
                LspCompletionKind::Keyword,
                token,
                out,
            );
        } else if line_prefix.contains("scf.index_switch") {
            push_matching_snippets(
                &[
                    ("case", "case ${1:0} {\n  $0\n}", "switch case arm"),
                    ("default", "default {\n  $0\n}", "default switch arm"),
                ],
                LspCompletionKind::Keyword,
                token,
                out,
            );
        }
    }

    fn signature_help(
        &self,
        _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        _offset: usize,
        line_prefix: &str,
    ) -> Option<crate::parser::ir::dialect::lsp::LspSignature> {
        use crate::parser::ir::dialect::lsp::{LspSignature, line_op_and_rest};
        let (op, rest) = line_op_and_rest(line_prefix)?;
        if rest.is_empty() {
            return None;
        }
        let (label, params): (&str, &[&str]) = match op {
            "scf.for" => (
                "scf.for %iv = %lb to %ub step %st [iter_args(%a = %init)] -> (types) { ... }",
                &["%iv", "%lb", "%ub", "%st", "iter_args"],
            ),
            "scf.while" => (
                "scf.while (%a = %init) : (in) -> (out) { scf.condition(...) } do { scf.yield ... }",
                &["(%a = %init)", ": (in) -> (out)"],
            ),
            "scf.condition" => ("scf.condition(%cond) %args... : types...", &["%cond: i1", "%args..."]),
            "scf.parallel" => (
                "scf.parallel (%iv...) = (%lb...) to (%ub...) step (%st...) [init(%z)] { ... }",
                &["(%iv...)", "(%lb...)", "(%ub...)", "(%st...)"],
            ),
            "scf.forall" => (
                "scf.forall (%iv...) in (%ub...) [shared_outs(%o = %t)] { ... }",
                &["(%iv...)", "(%ub...)", "shared_outs"],
            ),
            _ => return None,
        };
        Some(LspSignature {
            label: label.to_owned(),
            documentation: None,
            parameters: params.iter().map(|s| (*s).to_owned()).collect(),
            active_parameter: Some(0),
        })
    }
}
