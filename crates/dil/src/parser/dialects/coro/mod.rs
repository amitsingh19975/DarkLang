//! The `coro` dialect: stackless coroutine suspension and generator yield points.
//!
//! ```text
//! coro.yield %val : i64       suspend a generator and yield `%val` to the caller
//! coro.suspend                suspend an async coroutine to the active scheduler
//! ```
//!
//! Both ops are lowered away by [`CoroSplitPass`](crate::parser::passes::CoroSplitPass) into
//! standard `cf.switch` state machines and `llvm.struct` frame storage before VM execution or
//! MLIR/LLVM lowering, so they work identically across the DIL VM, ORC JIT, AOT, and WASM.

use crate::parser::{
    convert::dialect::{ConvertResult, IrConverter, OpConv},
    cst::{
        dialect::{CstParserResult, IrCstParser},
        parser::Parser,
    },
    declarative::{Arity, Constraint, Declarative, OpSpec, OperandSpec, TypeRule},
    ir::{
        dialect::{dialect::IrDialect, match_rule::MatchRule},
        flags::OpFlags,
    },
};

/// `coro.yield %v : T` — suspends a generator and returns `.some(%v)` from its `next` step.
static YIELD: OpSpec = OpSpec {
    name: "coro.yield",
    operands: &[OperandSpec {
        name: "value",
        arity: Arity::Exactly(1),
        constraint: Constraint::Any,
        ty: TypeRule::Free,
    }],
    results: &[],
    format: "$value attr-dict : type($value)",
    flags: OpFlags::MAY_LOAD.union(OpFlags::MAY_STORE),
    hidden: &[],
    type_attrs: &[],
};

/// `coro.suspend` — marks a suspension point inside an async coroutine.
static SUSPEND: OpSpec = OpSpec {
    name: "coro.suspend",
    operands: &[],
    results: &[],
    format: "attr-dict",
    flags: OpFlags::MAY_LOAD.union(OpFlags::MAY_STORE),
    hidden: &[],
    type_attrs: &[],
};

fn find(name: &str) -> Option<&'static OpSpec> {
    match name {
        "coro.yield" => Some(&YIELD),
        "coro.suspend" => Some(&SUSPEND),
        _ => None,
    }
}

crate::define_dialect_ops!(
    CoroOp,
    crate::parser::ir::dialect::op_id::DialectKind::Coro,
    "coro",
    {
        YIELD => "yield",
        SUSPEND => "suspend",
    }
);

#[derive(Debug, Default)]
pub struct CoroDialect;

impl Declarative for CoroDialect {
    fn spec(&self, name: &str) -> Option<&'static OpSpec> {
        find(name)
    }
}

impl IrCstParser for CoroDialect {
    fn parse_op(&self, p: &mut Parser, name: &str) -> CstParserResult {
        match find(name) {
            Some(spec) => crate::parser::declarative::parse(p, spec),
            None => CstParserResult::Skip,
        }
    }
}

impl IrConverter for CoroDialect {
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

impl IrDialect for CoroDialect {
    fn op_dialect_id(&self) -> u16 {
        CoroOp::DIALECT
    }

    fn op_names(&self) -> &'static [&'static str] {
        CoroOp::NAMES
    }

    fn lookup_op(&self, name: &str) -> crate::parser::ir::dialect::op_id::DialectOpId {
        CoroOp::from_name(name).unwrap_or(crate::parser::ir::dialect::op_id::DialectOpId::CUSTOM)
    }

    fn name(&self) -> &'static str {
        "coro"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("coro.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        &["coro.yield", "coro.suspend"]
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

impl crate::parser::ir::dialect::lsp::DialectLsp for CoroDialect {
    fn hover_op(
        &self,
        _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        _op: crate::parser::ir::ids::OpId,
        op_name: &str,
    ) -> Option<String> {
        match op_name {
            "coro.yield" => Some(
                "Suspends a stackless generator and yields its operand to the caller's `next()` step."
                    .to_owned(),
            ),
            "coro.suspend" => Some(
                "Marks a suspension point inside a stackless async coroutine; lowered by `coro-split`."
                    .to_owned(),
            ),
            _ => None,
        }
    }
}
