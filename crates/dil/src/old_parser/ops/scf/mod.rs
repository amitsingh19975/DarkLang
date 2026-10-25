use crate::old_parser::{
    ir::{block::Op, context::Context, dumper::Writer, module::IrModule},
    op::{IrCstParser, IrDialect, MatchRule, OpFlags},
};

pub mod cst_parser;

// == Op enum
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScfOp {
    For,
    If,
    While,
    Condition,
    Yield,
    Parallel,
    Reduce,
    ReduceReturn,
    ExecuteRegion,
    IndexSwitch,
    Forall,
    ForallInParallel,
}

impl ScfOp {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "scf.for" => Self::For,
            "scf.if" => Self::If,
            "scf.while" => Self::While,
            "scf.condition" => Self::Condition,
            "scf.yield" => Self::Yield,
            "scf.parallel" => Self::Parallel,
            "scf.reduce" => Self::Reduce,
            "scf.reduce.return" => Self::ReduceReturn,
            "scf.execute_region" => Self::ExecuteRegion,
            "scf.index_switch" => Self::IndexSwitch,
            "scf.forall" => Self::Forall,
            "scf.forall.in_parallel" => Self::ForallInParallel,
            _ => return None,
        })
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::For => "scf.for",
            Self::If => "scf.if",
            Self::While => "scf.while",
            Self::Condition => "scf.condition",
            Self::Yield => "scf.yield",
            Self::Parallel => "scf.parallel",
            Self::Reduce => "scf.reduce",
            Self::ReduceReturn => "scf.reduce.return",
            Self::ExecuteRegion => "scf.execute_region",
            Self::IndexSwitch => "scf.index_switch",
            Self::Forall => "scf.forall",
            Self::ForallInParallel => "scf.forall.in_parallel",
        }
    }
}

// == Dialect
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ScfDialect;

impl IrDialect for ScfDialect {
    fn name(&self) -> &'static str {
        "scf"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("scf.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        const OPS: &[&str] = &[
            ScfOp::For.as_str(),
            ScfOp::If.as_str(),
            ScfOp::While.as_str(),
            ScfOp::Condition.as_str(),
            ScfOp::Yield.as_str(),
            ScfOp::Parallel.as_str(),
            ScfOp::Reduce.as_str(),
            ScfOp::ReduceReturn.as_str(),
            ScfOp::ExecuteRegion.as_str(),
            ScfOp::IndexSwitch.as_str(),
            ScfOp::Forall.as_str(),
            ScfOp::ForallInParallel.as_str(),
        ];
        OPS
    }

    fn matches(&self, name: &str, _ctx: crate::old_parser::op::ParseContext) -> bool {
        ScfOp::parse(name).is_some()
    }

    fn flags(&self, name: &str) -> OpFlags {
        match ScfOp::parse(name) {
            // `scf.yield` hands values to the enclosing op (scf.if/for/… result) —
            // a region-result yield, so type inference can read the op's result
            // type from it.
            Some(ScfOp::Yield) => OpFlags::IS_TERMINATOR | OpFlags::IS_YIELD,
            Some(ScfOp::Condition | ScfOp::ReduceReturn) => OpFlags::IS_TERMINATOR,
            Some(
                ScfOp::For
                | ScfOp::If
                | ScfOp::While
                | ScfOp::Parallel
                | ScfOp::Forall
                | ScfOp::ForallInParallel
                | ScfOp::ExecuteRegion
                | ScfOp::IndexSwitch
                | ScfOp::Reduce,
            ) => OpFlags::HAS_REGION,
            _ => OpFlags::empty(),
        }
    }

    fn get_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn dump_op(
        &self,
        writer: &mut Writer<'_, '_>,
        ctx: &Context,
        module: &IrModule,
        op: &Op,
    ) -> std::fmt::Result {
        writer.write_generic_op(ctx, module, op)
    }
}
