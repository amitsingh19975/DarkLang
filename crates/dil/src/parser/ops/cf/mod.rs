use crate::parser::{
    ir::{block::IrOp, context::Context, dumper::Writer, module::IrModule},
    op::{IrCstParser, IrDialect, MatchRule, OpFlags},
};

pub mod cst_parser;

// == Op enum
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CfOp {
    Assert,
    Br,
    CondBr,
    Switch,
}

impl CfOp {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "cf.assert" => Self::Assert,
            "cf.br" => Self::Br,
            "cf.cond_br" => Self::CondBr,
            "cf.switch" => Self::Switch,
            _ => return None,
        })
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Assert => "cf.assert",
            Self::Br => "cf.br",
            Self::CondBr => "cf.cond_br",
            Self::Switch => "cf.switch",
        }
    }
}

// == Dialect
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct CfDialect;

impl IrDialect for CfDialect {
    fn name(&self) -> &'static str {
        "cf"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("cf.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        const OPS: &[&str] = &[
            CfOp::Assert.as_str(),
            CfOp::Br.as_str(),
            CfOp::CondBr.as_str(),
            CfOp::Switch.as_str(),
        ];
        OPS
    }

    fn matches(&self, name: &str, _ctx: crate::parser::op::ParseContext) -> bool {
        CfOp::parse(name).is_some()
    }

    fn flags(&self, name: &str) -> OpFlags {
        match CfOp::parse(name) {
            Some(CfOp::Br | CfOp::CondBr | CfOp::Switch) => {
                OpFlags::IS_TERMINATOR | OpFlags::IS_BRANCH
            }
            // cf.assert may trap if condition is false; control falls through
            // when the condition holds — IS_TRAP but NOT IS_TERMINATOR.
            Some(CfOp::Assert) => OpFlags::IS_TRAP,
            None => OpFlags::empty(),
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
        op: &IrOp,
        func: &crate::parser::ir::func::IrFunction,
    ) -> std::fmt::Result {
        writer.write_generic_op(ctx, module, op, func)
    }
}
