use crate::parser::op::{IrDialect, MatchRule, OpFlags};

pub mod cst_parser;

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ArithDialect;

impl IrDialect for ArithDialect {
    fn name(&self) -> &'static str {
        "arith"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("arith.")]
    }

    fn flags(&self, _name: &str) -> crate::parser::op::OpFlags {
        OpFlags::PURE
    }

    fn get_cst_parser(&self) -> Option<&dyn crate::parser::op::IrCstParser> {
        Some(self)
    }
}
