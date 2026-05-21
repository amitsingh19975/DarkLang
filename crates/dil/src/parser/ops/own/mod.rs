use crate::parser::op::{IrCstParser, IrDialect, MatchRule};

pub mod cst_parser;

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct OwnDialect;

impl IrDialect for OwnDialect {
    fn name(&self) -> &'static str {
        "own"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("own.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        &[
            "own.alloca",
            "own.move",
            "own.copy",
            "own.borrow",
            "own.borrow.mut",
            "own.reborrow",
            "own.end.borrow",
            "own.drop",
            "own.consume",
        ]
    }

    fn matches(&self, name: &str) -> bool {
        self.valid_ops().contains(&name)
    }

    fn get_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }
}
