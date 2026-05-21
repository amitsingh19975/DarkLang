use crate::parser::op::{IrCstParser, IrDialect, MatchRule};

pub mod cst_parser;

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct MemDialect;

impl IrDialect for MemDialect {
    fn name(&self) -> &'static str {
        "mem"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("mem.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        &[
            "mem.alloc",
            "mem.alloc.gc",
            "mem.free",
            "mem.gep",
            "mem.load",
            "mem.store",
            "mem.copy",
            "mem.move",
            "mem.realloc",
            "mem.realloc.safe",
            "mem.prefetch",
            "mem.fence",
            "mem.atomic.load",
            "mem.atomic.store",
            "mem.atomic.cas",
            "mem.atomic.rmw",
        ]
    }

    fn matches(&self, name: &str) -> bool {
        self.valid_ops().contains(&name)
    }

    fn get_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }
}
