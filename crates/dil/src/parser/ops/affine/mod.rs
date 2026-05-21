use crate::parser::op::{IrDialect, MatchRule, OpFlags};

pub mod cst_parser;

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct AffineDialect;

impl IrDialect for AffineDialect {
    fn name(&self) -> &'static str {
        "affine"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("affine.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        &[
            "affine.for",
            "affine.if",
            "affine.parallel",
            "affine.yield",
            "affine.store",
            "affine.load",
            "affine.apply",
            "affine.min",
            "affine.max",
            "affine.prefetch",
            "affine.dma_start",
            "affine.dma_wait",
            "affine.vector_load",
            "affine.vector_store",
        ]
    }

    fn matches(&self, name: &str) -> bool {
        self.valid_ops().contains(&name)
    }

    fn flags(&self, name: &str) -> OpFlags {
        match name {
            // Ops with a body region
            "affine.for" | "affine.if" | "affine.parallel" => OpFlags::HAS_REGION,
            _ => OpFlags::empty(),
        }
    }

    fn get_cst_parser(&self) -> Option<&dyn crate::parser::op::IrCstParser> {
        Some(self)
    }
}
