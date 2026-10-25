use crate::parser::{
    cst::dialect::IrCstParser,
    ir::{
        context::Context,
        dialect::{dialect::IrDialect, match_rule::MatchRule},
    },
};

mod cst_parser;
mod elab;
mod expr;
mod map;
mod ops;
mod print;
mod store;

pub use elab::{AffineAttr, ElabError, ElabErrorKind, elaborate_attr};
pub use expr::{AffineBinOp, AffineError, AffineExpr, AffineExprId, AffineMapId, AffineSetId};
pub use map::{AffineMap, AffineSet};
pub use print::AffineDisplay;
pub use store::AffineStore;

#[derive(Debug, Default)]
pub struct AffineDialect;

impl IrDialect for AffineDialect {
    fn name(&self) -> &'static str {
        "affine"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("affine.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        &["affine.map", "affine.set"]
    }

    fn init_store(&self, ctx: &Context) {
        // create it eagerly so the first parse/dump never races on construction
        let _ = ctx.extension::<AffineStore>();
    }

    fn as_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }
}
