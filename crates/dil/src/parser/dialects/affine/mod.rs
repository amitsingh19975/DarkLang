use crate::parser::{
    cst::dialect::IrCstParser,
    ir::{
        context::Context,
        dialect::{dialect::IrDialect, match_rule::MatchRule},
    },
};

mod convert;
mod cst_parser;
mod dump;
mod elab;
mod expr;
mod lower;
mod map;
mod mlir;
mod more;
mod ops;
mod print;
mod rest;
mod store;

pub use elab::{AffineAttr, ElabError, ElabErrorKind, elaborate_attr};
pub use expr::{AffineBinOp, AffineError, AffineExpr, AffineExprId, AffineMapId, AffineSetId};
pub use map::{AffineMap, AffineSet};
pub use print::AffineDisplay;
pub use store::AffineStore;

/// The kind of payload a `#affine.map` attribute carries (the other is a set).
pub const MAP_KIND: u32 = convert::MAP;
/// The kind of payload of a `#affine.set` attribute.
pub const SET_KIND: u32 = convert::SET;

#[derive(Debug, Default)]
pub struct AffineDialect;

impl IrDialect for AffineDialect {
    fn mlir_op_attrs(
        &self,
        ctx: &crate::parser::ir::context::Context,
        module: &crate::parser::ir::module::Module,
        op: crate::parser::ir::ids::OpId,
        attrs: &mut crate::parser::ir::mlir::MlirAttrs,
    ) -> Result<(), String> {
        mlir::attrs(ctx, module, op, attrs)
    }

    /// MLIR takes the affine ops it has in the form it has them. The ones that are written here with a map in full (`if`, `prefetch`, `linearize_index`,
    /// `delinearize_index`) are lowered first, as the VM does; `affine.parallel` crosses as it is, so the accesses inside it keep the loop's variables as dimensions.
    fn mlir_ops(&self) -> &'static [&'static str] {
        &[
            "affine.map",
            "affine.set",
            "affine.apply",
            "affine.for",
            "affine.yield",
            "affine.load",
            "affine.store",
            "affine.min",
            "affine.max",
            "affine.vector_load",
            "affine.vector_store",
            "affine.parallel",
        ]
    }

    fn name(&self) -> &'static str {
        "affine"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("affine.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        &[
            "affine.map",
            "affine.set",
            "affine.apply",
            "affine.for",
            "affine.yield",
            "affine.load",
            "affine.store",
            "affine.min",
            "affine.max",
            "affine.if",
            "affine.prefetch",
            "affine.linearize_index",
            "affine.delinearize_index",
            "affine.vector_load",
            "affine.vector_store",
            "affine.parallel",
            "affine.dma_start",
            "affine.dma_wait",
        ]
    }

    fn op_flags(&self, name: &str) -> crate::parser::ir::flags::OpFlags {
        use crate::parser::ir::flags::OpFlags;
        match name {
            "affine.apply" | "affine.min" | "affine.max" => OpFlags::PURE,
            "affine.linearize_index" | "affine.delinearize_index" => OpFlags::PURE,
            "affine.load" | "affine.vector_load" => OpFlags::MAY_LOAD | OpFlags::MAY_TRAP,
            "affine.store" | "affine.vector_store" => OpFlags::MAY_STORE | OpFlags::MAY_TRAP,
            "affine.prefetch" => OpFlags::MAY_STORE,
            "affine.dma_start" | "affine.dma_wait" => OpFlags::MAY_LOAD | OpFlags::MAY_STORE,
            "affine.yield" => OpFlags::TERMINATOR | OpFlags::YIELD,
            _ => OpFlags::empty(),
        }
    }

    fn lowers_to(&self) -> &'static [&'static str] {
        &["scf"]
    }

    fn lowering_patterns(
        &self,
        to: &str,
        patterns: &mut crate::parser::rewrite::PatternSet,
    ) -> bool {
        if to != "scf" {
            return false;
        }
        lower::patterns(patterns);
        true
    }

    fn init_store(&self, ctx: &Context) {
        // create it eagerly so the first parse/dump never races on construction
        let _ = ctx.extension::<AffineStore>();
    }

    fn as_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn as_converter(&self) -> Option<&dyn crate::parser::convert::dialect::IrConverter> {
        Some(self)
    }

    fn dump(
        &self,
        writer: &mut crate::parser::ir::dumper::Writer<'_>,
        ctx: &Context,
        module: &crate::parser::ir::module::Module,
        item: crate::parser::ir::dumper::DumpItem<'_>,
    ) -> Option<std::fmt::Result> {
        dump::dump(self, writer, ctx, module, item)
    }
}
