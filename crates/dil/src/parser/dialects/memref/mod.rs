//! The `memref` dialect: memory buffers.
//!
//! ```text
//! %m = memref.alloc() : memref<4x4xf32>            %d = memref.alloc(%n) : memref<?x4xf32>
//! memref.dealloc %m : memref<4x4xf32>
//! %v = memref.load %m[%i, %j] : memref<4x4xf32>
//! memref.store %v, %m[%i, %j] : memref<4x4xf32>
//! %n = memref.dim %m, %c0 : memref<?x4xf32>
//! %s = memref.cast %m : memref<4xf32> to memref<?xf32>
//! memref.copy %src, %dst : memref<4xf32> to memref<4xf32>
//! ```
//!
//! Indices are `index`; there is one per dimension. An allocation is given one size per `?`.

use crate::parser::{
    cst::dialect::IrCstParser,
    ir::{
        dialect::{dialect::IrDialect, match_rule::MatchRule},
        flags::OpFlags,
    },
};

mod convert;
mod cst_parser;
mod dump;
mod lower;
mod specs;

pub(crate) use lower::{descriptor_type, lower_ptr_bridges};

#[derive(Debug, Default)]
pub struct MemrefDialect;

pub(crate) const OPS: &[&str] = &[
    "memref.alloc",
    "memref.alloca",
    "memref.dealloc",
    "memref.load",
    "memref.store",
    "memref.dim",
    "memref.cast",
    "memref.copy",
    "memref.descriptor",
    "memref.from_descriptor",
];

impl IrDialect for MemrefDialect {
    fn name(&self) -> &'static str {
        "memref"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("memref.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        OPS
    }

    fn op_spec(&self, name: &str) -> Option<&'static crate::parser::declarative::OpSpec> {
        specs::find(name)
    }

    fn op_flags(&self, name: &str) -> OpFlags {
        if let Some(spec) = specs::find(name) {
            return spec.flags;
        }
        match name {
            "memref.load" => OpFlags::MAY_LOAD,
            "memref.store" | "memref.dealloc" => OpFlags::MAY_STORE,
            "memref.copy" => OpFlags::MAY_LOAD | OpFlags::MAY_STORE,
            "memref.dim" | "memref.cast" => OpFlags::PURE,
            _ => OpFlags::empty(),
        }
    }

    fn lowers_to(&self) -> &'static [&'static str] {
        &["ptr"]
    }

    fn backend_ops(&self) -> &'static [&'static str] {
        &["memref.descriptor", "memref.from_descriptor"]
    }

    fn lowering_patterns(
        &self,
        to: &str,
        patterns: &mut crate::parser::rewrite::PatternSet,
    ) -> bool {
        if to != "ptr" {
            return false;
        }
        lower::patterns(patterns);
        true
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
        ctx: &crate::parser::ir::context::Context,
        module: &crate::parser::ir::module::Module,
        item: crate::parser::ir::dumper::DumpItem<'_>,
    ) -> Option<std::fmt::Result> {
        crate::parser::declarative::dump_item(writer, ctx, module, item, specs::find)
            .or_else(|| dump::dump(writer, ctx, module, item))
    }
}
