//! The `memref` dialect: memory buffers.
//!
//! ```text
//! %m = memref.alloc() : memref<4x4xf32>            %d = memref.alloc(%n) : memref<?x4xf32>
//! memref.dealloc %m : memref<4x4xf32>
//! %v = memref.load %m[%i, %j] : memref<4x4xf32>
//! memref.store %v, %m[%i, %j] : memref<4x4xf32>
//! %n = memref.dim %m, %c0 : memref<?x4xf32>
//! %s = memref.cast %m : memref<4xf32> to memref<?xf32>
//! %w = memref.subview %m[%i, 0][4, %n][1, 2] : memref<8x16xf32> to memref<4x?xf32, strided<[16, 2], offset: ?>>
//! memref.copy %src, %dst : memref<4xf32> to memref<4xf32>
//! %f = memref.field %s, a : memref<struct<a: i32, b: f64>> to memref<i32>
//! memref.leak %b : memref<?xi32>                   gives up the lifetime of an owned buffer: it is never freed
//! %s = memref.leak %b : memref<?xi32>              the same, and a view of it that is never freed either
//! ```
//!
//! Indices are `index`; there is one per dimension. An allocation is given one size per `?`.
//!
//! `memref.field` is a view of one field of a struct or union that lives in memory: a memref of the
//! field over the same memory, at the byte offset the layout gives the field (`ir::layout`). The
//! struct must be a rank-0 `memref<struct<…>>` (or union). Loads and stores through the view change
//! the field in place. The views of two different fields of a struct do not overlap; those of a
//! union do, since its fields share storage.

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
mod layout;
mod lower;
mod specs;

pub(crate) use lower::{descriptor_type, lower_ptr_bridges, unranked_descriptor_type};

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
    "memref.subview",
    "memref.field",
    "memref.leak",
    "memref.descriptor",
    "memref.from_descriptor",
];

impl IrDialect for MemrefDialect {
    fn name(&self) -> &'static str {
        "memref"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("memref."), MatchRule::Exact("strided")]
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
            "memref.dim" | "memref.cast" | "memref.subview" | "memref.field" => OpFlags::PURE,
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
        if let crate::parser::ir::dumper::DumpItem::Attribute { name: "strided", body, .. } = item {
            return Some(layout::dump(writer, ctx, module, body));
        }
        crate::parser::declarative::dump_item(writer, ctx, module, item, specs::find)
            .or_else(|| dump::dump(writer, ctx, module, item))
    }
}
