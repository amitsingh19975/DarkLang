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
//! %r = memref.rank %m : memref<?x4xf32>
//! %o = memref.atomic_rmw addf %v, %m[%i] : (f32, memref<?xf32>) -> f32     (addf addi assign maximumf maxs maxu minimumf mins minu mulf muli ori andi)
//! %b = memref.realloc %a(%n) : memref<?xf32> to memref<?xf32>             the old buffer is consumed
//! memref.global @t {constant} : memref<2xf32> = dense<[1.0, 2.0]> : tensor<2xf32>     %g = memref.get_global @t : memref<2xf32>
//! %c = memref.collapse_shape %m [[0, 1], [2]] : memref<2x3x4xf32> into memref<6x4xf32>     (and expand_shape, with the sizes: [[0, 1], [2]] [2, 3, 4])
//! %t = memref.transpose %m [1, 0] : memref<4x8xf32> to memref<8x4xf32, strided<[1, 8]>>
//! %r = memref.reshape %src(%shape) : (memref<4x4xf32>, memref<2xindex>) -> memref<?x?xf32>
//! %k = memref.reinterpret_cast %m to offset: [0], sizes: [10, %n], strides: [%n, 1] : S to D
//! %w = memref.view %bytes[%shift][%n, %n] : memref<2048xi8> to memref<?x?xf32>
//! %a = memref.assume_alignment %m, 16 : memref<?xf32>        memref.prefetch %m[%i], read, locality<3>, data : memref<?xf32>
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

pub(crate) mod convert;
mod cst_parser;
mod dump;
mod extras;
mod layout;
pub use layout::Layout;
mod lower;
mod specs;

pub(crate) use lower::{address_of, descriptor_type, unranked_descriptor_type};

mod mlir;

#[cfg(test)]
mod atomic_tests;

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
    "memref.rank",
    "memref.atomic_rmw",
    "memref.realloc",
    "memref.global",
    "memref.get_global",
    "memref.collapse_shape",
    "memref.expand_shape",
    "memref.transpose",
    "memref.reshape",
    "memref.reinterpret_cast",
    "memref.view",
    "memref.assume_alignment",
    "memref.prefetch",
    "memref.dma_start",
    "memref.dma_wait",
    "memref.generic_atomic_rmw",
    "memref.atomic_yield",
    "memref.extract_strided_metadata",
    "memref.extract_aligned_pointer_as_index",
];

/// The ops of `memref` that MLIR has and can lower: all but the ones that are ours (the bridges to structs and descriptors) and the DMA ops.
const MLIR_OPS: &[&str] = &[
    "memref.alloc",
    "memref.alloca",
    "memref.dealloc",
    "memref.load",
    "memref.store",
    "memref.dim",
    "memref.cast",
    "memref.copy",
    "memref.subview",
    "memref.leak",
    "memref.rank",
    "memref.atomic_rmw",
    "memref.realloc",
    "memref.global",
    "memref.get_global",
    "memref.collapse_shape",
    "memref.expand_shape",
    "memref.transpose",
    "memref.reshape",
    "memref.reinterpret_cast",
    "memref.view",
    "memref.assume_alignment",
    "memref.prefetch",
    // (`dma_start` and `dma_wait` are not here: MLIR cannot lower them to the `llvm` dialect, so they are lowered first, to a copy of windows)
    "memref.generic_atomic_rmw",
    "memref.atomic_yield",
    "memref.extract_strided_metadata",
    "memref.extract_aligned_pointer_as_index",
];

impl IrDialect for MemrefDialect {
    fn mlir_op_attrs(
        &self,
        ctx: &crate::parser::ir::context::Context,
        module: &crate::parser::ir::module::Module,
        op: crate::parser::ir::ids::OpId,
        attrs: &mut crate::parser::ir::mlir::MlirAttrs,
    ) -> Result<(), String> {
        mlir::attrs(ctx, module, op, attrs)
    }

    fn mlir_convert(
        &self,
        ctx: &crate::parser::ir::context::Context,
        module: &crate::parser::ir::module::Module,
        op: crate::parser::ir::ids::OpId,
        emit: &mut crate::parser::ir::mlir::MlirEmit,
    ) -> Result<bool, String> {
        mlir::convert(ctx, module, op, emit)
    }

    fn mlir_ops(&self) -> &'static [&'static str] {
        MLIR_OPS
    }

    /// MLIR cannot lower an atomic product (it has no `atomicrmw` for it): it is lowered to a `generic_atomic_rmw` first.
    fn mlir_needs_lowering(
        &self,
        ctx: &crate::parser::ir::context::Context,
        module: &crate::parser::ir::module::Module,
        op: crate::parser::ir::ids::OpId,
    ) -> bool {
        use crate::parser::ir::attr::AttrValue;
        let data = module.op(op);
        if module.get_string(data.name) != "memref.atomic_rmw" {
            return false;
        }
        let Some(AttrValue::Dict(items, _)) = ctx.get_attr(data.attrs) else { return false };
        let key = module.attr_key("kind");
        let kind = items.iter().find(|(k, _)| *k == key).and_then(|(_, v)| ctx.get_attr(*v));
        match kind {
            Some(AttrValue::Str(s, _)) => matches!(module.get_string(*s), "mulf" | "muli"),
            Some(AttrValue::Id(i, _)) => matches!(module.get_ident(*i), "mulf" | "muli"),
            _ => false,
        }
    }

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
            "memref.store" | "memref.dealloc" | "memref.realloc" => OpFlags::MAY_STORE,
            "memref.atomic_rmw" => OpFlags::MAY_LOAD | OpFlags::MAY_STORE,
            "memref.global" => OpFlags::SYMBOL | OpFlags::PURE,
            "memref.get_global"
            | "memref.collapse_shape"
            | "memref.expand_shape"
            | "memref.transpose"
            | "memref.reshape"
            | "memref.reinterpret_cast"
            | "memref.view" => OpFlags::PURE,
            "memref.assume_alignment" | "memref.prefetch" => OpFlags::MAY_STORE,
            "memref.dma_start" | "memref.dma_wait" => OpFlags::MAY_LOAD | OpFlags::MAY_STORE,
            "memref.generic_atomic_rmw" => OpFlags::MAY_LOAD | OpFlags::MAY_STORE,
            "memref.atomic_yield" => OpFlags::TERMINATOR | OpFlags::YIELD,
            "memref.extract_strided_metadata" | "memref.extract_aligned_pointer_as_index" => {
                OpFlags::PURE
            }
            "memref.copy" => OpFlags::MAY_LOAD | OpFlags::MAY_STORE,
            "memref.dim" | "memref.cast" | "memref.subview" | "memref.field" => OpFlags::PURE,
            _ => OpFlags::empty(),
        }
    }

    fn lowers_to(&self) -> &'static [&'static str] {
        &["llvm"]
    }

    /// The DMA ops go to a copy of windows, which MLIR has, before the way the VM lowers memrefs (pointers and descriptors, which MLIR has no form of).
    fn mlir_lowers_to(&self) -> &'static [&'static str] {
        &["memref", "llvm"]
    }

    fn lowering_patterns(
        &self,
        to: &str,
        patterns: &mut crate::parser::rewrite::PatternSet,
    ) -> bool {
        match to {
            "llvm" => lower::patterns(patterns),
            // (for MLIR: see `mlir_lowers_to`)
            "memref" => lower::mlir_patterns(patterns),
            _ => return false,
        }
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
        if let crate::parser::ir::dumper::DumpItem::Attribute {
            name: "strided",
            body,
            ..
        } = item
        {
            return Some(layout::dump(writer, ctx, module, body));
        }
        crate::parser::declarative::dump_item(writer, ctx, module, item, specs::find)
            .or_else(|| dump::dump(writer, ctx, module, item))
    }
}

/// The memref type of `elem` and `dims` laid out with the given strides and offset (a `None` is `?`).
pub(crate) fn strided_memref(
    ctx: &crate::parser::ir::context::Context,
    module: &crate::parser::ir::module::Module,
    elem: crate::parser::ir::ids::TypeId,
    dims: smallvec::SmallVec<[crate::parser::ir::types::Dim; 2]>,
    strides: Vec<Option<i64>>,
    offset: Option<i64>,
) -> crate::parser::ir::ids::TypeId {
    let attrs = layout::layout_attr(ctx, module, &layout::Layout { strides, offset });
    ctx.intern_type(crate::parser::ir::types::Type::Memref { elem, dims, attrs })
}
