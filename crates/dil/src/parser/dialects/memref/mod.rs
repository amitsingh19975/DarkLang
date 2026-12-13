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
//! %m = memref.from_ptr %ptr, %len : memref<?xi64>  wraps a raw `!llvm.ptr` and `index` length as a contiguous 1D `memref`
//! %p = memref.as_ptr %m : memref<?xi64>            extracts the aligned base `!llvm.ptr` of a `memref`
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

pub(crate) mod mlir;

#[cfg(test)]
mod atomic_tests;

crate::define_dialect_ops!(
    MemrefOp,
    crate::parser::ir::dialect::op_id::DialectKind::Memref,
    "memref",
    {
        ALLOC => "alloc",
        ALLOCA => "alloca",
        DEALLOC => "dealloc",
        LOAD => "load",
        STORE => "store",
        DIM => "dim",
        CAST => "cast",
        COPY => "copy",
        SUBVIEW => "subview",
        FIELD => "field",
        LEAK => "leak",
        RANK => "rank",
        ATOMIC_RMW => "atomic_rmw",
        REALLOC => "realloc",
        GLOBAL => "global",
        GET_GLOBAL => "get_global",
        COLLAPSE_SHAPE => "collapse_shape",
        EXPAND_SHAPE => "expand_shape",
        TRANSPOSE => "transpose",
        RESHAPE => "reshape",
        REINTERPRET_CAST => "reinterpret_cast",
        VIEW => "view",
        ASSUME_ALIGNMENT => "assume_alignment",
        PREFETCH => "prefetch",
        DMA_START => "dma_start",
        DMA_WAIT => "dma_wait",
        GENERIC_ATOMIC_RMW => "generic_atomic_rmw",
        ATOMIC_YIELD => "atomic_yield",
        EXTRACT_STRIDED_METADATA => "extract_strided_metadata",
        EXTRACT_ALIGNED_POINTER_AS_INDEX => "extract_aligned_pointer_as_index",
        FROM_PTR => "from_ptr",
        AS_PTR => "as_ptr",
    }
);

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
    "memref.from_ptr",
    "memref.as_ptr",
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
    fn op_dialect_id(&self) -> u16 {
        MemrefOp::DIALECT
    }

    fn op_names(&self) -> &'static [&'static str] {
        MemrefOp::NAMES
    }

    fn lookup_op(&self, name: &str) -> crate::parser::ir::dialect::op_id::DialectOpId {
        MemrefOp::from_name(name).unwrap_or(crate::parser::ir::dialect::op_id::DialectOpId::CUSTOM)
    }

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
            "memref.extract_strided_metadata"
            | "memref.extract_aligned_pointer_as_index"
            | "memref.from_ptr"
            | "memref.as_ptr" => OpFlags::PURE,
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

    fn as_lsp(&self) -> Option<&dyn crate::parser::ir::dialect::lsp::DialectLsp> {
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

const ATOMIC_RMW_KINDS: &[(&str, &str)] = &[
    ("addf", "atomic floating-point addition"),
    ("addi", "atomic integer addition"),
    ("assign", "atomic exchange / store"),
    ("maximumf", "atomic float maximum (propagates NaN)"),
    ("maxs", "atomic signed integer maximum"),
    ("maxu", "atomic unsigned integer maximum"),
    ("minimumf", "atomic float minimum (propagates NaN)"),
    ("mins", "atomic signed integer minimum"),
    ("minu", "atomic unsigned integer minimum"),
    ("mulf", "atomic floating-point multiplication"),
    ("muli", "atomic integer multiplication"),
    ("ori", "atomic bitwise OR"),
    ("andi", "atomic bitwise AND"),
];

impl crate::parser::ir::dialect::lsp::DialectLsp for MemrefDialect {
    fn hover_op(
        &self,
        lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        op: crate::parser::ir::ids::OpId,
        op_name: &str,
    ) -> Option<String> {
        let base = match op_name {
            "memref.alloc" => "Heap-allocates a `memref` buffer (must be deallocated with `memref.dealloc` or released via `memref.leak`).",
            "memref.alloca" => "Stack-allocates a `memref` buffer scoped to the enclosing function frame.",
            "memref.dealloc" => "Frees a heap-allocated `memref` buffer.",
            "memref.load" => "Loads an element at `[indices...]` from a `memref`.",
            "memref.store" => "Stores a value at `[indices...]` into a `memref`.",
            "memref.dim" => "Returns the runtime extent (`index`) of dimension `%idx` of a `memref`.",
            "memref.rank" => "Returns the rank (`index`) of a `memref`.",
            "memref.cast" => "Casts between compatible static/dynamic `memref` types.",
            "memref.copy" => "Copies all elements from `%src` to `%dst` memref.",
            "memref.subview" => "Creates a strided view `[offsets][sizes][strides]` over an existing `memref` without copying.",
            "memref.field" => "Creates a `memref` view pointing to a single field of a rank-0 `memref<struct<...>>`.",
            "memref.leak" => "Relinquishes ownership of a heap `memref` so it is never freed.",
            "memref.atomic_rmw" => "Atomic read-modify-write on a `memref` element, returning the previous value.",
            "memref.generic_atomic_rmw" => "Custom atomic read-modify-write loop with a body ending in `memref.atomic_yield`.",
            "memref.atomic_yield" => "Yields the new value to commit inside `memref.generic_atomic_rmw`.",
            "memref.realloc" => "Resizes a heap `memref` buffer, consuming the old handle.",
            "memref.global" => "Declares or defines a module-level global `memref` symbol (`@name`).",
            "memref.get_global" => "Materializes a `memref` view of a `memref.global` symbol.",
            "memref.collapse_shape" => "Collapses contiguous dimensions of a `memref` without copying.",
            "memref.expand_shape" => "Expands dimensions of a `memref` into higher rank without copying.",
            "memref.transpose" => "Permutes the strides of a `memref` without copying.",
            "memref.reshape" => "Reshapes a contiguous `memref` according to a 1D shape `memref`.",
            "memref.reinterpret_cast" => "Constructs a new strided `memref` descriptor with explicit offset, sizes, and strides.",
            "memref.view" => "Reinterprets a 1D byte buffer (`memref<?xi8>`) as a typed `memref` at a byte shift.",
            "memref.assume_alignment" => "Asserts that the base pointer of a `memref` has the given byte alignment.",
            "memref.prefetch" => "Hints cache prefetch for a `memref` element.",
            "memref.dma_start" => "Starts an asynchronous DMA copy between memrefs.",
            "memref.dma_wait" => "Waits on a `memref.dma_start` completion tag.",
            "memref.extract_strided_metadata" => "Decomposes a `memref` into base buffer, offset, sizes, and strides.",
            "memref.extract_aligned_pointer_as_index" => "Extracts the aligned base address of a `memref` as an `index`.",
            "memref.from_ptr" => "Constructs a contiguous 1D `memref<?xT>` descriptor from a raw `!llvm.ptr` and `index` element count.\n\nSyntax: `%m = memref.from_ptr %ptr, %len : memref<?xT>`",
            "memref.as_ptr" => "Extracts the aligned base pointer of a `memref` directly as `!llvm.ptr`.\n\nSyntax: `%p = memref.as_ptr %m : memref<...>`",
            _ => return None,
        };
        if op_name == "memref.atomic_rmw" {
            if let Some(kind) = lsp.op_attr_str(op, "kind") {
                if let Some(&(_, desc)) = ATOMIC_RMW_KINDS.iter().find(|&&(k, _)| k == kind) {
                    return Some(format!("{base}\n\nKind `{kind}`: {desc}."));
                }
            }
        }
        Some(base.to_owned())
    }

    fn completions(
        &self,
        _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        _offset: usize,
        line_prefix: &str,
        token: &str,
        out: &mut Vec<crate::parser::ir::dialect::lsp::LspCompletionItem>,
    ) {
        use crate::parser::ir::dialect::lsp::{LspCompletionKind, push_matching_items};
        let before = line_prefix[..line_prefix.len() - token.len()].trim_end();
        if let Some(brace) = line_prefix.rfind('{') {
            if !line_prefix[brace + 1..].contains('}') && !before.ends_with('=') {
                if line_prefix.contains("memref.alloc") || line_prefix.contains("memref.alloca") {
                    crate::parser::ir::dialect::lsp::push_matching_snippets(
                        &[("alignment", "alignment = ${1:16} : i64", "buffer alignment in bytes (i64)")],
                        LspCompletionKind::Attribute,
                        token,
                        out,
                    );
                    return;
                } else if line_prefix.contains("memref.load") || line_prefix.contains("memref.store") {
                    push_matching_items(
                        &[
                            ("nontemporal", "non-temporal access (maps to MLIR `nontemporal = true`)"),
                            ("readonly", "immutable buffer load hint"),
                        ],
                        LspCompletionKind::Attribute,
                        token,
                        out,
                    );
                    return;
                } else if line_prefix.contains("memref.global") {
                    push_matching_items(
                        &[("constant", "immutable global buffer")],
                        LspCompletionKind::Attribute,
                        token,
                        out,
                    );
                    return;
                } else if line_prefix.contains("memref.dealloc") || line_prefix.contains("memref.realloc") {
                    push_matching_items(
                        &[("unchecked", "bypass DIL ownership-pass dealloc/realloc check (stripped when lowering to MLIR)")],
                        LspCompletionKind::Attribute,
                        token,
                        out,
                    );
                    return;
                }
            }
        }
        if before.ends_with("memref.atomic_rmw") {
            push_matching_items(ATOMIC_RMW_KINDS, LspCompletionKind::EnumMember, token, out);
        } else if line_prefix.contains("memref.prefetch") {
            push_matching_items(
                &[
                    ("read", "prefetch for read"),
                    ("write", "prefetch for write"),
                    ("locality<0>", "no temporal locality"),
                    ("locality<1>", "low temporal locality"),
                    ("locality<2>", "moderate temporal locality"),
                    ("locality<3>", "high temporal locality"),
                    ("data", "data cache"),
                    ("instr", "instruction cache"),
                ],
                LspCompletionKind::Keyword,
                token,
                out,
            );
        } else if line_prefix.contains("memref.reinterpret_cast") {
            push_matching_items(
                &[
                    ("to offset:", "base offset"),
                    ("sizes:", "result dimension sizes"),
                    ("strides:", "result dimension strides"),
                ],
                LspCompletionKind::Keyword,
                token,
                out,
            );
        }
    }

    fn signature_help(
        &self,
        _lsp: &crate::parser::ir::dialect::lsp::LspContext<'_>,
        _offset: usize,
        line_prefix: &str,
    ) -> Option<crate::parser::ir::dialect::lsp::LspSignature> {
        use crate::parser::ir::dialect::lsp::{
            LspSignature, active_comma_index, line_op_and_rest,
        };
        let (op, rest) = line_op_and_rest(line_prefix)?;
        if rest.is_empty() {
            return None;
        }
        let (label, params): (&str, &[&str]) = match op {
            "memref.load" => ("memref.load %mem[%i, ...] : memref<...>", &["%mem[indices]"]),
            "memref.store" => ("memref.store %val, %mem[%i, ...] : memref<...>", &["%val", "%mem[indices]"]),
            "memref.subview" => ("memref.subview %mem[offsets][sizes][strides] : src to dst", &["%mem[offsets][sizes][strides]"]),
            "memref.atomic_rmw" => ("memref.atomic_rmw <kind> %val, %mem[%i] : (T, memref<...>) -> T", &["<kind> %val", "%mem[indices]"]),
            "memref.copy" => ("memref.copy %src, %dst : src_ty to dst_ty", &["%src", "%dst"]),
            "memref.field" => ("memref.field %mem, field : memref<struct<...>> to memref<T>", &["%mem", "field"]),
            "memref.from_ptr" => ("memref.from_ptr %ptr, %len : memref<?xT>", &["%ptr", "%len"]),
            "memref.as_ptr" => ("memref.as_ptr %mem : memref<...>", &["%mem"]),
            "memref.dim" => ("memref.dim %mem, %idx : memref<...>", &["%mem", "%idx"]),
            "memref.realloc" => ("memref.realloc %mem(%new_size) {unchecked?} : src to dst", &["%mem(%new_size)"]),
            "memref.dealloc" => ("memref.dealloc %mem {unchecked?} : memref<...>", &["%mem"]),
            "memref.view" => ("memref.view %src[%byte_shift][%sizes...] : src to dst", &["%src[%byte_shift][%sizes...]"]),
            _ => return None,
        };
        let active = active_comma_index(rest).min(params.len().saturating_sub(1) as u32);
        Some(LspSignature {
            label: label.to_owned(),
            documentation: None,
            parameters: params.iter().map(|s| (*s).to_owned()).collect(),
            active_parameter: Some(active),
        })
    }
}
