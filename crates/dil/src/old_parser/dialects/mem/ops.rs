//! The `mem` op set — a single memory dialect over raw pointers (`!ptr<!T>`) and
//! shaped buffers (`!memref<!T, …>`). One op name per operation; the operand type
//! picks the abstraction. Ops are grouped by syntactic *shape*.
//!
//! Shape metadata that MLIR spells with special syntax (subview offset/size/stride
//! lists, collapse/expand reassociation, transpose permutation) rides here as
//! **attributes** — so those ops round-trip through the generic printer. Only
//! bracket access (`%m[%i, %j]`) and the cast `: !src to !dst` need custom
//! printing.

use crate::parser::op_flags::OpFlags;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MemOp {
    /// `[%d, …] : !ptr<!T> | !memref<…>` — allocation; operands supply `?` extents.
    Alloc,
    /// `%p [: !T]` — release (`dealloc`/`free`).
    Free,
    /// `%base[%i, …] : !T` — load (raw ptr: no indices; shaped: bracketed indices).
    Load,
    /// `%base[%i, …], %val` — store. Destination first, matching `mem.copy`,
    /// `mem.realloc`, and `mem.atomic`; operands are in that same order, so the
    /// stored value is the LAST operand.
    ///
    /// This deliberately diverges from MLIR `memref.store` and LLVM `store`,
    /// which both lead with the value. Reading as `m[i] = val` and agreeing with
    /// the rest of this dialect was judged worth one operand swap in an eventual
    /// MLIR emitter.
    Store,
    /// `%dst, %src [, %n]` — bulk copy / move.
    Copy,
    /// `%base[%i, …] : (…) -> !ptr<!U>` — pointer index (getelementptr).
    Gep,
    /// `%ptr, %size : (…) -> …` — resize.
    Realloc,
    /// `%ptr, %val [, %cmp] : … -> …` — atomic read-modify-write / compare-swap.
    Atomic,
    /// `[attrs]` — memory fence.
    Fence,
    /// `%p` — prefetch hint.
    Prefetch,
    /// `%m [, N] : !index` — shaped-buffer metadata (`dim`/`rank`).
    Meta,
    /// `%src : !src to !dst` — pointer / memref cast.
    Cast,
    /// `%m [, %d, …] [attrs] : !src -> !dst` — a shape view/reshape. Structured
    /// metadata (offsets/sizes/strides, reassociation, permutation) lives in the
    /// attribute dict, so the generic printer suffices.
    Shape,
    /// `mem.global @name [attrs] : !T` — a global memory object (a symbol).
    GlobalDef,
    /// `%g = mem.get_global @name : !ptr<!T>` — reference a global.
    GlobalRef,
    /// `%dst, %src, … [attrs]` — async DMA start / wait.
    Dma,
}

impl MemOp {
    /// Classify a full op name (`mem.load`) → its shape, or `None` if `mem`
    /// doesn't own it.
    pub fn parse(name: &str) -> Option<Self> {
        let op = name.strip_prefix("mem.")?;
        Some(match op {
            "alloc" | "alloca" | "alloc.gc" => Self::Alloc,
            "dealloc" | "free" => Self::Free,
            "load" | "atomic.load" => Self::Load,
            "store" | "atomic.store" => Self::Store,
            "copy" | "move" => Self::Copy,
            "gep" => Self::Gep,
            "realloc" | "realloc.safe" => Self::Realloc,
            "atomic.cas" | "atomic.rmw" => Self::Atomic,
            "fence" => Self::Fence,
            "prefetch" => Self::Prefetch,
            "dim" | "rank" => Self::Meta,
            "cast" => Self::Cast,
            "subview" | "view" | "reinterpret_cast" | "reshape" | "collapse_shape"
            | "expand_shape" | "transpose" | "assume_alignment" => Self::Shape,
            "global" => Self::GlobalDef,
            "get_global" => Self::GlobalRef,
            "dma.start" | "dma.wait" => Self::Dma,
            _ => return None,
        })
    }

    /// Effect flags. Allocation is an effect (not `PURE`) but touches no existing
    /// memory; address arithmetic, casts, views, and metadata queries are `PURE`.
    pub fn flags(self) -> OpFlags {
        match self {
            Self::Alloc | Self::Realloc | Self::Free => OpFlags::MAY_STORE,
            Self::Load | Self::Prefetch => OpFlags::MAY_LOAD,
            Self::Store => OpFlags::MAY_STORE,
            Self::Copy | Self::Atomic | Self::Dma => OpFlags::MAY_LOAD | OpFlags::MAY_STORE,
            Self::Fence => OpFlags::MAY_STORE,
            Self::Gep | Self::Meta | Self::Cast | Self::Shape | Self::GlobalRef => OpFlags::PURE,
            Self::GlobalDef => OpFlags::SYMBOL,
        }
    }
}

pub const VALID_OPS: &[&str] = &[
    "mem.alloc",
    "mem.alloca",
    "mem.alloc.gc",
    "mem.dealloc",
    "mem.free",
    "mem.load",
    "mem.store",
    "mem.copy",
    "mem.move",
    "mem.gep",
    "mem.realloc",
    "mem.realloc.safe",
    "mem.atomic.load",
    "mem.atomic.store",
    "mem.atomic.cas",
    "mem.atomic.rmw",
    "mem.fence",
    "mem.prefetch",
    "mem.dim",
    "mem.rank",
    "mem.cast",
    "mem.subview",
    "mem.view",
    "mem.reinterpret_cast",
    "mem.reshape",
    "mem.collapse_shape",
    "mem.expand_shape",
    "mem.transpose",
    "mem.assume_alignment",
    "mem.global",
    "mem.get_global",
    "mem.dma.start",
    "mem.dma.wait",
];
