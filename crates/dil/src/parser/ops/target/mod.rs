use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::emitter::Emitter;
use smallvec::smallvec;

use crate::parser::{
    ir::{block::Op, context::Context, dumper::Writer, ids::TypeId, module::IrModule, types::IrType},
    op::{InferResult, IrCstParser, IrDialect, IrTypeInfer, MatchRule, OpFlags},
};

pub mod cst_parser;

/// Result types: `target.has_feature` → `!bool`; all other queries → `!index`.
#[derive(Debug)]
struct TargetTypeInfer;
static INFER: TargetTypeInfer = TargetTypeInfer;

impl IrTypeInfer for TargetTypeInfer {
    fn infer(
        &self,
        op: &Op,
        module: &IrModule,
        _operand_types: &[TypeId],
        ctx: &Context,
        _emitter: &Emitter<'_, TokenIndex>,
    ) -> InferResult {
        let ty = match TargetOp::parse(module.get_string(op.op_name)) {
            Some(TargetOp::HasFeature) => ctx.intern_type(IrType::Bool),
            Some(_) => ctx.intern_type(IrType::Index),
            None => return InferResult::Deferred,
        };
        InferResult::Inferred(smallvec![ty])
    }
}

// == Op enum

/// Target / platform info ops.
///
/// All ops are PURE. In a `#const` (JIT) context each folds to a compile-time
/// constant. At runtime each reads from a target-info table baked into the
/// binary during codegen.
///
/// Return types:
///   `!index` — integer / enum values (widths, IDs, endianness)
///   `!bool`  — feature / capability predicates
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TargetOp {
    // ── Widths ────────────────────────────────────────────────────────────

    /// `%n = target.pointer_width`  →  pointer size in bits (`!index`); 32 or 64.
    PointerWidth,

    /// `%n = target.word_size`  →  native word size in bytes (`!index`).
    WordSize,

    // ── Byte order ────────────────────────────────────────────────────────

    /// `%n = target.endianness`  →  `0` = little-endian, `1` = big-endian (`!index`).
    Endianness,

    // ── Architecture / OS identity ────────────────────────────────────────

    /// `%n = target.arch`  →  architecture ID (`!index`).
    /// IDs are stable constants defined by the target-info table:
    /// e.g. x86_64=0, aarch64=1, riscv64=2, wasm32=3, …
    Arch,

    /// `%n = target.os`  →  operating-system ID (`!index`).
    /// e.g. linux=0, macos=1, windows=2, freestanding=3, …
    Os,

    /// `%n = target.vendor`  →  vendor ID (`!index`).
    /// e.g. unknown=0, apple=1, pc=2, …
    Vendor,

    // ── Feature / capability detection ───────────────────────────────────

    /// `%b = target.has_feature #{feature: "avx2"}`  →  `!bool`.
    /// True if the current target CPU exposes the named ISA feature.
    /// Feature names follow LLVM conventions (avx2, neon, sve, …).
    HasFeature,

    // ── Cache / memory topology ───────────────────────────────────────────

    /// `%n = target.cache_line_size`  →  L1 cache-line size in bytes (`!index`).
    CacheLineSize,

    /// `%n = target.num_cores`  →  logical CPU core count (`!index`).
    NumCores,
}

impl TargetOp {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "target.pointer_width" => Self::PointerWidth,
            "target.word_size"     => Self::WordSize,
            "target.endianness"    => Self::Endianness,
            "target.arch"          => Self::Arch,
            "target.os"            => Self::Os,
            "target.vendor"        => Self::Vendor,
            "target.has_feature"   => Self::HasFeature,
            "target.cache_line_size" => Self::CacheLineSize,
            "target.num_cores"     => Self::NumCores,
            _ => return None,
        })
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::PointerWidth  => "target.pointer_width",
            Self::WordSize      => "target.word_size",
            Self::Endianness    => "target.endianness",
            Self::Arch          => "target.arch",
            Self::Os            => "target.os",
            Self::Vendor        => "target.vendor",
            Self::HasFeature    => "target.has_feature",
            Self::CacheLineSize => "target.cache_line_size",
            Self::NumCores      => "target.num_cores",
        }
    }
}

// == Dialect

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct TargetDialect;

impl IrDialect for TargetDialect {
    fn name(&self) -> &'static str {
        "target"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("target.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        const OPS: &[&str] = &[
            TargetOp::PointerWidth.as_str(),
            TargetOp::WordSize.as_str(),
            TargetOp::Endianness.as_str(),
            TargetOp::Arch.as_str(),
            TargetOp::Os.as_str(),
            TargetOp::Vendor.as_str(),
            TargetOp::HasFeature.as_str(),
            TargetOp::CacheLineSize.as_str(),
            TargetOp::NumCores.as_str(),
        ];
        OPS
    }

    fn matches(&self, name: &str, _ctx: crate::parser::op::ParseContext) -> bool {
        TargetOp::parse(name).is_some()
    }

    fn flags(&self, _name: &str) -> OpFlags {
        OpFlags::PURE
    }

    fn get_type_infer(&self, _op_name: &str) -> Option<&'static dyn IrTypeInfer> {
        Some(&INFER)
    }

    fn get_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn dump_op(
        &self,
        writer: &mut Writer<'_, '_>,
        ctx: &Context,
        module: &IrModule,
        op: &Op,
    ) -> std::fmt::Result {
        writer.write_generic_op(ctx, module, op)
    }
}
