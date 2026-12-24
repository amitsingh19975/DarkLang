//! Packed `(dialect_id: u16, op_id: u16)` operation identifiers (`DialectOpId(u32)`).
//!
//! Each dialect module defines its own op constants via [`define_dialect_ops!`] and exposes them
//! through [`IrDialect::op_dialect_id`](super::dialect::IrDialect::op_dialect_id),
//! [`IrDialect::op_names`](super::dialect::IrDialect::op_names), and
//! [`IrDialect::lookup_op`](super::dialect::IrDialect::lookup_op).
//!
//! `dialect_id == 0` (`DialectOpId::CUSTOM`) is reserved for unregistered, opaque, or custom
//! dialects, which fall back to `Op::name: StringLiteralId`.

use std::fmt;

pub use crate::parser::dialects::{
    affine::AffineOp,
    aggregate::AggregateOp,
    arith::ArithOp,
    builtin::BuiltinOp,
    cf::CfOp,
    coro::CoroOp,
    dyn_::DynOp,
    func::FuncOp,
    gpu::GpuOp,
    index::IndexOp,
    llvm::LlvmOp,
    math::MathOp,
    memref::MemrefOp,
    rewrite::RewriteOp,
    scf::ScfOp,
    tensor::TensorOp,
    typedef::TypeOp,
    ub::UbOp,
    vector::VectorOp,
};

/// Packed 32-bit `(dialect_id: u16, op_id: u16)` identifier for a known DIL operation.
///
/// Layout: high 16 bits = `dialect_id`, low 16 bits = `op_id` (1-based within the dialect).
/// `DialectOpId::CUSTOM` (`0`) means an unregistered/custom op whose name lives in `Op::name`.
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct DialectOpId(u32);

impl DialectOpId {
    /// Sentinel for unknown, unregistered, or custom dialect operations (falls back to `Op::name`).
    pub const CUSTOM: DialectOpId = DialectOpId(0);

    #[inline]
    pub const fn new(dialect: u16, op: u16) -> Self {
        Self(((dialect as u32) << 16) | (op as u32))
    }

    #[inline]
    pub const fn dialect(self) -> u16 {
        (self.0 >> 16) as u16
    }

    #[inline]
    pub const fn op(self) -> u16 {
        (self.0 & 0xffff) as u16
    }

    #[inline]
    pub const fn raw(self) -> u32 {
        self.0
    }

    #[inline]
    pub const fn from_raw(raw: u32) -> Self {
        Self(raw)
    }

    #[inline]
    pub const fn is_known(self) -> bool {
        self.0 != 0
    }

    /// Returns the static full op name (e.g. `"arith.addi"`) in O(1) for builtin ops, or `None` for `CUSTOM`.
    #[inline]
    pub fn as_str(self) -> Option<&'static str> {
        let op = self.op() as usize;
        if op == 0 {
            return None;
        }
        let table: &'static [&'static str] = match self.dialect() {
            1 => BuiltinOp::NAMES,
            2 => ArithOp::NAMES,
            3 => FuncOp::NAMES,
            4 => ScfOp::NAMES,
            5 => CfOp::NAMES,
            6 => LlvmOp::NAMES,
            7 => MemrefOp::NAMES,
            8 => VectorOp::NAMES,
            9 => TensorOp::NAMES,
            10 => MathOp::NAMES,
            11 => GpuOp::NAMES,
            12 => AffineOp::NAMES,
            13 => AggregateOp::NAMES,
            14 => IndexOp::NAMES,
            15 => DynOp::NAMES,
            16 => UbOp::NAMES,
            17 => TypeOp::NAMES,
            18 => RewriteOp::NAMES,
            19 => CoroOp::NAMES,
            _ => return None,
        };
        table.get(op - 1).copied()
    }

    /// Resolves a full op name (e.g. `"arith.addi"`) to its packed `DialectOpId`, or `DialectOpId::CUSTOM`.
    #[inline]
    pub fn from_name(name: &str) -> Self {
        let Some((prefix, suffix)) = name.split_once('.') else {
            return Self::CUSTOM;
        };
        let found = match prefix {
            "builtin" => BuiltinOp::from_suffix(suffix),
            "arith" => ArithOp::from_suffix(suffix),
            "func" => FuncOp::from_suffix(suffix),
            "scf" => ScfOp::from_suffix(suffix),
            "cf" => CfOp::from_suffix(suffix),
            "llvm" => LlvmOp::from_suffix(suffix),
            "memref" => MemrefOp::from_suffix(suffix),
            "vector" => VectorOp::from_suffix(suffix),
            "tensor" => TensorOp::from_suffix(suffix),
            "math" => MathOp::from_suffix(suffix),
            "gpu" => GpuOp::from_suffix(suffix),
            "affine" => AffineOp::from_suffix(suffix),
            "struct" | "array" | "layout" => AggregateOp::from_name(name),
            "index" => IndexOp::from_suffix(suffix),
            "dyn" => DynOp::from_suffix(suffix),
            "ub" => UbOp::from_suffix(suffix),
            "type" => TypeOp::from_suffix(suffix),
            "rewrite" => RewriteOp::from_suffix(suffix),
            "coro" => CoroOp::from_suffix(suffix),
            "contract" => crate::parser::dialects::contract::ContractOp::from_suffix(suffix),
            _ => None,
        };
        found.unwrap_or(Self::CUSTOM)
    }
}

impl fmt::Debug for DialectOpId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(name) = self.as_str() {
            write!(f, "DialectOpId({name})")
        } else {
            write!(f, "DialectOpId(custom:{:#x})", self.0)
        }
    }
}

/// Unique compile-time dialect IDs (`1..=255` reserved for builtin dialects; `0` = custom/unknown;
/// `256..` available for user/plugin dialects).
#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DialectKind {
    Custom = 0,
    Builtin = 1,
    Arith = 2,
    Func = 3,
    Scf = 4,
    Cf = 5,
    Llvm = 6,
    Memref = 7,
    Vector = 8,
    Tensor = 9,
    Math = 10,
    Gpu = 11,
    Affine = 12,
    Aggregate = 13,
    Index = 14,
    Dyn = 15,
    Ub = 16,
    Type = 17,
    Rewrite = 18,
    Coro = 19,
    Contract = 20,
}

/// Defines a dialect's packed [`DialectOpId`] constants, O(1) static `NAMES` table, and
/// `from_suffix` / `from_name` lookup helpers inside that dialect's own module.
#[macro_export]
macro_rules! define_dialect_ops {
    (
        $struct_name:ident,
        $dialect:expr,
        $prefix:literal,
        {
            $($konst:ident => $suffix:literal),* $(,)?
        }
    ) => {
        pub struct $struct_name;

        impl $struct_name {
            pub const DIALECT: u16 = $dialect as u16;
            $crate::define_dialect_ops!(@consts $dialect, 1u16, $($konst),*);

            pub const NAMES: &'static [&'static str] = &[
                $(concat!($prefix, ".", $suffix)),*
            ];

            #[inline]
            pub fn from_suffix(suffix: &str) -> Option<$crate::parser::ir::dialect::op_id::DialectOpId> {
                match suffix {
                    $($suffix => Some(Self::$konst),)*
                    _ => None,
                }
            }

            #[inline]
            pub fn from_name(name: &str) -> Option<$crate::parser::ir::dialect::op_id::DialectOpId> {
                name.strip_prefix(concat!($prefix, ".")).and_then(Self::from_suffix)
            }
        }
    };
    (@consts $dialect:expr, $idx:expr,) => {};
    (@consts $dialect:expr, $idx:expr, $first:ident $(, $rest:ident)*) => {
        pub const $first: $crate::parser::ir::dialect::op_id::DialectOpId =
            $crate::parser::ir::dialect::op_id::DialectOpId::new($dialect as u16, $idx);
        $crate::define_dialect_ops!(@consts $dialect, $idx + 1u16, $($rest),*);
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_size_and_round_trip() {
        assert_eq!(std::mem::size_of::<DialectOpId>(), 4);
        assert_eq!(DialectOpId::CUSTOM.as_str(), None);
        assert_eq!(ArithOp::ADDI.dialect(), DialectKind::Arith as u16);
        assert_eq!(ArithOp::ADDI.as_str(), Some("arith.addi"));
        assert_eq!(DialectOpId::from_name("arith.addi"), ArithOp::ADDI);
        assert_eq!(DialectOpId::from_name("llvm.getelementptr"), LlvmOp::GEP);
        assert_eq!(DialectOpId::from_name("func.func"), FuncOp::FUNC);
        assert_eq!(DialectOpId::from_name("struct.make"), AggregateOp::STRUCT_MAKE);
        assert_eq!(AggregateOp::STRUCT_MAKE.as_str(), Some("struct.make"));
        assert_eq!(DialectOpId::from_name("unknown.op"), DialectOpId::CUSTOM);

        let ctx = crate::parser::ir::context::Context::new();
        let reg = crate::parser::ir::dialect::builtin_registry(&ctx);
        for (name, expected) in [
            ("builtin.module", BuiltinOp::MODULE),
            ("arith.addi", ArithOp::ADDI),
            ("func.call", FuncOp::CALL),
            ("scf.for", ScfOp::FOR),
            ("cf.br", CfOp::BR),
            ("llvm.getelementptr", LlvmOp::GEP),
            ("memref.load", MemrefOp::LOAD),
            ("vector.splat", VectorOp::SPLAT),
            ("tensor.extract", TensorOp::EXTRACT),
            ("math.sqrt", MathOp::SQRT),
            ("gpu.barrier", GpuOp::BARRIER),
            ("affine.for", AffineOp::FOR),
            ("struct.make", AggregateOp::STRUCT_MAKE),
            ("array.extract", AggregateOp::ARRAY_EXTRACT),
            ("layout.size_of", AggregateOp::LAYOUT_SIZE_OF),
            ("index.add", IndexOp::ADD),
            ("dyn.call", DynOp::CALL),
            ("ub.poison", UbOp::POISON),
            ("type.def", TypeOp::DEF),
            ("rewrite.rule", RewriteOp::RULE),
        ] {
            let did = reg.lookup(name, crate::parser::ir::dialect::dialect::ParseContext::OpBody);
            let op_id = reg.lookup_op_id(did, name);
            assert_eq!(op_id, expected, "registry lookup_op_id for {name}");
            assert_eq!(reg.op_name(op_id), Some(name), "registry op_name for {name}");
        }
    }
}
