use std::fmt::Display;

use dark_lang_common::value_store::{IdentifierId, StringLiteralId};
use smallvec::SmallVec;

use super::attr::AttrValue;
use super::dialect::{ids::DialectPayload, reg::DialectId};
use super::ids::{AttrId, TypeId};
use super::loc::TokenSpanIndex;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Type {
    Unit,
    Bool,
    Never,

    /// Integers: iX
    /// There is no signed or unsigned integers since it all depends on the
    /// operation being applied on it.
    Integer(u32),
    Float(FloatKind),

    Ptr(TypeId),
    /// !vec<4x[4]xf32>
    Vec {
        ty: TypeId,
        dims: SmallVec<[VecDim; 1]>,
    },
    /// !tensor<4x?x1xf32>
    Tensor {
        ty: TypeId,
        dims: SmallVec<[TensorDim; 1]>,
        attrs: AttrId,
    },
    Memref {
        ty: TypeId,
        dims: SmallVec<[TensorDim; 1]>,
        attrs: AttrId,
    },
    Tuple(SmallVec<[TypeId; 2]>),
    Complex(TypeId),
    FuncType(TypeSig),

    Index,
    None,
    Any,

    /// !opaque<"dialect_namespace", "type_data">
    Opaque {
        namespace: StringLiteralId,
        data: StringLiteralId,
    },

    Named(IdentifierId),

    Dialect {
        kind: StringLiteralId,
        dialect: DialectId,
        payload: DialectPayload,
    },

    /// Type has been referenced but not yet resolved.
    Pending,

    /// Type could not be resolved due lack of context or semantic error.
    Poison,
}

impl Type {
    pub fn is_indirection(&self) -> bool {
        match self {
            Type::Ptr(_) | Type::FuncType { .. } | Type::Memref { .. } => true,
            Type::Tensor { dims, .. } => dims.iter().any(|d| !d.is_fixed()),
            _ => false,
        }
    }
}

/// !T = !type.generic<"T", 0>
/// !T = !type.generic<"T", 0, { satisfies = [integer] }>
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct GenericValue {
    name: StringLiteralId,
    uid: u32,
    attr: AttrId,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TypeSig {
    pub inputs: SmallVec<[TypeId; 1]>,
    pub outputs: SmallVec<[TypeId; 1]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FloatKind {
    F16,     // half
    BF16,    // bfloat
    F32,     // float
    F64,     // double
    F80,     // x86_fp80
    F128,    // fp128
    PpcF128, // ppc_fp128
}

impl FloatKind {
    pub fn name(self) -> &'static str {
        match self {
            FloatKind::F16 => "f16",
            FloatKind::BF16 => "bf16",
            FloatKind::F32 => "f32",
            FloatKind::F64 => "f64",
            FloatKind::F80 => "f80",
            FloatKind::F128 => "f128",
            FloatKind::PpcF128 => "ppcf128",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        [
            FloatKind::F16,
            FloatKind::BF16,
            FloatKind::F32,
            FloatKind::F64,
            FloatKind::F80,
            FloatKind::F128,
            FloatKind::PpcF128,
        ]
        .into_iter()
        .find(|kind| kind.name() == name)
    }
}

impl Display for FloatKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct VecDim(i32);

impl VecDim {
    pub fn new() -> Self {
        Self(0)
    }

    pub fn is_valid(&self) -> bool {
        self.0 != 0
    }

    pub fn from_fixed(l: u32) -> Self {
        debug_assert!(l <= (i32::MAX as u32));
        Self(l as i32)
    }

    pub fn from_scalable(l: u32) -> Self {
        debug_assert!(l <= (i32::MAX as u32));
        Self(-(l as i32))
    }

    pub fn is_fixed(&self) -> bool {
        return self.0 > 0;
    }

    pub fn is_scalable(&self) -> bool {
        return self.0 < 0;
    }

    pub fn value(&self) -> u32 {
        self.0.abs() as u32
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct TensorDim(i128);

impl TensorDim {
    pub fn new() -> Self {
        Self(-1)
    }

    pub fn is_valid(&self) -> bool {
        self.0 > 0
    }

    pub fn from_fixed(l: u64) -> Self {
        Self(l as i128)
    }

    pub fn is_fixed(&self) -> bool {
        return self.0 > 0;
    }

    pub fn value(&self) -> u64 {
        self.0.abs() as u64
    }
}
