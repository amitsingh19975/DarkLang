use dark_lang_common::value_store::{IdentifierId, StringLiteralId};

use crate::parser::{dialect::DialectPayload, dialect_reg::DialectId};

use super::{
    attr::AttrValue,
    ids::{AttrId, TypeId},
    operand::Operand,
};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum TypeArg {
    Type(TypeId),
    Attr(AttrValue),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Type {
    Unit,
    Bool,
    Never,

    /// Signless integer — `i8`, `i16`, `i32`, `i64`, `i128`, etc.
    Integer(u32),
    Float(FloatKind),

    Ptr(TypeId),
    Array(TypeId, ArrayDim),
    Vec(TypeId, VecDim),

    Memref(TypeId, Vec<MemrefDim>, AttrId),
    Tensor(TypeId, Vec<TensorDim>),
    Tuple(Vec<TypeId>),
    Complex(TypeId),
    FuncType(TypeSig),

    /// '!index' - platform-width integer
    Index,
    /// '!none' - absence-of-value
    None,

    /// '!any'
    Any,

    /// !opaque<"dialect_namespace", "type_data">
    Opaque {
        namespace: StringLiteralId,
        data: StringLiteralId,
    },

    Named(IdentifierId),

    /// `!Name(arg, arg, ...)` where each arg is a type or an attribute.
    /// e.g. `!Vec(!i32)`, `!mem.ref(!f32, #layout { stride = 1 })`
    Generic(IdentifierId, Vec<TypeArg>),

    /// !type — a compile-time type value. ALWAYS comptime: a `!type` never exists
    /// at runtime, so any computation over one runs at compile time.
    TypeVal,

    /// Example:
    ///   fn.generic @alloc($T) -> !ptr<!T>
    ///   - the !T in the return type is TypeParam("T")
    ///   - resolved to a concrete TypeId at each call site
    TypeParam(IdentifierId),

    Dialect {
        kind: StringLiteralId,
        dialect: DialectId,
        payload: DialectPayload,
    },

    /// Type has been referenced but not yet resolved.
    /// Produced during phase 1 (declaration scan) for forward references.
    /// Must be fully resolved by the end of phase 2.
    /// The verifier rejects any value whose type is still Pending.
    Pending,

    /// Type could not be resolved due to a parse or semantic error.
    /// Suppresses cascading diagnostics - the verifier does not emit
    /// further errors for values typed Poison.
    Poison,
}

impl Type {
    /// True if a value of this type lives behind a pointer/descriptor, so
    /// containing it by-value does NOT pull in the inner type's full size — it
    /// **breaks size-recursion** (a recursive type may legally pass through it,
    /// and it's the basis for the alias pass's infinite-type check).
    ///
    /// Indirection: pointers, function values, memref descriptors, and
    /// *dynamically*-sized arrays/tensors (a `?` extent ⇒ runtime/heap-backed).
    /// NOT static- or `%N`-sized arrays, SIMD vectors, complex, tuples, etc.
    /// (those are inline by-value).
    ///
    /// Note: this is "behind a pointer", a stronger claim than merely "sized".
    pub fn is_indirection(&self) -> bool {
        match self {
            Type::Ptr(_) | Type::FuncType { .. } | Type::Memref(..) => true,
            Type::Array(_, ArrayDim::Dynamic) => true,
            Type::Tensor(_, dims) => dims.iter().any(|d| matches!(d, TensorDim::Dynamic)),
            _ => false,
        }
    }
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ArrayDim {
    Fixed(u64),          // !array(!i32, 128)
    Dynamic,             // !array(!i32, ?)
    Param(IdentifierId), // !array(!i32, %N) — const-generic dim
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VecDim {
    Fixed(u32),
    Scalable(u32),
    Param(IdentifierId),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum MemrefMemorySpace {
    Integer(u64),
    Attr(StringLiteralId),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemrefDim {
    Fixed(u64),
    Dynamic,
    Symbol(IdentifierId),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TensorDim {
    /// A statically-known extent, e.g. `128`.
    Fixed(u64),
    /// A dynamically-determined extent, spelled `?`.
    Dynamic,
    /// A `%N` const-generic extent.
    Param(IdentifierId),
}

#[derive(Debug, Clone)]
pub enum TypeParamKind {
    /// `%T : !type` — a type param. Constraints are NOT carried here: the
    /// surface language's bounds lower to comptime preconditions (`type.assert`)
    /// in the function body, not to param metadata.
    Type { default: Option<TypeId> },

    /// #const $N : !scalar_type [ = default_value ]
    Const {
        ty: TypeId,
        default: Option<Operand>,
    },
}

#[derive(Debug, Clone)]
pub struct TypeParam {
    /// The parameter name: T, U, N, LANES, EPS, etc.
    pub name: IdentifierId,
    pub kind: TypeParamKind,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TypeSig {
    pub inputs: Vec<TypeId>,
    pub outputs: Vec<TypeId>,
}
