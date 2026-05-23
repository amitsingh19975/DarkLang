use dark_lang_common::value_store::{IdentifierId, StringLiteralId, UniqueValueStore};

use super::{attr::IrAttrValue, ids::{AttrId, TypeId}, operand::IrOperand};

/// A single argument to a generic type: either a type or an attribute value.
///
/// Used in `IrType::Generic` to allow mixed params like
/// `mem.ref<!i32, #layout { stride = 1 }>` or `!Foo<!i32, #my_alias>`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum IrTypeArg {
    Type(TypeId),
    /// An attribute type arg — `#name { ... }` or `#alias`.
    /// The name and body are encoded in the `IrAttrValue::Dialect` variant.
    Attr(IrAttrValue),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum IrType {
    Unit,
    Bool,
    Never,
    /// Signless integer — `i8`, `i16`, `i32`, `i64`, `i128`, etc.
    /// Sign semantics are carried by ops (`arith.divsi` vs `arith.divui`).
    Integer(u32),
    Float(FloatKind),

    Ptr(TypeId),
    Array(TypeId, ArrayDim),
    Vec(TypeId, VecDim),
    /// `!mem.ref<!i32, ?, ?, layout = #map, space = 1>`
    /// Third field: named attrs dict (layout, space, …). `AttrId::INVALID` = none.
    Memref(TypeId, Vec<MemrefDim>, AttrId),
    Tensor(TypeId, Vec<TensorDim>),
    Tuple(Vec<TypeId>),
    Complex(TypeId),
    FuncType {
        inputs: Vec<TypeId>,
        outputs: Vec<TypeId>,
    },

    // == Indexing integer
    // !index — platform-width integer used for indexing.
    // Equivalent to MLIR's `index` type.
    Index,

    // == None type
    // !none — absence of a value (distinct from !unit).
    // Used by ML frameworks to represent "no tensor".
    None,

    // == Opaque dialect type
    // !opaque<"dialect_namespace", "type_data">
    // Escape hatch that lets a dialect embed an arbitrary type string
    // without a full type parser, similar to MLIR's OpaqueType.
    Opaque {
        namespace: StringLiteralId,
        data: StringLiteralId,
    },

    Named(IdentifierId),
    /// `!Name<arg, arg, ...>` where each arg is a type or an attribute.
    /// e.g. `!Vec<!i32>`, `!mem.ref<!f32, #layout { stride = 1 }>`
    Generic(IdentifierId, Vec<IrTypeArg>),

    // == Type Values
    // !type — a value whose content IS a type.
    // Examples:
    //   %T : !type            - runtime type value (reflection, RTTI)
    //   %T : !type #const     - forced compile-time type value
    //   #type                 - shorthand for !type #const
    TypeVal,

    // == Generic type parameter
    // Example:
    //   fn.generic @alloc($T) -> !ptr<!T>
    //   — the !T in the return type is TypeParam("T")
    //   — resolved to a concrete TypeId at each call site
    TypeParam(IdentifierId),

    Dialect {
        kind: StringLiteralId,
        dialect: &'static str,
        payload: u64,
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
    Fixed(u64), // !array<!i32, 128>
    Dynamic,    // !array<!i32, ?>
}

/// A vector dimension: fixed `N` or scalable `[N]` (SVE/SME).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VecDim {
    Fixed(u32),
    Scalable(u32),
}

/// Optional memory space qualifier on a memref type.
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

/// A single dimension of a tensor shape.
/// `!tensor<!f32, 4, ?, 16>` → `[Fixed(4), Dynamic, Fixed(16)]`
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TensorDim {
    /// A statically-known extent, e.g. `128`.
    Fixed(u64),
    /// A dynamically-determined extent, spelled `?`.
    Dynamic,
}

#[derive(Debug, Clone)]
pub enum TypeParamKind {
    /// $T [ : Constraint ] [ = !default_type ]
    Type {
        constraint: Option<IdentifierId>,
        default: Option<TypeId>,
    },

    /// #const $N : !scalar_type [ = default_value ]
    Const {
        ty: TypeId,
        default: Option<IrOperand>,
    },
}

#[derive(Debug, Clone)]
pub struct IrTypeParam {
    /// The parameter name: T, U, N, LANES, EPS, etc.
    pub name: IdentifierId,
    pub kind: TypeParamKind,
}

#[derive(Debug, Clone)]
pub struct IrTypeSig {
    pub inputs: Vec<TypeId>,
    pub outputs: Vec<TypeId>,
}
