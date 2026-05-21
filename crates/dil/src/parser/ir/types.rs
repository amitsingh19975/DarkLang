use dark_lang_common::value_store::{IdentifierId, StringLiteralId, UniqueValueStore};

use super::{ids::TypeId, operand::IrOperand};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum IrType {
    Unit,
    Bool,
    Never,
    SignedInt(u32),
    UnsignedInt(u32),
    Float(FloatKind),

    Ptr(TypeId),
    Array(TypeId, ArrayDim),
    Vec(TypeId, u32),
    Memref(TypeId, Vec<MemrefDim>),
    FuncType {
        inputs: Vec<TypeId>,
        outputs: Vec<TypeId>,
    },

    Named(IdentifierId),
    Generic(IdentifierId, Vec<TypeId>),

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemrefDim {
    Fixed(u64),
    Dynamic,
    Symbol(IdentifierId),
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
