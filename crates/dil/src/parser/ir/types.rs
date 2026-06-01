use dark_lang_common::value_store::{IdentifierId, StringLiteralId};

use super::{
    attr::IrAttrValue,
    ids::{AttrId, AggregateId, TypeId},
    operand::IrOperand,
};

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

    /// A nominal aggregate type — `struct.def`/`union.def` (`!Pair = struct.def
    /// {...}`). Identity is the `AggregateId` (by-name/nominal), NOT structural
    /// over fields, so recursive aggregates (`!Node` containing `!ptr(!Node)`)
    /// intern finitely. The body (fields, type params, kind) lives in
    /// `IrModule::aggregates`.
    Aggregate(AggregateId),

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

impl IrType {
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
            IrType::Ptr(_) | IrType::FuncType { .. } | IrType::Memref(..) => true,
            IrType::Array(_, ArrayDim::Dynamic) => true,
            IrType::Tensor(_, dims) => dims.iter().any(|d| matches!(d, TensorDim::Dynamic)),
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
    Fixed(u64),            // !array(!i32, 128)
    Dynamic,               // !array(!i32, ?)
    Param(IdentifierId),   // !array(!i32, %N) — const-generic dim
}

/// A vector dimension: fixed `N`, scalable `[N]` (SVE/SME), or a `%N`
/// const-generic dim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VecDim {
    Fixed(u32),
    Scalable(u32),
    Param(IdentifierId),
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
    /// A `%N` const-generic extent.
    Param(IdentifierId),
}

#[derive(Debug, Clone)]
pub enum TypeParamKind {
    /// `%T : !type` or `%T : @P + @Q` — a type param, optionally elaborated.
    /// `elaborators` are `fn(!type) -> !type` symbols (by name, resolved later),
    /// applied left-to-right to the param at instantiation: the result is the
    /// param's type, and each may `type.assert` internally to reject (so a pure
    /// check returns its arg unchanged). Empty = plain `!type`.
    ///
    /// They are ordinary functions, NOT required to be `#const`: in this
    /// (consteval / monomorphization) position they MUST comptime-fold, which
    /// requires the evaluated path to be pure, deterministic, and terminating —
    /// checked at the fold attempt, not declared on the function.
    Type {
        elaborators: Vec<IdentifierId>,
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
