use std::fmt::Display;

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
    Array(TypeId, Dim),
    Vec(TypeId, VecDim),

    Memref(TypeId, Vec<Dim>, AttrId),
    Tensor(TypeId, Vec<Dim>),
    Tuple(Vec<TypeId>),
    Complex(TypeId),
    FuncType(TypeSig),

    /// `struct.def { x: !T }` / `union.def { … }` — a STRUCTURAL aggregate.
    /// Identity is `(kind, fields)`, like `Tuple` but with named fields; a
    /// nominal name comes only from the alias that binds it. Recursion is
    /// expressed by a field going through `!ptr(!Name)` — the alias resolver's
    /// cycle detection keeps the self-reference as an unexpanded `Named` handle.
    Aggregate {
        kind: AggregateKind,
        fields: Vec<AggregateField>,
    },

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
    ///   fn.generic @malloc($T) -> !ptr<!T>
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
            Type::Array(_, Dim::Dynamic) => true,
            Type::Tensor(_, dims) => dims.iter().any(|d| matches!(d, Dim::Dynamic)),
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

impl FloatKind {
    /// The canonical source spelling. This is the single source of truth for
    /// float type names: printing and parsing both go through here, so a dumped
    /// type always parses back to the same kind.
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

    /// The kind a source type name denotes, if any. Inverse of [`Self::name`].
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

/// A shape extent, MLIR-style: a static size or `?` (dynamic). A dynamic extent's
/// actual size is supplied by an op operand, not the type — so `!array(!i32, ?)`
/// interns once regardless of what fills it. A later shape-refinement pass folds
/// `?` into `Fixed` when the extent operand is a compile-time constant. Shared by
/// arrays, memrefs, and tensors.
/// Which aggregate a `*.def` declares. Struct = product (fields coexist); union
/// = untagged overlap (fields alias the same storage, access unchecked).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AggregateKind {
    Struct,
    Union,
}

impl AggregateKind {
    pub fn keyword(self) -> &'static str {
        match self {
            AggregateKind::Struct => "struct.def",
            AggregateKind::Union => "union.def",
        }
    }
}

/// One named field of a [`Type::Aggregate`]. Token-free: identity is `(name,
/// ty)` so structurally-identical aggregates intern as one. Source spans for
/// diagnostics live on the binding `Alias`, not here.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AggregateField {
    pub name: IdentifierId,
    pub ty: TypeId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dim {
    /// A statically-known extent, e.g. `128`.
    Fixed(u64),
    /// A dynamically-determined extent, spelled `?`.
    Dynamic,
    /// A symbolic extent bound to a const parameter, e.g. the `%N` in
    /// `!Array(!T, %N: const(i32)) = !array<!T, %N>`. Substituted with a `Fixed`
    /// extent when the parameter is bound at a use site.
    Param(IdentifierId),
}

/// A vector dimension: fixed, or *scalable* (`[N]`, SVE/SME `vscale`). Vectors
/// have no runtime `?` extent — scalability is a static property.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VecDim {
    Fixed(u32),
    Scalable(u32),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum MemrefMemorySpace {
    Integer(u64),
    Attr(StringLiteralId),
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

#[cfg(test)]
mod tests {
    use super::FloatKind;

    /// Every float kind's printed name must parse back to that kind. Without
    /// this the spellings drift apart and a dumped module stops re-parsing —
    /// which is how `ppcf128` ended up unparseable while printing three
    /// different ways.
    #[test]
    fn float_names_round_trip() {
        for kind in [
            FloatKind::F16,
            FloatKind::BF16,
            FloatKind::F32,
            FloatKind::F64,
            FloatKind::F80,
            FloatKind::F128,
            FloatKind::PpcF128,
        ] {
            assert_eq!(
                FloatKind::parse(kind.name()),
                Some(kind),
                "{} does not parse back",
                kind.name()
            );
            assert_eq!(kind.to_string(), kind.name());
        }
        assert_eq!(FloatKind::parse("pf128"), None);
        assert_eq!(FloatKind::parse("i32"), None);
    }
}
