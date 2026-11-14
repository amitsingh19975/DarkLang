use dark_lang_common::value_store::{IdentifierId, IntId, RealId, StringLiteralId};
use smallvec::SmallVec;

use super::{
    dialect::{ids::DialectPayload, reg::DialectId},
    ids::{AttrId, BlobId, TypeId},
    loc::TokenSpanIndex,
};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum AttrValue {
    Int(IntId, TokenSpanIndex),
    Real(RealId, TokenSpanIndex),
    Bool(bool, TokenSpanIndex),
    /// A key written without a value: `{flag}`.
    Unit(TokenSpanIndex),
    /// A literal with a type: `1 : i32`, `2.5 : f32`.
    Typed {
        value: AttrId,
        ty: TypeId,
        span: TokenSpanIndex,
    },
    Str(StringLiteralId, TokenSpanIndex),
    Id(IdentifierId, TokenSpanIndex),
    Type(TypeId, TokenSpanIndex),
    SymbolRef(SmallVec<[IdentifierId; 1]>, TokenSpanIndex),
    List(Vec<AttrValue>, TokenSpanIndex),
    Dict(Vec<(AttrKey, AttrId)>, TokenSpanIndex),
    /// `dense<...> : T` as packed element bytes: O(1) nodes however many elements.
    Dense {
        ty: TypeId,
        data: DenseData,
        span: TokenSpanIndex,
    },
    /// `sparse<indices, values> : T`: the elements that are not zero, with where they are.
    Sparse {
        ty: TypeId,
        indices: AttrId,
        values: AttrId,
        span: TokenSpanIndex,
    },
    /// `dense_resource<"name"> : T`: the data lives outside the IR, looked up by name.
    DenseResource {
        name: StringLiteralId,
        ty: TypeId,
        span: TokenSpanIndex,
    },
    /// `array<i32: 1, 2>`: a dense array of integers or floats of one type (MLIR's `DenseArrayAttr`).
    DenseArray {
        elem: TypeId,
        values: Vec<AttrValue>,
        span: TokenSpanIndex,
    },
    /// `distinct[0]<attr>`: an attribute that is equal only to itself, whatever `value` is; `id` tells two apart.
    Distinct {
        id: u32,
        value: AttrId,
        span: TokenSpanIndex,
    },
    /// `opaque<"dialect", "text">`: the attribute of a dialect that is not registered, kept as its text.
    Opaque {
        dialect: StringLiteralId,
        text: StringLiteralId,
        span: TokenSpanIndex,
    },
    Dialect {
        name: IdentifierId,

        /// if id is invalid then it's not resolved.
        id: DialectId,

        /// native attribute valud if dialect converts it's dialect to it.
        body: AttrId,
        /// Payload value stored here which is only usable by the dialect.
        /// `INVALID_PAYLOAD` when there is not payload.
        payload: DialectPayload,
    },
}

impl Default for AttrValue {
    fn default() -> Self {
        AttrValue::Bool(false, TokenSpanIndex::INVALID)
    }
}

/// The identifier will be converted to string literal for the attribute key.
/// Plain or dotted identifier key: nsw  own.mut  dbg.var
/// String literal key: "my-key"  "min_opt_level"
pub type AttrKey = StringLiteralId;

/// Element data of a dense attribute.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum DenseData {
    /// One element repeated for the whole shape: `dense<0> : tensor<1000000xi32>`.
    Splat(Box<AttrValue>),
    /// Floats the packed form has no width for (`f16`, `bf16`, the small floats), already rounded to the element type: the bits of each as an `f64`.
    Floats(Vec<u64>),
    /// Integers the packed form has no case for (wider than 64 bits, `siN`, `uiN`).
    Ints(Vec<i128>),
    /// String elements, which have no fixed size: `dense<["a", "b"]> : tensor<2x!x.y>`.
    Strings(Vec<StringLiteralId>),
    /// `count` elements of `bits` bits each, little endian, back to back in `blob`.
    Packed {
        kind: ElemKind,
        bits: u32,
        count: u64,
        blob: BlobId,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ElemKind {
    Int,
    Float,
}
