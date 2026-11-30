//! A value known at compile time, as the folder computes it (`fold.rs`): what a constant is, a type function's
//! arguments and result, a generic type's arguments.

use dark_lang_common::value_store::IdentifierId;

use crate::ids::{EntityId, FileId, TypeId};

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum CtValue {
    Int(i128),
    Bool(bool),
    Type(TypeId),
    /// A variant of an enum with no payload: the enum and the variant's place in it.
    Variant { ty: EntityId, index: u32 },
    /// `.name` with no type to resolve it against yet: a parameter's type does (an enum's variant), or a builder
    /// reads the name.
    Member(IdentifierId),
    /// A function, as a value: what a call names.
    Function(EntityId),
    /// A module, named through an import of it (`c :: use m`): what `c.x` looks in.
    Module(FileId),
    /// The `index`-th value parameter of the generic declaration `owner` (`$N: usize`), inside its declaration.
    Param { owner: EntityId, index: u16 },
    /// A run-time value of a known type, as a signature sees its parameter: what can be asked of it is its type
    /// (`a.Type`).
    Typed(TypeId),
    /// A record a builder makes (`builtin.integer.spec(T)`): its fields by name.
    Record(Box<[(IdentifierId, CtValue)]>),
    /// A path in the compiler's `builtin` module (`builtin.integer.make`), from an import of it.
    Builtin(Box<[IdentifierId]>),
    /// A float, by its `f64` bits (so a value can be a key: section 3's cache).
    Float(u64),
    /// Bytes: a `str` (its UTF-8), a `Slice(u8)`, a `FixedArray(u8, N)`.
    Bytes(std::sync::Arc<[u8]>),
    /// A tuple's elements, in order.
    Tuple(Box<[CtValue]>),
    /// A fixed array's or a slice's elements, in order (bytes are `Bytes`).
    Array(Box<[CtValue]>),
    /// A variant of an enum with its payload (`.some(3)`): the enum, the variant's place, the payload's values.
    VariantOf { ty: EntityId, index: u32, payload: Box<[CtValue]> },
}

impl CtValue {
    /// A float's value.
    pub fn float(f: f64) -> CtValue {
        CtValue::Float(f.to_bits())
    }

    /// The text of `Bytes` (a `str`), lossily.
    pub fn text(&self) -> Option<String> {
        match self {
            CtValue::Bytes(b) => Some(String::from_utf8_lossy(b).into_owned()),
            _ => None,
        }
    }
}
