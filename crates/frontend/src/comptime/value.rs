//! A value known at compile time, as the folder computes it (`fold.rs`): what a constant is, a type function's
//! arguments and result, a generic type's arguments.

use std::sync::Arc;

use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_common::value_store::IdentifierId;

use crate::ids::{EntityId, FileId, TypeId};
use crate::syntax::NodeId;

/// A self-contained, relocatable read-only memory snapshot copied out of the compile-time VM.
///
/// Reachable pointers (including pointer-to-pointer, structs/enums containing pointers, shared DAGs,
/// and cyclic graphs) are serialized into `bytes` using target layout, while `relocs` records every
/// `(patch_byte_offset, target_byte_offset)` pair so lowering emits a single `llvm.mlir.global` with
/// native relocations (`relocs = [{offset, symbol, addend}]`).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct ConstArena {
    pub bytes: Arc<[u8]>,
    pub align: u32,
    pub relocs: Box<[(u32, u32)]>,
}

/// A compile-time pointer value: either null or an offset into a relocatable [`ConstArena`].
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum CtPtr {
    Null,
    Arena {
        arena: Arc<ConstArena>,
        offset: u32,
    },
}

/// One navigation step in a field/tuple [`CtKeyPath`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum KeyPathStep {
    /// A struct field by name.
    Field(IdentifierId),
    /// A tuple element by 0-based positional index.
    TupleIndex(u32),
}

/// A compile-time resolved key path (`\Root.member` / `\.member`, section 47).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum CtKeyPath {
    /// Data field or tuple element chain (`KeyPath(Root, Value)`); empty `steps` is identity (`\.self`).
    Field {
        root: TypeId,
        value: TypeId,
        steps: Box<[KeyPathStep]>,
    },
    /// Method or trait member (`MemberPath(Root, Sig)`).
    Member {
        root: TypeId,
        sig: TypeId,
        name: IdentifierId,
        entity: Option<EntityId>,
    },
    /// Enum variant (`CasePath(Root, Payload)`).
    Case {
        root: TypeId,
        payload: TypeId,
        variant: IdentifierId,
        index: u32,
    },
}

/// Visibility of a field in a compile-time [`CtFieldSpec`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum CtVisibility {
    Public,
    Package,
    File,
}

/// Default initializer attached to a compile-time [`CtFieldSpec`].
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum CtDefault {
    None,
    /// A compile-time value (e.g. `8080`, `"localhost"`, `true`, `.none`).
    Value(Box<CtValue>),
    /// A quoted call-site / construction-site expression (`quote { #loc }`, `quote { .none }`).
    Code(Box<CtCode>),
    /// Original AST default expression from a declared struct field or function parameter.
    Node { file: FileId, node: NodeId },
}

/// One field or parameter descriptor inside a compile-time [`CtSchema`].
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct CtFieldSpec {
    pub name: IdentifierId,
    pub ty: TypeId,
    /// Parameter passing mode (`0`=Default/In, `1`=Inout, `2`=Out, `3`=Move).
    pub mode: u8,
    pub visibility: CtVisibility,
    pub default: CtDefault,
}

/// Compile-time `core.schema.Schema(Root)` value.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct CtSchema {
    pub root: Option<TypeId>,
    pub fields: Arc<[CtFieldSpec]>,
}

/// A compile-time `core.syntax.Code` syntax fragment (zero re-lexing / re-parsing).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum CtCode {
    /// Empty code fragment (`#code {}` / `Code.empty()`).
    Empty,
    /// A single parsed CST subtree in `file` at `node` (e.g., an argument passed to a `Code` parameter).
    Node { file: FileId, node: NodeId },
    /// A `#code { ... }` block from `file` at `body` (`K::Block`) with its evaluated `#insert(...)` splices.
    /// `splices` is sorted by `NodeId` (`K::Insert` node -> `(evaluated CtValue, optional declared TypeId)`).
    Quote {
        file: FileId,
        body: NodeId,
        splices: Box<[(NodeId, CtValue, Option<TypeId>)]>,
    },
}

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
    /// A float (up to 64 bits), by its `f64` bits (so a value can be a key: section 3's cache).
    Float(u64),
    /// A 128-bit IEEE quad float, by its raw 128-bit pattern.
    Float128(u128),
    /// Bytes: a `str` (its UTF-8), a `Slice(u8)`, a `FixedArray(u8, N)`.
    Bytes(Arc<[u8]>),
    /// A tuple's elements, in order.
    Tuple(Box<[CtValue]>),
    /// A fixed array's or a slice's elements, in order (bytes are `Bytes`).
    Array(Box<[CtValue]>),
    /// A fixed-width SIMD vector's lanes, in order (`lanes > 1`).
    Vector(Box<[CtValue]>),
    /// A compile-time pointer (`Ptr(T)`): null or pointing into a relocatable [`ConstArena`].
    Ptr(CtPtr),
    /// A variant of an enum with its payload (`.some(3)`): the enum, the variant's place, the payload's values.
    VariantOf { ty: EntityId, index: u32, payload: Box<[CtValue]> },
    /// A resolved key path (`\Point.y`, `\Writer.write`, `\Option(i32).some`).
    KeyPath(Box<CtKeyPath>),
    /// A compile-time `Code` syntax fragment (`#code { ... }`, `Code.empty()`, or a quoted argument).
    Code(Box<CtCode>),
    /// A lightweight compile-time `Span` handle (`cond.span()`): preserves full `(start..=end)` token span.
    Span { file: FileId, start: TokenIndex, end: TokenIndex },
    /// A lightweight compile-time `Loc` handle (`Loc.of(span)` or `#loc`).
    Loc { file: FileId, start: TokenIndex, end: TokenIndex },
    /// A compile-time `core.schema.Schema(Root)` field/parameter list.
    Schema(Box<CtSchema>),
    /// A compile-time `core.schema.FieldSpec` descriptor.
    FieldSpec(Box<CtFieldSpec>),
    /// A compile-time `core.schema.Default` value/code initializer.
    Default(Box<CtDefault>),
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
