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

/// A compile-time pointer value: null, arena offset, lowered static symbol, or comptime-only value ref.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum CtPtr {
    Null,
    Arena {
        arena: Arc<ConstArena>,
        offset: u32,
    },
    /// Static global symbol emitted during lowering (`@ti$...`, `@tid$...`, `@drop$...`).
    Symbol {
        name: Arc<str>,
        offset: i64,
    },
    /// Compile-time pointer to an immutable folded value (e.g. `T.Info.detail` for `#match d.*` / `#for`).
    Value(Arc<CtValue>),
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

/// Lexical category of a compile-time [`CtToken`] (matches `core.syntax.TokenKind`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub enum CtTokenKind {
    Ident = 0,
    Keyword = 1,
    Number = 2,
    String = 3,
    Char = 4,
    Punct = 5,
    Delim = 6,
    Comment = 7,
    Whitespace = 8,
    Other = 9,
}

/// Semantic highlighting category for LSP `semanticTokens` (matches `core.syntax.SemanticKind`
/// and `crates/lsp/src/handlers/semantic_tokens.rs::TOKEN_TYPES` 1:1).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub enum CtSemanticKind {
    Comment = 0,
    Keyword = 1,
    Namespace = 2,
    Function = 3,
    Variable = 4,
    Type = 5,
    Label = 6,
    Decorator = 7,
    Number = 8,
    String = 9,
    Operator = 10,
    Macro = 11,
    Parameter = 12,
    Property = 13,
    EnumMember = 14,
}

/// Semantic token modifier for LSP `semanticTokens` (matches `core.syntax.SemanticModifier`
/// and `crates/lsp/src/handlers/semantic_tokens.rs::TOKEN_MODIFIERS` 1:1).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub enum CtSemanticModifier {
    Declaration = 0,
    Readonly = 1,
    Static = 2,
    DefaultLibrary = 3,
}

/// Source span carried by a compile-time [`CtToken`], [`CtTokenStream`], or [`CtDiag`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum CtTokenSpan {
    /// Synthetic token with no source location.
    Synthetic,
    /// Single lexed token inside a Dark source file.
    FileToken { file: FileId, index: TokenIndex },
    /// Full inclusive token range inside a Dark source file (e.g. `Code.span()`).
    FileRange { file: FileId, start: TokenIndex, end: TokenIndex },
    /// Exact byte/line/col range inside a Dark file or embedded `"""lang ... """` block (1-based `line` & `col`).
    ByteRange {
        file: Option<FileId>,
        byte_start: u32,
        byte_len: u32,
        line: u32,
        col: u32,
    },
}

/// Severity level of a compile-time [`CtDiag`] (matches `core.diag.Level`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub enum CtDiagLevel {
    Error = 0,
    Warning = 1,
    Note = 2,
    Help = 3,
}

/// Compile-time `core.diag.Diag` builder state emitted through the compiler and LSP.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct CtDiag {
    pub level: CtDiagLevel,
    pub message: Arc<str>,
    pub code: Option<Arc<str>>,
    pub primary: Option<CtTokenSpan>,
    pub labels: Vec<(CtTokenSpan, Arc<str>)>,
    pub notes: Vec<Arc<str>>,
    pub helps: Vec<Arc<str>>,
    pub fixes: Vec<(CtTokenSpan, Arc<str>, Arc<str>)>,
}

/// Delimiter pair surrounding a [`CtTokenTree::Group`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub enum CtDelimiter {
    Parenthesis = 0,
    Bracket = 1,
    Brace = 2,
    None = 3,
}

/// Adjacency spacing of a punctuation [`CtToken`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub enum CtSpacing {
    Alone = 0,
    Joint = 1,
}

/// Unified compile-time `core.syntax.Token` carrying text, lexical kind, spacing, source span,
/// and optional LSP semantic highlight role/modifier.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct CtToken {
    pub kind: CtTokenKind,
    pub text: Arc<str>,
    pub spacing: CtSpacing,
    pub span: CtTokenSpan,
    pub semantic: Option<CtSemanticKind>,
    pub modifier: Option<CtSemanticModifier>,
}

/// One balanced token tree inside a compile-time [`CtTokenStream`].
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum CtTokenTree {
    Group { delim: CtDelimiter, stream: CtTokenStream },
    Ident(CtToken),
    Punct(CtToken),
    Literal(CtToken),
}

/// Compile-time `core.syntax.TokenStream` balanced token sequence with preserved comment trivia and span.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct CtTokenStream {
    pub trees: Arc<[CtTokenTree]>,
    pub trivia: Arc<[CtToken]>,
    pub span: CtTokenSpan,
}

impl Default for CtTokenStream {
    fn default() -> Self {
        Self {
            trees: Arc::from([]),
            trivia: Arc::from([]),
            span: CtTokenSpan::Synthetic,
        }
    }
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
    /// A byte-level compile-time `Span` handle (for `TokenStream.lex` / `"""lang ... """` blocks and LSP).
    ByteSpan {
        file: Option<FileId>,
        byte_start: u32,
        byte_len: u32,
        line: u32,
        col: u32,
    },
    /// A lightweight compile-time `Loc` handle (`Loc.of(span)` or `#loc`).
    Loc { file: FileId, start: TokenIndex, end: TokenIndex },
    /// A compile-time `core.schema.Schema(Root)` field/parameter list.
    Schema(Box<CtSchema>),
    /// A compile-time `core.schema.FieldSpec` descriptor.
    FieldSpec(Box<CtFieldSpec>),
    /// A compile-time `core.schema.Default` value/code initializer.
    Default(Box<CtDefault>),
    /// A compile-time `core.syntax.Token` (from Dark `Code`, `TokenStream.lex`, or a custom lexer).
    Token(Box<CtToken>),
    /// A compile-time `core.syntax.TokenStream` balanced sequence of token trees (boxed to keep `CtValue` 32B).
    TokenStream(Box<CtTokenStream>),
    /// A compile-time `core.diag.Diag` diagnostic builder.
    Diag(Box<CtDiag>),
    /// A DIL VM fat function pointer (`{ fn_ptr, env_ptr }`) passed across a comptime VM host boundary.
    VmFn { fn_ptr: usize, env_ptr: usize },
    /// Raw storage bytes of a compile-time `union` value, carrying its nominal [`TypeId`].
    Union { ty: TypeId, bytes: Arc<[u8]> },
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
