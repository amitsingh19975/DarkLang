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
    /// An address in the compile-time VM's memory: a type record written there for running code.
    Vm(usize),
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

/// Compact inline-or-shared UTF-8 token text: stores tokens up to 23 bytes inline on the stack
/// with zero heap allocations and zero atomic refcount traffic (covering ~99% of identifiers,
/// keywords, numbers, and punctuation), spilling to `Arc<str>` only for long strings/comments.
#[derive(Clone)]
pub enum CtTokenText {
    Inline { len: u8, buf: [u8; 23] },
    Heap(Arc<str>),
}

impl CtTokenText {
    #[inline]
    pub fn as_str(&self) -> &str {
        match self {
            CtTokenText::Inline { len, buf } => {
                // SAFETY: `CtTokenText::Inline` is only constructed from valid UTF-8 `&str` slices.
                unsafe { std::str::from_utf8_unchecked(&buf[..*len as usize]) }
            }
            CtTokenText::Heap(s) => s.as_ref(),
        }
    }
}

impl std::ops::Deref for CtTokenText {
    type Target = str;
    #[inline]
    fn deref(&self) -> &str {
        self.as_str()
    }
}

impl AsRef<str> for CtTokenText {
    #[inline]
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl From<&str> for CtTokenText {
    #[inline]
    fn from(s: &str) -> Self {
        let bytes = s.as_bytes();
        if bytes.len() <= 23 {
            let mut buf = [0u8; 23];
            buf[..bytes.len()].copy_from_slice(bytes);
            CtTokenText::Inline { len: bytes.len() as u8, buf }
        } else {
            CtTokenText::Heap(Arc::from(s))
        }
    }
}

impl From<String> for CtTokenText {
    #[inline]
    fn from(s: String) -> Self {
        if s.len() <= 23 {
            CtTokenText::from(s.as_str())
        } else {
            CtTokenText::Heap(Arc::from(s))
        }
    }
}

impl PartialEq for CtTokenText {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_str() == other.as_str()
    }
}

impl Eq for CtTokenText {}

impl std::hash::Hash for CtTokenText {
    #[inline]
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.as_str().hash(state);
    }
}

impl std::fmt::Debug for CtTokenText {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(self.as_str(), f)
    }
}

impl std::fmt::Display for CtTokenText {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Unified compile-time `core.syntax.Token` carrying text, lexical kind, spacing, source span,
/// and optional LSP semantic highlight role/modifier.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct CtToken {
    pub kind: CtTokenKind,
    pub text: CtTokenText,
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

/// Shared static empty trivia slice so streams with no comments perform zero allocations.
#[inline]
pub fn empty_trivia() -> Arc<[CtToken]> {
    static EMPTY: std::sync::OnceLock<Arc<[CtToken]>> = std::sync::OnceLock::new();
    EMPTY.get_or_init(|| Arc::from([])).clone()
}

/// Persistent weight-balanced token-tree sequence with O(1) `empty`, O(1) `len`, O(1) `slice` on flat
/// buffers (O(log N) on concats), O(1) amortized `push` / `append`, and O(N) zero-allocation iteration.
#[derive(Clone, Debug)]
pub enum CtTreeSeq {
    Empty,
    Flat {
        buf: Arc<[CtTokenTree]>,
        start: u32,
        len: u32,
    },
    Concat {
        left: Arc<CtTreeSeq>,
        right: Arc<CtTreeSeq>,
        len: u32,
    },
}

const SMALL_LEAF_CAP: usize = 16;

impl CtTreeSeq {
    #[inline]
    pub fn from_vec(v: Vec<CtTokenTree>) -> Self {
        let len = v.len() as u32;
        if len == 0 {
            CtTreeSeq::Empty
        } else {
            CtTreeSeq::Flat { buf: Arc::from(v), start: 0, len }
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            CtTreeSeq::Empty => 0,
            CtTreeSeq::Flat { len, .. } | CtTreeSeq::Concat { len, .. } => *len as usize,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn get(&self, idx: usize) -> Option<&CtTokenTree> {
        match self {
            CtTreeSeq::Empty => None,
            CtTreeSeq::Flat { buf, start, len } => {
                if idx < *len as usize {
                    Some(&buf[*start as usize + idx])
                } else {
                    None
                }
            }
            CtTreeSeq::Concat { left, right, len } => {
                if idx >= *len as usize {
                    return None;
                }
                let llen = left.len();
                if idx < llen {
                    left.get(idx)
                } else {
                    right.get(idx - llen)
                }
            }
        }
    }

    #[inline]
    pub fn first(&self) -> Option<&CtTokenTree> {
        self.get(0)
    }

    #[inline]
    pub fn last(&self) -> Option<&CtTokenTree> {
        let n = self.len();
        if n == 0 { None } else { self.get(n - 1) }
    }

    pub fn for_each(&self, f: &mut impl FnMut(&CtTokenTree)) {
        match self {
            CtTreeSeq::Empty => {}
            CtTreeSeq::Flat { buf, start, len } => {
                let s = *start as usize;
                for tt in &buf[s..s + *len as usize] {
                    f(tt);
                }
            }
            CtTreeSeq::Concat { left, right, .. } => {
                left.for_each(f);
                right.for_each(f);
            }
        }
    }

    pub fn slice(&self, start: usize, end: usize) -> Self {
        let n = self.len();
        let lo = start.min(n);
        let hi = end.min(n).max(lo);
        let slice_len = hi - lo;
        if slice_len == 0 {
            return CtTreeSeq::Empty;
        }
        if lo == 0 && hi == n {
            return self.clone();
        }
        match self {
            CtTreeSeq::Empty => CtTreeSeq::Empty,
            CtTreeSeq::Flat { buf, start: base, .. } => CtTreeSeq::Flat {
                buf: buf.clone(),
                start: *base + lo as u32,
                len: slice_len as u32,
            },
            CtTreeSeq::Concat { left, right, .. } => {
                let llen = left.len();
                if hi <= llen {
                    left.slice(lo, hi)
                } else if lo >= llen {
                    right.slice(lo - llen, hi - llen)
                } else {
                    let l = left.slice(lo, llen);
                    let r = right.slice(0, hi - llen);
                    l.append(&r)
                }
            }
        }
    }

    pub fn push(&self, item: CtTokenTree) -> Self {
        match self {
            CtTreeSeq::Empty => CtTreeSeq::Flat { buf: Arc::from([item]), start: 0, len: 1 },
            CtTreeSeq::Flat { buf, start, len } if (*len as usize) < SMALL_LEAF_CAP => {
                let s = *start as usize;
                let mut v = Vec::with_capacity(*len as usize + 1);
                v.extend_from_slice(&buf[s..s + *len as usize]);
                v.push(item);
                CtTreeSeq::from_vec(v)
            }
            CtTreeSeq::Concat { left, right, len } => {
                if let CtTreeSeq::Flat { len: rlen, .. } = right.as_ref()
                    && (*rlen as usize) < SMALL_LEAF_CAP
                {
                    let next_right = right.push(item);
                    if next_right.len() == SMALL_LEAF_CAP {
                        return left.append(&next_right);
                    }
                    return CtTreeSeq::Concat {
                        left: left.clone(),
                        right: Arc::new(next_right),
                        len: *len + 1,
                    };
                }
                self.append(&CtTreeSeq::Flat { buf: Arc::from([item]), start: 0, len: 1 })
            }
            _ => self.append(&CtTreeSeq::Flat { buf: Arc::from([item]), start: 0, len: 1 }),
        }
    }

    pub fn append(&self, other: &Self) -> Self {
        if self.is_empty() {
            return other.clone();
        }
        if other.is_empty() {
            return self.clone();
        }
        let total = self.len() + other.len();
        if total <= SMALL_LEAF_CAP {
            let mut v = Vec::with_capacity(total);
            self.for_each(&mut |t| v.push(t.clone()));
            other.for_each(&mut |t| v.push(t.clone()));
            return CtTreeSeq::from_vec(v);
        }
        // Binomial-carry merge keeps rope depth <= 2 * log2(N) for O(1) amortized push/append
        // and O(log N) indexing/slicing even under persistent handle retention.
        let mut left = self.clone();
        let mut right = other.clone();
        while let CtTreeSeq::Concat { left: ll, right: lr, .. } = &left {
            if lr.len() > right.len() {
                break;
            }
            let combined_len = lr.len() + right.len();
            let merged = if combined_len <= SMALL_LEAF_CAP * 2 {
                let mut v = Vec::with_capacity(combined_len);
                lr.for_each(&mut |t| v.push(t.clone()));
                right.for_each(&mut |t| v.push(t.clone()));
                CtTreeSeq::from_vec(v)
            } else {
                CtTreeSeq::Concat {
                    left: lr.clone(),
                    right: Arc::new(right),
                    len: combined_len as u32,
                }
            };
            left = (**ll).clone();
            right = merged;
        }
        let len = (left.len() + right.len()) as u32;
        CtTreeSeq::Concat {
            left: Arc::new(left),
            right: Arc::new(right),
            len,
        }
    }
}

impl PartialEq for CtTreeSeq {
    fn eq(&self, other: &Self) -> bool {
        let n = self.len();
        if n != other.len() {
            return false;
        }
        match (self, other) {
            (
                CtTreeSeq::Flat { buf: a, start: sa, len: la },
                CtTreeSeq::Flat { buf: b, start: sb, len: lb },
            ) => a[*sa as usize..*sa as usize + *la as usize] == b[*sb as usize..*sb as usize + *lb as usize],
            _ => (0..n).all(|i| self.get(i) == other.get(i)),
        }
    }
}

impl Eq for CtTreeSeq {}

impl std::hash::Hash for CtTreeSeq {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.len().hash(state);
        self.for_each(&mut |tt| tt.hash(state));
    }
}

/// Compile-time `core.syntax.TokenStream` balanced token sequence with preserved comment trivia and span.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct CtTokenStream {
    pub seq: CtTreeSeq,
    pub trivia: Arc<[CtToken]>,
    pub span: CtTokenSpan,
}

impl CtTokenStream {
    #[inline]
    pub fn from_vecs(trees: Vec<CtTokenTree>, trivia: Vec<CtToken>, span: CtTokenSpan) -> Self {
        Self {
            seq: CtTreeSeq::from_vec(trees),
            trivia: if trivia.is_empty() { empty_trivia() } else { Arc::from(trivia) },
            span,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.seq.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.seq.is_empty()
    }

    #[inline]
    pub fn get(&self, idx: usize) -> Option<&CtTokenTree> {
        self.seq.get(idx)
    }

    #[inline]
    pub fn first(&self) -> Option<&CtTokenTree> {
        self.seq.first()
    }

    #[inline]
    pub fn last(&self) -> Option<&CtTokenTree> {
        self.seq.last()
    }

    #[inline]
    pub fn for_each(&self, f: &mut impl FnMut(&CtTokenTree)) {
        self.seq.for_each(f);
    }

    #[inline]
    pub fn push(&self, item: CtTokenTree) -> Self {
        Self {
            seq: self.seq.push(item),
            trivia: self.trivia.clone(),
            span: self.span,
        }
    }

    pub fn append(&self, other: &Self) -> Self {
        let trivia = if other.trivia.is_empty() {
            self.trivia.clone()
        } else if self.trivia.is_empty() {
            other.trivia.clone()
        } else {
            let mut v = Vec::with_capacity(self.trivia.len() + other.trivia.len());
            v.extend(self.trivia.iter().cloned());
            v.extend(other.trivia.iter().cloned());
            Arc::from(v)
        };
        Self {
            seq: self.seq.append(&other.seq),
            trivia,
            span: self.span,
        }
    }

    #[inline]
    pub fn slice(&self, lo: usize, hi: usize) -> Self {
        Self {
            seq: self.seq.slice(lo, hi),
            trivia: empty_trivia(),
            span: self.span,
        }
    }
}

impl Default for CtTokenStream {
    fn default() -> Self {
        Self {
            seq: CtTreeSeq::Empty,
            trivia: empty_trivia(),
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

/// One parameter slot of a partially-applied compile-time generic constructor
/// (`Vec3 :: Vec(_, 3)`, `Swap :: Pair(B = _, A = _)`, `MapFirst :: Map(i64, ..)`).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum CtPartialSlot {
    /// Parameter slot already bound to a compile-time value.
    Bound(CtValue),
    /// Open hole waiting to be filled by a subsequent call, ordered by `u16` hole position (0, 1, ...).
    Hole(u16),
}

/// A partially-applied compile-time generic constructor (`struct`, `enum`, `union`, `trait`, or type-level `fn`).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct CtPartial {
    pub target: EntityId,
    /// Per-parameter state in `target`'s parameter declaration order.
    pub slots: Box<[CtPartialSlot]>,
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum CtValue {
    Int(i128),
    /// Arbitrary-width compile-time integer wider than 128 bits (e.g. `i256`, `u256`, `i512`).
    WideInt(Arc<dark_lang_dil::builder::IntValue>),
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
    /// (Aggregates are shared: bindings are copied at every fold, and a type's record holds all its members, so copying
    /// the elements made a `#for` over them quadratic.)
    Record(Arc<[(IdentifierId, CtValue)]>),
    /// A path in the compiler's `builtin` module (`builtin.integer.make`), from an import of it.
    Builtin(Box<[IdentifierId]>),
    /// A float (up to 64 bits), by its `f64` bits (so a value can be a key: section 3's cache).
    Float(u64),
    /// A 128-bit IEEE quad float, by its raw 128-bit pattern.
    Float128(u128),
    /// Bytes: a `str` (its UTF-8), a `Slice(u8)`, a `FixedArray(u8, N)`.
    Bytes(Arc<[u8]>),
    /// A tuple's elements, in order.
    Tuple(Arc<[CtValue]>),
    /// A fixed array's or a slice's elements, in order (bytes are `Bytes`).
    Array(Arc<[CtValue]>),
    /// A fixed-width SIMD vector's lanes, in order (`lanes > 1`).
    Vector(Box<[CtValue]>),
    /// A compile-time pointer (`Ptr(T)`): null or pointing into a relocatable [`ConstArena`].
    Ptr(CtPtr),
    /// A variant of an enum with its payload (`.some(3)`): the enum, the variant's place, the payload's values.
    VariantOf { ty: EntityId, index: u32, payload: Arc<[CtValue]> },
    /// A resolved key path (`\Point.y`, `\Writer.write`, `\Option(i32).some`).
    KeyPath(Box<CtKeyPath>),
    /// A compile-time `Code` syntax fragment (`#code { ... }`, `Code.empty()`, or a quoted argument).
    Code(Box<CtCode>),
    /// An interned compile-time identifier (`std.core.syntax.Ident`, from `Member.ident`, `Variant.ident`, `Param.ident`).
    Ident(IdentifierId),
    /// An opaque compile-time declaration handle (`std.core.meta.Decl`, `Header`, `Sized`).
    Decl(EntityId),
    /// An opaque compile-time struct-field / enum-variant handle (`std.core.meta.MemberDecl`).
    MemberDecl { owner: EntityId, index: u32 },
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
    /// A concrete value-closure (`some fn(...) -> ...`), carrying its `Type::SomeFn` [`TypeId`] and captured field values.
    SomeFn { ty: TypeId, env: Arc<[CtValue]> },
    /// Raw storage bytes of a compile-time `union` value, carrying its nominal [`TypeId`].
    Union { ty: TypeId, bytes: Arc<[u8]> },
    /// A partially-applied compile-time generic constructor (`Vec3 :: Vec(_, 3)`).
    Partial(Box<CtPartial>),
}

impl CtValue {
    /// A float's value.
    pub fn float(f: f64) -> CtValue {
        CtValue::Float(f.to_bits())
    }

    /// Zero-copy UTF-8 `&str` view of `Bytes` (avoids allocating a `String`).
    #[inline]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            CtValue::Bytes(b) => std::str::from_utf8(b).ok(),
            _ => None,
        }
    }

    /// The text of `Bytes` (a `str`), lossily.
    pub fn text(&self) -> Option<String> {
        match self {
            CtValue::Bytes(b) => Some(String::from_utf8_lossy(b).into_owned()),
            _ => None,
        }
    }
}
