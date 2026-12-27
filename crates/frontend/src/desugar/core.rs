//! The core (frontend-arch.md section 10): a function's checked body with the sugar taken out, what lowering reads. Every
//! node has its type (maybe open in a generic body: lowering makes it concrete per instance) and the source node it came
//! from (for locations); every call names its function. What is gone: names (locals are numbered), operators (calls),
//! `if`/`else if` chains (nested `If`), `&&`/`||` (`If`s), `match` and `is` (tests of tags and payloads in a `Scope`),
//! `for` over a range (a `Counted` loop with its bounds), string literals (a call of the type's `fromString` with the
//! bytes), `#run` and constants (their values), compound assignment (`x = x + v`), `defer` (its statements at each exit).

use std::sync::Arc;

use dark_lang_common::value_store::IdentifierId;

use crate::comptime::expansion::ExpansionRange;
use crate::comptime::value::{CtKeyPath, CtValue};
use crate::ids::{EntityId, FileId, TypeId};
use crate::syntax::NodeId;

/// A node of a function's core.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct CoreId(pub u32);

/// A local of a function's core.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct LocalId(pub u32);

/// A loop or a labeled block of a function's core: what a `break` or `continue` leaves.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct LoopId(pub u32);

/// Contiguous slice range `(start, len)` into one of [`Body`]'s flat pools (`args`, `items`, `fields`),
/// eliminating per-node heap `Box<[T]>` allocations during parallel desugaring.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct CoreRange {
    pub start: u32,
    pub len: u32,
}

impl CoreRange {
    pub const EMPTY: CoreRange = CoreRange { start: 0, len: 0 };

    #[inline(always)]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub const fn as_usize_range(self) -> std::ops::Range<usize> {
        self.start as usize..(self.start as usize + self.len as usize)
    }
}

/// A captured outer variable inside a lambda-lifted [`ClosureBody`].
#[derive(Clone, Copy, Debug)]
pub struct ClosureCapture {
    /// Local slot inside the closure's [`Body`] populated from the env struct in the prologue.
    pub local: LocalId,
    /// Captured value's Dark type (when `by_ref`, the env slot stores `Ptr(ty)` and `local` is a ref-local).
    pub ty: TypeId,
    /// True when captured by pointer (non-`move` capture of an outer local / `inout` param).
    pub by_ref: bool,
}

/// A lambda-lifted closure body owned by an enclosing [`Body`].
pub struct ClosureBody {
    pub at: NodeId,
    /// Explicit / positional closure parameter types (does NOT include the leading `%env: !llvm.ptr`).
    pub params: Box<[TypeId]>,
    /// Parameter passing modes matching `params` (`Mode::InOut`/`Mode::Out` force `!llvm.ptr` ABI).
    pub param_modes: Box<[crate::types::header::Mode]>,
    pub result: TypeId,
    pub captures: Box<[ClosureCapture]>,
    /// Written `move { .. }`, or with a `[move x]` capture: it owns what it captures, and may leave the function.
    pub owned: bool,
    /// True when the closure may escape its defining function (returned, stored in a struct/global,
    /// or passed to a `move` parameter). Non-escaping closures keep their env on the stack.
    pub escapes: bool,
    /// True when the closure body moves at least one by-value capture out (one-shot consuming closure):
    /// the body owns and drops any unmoved captures on call, and swaps the env's drop hook so `drop_glue`
    /// only frees the heap env without re-dropping moved captures.
    pub consumes_captures: bool,
    /// True when this non-escaping closure is called exactly once on every path: its by-value captures
    /// are dropped at last use inside its body, so the closure value itself needs no drop hook.
    pub called_once: bool,
    /// True when lowered for a thin function pointer (`fn.thin(...)`): emits no `%env` parameter and no captures.
    pub is_thin: bool,
    /// True when its type is a `@contextless fn(...)`: it is given no context.
    pub contextless: bool,
    /// True for compiler-outlined `#for` helper functions: emits `inlinehint` instead of forced `inline`
    /// so DIL stays compact and LLVM decides when to inline during AOT.
    pub inline_hint: bool,
    /// Optional cross-monomorphization deduplication key for outlined `#for` helpers whose body is
    /// completely concrete (independent of the enclosing function's generic parameters).
    pub(crate) outline_key: Option<Arc<super::outline::OutlineKey>>,
    pub body: Body,
}

/// How one parameter column of an [`OutlinedLoop`] is supplied at each iteration.
#[derive(Clone, Debug)]
pub enum OutlinedCol {
    /// Loop-invariant argument (same `Arg` passed on every iteration).
    Invariant(Arg),
    /// Per-iteration field byte offset relative to a base struct/pointer (`root`).
    /// When `is_deref` is true, `root` is a `Ptr(root_ty)`; otherwise `root` is a place of `root_ty`.
    FieldOffset {
        root: OutlinedRoot,
        root_ty: TypeId,
        is_deref: bool,
        by_ref: bool,
        fields: Box<[IdentifierId]>,
    },
    /// Per-iteration compile-time constant node (`Kind::Bytes` or `Kind::Const`), serialized into
    /// a deduplicated `.rodata` global whose pointer is stored in the table row.
    ConstNodes(Box<[CoreId]>),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OutlinedRoot {
    Local(LocalId),
    Param(u16),
}

/// Early-return behavior for an [`OutlinedLoop`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OutlinedReturn {
    None,
    Void,
    Valued { local: LocalId, ty: TypeId },
}

/// Compact table-driven runtime loop replacing a span of outlined `#for` iterations.
/// Stores per-iteration field byte offsets and constant pointers in one `.rodata` table and
/// iterates `0..len` in exact declaration order, dispatching to the `closures` group helpers.
#[derive(Clone, Debug)]
pub struct OutlinedLoop {
    /// Number of iterations.
    pub len: u32,
    /// Distinct outlined helper `Body.closures[idx]` indices referenced by this loop.
    pub closures: Box<[u32]>,
    /// Per-iteration group index `0..closures.len()` (empty when `closures.len() == 1`).
    pub row_groups: Box<[u16]>,
    /// Parameter columns in exact helper parameter order (excluding any trailing `Mode::Out` return param).
    pub cols: Box<[OutlinedCol]>,
    /// Early-return handling when a helper returns `true`.
    pub ret: OutlinedReturn,
}

/// Desugared `#code { ... #insert(expr) ... }` quote for comptime DIL VM execution.
pub struct CtQuoteData {
    pub file: FileId,
    pub body: NodeId,
    /// Top-level `#insert(expr)` splices: `(insert_cst_node, expr_core_id, expr_ty)`.
    pub splices: Box<[(NodeId, CoreId, TypeId)]>,
}

/// Desugared `#tokens { ... #insert(expr) ... }` quote for comptime DIL VM execution.
pub struct CtTokenQuoteData {
    pub file: FileId,
    pub node: NodeId,
    /// Direct `#insert(expr)` splices in source order: `(expr_core_id, expr_ty)`.
    pub splices: Box<[(CoreId, TypeId)]>,
}

/// Desugared interpolated string `f"prefix {expr} suffix"` for comptime DIL VM execution.
pub struct CtInterpData {
    pub file: FileId,
    pub node: NodeId,
    /// Desugared placeholder expressions in order: `(expr_core_id, expr_ty)`.
    pub args: Box<[(CoreId, TypeId)]>,
}

/// Optimization and execution hints extracted from a loop's `with .{ ... }` options struct.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoopHints {
    pub unroll: Option<u32>,
    pub vectorize: Option<u32>,
    pub deterministic: bool,
}

impl LoopHints {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.unroll.is_none() && self.vectorize.is_none() && !self.deterministic
    }
}

/// Associative reduction combiner for `for.reduce { target op= expr }` inside `for.parallel`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReduceOp {
    Add,
    Mul,
    BitAnd,
    BitOr,
    BitXor,
}

/// One counted axis of a `for.parallel` loop.
#[derive(Clone, Debug)]
pub struct ParallelAxis {
    pub var: LocalId,
    pub start: CoreId,
    pub end: CoreId,
    pub step: i128,
    pub inclusive: bool,
}

/// One reduced outer variable inside a `for.parallel` loop.
#[derive(Clone, Debug)]
pub struct ParallelReduction {
    pub target: LocalId,
    pub ty: TypeId,
    pub op: ReduceOp,
    pub contrib_local: LocalId,
}

/// Desugared `for.parallel` loop with optional reductions, thread-private body locals, and hints.
#[derive(Clone, Debug)]
pub struct ParallelLoop {
    pub axes: Box<[ParallelAxis]>,
    pub reductions: Box<[ParallelReduction]>,
    pub body_locals: Box<[LocalId]>,
    pub body: CoreId,
    pub hints: LoopHints,
}

/// A function's core body.
pub struct Body {
    pub file: FileId,
    pub nodes: Vec<Node>,
    pub locals: Vec<Local>,
    /// Flat pool of call arguments indexed by [`CoreRange`].
    pub args: Vec<Arg>,
    /// Flat pool of statement/field/tuple/payload `CoreId` lists indexed by [`CoreRange`].
    pub items: Vec<CoreId>,
    /// Flat pool of `Place` field projection chains indexed by [`CoreRange`].
    pub fields: Vec<IdentifierId>,
    /// Sparse sorted expansion-file ranges for core nodes emitted from `Code` expansions (empty for normal bodies).
    pub exp_locs: Vec<(CoreId, ExpansionRange)>,
    /// Lambda-lifted closures defined inside this body, indexed by [`Kind::MakeClosure`].
    pub closures: Vec<ClosureBody>,
    /// Compile-time `#code { ... }` quotes, indexed by [`Kind::CtQuote`].
    pub ct_quotes: Vec<CtQuoteData>,
    /// Compile-time `#tokens { ... }` quotes, indexed by [`Kind::CtTokens`].
    pub ct_token_quotes: Vec<CtTokenQuoteData>,
    /// Compile-time interpolated strings `f"..."`, indexed by [`Kind::CtInterp`].
    pub ct_interps: Vec<CtInterpData>,
    /// Compile-time values of `Arg::Const { pre: Some(i), .. }` arguments (`const_args[i]`).
    pub const_args: Vec<CtValue>,
    /// Local compile-time constants declared in this body: `(name, value_node, ty)`.
    pub local_consts: Box<[(IdentifierId, NodeId, TypeId)]>,
    /// The `post` clauses: the local `result` names, and the check, run wherever the function returns.
    pub posts: Box<[(LocalId, CoreId)]>,
    /// The statements that make up the `pre`: the clauses, then the leading asserts that count as one, with their marks.
    /// A verified caller proves them from a copy (`lower`).
    pub contract: Box<[CoreId]>,
    /// The bindings of the `old` values its `post`s read.
    pub olds: Box<[CoreId]>,
    /// What `decreases` names: never run, only proved smaller at each recursive call.
    /// (with whether it is `increases`, and its `to`)
    pub measure: Option<(CoreId, Option<CoreId>, bool)>,
    /// Sparse loop optimization hints (`with .{ unroll = ..., vectorize = ... }`) keyed by `CoreId`.
    pub loop_hints: Box<[(CoreId, LoopHints)]>,
    /// Sparse call-site `@tailcall` annotations keyed by `CoreId`.
    pub call_tailcalls: Box<[(CoreId, crate::types::header::TailCallMode)]>,
    /// The body: a `Block` that returns with `Return`, or a `Return` of the value (an expression body, a computed one).
    pub root: CoreId,
    /// What the body owns, for the check's lowering only (`moved_reads`): empty otherwise.
    pub owned: Box<[(DropTarget, TypeId)]>,
    /// The generic parameters the bounds make `Copy`.
    pub copies: Box<[(crate::ids::EntityId, u16)]>,
}

impl Body {
    /// Returns the loop hints attached to `id`, if any.
    #[inline]
    pub fn loop_hint(&self, id: CoreId) -> Option<LoopHints> {
        self.loop_hints.iter().find(|&&(k, _)| k == id).map(|&(_, h)| h)
    }

    /// Returns the call-site `@tailcall` policy attached to `id`, if any.
    #[inline]
    pub fn call_tailcall(&self, id: CoreId) -> crate::types::header::TailCallMode {
        self.call_tailcalls
            .iter()
            .find(|&&(k, _)| k == id)
            .map(|&(_, m)| m)
            .unwrap_or_default()
    }

    /// Returns the expansion-file range for `id` if it was emitted from a `Code` expansion.
    #[inline]
    pub fn exp_loc(&self, id: CoreId) -> Option<ExpansionRange> {
        if self.exp_locs.is_empty() {
            return None;
        }
        self.exp_locs
            .binary_search_by_key(&id.0, |&(k, _)| k.0)
            .ok()
            .map(|i| self.exp_locs[i].1)
    }
    /// A copy of the node `id`, so that another can be written in its place.
    pub(super) fn move_node(&mut self, id: CoreId) -> CoreId {
        let (ty, at) = (self.node(id).ty, self.node(id).at);
        let exp = self.exp_loc(id);
        let kind = std::mem::replace(&mut self.nodes[id.0 as usize].kind, Kind::Unit);
        let moved = CoreId(self.nodes.len() as u32);
        self.nodes.push(Node { kind, ty, at });
        if let Some(range) = exp {
            // (sorted by id, and `moved` is the newest)
            self.exp_locs.push((moved, range));
        }
        moved
    }
    #[inline]
    pub fn node(&self, id: CoreId) -> &Node {
        &self.nodes[id.0 as usize]
    }

    #[inline]
    pub fn local(&self, id: LocalId) -> &Local {
        &self.locals[id.0 as usize]
    }

    #[inline]
    pub fn args(&self, range: CoreRange) -> &[Arg] {
        &self.args[range.as_usize_range()]
    }

    #[inline]
    pub fn items(&self, range: CoreRange) -> &[CoreId] {
        &self.items[range.as_usize_range()]
    }

    #[inline]
    pub fn fields(&self, range: CoreRange) -> &[IdentifierId] {
        &self.fields[range.as_usize_range()]
    }
}

pub struct Local {
    pub ty: TypeId,
    /// Assigned after it is declared (`x = v`, `x += v`, a pattern's binding, passed `inout`): it lives in a slot, not one
    /// SSA value.
    pub assigned: bool,
    /// Where it is declared.
    pub at: NodeId,
    /// Source identifier for user-declared locals (used to name IR slots/values for debugging).
    pub name: Option<IdentifierId>,
}

pub struct Node {
    pub kind: Kind,
    /// Its type: `()` for a statement.
    pub ty: TypeId,
    /// The source node it came from.
    pub at: NodeId,
}

/// A call's argument, in the parameters' order.
#[derive(Clone, Copy, Debug)]
pub enum Arg {
    Value(CoreId),
    /// An `inout` argument: the place itself (the callee reads and writes it).
    Place(Place),
    /// `$U: type`: the type written there, folded per instance.
    Type(NodeId),
    /// A type argument the body names by a constant of its own (`F :: m.ty()`): the type, which its text can't be read
    /// for again once the body is one instance's and one `#for` turn's.
    KnownType(TypeId),
    /// `$n: usize` / `$e: E` / `$$n: usize`: compile-time value argument folded per instance into `const_binders`.
    /// `file` is where `node` is written: a call spliced from a `#code` quote has its arguments in the quote's file, not the
    /// body's.
    ///
    /// `pre` is an index into `Body.const_args` when the desugarer already has the value (an `#insert(..)` of a compile-time
    /// value, which no fold of `node` could read: its value is the quote's splice), else the argument is folded from `node`.
    Const { file: FileId, node: NodeId, ty: TypeId, pre: Option<u32> },
    /// Omitted `$` / `$$` compile-time parameter whose default expression (or default type) is folded per instance.
    DefaultConst(u16),
    /// Synthesized compile-time mode binder (`MODE_BINDERS + slot`) bound to an `Access` variant (`0 = .in`, `1 = .inout`, `2 = .move`).
    ModeBind { binder: u16, access: u8 },
    /// Synthesized compile-time mode binder forwarded from the enclosing mode-polymorphic function's binder (`MODE_BINDERS + caller_slot`).
    ModeForward { binder: u16, caller_binder: u16 },
}

/// Target of an automatic `@drop` destructor or move-tracking flag (`Kind::Drop` / `Kind::MarkMoved`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DropTarget {
    Local(LocalId),
    Param(u16),
}

/// A place assigned to: a local or a parameter, then fields (`p.x.y`).
#[derive(Clone, Copy, Debug)]
pub struct Place {
    pub root: Root,
    pub fields: CoreRange,
    /// The root's type.
    pub ty: TypeId,
}

/// Reference to a mutable `@static` or `@threadLocal` global variable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GlobalRef {
    /// Module-level `@static` / `@threadLocal` entity (`EntityKind::Variable`).
    Entity(EntityId),
    /// Function-local `@static` / `@threadLocal` declared at CST node `node` in `file`.
    Local { file: FileId, node: NodeId },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Root {
    Local(LocalId),
    /// An `inout` or `out` parameter (a pointer slot the caller passed).
    Param(u16),
    /// A `@static` or `@threadLocal` global variable.
    Global(GlobalRef),
    /// A place computed by an expression: an `-> inout T` call (`m[r, c]`, `s.writer()`),
    /// a pointer dereference (`p.*`), or raw array element indexing (`self.raw[i]`).
    Expr(CoreId),
}

/// What a `Compare` tests (integers by their signedness, `bool`s as integers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cmp {
    Eq,
    Le,
    Ge,
}

/// Where a concrete value coerced into a dynamic container (`FromDyn` / `FromDynOwned`) lives.
#[derive(Clone, Copy, Debug)]
pub enum DynSource {
    /// A borrowable place (local or `inout` param, optionally projected to fields): passes its direct address.
    Place(Place),
    /// A temporary rvalue (or moved value for `FromDynOwned`).
    Value(CoreId),
}

/// A compile-time token-range location attached to a lowered `cf.assert` / `cf.panic` label.
#[derive(Clone, Copy, Debug)]
pub struct CtSpanLoc {
    pub file: FileId,
    pub start: dark_lang_common::lexer::token_buffer::TokenIndex,
    pub end: dark_lang_common::lexer::token_buffer::TokenIndex,
}

/// One diagnostic label attached to `builtin.assert(..., labels = [...])`.
#[derive(Clone, Debug)]
pub enum AssertLabel {
    /// `Label.value(loc, prefix, val)` — underlines `loc` and formats `val` on the cold trap path.
    Value { loc: CtSpanLoc, prefix: Arc<str>, val: CoreId },
    /// `Label.{ at = loc, text = "..." }` — underlines `loc` with plain text.
    Text { loc: CtSpanLoc, text: Arc<str> },
}

/// Compile-time `type` builtin operation lowered to a zero-FFI DIL VM host call (`@__ct_*`) in comptime VM mode.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum CtBuiltinOp {
    IntIs,
    IntBase,
    IntMake,
    FloatIs,
    FloatMake,
    MaskIs,
    MaskMake,
    IndexMake,
    ArrayMake,
    PtrMake,
    MemrefMake,
    NeverMake,
}

impl CtBuiltinOp {
    pub const fn host_symbol(self) -> &'static str {
        match self {
            CtBuiltinOp::IntIs => "__ct_int_is",
            CtBuiltinOp::IntBase => "__ct_int_base",
            CtBuiltinOp::IntMake => "__ct_int_make",
            CtBuiltinOp::FloatIs => "__ct_float_is",
            CtBuiltinOp::FloatMake => "__ct_float_make",
            CtBuiltinOp::MaskIs => "__ct_mask_is",
            CtBuiltinOp::MaskMake => "__ct_mask_make",
            CtBuiltinOp::IndexMake => "__ct_index_make",
            CtBuiltinOp::ArrayMake => "__ct_array_make",
            CtBuiltinOp::PtrMake => "__ct_ptr_make",
            CtBuiltinOp::MemrefMake => "__ct_memref_make",
            CtBuiltinOp::NeverMake => "__ct_never_make",
        }
    }
}

/// A binary arithmetic/bitwise/comparison operator on a generic `Type::Param`, lowered to DIL's
/// `gen` dialect (`gen.add`, `gen.lt`, etc.) when the enclosing function is lowered generically.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GenOp {
    Add,
    Sub,
    Mul,
    /// `+` (overflow-checked on integers, exact `gen.add` on floats).
    CheckedAdd,
    /// `-` (overflow-checked on integers, exact `gen.sub` on floats).
    CheckedSub,
    /// `*` (overflow-checked on integers, exact `gen.mul` on floats).
    CheckedMul,
    And,
    Or,
    Xor,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Clone, Debug)]
pub enum Kind {
    /// `()`: no run-time value.
    Unit,
    Int(i128),
    /// An arbitrary-precision integer literal outside `i128` (`u128::MAX`, 256/1024-bit literals).
    BigInt(NodeId),
    /// A float literal, read at its concrete format (one rounding).
    Real(NodeId),
    Bool(bool),
    /// A value known at compile time, written by its type (`#run`, a constant, a variant with no payload).
    Const(CtValue),
    /// An expression known at compile time per instance (`intSpec(a.Type).bits`): folded with the instance's bindings.
    Fold { file: FileId, node: NodeId },
    /// `PartialEq(T)` where a `bool` is wanted: whether `T` satisfies the trait, answered per instance.
    TraitHolds { file: FileId, node: NodeId },
    /// Compile-time `type == type` or `type != type` comparison (lowers to `arith.cmpi` on `i64` in comptime VM mode).
    TypeCmp { lhs: CoreId, rhs: CoreId, eq: bool },
    /// Compile-time `builtin.{integer,float,mask,index,array,ptr,memref,never}.*` call lowered to `@__ct_*` host call.
    CtBuiltin { op: CtBuiltinOp, args: CoreRange },
    /// Compile-time `#code { ... }` quote (`Body.ct_quotes[idx]`) lowered to a zero-FFI host call in comptime VM mode.
    CtQuote(u32),
    /// Compile-time `#tokens { ... }` quote (`Body.ct_token_quotes[idx]`) lowered to a cached handle or zero-FFI host call in comptime VM mode.
    CtTokens(u32),
    /// Compile-time interpolated string `f"..."` (`Body.ct_interps[idx]`) lowered to a zero-FFI host call in comptime VM mode.
    CtInterp(u32),
    /// Bytes as a `Slice(u8)`: a read-only global.
    Bytes(Arc<[u8]>),
    Local(LocalId),
    Param(u16),
    Global(GlobalRef),
    /// The function `f` called with `args`; its instance comes from the arguments' types and `Arg::Type`s.
    Call { f: EntityId, args: CoreRange },
    /// A struct of its fields in declaration order (a `()` field is a `Unit`).
    Struct(CoreRange),
    /// A union initialized via a single field `field = value` (stored at byte offset 0 of the union storage).
    Union { field: IdentifierId, value: CoreId },
    Tuple(CoreRange),
    Array(CoreRange),
    /// Extracts element `index` from a `FixedArray(T, N)` (e.g. unpacking a `...arr` spread).
    ArrayElem { base: CoreId, index: u64 },
    /// Indexes a raw inline array (`builtin.array.make(T, N)`) by a runtime or constant integer index.
    ArrayIndex { base: CoreId, index: CoreId },
    /// Builds a `Slice(elem_ty)` view over a stack-allocated `FixedArray(elem_ty, len)` (or an empty slice when `array` is `None`).
    SliceFromArray { array: Option<CoreId>, elem_ty: TypeId, len: u64 },
    /// Concatenates scalar `elem_ty` items and dynamic `Slice(elem_ty)` spreads into a stack-allocated `Slice(elem_ty)`.
    VariadicSliceConcat { parts: CoreRange, elem_ty: TypeId },
    Field { base: CoreId, name: IdentifierId },
    /// `p.*`: dereferences a `Ptr(T)` (reads via `llvm.load` as a value, or yields `p` directly as a place).
    Deref(CoreId),
    /// Internal address-of a place expression (`!llvm.ptr`), used to evaluate `Root::Expr` once in compound assignments.
    AddrOf(CoreId),
    /// A tuple's element by its place.
    Element { base: CoreId, index: u32 },
    /// The enum's variant `index` with its payload's values (the node's type is the enum).
    Variant { index: u32, payload: CoreRange },
    /// Whether `value` (an enum) is its variant `index`.
    Is { value: CoreId, index: u32 },
    /// The payload's value `field` of `value`, which is its variant `index` (tested first).
    Payload { value: CoreId, index: u32, field: u32 },
    /// `a == b`, `a <= b`, `a >= b` of integers or `bool`s (a pattern's literal or range).
    Compare { op: Cmp, a: CoreId, b: CoreId },
    /// Deferred operator on a generic `Type::Param` lowered to DIL's `gen` dialect.
    GenOp { op: GenOp, lhs: CoreId, rhs: CoreId },
    Not(CoreId),
    /// A key path lowered to its runtime `usize` byte offset (or variant index for `CasePath`).
    KeyPathOffset(Box<CtKeyPath>),
    /// A key path lowered to its `core.reflection.Member` metadata record.
    KeyPathInfo(Box<CtKeyPath>),
    /// Runtime key-path read `base[kp]` via byte-offset pointer load.
    KeyPathGet { base: CoreId, kp: CoreId },
    /// Runtime key-path write `place[kp] = value` via byte-offset pointer store.
    KeyPathSet { place: Place, kp: CoreId, value: CoreId },
    /// Dynamic coercion of a concrete value into a container conforming to `FromDyn(Tr)` / `FromDynOwned(Tr)`.
    MakeDyn { source: DynSource, concrete: TypeId, trait_entity: EntityId, owned: bool },
    /// Covariant trait upcast from a `DynDispatch(Sub)` container to borrowed `Dyn(Super)`.
    DynUpcast { source: CoreId, sub_trait: EntityId, super_trait: EntityId, slot: u32 },
    /// Virtual method dispatch through a container conforming to `DynDispatch(Tr)`.
    /// `outs` has a bit for each `out` argument.
    DynCall { receiver: CoreId, trait_entity: EntityId, slot: u32, args: CoreRange, outs: u64 },
    /// Virtual field read through a container conforming to `DynDispatch(Tr)`.
    DynField { receiver: CoreId, trait_entity: EntityId, slot: u32 },
    /// Indirect call through a function-typed value (`self.writeFn(data, n)` or `f(x)`).
    IndirectCall { callee: CoreId, args: CoreRange },
    /// Builds a closure fat value `{ fn_ptr, env_ptr }` for `Body.closures[closure]` with captured env args.
    MakeClosure { closure: u32, captures: CoreRange },
    /// Direct call to a thin sibling [`ClosureBody`] (e.g. a compiler-outlined `#for` step helper).
    CallClosure { closure: u32, args: CoreRange },
    /// Table-driven runtime loop over `.rodata` field byte offsets and constant pointers calling outlined `#for` helpers.
    OutlinedLoop(Box<OutlinedLoop>),
    /// `w.vtable()` on `Witness(T, Tr)` -> `Ptr(VTable(Tr))`.
    WitnessVTable { concrete: TypeId, trait_ty: TypeId },
    /// `w.method(\.m)` on `Witness(T, Tr)` -> erased thunk `fn(Ptr(u8), ...) -> R`.
    WitnessMethod { concrete: TypeId, trait_ty: TypeId, name: IdentifierId },
    /// `w.fieldOffset(\.f)` on `Witness(T, Tr)` -> compile-time `usize` byte offset.
    WitnessFieldOffset { concrete: TypeId, trait_ty: TypeId, name: IdentifierId },
    /// `w.size()` / `w.align()` on `Witness(T, Tr)` -> compile-time `usize`.
    WitnessLayout { concrete: TypeId, align: bool },
    /// `vtable.size()` (0) / `vtable.align()` (1) / `vtable.info()` (2) on `Ptr(VTable(Tr))`.
    VTableMeta { vtable: CoreId, slot: u32 },
    /// `Any.dropThunk(T, $drop)` -> thin `fn.thin(Ptr(u8)) -> ()` pointer invoking the `MemberPath` consuming method.
    MemberDropThunk { drop_node: NodeId },
    /// `mem.dropFn(T)` or `Witness.dropFn`: the drop code of the type (`ty_node` or `target_ty`), or `.none`.
    DropFn { ty_node: Option<NodeId>, target_ty: TypeId },
    /// `#ir(%x = v, !T = type) -> R { IR }` (the form node): the values and the types it binds.
    Ir {
        /// The file `form` and the type and attribute nodes are in: not the function's when a quote brought them.
        file: FileId,
        form: NodeId,
        values: Box<[(IdentifierId, CoreId)]>,
        types: Box<[(IdentifierId, NodeId)]>,
        /// `#a = constant`: the node to fold at the instance, and its type.
        attrs: Box<[(IdentifierId, NodeId, TypeId)]>,
        /// `..set`: each set of attributes given to the ops that take them.
        spreads: Box<[(NodeId, TypeId)]>,
        /// `#ir.strict`: nothing from the build.
        strict: bool,
    },
    /// Statements in order, then the value (none: `()`).
    Block { stmts: CoreRange, value: Option<CoreId> },
    /// A block `break` can leave with a value (`l@ { }`, a `match`): its value is the `break`s'.
    Scope { id: LoopId, body: CoreId },
    Let { local: LocalId, value: CoreId },
    Assign { place: Place, value: CoreId },
    /// `if c { } else { }`: an `else if` is an `If` in the `else`.
    If { cond: CoreId, then: CoreId, otherwise: Option<CoreId> },
    /// `while c { }`, `for { }` (no condition).
    While { id: LoopId, cond: Option<CoreId>, body: CoreId, exits: bool },
    /// `for v in start..end` (`..=`: `inclusive`), counting by `step`: the bounds are read once, before the loop.
    Counted { id: LoopId, var: LocalId, start: CoreId, end: CoreId, step: i128, inclusive: bool, body: CoreId, exits: bool },
    /// `for.parallel` loop lowered to `scf.parallel` + optional `scf.reduce`.
    Parallel(Box<ParallelLoop>),
    Break { to: LoopId, value: Option<CoreId> },
    Continue(LoopId),
    /// Around the leading asserts of a function to be proved: they count as its `pre`, so `verify-contracts` takes what is
    /// between as given. `unchecked`: this build leaves those asserts out. `owed`: around the `pre` of a callee spliced
    /// into its caller instead, which the caller has to prove.
    Lifting { begin: bool, unchecked: bool, owed: bool },
    /// `builtin.assert(cond, msg, loc = ..., labels = [...])` — traps when `cond` is false (`cf.assert`).
    Assert {
        cond: CoreId,
        msg: Option<CoreId>,
        loc: Option<CtSpanLoc>,
        labels: Box<[AssertLabel]>,
        /// The op of a `pre` or `post` clause (`contract.requires`, `contract.ensures`); `None` for an `assert` the code writes.
        clause: Option<&'static str>,
        /// An `assert` this build leaves out: `strip-checks` takes it out after the proofs.
        stripped: bool,
    },
    /// `builtin.panic(msg)` — unconditional trap with `msg` (`cf.panic`).
    Panic { msg: Option<CoreId> },
    /// `builtin.integer.assume(Self, x)`: debug-checks the `Type::Within` range when `safetyChecks` is enabled,
    /// and emits `arith.assume_range` for LLVM/VM.
    IntAssume(CoreId),
    /// `builtin.integer.baseValue(self)`: zero-cost unwrap of `T within lo..=hi` to `Base(T)`.
    IntBase(CoreId),
    /// `builtin.integer.holds(Self, x)`: runtime `bool` test of whether `x` is within `ty_node`'s range.
    IntHolds { ty_node: NodeId, val: CoreId },
    /// Flat `T.Info.*` / `T.Info.flags.*` field read (folded statically via `TypeSummary`, or dispatched via host in VM).
    TypeInfoField { ty_node: NodeId, ty_expr: Option<CoreId>, field: IdentifierId },
    /// Static `.rodata` `TypeInfo` descriptor for `ty_node` (or concrete `target_ty` when `ty_node` is `None`).
    TypeInfo { ty_node: Option<NodeId>, target_ty: TypeId },
    /// Runs automatic `@drop` / recursive drop glue on `target` if its drop flag is still live (no-op when `!needs_drop(ty)`).
    Drop { target: DropTarget, ty: TypeId },
    /// Move-aware deferred explicit drop (`defer x.deinit(...)` / `defer tx.rollback()`):
    /// runs `body` only if `target`'s drop flag is still live, clearing the flag first.
    IfAlive { target: DropTarget, body: CoreId },
    /// Clears `target`'s drop flag after ownership transfer (no-op when `!needs_drop(ty)`).
    MarkMoved(DropTarget),
    /// The local is declared without a value: not to be read before it is given one. Only the check's lowering
    /// (`moved_reads`) writes it.
    Undefined(LocalId),
    Return(Option<CoreId>),
    /// `yield v`: suspends a `-> Coroutine(Y)` function and yields `v` to its caller.
    Yield(Option<CoreId>),
    /// Not reached (after an exhaustive `match`'s arms).
    Unreachable,
}
