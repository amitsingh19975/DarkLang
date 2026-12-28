//! The checker (frontend-arch.md section 5): a function's body walked once in node order (post-order, so a node's
//! children come before it) with a cursor, its answers in the file's side tables. A node that needs another unit's
//! stage is deferred on that key, and its parent on it in turn; the task waits, and a resume revisits only the
//! deferred nodes, in id order. Nothing recurses.
//!
//! An untyped literal is soft: its parent gives it the type it expects (a parameter's, a local's written type, the
//! result's), or the library's default (`@compiler(Literal.default.int)`). A name is resolved by the node that reads
//! it: a local by its scope (decided by the parser, `Tree::local`), else the module's names.

mod call;
mod closure;
mod code;
mod control;
pub(crate) mod data;
mod dyn_;
mod expr;
mod generic;
mod infer;
mod keypath;
pub(crate) mod modes;
mod moved;
pub(crate) mod place;
mod returns;
mod ordering;
mod overload;
mod pattern;
mod record;
pub mod report;
pub mod side;

use data::DEREF_STEPS;

use dark_lang_adt::map::FastMap;
use dark_lang_common::index::Index;
use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_common::value_store::IdentifierId;
use smallvec::SmallVec;

use self::side::{NodeState, Side};
use crate::comptime::fold::{Folder, Problem as FoldProblem};
use crate::comptime::value::CtValue;
use crate::ids::{EntityId, FileId, TypeId};
use crate::session::Session;
use crate::syntax::forms::BuiltinForm;
use crate::syntax::{NodeId, NodeKind as K, Tokens, Tree};
use crate::types::header::{FnHeader, Header};
use crate::types::ty::Type;
use crate::units::{EntityStage, FileStage, Key, Stages, UnitId};

/// What visiting a node gives.
#[derive(Debug)]
pub enum Visit {
    Done(TypeId),
    Soft,
    Wait(Key),
    /// A child, or a local it reads, is deferred: deferred too, with no key of its own.
    Blocked,
    /// Reported (or something it reads was): poisoned.
    Error,
}

/// A value as its reader sees it: a type, or a literal to finish (the type it is given decides it).
#[derive(Clone, Copy, Debug)]
pub enum Val {
    Typed(TypeId),
    Int(i128),
    /// An arbitrary-precision integer literal outside `i128` (`u128::MAX`, 256/1024-bit literals): its `Int` or `-Int` node.
    BigInt(NodeId),
    /// `.red`: a variant of the enum it is given.
    Member(IdentifierId),
    /// `.{ x = 1 }`: a value of the struct it is given (the `ImplicitStruct` node).
    Struct(NodeId),
    /// `\.name`, `\.a.b`: a root-inferred key path finished once its reader supplies `Root`.
    KeyPath(NodeId),
    /// `.circle(r)`: a variant with its payload, of the enum it is given (the `Call` node).
    Variant(NodeId),
    /// `{ |a, b| ... }`, `{ $0 + 1 }`, `move { ... }`, or `fn(p) = ...` waiting on expected parameter types.
    Closure(NodeId),
    /// A plain `{ ... }` value block (no `$0`/`$1`): fits a 0-arg `fn() -> R` as a shorthand closure,
    /// or evaluates as an eager block expression anywhere else.
    Block(NodeId),
    /// `1.5`: a value of the float type it is given (the `Real` node).
    Real(NodeId),
    /// `'a'`: a Unicode scalar literal (defaults to `char`, or fits `u8` when ASCII).
    Char(char),
    /// `(1, x)` with a literal in it: a tuple its reader's type finishes (the `Tuple` node).
    Tuple(NodeId),
    /// `[1, 2]` with a literal in it: a fixed array its reader's type finishes (the `Array` node).
    Array(NodeId),
    /// `[:]` or `["a": 1]` with a literal in it: a dictionary its reader's type finishes (the `Dict` node).
    Dict(NodeId),
    /// `"{n} items"`: where it goes decides what it is (`Text`, a type with `fromText`, or the default `String`).
    Interp(NodeId),
    /// `x.asDyn(Tr)` or `x.asDyn()`: where it goes decides the target dynamic container (or `@compiler(Dyn.default)`).
    DynCast(NodeId),
    /// An `if`/`else` or `match` with soft or heterogeneous branches: takes the expected type (or coalesces siblings).
    Branch(NodeId),
    /// Any generic call, operator, or generic static method whose return-type generics wait on an expected type
    /// (`1 + 2`, `1 ** 2`, `add(1, 2)`, `wrap(42)`, `Box.empty()`, `makeNone()`).
    DeferredCall(NodeId),
    /// A `builtin.*` call or an `#ir` snippet with no `-> T`: the compiler's or the IR's, which says nothing of its
    /// type; it is the type of where it goes (the `Call` or `Form` node).
    Opaque(NodeId),
}

/// An extension method a lookup found, and its extension's arguments when it is generic.
#[derive(Clone, Debug)]
pub struct Method {
    pub(super) f: EntityId,
    pub(super) inst: Option<(EntityId, SmallVec<[CtValue; 2]>)>,
}

/// A call that its expected type decides (return-type overloading): the callee as written, each candidate that fits
/// with its parameter types and result, and the arguments read.
#[derive(Clone, Debug)]
pub struct ByResult {
    pub(super) what: CalleeDesc,
    pub(super) fits: SmallVec<[(EntityId, SmallVec<[TypeId; 4]>, TypeId); 2]>,
    pub(super) args: SmallVec<[(NodeId, Val); 4]>,
}

/// Extension context attached to a deferred generic call candidate.
#[derive(Clone)]
pub(super) enum DeferredExt {
    /// Unbound static method on a generic extension (`Box.empty()`, `Box.of(42)`):
    /// bind `ext`'s `nb` binders from the expected type and/or arguments.
    Unbound { ext: EntityId, target: TypeId, nb: usize },
    /// Already-bound extension instance (`box_val.pairWith(1)` or an operator defined in a generic `extend`):
    /// replay `(ext, args)` into `self.instances`.
    Bound { ext: EntityId, args: SmallVec<[CtValue; 2]> },
}

/// A generic call or operator whose return-type generics are inferred top-down from the expected return type
/// (`b: Box(i32) = Box.empty()`, `o: Option(i64) = makeNone()`, `x: i64 = 1 + 2 * 3`, `x: i64 = add(1, 2)`).
pub struct DeferredCall {
    pub(super) what: CalleeDesc,
    pub(super) candidates: SmallVec<[(EntityId, Option<DeferredExt>); 2]>,
    pub(super) args: SmallVec<[(NodeId, Val); 4]>,
}

#[derive(Clone, Debug)]
pub struct Fit {
    pub(super) params: SmallVec<[TypeId; 4]>,
    pub(super) result: TypeId,
    /// False when a binder of the calling generic body decides whether it fits: it may, and the instance says.
    pub(super) sure: bool,
    /// True when an unconstrained integer literal only fit by falling back to `defaultIntType(bits, false)` (unsigned).
    /// Primary (signed) fits beat unsigned-fallback fits when resolving overloads like `3 < 4` or `1 + 2`.
    pub(super) used_unsigned_fallback: bool,
    /// When the callee has a variadic parameter, its resolved element and container types.
    pub(super) variadic: Option<side::VariadicCall>,
    /// When the callee is mode-polymorphic (`$m` / `_`), its resolved `(MODE_BINDERS + slot, ModeSource)`.
    pub(super) mode_access: Option<(u16, side::ModeSource)>,
    /// When the callee takes a `@caller` return-scope parameter, its concrete instantiation metadata.
    pub(super) caller_call: Option<side::CallerCallInfo>,
}

/// Key for the direct monomorphic operator resolution cache: `(file, op, t0, t1, shape)`.
/// `shape`: `0` = binary `(Typed, Typed)`, `1` = binary `(Typed, Int)`, `2` = binary `(Int, Typed)`, `3` = unary `(Typed)`,
/// `4` = binary `(Int, Int)` with identical parameter types (`0..5`, `1..=4`).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct OpKey {
    pub(crate) file: FileId,
    pub(crate) op: IdentifierId,
    pub(crate) t0: TypeId,
    pub(crate) t1: TypeId,
    pub(crate) shape: u8,
}

/// Cached monomorphic operator resolution, bypassing full overload/candidate machinery on concrete types.
#[derive(Clone, Copy)]
pub(crate) struct ResolvedOp {
    pub(crate) f: EntityId,
    /// Expected type for the `Int` literal operand when `shape` is `1` or `2` (`TypeId::INVALID` otherwise).
    pub(crate) param_ty: TypeId,
    pub(crate) result: TypeId,
    /// True for compound assignment (`a += b` lowered via `+`).
    pub(crate) compound: bool,
}

/// Session-scoped checker caches (frontend-arch.md section 9), moved mutably into `Checker` and `HeaderTask` so
/// lookups use plain `FastMap`s with zero atomic lock overhead and inline `SmallVec`s.
#[derive(Default)]
pub struct CheckCaches {
    pub(crate) lookups: FastMap<(FileId, IdentifierId), SmallVec<[EntityId; 4]>>,
    /// Cached `fn.ident` resolvers visible per file (empty for almost all files, avoiding repeated import-tree walks).
    pub(crate) ident_resolvers: FastMap<FileId, SmallVec<[EntityId; 8]>>,
    /// Cached file-level plain type names (`Point`, `i32`, `Shape`, `type`) -> `TypeId`, shared by `HeaderTask` and `Checker`.
    pub(crate) type_names: FastMap<(FileId, IdentifierId), TypeId>,
    /// Cached 0- or 1-parameter `Type::Fn` types keyed by `(param_or_invalid, result, thin)` for fast closure/header typing.
    pub(crate) fn1_types: FastMap<(TypeId, TypeId, bool), TypeId>,
    /// Thread-local mirror of `Session::memo` avoiding shared `DashMap` shard lock contention across parallel headers.
    pub(crate) memo: FastMap<(EntityId, SmallVec<[CtValue; 4]>), CtValue>,
    /// Thread-local cache of instantiated generic `Type::Nominal { entity, args }` avoiding `TypeTable::intern` locks.
    pub(crate) nominal_inst: FastMap<(EntityId, SmallVec<[CtValue; 2]>), TypeId>,
    pub(crate) methods: FastMap<(FileId, TypeId, IdentifierId), SmallVec<[Method; 4]>>,
    /// Per-module extension methods matching `(ext_module, ty, name)`, shared across all files importing `ext_module`.
    pub(crate) module_methods: FastMap<(FileId, TypeId, IdentifierId), SmallVec<[Method; 2]>>,
    /// Cached `for`-loop iteration resolution per `(file, iterable_ty, iter_method)` -> `(Iteration, elem_ty)`.
    pub(crate) iterations: FastMap<(FileId, TypeId, IdentifierId), (side::Iteration, TypeId)>,
    pub(crate) op_overloads: FastMap<(FileId, IdentifierId, TypeId, TypeId), SmallVec<[Method; 4]>>,
    pub(crate) resolved_ops: FastMap<OpKey, ResolvedOp>,
    pub(crate) candidates: FastMap<(EntityId, SmallVec<[Option<TypeId>; 4]>), Option<Fit>>,
    /// Cached solved signatures for generic extension methods (`x.to(i32)`, `pair.swap()`), keyed by
    /// `(method, extension, extension_args, binders)`.
    pub(crate) inst_candidates: FastMap<
        (EntityId, EntityId, SmallVec<[CtValue; 2]>, SmallVec<[Option<TypeId>; 4]>),
        Option<Fit>,
    >,
    /// Whether a type satisfies a trait, as seen from a file (what it can see decides its members).
    pub(crate) satisfies: FastMap<(FileId, EntityId, TypeId), bool>,
    /// Cached extension `where` clause results per `(from_file, ext_entity, concrete_ty)`.
    pub(crate) ext_where: FastMap<(FileId, EntityId, TypeId), bool>,
    /// Cached `traits::inferred_assoc_of` results per `(from_file, concrete_ty, assoc_name)`.
    pub(crate) inferred_assocs: FastMap<(FileId, TypeId, IdentifierId), Option<CtValue>>,
    /// Cached `traits::members_of` results per `(from_file, concrete_ty, opt_name)`.
    pub(crate) ext_members: FastMap<(FileId, TypeId, Option<IdentifierId>), Vec<(EntityId, Vec<CtValue>)>>,
    /// Cached `View` coercions per `(file, concrete_ty, mutable)`.
    pub(crate) view_coercions: FastMap<(FileId, TypeId, bool), SmallVec<[(TypeId, EntityId, Option<u16>); 2]>>,
    /// Cached `Deref` / `UnsafeDeref` single-step info per `(file, concrete_ty)`.
    pub(crate) deref_steps: FastMap<(FileId, TypeId), Option<crate::types::traits::DerefStep>>,
    /// Cached `DynContainerInfo` per `(file, ty)` (avoids rescanning extensions on every method call & `fits()`).
    pub(crate) dyn_containers: FastMap<(FileId, TypeId), Option<crate::types::traits::DynContainerInfo>>,
    /// Cached top-level `K::Insert` splice nodes for each `#code { ... }` block (`(file, body)`).
    pub(crate) quote_inserts: FastMap<(FileId, NodeId), SmallVec<[NodeId; 4]>>,
    /// Cached `@compiler(Literal.default.int)` results keyed by `(bits, signed)` for O(1) literal defaulting.
    pub(crate) default_ints: FastMap<(u32, bool), TypeId>,
    /// Pooled `Walk` reused across `#code { ... }` quote expansions (avoids per-call `Walk` allocation).
    pub(crate) quote_walk: Option<Box<Walk>>,
    /// Cached static `Walk::reset` templates per `(file, body, is_instance)` so `#for` iterations and
    /// repeated generic instantiations skip re-scanning the immutable CST.
    pub(crate) walk_templates: FastMap<(FileId, NodeId, bool), WalkTemplate>,
}

/// Immutable snapshot of the static CST analysis produced by [`Walk::reset`] for a `(file, body, is_instance)`.
pub(crate) struct WalkTemplate {
    start: usize,
    end: usize,
    states: Box<[NodeState]>,
    hole_indices: Box<[(NodeId, u16)]>,
    subjects: Box<[(NodeId, (NodeId, SubjectKind))]>,
    error_names: Box<[(NodeId, NodeId)]>,
    subjects_bloom: u64,
    pos_owners: Box<[(NodeId, PosOwner)]>,
    shorthand_blocks: Box<[(NodeId, ShorthandClosure)]>,
    curried_exprs: Box<[NodeId]>,
    partial_calls: Box<[NodeId]>,
    value_blocks: Box<[NodeId]>,
    special_blocks_bloom: u64,
    return_owner: Box<[(NodeId, NodeId)]>,
    owner_returns: Box<[(NodeId, SmallVec<[NodeId; 2]>)]>,
    value_block_outer_owner: Box<[(NodeId, Option<NodeId>)]>,
    jumps: Box<[(usize, usize)]>,
    arms: Box<[(NodeId, (NodeId, SmallVec<[NodeId; 4]>))]>,
    arms_bloom: u64,
    ct_conds: Box<[NodeId]>,
    parents: Box<[NodeId]>,
    parents_ready: bool,
}

impl WalkTemplate {
    fn capture(walk: &Walk, side: &Side) -> Self {
        Self {
            start: walk.start,
            end: walk.end,
            states: side.states_range(walk.start, walk.end - walk.start + 1).into(),
            hole_indices: side.hole_indices_slice().into(),
            subjects: walk.subjects.iter().map(|(&k, &v)| (k, v)).collect(),
            error_names: walk.error_names.iter().map(|(&k, &v)| (k, v)).collect(),
            subjects_bloom: walk.subjects_bloom,
            pos_owners: walk.pos_owners.iter().map(|(&k, &v)| (k, v)).collect(),
            shorthand_blocks: walk.shorthand_blocks.iter().map(|(&k, v)| (k, v.clone())).collect(),
            curried_exprs: walk.curried_exprs.iter().copied().collect(),
            partial_calls: walk.partial_calls.iter().copied().collect(),
            value_blocks: walk.value_blocks.iter().copied().collect(),
            special_blocks_bloom: walk.special_blocks_bloom,
            return_owner: walk.return_owner.iter().map(|(&k, &v)| (k, v)).collect(),
            owner_returns: walk.owner_returns.iter().map(|(&k, v)| (k, v.clone())).collect(),
            value_block_outer_owner: walk.value_block_outer_owner.iter().map(|(&k, &v)| (k, v)).collect(),
            jumps: walk.jumps.iter().map(|(&k, &v)| (k, v)).collect(),
            arms: walk.arms.iter().map(|(&k, v)| (k, v.clone())).collect(),
            arms_bloom: walk.arms_bloom,
            ct_conds: walk.ct_conds.iter().copied().collect(),
            parents: if walk.parents_ready { walk.parents.as_slice().into() } else { Box::new([]) },
            parents_ready: walk.parents_ready,
        }
    }
}

/// Lazy description of a callee or operator: formatted to `String` only when an overload error is actually reported,
/// avoiding heap allocations on every operator, method call, and generic call on the happy path.
/// Where a binding of an `is` test may be read: ranges of nodes, whether the test was `!is`, and the code after a
/// guard's `if` (with the call that has to be of `never` for that).
pub(super) type IsScope = (SmallVec<[(u32, u32); 2]>, bool, Option<((u32, u32), Option<NodeId>)>);

#[derive(Clone, Copy, Debug)]
pub(super) enum CalleeDesc {
    Op(IdentifierId),
    Name(NodeId),
    Method(IdentifierId),
    Static(NodeId, IdentifierId),
    Literal(&'static str),
}

/// What a literal suffix (`5u8`, `5_u3`, `2ms`, `1.5f`) resolves to.
enum SuffixTarget {
    Fns(SmallVec<[EntityId; 4]>),
    Type(TypeId),
    Unknown,
}

/// Well-known default literal type slots, avoiding string map hashing on every literal/branch.
#[derive(Clone, Copy)]
pub(super) enum DefaultType {
    Bool,
    Char,
    String,
    Float,
    Interp,
}

impl DefaultType {
    #[inline(always)]
    const fn path(self) -> &'static str {
        match self {
            DefaultType::Bool => "Literal.default.bool",
            DefaultType::Char => "Literal.default.char",
            DefaultType::String => "Literal.default.string",
            DefaultType::Float => "Literal.default.float",
            DefaultType::Interp => "Literal.default.interp",
        }
    }
}

/// What the checker reports, by node; emitted in source order once the body is done.
#[derive(Debug)]
pub enum Problem {
    OutsideLoop(&'static str),
    MustTailPosition(&'static str),
    DeferEscape(&'static str),
    UnknownLabel { name: String, suggestion: Option<String> },
    ContinueBlock(String),
    BreakValues,
    IsBindingHere { name: String, where_: &'static str },
    /// `#run f(x)` with `x` a local of the function around it (named).
    RunReadsLocal(String),
    /// A C function calls an `fn.ir` that takes the context.
    NoContextHere(String),
    /// A `fn.gpu` function is called outside a GPU context (`fn.gpu` or `gpu.launch`).
    GpuOnly(String),
    /// An unsupported scalar/vector type is used inside GPU code (`fn.gpu` / `gpu.launch`).
    GpuUnsupportedType { ty: String, reason: &'static str, help: &'static str },
    /// A run-time value (named) given to a `$` parameter.
    NotCompileTime(String),
    /// `isStripped()` in a function not marked `@semantics(check(safety))`.
    NotInCheck,
    /// An `#ir`'s `..set` that isn't a set of attributes, and why.
    IrSpread(String),
    /// `??` on something that is neither an `Option` nor a `Result`: its type.
    NoFallback(String),
    /// The `|...|` after `??` names nothing it can: why.
    HandlerName(String),
    /// An `inout` binder of a pattern over a stored value: the write would be lost.
    InoutBinder,
    /// A `$err` with no error to be: why.
    ErrorName(String),
    /// A body that can end without giving the function's result (of this type).
    MissingReturn(String),
    /// A `#ir` attribute binding (named, with its `#`) that has no constant to be.
    IrAttribute(String),
    NeedsUnsafe(&'static str),
    NotAPointer(String),
    NotIndexable(String),
    InterpIntoStr,
    IsMatchesAll(String),
    /// `#if c` with `c` not known at compile time.
    CtIfUnknown,
    /// `5x` with `x` no type and no `fn.suffix` (named).
    NotASuffix(String),
    /// `q"..."` with `q` no type and no `fn.prefix` (named).
    NotAPrefix(String),
    ClosureNeedsTypes,
    NotIterable(String),
    /// A problem with syntax help: how to write it right.
    Help(Box<Problem>, dark_lang_diagnostics::annotated_string::AnnotatedString),
    /// A problem with a fix-it that writes the change in.
    Fixed(Box<Problem>, dark_lang_diagnostics::basic::Fix),
    /// A problem with a note at another place (where what it is about is declared).
    Note(Box<Problem>, TokenIndex, dark_lang_diagnostics::annotated_string::AnnotatedString),
    /// A problem with a free-standing note (no secondary span).
    PlainNote(Box<Problem>, dark_lang_diagnostics::annotated_string::AnnotatedString),
    /// A problem with an `expected` (`═`) secondary label at `at` (optionally widened to `len` bytes).
    ExpectedAt(Box<Problem>, TokenIndex, usize, dark_lang_diagnostics::annotated_string::AnnotatedString),
    /// Overrides the default inline primary (`found`) label with a custom rich message.
    FoundLabel(Box<Problem>, dark_lang_diagnostics::annotated_string::AnnotatedString),
    /// Widens the primary label's underline to `len` bytes from its start token.
    MarkerLen(Box<Problem>, usize),
    /// A problem encountered inside a compile-time `Code` expansion: carries the rendered expanded source
    /// and the exact failing byte range `(rel_start, rel_end)` inside it for the single expansion file.
    InExpansion {
        inner: Box<Problem>,
        macro_name: String,
        rendered: String,
        err_range: (u32, u32),
    },
    NotExhaustive(String),
    PatternMismatch(String),
    PayloadCount { variant: String, expected: usize, found: usize },
    NeedsType(String),
    MissingField { name: String, ty: String },
    NoField { name: String, ty: String, suggestion: Option<String> },
    NotAssignable(String),
    NoVariant { name: String, ty: String, suggestion: Option<String> },
    NoOverload { what: String, args: String },
    Ambiguous(String),
    /// A call its expected type would decide, read where none is known: the callee and the results it may give.
    AmbiguousResult(String, String),
    Mismatch { expected: String, found: String },
    NotCallable(String),
    NotCheckedYet(String),
    DoesntFit { value: String, ty: String },
    IndexOutOfBounds { index: i128, len: u64 },
    NoDefault(&'static str),
    NotAValue(String),
    Arguments(String),
    /// A `post` clause that names a parameter moved into the function.
    PostNamesMoved(String),
    /// A `decreases` of something that is no unsigned integer, with its type.
    Measure(String),
    /// What is wrong with an `old(..)`.
    Old(&'static str),
    InvariantFieldWrite(String, String),
    PinnedMove(String),
    BadArgMode(String),
    BadPositionalParam(String),
    ClosureCaptureNotAllowed(String),
    ClosureModeViolation(String),
    ClosureEscape(String),
    PrivateField(String),
    Fold(FoldProblem),
    /// User-emitted compile-time diagnostic (`core.diag.Diag.emit()` / `core.meta.report(...)`).
    Custom(Box<crate::comptime::value::CtDiag>),
    /// A diagnostic built directly with `dark_lang_diagnostics::basic::DiagnosticBuilder`.
    Diagnostic(Box<dark_lang_diagnostics::basic::Diagnostic>),
}

impl Problem {
    pub(super) fn help(self, help: impl Into<String>) -> Problem {
        let s = help.into();
        Problem::Help(Box::new(self), crate::report::rich_text(&s))
    }

    #[allow(dead_code)]
    pub(super) fn help_rich(self, help: impl Into<dark_lang_diagnostics::annotated_string::AnnotatedString>) -> Problem {
        Problem::Help(Box::new(self), help.into())
    }

    pub(super) fn fixed(self, fix: dark_lang_diagnostics::basic::Fix) -> Problem {
        Problem::Fixed(Box::new(self), fix)
    }

    pub(super) fn note(self, at: TokenIndex, note: impl Into<String>) -> Problem {
        let s = note.into();
        Problem::Note(Box::new(self), at, crate::report::rich_text(&s))
    }

    #[allow(dead_code)]
    pub(super) fn note_rich(
        self,
        at: TokenIndex,
        note: impl Into<dark_lang_diagnostics::annotated_string::AnnotatedString>,
    ) -> Problem {
        Problem::Note(Box::new(self), at, note.into())
    }

    pub(super) fn plain_note(self, note: impl Into<String>) -> Problem {
        let s = note.into();
        Problem::PlainNote(Box::new(self), crate::report::rich_text(&s))
    }

    pub(super) fn expected_at(self, at: TokenIndex, len: usize, msg: impl Into<String>) -> Problem {
        let s = msg.into();
        Problem::ExpectedAt(Box::new(self), at, len, crate::report::rich_text(&s))
    }

    #[allow(dead_code)]
    pub(super) fn found_label(
        self,
        msg: impl Into<dark_lang_diagnostics::annotated_string::AnnotatedString>,
    ) -> Problem {
        Problem::FoundLabel(Box::new(self), msg.into())
    }

    pub(super) fn marker_len(self, len: usize) -> Problem {
        Problem::MarkerLen(Box::new(self), len)
    }
}

/// What kind of construct owns a pattern root (`match` arm, `for` loop clause, or `is` / `!is` test).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum SubjectKind {
    Match,
    Loop,
    Is,
    /// The name `a ?? { |err| ... }` gives the error of `a`.
    Failure,
}

#[inline(always)]
fn node_bloom_bit(n: NodeId) -> u64 {
    let x = (n.value() as u32).wrapping_mul(0x9E37_79B9);
    1u64 << ((x >> 26) & 63)
}

/// Metadata for a Swift/Kotlin-style positional shorthand closure `{ ... $0 ... }`.
#[derive(Clone, Debug)]
pub(super) struct ShorthandClosure {
    /// Minimum required parameter count (`max_index + 1`).
    pub(super) min_arity: usize,
    /// Seeded parameter types once an expected `fn(...)` type supplies them.
    pub(super) params: Option<SmallVec<[TypeId; 4]>>,
    /// True once poisoned (no expected `fn(...)` type was provided or arity mismatched).
    pub(super) poisoned: bool,
}

/// Ownership of a `$0`/`$1` positional parameter node discovered during `Walk::reset`.
#[derive(Clone, Copy, Debug)]
pub(super) enum PosOwner {
    /// Belongs to shorthand closure `K::Block` `owner` at 0-based `index`.
    Block { owner: NodeId, index: usize },
    /// Written inside an explicit `{ |...| ... }` closure or inline `fn(...)` (disallowed).
    Explicit(usize),
    /// Written outside any shorthand closure (disallowed).
    Outside(usize),
}

/// The walk of one body: where the cursor is, what waits, what was found.
pub struct Walk {
    pub file: FileId,
    /// The caller's nodes a `#code { ... }` quote writes through `#insert`, which have to be assignable there.
    pub(super) written_inserts: Vec<NodeId>,
    /// The body's first node.
    pub(super) start: usize,
    pub(super) cursor: usize,
    pub(super) end: usize,
    /// Inline up to 8 deferred nodes (arch 4 & 11: a pause allocates nothing in the common case).
    pub(super) deferred: SmallVec<[NodeId; 8]>,
    pub problems: Vec<(TokenIndex, Problem)>,
    /// What the folder found in other files' code (a library's signature): reported where it is.
    pub foreign: Vec<crate::comptime::fold::Located>,
    /// Something not checked yet was reported: the rest of its kind in this body is poisoned quietly.
    pub(super) reported_unchecked: bool,
    /// Each `match` arm's, loop clause's, and `is` test's pattern root -> `(subject, kind)`.
    pub(super) subjects: FastMap<NodeId, (NodeId, SubjectKind)>,
    /// 64-bit Bloom mask over keys in `subjects` (skips `FastMap` hash on ~95% of nodes in `visit`).
    pub(super) subjects_bloom: u64,
    /// Each `$err` and the left side of the `??` whose error it is.
    pub(super) error_names: FastMap<NodeId, NodeId>,
    /// The closures whose reader gave them a function type: the closure, and the result its body must have.
    pub(super) finished: SmallVec<[(NodeId, TypeId); 2]>,
    /// Each `$0`/`$1` node -> its owning shorthand closure block (or error classification).
    pub(super) pos_owners: FastMap<NodeId, PosOwner>,
    /// Shorthand `{ ... $0 ... }` blocks (and curried placeholder expressions) discovered in this body.
    pub(super) shorthand_blocks: FastMap<NodeId, ShorthandClosure>,
    /// Curried placeholder expression roots (`_ > 0`, `_ * 2 + 1`, `add(1, _)`, `_.len()`).
    pub(super) curried_exprs: dark_lang_adt::map::FastSet<NodeId>,
    /// `K::Call` nodes containing direct `_` (`K::Hole`) or `..` (`K::Rest`) partial-application arguments.
    pub(super) partial_calls: dark_lang_adt::map::FastSet<NodeId>,
    /// Plain value `{ ... }` blocks (non-structural, no `$0`/`$1`): may fit 0-arg `fn() -> R` or settle eagerly.
    pub(super) value_blocks: dark_lang_adt::map::FastSet<NodeId>,
    /// Non-zero when this body contains any value block or shorthand closure block (keeps `Walk::resume` fast path).
    pub(super) special_blocks_bloom: u64,
    /// `K::Return` inside an inline `K::Fn`, `K::Closure`, shorthand block, or value block -> its innermost owner.
    pub(super) return_owner: FastMap<NodeId, NodeId>,
    /// Each inline `K::Fn` / `K::Closure` / shorthand block / value block -> `K::Return`s directly owned by it.
    pub(super) owner_returns: FastMap<NodeId, SmallVec<[NodeId; 2]>>,
    /// For a plain `value_block` that settles as an eager block, the enclosing callable owner (or `None` for outer fn).
    pub(super) value_block_outer_owner: FastMap<NodeId, Option<NodeId>>,
    /// Decided return type of an inline `K::Fn`, `K::Closure`, or shorthand/0-arg `K::Block` (read by `ret()`).
    pub(super) closure_ret: FastMap<NodeId, TypeId>,
    /// When a closure is expected to satisfy an opaque `Type::SomeFn` return type, maps the inner closure
    /// node to that `Type::SomeFn` so finishing it stamps the concrete `Type::SomeFn` directly.
    pub(super) closure_some_fn: FastMap<NodeId, TypeId>,
    /// Closures fitted to a thin function pointer type (`fn.thin(...) -> ...`).
    /// The parameters a closure is wanted to take, from the function type it is fitted to.
    pub(super) closure_modes: dark_lang_adt::map::FastMap<NodeId, crate::types::ty::FnModes>,
    pub(super) closure_thin: dark_lang_adt::map::FastSet<NodeId>,
    /// Closures fitted to a once function type (`fn.once(...) -> ...`).
    pub(super) closure_once: dark_lang_adt::map::FastSet<NodeId>,
    /// The values taken where a `fn.once` is wanted, though they are not of that type themselves.
    pub(super) once_fits: dark_lang_adt::map::FastSet<NodeId>,
    /// Closures wanted as a `@contextless fn(...)`.
    pub(super) closure_contextless: dark_lang_adt::map::FastSet<NodeId>,
    /// Candidates whose `where` was false, and why, for reporting a call nothing fits.
    pub(super) where_rejections: Vec<(EntityId, crate::comptime::fold::Env, NodeId)>,
    /// Plain `value_blocks` that were fitted/settled as eager block expressions (so `return` inside them targets outer).
    pub(super) eager_blocks: dark_lang_adt::map::FastSet<NodeId>,
    /// Each node's parent, built lazily on first use and reused across functions without reallocating.
    pub(super) parents: Vec<NodeId>,
    pub(super) parents_ready: bool,
    /// The `break`s that leave each loop or labeled block (its value is theirs).
    pub(super) breaks: FastMap<NodeId, SmallVec<[NodeId; 2]>>,
    /// An `is` test's bindings -> where they may be read: subtrees as `(first, last)` node ids.
    /// The flag: the test is `!is` (its bindings live where it is false).
    pub(super) is_scopes: FastMap<NodeId, IsScope>,
    /// What the body's bounds say of its binders, `(predicate, binder)`: made on first use.
    pub(super) facts: Option<SmallVec<[(EntityId, TypeId); 4]>>,
    /// The first node of each `#run`'s expression -> the `#run`: the walk goes on from there (that expression is checked
    /// as its own entity).
    pub(super) jumps: FastMap<usize, usize>,
    /// Each `if` arm's condition -> the arm's body and what comes after the arm (later arms, the `else`): in an instance,
    /// a condition known at compile time skips what it rules out.
    pub(super) arms: FastMap<NodeId, (NodeId, SmallVec<[NodeId; 4]>)>,
    /// 64-bit Bloom mask over keys in `arms` (lets `Walk::resume` keep its inline fast path even in `#if` bodies).
    pub(super) arms_bloom: u64,
    /// The conditions of `#if` arms: decided in every check (an `if`'s only in an instance's).
    pub(super) ct_conds: dark_lang_adt::map::FastSet<NodeId>,
    /// Calls whose candidates fit alike but give different results (`parse(s)` as an `i32` or an `f64`): each candidate
    /// with its parameter and result types and the arguments, until the type expected where the call is read picks one.
    pub(super) by_result: FastMap<NodeId, ByResult>,
    /// Generic calls and generic static methods waiting on the expected return type (`b: Box(i32) = Box.empty()`).
    pub(super) deferred_calls: FastMap<NodeId, DeferredCall>,
    /// Folded local compile-time constants declared in this body (`N :: 4`, `V :: Simd(i32)`).
    pub(super) local_consts: SmallVec<[(IdentifierId, CtValue, TypeId); 2]>,
    /// Declaration nodes (`K::PatBind` / `K::Const`) whose reads expand directly to their folded `local_consts` value.
    pub(super) ct_const_decls: dark_lang_adt::map::FastSet<NodeId>,
    /// Cached evaluated `#insert(...)` / `Code`-macro results so `Visit::Wait` retries while
    /// typechecking expanded code never re-run the comptime VM function or re-emit diagnostics.
    pub(super) evaluated_code: FastMap<NodeId, CtValue>,
    /// Reusable scratch set for structural `K::Block` nodes during [`Walk::reset`].
    structural_blocks: dark_lang_adt::map::FastSet<NodeId>,
    /// True when this walk is checking one iteration of a `#for` loop (permits `#continue` / `#break`).
    pub(super) in_ct_for: bool,
    /// Closure / block nodes that are kernel bodies of `@compiler(Gpu.launch)` calls (allows `fn.gpu` calls).
    pub(super) gpu_closures: dark_lang_adt::map::FastSet<NodeId>,
    /// `fn.gpu` calls inside an unresolved closure argument of an outer call, verified once the body finishes.
    pub(super) pending_gpu_checks: SmallVec<[(NodeId, EntityId); 4]>,
    /// Compile-time `#continue` / `#break` hit during this `#for` iteration walk.
    pub(super) ct_loop_exit: Option<CtLoopExit>,
    /// Cached base `Env` (extension, params, nested/mode binders) built once per body/instance and shared with `#for` sub-walks.
    pub(super) base_env: Option<crate::comptime::fold::Env>,
    /// Active `FromBlock.fromBlock` hook whose returned `#code` quote is currently being checked
    /// (prevents re-entrant `FromBlock` expansion on lexical `{ ... }` blocks inside its own output).
    pub(super) active_from_block: Option<EntityId>,
}

/// Compile-time loop control signal emitted by `#continue` / `#break` inside `#for`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum CtLoopExit {
    Continue,
    Break,
}

/// Caller lexical scope exposed to synthetic `Code.parse` / `TokenStream.toCode` fragments
/// so dynamically constructed token streams can reference caller locals and parameters.
#[derive(Clone, Copy)]
pub(crate) struct CallsiteScope<'a> {
    pub tree: &'a Tree,
    pub side: &'a Side,
    pub call_node: NodeId,
    pub param_nodes: &'a [NodeId],
}

/// What a visit reads: the session, the stages, this body's file and its side tables, the function's header.
pub struct Checker<'a> {
    pub s: &'a Session,
    pub stages: &'a Stages,
    pub side: &'a mut Side,
    pub caches: &'a mut CheckCaches,
    pub tree: &'a Tree,
    pub tokens: &'a Tokens,
    pub header: &'a FnHeader,
    /// The function whose body this is (its binders are `Type::Param`s of it).
    pub me: EntityId,
    /// The function's `Params` node: a parameter's place in it is its place in the header.
    pub params: NodeId,
    /// Pre-extracted parameter declaration nodes of `params` for O(k) slice lookup without CST token filtering.
    pub param_nodes: SmallVec<[NodeId; 8]>,
    /// In an extension's member: the extension (its target is `Self`, its binders name its parameters).
    pub extension: Option<EntityId>,
    /// The extension methods an overload is resolving, with the arguments their extension's binders got from the
    /// receiver (`p.first()` on a `Pair(u8)`: `T = u8`).
    pub instances: SmallVec<[(EntityId, EntityId, SmallVec<[CtValue; 2]>); 4]>,
    /// True if this file has a `use @compiler(builtin)` import (fast path to skip `is_builtin_path` in normal files).
    pub has_builtin: bool,
    /// Checking an instance's body (section 19): its binders' types and its extension's arguments.
    pub instance: Option<std::sync::Arc<crate::units::entity::InstanceOf>>,
    pub walk: &'a mut Walk,
    /// Active splice table while checking an expanded `#code { ... }` quote (`None` for ordinary bodies).
    pub(crate) quote_splices: Option<&'a [(NodeId, side::SpliceValue)]>,
    /// Unique non-zero ID for the active `#code` quote expansion (0 outside quotes),
    /// disambiguating multiple closures expanded from the same quote CST node.
    pub(crate) quote_id: u32,
    /// Enclosing function/block `Side` tables when checking an unrolled `#match` / `#for` body in the same file.
    pub(crate) outer_sides: SmallVec<[&'a Side; 2]>,
    /// Compile-time variables bound by enclosing `#match` arms or `#for` clauses (`(name, value, ty)`).
    pub(crate) ct_locals: &'a [(IdentifierId, CtValue, TypeId)],
    /// Caller lexical scope for synthetic `Code.parse` / `TokenStream.toCode` quotes (`None` for hygienic `#code`).
    pub(crate) callsite_scope: Option<CallsiteScope<'a>>,
}

impl Walk {
    /// Creates a blank `Walk` ready to be initialized via [`Walk::reset`].
    pub fn empty() -> Self {
        Walk {
            file: FileId::INVALID,
            start: 0,
            cursor: 0,
            end: 0,
            deferred: SmallVec::new(),
            problems: Vec::new(),
            foreign: Vec::new(),
            written_inserts: Vec::new(),
            reported_unchecked: false,
            subjects: FastMap::default(),
            error_names: FastMap::default(),
            subjects_bloom: 0,
            finished: SmallVec::new(),
            pos_owners: FastMap::default(),
            shorthand_blocks: FastMap::default(),
            curried_exprs: dark_lang_adt::map::FastSet::default(),
            partial_calls: dark_lang_adt::map::FastSet::default(),
            value_blocks: dark_lang_adt::map::FastSet::default(),
            special_blocks_bloom: 0,
            return_owner: FastMap::default(),
            owner_returns: FastMap::default(),
            value_block_outer_owner: FastMap::default(),
            closure_ret: FastMap::default(),
            closure_some_fn: FastMap::default(),
            closure_modes: Default::default(),
            closure_thin: dark_lang_adt::map::FastSet::default(),
            closure_once: dark_lang_adt::map::FastSet::default(),
            once_fits: Default::default(),
            closure_contextless: dark_lang_adt::map::FastSet::default(),
            where_rejections: Vec::new(),
            eager_blocks: dark_lang_adt::map::FastSet::default(),
            parents: Vec::new(),
            parents_ready: false,
            breaks: FastMap::default(),
            is_scopes: FastMap::default(),
            facts: None,
            jumps: FastMap::default(),
            arms: FastMap::default(),
            arms_bloom: 0,
            ct_conds: dark_lang_adt::map::FastSet::default(),
            by_result: FastMap::default(),
            deferred_calls: FastMap::default(),
            local_consts: SmallVec::new(),
            ct_const_decls: dark_lang_adt::map::FastSet::default(),
            evaluated_code: FastMap::default(),
            structural_blocks: dark_lang_adt::map::FastSet::default(),
            in_ct_for: false,
            gpu_closures: dark_lang_adt::map::FastSet::default(),
            pending_gpu_checks: SmallVec::new(),
            ct_loop_exit: None,
            base_env: None,
            active_from_block: None,
        }
    }

    /// The walk of `body` (a `Block` or an `ExprBody`): its subtree's ids, from its first descendant to itself. A
    /// type written in it (a local's `x: T`, a struct literal's `P { }`) is not a value: its nodes are skipped (the node
    /// that writes it folds it).
    pub fn new(file: FileId, tree: &Tree, tokens: &Tokens, side: &mut Side, body: NodeId, is_instance: bool) -> Self {
        let mut w = Self::empty();
        w.reset(file, tree, tokens, side, body, is_instance);
        w
    }

    /// Re-initializes a pooled `Walk` from a cached [`WalkTemplate`], falling back to a full CST scan once per `(file, body, is_instance)`.
    pub fn reset_cached(
        &mut self,
        caches: &mut CheckCaches,
        file: FileId,
        tree: &Tree,
        tokens: &Tokens,
        side: &mut Side,
        body: NodeId,
        is_instance: bool,
    ) {
        if let Some(tpl) = caches.walk_templates.get(&(file, body, is_instance)) {
            self.reset_from_template(file, tpl, side);
            return;
        }
        self.reset(file, tree, tokens, side, body, is_instance);
        let tpl = WalkTemplate::capture(self, side);
        caches.walk_templates.insert((file, body, is_instance), tpl);
    }

    /// Stamps a precomputed [`WalkTemplate`] into `self` and `side` without re-walking the CST.
    fn reset_from_template(&mut self, file: FileId, tpl: &WalkTemplate, side: &mut Side) {
        self.file = file;
        self.start = tpl.start;
        self.cursor = tpl.start;
        self.end = tpl.end;
        self.deferred.clear();
        self.problems.clear();
        self.foreign.clear();
        self.written_inserts.clear();
        self.reported_unchecked = false;
        self.finished.clear();
        self.closure_ret.clear();
        self.closure_some_fn.clear();
        self.closure_modes.clear();
        self.closure_thin.clear();
        self.closure_once.clear();
        self.once_fits.clear();
        self.closure_contextless.clear();
        self.where_rejections.clear();
        self.eager_blocks.clear();
        self.breaks.clear();
        self.is_scopes.clear();
        self.facts = None;
        self.by_result.clear();
        self.deferred_calls.clear();
        self.local_consts.clear();
        self.ct_const_decls.clear();
        self.evaluated_code.clear();
        self.in_ct_for = false;
        self.gpu_closures.clear();
        self.pending_gpu_checks.clear();
        self.ct_loop_exit = None;
        self.base_env = None;
        self.active_from_block = None;

        side.copy_states_from(tpl.start, &tpl.states);
        if !tpl.hole_indices.is_empty() {
            side.copy_hole_indices_from(&tpl.hole_indices);
        }

        self.subjects.clear();
        if !tpl.subjects.is_empty() {
            self.subjects.extend(tpl.subjects.iter().copied());
        }
        self.error_names.clear();
        if !tpl.error_names.is_empty() {
            self.error_names.extend(tpl.error_names.iter().copied());
        }
        self.subjects_bloom = tpl.subjects_bloom;

        self.pos_owners.clear();
        if !tpl.pos_owners.is_empty() {
            self.pos_owners.extend(tpl.pos_owners.iter().copied());
        }
        self.shorthand_blocks.clear();
        if !tpl.shorthand_blocks.is_empty() {
            self.shorthand_blocks.extend(tpl.shorthand_blocks.iter().cloned());
        }
        self.curried_exprs.clear();
        if !tpl.curried_exprs.is_empty() {
            self.curried_exprs.extend(tpl.curried_exprs.iter().copied());
        }
        self.partial_calls.clear();
        if !tpl.partial_calls.is_empty() {
            self.partial_calls.extend(tpl.partial_calls.iter().copied());
        }
        self.value_blocks.clear();
        if !tpl.value_blocks.is_empty() {
            self.value_blocks.extend(tpl.value_blocks.iter().copied());
        }
        self.special_blocks_bloom = tpl.special_blocks_bloom;

        self.return_owner.clear();
        if !tpl.return_owner.is_empty() {
            self.return_owner.extend(tpl.return_owner.iter().copied());
        }
        self.owner_returns.clear();
        if !tpl.owner_returns.is_empty() {
            self.owner_returns.extend(tpl.owner_returns.iter().cloned());
        }
        self.value_block_outer_owner.clear();
        if !tpl.value_block_outer_owner.is_empty() {
            self.value_block_outer_owner.extend(tpl.value_block_outer_owner.iter().copied());
        }
        self.jumps.clear();
        if !tpl.jumps.is_empty() {
            self.jumps.extend(tpl.jumps.iter().copied());
        }
        self.arms.clear();
        if !tpl.arms.is_empty() {
            self.arms.extend(tpl.arms.iter().cloned());
        }
        self.arms_bloom = tpl.arms_bloom;
        self.ct_conds.clear();
        if !tpl.ct_conds.is_empty() {
            self.ct_conds.extend(tpl.ct_conds.iter().copied());
        }
        self.parents_ready = tpl.parents_ready;
        if tpl.parents_ready {
            self.parents.clear();
            self.parents.extend_from_slice(&tpl.parents);
        }
    }

    /// Re-initializes a pooled `Walk` for `body`, preserving allocated map/vector capacities across functions.
    pub fn reset(
        &mut self,
        file: FileId,
        tree: &Tree,
        tokens: &Tokens,
        side: &mut Side,
        body: NodeId,
        is_instance: bool,
    ) {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum ScopeKind {
            ValueBlock,
            ExplicitClosure,
            ExplicitFn,
        }
        let start = first(tree, body).index();
        let end = body.index();
        self.file = file;
        self.start = start;
        self.cursor = start;
        self.end = end;
        self.deferred.clear();
        self.problems.clear();
        self.foreign.clear();
        self.written_inserts.clear();
        self.reported_unchecked = false;
        self.subjects.clear();
        self.error_names.clear();
        self.subjects_bloom = 0;
        self.finished.clear();
        self.pos_owners.clear();
        self.shorthand_blocks.clear();
        self.curried_exprs.clear();
        self.partial_calls.clear();
        self.value_blocks.clear();
        self.special_blocks_bloom = 0;
        self.return_owner.clear();
        self.owner_returns.clear();
        self.value_block_outer_owner.clear();
        self.closure_ret.clear();
        self.closure_some_fn.clear();
        self.closure_modes.clear();
        self.closure_thin.clear();
        self.closure_once.clear();
        self.once_fits.clear();
        self.closure_contextless.clear();
        self.where_rejections.clear();
        self.eager_blocks.clear();
        self.parents_ready = false;
        self.breaks.clear();
        self.is_scopes.clear();
        self.facts = None;
        self.jumps.clear();
        self.arms.clear();
        self.arms_bloom = 0;
        self.ct_conds.clear();
        self.by_result.clear();
        self.deferred_calls.clear();
        self.local_consts.clear();
        self.ct_const_decls.clear();
        self.evaluated_code.clear();
        self.in_ct_for = false;
        self.gpu_closures.clear();
        self.pending_gpu_checks.clear();
        self.ct_loop_exit = None;
        self.base_env = None;
        self.active_from_block = None;

        // Structural `K::Block` nodes (bodies of root fn, inner `fn`, `{ |...| }`, `if`, loops, `labeled`, `unsafe`,
        // `defer`, `else`) are never candidate shorthand closures or standalone value blocks.
        self.structural_blocks.clear();
        let structural_blocks = &mut self.structural_blocks;
        if tree.kind(body) == K::Block {
            structural_blocks.insert(body);
        }
        let mut scope_stack: SmallVec<[(usize, NodeId, ScopeKind); 8]> = SmallVec::new();
        let mut raw_holes: SmallVec<[NodeId; 4]> = SmallVec::new();
        let mut uninit_var_holes: dark_lang_adt::map::FastSet<NodeId> = Default::default();

        // Single backwards pass over post-order nodes: a parent precedes its descendants, so `#run` jumps straight over
        // its child subtree and `Quote` skips its descendants in one pass.
        let mut i = end + 1;
        while i > start {
            i -= 1;
            while scope_stack.last().is_some_and(|&(lo, _, _)| lo > i) {
                scope_stack.pop();
            }
            let n = NodeId::new(i as i32);
            if side.state(n) == NodeState::Skipped {
                continue;
            }
            match tree.kind(n) {
                K::Run if i < end => {
                    let lo = first(tree, tree.child(n, 0)).index();
                    self.jumps.insert(lo, i);
                    i = lo;
                }
                // a local's written type, a struct literal's type: folded by their node, not read as values
                K::Var | K::Const => {
                    if tree.kind(n) == K::Const && is_ct_const_rhs(tree, tree.child(n, 3)) {
                        skip_descendants(tree, side, n);
                    } else {
                        let ty = tree.child(n, 2);
                        if tree.kind(ty) != K::None {
                            skip_subtree(tree, side, ty);
                        }
                        if tree.kind(n) == K::Var {
                            // `x: T = _` declares an uninitialized local — never treat a bare `_` RHS as a lambda hole.
                            let val = tree.child(n, 3);
                            if tree.kind(val) == K::Hole
                                || (tree.kind(val) == K::Name
                                    && tree.token(val).is_some_and(|tok| tokens.get_token_text(tok) == "_"))
                            {
                                uninit_var_holes.insert(val);
                            }
                        }
                    }
                }
                // `e.(T)`: the type is folded by its node
                K::Ascribe => skip_subtree(tree, side, tree.child(n, 1)),
                // `T within lo..=hi`, `[N]T`, `[]T`, `[..]T` used in expression position (e.g. `([..]i32).new()`,
                // `(u32 within 1..=10).newUnchecked(5)`): folded as types by `visit`, not evaluated as runtime values.
                K::Within | K::ArrayType | K::SliceType | K::VecType | K::TensorType | K::FnType => {
                    for c in tree.nodes(n) {
                        skip_subtree(tree, side, c);
                    }
                }
                K::StructLit => {
                    let ty = tree.child(n, 0);
                    if tree.kind(ty) != K::None {
                        skip_subtree(tree, side, ty);
                    }
                }
                // a closure's parameter: its written type is folded, its binding typed by it or by the closure's reader
                K::ClosureParam => {
                    let (pat, ty) = (tree.child(n, 0), tree.child(n, 1));
                    skip_subtree(tree, side, pat);
                    if tree.kind(ty) != K::None {
                        skip_subtree(tree, side, ty);
                    }
                }
                // a closure's explicit capture item: `[move x, in y, &z, n = expr]`
                K::CaptureItem => {
                    let (mode, name, init) = tree.children3(n);
                    if tree.kind(mode) != K::None {
                        skip_subtree(tree, side, mode);
                    }
                    if tree.kind(init) != K::None {
                        // `n = expr`: `n` is the newly bound name, not an outer expression to read.
                        skip_subtree(tree, side, name);
                    }
                }
                K::Closure => {
                    let params = tree.child(n, 1);
                    let result = tree.child(n, 2);
                    if tree.kind(result) != K::None {
                        skip_subtree(tree, side, result);
                    }
                    let blk = tree.child(n, 3);
                    if tree.kind(blk) == K::Block {
                        structural_blocks.insert(blk);
                    }
                    if tree.kind(params) == K::None {
                        // `{ [captures] $0 + 1 }` or `{ [captures] work() }`: shorthand/0-arg closure with captures.
                        scope_stack.push((first(tree, n).index(), n, ScopeKind::ValueBlock));
                    } else {
                        scope_stack.push((first(tree, n).index(), n, ScopeKind::ExplicitClosure));
                    }
                }
                // inline anonymous `fn(p) = ...` or `fn(x: i32) -> i32 { return x + 1 }`, or type-only `fn(i32) -> i32`
                K::Fn if i < end => {
                    let body_node = tree.child(n, 4);
                    if tree.kind(body_node) == K::None {
                        skip_descendants(tree, side, n);
                    } else {
                        let flavour = tree.child(n, 0);
                        if tree.kind(flavour) != K::None {
                            skip_subtree(tree, side, flavour);
                        }
                        let params_node = tree.child(n, 1);
                        for p in tree.nodes(params_node) {
                            if matches!(tree.kind(p), K::Param | K::VariadicParam) {
                                for slot in 0..5 {
                                    let child = tree.child(p, slot);
                                    if slot != 4 || tree.kind(child) == K::None {
                                        skip_subtree(tree, side, child);
                                    }
                                }
                            }
                        }
                        let result = tree.child(n, 2);
                        if tree.kind(result) != K::None {
                            skip_subtree(tree, side, result);
                        }
                        let where_ = tree.child(n, 3);
                        if tree.kind(where_) != K::None {
                            skip_subtree(tree, side, where_);
                        }
                        if tree.kind(body_node) == K::Block {
                            structural_blocks.insert(body_node);
                        }
                        scope_stack.push((first(tree, n).index(), n, ScopeKind::ExplicitFn));
                    }
                }
                K::Block if !structural_blocks.contains(&n) => {
                    self.value_blocks.insert(n);
                    self.special_blocks_bloom |= node_bloom_bit(n);
                    self.value_block_outer_owner.insert(n, scope_stack.last().map(|&(_, id, _)| id));
                    scope_stack.push((first(tree, n).index(), n, ScopeKind::ValueBlock));
                }
                K::Hole | K::Rest => {
                    if !uninit_var_holes.contains(&n) {
                        raw_holes.push(n);
                    }
                }
                K::Name => {
                    if !uninit_var_holes.contains(&n)
                        && let Some(tok) = tree.token(n)
                        && tokens.get_token_text(tok) == "_"
                    {
                        raw_holes.push(n);
                    }
                }
                K::PositionalParam => {
                    let index = tree
                        .tokens(n)
                        .nth(1)
                        .and_then(|tok| tokens.value_store.get_int(&tokens.get_int_literal(tok)).to_i128())
                        .and_then(|v| usize::try_from(v).ok())
                        .unwrap_or(0);
                    match scope_stack.last() {
                        Some(&(_, b, ScopeKind::ValueBlock)) => {
                            self.pos_owners.insert(n, PosOwner::Block { owner: b, index });
                            self.value_blocks.remove(&b);
                            let entry = self.shorthand_blocks.entry(b).or_insert(ShorthandClosure {
                                min_arity: 0,
                                params: None,
                                poisoned: false,
                            });
                            entry.min_arity = entry.min_arity.max(index + 1);
                        }
                        Some(&(_, _, ScopeKind::ExplicitClosure | ScopeKind::ExplicitFn)) => {
                            self.pos_owners.insert(n, PosOwner::Explicit(index));
                        }
                        None => {
                            self.pos_owners.insert(n, PosOwner::Outside(index));
                        }
                    }
                }
                K::Return => {
                    if let (Some(lbl), _) = tree.return_parts(n) {
                        side.set(lbl, NodeState::Skipped, None);
                    }
                    if let Some(&(_, owner, _)) = scope_stack.last() {
                        self.return_owner.insert(n, owner);
                        self.owner_returns.entry(owner).or_default().push(n);
                    }
                }
                // a call's member callee (`Shape.circle(r)`, `a.f(x)`) is read by the call, not as a value (its base is one)
                K::Call => {
                    let callee = tree.child(n, 0);
                    if tree.kind(callee) == K::Member {
                        side.set(callee, NodeState::Skipped, None);
                    }
                    // `hasOp(T, +, ...)` / `hasOp(T, (+), ...)`: skip argument subtrees so raw operator tokens
                    // and type expressions aren't typechecked as runtime values before `check_call` folds `hasOp`.
                    let is_has_op = match tree.kind(callee) {
                        K::Name => tree.token(callee).is_some_and(|tok| tokens.get_token_text(tok) == "hasOp"),
                        K::Member => tree
                            .token(tree.child(callee, 1))
                            .is_some_and(|tok| tokens.get_token_text(tok) == "hasOp"),
                        _ => false,
                    };
                    if is_has_op {
                        for arg in tree.nodes(n).skip(1) {
                            skip_descendants(tree, side, arg);
                            side.set(arg, NodeState::Skipped, None);
                        }
                    }
                }
                // `x is p`: its pattern is checked whole against `x`
                K::Is | K::NotIs => {
                    let root = tree.child(n, 1);
                    self.subjects_bloom |= node_bloom_bit(root);
                    self.subjects.insert(root, (tree.child(n, 0), SubjectKind::Is));
                    skip_descendants(tree, side, root);
                }
                // `p := v else { }`: the pattern is checked whole against `v`
                K::LetElse => {
                    let root = tree.child(n, 0);
                    self.subjects_bloom |= node_bloom_bit(root);
                    self.subjects.insert(root, (tree.child(n, 1), SubjectKind::Is));
                    skip_descendants(tree, side, root);
                    // its `else` block is statements, as an `if`'s: a `return` in it is the function's
                    structural_blocks.insert(tree.child(n, 2));
                }
                // `p :: v else { }`: evaluated at compile time; only `else` is checked if `p` does not match
                K::ConstElse => {
                    skip_descendants(tree, side, n);
                }
                // a label is no value; its body block is structural
                K::Labeled => {
                    side.set(tree.child(n, 0), NodeState::Skipped, None);
                    let stmt = tree.child(n, 1);
                    if tree.kind(stmt) == K::Block {
                        structural_blocks.insert(stmt);
                    }
                }
                K::Unsafe | K::Scoped | K::Defer => {
                    // `@contract(..) unsafe { }`: the attributes are read when the function is lowered, not checked as code
                    fn skip_all(tree: &Tree, side: &mut Side, n: NodeId) {
                        side.set(n, NodeState::Skipped, None);
                        for c in tree.nodes(n) {
                            skip_all(tree, side, c);
                        }
                    }
                    for c in tree.nodes(n).filter(|&c| tree.kind(c) == K::Attrs) {
                        skip_all(tree, side, c);
                    }
                    let inner = tree.contained(n);
                    if tree.kind(inner) == K::Block {
                        structural_blocks.insert(inner);
                    }
                }
                // `a ?? { |err| ... }`: the name is a pattern for the error of `a`, and the braces are a block
                K::Handler => {
                    structural_blocks.insert(tree.child(n, 3));
                }
                K::Binary if tree.is_coalesce(tokens, n) => {
                    let (lhs, rhs) = (tree.child(n, 0), tree.child(n, 1));
                    for binder in tree.error_names(tokens, rhs) {
                        self.error_names.insert(binder, lhs);
                        skip_descendants(tree, side, binder);
                    }
                    let params = if tree.kind(rhs) == K::Handler { Some(tree.child(rhs, 1)) } else { None };
                    for (i, param) in params.into_iter().flat_map(|p| tree.nodes(p)).enumerate() {
                        let (root, ty) = (tree.child(param, 0), tree.child(param, 1));
                        side.set(param, NodeState::Skipped, None);
                        skip_subtree(tree, side, ty);
                        // (more than one name is an error, reported at the `??`)
                        if i == 0 {
                            self.subjects_bloom |= node_bloom_bit(root);
                            self.subjects.insert(root, (lhs, SubjectKind::Failure));
                            skip_descendants(tree, side, root);
                        } else {
                            skip_subtree(tree, side, root);
                        }
                    }
                }
                // a quote is code, not values: what it holds is checked where it is inserted,
                // EXCEPT top-level `#insert(expr)` splice expressions which evaluate in the enclosing scope!
                K::Quote => {
                    let lo = first(tree, n).index();
                    let body = tree.child(n, 0);
                    let mut splice_ranges: SmallVec<[(usize, usize); 4]> = SmallVec::new();
                    if tree.kind(body) == K::Block {
                        let bstart = first(tree, body).index();
                        let mut k = body.index();
                        while k > bstart {
                            k -= 1;
                            let cur = NodeId::new(k as i32);
                            match tree.kind(cur) {
                                K::Quote | K::TokenQuote => k = first(tree, cur).index(),
                                K::Insert => {
                                    let expr = tree.child(cur, 0);
                                    if expr.is_valid() && tree.kind(expr) != K::None {
                                        let elo = first(tree, expr).index();
                                        splice_ranges.push((elo, expr.index()));
                                    }
                                    k = first(tree, cur).index();
                                }
                                _ => {}
                            }
                        }
                    }
                    for j in lo..i {
                        if !splice_ranges.iter().any(|&(s, e)| j >= s && j <= e) {
                            side.set(NodeId::new(j as i32), NodeState::Skipped, None);
                        }
                    }
                    if splice_ranges.is_empty() {
                        i = lo;
                    }
                }
                // `#tokens { ... }`: balanced raw tokens with direct `K::Insert` splice children.
                // Mark each direct `K::Insert` wrapper `Skipped` so `Walk::reset` still visits its inner `expr`
                // normally in the enclosing scope without treating the wrapper as a standalone `#insert` expansion.
                K::TokenQuote => {
                    for ins in tree.nodes(n) {
                        if tree.kind(ins) == K::Insert {
                            side.set(ins, NodeState::Skipped, None);
                        }
                    }
                }
                // `#insert(expr)`: evaluated at compile time, so only the `Insert` node itself is visited
                K::Insert => {
                    let lo = first(tree, n).index();
                    for j in lo..i {
                        side.set(NodeId::new(j as i32), NodeState::Skipped, None);
                    }
                    i = lo;
                }
                // a key path's children are type/member steps resolved together at the `KeyPath` node
                K::KeyPath => {
                    let lo = first(tree, n).index();
                    for j in lo..i {
                        side.set(NodeId::new(j as i32), NodeState::Skipped, None);
                    }
                    i = lo;
                }
                K::Break | K::Continue => {
                    let label = tree.child(n, 0);
                    if tree.kind(label) != K::None {
                        side.set(label, NodeState::Skipped, None);
                    }
                }
                K::Form => match tree.builtin_form(n) {
                    // `if c { } else if d { } else { }`, `#if`: always mark branch blocks structural; register
                    // arm-deciding metadata when needed (`#if` always; plain `if` only in a generic instance).
                    Some(b @ (BuiltinForm::If | BuiltinForm::CtIf)) => {
                        let captures: SmallVec<[NodeId; 4]> = tree.nodes(n).collect();
                        if let Some(&then_node) = captures.get(1)
                            && tree.kind(then_node) == K::Block
                        {
                            structural_blocks.insert(then_node);
                        }
                        let elifs: SmallVec<[NodeId; 4]> = captures
                            .get(2)
                            .map(|&el| tree.nodes(el).collect())
                            .unwrap_or_default();
                        for &e in &elifs {
                            if let Some(eb) = tree.nodes(e).nth(1)
                                && tree.kind(eb) == K::Block
                            {
                                structural_blocks.insert(eb);
                            }
                        }
                        let else_node = captures.get(3).copied();
                        if let Some(en) = else_node
                            && tree.kind(en) == K::Block
                        {
                            structural_blocks.insert(en);
                        }
                        if b == BuiltinForm::CtIf || is_instance {
                            let ct = b == BuiltinForm::CtIf;
                            let last = else_node.filter(|&en| tree.kind(en) != K::None);
                            let mut after: SmallVec<[NodeId; 4]> = elifs.clone();
                            after.extend(last);
                            self.arms_bloom |= node_bloom_bit(captures[0]);
                            self.arms.insert(captures[0], (captures[1], after));
                            if ct {
                                self.ct_conds.insert(captures[0]);
                            }
                            for (k, &e) in elifs.iter().enumerate() {
                                let parts: SmallVec<[NodeId; 2]> = tree.nodes(e).collect();
                                let mut after: SmallVec<[NodeId; 4]> = elifs[k + 1..].iter().copied().collect();
                                after.extend(last);
                                self.arms_bloom |= node_bloom_bit(parts[0]);
                                self.arms.insert(parts[0], (parts[1], after));
                                if ct {
                                    self.ct_conds.insert(parts[0]);
                                }
                            }
                        }
                    }
                    Some(
                        BuiltinForm::For
                        | BuiltinForm::While
                        | BuiltinForm::Loop
                        | BuiltinForm::ForParallel
                        | BuiltinForm::ForReduce,
                    ) => {
                        if let Some(blk) = tree.nodes(n).last()
                            && tree.kind(blk) == K::Block
                        {
                            structural_blocks.insert(blk);
                        }
                    }
                    // `#ir(!T = Base(a.Type)) -> T { IR }`: the types are folded by their nodes; the IR is DIL's
                    Some(BuiltinForm::IrTypeBind) => {
                        if let Some(ty) = tree.nodes(n).nth(1) {
                            skip_subtree(tree, side, ty);
                        }
                    }
                    // `#match`, `#for`: a branch is chosen (a body unrolled) per instance at compile time
                    Some(BuiltinForm::CtMatch | BuiltinForm::CtFor) => skip_descendants(tree, side, n),
                    Some(BuiltinForm::IrSnippet) => {
                        for c in tree.nodes(n).skip(1) {
                            if tree.kind(c) != K::None {
                                skip_subtree(tree, side, c);
                            }
                        }
                    }
                    // a loop clause's pattern is checked whole too, against what the iterable gives
                    Some(BuiltinForm::LoopClause) => {
                        let mut captures = tree.nodes(n);
                        if let (Some(root), Some(iterable)) = (captures.next(), captures.next()) {
                            self.subjects_bloom |= node_bloom_bit(root);
                            self.subjects.insert(root, (iterable, SubjectKind::Loop));
                            skip_descendants(tree, side, root);
                        }
                    }
                    // a `match` arm's pattern is checked whole at its root, against the scrutinee: its other nodes wait for it
                    Some(BuiltinForm::Match) => {
                        let mut captures = tree.nodes(n);
                        if let (Some(subject), Some(arm_list)) = (captures.next(), captures.next()) {
                            for arm in tree.nodes(arm_list) {
                                let mut arm_parts = tree.nodes(arm);
                                if let Some(root) = arm_parts.next() {
                                    self.subjects_bloom |= node_bloom_bit(root);
                                    self.subjects.insert(root, (subject, SubjectKind::Match));
                                    skip_descendants(tree, side, root);
                                }
                                if let Some(body) = arm_parts.nth(1)
                                    && tree.kind(body) == K::Block
                                {
                                    structural_blocks.insert(body);
                                }
                            }
                        }
                    }
                    None => {
                        use crate::syntax::forms::{Item, Kind as FormKind, Leaf};
                        let form = tree.form(n);
                        let cap_kinds = form.into_iter().flat_map(|f| {
                            f.items.iter().filter_map(|item| match item {
                                Item::Cap(_, k) => Some(k),
                                _ => None,
                            })
                        });
                        for (c, kind) in tree.nodes(n).zip(cap_kinds) {
                            if tree.kind(c) == K::Block {
                                structural_blocks.insert(c);
                            }
                            if matches!(
                                kind,
                                FormKind::Leaf(
                                    Leaf::Type | Leaf::Pat | Leaf::Iden | Leaf::Token | Leaf::Ssa | Leaf::IrRegion
                                )
                            ) {
                                skip_subtree(tree, side, c);
                            }
                        }
                    }
                    _ => {}
                },
                _ => {}
            }
        }
        if !raw_holes.is_empty() {
            // Build parent pointers once for this body so we can find each placeholder `_`'s curried expression root.
            self.parents.clear();
            self.parents.resize(end - start + 1, NodeId::INVALID);
            for pi in start..=end {
                let p = NodeId::new(pi as i32);
                for c in tree.nodes(p) {
                    let ci = c.index();
                    if ci >= start && ci <= end {
                        self.parents[ci - start] = p;
                    }
                }
            }
            self.parents_ready = true;
            let parent_of = |node: NodeId| -> Option<NodeId> {
                let p = *self.parents.get(node.index().checked_sub(start)?)?;
                p.is_valid().then_some(p)
            };
            // Reverse to ascending source order so multiple `_` placeholders map left-to-right to `$0`, `$1`, ...
            raw_holes.reverse();
            for h in raw_holes {
                if side.state(h) == NodeState::Skipped {
                    continue;
                }
                // `_` inside a `#if` compile-time condition (e.g. `#if Deref(T, _, .unsafe)`) is a trait/type hole, never a curried closure.
                let mut in_ct_cond = false;
                let mut anc = Some(h);
                while let Some(a) = anc {
                    if self.ct_conds.contains(&a) {
                        in_ct_cond = true;
                        break;
                    }
                    anc = parent_of(a);
                }
                if in_ct_cond {
                    side.set(h, NodeState::Skipped, None);
                    continue;
                }
                let Some(p) = parent_of(h) else { continue };
                let is_rest = tree.kind(h) == K::Rest;
                let mut cur = if is_rest {
                    if tree.kind(p) == K::Call && tree.child(p, 0) != h {
                        self.partial_calls.insert(p);
                        p
                    } else {
                        continue;
                    }
                } else if tree.kind(h) == K::Hole {
                    match tree.kind(p) {
                        K::Call if tree.child(p, 0) != h => {
                            self.partial_calls.insert(p);
                            p
                        }
                        K::NamedArg if tree.child(p, 1) == h => match parent_of(p) {
                            Some(gp) if tree.kind(gp) == K::Call => {
                                self.partial_calls.insert(gp);
                                gp
                            }
                            _ => continue,
                        },
                        _ => continue,
                    }
                } else {
                    // Wildcard `K::Name` (`_`): skip non-value positions (`_ := e`, `_ = e`, `x._`, `_ = val`, `_;`, bare `_`).
                    match tree.kind(p) {
                        K::Var | K::Const if tree.child(p, 1) == h => continue,
                        K::Assign if tree.child(p, 0) == h => continue,
                        K::Member if tree.child(p, 1) == h => continue,
                        K::NamedArg | K::FieldInit if tree.child(p, 0) == h => continue,
                        K::Discard | K::Block | K::ExprBody => continue,
                        _ => h,
                    }
                };
                // Walk upward through contiguous expression wrappers (`_ > 0`, `_ * 2 + 1`, `_.len()`, `(_ + 1) * 2`,
                // `f(1, _) + 2`, `_[0]`, `-_`, `(_, 1)`), stopping at call-argument / statement / closure boundaries.
                while let Some(up) = parent_of(cur) {
                    let ascend = match tree.kind(up) {
                        K::Binary
                        | K::Prefix
                        | K::Postfix
                        | K::Paren
                        | K::Member
                        | K::Index
                        | K::Tuple
                        | K::Array
                        | K::StructLit
                        | K::ImplicitStruct
                        | K::Is
                        | K::NotIs => true,
                        K::Call => tree.child(up, 0) == cur,
                        _ => false,
                    };
                    if ascend {
                        cur = up;
                    } else {
                        break;
                    }
                }
                if cur == h {
                    continue;
                }
                let owner = cur;
                let entry = self.shorthand_blocks.entry(owner).or_insert(ShorthandClosure {
                    min_arity: 0,
                    params: None,
                    poisoned: false,
                });
                self.curried_exprs.insert(owner);
                if !is_rest {
                    let idx = entry.min_arity;
                    entry.min_arity += 1;
                    self.pos_owners.insert(h, PosOwner::Block { owner, index: idx });
                    side.set_hole_index(h, idx as u16);
                }
            }
        }
    }

    /// Visits the deferred nodes (in id order), then goes on from the cursor. The keys still waited on; none when the
    /// body is done.
    pub fn resume(c: &mut Checker<'_>) -> SmallVec<[Key; 4]> {
        loop {
            let mut keys = SmallVec::new();
            let before = c.walk.deferred.len();
            let finished_before = c.walk.finished.len();
            let ret_before = c.walk.closure_ret.len();
            if before > 0 {
                let deferred = std::mem::take(&mut c.walk.deferred);
                let arms_bloom = c.walk.arms_bloom;
                let mut waiting_arm = false;
                for n in deferred {
                    c.one(n, &mut keys);
                    if c.side.state(n) == NodeState::Deferred
                        && (((arms_bloom & node_bloom_bit(n)) != 0 && c.walk.arms.contains_key(&n))
                            || is_ct_guard(c, n))
                    {
                        waiting_arm = true;
                    }
                }
                if waiting_arm && !keys.is_empty() {
                    return keys;
                }
            }
            let mut progressed = c.walk.deferred.len() < before
                || c.walk.finished.len() > finished_before
                || c.walk.closure_ret.len() > ret_before;
            let unit = c.unit();
            if c.walk.jumps.is_empty() {
                let arms_bloom = c.walk.arms_bloom;
                while c.walk.cursor <= c.walk.end {
                    let n = NodeId::new(c.walk.cursor as i32);
                    c.walk.cursor += 1;
                    progressed = true;
                    if c.side.state(n) == NodeState::Unvisited {
                        let maybe_arm = (arms_bloom & node_bloom_bit(n)) != 0;
                        if !maybe_arm {
                            match c.tree.kind(n) {
                                K::Block
                                    if c.walk.special_blocks_bloom == 0
                                        && !(n.index() == c.walk.end
                                            && (c.s.entities.is_computed(c.me)
                                                || c.instance.as_ref().is_some_and(|of| of.run.is_some())))
                                        && c.tree.nodes(n).all(|ch| {
                                            !matches!(
                                                c.side.state(ch),
                                                NodeState::Soft | NodeState::Deferred | NodeState::Unvisited
                                            )
                                        }) =>
                                {
                                    c.side.set(n, NodeState::Done, Some(unit));
                                    continue;
                                }
                                K::Discard
                                    if !matches!(
                                        c.side.state(c.tree.child(n, 0)),
                                        NodeState::Soft | NodeState::Deferred | NodeState::Unvisited
                                    ) =>
                                {
                                    c.side.set(n, NodeState::Done, Some(unit));
                                    continue;
                                }
                                K::Name
                                | K::None
                                | K::List
                                | K::NamedArg
                                | K::FieldInit
                                | K::StructBase
                                | K::ClosureParams
                                | K::CaptureList
                                | K::CaptureRest
                                | K::Params
                                | K::Unit
                                | K::Defer
                                | K::InterpText
                                | K::SpecText
                                | K::Ssa => {
                                    c.side.set(n, NodeState::Done, Some(unit));
                                    continue;
                                }
                                K::Int | K::Real | K::ImplicitMember => {
                                    c.side.set(n, NodeState::Soft, None);
                                    continue;
                                }
                                // (with a base it has a type of its own: checked)
                                K::ImplicitStruct if !c.tree.nodes(n).any(|i| c.tree.kind(i) == K::StructBase) => {
                                    c.side.set(n, NodeState::Soft, None);
                                    continue;
                                }
                                _ => {}
                            }
                        }
                        c.one(n, &mut keys);
                        // an instance's `if` arm whose condition isn't decided yet: its arms wait for it (one it rules out isn't
                        // checked)
                        if !keys.is_empty()
                            && c.side.state(n) == NodeState::Deferred
                            && ((maybe_arm && c.walk.arms.contains_key(&n)) || is_ct_guard(c, n))
                        {
                            return keys;
                        }
                    }
                }
            } else {
                let arms_bloom = c.walk.arms_bloom;
                while c.walk.cursor <= c.walk.end {
                    if let Some(&to) = c.walk.jumps.get(&c.walk.cursor) {
                        c.walk.cursor = to;
                    }
                    let n = NodeId::new(c.walk.cursor as i32);
                    c.walk.cursor += 1;
                    progressed = true;
                    if c.side.state(n) == NodeState::Unvisited {
                        c.one(n, &mut keys);
                    }
                    if !keys.is_empty()
                        && c.side.state(n) == NodeState::Deferred
                        && (((arms_bloom & node_bloom_bit(n)) != 0 && c.walk.arms.contains_key(&n))
                            || is_ct_guard(c, n))
                    {
                        return keys;
                    }
                }
            }
            // a node waits on another of this body (a closure's body on the type its reader gives its parameters):
            // what moved may let it go on now
            if c.walk.deferred.is_empty() || (!progressed && !keys.is_empty()) {
                if c.walk.is_done() && c.walk.problems.is_empty() {
                    c.check_pending_gpu_calls();
                    c.check_gpu_types();
                    if c.walk.problems.is_empty() {
                        if let Err(wait_keys) = crate::profile::span("fe.check.modes", || c.check_modes()) {
                            return wait_keys;
                        }
                        if let Err(wait_keys) = crate::profile::span("fe.check.moves", || c.check_moves()) {
                            return wait_keys;
                        }
                        c.check_missing_return();
                    }
                }
                return keys;
            }
            if !progressed && !c.unstick() {
                if c.walk.is_done() && c.walk.problems.is_empty()
                    && let Err(wait_keys) = crate::profile::span("fe.check.modes", || c.check_modes()).and_then(|()| crate::profile::span("fe.check.moves", || c.check_moves()))
                {
                    return wait_keys;
                }
                return keys;
            }
        }
    }

    #[inline]
    pub fn is_done(&self) -> bool {
        self.deferred.is_empty() && self.cursor > self.end
    }
}

#[inline]
fn skip_subtree(tree: &Tree, side: &mut Side, root: NodeId) {
    for j in first(tree, root).index()..=root.index() {
        side.set(NodeId::new(j as i32), NodeState::Skipped, None);
    }
}

#[inline]
fn skip_descendants(tree: &Tree, side: &mut Side, root: NodeId) {
    for j in first(tree, root).index()..root.index() {
        side.set(NodeId::new(j as i32), NodeState::Skipped, None);
    }
}

impl Checker<'_> {
    /// Truncates every enclosing `K::Block` from `at` up to `stop_at` (inclusive), marking all
    /// sibling statements after `at`'s enclosing statement as skipped in both checker and desugarer.
    pub(super) fn cut_enclosing_ct_blocks(&mut self, at: NodeId, stop_at: NodeId) {
        let mut cur = at;
        loop {
            let Some(p) = self.parent(cur) else {
                break;
            };
            if self.tree.kind(p) == K::Block {
                let mut found_idx = None;
                for (idx, child) in self.tree.nodes(p).enumerate() {
                    if found_idx.is_some() {
                        skip_subtree(self.tree, self.side, child);
                    } else if child == cur {
                        found_idx = Some(idx);
                    }
                }
                if let Some(cut) = found_idx {
                    self.side.set_ct_block_cut(p, cut);
                }
            }
            if p == stop_at {
                break;
            }
            cur = p;
        }
    }

    /// Checks `#continue` / `#break` inside `#for`: validates it is not inside a runtime branch/loop,
    /// records the compile-time exit, and skips all subsequent statements in enclosing `#for` blocks.
    pub(super) fn check_ct_loop_exit(&mut self, n: NodeId, exit: CtLoopExit) -> Visit {
        let label = match exit {
            CtLoopExit::Continue => "`#continue`",
            CtLoopExit::Break => "`#break`",
        };
        if !self.walk.in_ct_for {
            return self.report(
                n,
                Problem::Arguments(format!("{label} can only be used inside a `#for` loop")),
            );
        }
        let root = NodeId::new(self.walk.end as i32);
        let mut cur = n;
        while cur != root {
            let Some(p) = self.parent(cur) else {
                break;
            };
            let allowed = match self.tree.kind(p) {
                K::Block | K::Unsafe | K::Scoped | K::Discard | K::List | K::Var | K::Const => true,
                K::Form => matches!(
                    self.tree.builtin_form(p),
                    Some(BuiltinForm::CtIf | BuiltinForm::ElseIf | BuiltinForm::CtMatch)
                ),
                _ => false,
            };
            if !allowed {
                return self.report(
                    n,
                    Problem::Arguments(format!("{label} cannot be used inside a runtime branch or loop")),
                );
            }
            cur = p;
        }
        self.walk.ct_loop_exit = Some(exit);
        self.cut_enclosing_ct_blocks(n, root);
        Visit::Done(self.unit())
    }
}

/// Whether the RHS of a local `name :: value` declaration is evaluated at compile time via `Folder`.
/// (Function/closure literals and `#run` expressions have their own checking/VM paths.)
#[inline]
pub(super) fn is_ct_const_rhs(tree: &Tree, value: NodeId) -> bool {
    !matches!(
        tree.kind(value),
        K::None | K::Hole | K::Fn | K::Closure | K::MoveClosure | K::Run
    )
}

/// Whether `n` is a compile-time constant or guard statement (`pat :: expr else { ... }` or `x :: expr`)
/// that must resolve before subsequent statements in its enclosing block are checked.
#[inline]
fn is_ct_guard(c: &Checker<'_>, n: NodeId) -> bool {
    match c.tree.kind(n) {
        K::ConstElse => true,
        K::Const => is_ct_const_rhs(c.tree, c.tree.child(n, 3)),
        _ => false,
    }
}

/// The first node of `n`'s subtree: post-order puts it first.
#[inline]
pub(crate) fn first(tree: &Tree, mut n: NodeId) -> NodeId {
    while let Some(c) = tree.nodes(n).next() {
        n = c;
    }
    n
}

impl<'a> Checker<'a> {
    /// Call-site file that instantiated the current generic instance, if different from `self.walk.file`.
    #[inline]
    pub(super) fn instance_call_site(&self) -> Option<FileId> {
        let of = self.instance.as_deref()?;
        let ie = self.s.entities.instance(of)?;
        self.s.entities.instance_call_site(ie).filter(|&f| f != self.walk.file)
    }
    #[inline]
    fn one(&mut self, n: NodeId, keys: &mut SmallVec<[Key; 4]>) {
        match self.visit(n) {
            Visit::Done(t) => {
                self.side.set(n, NodeState::Done, Some(t));
                if (self.walk.arms_bloom & node_bloom_bit(n)) != 0
                    && (self.instance.is_some() || self.walk.ct_conds.contains(&n))
                    && self.walk.arms.contains_key(&n)
                    && let Some(k) = self.decide_arm(n)
                {
                    // what the condition names isn't made yet: it waits, and its arms with it
                    self.side.set(n, NodeState::Deferred, None);
                    self.walk.deferred.push(n);
                    if !keys.contains(&k) {
                        keys.push(k);
                    }
                }
            }
            Visit::Soft => self.side.set(n, NodeState::Soft, None),
            Visit::Error => self.side.set(n, NodeState::Poison, None),
            Visit::Wait(k) => {
                self.side.set(n, NodeState::Deferred, None);
                self.walk.deferred.push(n);
                if !keys.contains(&k) {
                    keys.push(k);
                }
            }
            Visit::Blocked => {
                self.side.set(n, NodeState::Deferred, None);
                self.walk.deferred.push(n);
            }
        }
    }

    fn visit(&mut self, n: NodeId) -> Visit {
        if (self.walk.subjects_bloom & node_bloom_bit(n)) != 0
            && let Some(&(subject, kind)) = self.walk.subjects.get(&n)
        {
            return self.pattern_root(n, subject, kind);
        }
        if !self.walk.curried_exprs.is_empty() && self.walk.curried_exprs.contains(&n) {
            return self.visit_curried_expr(n);
        }
        self.visit_expr_kind(n)
    }

    pub(super) fn visit_expr_kind(&mut self, n: NodeId) -> Visit {
        let t = self.tree;
        match t.kind(n) {
            // read by the node that reads them
            K::Name | K::None => {
                self.side.set(n, NodeState::Skipped, None);
                Visit::Done(self.unit())
            }
            // `b'a'` is a `u8` already; `5` and `'a'` wait for what reads them
            K::Char if t.token(n).is_some_and(|at| crate::syntax::is_byte_literal(self.tokens, at)) => {
                Visit::Done(self.u8_type())
            }
            K::Int | K::Char => Visit::Soft,
            K::Bool => match self.default_type(DefaultType::Bool) {
                Ok(b) => Visit::Done(b),
                Err(v) => v,
            },
            K::Str => self.string_literal(n),
            K::Paren => match self.value(t.child(n, 0)) {
                Ok(Val::Typed(ty)) => Visit::Done(ty),
                Ok(_) => Visit::Soft,
                Err(v) => v,
            },
            K::Capture => {
                self.side.set(t.child(n, 1), NodeState::Skipped, None);
                match self.value(t.child(n, 0)) {
                    Ok(Val::Typed(ty)) => Visit::Done(ty),
                    Ok(_) => Visit::Soft,
                    Err(v) => v,
                }
            }
            K::Attributed => {
                self.side.set(t.child(n, 0), NodeState::Done, Some(self.unit()));
                if self.has_must_tailcall_attr(t.child(n, 0)) {
                    let inner = t.child(n, 1);
                    if t.kind(inner) != K::Call {
                        return self.report(
                            n,
                            Problem::MustTailPosition("`@tailcall(must)` can only be applied to a call expression")
                                .help("place `@tailcall(must)` directly before a function call in return position, e.g. `return @tailcall(must) f(x)`"),
                        );
                    }
                    if !self.is_in_tail_position(n) {
                        return self.report(
                            n,
                            Problem::MustTailPosition("`@tailcall(must)` call must be in tail position")
                                .help("return the call result directly (`return @tailcall(must) f(x)`) without wrapping it in another expression"),
                        );
                    }
                }
                self.visit(t.child(n, 1))
            }
            K::Directive => Visit::Done(self.unit()),
            K::Attrs | K::Attr => Visit::Done(self.unit()),
            K::Var => self.var(n),
            K::Const => self.local_const(n),
            // a call of `.circle(r)`: the enum it is given decides it
            K::Call if t.kind(t.child(n, 0)) == K::ImplicitMember => Visit::Soft,
            K::Call => self.call(n),
            K::Binary => self.operator(n),
            // `-1` is a literal of its own: it takes the type it is given, as `1` does
            K::Prefix if self.negative_literal_val(n).is_some() => Visit::Soft,
            // `-4i3`, `-128i8`, `-1i1024`: negated type-suffixed integer literal checked as a single signed literal
            K::Prefix if self.is_neg_suffixed_int(n) => self.neg_suffixed_int(n),
            // `&x` and `inout x`/`out x`/`in x`/`move x` are call-site markers, never standalone values
            K::Prefix if t.token(n).is_some_and(|at| self.tokens.get_identifier(at) == self.s.common.amp) => {
                Visit::Soft
            }
            K::WithMode => Visit::Soft,
            K::Prefix => self.operator(n),
            K::Return => self.ret(n),
            K::Yield => self.yield_expr(n),
            K::ExprBody => {
                if n.index() < self.walk.end {
                    // Inline `fn(p) = expr`: the enclosing `K::Fn` checks `expr` against its own return type.
                    return Visit::Done(self.unit());
                }
                let value = t.child(n, 0);
                if self.header.result_bound.is_some() {
                    return match self.check_opaque_return(value) {
                        Ok(result) => {
                            if !matches!(
                                self.header.result_mode,
                                crate::types::header::Mode::In | crate::types::header::Mode::Inout
                            ) && let Err(v) = self.check_not_pinned_move(value, result)
                            {
                                return v;
                            }
                            Visit::Done(self.unit())
                        }
                        Err(v) => v,
                    };
                }
                let result = self.result();
                match self.expect(value, result) {
                    Ok(()) => {
                        if !matches!(self.header.result_mode, crate::types::header::Mode::In | crate::types::header::Mode::Inout)
                            && let Err(v) = self.check_not_pinned_move(value, result)
                        {
                            return v;
                        }
                        Visit::Done(self.unit())
                    }
                    Err(v) => v,
                }
            }
            K::Form => self.form(n),
            K::Discard => {
                let inner = t.child(n, 0);
                match self.side.state(inner) {
                    NodeState::Deferred | NodeState::Unvisited => return Visit::Blocked,
                    NodeState::Soft => {
                        if let Ok(v) = self.value(inner)
                            && !matches!(v, Val::Opaque(o) if !self.walk.by_result.contains_key(&o))
                            && let Err(visit) = self.settle(inner, v)
                        {
                            return visit;
                        }
                    }
                    _ => {}
                }
                Visit::Done(self.unit())
            }
            K::Block => self.block(n),
            K::List | K::NamedArg | K::FieldInit | K::StructBase => Visit::Done(self.unit()),
            K::Spread => match self.value(self.tree.child(n, 0)) {
                Ok(Val::Typed(t)) => Visit::Done(t),
                Ok(_) => Visit::Soft,
                Err(v) => v,
            },
            K::ArgSplice => match self.value(self.tree.child(n, 0)) {
                Ok(Val::Typed(t)) => {
                    if let Err(v) = self.check_splice_source_visible(n, t) {
                        return v;
                    }
                    Visit::Done(t)
                }
                Ok(_) => Visit::Soft,
                Err(v) => v,
            },
            K::ImplicitMember => Visit::Soft,
            K::ImplicitStruct => self.implicit_struct(n),
            K::KeyPath => self.keypath_visit(n),
            K::Member => self.member_read(n),
            K::ClosureParam => self.closure_param(n),
            K::CaptureItem => self.capture_item(n),
            K::CaptureList | K::CaptureRest => Visit::Done(self.unit()),
            K::Closure => self.closure(n),
            // (typed by the `??` it is the right side of)
            K::Handler => Visit::Done(self.unit()),
            K::Binder if self.tree.is_error_name(self.tokens, n) => self.error_name(n),
            K::ClosureParams | K::Params => Visit::Done(self.unit()),
            K::MoveClosure => self.move_closure(n),
            K::PositionalParam | K::Hole => self.positional_param(n),
            K::Rest => Visit::Done(self.unit()),
            K::Param | K::VariadicParam => self.inline_fn_param(n),
            K::Fn => self.inline_fn(n),
            K::StructLit => self.struct_lit(n),
            K::Assign => self.assign(n),
            K::Break => self.break_(n),
            K::Continue => self.continue_(n),
            K::Labeled => self.labeled(n),
            K::Defer => Visit::Done(self.unit()),
            K::Pre => self.pre(n),
            K::Post => self.post(n),
            K::Decreases | K::Increases => self.measure(n),
            K::ResultName => Visit::Done(self.header.result.unwrap_or_else(|| self.unit())),
            K::Unsafe | K::Scoped => self.unsafe_(n),
            K::Is | K::NotIs => self.is(n),
            K::LetElse => self.let_else(n),
            K::ConstElse => self.check_const_else(n),
            K::Real => Visit::Soft,
            K::Suffixed => self.suffixed(n),
            K::Prefixed => self.prefixed(n),
            K::Ascribe => self.ascribe(n),
            K::Within | K::ArrayType | K::SliceType | K::VecType | K::TensorType | K::FnType => match self.fold_type(n) {
                Ok(_) => Visit::Done(self.s.types.type_type()),
                Err(v) => v,
            },
            K::Unit => Visit::Done(self.unit()),
            K::HashName
                if self.tree.tokens(n).any(|tok| {
                    self.tokens.get_kind(tok) == crate::syntax::Tok::Identifier
                        && matches!(self.s.stores.identifiers().get(self.tokens.get_identifier(tok)), "loc" | "known")
                }) =>
            {
                let is_loc = self.tree.tokens(n).any(|tok| {
                    self.tokens.get_kind(tok) == crate::syntax::Tok::Identifier
                        && self.s.stores.identifiers().get(self.tokens.get_identifier(tok)) == "loc"
                });
                if is_loc {
                    match self.s.well_known.loc {
                        Some(loc_e) => Visit::Done(self.s.entities.nominal_type(loc_e, &self.s.types)),
                        None => Visit::Done(self.s.types.error()),
                    }
                } else {
                    self.side.set(n, NodeState::Skipped, None);
                    Visit::Done(self.unit())
                }
            }
            K::Tuple => self.tuple(n),
            K::Array => self.array(n),
            K::Entry => Visit::Done(self.unit()),
            K::Dict => self.dict(n),
            K::Index => self.index(n),
            K::Postfix => self.postfix(n),
            K::Interp => self.interp(n),
            K::InterpText | K::SpecText => Visit::Done(self.unit()),
            K::Placeholder | K::FormatSpec => self.placeholder(n),
            K::Ssa => Visit::Done(self.unit()),
            K::Run => self.run(n),
            K::Insert => self.insert_expr(n),
            K::Quote => {
                let body = self.tree.child(n, 0);
                if self.tree.kind(body) == K::Block {
                    let bstart = first(self.tree, body).index();
                    let mut exprs: SmallVec<[NodeId; 4]> = SmallVec::new();
                    let mut k = body.index();
                    while k > bstart {
                        k -= 1;
                        let cur = NodeId::new(k as i32);
                        match self.tree.kind(cur) {
                            K::Quote | K::TokenQuote => k = first(self.tree, cur).index(),
                            K::Insert => {
                                let expr = self.tree.child(cur, 0);
                                if expr.is_valid() && self.tree.kind(expr) != K::None {
                                    exprs.push(expr);
                                }
                                k = first(self.tree, cur).index();
                            }
                            _ => {}
                        }
                    }
                    for expr in exprs.into_iter().rev() {
                        if let Err(v) = self.value(expr).and_then(|v| self.settle(expr, v)) {
                            return v;
                        }
                    }
                }
                match self.s.well_known.code {
                    Some(e) => Visit::Done(self.s.types.intern(crate::types::ty::Type::Nominal { entity: e, args: Box::new([]) })),
                    None => Visit::Done(self.unit()),
                }
            }
            K::TokenQuote => {
                let mut exprs: SmallVec<[NodeId; 4]> = SmallVec::new();
                for ins in self.tree.nodes(n) {
                    if self.tree.kind(ins) == K::Insert {
                        let expr = self.tree.child(ins, 0);
                        if expr.is_valid() && self.tree.kind(expr) != K::None {
                            exprs.push(expr);
                        }
                    }
                }
                for expr in exprs {
                    if let Err(v) = self.value(expr).and_then(|v| self.settle(expr, v)) {
                        return v;
                    }
                }
                match self.s.well_known.token_stream.stream {
                    Some(e) => Visit::Done(self.s.types.intern(crate::types::ty::Type::Nominal { entity: e, args: Box::new([]) })),
                    None => Visit::Done(self.unit()),
                }
            }
            kind => self.unchecked(n, kind.name()),
        }
    }

    // MARK: Units and types

    #[inline]
    pub(super) fn header(&self, e: EntityId) -> Result<&'a Header, Visit> {
        match self.stages.check_stage(UnitId::Entity(e), EntityStage::Header) {
            Ok(()) => {
                let s: &'a Session = self.s;
                s.entities.header(e).ok_or(Visit::Error)
            }
            Err(None) => Err(Visit::Error),
            Err(Some(key)) => Err(Visit::Wait(key)),
        }
    }

    #[inline]
    pub(super) fn declared_key(&self, f: FileId) -> Key {
        self.stages.key(UnitId::File(f), FileStage::Declared)
    }

    /// Module-level name lookup with session cache for `Lookup::Found` hits (arch section 9).
    #[inline]
    pub(super) fn lookup_module(&mut self, id: IdentifierId) -> crate::names::scope::Lookup {
        use crate::names::scope::{Lookup, lookup};
        if let Some(hit) = self.caches.lookups.get(&(self.walk.file, id)) {
            return Lookup::Found(SmallVec::from_slice(hit));
        }
        let res = lookup(&self.s.sources, &self.s.entities, self.walk.file, id);
        if let Lookup::Found(ref ids) = res {
            self.caches.lookups.insert((self.walk.file, id), SmallVec::from_slice(ids));
        }
        res
    }

    /// Did-you-mean suggestion for an unknown module-level name; call only when emitting a diagnostic.
    pub(super) fn suggest_module(&self, id: IdentifierId) -> Option<String> {
        crate::names::scope::suggest_in_scope(&self.s.sources, &self.s.entities, self.walk.file, id)
    }

    /// The type the library binds to a default literal path.
    #[inline]
    pub(super) fn default_type(&mut self, which: DefaultType) -> Result<TypeId, Visit> {
        let entity = match which {
            DefaultType::Bool => self.s.well_known.default_bool,
            DefaultType::Char => self.s.well_known.default_char,
            DefaultType::String => self.s.well_known.default_string,
            DefaultType::Float => self.s.well_known.default_float,
            DefaultType::Interp => self.s.well_known.default_interp,
        };
        let Some(e) = entity else {
            let at = self.tokens_at(NodeId::new(self.walk.cursor.saturating_sub(1) as i32));
            self.walk.problems.push((at, Problem::NoDefault(which.path())));
            return Err(Visit::Error);
        };
        match self.header(e)? {
            Header::Constant(CtValue::Type(t)) => Ok(*t),
            _ => Err(Visit::Error),
        }
    }

    /// Calls `@compiler(Literal.default.int)` (`defaultIntType($bits: usize, $signed: bool) -> type`) — or reads a
    /// plain type alias when tests bind a constant directly — caching `(bits, signed) -> TypeId`.
    pub(super) fn default_int_type(&mut self, bits: u32, signed: bool) -> Result<TypeId, Visit> {
        let bits = bits.max(1);
        if let Some(&ty) = self.caches.default_ints.get(&(bits, signed)) {
            return Ok(ty);
        }
        let Some(e) = self.s.well_known.default_int else {
            let at = self.tokens_at(NodeId::new(self.walk.cursor.saturating_sub(1) as i32));
            self.walk.problems.push((at, Problem::NoDefault("Literal.default.int")));
            return Err(Visit::Error);
        };
        let ty = match self.header(e)? {
            Header::Constant(CtValue::Type(t)) => *t,
            Header::Function(_) => {
                let env = self.env();
                let at_node = NodeId::new(self.walk.cursor.saturating_sub(1) as i32);
                let args = [CtValue::Int(i128::from(bits)), CtValue::Bool(signed)];
                let res = {
                    let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
                    folder.apply(&env, at_node, e, &args)
                };
                match res {
                    Ok(CtValue::Type(t)) => t,
                    Err(crate::comptime::fold::Stop::Wait(k)) => return Err(Visit::Wait(k)),
                    _ => return Err(Visit::Error),
                }
            }
            _ => return Err(Visit::Error),
        };
        self.caches.default_ints.insert((bits, signed), ty);
        Ok(ty)
    }

    /// Minimum bit width required to represent integer literal `v` in `signed` or unsigned form (`None` if not an int literal
    /// or if negative when `signed == false`).
    pub(super) fn int_val_bits(&self, v: Val, signed: bool) -> Option<u32> {
        match v {
            Val::Int(i) => {
                if !signed && i < 0 {
                    return None;
                }
                Some(crate::types::ty::int_required_bits_i128(i, signed))
            }
            Val::BigInt(lit) => {
                let (neg, at) = self.big_literal_parts(lit)?;
                if !signed && neg {
                    return None;
                }
                let mag = self.tokens.value_store.get_int(&self.tokens.get_int_literal(at));
                Some(crate::types::ty::int_required_bits_big(
                    mag.significant_bits(),
                    mag.count_ones() == Some(1),
                    neg,
                    signed,
                ))
            }
            _ => None,
        }
    }

    /// Updates `(max_s, max_u)` with the signed/unsigned bit-widths needed by integer literals inside `v`
    /// (recursing into nested deferred generic/operator calls like `1 + 0x8000_0000_0000_0000`).
    pub(super) fn collect_int_bits(&self, v: Val, max_s: &mut u32, max_u: &mut Option<u32>) {
        match v {
            Val::Int(_) | Val::BigInt(_) => {
                if let Some(sb) = self.int_val_bits(v, true) {
                    *max_s = (*max_s).max(sb);
                }
                match (*max_u, self.int_val_bits(v, false)) {
                    (Some(cur), Some(ub)) => *max_u = Some(cur.max(ub)),
                    _ => *max_u = None,
                }
            }
            Val::DeferredCall(c) => {
                if let Some(pending) = self.walk.deferred_calls.get(&c) {
                    for &(_, arg) in &pending.args {
                        self.collect_int_bits(arg, max_s, max_u);
                    }
                }
            }
            _ => {}
        }
    }

    /// Default integer type for a single integer literal value (`Val::Int` / `Val::BigInt`).
    pub(super) fn default_int_for(&mut self, v: Val) -> Result<TypeId, Visit> {
        let bits = self.int_val_bits(v, true).unwrap_or(1);
        self.default_int_type(bits, true)
    }

    #[inline(always)]
    pub(super) fn result(&self) -> TypeId {
        self.s.fn_result(self.me, self.header)
    }

    /// Infers/checks a return expression against an opaque `-> some Trait` return bound and publishes
    /// the concrete return type onto `Session::opaque_returns`.
    pub(super) fn check_opaque_return(&mut self, value: NodeId) -> Result<TypeId, Visit> {
        let Some((tr, ref tr_args)) = self.header.result_bound else {
            return Ok(self.result());
        };
        let tr_args = tr_args.clone();
        if let Some(known) = self.s.opaque_returns.get(&self.me).map(|r| *r) {
            self.expect(value, known)?;
            return Ok(known);
        }
        let v = self.value(value)?;
        let ty = self.settle(value, v)?;
        if ty != self.never() && ty != self.s.types.error() {
            let mut folder = crate::comptime::fold::Folder::with_caches(self.s, self.stages, self.caches);
            match crate::types::traits::satisfies_trait_args(&mut folder, self.walk.file, tr, &tr_args, ty) {
                Ok(true) => {}
                Ok(false) => {
                    let expected = self
                        .s
                        .entities
                        .get(tr)
                        .name
                        .map(|id| self.s.stores.identifiers().get(id))
                        .unwrap_or("trait");
                    let found = self.ty_name(ty);
                    return self.problem(value, Problem::Mismatch { expected: format!("some {expected}"), found });
                }
                Err(crate::comptime::fold::Stop::Wait(k)) => return Err(Visit::Wait(k)),
                Err(_) => return Err(Visit::Error),
            }
        }
        self.s.opaque_returns.insert(self.me, ty);
        Ok(ty)
    }

    #[inline(always)]
    pub(super) fn unit(&self) -> TypeId {
        self.s.types.unit()
    }

    #[inline(always)]
    pub(super) fn never(&self) -> TypeId {
        self.s.types.never()
    }

    #[inline]
    pub(super) fn ty_name(&self, t: TypeId) -> String {
        crate::types::display::name(self.s, t)
    }

    pub(super) fn text(&self, n: NodeId) -> String {
        self.tree
            .token(n)
            .map(|t| self.tokens.get_token_text(t).into_owned())
            .unwrap_or_default()
    }

    #[inline(always)]
    pub(super) fn tokens_at(&self, n: NodeId) -> TokenIndex {
        self.tree.span(n).start_index()
    }

    pub(super) fn format_callee(&self, desc: CalleeDesc) -> String {
        let ids = self.s.stores.identifiers();
        match desc {
            CalleeDesc::Op(id) => format!("`{}`", ids.get(id)),
            CalleeDesc::Name(n) => format!("`{}`", self.text(n)),
            CalleeDesc::Method(id) => format!("`.{}`", ids.get(id)),
            CalleeDesc::Static(base, id) => format!("`{}.{}`", self.text(base), ids.get(id)),
            CalleeDesc::Literal(s) => s.to_string(),
        }
    }

    // MARK: Problems

    /// Attaches `n`'s full single-line CST span length to `p` unless `p` already carries an
    /// explicit length or pre-built `Diagnostic`.
    fn with_node_len(&self, n: NodeId, p: Problem) -> Problem {
        if matches!(p, Problem::MarkerLen(..) | Problem::Diagnostic(..) | Problem::Custom(..)) {
            return p;
        }
        let span = self.tree.span(n);
        if span.is_valid() {
            let len = crate::report::single_line_len(self.tokens, span.start_index(), span.end_index());
            let tok_len = self.tokens.get_token_text(span.start_index()).len();
            if len > tok_len {
                return p.marker_len(len);
            }
        }
        p
    }

    /// Location of an entity's declaration node, whether in this file or another file.
    pub(super) fn entity_decl_loc(&self, id: EntityId) -> Option<report::CheckLoc> {
        let ent = self.s.entities.get(id);
        if ent.file == self.walk.file {
            self.tree.span(ent.node).is_valid().then_some(report::CheckLoc::Node(ent.node))
        } else {
            self.s
                .sources
                .tree(ent.file)
                .span(ent.node)
                .is_valid()
                .then_some(report::CheckLoc::InFile { file: ent.file, node: ent.node })
        }
    }

    pub(super) fn problem<T>(&mut self, n: NodeId, p: Problem) -> Result<T, Visit> {
        let at = self.tokens_at(n);
        let p = self.with_node_len(n, p);
        self.walk.problems.push((at, p));
        Err(Visit::Error)
    }

    /// Emit a diagnostic directly through `dark_lang_diagnostics::emitter::Emitter<CheckLoc>`.
    ///
    /// `CheckLocConverter` resolves `NodeId`, `TokenIndex`, token ranges, and cross-file
    /// `CheckLoc::InFile { file, node }` spans automatically — no manual marker-length bookkeeping.
    pub(super) fn emit_error<T>(
        &mut self,
        at: TokenIndex,
        f: impl FnOnce(&dark_lang_diagnostics::emitter::Emitter<'_, report::CheckLoc>) -> std::io::Result<()>,
    ) -> Result<T, Visit> {
        let capture = std::sync::Arc::new(report::CaptureConsumer::default());
        let consumer: std::sync::Arc<dyn dark_lang_diagnostics::consumer::Consumer> = capture.clone();
        let converter = report::CheckLocConverter::new(&self.s.sources, self.tokens, self.tree);
        let emitter = dark_lang_diagnostics::emitter::Emitter::with_registry(
            &consumer,
            &converter,
            self.s.codes.clone(),
        );
        f(&emitter).expect("emits");
        for diag in capture.take() {
            self.walk.problems.push((at, Problem::Diagnostic(Box::new(diag))));
        }
        Err(Visit::Error)
    }

    pub(super) fn report(&mut self, n: NodeId, p: Problem) -> Visit {
        let at = self.tokens_at(n);
        let p = self.with_node_len(n, p);
        self.walk.problems.push((at, p));
        Visit::Error
    }

    /// What isn't checked yet: reported once per body, the rest of it poisoned quietly.
    pub(super) fn unchecked(&mut self, n: NodeId, what: &str) -> Visit {
        if !self.walk.reported_unchecked {
            self.walk.reported_unchecked = true;
            return self.report(n, Problem::NotCheckedYet(what.to_string()));
        }
        Visit::Error
    }

    /// `#run e`: `e`'s type, once it ran (its entity's `Runnable`); its value is what lowering writes here.
    /// Whether the `#run` expression `inner` reads a `$` parameter of the function whose body is being checked: such a
    /// `#run` is computed once per instance of the function (with that instance's binders), not once.
    fn run_reads_comptime_params(&self, inner: NodeId) -> bool {
        use crate::types::header::ParamKind;
        let mut names: SmallVec<[IdentifierId; 4]> = self
            .header
            .params
            .iter()
            .filter(|p| matches!(p.kind, ParamKind::Const | ParamKind::Bake))
            .map(|p| p.name)
            .collect();
        // and those declared in a parameter's type (`x: $T`, `x: Box($T)`), or by the `extend` around the function
        names.extend(self.header.params.iter().filter_map(|p| p.binder));
        names.extend(self.header.nested_binders.iter().copied());
        if let Some(extension) = self.extension
            && let Some(Header::Extension { binders, .. }) = self.s.entities.header(extension)
        {
            names.extend(binders.iter().copied());
        }
        if names.is_empty() {
            return false;
        }
        let t = self.tree;
        let mut first = inner;
        while let Some(c) = t.nodes(first).next() {
            first = c;
        }
        (first.index()..=inner.index()).any(|i| {
            let n = NodeId::new(i as i32);
            t.kind(n) == K::Name && t.token(n).is_some_and(|at| names.contains(&self.tokens.get_identifier(at)))
        })
    }

    fn run(&mut self, n: NodeId) -> Visit {
        let inner = self.tree.child(n, 0);
        // a `#run` that reads the function's `$` parameters: nothing to compute in the generic body, and one run per
        // instance in an instance's
        if self.params != NodeId::INVALID && self.run_reads_comptime_params(inner) {
            let Some(of) = self.instance.clone() else {
                return Visit::Done(self.s.types.deferred());
            };
            let e = self.s.entities.get_or_create_run_instance(self.stages, &of, inner);
            match self.stages.check_stage(UnitId::Entity(e), EntityStage::Runnable) {
                Ok(()) => {}
                Err(None) => return Visit::Error,
                Err(Some(key)) => return Visit::Wait(key),
            }
            return match self.s.instance_sides.get(&e).and_then(|side| side.ty(inner)) {
                Some(t) => Visit::Done(t),
                None => Visit::Error,
            };
        }
        let e = self
            .s
            .entities
            .computed(self.walk.file, inner)
            .unwrap_or_else(|| self.s.entities.get_or_create_comptime(self.stages, self.walk.file, inner));
        match self.stages.check_stage(UnitId::Entity(e), EntityStage::Runnable) {
            Ok(()) => {}
            // its failure was reported where it is
            Err(None) => return Visit::Error,
            Err(Some(key)) => return Visit::Wait(key),
        }
        match self
            .s
            .entities
            .const_type(e)
            .or_else(|| self.side.ty(inner))
            .or_else(|| self.s.sides.get(&self.walk.file).and_then(|s| s.ty(inner)))
        {
            Some(t) => Visit::Done(t),
            None => Visit::Error,
        }
    }

    /// `e.(T)`: `e` fitted to `T`, as a typed local's value is (`n: T = e`): a call overloaded on its result picks by it, a
    /// literal takes it, a value of another type is a mismatch. Nothing is converted.
    fn ascribe(&mut self, n: NodeId) -> Visit {
        let (base, ty) = (self.tree.child(n, 0), self.tree.child(n, 1));
        let t = match self.fold_type_quiet_with_infer(ty) {
            Ok(Some(t)) => t,
            Ok(None) => {
                let p = Problem::Fold(FoldProblem::NotAType).help("`e.(T)` says which type `e` is: `zero().(i64)`");
                return self.report(ty, p);
            }
            Err(v) => return v,
        };
        let v = match self.value(base) {
            Ok(v) => v,
            Err(v) => return v,
        };
        match self.resolve_expected(base, v, t) {
            Ok(resolved) => Visit::Done(resolved),
            Err(v) => v,
        }
    }

    /// `sql"select 1"`, `re"a{x}"`: the string as the type the prefix names (through its `fromString`), or given to the
    /// `fn.prefix` it names (its one parameter's type is what the string becomes; its result is the value's type).
    fn prefixed(&mut self, n: NodeId) -> Visit {
        use crate::units::entity::{EntityKind, Flavour};
        let (name, text) = (self.tree.child(n, 0), self.tree.child(n, 1));
        let id = self.tokens.get_identifier(self.tree.token(name).expect("a prefix"));
        let found = match crate::names::scope::lookup_overloads(
            &self.s.sources,
            &self.s.entities,
            self.walk.file,
            id,
        ) {
            crate::names::scope::Lookup::Found(ids) => ids
                .into_iter()
                .find(|&e| self.s.entities.get(e).kind == EntityKind::Function(Flavour::Prefix)),
            crate::names::scope::Lookup::Wait(f) => return Visit::Wait(self.declared_key(f)),
            _ => None,
        };
        let (target, f) = match found {
            Some(f) => {
                let h = match self.header(f) {
                    Ok(Header::Function(h)) => h,
                    Ok(_) => return Visit::Error,
                    Err(v) => return v,
                };
                let [p] = h.params.as_slice() else {
                    let help = "a prefix function takes the string as its one parameter: `sql :: fn.prefix(text: str) -> Query`";
                    return self.report(name, Problem::NotAPrefix(self.text(name)).help(help));
                };
                (p.ty, Some((f, h.result.unwrap_or(self.unit()))))
            }
            _ => match self.fold_type_quiet(name) {
                Ok(Some(t)) if t != self.s.types.deferred() => (t, None),
                Err(v) => return v,
                _ => {
                    let help = "a prefix is a type the string becomes (`Path\"/tmp\"`) or a function declared `fn.prefix` (`sql :: fn.prefix(text: str) -> Query`, then `sql\"select 1\"`)";
                    return self.report(name, Problem::NotAPrefix(self.text(name)).help(help));
                }
            },
        };
        // the string becomes `target`: a plain one through `target`'s `fromString`, an interpolated one as any is
        if self.tree.kind(text) == K::Str {
            let hooks = match self.methods(target, self.s.common.from_string) {
                Ok(m) => m,
                Err(v) => return v,
            };
            let [hook] = hooks.as_slice() else {
                let ty = self.ty_name(target);
                let help = format!("a string becomes `{ty}` through `fromString`: `extend {ty} {{ fromString :: fn(bytes: Slice(u8)) -> Self = ... }}`");
                return self.report(n, Problem::Mismatch { expected: ty, found: "a string".into() }.help(help));
            };
            if let Err(v) = self.header(hook.f) {
                return v;
            }
            self.side.resolve(text, side::Resolution::Entity(hook.f));
            self.side.set(text, NodeState::Done, Some(target));
        } else {
            let v = match self.value(text) {
                Ok(v) => v,
                Err(v) => return v,
            };
            if let Err(v) = self.fit(text, v, target) {
                return v;
            }
        }
        match f {
            Some((f, result)) => {
                self.side.resolve(n, side::Resolution::Entity(f));
                Visit::Done(result)
            }
            None => Visit::Done(target),
        }
    }

    /// Resolves a suffix name (supporting optional `_` separator like `5_u3` / `100_ms`) to either a `fn.suffix`
    /// entity or a type.
    fn resolve_suffix_target(&mut self, name_node: NodeId) -> Result<SuffixTarget, Visit> {
        let raw_id = self.tokens.get_identifier(self.tree.token(name_node).expect("a suffix"));
        let raw_str = self.s.stores.identifiers().get(raw_id).to_owned();
        let stripped_id = raw_str
            .strip_prefix('_')
            .filter(|s| !s.is_empty())
            .map(|s| self.s.stores.identifiers().intern(s));
        let mut candidates: SmallVec<[IdentifierId; 2]> = SmallVec::new();
        candidates.push(raw_id);
        if let Some(sid) = stripped_id {
            candidates.push(sid);
        }
        for id in &candidates {
            let fns: SmallVec<[EntityId; 4]> = match crate::names::scope::lookup_overloads(
                &self.s.sources,
                &self.s.entities,
                self.walk.file,
                *id,
            ) {
                crate::names::scope::Lookup::Found(ids) => ids
                    .into_iter()
                    .filter(|&e| {
                        self.s.entities.get(e).kind
                            == crate::units::entity::EntityKind::Function(
                                crate::units::entity::Flavour::Suffix,
                            )
                    })
                    .collect(),
                crate::names::scope::Lookup::Wait(f) => return Err(Visit::Wait(self.declared_key(f))),
                _ => SmallVec::new(),
            };
            if !fns.is_empty() {
                return Ok(SuffixTarget::Fns(fns));
            }
        }
        for id in candidates {
            if let Some(&ty) = self.caches.type_names.get(&(self.walk.file, id)) {
                return Ok(SuffixTarget::Type(ty));
            }
            let found = match self.lookup_module(id) {
                crate::names::scope::Lookup::Found(ids) if ids.len() == 1 => Some(ids[0]),
                crate::names::scope::Lookup::Wait(f) => return Err(Visit::Wait(self.declared_key(f))),
                _ => None,
            };
            if let Some(e) = found {
                match self.s.entities.get(e).kind {
                    crate::units::entity::EntityKind::Struct
                    | crate::units::entity::EntityKind::Enum
                    | crate::units::entity::EntityKind::Union
                    | crate::units::entity::EntityKind::Trait => {
                        let ty = self.s.entities.nominal_type(e, &self.s.types);
                        self.caches.type_names.insert((self.walk.file, id), ty);
                        return Ok(SuffixTarget::Type(ty));
                    }
                    crate::units::entity::EntityKind::Constant => {
                        if let Header::Constant(CtValue::Type(ty)) = self.header(e)? {
                            let ty = *ty;
                            self.caches.type_names.insert((self.walk.file, id), ty);
                            return Ok(SuffixTarget::Type(ty));
                        }
                    }
                    _ => {}
                }
            } else {
                let env = self.env();
                let res = {
                    let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
                    folder.try_ident_resolver(&env, name_node, id)
                };
                match res {
                    Ok(Some(CtValue::Type(ty))) => {
                        self.caches.type_names.insert((self.walk.file, id), ty);
                        return Ok(SuffixTarget::Type(ty));
                    }
                    Err(crate::comptime::fold::Stop::Wait(k)) => return Err(Visit::Wait(k)),
                    _ => {}
                }
            }
        }
        Ok(SuffixTarget::Unknown)
    }

    /// True when `n` is a `K::Prefix("-")` wrapping a `K::Suffixed(K::Int, _)` whose child was deferred for negation.
    fn is_neg_suffixed_int(&self, n: NodeId) -> bool {
        let t = self.tree;
        if t.kind(n) != K::Prefix {
            return false;
        }
        let Some(op_tok) = t.token(n) else { return false };
        if self.tokens.get_kind(op_tok) != crate::syntax::Tok::Operator
            || self.tokens.get_identifier(op_tok) != self.s.common.minus
        {
            return false;
        }
        let Some(child) = t.nodes(n).next() else { return false };
        t.kind(child) == K::Suffixed
            && t.kind(t.child(child, 0)) == K::Int
            && self.side.state(child) == NodeState::Soft
    }

    /// Checks `-4i3`, `-128i8`, `-1i1024`: negates the integer literal before fitting the suffix type.
    fn neg_suffixed_int(&mut self, n: NodeId) -> Visit {
        let suffixed = self.tree.child(n, 0);
        let lit = self.tree.child(suffixed, 0);
        let name = self.tree.child(suffixed, 1);
        let at = self.tree.token(lit).expect("a literal's token");
        let neg_val = match self
            .tokens
            .value_store
            .get_int(&self.tokens.get_int_literal(at))
            .to_i128()
            .and_then(i128::checked_neg)
        {
            Some(v) => Val::Int(v),
            None => Val::BigInt(n),
        };
        match self.resolve_suffix_target(name) {
            Ok(SuffixTarget::Type(ty)) if ty != self.s.types.deferred() => {
                if matches!(self.s.types.get(ty), Type::Float { lanes: 1, scalable: false, .. }) {
                    self.side.set(lit, NodeState::Done, Some(ty));
                    self.side.set(suffixed, NodeState::Done, Some(ty));
                    return Visit::Done(ty);
                }
                match self.fit(n, neg_val, ty) {
                    Ok(()) => {
                        self.side.set(lit, NodeState::Done, Some(ty));
                        self.side.set(suffixed, NodeState::Done, Some(ty));
                        Visit::Done(ty)
                    }
                    Err(v) => v,
                }
            }
            Err(v) => v,
            _ => {
                let help = "a suffix is a type (`5u8`, `5_u3`, `2.5f32`) or a function declared `fn.suffix` (`ms :: fn.suffix(n: i64) -> Duration`, then `2ms`)";
                self.report(name, Problem::NotASuffix(self.text(name)).help(help))
            }
        }
    }

    /// Fits a literal `lit` to an explicit suffix target type (`2f32`, `2f`, `5u8`, `2.5ms`),
    /// allowing integer literals (`2f`, `2f32`) to construct scalar floats when explicitly suffixed.
    fn fit_suffix_lit(&mut self, lit: NodeId, v: Val, target: TypeId) -> Result<(), Visit> {
        if matches!(v, Val::Int(_) | Val::BigInt(_))
            && matches!(self.s.types.get(target), Type::Float { lanes: 1, scalable: false, .. })
        {
            self.side.set(lit, NodeState::Done, Some(target));
            return Ok(());
        }
        self.fit(lit, v, target)
    }

    /// `5u8`, `5_u3`, `2.5f`, `2f`, `2.5ms`: the literal of the type the suffix names, or given to the `fn.suffix` it
    /// names (its one parameter's type is what the literal takes; its result is the value's type).
    fn suffixed(&mut self, n: NodeId) -> Visit {
        let (lit, name) = (self.tree.child(n, 0), self.tree.child(n, 1));
        let v = match self.value(lit) {
            Ok(v) => v,
            Err(v) => return v,
        };
        let target = match self.resolve_suffix_target(name) {
            Ok(t) => t,
            Err(v) => return v,
        };
        match target {
            SuffixTarget::Fns(fns) => {
                let mut picked: Option<(EntityId, TypeId, TypeId)> = None;
                let mut fallback: Option<(EntityId, TypeId, TypeId)> = None;
                for &f in &fns {
                    let h = match self.header(f) {
                        Ok(Header::Function(h)) => h,
                        Ok(_) => continue,
                        Err(v) => return v,
                    };
                    let [p] = h.params.as_slice() else { continue };
                    let res = h.result.unwrap_or(self.unit());
                    if fns.len() == 1 {
                        picked = Some((f, p.ty, res));
                        break;
                    }
                    let exact = match v {
                        Val::Real(_) => matches!(self.s.types.get(p.ty), Type::Float { lanes: 1, scalable: false, .. }),
                        Val::Char(_) => self.is_char_ty(p.ty),
                        Val::Int(_) | Val::BigInt(_) => matches!(
                            self.s.types.get(p.ty),
                            Type::Int { lanes: 1, scalable: false, .. } | Type::Index { .. } | Type::Within { .. }
                        ),
                        _ => false,
                    };
                    if exact {
                        picked = Some((f, p.ty, res));
                        break;
                    }
                    if fallback.is_none()
                        && matches!(v, Val::Int(_) | Val::BigInt(_))
                        && matches!(self.s.types.get(p.ty), Type::Float { lanes: 1, scalable: false, .. })
                    {
                        fallback = Some((f, p.ty, res));
                    }
                }
                let Some((f, param_ty, result_ty)) = picked.or(fallback) else {
                    let help = "a suffix function takes the literal as its one parameter: `ms :: fn.suffix(n: i64) -> Duration`";
                    return self.report(name, Problem::NotASuffix(self.text(name)).help(help));
                };
                if let Err(v) = self.fit_suffix_lit(lit, v, param_ty) {
                    return v;
                }
                self.side.resolve(n, side::Resolution::Entity(f));
                Visit::Done(result_ty)
            }
            SuffixTarget::Type(ty) if ty != self.s.types.deferred() => {
                // If directly negated (`-4i3`, `-128i8`, `-1i1024`, `-2f32`), defer fitting to the enclosing `K::Prefix("-")`
                // so minimum signed values like `-4i3` / `-128i8` fit cleanly without failing on positive `4` / `128`.
                if self.tree.kind(lit) == K::Int
                    && let Some(parent) = self.parent(n)
                    && self.tree.kind(parent) == K::Prefix
                    && self.tree.token(parent).is_some_and(|op| {
                        self.tokens.get_kind(op) == crate::syntax::Tok::Operator
                            && self.tokens.get_identifier(op) == self.s.common.minus
                    })
                {
                    return Visit::Soft;
                }
                match self.fit_suffix_lit(lit, v, ty) {
                    Ok(()) => Visit::Done(ty),
                    Err(v) => v,
                }
            }
            _ => {
                let help = "a suffix is a type (`5u8`, `5_u3`, `2.5f32`) or a function declared `fn.suffix` (`ms :: fn.suffix(n: i64) -> Duration`, then `2ms`)";
                self.report(name, Problem::NotASuffix(self.text(name)).help(help))
            }
        }
    }

    /// Whether this body is the run-time version of a function whose only compile-time parameters are `$$` ones: no
    /// instance decides anything for it, its `$$` parameters are ordinary values, and `#known` of one is false.
    fn checks_runtime_version(&self) -> bool {
        use crate::types::header::ParamKind;
        self.instance.is_none()
            && self.extension.is_none()
            && self.header.params.iter().any(|p| p.kind == ParamKind::Bake)
            && self.header.params.iter().all(|p| {
                matches!(p.kind, ParamKind::Run | ParamKind::Bake)
                    && p.bound.is_none()
                    && p.binder.is_none()
                    && p.variadic.is_none()
                    && !self.s.types.has_param(p.ty)
            })
    }

    /// An `if` arm's condition in an instance, known at compile time (`if T == i32`): what it rules out is skipped, so
    /// it is not checked for this instance (Zig's rule: only the branch taken is analyzed).
    fn decide_arm(&mut self, cond: NodeId) -> Option<Key> {
        let (body, after) = self.walk.arms[&cond].clone();
        // a generic body's own check: what it can't fold is its instances' to decide
        let runtime_version = self.checks_runtime_version();
        let generic = self.instance.is_none() && !runtime_version && (self.header.has_generic_params || self.extension.is_some_and(|x| {
            matches!(self.s.entities.header(x), Some(Header::Extension { binders, .. }) if !binders.is_empty())
        }));
        let mut env = self.env();
        let env_mark = env.vars.len();
        let is_ct_if = self.walk.ct_conds.contains(&cond);
        let (folded, cond_problems, emitted) = {
            let call_site = self.instance_call_site();
            let mut folder = Folder::with_caches(self.s, self.stages, self.caches);
            folder.generic = self.instance.is_none() && !runtime_version;
            folder.silent = true;
            folder.call_site_file = call_site;
            let res = if is_ct_if {
                folder.fold_ct_cond_with_bindings(&mut env, cond).map(CtValue::Bool)
            } else {
                let r = folder.fold(&env, cond);
                // Runtime `if` conditions must never be folded using impure calls (e.g. reading
                // mutable/`@threadLocal` globals or calling impure externs).
                if folder.impure {
                    Err(crate::comptime::fold::Stop::Failed)
                } else {
                    r
                }
            };
            (res, folder.problems, folder.emitted_diags)
        };
        let folded = match folded {
            Err(crate::comptime::fold::Stop::Failed) if !generic && is_ct_if => {
                match self.try_eval_ct_on_vm(cond, &cond_problems) {
                    Ok(Some((v, _))) => Ok(v),
                    Ok(None) => Err(crate::comptime::fold::Stop::Failed),
                    Err(key) => Err(crate::comptime::fold::Stop::Wait(key)),
                }
            }
            other => other,
        };
        if !matches!(folded, Err(crate::comptime::fold::Stop::Wait(_))) {
            self.drain_emitted_diags(cond, emitted);
        }
        let holds = match folded {
            Ok(CtValue::Bool(holds)) => holds,
            Err(crate::comptime::fold::Stop::Wait(k)) => return Some(k),
            // a generic body's `#if` on its binders: each instance decides; until then no arm is checked
            Err(crate::comptime::fold::Stop::Generic | crate::comptime::fold::Stop::Failed) if generic && self.walk.ct_conds.contains(&cond) => {
                for r in std::iter::once(body).chain(after) {
                    for j in first(self.tree, r).index()..=r.index() {
                        let m = NodeId::new(j as i32);
                        if self.side.state(m) == NodeState::Unvisited {
                            self.side.set(m, NodeState::Skipped, None);
                        }
                    }
                }
                return None;
            }
            _ if self.walk.ct_conds.contains(&cond) => {
                self.report(cond, Problem::CtIfUnknown.help("`#if` picks its branch while compiling, so its condition can use constants, types and generic parameters (`T == i32`); for a choice at run time, write `if`"));
                return None;
            }
            _ => return None,
        };
        self.side.set_known(cond, holds);
        if holds && env.vars.len() > env_mark {
            // Register comptime pattern bindings from `#if expr is pat` so `then_body` reads them as constants.
            for (bname, bval) in &env.vars[env_mark..] {
                let bty = match env.var_types.iter().rev().find(|&&(k, _)| k == *bname) {
                    Some(&(_, t)) => t,
                    None => match self.ct_value_type(bval) {
                        Ok(t) => t,
                        Err(_) => continue,
                    },
                };
                self.walk.local_consts.push((*bname, bval.clone(), bty));
            }
            for j in first(self.tree, cond).index()..=cond.index() {
                let m = NodeId::new(j as i32);
                if self.tree.kind(m) == K::PatBind {
                    self.walk.ct_const_decls.insert(m);
                }
            }
        }
        let ruled_out: SmallVec<[NodeId; 4]> = if holds { after } else { [body].into_iter().collect() };
        for r in ruled_out {
            for j in first(self.tree, r).index()..=r.index() {
                let m = NodeId::new(j as i32);
                if self.side.state(m) == NodeState::Unvisited {
                    self.side.set(m, NodeState::Skipped, None);
                }
            }
        }
        None
    }

    /// Drains user-emitted compile-time diagnostics (`core.diag.Diag.emit()` / `core.meta.report(...)`)
    /// into this checker's problem list, returning `true` if any diagnostic had `Level.error`.
    pub(super) fn drain_emitted_diags(
        &mut self,
        call_node: NodeId,
        emitted: Vec<crate::comptime::diag::EmittedDiag>,
    ) -> bool {
        let mut had_error = false;
        let call_at = self.tree.span(call_node).start_index();
        for item in emitted {
            if item.diag.level == crate::comptime::value::CtDiagLevel::Error {
                had_error = true;
            }
            self.walk.problems.push((call_at, Problem::Custom(Box::new(item.diag))));
        }
        had_error
    }

    /// The value of `n`, the root of a computed argument (section 3), given its type: a literal its default.
    /// Settles a computed expression's value (a literal takes its default type). `Some(key)`: it needs a header that isn't
    /// made yet (an operator's, say), so the check waits and settles again; dropping that would leave the expression
    /// unchecked with nothing reported.
    pub fn settle_root(&mut self, n: NodeId) -> Option<crate::units::Key> {
        let settled = self.value(n).and_then(|v| self.settle(n, v));
        match settled {
            Ok(t) => self.side.set(n, NodeState::Done, Some(t)),
            Err(Visit::Wait(key)) => return Some(key),
            Err(_) => {}
        }
        None
    }

    pub(super) fn unchecked_val<T>(&mut self, n: NodeId, what: &str) -> Result<T, Visit> {
        Err(self.unchecked(n, what))
    }

    fn has_must_tailcall_attr(&self, attrs: NodeId) -> bool {
        use crate::syntax::Tok;
        let t = self.tree;
        let toks = self.tokens;
        let c = &self.s.common;
        let list: SmallVec<[NodeId; 2]> = if t.kind(attrs) == K::Attrs {
            t.nodes(attrs).collect()
        } else if t.kind(attrs) == K::Attr {
            smallvec::smallvec![attrs]
        } else {
            return false;
        };
        for attr in list {
            if t.kind(attr) != K::Attr {
                continue;
            }
            let head = t.child(attr, 0);
            let is_tc = t
                .token(head)
                .filter(|&tk| toks.get_kind(tk) == Tok::Identifier)
                .is_some_and(|tk| toks.get_identifier(tk) == c.tailcall);
            if !is_tc {
                continue;
            }
            if let Some(arg) = t.nodes(attr).nth(1) {
                let ident = match t.kind(arg) {
                    K::Name => t
                        .token(arg)
                        .filter(|&tk| toks.get_kind(tk) == Tok::Identifier)
                        .map(|tk| toks.get_identifier(tk)),
                    K::ImplicitMember => t
                        .tokens(arg)
                        .find(|&tk| toks.get_kind(tk) == Tok::Identifier)
                        .map(|tk| toks.get_identifier(tk)),
                    _ => None,
                };
                if ident.is_some_and(|id| id == c.must || id == c.always) {
                    return true;
                }
            }
        }
        false
    }

    fn is_in_tail_position(&self, target: NodeId) -> bool {
        let t = self.tree;
        let root = self.s.entities.get(self.me).node;
        let target_span = t.span(target);
        // Walk from the enclosing function root down to `target` using span containment (O(depth)).
        let mut chain: SmallVec<[NodeId; 16]> = SmallVec::new();
        let mut cur = root;
        while cur != target {
            chain.push(cur);
            let next = t.nodes(cur).find(|&ch| {
                if ch == target {
                    return true;
                }
                let sp = t.span(ch);
                sp.start_index() <= target_span.start_index()
                    && sp.end_index() >= target_span.end_index()
            });
            let Some(next) = next else {
                return true;
            };
            cur = next;
        }
        // Walk back up the ancestor chain from immediate parent toward the function root.
        let mut child = target;
        for &p in chain.iter().rev() {
            match t.kind(p) {
                K::Paren => child = p,
                K::Return | K::ExprBody | K::Fn => return true,
                K::Block => {
                    if t.nodes(p).last() != Some(child) {
                        return false;
                    }
                    child = p;
                }
                K::Form => child = p,
                _ => return false,
            }
        }
        true
    }
}
