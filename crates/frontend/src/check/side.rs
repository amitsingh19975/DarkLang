//! Side tables (frontend-arch.md sections 5.1 and 12.4): what the checker knows of each node of a file, dense vectors
//! by node id, sized once. A task writes only its own range; a parent reads its children's entries, already filled
//! because the walk is post-order.
//!
//! Layout: 9 bytes per node (`NodeState` 1 B + `TypeId` 4 B + `PackedRes` 4 B), well under section 11's 32 B/node gate.

use std::sync::Arc;

use dark_lang_common::index::Index;
use dark_lang_common::lexer::token_buffer::TokenIndex;

use crate::comptime::expansion::{ExpansionLoc, SpliceSpanMap};
use crate::comptime::value::{CtKeyPath, CtValue};
use crate::ids::{EntityId, FileId, TypeId};
use crate::syntax::NodeId;

#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum NodeState {
    #[default]
    Unvisited,
    /// An untyped literal: the parent gives it its type (section 5.3).
    Soft,
    /// It waits for another unit, or for a child or a local that waits.
    Deferred,
    Done,
    /// Its error was reported: what reads it reports nothing more.
    Poison,
    /// Not a value: a name its parent reads (a declaration's, a field's), or a type written in a body.
    Skipped,
}

/// What a name or a call resolved to.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Resolution {
    #[default]
    None,
    /// A local: its declaration node.
    Local(NodeId),
    /// The function's `i`-th parameter.
    Param(u16),
    Entity(EntityId),
}

/// The parameter `context` resolves to: the current context, which no header lists.
pub const CONTEXT_PARAM: u16 = u16::MAX;

/// 4-byte packed [`Resolution`] (2-bit tag in the high bits + 30-bit payload, arch 5.1).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(transparent)]
pub struct PackedRes(u32);

impl PackedRes {
    const TAG_SHIFT: u32 = 30;
    const PAYLOAD_MASK: u32 = (1 << 30) - 1;
    const TAG_NONE: u32 = 0;
    const TAG_LOCAL: u32 = 1;
    const TAG_PARAM: u32 = 2;
    const TAG_ENTITY: u32 = 3;

    #[inline(always)]
    pub fn pack(r: Resolution) -> Self {
        match r {
            Resolution::None => PackedRes(0),
            Resolution::Local(n) => {
                let raw = n.value() as u32;
                debug_assert!(raw <= Self::PAYLOAD_MASK);
                PackedRes((Self::TAG_LOCAL << Self::TAG_SHIFT) | raw)
            }
            Resolution::Param(i) => PackedRes((Self::TAG_PARAM << Self::TAG_SHIFT) | (i as u32)),
            Resolution::Entity(e) => {
                let raw = e.value() as u32;
                debug_assert!(raw <= Self::PAYLOAD_MASK);
                PackedRes((Self::TAG_ENTITY << Self::TAG_SHIFT) | raw)
            }
        }
    }

    #[inline(always)]
    pub const fn unpack(self) -> Resolution {
        let payload = self.0 & Self::PAYLOAD_MASK;
        match self.0 >> Self::TAG_SHIFT {
            Self::TAG_NONE => Resolution::None,
            Self::TAG_LOCAL => Resolution::Local(NodeId::new(payload as i32)),
            Self::TAG_PARAM => Resolution::Param(payload as u16),
            _ => Resolution::Entity(EntityId::new(payload as i32)),
        }
    }
}

/// How a `for` iterates its iterable (the checker found it): what desugaring calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Iteration {
    /// `next(inout self) -> Option(E)` until `.none`, on `iter(self)`'s iterator or the value itself.
    Next {
        iter: Option<EntityId>,
        iter_mode_binder: Option<u16>,
        iter_access: u8,
        next: EntityId,
    },
    /// 1D counted loop: `len(self)` and `index`/`at(self, i)` over `0..len`.
    Indexed {
        iter: Option<EntityId>,
        iter_mode_binder: Option<u16>,
        iter_access: u8,
        len: EntityId,
        at: EntityId,
        at_mode_binder: Option<u16>,
        by_ref: bool,
    },
    /// Rank-N counted loop: `shape(self) -> FixedArray(usize, R)` and `index`/`at(self, ...[R] i)`
    /// over `0..shape[0] × ... × 0..shape[R - 1]`.
    IndexedNd {
        iter: Option<EntityId>,
        iter_mode_binder: Option<u16>,
        iter_access: u8,
        shape: EntityId,
        at: EntityId,
        at_mode_binder: Option<u16>,
        rank: u32,
        by_ref: bool,
    },
}

/// Resolved dynamic-dispatch operation at a CST node (`Dyn`, `FromDyn`, `DynDispatch`, section 20).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DynInfo {
    /// Implicit or explicit coercion of expression `n` from `concrete` to `target_ty` (`Dyn(Tr)`, `FastWriter`, etc.).
    Coerce {
        concrete: TypeId,
        trait_entity: EntityId,
        target_ty: TypeId,
        owned: bool,
        /// Leading `Deref` steps (e.g. `Box(T) -> T` or `unsafe { Ptr(T).asDyn(Tr) } -> T`) applied
        /// to the source expression before constructing the borrowed dynamic container.
        deref: Option<Box<[DerefAction]>>,
    },
    /// Covariant trait upcast from a `DynDispatch(Sub)` container (e.g. `Dyn(Sub)` or `OwnedDyn(Sub)`)
    /// to borrowed `Dyn(Super)` where `Sub` refines `Super` (`Sub :: trait : Super`).
    Upcast {
        sub_trait: EntityId,
        super_trait: EntityId,
        slot: u32,
        target_ty: TypeId,
    },
    /// No-op `.asDyn(...)` on a receiver that already has the target dynamic container type (`d: Dyn(Tr) = d.asDyn()`).
    Identity,
    /// Virtual method call `d.foo(args...)` on a `DynDispatch(Tr)` container.
    Call {
        trait_entity: EntityId,
        slot: u32,
        receiver_mode: crate::types::header::Mode,
        param_modes: Box<[crate::types::header::Mode]>,
        result: TypeId,
    },
    /// Virtual field read `d.name` on a `DynDispatch(Tr)` container (from `r.field`).
    Field {
        trait_entity: EntityId,
        slot: u32,
        ty: TypeId,
    },
}

/// Checked function-local `@static` / `@threadLocal` variable declaration info.
#[derive(Clone, Debug)]
pub struct StaticLocalInfo {
    pub ty: TypeId,
    pub init: Option<CtValue>,
    pub thread_local: bool,
}

/// How a mode-polymorphic call binds its `$m` mode binder (`MODE_BINDERS + slot`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModeSource {
    /// Concrete `Access` variant (`0 = .in`, `1 = .inout`, `2 = .move`).
    Const(u8),
    /// Forwarded from an enclosing mode-polymorphic function's binder (`MODE_BINDERS + caller_slot`).
    Caller(u16),
}

/// How a deref step projects or consumes its operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DerefUseMode {
    /// Read-only projection (`Deref.deref` / `UnsafeDeref.deref`, or raw `Type::Ptr` load/addr).
    Read,
    /// Mutable place projection (`DerefMut.derefMut` / `UnsafeDerefMut.derefMut`, or raw `Type::Ptr` addr).
    Mut,
    /// Owning move-out (`DerefMove.derefMove`).
    Move,
}

/// One step in a resolved dereference chain (`.*`, field/method/index auto-deref, or safe call-site deref coercion).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DerefAction {
    /// Concrete `deref` witness function, or `None` for the internal raw `Type::Ptr`.
    pub method: Option<EntityId>,
    /// Synthetic `MODE_BINDERS + slot` index when `method` is mode-polymorphic (`$m`), else `None`.
    pub mode_binder: Option<u16>,
    /// Type produced by this dereference step (`Self.Target`).
    pub target_ty: TypeId,
    /// Whether this step borrows read-only, borrows mutably, or moves out.
    pub mode: DerefUseMode,
}

/// Resolved chain of 1+ dereference steps recorded on a CST node (`K::Postfix .*`, `K::Member`, `K::Call`, `K::Index`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DerefPlan {
    pub steps: smallvec::SmallVec<[DerefAction; 2]>,
}

/// One `asView` call step inside a resolved [`ViewCoerce`] chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ViewStep {
    /// Concrete `asView` witness entity.
    pub method: EntityId,
    /// Synthetic `MODE_BINDERS + slot` index when `method` is mode-polymorphic (`$m`), else `None`.
    pub mode_binder: Option<u16>,
    /// Output type produced by this `asView` step.
    pub target_ty: TypeId,
}

/// Resolved implicit coercion (safe `Deref` chain, transitive `View` chain up to 5 hops, or both)
/// recorded by the checker on a coerced expression/argument node for desugaring.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ViewCoerce {
    /// Leading safe `Deref` steps before any view calls (empty for pure `View`).
    pub deref_steps: smallvec::SmallVec<[DerefAction; 2]>,
    /// Ordered `asView` steps after `deref_steps` (empty for pure safe `Deref`).
    pub view_steps: smallvec::SmallVec<[ViewStep; 2]>,
    /// Target type after all deref + view steps.
    pub target_ty: TypeId,
    /// True when coercing for an `inout` parameter via `Deref(.inout)` / `View(_, .inout)`.
    pub mutable: bool,
}

/// One argument slot in a partial-application call (`f(_, a, ..)`, `f(a, .., b = 4)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartialSlot {
    /// Fixed to an argument expression node at the call site.
    Expr(NodeId),
    /// Supplied by closure parameter `idx` (`0`, `1`, ...) of type `ty`.
    Param(u16, TypeId),
    /// Uses the callee parameter's default value (index into `FnHeader::params`).
    Default(u16),
}

/// Resolved partial-application call plan recorded on `K::Call` nodes with `_` / `..`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PartialCallPlan {
    /// Target function entity (`None` when calling a `Type::Fn` value indirectly).
    pub callee: Option<EntityId>,
    /// Optional method receiver expression (`obj.f(1, ..)`).
    pub receiver: Option<NodeId>,
    /// Result type of the underlying call.
    pub body_ty: TypeId,
    /// Ordered runtime parameter slots (excluding `receiver` when `receiver.is_some()`).
    pub slots: smallvec::SmallVec<[PartialSlot; 6]>,
}

/// Resolved variadic call metadata recorded by the checker for desugaring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VariadicCall {
    /// Per-element type `T`.
    pub elem_ty: TypeId,
    /// Container type passed to the callee (`Slice(T)` or `FixedArray(T, N)`).
    pub container_ty: TypeId,
    /// True if the variadic parameter is a dynamic `Slice(T)`; false if it is a fixed `FixedArray(T, N)`.
    pub is_slice: bool,
}

/// Resolved call to an `@inline` function with a `@caller` return-scope parameter (`Return(R)`).
#[derive(Clone, Debug)]
pub struct CallerCallInfo {
    /// Target function entity (generic template or concrete function).
    pub f: EntityId,
    /// Concrete type binders for instantiating `f` (empty for non-generic `f`).
    pub binders: Box<[Option<TypeId>]>,
    /// Concrete compile-time value binders for instantiating `f`.
    pub const_binders: Box<[(u16, CtValue)]>,
    /// Concrete extension binders when `f` is an extension method.
    pub ext: Box<[CtValue]>,
    /// Parameter index of the `@caller` parameter in `f`.
    pub caller_param: u16,
    /// When the caller explicitly forwarded its own `@caller` param `j`, `Some(j)`;
    /// otherwise `None` (targets the caller's own enclosing function/closure return).
    pub forward_from: Option<u16>,
}

/// Checked splice value attached to a `K::Insert` node inside an expanded `#code { ... }` quote.
pub enum SpliceValue {
    /// Empty splice (`Code.empty()` / `#code {}`): desugars to `()`.
    Empty,
    /// A spliced expression residing in the caller's own syntax tree (already checked in caller's `Side`).
    CallerNode { node: NodeId, ty: TypeId },
    /// A spliced compile-time constant value (`str`, `int`, `bool`, `Loc`, `Slice`, `Record`, ...).
    Const { value: CtValue, ty: TypeId },
    /// A nested expanded `#code { ... }` quote.
    Nested(Box<CheckedQuote>),
}

/// A checked `#code { ... }` expansion, storing only the tiny `Side` slice for the quote's subtree
/// plus its rendered text and offset map for the single generated expansion file.
/// What a quote does with a caller's expression it inserts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpliceUse {
    Read,
    Move,
    /// Assigned, or passed `out`: it need not have a value before.
    Write,
}

#[derive(Clone, Copy, Debug)]
pub struct SpliceEffect {
    /// The caller's node.
    pub node: NodeId,
    pub usage: SpliceUse,
    /// Inserted in a loop of the quote, so done more than once.
    pub looped: bool,
}

pub struct CheckedQuote {
    /// What is done with the inserted caller expressions, in order; the move checker replays it at the macro call.
    pub effects: Box<[SpliceEffect]>,
    /// The caller's node whose value the quote gives, if it gives an inserted one.
    pub value: Option<NodeId>,
    pub file: FileId,
    pub body: NodeId,
    pub side: Side,
    pub splices: Box<[(NodeId, SpliceValue)]>,
    pub result_ty: TypeId,
    pub macro_name: String,
    pub caller_at: TokenIndex,
    pub rendered: String,
    pub span_map: SpliceSpanMap,
    /// Assigned deterministically on commit when appended to `Session::expansions`.
    pub exp_loc: Option<ExpansionLoc>,
}

/// Appends every [`CheckedQuote`] in `items` to `s.expansions` in deterministic order and stamps
/// its [`ExpansionLoc`] (and recursively for nested quotes).
pub(crate) fn register_side_expansions(
    s: &mut crate::session::Session,
    caller_file: FileId,
    items: &mut [(NodeId, ExpandedCode)],
) {
    if items.is_empty() {
        return;
    }
    let caller_name = s.sources.get(caller_file).text.id().to_owned();
    let caller_tokens = s.sources.lexed_arc(caller_file).clone();
    fn visit_quote(
        s: &mut crate::session::Session,
        caller_file: FileId,
        caller_name: &str,
        caller_tokens: &crate::syntax::Tokens,
        q: &mut CheckedQuote,
    ) {
        if q.exp_loc.is_none() {
            let line = caller_tokens.get_line_number_from_token_index(q.caller_at) + 1;
            let col = caller_tokens.get_column_number(q.caller_at);
            let loc = s.expansions.append(
                &q.macro_name,
                caller_file,
                caller_name,
                line,
                col,
                &q.rendered,
            );
            q.exp_loc = Some(loc);
        }
        for (_, splice) in q.splices.iter_mut() {
            if let SpliceValue::Nested(inner) = splice {
                visit_quote(s, caller_file, caller_name, caller_tokens, inner);
            }
        }
    }
    for (_, exp) in items.iter_mut() {
        match exp {
            ExpandedCode::Quote(q) => visit_quote(s, caller_file, &caller_name, &caller_tokens, q),
            ExpandedCode::Unrolled(arms) => {
                for arm in arms.iter_mut() {
                    if let Some(side) = Arc::get_mut(&mut arm.side) {
                        register_side_expansions(s, caller_file, &mut side.expansions);
                    }
                }
            }
            _ => {}
        }
    }
}

/// One checked instance of a `#match` arm or `#for` unrolled iteration in the same file.
#[derive(Clone)]
pub struct UnrolledArm {
    pub body: NodeId,
    pub side: Arc<Side>,
    pub result_ty: TypeId,
}

/// Compile-time `Code` expansion attached to a macro call, `#insert(...)`, or `#match`/`#for` CST node.
pub enum ExpandedCode {
    /// Expanded to nothing (`Code.empty()` / `#code {}`): type `()`, desugars to `Kind::Unit`.
    Empty,
    /// Expanded directly to an existing node in the caller's own tree (e.g. `fn(c: Code) -> Code = c`).
    CallerNode(NodeId),
    /// Name inside a synthetic `Code.parse` / `TokenStream.toCode` fragment resolved to a caller local declaration.
    CallerLocal(NodeId),
    /// Expanded to a compile-time constant value.
    Const(CtValue),
    /// Expanded to a checked `#code { ... }` quote with hygienic splices.
    Quote(Box<CheckedQuote>),
    /// Expanded to 0 or more checked instances of an in-file body (`#match` chosen arm or `#for` unrolled loop).
    Unrolled(Box<[UnrolledArm]>),
}

pub struct Side {
    /// Node-id base offset (`0` for a full-file side table; `start` for a per-body sliced table during parallel checks).
    pub base: usize,
    pub state: Vec<NodeState>,
    /// `TypeId::INVALID` when unset (4 bytes per node instead of `Option<TypeId>`'s 8).
    pub ty: Vec<TypeId>,
    pub res: Vec<PackedRes>,
    /// Each `for` clause's iterable -> how it iterates (flat `Vec` kept sorted by `NodeId` when committed in order,
    /// avoiding per-file `FastMap` hashing/rehashing during parallel check commit).
    pub iterations: Vec<(NodeId, Iteration)>,
    iterations_sorted: bool,
    /// An `if`/`#if` arm's condition known at compile time (`if T == i32`, `#if`): only the arm it picks is checked.
    pub known: Vec<(NodeId, bool)>,
    known_sorted: bool,
    /// Callees that name a closure which moves a value it captured: the call uses the closure up.
    pub consuming_calls: Vec<NodeId>,
    /// The generic parameters the bounds make `Copy` (`where Copy(T)`): their values are copied, never moved or dropped.
    pub copies: Vec<(EntityId, u16)>,
    /// Resolved key path metadata (`\Point.y`, `\.name`, `\Writer.write`, `\Option(i32).some`).
    pub keypaths: Vec<(NodeId, CtKeyPath)>,
    keypaths_sorted: bool,
    /// Resolved dynamic-dispatch coercions, virtual method calls, and virtual field reads.
    pub dyn_ops: Vec<(NodeId, DynInfo)>,
    dyn_ops_sorted: bool,
    pub static_locals: Vec<(NodeId, StaticLocalInfo)>,
    /// Resolved implicit `View` / `ViewMut` (and safe `Deref` / `DerefMut`) coercions.
    pub view_coerces: Vec<(NodeId, ViewCoerce)>,
    view_coerces_sorted: bool,
    /// Resolved dereference chains (`p.*`, `p.field`, `p.method()`, `p[i]`).
    pub deref_plans: Vec<(NodeId, DerefPlan)>,
    deref_plans_sorted: bool,
    /// Resolved compile-time mode binder `(MODE_BINDERS + slot, ModeSource)` for mode-polymorphic calls.
    pub call_modes: Vec<(NodeId, (u16, ModeSource))>,
    call_modes_sorted: bool,
    /// Resolved variadic call metadata (`...xs: T`, `...[N] xs: T`, `...[$N] xs: T`).
    pub variadic_calls: Vec<(NodeId, VariadicCall)>,
    variadic_calls_sorted: bool,
    /// Expanded compile-time `Code` macro calls and `#insert(...)` splices (empty for non-macro bodies).
    pub expansions: Vec<(NodeId, ExpandedCode)>,
    expansions_sorted: bool,
    /// Sparse per-closure lowering flags (`CLOSURE_ESCAPE_COPY`, `CLOSURE_VALUE`, `CLOSURE_THIN`).
    pub closure_flags: Vec<(NodeId, u8)>,
    closure_flags_sorted: bool,
    /// Body result type for curried placeholder expressions (`_ > 0`, `_ * 2 + 1`, `add(1, _)`):
    /// `Side::ty(n)` holds the outer `Type::Fn`, while this table holds the inner expression's type.
    pub curried_bodies: Vec<(NodeId, TypeId)>,
    curried_bodies_sorted: bool,
    /// Parameter index (`0`, `1`, ...) for each placeholder `_` node inside a curried expression.
    pub hole_indices: Vec<(NodeId, u16)>,
    hole_indices_sorted: bool,
    /// Resolved partial-application call plans (`f(_, a, ..)`, `f(a, .., b = 4)`, standalone `f(1, _)`).
    pub partial_calls: Vec<(NodeId, PartialCallPlan)>,
    partial_calls_sorted: bool,
    /// Resolved calls to functions taking a `@caller` return-scope parameter (always desugar-inlined).
    pub caller_calls: Vec<(NodeId, CallerCallInfo)>,
    caller_calls_sorted: bool,
    /// `K::Return` nodes targeting a `@caller` parameter (`return@ret v`) -> parameter index `u16`.
    pub caller_returns: Vec<(NodeId, u16)>,
    caller_returns_sorted: bool,
    /// `K::Block` nodes truncated early at compile time (`#continue`, `#break`, comptime `??`/`else` exit)
    /// -> inclusive index of the last live statement in that block.
    pub ct_block_cuts: Vec<(NodeId, u32)>,
    ct_block_cuts_sorted: bool,
}

/// Closure `in`-captures of `@copy` locals are promoted to by-value copies (closure escapes its scope).
pub const CLOSURE_ESCAPE_COPY: u8 = 1 << 0;
/// Closure lowers as an inline value struct (`some fn(...)`), not a 16-byte borrowed `{ fn_ptr, env_ptr }`.
pub const CLOSURE_VALUE: u8 = 1 << 1;
/// Captureless closure lowers as an 8-byte thin C function pointer (for `cc = .c` callbacks).
pub const CLOSURE_THIN: u8 = 1 << 2;

const _: () = {
    assert!(std::mem::size_of::<NodeState>() == 1);
    assert!(std::mem::size_of::<TypeId>() == 4);
    assert!(std::mem::size_of::<PackedRes>() == 4);
};

impl Side {
    pub fn new(nodes: usize) -> Self {
        Self::slice(0, nodes)
    }

    /// Creates a side table covering `[base .. base + nodes]`, used for lock-free per-body parallel checking.
    pub fn slice(base: usize, nodes: usize) -> Self {
        Side {
            base,
            state: vec![NodeState::Unvisited; nodes],
            ty: vec![TypeId::INVALID; nodes],
            res: vec![PackedRes::default(); nodes],
            iterations: Vec::new(),
            iterations_sorted: true,
            known: Vec::new(),
            consuming_calls: Vec::new(),
            copies: Vec::new(),
            known_sorted: true,
            keypaths: Vec::new(),
            keypaths_sorted: true,
            dyn_ops: Vec::new(),
            dyn_ops_sorted: true,
            static_locals: Vec::new(),
            view_coerces: Vec::new(),
            view_coerces_sorted: true,
            deref_plans: Vec::new(),
            deref_plans_sorted: true,
            call_modes: Vec::new(),
            call_modes_sorted: true,
            variadic_calls: Vec::new(),
            variadic_calls_sorted: true,
            expansions: Vec::new(),
            expansions_sorted: true,
            closure_flags: Vec::new(),
            closure_flags_sorted: true,
            curried_bodies: Vec::new(),
            curried_bodies_sorted: true,
            hole_indices: Vec::new(),
            hole_indices_sorted: true,
            partial_calls: Vec::new(),
            partial_calls_sorted: true,
            caller_calls: Vec::new(),
            caller_calls_sorted: true,
            caller_returns: Vec::new(),
            caller_returns_sorted: true,
            ct_block_cuts: Vec::new(),
            ct_block_cuts_sorted: true,
        }
    }

    /// Reuses this buffer's allocations for a new body slice `[base .. base + nodes]`.
    pub fn reset_slice(&mut self, base: usize, nodes: usize) {
        self.base = base;
        self.state.clear();
        self.state.resize(nodes, NodeState::Unvisited);
        self.ty.clear();
        self.ty.resize(nodes, TypeId::INVALID);
        self.res.clear();
        self.res.resize(nodes, PackedRes::default());
        self.iterations.clear();
        self.iterations_sorted = true;
        self.known.clear();
        self.known_sorted = true;
        self.copies.clear();
        self.keypaths.clear();
        self.keypaths_sorted = true;
        self.dyn_ops.clear();
        self.dyn_ops_sorted = true;
        self.static_locals.clear();
        self.view_coerces.clear();
        self.view_coerces_sorted = true;
        self.deref_plans.clear();
        self.deref_plans_sorted = true;
        self.call_modes.clear();
        self.call_modes_sorted = true;
        self.variadic_calls.clear();
        self.variadic_calls_sorted = true;
        self.expansions.clear();
        self.expansions_sorted = true;
        self.closure_flags.clear();
        self.closure_flags_sorted = true;
        self.curried_bodies.clear();
        self.curried_bodies_sorted = true;
        self.hole_indices.clear();
        self.hole_indices_sorted = true;
        self.partial_calls.clear();
        self.partial_calls_sorted = true;
        self.caller_calls.clear();
        self.caller_calls_sorted = true;
        self.caller_returns.clear();
        self.caller_returns_sorted = true;
        self.ct_block_cuts.clear();
        self.ct_block_cuts_sorted = true;
    }

    /// Raw initial node states slice for `[start .. start + len]` for snapshotting into a `WalkTemplate`.
    #[inline]
    pub(crate) fn states_range(&self, start: usize, len: usize) -> &[NodeState] {
        let off = start - self.base;
        &self.state[off..off + len]
    }

    /// Stamps a `WalkTemplate`'s precomputed node states into `[start .. start + src.len()]` in one `memcpy`.
    #[inline]
    pub(crate) fn copy_states_from(&mut self, start: usize, src: &[NodeState]) {
        let off = start - self.base;
        self.state[off..off + src.len()].copy_from_slice(src);
    }

    /// Raw hole-index entries for snapshotting into a `WalkTemplate`.
    #[inline]
    pub(crate) fn hole_indices_slice(&self) -> &[(NodeId, u16)] {
        &self.hole_indices
    }

    /// Copies precomputed hole indices from a `WalkTemplate`.
    #[inline]
    pub(crate) fn copy_hole_indices_from(&mut self, src: &[(NodeId, u16)]) {
        self.hole_indices.extend_from_slice(src);
        self.hole_indices_sorted = false;
    }

    /// Records how the `for` clause over `iterable` iterates.
    #[inline]
    pub(crate) fn set_iteration(&mut self, iterable: NodeId, iter: Iteration) {
        if let Some(last) = self.iterations.last_mut() {
            if last.0 == iterable {
                last.1 = iter;
                return;
            }
            if last.0 > iterable {
                self.iterations_sorted = false;
            }
        }
        self.iterations.push((iterable, iter));
    }

    /// Appends a batch of `(iterable, Iteration)` entries from a completed body without hashing.
    #[inline]
    pub(crate) fn extend_iterations(&mut self, items: impl IntoIterator<Item = (NodeId, Iteration)>) {
        if self.iterations.is_empty() {
            self.iterations.reserve(64);
        }
        for (k, v) in items {
            self.set_iteration(k, v);
        }
    }

    /// Records whether compile-time `if`/`#if` condition `cond` holds.
    #[inline]
    pub(crate) fn set_known(&mut self, cond: NodeId, holds: bool) {
        if let Some(last) = self.known.last_mut() {
            if last.0 == cond {
                last.1 = holds;
                return;
            }
            if last.0 > cond {
                self.known_sorted = false;
            }
        }
        self.known.push((cond, holds));
    }

    /// Appends a batch of `(cond, bool)` entries from a completed body without hashing.
    #[inline]
    pub(crate) fn extend_known(&mut self, items: impl IntoIterator<Item = (NodeId, bool)>) {
        if self.known.is_empty() {
            self.known.reserve(16);
        }
        for (k, v) in items {
            self.set_known(k, v);
        }
    }

    /// Records a resolved key path for CST node `n`.
    #[inline]
    pub(crate) fn set_keypath(&mut self, n: NodeId, kp: CtKeyPath) {
        if let Some(last) = self.keypaths.last_mut() {
            if last.0 == n {
                last.1 = kp;
                return;
            }
            if last.0 > n {
                self.keypaths_sorted = false;
            }
        }
        self.keypaths.push((n, kp));
    }

    /// Appends a batch of `(NodeId, CtKeyPath)` entries from a completed body.
    #[inline]
    pub(crate) fn extend_keypaths(&mut self, items: impl IntoIterator<Item = (NodeId, CtKeyPath)>) {
        if self.keypaths.is_empty() {
            self.keypaths.reserve(8);
        }
        for (k, v) in items {
            self.set_keypath(k, v);
        }
    }

    /// Records a resolved dynamic-dispatch operation for CST node `n`.
    #[inline]
    pub(crate) fn set_dyn(&mut self, n: NodeId, info: DynInfo) {
        if let Some(last) = self.dyn_ops.last_mut() {
            if last.0 == n {
                last.1 = info;
                return;
            }
            if last.0 > n {
                self.dyn_ops_sorted = false;
            }
        }
        self.dyn_ops.push((n, info));
    }

    pub fn set_static_local(&mut self, n: NodeId, info: StaticLocalInfo) {
        if let Some(slot) = self.static_locals.iter_mut().find(|(k, _)| *k == n) {
            slot.1 = info;
            return;
        }
        self.static_locals.push((n, info));
    }

    pub fn static_local(&self, n: NodeId) -> Option<&StaticLocalInfo> {
        self.static_locals.iter().find(|(k, _)| *k == n).map(|(_, v)| v)
    }

    /// Appends a batch of `(NodeId, DynInfo)` entries from a completed body.
    #[inline]
    pub(crate) fn extend_dyn_ops(&mut self, items: impl IntoIterator<Item = (NodeId, DynInfo)>) {
        if self.dyn_ops.is_empty() {
            self.dyn_ops.reserve(8);
        }
        for (k, v) in items {
            self.set_dyn(k, v);
        }
    }

    /// Records a resolved implicit `View` / `ViewMut` coercion for CST node `n`.
    #[inline]
    pub(crate) fn set_view_coerce(&mut self, n: NodeId, info: ViewCoerce) {
        if let Some(last) = self.view_coerces.last_mut() {
            if last.0 == n {
                last.1 = info;
                return;
            }
            if last.0 > n {
                self.view_coerces_sorted = false;
            }
        }
        self.view_coerces.push((n, info));
    }

    /// Appends a batch of `(NodeId, ViewCoerce)` entries from a completed body.
    #[inline]
    pub(crate) fn extend_view_coerces(&mut self, items: impl IntoIterator<Item = (NodeId, ViewCoerce)>) {
        if self.view_coerces.is_empty() {
            self.view_coerces.reserve(8);
        }
        for (k, v) in items {
            self.set_view_coerce(k, v);
        }
    }

    /// Records or updates a resolved dereference chain for CST node `n`.
    #[inline]
    pub(crate) fn set_deref_plan(&mut self, n: NodeId, plan: DerefPlan) {
        if let Some(last) = self.deref_plans.last_mut() {
            if last.0 == n {
                last.1 = plan;
                return;
            }
            if last.0 > n {
                if self.deref_plans_sorted {
                    if let Ok(i) = self.deref_plans.binary_search_by_key(&n, |&(k, _)| k) {
                        self.deref_plans[i].1 = plan;
                        return;
                    }
                } else if let Some((_, existing)) = self.deref_plans.iter_mut().rev().find(|(k, _)| *k == n) {
                    *existing = plan;
                    return;
                }
                self.deref_plans_sorted = false;
            }
        }
        self.deref_plans.push((n, plan));
    }

    /// Appends a batch of `(NodeId, DerefPlan)` entries from a completed body.
    #[inline]
    pub(crate) fn extend_deref_plans(&mut self, items: impl IntoIterator<Item = (NodeId, DerefPlan)>) {
        if self.deref_plans.is_empty() {
            self.deref_plans.reserve(8);
        }
        for (k, v) in items {
            self.set_deref_plan(k, v);
        }
    }

    /// Records or updates a resolved mode binding `(binder_idx, ModeSource)` for a mode-polymorphic call at `n`.
    #[inline]
    pub(crate) fn set_call_mode(&mut self, n: NodeId, cm: (u16, ModeSource)) {
        if let Some(last) = self.call_modes.last_mut() {
            if last.0 == n {
                last.1 = cm;
                return;
            }
            if last.0 > n {
                if self.call_modes_sorted {
                    if let Ok(i) = self.call_modes.binary_search_by_key(&n, |&(k, _)| k) {
                        self.call_modes[i].1 = cm;
                        return;
                    }
                } else if let Some((_, existing)) = self.call_modes.iter_mut().rev().find(|(k, _)| *k == n) {
                    *existing = cm;
                    return;
                }
                self.call_modes_sorted = false;
            }
        }
        self.call_modes.push((n, cm));
    }

    /// Appends a batch of `(NodeId, (u16, ModeSource))` call-mode entries from a completed body.
    #[inline]
    pub(crate) fn extend_call_modes(&mut self, items: impl IntoIterator<Item = (NodeId, (u16, ModeSource))>) {
        if self.call_modes.is_empty() {
            self.call_modes.reserve(8);
        }
        for (k, v) in items {
            self.set_call_mode(k, v);
        }
    }

    /// Records resolved variadic call metadata for CST node `n`.
    #[inline]
    pub(crate) fn set_variadic_call(&mut self, n: NodeId, info: VariadicCall) {
        if let Some(last) = self.variadic_calls.last_mut() {
            if last.0 == n {
                last.1 = info;
                return;
            }
            if last.0 > n {
                self.variadic_calls_sorted = false;
            }
        }
        self.variadic_calls.push((n, info));
    }

    /// Appends a batch of `(NodeId, VariadicCall)` entries from a completed body.
    #[inline]
    pub(crate) fn extend_variadic_calls(&mut self, items: impl IntoIterator<Item = (NodeId, VariadicCall)>) {
        if self.variadic_calls.is_empty() {
            self.variadic_calls.reserve(8);
        }
        for (k, v) in items {
            self.set_variadic_call(k, v);
        }
    }

    /// Records a checked `Code` expansion for CST node `n`.
    #[inline]
    pub(crate) fn set_expansion(&mut self, n: NodeId, exp: ExpandedCode) {
        if let Some(last) = self.expansions.last_mut() {
            if last.0 == n {
                last.1 = exp;
                return;
            }
            if last.0 > n {
                self.expansions_sorted = false;
            }
        }
        self.expansions.push((n, exp));
    }

    /// Appends a batch of `(NodeId, ExpandedCode)` entries from a completed body.
    #[inline]
    pub(crate) fn extend_expansions(&mut self, items: impl IntoIterator<Item = (NodeId, ExpandedCode)>) {
        if self.expansions.is_empty() {
            self.expansions.reserve(4);
        }
        for (k, v) in items {
            self.set_expansion(k, v);
        }
    }

    /// Merges non-unvisited entries from this body slice into the file's full side table (`dst.base == 0`),
    /// preserving any already-committed inner `#run` subtrees that this body jumped over.
    pub(crate) fn merge_into(&mut self, dst: &mut Side) {
        debug_assert_eq!(dst.base, 0);
        let lo = self.base;
        let len = self.state.len();
        for i in 0..len {
            let st = self.state[i];
            if st != NodeState::Unvisited {
                dst.state[lo + i] = st;
                dst.ty[lo + i] = self.ty[i];
            }
            let r = self.res[i];
            if r != PackedRes::default() {
                dst.res[lo + i] = r;
            }
        }
        if !self.iterations.is_empty() {
            dst.extend_iterations(self.iterations.drain(..));
            self.iterations_sorted = true;
        }
        dst.copies.append(&mut self.copies);
        if !self.known.is_empty() {
            dst.extend_known(self.known.drain(..));
            self.known_sorted = true;
        }
        if !self.keypaths.is_empty() {
            dst.extend_keypaths(self.keypaths.drain(..));
            self.keypaths_sorted = true;
        }
        if !self.dyn_ops.is_empty() {
            dst.extend_dyn_ops(self.dyn_ops.drain(..));
            self.dyn_ops_sorted = true;
        }
        if !self.static_locals.is_empty() {
            for (k, v) in self.static_locals.drain(..) {
                dst.set_static_local(k, v);
            }
        }
        if !self.view_coerces.is_empty() {
            dst.extend_view_coerces(self.view_coerces.drain(..));
            self.view_coerces_sorted = true;
        }
        if !self.deref_plans.is_empty() {
            dst.extend_deref_plans(self.deref_plans.drain(..));
            self.deref_plans_sorted = true;
        }
        if !self.call_modes.is_empty() {
            dst.extend_call_modes(self.call_modes.drain(..));
            self.call_modes_sorted = true;
        }
        if !self.variadic_calls.is_empty() {
            dst.extend_variadic_calls(self.variadic_calls.drain(..));
            self.variadic_calls_sorted = true;
        }
        if !self.expansions.is_empty() {
            dst.extend_expansions(self.expansions.drain(..));
            self.expansions_sorted = true;
        }
        if !self.closure_flags.is_empty() {
            dst.extend_closure_flags(self.closure_flags.drain(..));
            self.closure_flags_sorted = true;
        }
        if !self.curried_bodies.is_empty() {
            dst.extend_curried_bodies(self.curried_bodies.drain(..));
            self.curried_bodies_sorted = true;
        }
        if !self.hole_indices.is_empty() {
            dst.extend_hole_indices(self.hole_indices.drain(..));
            self.hole_indices_sorted = true;
        }
        if !self.partial_calls.is_empty() {
            dst.extend_partial_calls(self.partial_calls.drain(..));
            self.partial_calls_sorted = true;
        }
        if !self.caller_calls.is_empty() {
            dst.extend_caller_calls(self.caller_calls.drain(..));
            self.caller_calls_sorted = true;
        }
        if !self.caller_returns.is_empty() {
            dst.extend_caller_returns(self.caller_returns.drain(..));
            self.caller_returns_sorted = true;
        }
        if !self.ct_block_cuts.is_empty() {
            dst.extend_ct_block_cuts(self.ct_block_cuts.drain(..));
            self.ct_block_cuts_sorted = true;
        }
    }
}

/// Raw buffer pointers into a pre-allocated full-file [`Side`] (`base == 0`), used during parallel `CheckTask`
/// waves so workers copy strictly disjoint body ranges `[first(body)..=body]` directly without a `SideSlab` copy
/// or sequential `commit` merge.
#[derive(Clone, Copy)]
pub(crate) struct DirectSide {
    state: *mut NodeState,
    ty: *mut TypeId,
    res: *mut PackedRes,
    len: usize,
}

// SAFETY: `DirectSide` is only written at strictly disjoint `[lo..lo+n]` ranges (one per top-level function body)
// while the backing `Side` vectors remain stationary and unaliased for the duration of `rayon::scope`.
unsafe impl Send for DirectSide {}
unsafe impl Sync for DirectSide {}

impl DirectSide {
    #[inline]
    pub(crate) fn from_side(side: &mut Side) -> Self {
        debug_assert_eq!(side.base, 0);
        DirectSide {
            state: side.state.as_mut_ptr(),
            ty: side.ty.as_mut_ptr(),
            res: side.res.as_mut_ptr(),
            len: side.state.len(),
        }
    }

    /// Copies `src`'s dense arrays directly into `[src.base .. src.base + src.state.len()]`.
    ///
    /// # Safety
    /// Caller must guarantee `[src.base .. src.base + src.state.len()]` is strictly disjoint from every range
    /// concurrently read or written by any other thread, and that the backing `Side` is not reallocated or
    /// accessed through `&Side`/`&mut Side` until the parallel wave completes.
    #[inline]
    pub(crate) unsafe fn write_disjoint(&self, src: &Side) {
        let lo = src.base;
        let n = src.state.len();
        debug_assert!(lo + n <= self.len);
        unsafe {
            let st_dst = std::slice::from_raw_parts_mut(self.state.add(lo), n);
            let ty_dst = std::slice::from_raw_parts_mut(self.ty.add(lo), n);
            let res_dst = std::slice::from_raw_parts_mut(self.res.add(lo), n);
            debug_assert!(
                st_dst.iter().all(|&s| s == NodeState::Unvisited),
                "overlapping direct Side write at {lo}..{}",
                lo + n
            );
            st_dst.copy_from_slice(&src.state);
            ty_dst.copy_from_slice(&src.ty);
            res_dst.copy_from_slice(&src.res);
        }
    }
}

/// Flat reusable slab collecting completed body `Side` slices across an entire parallel chunk (3 `Vec`s per chunk
/// instead of 3 `Vec`s per function, eliminating cross-thread allocator contention during parallel body checking).
#[derive(Default)]
pub(crate) struct SideSlab {
    state: Vec<NodeState>,
    ty: Vec<TypeId>,
    res: Vec<PackedRes>,
}

impl SideSlab {
    pub(crate) fn clear(&mut self) {
        self.state.clear();
        self.ty.clear();
        self.res.clear();
    }

    /// Appends `side`'s dense arrays into this slab, returning `(slab_offset, base, len)`.
    #[inline]
    pub(crate) fn push(&mut self, side: &Side) -> (u32, u32, u32) {
        let offset = self.state.len() as u32;
        let len = side.state.len() as u32;
        self.state.extend_from_slice(&side.state);
        self.ty.extend_from_slice(&side.ty);
        self.res.extend_from_slice(&side.res);
        (offset, side.base as u32, len)
    }

    /// Merges the slice at `(offset, base, len)` from this slab into `dst` (`dst.base == 0`).
    /// When `has_jumps` is false (no inner `#run` subtrees were jumped over), the destination range is untouched
    /// and can be copied directly with three contiguous `memcpy`s.
    #[inline]
    pub(crate) fn merge_range_into(&self, offset: u32, base: u32, len: u32, has_jumps: bool, dst: &mut Side) {
        debug_assert_eq!(dst.base, 0);
        let off = offset as usize;
        let lo = base as usize;
        let n = len as usize;
        let st_src = &self.state[off..off + n];
        let ty_src = &self.ty[off..off + n];
        let res_src = &self.res[off..off + n];
        let st_dst = &mut dst.state[lo..lo + n];
        let ty_dst = &mut dst.ty[lo..lo + n];
        let res_dst = &mut dst.res[lo..lo + n];
        if !has_jumps {
            st_dst.copy_from_slice(st_src);
            ty_dst.copy_from_slice(ty_src);
            res_dst.copy_from_slice(res_src);
            return;
        }
        for i in 0..n {
            let st = st_src[i];
            if st != NodeState::Unvisited {
                st_dst[i] = st;
                ty_dst[i] = ty_src[i];
            }
            let r = res_src[i];
            if r != PackedRes::default() {
                res_dst[i] = r;
            }
        }
    }
}

impl Side {

    #[inline(always)]
    pub fn contains(&self, n: NodeId) -> bool {
        let i = n.index();
        i >= self.base && i < self.base + self.state.len()
    }

    #[inline(always)]
    fn slot(&self, n: NodeId) -> usize {
        n.index() - self.base
    }

    #[inline(always)]
    pub fn state(&self, n: NodeId) -> NodeState {
        self.state.get(n.index().wrapping_sub(self.base)).copied().unwrap_or(NodeState::Unvisited)
    }

    #[inline(always)]
    pub fn ty(&self, n: NodeId) -> Option<TypeId> {
        // (lowering to check reaches nodes of clauses this side never walked)
        let t = *self.ty.get(n.index().checked_sub(self.base)?)?;
        t.is_valid().then_some(t)
    }

    #[inline(always)]
    pub fn res(&self, n: NodeId) -> Resolution {
        // (lowering to check reaches nodes of clauses this side never walked)
        self.res.get(n.index().wrapping_sub(self.base)).map_or(Resolution::None, |r| r.unpack())
    }

    #[inline(always)]
    pub(crate) fn set(&mut self, n: NodeId, state: NodeState, ty: Option<TypeId>) {
        let i = self.slot(n);
        self.state[i] = state;
        self.ty[i] = ty.unwrap_or(TypeId::INVALID);
    }

    /// Whether the `if` arm condition `c` is known at compile time to hold (or not).
    #[inline]
    pub fn known(&self, c: NodeId) -> Option<bool> {
        if self.known.is_empty() {
            return None;
        }
        if self.known_sorted {
            self.known
                .binary_search_by_key(&c, |&(k, _)| k)
                .ok()
                .map(|i| self.known[i].1)
        } else {
            self.known.iter().rev().find(|&&(k, _)| k == c).map(|&(_, v)| v)
        }
    }

    /// How the `for` clause over `iterable` iterates.
    #[inline]
    pub fn iteration(&self, iterable: NodeId) -> Option<Iteration> {
        if self.iterations.is_empty() {
            return None;
        }
        if self.iterations_sorted {
            self.iterations
                .binary_search_by_key(&iterable, |&(k, _)| k)
                .ok()
                .map(|i| self.iterations[i].1)
        } else {
            self.iterations
                .iter()
                .rev()
                .find(|&&(k, _)| k == iterable)
                .map(|&(_, v)| v)
        }
    }

    /// The resolved key path at CST node `n`, if any.
    #[inline]
    pub fn keypath(&self, n: NodeId) -> Option<&CtKeyPath> {
        if self.keypaths.is_empty() {
            return None;
        }
        if self.keypaths_sorted {
            self.keypaths
                .binary_search_by_key(&n, |&(k, _)| k)
                .ok()
                .map(|i| &self.keypaths[i].1)
        } else {
            self.keypaths.iter().rev().find(|(k, _)| *k == n).map(|(_, v)| v)
        }
    }

    /// The resolved dynamic-dispatch operation at CST node `n`, if any.
    #[inline]
    pub fn dyn_op(&self, n: NodeId) -> Option<&DynInfo> {
        if self.dyn_ops.is_empty() {
            return None;
        }
        if self.dyn_ops_sorted {
            self.dyn_ops
                .binary_search_by_key(&n, |&(k, _)| k)
                .ok()
                .map(|i| &self.dyn_ops[i].1)
        } else {
            self.dyn_ops.iter().rev().find(|(k, _)| *k == n).map(|(_, v)| v)
        }
    }

    /// The resolved implicit `View` / `ViewMut` / safe `Deref` coercion at CST node `n`, if any.
    #[inline]
    pub fn view_coerce(&self, n: NodeId) -> Option<&ViewCoerce> {
        if self.view_coerces.is_empty() {
            return None;
        }
        if self.view_coerces_sorted {
            self.view_coerces
                .binary_search_by_key(&n, |&(k, _)| k)
                .ok()
                .map(|i| &self.view_coerces[i].1)
        } else {
            self.view_coerces.iter().rev().find(|(k, _)| *k == n).map(|(_, v)| v)
        }
    }

    /// The resolved dereference chain at CST node `n`, if any.
    #[inline]
    pub fn deref_plan(&self, n: NodeId) -> Option<&DerefPlan> {
        if self.deref_plans.is_empty() {
            return None;
        }
        if self.deref_plans_sorted {
            self.deref_plans
                .binary_search_by_key(&n, |&(k, _)| k)
                .ok()
                .map(|i| &self.deref_plans[i].1)
        } else {
            self.deref_plans.iter().rev().find(|(k, _)| *k == n).map(|(_, v)| v)
        }
    }

    /// The resolved `(binder_idx, access)` mode binding for a mode-polymorphic call at `n`, if any.
    #[inline]
    pub fn call_mode(&self, n: NodeId) -> Option<(u16, ModeSource)> {
        if self.call_modes.is_empty() {
            return None;
        }
        if self.call_modes_sorted {
            self.call_modes
                .binary_search_by_key(&n, |&(k, _)| k)
                .ok()
                .map(|i| self.call_modes[i].1)
        } else {
            self.call_modes.iter().rev().find(|(k, _)| *k == n).map(|&(_, v)| v)
        }
    }

    /// The resolved variadic call metadata at CST node `n`, if any.
    #[inline]
    pub fn variadic_call(&self, n: NodeId) -> Option<VariadicCall> {
        if self.variadic_calls.is_empty() {
            return None;
        }
        if self.variadic_calls_sorted {
            self.variadic_calls
                .binary_search_by_key(&n, |&(k, _)| k)
                .ok()
                .map(|i| self.variadic_calls[i].1)
        } else {
            self.variadic_calls.iter().rev().find(|(k, _)| *k == n).map(|&(_, v)| v)
        }
    }

    /// The resolved `Code` expansion at CST node `n`, if any.
    #[inline]
    pub fn has_quote_expansion(&self) -> bool {
        self.expansions.iter().any(|(_, exp)| match exp {
            ExpandedCode::Quote(_) => true,
            ExpandedCode::Unrolled(arms) => arms.iter().any(|a| a.side.has_quote_expansion()),
            _ => false,
        })
    }

    pub fn expansion(&self, n: NodeId) -> Option<&ExpandedCode> {
        if self.expansions.is_empty() {
            return None;
        }
        if self.expansions_sorted {
            self.expansions
                .binary_search_by_key(&n, |&(k, _)| k)
                .ok()
                .map(|i| &self.expansions[i].1)
        } else {
            self.expansions.iter().rev().find(|(k, _)| *k == n).map(|(_, v)| v)
        }
    }

    /// ORs `flag` into the sparse closure flags for `n`.
    #[inline]
    pub(crate) fn set_closure_flag(&mut self, n: NodeId, flag: u8) {
        if let Some(entry) = self.closure_flags.iter_mut().rev().find(|(k, _)| *k == n) {
            entry.1 |= flag;
            return;
        }
        if let Some(last) = self.closure_flags.last()
            && last.0 > n
        {
            self.closure_flags_sorted = false;
        }
        self.closure_flags.push((n, flag));
    }

    #[inline]
    pub(crate) fn extend_closure_flags(&mut self, items: impl IntoIterator<Item = (NodeId, u8)>) {
        for (k, v) in items {
            self.set_closure_flag(k, v);
        }
    }

    /// Returns the closure bitflags recorded for `n` (`0` if none).
    #[inline]
    pub fn closure_flags(&self, n: NodeId) -> u8 {
        if self.closure_flags.is_empty() {
            return 0;
        }
        if self.closure_flags_sorted {
            self.closure_flags
                .binary_search_by_key(&n, |&(k, _)| k)
                .ok()
                .map_or(0, |i| self.closure_flags[i].1)
        } else {
            self.closure_flags.iter().rev().find(|(k, _)| *k == n).map_or(0, |&(_, v)| v)
        }
    }

    /// Records the inner expression result type for curried placeholder closure `n`.
    #[inline]
    pub(crate) fn set_curried_body(&mut self, n: NodeId, body_ty: TypeId) {
        if let Some(entry) = self.curried_bodies.iter_mut().rev().find(|(k, _)| *k == n) {
            entry.1 = body_ty;
            return;
        }
        if let Some(last) = self.curried_bodies.last()
            && last.0 > n
        {
            self.curried_bodies_sorted = false;
        }
        self.curried_bodies.push((n, body_ty));
    }

    #[inline]
    pub(crate) fn remove_curried_body(&mut self, n: NodeId) {
        self.curried_bodies.retain(|(k, _)| *k != n);
    }

    #[inline]
    pub(crate) fn extend_curried_bodies(&mut self, items: impl IntoIterator<Item = (NodeId, TypeId)>) {
        for (k, v) in items {
            self.set_curried_body(k, v);
        }
    }

    /// Returns the inner body result type if `n` is a curried placeholder closure.
    #[inline]
    pub fn curried_body(&self, n: NodeId) -> Option<TypeId> {
        if self.curried_bodies.is_empty() {
            return None;
        }
        if self.curried_bodies_sorted {
            self.curried_bodies
                .binary_search_by_key(&n, |&(k, _)| k)
                .ok()
                .map(|i| self.curried_bodies[i].1)
        } else {
            self.curried_bodies.iter().rev().find(|(k, _)| *k == n).map(|&(_, v)| v)
        }
    }

    /// Records the parameter index (`0`, `1`, ...) of placeholder `_` node `n`.
    #[inline]
    pub(crate) fn set_hole_index(&mut self, n: NodeId, idx: u16) {
        if let Some(entry) = self.hole_indices.iter_mut().rev().find(|(k, _)| *k == n) {
            entry.1 = idx;
            return;
        }
        if let Some(last) = self.hole_indices.last()
            && last.0 > n
        {
            self.hole_indices_sorted = false;
        }
        self.hole_indices.push((n, idx));
    }

    #[inline]
    pub(crate) fn extend_hole_indices(&mut self, items: impl IntoIterator<Item = (NodeId, u16)>) {
        for (k, v) in items {
            self.set_hole_index(k, v);
        }
    }

    /// Returns the parameter index if `n` is a curried placeholder `_` node.
    #[inline]
    pub fn hole_index(&self, n: NodeId) -> Option<u16> {
        if self.hole_indices.is_empty() {
            return None;
        }
        if self.hole_indices_sorted {
            self.hole_indices
                .binary_search_by_key(&n, |&(k, _)| k)
                .ok()
                .map(|i| self.hole_indices[i].1)
        } else {
            self.hole_indices.iter().rev().find(|(k, _)| *k == n).map(|&(_, v)| v)
        }
    }

    /// Records the resolved [`PartialCallPlan`] for a partial-application `K::Call` node `n`.
    #[inline]
    pub(crate) fn set_partial_call(&mut self, n: NodeId, plan: PartialCallPlan) {
        if let Some(entry) = self.partial_calls.iter_mut().rev().find(|(k, _)| *k == n) {
            entry.1 = plan;
            return;
        }
        if let Some(last) = self.partial_calls.last()
            && last.0 > n
        {
            self.partial_calls_sorted = false;
        }
        self.partial_calls.push((n, plan));
    }

    #[inline]
    pub(crate) fn remove_partial_call(&mut self, n: NodeId) {
        self.partial_calls.retain(|(k, _)| *k != n);
    }

    #[inline]
    pub(crate) fn extend_partial_calls(&mut self, items: impl IntoIterator<Item = (NodeId, PartialCallPlan)>) {
        for (k, v) in items {
            self.set_partial_call(k, v);
        }
    }

    /// Returns the resolved [`PartialCallPlan`] for `n`, if any.
    #[inline]
    pub fn partial_call(&self, n: NodeId) -> Option<&PartialCallPlan> {
        if self.partial_calls.is_empty() {
            return None;
        }
        if self.partial_calls_sorted {
            self.partial_calls
                .binary_search_by_key(&n, |&(k, _)| k)
                .ok()
                .map(|i| &self.partial_calls[i].1)
        } else {
            self.partial_calls.iter().rev().find(|(k, _)| *k == n).map(|(_, v)| v)
        }
    }

    /// Records the resolved [`CallerCallInfo`] for a call/operator targeting a `@caller` function.
    #[inline]
    pub(crate) fn set_caller_call(&mut self, n: NodeId, info: CallerCallInfo) {
        if let Some(entry) = self.caller_calls.iter_mut().rev().find(|(k, _)| *k == n) {
            entry.1 = info;
            return;
        }
        if let Some(last) = self.caller_calls.last()
            && last.0 > n
        {
            self.caller_calls_sorted = false;
        }
        self.caller_calls.push((n, info));
    }

    #[inline]
    pub(crate) fn extend_caller_calls(&mut self, items: impl IntoIterator<Item = (NodeId, CallerCallInfo)>) {
        for (k, v) in items {
            self.set_caller_call(k, v);
        }
    }

    /// Returns the [`CallerCallInfo`] for `n`, if any.
    #[inline]
    pub fn caller_call(&self, n: NodeId) -> Option<&CallerCallInfo> {
        if self.caller_calls.is_empty() {
            return None;
        }
        if self.caller_calls_sorted {
            self.caller_calls
                .binary_search_by_key(&n, |&(k, _)| k)
                .ok()
                .map(|i| &self.caller_calls[i].1)
        } else {
            self.caller_calls.iter().rev().find(|(k, _)| *k == n).map(|(_, v)| v)
        }
    }

    /// Records that `K::Return` node `n` targets `@caller` parameter `param_idx`.
    #[inline]
    pub(crate) fn set_caller_return(&mut self, n: NodeId, param_idx: u16) {
        if let Some(entry) = self.caller_returns.iter_mut().rev().find(|(k, _)| *k == n) {
            entry.1 = param_idx;
            return;
        }
        if let Some(last) = self.caller_returns.last()
            && last.0 > n
        {
            self.caller_returns_sorted = false;
        }
        self.caller_returns.push((n, param_idx));
    }

    #[inline]
    pub(crate) fn extend_caller_returns(&mut self, items: impl IntoIterator<Item = (NodeId, u16)>) {
        for (k, v) in items {
            self.set_caller_return(k, v);
        }
    }

    /// Returns the `@caller` parameter index targeted by `K::Return` node `n`, if any.
    #[inline]
    pub fn caller_return(&self, n: NodeId) -> Option<u16> {
        if self.caller_returns.is_empty() {
            return None;
        }
        if self.caller_returns_sorted {
            self.caller_returns
                .binary_search_by_key(&n, |&(k, _)| k)
                .ok()
                .map(|i| self.caller_returns[i].1)
        } else {
            self.caller_returns.iter().rev().find(|(k, _)| *k == n).map(|&(_, v)| v)
        }
    }

    pub fn set_ct_block_cut(&mut self, block: NodeId, last_stmt_idx: usize) {
        let cut = last_stmt_idx as u32;
        if let Some(entry) = self.ct_block_cuts.iter_mut().rev().find(|(k, _)| *k == block) {
            entry.1 = entry.1.min(cut);
            return;
        }
        if let Some(last) = self.ct_block_cuts.last()
            && last.0 >= block
        {
            self.ct_block_cuts_sorted = false;
        }
        self.ct_block_cuts.push((block, cut));
    }

    pub(crate) fn extend_ct_block_cuts(&mut self, items: impl IntoIterator<Item = (NodeId, u32)>) {
        for (n, cut) in items {
            self.set_ct_block_cut(n, cut as usize);
        }
    }

    pub fn ct_block_cut(&self, block: NodeId) -> Option<usize> {
        if self.ct_block_cuts.is_empty() {
            return None;
        }
        let v = if self.ct_block_cuts_sorted {
            self.ct_block_cuts
                .binary_search_by_key(&block, |&(k, _)| k)
                .ok()
                .map(|i| self.ct_block_cuts[i].1)
        } else {
            self.ct_block_cuts.iter().rev().find(|(k, _)| *k == block).map(|&(_, v)| v)
        };
        v.map(|c| c as usize)
    }

    #[inline(always)]
    pub(crate) fn resolve(&mut self, n: NodeId, res: Resolution) {
        let i = self.slot(n);
        self.res[i] = PackedRes::pack(res);
    }
}
