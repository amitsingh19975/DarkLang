//! An entity's header (frontend-arch.md section 12.5): what others need of a declaration without its body. A
//! constant's value, a function's parameters and result, a struct's or union's fields, an enum's variants. Built by
//! the entity's `HeaderTask` with the folder (`comptime::fold`); the `Header` stage says it is there.

use dark_lang_common::index::Index;
use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_common::value_store::IdentifierId;
use smallvec::SmallVec;

use crate::comptime::fold::{Env, Folder, Located, Problem, Stop};
use crate::comptime::value::CtValue;
use crate::ids::{EntityId, FileId, TypeId};
use crate::syntax::{NodeId, NodeKind as K, Tok};
use crate::types::ty::Type;
use crate::units::entity::{EntityKind, Flavour};

#[derive(Debug)]
pub enum Header {
    /// A constant's value: a type alias when it is a type (`i32 :: SInt(32)`).
    Constant(CtValue),
    Function(FnHeader),
    /// A struct's or a union's fields.
    Record(RecordHeader),
    Enum(EnumHeader),
    /// An extension's target (`Self` in its members), with its binders' parameters in it (`extend Pair($T)`: `Pair` of
    /// the extension's parameter 0), the binders' names, its folded conformed traits (`extend T: A, FromDyn(Tr)`), and
    /// its `where`, folded for each type it is matched with.
    Extension { target: TypeId, binders: Vec<IdentifierId>, where_: Option<NodeId>, traits: Vec<TypeId> },
    /// A module-level `@static` / `@threadLocal` variable: its concrete type, compile-time initial value
    /// (`None` for `= _`, i.e. zero-initialized), and whether it is thread-local.
    Variable(VariableHeader),
    /// `libc :: @library("c")`: the name the platform finds it by (`c`, `m`) or its path.
    Library(String),
    /// `Ord :: trait: Eq, Hash { ... }`: what it asks of a type, with what the traits it refines ask.
    Trait(TraitHeader),
    /// Nothing to compute yet: an import, an operator's declaration; a trait and an extension until the checker.
    None,
}

pub use super::traits::{Condition, Requirement, ReqKind, TraitHeader};

/// Header of a module-level `@static` / `@threadLocal` variable.
#[derive(Debug, Clone)]
pub struct VariableHeader {
    pub ty: TypeId,
    pub init: Option<CtValue>,
    pub thread_local: bool,
}

/// A generic declaration's `$` parameter: `$T: type`, `$T: Integer`, `$T: type where Copy(T)`, `$N: usize`.
#[derive(Debug)]
#[derive(Clone)]
pub struct Generic {
    pub name: IdentifierId,
    pub ty: TypeId,
    /// Optional trait/predicate bound on a compile-time type parameter (`struct($T: Integer)`).
    pub bound: Option<EntityId>,
    /// Optional inline `where` expression (`struct($T: type where Copy(T), $N: usize where N > 0)`).
    pub where_: Option<NodeId>,
    /// `$tagged: Option(AnyTag) = .none`: what an application that leaves it out gets.
    pub default: Option<NodeId>,
}

/// How an argument reaches a parameter (section 19).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ParamKind {
    /// `x`: at run time.
    Run,
    /// `$x`: known at compile time.
    Const,
    /// `$$x`: baked when the argument is known, else at run time.
    Bake,
    /// `...xs`
    Pack,
}

/// A parameter's mode (section 26); none written is the default.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Mode {
    #[default]
    Default,
    In,
    Inout,
    Out,
    Move,
}

/// How a variadic parameter (`...xs: T`, `...[N] xs: T`, `...[$N] xs: T`) collects arguments.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Variadic {
    /// `...xs: T`: dynamic count; parameter's type inside the function is `Slice(T)` (`Param::ty`),
    /// and `elem` is `T` (the per-argument element type).
    Slice { elem: TypeId },
    /// `...[N] xs: T`: fixed compile-time count `N`; parameter's type inside the function is `FixedArray(T, N)`,
    /// `elem` is `T`, and `count` is the resolved count (`None` when dependent on earlier binders — folded from `count_node`).
    Fixed {
        elem: TypeId,
        count: Option<u64>,
        count_node: NodeId,
    },
    /// `...[$N] xs: T` or `...[_] xs: T`: inferred compile-time count (`$N: usize` or anonymous `_`); parameter's
    /// type inside the function is `FixedArray(T, N)` (monomorphized per `N`), `elem` is `T`.
    Inferred {
        elem: TypeId,
        count_name: Option<IdentifierId>,
        /// Value-binder index (`CtValue::Param { owner, index }`) bound to `CtValue::Int(N)` per call.
        count_binder: u16,
    },
}

impl Variadic {
    /// The per-argument element type `T`.
    #[inline]
    pub fn elem(self) -> TypeId {
        match self {
            Variadic::Slice { elem } | Variadic::Fixed { elem, .. } | Variadic::Inferred { elem, .. } => elem,
        }
    }
}

/// A `..name: Schema` parameter pack expanded into `params[start..start + len]` on a [`FnHeader`].
#[derive(Debug, Clone)]
pub struct ParamPack {
    pub name: IdentifierId,
    pub decl: NodeId,
    pub start: u16,
    pub len: u16,
    /// When the pack came directly from a concrete struct/tuple type (`..opts: WindowOpts`), its `TypeId`.
    pub source_ty: Option<TypeId>,
}

/// One provenance / region source in a `from(...)` clause (section 26).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum FromTarget {
    /// Parameter `i` in `FnHeader::params` (`from(x)`).
    Param(u16),
    /// Immortal / static storage (`@borrows(.static)`).
    Static,
    /// Incoming context (`@borrows(ctx)`).
    Ctx,
    /// Context of parameter `i`'s provenance (`@borrows(p.ctx)`).
    ParamCtx(u16),
}

/// Outcome of resolving which parameter regions a function's return view borrows from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResultRegionResolution {
    /// Not a view/projection return, or borrows from no parameter (e.g. `@borrows(.static)`, `@borrows(ctx)`, or 0 sources).
    None,
    /// Resolved list of parameter indices in `FnHeader::params`.
    Params(SmallVec<[u16; 2]>),
}

/// A compile-time value or tag literal matched directly by a parameter
/// (`fn(a: i32, 3)`, `fn(a: i32, "hello")`, `fn(self, $U: type, .try)`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParamMatch {
    Int(i128),
    Str(Box<str>),
    Bool(bool),
    Char(char),
    Tag(IdentifierId),
}

#[derive(Debug)]
pub struct Param {
    pub name: IdentifierId,
    pub kind: ParamKind,
    pub mode: Mode,
    /// When `mode` is polymorphic (`$m self`, `m self`), the slot index into `FnHeader::mode_binders`.
    pub mode_binder: Option<u16>,
    /// Its type: a binder's (`Type::Param`) when the call decides it, `Type::Dependent` when the binders compute it.
    /// For variadic parameters, this is the container type seen inside the function (`Slice(T)` or `FixedArray(T, N)`).
    pub ty: TypeId,
    pub default: Option<NodeId>,
    /// File owning `default` when spliced from another file's schema (`None` means the function's own file).
    pub default_file: Option<FileId>,
    /// Compile-time value or quoted default synthesized by a `Schema` (`Default.of(...)` / `Default.code(...)`).
    pub default_val: Option<crate::comptime::value::CtDefault>,
    /// `a: some Trait(...)` / `$T: Trait(...)`: the predicate/trait its binder must satisfy.
    pub bound: Option<EntityId>,
    /// Trait arguments supplied on `some Trait(args...)` or `$T: Trait(args...)` (empty for unparameterized traits).
    pub bound_args: Box<[CtValue]>,
    /// `f: some fn(A) -> R`: the expected function signature bound on a generic value-closure parameter (`p.ty` is `Type::Param`).
    pub some_fn: Option<TypeId>,
    /// `x: $T`: the binder's name, which the rest of the signature uses.
    pub binder: Option<IdentifierId>,
    /// Variadic specification when `kind == ParamKind::Pack`.
    pub variadic: Option<Variadic>,
    /// Optional `from(...)` provenance/region targets written on this parameter (`dst: inout Slice(Slice(T)) from(src)`).
    pub from: SmallVec<[FromTarget; 1]>,
    /// True when marked `@caller` (`@caller ret: Return(R)`): implicitly bound to the caller's return target
    /// and always desugar-inlined at the call site.
    pub caller: bool,
    /// `@written $U: type`: a call must write it, though the result type would give it (a conversion that can lose).
    pub written: bool,
    /// `@alias`: may be the same memory as another argument (section 26).
    pub alias: bool,
    /// Compile-time literal or tag pattern matched by this parameter (`3`, `"hello"`, `true`, `'a'`, `.try`).
    pub value_match: Option<ParamMatch>,
}

impl Param {
    /// `move p: Option(str)`, a view wrapped in a value that is copied: the callee gets the wrapper, the memory the
    /// view is of stays the caller's and is only read.
    pub(crate) fn moves_a_copied_view(&self, s: &crate::session::Session, ty: TypeId) -> bool {
        self.mode == Mode::Move
            && !crate::check::Checker::is_slice_ty(s, ty)
            && is_view_type(s, ty)
            && is_copy(s, ty)
    }

    /// `x: move T` for a bare type parameter `T`. Where `T` is a view, what moves is its descriptor: a function written
    /// for any `T` cannot write through it, so it borrows what the view points at shared, and may keep it
    /// (`Vec([]u8).push`) or hand it back (`mem.replace`). Not `self`: a method's receiver is handed on to functions
    /// that may write through what it is.
    pub(crate) fn moves_a_view_shared(&self, s: &crate::session::Session) -> bool {
        self.mode == Mode::Move && self.name != s.common.self_ && matches!(s.types.get(self.ty), Type::Param { .. })
    }
}

/// Optional high-level cost annotation from `@cost(alloc = ..., work = .logN, cycles = ...)`,
/// lowered onto `func.func` attributes for the Stage 1 `hl-egraph` DAG cost extractor.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FnCost {
    pub alloc: Option<i64>,
    pub work: Option<String>,
    pub cycles: Option<i64>,
}

/// One segment of a `fn.ident(...)` pattern (`"i"`, `$bits: usize`, `"x"`, `$lanes: usize`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IdentPart {
    /// Exact literal substring (`"i"`, `"u"`, `"x"`).
    Literal(Box<str>),
    /// Captures a decimal non-negative integer (no leading zeros except `"0"`) into parameter index `param`.
    Int { param: u16 },
}

/// Inlining policy parsed from `@inline`, `@inline(always)`, `@inline(never)`, or `@inline(hint)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InlineMode {
    /// No `@inline` attribute: default inliner heuristics.
    #[default]
    Default,
    /// `@inline` or `@inline(hint)`: inline hint (`inlinehint`).
    Hint,
    /// `@inline(always)`: force inlining regardless of cost (`alwaysinline`).
    Always,
    /// `@inline(never)`: forbid inlining (`noinline`).
    Never,
}

/// Tail-call policy parsed from `@tailcall`, `@tailcall(always)`, `@tailcall(must)`, `@tailcall(hint)`, or `@tailcall(never)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TailCallMode {
    /// No `@tailcall` attribute: default `tco` pass heuristics.
    #[default]
    Default,
    /// `@tailcall` or `@tailcall(hint)`: request tail-call optimization (`tailcall` / `tail`).
    Hint,
    /// `@tailcall(always)` or `@tailcall(must)`: require guaranteed tail calls (`musttail`).
    Always,
    /// `@tailcall(never)`: opt out of tail-call optimization (`notail`).
    Never,
}

/// Drop behavior declared on an extension method (`@drop` or `@drop(.explicit, msg?)`).
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub enum DropAttr {
    #[default]
    None,
    /// `@drop`: automatic last-use destructor (`fn(move self) -> ()`, at most one per type).
    Auto,
    /// `@drop(.explicit)` or `@drop(.explicit, "message")`: explicit linear consumer (`move self`, extra args and returns allowed).
    Explicit(Option<String>),
}

/// `@resource(...)` lifecycle metadata on an `@import` function for VM tracking, leak reporting, and panic reclamation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResourceAttr {
    Acquire {
        release: String,
        invalid: Option<i64>,
        args: Option<String>,
    },
    Release {
        arg_index: usize,
    },
}

#[derive(Debug, Default)]
pub struct FnHeader {
    pub params: Vec<Param>,
    /// Expanded `..name: Schema` parameter packs in this function's signature.
    pub packs: Vec<ParamPack>,
    /// The parameters an unnamed `..schema` expanded to, by position.
    pub spread: SmallVec<[u16; 4]>,
    /// None when none is written (the unit type) or when `result_bound` is set (`-> some Trait`).
    pub result: Option<TypeId>,
    /// For `-> some Trait` / `-> some Trait(args...)`: the trait bound that the inferred return type must satisfy.
    pub result_bound: Option<(EntityId, Box<[CtValue]>)>,
    /// `-> in T`, `-> inout T`: a projection, a place in what the function borrows from (section 26).
    pub result_mode: Mode,
    /// When `result_mode` is polymorphic (`-> m T` or `-> $m T`), the slot index into `FnHeader::mode_binders`.
    pub result_mode_binder: Option<u16>,
    /// Names of comptime mode binders (`$m` in `fn($m self) -> m T`), indexed at `MODE_BINDERS + k`.
    pub mode_binders: SmallVec<[IdentifierId; 1]>,
    /// Explicit `from(...)` provenance/region targets written on the return type (`-> in Big from(a)`, `-> Slice(T) from(a, b)`).
    pub result_from: SmallVec<[FromTarget; 2]>,
    /// True when a `from(...)` clause was explicitly written on the return type (even `@borrows(.static)` or `@borrows(ctx)`).
    pub has_explicit_result_from: bool,
    /// An expression body (`= expr`): what the folder can run.
    pub body: Option<NodeId>,
    /// `where c` (inline per-parameter `where` clauses + trailing `where`): folded at each call with its binders, all must be true.
    pub where_: SmallVec<[NodeId; 1]>,
    /// `@export`, `@export("name")`, `@export("name", cc = .c)`, `@export(cc = .naked)`: the symbol its IR function has
    /// (its own name, or the one given), not a mangled one, and its calling convention.
    pub export: Option<Export>,
        /// `@import(lib, name = "...", cc = .c)`: a function of another library, with no body here.
    pub extern_: Option<Extern>,
    /// `@pure`: promises no observable external side effects (verified on bodies; trusted on `@import`).
    /// Implies `@noexit`.
    pub pure: bool,
    /// `@noexit` (or `@pure`, which implies `@noexit`): promises not to terminate the host process (`exit`/`abort`).
    pub noexit: bool,
    /// It says something to prove ([`has_contract`]), and is no test.
    pub has_contract: bool,
    /// `#[test]`: never proved, and its asserts are only checked as it runs.
    pub is_test: bool,
    /// `@resource(release = "...", invalid = -1, args = [...])` or `@resource(releases = 0)` on `@import` declarations.
    pub resource: Option<ResourceAttr>,
    /// `@unsafe`: function has safety preconditions; callers must be in an unsafe context, and the body itself is an unsafe context.
    pub is_unsafe: bool,
    /// Bitmask of parameter indices called inside a `scoped { ... }` block in this function's body.
    /// Callers passing closures in those slots are checked so heap/pointer values cannot escape the scope.
    pub scoped_params_mask: u64,
    /// `@inline`, `@inline(always)`, `@inline(never)`, `@inline(hint)`: controls DIL/MLIR/LLVM inlining.
    pub inline: InlineMode,
    /// `@tailcall`, `@tailcall(always)`/`@tailcall(must)`, `@tailcall(never)`, `@tailcall(hint)`: controls DIL/LLVM tail-call optimization.
    pub tailcall: TailCallMode,
    /// `@contextless`: is given no context, and needs one assigned before it can do what needs one.
    pub contextless: bool,
    /// `@cold`: marks the function cold for branch-prediction and code-layout optimization.
    pub cold: bool,
    /// `@hot`: marks the function hot for aggressive inlining and code placement.
    pub hot: bool,
    /// Optional `@cost(alloc = ..., work = .linear, cycles = ...)` hint for `hl-egraph`.
    pub cost: Option<FnCost>,
    /// `@loans(keep)`: what the call does to the loans of the places it changes (`loans.md`, section 4).
    pub loans: Option<LoansEffect>,
    /// `@loans(end, since = m)`: the parameter that is the mark; only the loans made after it end.
    /// `@semantics(invalidates_views | writes_elements | pure_read)`: a fact about the function (`loans.md`, section 8).
    pub semantics: SemanticsDecl,
    /// `pre n > 0`: what the caller owes, as ranges of parameters.
    pub pre: Vec<RangeFact>,
    /// `post result >= 0`: what the function owes, as ranges of the result.
    pub post: Vec<RangeFact>,
    /// `@contract(may_overlap(a, b), no_resize(c))`: promises of an `@unsafe` function that the compiler does not check.
    pub contract: Contract,
    /// Present when declared with `@fact` / `@fact(join = .or | .and | .agree | .intersect)`.
    pub fact_join: Option<String>,
    /// `@drop` (automatic destructor) or `@drop(.explicit, msg?)` (linear explicit consumer).
    pub drop_attr: DropAttr,
    /// The index of an `fn.ir`'s `Ptr(Context)` parameter, which receives the context.
    pub context_slot: Option<u16>,
    /// True if any parameter is compile-time, bounded, a binder, dependent, or holds a binder of this function.
    pub has_generic_params: bool,
    /// True if the signature has no generic parameters, no `where` clause, and no open result type (fast path in `call` / `try_candidate`).
    pub is_plain: bool,
    /// True if any parameter has type `core.syntax.Code`.
    pub has_code_params: bool,
    /// True if the return type is `core.syntax.Code`.
    pub returns_code: bool,
    /// Names of nested type binders (`$U` in `f: fn(T.Elem) -> $U`), indexed at `NESTED_BINDERS + k`.
    pub nested_binders: Vec<IdentifierId>,
    /// Trait/predicate bounds on nested `some Trait` binders inside `some fn(...)` parameters (`(param_index, pred, args)`).
    pub nested_bounds: Vec<(u16, EntityId, Box<[CtValue]>)>,
    /// Pattern segments for `fn.ident(...)` declarations; empty for all other functions.
    pub ident_pattern: Box<[IdentPart]>,
}

impl FnHeader {
    /// Whether this function takes or returns `core.syntax.Code` (compile-time macro / syntax function).
    #[inline]
    pub fn is_code_fn(&self) -> bool {
        self.has_code_params || self.returns_code
    }

    /// Whether this function is exported with `cc = .naked` (no prologue/epilogue, body is inline assembly).
    #[inline]
    pub fn is_naked(&self) -> bool {
        self.export.as_ref().is_some_and(|e| e.cc == "naked")
    }

    /// Returns `(index, param)` for the `@caller` return-scope parameter if this function declares one.
    #[inline]
    pub fn caller_param(&self) -> Option<(usize, &Param)> {
        self.params.iter().enumerate().find(|(_, p)| p.caller)
    }

    /// Extracts the target return type `R` from a `@caller` parameter typed `Return(R)`.
    #[inline]
    pub fn caller_return_ty(&self, s: &crate::session::Session, param_idx: usize) -> Option<TypeId> {
        let p = self.params.get(param_idx)?;
        if !p.caller {
            return None;
        }
        let ret_ent = s.well_known.return_scope?;
        match s.types.get(p.ty) {
            Type::Nominal { entity, args } if *entity == ret_ent && args.len() == 1 => match args[0] {
                CtValue::Type(r) => Some(r),
                _ => None,
            },
            _ => None,
        }
    }

    /// Resolves which parameter indices in `self.params` a returned projection (`-> in T` / `-> inout T`)
    /// or view type (`Slice(T)` / `str` / struct wrapping `memref`) borrows from:
    /// 1. What `@borrows(...)` names, if written (none for `.static` / `ctx`).
    /// 2. Otherwise `self` (parameter 0, borrowed) if present,
    ///    else every borrowable runtime parameter, else none (immortal data).
    pub fn resolve_result_regions(
        &self,
        s: &crate::session::Session,
        resolved_params: Option<&[TypeId]>,
        resolved_result: Option<TypeId>,
    ) -> ResultRegionResolution {
        let res_ty = resolved_result.or(self.result);
        let is_projection = matches!(self.result_mode, Mode::In | Mode::Inout);
        // `-> move ...` explicitly transfers ownership (e.g. `Allocator.allocSlice -> move Option([]T)`),
        // so it does NOT borrow from `self` unless an explicit `from(...)` clause is written.
        let is_view = self.result_mode != Mode::Move && res_ty.is_some_and(|t| is_view_type(s, t));
        if !self.has_explicit_result_from && !is_projection && !is_view {
            return ResultRegionResolution::None;
        }
        if self.has_explicit_result_from {
            let mut out: SmallVec<[u16; 2]> = SmallVec::new();
            for &t in &self.result_from {
                if let FromTarget::Param(idx) = t
                    && !out.contains(&idx)
                {
                    out.push(idx);
                }
            }
            return if out.is_empty() {
                ResultRegionResolution::None
            } else {
                ResultRegionResolution::Params(out)
            };
        }
        let for_mut = self.result_mode == Mode::Inout;
        // Rule 1: `self` receiver (when borrowed / inout) is the canonical projection source.
        if let Some(p0) = self.params.first()
            && matches!(p0.kind, ParamKind::Run | ParamKind::Pack)
            && p0.name == s.common.self_
            && matches!(p0.mode, Mode::Default | Mode::In | Mode::Inout)
        {
            let ty0 = resolved_params.and_then(|rp| rp.first().copied()).unwrap_or(p0.ty);
            if !for_mut || p0.mode == Mode::Inout || contains_memref_or_ptr(s, ty0) {
                let mut out = SmallVec::new();
                out.push(0u16);
                return ResultRegionResolution::Params(out);
            }
        }
        // Rule 2: collect all runtime parameters that can act as a borrow/view source.
        let mut cands: SmallVec<[u16; 4]> = SmallVec::new();
        for (i, p) in self.params.iter().enumerate() {
            if p.caller || !matches!(p.kind, ParamKind::Run | ParamKind::Pack) {
                continue;
            }
            let pty = resolved_params.and_then(|rp| rp.get(i).copied()).unwrap_or(p.ty);
            // (a view that is moved in still points at the caller's data, so where the result is that same `T` it can be
            // handed back; a result of another type, `Box(T)`, borrows from more than it, and names nothing)
            let handed_back = self.result == Some(p.ty) && p.moves_a_view_shared(s) && is_view_type(s, pty)
                || res_ty.is_some_and(|r| is_view_type(s, r)) && p.moves_a_copied_view(s, pty);
            let mode = if handed_back { Mode::Default } else { p.mode };
            if can_be_borrow_source(s, mode, pty, for_mut) {
                cands.push(i as u16);
            }
        }
        if cands.is_empty() {
            ResultRegionResolution::None
        } else {
            ResultRegionResolution::Params(cands.into_iter().collect())
        }
    }

    /// Index of the variadic parameter (`...xs: T`, `...[N] xs: T`, `...[$N] xs: T`), if any.
    #[inline]
    pub fn variadic_index(&self) -> Option<usize> {
        self.params.iter().position(|p| p.variadic.is_some())
    }

    /// Whether this function declares a variadic parameter.
    #[inline]
    pub fn has_variadic(&self) -> bool {
        self.variadic_index().is_some()
    }
}

/// Whether a value of `ty` keeps elements in itself (an inline array), so that a view can point into the value.
pub fn has_inline_elements(s: &crate::session::Session, ty: TypeId) -> bool {
    fn walk(s: &crate::session::Session, ty: TypeId, seen: &mut SmallVec<[TypeId; 8]>) -> bool {
        if seen.contains(&ty) {
            return false;
        }
        seen.push(ty);
        match s.types.get(ty) {
            // `builtin.array.make(T, N)` in a field is still a type expression here: what can't be told apart from
            // inline storage counts as it, so a view is never let outlive a write to the value.
            Type::Array { .. } | Type::Dependent { .. } | Type::Param { .. } => true,
            Type::Tuple { elems, .. } => elems.iter().any(|&e| walk(s, e, seen)),
            Type::Nominal { entity, args } => match s.entities.header(*entity) {
                Some(Header::Record(h)) => h
                    .fields
                    .iter()
                    .any(|f| !f.compile_time && walk(s, crate::types::subst::subst(s, f.ty, *entity, args), seen)),
                Some(Header::Enum(h)) => h
                    .variants
                    .iter()
                    .any(|v| v.payload.iter().any(|&t| walk(s, crate::types::subst::subst(s, t, *entity, args), seen))),
                _ => true,
            },
            _ => false,
        }
    }
    walk(s, ty, &mut SmallVec::new())
}

/// Constructs `Slice(elem)` using the library's `@compiler(Slice)` struct (or `Type::Error` if not loaded).
pub fn slice_type(s: &crate::session::Session, elem: TypeId) -> TypeId {
    match s.well_known.slice {
        Some(slice) => s.types.intern(Type::Nominal {
            entity: slice,
            args: Box::new([CtValue::Type(elem)]),
        }),
        None => s.types.error(),
    }
}

/// Constructs `FixedArray(elem, len)` using the library's `@compiler(FixedArray)` struct (or bare `Type::Array`).
pub fn fixed_array_type(s: &crate::session::Session, elem: TypeId, len: CtValue) -> TypeId {
    match s.well_known.fixed_array {
        Some(arr) => s.types.intern(Type::Nominal {
            entity: arr,
            args: Box::new([CtValue::Type(elem), len]),
        }),
        None => s.types.intern(Type::Array { elem, len }),
    }
}

/// An exported function (`@export`): its symbol name and calling convention.
#[derive(Debug, Clone)]
pub struct Export {
    pub symbol: String,
    /// The calling convention's name as the IR writes it (`dark`, the language's own and the default; `c`; `naked`; a platform's).
    pub cc: String,
}

/// A function of another library (`@import`): which library, its symbol there, and how it is called.
#[derive(Debug, Clone)]
pub struct Extern {
    /// The library it is in; none for a symbol that whatever links or hosts the program provides.
    pub library: Option<EntityId>,
    pub symbol: String,
    /// The calling convention's name as the IR writes it (`dark`, the language's own and the default; `c`; a platform's).
    pub cc: String,
    /// `@pure`: what it gives depends on its arguments alone, so a compile-time call that reaches it may be cached.
    pub pure: bool,
}

#[derive(Debug, Clone)]
pub struct Field {
    pub name: IdentifierId,
    pub ty: TypeId,
    pub default: Option<NodeId>,
    /// File owning `default` when spliced from another file's schema (`None` means this record's own file).
    pub default_file: Option<FileId>,
    /// Compile-time value or quoted default synthesized by a `Schema`.
    pub default_val: Option<crate::comptime::value::CtDefault>,
    /// `$name: T`: known at compile time.
    pub compile_time: bool,
    /// `using name: T`: its names are promoted.
    pub using: bool,
    /// `@private`: visible only within the declaring file/package.
    pub private: bool,
    /// Granular field visibility (`Public`, `Package`, `File`).
    pub visibility: crate::comptime::value::CtVisibility,
    /// Borrowed field mode (`allocator: in Allocator`), or `Mode::Default` for owned embedded fields.
    pub mode: Mode,
    /// `@compiler(X)`: the compiler's meaning of it.
    pub binding: Option<String>,
    /// `@align(N)`: explicit minimum byte alignment (power of two >= 1), if resolved at header time.
    pub align: Option<u64>,
    /// `@align(expr)`: deferred alignment expression when it depends on generic parameters.
    pub align_expr: Option<NodeId>,
}

/// One operand inside a struct `@invariant(...)` predicate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InvariantTerm {
    /// `self.<field>`
    Field(IdentifierId),
    /// `self.<field>.len()` (e.g. `self.buf.len()` on a `Slice`/`memref` field)
    FieldLen(IdentifierId),
    /// Integer literal constant (including negated literals like `-1`)
    Const(i128),
}

/// Comparison operator inside a struct `@invariant(...)` predicate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InvariantCmp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl InvariantCmp {
    pub fn flip(self) -> Self {
        match self {
            Self::Eq => Self::Eq,
            Self::Ne => Self::Ne,
            Self::Lt => Self::Gt,
            Self::Le => Self::Ge,
            Self::Gt => Self::Lt,
            Self::Ge => Self::Le,
        }
    }
}

/// One atomic comparison from a struct's `@invariant(...)` attribute(s).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordInvariant {
    pub lhs: InvariantTerm,
    pub cmp: InvariantCmp,
    pub rhs: InvariantTerm,
}

/// Compile-time marker assertion written on a `struct`, `union`, or `enum` declaration
/// (e.g. `Header :: struct: Pod`, `Tag :: struct: Zst`, `Handle :: struct: ~Copy, Move`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypeMarkerCheck {
    Sized,
    Move,
    Send,
    Sync,
    Pod,
    Zst,
    ZeroValid,
    NoPadding,
    AllBitPatternsValid,
    NeedsDrop,
}

impl TypeMarkerCheck {
    pub fn name(self) -> &'static str {
        match self {
            Self::Sized => "Sized",
            Self::Move => "Move",
            Self::Send => "Send",
            Self::Sync => "Sync",
            Self::Pod => "Pod",
            Self::Zst => "Zst",
            Self::ZeroValid => "ZeroValid",
            Self::NoPadding => "NoPadding",
            Self::AllBitPatternsValid => "AllBitPatternsValid",
            Self::NeedsDrop => "NeedsDrop",
        }
    }
}

#[derive(Debug)]
pub struct RecordHeader {
    pub params: Vec<Generic>,
    /// Its representation words (`c`, `packed`, `opaque`, ...), and its variant (`comptime`).
    pub repr: Vec<IdentifierId>,
    pub variant: Option<IdentifierId>,
    /// Explicit `: Copy` assertion on the declaration (plain structs are structurally `Copy` by default).
    pub copy: bool,
    /// Explicit `: ~Copy` opt-out on the declaration (move-only even without `@drop`).
    pub no_copy: bool,
    /// Explicit `: ~Move` on the declaration (address-pinned: no move, no copy).
    pub pinned: bool,
    /// Explicit `: ~Send` opt-out on the declaration (cannot be transferred across threads).
    pub no_send: bool,
    /// Explicit `: ~Sync` opt-out on the declaration (cannot be shared across threads).
    pub no_sync: bool,
    /// Explicit `: ~Default` opt-out on the declaration (no automatic `Default` impl).
    pub no_default: bool,
    /// Explicit `: ~Trait` opt-outs on the declaration (suppresses blanket `extend $T: Trait` impls such as `~Display`).
    pub opted_out_traits: Vec<EntityId>,
    /// Additional marker assertions checked once layout/flags are computed at `EntityStage::Sized`.
    pub marker_checks: SmallVec<[(TypeMarkerCheck, NodeId); 2]>,
    pub fields: Vec<Field>,
    /// Unresolved `..Schema` field splices inside generic structs (expanded per concrete instance).
    pub splices: Vec<NodeId>,
    /// True if any field is `using`, has `Type::Fn`, or is open (allows `member_call` to skip `field_type` in O(1)).
    pub has_fn_field: bool,
    /// Struct-level `@invariant(...)` predicates checked on construction (when safety checks are on)
    /// and assumed for VRP / `hl-egraph` / LLVM on field reads.
    pub invariants: Vec<RecordInvariant>,
    /// Struct-level `@align(N)` minimum byte alignment (power of two >= 1), if resolved at header time.
    pub align: Option<u64>,
    /// Struct-level `@align(expr)` deferred expression when it depends on generic parameters.
    pub align_expr: Option<NodeId>,
}

impl RecordHeader {
    /// Intersects all constant-bound `@invariant(...)` predicates on `field` into an unsigned bit-pattern
    /// interval `(lo_u, hi_u)` suitable for `arith.assume_range` (returns `None` if unconstrained).
    pub fn field_invariant_range(&self, field: IdentifierId, bits: u32, signed: bool) -> Option<(u128, u128)> {
        if self.invariants.is_empty() || !(2..=64).contains(&bits) {
            return None;
        }
        let mask = if bits == 64 { u64::MAX as u128 } else { (1u128 << bits) - 1 };
        let (mut lo_s, mut hi_s) = if bits == 64 {
            (i64::MIN as i128, i64::MAX as i128)
        } else {
            (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1)
        };
        let (mut lo_u, mut hi_u) = (0u128, mask);
        let mut constrained = false;

        for inv in &self.invariants {
            let (cmp, c) = match (&inv.lhs, &inv.rhs) {
                (InvariantTerm::Field(f), InvariantTerm::Const(c)) if *f == field => (inv.cmp, *c),
                (InvariantTerm::Const(c), InvariantTerm::Field(f)) if *f == field => (inv.cmp.flip(), *c),
                _ => continue,
            };
            if signed {
                match cmp {
                    InvariantCmp::Eq => {
                        lo_s = lo_s.max(c);
                        hi_s = hi_s.min(c);
                        constrained = true;
                    }
                    InvariantCmp::Ge => {
                        lo_s = lo_s.max(c);
                        constrained = true;
                    }
                    InvariantCmp::Gt => {
                        lo_s = lo_s.max(c.saturating_add(1));
                        constrained = true;
                    }
                    InvariantCmp::Le => {
                        hi_s = hi_s.min(c);
                        constrained = true;
                    }
                    InvariantCmp::Lt => {
                        hi_s = hi_s.min(c.saturating_sub(1));
                        constrained = true;
                    }
                    InvariantCmp::Ne => {
                        if lo_s == c {
                            lo_s = lo_s.saturating_add(1);
                            constrained = true;
                        } else if hi_s == c {
                            hi_s = hi_s.saturating_sub(1);
                            constrained = true;
                        }
                    }
                }
            } else {
                if c < 0 {
                    continue;
                }
                let cu = (c as u128).min(mask);
                match cmp {
                    InvariantCmp::Eq => {
                        lo_u = lo_u.max(cu);
                        hi_u = hi_u.min(cu);
                        constrained = true;
                    }
                    InvariantCmp::Ge => {
                        lo_u = lo_u.max(cu);
                        constrained = true;
                    }
                    InvariantCmp::Gt => {
                        lo_u = lo_u.max(cu.saturating_add(1));
                        constrained = true;
                    }
                    InvariantCmp::Le => {
                        hi_u = hi_u.min(cu);
                        constrained = true;
                    }
                    InvariantCmp::Lt => {
                        if cu > 0 {
                            hi_u = hi_u.min(cu - 1);
                            constrained = true;
                        }
                    }
                    InvariantCmp::Ne => {
                        if lo_u == cu && cu < mask {
                            lo_u = cu + 1;
                            constrained = true;
                        } else if hi_u == cu && cu > 0 {
                            hi_u = cu - 1;
                            constrained = true;
                        }
                    }
                }
            }
        }
        if !constrained {
            return None;
        }
        if signed {
            if lo_s > hi_s {
                return None;
            }
            let min_s = if bits == 64 { i64::MIN as i128 } else { -(1i128 << (bits - 1)) };
            let max_s = if bits == 64 { i64::MAX as i128 } else { (1i128 << (bits - 1)) - 1 };
            if lo_s <= min_s && hi_s >= max_s {
                return None;
            }
            Some(((lo_s as u128) & mask, (hi_s as u128) & mask))
        } else {
            if lo_u > hi_u || (lo_u == 0 && hi_u == mask) {
                return None;
            }
            Some((lo_u, hi_u))
        }
    }
}

#[derive(Debug)]
pub struct Variant {
    pub name: IdentifierId,
    pub payload: Vec<TypeId>,
    /// The number that says a value is this variant: written (`a = 1`), else one more than the previous variant's,
    /// starting at 0.
    pub tag: i128,
    /// Whether `tag` is what a value says (written, or a `char`'s or `bool`'s), not just the variant's place.
    pub explicit: bool,
    /// The variant's value in an enum backed by one ([`EnumHeader::raw`]).
    pub raw: Option<CtValue>,
    pub binding: Option<String>,
}

#[derive(Debug)]
pub struct EnumHeader {
    pub params: Vec<Generic>,
    pub repr: Vec<IdentifierId>,
    /// `enum: u8`: the tag's type, written after `:` on the `enum` header.
    pub tag: Option<TypeId>,
    /// `enum: str` (`char`, `bool`, a struct): what each variant's value is, when it isn't the integer tag itself.
    pub raw: Option<TypeId>,
    pub variant: Option<IdentifierId>,
    /// Explicit `: Copy` assertion on the declaration (plain enums are structurally `Copy` by default).
    pub copy: bool,
    /// Explicit `: ~Copy` opt-out on the declaration (move-only even without `@drop`).
    pub no_copy: bool,
    /// Explicit `: ~Move` on the declaration (address-pinned: no move, no copy).
    pub pinned: bool,
    /// Explicit `: ~Send` opt-out on the declaration (cannot be transferred across threads).
    pub no_send: bool,
    /// Explicit `: ~Sync` opt-out on the declaration (cannot be shared across threads).
    pub no_sync: bool,
    /// Explicit `: ~Default` opt-out on the declaration (no automatic `Default` impl).
    pub no_default: bool,
    /// Explicit `: ~Trait` opt-outs on the declaration (suppresses blanket `extend $T: Trait` impls such as `~Display`).
    pub opted_out_traits: Vec<EntityId>,
    /// Additional marker assertions checked once layout/flags are computed at `EntityStage::Sized`.
    pub marker_checks: SmallVec<[(TypeMarkerCheck, NodeId); 2]>,
    pub variants: Vec<Variant>,
}

/// The header of `e`, folded from its declaration. A part that can't be folded is reported (in the folder's
/// problems) and becomes the error type, so the header is still made; a part that waits stops it.
pub fn build(f: &mut Folder<'_>, e: EntityId) -> Result<Header, Stop> {
    let entity = *f.s.entities.get(e);
    if entity.kind == EntityKind::Instance {
        return instance(f, e);
    }
    let tree = f.tree(entity.file);
    let n = entity.node;
    let mut env = Env::new(entity.file);
    // an extension's member: `Self` is the type it extends
    let mut is_generic_ext = false;
    if let Some(ext) = entity.owner {
        match f.header(ext)? {
            Header::Extension { target, binders, traits, .. } => {
                is_generic_ext = !binders.is_empty();
                for &written in traits {
                    if let Type::Nominal { entity, .. } = f.s.types.get(written).clone() {
                        f.header(entity)?;
                    }
                }
                extension_env(f, &mut env, ext, *target, binders);
            }
            _ => return Err(Stop::Failed),
        }
    }
    super::tags::check(f, &env, n, e)?;
    let slot = |i: usize| Some(tree.child(n, i)).filter(|&c| tree.kind(c) != K::None);
    match entity.kind {
        EntityKind::Constant => {
            // `x :: tag(...)` is read where a mark names it: there is no value to compute
            if super::tags::declares_tag(f, e)? {
                return super::tags::tag_constant(f, e);
            }
            let prev_generic = f.generic;
            if is_generic_ext {
                f.generic = true;
            }
            let rhs_node = tree.child(n, 3);
            // `K: f32 : 3` holds the float: a constant written as a float type is folded as one
            let float_ann = match slot(2) {
                Some(ty_node) => Some(f.ty_or_error(&env, ty_node)?)
                    .filter(|&t| matches!(f.s.types.get(t), Type::Float { lanes: 1, scalable: false, .. })),
                None => None,
            };
            let folded = match float_ann {
                Some(t) => f.fold_expected(&env, rhs_node, Some(t)),
                None => f.fold_constant(&env, rhs_node),
            };
            let mut const_ty = f.last_expr_ty;
            f.generic = prev_generic;
            let in_core = f.s.workspace.core == Some(f.s.sources.get(entity.file).package);
            let value = match folded {
                Err(Stop::Generic) => CtValue::Type(f.s.types.deferred()),
                Err(Stop::Failed)
                    if !is_generic_ext
                        && !in_core
                        && !f.problems.is_empty()
                        && f.problems.iter().all(|p| matches!(p.problem, Problem::NeedsVm)) =>
                {
                    let cid = f
                        .s
                        .entities
                        .get_or_create_implicit_comptime(f.stages, entity.file, rhs_node);
                    match f.computed(cid) {
                        Ok(Some(v)) => {
                            f.problems.clear();
                            if let Some(ty) =
                                f.s.sides.get(&entity.file).and_then(|side| side.ty(rhs_node))
                            {
                                const_ty = Some(ty);
                            }
                            v.clone()
                        }
                        Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                        Ok(None) | Err(Stop::Failed) | Err(Stop::Generic) => {
                            CtValue::Type(f.s.types.error())
                        }
                    }
                }
                Err(Stop::Failed) => CtValue::Type(f.s.types.error()),
                other => other?,
            };
            if let Some(ty_node) = slot(2) {
                let ann_ty = f.ty_or_error(&env, ty_node)?;
                if ann_ty != f.s.types.error() {
                    f.s.entities.set_const_type(e, ann_ty);
                }
            } else if let Some(ty) = const_ty
                && match (&value, f.s.types.get(ty)) {
                    (CtValue::WideInt(_), Type::Int { .. })
                    | (CtValue::Float(_) | CtValue::Float128(_), Type::Float { .. })
                    | (CtValue::SomeFn { .. }, Type::SomeFn { .. })
                    | (CtValue::Record(_), Type::Nominal { .. })
                    | (CtValue::Tuple(_), Type::Tuple { .. } | Type::Unit)
                    | (CtValue::Array(_), Type::Array { .. }) => true,
                    // `K :: 16usize` is what its suffix says. Other integer constants stay untyped.
                    (CtValue::Int(_), Type::Int { .. } | Type::Index { .. }) => tree.kind(rhs_node) == K::Suffixed,
                    _ => false,
                }
            {
                f.s.entities.set_const_type(e, ty);
            }
            // `S.{ … }` writes its type, which the record it folds to doesn't carry
            let rhs = tree.child(n, 3);
            // (the fold's last type may be that of a field, so the written one wins)
            if matches!(value, CtValue::Record(_))
                && tree.kind(rhs) == K::StructLit
                && tree.kind(tree.child(rhs, 0)) != K::None
            {
                let ty = f.ty_or_error(&env, tree.child(rhs, 0))?;
                if matches!(f.s.types.get(ty), Type::Nominal { .. }) {
                    f.s.entities.set_const_type(e, ty);
                }
            }
            // `[a, b, c]` is a `FixedArray` of its first element's type, as a local written so is
            if let CtValue::Array(values) = &value
                && !const_ty.is_some_and(|ty| matches!(f.s.types.get(ty), Type::Array { .. }))
                && tree.kind(rhs) == K::Array
                && let (Some(first), Some(written)) = (values.first(), tree.nodes(rhs).next())
                && let Some(elem) = element_type(f, &env, written, first)?
            {
                let len = CtValue::Int(values.len() as i128);
                let ty = match f.s.well_known.fixed_array {
                    Some(entity) => f.s.types.intern(Type::Nominal { entity, args: Box::new([CtValue::Type(elem), len]) }),
                    None => f.s.types.intern(Type::Array { elem, len }),
                };
                f.s.entities.set_const_type(e, ty);
            }
            // `(a, b)`: the tuple of its elements' types
            if let CtValue::Tuple(values) = &value
                && !const_ty.is_some_and(|ty| matches!(f.s.types.get(ty), Type::Tuple { .. }))
                && tree.kind(rhs) == K::Tuple
                && tree.nodes(rhs).count() == values.len()
            {
                let mut elems = Vec::with_capacity(values.len());
                for (written, value) in tree.nodes(rhs).zip(values.iter()) {
                    let Some(elem) = element_type(f, &env, written, value)? else { break };
                    elems.push(elem);
                }
                if elems.len() == values.len() {
                    let ty = f.s.types.intern(Type::Tuple { elems: elems.into(), names: Box::new([]) });
                    f.s.entities.set_const_type(e, ty);
                }
            }
            // a constant struct holds every field, so that it can be written into code
            let value = match f.s.entities.const_type(e) {
                Some(ty) if matches!(value, CtValue::Record(_)) => super::tags::completed(f, value, ty, 0)?,
                _ => value,
            };
            Ok(Header::Constant(value))
        }
        EntityKind::Variable => {
            let tokens = f.tokens(env.file);
            let attrs = tree.child(n, 0);
            let thread_local = tree.kind(attrs) == K::Attrs
                && tree.attr(tokens, attrs, f.s.common.thread_local).is_some();
            let ann_ty = match slot(2) {
                Some(t) => Some(f.ty_or_error(&env, t)?),
                None => None,
            };
            let rhs = tree.child(n, 3);
            let is_uninit = tree.kind(rhs) == K::None
                || (tree.kind(rhs) == K::Name
                    && tree.token(rhs).is_some_and(|tok| tokens.get_identifier(tok) == f.s.common.wildcard));
            let (ty, init) = if is_uninit {
                let ty = match ann_ty {
                    Some(t) => t,
                    None => f.s.types.error(),
                };
                (ty, None)
            } else {
                let folded = f.fold_constant(&env, rhs);
                let const_ty = f.last_expr_ty;
                let mut value = match folded {
                    Err(Stop::Failed) => {
                        return Ok(Header::Variable(VariableHeader {
                            ty: ann_ty.unwrap_or_else(|| f.s.types.error()),
                            init: None,
                            thread_local,
                        }));
                    }
                    Err(Stop::Generic) => {
                        return Ok(Header::Variable(VariableHeader {
                            ty: ann_ty.unwrap_or_else(|| f.s.types.deferred()),
                            init: None,
                            thread_local,
                        }));
                    }
                    other => other?,
                };
                let inferred_ty = if let Some(t) = ann_ty {
                    t
                } else if let Some(t) = const_ty {
                    t
                } else if let Some(t) = element_type(f, &env, rhs, &value)? {
                    t
                } else {
                    f.s.types.error()
                };
                if matches!(value, CtValue::Record(_)) && inferred_ty != f.s.types.error() {
                    value = super::tags::completed(f, value, inferred_ty, 0)?;
                }
                (inferred_ty, Some(value))
            };
            Ok(Header::Variable(VariableHeader { ty, init, thread_local }))
        }
        // `fn.trait`: its body run over `Requires`, a trait's header (section 20)
        EntityKind::Function(Flavour::Trait) => super::traits::builder(f, e, &env, tree.child(n, 3)),
        EntityKind::Function(_) => function(f, e, env, tree.child(n, 3)),
        // made above
        EntityKind::Instance => Err(Stop::Failed),
        EntityKind::Struct | EntityKind::Union => record(f, e, env, n, tree.child(n, 3)),
        EntityKind::Enum => enumeration(f, e, env, n, tree.child(n, 3)),
        EntityKind::Extension => {
            // (target, trait | None, where | None, members...): its binders are its parameters
            let target = tree.child(n, 0);
            // bound before the target is read, so a later part may name an earlier `$T` (`extend Pair($T, T)`)
            let mut names = Vec::new();
            collect_binders(f, env.file, target, &mut names);
            let mut target_env = Env::new(env.file);
            for (k, &b) in names.iter().enumerate() {
                target_env.bind(b, CtValue::Type(f.s.types.intern(Type::Param { owner: e, index: k as u16 })));
            }
            f.binders = Some((e, names.clone()));
            let saved_problems = f.problems.len();
            let folded = f.ty(if names.is_empty() { &env } else { &target_env }, target);
            let (_, binders) = f.binders.take().expect("binders");
            let target = match folded {
                Ok(t) => t,
                Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                Err(_) => {
                    // If `target` is a call to a type-returning function (`fn(...) -> type`) that couldn't fold
                    // structurally (e.g. `Simd($T, .fixed($D))`, `SInt($Bits)`, or a branching user type function),
                    // keep it as `Type::Dependent { owner: e, node: target }` so extension matching resolves its
                    // binders automatically via `CallMemo::type_reverse`.
                    if super::traits::is_extractable_type_fn_call(f, env.file, target)? {
                        f.problems.truncate(saved_problems);
                        f.s.types.intern(Type::Dependent { owner: e, node: target })
                    } else {
                        f.s.types.error()
                    }
                }
            };
            let where_ = tree.child(n, 2);
            let where_ = (tree.kind(where_) == K::Where).then(|| tree.child(where_, 0));
            // Fold conformed traits (`extend T: A, FromDyn(Tr)`), binding extension binders and `Self`.
            let mut traits = Vec::new();
            let supers_node = tree.child(n, 1);
            if tree.kind(supers_node) == K::Supers {
                let mut s_env = Env::new(env.file);
                extension_env(f, &mut s_env, e, target, &binders);
                let prev_infer = f.allow_infer;
                f.allow_infer = true;
                for item in tree.nodes(supers_node) {
                    let before_t = f.problems.len();
                    match f.fold(&s_env, item) {
                        Ok(CtValue::Type(t)) => traits.push(t),
                        Err(Stop::Wait(k)) => {
                            f.allow_infer = prev_infer;
                            return Err(Stop::Wait(k));
                        }
                        _ => f.problems.truncate(before_t),
                    }
                }
                f.allow_infer = prev_infer;
            }
            // `extend T: A, B { ... }`: the members each trait asks for are written in this block
            Ok(Header::Extension { target, binders, where_, traits })
        }
        EntityKind::Library => library(f, &env, tree.child(n, 3)),
        // a computed argument: checked as a function of no parameters whose body is the expression
        EntityKind::Comptime => Ok(Header::Function(FnHeader {
            params: Vec::new(),
            packs: Vec::new(),
            spread: SmallVec::new(),
            result: None,
            result_bound: None,
            result_mode: Mode::Default,
            result_mode_binder: None,
            mode_binders: SmallVec::new(),
            result_from: SmallVec::new(),
            has_explicit_result_from: false,
            body: Some(n),
            where_: SmallVec::new(),
            export: None,
            extern_: None,
            pure: false,
            noexit: false,
            has_contract: false,
            is_test: false,
            resource: None,
            is_unsafe: false,
            scoped_params_mask: 0,
            inline: InlineMode::Default,
            tailcall: TailCallMode::Default,
            cold: false,
            contextless: false,
            hot: false,
            cost: None,
            loans: None,
            semantics: SemanticsDecl::default(),
            pre: Vec::new(),
            post: Vec::new(),
            contract: Contract::default(),
            fact_join: None,
            drop_attr: DropAttr::None,
            context_slot: None,
            has_generic_params: false,
            is_plain: true,
            has_code_params: false,
            returns_code: false,
            nested_binders: Vec::new(),
            nested_bounds: Vec::new(),
            ident_pattern: Box::new([]),
        })),
        EntityKind::Trait => super::traits::sugar(f, e, &env, tree.child(n, 3)),
        EntityKind::Import(_) | EntityKind::Operator => Ok(Header::None),
    }
}

/// `fn(params) -> R = body`: the parameters' kinds, modes and types (a `$T: type` binds `T` for the ones after it),
/// the result, and the body when it is one expression.
/// The type of an element of an array or tuple constant: the one its first element writes (`S.{ … }`, `1i64`), else the default type
/// of a literal of its value.
fn element_type(f: &mut Folder<'_>, env: &Env, written: NodeId, value: &CtValue) -> Result<Option<TypeId>, Stop> {
    let tree = f.tree(env.file);
    if tree.kind(written) == K::StructLit && tree.kind(tree.child(written, 0)) != K::None {
        return Ok(Some(f.ty_or_error(env, tree.child(written, 0))?));
    }
    let _ = f.fold(env, written)?;
    let folded = f.last_expr_ty;
    if let (CtValue::Int(_), None) = (value, folded) {
        // a literal with no suffix is an `isize`
        return Ok(Some(f.s.types.intern(Type::Index { signed: true })));
    }
    let default = match value {
        CtValue::Bool(_) => f.s.well_known.default_bool,
        CtValue::Float(_) | CtValue::Float128(_) => f.s.well_known.default_float,
        CtValue::Bytes(_) => f.s.well_known.default_string,
        _ => return Ok(folded),
    };
    if let Some(ty) = folded {
        return Ok(Some(ty));
    }
    let Some(entity) = default else { return Ok(None) };
    Ok(match f.header(entity)? {
        Header::Constant(CtValue::Type(ty)) => Some(*ty),
        _ => None,
    })
}

fn function(f: &mut Folder<'_>, e: EntityId, mut env: Env, func: NodeId) -> Result<Header, Stop> {
    let tree = f.tree(env.file);
    let tokens = f.tokens(env.file);
    let c = &f.s.common;
    let list = tree.child(func, 1);
    let mut params = Vec::new();
    let mut packs = Vec::new();
    // the parameters an unnamed `..schema` gave: named in the body though nothing there declares them
    let mut spread: SmallVec<[u16; 4]> = SmallVec::new();
    let mut param_wheres: SmallVec<[NodeId; 1]> = SmallVec::new();
    let mut pending_param_froms: SmallVec<[(usize, NodeId); 2]> = SmallVec::new();
    // binders written inside a parameter's type (`t: Tag($T)`): the function's parameters after its own, solved from
    // the argument's type at each call (section 19)
    let mut nested: Vec<IdentifierId> = Vec::new();
    let mut nested_bounds: Vec<(u16, EntityId, Box<[CtValue]>)> = Vec::new();
    let mut mode_binders: SmallVec<[IdentifierId; 1]> = SmallVec::new();
    let mut seen_variadic = false;
    let is_ident_fn = f.s.entities.get(e).kind == EntityKind::Function(Flavour::Ident);
    let mut ident_parts: Vec<IdentPart> = Vec::new();
    // `fn.syntax`'s items are the forms table's, not parameters
    if tree.kind(list) == K::Params {
        for p in tree.nodes(list) {
            let index = params.len();
            match tree.kind(p) {
                // `fn.ident("i", $bits: usize)`: literal substring segment of the identifier pattern
                K::Str if is_ident_fn => {
                    if let Some(tok) = tree.token(p)
                        && tokens.get_kind(tok) == Tok::StringLiteral
                    {
                        let text = f.s.stores.string_literals().get(tokens.get_string_literal(tok));
                        ident_parts.push(IdentPart::Literal(text.into()));
                    }
                }
                // `ParamSplice`: `..pack: Schema` -> expands schema into real parameters and records a `ParamPack`.
                K::ParamSplice => {
                    let (_, _, name_node, schema_node) = tree.children4(p);
                    // none written: the fields are parameters by their own names, and there is no pack
                    let pack_name = match tree.kind(name_node) {
                        K::Name => Some(f.ident(env.file, name_node).0),
                        K::None => None,
                        _ => continue,
                    };
                    let start = params.len() as u16;
                    let schema = f.fold_schema(&env, schema_node)?;
                    for fs in schema.fields.iter() {
                        if params.iter().any(|existing: &Param| existing.name == fs.name) {
                            let dup = f.s.stores.identifiers().get(fs.name).to_owned();
                            let at = tree.span(p).start_index();
                            f.problems.push(Located {
                                file: env.file,
                                at,
                                node: Some(p),
                                problem: Problem::BadArguments {
                                    what: format!("duplicate spliced parameter `{dup}`"),
                                },
                            });
                            continue;
                        }
                        let (default, default_file, default_val) = match &fs.default {
                            crate::comptime::value::CtDefault::None => (None, None, None),
                            crate::comptime::value::CtDefault::Node { file, node } => (Some(*node), Some(*file), None),
                            other => (None, None, Some(other.clone())),
                        };
                        let pmode = crate::comptime::schema::u8_to_mode(fs.mode);
                        env.bind(fs.name, CtValue::Typed(fs.ty));
                        params.push(Param {
                            name: fs.name,
                            kind: ParamKind::Run,
                            mode: pmode,
                            mode_binder: None,
                            ty: fs.ty,
                            default,
                            default_file,
                            default_val,
                            bound: None,
                            bound_args: Box::new([]),
                            some_fn: None,
                            binder: None,
                            variadic: None,
                            from: SmallVec::new(),
                            caller: false,
                            written: false,
                            alias: false,
                            value_match: None,
                        });
                    }
                    let len = (params.len() as u16).saturating_sub(start);
                    if let Some(name) = pack_name {
                        packs.push(ParamPack {
                            name,
                            decl: p,
                            start,
                            len,
                            source_ty: schema.root,
                        });
                    } else {
                        spread.extend(start..start + len);
                    }
                }
                // `Param`: (attrs | None, mode | None, name, type | None, [Where,] default | None)
                // `VariadicParam`: (attrs | None, mode | None, count | None, name, type | None, [Where,] default | None)
                K::Param | K::VariadicParam => {
                    let is_variadic = tree.kind(p) == K::VariadicParam;
                    let param_attrs = tree.child(p, 0);
                    let is_caller = !is_variadic
                        && tree.kind(param_attrs) != K::None
                        && tree.attr(tokens, param_attrs, c.caller).is_some();
                    let is_written = tree.kind(param_attrs) != K::None
                        && tree.attr(tokens, param_attrs, c.written).is_some();
                    let (mode_node, count_node, name_node, mut ty_node, after_ty_idx) = if is_variadic {
                        (tree.child(p, 1), tree.child(p, 2), tree.child(p, 3), tree.child(p, 4), 5)
                    } else {
                        let (_, mode_node, name_node, ty_node) = tree.children4(p);
                        (mode_node, NodeId::INVALID, name_node, ty_node, 4)
                    };
                    let slot_after = tree.child(p, after_ty_idx);
                    let (inline_where, default_node) = if tree.kind(slot_after) == K::Where {
                        (Some(tree.child(slot_after, 0)), tree.child(p, after_ty_idx + 1))
                    } else {
                        (None, slot_after)
                    };
                    let env_file = env.file;
                    let (mut mode, mut mode_binder) =
                        resolve_mode_spec(f, &mut env, env_file, mode_node, e, &mut mode_binders, false);
                    // Compile-time value / tag pattern parameter (`fn(a: i32, 3)`, `fn(a: i32, "hello")`, `fn(self, $U: type, .try)`).
                    if !is_variadic
                        && matches!(
                            tree.kind(name_node),
                            K::Int | K::Prefix | K::Suffixed | K::Str | K::Char | K::Bool | K::ImplicitMember
                        )
                    {
                        let matched = match tree.kind(name_node) {
                            K::ImplicitMember => tree
                                .tokens(name_node)
                                .find(|&t| matches!(tokens.get_kind(t), Tok::Identifier | Tok::RawIdentifier))
                                .map(|t| ParamMatch::Tag(tokens.get_identifier(t))),
                            K::Str => tree
                                .token(name_node)
                                .filter(|&at| tokens.get_kind(at) == Tok::StringLiteral)
                                .map(|at| {
                                    let s = f.s.stores.string_literals().get(tokens.get_string_literal(at));
                                    ParamMatch::Str(s.to_owned().into_boxed_str())
                                }),
                            K::Char => tree
                                .token(name_node)
                                .filter(|&at| tokens.get_kind(at) == Tok::CharLiteral)
                                .map(|at| ParamMatch::Char(tokens.get_char_literal(at))),
                            K::Bool => tree
                                .token(name_node)
                                .map(|at| ParamMatch::Bool(tokens.get_kind(at) == Tok::TrueLiteral)),
                            K::Int | K::Prefix | K::Suffixed => match f.fold(&env, name_node) {
                                Ok(CtValue::Int(v)) => Some(ParamMatch::Int(v)),
                                Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                                _ => None,
                            },
                            _ => None,
                        };
                        if let Some(vm) = matched {
                            params.push(Param {
                                name: c.wildcard,
                                kind: ParamKind::Const,
                                mode: Mode::Default,
                                mode_binder: None,
                                ty: f.s.types.unit(),
                                default: None,
                                default_file: None,
                                default_val: None,
                                bound: None,
                                bound_args: Box::new([]),
                                some_fn: None,
                                binder: None,
                                variadic: None,
                                from: SmallVec::new(),
                                caller: false,
                                written: false,
                                alias: false,
                                value_match: Some(vm),
                            });
                            continue;
                        }
                    }
                    let (kind, name) = match tree.kind(name_node) {
                        K::Binder => (ParamKind::Const, tree.child(name_node, 0)),
                        K::BakeBinder => (ParamKind::Bake, tree.child(name_node, 0)),
                        _ if is_variadic => (ParamKind::Pack, name_node),
                        _ => (ParamKind::Run, name_node),
                    };
                    if tree.kind(name) != K::Name {
                        continue;
                    }
                    let name = f.ident(env.file, name).0;
                    // `w: inout Writer` / `w: $m T`: the mode written with the type
                    if tree.kind(ty_node) == K::WithMode {
                        if mode == Mode::Default && mode_binder.is_none() {
                            let (tm, tmb) =
                                resolve_mode_spec(f, &mut env, env_file, ty_node, e, &mut mode_binders, false);
                            mode = tm;
                            mode_binder = tmb;
                        }
                        ty_node = tree.child(ty_node, 0);
                    }
                    let (raw_ty, bound, bound_args, binder) = if tree.kind(ty_node) == K::None && name == c.self_ {
                        // `self`: a value of the extended type
                        match env.get(c.self_type) {
                            Some(CtValue::Type(t)) => (*t, None, Box::<[CtValue]>::default(), None),
                            _ => (f.s.types.error(), None, Box::<[CtValue]>::default(), None),
                        }
                    } else if tree.kind(ty_node) == K::None {
                        (f.s.types.error(), None, Box::<[CtValue]>::default(), None)
                    } else if kind == ParamKind::Run && f.alternatives(env.file, ty_node).is_some() {
                        // `v: str | char` is `v: $T where T == str | char`: a binder of its own, and the parameter
                        // itself as the clause (`Folder::param_choice`)
                        let binder = f.s.types.intern(Type::Param { owner: e, index: index as u16 });
                        let type_name = f.s.stores.identifiers().intern(&format!("{}.Type", f.text(name)));
                        env.bind(type_name, CtValue::Type(binder));
                        param_wheres.push(p);
                        (binder, None, Box::<[CtValue]>::default(), Some(type_name))
                    } else if tree.kind(ty_node) != K::Name
                        && tree.kind(ty_node) != K::Binder
                        && tree.kind(ty_node) != K::SomeType
                        && (holds_binder(tree, ty_node) || holds_nested_some(tree, ty_node))
                    {
                        // bound before the type is read, so a later part may name an earlier `$T` (`Pair($T, T)`)
                        collect_binders(f, env.file, ty_node, &mut nested);
                        for (k, &b) in nested.iter().enumerate() {
                            let index = NESTED_BINDERS + k as u16;
                            env.bind(b, CtValue::Type(f.s.types.intern(Type::Param { owner: e, index })));
                        }
                        f.binders = Some((e, std::mem::take(&mut nested)));
                        f.binder_base = NESTED_BINDERS;
                        f.allow_nested_some = true;
                        f.generic = true;
                        let folded = f.ty(&env, ty_node);
                        f.generic = false;
                        f.allow_nested_some = false;
                        f.binder_base = 0;
                        nested = f.binders.take().map(|(_, names)| names).unwrap_or_default();
                        nested_bounds.extend(f.nested_bounds.drain(..));
                        match folded {
                            Ok(t) => (t, None, Box::<[CtValue]>::default(), None),
                            Err(Stop::Generic) => (f.s.types.intern(Type::Dependent { owner: e, node: ty_node }), None, Box::<[CtValue]>::default(), None),
                            Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                            Err(_) => (f.s.types.error(), None, Box::<[CtValue]>::default(), None),
                        }
                    } else {
                        let prev_acc = f.inferred_access;
                        f.inferred_access = match mode {
                            Mode::Inout => Some(1),
                            Mode::Move => Some(2),
                            Mode::In => Some(0),
                            _ => None,
                        };
                        // `some fn(T) -> $U` / `some fn(T) -> some PartialEq`: binders introduced by the signature
                        let in_some_fn = tree.kind(ty_node) == K::SomeType
                            && tree.kind(tree.child(ty_node, 0)) == K::FnType
                            && (holds_binder(tree, ty_node) || holds_nested_some(tree, tree.child(ty_node, 0)));
                        if in_some_fn {
                            f.binders = Some((e, std::mem::take(&mut nested)));
                            f.binder_base = NESTED_BINDERS;
                            f.allow_nested_some = true;
                        }
                        let res = param_type(f, &mut env, e, index, kind, ty_node);
                        if in_some_fn {
                            f.allow_nested_some = false;
                            f.binder_base = 0;
                            nested = f.binders.take().map(|(_, names)| names).unwrap_or_default();
                            nested_bounds.extend(f.nested_bounds.drain(..));
                            collect_binders(f, env.file, ty_node, &mut nested);
                            for (k, &b) in nested.iter().enumerate() {
                                let index = NESTED_BINDERS + k as u16;
                                env.bind(b, CtValue::Type(f.s.types.intern(Type::Param { owner: e, index })));
                            }
                        }
                        f.inferred_access = prev_acc;
                        res?
                    };
                    let is_some_fn_param = tree.kind(ty_node) == K::SomeType
                        && tree.kind(tree.child(ty_node, 0)) == K::FnType;
                    let (raw_ty, some_fn) =
                        if is_some_fn_param && matches!(f.s.types.get(raw_ty), Type::Fn { .. }) {
                            (f.s.types.intern(Type::Param { owner: e, index: index as u16 }), Some(raw_ty))
                        } else {
                            (raw_ty, None)
                        };
                    let default = Some(default_node).filter(|&d| tree.kind(d) != K::None);
                    let (ty, variadic) = if is_variadic {
                        if seen_variadic {
                            let at = tree.span(p).start_index();
                            f.problems.push(Located {
                                file: env.file,
                                at,
                                node: Some(p),
                                problem: Problem::BadArguments {
                                    what: "at most one variadic parameter per function".into(),
                                },
                            });
                            (f.s.types.error(), None)
                        } else {
                            seen_variadic = true;
                            if default.is_some() {
                                let at = tree.span(default_node).start_index();
                                f.problems.push(Located {
                                    file: env.file,
                                    at,
                                    node: Some(default_node),
                                    problem: Problem::BadArguments {
                                        what: "a variadic parameter cannot have a default value".into(),
                                    },
                                });
                            }
                            if tree.kind(count_node) == K::None {
                                (slice_type(f.s, raw_ty), Some(Variadic::Slice { elem: raw_ty }))
                            } else if tree.kind(count_node) == K::Binder {
                                let count_name = f.ident(env.file, tree.child(count_node, 0)).0;
                                let count_binder = VARIADIC_COUNT_BINDER;
                                let len = CtValue::Param { owner: e, index: count_binder };
                                env.bind(count_name, len.clone());
                                (
                                    fixed_array_type(f.s, raw_ty, len),
                                    Some(Variadic::Inferred { elem: raw_ty, count_name: Some(count_name), count_binder }),
                                )
                            } else if tree.kind(count_node) == K::Wildcard {
                                let count_binder = VARIADIC_COUNT_BINDER;
                                let len = CtValue::Param { owner: e, index: count_binder };
                                (
                                    fixed_array_type(f.s, raw_ty, len),
                                    Some(Variadic::Inferred { elem: raw_ty, count_name: None, count_binder }),
                                )
                            } else {
                                f.generic = true;
                                let folded = f.fold(&env, count_node);
                                f.generic = false;
                                match folded {
                                    Ok(CtValue::Int(n)) if n >= 0 => {
                                        let len = CtValue::Int(n);
                                        (
                                            fixed_array_type(f.s, raw_ty, len),
                                            Some(Variadic::Fixed {
                                                elem: raw_ty,
                                                count: Some(n as u64),
                                                count_node,
                                            }),
                                        )
                                    }
                                    Ok(len @ CtValue::Param { .. }) => (
                                        fixed_array_type(f.s, raw_ty, len),
                                        Some(Variadic::Fixed { elem: raw_ty, count: None, count_node }),
                                    ),
                                    Ok(len @ CtValue::Type(t)) if matches!(f.s.types.get(t), Type::Param { .. }) => (
                                        fixed_array_type(f.s, raw_ty, len),
                                        Some(Variadic::Fixed { elem: raw_ty, count: None, count_node }),
                                    ),
                                    Err(Stop::Generic) => {
                                        let len = CtValue::Param { owner: e, index: VARIADIC_COUNT_BINDER };
                                        (
                                            fixed_array_type(f.s, raw_ty, len),
                                            Some(Variadic::Fixed { elem: raw_ty, count: None, count_node }),
                                        )
                                    }
                                    Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                                    _ => {
                                        let at = tree.span(count_node).start_index();
                                        f.problems.push(Located {
                                            file: env.file,
                                            at,
                                            node: Some(count_node),
                                            problem: Problem::BadArguments {
                                                what: "a non-negative compile-time integer count in `...[N]`".into(),
                                            },
                                        });
                                        (f.s.types.error(), None)
                                    }
                                }
                            }
                        }
                    } else {
                        (raw_ty, None)
                    };
                    bind_param(f, &mut env, e, index, name, kind, ty);
                    // a run-time parameter is a value of its type: the signature after it may ask `a.Type`
                    if matches!(kind, ParamKind::Run | ParamKind::Pack) {
                        env.bind(name, CtValue::Typed(ty));
                    }
                    if let Some(w) = inline_where {
                        param_wheres.push(w);
                    }
                    // `@borrows(a, b) x: T`: what the views in this parameter are views of
                    if let Some(attr) = tree.attr_node(f.tokens(env.file), tree.child(p, 0), f.s.common.borrows) {
                        pending_param_froms.push((params.len(), attr));
                    }
                    params.push(Param {
                        name,
                        kind,
                        mode,
                        mode_binder,
                        ty,
                        default,
                        default_file: None,
                        default_val: None,
                        bound,
                        bound_args,
                        some_fn,
                        binder,
                        variadic,
                        from: SmallVec::new(),
                        caller: is_caller,
                        written: is_written,
                        alias: false,
                        value_match: None,
                    });
                    if is_ident_fn {
                        ident_parts.push(IdentPart::Int { param: index as u16 });
                    }
                }
                // `%name: [mode] T`
                K::IrParam => {
                    let at = tree.tokens(tree.child(p, 0)).find(|&t| tokens.get_kind(t) == Tok::Identifier);
                    let Some(at) = at else { continue };
                    let ty = f.ty_or_error(&env, tree.child(p, 2))?;
                    params.push(Param {
                        name: tokens.get_identifier(at),
                        kind: ParamKind::Run,
                        mode: mode(f, env.file, tree.child(p, 1)),
                        mode_binder: None,
                        ty,
                        default: None,
                        default_file: None,
                        default_val: None,
                        bound: None,
                        bound_args: Box::new([]),
                        some_fn: None,
                        binder: None,
                        variadic: None,
                        from: SmallVec::new(),
                        caller: false,
                        written: false,
                        alias: false,
                        value_match: None,
                    });
                }
                _ => {}
            }
        }
    }
    // Resolve any `@borrows(...)` written on parameters (now that all parameter names are known).
    for (pidx, wf) in pending_param_froms {
        let targets = resolve_borrows(f, env.file, wf, &params);
        if let Some(p) = params.get_mut(pidx) {
            p.from.extend(targets);
        }
    }
    // a `fn.syntax`'s result is the category of what it builds (`-> expr`), not a type
    let syntax = matches!(f.s.entities.get(e).kind, EntityKind::Function(Flavour::Syntax));
    let raw_result_node = tree.child(func, 2);
    let result_node = raw_result_node;
    let result_from_node = tree.attr_node(
        f.tokens(env.file),
        tree.child(f.s.entities.get(e).node, 0),
        f.s.common.borrows,
    );
    let has_explicit_result_from = result_from_node.is_some();
    let result_from: SmallVec<[FromTarget; 2]> = match result_from_node {
        Some(attr) => resolve_borrows(f, env.file, attr, &params),
        None => SmallVec::new(),
    };
    let env_file = env.file;
    let (result_mode, result_mode_binder) =
        resolve_mode_spec(f, &mut env, env_file, result_node, e, &mut mode_binders, true);
    let mut result_bound: Option<(EntityId, Box<[CtValue]>)> = None;
    let result = match Some(result_node).filter(|&r| tree.kind(r) != K::None && !syntax) {
        // `-> in T`, `-> inout Writer`: a projection; its mode is the borrow's, its type `T`
        // `-> some fn(A) -> R`: concrete value-closure opaque return type (`Type::SomeFn`)
        // `-> some Trait`: opaque return type inferred from the body and checked against `Trait`
        Some(r) => {
            let r_ty = if tree.kind(r) == K::WithMode { tree.child(r, 0) } else { r };
            let is_some_fn = tree.kind(r_ty) == K::SomeType && tree.kind(tree.child(r_ty, 0)) == K::FnType;
            let is_some_trait = tree.kind(r_ty) == K::SomeType && !is_some_fn;
            if is_some_trait {
                let inner = tree.child(r_ty, 0);
                let trait_ty = signature_type(f, &env, e, inner)?;
                match f.s.types.get(trait_ty).clone() {
                    Type::Nominal { entity, args } if super::traits::is_trait(f.s.entities.get(entity).kind) => {
                        result_bound = Some((entity, args));
                    }
                    Type::Error => {}
                    _ => {
                        let at = tree.span(inner).start_index();
                        let ty = super::display::name(f.s, trait_ty);
                        f.problems.push(Located {
                            file: env.file,
                            at,
                            node: Some(r_ty),
                            problem: Problem::SomeNeedsBound { ty },
                        });
                    }
                }
                None
            } else {
            let fold_node = if is_some_fn { tree.child(r_ty, 0) } else { r_ty };
            let raw_res = if holds_binder(tree, fold_node) {
                f.binders = Some((e, std::mem::take(&mut nested)));
                f.binder_base = NESTED_BINDERS;
                f.generic = true;
                let folded = f.ty(&env, fold_node);
                f.generic = false;
                f.binder_base = 0;
                nested = f.binders.take().map(|(_, names)| names).unwrap_or_default();
                collect_binders(f, env.file, fold_node, &mut nested);
                for (k, &b) in nested.iter().enumerate() {
                    let index = NESTED_BINDERS + k as u16;
                    env.bind(b, CtValue::Type(f.s.types.intern(Type::Param { owner: e, index })));
                }
                match folded {
                    Ok(t) => t,
                    Err(Stop::Generic) => f.s.types.intern(Type::Dependent { owner: e, node: fold_node }),
                    Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                    Err(_) => f.s.types.error(),
                }
            } else {
                signature_type(f, &env, e, fold_node)?
            };
            if is_some_fn && let Type::Fn { params: fp, result: fr, moves, .. } = f.s.types.get(raw_res).clone() {
                let any_generic = params.iter().any(|p| {
                    p.binder.is_some()
                        || p.bound.is_some()
                        || matches!(p.kind, ParamKind::Const | ParamKind::Bake)
                });
                let sf_args: Box<[CtValue]> = if any_generic {
                    params
                        .iter()
                        .enumerate()
                        .map(|(i, p)| {
                            if p.binder.is_some()
                                || p.bound.is_some()
                                || matches!(f.s.types.get(p.ty), Type::Type)
                            {
                                CtValue::Type(f.s.types.intern(Type::Param { owner: e, index: i as u16 }))
                            } else if matches!(p.kind, ParamKind::Const | ParamKind::Bake) {
                                CtValue::Param { owner: e, index: i as u16 }
                            } else {
                                CtValue::Tuple(std::sync::Arc::from([]))
                            }
                        })
                        .collect()
                } else {
                    Box::new([])
                };
                Some(f.s.types.intern(Type::SomeFn { owner: e, args: sf_args, closure: None, quote_id: 0, params: fp, result: fr, moves }))
            } else {
                Some(raw_res)
            }
            }
        }
        None => None,
    };
    let body = tree.child(func, 4);
    let body = (tree.kind(body) == K::ExprBody).then(|| tree.child(body, 0));
    let where_node = tree.child(func, 3);
    if tree.kind(where_node) == K::Where {
        param_wheres.push(tree.child(where_node, 0));
    }
    let where_ = param_wheres;
    let attrs = tree.child(f.s.entities.get(e).node, 0);
    let has_attrs = tree.kind(attrs) != K::None;
    // Reject removed `fn.pure` flavour with a clear migration diagnostic.
    let variant = tree.child(func, 0);
    if tree.kind(variant) == K::Member
        && let Some(first) = tree.nodes(variant).next()
        && tree.token(first).is_some_and(|at| {
            let toks = f.tokens(env.file);
            toks.get_kind(at) == Tok::Identifier && toks.get_identifier(at) == f.s.common.pure
        })
    {
        f.problems.push(Located {
            file: env.file,
            at: tree.span(first).start_index(),
            node: Some(first),
            problem: Problem::BadArguments {
                what: "`@pure` attribute on the declaration instead of removed `fn.pure` flavour".into(),
            },
        });
    }
    let linked = has_attrs || tree.block_attr(f.s.entities.get(e).node).is_some();
    let export = if linked { export(f, e, &env, func, &params, result)? } else { None };
    let extern_ = if linked { extern_(f, e, &env, func, &params, result)? } else { None };
    let pure = if has_attrs { parse_pure_attr(f, env.file, attrs) } else { false };
    let noexit = pure
        || (has_attrs && tree.attr(f.tokens(env.file), attrs, f.s.common.noexit).is_some());
    let is_test = has_attrs && crate::names::declare::marked_test(tree, f.tokens(env.file), attrs);
    let has_contract = !is_test && has_contract(tree, f.tokens(env.file), f.s.entities.get(e).node);
    let resource = if has_attrs { parse_fn_resource(f, env.file, attrs) } else { None };
    let is_unsafe = has_attrs && tree.attr(f.tokens(env.file), attrs, f.s.common.unsafe_).is_some();
    let inline = if has_attrs { parse_inline_mode(f, env.file, attrs) } else { InlineMode::Default };
    let tailcall = if has_attrs { parse_tailcall_mode(f, env.file, attrs) } else { TailCallMode::Default };
    let cold = has_attrs && tree.attr(f.tokens(env.file), attrs, f.s.common.cold).is_some();
    let contextless = has_attrs && tree.attr(f.tokens(env.file), attrs, f.s.common.contextless).is_some();
    let hot = has_attrs && tree.attr(f.tokens(env.file), attrs, f.s.common.hot).is_some();
    let cost = if has_attrs { parse_fn_cost(f, env.file, attrs) } else { None };
    let names: Vec<IdentifierId> = params.iter().map(|p| p.name).collect();
    let loans = if has_attrs { parse_fn_loans(f, env.file, attrs) } else { None };
    let semantics = if has_attrs { parse_fn_semantics(f, env.file, attrs, &names) } else { SemanticsDecl::default() };
    let (pre, post) = parse_fn_conditions(f, env.file, func, &names);
    let contract = if has_attrs { parse_fn_contract(f, env.file, attrs, &names, is_unsafe) } else { Contract::default() };
    // what the trait this method implements says of it is its too: written once there
    let MethodFacts { loans, semantics, contract, pre, post } =
        inherit_facts(f, e, MethodFacts { loans, semantics, contract, pre, post });
    let fact_join = if has_attrs { parse_fact_join(f, env.file, attrs) } else { None };
    let drop_attr = if has_attrs {
        validate_drop_attr(f, e, &env, attrs, &params, result)?
    } else {
        DropAttr::None
    };
    let has_value_match = params.iter().any(|p| p.value_match.is_some());
    let has_generic_params = params.iter().any(|p| {
        (matches!(p.kind, ParamKind::Const | ParamKind::Bake) && p.value_match.is_none())
            || matches!(p.variadic, Some(Variadic::Inferred { .. } | Variadic::Fixed { count: None, .. }))
            || p.bound.is_some()
            || p.binder.is_some()
            || matches!(f.s.types.get(p.ty), Type::Dependent { .. })
            || crate::types::subst::holds_param_of(f.s, p.ty, e)
    }) || !mode_binders.is_empty()
        || result.is_some_and(|r| crate::types::subst::holds_param_of(f.s, r, e));
    let is_code_ty = |ty: TypeId| {
        f.s.well_known.code.is_some_and(|code_e| {
            matches!(f.s.types.get(ty), Type::Nominal { entity, .. } if *entity == code_e)
        })
    };
    let has_code_params = params.iter().any(|p| is_code_ty(p.ty));
    let returns_code = result.is_some_and(is_code_ty);
    let is_plain = !has_generic_params
        && !has_value_match
        && !has_code_params
        && !returns_code
        && mode_binders.is_empty()
        && !params.iter().any(|p| p.variadic.is_some())
        && where_.is_empty()
        && !params.iter().any(|p| matches!(f.s.types.get(p.ty), Type::Param { .. }))
        && !result.is_some_and(|r| {
            matches!(f.s.types.get(r), Type::Param { .. } | Type::Dependent { .. })
                || crate::types::subst::holds_param_of(f.s, r, e)
        });
    // An `fn.ir` receives the context only where it asks for it: its one, last `Ptr(Context)` parameter. A plain `fn`
    // has the context without writing it, so a `Ptr(Context)` there is data, as it is in a C function.
    let is_c = extern_.is_some() || export.as_ref().is_some_and(|e| e.cc != "dark");
    let mut context_slot = None;
    if !is_c && tree.kind(tree.child(func, 4)) == K::IrBody {
        let slots: SmallVec<[usize; 2]> = params
            .iter()
            .enumerate()
            .filter(|(_, p)| p.kind == ParamKind::Run && f.s.is_context_slot(p.ty))
            .map(|(i, _)| i)
            .collect();
        if let Some(&first) = slots.first() {
            let entity = *f.s.entities.get(e);
            let name = entity.name.map(|n| f.s.stores.identifiers().get(n).to_string()).unwrap_or_default();
            let problem = if slots.len() > 1 {
                Some(Problem::TwoContexts(name))
            } else if first + 1 != params.len() {
                Some(Problem::ContextNotLast(name))
            } else {
                context_slot = Some(first as u16);
                None
            };
            if let Some(problem) = problem {
                let at = tree.span(entity.node).start_index();
                f.problems.push(Located { file: env.file, at, node: Some(entity.node), problem });
            }
        }
    }
    let body_node = tree.child(func, 4);
    // an `fn.ir` that assumes something is the writer's word, as an `unsafe` block is: it says so to its callers
    if !is_unsafe
        && tree.kind(body_node) == K::IrBody
        && crate::check::data::assuming_word(tree, f.tokens(env.file), body_node).is_some()
    {
        let entity = *f.s.entities.get(e);
        let at = tree.span(entity.node).start_index();
        let name = entity.name.map(|n| f.s.stores.identifiers().get(n).to_string()).unwrap_or_default();
        let problem = Problem::UnsafeIr(name);
        f.problems.push(Located { file: env.file, at, node: Some(entity.node), problem });
    }
    let scoped_params_mask = if tree.kind(body_node) != K::None {
        scoped_params_in_body(tree, f.tokens(env.file), body_node, &params)
    } else {
        0
    };
    Ok(Header::Function(FnHeader {
        params,
        packs,
        spread,
        result,
        result_bound,
        result_mode,
        result_mode_binder,
        mode_binders,
        result_from,
        has_explicit_result_from,
        body,
        where_,
        export,
        extern_,
        pure,
        noexit,
        has_contract,
        is_test,
        resource,
        is_unsafe,
        scoped_params_mask,
        inline,
        tailcall,
        cold,
        contextless,
        hot,
        cost,
        loans,
        semantics,
        pre,
        post,
        contract,
        context_slot,
        fact_join,
        drop_attr,
        has_generic_params,
        is_plain,
        has_code_params,
        returns_code,
        nested_binders: nested,
        nested_bounds,
        ident_pattern: ident_parts.into_boxed_slice(),
    }))
}

/// Scans a function's CST `body` for `scoped { ... }` blocks and returns a bitmask of
/// parameter indices whose names are invoked inside a `scoped { ... }` block.
fn scoped_params_in_body(
    tree: &crate::syntax::Tree,
    toks: &crate::syntax::Tokens,
    root: NodeId,
    params: &[Param],
) -> u64 {
    fn walk(
        tree: &crate::syntax::Tree,
        toks: &crate::syntax::Tokens,
        n: NodeId,
        in_scoped: bool,
        params: &[Param],
        mask: &mut u64,
    ) {
        let k = tree.kind(n);
        if k == K::Scoped {
            for c in tree.nodes(n) {
                walk(tree, toks, c, true, params, mask);
            }
            return;
        }
        if in_scoped && k == K::Call {
            let callee = tree.child(n, 0);
            if tree.kind(callee) == K::Name
                && let Some(tok) = tree.token(callee)
                && toks.get_kind(tok) == Tok::Identifier
            {
                let ident = toks.get_identifier(tok);
                for (i, p) in params.iter().enumerate() {
                    if i < 64 && p.name == ident {
                        *mask |= 1u64 << i;
                    }
                }
            }
        }
        for c in tree.nodes(n) {
            walk(tree, toks, c, in_scoped, params, mask);
        }
    }
    if params.is_empty() {
        return 0;
    }
    let mut mask = 0u64;
    walk(tree, toks, root, false, params, &mut mask);
    mask
}

/// Finds the `K::Attr` node named `name` inside a declaration's `K::Attrs` node.
fn find_attr_node(tree: &crate::syntax::Tree, toks: &crate::syntax::Tokens, attrs: NodeId, name: IdentifierId) -> Option<NodeId> {
    if tree.kind(attrs) != K::Attrs {
        return None;
    }
    tree.nodes(attrs).filter(|&a| tree.kind(a) == K::Attr).find(|&a| {
        tree.nodes(a).next().is_some_and(|p| {
            tree.kind(p) == K::Name
                && tree.token(p).is_some_and(|at| {
                    toks.get_kind(at) == Tok::Identifier && toks.get_identifier(at) == name
                })
        })
    })
}

/// Parses `@pure` on a function declaration (takes no arguments).
fn parse_pure_attr(f: &mut Folder<'_>, file: FileId, attrs: NodeId) -> bool {
    let err_at = {
        let tree = f.tree(file);
        let toks = f.tokens(file);
        let Some(attr_node) = find_attr_node(tree, toks, attrs, f.s.common.pure) else {
            return false;
        };
        tree.nodes(attr_node).nth(1).map(|extra| tree.span(extra).start_index())
    };
    if let Some(at) = err_at {
        f.problems.push(Located {
            file,
            at,
            node: None,
            problem: Problem::BadArguments {
                what: "no arguments for `@pure`".into(),
            },
        });
    }
    true
}

/// Parses `@inline`, `@inline(always)`, `@inline(never)`, or `@inline(hint)` on a function declaration.
fn parse_inline_mode(f: &mut Folder<'_>, file: FileId, attrs: NodeId) -> InlineMode {
    let parsed = {
        let tree = f.tree(file);
        let toks = f.tokens(file);
        let c = &f.s.common;
        let Some(attr_node) = find_attr_node(tree, toks, attrs, c.inline) else {
            return InlineMode::Default;
        };
        let args: SmallVec<[NodeId; 2]> = tree.nodes(attr_node).skip(1).collect();
        if args.is_empty() {
            Ok(InlineMode::Hint)
        } else if args.len() > 1 {
            Err(tree.span(args[1]).start_index())
        } else {
            let arg = args[0];
            let ident = match tree.kind(arg) {
                K::Name => tree
                    .token(arg)
                    .filter(|&t| toks.get_kind(t) == Tok::Identifier)
                    .map(|t| toks.get_identifier(t)),
                K::ImplicitMember => tree
                    .tokens(arg)
                    .find(|&t| toks.get_kind(t) == Tok::Identifier)
                    .map(|t| toks.get_identifier(t)),
                _ => None,
            };
            match ident {
                Some(id) if id == c.always => Ok(InlineMode::Always),
                Some(id) if id == c.never => Ok(InlineMode::Never),
                Some(id) if id == c.hint => Ok(InlineMode::Hint),
                _ => Err(tree.span(arg).start_index()),
            }
        }
    };
    match parsed {
        Ok(mode) => mode,
        Err(at) => {
            f.problems.push(Located {
                file,
                at,
                node: None,
                problem: Problem::BadArguments {
                    what: "no arguments or one of `always`, `never`, or `hint` for `@inline`".into(),
                },
            });
            InlineMode::Default
        }
    }
}

/// Parses `@tailcall`, `@tailcall(always)`/`@tailcall(must)`, `@tailcall(never)`, or `@tailcall(hint)` on a function declaration.
fn parse_tailcall_mode(f: &mut Folder<'_>, file: FileId, attrs: NodeId) -> TailCallMode {
    let parsed = {
        let tree = f.tree(file);
        let toks = f.tokens(file);
        let c = &f.s.common;
        let Some(attr_node) = find_attr_node(tree, toks, attrs, c.tailcall) else {
            return TailCallMode::Default;
        };
        let args: SmallVec<[NodeId; 2]> = tree.nodes(attr_node).skip(1).collect();
        if args.is_empty() {
            Ok(TailCallMode::Hint)
        } else if args.len() > 1 {
            Err(tree.span(args[1]).start_index())
        } else {
            let arg = args[0];
            let ident = match tree.kind(arg) {
                K::Name => tree
                    .token(arg)
                    .filter(|&t| toks.get_kind(t) == Tok::Identifier)
                    .map(|t| toks.get_identifier(t)),
                K::ImplicitMember => tree
                    .tokens(arg)
                    .find(|&t| toks.get_kind(t) == Tok::Identifier)
                    .map(|t| toks.get_identifier(t)),
                _ => None,
            };
            match ident {
                Some(id) if id == c.always || id == c.must => Ok(TailCallMode::Always),
                Some(id) if id == c.never => Ok(TailCallMode::Never),
                Some(id) if id == c.hint => Ok(TailCallMode::Hint),
                _ => Err(tree.span(arg).start_index()),
            }
        }
    };
    match parsed {
        Ok(mode) => mode,
        Err(at) => {
            f.problems.push(Located {
                file,
                at,
                node: None,
                problem: Problem::BadArguments {
                    what: "no arguments or one of `always`, `must`, `never`, or `hint` for `@tailcall`".into(),
                },
            });
            TailCallMode::Default
        }
    }
}

/// What `@loans(...)` says a call does to the loans of the places it changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoansEffect {
    /// `@loans(keep)`: old loans stay valid. An unchecked claim of the author.
    Keep,
    /// `@loans(end)`: the call ends every loan of the place. This is what a call that changes a place does when nothing is
    /// written, so it is written only where there is no body to infer it from (a trait method).
    End,
}

/// `@semantics(...)`: a fact about a function that the checker and optimizer may use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Semantics {
    /// May move or free the receiver's storage (`push`, `reserve`, `clear`).
    InvalidatesViews,
    /// Changes values, never layout (`set`, `swap`, `fill`). For loans it is `@loans(keep)`.
    WritesElements,
    /// Reads only.
    PureRead,
    /// No effects and the same result for the same input (the `pure` attribute).
    Pure,
    /// Traps unless a condition on its arguments holds, and does nothing else: an identical call that another dominates is redundant.
    Check,
    /// May allocate through the context allocator: what a function with no body says so callers know (`verify-effects`).
    Allocates,
    /// Never traps or unwinds: `verify-effects` holds the body to it.
    NoUnwind,
    /// Allocates nothing: `verify-effects` holds the body to it.
    NoAlloc,
    /// Hands the caller's context to another thread: what the context holds must be safe to share (`regions.md`).
    SpawnsThread,
    /// With `spawns_thread`: the thread is joined before the scope that starts it ends, so it may borrow from what outlives the scope.
    JoinsThread,
    /// It starts a task with the function it is given: held to what a thread is, for the handles that function uses.
    SpawnsTask,
    /// It returns only when every task spawned inside it is done.
    JoinsTasks,
    /// It resumes suspended functions, each with the context it suspended with: nothing of its own reaches them.
    Resumes,
    /// Nothing it reads from scratch memory can leave it.
    ScratchScope,
    /// Its result is a region on `self`: until that ends, `self` may not be grown, reset or divided again.
    OpensRegion,
    /// It takes memory from the allocator `self`. A trait method shaped as an allocator's (`inout self` to a `move` block of
    /// bytes) says it without the word; one that hands out memory in another shape writes it.
    TakesFromSelf,
    /// It returns only when the thread or task `self` is the handle of has finished (`join`, `await`).
    Joins,
    /// It takes from `context.temp` and gives it back before returning.
    RewindsScratch,
    /// The handle it returns may be used from another thread and outlives it: the author's word (`assumeShareable`).
    AssumeShareable,
    /// The handle it returns lives forever (`Static`): outlives every task and thread (`assumeStatic`), while still checking `Send + Sync`.
    LivesForever,
    /// It starts a detached task that requires a static, `Send + Sync` context and is cancelled when the runtime exits.
    SpawnsDetached,
    /// The chain of user data it returns holds nothing.
    UserEmpty,
    /// It returns the chain `self` with `value` in front.
    UserWith,
    /// Says which type a search of the user data chain is for.
    UserSearch,
    /// Says that the type a search is for may not be handed between threads.
    UserBound,
    /// It returns a value the chain must hold: every path to the call has put one there.
    UserRequire,
    /// Reads an erased view as a type.
    ViewGet,
    /// Uses neither `context.allocator` nor `context.temp` (a promise, not checked): a thread's use of them is not looked for
    /// inside it.
    NoAllocator,
}

impl Semantics {
    /// The word written in the source and kept in the IR attribute `semantics`.
    pub fn word(self) -> &'static str {
        match self {
            Semantics::InvalidatesViews => "invalidates_views",
            Semantics::WritesElements => "writes_elements",
            Semantics::PureRead => "pure_read",
            Semantics::Pure => "pure",
            Semantics::Check => "check",
            Semantics::Allocates => "allocates",
            Semantics::NoUnwind => "no_unwind",
            Semantics::NoAlloc => "no_alloc",
            Semantics::SpawnsThread => "spawns_thread",
            Semantics::JoinsThread => "joins_thread",
            Semantics::SpawnsTask => "spawns_task",
            Semantics::SpawnsDetached => "spawns_detached",
            Semantics::JoinsTasks => "joins_tasks",
            Semantics::Resumes => "resumes",
            Semantics::ScratchScope => "scratch_scope",
            Semantics::OpensRegion => "opens_region",
            Semantics::TakesFromSelf => "takes_from_self",
            Semantics::Joins => "joins",
            Semantics::RewindsScratch => "rewinds_scratch",
            Semantics::AssumeShareable => "assume_shareable",
            Semantics::LivesForever => "lives_forever",
            Semantics::UserEmpty => "user_empty",
            Semantics::UserWith => "user_with",
            Semantics::UserSearch => "user_search",
            Semantics::UserBound => "user_bound",
            Semantics::UserRequire => "user_require",
            Semantics::ViewGet => "view_get",
            Semantics::NoAllocator => "no_allocator",
        }
    }
}

/// The identifier words written in each argument of `@name(...)`, in order: `@semantics(check(in_bounds), writes(a))` is
/// `[["check", "in_bounds"], ["writes", "a"]]`. `None` when the function has no such attribute.
fn attr_args(f: &Folder<'_>, file: FileId, attrs: NodeId, name: IdentifierId) -> Option<Vec<(NodeId, Vec<String>)>> {
    let tree = f.tree(file);
    let toks = f.tokens(file);
    let attr_node = find_attr_node(tree, toks, attrs, name)?;
    let ids = f.s.stores.identifiers();
    // an argument may be a call (`may_overlap(a, b)`): its words are in its children
    fn walk(tree: &crate::syntax::Tree, toks: &crate::syntax::Tokens, n: NodeId, out: &mut Vec<IdentifierId>) {
        for tok in tree.tokens(n) {
            if toks.get_kind(tok) == Tok::Identifier {
                out.push(toks.get_identifier(tok));
            }
        }
        for c in tree.nodes(n) {
            walk(tree, toks, c, out);
        }
    }
    let mut out = Vec::new();
    for arg in tree.nodes(attr_node).skip(1) {
        let mut found = Vec::new();
        walk(tree, toks, arg, &mut found);
        out.push((arg, found.into_iter().map(|id| ids.get(id).to_owned()).collect()));
    }
    Some(out)
}

/// What `@semantics(...)` says of a function: its kinds, the kind of check, and the parameters it reads, writes and frees.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SemanticsDecl {
    pub kinds: SmallVec<[Semantics; 2]>,
    /// `check(in_bounds)`: what the check is of (`in_bounds`, `non_empty`, `no_overflow`, `non_null`).
    pub check: Option<String>,
    /// `reads(a, b)`, `writes(c)`, `frees(d)` as `"r:0,1;w:2;f:3"` (parameter positions). A summary says the function touches no other memory.
    pub effects: Option<String>,
}

/// A range an integer parameter or the result is promised to be in: `None` is the end of the type. `nonzero` is every value but 0.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RangeFact {
    pub index: usize,
    pub lo: Option<i128>,
    pub hi: Option<i128>,
    pub nonzero: bool,
}

/// The constant a node writes (`5`, `-1`, `(2)`), if it is one.
fn literal_int(f: &Folder<'_>, file: FileId, n: NodeId) -> Option<i128> {
    let (tree, toks) = (f.tree(file), f.tokens(file));
    match tree.kind(n) {
        K::Paren => literal_int(f, file, tree.child(n, 0)),
        K::Int => toks.value_store.get_int(&toks.get_int_literal(tree.token(n)?)).to_i128(),
        K::Prefix if toks.get_token_text(tree.token(n)?).as_ref() == "-" => literal_int(f, file, tree.nodes(n).next()?)?.checked_neg(),
        _ => None,
    }
}

/// The ranges a condition promises, as comparisons of a name with a constant joined by `&&`: `n > 0 && n <= 100`. `subject` maps a
/// name to what the fact is about (a parameter's position, or `result`). Anything else (`||`, `a < b`, a call) is `Err`: that is for
/// `assume(..)` in the body, which takes any expression.
fn condition_facts(
    f: &Folder<'_>,
    file: FileId,
    n: NodeId,
    subject: &dyn Fn(&str) -> Option<usize>,
    out: &mut Vec<RangeFact>,
) -> Result<(), String> {
    let (tree, toks) = (f.tree(file), f.tokens(file));
    match tree.kind(n) {
        K::Paren => condition_facts(f, file, tree.child(n, 0), subject, out),
        K::Binary => {
            let op = toks.get_token_text(tree.token(n).ok_or("a condition")?).to_string();
            let (lhs, rhs) = (tree.child(n, 0), tree.child(n, 1));
            if op == "&&" {
                condition_facts(f, file, lhs, subject, out)?;
                return condition_facts(f, file, rhs, subject, out);
            }
            let name_of = |x: NodeId| {
                (tree.kind(x) == K::Name)
                    .then(|| tree.token(x).map(|t| f.s.stores.identifiers().get(toks.get_identifier(t)).to_owned()))
                    .flatten()
            };
            // `n > 0` or `0 < n`: the comparison with the name on the left
            let (name, value, op) = match (name_of(lhs), literal_int(f, file, rhs), name_of(rhs), literal_int(f, file, lhs)) {
                (Some(name), Some(v), _, _) => (name, v, op),
                (_, _, Some(name), Some(v)) => {
                    let flipped = match op.as_str() {
                        "<" => ">",
                        "<=" => ">=",
                        ">" => "<",
                        ">=" => "<=",
                        other => other,
                    };
                    (name, v, flipped.to_owned())
                }
                _ => return Err("a comparison of a parameter (or `result`) with a constant".into()),
            };
            let index = subject(&name).ok_or_else(|| format!("a parameter of this function or `result`, found `{name}`"))?;
            let mut fact = RangeFact { index, ..RangeFact::default() };
            match op.as_str() {
                ">" => fact.lo = Some(value + 1),
                ">=" => fact.lo = Some(value),
                "<" => fact.hi = Some(value - 1),
                "<=" => fact.hi = Some(value),
                "==" => (fact.lo, fact.hi) = (Some(value), Some(value)),
                "!=" if value == 0 => fact.nonzero = true,
                "!=" => return Err("`!= 0`: a range cannot leave out any other single value".into()),
                other => return Err(format!("a comparison (`<`, `<=`, `>`, `>=`, `==`, `!= 0`), found `{other}`")),
            }
            out.push(fact);
            Ok(())
        }
        _ => Err("a comparison with a constant, a predicate, or several joined by `&&`".into()),
    }
}

/// The predicates `assumes(..)` and `ensures(..)` know: each is a range of an integer.
/// `a`, `b` or `c`: the words in backticks, joined as the parser's own messages join theirs.
fn quoted_list(words: &[&str]) -> String {
    dark_lang_dil::parser::utils::humanize_list(
        words.iter().map(|w| format!("`{w}`")),
        dark_lang_dil::parser::utils::ListKind::Disjunction,
    )
}

/// Whether the declaration at `root` says something to prove: a `pre` or `post`, or a `decreases` or `increases`, of the
/// function or of a loop in it, or a loop's `invariant`.
pub fn has_contract(tree: &crate::syntax::Tree, tokens: &crate::syntax::Tokens, root: NodeId) -> bool {
    let mut stack = vec![root];
    while let Some(n) = stack.pop() {
        match tree.kind(n) {
            K::Pre | K::Post | K::Decreases | K::Increases => return true,
            // (a loop's clauses are forms that start with their word)
            K::Form if tree.token(n).is_some_and(|t| matches!(tokens.get_token_text(t).as_ref(), "invariant" | "decreases" | "increases")) => return true,
            _ => stack.extend(tree.nodes(n)),
        }
    }
    false
}

const CHECK_KINDS: [&str; 5] = ["in_bounds", "non_empty", "no_overflow", "non_null", "safety"];

/// The `pre` and `post` clauses of the function `func`: at the start of its body, or after it when it has none.
fn clause_nodes(tree: &crate::syntax::Tree, func: NodeId) -> SmallVec<[NodeId; 4]> {
    let body = tree.child(func, 4);
    let holder = match tree.kind(body) {
        K::Block => Some(body),
        _ => tree.nodes(func).nth(5),
    };
    holder.map_or_else(SmallVec::new, |h| tree.nodes(h).filter(|&n| matches!(tree.kind(n), K::Pre | K::Post)).collect())
}

/// The ranges the clauses of `func` promise, as facts of parameters (`pre`) and of the result (`post`): comparisons with constants joined
/// by `&&` (`n > 0 && n <= 100`, `result >= 0`). The compiler trusts them (facts for `vrp` and LLVM) and the VM checks them.
///
/// A function with a body checks its clauses itself, in every build. Its `pre` ranges are no facts (the optimizer would use one to remove
/// the very check of it); its `post` ranges are, since the result is checked before a caller can see it. A declaration with no body has
/// nothing but the facts, which are trusted, and takes only conditions that are ranges.
fn parse_fn_conditions(f: &mut Folder<'_>, file: FileId, func: NodeId, names: &[IdentifierId]) -> (Vec<RangeFact>, Vec<RangeFact>) {
    let mut out = (Vec::new(), Vec::new());
    let (clauses, has_body) = {
        let tree = f.tree(file);
        (clause_nodes(tree, func), !matches!(tree.kind(tree.child(func, 4)), K::None))
    };
    for clause in clauses {
        let (is_pre, cond, start) = {
            let tree = f.tree(file);
            let is_pre = tree.kind(clause) == K::Pre;
            (is_pre, tree.child(clause, usize::from(!is_pre)), tree.span(clause).start_index())
        };
        if is_pre && has_body {
            continue;
        }
        let position = |f: &Folder<'_>, n: &str| names.iter().position(|&p| f.s.stores.identifiers().get(p) == n);
        let subject = |name: &str| if is_pre { position(f, name) } else { (name == "result").then_some(0) };
        let mut facts = Vec::new();
        match condition_facts(f, file, cond, &subject, &mut facts) {
            Ok(()) => if is_pre { out.0.extend(facts) } else { out.1.extend(facts) },
            Err(why) if !has_body => f.problems.push(Located {
                file,
                at: start,
                node: Some(clause),
                problem: Problem::BadArguments { what: format!("{why}: a declaration with no body takes only ranges") },
            }),
            Err(_) => {}
        }
    }
    out
}

/// Parses `@semantics(kind, check(what), reads(p), writes(p), frees(p), ...)`.
fn parse_fn_semantics(f: &mut Folder<'_>, file: FileId, attrs: NodeId, names: &[IdentifierId]) -> SemanticsDecl {
    let name = f.s.common.semantics;
    let mut out = SemanticsDecl::default();
    let Some(args) = attr_args(f, file, attrs, name) else {
        return out;
    };
    let at = {
        let tree = f.tree(file);
        find_attr_node(tree, f.tokens(file), attrs, name).map(|n| (tree.span(n).start_index(), n))
    };
    let bad = |f: &mut Folder<'_>, what: String| {
        if let Some((at, node)) = at {
            f.problems.push(Located { file, at, node: Some(node), problem: Problem::BadArguments { what } });
        }
    };
    let position = |f: &Folder<'_>, n: &str| names.iter().position(|&p| f.s.stores.identifiers().get(p) == n);
    let (mut reads, mut writes, mut frees): (Vec<usize>, Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new(), Vec::new());
    for (_, words) in args {
        let Some((head, rest)) = words.split_first() else { continue };
        let simple = match head.as_str() {
            "invalidates_views" => Some(Semantics::InvalidatesViews),
            "writes_elements" => Some(Semantics::WritesElements),
            "pure_read" => Some(Semantics::PureRead),
            "pure" => Some(Semantics::Pure),
            "allocates" => Some(Semantics::Allocates),
            "no_unwind" => Some(Semantics::NoUnwind),
            "no_alloc" => Some(Semantics::NoAlloc),
            "spawns_thread" => Some(Semantics::SpawnsThread),
            "joins_thread" => Some(Semantics::JoinsThread),
            "spawns_task" => Some(Semantics::SpawnsTask),
            "spawns_detached" => Some(Semantics::SpawnsDetached),
            "joins_tasks" => Some(Semantics::JoinsTasks),
            "resumes" => Some(Semantics::Resumes),
            "scratch_scope" => Some(Semantics::ScratchScope),
            "opens_region" => Some(Semantics::OpensRegion),
            "takes_from_self" => Some(Semantics::TakesFromSelf),
            "joins" => Some(Semantics::Joins),
            "rewinds_scratch" => Some(Semantics::RewindsScratch),
            "assume_shareable" => Some(Semantics::AssumeShareable),
            "lives_forever" => Some(Semantics::LivesForever),
            "user_empty" => Some(Semantics::UserEmpty),
            "user_with" => Some(Semantics::UserWith),
            "user_search" => Some(Semantics::UserSearch),
            "user_bound" => Some(Semantics::UserBound),
            "user_require" => Some(Semantics::UserRequire),
            "view_get" => Some(Semantics::ViewGet),
            "no_allocator" => Some(Semantics::NoAllocator),
            _ => None,
        };
        if let Some(kind) = simple {
            if !out.kinds.contains(&kind) {
                out.kinds.push(kind);
            }
            continue;
        }
        match head.as_str() {
            "check" => {
                if !out.kinds.contains(&Semantics::Check) {
                    out.kinds.push(Semantics::Check);
                }
                // `check(in_bounds, i, n)`: the first word is the kind, the rest name the parameters it is about
                if let Some(kind) = rest.first() {
                    if CHECK_KINDS.contains(&kind.as_str()) {
                        out.check = Some(kind.clone());
                    } else {
                        bad(f, format!("a check of {}, found `{kind}`", quoted_list(&CHECK_KINDS)));
                    }
                }
            }
            "reads" | "writes" | "frees" => {
                let list = match head.as_str() {
                    "reads" => &mut reads,
                    "writes" => &mut writes,
                    _ => &mut frees,
                };
                for n in rest {
                    match position(f, n) {
                        Some(i) => list.push(i),
                        None => bad(f, format!("a parameter of this function in `{head}({n})`")),
                    }
                }
            }
            other => bad(
                f,
                format!(
                    "one of {} in `@semantics(...)`, found `{other}`",
                    quoted_list(&[
                        "invalidates_views",
                        "writes_elements",
                        "pure_read",
                        "pure",
                        "check",
                        "allocates",
                        "no_unwind",
                        "no_alloc",
                        "spawns_thread",
                        "joins_thread",
                        "spawns_task",
                        "spawns_detached",
                        "joins_tasks",
                        "resumes",
                        "scratch_scope",
                        "opens_region",
                        "takes_from_self",
                        "joins",
                        "rewinds_scratch",
                        "assume_shareable",
                        "lives_forever",
                        "user_empty",
                        "user_with",
                        "user_search",
                        "user_bound",
                        "user_require",
                        "view_get",
                        "no_allocator",
                        "reads(..)",
                        "writes(..)",
                        "frees(..)",
                    ])
                ),
            ),
        }
    }
    if !(reads.is_empty() && writes.is_empty() && frees.is_empty()) {
        let join = |v: &Vec<usize>| v.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(",");
        out.effects = Some(format!("r:{};w:{};f:{}", join(&reads), join(&writes), join(&frees)));
    }
    out
}

/// The facts a method carries from `@loans`, `@semantics`, `@contract` and its `pre` / `post` clauses: written on it, or inherited from the trait
/// method it implements (a trait states them once, and every implementation and every call through `Dyn(Trait)` has them).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MethodFacts {
    pub loans: Option<LoansEffect>,
    pub semantics: SemanticsDecl,
    pub contract: Contract,
    pub pre: Vec<RangeFact>,
    pub post: Vec<RangeFact>,
}

impl MethodFacts {
    pub fn is_empty(&self) -> bool {
        *self == MethodFacts::default()
    }
}

/// The IR attributes (`loans`, `semantics`, `effects`, `may_overlap`, `no_resize`, ...) that say what a function does to loans, as text:
/// on the function itself, and on a call through `Dyn(Trait)`, which has only the trait's word.
pub fn fact_attrs(
    loans: Option<LoansEffect>,
    semantics: &SemanticsDecl,
    contract: &Contract,
) -> Vec<(&'static str, String)> {
    let mut out: Vec<(&'static str, String)> = Vec::new();
    match loans {
        Some(LoansEffect::Keep) => out.push(("loans", "keep".to_owned())),
        Some(LoansEffect::End) => out.push(("loans", "end".to_owned())),
        None => {}
    }
    if !semantics.kinds.is_empty() {
        let words: Vec<&str> = semantics.kinds.iter().map(|k| k.word()).collect();
        out.push(("semantics", words.join(",")));
    }
    if let Some(kind) = &semantics.check {
        out.push(("check_kind", kind.clone()));
    }
    if let Some(effects) = &semantics.effects {
        out.push(("effects", effects.clone()));
    }
    if !contract.may_overlap.is_empty() {
        let pairs: Vec<String> = contract.may_overlap.iter().map(|(a, b)| format!("{a},{b}")).collect();
        out.push(("may_overlap", pairs.join(";")));
    }
    if !contract.no_resize.is_empty() {
        let list: Vec<String> = contract.no_resize.iter().map(|i| i.to_string()).collect();
        out.push(("no_resize", list.join(",")));
    }
    out
}

/// Reports a clause of the trait requirement at `node` that is not a range: a requirement has no body to check anything else in.
pub(crate) fn check_requirement_clauses(f: &mut Folder<'_>, file: FileId, node: NodeId) {
    let (func, names) = {
        let tree = f.tree(file);
        if tree.kind(node) != K::Const {
            return;
        }
        let func = tree.child(node, 3);
        if tree.kind(func) != K::Fn || tree.nodes(func).nth(5).is_none() {
            return;
        }
        let params: SmallVec<[NodeId; 8]> = tree
            .nodes(tree.child(func, 1))
            .filter(|&p| matches!(tree.kind(p), K::Param | K::VariadicParam))
            .collect();
        (func, params)
    };
    let names: Vec<IdentifierId> = names.iter().map(|&p| requirement_param(f, file, p)).collect();
    parse_fn_conditions(f, file, func, &names);
}

/// The name of the parameter `p` of a trait requirement.
fn requirement_param(f: &Folder<'_>, file: FileId, p: NodeId) -> IdentifierId {
    let tree = f.tree(file);
    let (_, _, name_node, _) = tree.children4(p);
    let name_node = if matches!(tree.kind(name_node), K::Binder | K::BakeBinder) { tree.child(name_node, 0) } else { name_node };
    if tree.kind(name_node) == K::Name { f.ident(file, name_node).0 } else { f.s.common.wildcard }
}

/// What the requirement `name` of trait `tr` (or of a trait it refines) says through its attributes. The parameters are named as the trait
/// names them: positions are what carries over to an implementation.
pub fn trait_method_facts(f: &mut Folder<'_>, tr: EntityId, name: IdentifierId) -> Option<MethodFacts> {
    use crate::types::traits::ReqKind;
    let Some(Header::Trait(th)) = f.s.entities.header(tr) else { return None };
    let r = th
        .required
        .iter()
        .chain(th.provided_methods.iter())
        .find(|r| r.name == name && matches!(r.kind, ReqKind::Method | ReqKind::Function))
        .copied()?;
    let file = f.s.entities.get(r.of).file;
    let tree = f.tree(file);
    if tree.kind(r.node) != K::Const {
        return None;
    }
    let (attrs, func) = (tree.child(r.node, 0), tree.child(r.node, 3));
    if tree.kind(func) != K::Fn {
        return None;
    }
    // a trait method may say things with no attributes at all: its clauses
    let has_attrs = tree.kind(attrs) == K::Attrs;
    let list = tree.child(func, 1);
    let mut names: Vec<IdentifierId> = Vec::new();
    if tree.kind(list) == K::Params {
        for p in tree.nodes(list) {
            if matches!(tree.kind(p), K::Param | K::VariadicParam) {
                names.push(requirement_param(f, file, p));
            }
        }
    }
    // reading them again is for what they say: a mistake in them is the trait's, reported once there
    let mark = f.problems.len();
    let loans = if has_attrs { parse_fn_loans(f, file, attrs) } else { None };
    let mut semantics = if has_attrs { parse_fn_semantics(f, file, attrs, &names) } else { SemanticsDecl::default() };
    if hands_out_a_block(f, file, func) && !semantics.kinds.contains(&Semantics::TakesFromSelf) {
        semantics.kinds.push(Semantics::TakesFromSelf);
    }
    let (pre, post) = parse_fn_conditions(f, file, func, &names);
    let contract = if has_attrs { parse_fn_contract(f, file, attrs, &names, true) } else { Contract::default() };
    f.problems.truncate(mark);
    let facts = MethodFacts { loans, semantics, contract, pre, post };
    (!facts.is_empty()).then_some(facts)
}

/// Whether the requirement `func` is shaped as an allocator's: `inout self`, giving back a block of bytes that is the caller's
/// (`-> move Option([]u8)`, `-> move ([]u8, bool)`). Such a method takes from `self` whether it says so or not.
fn hands_out_a_block(f: &Folder<'_>, file: FileId, func: NodeId) -> bool {
    let tree = f.tree(file);
    let (params, result) = (tree.child(func, 1), tree.child(func, 2));
    if tree.kind(params) != K::Params || mode_spec(f, file, result) != ModeSpec::Fixed(Mode::Move) {
        return false;
    }
    let Some(first) = tree.nodes(params).next() else { return false };
    let (c0, c1, name, _) = tree.children4(first);
    let inout = [c0, c1].into_iter().any(|n| mode_spec(f, file, n) == ModeSpec::Fixed(Mode::Inout));
    inout
        && tree.kind(name) == K::Name
        && f.ident(file, name).0 == f.s.common.self_
        && crate::doc::render::node_text(f.tokens(file), tree, result).contains("[]u8")
}

/// `own` with what the trait method this one implements says: the words add up, and each other group is the trait's where
/// the implementation leaves it unwritten.
fn inherit_facts(f: &mut Folder<'_>, e: EntityId, own: MethodFacts) -> MethodFacts {
    let entity = f.s.entities.get(e);
    let (Some(owner), Some(name)) = (entity.owner, entity.name) else { return own };
    let Some(Header::Extension { traits, .. }) = f.s.entities.header(owner) else { return own };
    let traits: Vec<TypeId> = traits.clone();
    let mut out = own;
    for t in traits {
        let Type::Nominal { entity: tr, .. } = f.s.types.get(t).clone() else { continue };
        let Some(inherited) = trait_method_facts(f, tr, name) else { continue };
        if out.loans.is_none() {
            out.loans = inherited.loans;
        }
        // the words add up: a word of the implementation's own takes none of the trait's away
        for word in inherited.semantics.kinds {
            if !out.semantics.kinds.contains(&word) {
                out.semantics.kinds.push(word);
            }
        }
        out.semantics.check = out.semantics.check.take().or(inherited.semantics.check);
        out.semantics.effects = out.semantics.effects.take().or(inherited.semantics.effects);
        if out.contract == Contract::default() {
            out.contract = inherited.contract;
        }
        if out.pre.is_empty() {
            out.pre = inherited.pre;
        }
        if out.post.is_empty() {
            out.post = inherited.post;
        }
    }
    out
}

/// What `@contract(...)` promises: pairs of parameters that may alias, and parameters whose storage the function never moves or frees.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Contract {
    pub may_overlap: SmallVec<[(u16, u16); 1]>,
    pub no_resize: SmallVec<[u16; 2]>,
}

/// Parses `@contract(may_overlap(a, b), no_resize(c))`. A contract is a promise the compiler does not check, so only an `@unsafe`
/// function may carry one.
fn parse_fn_contract(f: &mut Folder<'_>, file: FileId, attrs: NodeId, names: &[IdentifierId], is_unsafe: bool) -> Contract {
    let name = f.s.common.contract;
    let mut out = Contract::default();
    let Some(args) = attr_args(f, file, attrs, name) else {
        return out;
    };
    let at = {
        let tree = f.tree(file);
        find_attr_node(tree, f.tokens(file), attrs, name).map(|n| (tree.span(n).start_index(), n))
    };
    let bad = |f: &mut Folder<'_>, what: String| {
        if let Some((at, node)) = at {
            f.problems.push(Located { file, at, node: Some(node), problem: Problem::BadArguments { what } });
        }
    };
    if !is_unsafe {
        bad(f, "`@unsafe` on the function: a contract is a promise the compiler does not check".into());
        return out;
    }
    let find = |f: &Folder<'_>, n: &str| names.iter().position(|&p| f.s.stores.identifiers().get(p) == n);
    for (_, words) in args {
        match words.as_slice() {
            [kind, a, b] if kind == "may_overlap" => match (find(f, a), find(f, b)) {
                (Some(i), Some(j)) if i != j => out.may_overlap.push((i as u16, j as u16)),
                _ => bad(f, format!("two different parameters of this function in `may_overlap({a}, {b})`")),
            },
            [kind, names @ ..] if kind == "no_resize" && !names.is_empty() => {
                for n in names {
                    match find(f, n) {
                        Some(i) => out.no_resize.push(i as u16),
                        None => bad(f, format!("a parameter of this function in `no_resize({n})`")),
                    }
                }
            }
            _ => bad(f, format!("{} in `@contract(...)`", quoted_list(&["may_overlap(a, b)", "no_resize(a)"]))),
        }
    }
    out
}

/// Parses `@loans(keep)` and `@loans(end)`.
fn parse_fn_loans(f: &mut Folder<'_>, file: FileId, attrs: NodeId) -> Option<LoansEffect> {
    let name = f.s.common.loans;
    let Some(args) = attr_args(f, file, attrs, name) else {
        return None;
    };
    let at = {
        let tree = f.tree(file);
        find_attr_node(tree, f.tokens(file), attrs, name).map(|n| (tree.span(n).start_index(), n))
    };
    let bad = |f: &mut Folder<'_>, what: String| {
        if let Some((at, node)) = at {
            f.problems.push(Located { file, at, node: Some(node), problem: Problem::BadArguments { what } });
        }
    };
    let mut effect = None;
    for (_, words) in args {
        match words.as_slice() {
            [w] if w == "keep" => effect = Some(LoansEffect::Keep),
            [w] if w == "end" => effect = Some(LoansEffect::End),
            other => bad(f, format!("`keep` or `end` in `@loans(..)`, found `{}`", other.join(" "))),
        }
    }
    effect
}

/// Parses `@cost(alloc = 1, work = .linear, cycles = 20)` on a function declaration.
/// Parses `@resource(release = "...", invalid = -1, args = [.ret, 1])` or `@resource(releases = 0)`.
fn parse_fn_resource(f: &Folder<'_>, file: FileId, attrs: NodeId) -> Option<ResourceAttr> {
    let tree = f.tree(file);
    let toks = f.tokens(file);
    let attr_node = find_attr_node(tree, toks, attrs, f.s.common.resource)?;
    let ids = f.s.stores.identifiers();
    let signed_int_of = |node: NodeId| -> Option<i64> {
        let mut neg = false;
        let mut walk = node;
        if tree.kind(walk) == K::Prefix {
            if let Some(op) = tree.tokens(walk).next()
                && toks.get_token_text(op) == "-"
            {
                neg = true;
            }
            walk = tree.nodes(walk).next()?;
        }
        let tok = tree.tokens(walk).next()?;
        if toks.get_kind(tok) == Tok::IntLiteral {
            let v = toks
                .value_store
                .get_int(&toks.get_int_literal(tok))
                .to_i128()
                .and_then(|v| i64::try_from(v).ok())?;
            Some(if neg { v.wrapping_neg() } else { v })
        } else {
            None
        }
    };
    let word_of = |node: NodeId| -> Option<String> {
        for tok in tree.tokens(node) {
            match toks.get_kind(tok) {
                Tok::StringLiteral => {
                    return Some(f.s.stores.string_literals().get(toks.get_string_literal(tok)).to_owned());
                }
                Tok::Identifier => return Some(ids.get(toks.get_identifier(tok)).to_owned()),
                _ => {}
            }
        }
        None
    };
    let mut release: Option<String> = None;
    let mut invalid: Option<i64> = None;
    let mut args_spec: Option<String> = None;
    let mut releases: Option<usize> = None;
    for arg in tree.nodes(attr_node).skip(1) {
        if tree.kind(arg) != K::NamedArg {
            continue;
        }
        let name_node = tree.child(arg, 0);
        let val_node = tree.child(arg, 1);
        let Some(tok) = tree.tokens(name_node).next() else { continue };
        if toks.get_kind(tok) != Tok::Identifier {
            continue;
        }
        match ids.get(toks.get_identifier(tok)) {
            "release" => release = word_of(val_node),
            "invalid" => invalid = signed_int_of(val_node),
            "releases" => {
                if let Some(n) = signed_int_of(val_node)
                    && n >= 0
                {
                    releases = Some(n as usize);
                }
            }
            "args" => {
                if tree.kind(val_node) == K::Array {
                    let mut parts = Vec::new();
                    for elem in tree.nodes(val_node) {
                        if let Some(w) = word_of(elem) {
                            parts.push(w);
                        } else if let Some(n) = signed_int_of(elem) {
                            parts.push(n.to_string());
                        }
                    }
                    if !parts.is_empty() {
                        args_spec = Some(parts.join(","));
                    }
                } else {
                    args_spec = word_of(val_node);
                }
            }
            _ => {}
        }
    }
    if let Some(release) = release {
        Some(ResourceAttr::Acquire {
            release,
            invalid,
            args: args_spec,
        })
    } else {
        releases.map(|arg_index| ResourceAttr::Release { arg_index })
    }
}

fn parse_fn_cost(f: &Folder<'_>, file: FileId, attrs: NodeId) -> Option<FnCost> {
    let tree = f.tree(file);
    let toks = f.tokens(file);
    let c = &f.s.common;
    let attr_node = find_attr_node(tree, toks, attrs, c.cost)?;
    let mut out = FnCost::default();
    let int_of = |node: NodeId| -> Option<i64> {
        let tok = tree.tokens(node).next()?;
        if toks.get_kind(tok) == Tok::IntLiteral {
            toks.value_store.get_int(&toks.get_int_literal(tok)).to_i128().and_then(|v| i64::try_from(v).ok())
        } else {
            None
        }
    };
    let word_of = |node: NodeId| -> Option<String> {
        let ids = f.s.stores.identifiers();
        for tok in tree.tokens(node) {
            match toks.get_kind(tok) {
                Tok::Identifier => return Some(ids.get(toks.get_identifier(tok)).to_owned()),
                Tok::StringLiteral => {
                    return Some(f.s.stores.string_literals().get(toks.get_string_literal(tok)).to_owned());
                }
                _ => {}
            }
        }
        None
    };
    for arg in tree.nodes(attr_node).skip(1) {
        if tree.kind(arg) != K::NamedArg {
            continue;
        }
        let name_node = tree.child(arg, 0);
        let val_node = tree.child(arg, 1);
        let Some(tok) = tree.tokens(name_node).next() else { continue };
        if toks.get_kind(tok) != Tok::Identifier {
            continue;
        }
        let key = toks.get_identifier(tok);
        if key == c.alloc {
            out.alloc = int_of(val_node);
        } else if key == c.cycles {
            out.cycles = int_of(val_node);
        } else if key == c.work {
            out.work = word_of(val_node);
        }
    }
    Some(out)
}

/// Parses `@fact` or `@fact(join = .or | .and | .agree | .intersect)` on a fact function declaration.
fn parse_fact_join(f: &Folder<'_>, file: FileId, attrs: NodeId) -> Option<String> {
    let tree = f.tree(file);
    let toks = f.tokens(file);
    let c = &f.s.common;
    let attr_node = find_attr_node(tree, toks, attrs, c.fact)?;
    let ids = f.s.stores.identifiers();
    for arg in tree.nodes(attr_node).skip(1) {
        if tree.kind(arg) != K::NamedArg {
            continue;
        }
        let name_node = tree.child(arg, 0);
        let val_node = tree.child(arg, 1);
        let Some(tok) = tree.tokens(name_node).next() else { continue };
        if toks.get_kind(tok) == Tok::Identifier && toks.get_identifier(tok) == c.join {
            for vt in tree.tokens(val_node) {
                match toks.get_kind(vt) {
                    Tok::Identifier => return Some(ids.get(toks.get_identifier(vt)).to_owned()),
                    Tok::Operator => {
                        let s = ids.get(toks.get_identifier(vt));
                        return Some(match s {
                            "&&" => "and".to_owned(),
                            _ => "or".to_owned(),
                        });
                    }
                    Tok::StringLiteral => {
                        return Some(f.s.stores.string_literals().get(toks.get_string_literal(vt)).to_owned());
                    }
                    _ => {}
                }
            }
        }
    }
    Some("or".to_owned())
}

/// `@export`, `@export("name")`, `@export("name", cc = .c)`, `@export(cc = .naked)` on the function `e`: its symbol
/// and calling convention. Only a function with one instance has one: not a generic one (E299), and the name is a string
/// (E300). A `cc = .naked` function has no prologue/epilogue and must have an `#ir` body.
fn export(
    f: &mut Folder<'_>,
    e: EntityId,
    env: &Env,
    func: NodeId,
    params: &[Param],
    result: Option<TypeId>,
) -> Result<Option<Export>, Stop> {
    let entity = f.s.entities.get(e);
    let tree = f.tree(env.file);
    let tokens = f.tokens(env.file);
    let attrs = tree.child(entity.node, 0);
    let own = tree.attr_node(tokens, attrs, f.s.common.export);
    let block = tree.block_attr(entity.node).filter(|&a| is_attr(tree, tokens, a, f.s.common.export));
    let Some(first_written) = own.or(block) else { return Ok(None) };
    let name = entity.name.map(|n| f.text(n).to_string()).unwrap_or_default();
    let open = |t: TypeId| matches!(f.s.types.get(t), Type::Param { .. } | Type::Dependent { .. });
    let in_generic_extension = entity
        .owner
        .is_some_and(|x| matches!(f.s.entities.header(x), Some(Header::Extension { binders, .. }) if !binders.is_empty()));
    let generic = in_generic_extension
        || params.iter().any(|p| p.kind != ParamKind::Run || p.bound.is_some() || p.binder.is_some() || open(p.ty))
        || result.is_some_and(open);
    let written = if tree.kind(attrs) == K::None { first_written } else { attrs };
    let at = tree.span(written).start_index();
    if generic {
        f.problems.push(Located { file: env.file, at, node: Some(written), problem: Problem::ExportGeneric(name) });
        return Ok(None);
    }
    let usage = "an optional symbol name, and an optional `.c` / `.naked` (or `cc = ...`)";
    let help = |s: &str| format!("{s}: `@export(\"__start\", .naked)` or `@export(.c)`");
    let fail = |f: &mut Folder<'_>, at: TokenIndex, p: Problem| {
        f.problems.push(Located { file: env.file, at, node: None, problem: p });
        Ok(None)
    };
    let mut symbol = name;
    let mut cc = "dark".to_string();
    let mut seen_name = false;
    // the block's arguments first: the function's own add to them, and name no other convention than the block's
    let mut block_cc = None;
    let args = block.into_iter().chain(own).flat_map(|attr| tree.nodes(attr).skip(1).enumerate().map(move |(i, arg)| (attr, i, arg)));
    for (attr, i, arg) in args {
        let arg_at = tree.span(arg).start_index();
        // `.c` alone is `cc = .c`
        let short_cc = tree.kind(arg) == K::ImplicitMember;
        if short_cc || tree.kind(arg) == K::NamedArg {
            let (key, value) = if short_cc { (f.s.common.cc, arg) } else { (f.ident(env.file, tree.child(arg, 0)).0, tree.child(arg, 1)) };
            if key == f.s.common.name {
                match string_of(f, env, value)? {
                    Some(s) if !s.is_empty() => {
                        symbol = s;
                        seen_name = true;
                    }
                    _ => return fail(f, arg_at, Problem::ExportName),
                }
            } else if key == f.s.common.cc {
                match parse_cc(f, env, value, true)? {
                    CcArg::Ok(w) if block_cc.as_ref().is_some_and(|b| *b != w) => {
                        return fail(f, arg_at, Problem::ExportArguments(ONE_CC, one_cc(block_cc.as_deref(), &w)));
                    }
                    CcArg::Ok(w) => {
                        if block == Some(attr) {
                            block_cc = Some(w.clone());
                        }
                        cc = w;
                    }
                    CcArg::Bad(h) => return fail(f, arg_at, Problem::ExportArguments("a `CallingConvention` value", h)),
                    CcArg::Reported => return Ok(None),
                }
            } else {
                return fail(f, arg_at, Problem::ExportArguments(usage, help("its named arguments are `name` and `cc`")));
            }
        } else if i == 0 && !seen_name {
            match string_of(f, env, arg)? {
                Some(s) if !s.is_empty() => {
                    symbol = s;
                    seen_name = true;
                }
                _ => return fail(f, arg_at, Problem::ExportName),
            }
        } else {
            return fail(f, arg_at, Problem::ExportArguments(usage, help("only the symbol name may be positional")));
        }
    }
    if cc == "naked" && tree.kind(tree.child(func, 4)) == K::None {
        return fail(
            f,
            at,
            Problem::ExportArguments(
                "a function body for `cc = .naked`",
                "`cc = .naked` omits the function prologue and epilogue, so it requires a body".to_string(),
            ),
        );
    }
    Ok(Some(Export { symbol, cc }))
}

/// `libc :: @library("c")`: the library's name.
fn library(f: &mut Folder<'_>, env: &Env, directive: NodeId) -> Result<Header, Stop> {
    let tree = f.tree(env.file);
    let tokens = f.tokens(env.file);
    let attr = tree.nodes(directive).flat_map(|a| tree.nodes(a)).find(|&a| tree.kind(a) == K::Attr);
    let arg = attr.and_then(|a| tree.nodes(a).nth(1));
    let name = match arg {
        Some(a) => string_of(f, env, a)?,
        None => None,
    };
    match name {
        Some(name) if !name.is_empty() => Ok(Header::Library(name)),
        _ => {
            let target = arg.or(attr).unwrap_or(directive);
            let at = tree.span(target).start_index();
            f.problems.push(Located { file: env.file, at, node: Some(target), problem: Problem::LibraryName });
            let _ = tokens;
            Ok(Header::Library(String::new()))
        }
    }
}

/// Whether `value` is `.snake`.
fn is_snake(f: &Folder<'_>, env: &Env, value: NodeId) -> bool {
    let tree = f.tree(env.file);
    let tokens = f.tokens(env.file);
    tree.kind(value) == K::ImplicitMember
        && tree
            .tokens(value)
            .find(|&t| matches!(tokens.get_kind(t), Tok::Identifier | Tok::RawIdentifier))
            .is_some_and(|t| f.s.stores.identifiers().get(tokens.get_identifier(t)) == "snake")
}

/// `fdPwrite` as `fd_pwrite`, `getHTTPCode` as `get_http_code`: `naming = .snake`. A digit stays with the word before it.
fn snake_case(name: &str) -> String {
    let chars: Vec<char> = name.chars().collect();
    let mut out = String::with_capacity(name.len() + 4);
    for (i, &c) in chars.iter().enumerate() {
        if c.is_uppercase() && i > 0 {
            let before = chars[i - 1];
            let ends_acronym = before.is_uppercase() && chars.get(i + 1).is_some_and(|n| n.is_lowercase());
            if before.is_lowercase() || before.is_ascii_digit() || ends_acronym {
                out.push('_');
            }
        }
        out.extend(c.to_lowercase());
    }
    out
}

const ONE_CC: &str = "the calling convention of its block";

/// The help for a function whose `cc` is not its block's.
fn one_cc(block: Option<&str>, own: &str) -> String {
    let block = block.unwrap_or_default();
    format!("the block says `cc = .{block}`, not `.{own}`: leave `cc` out, or move the function out of the block")
}

/// Whether the attribute `attr` is `@name`.
fn is_attr(tree: &crate::syntax::Tree, tokens: &crate::syntax::Tokens, attr: NodeId, name: IdentifierId) -> bool {
    tree.nodes(attr).next().is_some_and(|p| {
        tree.kind(p) == K::Name && tree.token(p).is_some_and(|t| tokens.get_kind(t) == Tok::Identifier && tokens.get_identifier(t) == name)
    })
}

/// A string literal's text.
/// A string argument of an attribute: a literal as written, or a computed one's value once it has run at compile time
/// (section 3: the header waits for it). None when it is neither (or what it computed is no string).
pub(super) fn string_of(f: &Folder<'_>, env: &Env, n: NodeId) -> Result<Option<String>, Stop> {
    let tree = f.tree(env.file);
    let tokens = f.tokens(env.file);
    if let Some(e) = f.s.entities.computed(env.file, n) {
        return Ok(f.computed(e)?.and_then(CtValue::text));
    }
    let Some(t) = (tree.kind(n) == K::Str).then(|| tree.token(n)).flatten() else { return Ok(None) };
    Ok((tokens.get_kind(t) == Tok::StringLiteral)
        .then(|| f.s.stores.string_literals().get(tokens.get_string_literal(t)).to_string()))
}

/// Fallback calling convention names when a minimal test runs without `core`'s `@compiler(CallingConvention)` enum.
/// `"naked"` (last) is valid only on definitions (`@export`), not `@import`.
const CONVENTIONS: &[&str] = &[
    "dark", "c", "sysv", "unix64", "win64", "gnuw64", "aapcs64", "cdecl", "stdcall", "fastcall", "thiscall", "pascal", "register", "vfp", "naked",
];

enum CcArg {
    Ok(String),
    Bad(String),
    /// Folding the argument already pushed a diagnostic onto `f.problems`.
    Reported,
}

/// Resolves `core`'s `@compiler(CallingConvention)` enum entity and header, waiting for trusted files to declare if needed.
fn calling_convention_enum<'a>(f: &Folder<'a>) -> Result<Option<(EntityId, &'a EnumHeader)>, Stop> {
    if f.s.well_known.calling_convention.is_none() {
        f.ensure_trusted_declared()?;
    }
    let Some(entity) = f.s.well_known.calling_convention else {
        return Ok(None);
    };
    match f.header(entity)? {
        Header::Enum(eh) => Ok(Some((entity, eh))),
        _ => Ok(None),
    }
}

/// Resolves `cc = ...` on `@export` (`allow_naked = true`) or `@import` (`allow_naked = false`) against `CallingConvention`:
/// accepts `.c` / `.naked`, `CallingConvention.c`, compile-time constants, and computed functions returning `CallingConvention`.
fn parse_cc(f: &mut Folder<'_>, env: &Env, value: NodeId, allow_naked: bool) -> Result<CcArg, Stop> {
    let s = f.s;
    let cc_enum = calling_convention_enum(f)?;
    let ids = s.stores.identifiers();
    let variant_name = |v: &Variant| -> String {
        match &v.binding {
            Some(b) => b.rsplit('.').next().unwrap_or(b).to_string(),
            None => ids.get(v.name).to_string(),
        }
    };
    let allowed: Vec<String> = match cc_enum {
        Some((_, eh)) => eh
            .variants
            .iter()
            .map(variant_name)
            .filter(|w| allow_naked || w != "naked")
            .collect(),
        None => {
            let slice = if allow_naked { CONVENTIONS } else { &CONVENTIONS[..CONVENTIONS.len() - 1] };
            slice.iter().map(|&w| w.to_string()).collect()
        }
    };
    let help = || {
        let known: Vec<String> = allowed.iter().map(|c| format!(".{c}")).collect();
        format!("a calling convention: {} (`.dark`, the language's own, when none is written)", known.join(", "))
    };
    let check_value = |val: &CtValue| -> CcArg {
        match val {
            CtValue::Variant { ty, index } => {
                let Some((cc_entity, eh)) = cc_enum else { return CcArg::Bad(help()) };
                if *ty != cc_entity {
                    return CcArg::Bad(help());
                }
                let Some(v) = eh.variants.get(*index as usize) else {
                    return CcArg::Bad(help());
                };
                let w = variant_name(v);
                if allow_naked || w != "naked" {
                    CcArg::Ok(w)
                } else {
                    CcArg::Bad(help())
                }
            }
            CtValue::Member(id) => {
                let w = ids.get(*id);
                if allowed.iter().any(|a| a == w) {
                    CcArg::Ok(w.to_string())
                } else {
                    CcArg::Bad(help())
                }
            }
            _ => CcArg::Bad(help()),
        }
    };
    // 1. Computed attribute argument (e.g. `cc = startCC()`, `cc = #if ...`)
    if let Some(comp) = s.entities.computed(env.file, value) {
        return Ok(match f.computed(comp)? {
            Some(val) => check_value(val),
            None => CcArg::Bad(help()),
        });
    }
    let tree = f.tree(env.file);
    let tokens = f.tokens(env.file);
    // 2. Shorthand implicit member (e.g. `cc = .c`, `cc = .naked`)
    if tree.kind(value) == K::ImplicitMember {
        let word = tree
            .tokens(value)
            .find(|&t| matches!(tokens.get_kind(t), Tok::Identifier | Tok::RawIdentifier))
            .map(|t| ids.get(tokens.get_identifier(t)));
        return Ok(match word {
            Some(w) if allowed.iter().any(|a| a == w) => CcArg::Ok(w.to_string()),
            _ => CcArg::Bad(help()),
        });
    }
    // 3. Qualified enum member (`CallingConvention.naked`), constant (`START_CC`), or parenthesized expression
    match f.fold(env, value) {
        Ok(val) => Ok(check_value(&val)),
        Err(Stop::Wait(k)) => Err(Stop::Wait(k)),
        Err(Stop::Failed) => Ok(CcArg::Reported),
        Err(Stop::Generic) => Ok(CcArg::Bad(help())),
    }
}

/// `@import(lib, name = "...", cc = .c)` on the function `e`: its library (a `@library`), its symbol there (its own name by
/// default) and its calling convention (the language's own, `dark`, by default). It has no body (E301), isn't generic
/// (E299), and names a library (E302).
fn extern_(
    f: &mut Folder<'_>,
    e: EntityId,
    env: &Env,
    func: NodeId,
    params: &[Param],
    result: Option<TypeId>,
) -> Result<Option<Extern>, Stop> {
    let entity = f.s.entities.get(e);
    let tree = f.tree(env.file);
    let tokens = f.tokens(env.file);
    let attrs = tree.child(entity.node, 0);
    let block = tree.block_attr(entity.node).filter(|&a| is_attr(tree, tokens, a, f.s.common.import));
    let own = tree.attr_node(tokens, attrs, f.s.common.import);
    if own.or(block).is_none() {
        if tree.kind(tree.child(func, 4)) == K::None
            && let Some(binding) = tree.compiler_binding(tokens, attrs, f.s.common.compiler)
            && let Some((prefix, suffix)) = binding
                .strip_prefix("Build.Job.")
                .map(|s| ("__dark_build_job_", s))
                .or_else(|| binding.strip_prefix("Build.Command.").map(|s| ("__dark_build_command_", s)))
                .or_else(|| binding.strip_prefix("Build.Package.").map(|s| ("__dark_build_pkg_", s)))
                .or_else(|| binding.strip_prefix("Build.Args.").map(|s| ("__dark_build_args_", s)))
                .or_else(|| binding.strip_prefix("Build.Result.").map(|s| ("__dark_build_result_", s)))
                .or_else(|| binding.strip_prefix("Build.Artifact.").map(|s| ("__dark_build_artifact_", s)))
                .or_else(|| (binding == "Build.projectRoot").then_some(("__dark_build_", "projectRoot")))
                .or_else(|| (binding == "Build.fail").then_some(("__dark_build_", "fail")))
        {
            let mut symbol = String::from(prefix);
            for ch in suffix.chars() {
                if ch.is_ascii_uppercase() {
                    symbol.push('_');
                    symbol.push(ch.to_ascii_lowercase());
                } else {
                    symbol.push(ch);
                }
            }
            let pure = tree.attr(tokens, attrs, f.s.common.pure).is_some();
            return Ok(Some(Extern {
                library: None,
                symbol,
                cc: "c".to_owned(),
                pure,
            }));
        }
        return Ok(None);
    }
    // `@pure`: what the library's function gives depends on its arguments alone
    let pure = tree.attr(tokens, attrs, f.s.common.pure).is_some();
    let name = entity.name.map(|n| f.text(n).to_string()).unwrap_or_default();
    let written = own.filter(|_| tree.kind(attrs) != K::None).map(|_| attrs).or(block).unwrap_or(attrs);
    let at = tree.span(written).start_index();
    let fail = |f: &mut Folder<'_>, at: TokenIndex, p: Problem| {
        f.problems.push(Located { file: env.file, at, node: None, problem: p });
        Ok(None)
    };
    if tree.kind(tree.child(func, 4)) != K::None {
        return fail(f, at, Problem::ExternBody(name));
    }
    let open = |t: TypeId| matches!(f.s.types.get(t), Type::Param { .. } | Type::Dependent { .. });
    if params.iter().any(|p| p.kind != ParamKind::Run || p.bound.is_some() || p.binder.is_some() || open(p.ty)) || result.is_some_and(open) {
        return fail(f, at, Problem::ExportGeneric(name));
    }
    let usage = "a library if it is in one, then `name = \"...\"` and `.c` (or `cc = ...`) as it needs them";
    let help = |s: &str| format!("{s}: `@import(libc, .c, name = \"malloc\")`");
    // the library: a first argument that is a name; left out, the block's, else the symbol is for the linker or the host
    // to provide
    let own_first = own.and_then(|a| tree.nodes(a).nth(1));
    let own_library = own_first.filter(|&a| tree.kind(a) == K::Name);
    let block_library = block.and_then(|a| tree.nodes(a).nth(1)).filter(|&a| tree.kind(a) == K::Name);
    let lib_node = own_library.or(block_library);
    if lib_node.is_none() && block.is_none() && !own_first.is_some_and(|a| matches!(tree.kind(a), K::NamedArg | K::ImplicitMember)) {
        return fail(f, at, Problem::ExternArguments(usage, help("a library, or `name` and a convention alone")));
    }
    let library = match lib_node {
        Some(lib_node) => {
            let lib_id = f.ident(env.file, lib_node).0;
            Some(match crate::names::scope::lookup(&f.s.sources, &f.s.entities, env.file, lib_id) {
                crate::names::scope::Lookup::Found(ids) if ids.len() == 1 && f.s.entities.get(ids[0]).kind == EntityKind::Library => ids[0],
                crate::names::scope::Lookup::Wait(file) => return Err(f.wait_declared(file)),
                _ => return fail(f, tree.span(lib_node).start_index(), Problem::ExternLibrary(f.text(lib_id).to_string())),
            })
        }
        None => None,
    };
    // the symbol written with `name`, else the declaration's name, as `naming` says to write it
    let mut written_symbol = None;
    let mut snake = false;
    let mut cc = "dark".to_string();
    // the block's arguments first: the function's own add to them, and name no other convention than the block's
    let mut block_cc = None;
    let block_args = block.into_iter().flat_map(|a| tree.nodes(a).skip(1 + usize::from(block_library.is_some())).map(|arg| (true, arg)));
    let own_args = own.into_iter().flat_map(|a| tree.nodes(a).skip(1 + usize::from(own_library.is_some())).map(|arg| (false, arg)));
    for (of_block, arg) in block_args.chain(own_args) {
        let arg_at = tree.span(arg).start_index();
        // `.c` alone is `cc = .c`
        let short_cc = tree.kind(arg) == K::ImplicitMember;
        if !short_cc && tree.kind(arg) != K::NamedArg {
            return fail(f, arg_at, Problem::ExternArguments(usage, help("one library, then `.c` or named arguments")));
        }
        let (key, value) = if short_cc { (f.s.common.cc, arg) } else { (f.ident(env.file, tree.child(arg, 0)).0, tree.child(arg, 1)) };
        if key == f.s.common.name {
            match string_of(f, env, value)? {
                Some(s) if !s.is_empty() => written_symbol = Some(s),
                _ => return fail(f, arg_at, Problem::ExternArguments(usage, help("the symbol is a string"))),
            }
        } else if key == f.s.common.naming {
            if !is_snake(f, env, value) {
                return fail(f, arg_at, Problem::ExternArguments("`naming = .snake`", help("`.snake` is the one naming")));
            }
            snake = true;
        } else if key == f.s.common.cc {
            match parse_cc(f, env, value, false)? {
                CcArg::Ok(w) if block_cc.as_ref().is_some_and(|b| *b != w) => {
                    return fail(f, arg_at, Problem::ExternArguments(ONE_CC, one_cc(block_cc.as_deref(), &w)));
                }
                CcArg::Ok(w) => {
                    if of_block {
                        block_cc = Some(w.clone());
                    }
                    cc = w;
                }
                CcArg::Bad(help) => return fail(f, arg_at, Problem::ExternArguments("a known calling convention", help)),
                CcArg::Reported => return Ok(None),
            }
        } else {
            return fail(f, arg_at, Problem::ExternArguments(usage, help("its named arguments are `name`, `cc` and `naming`")));
        }
    }
    let symbol = written_symbol.unwrap_or_else(|| if snake { snake_case(&name) } else { name });
    Ok(Some(Extern { library, symbol, cc, pure }))
}

/// The first index of a function's binders nested in its parameters' types (`t: Tag($T)`): after any parameter list.
pub const NESTED_BINDERS: u16 = 256;

/// Binder index for a function's inferred variadic count (`...[$N] xs: T`) or dependent fixed count.
pub const VARIADIC_COUNT_BINDER: u16 = 512;

/// First synthetic binder index for comptime mode binders (`$m` in `fn($m self) -> m T`).
pub const MODE_BINDERS: u16 = 528;

/// Synthesizes an `Access` enum `CtValue` for `0 = .in`, `1 = .inout`, `2 = .move`.
pub fn access_ct_value(s: &crate::session::Session, access: u8) -> Option<CtValue> {
    let e = s.well_known.access_ty?;
    Some(CtValue::Variant { ty: e, index: u32::from(access) })
}

/// Extracts `Access` variant index (`0 = .in`, `1 = .inout`, `2 = .move`) from a folded `CtValue`.
pub fn access_variant_of(s: &crate::session::Session, v: &CtValue) -> Option<u8> {
    let access_e = s.well_known.access_ty?;
    match v {
        CtValue::Variant { ty, index } if *ty == access_e && *index <= 2 => Some(*index as u8),
        CtValue::Member(m) => {
            if *m == s.common.in_ {
                Some(0)
            } else if *m == s.common.inout {
                Some(1)
            } else if *m == s.common.move_ {
                Some(2)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Extracts `Safety` variant (`false = .safe`, `true = .unsafe`) from a folded `CtValue`.
pub fn safety_variant_of(s: &crate::session::Session, v: &CtValue) -> Option<bool> {
    let safety_e = s.well_known.safety_ty?;
    match v {
        CtValue::Variant { ty, index } if *ty == safety_e && *index <= 1 => Some(*index == 1),
        CtValue::Member(m) => {
            if *m == s.common.unsafe_ {
                Some(true)
            } else if s.stores.identifiers().get(*m) == "safe" {
                Some(false)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Maps `Access` variant (`0 = .in`, `1 = .inout`, `2 = .move`) to a parameter `Mode`.
#[inline]
pub fn access_to_param_mode(access: u8) -> Mode {
    match access {
        0 => Mode::In,
        1 => Mode::Inout,
        2 => Mode::Move,
        _ => Mode::In,
    }
}

/// Maps `Access` variant (`0 = .in`, `1 = .inout`, `2 = .move`) to a return `Mode`.
#[inline]
pub fn access_to_result_mode(access: u8) -> Mode {
    match access {
        0 => Mode::In,
        1 => Mode::Inout,
        2 => Mode::Default,
        _ => Mode::In,
    }
}

/// Parsed mode specification on a parameter or return type: fixed keyword, binder (`$m`), or reference (`m`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModeSpec {
    Fixed(Mode),
    Binder(IdentifierId),
    Ref(IdentifierId),
}

/// Reads the mode specification from a `K::Mode` or `K::WithMode` CST node.
pub fn mode_spec(f: &Folder<'_>, file: FileId, n: NodeId) -> ModeSpec {
    let tree = f.tree(file);
    if !matches!(tree.kind(n), K::Mode | K::WithMode) {
        return ModeSpec::Fixed(Mode::Default);
    }
    let tokens = f.tokens(file);
    let Some(at) = tree.token(n) else {
        return ModeSpec::Fixed(Mode::Default);
    };
    if tokens.get_kind(at) == Tok::Dollar {
        let next = dark_lang_common::lexer::token_buffer::TokenIndex::new(at.index() as i32 + 1);
        return ModeSpec::Binder(tokens.get_identifier(next));
    }
    let c = &f.s.common;
    let id = tokens.get_identifier(at);
    if id == c.in_ {
        ModeSpec::Fixed(Mode::In)
    } else if id == c.inout {
        ModeSpec::Fixed(Mode::Inout)
    } else if id == c.out {
        ModeSpec::Fixed(Mode::Out)
    } else if id == c.move_ {
        ModeSpec::Fixed(Mode::Move)
    } else if id == c.wildcard {
        ModeSpec::Binder(c.wildcard)
    } else {
        ModeSpec::Ref(id)
    }
}

fn resolve_mode_spec(
    f: &Folder<'_>,
    env: &mut Env,
    file: FileId,
    n: NodeId,
    owner: EntityId,
    mode_binders: &mut SmallVec<[IdentifierId; 1]>,
    is_result: bool,
) -> (Mode, Option<u16>) {
    match mode_spec(f, file, n) {
        ModeSpec::Fixed(m) => (m, None),
        ModeSpec::Binder(name) => {
            let slot = match mode_binders.iter().position(|&b| b == name) {
                Some(i) => i as u16,
                None => {
                    let i = mode_binders.len() as u16;
                    mode_binders.push(name);
                    i
                }
            };
            if name != f.s.common.wildcard {
                let param_idx = MODE_BINDERS + slot;
                if let Some(acc_e) = f.s.well_known.access_ty {
                    let acc_ty = f.s.types.intern(Type::Nominal { entity: acc_e, args: Box::new([]) });
                    env.bind_typed(name, CtValue::Param { owner, index: param_idx }, acc_ty);
                } else {
                    env.bind(name, CtValue::Param { owner, index: param_idx });
                }
            }
            (Mode::In, Some(slot))
        }
        ModeSpec::Ref(name) => {
            if let Some(slot) = mode_binders.iter().position(|&b| b == name) {
                return (Mode::In, Some(slot as u16));
            }
            if let Some(val) = env.get(name)
                && let Some(acc) = access_variant_of(f.s, val)
            {
                let m = if is_result { access_to_result_mode(acc) } else { access_to_param_mode(acc) };
                return (m, None);
            }
            (Mode::Default, None)
        }
    }
}

/// Whether the type written at `n` holds a binder (`Tag($T)`).
fn holds_binder(tree: &crate::syntax::Tree, n: NodeId) -> bool {
    matches!(tree.kind(n), K::Binder | K::BakeBinder) || tree.nodes(n).any(|c| holds_binder(tree, c))
}

fn holds_nested_some(tree: &crate::syntax::Tree, n: NodeId) -> bool {
    tree.kind(n) == K::SomeType || tree.nodes(n).any(|c| holds_nested_some(tree, c))
}

/// Collects all `K::Binder` / `K::BakeBinder` names inside `n` in source order so even when
/// `f.ty` stops early on an open dependent part (`T.Elem` in `fn(T.Elem) -> $U`), nested binders
/// are still registered at deterministic `NESTED_BINDERS + k` indices.
fn collect_binders(f: &Folder<'_>, file: crate::ids::FileId, n: NodeId, out: &mut Vec<IdentifierId>) {
    let tree = f.tree(file);
    if matches!(tree.kind(n), K::Binder | K::BakeBinder) {
        let name = f.ident(file, tree.child(n, 0)).0;
        if !out.contains(&name) {
            out.push(name);
        }
        return;
    }
    for c in tree.nodes(n) {
        collect_binders(f, file, c, out);
    }
}

/// A parameter's type, its bound and its binder's name:
/// - `x: $T` introduces the binder `T`;
/// - `a: some Integer` / `a: some Writer` (runtime or comptime value) is an anonymous binder bounded by it;
/// - `$T: Integer` / `$T: Writer` (compile-time `$` param without `some`) is a compile-time `type` parameter bounded by it;
/// - bare `a: Integer` / `a: Writer` on a runtime param is rejected (`E332`) and `some Concrete` is rejected (`E333`).
fn param_type(
    f: &mut Folder<'_>,
    env: &mut Env,
    e: EntityId,
    index: usize,
    kind: ParamKind,
    node: NodeId,
) -> Result<(TypeId, Option<EntityId>, Box<[CtValue]>, Option<IdentifierId>), Stop> {
    let tree = f.tree(env.file);
    let has_some = tree.kind(node) == K::SomeType;
    let inner = if has_some { tree.child(node, 0) } else { node };
    let is_const_param = matches!(kind, ParamKind::Const | ParamKind::Bake);
    if tree.kind(inner) == K::Binder {
        if has_some {
            let at = tree.span(node).start_index();
            let name = f.ident(env.file, tree.child(inner, 0)).0;
            f.problems.push(Located {
                file: env.file,
                at,
                node: Some(node),
                problem: Problem::SomeNeedsBound {
                    ty: format!("${}", f.text(name)),
                },
            });
            return Ok((f.s.types.error(), None, Box::new([]), None));
        }
        let binder = f.s.types.intern(Type::Param { owner: e, index: index as u16 });
        let name = f.ident(env.file, tree.child(inner, 0)).0;
        env.bind(name, CtValue::Type(binder));
        return Ok((binder, None, Box::new([]), Some(name)));
    }
    let trait_of = |f: &Folder<'_>, t: TypeId| match f.s.types.get(t) {
        Type::Nominal { entity, args } if super::traits::is_trait(f.s.entities.get(*entity).kind) => {
            Some((*entity, args.clone()))
        }
        _ => None,
    };
    let finish_bound = |f: &mut Folder<'_>, pred: EntityId, pred_args: Box<[CtValue]>, is_trait: bool| -> (TypeId, Option<EntityId>, Box<[CtValue]>, Option<IdentifierId>) {
        if has_some {
            let binder = f.s.types.intern(Type::Param { owner: e, index: index as u16 });
            return (binder, Some(pred), pred_args, None);
        }
        if is_const_param {
            // `$T: Integer` / `$T: Trait(...)`: compile-time `type` parameter constrained by `pred`
            return (f.s.types.type_type(), Some(pred), pred_args, None);
        }
        let at = tree.span(inner).start_index();
        let name = f
            .s
            .entities
            .get(pred)
            .name
            .map(|id| f.text(id).to_string())
            .unwrap_or_else(|| "Trait".to_string());
        f.problems.push(Located {
            file: env.file,
            at,
            node: Some(inner),
            problem: Problem::TraitParamNeedsSome { name, is_trait },
        });
        let binder = f.s.types.intern(Type::Param { owner: e, index: index as u16 });
        (binder, Some(pred), pred_args, None)
    };
    if let Some(t) = f.cached_type_name(env, inner) {
        if let Some((tr, tr_args)) = trait_of(f, t) {
            return Ok(finish_bound(f, tr, tr_args, true));
        }
        if has_some {
            let at = tree.span(node).start_index();
            let ty = crate::types::display::name(f.s, t);
            f.problems.push(Located { file: env.file, at, node: Some(node), problem: Problem::SomeNeedsBound { ty } });
            return Ok((f.s.types.error(), None, Box::new([]), None));
        }
        return Ok((f.with_defaults(t)?, None, Box::new([]), None));
    }
    f.generic = true;
    let folded = f.fold(env, inner);
    f.generic = false;
    match folded {
        Ok(CtValue::Type(t)) if trait_of(f, t).is_some() => {
            let (tr, tr_args) = trait_of(f, t).expect("trait");
            Ok(finish_bound(f, tr, tr_args, true))
        }
        Ok(CtValue::Type(t)) => {
            if has_some && tree.kind(inner) != K::FnType {
                let at = tree.span(node).start_index();
                let ty = crate::types::display::name(f.s, t);
                f.problems.push(Located { file: env.file, at, node: Some(node), problem: Problem::SomeNeedsBound { ty } });
                return Ok((f.s.types.error(), None, Box::new([]), None));
            }
            f.cache_type_name(env, inner, t);
            Ok((f.with_defaults(t)?, None, Box::new([]), None))
        }
        Ok(CtValue::Partial(p)) => {
            let t = f.partial_with_defaults(env, inner, &p)?;
            if has_some && tree.kind(inner) != K::FnType {
                let at = tree.span(node).start_index();
                let ty = crate::types::display::name(f.s, t);
                f.problems.push(Located { file: env.file, at, node: Some(node), problem: Problem::SomeNeedsBound { ty } });
                return Ok((f.s.types.error(), None, Box::new([]), None));
            }
            Ok((t, None, Box::new([]), None))
        }
        Ok(CtValue::Function(p)) => Ok(finish_bound(f, p, Box::new([]), super::traits::is_trait(f.s.entities.get(p).kind))),
        Ok(_) => {
            let at = tree.span(inner).start_index();
            f.problems.push(crate::comptime::fold::Located {
                file: env.file,
                at,
                node: Some(inner),
                problem: crate::comptime::fold::Problem::NotAType,
            });
            Ok((f.s.types.error(), None, Box::new([]), None))
        }
        Err(Stop::Generic) => Ok((f.s.types.intern(Type::Dependent { owner: e, node: inner }), None, Box::new([]), None)),
        Err(Stop::Failed) => Ok((f.s.types.error(), None, Box::new([]), None)),
        Err(wait) => Err(wait),
    }
}

/// A result type: folded, dependent when it needs a binder (`-> Base(a.Type)`).
fn signature_type(f: &mut Folder<'_>, env: &Env, e: EntityId, node: NodeId) -> Result<TypeId, Stop> {
    f.generic = true;
    let folded = f.ty(env, node);
    f.generic = false;
    match folded {
        Ok(t) => Ok(t),
        Err(Stop::Generic) => Ok(f.s.types.intern(Type::Dependent { owner: e, node })),
        Err(Stop::Failed) => Ok(f.s.types.error()),
        Err(wait) => Err(wait),
    }
}

/// A `$` parameter is a name in what follows it: `$T: type` a type parameter, `$N: usize` a value parameter.
fn bind_param(f: &Folder<'_>, env: &mut Env, owner: EntityId, index: usize, name: IdentifierId, kind: ParamKind, ty: TypeId) {
    if !matches!(kind, ParamKind::Const | ParamKind::Bake) {
        return;
    }
    let index = index as u16;
    let value = if ty == f.s.types.type_type() {
        CtValue::Type(f.s.types.intern(Type::Param { owner, index }))
    } else {
        CtValue::Param { owner, index }
    };
    env.bind(name, value);
}

/// A mode word, or the default.
pub(super) fn mode(f: &Folder<'_>, file: FileId, n: NodeId) -> Mode {
    let tree = f.tree(file);
    if !matches!(tree.kind(n), K::Mode | K::WithMode) {
        return Mode::Default;
    }
    let c = &f.s.common;
    let id = f.tokens(file).get_identifier(tree.token(n).expect("a mode word"));
    if id == c.in_ {
        Mode::In
    } else if id == c.inout {
        Mode::Inout
    } else if id == c.out {
        Mode::Out
    } else if id == c.move_ {
        Mode::Move
    } else {
        Mode::Default
    }
}

/// Parsed `: ...` capability/conformance clause on a `struct`, `union`, or `enum`.
struct TypeClauses {
    copy: bool,
    copy_node: Option<NodeId>,
    no_copy: bool,
    no_copy_node: Option<NodeId>,
    pinned: bool,
    pinned_node: Option<NodeId>,
    no_send: bool,
    no_send_node: Option<NodeId>,
    no_sync: bool,
    no_sync_node: Option<NodeId>,
    no_default: bool,
    no_default_node: Option<NodeId>,
    opted_out_traits: Vec<EntityId>,
    marker_checks: SmallVec<[(TypeMarkerCheck, NodeId); 2]>,
    tag: Option<TypeId>,
    raw: Option<TypeId>,
}

/// Recognizes one of the built-in marker assertion names (`Sized`, `Move`, `Send`, `Sync`, `Pod`, `Zst`,
/// `ZeroValid`, `NoPadding`, `AllBitPatternsValid`, `NeedsDrop`) on a `struct` / `enum` header.
fn match_type_marker_clause(f: &Folder<'_>, file: FileId, n: NodeId) -> Option<TypeMarkerCheck> {
    let tree = f.tree(file);
    let tokens = f.tokens(file);
    let tok = match tree.kind(n) {
        K::Name => tree.token(n)?,
        K::Member => tree.token(n)?,
        _ => return None,
    };
    match tokens.get_token_text(tok).as_ref() {
        "Sized" => Some(TypeMarkerCheck::Sized),
        "Move" => Some(TypeMarkerCheck::Move),
        "Send" => Some(TypeMarkerCheck::Send),
        "Sync" => Some(TypeMarkerCheck::Sync),
        "Pod" => Some(TypeMarkerCheck::Pod),
        "Zst" => Some(TypeMarkerCheck::Zst),
        "ZeroValid" => Some(TypeMarkerCheck::ZeroValid),
        "NoPadding" => Some(TypeMarkerCheck::NoPadding),
        "AllBitPatternsValid" => Some(TypeMarkerCheck::AllBitPatternsValid),
        "NeedsDrop" => Some(TypeMarkerCheck::NeedsDrop),
        _ => None,
    }
}

/// Checks if CST node `n` names the built-in `Copy` trait (either bare `Copy` or resolving to `well_known.copy_trait`).
fn is_copy_clause_name(f: &mut Folder<'_>, env: &Env, n: NodeId) -> Result<bool, Stop> {
    let tree = f.tree(env.file);
    let tokens = f.tokens(env.file);
    if tree.kind(n) == K::Name
        && let Some(tok) = tree.token(n)
        && tokens.get_token_text(tok) == "Copy"
    {
        return Ok(true);
    }
    if let Some(copy_tr) = f.s.well_known.copy_trait {
        match f.fold(env, n) {
            Ok(CtValue::Function(id)) if id == copy_tr => return Ok(true),
            Ok(CtValue::Type(t))
                if matches!(f.s.types.get(t), Type::Nominal { entity, .. } if *entity == copy_tr) =>
            {
                return Ok(true);
            }
            Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
            _ => {}
        }
    }
    Ok(false)
}

/// Checks if CST node `n` names the built-in `Move` trait (either bare `Move` or resolving to `well_known.move_trait`).
fn is_move_clause_name(f: &mut Folder<'_>, env: &Env, n: NodeId) -> Result<bool, Stop> {
    let tree = f.tree(env.file);
    let tokens = f.tokens(env.file);
    if tree.kind(n) == K::Name
        && let Some(tok) = tree.token(n)
        && tokens.get_token_text(tok) == "Move"
    {
        return Ok(true);
    }
    if let Some(move_tr) = f.s.well_known.move_trait {
        match f.fold(env, n) {
            Ok(CtValue::Function(id)) if id == move_tr => return Ok(true),
            Ok(CtValue::Type(t))
                if matches!(f.s.types.get(t), Type::Nominal { entity, .. } if *entity == move_tr) =>
            {
                return Ok(true);
            }
            Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
            _ => {}
        }
    }
    Ok(false)
}

/// Checks if CST node `n` names the built-in `Send` trait (either bare `Send` or resolving to `well_known.send_trait`).
fn is_send_clause_name(f: &mut Folder<'_>, env: &Env, n: NodeId) -> Result<bool, Stop> {
    let tree = f.tree(env.file);
    let tokens = f.tokens(env.file);
    if tree.kind(n) == K::Name
        && let Some(tok) = tree.token(n)
        && tokens.get_token_text(tok) == "Send"
    {
        return Ok(true);
    }
    if let Some(send_tr) = f.s.well_known.send_trait {
        match f.fold(env, n) {
            Ok(CtValue::Function(id)) if id == send_tr => return Ok(true),
            Ok(CtValue::Type(t))
                if matches!(f.s.types.get(t), Type::Nominal { entity, .. } if *entity == send_tr) =>
            {
                return Ok(true);
            }
            Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
            _ => {}
        }
    }
    Ok(false)
}

/// Checks if CST node `n` names the built-in `Sync` trait (either bare `Sync` or resolving to `well_known.sync_trait`).
fn is_sync_clause_name(f: &mut Folder<'_>, env: &Env, n: NodeId) -> Result<bool, Stop> {
    let tree = f.tree(env.file);
    let tokens = f.tokens(env.file);
    if tree.kind(n) == K::Name
        && let Some(tok) = tree.token(n)
        && tokens.get_token_text(tok) == "Sync"
    {
        return Ok(true);
    }
    if let Some(sync_tr) = f.s.well_known.sync_trait {
        match f.fold(env, n) {
            Ok(CtValue::Function(id)) if id == sync_tr => return Ok(true),
            Ok(CtValue::Type(t))
                if matches!(f.s.types.get(t), Type::Nominal { entity, .. } if *entity == sync_tr) =>
            {
                return Ok(true);
            }
            Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
            _ => {}
        }
    }
    Ok(false)
}

fn is_default_clause_name(f: &mut Folder<'_>, env: &Env, n: NodeId) -> Result<bool, Stop> {
    let tree = f.tree(env.file);
    let tokens = f.tokens(env.file);
    if tree.kind(n) == K::Name
        && let Some(tok) = tree.token(n)
        && tokens.get_token_text(tok) == "Default"
    {
        return Ok(true);
    }
    if let Some(def_tr) = f.s.well_known.default_trait {
        match f.fold(env, n) {
            Ok(CtValue::Function(id)) if id == def_tr => return Ok(true),
            Ok(CtValue::Type(t))
                if matches!(f.s.types.get(t), Type::Nominal { entity, .. } if *entity == def_tr) =>
            {
                return Ok(true);
            }
            Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
            _ => {}
        }
    }
    Ok(false)
}

/// Parses `: Copy`, `: ~Copy`, `: Move`, `: ~Move`, `: Send`, `: ~Send`, `: Sync`, `: ~Sync`, marker assertions,
/// and (for `enum`) backing integer tag types from a `K::Supers` clause, and rejects the removed `@copy` attribute.
fn parse_type_clauses(
    f: &mut Folder<'_>,
    env: &Env,
    decl: NodeId,
    supers_node: NodeId,
    allow_tag: bool,
) -> Result<TypeClauses, Stop> {
    use dark_lang_diagnostics::annotated_string::AnnotatedString;
    let mut out = TypeClauses {
        copy: false,
        copy_node: None,
        no_copy: false,
        no_copy_node: None,
        pinned: false,
        pinned_node: None,
        no_send: false,
        no_send_node: None,
        no_sync: false,
        no_sync_node: None,
        no_default: false,
        no_default_node: None,
        opted_out_traits: Vec::new(),
        marker_checks: SmallVec::new(),
        tag: None,
        raw: None,
    };
    let tree = f.tree(env.file);
    let tokens = f.tokens(env.file);

    // Reject removed `@copy` attribute with an automatic removal fix.
    if let Some(copy_attr) = tree.attr_node(tokens, tree.child(decl, 0), f.s.common.copy) {
        let span = tree.span(copy_attr);
        let at = span.start_index();
        let fix = if span.is_valid() {
            let start = tokens.get_token_offset(span.start_index()) as usize;
            let end_tok = span.end_index();
            let end = tokens.get_token_offset(end_tok) as usize + tokens.get_token_text(end_tok).len();
            Some(dark_lang_diagnostics::basic::Fix::delete(
                dark_lang_diagnostics::span::Span::new(start, end),
                Some("remove `@copy`".to_owned()),
            ))
        } else {
            None
        };
        f.problems.push(Located {
            file: env.file,
            at,
            node: Some(copy_attr),
            problem: Problem::InvalidCopyDecl {
                message: AnnotatedString::builder()
                    .syntax(|s| s.attr("@copy"))
                    .text(" attribute has been removed; structs and enums are ")
                    .syntax(|s| s.ty("Copy"))
                    .text(" by default")
                    .build(),
                found_label: AnnotatedString::builder()
                    .syntax(|s| s.attr("@copy"))
                    .text(" is no longer supported")
                    .build(),
                help: AnnotatedString::builder()
                    .text("remove ")
                    .syntax(|s| s.attr("@copy"))
                    .text("; use ")
                    .syntax(|s| s.punct(": ").ty("Copy"))
                    .text(" to assert copyability or ")
                    .syntax(|s| s.punct(": ").operator("~").ty("Copy"))
                    .text(" to opt out")
                    .build(),
                note: None,
                fix,
            },
        });
    }

    if tree.kind(supers_node) != K::Supers {
        if allow_tag && tree.kind(supers_node) != K::None && tree.kind(supers_node) != K::WithFrom {
            let ty = f.ty_or_error(env, supers_node)?;
            if is_tag_type(f.s, ty) {
                out.tag = Some(ty);
            } else {
                out.raw = Some(ty);
            }
        }
        return Ok(out);
    }

    let items: SmallVec<[NodeId; 4]> = tree.nodes(supers_node).collect();
    for item in items {
        let tree = f.tree(env.file);
        let tokens = f.tokens(env.file);
        if tree.kind(item) == K::Prefix
            && tree.token(item).is_some_and(|tok| tokens.get_token_text(tok) == "~")
        {
            let inner = tree.child(item, 0);
            if is_copy_clause_name(f, env, inner)? {
                out.no_copy = true;
                out.no_copy_node = Some(item);
            } else if is_move_clause_name(f, env, inner)? {
                out.pinned = true;
                out.pinned_node = Some(item);
            } else if is_send_clause_name(f, env, inner)? {
                out.no_send = true;
                out.no_send_node = Some(item);
            } else if is_sync_clause_name(f, env, inner)? {
                out.no_sync = true;
                out.no_sync_node = Some(item);
            } else if is_default_clause_name(f, env, inner)? {
                out.no_default = true;
                out.no_default_node = Some(item);
            } else {
                let mut opted_trait = None;
                match f.ty(env, inner) {
                    Ok(tr_ty) => {
                        if let Type::Nominal { entity: tr, .. } = *f.s.types.get(tr_ty)
                            && crate::types::traits::is_trait(f.s.entities.get(tr).kind)
                        {
                            opted_trait = Some(tr);
                        }
                    }
                    Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                    Err(_) => {}
                }
                if let Some(tr) = opted_trait {
                    if !out.opted_out_traits.contains(&tr) {
                        out.opted_out_traits.push(tr);
                    }
                    continue;
                }
                let at = f.tree(env.file).span(item).start_index();
                f.problems.push(Located {
                    file: env.file,
                    at,
                    node: Some(item),
                    problem: Problem::InvalidCopyDecl {
                        message: AnnotatedString::builder()
                            .text("only ")
                            .syntax(|s| s.ty("Copy"))
                            .text(", ")
                            .syntax(|s| s.ty("Move"))
                            .text(", ")
                            .syntax(|s| s.ty("Send"))
                            .text(", and ")
                            .syntax(|s| s.ty("Sync"))
                            .text(" can be negated with ")
                            .syntax(|s| s.operator("~"))
                            .text(" on a type declaration")
                            .build(),
                        found_label: AnnotatedString::builder()
                            .text("unsupported negated clause")
                            .build(),
                        help: AnnotatedString::builder()
                            .text("use ")
                            .syntax(|s| s.operator("~").ty("Copy"))
                            .text(", ")
                            .syntax(|s| s.operator("~").ty("Move"))
                            .text(", ")
                            .syntax(|s| s.operator("~").ty("Send"))
                            .text(", or ")
                            .syntax(|s| s.operator("~").ty("Sync"))
                            .build(),
                        note: None,
                        fix: None,
                    },
                });
            }
            continue;
        }
        if let Some(mc) = match_type_marker_clause(f, env.file, item) {
            out.marker_checks.push((mc, item));
            continue;
        }
        // Fast bare-identifier check for `Copy` / `Move` before folding (avoids triple-folding `enum: u8`!).
        let bare_txt = (tree.kind(item) == K::Name)
            .then(|| tree.token(item).map(|tok| tokens.get_token_text(tok)))
            .flatten();
        if bare_txt.as_deref() == Some("Copy") {
            out.copy = true;
            out.copy_node = Some(item);
            continue;
        }
        if bare_txt.as_deref() == Some("Move") {
            out.marker_checks.push((TypeMarkerCheck::Move, item));
            continue;
        }
        // Qualified path or enum backing integer tag: fold at most once!
        if allow_tag && out.tag.is_none() {
            let ty = f.ty_or_error(env, item)?;
            if is_tag_type(f.s, ty) {
                out.tag = Some(ty);
                continue;
            }
            if f.s.well_known.copy_trait.is_some_and(|ct| {
                matches!(f.s.types.get(ty), Type::Nominal { entity, .. } if *entity == ct)
            }) {
                out.copy = true;
                out.copy_node = Some(item);
                continue;
            }
            if f.s.well_known.move_trait.is_some_and(|mt| {
                matches!(f.s.types.get(ty), Type::Nominal { entity, .. } if *entity == mt)
            }) {
                out.marker_checks.push((TypeMarkerCheck::Move, item));
                continue;
            }
            let is_value = match f.s.types.get(ty) {
                Type::Mask { lanes: 1, scalable: false } => true,
                Type::Nominal { entity, .. } => f.s.entities.get(*entity).kind == EntityKind::Struct,
                _ => false,
            };
            if is_value && out.raw.is_none() {
                out.raw = Some(ty);
                continue;
            }
        } else {
            if is_copy_clause_name(f, env, item)? {
                out.copy = true;
                out.copy_node = Some(item);
                continue;
            }
            if is_move_clause_name(f, env, item)? {
                out.marker_checks.push((TypeMarkerCheck::Move, item));
                continue;
            }
        }
        let at = f.tree(env.file).span(item).start_index();
        f.problems.push(Located {
            file: env.file,
            at,
            node: Some(item),
            problem: Problem::InvalidCopyDecl {
                message: AnnotatedString::builder()
                    .text("unsupported type clause on ")
                    .syntax(|s| s.keyword(if allow_tag { "enum" } else { "struct" }))
                    .text(" declaration")
                    .build(),
                found_label: AnnotatedString::builder()
                    .text("expected ")
                    .expected(if allow_tag {
                        "Copy, ~Copy, Move, ~Move, Sized, Pod, Zst, or an integer tag type"
                    } else {
                        "Copy, ~Copy, Move, ~Move, Sized, Pod, or Zst"
                    })
                    .build(),
                help: AnnotatedString::builder()
                    .text("use marker traits (")
                    .syntax(|s| s.ty("Copy"))
                    .text(", ")
                    .syntax(|s| s.operator("~").ty("Copy"))
                    .text(", ")
                    .syntax(|s| s.ty("Move"))
                    .text(", ")
                    .syntax(|s| s.operator("~").ty("Move"))
                    .text(", ")
                    .syntax(|s| s.ty("Sized"))
                    .text(", ")
                    .syntax(|s| s.ty("Pod"))
                    .text(", ")
                    .syntax(|s| s.ty("Zst"))
                    .text(") on the type header, and ")
                    .syntax(|s| s.keyword("extend").plain(" ").ty("T").punct(": ").ty("Trait"))
                    .text(" for behavioral traits")
                    .build(),
                note: None,
                fix: None,
            },
        });
    }

    if out.pinned
        && let Some(&(_, mov_node)) = out.marker_checks.iter().find(|&&(m, _)| m == TypeMarkerCheck::Move)
    {
        let at = f.tree(env.file).span(mov_node).start_index();
        let note = out.pinned_node.map(|pn| {
            (
                f.tree(env.file).span(pn).start_index(),
                Some(pn),
                AnnotatedString::builder()
                    .syntax(|s| s.operator("~").ty("Move"))
                    .text(" declared here")
                    .build(),
            )
        });
        f.problems.push(Located {
            file: env.file,
            at,
            node: Some(mov_node),
            problem: Problem::InvalidCopyDecl {
                message: AnnotatedString::builder()
                    .text("type cannot specify both ")
                    .syntax(|s| s.ty("Move"))
                    .text(" and ")
                    .syntax(|s| s.operator("~").ty("Move"))
                    .build(),
                found_label: AnnotatedString::builder()
                    .text("conflicts with ")
                    .syntax(|s| s.operator("~").ty("Move"))
                    .build(),
                help: AnnotatedString::builder()
                    .text("remove either ")
                    .syntax(|s| s.ty("Move"))
                    .text(" or ")
                    .syntax(|s| s.operator("~").ty("Move"))
                    .build(),
                note,
                fix: None,
            },
        });
    }

    if out.no_send
        && let Some(&(_, send_node)) = out.marker_checks.iter().find(|&&(m, _)| m == TypeMarkerCheck::Send)
    {
        let at = f.tree(env.file).span(send_node).start_index();
        let note = out.no_send_node.map(|pn| {
            (
                f.tree(env.file).span(pn).start_index(),
                Some(pn),
                AnnotatedString::builder()
                    .syntax(|s| s.operator("~").ty("Send"))
                    .text(" declared here")
                    .build(),
            )
        });
        f.problems.push(Located {
            file: env.file,
            at,
            node: Some(send_node),
            problem: Problem::InvalidCopyDecl {
                message: AnnotatedString::builder()
                    .text("type cannot specify both ")
                    .syntax(|s| s.ty("Send"))
                    .text(" and ")
                    .syntax(|s| s.operator("~").ty("Send"))
                    .build(),
                found_label: AnnotatedString::builder()
                    .text("conflicts with ")
                    .syntax(|s| s.operator("~").ty("Send"))
                    .build(),
                help: AnnotatedString::builder()
                    .text("remove either ")
                    .syntax(|s| s.ty("Send"))
                    .text(" or ")
                    .syntax(|s| s.operator("~").ty("Send"))
                    .build(),
                note,
                fix: None,
            },
        });
    }

    if out.no_sync
        && let Some(&(_, sync_node)) = out.marker_checks.iter().find(|&&(m, _)| m == TypeMarkerCheck::Sync)
    {
        let at = f.tree(env.file).span(sync_node).start_index();
        let note = out.no_sync_node.map(|pn| {
            (
                f.tree(env.file).span(pn).start_index(),
                Some(pn),
                AnnotatedString::builder()
                    .syntax(|s| s.operator("~").ty("Sync"))
                    .text(" declared here")
                    .build(),
            )
        });
        f.problems.push(Located {
            file: env.file,
            at,
            node: Some(sync_node),
            problem: Problem::InvalidCopyDecl {
                message: AnnotatedString::builder()
                    .text("type cannot specify both ")
                    .syntax(|s| s.ty("Sync"))
                    .text(" and ")
                    .syntax(|s| s.operator("~").ty("Sync"))
                    .build(),
                found_label: AnnotatedString::builder()
                    .text("conflicts with ")
                    .syntax(|s| s.operator("~").ty("Sync"))
                    .build(),
                help: AnnotatedString::builder()
                    .text("remove either ")
                    .syntax(|s| s.ty("Sync"))
                    .text(" or ")
                    .syntax(|s| s.operator("~").ty("Sync"))
                    .build(),
                note,
                fix: None,
            },
        });
    }

    if out.copy && out.no_copy {
        let err_node = out.no_copy_node.unwrap_or(supers_node);
        let at = f.tree(env.file).span(err_node).start_index();
        let note = out.copy_node.map(|cn| {
            (
                f.tree(env.file).span(cn).start_index(),
                Some(cn),
                AnnotatedString::builder()
                    .syntax(|s| s.ty("Copy"))
                    .text(" asserted here")
                    .build(),
            )
        });
        f.problems.push(Located {
            file: env.file,
            at,
            node: Some(err_node),
            problem: Problem::InvalidCopyDecl {
                message: AnnotatedString::builder()
                    .text("type cannot specify both ")
                    .syntax(|s| s.ty("Copy"))
                    .text(" and ")
                    .syntax(|s| s.operator("~").ty("Copy"))
                    .build(),
                found_label: AnnotatedString::builder()
                    .text("conflicts with ")
                    .syntax(|s| s.ty("Copy"))
                    .build(),
                help: AnnotatedString::builder()
                    .text("remove either ")
                    .syntax(|s| s.ty("Copy"))
                    .text(" or ")
                    .syntax(|s| s.operator("~").ty("Copy"))
                    .build(),
                note,
                fix: None,
            },
        });
    }

    Ok(out)
}

/// Finds the `: Copy` node in `decl`'s struct/enum `K::Supers` clause, if present.
fn find_copy_clause_node(s: &crate::session::Session, file: FileId, decl: NodeId) -> Option<NodeId> {
    let tree = s.sources.tree(file);
    let tokens = s.sources.lexed(file);
    let val = tree.child(decl, 3);
    if !matches!(tree.kind(val), K::Struct | K::Union | K::Enum) {
        return None;
    }
    let supers = tree.child(val, 2);
    if tree.kind(supers) != K::Supers {
        return None;
    }
    tree.nodes(supers).find(|&item| {
        tree.kind(item) == K::Name
            && tree.token(item).is_some_and(|tok| tokens.get_token_text(tok) == "Copy")
    })
}

/// `@repr(c)` / `struct($T: type): ~Copy, Pinned { fields }`, `struct.opaque`, `union { ... }`: its parameters, reprs, variant and fields.
fn record(f: &mut Folder<'_>, e: EntityId, mut env: Env, decl: NodeId, rec: NodeId) -> Result<Header, Stop> {
    let (params, variant) = generic_params(f, e, &mut env, rec)?;
    record_with_params(f, e, env, decl, rec, params, variant)
}

fn record_with_params(
    f: &mut Folder<'_>,
    e: EntityId,
    mut env: Env,
    decl: NodeId,
    rec: NodeId,
    params: Vec<Generic>,
    variant: Option<IdentifierId>,
) -> Result<Header, Stop> {
    let type_ty = f.s.types.type_type();
    let self_args: Vec<CtValue> = params
        .iter()
        .enumerate()
        .map(|(i, p)| {
            if p.ty == type_ty {
                CtValue::Type(f.s.types.intern(Type::Param { owner: e, index: i as u16 }))
            } else {
                CtValue::Param { owner: e, index: i as u16 }
            }
        })
        .collect();
    let self_ty = f.s.types.intern(Type::Nominal {
        entity: e,
        args: self_args.into_boxed_slice(),
    });
    env.bind(f.s.common.self_type, CtValue::Type(self_ty));
    let repr = repr_attrs(f, env.file, decl);
    let is_generic = !params.is_empty();
    let value_params = params.iter().any(|p| p.ty != type_ty);
    let (struct_align, struct_align_expr, struct_align_node) =
        parse_align_attr(f, &env, f.tree(env.file).child(decl, 0), is_generic)?;
    if struct_align_node.is_some()
        && (repr.contains(&f.s.common.packed) || repr.contains(&f.s.common.transparent))
    {
        let node = struct_align_node.unwrap_or(decl);
        let at = f.tree(env.file).span(node).start_index();
        f.problems.push(Located {
            file: env.file,
            at,
            node: Some(node),
            problem: Problem::BadArguments {
                what: "`@align(...)` cannot be combined with `@repr(packed)` or `@repr(transparent)`".to_owned(),
            },
        });
    }
    let supers_node = f.tree(env.file).child(rec, 2);
    let clauses = parse_type_clauses(f, &env, decl, supers_node, false)?;
    let copy = clauses.copy;
    let no_copy = clauses.no_copy;
    let pinned = clauses.pinned;
    let tree = f.tree(env.file);
    let tokens = f.tokens(env.file);
    let compiler = f.s.common.compiler;
    let mut fields = Vec::new();
    let mut splices = Vec::new();
    for field in tree.nodes(rec).skip(3) {
        if tree.kind(field) == K::FieldSplice {
            let expr = tree.child(field, 1);
            let saved_generic = f.generic;
            f.generic = !params.is_empty();
            let res = f.fold_schema(&env, expr);
            f.generic = saved_generic;
            match res {
                Ok(sc) => {
                    for fs in sc.fields.iter() {
                        if fields.iter().any(|existing: &Field| existing.name == fs.name) {
                            let dup = f.s.stores.identifiers().get(fs.name).to_owned();
                            let at = tree.span(field).start_index();
                            f.problems.push(Located {
                                file: env.file,
                                at,
                                node: Some(field),
                                problem: Problem::BadArguments {
                                    what: format!("duplicate spliced field `{dup}`"),
                                },
                            });
                            continue;
                        }
                        fields.push(crate::comptime::schema::field_from_spec(fs));
                    }
                }
                Err(Stop::Generic) => {
                    splices.push(field);
                }
                Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                Err(Stop::Failed) => {}
            }
            continue;
        }
        // (attrs | None, name, type, default | None)
        let (compile_time, using) = match tree.kind(field) {
            K::Field => (false, false),
            K::CtField => (true, false),
            K::UsingField => (false, true),
            _ => continue,
        };
        let mut anon_counter = 0usize;
        let name = tree.child(field, 1);
        let ty_node = tree.child(field, 2);
        // Anonymous inline `using struct { ... }` or `using union { ... }`: synthesize a nested record entity
        // inheriting the enclosing record's generic parameters and emit a `using` field of that type.
        if using
            && tree.kind(name) == K::None
            && matches!(tree.kind(ty_node), K::Struct | K::Union)
        {
            let inner_kind = if tree.kind(ty_node) == K::Union {
                EntityKind::Union
            } else {
                EntityKind::Struct
            };
            let parent_vis = f.s.entities.get(e).visibility;
            let anon_e = f.s.entities.get_or_create_anon_record(
                f.stages,
                env.file,
                ty_node,
                inner_kind,
                parent_vis,
            );
            let mut inner_env = Env::new(env.file);
            let type_ty = f.s.types.type_type();
            let mut parent_args: Vec<CtValue> = Vec::with_capacity(params.len());
            for (i, p) in params.iter().enumerate() {
                if p.ty == type_ty {
                    let inner_pt = f.s.types.intern(Type::Param { owner: anon_e, index: i as u16 });
                    inner_env.bind(p.name, CtValue::Type(inner_pt));
                    let outer_pt = f.s.types.intern(Type::Param { owner: e, index: i as u16 });
                    parent_args.push(CtValue::Type(outer_pt));
                } else {
                    inner_env.bind_typed(p.name, CtValue::Param { owner: anon_e, index: i as u16 }, p.ty);
                    parent_args.push(CtValue::Param { owner: e, index: i as u16 });
                }
            }
            let inner_header = record_with_params(f, anon_e, inner_env, field, ty_node, params.clone(), None)?;
            f.s.entities.set_header(anon_e, inner_header);
            f.stages.advance(f.stages.key(crate::units::UnitId::Entity(anon_e), crate::units::EntityStage::Header));
            let anon_ty = f.s.types.intern(Type::Nominal {
                entity: anon_e,
                args: parent_args.into_boxed_slice(),
            });
            let attrs = tree.child(field, 0);
            let visibility = field_visibility(tree, tokens, attrs, f.s.common.private, f.s.common.file);
            let private = visibility != crate::comptime::value::CtVisibility::Public;
            let (field_align, field_align_expr, _) = parse_align_attr(f, &env, attrs, is_generic)?;
            let synth_name = f.s.stores.identifiers().intern(&format!("__anon_{}_{}", fields.len(), anon_counter));
            anon_counter += 1;
            let _ = anon_counter;
            fields.push(Field {
                name: synth_name,
                ty: anon_ty,
                default: None,
                default_file: None,
                default_val: None,
                compile_time: false,
                using: true,
                private,
                visibility,
                mode: Mode::Default,
                binding: None,
                align: field_align,
                align_expr: field_align_expr,
            });
            continue;
        }
        let name = match tree.kind(name) {
            K::Binder => tree.child(name, 0),
            _ => name,
        };
        if tree.kind(name) != K::Name {
            continue;
        }
        let field_mode = mode(f, env.file, ty_node);
        let ty = if is_generic {
            let saved_generic = f.generic;
            // a field's type may depend on a value parameter (`[Cap]Slot(T)`), which only an instance can compute; one of
            // type parameters alone is kept as a type, so what it is (a pointer, a view that holds a loan) stays known
            if value_params || f.s.entities.is_anon_record(e) {
                f.generic = true;
            }
            let res = f.ty(&env, ty_node);
            f.generic = saved_generic;
            match res {
                Ok(t) => t,
                Err(Stop::Generic) => f.s.types.intern(Type::Dependent { owner: e, node: ty_node }),
                Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                Err(_) => f.s.types.error(),
            }
        } else {
            f.ty_or_error(&env, ty_node)?
        };
        let attrs = tree.child(field, 0);
        let visibility = field_visibility(tree, tokens, attrs, f.s.common.private, f.s.common.file);
        let private = visibility != crate::comptime::value::CtVisibility::Public;
        let (field_align, field_align_expr, field_align_node) =
            parse_align_attr(f, &env, attrs, is_generic)?;
        if field_align_node.is_some()
            && (repr.contains(&f.s.common.packed) || repr.contains(&f.s.common.transparent))
        {
            let node = field_align_node.unwrap_or(field);
            let at = f.tree(env.file).span(node).start_index();
            f.problems.push(Located {
                file: env.file,
                at,
                node: Some(node),
                problem: Problem::BadArguments {
                    what: "field `@align(...)` cannot be used inside `@repr(packed)` or `@repr(transparent)`".to_owned(),
                },
            });
        }
        fields.push(Field {
            name: f.ident(env.file, name).0,
            ty,
            default: Some(tree.child(field, 3)).filter(|&d| tree.kind(d) != K::None),
            default_file: None,
            default_val: None,
            compile_time,
            using,
            private,
            visibility,
            mode: field_mode,
            binding: tree.compiler_binding(tokens, attrs, compiler),
            align: field_align,
            align_expr: field_align_expr,
        });
    }
    if copy && !no_copy {
        let mut seen = smallvec::SmallVec::<[EntityId; 8]>::new();
        seen.push(e);
        let mut any_pinned = pinned;
        if !any_pinned {
            for fl in &fields {
                if !fl.compile_time && !matches!(fl.mode, Mode::In | Mode::Inout) {
                    if is_pinned_folding(f, fl.ty, &mut seen)? {
                        any_pinned = true;
                        break;
                    }
                }
            }
        }
        if any_pinned {
            let name = f
                .s
                .entities
                .get(e)
                .name
                .map(|n| f.s.stores.identifiers().get(n).to_owned())
                .unwrap_or_else(|| "type".to_owned());
            let at_node = clauses.copy_node.unwrap_or(decl);
            let at = tree.span(at_node).start_index();
            f.problems.push(Located { file: env.file, at, node: Some(at_node), problem: Problem::PinnedCopyConflict(name) });
        } else {
            let name = f
                .s
                .entities
                .get(e)
                .name
                .map(|n| f.s.stores.identifiers().get(n).to_owned())
                .unwrap_or_else(|| "type".to_owned());
            for fl in &fields {
                if fl.compile_time || fl.mode == Mode::In {
                    continue;
                }
                let bad_field = fl.mode == Mode::Inout
                    || (!matches!(f.s.types.get(fl.ty), Type::Param { .. } | Type::Error)
                        && !is_copy_folding(f, fl.ty, &mut seen)?);
                if bad_field {
                    let fname = f.s.stores.identifiers().get(fl.name).to_owned();
                    let at_node = clauses.copy_node.unwrap_or(decl);
                    let at = f.tree(env.file).span(at_node).start_index();
                    use dark_lang_diagnostics::annotated_string::AnnotatedString;
                    f.problems.push(Located {
                        file: env.file,
                        at,
                        node: Some(at_node),
                        problem: Problem::InvalidCopyDecl {
                            message: AnnotatedString::builder()
                                .syntax(|s| s.ty(name.as_str()))
                                .text(" cannot be ")
                                .syntax(|s| s.ty("Copy"))
                                .text(" because field ")
                                .identifier(fname.as_str())
                                .text(" is not ")
                                .syntax(|s| s.ty("Copy"))
                                .build(),
                            found_label: AnnotatedString::builder()
                                .text("field ")
                                .identifier(fname.as_str())
                                .text(" prevents ")
                                .syntax(|s| s.ty("Copy"))
                                .build(),
                            help: AnnotatedString::builder()
                                .text("remove ")
                                .syntax(|s| s.punct(": ").ty("Copy"))
                                .text(" from ")
                                .syntax(|s| s.ty(name.as_str()))
                                .text(", or make field ")
                                .identifier(fname.as_str())
                                .text(" copyable")
                                .build(),
                            note: None,
                            fix: None,
                        },
                    });
                    break;
                }
            }
        }
    }
    if let Some(drop_node) = tree.attr_node(f.tokens(env.file), tree.child(decl, 0), f.s.common.drop) {
        let name = f
            .s
            .entities
            .get(e)
            .name
            .map(|n| f.s.stores.identifiers().get(n).to_owned())
            .unwrap_or_else(|| "type".to_owned());
        push_drop_on_type_error(f, env.file, drop_node, &name);
    }
    let has_fn_field = fields.iter().any(|fl| {
        fl.using
            || matches!(
                f.s.types.get(fl.ty),
                Type::Fn { .. } | Type::Param { .. } | Type::Dependent { .. } | Type::Deferred
            )
    });
    let invariants = invariant_attrs(f, env.file, decl, &fields, !splices.is_empty());
    Ok(Header::Record(RecordHeader {
        params,
        repr,
        variant,
        copy,
        no_copy,
        pinned,
        no_send: clauses.no_send,
        no_sync: clauses.no_sync,
        no_default: clauses.no_default,
        opted_out_traits: clauses.opted_out_traits,
        marker_checks: clauses.marker_checks,
        fields,
        splices,
        has_fn_field,
        invariants,
        align: struct_align,
        align_expr: struct_align_expr,
    }))
}

/// Evaluates an `@align(expr)` attribute on a struct declaration or field.
/// Returns `(resolved_align, deferred_generic_expr, attr_node)`.
fn parse_align_attr(
    f: &mut Folder<'_>,
    env: &Env,
    attrs: NodeId,
    is_generic: bool,
) -> Result<(Option<u64>, Option<NodeId>, Option<NodeId>), Stop> {
    let tree = f.tree(env.file);
    let tokens = f.tokens(env.file);
    let align_id = f.s.common.align;
    if tree.kind(attrs) != K::Attrs {
        return Ok((None, None, None));
    }
    let mut found_attr = None;
    let mut arg_expr = None;
    let mut arg_count = 0usize;
    for attr in tree.nodes(attrs) {
        if tree.kind(attr) != K::Attr {
            continue;
        }
        let path = tree.child(attr, 0);
        let is_align = tree.kind(path) == K::Name
            && tree.token(path).is_some_and(|t| tokens.get_identifier(t) == align_id);
        if !is_align {
            continue;
        }
        found_attr = Some(attr);
        arg_count = 0;
        arg_expr = None;
        for arg in tree.nodes(attr).skip(1) {
            arg_count += 1;
            if arg_expr.is_none() {
                arg_expr = Some(arg);
            }
        }
    }
    let Some(attr) = found_attr else {
        return Ok((None, None, None));
    };
    let Some(expr) = arg_expr.filter(|_| arg_count == 1) else {
        let at = tree.span(attr).start_index();
        f.problems.push(Located {
            file: env.file,
            at,
            node: Some(attr),
            problem: Problem::BadArguments {
                what: "`@align(...)` expects a power-of-two byte count or a target preset (`.cacheline`, `.falseSharing`, `.simd`, `.page`, `.pointer`)".to_owned(),
            },
        });
        return Ok((None, None, Some(attr)));
    };
    if tree.kind(expr) == K::ImplicitMember {
        let preset_name = tree
            .tokens(expr)
            .find(|&t| tokens.get_kind(t) == Tok::Identifier)
            .map(|t| f.s.stores.identifiers().get(tokens.get_identifier(t)).to_owned());
        let spec = &f.s.build.target;
        let resolved = match preset_name.as_deref() {
            Some("cacheline" | "cacheLine") => Some((spec.cache_line_bytes() as u64).max(1).next_power_of_two()),
            Some("falseSharing") => Some((spec.false_sharing_bytes() as u64).max(1).next_power_of_two()),
            Some("simd") => Some((spec.recommended_lanes(8) as u64).max(16).next_power_of_two()),
            Some("pointer" | "word") => Some(((spec.pointer_width() / 8) as u64).max(1)),
            Some("page") => {
                if matches!(
                    spec.triple.arch,
                    dark_lang_features::cpu::CpuArch::Wasm32 | dark_lang_features::cpu::CpuArch::Wasm64
                ) {
                    Some(65536)
                } else {
                    let is_apple_arm64 = matches!(
                        spec.triple.os,
                        dark_lang_features::os::OperatingSystem::MacOS
                            | dark_lang_features::os::OperatingSystem::Darwin
                            | dark_lang_features::os::OperatingSystem::IOS
                            | dark_lang_features::os::OperatingSystem::TvOS
                            | dark_lang_features::os::OperatingSystem::WatchOS
                            | dark_lang_features::os::OperatingSystem::VisionOS
                    ) && matches!(spec.triple.arch, dark_lang_features::cpu::CpuArch::AArch64);
                    Some(if is_apple_arm64 { 16384 } else { 4096 })
                }
            }
            _ => None,
        };
        if let Some(bytes) = resolved {
            return Ok((Some(bytes), None, Some(attr)));
        }
        let at = tree.span(expr).start_index();
        let got = preset_name.unwrap_or_default();
        f.problems.push(Located {
            file: env.file,
            at,
            node: Some(expr),
            problem: Problem::BadArguments {
                what: format!(
                    "unknown `@align(.{got})` preset; expected `.cacheline`, `.falseSharing`, `.simd`, `.page`, `.pointer`, or a power-of-two integer"
                ),
            },
        });
        return Ok((None, None, Some(attr)));
    }
    let saved_generic = f.generic;
    f.generic = is_generic;
    let folded = f.fold(env, expr);
    f.generic = saved_generic;
    match folded {
        Ok(CtValue::Int(n)) => {
            if n >= 1 && n <= (1i128 << 29) && (n as u64).is_power_of_two() {
                Ok((Some(n as u64), None, Some(attr)))
            } else {
                let at = f.tree(env.file).span(expr).start_index();
                f.problems.push(Located {
                    file: env.file,
                    at,
                    node: Some(expr),
                    problem: Problem::BadArguments {
                        what: format!("`@align({n})` must be a positive power of two (at most 2^29)"),
                    },
                });
                Ok((None, None, Some(attr)))
            }
        }
        Ok(CtValue::Param { .. }) | Err(Stop::Generic) => Ok((None, Some(expr), Some(attr))),
        Err(Stop::Wait(k)) => Err(Stop::Wait(k)),
        Ok(_) | Err(Stop::Failed) => {
            let at = f.tree(env.file).span(expr).start_index();
            f.problems.push(Located {
                file: env.file,
                at,
                node: Some(expr),
                problem: Problem::BadArguments {
                    what: "`@align(...)` argument must be a compile-time integer constant".to_owned(),
                },
            });
            Ok((None, None, Some(attr)))
        }
    }
}

/// Parses `@invariant(...)` attributes on a struct declaration into atomic [`RecordInvariant`] predicates.
fn invariant_attrs(
    f: &mut Folder<'_>,
    file: FileId,
    decl: NodeId,
    fields: &[Field],
    has_splices: bool,
) -> Vec<RecordInvariant> {
    let tree = f.tree(file);
    let tokens = f.tokens(file);
    let inv_id = f.s.common.invariant;
    let ids = f.s.stores.identifiers();
    let attrs = tree.child(decl, 0);
    let mut out = Vec::new();
    if tree.kind(attrs) != K::Attrs {
        return out;
    }

    fn parse_term(
        tree: &crate::syntax::Tree,
        tokens: &crate::syntax::Tokens,
        s: &crate::session::Session,
        mut n: NodeId,
    ) -> Option<InvariantTerm> {
        let ids = s.stores.identifiers();
        let self_id = s.common.self_;
        let len_id = s.common.len_field;
        while tree.kind(n) == K::Paren {
            n = tree.child(n, 0);
        }
        match tree.kind(n) {
            K::Int => {
                let tok = tree.token(n)?;
                let v = tokens.value_store.get_int(&tokens.get_int_literal(tok)).to_i128()?;
                Some(InvariantTerm::Const(v))
            }
            K::Prefix => {
                let op_tok = tree.token(n)?;
                if ids.get(tokens.get_identifier(op_tok)) != "-" {
                    return None;
                }
                let inner = parse_term(tree, tokens, s, tree.child(n, 0))?;
                match inner {
                    InvariantTerm::Const(v) => Some(InvariantTerm::Const(v.checked_neg()?)),
                    _ => None,
                }
            }
            K::Member => {
                let base = tree.child(n, 0);
                let field = tree.child(n, 1);
                if tree.kind(base) == K::Name
                    && tree.kind(field) == K::Name
                    && tree.token(base).is_some_and(|t| tokens.get_identifier(t) == self_id)
                {
                    let fid = tokens.get_identifier(tree.token(field)?);
                    return Some(InvariantTerm::Field(fid));
                }
                None
            }
            K::Call => {
                // `self.<field>.len()` (0 arguments)
                if tree.nodes(n).count() != 1 {
                    return None;
                }
                let callee = tree.child(n, 0);
                if tree.kind(callee) != K::Member {
                    return None;
                }
                let method = tree.child(callee, 1);
                if tree.kind(method) != K::Name
                    || !tree.token(method).is_some_and(|t| tokens.get_identifier(t) == len_id)
                {
                    return None;
                }
                match parse_term(tree, tokens, s, tree.child(callee, 0))? {
                    InvariantTerm::Field(fid) => Some(InvariantTerm::FieldLen(fid)),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn collect_predicates(
        tree: &crate::syntax::Tree,
        tokens: &crate::syntax::Tokens,
        s: &crate::session::Session,
        mut n: NodeId,
        out: &mut Vec<(NodeId, RecordInvariant)>,
    ) -> bool {
        let ids = s.stores.identifiers();
        while tree.kind(n) == K::Paren {
            n = tree.child(n, 0);
        }
        if tree.kind(n) != K::Binary {
            return false;
        }
        let Some(op_tok) = tree.token(n) else { return false };
        let op = ids.get(tokens.get_identifier(op_tok));
        if op == "&&" {
            return collect_predicates(tree, tokens, s, tree.child(n, 0), out)
                && collect_predicates(tree, tokens, s, tree.child(n, 1), out);
        }
        let cmp = match op {
            "==" => InvariantCmp::Eq,
            "!=" => InvariantCmp::Ne,
            "<" => InvariantCmp::Lt,
            "<=" => InvariantCmp::Le,
            ">" => InvariantCmp::Gt,
            ">=" => InvariantCmp::Ge,
            _ => return false,
        };
        let Some(lhs) = parse_term(tree, tokens, s, tree.child(n, 0)) else {
            return false;
        };
        let Some(rhs) = parse_term(tree, tokens, s, tree.child(n, 1)) else {
            return false;
        };
        out.push((n, RecordInvariant { lhs, cmp, rhs }));
        true
    }

    let mut bad: Vec<(NodeId, String)> = Vec::new();
    for attr in tree.nodes(attrs) {
        if tree.kind(attr) != K::Attr {
            continue;
        }
        let path = tree.child(attr, 0);
        let is_inv = tree.kind(path) == K::Name
            && tree.token(path).is_some_and(|t| tokens.get_identifier(t) == inv_id);
        if !is_inv {
            continue;
        }
        let mut any_arg = false;
        for arg in tree.nodes(attr).skip(1) {
            any_arg = true;
            let mut parsed = Vec::new();
            if !collect_predicates(tree, tokens, f.s, arg, &mut parsed) {
                bad.push((
                    arg,
                    "@invariant expects comparisons over `self.<field>`, `self.<field>.len()`, and integer constants (joined with `&&`)".to_owned(),
                ));
                continue;
            }
            for (at_node, inv) in parsed {
                let mut ok = true;
                if !has_splices {
                    for term in [&inv.lhs, &inv.rhs] {
                        if let InvariantTerm::Field(fid) | InvariantTerm::FieldLen(fid) = term
                            && !fields.iter().any(|fl| !fl.compile_time && fl.name == *fid)
                        {
                            bad.push((
                                at_node,
                                format!("@invariant references unknown field `{}`", ids.get(*fid)),
                            ));
                            ok = false;
                        }
                    }
                }
                if ok {
                    out.push(inv);
                }
            }
        }
        if !any_arg {
            bad.push((attr, "@invariant requires a boolean predicate argument".to_owned()));
        }
    }
    for (at_node, what) in bad {
        let at = tree.span(at_node).start_index();
        f.problems.push(Located { file, at, node: Some(at_node), problem: Problem::BadArguments { what } });
    }
    out
}

fn field_visibility(
    tree: &crate::syntax::Tree,
    tokens: &crate::syntax::Tokens,
    attrs: NodeId,
    private_id: IdentifierId,
    file_id: IdentifierId,
) -> crate::comptime::value::CtVisibility {
    use crate::comptime::value::CtVisibility;
    if tree.kind(attrs) != K::Attrs {
        return CtVisibility::Public;
    }
    for attr in tree.nodes(attrs).filter(|&a| tree.kind(a) == K::Attr) {
        let mut parts = tree.nodes(attr);
        let Some(path) = parts.next() else { continue };
        let Some(tok) = tree.token(path) else { continue };
        if tokens.get_kind(tok) != Tok::Identifier || tokens.get_identifier(tok) != private_id {
            continue;
        }
        if let Some(arg) = parts.next()
            && let Some(atok) = tree.token(arg)
            && tokens.get_kind(atok) == Tok::Identifier
            && tokens.get_identifier(atok) == file_id
        {
            return CtVisibility::File;
        }
        return CtVisibility::Package;
    }
    CtVisibility::Public
}

/// What an enum's values are when they aren't its tags.
#[derive(PartialEq, Eq)]
enum Backing {
    Str,
    Char,
    Bool,
    Struct,
}

impl Backing {
    /// Whether a folded constant is a value of this kind.
    fn takes(&self, value: &CtValue) -> bool {
        match self {
            Backing::Str => matches!(value, CtValue::Bytes(_)),
            Backing::Bool => matches!(value, CtValue::Bool(_)),
            Backing::Char | Backing::Struct => matches!(value, CtValue::Record(_)),
        }
    }
}

fn backing_kind(s: &crate::session::Session, ty: TypeId) -> Backing {
    match s.types.get(ty) {
        Type::Mask { .. } => Backing::Bool,
        Type::Nominal { entity, .. } if Some(*entity) == s.well_known.char_type => Backing::Char,
        Type::Nominal { entity, .. } if s.entities.get(*entity).name.is_some_and(|n| s.stores.identifiers().get(n) == "str") => {
            Backing::Str
        }
        _ => Backing::Struct,
    }
}

/// Whether the type after `enum:` is the tag's own (an integer), rather than what the variants' values are.
fn is_tag_type(s: &crate::session::Session, ty: TypeId) -> bool {
    matches!(s.types.get(ty), Type::Int { .. } | Type::Index { .. } | Type::Error)
}

/// The integer type of the tags of the enum `h`: the one written (`enum: u8`), else the smallest of 8, 16, 32 and 64
/// bits that holds every tag, signed when one is negative.
pub fn enum_tag_type(s: &crate::session::Session, h: &EnumHeader) -> TypeId {
    if let Some(written) = h.tag {
        return written;
    }
    let last = h.variants.len().saturating_sub(1) as i128;
    let largest = h.variants.iter().map(|v| v.tag).max().unwrap_or(0).max(last);
    let smallest = h.variants.iter().map(|v| v.tag).min().unwrap_or(0).min(0);
    let signed = smallest < 0;
    let fits = |bits: u32| {
        if signed {
            let half = 1i128 << (bits - 1);
            smallest >= -half && largest < half
        } else {
            largest < 1i128 << bits
        }
    };
    let bits = [8u16, 16, 32].into_iter().find(|&b| fits(u32::from(b))).unwrap_or(64);
    s.types.intern(Type::Int { bits, lanes: 1, signed, scalable: false })
}

/// `@repr(c)` / `enum($T: type): u8, ~Copy { variants }`: its parameters, reprs, tag type, variant and variants with payload types.
fn enumeration(f: &mut Folder<'_>, e: EntityId, mut env: Env, decl: NodeId, en: NodeId) -> Result<Header, Stop> {
    let (params, variant) = generic_params(f, e, &mut env, en)?;
    let repr = repr_attrs(f, env.file, decl);
    let supers_node = f.tree(env.file).child(en, 2);
    let clauses = parse_type_clauses(f, &env, decl, supers_node, true)?;
    let copy = clauses.copy;
    let no_copy = clauses.no_copy;
    let pinned = clauses.pinned;
    let tag = clauses.tag;
    let tree = f.tree(env.file);
    let c = &f.s.common;
    let tokens = f.tokens(env.file);
    let mut variants = Vec::new();
    let mut next = 0i128;
    for v in tree.nodes(en).skip(3).filter(|&v| tree.kind(v) == K::Variant) {
        // (attrs | None, name, payload `Tuple` | None, value | None)
        let name = tree.child(v, 1);
        if tree.kind(name) != K::Name {
            continue;
        }
        let mut payload = Vec::new();
        let tuple = tree.child(v, 2);
        if tree.kind(tuple) == K::Tuple {
            for elem in tree.nodes(tuple) {
                let ty = if tree.kind(elem) == K::TupleField { tree.child(elem, 1) } else { elem };
                payload.push(f.ty_or_error(&env, ty)?);
            }
        }
        let written = Some(tree.child(v, 3)).filter(|&d| tree.kind(d) != K::None);
        let name = f.ident(env.file, name).0;
        let variant = f.s.stores.identifiers().get(name).to_owned();
        let report = |f: &mut Folder<'_>, node: NodeId, problem: Problem| {
            let at = f.tree(env.file).span(node).start_index();
            f.problems.push(Located { file: env.file, at, node: Some(node), problem });
        };
        let (tag, explicit, raw) = match clauses.raw {
            // the tag is the value
            None => {
                let value = match written {
                    Some(d) => match f.fold_or_vm(&env, d) {
                        Ok(CtValue::Int(i)) => Some(i),
                        Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                        // `b = .a`: another name for a variant (section 39), not read here
                        _ if tree.kind(d) == K::ImplicitMember => None,
                        _ => {
                            let ty = tag.map_or_else(|| "integer".to_owned(), |t| crate::types::display::name(f.s, t));
                            report(f, d, Problem::EnumValueType { variant: variant.clone(), ty });
                            None
                        }
                    },
                    None => None,
                };
                (value.unwrap_or(next), value.is_some(), None)
            }
            // the values are of another type: a `char` or a `bool` is still its own tag, anything else is numbered by place
            Some(backing) => {
                if !payload.is_empty() {
                    report(f, v, Problem::EnumValuePayload(variant.clone()));
                }
                let kind = backing_kind(f.s, backing);
                let value = match written {
                    Some(d) => match f.fold_expected_or_vm(&env, d, Some(backing)) {
                        Ok(value) if kind.takes(&value) => Some(value),
                        Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                        _ => {
                            let ty = crate::types::display::name(f.s, backing);
                            report(f, d, Problem::EnumValueType { variant: variant.clone(), ty });
                            None
                        }
                    },
                    None if kind == Backing::Str => Some(CtValue::Bytes(variant.as_bytes().into())),
                    None => {
                        report(f, v, Problem::EnumValueNeeded(variant.clone()));
                        None
                    }
                };
                let place = variants.len() as i128;
                let (tag, explicit) = match (&kind, &value) {
                    (Backing::Char, Some(CtValue::Record(fields))) => match fields.first() {
                        Some((_, CtValue::Int(code))) => (*code, true),
                        _ => (place, false),
                    },
                    (Backing::Bool, Some(CtValue::Bool(b))) => (i128::from(*b), true),
                    _ => (place, false),
                };
                (tag, explicit, value)
            }
        };
        // one value, one variant (`from` needs one answer)
        let repeats = variants.iter().find(|first: &&Variant| match (&raw, &first.raw) {
            (Some(value), Some(other)) => value == other,
            (None, None) => clauses.raw.is_none() && first.tag == tag && written.is_none_or(|d| tree.kind(d) != K::ImplicitMember),
            _ => false,
        });
        if let Some(first) = repeats {
            let first = f.s.stores.identifiers().get(first.name).to_owned();
            report(f, written.unwrap_or(v), Problem::EnumValueTwice { variant, first });
        }
        next = tag + 1;
        variants.push(Variant {
            name,
            payload,
            tag,
            explicit,
            raw,
            binding: tree.compiler_binding(tokens, tree.child(v, 0), c.compiler),
        });
    }
    if let Some(backing) = clauses.raw
        && repr.contains(&f.s.stores.identifiers().intern("open"))
    {
        let ty = crate::types::display::name(f.s, backing);
        let at = f.tree(env.file).span(decl).start_index();
        f.problems.push(Located { file: env.file, at, node: Some(decl), problem: Problem::EnumOpenValue(ty) });
    }
    if copy && !no_copy {
        let mut seen = smallvec::SmallVec::<[EntityId; 8]>::new();
        seen.push(e);
        let mut any_pinned = pinned;
        if !any_pinned {
            'outer: for v in &variants {
                for &pt in &v.payload {
                    if is_pinned_folding(f, pt, &mut seen)? {
                        any_pinned = true;
                        break 'outer;
                    }
                }
            }
        }
        if any_pinned {
            let name = f
                .s
                .entities
                .get(e)
                .name
                .map(|n| f.s.stores.identifiers().get(n).to_owned())
                .unwrap_or_else(|| "type".to_owned());
            let at_node = clauses.copy_node.unwrap_or(decl);
            let at = tree.span(at_node).start_index();
            f.problems.push(Located { file: env.file, at, node: Some(at_node), problem: Problem::PinnedCopyConflict(name) });
        } else {
            let name = f
                .s
                .entities
                .get(e)
                .name
                .map(|n| f.s.stores.identifiers().get(n).to_owned())
                .unwrap_or_else(|| "type".to_owned());
            'copy_check: for v in &variants {
                for &pt in &v.payload {
                    if !matches!(f.s.types.get(pt), Type::Param { .. } | Type::Error)
                        && !is_copy_folding(f, pt, &mut seen)?
                    {
                        let vname = f.s.stores.identifiers().get(v.name).to_owned();
                        let at_node = clauses.copy_node.unwrap_or(decl);
                        let at = f.tree(env.file).span(at_node).start_index();
                        use dark_lang_diagnostics::annotated_string::AnnotatedString;
                        f.problems.push(Located {
                            file: env.file,
                            at,
                            node: Some(at_node),
                            problem: Problem::InvalidCopyDecl {
                                message: AnnotatedString::builder()
                                    .syntax(|s| s.ty(name.as_str()))
                                    .text(" cannot be ")
                                    .syntax(|s| s.ty("Copy"))
                                    .text(" because variant ")
                                    .identifier(vname.as_str())
                                    .text(" has a non-")
                                    .syntax(|s| s.ty("Copy"))
                                    .text(" payload")
                                    .build(),
                                found_label: AnnotatedString::builder()
                                    .text("variant ")
                                    .identifier(vname.as_str())
                                    .text(" prevents ")
                                    .syntax(|s| s.ty("Copy"))
                                    .build(),
                                help: AnnotatedString::builder()
                                    .text("remove ")
                                    .syntax(|s| s.punct(": ").ty("Copy"))
                                    .text(" from ")
                                    .syntax(|s| s.ty(name.as_str()))
                                    .build(),
                                note: None,
                                fix: None,
                            },
                        });
                        break 'copy_check;
                    }
                }
            }
        }
    }
    if let Some(drop_node) = tree.attr_node(f.tokens(env.file), tree.child(decl, 0), f.s.common.drop) {
        let name = f
            .s
            .entities
            .get(e)
            .name
            .map(|n| f.s.stores.identifiers().get(n).to_owned())
            .unwrap_or_else(|| "type".to_owned());
        push_drop_on_type_error(f, env.file, drop_node, &name);
    }
    Ok(Header::Enum(EnumHeader {
        params,
        repr,
        tag,
        raw: clauses.raw,
        variant,
        copy,
        no_copy,
        pinned,
        no_send: clauses.no_send,
        no_sync: clauses.no_sync,
        no_default: clauses.no_default,
        opted_out_traits: clauses.opted_out_traits,
        marker_checks: clauses.marker_checks,
        variants,
    }))
}

/// Emits a rich `E337` diagnostic when `@drop` / `@drop(.explicit)` is placed directly on a `struct` or `enum`.
fn push_drop_on_type_error(f: &mut Folder<'_>, file: FileId, drop_node: NodeId, name: &str) {
    use dark_lang_diagnostics::annotated_string::AnnotatedString;
    let tree = f.tree(file);
    let at = tree.span(drop_node).start_index();
    let message = AnnotatedString::builder()
        .syntax(|s| s.attr("@drop"))
        .text(" must be placed on a ")
        .syntax(|s| s.keyword("move").plain(" ").value("self"))
        .text(" method inside ")
        .syntax(|s| s.keyword("extend").plain(" ").ty(name))
        .text(", not on the type declaration")
        .build();
    let found_label = AnnotatedString::builder()
        .syntax(|s| s.attr("@drop"))
        .text(" is not allowed on a type declaration")
        .build();
    let help = AnnotatedString::builder()
        .text("move ")
        .syntax(|s| s.attr("@drop").punct("(").keyword(".explicit").punct(")"))
        .text(" onto the consuming method(s) in ")
        .syntax(|s| s.keyword("extend").plain(" ").ty(name))
        .text(", e.g. ")
        .syntax(|s| {
            s.attr("@drop")
                .punct("(")
                .keyword(".explicit")
                .punct(") ")
                .global("close")
                .punct(" :: ")
                .keyword("fn")
                .punct("(")
                .keyword("move")
                .plain(" ")
                .value("self")
                .punct(")")
        })
        .build();
    f.problems.push(Located {
        file,
        at,
        node: Some(drop_node),
        problem: Problem::InvalidDropAttr { message, found_label, help, note: None, fix: None },
    });
}

/// Formats `@drop` or `@drop(.explicit)` as a syntax-highlighted [`AnnotatedString`].
fn styled_drop_attr(is_explicit: bool) -> dark_lang_diagnostics::annotated_string::AnnotatedString {
    use dark_lang_diagnostics::annotated_string::AnnotatedString;
    if is_explicit {
        AnnotatedString::builder()
            .syntax(|s| s.attr("@drop").punct("(").keyword(".explicit").punct(")"))
            .build()
    } else {
        AnnotatedString::builder().syntax(|s| s.attr("@drop")).build()
    }
}

/// Validates `@drop` / `@drop(.explicit, msg?)` on a function declaration and returns its parsed [`DropAttr`].
fn validate_drop_attr(
    f: &mut Folder<'_>,
    e: EntityId,
    env: &Env,
    attrs: NodeId,
    params: &[Param],
    result: Option<TypeId>,
) -> Result<DropAttr, Stop> {
    use dark_lang_diagnostics::annotated_string::AnnotatedString;
    let tree = f.tree(env.file);
    let tokens = f.tokens(env.file);
    let Some(drop_node) = tree.attr_node(tokens, attrs, f.s.common.drop) else {
        return Ok(DropAttr::None);
    };
    let at = tree.span(drop_node).start_index();
    let push_err = |f: &mut Folder<'_>,
                    node: NodeId,
                    message: AnnotatedString,
                    found_label: AnnotatedString,
                    help: AnnotatedString,
                    note: Option<(dark_lang_common::lexer::token_buffer::TokenIndex, Option<NodeId>, AnnotatedString)>,
                    fix: Option<dark_lang_diagnostics::basic::Fix>| {
        let nat = f.tree(env.file).span(node).start_index();
        f.problems.push(Located {
            file: env.file,
            at: nat,
            node: Some(node),
            problem: Problem::InvalidDropAttr { message, found_label, help, note, fix },
        });
    };

    let arg_count = tree.nodes(drop_node).count().saturating_sub(1);
    let drop_attr = if arg_count == 0 {
        DropAttr::Auto
    } else if let Some(msg) = parse_explicit_drop_attr(f.s, env.file, attrs) {
        DropAttr::Explicit(msg)
    } else {
        push_err(
            f,
            drop_node,
            AnnotatedString::builder()
                .text("invalid ")
                .syntax(|s| s.attr("@drop").punct("(...)"))
                .text(" argument; expected ")
                .extend(styled_drop_attr(false))
                .text(" or ")
                .syntax(|s| s.attr("@drop").punct("(").keyword(".explicit").punct(", ").string("\"...\"").punct(")"))
                .build(),
            AnnotatedString::builder().text("unrecognized argument to ").syntax(|s| s.attr("@drop")).build(),
            AnnotatedString::builder()
                .text("use ")
                .extend(styled_drop_attr(false))
                .text(" for an automatic destructor, or ")
                .extend(styled_drop_attr(true))
                .text(" for an explicit linear consumer")
                .build(),
            None,
            None,
        );
        return Ok(DropAttr::None);
    };

    let is_explicit = matches!(drop_attr, DropAttr::Explicit(_));
    let attr_styled = styled_drop_attr(is_explicit);

    // 1. Must be a method inside `extend T` for a nominal type `T`.
    let entity = *f.s.entities.get(e);
    let Some(ext_e) = entity.owner else {
        push_err(
            f,
            drop_node,
            AnnotatedString::builder()
                .extend(attr_styled.clone())
                .text(" can only be placed on a method inside ")
                .syntax(|s| s.keyword("extend").plain(" ").ty("T"))
                .build(),
            AnnotatedString::builder()
                .extend(attr_styled.clone())
                .text(" is not inside an ")
                .syntax(|s| s.keyword("extend"))
                .text(" block")
                .build(),
            AnnotatedString::builder()
                .text("move this function into an ")
                .syntax(|s| s.keyword("extend").plain(" ").ty("T").punct(" { ... }"))
                .text(" block in ")
                .syntax(|s| s.ty("T"))
                .text("'s defining file")
                .build(),
            None,
            None,
        );
        return Ok(DropAttr::None);
    };
    let target_e = match f.header(ext_e)? {
        Header::Extension { target, .. } => match f.s.types.get(*target) {
            Type::Nominal { entity: te, .. } => *te,
            _ => {
                push_err(
                    f,
                    drop_node,
                    AnnotatedString::builder()
                        .extend(attr_styled.clone())
                        .text(" can only be declared on a nominal ")
                        .syntax(|s| s.keyword("struct"))
                        .text(" or ")
                        .syntax(|s| s.keyword("enum"))
                        .text(" type")
                        .build(),
                    AnnotatedString::builder().text("target is not a nominal struct or enum").build(),
                    AnnotatedString::builder()
                        .text("place ")
                        .extend(attr_styled.clone())
                        .text(" on an extension of a ")
                        .syntax(|s| s.keyword("struct"))
                        .text(" or ")
                        .syntax(|s| s.keyword("enum"))
                        .build(),
                    None,
                    None,
                );
                return Ok(DropAttr::None);
            }
        },
        _ => return Ok(DropAttr::None),
    };
    let target_ent = *f.s.entities.get(target_e);
    let target_name = target_ent
        .name
        .map(|n| f.s.stores.identifiers().get(n).to_owned())
        .unwrap_or_else(|| "type".to_owned());

    // 2. Must be in `T`'s defining file.
    if target_ent.file != env.file {
        push_err(
            f,
            drop_node,
            AnnotatedString::builder()
                .extend(attr_styled.clone())
                .text(" for ")
                .syntax(|s| s.ty(target_name.as_str()))
                .text(" must be declared in ")
                .syntax(|s| s.ty(target_name.as_str()))
                .text("'s defining file")
                .build(),
            AnnotatedString::builder()
                .syntax(|s| s.ty(target_name.as_str()))
                .text(" is defined in another file")
                .build(),
            AnnotatedString::builder()
                .text("move this ")
                .extend(attr_styled.clone())
                .text(" method into the file that defines ")
                .syntax(|s| s.ty(target_name.as_str()))
                .build(),
            None,
            None,
        );
        return Ok(DropAttr::None);
    }

    // 3. First parameter must be `move self` (with an automatic fix-it when `self` has a different/missing mode!).
    let has_move_self = params
        .first()
        .is_some_and(|p| p.mode == Mode::Move && p.name == f.s.common.self_);
    if !has_move_self {
        let mut fix = None;
        let mut err_node = drop_node;
        let func_node = tree.child(entity.node, 3);
        if tree.kind(func_node) == K::Fn
            && let Some(p0) = tree.nodes(tree.child(func_node, 1)).find(|&p| tree.kind(p) == K::Param)
            && params.first().is_some_and(|p| p.name == f.s.common.self_)
        {
            err_node = p0;
            let mode_node = tree.child(p0, 1);
            let name_node = tree.child(p0, 2);
            if tree.kind(mode_node) != K::None
                && let Some(mtok) = tree.token(mode_node)
            {
                fix = Some(crate::report::replace(
                    tokens,
                    mtok,
                    "move",
                    "change receiver to `move self`".to_owned(),
                ));
            } else if let Some(ntok) = tree.token(name_node) {
                fix = Some(crate::report::insert_before(
                    tokens,
                    ntok,
                    "move ",
                    "add `move` to `self`".to_owned(),
                ));
            }
        }
        push_err(
            f,
            err_node,
            AnnotatedString::builder()
                .extend(attr_styled.clone())
                .text(" method must take ")
                .syntax(|s| s.keyword("move").plain(" ").value("self"))
                .text(" as its first parameter")
                .build(),
            AnnotatedString::builder()
                .text("expected ")
                .expected("move self")
                .build(),
            AnnotatedString::builder()
                .text("change the receiver parameter to ")
                .syntax(|s| s.keyword("move").plain(" ").value("self"))
                .build(),
            (err_node != drop_node).then(|| {
                (
                    at,
                    Some(drop_node),
                    AnnotatedString::builder()
                        .extend(attr_styled.clone())
                        .text(" declared here")
                        .build(),
                )
            }),
            fix,
        );
        return Ok(DropAttr::None);
    }

    // 4. Automatic `@drop` must take only `move self` and return `()`.
    if matches!(drop_attr, DropAttr::Auto) {
        if params.len() != 1 {
            push_err(
                f,
                drop_node,
                AnnotatedString::builder()
                    .text("automatic ")
                    .extend(styled_drop_attr(false))
                    .text(" destructor cannot take extra parameters beyond ")
                    .syntax(|s| s.keyword("move").plain(" ").value("self"))
                    .build(),
                AnnotatedString::builder().text("extra parameters not allowed on automatic ").syntax(|s| s.attr("@drop")).build(),
                AnnotatedString::builder()
                    .text("use ")
                    .extend(styled_drop_attr(true))
                    .text(" if cleanup requires extra arguments (e.g. ")
                    .syntax(|s| s.keyword("inout").plain(" ").value("alloc"))
                    .text(")")
                    .build(),
                None,
                None,
            );
            return Ok(DropAttr::None);
        }
        if result.is_some_and(|r| r != f.s.types.unit() && r != f.s.types.error()) {
            push_err(
                f,
                drop_node,
                AnnotatedString::builder()
                    .text("automatic ")
                    .extend(styled_drop_attr(false))
                    .text(" destructor must return ")
                    .syntax(|s| s.ty("()"))
                    .build(),
                AnnotatedString::builder().text("non-unit return type on automatic ").syntax(|s| s.attr("@drop")).build(),
                AnnotatedString::builder()
                    .text("remove the return type, or use ")
                    .extend(styled_drop_attr(true))
                    .text(" if cleanup returns a value")
                    .build(),
                None,
                None,
            );
            return Ok(DropAttr::None);
        }
    }

    // 5. Target type cannot explicitly assert `: Copy`.
    let is_target_copy = match f.header(target_e)? {
        Header::Record(h) => h.copy,
        Header::Enum(h) => h.copy,
        _ => false,
    };
    if is_target_copy {
        let copy_note = find_copy_clause_node(f.s, target_ent.file, target_ent.node).map(|cn| {
            (
                f.tree(target_ent.file).span(cn).start_index(),
                Some(cn),
                AnnotatedString::builder()
                    .syntax(|s| s.ty(target_name.as_str()))
                    .text(" asserts ")
                    .syntax(|s| s.ty("Copy"))
                    .text(" here")
                    .build(),
            )
        });
        push_err(
            f,
            drop_node,
            AnnotatedString::builder()
                .syntax(|s| s.ty("Copy"))
                .text(" type ")
                .syntax(|s| s.ty(target_name.as_str()))
                .text(" cannot declare ")
                .extend(attr_styled.clone())
                .build(),
            AnnotatedString::builder()
                .text("conflicts with ")
                .syntax(|s| s.ty("Copy"))
                .text(" on ")
                .syntax(|s| s.ty(target_name.as_str()))
                .build(),
            AnnotatedString::builder()
                .text("remove ")
                .syntax(|s| s.punct(": ").ty("Copy"))
                .text(" from ")
                .syntax(|s| s.ty(target_name.as_str()))
                .text(" or remove ")
                .extend(attr_styled.clone())
                .build(),
            copy_note,
            None,
        );
        return Ok(DropAttr::None);
    }

    // 6. Check conflicts across extensions of `target_e` in this file:
    //    - cannot have both `@drop` and `@drop(.explicit)`
    //    - cannot have multiple automatic `@drop` destructors
    if let Some(scope) = f.s.sources.get(env.file).scope.get() {
        let mut first_auto: Option<(EntityId, NodeId)> = None;
        let mut first_explicit: Option<NodeId> = None;
        let mut has_auto = false;
        let mut has_explicit = false;
        let exts: SmallVec<[(EntityId, SmallVec<[EntityId; 4]>); 4]> = scope
            .extensions()
            .iter()
            .map(|(ext, members)| (*ext, members.iter().map(|&(_, m)| m).collect()))
            .collect();
        for (other_ext, members) in exts {
            let any_drop = members.iter().any(|&m| {
                let ent = f.s.entities.get(m);
                let mt = f.tree(ent.file);
                mt.attr_node(f.tokens(ent.file), mt.child(ent.node, 0), f.s.common.drop).is_some()
            });
            if !any_drop {
                continue;
            }
            let Header::Extension { target, .. } = f.header(other_ext)? else {
                continue;
            };
            if !matches!(f.s.types.get(*target), Type::Nominal { entity: te, .. } if *te == target_e) {
                continue;
            }
            for m in members {
                let ent = f.s.entities.get(m);
                let mt = f.tree(ent.file);
                let mattrs = mt.child(ent.node, 0);
                let Some(m_drop) = mt.attr_node(f.tokens(ent.file), mattrs, f.s.common.drop) else {
                    continue;
                };
                if parse_explicit_drop_attr(f.s, ent.file, mattrs).is_some() {
                    has_explicit = true;
                    if first_explicit.is_none() {
                        first_explicit = Some(m_drop);
                    }
                } else if mt.nodes(m_drop).count() <= 1 {
                    has_auto = true;
                    if first_auto.is_none() {
                        first_auto = Some((m, m_drop));
                    }
                }
            }
        }
        if has_auto && has_explicit {
            let other_note = if is_explicit {
                first_auto.map(|(_, nd)| {
                    (
                        tree.span(nd).start_index(),
                        Some(nd),
                        AnnotatedString::builder()
                            .text("automatic ")
                            .extend(styled_drop_attr(false))
                            .text(" declared here")
                            .build(),
                    )
                })
            } else {
                first_explicit.map(|nd| {
                    (
                        tree.span(nd).start_index(),
                        Some(nd),
                        AnnotatedString::builder()
                            .text("explicit ")
                            .extend(styled_drop_attr(true))
                            .text(" declared here")
                            .build(),
                    )
                })
            };
            push_err(
                f,
                drop_node,
                AnnotatedString::builder()
                    .text("type ")
                    .syntax(|s| s.ty(target_name.as_str()))
                    .text(" cannot have both ")
                    .extend(styled_drop_attr(false))
                    .text(" and ")
                    .extend(styled_drop_attr(true))
                    .build(),
                AnnotatedString::builder()
                    .text("conflicts with the other drop mode on ")
                    .syntax(|s| s.ty(target_name.as_str()))
                    .build(),
                AnnotatedString::builder()
                    .text("use either automatic ")
                    .extend(styled_drop_attr(false))
                    .text(" or explicit ")
                    .extend(styled_drop_attr(true))
                    .text(" methods, not both")
                    .build(),
                other_note,
                None,
            );
            return Ok(DropAttr::None);
        }
        if matches!(drop_attr, DropAttr::Auto)
            && let Some((first_e, first_nd)) = first_auto
            && first_e != e
        {
            push_err(
                f,
                drop_node,
                AnnotatedString::builder()
                    .text("type ")
                    .syntax(|s| s.ty(target_name.as_str()))
                    .text(" cannot have multiple automatic ")
                    .extend(styled_drop_attr(false))
                    .text(" destructors")
                    .build(),
                AnnotatedString::builder()
                    .text("duplicate ")
                    .extend(styled_drop_attr(false))
                    .text(" destructor")
                    .build(),
                AnnotatedString::builder()
                    .text("keep a single ")
                    .extend(styled_drop_attr(false))
                    .text(" destructor, or use ")
                    .extend(styled_drop_attr(true))
                    .text(" for multiple consuming methods")
                    .build(),
                Some((
                    tree.span(first_nd).start_index(),
                    Some(first_nd),
                    AnnotatedString::builder()
                        .text("first ")
                        .extend(styled_drop_attr(false))
                        .text(" destructor declared here")
                        .build(),
                )),
                None,
            );
            return Ok(DropAttr::None);
        }
    }

    Ok(drop_attr)
}

/// Parses `@drop(.explicit)` or `@drop(.explicit, "message")` (including named `message = "..."`)
/// from an attribute list `attrs`. Returns `None` if absent or if `@drop` is not `.explicit`.
pub fn parse_explicit_drop_attr(
    s: &crate::session::Session,
    file: FileId,
    attrs: NodeId,
) -> Option<Option<String>> {
    let tree = s.sources.tree(file);
    let tokens = s.sources.lexed(file);
    let attr = tree.attr_node(tokens, attrs, s.common.drop)?;
    let mut args = tree.nodes(attr).skip(1);
    let first = args.next()?;
    let is_explicit = match tree.kind(first) {
        K::Name => tree.token(first).is_some_and(|tok| {
            matches!(tokens.get_kind(tok), Tok::Identifier | Tok::RawIdentifier)
                && tokens.get_identifier(tok) == s.common.explicit
        }),
        K::ImplicitMember => tree
            .tokens(first)
            .find(|&tok| matches!(tokens.get_kind(tok), Tok::Identifier | Tok::RawIdentifier))
            .is_some_and(|tok| tokens.get_identifier(tok) == s.common.explicit),
        _ => false,
    };
    if !is_explicit {
        return None;
    }
    let msg = args.next().and_then(|arg| {
        let val = if tree.kind(arg) == K::NamedArg { tree.child(arg, 1) } else { arg };
        if tree.kind(val) == K::Str {
            let tok = tree.token(val)?;
            if tokens.get_kind(tok) == Tok::StringLiteral {
                return Some(s.stores.string_literals().get(tokens.get_string_literal(tok)).to_owned());
            }
        }
        None
    });
    Some(msg)
}

/// Fast check for whether nominal type `entity` declares any `@drop` or `@drop(.explicit)` method
/// inside an `extend` block in its defining file. Uses `Scope::drop_members` (O(1) empty bailout for
/// >95% of files) and works even before extension headers are folded.
pub fn entity_has_any_drop(s: &crate::session::Session, entity: EntityId) -> bool {
    let ent = s.entities.get(entity);
    let Some(scope) = s.sources.get(ent.file).scope.get() else {
        return false;
    };
    let drops = scope.drop_members();
    if drops.is_empty() {
        return false;
    }
    let mut last_ext: Option<EntityId> = None;
    for &(ext, _, _, _) in drops {
        if last_ext == Some(ext) {
            continue;
        }
        last_ext = Some(ext);
        if let Some(Header::Extension { target, .. }) = s.entities.header(ext) {
            if matches!(s.types.get(*target), Type::Nominal { entity: te, .. } if *te == entity) {
                return true;
            }
            continue;
        }
        // Fallback when `ext`'s header hasn't been folded yet: match CST target name (child 0 of `K::Extend`).
        if let Some(ent_name) = ent.name {
            let ext_ent = s.entities.get(ext);
            let tree = s.sources.tree(ext_ent.file);
            let tokens = s.sources.lexed(ext_ent.file);
            let mut target_node = tree.child(ext_ent.node, 0);
            if tree.kind(target_node) == K::Call {
                target_node = tree.child(target_node, 0);
            }
            if tree.kind(target_node) == K::Name
                && let Some(tok) = tree.token(target_node)
                && tokens.get_identifier(tok) == ent_name
            {
                return true;
            }
        }
    }
    false
}

/// True if `ty` is structurally trivially copyable (`Copy`): primitives, pointers, slices, `str`,
/// tuples/arrays of copy types, and structs/enums without `: ~Copy`, `: ~Move`, `@drop`, `inout`
/// fields, or non-`Copy` owned fields. Lock-free cached per closed `TypeId`.
#[inline]
pub fn is_copy(s: &crate::session::Session, ty: TypeId) -> bool {
    if let Some(v) = s.types.cached_prop(ty, crate::types::ty::PROP_COPY) {
        return v;
    }
    let mut seen = smallvec::SmallVec::<[EntityId; 8]>::new();
    let mut cacheable = !s.types.has_param(ty);
    let res = is_copy_inner(s, ty, &mut seen, &[], &mut cacheable);
    if cacheable {
        s.types.set_prop(ty, crate::types::ty::PROP_COPY, res);
    }
    res
}

/// Like [`is_copy`], also treating any generic `Type::Param` listed in `copy_params` (e.g. from
/// `where Copy(T)` or `where T.Info.flags.copy`) as copyable.
#[inline]
pub fn is_copy_with_bounds(
    s: &crate::session::Session,
    ty: TypeId,
    copy_params: &[(EntityId, u16)],
) -> bool {
    if copy_params.is_empty() || !s.types.has_param(ty) {
        return is_copy(s, ty);
    }
    let mut seen = smallvec::SmallVec::<[EntityId; 8]>::new();
    let mut cacheable = false;
    is_copy_inner(s, ty, &mut seen, copy_params, &mut cacheable)
}

/// True if `ty` explicitly opted out of `Copy` via `: ~Copy` (directly or transitively through an
/// owned field, variant payload, tuple element, or array element), or holds an `inout` field.
#[inline]
pub fn has_explicit_no_copy(s: &crate::session::Session, ty: TypeId) -> bool {
    if let Some(v) = s.types.cached_prop(ty, crate::types::ty::PROP_NO_COPY) {
        return v;
    }
    let mut seen = smallvec::SmallVec::<[EntityId; 8]>::new();
    let mut cacheable = !s.types.has_param(ty);
    let res = has_explicit_no_copy_inner(s, ty, &mut seen, &mut cacheable);
    if cacheable {
        s.types.set_prop(ty, crate::types::ty::PROP_NO_COPY, res);
    }
    res
}

fn has_explicit_no_copy_inner(
    s: &crate::session::Session,
    ty: TypeId,
    seen: &mut smallvec::SmallVec<[EntityId; 8]>,
    cacheable: &mut bool,
) -> bool {
    if let Some(v) = s.types.cached_prop(ty, crate::types::ty::PROP_NO_COPY) {
        return v;
    }
    let mut sub_cacheable = !s.types.has_param(ty);
    let res = match s.types.get(ty) {
        Type::Array { elem, .. } => has_explicit_no_copy_inner(s, *elem, seen, &mut sub_cacheable),
        Type::Tuple { elems, .. } => elems.iter().any(|&e| has_explicit_no_copy_inner(s, e, seen, &mut sub_cacheable)),
        Type::Nominal { entity, args } => {
            if Some(*entity) == s.well_known.fixed_array {
                args.first().is_some_and(|a| {
                    matches!(a, CtValue::Type(elem) if has_explicit_no_copy_inner(s, *elem, seen, &mut sub_cacheable))
                })
            } else if seen.contains(entity) {
                sub_cacheable = false;
                false
            } else {
                seen.push(*entity);
                let r = match s.entities.header(*entity) {
                    Some(Header::Record(h)) => {
                        h.no_copy
                            || h.fields.iter().any(|fl| {
                                if fl.compile_time || fl.mode == Mode::In {
                                    false
                                } else if fl.mode == Mode::Inout {
                                    true
                                } else {
                                    let sub = crate::types::subst::subst(s, fl.ty, *entity, args);
                                    has_explicit_no_copy_inner(s, sub, seen, &mut sub_cacheable)
                                }
                            })
                    }
                    Some(Header::Enum(h)) => {
                        h.no_copy
                            || h.variants.iter().any(|v| {
                                v.payload.iter().any(|&pt| {
                                    let sub = crate::types::subst::subst(s, pt, *entity, args);
                                    has_explicit_no_copy_inner(s, sub, seen, &mut sub_cacheable)
                                })
                            })
                    }
                    None => {
                        sub_cacheable = false;
                        false
                    }
                    _ => false,
                };
                seen.pop();
                r
            }
        }
        _ => false,
    };
    if sub_cacheable {
        s.types.set_prop(ty, crate::types::ty::PROP_NO_COPY, res);
    } else {
        *cacheable = false;
    }
    res
}

fn is_copy_inner(
    s: &crate::session::Session,
    ty: TypeId,
    seen: &mut smallvec::SmallVec<[EntityId; 8]>,
    copy_params: &[(EntityId, u16)],
    cacheable: &mut bool,
) -> bool {
    if copy_params.is_empty() || !s.types.has_param(ty) {
        if let Some(v) = s.types.cached_prop(ty, crate::types::ty::PROP_COPY) {
            return v;
        }
    }
    let mut sub_cacheable = !s.types.has_param(ty);
    let res = match s.types.get(ty) {
        Type::Fn { thin, contextless, .. } => *thin || *contextless,
        Type::Int { .. }
        | Type::Float { .. }
        | Type::Index { .. }
        | Type::Within { .. }
        | Type::Mask { .. }
        | Type::Ptr { .. }
        | Type::MemRef { .. }
        | Type::Unit
        | Type::Never
        | Type::Error
        | Type::Type => true,
        Type::Param { owner, index } => copy_params.contains(&(*owner, *index)),
        Type::Array { elem, .. } => is_copy_inner(s, *elem, seen, copy_params, &mut sub_cacheable),
        Type::Tuple { elems, .. } => elems
            .iter()
            .all(|&e| is_copy_inner(s, e, seen, copy_params, &mut sub_cacheable)),
        Type::Nominal { entity, args } => {
            if Some(*entity) == s.well_known.ptr
                || Some(*entity) == s.well_known.slice
                || Some(*entity) == s.well_known.default_string
                || Some(*entity) == s.well_known.key_path
                || Some(*entity) == s.well_known.field_path
                || Some(*entity) == s.well_known.case_path
            {
                true
            } else if Some(*entity) == s.well_known.fixed_array {
                args.first().is_some_and(|a| {
                    matches!(a, CtValue::Type(elem) if is_copy_inner(s, *elem, seen, copy_params, &mut sub_cacheable))
                })
            } else if seen.contains(entity) {
                sub_cacheable = false;
                false
            } else {
                seen.push(*entity);
                let copy = match s.entities.header(*entity) {
                    Some(Header::Record(h)) => {
                        if h.no_copy || h.pinned {
                            false
                        } else if h.variant == Some(s.common.opaque) {
                            h.copy
                        } else if entity_has_any_drop(s, *entity) {
                            false
                        } else {
                            h.fields.iter().all(|fl| {
                                if fl.compile_time || fl.mode == Mode::In {
                                    true
                                } else if fl.mode == Mode::Inout {
                                    false
                                } else {
                                    let sub = crate::types::subst::subst(s, fl.ty, *entity, args);
                                    is_copy_inner(s, sub, seen, copy_params, &mut sub_cacheable)
                                }
                            })
                        }
                    }
                    Some(Header::Enum(h)) => {
                        if h.no_copy || h.pinned || entity_has_any_drop(s, *entity) {
                            false
                        } else {
                            h.variants.iter().all(|v| {
                                v.payload.iter().all(|&pt| {
                                    let sub = crate::types::subst::subst(s, pt, *entity, args);
                                    is_copy_inner(s, sub, seen, copy_params, &mut sub_cacheable)
                                })
                            })
                        }
                    }
                    None => {
                        sub_cacheable = false;
                        false
                    }
                    _ => false,
                };
                seen.pop();
                copy
            }
        }
        _ => false,
    };
    if sub_cacheable {
        s.types.set_prop(ty, crate::types::ty::PROP_COPY, res);
    } else {
        *cacheable = false;
    }
    res
}

/// True if `ty` is address-pinned (`: ~Move`, or transitively via an owned `~Move` field,
/// variant payload, array element, or tuple element). Borrowed `in`/`inout` fields (`Context.allocator: in Allocator`)
/// and raw pointers (`Ptr(T)`) do not pin their container. Lock-free cached per closed `TypeId`.
#[inline]
pub fn is_pinned(s: &crate::session::Session, ty: TypeId) -> bool {
    if let Some(v) = s.types.cached_prop(ty, crate::types::ty::PROP_PINNED) {
        return v;
    }
    let mut seen = smallvec::SmallVec::<[EntityId; 8]>::new();
    let mut cacheable = !s.types.has_param(ty);
    let res = is_pinned_inner(s, ty, &mut seen, &mut cacheable);
    if cacheable {
        s.types.set_prop(ty, crate::types::ty::PROP_PINNED, res);
    }
    res
}

fn is_pinned_inner(
    s: &crate::session::Session,
    ty: TypeId,
    seen: &mut smallvec::SmallVec<[EntityId; 8]>,
    cacheable: &mut bool,
) -> bool {
    if let Some(v) = s.types.cached_prop(ty, crate::types::ty::PROP_PINNED) {
        return v;
    }
    let mut sub_cacheable = !s.types.has_param(ty);
    let res = match s.types.get(ty) {
        Type::Array { elem, .. } => is_pinned_inner(s, *elem, seen, &mut sub_cacheable),
        Type::Tuple { elems, .. } => elems.iter().any(|&e| is_pinned_inner(s, e, seen, &mut sub_cacheable)),
        Type::Nominal { entity, args } => {
            if Some(*entity) == s.well_known.ptr
                || Some(*entity) == s.well_known.slice
                || Some(*entity) == s.well_known.default_string
                || Some(*entity) == s.well_known.key_path
                || Some(*entity) == s.well_known.field_path
                || Some(*entity) == s.well_known.case_path
            {
                false
            } else if Some(*entity) == s.well_known.fixed_array {
                args.first().is_some_and(|a| {
                    matches!(a, CtValue::Type(elem) if is_pinned_inner(s, *elem, seen, &mut sub_cacheable))
                })
            } else if seen.contains(entity) {
                sub_cacheable = false;
                false
            } else {
                seen.push(*entity);
                let pinned = match s.entities.header(*entity) {
                    Some(Header::Record(h)) => {
                        h.pinned
                            || h.fields.iter().any(|fl| {
                                !fl.compile_time
                                    && !matches!(fl.mode, Mode::In | Mode::Inout)
                                    && is_pinned_inner(
                                        s,
                                        crate::types::subst::subst(s, fl.ty, *entity, args),
                                        seen,
                                        &mut sub_cacheable,
                                    )
                            })
                    }
                    Some(Header::Enum(h)) => {
                        h.pinned
                            || h.variants.iter().any(|v| {
                                v.payload.iter().any(|&pt| {
                                    is_pinned_inner(
                                        s,
                                        crate::types::subst::subst(s, pt, *entity, args),
                                        seen,
                                        &mut sub_cacheable,
                                    )
                                })
                            })
                    }
                    None => {
                        sub_cacheable = false;
                        false
                    }
                    _ => false,
                };
                seen.pop();
                pinned
            }
        }
        _ => false,
    };
    if sub_cacheable {
        s.types.set_prop(ty, crate::types::ty::PROP_PINNED, res);
    } else {
        *cacheable = false;
    }
    res
}

/// True if `ty` is `Type::MemRef` or transitively contains one (e.g. `Slice(T)`, `str`, iterators over slices).
#[inline]
pub fn contains_memref(s: &crate::session::Session, ty: TypeId) -> bool {
    if let Some(v) = s.types.cached_prop(ty, crate::types::ty::PROP_HAS_MEMREF) {
        return v;
    }
    let mut seen = smallvec::SmallVec::<[EntityId; 8]>::new();
    let mut cacheable = !s.types.has_param(ty);
    let res = contains_memref_inner(s, ty, &mut seen, false, &mut cacheable);
    if cacheable {
        s.types.set_prop(ty, crate::types::ty::PROP_HAS_MEMREF, res);
    }
    res
}

/// True if `ty` is or transitively contains a `Type::MemRef` or `Type::Ptr` (e.g. `Slice(T)`, `str`, `Ptr(T)`).
#[inline]
pub fn contains_memref_or_ptr(s: &crate::session::Session, ty: TypeId) -> bool {
    if let Some(v) = s.types.cached_prop(ty, crate::types::ty::PROP_HAS_MEMREF_OR_PTR) {
        return v;
    }
    let mut seen = smallvec::SmallVec::<[EntityId; 8]>::new();
    let mut cacheable = !s.types.has_param(ty);
    let res = contains_memref_inner(s, ty, &mut seen, true, &mut cacheable);
    if cacheable {
        s.types.set_prop(ty, crate::types::ty::PROP_HAS_MEMREF_OR_PTR, res);
    }
    res
}

fn contains_memref_inner(
    s: &crate::session::Session,
    ty: TypeId,
    seen: &mut smallvec::SmallVec<[EntityId; 8]>,
    include_ptr: bool,
    cacheable: &mut bool,
) -> bool {
    let prop = if include_ptr {
        crate::types::ty::PROP_HAS_MEMREF_OR_PTR
    } else {
        crate::types::ty::PROP_HAS_MEMREF
    };
    if let Some(v) = s.types.cached_prop(ty, prop) {
        return v;
    }
    let mut sub_cacheable = !s.types.has_param(ty);
    let res = match s.types.get(ty) {
        Type::MemRef { .. } => true,
        Type::Ptr { .. } => include_ptr,
        Type::Array { elem, .. } => contains_memref_inner(s, *elem, seen, include_ptr, &mut sub_cacheable),
        Type::Tuple { elems, .. } => elems
            .iter()
            .any(|&e| contains_memref_inner(s, e, seen, include_ptr, &mut sub_cacheable)),
        Type::Nominal { entity, args } => {
            if seen.contains(entity) {
                sub_cacheable = false;
                false
            } else {
                seen.push(*entity);
                let found = match s.entities.header(*entity) {
                    Some(Header::Record(h)) => h.fields.iter().any(|fl| {
                        !fl.compile_time
                            && contains_memref_inner(
                                s,
                                crate::types::subst::subst(s, fl.ty, *entity, args),
                                seen,
                                include_ptr,
                                &mut sub_cacheable,
                            )
                    }),
                    Some(Header::Enum(h)) => h.variants.iter().any(|v| {
                        v.payload.iter().any(|&pt| {
                            contains_memref_inner(
                                s,
                                crate::types::subst::subst(s, pt, *entity, args),
                                seen,
                                include_ptr,
                                &mut sub_cacheable,
                            )
                        })
                    }),
                    None => {
                        sub_cacheable = false;
                        false
                    }
                    _ => false,
                };
                seen.pop();
                found
            }
        }
        _ => false,
    };
    if sub_cacheable {
        s.types.set_prop(ty, prop, res);
    } else {
        *cacheable = false;
    }
    res
}

/// True if `ty` is `AnyView` (or an Option/Tuple/Array containing `AnyView`).
#[inline]
pub fn is_any_view_type(s: &crate::session::Session, ty: TypeId) -> bool {
    let Some(av) = s.well_known.any_view_ty else {
        return false;
    };
    match s.types.get(ty) {
        Type::Nominal { entity, args } => {
            *entity == av
                || (Some(*entity) == s.well_known.option
                    && matches!(args.first(), Some(CtValue::Type(inner)) if is_any_view_type(s, *inner)))
        }
        Type::Tuple { elems, .. } => elems.iter().any(|&e| is_any_view_type(s, e)),
        Type::Array { elem, .. } => is_any_view_type(s, *elem),
        _ => false,
    }
}

/// Returns `true` if nominal type `entity` declares an automatic `@drop` destructor in its defining file.
///
/// Used by [`is_view_type`]: an owning `@drop` container (such as `String`, `Vec(T)`, `Dict(K, V)`)
/// owns its internal backing buffer (`buf: []u8` / `buf: []T`) rather than borrowing it from a caller.
fn entity_has_own_auto_drop(s: &crate::session::Session, entity: EntityId) -> bool {
    let file = s.entities.get(entity).file;
    let Some(scope) = s.sources.get(file).scope.get() else {
        return false;
    };
    let drops = scope.drop_members();
    if drops.is_empty() {
        return false;
    }
    let entity_name = s.entities.get(entity).name;
    let mut last_ext: Option<EntityId> = None;
    for &(ext, _, _, is_explicit) in drops {
        if is_explicit || last_ext == Some(ext) {
            continue;
        }
        last_ext = Some(ext);
        if let Some(Header::Extension { target, .. }) = s.entities.header(ext) {
            if matches!(s.types.get(*target), Type::Nominal { entity: te, .. } if *te == entity) {
                return true;
            }
        } else if let (Some(ename), Some(tree), Some(lexed)) = (
            entity_name,
            s.sources.get(file).tree.get(),
            s.sources.get(file).lexed.get(),
        ) {
            // Extension header not yet computed (e.g. during early header/region resolution):
            // check the written target name of `extend Target { ... }`.
            let ext_node = s.entities.get(ext).node;
            if let Some(target_node) = tree.nodes(ext_node).next() {
                let target_head = match tree.kind(target_node) {
                    K::Call => tree.nodes(target_node).next().unwrap_or(target_node),
                    _ => target_node,
                };
                if let Some(tok) = tree.token(target_head)
                    && lexed.get_token_text(tok) == s.stores.identifiers().get(ename)
                {
                    return true;
                }
            }
        }
    }
    false
}

/// True if `ty` is a contagiously borrowed view type (`Slice(T)`, `str`, `AnyView`, or a non-owning
/// aggregate holding one; an owning `@drop` container like `String` or `Vec(T)` is only a view type
/// if one of its type arguments is itself a view type, e.g. `Vec(str)`).
/// Whether a view in a value of type `result` can point into what a value of type `arg` itself stores: the bytes of a
/// `String`, the elements of a `Vec(T)`, an inline array. Where it cannot (a `str` handed back by something that only holds
/// `str`s), the result views what the argument views, and changing the argument leaves it alone. Where the types don't say
/// (a type parameter, a raw pointer or `Dyn` in the result), it can.
pub fn may_view_into(s: &crate::session::Session, result: TypeId, arg: TypeId) -> bool {
    let mut viewed = SmallVec::<[TypeId; 4]>::new();
    !viewed_elements(s, result, &mut viewed, &mut SmallVec::new()) || stores(s, arg, &viewed, false, &mut SmallVec::new())
}

/// What [`may_view_into`] reads of `ty` that isn't made yet: the declarations of the types it is made of.
pub fn missing_members(s: &crate::session::Session, stages: &crate::units::Stages, ty: TypeId, keys: &mut Vec<crate::units::Key>) {
    let mut seen = SmallVec::<[TypeId; 16]>::new();
    let mut open: SmallVec<[TypeId; 16]> = smallvec::smallvec![ty];
    while let Some(ty) = open.pop() {
        if seen.contains(&ty) {
            continue;
        }
        seen.push(ty);
        match s.types.get(ty) {
            Type::MemRef { elem, .. } | Type::Array { elem, .. } | Type::Ptr { pointee: elem } => open.push(*elem),
            Type::Tuple { elems, .. } => open.extend(elems.iter().copied()),
            Type::Nominal { entity, args } => {
                open.extend(args.iter().filter_map(|a| match a {
                    CtValue::Type(t) => Some(*t),
                    _ => None,
                }));
                match member_types(s, *entity, args) {
                    Some(members) => open.extend(members),
                    None => {
                        if let Err(Some(key)) = stages.check_stage(crate::units::UnitId::Entity(*entity), crate::units::EntityStage::Header)
                            && !keys.contains(&key)
                        {
                            keys.push(key);
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

/// The types of the elements the views in a `ty` point at. False: they don't say.
fn viewed_elements(s: &crate::session::Session, ty: TypeId, out: &mut SmallVec<[TypeId; 4]>, seen: &mut SmallVec<[TypeId; 8]>) -> bool {
    if seen.contains(&ty) {
        return true;
    }
    seen.push(ty);
    match s.types.get(ty) {
        Type::MemRef { elem, .. } => {
            out.push(*elem);
            true
        }
        Type::Array { elem, .. } => viewed_elements(s, *elem, out, seen),
        Type::Tuple { elems, .. } => elems.iter().all(|&e| viewed_elements(s, e, out, seen)),
        Type::Nominal { entity, args } => {
            if Some(*entity) == s.well_known.slice {
                return match args.first() {
                    Some(CtValue::Type(elem)) => {
                        out.push(*elem);
                        true
                    }
                    _ => false,
                };
            }
            if Some(*entity) == s.well_known.dyn_ty || Some(*entity) == s.well_known.any_view_ty {
                return false;
            }
            if !is_view_type(s, ty) {
                return true;
            }
            member_types(s, *entity, args).is_some_and(|members| members.iter().all(|&m| viewed_elements(s, m, out, seen)))
        }
        Type::Unit | Type::Never | Type::Int { .. } | Type::Index { .. } | Type::Float { .. } | Type::Mask { .. } => true,
        _ => false,
    }
}

/// Whether a value of `ty` has storage of its own for one of `elements`. `owned`: a buffer met here belongs to the value
/// (a field of a type with a destructor), else it is a view of somebody else's.
fn stores(s: &crate::session::Session, ty: TypeId, elements: &[TypeId], owned: bool, seen: &mut SmallVec<[(TypeId, bool); 8]>) -> bool {
    if seen.contains(&(ty, owned)) {
        return false;
    }
    seen.push((ty, owned));
    // (what is stored is itself storage; a buffer's elements own their views no more than they do anywhere else)
    let mut holds = |t: TypeId, owned: bool| elements.contains(&t) || stores(s, t, elements, owned, seen);
    match s.types.get(ty) {
        Type::MemRef { elem, .. } | Type::Ptr { pointee: elem } => owned && holds(*elem, false),
        Type::Array { elem, .. } => holds(*elem, owned),
        Type::Tuple { elems, .. } => elems.iter().any(|&e| holds(e, owned)),
        Type::Nominal { entity, args } => {
            if Some(*entity) == s.well_known.dyn_ty || Some(*entity) == s.well_known.any_view_ty {
                return false;
            }
            if Some(*entity) == s.well_known.slice {
                return owned && matches!(args.first(), Some(&CtValue::Type(elem)) if holds(elem, false));
            }
            let drops = entity_has_own_auto_drop(s, *entity);
            // (what a `Box(Dyn)` owns can't be told)
            if drops && args.iter().any(|a| matches!(a, CtValue::Type(t) if matches!(s.types.get(*t), Type::Nominal { entity: e, .. } if Some(*e) == s.well_known.dyn_ty))) {
                return true;
            }
            member_types(s, *entity, args).is_none_or(|members| members.iter().any(|&m| holds(m, owned || drops)))
        }
        Type::Unit | Type::Never | Type::Int { .. } | Type::Index { .. } | Type::Float { .. } | Type::Mask { .. } => false,
        _ => true,
    }
}

/// The types of the fields of a record, or of the payloads of an enum, with `args` for its parameters.
fn member_types(s: &crate::session::Session, entity: EntityId, args: &[CtValue]) -> Option<SmallVec<[TypeId; 8]>> {
    let of = |t: TypeId| crate::types::subst::subst(s, t, entity, args);
    match s.entities.header(entity) {
        Some(Header::Record(h)) => Some(h.fields.iter().filter(|f| !f.compile_time).map(|f| of(f.ty)).collect()),
        Some(Header::Enum(h)) => Some(h.variants.iter().flat_map(|v| v.payload.iter().map(|&t| of(t))).collect()),
        _ => None,
    }
}

pub fn is_view_type(s: &crate::session::Session, ty: TypeId) -> bool {
    let mut seen = SmallVec::<[EntityId; 8]>::new();
    is_view_type_inner(s, ty, &mut seen)
}

fn is_view_type_inner(
    s: &crate::session::Session,
    ty: TypeId,
    seen: &mut SmallVec<[EntityId; 8]>,
) -> bool {
    match s.types.get(ty) {
        Type::MemRef { .. } => true,
        Type::Array { elem, .. } => is_view_type_inner(s, *elem, seen),
        Type::Tuple { elems, .. } => elems.iter().any(|&e| is_view_type_inner(s, e, seen)),
        Type::Nominal { entity, args } => {
            // `Dyn(Tr)` is a borrowed handle (a fat pointer to an object somebody else owns); `Box(Dyn(Tr))` owns it
            if Some(*entity) == s.well_known.any_view_ty
                || Some(*entity) == s.well_known.slice
                || Some(*entity) == s.well_known.dyn_ty
            {
                return true;
            }
            if seen.contains(entity) {
                return false;
            }
            if entity_has_own_auto_drop(s, *entity) {
                // Owning `@drop` container: its internal buffer is owned, not borrowed.
                // It only borrows if one of its type arguments is a view type (e.g. `Vec(str)`), but a `Dyn(Tr)` it holds is the
                // object it owns (`Box(Dyn(Tr))`), not a borrow.
                return args.iter().any(|a| match a {
                    CtValue::Type(arg_ty) => {
                        !matches!(s.types.get(*arg_ty), Type::Nominal { entity: e, .. } if Some(*e) == s.well_known.dyn_ty)
                            && is_view_type_inner(s, *arg_ty, seen)
                    }
                    _ => false,
                });
            }
            seen.push(*entity);
            let found = match s.entities.header(*entity) {
                Some(Header::Record(h)) => h.fields.iter().any(|fl| {
                    !fl.compile_time
                        && is_view_type_inner(
                            s,
                            crate::types::subst::subst(s, fl.ty, *entity, args),
                            seen,
                        )
                }),
                Some(Header::Enum(h)) => h.variants.iter().any(|v| {
                    v.payload.iter().any(|&pt| {
                        is_view_type_inner(
                            s,
                            crate::types::subst::subst(s, pt, *entity, args),
                            seen,
                        )
                    })
                }),
                _ => false,
            };
            seen.pop();
            found
        }
        _ => false,
    }
}

/// Whether a runtime parameter with `(mode, ty)` can act as an automatic borrow/view source for a
/// projection (`-> in T` / `-> inout T`) or returned view (`Slice(T)` / `str`).
pub fn can_be_borrow_source(
    s: &crate::session::Session,
    mode: Mode,
    ty: TypeId,
    for_mut: bool,
) -> bool {
    match mode {
        Mode::Out | Mode::Move => false,
        Mode::Inout => true,
        Mode::Default | Mode::In => {
            if for_mut {
                return contains_memref_or_ptr(s, ty);
            }
            if contains_memref_or_ptr(s, ty) || is_pinned(s, ty) {
                return true;
            }
            // Explicit `in` on any composite / generic / non-scalar type is a borrow source.
            if mode == Mode::In {
                return !matches!(
                    s.types.get(ty),
                    Type::Int { .. }
                        | Type::Float { .. }
                        | Type::Unit
                        | Type::Never
                        | Type::Mask { .. }
                        | Type::Index { .. }
                );
            }
            // Default mode: non-`@copy` values (like `Big`, `Array(T)`, `String`, generic `$T`) are borrowable;
            // `@copy` scalars and small copy structs (`usize`, `Range(usize)`, `Option(usize)`) are value arguments.
            !is_copy(s, ty)
        }
    }
}

/// Resolves every argument of `@borrows(...)` (`a, b`, `.static`, `ctx`, `p.ctx`).
fn resolve_borrows(
    f: &mut Folder<'_>,
    file: FileId,
    attr: NodeId,
    params: &[Param],
) -> SmallVec<[FromTarget; 2]> {
    let tree = f.tree(file);
    let mut out = SmallVec::new();
    let find_param = |name: IdentifierId| -> Option<u16> {
        params.iter().position(|p| p.name == name).map(|i| i as u16)
    };
    let mut nodes = tree.nodes(attr);
    // Skip child 0 (the attribute's name).
    let _ = nodes.next();
    for item in nodes {
        match tree.kind(item) {
            K::ImplicitMember => {
                // `.static`: the dot, then the name
                let Some(at) = tree.tokens(item).find(|&t| f.tokens(file).get_kind(t) == Tok::Identifier) else {
                    continue;
                };
                let text = f.s.stores.identifiers().get(f.tokens(file).get_identifier(at));
                if text == "static" {
                    if !out.contains(&FromTarget::Static) {
                        out.push(FromTarget::Static);
                    }
                } else {
                    f.problems.push(Located {
                        file,
                        at: tree.span(item).start_index(),
                        node: Some(item),
                        problem: Problem::BadArguments {
                            what: format!("`.static` in `@borrows(...)`, found `.{text}`"),
                        },
                    });
                }
            }
            K::Member => {
                let base_node = tree.child(item, 0);
                let field_node = tree.child(item, 1);
                if tree.kind(base_node) == K::Name && tree.kind(field_node) == K::Name {
                    let (base_id, base_at) = f.ident(file, base_node);
                    let (field_id, field_at) = f.ident(file, field_node);
                    let field_text = f.s.stores.identifiers().get(field_id);
                    if field_text != "ctx" {
                        f.problems.push(Located {
                            file,
                            at: field_at,
                            node: Some(field_node),
                            problem: Problem::BadArguments {
                                what: format!("`p.ctx` in `@borrows(...)`, found `.{field_text}`"),
                            },
                        });
                    } else if let Some(idx) = find_param(base_id) {
                        let target = FromTarget::ParamCtx(idx);
                        if !out.contains(&target) {
                            out.push(target);
                        }
                    } else {
                        let base_text = f.s.stores.identifiers().get(base_id);
                        f.problems.push(Located {
                            file,
                            at: base_at,
                            node: Some(base_node),
                            problem: Problem::BadArguments {
                                what: format!("a parameter name in `@borrows({base_text}.ctx)`"),
                            },
                        });
                    }
                }
            }
            K::Name => {
                let (id, at) = f.ident(file, item);
                if let Some(idx) = find_param(id) {
                    let target = FromTarget::Param(idx);
                    if !out.contains(&target) {
                        out.push(target);
                    }
                } else if f.s.stores.identifiers().get(id) == "ctx" {
                    if !out.contains(&FromTarget::Ctx) {
                        out.push(FromTarget::Ctx);
                    }
                } else {
                    let name_text = f.s.stores.identifiers().get(id);
                    f.problems.push(Located {
                        file,
                        at,
                        node: Some(item),
                        problem: Problem::BadArguments {
                            what: format!("a parameter name, `ctx`, or `.static` in `@borrows(...)` (unknown `{name_text}`)"),
                        },
                    });
                }
            }
            _ => {}
        }
    }
    out
}

/// Folder-aware transitive `Copy` check used to validate explicit `: Copy` assertions (waits cleanly via `Stop::Wait`).
fn is_copy_folding(
    f: &mut Folder<'_>,
    ty: TypeId,
    seen: &mut smallvec::SmallVec<[EntityId; 8]>,
) -> Result<bool, Stop> {
    let kind = f.s.types.get(ty).clone();
    match kind {
        Type::Int { .. }
        | Type::Float { .. }
        | Type::Index { .. }
        | Type::Within { .. }
        | Type::Mask { .. }
        | Type::Ptr { .. }
        | Type::MemRef { .. }
        | Type::Fn { thin: true, .. }
        | Type::Fn { contextless: true, .. }
        | Type::Unit
        | Type::Never
        | Type::Error
        | Type::Type => Ok(true),
        Type::Array { elem, .. } => is_copy_folding(f, elem, seen),
        Type::Tuple { elems, .. } => {
            for &e in elems.iter() {
                if !is_copy_folding(f, e, seen)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        Type::Nominal { entity, args } => {
            if Some(entity) == f.s.well_known.ptr
                || Some(entity) == f.s.well_known.slice
                || Some(entity) == f.s.well_known.default_string
                || Some(entity) == f.s.well_known.key_path
                || Some(entity) == f.s.well_known.field_path
                || Some(entity) == f.s.well_known.case_path
            {
                return Ok(true);
            }
            if Some(entity) == f.s.well_known.fixed_array {
                return match args.first() {
                    Some(CtValue::Type(elem)) => is_copy_folding(f, *elem, seen),
                    _ => Ok(false),
                };
            }
            if seen.contains(&entity) {
                return Ok(false);
            }
            seen.push(entity);
            let header = f.header(entity)?;
            let mut ok = false;
            match header {
                Header::Record(h) => {
                    if h.no_copy || h.pinned {
                        ok = false;
                    } else if h.variant == Some(f.s.common.opaque) {
                        ok = h.copy;
                    } else if entity_has_any_drop(f.s, entity) {
                        ok = false;
                    } else {
                        ok = true;
                        for fl in &h.fields {
                            if fl.compile_time || fl.mode == Mode::In {
                                continue;
                            }
                            if fl.mode == Mode::Inout {
                                ok = false;
                                break;
                            }
                            let sub = crate::types::subst::subst(f.s, fl.ty, entity, &args);
                            if !matches!(f.s.types.get(sub), Type::Param { .. }) && !is_copy_folding(f, sub, seen)? {
                                ok = false;
                                break;
                            }
                        }
                    }
                }
                Header::Enum(h) => {
                    if h.no_copy || h.pinned || entity_has_any_drop(f.s, entity) {
                        ok = false;
                    } else {
                        ok = true;
                        'outer: for v in &h.variants {
                            for &pt in &v.payload {
                                let sub = crate::types::subst::subst(f.s, pt, entity, &args);
                                if !matches!(f.s.types.get(sub), Type::Param { .. }) && !is_copy_folding(f, sub, seen)? {
                                    ok = false;
                                    break 'outer;
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
            seen.pop();
            Ok(ok)
        }
        _ => Ok(false),
    }
}

/// Folder-aware transitive `Pinned` check used during header building (waits cleanly via `Stop::Wait`).
fn is_pinned_folding(
    f: &mut Folder<'_>,
    ty: TypeId,
    seen: &mut smallvec::SmallVec<[EntityId; 8]>,
) -> Result<bool, Stop> {
    let kind = f.s.types.get(ty).clone();
    match kind {
        Type::Array { elem, .. } => is_pinned_folding(f, elem, seen),
        Type::Tuple { elems, .. } => {
            for &e in elems.iter() {
                if is_pinned_folding(f, e, seen)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        Type::Nominal { entity, args } => {
            if seen.contains(&entity) {
                return Ok(false);
            }
            seen.push(entity);
            let header = f.header(entity)?;
            let mut pinned = false;
            match header {
                Header::Record(h) => {
                    if h.pinned {
                        pinned = true;
                    } else {
                        for fl in &h.fields {
                            if !fl.compile_time && !matches!(fl.mode, Mode::In | Mode::Inout) {
                                let sub = crate::types::subst::subst(f.s, fl.ty, entity, &args);
                                if is_pinned_folding(f, sub, seen)? {
                                    pinned = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                Header::Enum(h) => {
                    if h.pinned {
                        pinned = true;
                    } else {
                        'outer: for v in &h.variants {
                            for &pt in &v.payload {
                                let sub = crate::types::subst::subst(f.s, pt, entity, &args);
                                if is_pinned_folding(f, sub, seen)? {
                                    pinned = true;
                                    break 'outer;
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
            seen.pop();
            Ok(pinned)
        }
        _ => Ok(false),
    }
}

/// Reads layout words (`c`, `packed`, `transparent`, `open`, ...) from `@repr(...)` attributes on `decl`.
fn repr_attrs(f: &Folder<'_>, file: FileId, decl: NodeId) -> Vec<IdentifierId> {
    let tree = f.tree(file);
    let tokens = f.tokens(file);
    let repr_id = f.s.common.repr;
    let mut out = Vec::new();
    let attrs = tree.child(decl, 0);
    if tree.kind(attrs) != K::Attrs {
        return out;
    }
    for attr in tree.nodes(attrs) {
        if tree.kind(attr) != K::Attr {
            continue;
        }
        let path = tree.child(attr, 0);
        let is_repr = tree.kind(path) == K::Name
            && tree.token(path).is_some_and(|t| tokens.get_identifier(t) == repr_id);
        if !is_repr {
            continue;
        }
        for arg in tree.nodes(attr).skip(1) {
            if tree.kind(arg) == K::Name
                && let Some(t) = tree.token(arg)
            {
                out.push(tokens.get_identifier(t));
            }
        }
    }
    out
}

/// A generic struct, enum or union whose `$` parameters all have defaults: each parameter's name and default, in order
/// (`Vec2 :: struct($T: type = f32)` gives `[(T, f32)]`). `None` for any other entity. Read from the tree, so it needs no
/// header.
pub fn param_defaults(s: &crate::session::Session, e: EntityId) -> Option<SmallVec<[(IdentifierId, NodeId); 2]>> {
    let ent = s.entities.get(e);
    if !matches!(ent.kind, EntityKind::Struct | EntityKind::Enum | EntityKind::Union) {
        return None;
    }
    let tree = s.sources.tree(ent.file);
    if tree.kind(ent.node) != K::Const {
        return None;
    }
    let val = tree.child(ent.node, 3);
    if !matches!(tree.kind(val), K::Struct | K::Union | K::Enum) {
        return None;
    }
    let list = tree.child(val, 1);
    if tree.kind(list) != K::Repr {
        return None;
    }
    let tokens = s.sources.lexed(ent.file);
    let mut out = SmallVec::new();
    for item in tree.nodes(list) {
        if tree.kind(item) != K::Param {
            continue;
        }
        let binder = tree.child(item, 2);
        if !matches!(tree.kind(binder), K::Binder | K::BakeBinder) {
            continue;
        }
        let name = tokens.get_identifier(tree.token(tree.child(binder, 0))?);
        let slot4 = tree.child(item, 4);
        let default = if tree.kind(slot4) == K::Where { tree.child(item, 5) } else { slot4 };
        if tree.kind(default) == K::None {
            return None;
        }
        out.push((name, default));
    }
    (!out.is_empty()).then_some(out)
}

/// A type's variant (`.opaque`, `.comptime`), and its `$` generic parameters in `X(...)` (bound in `env` for its body).
pub(super) fn generic_params(f: &mut Folder<'_>, e: EntityId, env: &mut Env, decl: NodeId) -> Result<(Vec<Generic>, Option<IdentifierId>), Stop> {
    let tree = f.tree(env.file);
    let mut params = Vec::new();
    let variant = tree.child(decl, 0);
    let variant = (tree.kind(variant) == K::Member)
        .then(|| tree.nodes(variant).last())
        .flatten()
        .map(|n| f.ident(env.file, n).0);
    let list = tree.child(decl, 1);
    if tree.kind(list) == K::Repr {
        for item in tree.nodes(list) {
            if tree.kind(item) != K::Param {
                continue;
            }
            let binder = tree.child(item, 2);
            if !matches!(tree.kind(binder), K::Binder | K::BakeBinder) {
                continue;
            }
            let name = f.ident(env.file, tree.child(binder, 0)).0;
            let ty_node = tree.child(item, 3);
            let (ty, bound) = if tree.kind(ty_node) == K::None {
                (f.s.types.type_type(), None)
            } else {
                let (t, b, _, _) = param_type(f, env, e, params.len(), ParamKind::Const, ty_node)?;
                (t, b)
            };
            bind_param(f, env, e, params.len(), name, ParamKind::Const, ty);
            let slot4 = tree.child(item, 4);
            let (where_, default_node) = if tree.kind(slot4) == K::Where {
                (Some(tree.child(slot4, 0)), tree.child(item, 5))
            } else {
                (None, slot4)
            };
            let default = Some(default_node).filter(|&d| tree.kind(d) != K::None);
            params.push(Generic { name, ty, bound, where_, default });
        }
    }
    Ok((params, variant))
}

/// Where an extension's members are read: `Self` is its target, and its binders name its parameters.
/// An instance's header (section 19): its generic function's, with the binders' types and the extension's arguments put
/// in. A parameter whose type depends on others (`b: Base(a.Type)`) is folded with them, as is the result. Nothing in it
/// is open, so its body is checked as a plain function's.
fn instance(f: &mut Folder<'_>, e: EntityId) -> Result<Header, Stop> {
    let prev_call_site = f.call_site_file;
    if let Some(cs) = f.s.entities.instance_call_site(e) {
        f.call_site_file = Some(cs);
    }
    let res = instance_inner(f, e);
    f.call_site_file = prev_call_site;
    res
}

fn instance_inner(f: &mut Folder<'_>, e: EntityId) -> Result<Header, Stop> {
    let of = f.s.entities.instance_of(e).ok_or(Stop::Failed)?;
    let Header::Function(g) = f.header(of.f)? else { return Err(Stop::Failed) };
    let generic = *f.s.entities.get(of.f);
    let s = f.s;
    let args: Vec<CtValue> = of
        .binders
        .iter()
        .enumerate()
        .map(|(i, b)| CtValue::Type(b.unwrap_or_else(|| s.types.intern(Type::Param { owner: of.f, index: i as u16 }))))
        .collect();
    let concrete = |ty: TypeId| {
        let t = crate::types::subst::subst(s, ty, of.f, &args);
        let t = crate::types::subst::subst_const(s, t, of.f, &of.const_binders);
        match generic.owner {
            Some(x) if !of.ext.is_empty() => crate::types::subst::subst(s, t, x, &of.ext),
            _ => t,
        }
    };
    let mut env = Env::new(generic.file);
    if let Some(x) = generic.owner {
        match f.header(x)? {
            Header::Extension { target, binders, .. } => {
                let target_ty = *target;
                let concrete_target = super::traits::concrete_ext_target(s, f.stages, x, target_ty, binders, &of.ext)
                    .unwrap_or_else(|| concrete(target_ty));
                extension_env(f, &mut env, x, target_ty, binders);
                // Recover declared const-parameter types from a nominal target (e.g. `TensorView($T, $Dims: []isize)`).
                let nominal_param_tys: Option<(EntityId, Box<[CtValue]>, Vec<TypeId>)> =
                    match s.types.get(target_ty).clone() {
                        Type::Nominal { entity, args } => match s.entities.header(entity) {
                            Some(Header::Record(rh)) => Some((
                                entity,
                                args,
                                rh.params.iter().map(|p| p.ty).collect(),
                            )),
                            Some(Header::Enum(eh)) => Some((
                                entity,
                                args,
                                eh.params.iter().map(|p| p.ty).collect(),
                            )),
                            _ => None,
                        },
                        _ => None,
                    };
                for (i, &b) in binders.iter().enumerate() {
                    if let Some(v) = of.ext.get(i) {
                        let bound_ty = nominal_param_tys.as_ref().and_then(|(ent, targs, ptys)| {
                            let param_pos = targs.iter().position(|a| {
                                matches!(
                                    a,
                                    CtValue::Param { owner, index } if *owner == x && *index == i as u16
                                ) || matches!(
                                    a,
                                    CtValue::Type(t) if matches!(
                                        s.types.get(*t),
                                        Type::Param { owner, index } if *owner == x && *index == i as u16
                                    )
                                )
                            })?;
                            let raw_pty = *ptys.get(param_pos)?;
                            if raw_pty == s.types.type_type() {
                                return None;
                            }
                            let pty = crate::types::subst::subst(s, raw_pty, *ent, &of.ext);
                            (!s.types.is_open(pty)).then_some(pty)
                        });
                        if let Some(pty) = bound_ty {
                            env.bind_typed(b, v.clone(), pty);
                        } else {
                            env.bind(b, v.clone());
                        }
                    }
                }
                env.bind(s.common.self_type, CtValue::Type(concrete_target));
                bind_trait_params(f, &mut env, x);
            }
            _ => return Err(Stop::Failed),
        }
    }
    let mut params = Vec::with_capacity(g.params.len());
    for (k, &b) in g.nested_binders.iter().enumerate() {
        let idx = (NESTED_BINDERS + k as u16) as usize;
        if let Some(Some(t)) = of.binders.get(idx) {
            env.bind(b, CtValue::Type(*t));
        }
    }
    // Bind concrete comptime mode arguments (`$m` -> `Access.{in, inout, move}`) for `#if m == ...` and mode substitution.
    let mut resolved_mode_access: SmallVec<[Option<u8>; 2]> = SmallVec::with_capacity(g.mode_binders.len());
    for (k, &mname) in g.mode_binders.iter().enumerate() {
        let idx = MODE_BINDERS + k as u16;
        if let Some((_, val)) = of.const_binders.iter().find(|&&(i, _)| i == idx) {
            let acc = access_variant_of(s, val);
            resolved_mode_access.push(acc);
            if let Some(acc_e) = s.well_known.access_ty {
                let acc_ty = s.types.intern(Type::Nominal { entity: acc_e, args: Box::new([]) });
                env.bind_typed(mname, val.clone(), acc_ty);
            } else {
                env.bind(mname, val.clone());
            }
        } else {
            resolved_mode_access.push(None);
        }
    }
    for (i, p) in g.params.iter().enumerate() {
        let resolve_elem = |f: &mut Folder<'_>, env: &Env, elem: TypeId| -> Result<TypeId, Stop> {
            match *s.types.get(elem) {
                Type::Dependent { node, .. } => f.ty(env, node),
                _ => Ok(concrete(elem)),
            }
        };
        let (ty, variadic) = match p.variadic {
            Some(Variadic::Slice { elem }) => {
                let elem = resolve_elem(f, &env, elem)?;
                (slice_type(s, elem), Some(Variadic::Slice { elem }))
            }
            Some(Variadic::Fixed { elem, count, count_node }) => {
                let elem = resolve_elem(f, &env, elem)?;
                let n = match count {
                    Some(n) => n,
                    None => match f.fold(&env, count_node)? {
                        CtValue::Int(v) if v >= 0 => v as u64,
                        _ => return Err(Stop::Failed),
                    },
                };
                (
                    fixed_array_type(s, elem, CtValue::Int(i128::from(n))),
                    Some(Variadic::Fixed { elem, count: Some(n), count_node }),
                )
            }
            Some(Variadic::Inferred { elem, count_name, count_binder }) => {
                let elem = resolve_elem(f, &env, elem)?;
                let n_val = of
                    .const_binders
                    .iter()
                    .find(|&&(idx, _)| idx == count_binder)
                    .map(|(_, v)| v.clone())
                    .unwrap_or(CtValue::Param { owner: of.f, index: count_binder });
                if let Some(count_name) = count_name {
                    env.bind(count_name, n_val.clone());
                }
                (
                    fixed_array_type(s, elem, n_val),
                    Some(Variadic::Inferred { elem, count_name, count_binder }),
                )
            }
            None => {
                let ty = match s.types.get(p.ty) {
                    Type::Dependent { node, .. } => {
                        let node = *node;
                        f.ty(&env, node)?
                    }
                    _ => concrete(p.ty),
                };
                (ty, None)
            }
        };
        match p.kind {
            ParamKind::Run | ParamKind::Pack => env.bind(p.name, CtValue::Typed(ty)),
            _ => {
                if let Some(Some(t)) = of.binders.get(i) {
                    env.bind(p.name, CtValue::Type(*t));
                } else if let Some((_, v)) = of.const_binders.iter().find(|&&(idx, _)| idx == i as u16) {
                    env.bind_typed(p.name, v.clone(), ty);
                }
            }
        }
        if let Some(b) = p.binder {
            let bound_ty = variadic.map_or(ty, Variadic::elem);
            env.bind(b, CtValue::Type(bound_ty));
        }
        let concrete_mode = p
            .mode_binder
            .and_then(|slot| resolved_mode_access.get(slot as usize).copied().flatten())
            .map(access_to_param_mode)
            .unwrap_or(p.mode);
        params.push(Param {
            name: p.name,
            kind: p.kind,
            mode: concrete_mode,
            mode_binder: None,
            ty,
            default: p.default,
            default_file: p.default_file,
            default_val: p.default_val.clone(),
            bound: None,
            bound_args: Box::new([]),
            some_fn: p.some_fn.map(&concrete),
            binder: p.binder,
            variadic,
            from: p.from.clone(),
            caller: p.caller,
            written: p.written,
            alias: false,
            value_match: p.value_match.clone(),
        });
    }
    let result = match g.result {
        Some(r) => Some(match s.types.get(r) {
            Type::Dependent { node, .. } => {
                let node = *node;
                f.ty(&env, node)?
            }
            _ => concrete(r),
        }),
        None => None,
    };
    let result_mode = g
        .result_mode_binder
        .and_then(|slot| resolved_mode_access.get(slot as usize).copied().flatten())
        .map(access_to_result_mode)
        .unwrap_or(g.result_mode);
    Ok(Header::Function(FnHeader {
        params,
        packs: g.packs.clone(),
        spread: g.spread.clone(),
        result,
        result_bound: g.result_bound.clone(),
        result_mode,
        result_mode_binder: None,
        mode_binders: SmallVec::new(),
        result_from: g.result_from.clone(),
        has_explicit_result_from: g.has_explicit_result_from,
        body: g.body,
        where_: SmallVec::new(),
        export: None,
        extern_: None,
        pure: g.pure,
        noexit: g.noexit,
        has_contract: g.has_contract,
        is_test: g.is_test,
        resource: g.resource.clone(),
        is_unsafe: g.is_unsafe,
        scoped_params_mask: g.scoped_params_mask,
        inline: g.inline,
        tailcall: g.tailcall,
        cold: g.cold,
        contextless: g.contextless,
        hot: g.hot,
        cost: g.cost.clone(),
        loans: g.loans,
        semantics: g.semantics.clone(),
        pre: g.pre.clone(),
        post: g.post.clone(),
        contract: g.contract.clone(),
        fact_join: g.fact_join.clone(),
        drop_attr: g.drop_attr.clone(),
        context_slot: g.context_slot,
        has_generic_params: false,
        is_plain: !g.has_code_params && !g.returns_code && !g.params.iter().any(|p| p.value_match.is_some()),
        has_code_params: g.has_code_params,
        returns_code: g.returns_code,
        nested_binders: g.nested_binders.clone(),
        nested_bounds: g.nested_bounds.clone(),
        ident_pattern: Box::new([]),
    }))
}

pub fn extension_env(f: &Folder<'_>, env: &mut Env, ext: EntityId, target: TypeId, binders: &[IdentifierId]) {
    env.bind(f.s.common.self_type, CtValue::Type(target));
    for (i, &b) in binders.iter().enumerate() {
        env.bind(b, CtValue::Type(f.s.types.intern(Type::Param { owner: ext, index: i as u16 })));
    }
    bind_trait_params(f, env, ext);
}

/// Binds the names of the parameters of each trait `ext` conforms to (`Rhs` of `PartialEq`): the argument the extension
/// gives, else the parameter's default. It reads `Self` and the extension's binders from `env`, so whoever rebinds
/// those (an instance of a generic extension) calls it again.
pub fn bind_trait_params(f: &Folder<'_>, env: &mut Env, ext: EntityId) {
    let Some(Header::Extension { binders, traits, .. }) = f.s.entities.header(ext) else { return };
    let self_type = f.s.common.self_type;
    let Some(&CtValue::Type(me)) = env.get(self_type) else { return };
    let values: Vec<CtValue> = binders
        .iter()
        .enumerate()
        .map(|(i, &b)| env.get(b).cloned().unwrap_or_else(|| CtValue::Type(f.s.types.intern(Type::Param { owner: ext, index: i as u16 }))))
        .collect();
    for &written in traits {
        let Type::Nominal { entity, args } = f.s.types.get(written).clone() else { continue };
        let Some(Header::Trait(of)) = f.s.entities.header(entity) else { continue };
        for (i, p) in of.params.iter().enumerate() {
            // the extension's own names win
            if p.name == self_type || binders.contains(&p.name) {
                continue;
            }
            let value = match args.get(i) {
                Some(&CtValue::Type(t)) if t != f.s.types.deferred() => CtValue::Type(crate::types::subst::subst(f.s, t, ext, &values)),
                Some(CtValue::Type(_)) | None => {
                    let Some(default) = p.default else { continue };
                    let mut defaults = Env::new(f.s.entities.get(entity).file);
                    defaults.bind(self_type, CtValue::Type(me));
                    let Ok(value) = Folder::new(f.s, f.stages).fold(&defaults, default) else { continue };
                    value
                }
                Some(given) => given.clone(),
            };
            env.bind(p.name, value);
        }
    }
}

/// What `??` sees of an `Option(T)` or a `Result(T, E)`.
#[derive(Clone, Copy)]
pub struct Fallible {
    /// The variant that holds the value (`some`, `ok`), and the other one (`none`, `err`).
    pub value_variant: u32,
    pub other_variant: u32,
    pub value: TypeId,
    /// The error of a `Result`; an `Option` has none.
    pub error: Option<TypeId>,
}

impl Fallible {
    pub fn of(s: &crate::session::Session, ty: TypeId) -> Option<Fallible> {
        let crate::types::ty::Type::Nominal { entity, args } = s.types.get(ty) else {
            return None;
        };
        let type_at = |i: usize| match args.get(i) {
            Some(crate::comptime::value::CtValue::Type(t)) => Some(*t),
            _ => None,
        };
        let (value_name, other_name, error) = if Some(*entity) == s.well_known.option {
            (s.common.some, s.common.none, None)
        } else if Some(*entity) == s.well_known.result {
            (s.common.ok, s.common.err, Some(type_at(1)?))
        } else {
            return None;
        };
        let Some(Header::Enum(h)) = s.entities.header(*entity) else {
            return None;
        };
        let place = |name| h.variants.iter().position(|v| v.name == name).map(|i| i as u32);
        Some(Fallible {
            value_variant: place(value_name)?,
            other_variant: place(other_name)?,
            value: type_at(0)?,
            error,
        })
    }
}
