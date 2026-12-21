//! The folder: compile-time expressions computed from the tree, before lowering and the VM can run code (the "pure"
//! tier of the compile-time model). It computes what headers need: constants (`i32 :: SInt(32)`), the types of
//! parameters, fields and results, and the arguments of generic types.
//!
//! It knows names, literals, `.member`s, a function's parameters, integer and boolean operators, the compiler's type
//! builders (`builtin.integer.make`, ...), generic types applied to arguments (`Pair(i32)`), and calls to functions
//! whose body is one expression (`SInt :: fn($N: usize, ...) -> type = builtin.integer.make(...)`), memoized per
//! function and arguments. Anything else (a block body, `#if`, a loop) needs the VM and is reported as such.
//!
//! What it needs from other units it asks for by key: a name's module at `Declared`, a constant's or a function's
//! `Header`. A key not reached yet stops the fold (`Stop::Wait`); the task waits for it and folds again.

use dark_lang_adt::map::ConcurrentMap;
use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_common::value_store::IdentifierId;
use smallvec::SmallVec;

use super::code::BlockFlow;
use super::value::{CtCode, CtKeyPath, CtValue, KeyPathStep};
use crate::ids::{EntityId, FileId, TypeId};
use crate::names::scope::{Lookup, Offered, lookup, offered, suggest_in_scope};
use crate::session::Session;
use crate::syntax::forms::BuiltinForm;
use crate::syntax::{NodeId, NodeKind as K, Tok, Tokens, Tree};
use crate::types::header::Header;
use crate::types::ty::{FloatFormat, Type};
use crate::units::entity::{EntityKind, Import};
use crate::units::{EntityStage, FileStage, Key, Stages, UnitId};

/// How deep calls may nest: deeper is an error, not a stack overflow.
const MAX_DEPTH: u32 = 64;

/// Why a fold stopped without a value.
#[derive(Debug, PartialEq, Eq)]
pub enum Stop {
    /// It needs this key: wait for it and fold again.
    Wait(Key),
    /// It can't be computed: the reason is in the folder's problems, or a unit it needs failed (and reported).
    Failed,
    /// In a signature (`Folder::generic`): it needs the binders' values, so it is computed at each call.
    Generic,
}

/// What went wrong, for the task to report once its header is done (a fold that waits is run again, so nothing is
/// reported while it may still be).
#[derive(Debug, PartialEq, Eq)]
pub enum Problem {
    UnknownName {
        name: String,
        suggestion: Option<String>,
    },
    AmbiguousName {
        name: String,
    },
    NotCompileTime {
        name: String,
    },
    NotAType,
    /// An `enum`'s value (its variant named) that is missing, repeated, on a payload variant, of another type, or on an
    /// open enum.
    EnumValueNeeded(String),
    EnumValueTwice { variant: String, first: String },
    EnumValuePayload(String),
    EnumValueType { variant: String, ty: String },
    EnumOpenValue(String),
    NeedsVm,
    /// A compile-time `#ir` snippet trapped during VM evaluation (e.g. `cf.assert` failure).
    ComptimeFailed(String),
    UnknownBuilder {
        path: String,
    },
    BadArguments {
        what: String,
    },
    /// A `where` that is false: of what, and why.
    WhereFalse {
        of: String,
        why: Vec<String>,
    },
    /// A `#[...]` mark that names no tag, or whose arguments aren't the tag's.
    Tag {
        what: String,
    },
    TooDeep,
    /// Written right, but what it makes isn't built yet.
    NotBuiltYet(&'static str),
    /// `@export` on a generic function (named).
    ExportGeneric(String),
    TwoContexts(String),
    ContextNotLast(String),
    /// `@export(x)` where `x` is no string.
    ExportName,
    /// `@export` with bad arguments or a `cc = .naked` function whose body isn't `#ir`: what it takes, and the help.
    ExportArguments(&'static str, String),
    /// `@extern` on a function with a body (named).
    ExternBody(String),
    /// `@extern(x)` where `x` names no `@library` (named).
    ExternLibrary(String),
    /// `@extern` with arguments that aren't a library, `name = "..."` and `cc = .c`: what it takes, and the help.
    ExternArguments(&'static str, String),
    /// `@library(x)` where `x` is no string.
    LibraryName,
    /// A name after `trait:` or `extend T:` that is no trait (named).
    NotATrait(String),
    /// `extend T: Tr { }` without what `Tr` (or a trait it refines) requires: the type, the trait, the missing names, and a
    /// stub for each as the trait declares it.
    MissingMembers {
        ty: String,
        tr: String,
        names: Vec<String>,
        stubs: Vec<String>,
        fields: Vec<String>,
        unmet: Vec<String>,
    },
    /// A type marked both `@copy` and `@pinned` (directly or via a `@pinned` field/variant).
    PinnedCopyConflict(String),
    /// A bare trait or type predicate used as a runtime parameter type without `some`.
    TraitParamNeedsSome {
        name: String,
        is_trait: bool,
    },
    /// `some T` where `T` is a concrete type or `$T` binder rather than a trait or type predicate.
    SomeNeedsBound {
        ty: String,
    },
    /// An extra or disallowed member/statement inside a trait conformance `extend T: Tr { ... }` block.
    UnexpectedTraitMember {
        detail: String,
        help: String,
    },
    /// Invalid `@drop` or `@drop(.explicit)` attribute placement, signature, or conflict (`E337`).
    InvalidDropAttr {
        message: dark_lang_diagnostics::annotated_string::AnnotatedString,
        found_label: dark_lang_diagnostics::annotated_string::AnnotatedString,
        help: dark_lang_diagnostics::annotated_string::AnnotatedString,
        note: Option<(TokenIndex, Option<NodeId>, dark_lang_diagnostics::annotated_string::AnnotatedString)>,
        fix: Option<dark_lang_diagnostics::basic::Fix>,
    },
    /// Invalid `Copy` / `~Copy` declaration, assertion failure, or removed `@copy` attribute (`E341`).
    InvalidCopyDecl {
        message: dark_lang_diagnostics::annotated_string::AnnotatedString,
        found_label: dark_lang_diagnostics::annotated_string::AnnotatedString,
        help: dark_lang_diagnostics::annotated_string::AnnotatedString,
        note: Option<(TokenIndex, Option<NodeId>, dark_lang_diagnostics::annotated_string::AnnotatedString)>,
        fix: Option<dark_lang_diagnostics::basic::Fix>,
    },
}

/// A problem and where it is.
#[derive(Debug)]
pub struct Located {
    pub file: FileId,
    pub at: TokenIndex,
    /// Optional CST node whose full single-line span should be underlined and inspected for rich context.
    pub node: Option<NodeId>,
    pub problem: Problem,
}

enum GenericSlotResult {
    Partial(super::value::CtPartial),
    Complete(Vec<CtValue>),
}

/// Where an expression is folded: its file, the declaration it belongs to, and the names bound there (a function's
/// parameters, a generic type's `$` parameters).
#[derive(Clone)]
pub struct Env {
    pub file: FileId,
    pub vars: SmallVec<[(IdentifierId, CtValue); 4]>,
    /// Optional declared `TypeId`s for typed compile-time bindings (e.g. `n: i64`, `labels: Slice(Label)`),
    /// preserved across `#insert(n)` splices so scalar literals keep their exact type.
    pub(crate) var_types: SmallVec<[(IdentifierId, TypeId); 4]>,
    /// Positional shorthand closure arguments (`$0`, `$1`, ...) when folding comptime closures (`Schema.filter`/`map`).
    pub(crate) pos_args: SmallVec<[CtValue; 2]>,
    /// Concrete return type of the enclosing compile-time function/method, used by `#ir` without an explicit `-> R`.
    pub(crate) expected_ret_ty: Option<TypeId>,
}

impl Env {
    #[inline]
    pub fn new(file: FileId) -> Self {
        Env {
            file,
            vars: SmallVec::new(),
            var_types: SmallVec::new(),
            pos_args: SmallVec::new(),
            expected_ret_ty: None,
        }
    }

    #[inline]
    pub fn bind(&mut self, name: IdentifierId, value: CtValue) {
        self.vars.push((name, value));
    }

    #[inline]
    pub(crate) fn bind_typed(&mut self, name: IdentifierId, value: CtValue, ty: TypeId) {
        self.vars.push((name, value));
        self.var_types.push((name, ty));
    }

    #[inline]
    pub(crate) fn get(&self, name: IdentifierId) -> Option<&CtValue> {
        self.vars
            .iter()
            .rev()
            .find(|(n, _)| *n == name)
            .map(|(_, v)| v)
    }

    #[inline]
    pub(crate) fn get_type(&self, name: IdentifierId) -> Option<TypeId> {
        self.var_types
            .iter()
            .rev()
            .find(|(n, _)| *n == name)
            .map(|&(_, t)| t)
    }
}

/// A type function's results, by (function, arguments): one application is computed once (`TypeFnMemo`).
/// Uses `SmallVec<[CtValue; 4]>` so lookups with <=4 arguments allocate nothing on the heap.
#[derive(Default)]
pub struct CallMemo {
    results: ConcurrentMap<(EntityId, SmallVec<[CtValue; 4]>), CtValue>,
    const_tys: ConcurrentMap<(EntityId, SmallVec<[CtValue; 4]>), TypeId>,
    /// Reverse index for type-returning comptime functions: `(fn_entity, result_ty) -> args`,
    /// enabling `extend F($A, $B)` to match any type produced by calling `F(a, b)` without an `@extractor`.
    pub(crate) type_reverse: ConcurrentMap<(EntityId, TypeId), SmallVec<[CtValue; 4]>>,
}

impl CallMemo {
    #[inline]
    pub(crate) fn record_result(&self, key: (EntityId, SmallVec<[CtValue; 4]>), val: CtValue) {
        if let CtValue::Type(t) = val
            && !key.1.is_empty()
            && !self.type_reverse.contains_key(&(key.0, t))
        {
            self.type_reverse.insert((key.0, t), key.1.clone());
        }
        self.results.insert(key, val);
    }
}

/// A runtime/comptime control-flow escape block triggered during compile-time evaluation
/// (for example, the diverging fallback block of `expr ?? { return ... }` or `expr ?? { |e| ... }`).
pub(crate) struct CtEscape {
    pub body: NodeId,
    pub bindings: SmallVec<[(IdentifierId, CtValue); 2]>,
}

/// Whether `root` contains a control-flow exit (`return`, `break`, `continue`, `#continue`, `#break`)
/// not nested inside an inner function/closure literal.
fn block_has_escape(tree: &Tree, root: NodeId) -> bool {
    match tree.kind(root) {
        K::Fn | K::Closure | K::MoveClosure => false,
        K::Return | K::Break | K::Continue => true,
        K::Form
            if matches!(
                tree.builtin_form(root),
                Some(BuiltinForm::CtContinue | BuiltinForm::CtBreak)
            ) =>
        {
            true
        }
        _ => tree.nodes(root).any(|c| block_has_escape(tree, c)),
    }
}

pub struct Folder<'a> {
    pub s: &'a Session,
    pub(crate) stages: &'a Stages,
    /// Optional mutable handle to `Session::check_caches` (supplied by `HeaderTask`), so repeated lookups and plain
    /// type names (`i32`, `Point`, `Shape`) are cached and shared with `CheckTask`.
    pub(crate) caches: Option<&'a mut crate::check::CheckCaches>,
    pub problems: Vec<Located>,
    /// User-emitted compile-time diagnostics (`core.diag.Diag.emit()` / `core.meta.report(...)`).
    pub emitted_diags: Vec<super::diag::EmittedDiag>,
    /// A `where` clause is being folded: there `x == 1 | 2` is "one of".
    pub(crate) in_where: bool,
    depth: u32,
    /// Folding a signature: what needs a binder's value stops with `Stop::Generic` rather than an error.
    pub generic: bool,
    /// Speculative fold whose problems are discarded (e.g. `decide_arm`): skip expensive "did you mean?" suggestion scans.
    pub silent: bool,
    /// Folding a local type annotation or ascription: `_` folds to `Type::Deferred` for bidirectional inference.
    pub allow_infer: bool,
    /// Folding an extension's target (`extend Pair($T)`): its binders, each a parameter of the extension, by name.
    pub binders: Option<(EntityId, Vec<IdentifierId>)>,
    /// The first index the binders get (a function's binders nested in its parameters' types come after its parameters).
    pub binder_base: u16,
    /// True while folding a function parameter signature where nested `some Trait` is allowed.
    pub allow_nested_some: bool,
    /// Trait/predicate bounds collected from nested `some Trait` inside function parameters.
    pub nested_bounds: Vec<(u16, EntityId, Box<[CtValue]>)>,
    /// `(ty, name)` currently being inferred by `traits::inferred_assoc_of` (guards against cyclic self-references).
    pub(crate) inferring_assocs: SmallVec<[(TypeId, IdentifierId); 4]>,
    pub(crate) checking_exts: SmallVec<[(EntityId, TypeId); 4]>,
    /// `(trait_entity, ty)` currently being checked by `Send`/`Sync` structural auto-trait derivation.
    pub(crate) checking_auto_traits: SmallVec<[(EntityId, TypeId); 8]>,
    /// Set whenever a cycle guard (`checking_exts` or `inferring_assocs`) forces an early conservative return;
    /// prevents caching a cycle-dependent negative result while keeping non-cyclic sub-queries cached.
    pub(crate) cycle_hit: bool,
    /// Temporary `(ty, name, value)` bindings active while folding trait requirement signatures against inferred assocs.
    pub(crate) assoc_overrides: SmallVec<[(TypeId, IdentifierId, CtValue); 4]>,
    /// Optional caller file used when evaluating trait satisfaction inside a helper predicate or `fn.trait` condition
    /// so caller-visible extensions on foreign/primitive types are respected.
    pub(crate) call_site_file: Option<FileId>,
    /// Concrete `TypeId` produced by the most recent `fold` call (from suffixes, ascriptions, typed bindings, `#ir`, or typed calls).
    pub(crate) last_expr_ty: Option<TypeId>,
    /// Enclosing parameter's `Access` mode (`0 = .in`, `1 = .inout`, `2 = .move`), used to infer `_` in trait bounds
    /// like `p: inout some Deref(_)` or `where Deref(P, _, .unsafe)`.
    pub(crate) inferred_access: Option<u8>,
    /// Whether `??` inside a function-body comptime binding (`x :: expr`, `pat :: expr else {}`)
    /// may escape via a diverging runtime/comptime fallback block (`{ return ... }`, `{ #continue }`, etc.).
    pub(crate) allow_ct_escape: bool,
    /// Populated when `allow_ct_escape` is true and a `??` hits a diverging fallback block.
    pub(crate) ct_escape: Option<CtEscape>,
}

impl<'a> Folder<'a> {
    #[inline]
    pub fn new(s: &'a Session, stages: &'a Stages) -> Self {
        Folder {
            s,
            stages,
            caches: None,
            problems: Vec::new(),
            emitted_diags: Vec::new(),
            in_where: false,
            depth: 0,
            generic: false,
            silent: false,
            allow_infer: false,
            binders: None,
            binder_base: 0,
            allow_nested_some: false,
            nested_bounds: Vec::new(),
            inferring_assocs: SmallVec::new(),
            checking_exts: SmallVec::new(),
            checking_auto_traits: SmallVec::new(),
            cycle_hit: false,
            assoc_overrides: SmallVec::new(),
            call_site_file: None,
            last_expr_ty: None,
            inferred_access: None,
            allow_ct_escape: false,
            ct_escape: None,
        }
    }

    #[inline]
    pub fn with_caches(
        s: &'a Session,
        stages: &'a Stages,
        caches: &'a mut crate::check::CheckCaches,
    ) -> Self {
        Folder {
            s,
            stages,
            caches: Some(caches),
            problems: Vec::new(),
            emitted_diags: Vec::new(),
            in_where: false,
            depth: 0,
            generic: false,
            silent: false,
            allow_infer: false,
            binders: None,
            binder_base: 0,
            allow_nested_some: false,
            nested_bounds: Vec::new(),
            inferring_assocs: SmallVec::new(),
            checking_exts: SmallVec::new(),
            checking_auto_traits: SmallVec::new(),
            cycle_hit: false,
            assoc_overrides: SmallVec::new(),
            call_site_file: None,
            last_expr_ty: None,
            inferred_access: None,
            allow_ct_escape: false,
            ct_escape: None,
        }
    }

    /// Fast-path lookup for a plain file-level type name (`K::Name`) not shadowed by `env`.
    #[inline]
    pub fn cached_type_name(&self, env: &Env, n: NodeId) -> Option<TypeId> {
        let tree = self.tree(env.file);
        if tree.kind(n) != K::Name {
            return None;
        }
        let at = tree.token(n)?;
        let id = self.tokens(env.file).get_identifier(at);
        if env.get(id).is_some() {
            return None;
        }
        match self.caches.as_deref() {
            Some(c) => c.type_names.get(&(env.file, id)).copied(),
            None => self.s.check_caches.type_names.get(&(env.file, id)).copied(),
        }
    }

    /// Caches a file-level plain type name (`K::Name`) resolved outside `env`.
    #[inline]
    pub fn cache_type_name(&mut self, env: &Env, n: NodeId, ty: TypeId) {
        if self.caches.is_none() {
            return;
        }
        let tree = self.tree(env.file);
        if tree.kind(n) != K::Name {
            return;
        }
        if let Some(at) = tree.token(n) {
            let id = self.tokens(env.file).get_identifier(at);
            if env.get(id).is_none()
                && let Some(c) = self.caches.as_deref_mut()
            {
                c.type_names.insert((env.file, id), ty);
            }
        }
    }

    /// `n` as a type: a value that isn't one is a problem.
    pub fn ty(&mut self, env: &Env, n: NodeId) -> Result<TypeId, Stop> {
        let ty = self.ty_written(env, n)?;
        self.with_defaults(ty)
    }

    /// `n` as a type as written: a bare generic stays its constructor.
    fn ty_written(&mut self, env: &Env, n: NodeId) -> Result<TypeId, Stop> {
        let tree = self.tree(env.file);
        if tree.kind(n) == K::Name
            && let Some(at) = tree.token(n)
        {
            let id = self.tokens(env.file).get_identifier(at);
            if self.allow_infer && id == self.s.common.wildcard {
                return Ok(self.s.types.deferred());
            }
            if env.get(id).is_none() {
                if let Some(caches) = self.caches.as_deref() {
                    if let Some(&ty) = caches.type_names.get(&(env.file, id)) {
                        return Ok(ty);
                    }
                } else if let Some(&ty) = self.s.check_caches.type_names.get(&(env.file, id)) {
                    return Ok(ty);
                }
                let ty = match self.name(env, n, id)? {
                    CtValue::Type(t) => t,
                    CtValue::Partial(p) if self.allow_infer => {
                        return self.partial_as_infer_type(env, n, &p);
                    }
                    CtValue::Partial(p) => {
                        return self.partial_with_defaults(env, n, &p);
                    }
                    CtValue::Function(f)
                        if crate::types::traits::is_trait(self.s.entities.get(f).kind) =>
                    {
                        self.s.entities.nominal_type(f, &self.s.types)
                    }
                    _ => return self.fail(env, n, Problem::NotAType),
                };
                if let Some(caches) = self.caches.as_deref_mut() {
                    caches.type_names.insert((env.file, id), ty);
                }
                return Ok(ty);
            }
        }
        match self.fold(env, n)? {
            CtValue::Type(t) => Ok(t),
            CtValue::Partial(p) if self.allow_infer => self.partial_as_infer_type(env, n, &p),
            CtValue::Partial(p) => self.partial_with_defaults(env, n, &p),
            CtValue::Function(f) if crate::types::traits::is_trait(self.s.entities.get(f).kind) => {
                Ok(self.s.entities.nominal_type(f, &self.s.types))
            }
            _ => self.fail(env, n, Problem::NotAType),
        }
    }

    fn partial_as_infer_type(
        &mut self,
        env: &Env,
        n: NodeId,
        p: &super::value::CtPartial,
    ) -> Result<TypeId, Stop> {
        use super::value::CtPartialSlot;
        let kind = self.s.entities.get(p.target).kind;
        if !matches!(kind, EntityKind::Struct | EntityKind::Enum | EntityKind::Union) {
            return self.fail(env, n, Problem::NotAType);
        }
        let deferred = CtValue::Type(self.s.types.deferred());
        let args: Box<[CtValue]> = p
            .slots
            .iter()
            .map(|s| match s {
                CtPartialSlot::Bound(v) => v.clone(),
                CtPartialSlot::Hole(_) => deferred.clone(),
            })
            .collect();
        Ok(self.s.types.intern(Type::Nominal { entity: p.target, args }))
    }

    pub(crate) fn partial_with_defaults(
        &mut self,
        env: &Env,
        n: NodeId,
        p: &super::value::CtPartial,
    ) -> Result<TypeId, Stop> {
        use super::value::CtPartialSlot;
        let kind = self.s.entities.get(p.target).kind;
        if !matches!(kind, EntityKind::Struct | EntityKind::Enum | EntityKind::Union) {
            return self.fail(env, n, Problem::NotAType);
        }
        let params: SmallVec<[(IdentifierId, Option<NodeId>); 4]> = match self.header(p.target)? {
            Header::Record(r) => r.params.iter().map(|gp| (gp.name, gp.default)).collect(),
            Header::Enum(e) => e.params.iter().map(|gp| (gp.name, gp.default)).collect(),
            _ => return self.fail(env, n, Problem::NotAType),
        };
        let mut inner = Env::new(self.s.entities.get(p.target).file);
        let mut values = Vec::with_capacity(p.slots.len());
        for (slot, &(pname, def)) in p.slots.iter().zip(&params) {
            match slot {
                CtPartialSlot::Bound(v) => {
                    inner.bind(pname, v.clone());
                    values.push(v.clone());
                }
                CtPartialSlot::Hole(_) => {
                    let Some(def_node) = def else {
                        return self.fail(env, n, Problem::NotAType);
                    };
                    let v = self.fold(&inner, def_node)?;
                    inner.bind(pname, v.clone());
                    values.push(v);
                }
            }
        }
        match self.instantiate_nominal(env, n, p.target, values)? {
            CtValue::Type(ty) => Ok(ty),
            _ => self.fail(env, n, Problem::NotAType),
        }
    }

    /// A generic struct, enum or union written bare in a type position (`a: Vec2`) is its default instance (`Vec2(f32)`)
    /// when every parameter has a default; `Vec2(_)` asks for inference instead. Anything else is returned as it is.
    /// The defaults are read from the declaration's tree, not its header, so a type that names itself bare in its own
    /// fields does not wait on itself.
    pub fn with_defaults(&mut self, ty: TypeId) -> Result<TypeId, Stop> {
        let Type::Nominal { entity, args } = self.s.types.get(ty) else { return Ok(ty) };
        if !args.is_empty() {
            return Ok(ty);
        }
        let entity = *entity;
        let key = (entity, SmallVec::<[CtValue; 2]>::new());
        if let Some(c) = self.caches.as_deref()
            && let Some(&t) = c.nominal_inst.get(&key)
        {
            return Ok(t);
        }
        let Some(defaults) = crate::types::header::param_defaults(self.s, entity) else { return Ok(ty) };
        let file = self.s.entities.get(entity).file;
        let mut inner = Env::new(file);
        let mut values = Vec::with_capacity(defaults.len());
        for (name, default) in defaults {
            let v = self.fold(&inner, default)?;
            inner.bind(name, v.clone());
            values.push(v);
        }
        let t = self.s.types.intern(Type::Nominal { entity, args: values.into() });
        if let Some(c) = self.caches.as_deref_mut() {
            c.nominal_inst.insert(key, t);
        }
        Ok(t)
    }

    /// `n` as a type, or the error type when it can't be one (reported): what a header keeps going with.
    pub fn ty_or_error(&mut self, env: &Env, n: NodeId) -> Result<TypeId, Stop> {
        match self.ty(env, n) {
            Err(Stop::Failed | Stop::Generic) => Ok(self.s.types.error()),
            other => other,
        }
    }

    /// Whether a value is (or holds) a binder not known yet: what a signature can't compute.
    #[inline]
    pub(super) fn is_generic(&self, v: &CtValue) -> bool {
        match v {
            CtValue::Param { .. } => true,
            CtValue::Type(t) | CtValue::Typed(t) => {
                matches!(
                    self.s.types.get(*t),
                    Type::Param { .. } | Type::Dependent { .. } | Type::Deferred
                )
            }
            CtValue::Array(items) | CtValue::Tuple(items) => {
                items.iter().any(|x| self.is_generic(x))
            }
            _ => false,
        }
    }

    /// In a signature, a value that needs a binder stops the fold there: the expression is computed at each call.
    #[inline]
    pub(crate) fn generic_stop(&self, values: &[CtValue]) -> Result<(), Stop> {
        if self.generic && values.iter().any(|v| self.is_generic(v)) {
            return Err(Stop::Generic);
        }
        Ok(())
    }

    /// Folds a character literal into either `CtValue::Int` (when expected to be an integer like `u8`)
    /// or `CtValue::Record([(raw, CtValue::Int(code))])` matching `core.char.char`'s transparent layout.
    /// `b'a'` folds to its byte, a `u8`.
    fn fold_byte_value(&mut self, ch: char) -> CtValue {
        self.last_expr_ty = Some(self.s.types.intern(Type::Int { bits: 8, lanes: 1, signed: false, scalable: false }));
        CtValue::Int(i128::from(ch as u32))
    }

    fn fold_char_value(&mut self, ch: char, expected: Option<TypeId>) -> CtValue {
        let code = i128::from(ch as u32);
        if let Some(exp) = expected
            && matches!(
                self.s.types.get(exp),
                Type::Int { .. } | Type::Index { .. } | Type::Within { .. }
            )
        {
            self.last_expr_ty = Some(exp);
            return CtValue::Int(code);
        }
        if let Some(char_ent) = self.s.well_known.char_type {
            let char_ty = self.s.entities.nominal_type(char_ent, &self.s.types);
            self.last_expr_ty = Some(char_ty);
            let raw_id = self.s.stores.identifiers().intern("raw");
            return CtValue::Record(std::sync::Arc::from([(raw_id, CtValue::Int(code))]));
        }
        CtValue::Int(code)
    }

    pub fn fold(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        self.last_expr_ty = None;
        let tree = self.tree(env.file);
        // a computed argument (section 3): what it came to when it ran at compile time
        if let Some(e) = self.s.entities.computed(env.file, n) {
            return match self.computed(e) {
                Ok(Some(v)) => {
                    if let Some(ty) = self.s.sides.get(&env.file).and_then(|s| s.ty(n)) {
                        self.last_expr_ty = Some(ty);
                    }
                    Ok(v.clone())
                }
                Ok(None) => Err(Stop::Failed),
                Err(Stop::Wait(k)) => Err(Stop::Wait(k)),
                Err(Stop::Failed) if self.s.entities.is_implicit_comptime(e) => {
                    self.fail(env, n, Problem::NeedsVm)
                }
                Err(other) => Err(other),
            };
        }
        match tree.kind(n) {
            K::Str => {
                let tokens = self.tokens(env.file);
                let at = tree.token(n).expect("a literal's token");
                if tokens.get_kind(at) != Tok::StringLiteral {
                    return self.fail(env, n, Problem::NeedsVm);
                }
                let text = self
                    .s
                    .stores
                    .string_literals()
                    .get(tokens.get_string_literal(at))
                    .to_string();
                Ok(CtValue::Bytes(text.into_bytes().into()))
            }
            K::Char => {
                let tokens = self.tokens(env.file);
                let at = tree.token(n).expect("a char literal's token");
                if tokens.get_kind(at) != Tok::CharLiteral {
                    return self.fail(env, n, Problem::NeedsVm);
                }
                let ch = tokens.get_char_literal(at);
                if crate::syntax::is_byte_literal(tokens, at) {
                    return Ok(self.fold_byte_value(ch));
                }
                Ok(self.fold_char_value(ch, None))
            }
            K::Int => self.int(env, n),
            K::Real => self.real(env, n),
            K::Bool => {
                let at = tree.token(n).expect("a literal's token");
                self.last_expr_ty = Some(self.s.types.intern(Type::Mask {
                    lanes: 1,
                    scalable: false,
                }));
                Ok(CtValue::Bool(
                    self.tokens(env.file).get_kind(at) == Tok::TrueLiteral,
                ))
            }
            K::Hole if self.allow_infer => Ok(CtValue::Type(self.s.types.deferred())),
            K::Name => {
                let (name, _) = self.ident(env.file, n);
                let val = self.name(env, n, name)?;
                if let Some(ty) = env.get_type(name) {
                    self.last_expr_ty = Some(ty);
                }
                Ok(val)
            }
            K::ImplicitMember => {
                let at = tree.tokens(n).find(|&t| {
                    matches!(
                        self.tokens(env.file).get_kind(t),
                        Tok::Identifier | Tok::RawIdentifier
                    )
                });
                match at {
                    Some(at) => Ok(CtValue::Member(self.tokens(env.file).get_identifier(at))),
                    None => self.fail(env, n, Problem::NeedsVm),
                }
            }
            K::Member => {
                let base_node = tree.child(n, 0);
                let field_node = tree.child(n, 1);
                if let Some(ftok) = tree.token(field_node)
                    && matches!(
                        self.tokens(env.file).get_kind(ftok),
                        Tok::Identifier | Tok::RawIdentifier
                    )
                {
                    let name = self.tokens(env.file).get_identifier(ftok);
                    if let Some(val) = self.try_type_info_field(env, n, base_node, name)? {
                        return Ok(val);
                    }
                    if let Some(val) = self.try_trait_assoc_projection(env, n, base_node, name)? {
                        return Ok(val);
                    }
                    let base = if let Some(m) = self.resolve_package_module_path(env, base_node)? {
                        self.last_expr_ty = None;
                        CtValue::Module(m)
                    } else {
                        self.fold(env, base_node)?
                    };
                    let base_ty = self.last_expr_ty;
                    self.member_with_ty(env, n, base, base_ty, name)
                } else {
                    self.fail(env, n, Problem::NeedsVm)
                }
            }
            K::Capture => self.fold(env, tree.child(n, 0)),
            K::Attributed => self.fold(env, tree.child(n, 1)),
            K::Directive => Ok(CtValue::Tuple(std::sync::Arc::from([]))),
            K::Call => self.call(env, n),
            K::FnType => self.fn_type(env, n, 0, 1, tree.is_thin_fn_type(n), tree.is_contextless_fn_type(n), tree.is_once_fn_type(n)),
            // A bodiless `fn(...) -> R` or `fn.thin(...) -> R` parsed in expression/argument position (e.g. `Option(fn.thin(Ptr(u8)) -> ())`).
            K::Fn if tree.kind(tree.child(n, 4)) == K::None => {
                let flavour = tree.child(n, 0);
                let (thin, once) = if tree.kind(flavour) == K::None {
                    (false, false)
                } else {
                    let mut names = tree.nodes(flavour);
                    let first = names.next();
                    let extra = names.next();
                    if extra.is_none()
                        && let Some(nm) = first
                    {
                        let id = self.ident(env.file, nm).0;
                        if id == self.s.common.thin {
                            (true, false)
                        } else if self.s.stores.identifiers().get(id) == "once" {
                            (false, true)
                        } else {
                            return self.fail(env, flavour, Problem::NotAType);
                        }
                    } else {
                        return self.fail(env, flavour, Problem::NotAType);
                    }
                };
                self.fn_type(env, n, 1, 2, thin, false, once)
            }
            // `$T` in an extension's target: the extension's parameter
            K::Binder | K::BakeBinder if self.binders.is_some() => {
                let name = self.ident(env.file, tree.child(n, 0)).0;
                let (owner, names) = self.binders.as_mut().expect("binders");
                let index = match names.iter().position(|&b| b == name) {
                    Some(i) => i,
                    None => {
                        names.push(name);
                        names.len() - 1
                    }
                };
                let owner = *owner;
                let index = self.binder_base + index as u16;
                Ok(CtValue::Type(
                    self.s.types.intern(Type::Param { owner, index }),
                ))
            }
            K::Binder | K::BakeBinder => {
                let name = self.ident(env.file, tree.child(n, 0)).0;
                match env.get(name) {
                    Some(v) => Ok(v.clone()),
                    None => self.fail(env, n, Problem::NeedsVm),
                }
            }
            K::SomeType if self.allow_nested_some && self.binders.is_some() => {
                let inner = tree.child(n, 0);
                let inner_val = self.fold(env, inner)?;
                let bound_opt = match &inner_val {
                    CtValue::Type(t) => match self.s.types.get(*t).clone() {
                        Type::Nominal { entity, args }
                            if crate::types::traits::is_trait(self.s.entities.get(entity).kind) =>
                        {
                            Some((entity, args))
                        }
                        _ => None,
                    },
                    CtValue::Function(ent)
                        if matches!(self.s.entities.get(*ent).kind, EntityKind::Function(_)) =>
                    {
                        Some((*ent, Box::<[CtValue]>::default()))
                    }
                    _ => None,
                };
                let Some((pred, pred_args)) = bound_opt else {
                    return self.fail(
                        env,
                        n,
                        Problem::BadArguments {
                            what: "`some` here requires a trait or type predicate".into(),
                        },
                    );
                };
                let name = self
                    .s
                    .stores
                    .identifiers()
                    .intern(&format!("__some_{}", dark_lang_common::index::Index::index(&n)));
                let (owner, names) = self.binders.as_mut().expect("binders");
                let pos = match names.iter().position(|&b| b == name) {
                    Some(i) => i,
                    None => {
                        names.push(name);
                        names.len() - 1
                    }
                };
                let owner = *owner;
                let index = self.binder_base + pos as u16;
                if !self
                    .nested_bounds
                    .iter()
                    .any(|(idx, p, _)| *idx == index && *p == pred)
                {
                    self.nested_bounds.push((index, pred, pred_args));
                }
                Ok(CtValue::Type(
                    self.s.types.intern(Type::Param { owner, index }),
                ))
            }
            K::SomeType => {
                self.fail(
                    env,
                    n,
                    Problem::BadArguments {
                        what: "`some` trait type is only allowed in function parameters or return types; use a concrete type, `$U where Trait(U)`, or `Box(Dyn(Trait))`".into(),
                    },
                )
            }
            K::Within => self.fold_within(env, n),
            K::ArrayType => self.fold_array_type(env, n),
            K::SliceType => self.fold_slice_type(env, n),
            K::TensorType => self.fold_tensor_type(env, n),
            K::VecType => self.fold_vec_type(env, n),
            K::Dict => self.fold_dict_type(env, n),
            K::Binary => self.binary(env, n),
            K::Is | K::NotIs => {
                let lhs = tree.child(n, 0);
                let pat = tree.child(n, 1);
                let val = self.fold(env, lhs)?;
                let mut tmp = env.clone();
                let matched = self.match_ct_pattern(&mut tmp, pat, &val)?;
                Ok(CtValue::Bool(if tree.kind(n) == K::Is { matched } else { !matched }))
            }
            K::Param => self.param_choice(env, n),
            K::Prefix => self.prefix(env, n),
            K::Postfix => {
                let base_node = tree.child(n, 0);
                let op_tok = tree.tokens(n).find(|&tok| {
                    matches!(
                        self.tokens(env.file).get_kind(tok),
                        Tok::Operator | Tok::Star | Tok::Identifier
                    )
                });
                if let Some(tok) = op_tok
                    && self.tokens(env.file).get_token_text(tok).as_ref() == ".*"
                {
                    let inner = self.fold(env, base_node)?;
                    if let CtValue::Ptr(crate::comptime::value::CtPtr::Value(v)) = inner {
                        return Ok((*v).clone());
                    }
                }
                self.fail(env, n, Problem::NeedsVm)
            }
            K::Paren => self.fold(env, tree.child(n, 0)),
            // `unsafe { e }`: its block's value (what it allows is checked, not computed)
            K::Unsafe => self.fold(env, tree.child(n, 0)),
            K::Suffixed => {
                let lit = tree.child(n, 0);
                let suffix = tree.child(n, 1);
                let (raw_id, _) = self.ident(env.file, suffix);
                let raw_str = self.s.stores.identifiers().get(raw_id).to_owned();
                let stripped_id = raw_str
                    .strip_prefix('_')
                    .filter(|s| !s.is_empty())
                    .map(|s| self.s.stores.identifiers().intern(s));
                let mut suffix_fn = None;
                for id in std::iter::once(raw_id).chain(stripped_id) {
                    match crate::names::scope::lookup_overloads(
                        &self.s.sources,
                        &self.s.entities,
                        env.file,
                        id,
                    ) {
                        Lookup::Found(ids) => {
                            if let Some(f) = ids.into_iter().find(|&e| {
                                self.s.entities.get(e).kind
                                    == EntityKind::Function(crate::units::entity::Flavour::Suffix)
                            }) {
                                suffix_fn = Some(f);
                                break;
                            }
                        }
                        Lookup::Wait(f) => return Err(self.wait_declared(f)),
                        _ => {}
                    }
                }
                if let Some(f) = suffix_fn {
                    let mut res = self.call_fn(env, n, f, &[lit])?;
                    let ret_ty = match self.header(f)? {
                        Header::Function(h) => h.result,
                        _ => None,
                    };
                    if let (Some(rt), CtValue::Int(i)) = (ret_ty, &res)
                        && matches!(
                            self.s.types.get(rt),
                            Type::Float {
                                lanes: 1,
                                scalable: false,
                                ..
                            }
                        )
                    {
                        res = CtValue::float(*i as f64);
                    }
                    self.last_expr_ty = ret_ty;
                    return Ok(res);
                }
                let mut val = self.fold(env, lit)?;
                let saved_problems = self.problems.len();
                let suffix_ty = match self.fold(env, suffix) {
                    Ok(CtValue::Type(t)) => Some(t),
                    Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                    _ => {
                        self.problems.truncate(saved_problems);
                        None
                    }
                };
                if let (Some(ty), CtValue::Int(i)) = (suffix_ty, &val)
                    && matches!(
                        self.s.types.get(ty),
                        Type::Float {
                            lanes: 1,
                            scalable: false,
                            ..
                        }
                    )
                {
                    val = CtValue::float(*i as f64);
                }
                self.last_expr_ty = suffix_ty;
                Ok(val)
            }
            K::Ascribe => {
                let val = self.fold(env, tree.child(n, 0))?;
                let ty = self.ty(env, tree.child(n, 1))?;
                self.last_expr_ty = Some(ty);
                Ok(val)
            }
            // `#run e`: `e`'s value, computed at compile time (its entity: `computed` above)
            K::Run => self.fold(env, tree.child(n, 0)),
            K::Unit => Ok(CtValue::Type(self.s.types.unit())),
            // `inout Writer` in a function type: the mode is the parameter's, the type `Writer`
            K::WithMode => self.fold(env, tree.child(n, 0)),
            K::Tuple => self.tuple_type(env, n),
            K::KeyPath => self.fold_keypath(env, n),
            K::PositionalParam => {
                let tokens = self.tokens(env.file);
                let idx = tree
                    .tokens(n)
                    .nth(1)
                    .and_then(|tok| {
                        tokens
                            .value_store
                            .get_int(&tokens.get_int_literal(tok))
                            .to_i128()
                    })
                    .and_then(|v| usize::try_from(v).ok())
                    .unwrap_or(usize::MAX);
                match env.pos_args.get(idx) {
                    Some(v) => Ok(v.clone()),
                    None => self.fail(env, n, Problem::NeedsVm),
                }
            }
            K::Quote => self.fold_quote(env, n),
            K::TokenQuote => self.fold_token_quote(env, n),
            K::Interp => self.fold_interp(env, n),
            K::Array => self.fold_array(env, n),
            K::Index => self.fold_index(env, n),
            K::StructLit | K::ImplicitStruct => self.fold_struct_lit(env, n),
            K::Block => {
                let in_core = self.s.workspace.core == Some(self.s.sources.get(env.file).package);
                if !in_core && !self.generic && env.vars.is_empty() && !self.allow_ct_escape {
                    return self.fail(env, n, Problem::NeedsVm);
                }
                let mut local = env.clone();
                match self.fold_block_flow(&mut local, n)? {
                    BlockFlow::Value(v) | BlockFlow::Return(v) => Ok(v),
                }
            }
            K::Form
                if matches!(
                    tree.builtin_form(n),
                    Some(BuiltinForm::If | BuiltinForm::CtIf)
                ) =>
            {
                let in_core = self.s.workspace.core == Some(self.s.sources.get(env.file).package);
                if !in_core && !self.generic && env.vars.is_empty() && !self.allow_ct_escape {
                    return self.fail(env, n, Problem::NeedsVm);
                }
                let mut local = env.clone();
                match self.fold_if_flow(&mut local, n)? {
                    BlockFlow::Value(v) | BlockFlow::Return(v) => Ok(v),
                }
            }
            K::Form
                if matches!(
                    tree.builtin_form(n),
                    Some(BuiltinForm::Match | BuiltinForm::CtMatch)
                ) =>
            {
                let in_core = self.s.workspace.core == Some(self.s.sources.get(env.file).package);
                if !in_core && !self.generic && env.vars.is_empty() && !self.allow_ct_escape {
                    return self.fail(env, n, Problem::NeedsVm);
                }
                let mut local = env.clone();
                match self.fold_match_flow(&mut local, n)? {
                    BlockFlow::Value(v) | BlockFlow::Return(v) => Ok(v),
                }
            }
            K::Form if tree.builtin_form(n) == Some(BuiltinForm::CtFor) => {
                let mut local = env.clone();
                match self.fold_ct_for_flow(&mut local, n)? {
                    BlockFlow::Value(v) | BlockFlow::Return(v) => Ok(v),
                }
            }
            K::Form if tree.builtin_form(n) == Some(BuiltinForm::IrSnippet) => self.fold_ir(env, n),
            _ => self.fail(env, n, Problem::NeedsVm),
        }
    }

    /// Folds `n` with an optional expected type (`expected`), resolving implicit enum variants
    /// (`.a` and `.b(args...)`) through parentheses, blocks, `if`/`#if`, and `match` arms.
    pub(crate) fn fold_expected(
        &mut self,
        env: &Env,
        n: NodeId,
        expected: Option<TypeId>,
    ) -> Result<CtValue, Stop> {
        // When a scalar float is expected on a binary op (`Y: f64 : 7 / 2`), fold both sides
        // with that float type and dispatch through `fn.op` on the VM rather than integer math.
        if let Some(exp) = expected
            && matches!(
                self.s.types.get(exp),
                Type::Float { lanes: 1, scalable: false, .. }
            )
        {
            let tree = self.tree(env.file);
            let mut m = n;
            while tree.kind(m) == K::Paren {
                m = tree.child(m, 0);
            }
            if tree.kind(m) == K::Binary {
                return self.binary_expected(env, m, expected);
            }
        }
        let v = self.fold_expected_raw(env, n, expected)?;
        // a whole number where a float is expected (`K: f32 : 3`) is that float; the checker allows only exact ones
        match (expected.map(|t| self.s.types.get(t)), v) {
            (Some(Type::Float { format, lanes: 1, scalable: false }), CtValue::Int(i)) => {
                // integer arithmetic folded here (`7 / 2`) would be the integers': the float's arithmetic is the VM's
                let mut m = n;
                let tree = self.tree(env.file);
                while tree.kind(m) == K::Paren {
                    m = tree.child(m, 0);
                }
                if tree.kind(m) == K::Binary {
                    return self.fail(env, n, Problem::NeedsVm);
                }
                self.last_expr_ty = expected;
                Ok(if *format == FloatFormat::F128 { CtValue::Float128(int_to_quad_bits(i)) } else { CtValue::float(i as f64) })
            }
            (_, v) => Ok(v),
        }
    }

    fn fold_expected_raw(
        &mut self,
        env: &Env,
        n: NodeId,
        expected: Option<TypeId>,
    ) -> Result<CtValue, Stop> {
        let Some(exp_ty) = expected else {
            return self.fold(env, n);
        };
        if matches!(self.s.types.get(exp_ty), Type::Mask { lanes: 1, scalable: false }) && self.has_trait_question(env, n)? {
            return self.fold_question(env, n);
        }
        let tree = self.tree(env.file);
        match tree.kind(n) {
            K::Char => {
                let tokens = self.tokens(env.file);
                let at = tree.token(n).expect("a char literal's token");
                if tokens.get_kind(at) != Tok::CharLiteral {
                    return self.fail(env, n, Problem::NeedsVm);
                }
                let ch = tokens.get_char_literal(at);
                if crate::syntax::is_byte_literal(tokens, at) {
                    return Ok(self.fold_byte_value(ch));
                }
                return Ok(self.fold_char_value(ch, Some(exp_ty)));
            }
            K::Paren => return self.fold_expected(env, tree.child(n, 0), Some(exp_ty)),
            K::Block => {
                let mut local = env.clone();
                let v = match self.fold_block_flow_expected(&mut local, n, Some(exp_ty))? {
                    BlockFlow::Value(v) | BlockFlow::Return(v) => v,
                };
                return self.resolve_expected_value(env, n, v, exp_ty);
            }
            K::Form
                if matches!(
                    tree.builtin_form(n),
                    Some(BuiltinForm::If | BuiltinForm::CtIf)
                ) =>
            {
                let mut local = env.clone();
                let v = match self.fold_if_flow_expected(&mut local, n, Some(exp_ty))? {
                    BlockFlow::Value(v) | BlockFlow::Return(v) => v,
                };
                return self.resolve_expected_value(env, n, v, exp_ty);
            }
            K::Form
                if matches!(
                    tree.builtin_form(n),
                    Some(BuiltinForm::Match | BuiltinForm::CtMatch)
                ) =>
            {
                let mut local = env.clone();
                let v = match self.fold_match_flow_expected(&mut local, n, Some(exp_ty))? {
                    BlockFlow::Value(v) | BlockFlow::Return(v) => v,
                };
                return self.resolve_expected_value(env, n, v, exp_ty);
            }
            K::KeyPath => {
                let wk = &self.s.well_known;
                let inferred_root = match self.s.types.get(exp_ty) {
                    Type::Nominal { entity, args }
                        if Some(*entity) == wk.key_path
                            || Some(*entity) == wk.field_path
                            || Some(*entity) == wk.member_path
                            || Some(*entity) == wk.case_path =>
                    {
                        match args.first() {
                            Some(CtValue::Type(r)) => Some(*r),
                            _ => None,
                        }
                    }
                    _ => None,
                };
                return self.fold_keypath_with_root(env, n, inferred_root);
            }
            _ => {}
        }
        if let Type::Nominal {
            entity,
            args: ty_args,
        } = self.s.types.get(exp_ty).clone()
            && self.s.entities.get(entity).kind == EntityKind::Enum
        {
            match tree.kind(n) {
                K::ImplicitMember => {
                    let at = tree.tokens(n).find(|&t| {
                        matches!(
                            self.tokens(env.file).get_kind(t),
                            Tok::Identifier | Tok::RawIdentifier
                        )
                    });
                    if let Some(at) = at {
                        let mname = self.tokens(env.file).get_identifier(at);
                        if let Some(v) = self.variant(env, n, entity, mname)? {
                            self.last_expr_ty = Some(exp_ty);
                            return Ok(v);
                        }
                    }
                }
                K::Call if tree.kind(tree.child(n, 0)) == K::ImplicitMember => {
                    let callee = tree.child(n, 0);
                    let at = tree.tokens(callee).find(|&t| {
                        matches!(
                            self.tokens(env.file).get_kind(t),
                            Tok::Identifier | Tok::RawIdentifier
                        )
                    });
                    if let Some(at) = at {
                        let mname = self.tokens(env.file).get_identifier(at);
                        if let Some(CtValue::Variant { ty, index }) =
                            self.variant(env, n, entity, mname)?
                        {
                            let call_args: SmallVec<[NodeId; 4]> = tree.nodes(n).skip(1).collect();
                            let v = self.call_variant(env, n, ty, &ty_args, index, &call_args)?;
                            self.last_expr_ty = Some(exp_ty);
                            return Ok(v);
                        }
                    }
                }
                _ => {}
            }
        }
        let v = self.fold(env, n)?;
        self.resolve_expected_value(env, n, v, exp_ty)
    }

    fn resolve_expected_value(
        &mut self,
        env: &Env,
        n: NodeId,
        v: CtValue,
        exp_ty: TypeId,
    ) -> Result<CtValue, Stop> {
        if let CtValue::Member(mname) = v
            && let Type::Nominal { entity, .. } = *self.s.types.get(exp_ty)
            && let Some(resolved) = self.variant(env, n, entity, mname)?
        {
            self.last_expr_ty = Some(exp_ty);
            return Ok(resolved);
        }
        Ok(v)
    }

    fn call_variant(
        &mut self,
        env: &Env,
        _n: NodeId,
        ty: EntityId,
        ty_args: &[CtValue],
        index: u32,
        args: &[NodeId],
    ) -> Result<CtValue, Stop> {
        let payload_tys: SmallVec<[TypeId; 4]> = if let Header::Enum(h) = self.header(ty)?
            && let Some(var) = h.variants.get(index as usize)
        {
            var.payload
                .iter()
                .map(|&pty| {
                    if ty_args.is_empty() {
                        pty
                    } else {
                        crate::types::subst::subst(self.s, pty, ty, ty_args)
                    }
                })
                .collect()
        } else {
            SmallVec::new()
        };
        let mut values = Vec::with_capacity(args.len());
        for (i, &a) in args.iter().enumerate() {
            let expected = payload_tys.get(i).copied();
            values.push(self.fold_expected(env, a, expected)?);
        }
        self.generic_stop(&values)?;
        Ok(CtValue::VariantOf {
            ty,
            index,
            payload: values.into(),
        })
    }

    fn is_implicit_enum_node(&self, file: FileId, mut n: NodeId) -> bool {
        let tree = self.tree(file);
        while tree.kind(n) == K::Paren {
            n = tree.child(n, 0);
        }
        tree.kind(n) == K::ImplicitMember
            || (tree.kind(n) == K::Call && tree.kind(tree.child(n, 0)) == K::ImplicitMember)
    }

    fn enum_type_of_val(&self, v: &CtValue, ty_hint: Option<TypeId>) -> Option<TypeId> {
        match v {
            CtValue::Variant { ty, .. } | CtValue::VariantOf { ty, .. } => {
                if let Some(t) = ty_hint
                    && matches!(self.s.types.get(t), Type::Nominal { entity, .. } if *entity == *ty)
                {
                    return Some(t);
                }
                Some(self.s.entities.nominal_type(*ty, &self.s.types))
            }
            _ => ty_hint.filter(|&t| {
                matches!(
                    self.s.types.get(t),
                    Type::Nominal { entity, .. } if self.s.entities.get(*entity).kind == EntityKind::Enum
                )
            }),
        }
    }

    // MARK: Names

    fn name(&mut self, env: &Env, n: NodeId, name: IdentifierId) -> Result<CtValue, Stop> {
        if self.allow_infer && name == self.s.common.wildcard {
            return Ok(CtValue::Type(self.s.types.deferred()));
        }
        if let Some(v) = env.get(name) {
            return Ok(v.clone());
        }
        let s = self.s;
        let cached = match self.caches.as_deref() {
            Some(c) => c
                .lookups
                .get(&(env.file, name))
                .map(|v| (v.len(), v.first().copied())),
            None => s
                .check_caches
                .lookups
                .get(&(env.file, name))
                .map(|v| (v.len(), v.first().copied())),
        };
        if let Some((len, first)) = cached {
            return if len == 1 {
                self.entity(env, n, first.expect("one"))
            } else {
                self.fail(env, n, Problem::NeedsVm)
            };
        }
        // Fast-path lookup without computing Levenshtein did-you-mean suggestions; only compute a suggestion
        // if both scope lookup and `fn.ident` resolvers fail (avoids O(|scope|) edit distance on `f32x4`/`i24`/etc.).
        match lookup(&s.sources, &s.entities, env.file, name) {
            Lookup::Found(ids) => {
                let len = ids.len();
                let first = ids.first().copied();
                if let Some(caches) = self.caches.as_deref_mut() {
                    caches
                        .lookups
                        .insert((env.file, name), SmallVec::from_slice(&ids));
                }
                if len == 1 {
                    self.entity(env, n, first.expect("one"))
                } else {
                    // an overload set is a call's to pick, which needs argument types
                    self.fail(env, n, Problem::NeedsVm)
                }
            }
            Lookup::Ambiguous(_) => {
                let name = self.text(name).to_string();
                self.fail(env, n, Problem::AmbiguousName { name })
            }
            Lookup::Wait(f) => Err(self.wait_declared(f)),
            Lookup::Missing => {
                // the compiler's own word for the type of types
                if name == s.common.type_kw {
                    return Ok(CtValue::Type(s.types.type_type()));
                }
                if let Some(v) = self.try_ident_resolver(env, n, name)? {
                    return Ok(v);
                }
                let suggestion = if self.silent {
                    None
                } else {
                    suggest_in_scope(&s.sources, &s.entities, env.file, name)
                };
                let text = self.text(name).to_string();
                self.fail(
                    env,
                    n,
                    Problem::UnknownName {
                        name: text,
                        suggestion,
                    },
                )
            }
        }
    }

    /// Tries every visible `fn.ident(...)` patterned identifier resolver in `env.file` against `name`.
    ///
    /// Returns `Ok(Some(value))` on the first matching resolver whose `where` clauses all hold,
    /// `Ok(None)` if no resolver matches, or `Err(Stop::Wait(k))` if a resolver's declaration/header isn't ready.
    pub fn try_ident_resolver(
        &mut self,
        env: &Env,
        n: NodeId,
        name: IdentifierId,
    ) -> Result<Option<CtValue>, Stop> {
        let resolvers = if let Some(cached) = self.caches.as_deref().and_then(|c| c.ident_resolvers.get(&env.file)) {
            if cached.is_empty() {
                return Ok(None);
            }
            cached.clone()
        } else {
            let r = match crate::names::scope::visible_ident_resolvers(
                &self.s.sources,
                &self.s.entities,
                env.file,
            ) {
                Ok(r) => r,
                Err(file) => return Err(self.wait_declared(file)),
            };
            if let Some(c) = self.caches.as_deref_mut() {
                c.ident_resolvers.insert(env.file, r.clone());
            }
            r
        };
        if resolvers.is_empty() {
            return Ok(None);
        }
        let text = self.text(name).to_owned();
        for e in resolvers {
            // Fast AST prefix pre-check before touching the resolver's header (avoids unnecessary waits and cycles).
            let entity = *self.s.entities.get(e);
            let et = self.tree(entity.file);
            let fn_node = et.child(entity.node, 3);
            let params_node = et.child(fn_node, 1);
            if let Some(first) = et.nodes(params_node).next()
                && et.kind(first) == K::Str
                && let Some(tok) = et.token(first)
                && self.tokens(entity.file).get_kind(tok) == Tok::StringLiteral
            {
                let prefix = self
                    .s
                    .stores
                    .string_literals()
                    .get(self.tokens(entity.file).get_string_literal(tok));
                if !text.starts_with(prefix) {
                    continue;
                }
            }
            let Header::Function(h) = self.header(e)? else {
                continue;
            };
            if h.ident_pattern.is_empty() {
                continue;
            }
            let Some(args) = match_ident_pattern(&text, &h.ident_pattern) else {
                continue;
            };
            let param_names: SmallVec<[IdentifierId; 4]> =
                h.params.iter().map(|p| p.name).collect();
            let wheres: SmallVec<[NodeId; 2]> = h.where_.iter().copied().collect();
            if !wheres.is_empty() {
                let mut w_env = Env::new(entity.file);
                for (&p_name, arg) in param_names.iter().zip(&args) {
                    w_env.bind(p_name, arg.clone());
                }
                let saved_problems = self.problems.len();
                let mut ok = true;
                for w in wheres {
                    match self.fold(&w_env, w) {
                        Ok(CtValue::Bool(true)) => {}
                        Ok(CtValue::Bool(false)) => {
                            ok = false;
                            break;
                        }
                        Err(Stop::Wait(k)) => {
                            self.problems.truncate(saved_problems);
                            return Err(Stop::Wait(k));
                        }
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                self.problems.truncate(saved_problems);
                if !ok {
                    continue;
                }
            }
            let val = self.apply(env, n, e, &args)?;
            return Ok(Some(val));
        }
        Ok(None)
    }

    /// What naming the entity `e` gives.
    fn entity(&mut self, env: &Env, n: NodeId, e: EntityId) -> Result<CtValue, Stop> {
        let entity = self.s.entities.get(e);
        match entity.kind {
            EntityKind::Constant => match self.header(e)? {
                Header::Constant(v) => {
                    let v = v.clone();
                    if let Some(ty) = self.s.entities.const_type(e) {
                        self.last_expr_ty = Some(ty);
                    }
                    Ok(v)
                }
                _ => Err(Stop::Failed),
            },
            EntityKind::Struct
            | EntityKind::Enum
            | EntityKind::Union
            | EntityKind::Trait
            | EntityKind::Function(crate::units::entity::Flavour::Trait) => Ok(
                CtValue::Type(self.s.entities.nominal_type(e, &self.s.types)),
            ),
            EntityKind::Function(_) | EntityKind::Instance => Ok(CtValue::Function(e)),
            EntityKind::Import(Import::Compiler) => Ok(CtValue::Builtin(Box::new([]))),
            EntityKind::Import(Import::Module(f)) => Ok(CtValue::Module(f)),
            EntityKind::Import(_) => Err(Stop::Failed),
            EntityKind::Variable
            | EntityKind::Operator
            | EntityKind::Extension
            | EntityKind::Library
            | EntityKind::Comptime => {
                let name = entity
                    .name
                    .map(|n| self.text(n).to_string())
                    .unwrap_or_default();
                self.fail(env, n, Problem::NotCompileTime { name })
            }
        }
    }

    /// Handles trait-qualified associated type/constant projection (`Trait(Subject, Args...).Assoc`,
    /// e.g. `TryFrom(Dst, Src).Error`, `Iterator(T).Item`, `Index(T).Rank`).
    /// Returns `Ok(None)` when `base_node` is not a trait application.
    fn try_trait_assoc_projection(
        &mut self,
        env: &Env,
        n: NodeId,
        mut base_node: NodeId,
        name: IdentifierId,
    ) -> Result<Option<CtValue>, Stop> {
        let tree = self.tree(env.file);
        while tree.kind(base_node) == K::Paren {
            base_node = tree.child(base_node, 0);
        }
        if tree.kind(base_node) != K::Call {
            return Ok(None);
        }
        let callee_node = tree.child(base_node, 0);
        if !matches!(tree.kind(callee_node), K::Name | K::Member) {
            return Ok(None);
        }
        let saved_probs = self.problems.len();
        let callee = match self.fold(env, callee_node) {
            Ok(v) => v,
            Err(Stop::Wait(k)) => {
                self.problems.truncate(saved_probs);
                return Err(Stop::Wait(k));
            }
            Err(_) => {
                self.problems.truncate(saved_probs);
                return Ok(None);
            }
        };
        // the trait as a type (`Nominal`), or as the `fn.trait` a `trait { }` declaration is (`Deref(P).Target`)
        let tr = match callee {
            CtValue::Type(ct_ty) => match self.s.types.get(ct_ty) {
                Type::Nominal { entity, args } if args.is_empty() => *entity,
                _ => return Ok(None),
            },
            CtValue::Function(f) => f,
            _ => return Ok(None),
        };
        if !crate::types::traits::is_trait(self.s.entities.get(tr).kind) {
            return Ok(None);
        }
        let Header::Trait(th) = self.header(tr)? else {
            return Ok(None);
        };
        let th_params = th.params.clone();
        let arg_nodes: SmallVec<[NodeId; 4]> = tree.nodes(base_node).skip(1).collect();
        if arg_nodes.is_empty() || arg_nodes.len() > 1 + th_params.len() {
            return Ok(None);
        }
        let subject_val = self.fold(env, arg_nodes[0])?;
        self.generic_stop(std::slice::from_ref(&subject_val))?;
        let CtValue::Type(subject) = subject_val else {
            return self.fail(env, arg_nodes[0], Problem::NotAType);
        };
        let trait_args = self.resolve_trait_call_args(env, base_node, tr, &th_params, &arg_nodes[1..])?;
        self.generic_stop(&trait_args)?;
        let from = self.call_site_file.unwrap_or(env.file);
        match crate::types::traits::assoc_of_trait(
            self,
            from,
            tr,
            &trait_args,
            subject,
            name,
        )? {
            Some(val) => Ok(Some(val)),
            None => {
                let tr_name = self
                    .s
                    .entities
                    .get(tr)
                    .name
                    .map(|id| self.text(id))
                    .unwrap_or("Trait");
                let subj_name = crate::types::display::name(self.s, subject);
                let mem_name = self.text(name);
                self.fail(
                    env,
                    n,
                    Problem::BadArguments {
                        what: format!(
                            "a conformance of `{subj_name}` to `{tr_name}` defining `{mem_name}`"
                        ),
                    },
                )
            }
        }
    }

    /// Looks up field `name` on a compile-time `CtValue::Record`, searching direct fields first and
    /// recursively through `using` promoted fields when `base_ty` is known.
    fn lookup_record_field(
        &mut self,
        fields: &[(IdentifierId, CtValue)],
        base_ty: Option<TypeId>,
        name: IdentifierId,
        depth: u8,
    ) -> Result<Option<(CtValue, Option<TypeId>)>, Stop> {
        if depth >= 16 {
            return Ok(None);
        }
        let rec_header = if let Some(bt) = base_ty
            && let Type::Nominal { entity, args } = self.s.types.get(bt).clone()
        {
            match self.header(entity)? {
                Header::Record(h) => Some((entity, args, h)),
                _ => None,
            }
        } else {
            None
        };
        if let Some((_, v)) = fields.iter().find(|(f, _)| *f == name) {
            let fty = rec_header.as_ref().and_then(|(entity, args, h)| {
                h.fields
                    .iter()
                    .find(|f| f.name == name)
                    .map(|f| crate::types::subst::subst(self.s, f.ty, *entity, args))
            });
            return Ok(Some((v.clone(), fty)));
        }
        if let Some((entity, args, h)) = rec_header {
            let using_fields: SmallVec<[(IdentifierId, TypeId); 4]> = h
                .fields
                .iter()
                .filter(|f| f.using)
                .map(|f| (f.name, crate::types::subst::subst(self.s, f.ty, entity, &args)))
                .collect();
            for (uname, uty) in using_fields {
                if let Some((_, CtValue::Record(sub_fields))) = fields.iter().find(|(f, _)| *f == uname)
                    && let Some(hit) = self.lookup_record_field(sub_fields, Some(uty), name, depth + 1)?
                {
                    return Ok(Some(hit));
                }
            }
        }
        Ok(None)
    }

    /// `base.name`: a path in `builtin`, a module's name, an enum's variant.
    fn member(
        &mut self,
        env: &Env,
        n: NodeId,
        base: CtValue,
        name: IdentifierId,
    ) -> Result<CtValue, Stop> {
        self.member_with_ty(env, n, base, None, name)
    }

    fn member_with_ty(
        &mut self,
        env: &Env,
        n: NodeId,
        base: CtValue,
        base_ty: Option<TypeId>,
        name: IdentifierId,
    ) -> Result<CtValue, Stop> {
        // `.Type`: the compiler's member of every value, its type (frontend-syntax.md section 19)
        if let CtValue::Typed(t) = base {
            if name == self.s.common.type_field {
                return Ok(CtValue::Type(t));
            }
            if let Some(fty) = self.field_type_of(env, t, name)? {
                return Ok(CtValue::Typed(fty));
            }
            return self.fail(env, n, Problem::NeedsVm);
        }
        if name == self.s.common.type_field
            && let Some(bt) = base_ty
        {
            return Ok(CtValue::Type(bt));
        }
        if let Some(v) = self.eval_value_member(&base, name) {
            return Ok(v);
        }
        if let CtValue::Record(fields) = &base {
            if let Some((val, fty)) = self.lookup_record_field(fields, base_ty, name, 0)? {
                self.last_expr_ty = fty;
                return Ok(val);
            }
            let name = self.text(name);
            return self.fail(
                env,
                n,
                Problem::UnknownName {
                    name: format!(".{name}"),
                    suggestion: None,
                },
            );
        }
        match base {
            CtValue::Builtin(path) => {
                let mut path = path.into_vec();
                path.push(name);
                Ok(CtValue::Builtin(path.into()))
            }
            CtValue::Module(m) => {
                let s = self.s;
                match offered(&s.sources, &s.entities, m, name, env.file) {
                    Offered::Found(ids) if ids.len() == 1 => self.entity(env, n, ids[0]),
                    Offered::Found(_) => self.fail(env, n, Problem::NeedsVm),
                    Offered::Wait(w) => Err(self.wait_declared(w)),
                    Offered::Private(_) | Offered::Missing => {
                        let name = self.text(name).to_string();
                        self.fail(
                            env,
                            n,
                            Problem::UnknownName {
                                name,
                                suggestion: None,
                            },
                        )
                    }
                }
            }
            CtValue::FieldSpec(fs) => match self.eval_field_spec_member(&fs, name) {
                Some(v) => Ok(v),
                None => self.fail(env, n, Problem::NeedsVm),
            },
            CtValue::Type(t) => {
                self.generic_stop(&[CtValue::Type(t)])?;
                if let Type::Nominal { entity, .. } = *self.s.types.get(t)
                    && Some(entity) == self.s.well_known.schema.default
                    && self.s.stores.identifiers().get(name) == "none"
                {
                    return Ok(CtValue::Default(Box::new(super::value::CtDefault::None)));
                }
                if let Some((_, _, v)) = self
                    .assoc_overrides
                    .iter()
                    .rev()
                    .find(|&&(ot, on, _)| ot == t && on == name)
                {
                    return Ok(v.clone());
                }
                if let Type::Nominal { entity, .. } = self.s.types.get(t) {
                    let entity = *entity;
                    if let Some(v) = self.variant(env, n, entity, name)? {
                        return Ok(v);
                    }
                }
                let members = crate::types::traits::members_of(self, env.file, t, Some(name))?;
                if !members.is_empty() {
                    let mut agreed: Option<CtValue> = None;
                    let mut conflict = false;
                    for (m, ext_args) in &members {
                        let m_ent = *self.s.entities.get(*m);
                        let owner = m_ent.owner;
                        let resolved = if Some(*m) == self.s.well_known.type_fn_params {
                            match self.s.types.get(t).clone() {
                                Type::Fn { params, .. } | Type::SomeFn { params, .. } => {
                                    CtValue::Type(self.s.types.intern(Type::Tuple {
                                        elems: params,
                                        names: Box::new([]),
                                    }))
                                }
                                _ => return self.fail(env, n, Problem::NeedsVm),
                            }
                        } else if Some(*m) == self.s.well_known.type_fn_result {
                            match self.s.types.get(t).clone() {
                                Type::Fn { result, .. } | Type::SomeFn { result, .. } => {
                                    CtValue::Type(result)
                                }
                                _ => return self.fail(env, n, Problem::NeedsVm),
                            }
                        } else if m_ent.kind == EntityKind::Constant
                            && let Some(ext) = owner
                            && !ext_args.is_empty()
                        {
                            self.eval_ext_constant(*m, ext, t, ext_args)?
                        } else {
                            let val = self.entity(env, n, *m)?;
                            match (val, owner) {
                                (CtValue::Param { owner: po, index }, Some(ext)) if po == ext => {
                                    ext_args
                                        .get(index as usize)
                                        .cloned()
                                        .unwrap_or(CtValue::Param { owner: po, index })
                                }
                                (CtValue::Type(mt), Some(ext)) if !ext_args.is_empty() => {
                                    if let Type::Param { owner: po, index } = *self.s.types.get(mt)
                                        && po == ext
                                        && let Some(arg) = ext_args.get(index as usize)
                                    {
                                        arg.clone()
                                    } else {
                                        CtValue::Type(crate::types::subst::subst(
                                            self.s, mt, ext, ext_args,
                                        ))
                                    }
                                }
                                (v, _) => v,
                            }
                        };
                        match &agreed {
                            None => agreed = Some(resolved),
                            Some(prev) if *prev == resolved => {}
                            Some(_) => {
                                conflict = true;
                                break;
                            }
                        }
                    }
                    if conflict {
                        let ty_name = crate::types::display::name(self.s, t);
                        let mem_name = self.text(name);
                        return self.fail(
                            env,
                            n,
                            Problem::BadArguments {
                                what: format!(
                                    "an unambiguous `{mem_name}` on `{ty_name}` — qualify with `Trait({ty_name}, ...).{mem_name}`"
                                ),
                            },
                        );
                    }
                    if let Some(v) = agreed {
                        return Ok(v);
                    }
                }
                if members.is_empty()
                    && let Some(inferred) =
                        crate::types::traits::inferred_assoc_of(self, env.file, t, name)?
                {
                    return Ok(inferred);
                }
                if let Some(fty) = self.field_type_of(env, t, name)? {
                    return Ok(CtValue::Typed(fty));
                }
                self.fail(env, n, Problem::NeedsVm)
            }
            _ => self.fail(env, n, Problem::NeedsVm),
        }
    }

    /// Resolves the static type of field `name` on record or named-tuple type `t` (following `using` fields
    /// and respecting field visibility from `env.file`). Used for compile-time `.Type` field queries such as
    /// `self.data.Type`, `Self.data.Type`, and `Outer.inner.x.Type`.
    fn field_type_of(&self, env: &Env, t: TypeId, name: IdentifierId) -> Result<Option<TypeId>, Stop> {
        match self.s.types.get(t).clone() {
            Type::Nominal { entity, args }
                if matches!(self.s.entities.get(entity).kind, EntityKind::Struct | EntityKind::Union) =>
            {
                let Header::Record(rh) = self.header(entity)? else {
                    return Ok(None);
                };
                let fields = self.s.resolve_record_fields_cached(self.stages, entity, &args, rh)?;
                let visible = |vis: crate::comptime::value::CtVisibility| match vis {
                    crate::comptime::value::CtVisibility::Public => true,
                    crate::comptime::value::CtVisibility::Package => {
                        let owner_file = self.s.entities.get(entity).file;
                        self.s.sources.get(owner_file).package == self.s.sources.get(env.file).package
                    }
                    crate::comptime::value::CtVisibility::File => {
                        self.s.entities.get(entity).file == env.file
                    }
                };
                if let Some(f) = fields.iter().find(|f| f.name == name) {
                    return Ok(visible(f.visibility)
                        .then(|| crate::types::subst::subst(self.s, f.ty, entity, &args)));
                }
                for f in fields.iter().filter(|f| f.using && visible(f.visibility)) {
                    let fty = crate::types::subst::subst(self.s, f.ty, entity, &args);
                    if let Some(found) = self.field_type_of(env, fty, name)? {
                        return Ok(Some(found));
                    }
                }
                Ok(None)
            }
            Type::Tuple { elems, names } => {
                if let Some(i) = names.iter().position(|&m| m == name) {
                    return Ok(elems.get(i).copied());
                }
                Ok(None)
            }
            _ => Ok(None),
        }
    }

    /// The payload-less variant `name` of the enum `e`, if it is an enum and has one.
    pub(crate) fn variant(
        &mut self,
        env: &Env,
        n: NodeId,
        e: EntityId,
        name: IdentifierId,
    ) -> Result<Option<CtValue>, Stop> {
        if self.s.entities.get(e).kind != EntityKind::Enum {
            return Ok(None);
        }
        let Header::Enum(h) = self.header(e)? else {
            return Err(Stop::Failed);
        };
        match h.variants.iter().position(|v| v.name == name) {
            Some(i) => Ok(Some(CtValue::Variant {
                ty: e,
                index: i as u32,
            })),
            None => {
                let text = self.text(name);
                let suggestion = crate::names::scope::suggest(
                    text,
                    h.variants.iter().map(|v| self.text(v.name)),
                );
                self.fail(
                    env,
                    n,
                    Problem::UnknownName {
                        name: format!(".{text}"),
                        suggestion,
                    },
                )
            }
        }
    }

    /// Resolves a fully-qualified package module path (`std.core.simd`) directly against workspace
    /// packages when the root identifier (`std`) is not shadowed by `env` or file scope.
    fn resolve_package_module_path(&self, env: &Env, mut node: NodeId) -> Result<Option<FileId>, Stop> {
        let tree = self.tree(env.file);
        let tokens = self.tokens(env.file);
        let mut segs = SmallVec::<[IdentifierId; 4]>::new();
        loop {
            match tree.kind(node) {
                K::Name => {
                    let Some(tok) = tree.token(node) else { return Ok(None) };
                    segs.push(tokens.get_identifier(tok));
                    segs.reverse();
                    break;
                }
                K::Member => {
                    let (base, field) = tree.children2(node);
                    let Some(tok) = tree.token(field) else { return Ok(None) };
                    segs.push(tokens.get_identifier(tok));
                    node = base;
                }
                _ => return Ok(None),
            }
        }
        let root_id = segs[0];
        if env.get(root_id).is_some() {
            return Ok(None);
        }
        match lookup(&self.s.sources, &self.s.entities, env.file, root_id) {
            Lookup::Wait(f) => return Err(self.wait_declared(f)),
            Lookup::Found(_) | Lookup::Ambiguous(_) => return Ok(None),
            Lookup::Missing => {}
        }
        let ids = self.s.stores.identifiers();
        let Some(pkg) = self.s.sources.package_named(ids.get(root_id)) else {
            return Ok(None);
        };
        if segs.len() == 1 {
            let m = self
                .s
                .sources
                .module(pkg, "module")
                .or_else(|| self.s.sources.module(pkg, "lib"))
                .or_else(|| self.s.sources.module(pkg, self.s.sources.package_name(pkg)));
            return Ok(m);
        }
        let mut full = String::new();
        for (i, &seg) in segs[1..].iter().enumerate() {
            if i > 0 {
                full.push('.');
            }
            full.push_str(ids.get(seg));
        }
        Ok(self.s.sources.module(pkg, &full))
    }

    // MARK: Calls

    fn call(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        let tree = self.tree(env.file);
        let callee_node = tree.child(n, 0);
        let args: SmallVec<[NodeId; 4]> = tree.nodes(n).skip(1).collect();
        if tree.kind(callee_node) == K::HashName
            && tree.tokens(callee_node).any(|tok| {
                let lex = self.s.sources.lexed(env.file);
                lex.get_kind(tok) == Tok::Identifier
                    && self.s.stores.identifiers().get(lex.get_identifier(tok)) == "known"
            })
        {
            if args.len() != 1 {
                return self.fail(env, n, Problem::NeedsVm);
            }
            let mut arg = args[0];
            while tree.kind(arg) == K::Paren {
                arg = tree.child(arg, 0);
            }
            if tree.kind(arg) == K::Name {
                let (id, _) = self.ident(env.file, arg);
                if let Some((_, val)) = env.vars.iter().rev().find(|&&(k, _)| k == id) {
                    if let CtValue::Param { owner, index } = val {
                        let is_bake = matches!(
                            self.s.entities.header(*owner),
                            Some(Header::Function(h))
                                if h.params
                                    .get(*index as usize)
                                    .is_some_and(|p| p.kind == crate::types::header::ParamKind::Bake)
                        );
                        return Ok(CtValue::Bool(!is_bake));
                    }
                    return Ok(CtValue::Bool(true));
                }
            }
            let saved_problems = self.problems.len();
            let res = self.fold(env, arg);
            return match res {
                Ok(CtValue::Param { .. }) if self.generic => Err(Stop::Generic),
                Ok(_) => Ok(CtValue::Bool(true)),
                Err(Stop::Generic) => Err(Stop::Generic),
                Err(Stop::Wait(k)) => Err(Stop::Wait(k)),
                Err(_) => {
                    self.problems.truncate(saved_problems);
                    Ok(CtValue::Bool(false))
                }
            };
        }
        if tree.kind(callee_node) == K::Member {
            let base_node = tree.child(callee_node, 0);
            let (method_name, _) = self.ident(env.file, tree.child(callee_node, 1));
            if args.is_empty()
                && let Some(val) = self.try_type_info_method(env, base_node, method_name)?
            {
                return Ok(val);
            }
            let base = if let Some(m) = self.resolve_package_module_path(env, base_node)? {
                self.last_expr_ty = None;
                CtValue::Module(m)
            } else {
                self.fold(env, base_node)?
            };
            let recv_ty = self.last_expr_ty;
            if let CtValue::Schema(sc) = &base {
                if let Some(v) = self.eval_schema_method(env, n, sc, method_name, &args)? {
                    return Ok(v);
                }
                return self.fail(env, n, Problem::NeedsVm);
            }
            if let CtValue::FieldSpec(fs) = &base {
                if let Some(v) = self.eval_field_spec_method(env, n, fs, method_name, &args)? {
                    return Ok(v);
                }
                return self.fail(env, n, Problem::NeedsVm);
            }
            if let CtValue::Default(def) = &base {
                if let Some(v) = self.eval_default_method(def, method_name) {
                    return Ok(v);
                }
                return self.fail(env, n, Problem::NeedsVm);
            }
            if matches!(base, CtValue::Param { .. }) {
                return Err(Stop::Generic);
            }
            if let CtValue::Type(t) = base {
                if let Some(v) = self.eval_schema_type_method(env, n, t, method_name, &args)? {
                    return Ok(v);
                }
                if let Some(v) = self.eval_ext_static_method(env, n, t, method_name, &args)? {
                    return Ok(v);
                }
            }
            let is_value_recv = match &base {
                CtValue::Record(fields) => !fields.iter().any(|(k, _)| *k == method_name),
                CtValue::Variant { .. }
                | CtValue::VariantOf { .. }
                | CtValue::KeyPath(_)
                | CtValue::Bytes(_)
                | CtValue::Array(_)
                | CtValue::Code(_)
                | CtValue::Token(_)
                | CtValue::TokenStream(_) => true,
                _ => false,
            };
            if is_value_recv {
                if method_name == self.s.common.ident
                    && args.is_empty()
                    && let Some(id) = crate::lower::typeinfo::ident_from_named_record(self.s, &base)
                {
                    return Ok(CtValue::Member(id));
                }
                if let CtValue::KeyPath(kp) = &base {
                    let mut values = SmallVec::<[CtValue; 2]>::new();
                    for &a in &args {
                        values.push(self.fold(env, a)?);
                    }
                    self.generic_stop(&values)?;
                    if let Some(v) = self.eval_keypath_method(env, n, kp, method_name, &values)? {
                        return Ok(v);
                    }
                    return self.fail(env, n, Problem::NeedsVm);
                }
                let mut values = SmallVec::<[CtValue; 4]>::new();
                for &a in &args {
                    values.push(self.fold(env, a)?);
                }
                self.generic_stop(&values)?;
                self.last_expr_ty = None;
                if let Some(v) = self.eval_value_method(env, n, &base, method_name, &values)? {
                    return Ok(v);
                }
                let ext_ty = match recv_ty {
                    Some(t) => Some(t),
                    None => match &base {
                        CtValue::Bytes(_) => match self.s.well_known.default_string {
                            Some(wk) => match self.header(wk)? {
                                Header::Constant(CtValue::Type(t)) => Some(*t),
                                _ => None,
                            },
                            None => None,
                        },
                        CtValue::Array(items) => self.s.well_known.slice.map(|slice_e| {
                            let elem = items
                                .first()
                                .and_then(|v| self.default_scalar_ty(v))
                                .unwrap_or_else(|| {
                                    self.s.types.intern(Type::Int {
                                        bits: 8,
                                        lanes: 1,
                                        signed: false,
                                        scalable: false,
                                    })
                                });
                            self.s.types.intern(Type::Nominal {
                                entity: slice_e,
                                args: Box::new([CtValue::Type(elem)]),
                            })
                        }),
                        CtValue::Variant { ty, .. } | CtValue::VariantOf { ty, .. } => {
                            Some(self.s.entities.nominal_type(*ty, &self.s.types))
                        }
                        _ => None,
                    },
                };
                if let Some(ty) = ext_ty
                    && let Some(v) =
                        self.eval_ext_instance_method(env, n, base, ty, method_name, &args)?
                {
                    return Ok(v);
                }
                return self.fail(env, n, Problem::NeedsVm);
            }
            if matches!(
                base,
                CtValue::Int(_) | CtValue::WideInt(_) | CtValue::Float(_) | CtValue::Float128(_) | CtValue::Bool(_)
            ) {
                let Some(ty) = recv_ty.or_else(|| self.default_scalar_ty(&base)) else {
                    return self.fail(env, n, Problem::NeedsVm);
                };
                if let Some(v) =
                    self.eval_ext_instance_method(env, n, base, ty, method_name, &args)?
                {
                    return Ok(v);
                }
                return self.fail(env, n, Problem::NeedsVm);
            }
            let callee = self.member(env, callee_node, base, method_name)?;
            return self.call_callee(env, n, callee, &args);
        }
        // Overloaded free function calls at compile time (`f(a, 3)` vs `f(a, "hello")`).
        if tree.kind(callee_node) == K::Name {
            let (name, _) = self.ident(env.file, callee_node);
            if env.get(name).is_none()
                && let Lookup::Found(ids) = lookup(&self.s.sources, &self.s.entities, env.file, name)
                && ids.len() > 1
            {
                let mut matched: SmallVec<[EntityId; 2]> = SmallVec::new();
                let mut best_vm = 0usize;
                for f in ids {
                    if !matches!(self.s.entities.get(f).kind, EntityKind::Function(_)) {
                        continue;
                    }
                    let Header::Function(h) = self.header(f)? else {
                        continue;
                    };
                    if let Some(vm_count) = self.ct_match_params(env, &h.params, 0, &args)? {
                        if vm_count > best_vm {
                            matched.clear();
                            best_vm = vm_count;
                        }
                        if vm_count == best_vm {
                            matched.push(f);
                        }
                    }
                }
                if matched.len() == 1 {
                    return self.call_fn(env, n, matched[0], &args);
                }
            }
        }
        let callee = self.fold(env, callee_node)?;
        self.call_callee(env, n, callee, &args)
    }

    /// Resolves positional, named (`safety = .unsafe`), wildcard (`_`), and defaulted trait parameters for a call to trait `tr`.
    pub(crate) fn resolve_trait_call_args(
        &mut self,
        env: &Env,
        n: NodeId,
        tr: EntityId,
        params: &[crate::types::header::Generic],
        arg_nodes: &[NodeId],
    ) -> Result<SmallVec<[CtValue; 4]>, Stop> {
        let tree = self.tree(env.file);
        let tokens = self.tokens(env.file);
        let type_ty = self.s.types.type_type();
        let access_e = self.s.well_known.access_ty;
        let is_wildcard = |a: NodeId| {
            matches!(tree.kind(a), K::Wildcard | K::Hole)
                || (tree.kind(a) == K::Name
                    && tree.token(a).is_some_and(|tok| tokens.get_identifier(tok) == self.s.common.wildcard))
        };
        let is_access_ty = |ty: TypeId| {
            access_e.is_some_and(|ae| matches!(self.s.types.get(ty), Type::Nominal { entity, .. } if *entity == ae))
        };
        let mut slots: SmallVec<[Option<CtValue>; 4]> = SmallVec::from_elem(None, params.len());
        let mut wildcard_slots: SmallVec<[bool; 4]> = SmallVec::from_elem(false, params.len());
        let mut pos_idx = 0usize;
        for &a in arg_nodes {
            if tree.kind(a) == K::NamedArg {
                let name_id = self.ident(env.file, tree.child(a, 0)).0;
                let val_node = tree.child(a, 1);
                let Some(idx) = params.iter().position(|p| p.name == name_id) else {
                    let pname = self.text(name_id).to_owned();
                    return self.fail(env, a, Problem::BadArguments { what: format!("unknown trait parameter `{pname}`") });
                };
                if is_wildcard(val_node) {
                    wildcard_slots[idx] = true;
                    if is_access_ty(params[idx].ty)
                        && let Some(acc) = self.inferred_access
                    {
                        slots[idx] = crate::types::header::access_ct_value(self.s, acc);
                    }
                } else {
                    let exp = (params[idx].ty != type_ty).then_some(params[idx].ty);
                    let val = self.fold_expected(env, val_node, exp)?;
                    slots[idx] = Some(val);
                }
            } else {
                if pos_idx >= params.len() {
                    let what = format!("at most {} trait argument(s), not {}", params.len(), arg_nodes.len());
                    return self.fail(env, n, Problem::BadArguments { what });
                }
                if is_wildcard(a) {
                    wildcard_slots[pos_idx] = true;
                    if is_access_ty(params[pos_idx].ty)
                        && let Some(acc) = self.inferred_access
                    {
                        slots[pos_idx] = crate::types::header::access_ct_value(self.s, acc);
                    }
                } else {
                    let exp = (params[pos_idx].ty != type_ty).then_some(params[pos_idx].ty);
                    let val = self.fold_expected(env, a, exp)?;
                    slots[pos_idx] = Some(val);
                }
                pos_idx += 1;
            }
        }
        let tr_file = self.s.entities.get(tr).file;
        let mut def_env = Env::new(tr_file);
        let self_type = self.s.common.self_type;
        if let Some((_, subject)) = env.vars.iter().rev().find(|(name, _)| *name == self_type) {
            def_env.bind(self_type, subject.clone());
        }
        let mut out = SmallVec::<[CtValue; 4]>::with_capacity(params.len());
        for (i, p) in params.iter().enumerate() {
            let val = if let Some(v) = slots[i].take() {
                v
            } else if let Some(def) = p.default {
                let exp = (p.ty != type_ty).then_some(p.ty);
                self.fold_expected(&def_env, def, exp)?
            } else if wildcard_slots[i] && p.ty == type_ty {
                CtValue::Type(self.s.types.deferred())
            } else {
                let what = format!("{} trait argument(s), not {}", params.len(), arg_nodes.len());
                return self.fail(env, n, Problem::BadArguments { what });
            };
            def_env.bind(p.name, val.clone());
            out.push(val);
        }
        Ok(out)
    }

    /// Folds a call to a trait (`fn.trait` or `trait` sugar), supporting positional, named, wildcard, and defaulted args:
    /// - Predicate form (`Tr(Subject, args...)` -> `CtValue::Bool`): when arg 0 is a subject `Type`
    /// - Parameterized trait type form (`Tr(args...)` -> `CtValue::Type(Nominal(Tr, args))`): e.g. `some Deref(.inout)`
    fn fold_trait_call(
        &mut self,
        env: &Env,
        n: NodeId,
        tr: EntityId,
        args: &[NodeId],
    ) -> Result<CtValue, Stop> {

        let params: Vec<crate::types::header::Generic> = match self.header(tr)? {
            Header::Trait(th) => th.params.clone(),
            _ => Vec::new(),
        };
        let tree = self.tree(env.file);
        let tokens = self.tokens(env.file);
        let type_ty = self.s.types.type_type();
        let first_is_named_or_wild = args.first().is_some_and(|&a| {
            matches!(tree.kind(a), K::NamedArg | K::Wildcard | K::Hole)
                || (tree.kind(a) == K::Name
                    && tree.token(a).is_some_and(|tok| tokens.get_identifier(tok) == self.s.common.wildcard))
        });
        let is_predicate = if args.is_empty() || first_is_named_or_wild {
            false
        } else if args.len() == params.len() + 1 {
            true
        } else if params.is_empty() {
            args.len() == 1
        } else if params[0].ty != type_ty {
            match self.fold(env, args[0]) {
                Ok(CtValue::Type(_)) => true,
                Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                _ => false,
            }
        } else {
            false
        };
        if is_predicate {
            return self.trait_predicate(env, n, tr, &params, args);
        }
        if !self.allow_infer && args.iter().any(|&a| tree.kind(a) == K::Rest) {
            let specs: SmallVec<[(IdentifierId, TypeId, Option<NodeId>); 4]> =
                params.iter().map(|p| (p.name, p.ty, p.default)).collect();
            return match self.resolve_generic_slots(env, n, tr, &specs, None, args, true)? {
                GenericSlotResult::Partial(p) => Ok(CtValue::Partial(Box::new(p))),
                GenericSlotResult::Complete(values) => {
                    let ty = self.s.types.intern(Type::Nominal {
                        entity: tr,
                        args: values.into(),
                    });
                    Ok(CtValue::Type(ty))
                }
            };
        }
        let trait_args = self.resolve_trait_call_args(env, n, tr, &params, args)?;
        let ty = self.s.types.intern(Type::Nominal {
            entity: tr,
            args: trait_args.into_boxed_slice(),
        });
        Ok(CtValue::Type(ty))
    }

    /// A constant's value, and any value a `bool` is wanted of: it means what the same expression means in a body, so
    /// `PartialEq(T)` asks about `T`, alone or under `!`, `&&` and `||`. Anywhere else a trait applied is a type.
    pub fn fold_constant(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        if self.has_trait_question(env, n)? {
            return self.fold_question(env, n);
        }
        let v = self.fold(env, n)?;
        if matches!(v, CtValue::Typed(_)) {
            return self.fail(env, n, Problem::NeedsVm);
        }
        Ok(v)
    }

    /// The operator of `n` when it is one that makes a `bool` of `bool`s, or none for brackets.
    fn logic_operator(&self, env: &Env, n: NodeId) -> Option<Option<&'static str>> {
        let tree = self.tree(env.file);
        match tree.kind(n) {
            K::Paren => Some(None),
            K::Prefix | K::Binary => {
                let text = self.tokens(env.file).get_token_text(tree.token(n)?);
                ["!", "&&", "||"].into_iter().find(|&op| op == text.as_ref() && (op == "!") == (tree.kind(n) == K::Prefix)).map(Some)
            }
            _ => None,
        }
    }

    fn has_trait_question(&mut self, env: &Env, n: NodeId) -> Result<bool, Stop> {
        if self.logic_operator(env, n).is_none() {
            return self.is_trait_question(env, n);
        }
        let operands: SmallVec<[NodeId; 2]> = self.tree(env.file).nodes(n).collect();
        for operand in operands {
            if self.has_trait_question(env, operand)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn fold_question(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        let Some(operator) = self.logic_operator(env, n) else {
            return if self.is_trait_question(env, n)? { self.trait_holds(env, n) } else { self.fold(env, n) };
        };
        let first = self.tree(env.file).child(n, 0);
        let value = self.fold_question(env, first)?;
        let Some(operator) = operator else { return Ok(value) };
        let CtValue::Bool(value) = value else { return self.fold(env, n) };
        Ok(CtValue::Bool(match operator {
            "!" => !value,
            "&&" if !value => false,
            "||" if value => true,
            _ => {
                let second = self.tree(env.file).child(n, 1);
                match self.fold_question(env, second)? {
                    CtValue::Bool(second) => second,
                    _ => return self.fold(env, n),
                }
            }
        }))
    }

    /// Whether `n` is a trait asked about a type: a call of a trait whose first argument is a type and which leaves out
    /// none of the trait's required arguments (the checker's reading of such a call as a `bool`).
    fn is_trait_question(&mut self, env: &Env, n: NodeId) -> Result<bool, Stop> {
        let tree = self.tree(env.file);
        if tree.kind(n) != K::Call {
            return Ok(false);
        }
        let callee = tree.child(n, 0);
        let args: SmallVec<[NodeId; 4]> = tree.nodes(n).skip(1).collect();
        let Some(&first) = args.first() else { return Ok(false) };
        if !matches!(tree.kind(callee), K::Name | K::Member) || matches!(tree.kind(first), K::NamedArg | K::Wildcard | K::Hole) {
            return Ok(false);
        }
        // looking is not evaluating: a throwaway folder, so that a call that is no question leaves no trace here
        let mut probe = Folder::new(self.s, self.stages);
        let tr = match probe.fold(env, callee) {
            Ok(CtValue::Function(f)) => f,
            Ok(CtValue::Type(t)) => match self.s.types.get(t) {
                Type::Nominal { entity, .. } => *entity,
                _ => return Ok(false),
            },
            Err(Stop::Wait(key)) => return Err(Stop::Wait(key)),
            _ => return Ok(false),
        };
        if !crate::types::traits::is_trait(self.s.entities.get(tr).kind) {
            return Ok(false);
        }
        let Header::Trait(th) = self.header(tr)? else { return Ok(false) };
        let required = th.params.iter().filter(|p| p.default.is_none()).count();
        if args.len() < 1 + required || args.len() > 1 + th.params.len() {
            return Ok(false);
        }
        match probe.fold(env, first) {
            Err(Stop::Wait(key)) => Err(Stop::Wait(key)),
            subject => Ok(matches!(subject, Ok(CtValue::Type(_)))),
        }
    }

    /// `Tr(Subject, args...)` as the question it asks. Where a trait has a parameter with a default, `Tr(X)` is also
    /// the trait with that argument (a type): only whoever wants a `bool` can tell, and asks this.
    pub fn trait_holds(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        let tree = self.tree(env.file);
        let callee = tree.child(n, 0);
        let args: SmallVec<[NodeId; 4]> = tree.nodes(n).skip(1).collect();
        let tr = match self.fold(env, callee)? {
            CtValue::Function(f) => f,
            CtValue::Type(t) => match self.s.types.get(t) {
                Type::Nominal { entity, .. } => *entity,
                _ => return self.fail(env, callee, Problem::NotATrait("this".to_owned())),
            },
            _ => return self.fail(env, callee, Problem::NotATrait("this".to_owned())),
        };
        let params = match self.header(tr)? {
            Header::Trait(th) => th.params.clone(),
            _ => return self.fail(env, callee, Problem::NotATrait("this".to_owned())),
        };
        if args.is_empty() {
            return self.fail(env, n, Problem::BadArguments { what: "a type as trait subject".to_owned() });
        }
        self.trait_predicate(env, n, tr, &params, &args)
    }

    /// Whether the subject `args[0]` satisfies `tr` applied to the arguments after it.
    fn trait_predicate(
        &mut self,
        env: &Env,
        n: NodeId,
        tr: EntityId,
        params: &[crate::types::header::Generic],
        args: &[NodeId],
    ) -> Result<CtValue, Stop> {
        let subj_val = self.fold(env, args[0])?;
        let CtValue::Type(subject) = subj_val else {
            return self.generic_stop(std::slice::from_ref(&subj_val)).and_then(|_| {
                self.fail(
                    env,
                    n,
                    Problem::BadArguments {
                        what: "a type as trait subject".to_owned(),
                    },
                )
            });
        };
        // a parameter's default may name `Self`, which here is the subject
        let mut with_self = env.clone();
        with_self.bind(self.s.common.self_type, CtValue::Type(subject));
        let trait_args = self.resolve_trait_call_args(&with_self, n, tr, params, &args[1..])?;
        if self.s.types.is_open(subject)
            || trait_args.iter().any(|v| match v {
                CtValue::Type(ty) => self.s.types.is_open(*ty),
                CtValue::Param { .. } => true,
                CtValue::Array(items) | CtValue::Tuple(items) => {
                    items.iter().any(|x| self.is_generic(x))
                }
                _ => false,
            })
        {
            return Err(Stop::Generic);
        }
        let from = self.call_site_file.unwrap_or(env.file);
        let ok = crate::types::traits::satisfies_trait_args(self, from, tr, &trait_args, subject)?;
        Ok(CtValue::Bool(ok))
    }

    fn is_ct_hole_node(&self, file: FileId, a: NodeId) -> bool {
        let tree = self.tree(file);
        let tokens = self.tokens(file);
        matches!(tree.kind(a), K::Hole | K::Wildcard)
            || (tree.kind(a) == K::Name
                && tree
                    .token(a)
                    .is_some_and(|tok| tokens.get_identifier(tok) == self.s.common.wildcard))
    }

    fn has_partial_arg(&self, file: FileId, args: &[NodeId]) -> bool {
        let tree = self.tree(file);
        args.iter().any(|&a| match tree.kind(a) {
            K::Rest => true,
            K::NamedArg => self.is_ct_hole_node(file, tree.child(a, 1)),
            _ => self.is_ct_hole_node(file, a),
        })
    }

    /// Resolves positional, named (`N = 3`, `T = _`), hole (`_`), rest (`..`), and defaulted
    /// arguments for a generic compile-time constructor (`struct`, `enum`, `union`, `trait`, or
    /// compile-time `fn`), either fresh (`prior = None`) or continuing a `CtPartial`.
    #[allow(clippy::too_many_arguments)]
    fn resolve_generic_slots(
        &mut self,
        env: &Env,
        n: NodeId,
        target: EntityId,
        specs: &[(IdentifierId, TypeId, Option<NodeId>)],
        prior: Option<&[super::value::CtPartialSlot]>,
        args: &[NodeId],
        allow_partial: bool,
    ) -> Result<GenericSlotResult, Stop> {
        use super::value::{CtPartial, CtPartialSlot};
        let tree = self.tree(env.file);
        let total = specs.len();
        let mut cur_slots: SmallVec<[Option<CtValue>; 4]> = smallvec::smallvec![None; total];
        let mut open_order: SmallVec<[usize; 4]> = SmallVec::new();
        if let Some(ps) = prior {
            let mut holes: SmallVec<[(u16, usize); 4]> = SmallVec::new();
            for (i, slot) in ps.iter().enumerate() {
                match slot {
                    CtPartialSlot::Bound(v) => cur_slots[i] = Some(v.clone()),
                    CtPartialSlot::Hole(ord) => holes.push((*ord, i)),
                }
            }
            holes.sort_unstable_by_key(|&(ord, _)| ord);
            open_order.extend(holes.into_iter().map(|(_, idx)| idx));
        } else {
            open_order.extend(0..total);
        }

        let mut new_holes: SmallVec<[Option<u16>; 4]> = smallvec::smallvec![None; total];
        let mut next_hole_ord: u16 = 0;
        let mut pos_cursor: usize = 0;
        let mut seen_named = false;
        let mut seen_rest = false;

        for &a in args {
            match tree.kind(a) {
                K::Rest => {
                    if !allow_partial {
                        return self.fail(
                            env,
                            a,
                            Problem::BadArguments {
                                what: "`..` is only allowed in partial application".to_owned(),
                            },
                        );
                    }
                    if seen_rest {
                        return self.fail(
                            env,
                            a,
                            Problem::BadArguments {
                                what: "at most one `..` rest placeholder".to_owned(),
                            },
                        );
                    }
                    seen_rest = true;
                }
                K::NamedArg => {
                    seen_named = true;
                    let (name_id, _) = self.ident(env.file, tree.child(a, 0));
                    let val_node = tree.child(a, 1);
                    let Some(&slot) = open_order.iter().find(|&&idx| specs[idx].0 == name_id) else {
                        let pname = self.text(name_id).to_owned();
                        return self.fail(
                            env,
                            a,
                            Problem::BadArguments {
                                what: format!("unknown or already-bound parameter `{pname}`"),
                            },
                        );
                    };
                    if cur_slots[slot].is_some() || new_holes[slot].is_some() {
                        let pname = self.text(name_id).to_owned();
                        return self.fail(
                            env,
                            a,
                            Problem::BadArguments {
                                what: format!("duplicate argument for `{pname}`"),
                            },
                        );
                    }
                    if allow_partial && self.is_ct_hole_node(env.file, val_node) {
                        new_holes[slot] = Some(next_hole_ord);
                        next_hole_ord += 1;
                    } else {
                        let v = self.fold_or_vm(env, val_node)?;
                        cur_slots[slot] = Some(v);
                    }
                }
                _ => {
                    if seen_named {
                        return self.fail(
                            env,
                            a,
                            Problem::BadArguments {
                                what: "positional argument after named argument".to_owned(),
                            },
                        );
                    }
                    if pos_cursor >= open_order.len() {
                        let what = format!("at most {} argument(s), not {}", open_order.len(), args.len());
                        return self.fail(env, n, Problem::BadArguments { what });
                    }
                    let slot = open_order[pos_cursor];
                    pos_cursor += 1;
                    if allow_partial && self.is_ct_hole_node(env.file, a) {
                        new_holes[slot] = Some(next_hole_ord);
                        next_hole_ord += 1;
                    } else {
                        let v = self.fold_or_vm(env, a)?;
                        cur_slots[slot] = Some(v);
                    }
                }
            }
        }

        if seen_rest {
            for &slot in &open_order {
                if cur_slots[slot].is_none() && new_holes[slot].is_none() {
                    new_holes[slot] = Some(next_hole_ord);
                    next_hole_ord += 1;
                }
            }
        }

        if next_hole_ord > 0 {
            // Leave any unmentioned defaulted parameters as trailing holes so callers of the
            // partial constructor can either omit them (taking their default) or override them.
            for &slot in &open_order {
                if cur_slots[slot].is_none() && new_holes[slot].is_none() {
                    if specs[slot].2.is_some() {
                        new_holes[slot] = Some(next_hole_ord);
                        next_hole_ord += 1;
                    } else {
                        let pname = self.text(specs[slot].0).to_owned();
                        return self.fail(
                            env,
                            n,
                            Problem::BadArguments {
                                what: format!("missing argument for `{pname}` (pass `_` to leave it open)"),
                            },
                        );
                    }
                }
            }
            let mut out_slots = Vec::with_capacity(total);
            for i in 0..total {
                if let Some(v) = cur_slots[i].take() {
                    out_slots.push(CtPartialSlot::Bound(v));
                } else if let Some(ord) = new_holes[i] {
                    out_slots.push(CtPartialSlot::Hole(ord));
                } else {
                    return self.fail(
                        env,
                        n,
                        Problem::BadArguments {
                            what: format!("{} argument(s)", open_order.len()),
                        },
                    );
                }
            }
            return Ok(GenericSlotResult::Partial(CtPartial {
                target,
                slots: out_slots.into_boxed_slice(),
            }));
        }

        // Complete call: fold defaults for any remaining unbound parameters that have defaults.
        if cur_slots.iter().any(|s| s.is_none()) {
            let mut inner = Env::new(self.s.entities.get(target).file);
            for (i, (pname, _, def)) in specs.iter().enumerate() {
                if let Some(v) = &cur_slots[i] {
                    inner.bind(*pname, v.clone());
                } else if let Some(def_node) = *def {
                    let v = self.fold(&inner, def_node)?;
                    inner.bind(*pname, v.clone());
                    cur_slots[i] = Some(v);
                }
            }
        }
        let mut values = Vec::with_capacity(total);
        for slot in cur_slots {
            let Some(v) = slot else {
                let what = format!("{} argument(s), not {}", open_order.len(), args.len());
                return self.fail(env, n, Problem::BadArguments { what });
            };
            values.push(v);
        }
        Ok(GenericSlotResult::Complete(values))
    }

    fn instantiate_nominal(
        &mut self,
        env: &Env,
        n: NodeId,
        entity: EntityId,
        mut values: Vec<CtValue>,
    ) -> Result<CtValue, Stop> {
        let params: &[crate::types::header::Generic] = match self.header(entity)? {
            Header::Record(r) => &r.params,
            Header::Enum(e) => &e.params,
            Header::Trait(t) => &t.params,
            _ => &[],
        };
        // A `fn.trait` passed to a `$Tr: type` generic argument (e.g. `Dyn(Identified)`) is its nominal trait type
        let type_ty = self.s.types.type_type();
        for (p, v) in params.iter().zip(values.iter_mut()) {
            if p.ty == type_ty
                && let CtValue::Function(f) = *v
                && crate::types::traits::is_trait(self.s.entities.get(f).kind)
            {
                *v = CtValue::Type(self.s.entities.nominal_type(f, &self.s.types));
            }
            // a bare generic given as a type argument is its default instance (`Option(Rect)`)
            if p.ty == type_ty
                && let CtValue::Type(t) = *v
            {
                *v = CtValue::Type(self.with_defaults(t)?);
            }
        }
        // the parameters left out take their defaults, folded where the type is declared
        if values.len() < params.len()
            && params[values.len()..].iter().all(|p| p.default.is_some())
        {
            let mut inner = Env::new(self.s.entities.get(entity).file);
            for (p, v) in params.iter().zip(&values) {
                inner.bind(p.name, v.clone());
            }
            for p in &params[values.len()..] {
                let v = self.fold(&inner, p.default.expect("a default"))?;
                inner.bind(p.name, v.clone());
                values.push(v);
            }
        }
        if params.len() != values.len() {
            let what = format!("{} argument(s), not {}", params.len(), values.len());
            return self.fail(env, n, Problem::BadArguments { what });
        }
        // Fast path: if `(entity, values)` was already validated & interned, skip re-checking trait/`where` bounds!
        let inst_key: Option<(EntityId, SmallVec<[CtValue; 2]>)> =
            if let Some(caches) = self.caches.as_deref() {
                let key: (EntityId, SmallVec<[CtValue; 2]>) =
                    (entity, values.iter().cloned().collect());
                if let Some(&ty) = caches.nominal_inst.get(&key) {
                    return Ok(CtValue::Type(ty));
                }
                Some(key)
            } else {
                None
            };
        // Enforce generic parameter bounds (`$T: Trait` / `$T: Predicate`) and inline `where` constraints
        // when all arguments are concrete (no open `Type::Param` / `CtValue::Param` / `Deferred`).
        let all_concrete = values.iter().all(|v| match v {
            CtValue::Type(t) => {
                !matches!(
                    self.s.types.get(*t),
                    Type::Param { .. } | Type::Deferred | Type::Error
                ) && !self.s.types.has_param(*t)
            }
            CtValue::Param { .. } => false,
            _ => true,
        });
        if all_concrete
            && params
                .iter()
                .any(|p| p.bound.is_some() || p.where_.is_some())
        {
            let decl_file = self.s.entities.get(entity).file;
            let decl_env = Env::new(decl_file);
            for (p, v) in params.iter().zip(&values) {
                let Some(pred) = p.bound else { continue };
                let CtValue::Type(arg_ty) = *v else {
                    let what = format!(
                        "a type satisfying `{}`",
                        self.text(self.s.entities.get(pred).name.unwrap_or(p.name))
                    );
                    return self.fail(env, n, Problem::BadArguments { what });
                };
                let ok = if crate::types::traits::is_trait(self.s.entities.get(pred).kind) {
                    crate::types::traits::satisfies_trait(self, decl_file, pred, arg_ty)?
                } else {
                    matches!(
                        self.apply(&decl_env, n, pred, &[CtValue::Type(arg_ty)])?,
                        CtValue::Bool(true)
                    )
                };
                if !ok {
                    let pname = self
                        .s
                        .entities
                        .get(pred)
                        .name
                        .map(|id| self.text(id).to_string())
                        .unwrap_or_else(|| "bound".to_string());
                    let what = format!(
                        "`{}` does not satisfy `{pname}`",
                        crate::types::display::name(self.s, arg_ty)
                    );
                    return self.fail(env, n, Problem::BadArguments { what });
                }
            }
            if params.iter().any(|p| p.where_.is_some()) {
                let mut inner = Env::new(decl_file);
                for (p, v) in params.iter().zip(&values) {
                    inner.bind(p.name, v.clone());
                }
                for p in params {
                    let Some(w) = p.where_ else { continue };
                    match self.fold_where(&inner, w) {
                        Ok(CtValue::Bool(true)) => {}
                        Ok(CtValue::Bool(false)) => {
                            let why = crate::types::why::why_false(self, env.file, &inner, w);
                            let of = format!("generic argument for `{}`", self.text(p.name));
                            return self.fail(env, n, Problem::WhereFalse { of, why });
                        }
                        Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                        _ => {}
                    }
                }
            }
        }
        let ty = self.s.types.intern(Type::Nominal {
            entity,
            args: values.into(),
        });
        if let (Some(caches), Some(key)) = (self.caches.as_deref_mut(), inst_key) {
            caches.nominal_inst.insert(key, ty);
        }
        Ok(CtValue::Type(ty))
    }

    fn call_callee(
        &mut self,
        env: &Env,
        n: NodeId,
        callee: CtValue,
        args: &[NodeId],
    ) -> Result<CtValue, Stop> {
        match callee {
            CtValue::Builtin(path) => {
                let mut values = SmallVec::<[CtValue; 4]>::new();
                for &a in args {
                    values.push(self.fold(env, a)?);
                }
                self.builtin(env, n, &path, &values)
            }
            CtValue::Partial(partial) => {
                let target = partial.target;
                let (specs, is_fn, is_trait): (SmallVec<[(IdentifierId, TypeId, Option<NodeId>); 4]>, bool, bool) =
                    match self.header(target)? {
                        Header::Record(r) => (r.params.iter().map(|p| (p.name, p.ty, p.default)).collect(), false, false),
                        Header::Enum(e) => (e.params.iter().map(|p| (p.name, p.ty, p.default)).collect(), false, false),
                        Header::Trait(t) => (t.params.iter().map(|p| (p.name, p.ty, p.default)).collect(), false, true),
                        Header::Function(fh) => {
                            (fh.params.iter().map(|p| (p.name, p.ty, p.default)).collect(), true, false)
                        }
                        _ => return self.fail(env, n, Problem::NeedsVm),
                    };
                match self.resolve_generic_slots(
                    env,
                    n,
                    target,
                    &specs,
                    Some(&partial.slots),
                    args,
                    !self.allow_infer,
                )? {
                    GenericSlotResult::Partial(next) => Ok(CtValue::Partial(Box::new(next))),
                    GenericSlotResult::Complete(values) => {
                        if is_fn {
                            self.apply(env, n, target, &values)
                        } else if is_trait {
                            let ty = self.s.types.intern(Type::Nominal {
                                entity: target,
                                args: values.into(),
                            });
                            Ok(CtValue::Type(ty))
                        } else {
                            self.instantiate_nominal(env, n, target, values)
                        }
                    }
                }
            }
            CtValue::Function(f) if crate::types::traits::is_trait(self.s.entities.get(f).kind) => {
                self.fold_trait_call(env, n, f, args)
            }
            CtValue::Function(f) => {
                if !self.allow_infer && self.has_partial_arg(env.file, args) {
                    if let Header::Function(fh) = self.header(f)? {
                        let specs: SmallVec<[(IdentifierId, TypeId, Option<NodeId>); 4]> =
                            fh.params.iter().map(|p| (p.name, p.ty, p.default)).collect();
                        return match self.resolve_generic_slots(env, n, f, &specs, None, args, true)? {
                            GenericSlotResult::Partial(p) => Ok(CtValue::Partial(Box::new(p))),
                            GenericSlotResult::Complete(values) => self.apply(env, n, f, &values),
                        };
                    }
                }
                self.call_fn(env, n, f, args)
            }
            CtValue::Variant { ty, index } => self.call_variant(env, n, ty, &[], index, args),
            CtValue::Type(t) => match self.s.types.get(t) {
                // a generic type applied to its arguments: `Pair(i32)` or trait call `From(Dst, Src)` / `Deref(P, .inout)`
                Type::Nominal { entity, args: none } if none.is_empty() => {
                    let entity = *entity;
                    if crate::types::traits::is_trait(self.s.entities.get(entity).kind) {
                        return self.fold_trait_call(env, n, entity, args);
                    }
                    let tree = self.tree(env.file);
                    let use_slots = (!self.allow_infer && self.has_partial_arg(env.file, args))
                        || args.iter().any(|&a| tree.kind(a) == K::NamedArg);
                    if use_slots {
                        let specs: SmallVec<[(IdentifierId, TypeId, Option<NodeId>); 4]> =
                            match self.header(entity)? {
                                Header::Record(r) => r.params.iter().map(|p| (p.name, p.ty, p.default)).collect(),
                                Header::Enum(e) => e.params.iter().map(|p| (p.name, p.ty, p.default)).collect(),
                                Header::Trait(t) => t.params.iter().map(|p| (p.name, p.ty, p.default)).collect(),
                                _ => SmallVec::new(),
                            };
                        return match self.resolve_generic_slots(
                            env,
                            n,
                            entity,
                            &specs,
                            None,
                            args,
                            !self.allow_infer,
                        )? {
                            GenericSlotResult::Partial(p) => Ok(CtValue::Partial(Box::new(p))),
                            GenericSlotResult::Complete(values) => {
                                self.instantiate_nominal(env, n, entity, values)
                            }
                        };
                    }
                    let mut values = Vec::with_capacity(args.len());
                    for &a in args {
                        values.push(self.fold_or_vm(env, a)?);
                    }
                    self.instantiate_nominal(env, n, entity, values)
                }
                _ => self.fail(env, n, Problem::NeedsVm),
            },
            _ => self.fail(env, n, Problem::NeedsVm),
        }
    }

    /// A call of the function `f`: its arguments bound to its parameters by position, then by name (the rest take
    /// their defaults), and its one-expression body folded with them.
    fn call_fn(
        &mut self,
        env: &Env,
        n: NodeId,
        f: EntityId,
        args: &[NodeId],
    ) -> Result<CtValue, Stop> {
        self.call_fn_with_ext(env, n, f, args, None, &[], &[], None)
    }

    #[allow(clippy::too_many_arguments)]
    fn call_fn_with_ext(
        &mut self,
        env: &Env,
        n: NodeId,
        f: EntityId,
        args: &[NodeId],
        recv: Option<(CtValue, TypeId)>,
        ext_bindings: &[(IdentifierId, CtValue)],
        ext_args: &[CtValue],
        ext_owner: Option<EntityId>,
    ) -> Result<CtValue, Stop> {
        if recv.is_none() {
            if let Some(v) = self.eval_schema_fn(env, n, f, args)? {
                return Ok(v);
            }
        }
        let Header::Function(h) = self.header(f)? else {
            return Err(Stop::Failed);
        };
        let tree = self.tree(env.file);
        let mut positional = SmallVec::<[NodeId; 4]>::new();
        let mut named = SmallVec::<[(IdentifierId, NodeId); 2]>::new();
        for &a in args {
            if tree.kind(a) == K::NamedArg {
                named.push((self.ident(env.file, tree.child(a, 0)).0, tree.child(a, 1)));
            } else {
                positional.push(a);
            }
        }
        let self_offset = usize::from(recv.is_some());
        let variadic_idx = h
            .params
            .iter()
            .enumerate()
            .skip(self_offset)
            .find_map(|(i, p)| p.variadic.map(|_| i));
        if variadic_idx.is_none() && self_offset + positional.len() > h.params.len() {
            let what = format!(
                "at most {} argument(s), not {}",
                h.params.len() - self_offset,
                positional.len()
            );
            return self.fail(env, n, Problem::BadArguments { what });
        }
        if let Some(&(name, _)) = named
            .iter()
            .find(|(name, _)| !h.params[self_offset..].iter().any(|p| p.name == *name))
        {
            let what = format!("no parameter `{}`", self.text(name));
            return self.fail(env, n, Problem::BadArguments { what });
        }
        let mut given: SmallVec<[Option<CtValue>; 4]> = SmallVec::with_capacity(h.params.len());
        let mut given_tys: SmallVec<[Option<TypeId>; 4]> = SmallVec::with_capacity(h.params.len());
        if let Some((base, recv_ty)) = recv {
            given.push(Some(base));
            given_tys.push(Some(recv_ty));
        }
        for (i, p) in h.params.iter().enumerate().skip(self_offset) {
            let pos_idx = i - self_offset;
            if Some(i) == variadic_idx {
                if let Some(&(_, a)) = named.iter().find(|(name, _)| *name == p.name) {
                    let v = self.fold(env, a)?;
                    given.push(Some(v));
                    given_tys.push(Some(p.ty));
                } else {
                    let mut packed = Vec::new();
                    for &a in positional.get(pos_idx..).unwrap_or(&[]) {
                        if tree.kind(a) == K::Spread {
                            let inner = tree.child(a, 0);
                            match self.fold(env, inner)? {
                                CtValue::Array(items) | CtValue::Tuple(items) => {
                                    packed.extend(items.iter().cloned());
                                }
                                other => packed.push(other),
                            }
                        } else {
                            packed.push(self.fold(env, a)?);
                        }
                    }
                    given.push(Some(CtValue::Array(packed.into())));
                    given_tys.push(Some(p.ty));
                }
                continue;
            }
            let node = if variadic_idx.is_some_and(|vi| i > vi) {
                named
                    .iter()
                    .find(|(name, _)| *name == p.name)
                    .map(|&(_, a)| a)
            } else {
                positional.get(pos_idx).copied().or_else(|| {
                    named
                        .iter()
                        .find(|(name, _)| *name == p.name)
                        .map(|&(_, a)| a)
                })
            };
            let (value, arg_ty) = match node {
                Some(a) if self.is_code_type(p.ty) => {
                    let v = match tree.kind(a) {
                        K::Quote => self.fold_quote(env, a)?,
                        K::Name
                            if matches!(
                                env.get(self.ident(env.file, a).0),
                                Some(CtValue::Code(_))
                            ) =>
                        {
                            env.get(self.ident(env.file, a).0).expect("checked").clone()
                        }
                        K::Call => {
                            let saved_problems = self.problems.len();
                            match self.fold(env, a) {
                                Ok(v @ CtValue::Code(_)) => v,
                                Ok(_) | Err(Stop::Failed) => {
                                    self.problems.truncate(saved_problems);
                                    CtValue::Code(Box::new(CtCode::Node {
                                        file: env.file,
                                        node: a,
                                    }))
                                }
                                Err(stop) => return Err(stop),
                            }
                        }
                        _ => CtValue::Code(Box::new(CtCode::Node {
                            file: env.file,
                            node: a,
                        })),
                    };
                    (Some(v), None)
                }
                Some(a) if p.value_match.is_some() => {
                    let _ = a;
                    (Some(CtValue::Tuple(std::sync::Arc::from([]))), Some(self.s.types.unit()))
                }
                Some(a) => {
                    let expected =
                        matches!(self.s.types.get(p.ty), Type::Nominal { .. }).then_some(p.ty);
                    let v = self.fold_expected(env, a, expected)?;
                    (Some(v), self.last_expr_ty)
                }
                None => (None, None),
            };
            given.push(value);
            given_tys.push(arg_ty);
        }
        self.run_with_ext_full(
            env,
            n,
            f,
            &given,
            &given_tys,
            ext_bindings,
            ext_owner,
            ext_args,
        )
    }

    /// Evaluates an associated constant on a generic extension (`extend $T where ... { MIN :: lowOf(Self) }`)
    /// with `Self = target_ty` and the extension's binders bound to `ext_args`, memoized per `(m, ext_vals)`.
    fn eval_ext_constant(
        &mut self,
        m: EntityId,
        ext: EntityId,
        target_ty: TypeId,
        ext_args: &[CtValue],
    ) -> Result<CtValue, Stop> {
        let (val, ty) = self.eval_ext_constant_typed(m, ext, target_ty, ext_args)?;
        self.last_expr_ty = ty;
        Ok(val)
    }

    /// Evaluates an associated constant on a (generic or concrete) extension, returning both its [`CtValue`] and
    /// its inferred [`TypeId`] (when known).
    pub(crate) fn eval_ext_constant_typed(
        &mut self,
        m: EntityId,
        ext: EntityId,
        target_ty: TypeId,
        ext_args: &[CtValue],
    ) -> Result<(CtValue, Option<TypeId>), Stop> {
        let ext_bindings = self.ext_bindings_for(ext, target_ty, ext_args)?;
        let mut key_vals: SmallVec<[CtValue; 4]> = SmallVec::with_capacity(ext_bindings.len());
        for (_, v) in &ext_bindings {
            key_vals.push(v.clone());
        }
        self.generic_stop(&key_vals)?;
        let key = (m, key_vals);
        if let Some(caches) = self.caches.as_deref()
            && let Some(v) = caches.memo.get(&key)
        {
            let ty = self.s.memo.const_tys.get(&key).map(|r| *r);
            return Ok((v.clone(), ty));
        }
        if let Some(v) = self.s.memo.results.get(&key) {
            let v = v.clone();
            let ty = self.s.memo.const_tys.get(&key).map(|r| *r);
            if let Some(caches) = self.caches.as_deref_mut() {
                caches.memo.insert(key, v.clone());
            }
            return Ok((v, ty));
        }
        let m_ent = *self.s.entities.get(m);
        let rhs = self.tree(m_ent.file).child(m_ent.node, 3);
        let mut inner = Env::new(m_ent.file);
        for (name, val) in ext_bindings {
            inner.bind(name, val);
        }
        let ty_node = self.tree(m_ent.file).child(m_ent.node, 2);
        let v = self.fold(&inner, rhs)?;
        let ty = if self.tree(m_ent.file).kind(ty_node) != K::None {
            self.ty(&inner, ty_node).ok().or(self.last_expr_ty)
        } else if matches!(v, CtValue::Record(_))
            && self.tree(m_ent.file).kind(rhs) == K::StructLit
            && self.tree(m_ent.file).kind(self.tree(m_ent.file).child(rhs, 0)) != K::None
        {
            self.ty(&inner, self.tree(m_ent.file).child(rhs, 0)).ok().or(self.last_expr_ty)
        } else {
            self.s.entities.const_type(m).or(self.last_expr_ty)
        };
        self.s.memo.results.insert(key.clone(), v.clone());
        if let Some(ty) = ty {
            self.s.memo.const_tys.insert(key.clone(), ty);
        }
        if let Some(caches) = self.caches.as_deref_mut() {
            caches.memo.insert(key, v.clone());
        }
        Ok((v, ty))
    }

    /// Checks whether `args` match `params[self_offset..]` by arity and compile-time `ParamMatch` patterns.
    /// Returns `Ok(Some(value_match_count))` on match, `Ok(None)` on mismatch.
    fn ct_match_params(
        &mut self,
        env: &Env,
        params: &[crate::types::header::Param],
        self_offset: usize,
        args: &[NodeId],
    ) -> Result<Option<usize>, Stop> {
        use crate::types::header::ParamMatch;
        let tree = self.tree(env.file);
        let tokens = self.tokens(env.file);
        let tail = &params[self_offset..];
        let mut positional = SmallVec::<[NodeId; 4]>::new();
        for &a in args {
            if tree.kind(a) != K::NamedArg {
                positional.push(a);
            }
        }
        if positional.len() > tail.len() {
            return Ok(None);
        }
        // Every remaining parameter after positional args must have a default or be passed by name.
        for (i, p) in tail.iter().enumerate() {
            if i < positional.len() {
                continue;
            }
            let by_name = args.iter().any(|&a| {
                tree.kind(a) == K::NamedArg && self.ident(env.file, tree.child(a, 0)).0 == p.name
            });
            if !by_name && p.default.is_none() && p.default_val.is_none() {
                return Ok(None);
            }
        }
        let mut vm_count = 0usize;
        for (i, p) in tail.iter().enumerate() {
            let Some(ref vm) = p.value_match else {
                continue;
            };
            let Some(&a) = positional.get(i) else {
                return Ok(None);
            };
            let ok = match vm {
                ParamMatch::Tag(expected) => {
                    tree.kind(a) == K::ImplicitMember
                        && tree
                            .tokens(a)
                            .find(|&t| matches!(tokens.get_kind(t), Tok::Identifier | Tok::RawIdentifier))
                            .is_some_and(|t| tokens.get_identifier(t) == *expected)
                }
                ParamMatch::Int(expected) => {
                    let saved = self.problems.len();
                    let res = self.fold(env, a);
                    match res {
                        Ok(CtValue::Int(v)) => v == *expected,
                        Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                        _ => {
                            self.problems.truncate(saved);
                            false
                        }
                    }
                }
                ParamMatch::Str(expected) => {
                    let saved = self.problems.len();
                    let res = self.fold(env, a);
                    match res {
                        Ok(CtValue::Bytes(b)) => b.as_ref() == expected.as_bytes(),
                        Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                        _ => {
                            self.problems.truncate(saved);
                            false
                        }
                    }
                }
                ParamMatch::Bool(expected) => {
                    let saved = self.problems.len();
                    let res = self.fold(env, a);
                    match res {
                        Ok(CtValue::Bool(b)) => b == *expected,
                        Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                        _ => {
                            self.problems.truncate(saved);
                            false
                        }
                    }
                }
                ParamMatch::Char(expected) => {
                    if tree.kind(a) == K::Char
                        && let Some(at) = tree.token(a)
                        && tokens.get_kind(at) == Tok::CharLiteral
                    {
                        tokens.get_char_literal(at) == *expected
                    } else {
                        let saved = self.problems.len();
                        let res = self.fold(env, a);
                        match res {
                            Ok(CtValue::Int(v)) => v == i128::from(*expected as u32),
                            Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                            _ => {
                                self.problems.truncate(saved);
                                false
                            }
                        }
                    }
                }
            };
            if !ok {
                return Ok(None);
            }
            vm_count += 1;
        }
        Ok(Some(vm_count))
    }

    /// Checks whether all `where` clauses of extension method `m` hold for `target_ty` and `args`.
    fn ct_ext_where_holds(
        &mut self,
        env: &Env,
        target_ty: TypeId,
        m: EntityId,
        ext_args: &[CtValue],
        self_offset: usize,
        args: &[NodeId],
    ) -> Result<bool, Stop> {
        let Header::Function(h) = self.header(m)? else {
            return Ok(false);
        };
        if h.where_.is_empty() {
            return Ok(true);
        }
        let wheres: SmallVec<[NodeId; 2]> = h.where_.iter().copied().collect();
        let params: SmallVec<[(IdentifierId, bool); 4]> = h
            .params
            .iter()
            .skip(self_offset)
            .map(|p| (p.name, p.value_match.is_some()))
            .collect();
        let m_ent = *self.s.entities.get(m);
        let mut w_env = Env::new(m_ent.file);
        if let Some(ext) = m_ent.owner {
            let ext_bindings = self.ext_bindings_for(ext, target_ty, ext_args)?;
            for (b, val) in ext_bindings {
                w_env.bind(b, val);
            }
        }
        let tree = self.tree(env.file);
        let mut pos = 0usize;
        for &a in args {
            if tree.kind(a) == K::NamedArg {
                let name = self.ident(env.file, tree.child(a, 0)).0;
                let saved = self.problems.len();
                match self.fold(env, tree.child(a, 1)) {
                    Ok(v) => w_env.bind(name, v),
                    Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                    _ => {
                        self.problems.truncate(saved);
                        return Ok(false);
                    }
                }
            } else {
                let Some(&(pname, is_vm)) = params.get(pos) else {
                    break;
                };
                pos += 1;
                if is_vm {
                    continue;
                }
                let saved = self.problems.len();
                match self.fold(env, a) {
                    Ok(v) => w_env.bind(pname, v),
                    Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                    _ => {
                        self.problems.truncate(saved);
                        return Ok(false);
                    }
                }
            }
        }
        let prev_call_file = self.call_site_file;
        self.call_site_file = Some(env.file);
        for w in wheres {
            let saved = self.problems.len();
            let res = self.fold(&w_env, w);
            match res {
                Ok(CtValue::Bool(true)) => {}
                Err(Stop::Wait(k)) => {
                    self.call_site_file = prev_call_file;
                    return Err(Stop::Wait(k));
                }
                _ => {
                    self.problems.truncate(saved);
                    self.call_site_file = prev_call_file;
                    return Ok(false);
                }
            }
        }
        self.call_site_file = prev_call_file;
        Ok(true)
    }

    /// Evaluates a static extension method call (`T.minValue()`, `T.bits()`, `Box(i32).defaultVal()`)
    /// at compile time with `Self = t` and the extension's matched binders bound in `Env`.
    fn eval_ext_static_method(
        &mut self,
        env: &Env,
        n: NodeId,
        t: TypeId,
        method_name: IdentifierId,
        args: &[NodeId],
    ) -> Result<Option<CtValue>, Stop> {
        self.generic_stop(&[CtValue::Type(t)])?;
        let members = crate::types::traits::members_of(self, env.file, t, Some(method_name))?;
        let mut candidates: SmallVec<[(EntityId, Vec<CtValue>); 2]> = SmallVec::new();
        let mut best_vm = 0usize;
        for (m, ext_args) in members {
            if !matches!(self.s.entities.get(m).kind, EntityKind::Function(_)) {
                continue;
            }
            let Header::Function(h) = self.header(m)? else {
                continue;
            };
            // Skip instance methods (first parameter named `self`).
            if h.params
                .first()
                .is_some_and(|p| p.name == self.s.common.self_)
            {
                continue;
            }
            if let Some(vm_count) = self.ct_match_params(env, &h.params, 0, args)? {
                if vm_count > best_vm {
                    candidates.clear();
                    best_vm = vm_count;
                }
                if vm_count == best_vm {
                    candidates.push((m, ext_args));
                }
            }
        }
        if candidates.len() > 1 {
            let mut filtered = SmallVec::<[(EntityId, Vec<CtValue>); 2]>::new();
            for (m, ext_args) in candidates {
                if self.ct_ext_where_holds(env, t, m, &ext_args, 0, args)? {
                    filtered.push((m, ext_args));
                }
            }
            candidates = filtered;
        }
        if candidates.len() != 1 {
            return Ok(None);
        }
        let (m, ext_args) = candidates.pop().expect("one");
        let ext_owner = self.s.entities.get(m).owner;
        let ext_bindings = if let Some(ext) = ext_owner {
            self.ext_bindings_for(ext, t, &ext_args)?
        } else {
            SmallVec::new()
        };
        let v =
            self.call_fn_with_ext(env, n, m, args, None, &ext_bindings, &ext_args, ext_owner)?;
        Ok(Some(v))
    }

    /// Evaluates an instance extension method call on a scalar compile-time value (e.g. `(0x1234u16).byteSwap()`,
    /// `(255u32).countOnes()`, `(-42i32).to(i64)`, `2.0.fma(3.0, 4.0)`) with `Self`, extension binders, and typed `self`.
    fn eval_ext_instance_method(
        &mut self,
        env: &Env,
        n: NodeId,
        base: CtValue,
        recv_ty: TypeId,
        method_name: IdentifierId,
        args: &[NodeId],
    ) -> Result<Option<CtValue>, Stop> {
        self.generic_stop(&[CtValue::Type(recv_ty)])?;
        if !matches!(base, CtValue::Array(_)) {
            self.generic_stop(std::slice::from_ref(&base))?;
        }
        let members = crate::types::traits::members_of(self, env.file, recv_ty, Some(method_name))?;
        let mut candidates: SmallVec<[(EntityId, Vec<CtValue>); 2]> = SmallVec::new();
        let mut best_vm = 0usize;
        for (m, ext_args) in members {
            if !matches!(self.s.entities.get(m).kind, EntityKind::Function(_)) {
                continue;
            }
            let Header::Function(h) = self.header(m)? else {
                continue;
            };
            if !h
                .params
                .first()
                .is_some_and(|p| p.name == self.s.common.self_)
            {
                continue;
            }
            if let Some(vm_count) = self.ct_match_params(env, &h.params, 1, args)? {
                if vm_count > best_vm {
                    candidates.clear();
                    best_vm = vm_count;
                }
                if vm_count == best_vm {
                    candidates.push((m, ext_args));
                }
            }
        }
        if candidates.len() > 1 {
            let mut filtered = SmallVec::<[(EntityId, Vec<CtValue>); 2]>::new();
            for (m, ext_args) in candidates {
                if self.ct_ext_where_holds(env, recv_ty, m, &ext_args, 1, args)? {
                    filtered.push((m, ext_args));
                }
            }
            candidates = filtered;
        }
        if candidates.len() != 1 {
            return Ok(None);
        }
        let (m, ext_args) = candidates.pop().expect("one");
        let ext_owner = self.s.entities.get(m).owner;
        let ext_bindings = if let Some(ext) = ext_owner {
            self.ext_bindings_for(ext, recv_ty, &ext_args)?
        } else {
            SmallVec::new()
        };
        let v = self.call_fn_with_ext(
            env,
            n,
            m,
            args,
            Some((base, recv_ty)),
            &ext_bindings,
            &ext_args,
            ext_owner,
        )?;
        Ok(Some(v))
    }

    /// Collects `(Self, target_ty)` plus `(binder_i, ext_args[i])` for an extension `ext`.
    fn ext_bindings_for(
        &mut self,
        ext: EntityId,
        target_ty: TypeId,
        ext_args: &[CtValue],
    ) -> Result<SmallVec<[(IdentifierId, CtValue); 4]>, Stop> {
        let mut out: SmallVec<[(IdentifierId, CtValue); 4]> = SmallVec::new();
        out.push((self.s.common.self_type, CtValue::Type(target_ty)));
        if let Header::Extension { binders, .. } = self.header(ext)? {
            let binders = binders.clone();
            for (b, val) in binders.into_iter().zip(ext_args.iter()) {
                out.push((b, val.clone()));
            }
        }
        Ok(out)
    }

    // MARK: KeyPaths

    /// Folds an explicit-root key path (`\Point.y`, `\User.address.city`, `\Option(i32).some`, `\(i32, str).0`).
    fn fold_keypath(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        self.fold_keypath_with_root(env, n, None)
    }

    /// Folds a key path (`\Root.member` or root-inferred `\.member` when `inferred_root` is supplied).
    pub(super) fn fold_keypath_with_root(
        &mut self,
        env: &Env,
        n: NodeId,
        inferred_root: Option<TypeId>,
    ) -> Result<CtValue, Stop> {
        let tree = self.tree(env.file);
        let children: SmallVec<[NodeId; 6]> = tree.nodes(n).collect();
        if children.len() < 2 {
            return self.fail(env, n, Problem::NeedsVm);
        }
        let (root, idx) = if tree.kind(children[0]) == K::None {
            let Some(root) = inferred_root else {
                return self.fail(env, n, Problem::NeedsVm);
            };
            (root, 1usize)
        } else {
            // Resolve root type (including module-qualified paths like `\core.syntax.Span.line`)
            let mut root_val = self.fold(env, children[0])?;
            let mut idx = 1usize;
            while let CtValue::Module(m) = root_val {
                if idx >= children.len() {
                    return self.fail(env, n, Problem::NotAType);
                }
                let step = children[idx];
                match tree.kind(step) {
                    K::Name => {
                        let (name, _) = self.ident(env.file, step);
                        root_val = self.member(env, step, CtValue::Module(m), name)?;
                        idx += 1;
                    }
                    K::Call => {
                        let callee_n = tree.child(step, 0);
                        let (name, _) = self.ident(env.file, callee_n);
                        let callee = self.member(env, callee_n, CtValue::Module(m), name)?;
                        let cargs: SmallVec<[NodeId; 4]> = tree.nodes(step).skip(1).collect();
                        root_val = self.call_callee(env, step, callee, &cargs)?;
                        idx += 1;
                    }
                    _ => return self.fail(env, step, Problem::NotAType),
                }
            }
            let CtValue::Type(root) = root_val else {
                return self.fail(env, children[0], Problem::NotAType);
            };
            (root, idx)
        };
        let step_nodes = &children[idx..];
        if step_nodes.is_empty() {
            return self.fail(env, n, Problem::NeedsVm);
        }
        let tokens = self.tokens(env.file);
        let mut raw: SmallVec<[Result<IdentifierId, u32>; 4]> = SmallVec::new();
        for &sn in step_nodes {
            match tree.kind(sn) {
                K::Name => {
                    let at = tree.token(sn).ok_or(Stop::Failed)?;
                    if tokens.get_kind(at) == Tok::IntLiteral {
                        let i = tokens
                            .value_store
                            .get_int(&tokens.get_int_literal(at))
                            .to_i128()
                            .and_then(|v| u32::try_from(v).ok())
                            .ok_or(Stop::Failed)?;
                        raw.push(Err(i));
                    } else {
                        raw.push(Ok(tokens.get_identifier(at)));
                    }
                }
                K::Real => {
                    let span = tree.span(sn);
                    let text =
                        crate::report::source_text(tokens, span.start_index(), span.end_index());
                    for part in text.split('.') {
                        let i = part.parse::<u32>().map_err(|_| Stop::Failed)?;
                        raw.push(Err(i));
                    }
                }
                _ => return self.fail(env, sn, Problem::NeedsVm),
            }
        }
        if raw.len() == 1 && raw[0] == Ok(self.s.common.self_) {
            return Ok(CtValue::KeyPath(Box::new(CtKeyPath::Field {
                root,
                value: root,
                steps: Box::new([]),
            })));
        }
        // Enum variant case path
        if raw.len() == 1
            && let Ok(name) = raw[0]
            && let Type::Nominal { entity, args } = self.s.types.get(root)
            && self.s.entities.get(*entity).kind == EntityKind::Enum
        {
            let (entity, args) = (*entity, args.clone());
            if let Header::Enum(eh) = self.header(entity)?
                && let Some((vidx, v)) =
                    eh.variants.iter().enumerate().find(|(_, v)| v.name == name)
            {
                let payload = match v.payload.len() {
                    0 => self.s.types.unit(),
                    1 => crate::types::subst::subst(self.s, v.payload[0], entity, &args),
                    _ => {
                        let elems: Box<[TypeId]> = v
                            .payload
                            .iter()
                            .map(|&p| crate::types::subst::subst(self.s, p, entity, &args))
                            .collect();
                        self.s.types.intern(Type::Tuple {
                            elems,
                            names: Box::new([]),
                        })
                    }
                };
                return Ok(CtValue::KeyPath(Box::new(CtKeyPath::Case {
                    root,
                    payload,
                    variant: name,
                    index: vidx as u32,
                })));
            }
        }
        // Single-step method fallback (`\Tx.rollback` / `\.rollback` -> `MemberPath(Root, Sig)`):
        // check before record field failure when `raw.len() == 1`.
        if raw.len() == 1
            && let Ok(name) = raw[0]
        {
            let is_record_field = if let Type::Nominal { entity, .. } = self.s.types.get(root) {
                let entity = *entity;
                matches!(self.header(entity).ok(), Some(Header::Record(h)) if h.fields.iter().any(|f| f.name == name))
            } else if let Type::Tuple { names, .. } = self.s.types.get(root) {
                names.contains(&name)
            } else {
                false
            };
            if !is_record_field
                && let Some(m_ct) = self.fold_member_path_method(env, root, name)?
            {
                return Ok(m_ct);
            }
        }
        // Field / tuple chain
        let mut cur = root;
        let mut steps = Vec::with_capacity(raw.len());
        for r in raw {
            match r {
                Err(tidx) => {
                    let Type::Tuple { elems, .. } = self.s.types.get(cur) else {
                        return self.fail(env, n, Problem::NeedsVm);
                    };
                    let &ety = elems.get(tidx as usize).ok_or(Stop::Failed)?;
                    steps.push(KeyPathStep::TupleIndex(tidx));
                    cur = ety;
                }
                Ok(name) => {
                    if let Type::Tuple { elems, names } = self.s.types.get(cur) {
                        let pos = names
                            .iter()
                            .position(|&id| id == name)
                            .ok_or(Stop::Failed)?;
                        steps.push(KeyPathStep::TupleIndex(pos as u32));
                        cur = elems[pos];
                        continue;
                    }
                    let Type::Nominal { entity, args } = self.s.types.get(cur) else {
                        return self.fail(env, n, Problem::NeedsVm);
                    };
                    let (entity, args) = (*entity, args.clone());
                    let Header::Record(h) = self.header(entity)? else {
                        return self.fail(env, n, Problem::NeedsVm);
                    };
                    let f = h
                        .fields
                        .iter()
                        .find(|f| f.name == name)
                        .ok_or(Stop::Failed)?;
                    let fty = crate::types::subst::subst(self.s, f.ty, entity, &args);
                    steps.push(KeyPathStep::Field(f.name));
                    cur = fty;
                }
            }
        }
        Ok(CtValue::KeyPath(Box::new(CtKeyPath::Field {
            root,
            value: cur,
            steps: steps.into_boxed_slice(),
        })))
    }

    /// Resolves a single-step method keypath (`\Tx.rollback` / `\.rollback`) into `CtKeyPath::Member`.
    fn fold_member_path_method(
        &mut self,
        env: &Env,
        root: TypeId,
        name: IdentifierId,
    ) -> Result<Option<CtValue>, Stop> {
        // `\Trait.member`: the member is the trait's, and each type that has it has its own signature
        if let Type::Nominal { entity, .. } = self.s.types.get(root)
            && let Header::Trait(h) = self.header(*entity)?
            && h.required.iter().chain(&h.provided_methods).any(|r| r.name == name)
        {
            let sig = self.s.types.deferred();
            return Ok(Some(CtValue::KeyPath(Box::new(CtKeyPath::Member { root, sig, name, entity: None }))));
        }
        let members = crate::types::traits::members_of(self, env.file, root, Some(name))?;
        let Some((m, ext_args)) = members
            .into_iter()
            .find(|&(m, _)| matches!(self.s.entities.get(m).kind, EntityKind::Function(_)))
        else {
            return Ok(None);
        };
        let Header::Function(fh) = self.header(m)? else {
            return Ok(None);
        };
        let ext_owner = self.s.entities.get(m).owner;
        let sub_ty = |t: TypeId| {
            if let Some(ext) = ext_owner {
                crate::types::subst::subst(self.s, t, ext, &ext_args)
            } else {
                t
            }
        };
        let params: Box<[TypeId]> = fh
            .params
            .iter()
            .filter(|p| p.kind == crate::types::header::ParamKind::Run)
            .map(|p| sub_ty(p.ty))
            .collect();
        let result = sub_ty(fh.result.unwrap_or_else(|| self.s.types.unit()));
        let sig = self.s.types.intern(Type::Fn { params, result, thin: false, contextless: false, once: false });
        Ok(Some(CtValue::KeyPath(Box::new(CtKeyPath::Member {
            root,
            sig,
            name,
            entity: Some(m),
        }))))
    }

    /// Evaluates compile-time methods on a [`CtKeyPath`] (`offset`, `name`, `path`, `index`, `then`).
    fn eval_keypath_method(
        &mut self,
        env: &Env,
        n: NodeId,
        kp: &CtKeyPath,
        method: IdentifierId,
        args: &[CtValue],
    ) -> Result<Option<CtValue>, Stop> {
        let mname = self.text(method);
        match (kp, mname) {
            (CtKeyPath::Field { root, steps, .. }, "offset") if args.is_empty() => {
                let sizer = crate::types::layout::Sizer::eager(self.s, self.stages);
                match sizer.keypath_byte_offset(*root, steps) {
                    Ok(off) => Ok(Some(CtValue::Int(i128::from(off)))),
                    Err(crate::types::layout::KeyPathOffsetErr::Size(
                        crate::types::layout::SizeStop::Wait(k),
                    )) => Err(Stop::Wait(k)),
                    Err(_) => self.fail(env, n, Problem::NeedsVm),
                }
            }
            (CtKeyPath::Field { steps, .. }, "name") if args.is_empty() => {
                let ids = self.s.stores.identifiers();
                let leaf = match steps.last() {
                    Some(KeyPathStep::Field(id)) => ids.get(*id).to_string(),
                    Some(KeyPathStep::TupleIndex(i)) => i.to_string(),
                    None => "self".to_string(),
                };
                Ok(Some(CtValue::Bytes(std::sync::Arc::from(leaf.as_bytes()))))
            }
            (CtKeyPath::Field { steps, .. }, "path") if args.is_empty() => {
                let ids = self.s.stores.identifiers();
                let full = if steps.is_empty() {
                    "self".to_string()
                } else {
                    steps
                        .iter()
                        .map(|s| match s {
                            KeyPathStep::Field(id) => ids.get(*id).to_string(),
                            KeyPathStep::TupleIndex(i) => i.to_string(),
                        })
                        .collect::<Vec<_>>()
                        .join(".")
                };
                Ok(Some(CtValue::Bytes(std::sync::Arc::from(full.as_bytes()))))
            }
            (CtKeyPath::Field { .. }, "info") if args.is_empty() => {
                match crate::lower::typeinfo::build_keypath_member_ct(self.s, self.stages, kp, |child_ty| {
                    Ok(CtValue::Ptr(crate::comptime::value::CtPtr::Value(std::sync::Arc::new(
                        CtValue::Type(child_ty),
                    ))))
                }) {
                    Ok(Some(v)) => Ok(Some(v)),
                    Ok(None) => self.fail(env, n, Problem::NeedsVm),
                    Err(crate::types::layout::SizeStop::Wait(k)) => Err(Stop::Wait(k)),
                    Err(_) => Err(Stop::Failed),
                }
            }
            (CtKeyPath::Field { root, steps, .. }, "then") if args.len() == 1 => {
                if let CtValue::KeyPath(other) = &args[0]
                    && let CtKeyPath::Field {
                        value, steps: s2, ..
                    } = other.as_ref()
                {
                    let mut combined = Vec::with_capacity(steps.len() + s2.len());
                    combined.extend_from_slice(steps);
                    combined.extend_from_slice(s2);
                    return Ok(Some(CtValue::KeyPath(Box::new(CtKeyPath::Field {
                        root: *root,
                        value: *value,
                        steps: combined.into_boxed_slice(),
                    }))));
                }
                Ok(None)
            }
            (CtKeyPath::Member { name, .. }, "name") if args.is_empty() => {
                let text = self.s.stores.identifiers().get(*name);
                Ok(Some(CtValue::Bytes(std::sync::Arc::from(text.as_bytes()))))
            }
            (CtKeyPath::Member { root, name, .. }, "sourceCode") if args.len() == 1 => {
                let CtValue::Type(t) = args[0] else { return Ok(None) };
                let source = crate::types::traits::member_source(self, env.file, *root, *name, t)?;
                Ok(Some(CtValue::Int(source)))
            }
            (CtKeyPath::Case { index, .. }, "index") if args.is_empty() => {
                Ok(Some(CtValue::Int(i128::from(*index))))
            }
            (CtKeyPath::Case { variant, .. }, "name") if args.is_empty() => {
                let text = self.s.stores.identifiers().get(*variant);
                Ok(Some(CtValue::Bytes(std::sync::Arc::from(text.as_bytes()))))
            }
            _ => Ok(None),
        }
    }

    /// `f` applied to `args` by position (the rest take their defaults): how the checker tests a bound (`Integer(T)`).
    /// Evaluates `@compiler(Ops.hasOp) hasOp($T: type, $op: Code, $Rhs: type = T, $fixity: OpFixity = .auto) -> bool`.
    fn eval_has_op(&mut self, env: &Env, n: NodeId, args: &[CtValue]) -> Result<CtValue, Stop> {
        // Only check genericness on type/fixity args (skip arg 1 which is raw `Code`).
        for (idx, a) in args.iter().enumerate() {
            if idx != 1 && self.is_generic(a) {
                return Err(Stop::Generic);
            }
        }
        let Some(CtValue::Type(lhs)) = args.first() else {
            return self.fail(env, n, Problem::NotAType);
        };
        let Some((op_id, is_subscript)) = args.get(1).and_then(|v| self.extract_op_from_code(v)) else {
            return self.fail(env, n, Problem::BadArguments { what: "an operator (e.g. `+` or `(+)`)".into() });
        };
        let rhs = match args.get(2) {
            Some(CtValue::Type(r)) => *r,
            _ => *lhs,
        };
        let fixity_idx = match args.get(3) {
            Some(CtValue::Variant { index, .. }) => *index,
            Some(CtValue::Int(i)) => *i as u32,
            _ => 0,
        };
        use crate::types::traits::OpFixity as F;
        let from = self.call_site_file.unwrap_or(env.file);
        let ok = match fixity_idx {
            1 => crate::types::traits::has_operator(self, from, op_id, F::Infix, &[*lhs, rhs])?,
            2 => crate::types::traits::has_operator(self, from, op_id, F::Prefix, &[*lhs])?,
            3 => crate::types::traits::has_operator(self, from, op_id, F::Postfix, &[*lhs])?,
            4 => crate::types::traits::has_operator(self, from, op_id, F::Subscript, &[*lhs, rhs])?,
            _ => {
                if is_subscript {
                    crate::types::traits::has_operator(self, from, op_id, F::Subscript, &[*lhs, rhs])?
                } else {
                    let info = self.s.ops.get(op_id);
                    let op_text = self.s.stores.identifiers().get(op_id);
                    if op_text == "!" || (info.infix.is_none() && info.prefix) {
                        crate::types::traits::has_operator(self, from, op_id, F::Prefix, &[*lhs])?
                    } else if info.infix.is_none() && info.postfix {
                        crate::types::traits::has_operator(self, from, op_id, F::Postfix, &[*lhs])?
                    } else {
                        crate::types::traits::has_operator(self, from, op_id, F::Infix, &[*lhs, rhs])?
                    }
                }
            }
        };
        self.last_expr_ty = Some(self.s.types.intern(Type::Mask { lanes: 1, scalable: false }));
        Ok(CtValue::Bool(ok))
    }

    /// Extracts an operator spelling (`+`, `(+)`, `-`, `**`, `..`, `[]`, ...) from a `$op: Code` argument.
    /// Returns `(op_id, is_subscript)`.
    fn extract_op_from_code(&self, val: &CtValue) -> Option<(IdentifierId, bool)> {
        let CtValue::Code(code) = val else {
            return None;
        };
        match code.as_ref() {
            crate::comptime::value::CtCode::Node { file, node } => {
                let t = self.tree(*file);
                let tokens = self.tokens(*file);
                let mut cur = *node;
                while t.kind(cur) == K::Paren {
                    let Some(inner) = t.nodes(cur).next() else {
                        return None;
                    };
                    cur = inner;
                }
                match t.kind(cur) {
                    K::Name => {
                        let tok = t.token(cur)?;
                        Some((tokens.get_identifier(tok), false))
                    }
                    K::Prefix if t.nodes(cur).next().is_none() => {
                        let tok = t.token(cur)?;
                        Some((tokens.get_identifier(tok), false))
                    }
                    K::Array if t.nodes(cur).next().is_none() => {
                        Some((self.s.stores.identifiers().intern("[]"), true))
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    pub fn apply(
        &mut self,
        env: &Env,
        n: NodeId,
        f: EntityId,
        args: &[CtValue],
    ) -> Result<CtValue, Stop> {
        let Header::Function(h) = self.header(f)? else {
            return Err(Stop::Failed);
        };
        if args.len() > h.params.len() {
            return Err(Stop::Failed);
        }
        // Fast path: all parameters supplied, no defaults needed -> look up memo directly without building Env.
        if args.len() == h.params.len() {
            self.generic_stop(args)?;
            if Some(f) == self.s.well_known.loc_of {
                return self.eval_loc_of(env, n, args);
            }
            if Some(f) == self.s.well_known.has_op {
                return self.eval_has_op(env, n, args);
            }
            if crate::comptime::host::is_vm_compiler_binding(self.s, f) {
                let call_at = self.tree(env.file).span(n).start_index();
                let res = crate::comptime::host::dispatch_compiler_binding(
                    self.s,
                    self.stages,
                    f,
                    args,
                    &[],
                    &[],
                    env.file,
                    call_at,
                );
                self.emitted_diags.extend(crate::comptime::host::take_emitted_diags());
                return match res {
                    Ok(v) => Ok(v),
                    Err(_) => {
                        if let Some(k) = crate::comptime::host::take_wait_key() {
                            Err(Stop::Wait(k))
                        } else {
                            self.fail(env, n, Problem::NeedsVm)
                        }
                    }
                };
            }
            if crate::comptime::target::is_target_binding(self.s, f)
                && let Some(v) = crate::comptime::target::eval_target_binding(
                    self.s,
                    self.stages,
                    f,
                    args,
                    true,
                )?
            {
                return Ok(v);
            }
            let memoize = !h.is_code_fn();
            let key: (EntityId, SmallVec<[CtValue; 4]>) = if memoize {
                (f, args.iter().cloned().collect())
            } else {
                (f, SmallVec::new())
            };
            if memoize {
                let concrete_ret = h.result.filter(|&r| {
                    !matches!(
                        self.s.types.get(r),
                        Type::Param { .. } | Type::Dependent { .. } | Type::Deferred | Type::Error
                    ) && !self.s.types.has_param(r)
                });
                if let Some(caches) = self.caches.as_deref()
                    && let Some(v) = caches.memo.get(&key)
                {
                    if let Some(rt) = concrete_ret {
                        self.last_expr_ty = Some(rt);
                    }
                    return Ok(v.clone());
                }
                if let Some(v) = self.s.memo.results.get(&key) {
                    let v = v.clone();
                    if let Some(caches) = self.caches.as_deref_mut() {
                        caches.memo.insert(key, v.clone());
                    }
                    if let Some(rt) = concrete_ret {
                        self.last_expr_ty = Some(rt);
                    }
                    return Ok(v);
                }
            }
            let fn_entity = self.s.entities.get(f);
            let (block_body, is_ir_body) =
                if h.body.is_none() && matches!(fn_entity.kind, EntityKind::Function(_)) {
                    let fn_tree = self.tree(fn_entity.file);
                    let b = fn_tree.child(fn_tree.child(fn_entity.node, 3), 4);
                    ((fn_tree.kind(b) == K::Block).then_some(b), fn_tree.kind(b) == K::IrBody)
                } else {
                    (None, false)
                };
            if h.body.is_none() && block_body.is_none() && !is_ir_body {
                return self.fail(env, n, Problem::NeedsVm);
            }
            if self.depth >= MAX_DEPTH {
                return self.fail(env, n, Problem::TooDeep);
            }
            let mut inner = Env::new(fn_entity.file);
            let mut param_tys: SmallVec<[Option<TypeId>; 4]> =
                SmallVec::with_capacity(h.params.len());
            for (p, v) in h.params.iter().zip(args) {
                let pty = if p.ty == self.s.types.type_type() {
                    inner.bind(p.name, v.clone());
                    Some(p.ty)
                } else {
                    let pty = self.resolve_sig_type(&inner, f, None, &[], args, p.ty)?;
                    if let Some(ty) = pty {
                        inner.bind_typed(p.name, v.clone(), ty);
                    } else {
                        inner.bind(p.name, v.clone());
                    }
                    pty
                };
                param_tys.push(pty);
            }
            if let Some(raw_ret) = h.result
                && let Some(ret_ty) = self.resolve_sig_type(&inner, f, None, &[], args, raw_ret)?
            {
                inner.expected_ret_ty = Some(ret_ty);
            }
            let vm_ret_ty = inner
                .expected_ret_ty
                .or_else(|| h.result.is_none().then(|| self.s.types.unit()));
            if let Some(ret_ty) = vm_ret_ty
                && let Some((v, pure)) =
                    self.try_run_on_vm(env, n, f, h, &param_tys, args, &[], ret_ty)?
            {
                self.last_expr_ty = Some(ret_ty);
                if memoize && pure {
                    self.s.memo.record_result(key.clone(), v.clone());
                    if let Some(caches) = self.caches.as_deref_mut() {
                        caches.memo.insert(key, v.clone());
                    }
                }
                return Ok(v);
            }
            if is_ir_body {
                return self.fail(env, n, Problem::NeedsVm);
            }
            let prev_diags = self.emitted_diags.len();
            self.depth += 1;
            let result = if let Some(body) = h.body {
                self.fold_expected(&inner, body, inner.expected_ret_ty)
            } else {
                let exp = inner.expected_ret_ty;
                match self.fold_block_flow_expected(&mut inner, block_body.expect("checked"), exp) {
                    Ok(BlockFlow::Value(v) | BlockFlow::Return(v)) => Ok(v),
                    Err(e) => Err(e),
                }
            };
            self.depth -= 1;
            let v = result?;
            if let Some(ret_ty) = inner.expected_ret_ty {
                self.last_expr_ty = Some(ret_ty);
            }
            if memoize && self.emitted_diags.len() == prev_diags {
                self.s.memo.record_result(key.clone(), v.clone());
                if let Some(caches) = self.caches.as_deref_mut() {
                    caches.memo.insert(key, v.clone());
                }
            }
            return Ok(v);
        }
        let mut given: SmallVec<[Option<CtValue>; 4]> = SmallVec::with_capacity(h.params.len());
        for a in args {
            given.push(Some(a.clone()));
        }
        given.resize(h.params.len(), None);
        self.run(env, n, f, &given)
    }

    /// Runs `f`'s body (expression or compile-time block) with its parameters bound: the values given, the defaults
    /// for the rest. Pure non-`Code` functions are memoized per function and arguments.
    pub(crate) fn run_fn(
        &mut self,
        env: &Env,
        n: NodeId,
        f: EntityId,
        given: &[Option<CtValue>],
    ) -> Result<CtValue, Stop> {
        self.run(env, n, f, given)
    }

    fn run(
        &mut self,
        env: &Env,
        n: NodeId,
        f: EntityId,
        given: &[Option<CtValue>],
    ) -> Result<CtValue, Stop> {
        let empty_tys: SmallVec<[Option<TypeId>; 4]> = smallvec::smallvec![None; given.len()];
        self.run_with_ext_full(env, n, f, given, &empty_tys, &[], None, &[])
    }

    #[allow(clippy::too_many_arguments)]
    fn run_with_ext_full(
        &mut self,
        env: &Env,
        n: NodeId,
        f: EntityId,
        given: &[Option<CtValue>],
        given_tys: &[Option<TypeId>],
        ext_bindings: &[(IdentifierId, CtValue)],
        ext_owner: Option<EntityId>,
        ext_args: &[CtValue],
    ) -> Result<CtValue, Stop> {
        let Header::Function(h) = self.header(f)? else {
            return Err(Stop::Failed);
        };
        let memoize = !h.is_code_fn();
        // Fast memo lookup BEFORE setting up `Env`, resolving every parameter type, or re-folding `where` clauses!
        // Only hits for concrete, previously-validated calls with all arguments supplied (covers `SInt(32)`, `UInt(8)`,
        // `Integer(T)`, scalar ext methods, etc.).
        if memoize
            && given.len() == h.params.len()
            && given.iter().all(Option::is_some)
            && Some(f) != self.s.well_known.loc_of
            && Some(f) != self.s.well_known.has_op
            && !crate::comptime::target::is_target_binding(self.s, f)
            && h.result.is_none_or(|rt| {
                !self.s.types.has_param(rt)
                    && !matches!(self.s.types.get(rt), Type::Dependent { .. })
            })
        {
            let mut fast_vals: SmallVec<[CtValue; 4]> =
                SmallVec::with_capacity(ext_bindings.len() + given.len());
            for (_, val) in ext_bindings {
                fast_vals.push(val.clone());
            }
            for g in given {
                fast_vals.push(g.as_ref().unwrap().clone());
            }
            let fast_has_symbolic_array = fast_vals.iter().any(|v| {
                matches!(v, CtValue::Array(items) if items.iter().any(|x| self.is_generic(x)))
            });
            if !fast_has_symbolic_array {
                self.generic_stop(&fast_vals)?;
            }
            let key = (f, fast_vals);
            if let Some(caches) = self.caches.as_deref()
                && let Some(v) = caches.memo.get(&key)
            {
                if let Some(ret_ty) = h.result {
                    self.last_expr_ty = Some(ret_ty);
                }
                return Ok(v.clone());
            }
            if let Some(v) = self.s.memo.results.get(&key) {
                let v = v.clone();
                if let Some(caches) = self.caches.as_deref_mut() {
                    caches.memo.insert(key, v.clone());
                }
                if let Some(ret_ty) = h.result {
                    self.last_expr_ty = Some(ret_ty);
                }
                return Ok(v);
            }
        }
        let fn_entity = self.s.entities.get(f);
        let mut inner = Env::new(fn_entity.file);
        let mut memo_vals: SmallVec<[CtValue; 4]> =
            SmallVec::with_capacity(ext_bindings.len() + h.params.len());
        for (name, val) in ext_bindings {
            inner.bind(*name, val.clone());
            memo_vals.push(val.clone());
        }
        let mut values: SmallVec<[CtValue; 4]> = SmallVec::with_capacity(h.params.len());
        let mut param_tys: SmallVec<[Option<TypeId>; 4]> = SmallVec::with_capacity(h.params.len());
        for (idx, (p, value)) in h.params.iter().zip(given).enumerate() {
            let value = match (value, p.default) {
                (Some(v), _) => v.clone(),
                (None, Some(d)) => {
                    let expected = if p.ty == self.s.types.type_type() {
                        None
                    } else {
                        self.resolve_sig_type(&inner, f, ext_owner, ext_args, &values, p.ty)?
                            .or_else(|| {
                                matches!(self.s.types.get(p.ty), Type::Nominal { .. })
                                    .then_some(p.ty)
                            })
                    };
                    self.fold_expected(&inner, d, expected)?
                }
                (None, None) => {
                    let what = format!("an argument for `{}`", self.text(p.name));
                    return self.fail(env, n, Problem::BadArguments { what });
                }
            };
            let resolved_ty = if p.ty == self.s.types.type_type() {
                inner.bind(p.name, value.clone());
                Some(p.ty)
            } else {
                let resolved_ty = if let Some(crate::types::header::Variadic::Inferred {
                    elem,
                    count_name,
                    ..
                }) = p.variadic
                    && let CtValue::Array(items) = &value
                {
                    let count_val = CtValue::Int(items.len() as i128);
                    if let Some(cn) = count_name {
                        inner.bind(cn, count_val.clone());
                    }
                    self.resolve_sig_type(&inner, f, ext_owner, ext_args, &values, elem)?
                        .map(|elem_ty| {
                            self.s.types.intern(Type::Array {
                                elem: elem_ty,
                                len: count_val,
                            })
                        })
                } else {
                    match self.resolve_sig_type(&inner, f, ext_owner, ext_args, &values, p.ty)? {
                        Some(t) => Some(t),
                        None => given_tys.get(idx).copied().flatten(),
                    }
                };
                if let Some(ty) = resolved_ty {
                    inner.bind_typed(p.name, value.clone(), ty);
                } else {
                    inner.bind(p.name, value.clone());
                }
                resolved_ty
            };
            param_tys.push(resolved_ty);
            memo_vals.push(value.clone());
            values.push(value);
        }
        // a generic signature computes it at each call, whatever the body — except a slice with
        // symbolic elements (e.g. `[$D0]`), whose length-only methods can still run on the DIL VM.
        let has_symbolic_array = memo_vals.iter().any(|v| {
            matches!(v, CtValue::Array(items) if items.iter().any(|x| self.is_generic(x)))
        });
        if !has_symbolic_array {
            self.generic_stop(&memo_vals)?;
        }
        // Enforce any `where` constraints on the function / extension method once all binders are bound.
        for &w in &h.where_ {
            let saved_problems = self.problems.len();
            match self.fold_where(&inner, w) {
                Ok(CtValue::Bool(true)) => {}
                Ok(CtValue::Bool(false)) => {
                    let why = crate::types::why::why_false(self, env.file, &inner, w);
                    return self.fail(env, n, Problem::WhereFalse { of: "call".to_owned(), why });
                }
                Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                Err(Stop::Generic) => return Err(Stop::Generic),
                _ => {
                    self.problems.truncate(saved_problems);
                }
            }
        }
        if let Some(raw_ret) = h.result
            && let Some(ret_ty) =
                self.resolve_sig_type(&inner, f, ext_owner, ext_args, &values, raw_ret)?
        {
            inner.expected_ret_ty = Some(ret_ty);
        }
        if Some(f) == self.s.well_known.loc_of {
            return self.eval_loc_of(env, n, &values);
        }
        if Some(f) == self.s.well_known.has_op {
            return self.eval_has_op(env, n, &values);
        }
        if crate::comptime::host::is_vm_compiler_binding(self.s, f) {
            let call_at = self.tree(env.file).span(n).start_index();
            let res = crate::comptime::host::dispatch_compiler_binding(
                self.s,
                self.stages,
                f,
                &values,
                &[],
                &[],
                env.file,
                call_at,
            );
            self.emitted_diags.extend(crate::comptime::host::take_emitted_diags());
            return match res {
                Ok(v) => {
                    if let Some(ret_ty) = inner.expected_ret_ty {
                        self.last_expr_ty = Some(ret_ty);
                    }
                    Ok(v)
                }
                Err(_) => {
                    if let Some(k) = crate::comptime::host::take_wait_key() {
                        Err(Stop::Wait(k))
                    } else {
                        self.fail(env, n, Problem::NeedsVm)
                    }
                }
            };
        }
        if crate::comptime::target::is_target_binding(self.s, f)
            && let Some(v) =
                crate::comptime::target::eval_target_binding(self.s, self.stages, f, &values, true)?
        {
            if let Some(ret_ty) = inner.expected_ret_ty {
                self.last_expr_ty = Some(ret_ty);
            }
            return Ok(v);
        }
        let (block_body, is_ir_body) =
            if h.body.is_none() && matches!(fn_entity.kind, EntityKind::Function(_)) {
                let fn_tree = self.tree(fn_entity.file);
                let b = fn_tree.child(fn_tree.child(fn_entity.node, 3), 4);
                ((fn_tree.kind(b) == K::Block).then_some(b), fn_tree.kind(b) == K::IrBody)
            } else {
                (None, false)
            };
        if h.body.is_none() && block_body.is_none() && !is_ir_body {
            return self.fail(env, n, Problem::NeedsVm);
        }
        let memoize = !h.is_code_fn();
        let key = if memoize {
            (f, memo_vals)
        } else {
            (f, SmallVec::new())
        };
        if memoize {
            if let Some(caches) = self.caches.as_deref()
                && let Some(v) = caches.memo.get(&key)
            {
                if let Some(ret_ty) = inner.expected_ret_ty {
                    self.last_expr_ty = Some(ret_ty);
                }
                return Ok(v.clone());
            }
            if let Some(v) = self.s.memo.results.get(&key) {
                let v = v.clone();
                if let Some(caches) = self.caches.as_deref_mut() {
                    caches.memo.insert(key, v.clone());
                }
                if let Some(ret_ty) = inner.expected_ret_ty {
                    self.last_expr_ty = Some(ret_ty);
                }
                return Ok(v);
            }
        }
        if self.depth >= MAX_DEPTH {
            return self.fail(env, n, Problem::TooDeep);
        }
        let vm_ret_ty = inner
            .expected_ret_ty
            .or_else(|| h.result.is_none().then(|| self.s.types.unit()));
        if let Some(ret_ty) = vm_ret_ty
            && let Some((v, pure)) =
                self.try_run_on_vm(env, n, f, h, &param_tys, &values, ext_args, ret_ty)?
        {
            self.last_expr_ty = Some(ret_ty);
            if memoize && pure {
                self.s.memo.record_result(key.clone(), v.clone());
                if let Some(caches) = self.caches.as_deref_mut() {
                    caches.memo.insert(key, v.clone());
                }
            }
            return Ok(v);
        }
        if has_symbolic_array && self.generic {
            return Err(Stop::Generic);
        }
        if is_ir_body {
            return self.fail(env, n, Problem::NeedsVm);
        }
        let prev_diags = self.emitted_diags.len();
        self.depth += 1;
        let result = if let Some(body) = h.body {
            self.fold_expected(&inner, body, inner.expected_ret_ty)
        } else {
            let exp = inner.expected_ret_ty;
            match self.fold_block_flow_expected(&mut inner, block_body.expect("checked"), exp) {
                Ok(BlockFlow::Value(v) | BlockFlow::Return(v)) => Ok(v),
                Err(e) => Err(e),
            }
        };
        self.depth -= 1;
        let v = result?;
        if let Some(ret_ty) = inner.expected_ret_ty {
            self.last_expr_ty = Some(ret_ty);
        }
        if memoize && self.emitted_diags.len() == prev_diags {
            self.s.memo.record_result(key.clone(), v.clone());
            if let Some(caches) = self.caches.as_deref_mut() {
                caches.memo.insert(key, v.clone());
            }
        }
        Ok(v)
    }

    /// Attempts to execute a concrete runtime-typed function call directly on the session DIL VM instead of
    /// interpreting its AST in `Folder`.
    #[allow(clippy::too_many_arguments)]
    fn try_run_on_vm(
        &mut self,
        env: &Env,
        n: NodeId,
        f: EntityId,
        h: &crate::types::header::FnHeader,
        param_tys: &[Option<TypeId>],
        values: &[CtValue],
        ext_args: &[CtValue],
        ret_ty: TypeId,
    ) -> Result<Option<(CtValue, bool)>, Stop> {
        self.try_run_on_vm_with_nested(env, n, f, h, param_tys, values, ext_args, &[], ret_ty)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_run_on_vm_with_nested(
        &mut self,
        env: &Env,
        n: NodeId,
        f: EntityId,
        h: &crate::types::header::FnHeader,
        param_tys: &[Option<TypeId>],
        values: &[CtValue],
        ext_args: &[CtValue],
        nested_binder_tys: &[Option<TypeId>],
        ret_ty: TypeId,
    ) -> Result<Option<(CtValue, bool)>, Stop> {
        use crate::types::header::{Mode, ParamKind};
        use crate::units::entity::{Flavour, InstanceOf};

        let fn_entity = *self.s.entities.get(f);
        if !matches!(
            fn_entity.kind,
            EntityKind::Function(
                Flavour::Plain | Flavour::Op | Flavour::Suffix | Flavour::Prefix | Flavour::Ir
            )
        ) {
            return Ok(None);
        }
        if h.extern_.is_some()
            || (!h.nested_binders.is_empty() && nested_binder_tys.len() != h.nested_binders.len())
            || matches!(h.result_mode, Mode::Inout)
        {
            return Ok(None);
        }
        // Keep core's tiny 1-line bootstrap type primitives (`SInt`, `UInt`, `Float`, `Mask`, `Integer`, `Signed`,
        // `Unsigned`, `Base`, `Floating`, `MaskType`, `intSpec`, `floatSpec`, `maskLanes`, `maskScalable`) on the
        // zero-lowering bootstrap path so core headers check in ~0.14s without bootstrap cycles.
        if self.is_bootstrap_type_fn(f, h) {
            return Ok(None);
        }
        let type_ty = self.s.types.type_type();
        let has_run_param = h
            .params
            .iter()
            .any(|p| matches!(p.kind, ParamKind::Run | ParamKind::Pack));
        let has_type_param = h
            .params
            .iter()
            .any(|p| matches!(p.kind, ParamKind::Const | ParamKind::Bake) && p.ty == type_ty);
        // Keep core's zero-runtime-arg `$T: type` predicates (e.g. `LosslessFloat($Src: type, $Dst: type)`)
        // on the non-monomorphizing path so core headers never cycle on lowering during bootstrap.
        let in_core = self.s.workspace.core == Some(self.s.sources.get(fn_entity.file).package);
        if in_core && !has_run_param && has_type_param {
            return Ok(None);
        }
        if ext_args.iter().any(|a| match a {
            CtValue::Param { .. } => true,
            CtValue::Type(t) => self.s.types.is_open(*t),
            CtValue::Array(items) | CtValue::Tuple(items) => {
                items.iter().any(|x| self.is_generic(x))
            }
            _ => false,
        }) {
            return Ok(None);
        }
        if !self.is_vm_runtime_type(ret_ty)? {
            return Ok(None);
        }
        let mut has_type_binder = false;
        let mut binders: Vec<Option<TypeId>> = Vec::with_capacity(h.params.len());
        let mut const_binders: Vec<(u16, CtValue)> = Vec::new();
        for (i, p) in h.params.iter().enumerate() {
            let Some(val) = values.get(i) else {
                return Ok(None);
            };
            match p.kind {
                ParamKind::Run | ParamKind::Pack => {
                    if matches!(p.mode, Mode::Inout | Mode::Out) && !env.vars.is_empty() {
                        return Ok(None);
                    }
                    if let Some(crate::types::header::Variadic::Inferred { count_binder, .. }) =
                        p.variadic
                    {
                        let CtValue::Array(items) = val else {
                            return Ok(None);
                        };
                        const_binders.push((count_binder, CtValue::Int(items.len() as i128)));
                    }
                    let Some(pty) = param_tys.get(i).copied().flatten() else {
                        return Ok(None);
                    };
                    if !self.is_vm_runtime_type(pty)? {
                        return Ok(None);
                    }
                    if p.binder.is_some() {
                        has_type_binder = true;
                        binders.push(Some(pty));
                    } else {
                        binders.push(None);
                    }
                }
                ParamKind::Const | ParamKind::Bake => {
                    if p.value_match.is_some() {
                        binders.push(None);
                    } else if p.ty == type_ty {
                        let CtValue::Type(t) = *val else {
                            return Ok(None);
                        };
                        if self.s.types.is_open(t) {
                            return Ok(None);
                        }
                        has_type_binder = true;
                        binders.push(Some(t));
                    } else {
                        if matches!(val, CtValue::Param { .. }) {
                            return Ok(None);
                        }
                        binders.push(None);
                        const_binders.push((i as u16, val.clone()));
                    }
                }
            }
        }
        if !nested_binder_tys.is_empty() {
            for &nt in nested_binder_tys {
                if let Some(t) = nt {
                    if self.s.types.is_open(t) {
                        return Ok(None);
                    }
                    has_type_binder = true;
                }
                binders.push(nt);
            }
        }
        let binders_box: Box<[Option<TypeId>]> = if has_type_binder {
            binders.into_boxed_slice()
        } else {
            Box::new([])
        };
        let const_binders_box: Box<[(u16, CtValue)]> = const_binders.into_boxed_slice();
        let ext_box: Box<[CtValue]> = ext_args.into();
        let target = if binders_box.is_empty() && const_binders_box.is_empty() && ext_box.is_empty()
        {
            f
        } else {
            let of = InstanceOf {
                f,
                binders: binders_box,
                const_binders: const_binders_box,
                ext: ext_box,
                run: None,
            };
            self.s
                .entities
                .get_or_create_instance(self.stages, of, fn_entity)
        };
        match self
            .stages
            .check_stage(UnitId::Entity(target), EntityStage::Runnable)
        {
            Ok(()) => {}
            Err(Some(key)) => return Err(Stop::Wait(key)),
            Err(None) => return Ok(None),
        }
        // Ensure any top-level function arguments passed into the VM are also lowered and loaded.
        let mut fn_work: Vec<&CtValue> = values.iter().collect();
        while let Some(v) = fn_work.pop() {
            match v {
                CtValue::Function(fn_ent)
                    if matches!(self.s.entities.get(*fn_ent).kind, EntityKind::Function(_) | EntityKind::Instance) =>
                {
                    match self
                        .stages
                        .check_stage(UnitId::Entity(*fn_ent), EntityStage::Runnable)
                    {
                        Ok(()) => {}
                        Err(Some(key)) => return Err(Stop::Wait(key)),
                        Err(None) => return Ok(None),
                    }
                }
                CtValue::Tuple(items) | CtValue::Array(items) | CtValue::VariantOf { payload: items, .. } => {
                    fn_work.extend(items.iter());
                }
                CtValue::Vector(items) => fn_work.extend(items.iter()),
                CtValue::Record(fields) => fn_work.extend(fields.iter().map(|(_, fv)| fv)),
                _ => {}
            }
        }
        let entry = self
            .s
            .vm
            .loaded()
            .fn_entries
            .get(&target)
            .map(|e| e.clone());
        let Some(entry) = entry else {
            return Ok(None);
        };
        let call_at = self.tree(env.file).span(n).start_index();
        match crate::comptime::run::call_loaded_fn(
            self.s,
            self.stages,
            f,
            h,
            &entry,
            param_tys,
            values,
            ret_ty,
            env.file,
            call_at,
        ) {
            Ok((v, emitted)) => {
                let no_diags = emitted.is_empty();
                self.emitted_diags.extend(emitted);
                Ok(Some((v, entry.pure && no_diags)))
            }
            Err(crate::comptime::run::CallError::Wait(key)) => Err(Stop::Wait(key)),
            Err(crate::comptime::run::CallError::Generic) => Err(Stop::Generic),
            Err(crate::comptime::run::CallError::VmTrap(msg, _)) => {
                self.fail(env, n, Problem::ComptimeFailed(msg))?;
                unreachable!()
            }
            Err(crate::comptime::run::CallError::Marshal(_)) => Ok(None),
        }
    }

    /// Returns the cached compile-time `TypeDetail` `CtValue` for `target_ty`, building and caching it once per `TypeId`.
    fn cached_type_detail_ct(&self, target_ty: TypeId) -> Result<Option<CtValue>, Stop> {
        use crate::types::layout::SizeStop;
        if let Some(hit) = self.s.type_detail_ct.get(&target_ty) {
            return Ok(hit.clone());
        }
        let detail_opt = match crate::lower::typeinfo::build_type_detail_ct(
            self.s,
            self.stages,
            target_ty,
            |child_ty| {
                Ok(CtValue::Ptr(crate::comptime::value::CtPtr::Value(
                    std::sync::Arc::new(CtValue::Type(child_ty)),
                )))
            },
        ) {
            Ok(v) => v,
            Err(SizeStop::Wait(k)) => return Err(Stop::Wait(k)),
            Err(_) => return Err(Stop::Failed),
        };
        self.s.type_detail_ct.insert(target_ty, detail_opt.clone());
        Ok(detail_opt)
    }

    /// Folds `T.Info.record()` and `T.Info.variants()` directly from `build_type_detail_ct`,
    /// returning `Option(RecordInfo)` / `Option(VariantsInfo)` without constructing a full `TypeInfo` blob.
    fn try_type_info_method(
        &mut self,
        env: &Env,
        info_node: NodeId,
        method_name: IdentifierId,
    ) -> Result<Option<CtValue>, Stop> {
        let mname = self.text(method_name);
        let (variant_want, payload_struct) = match mname {
            "record" => ("record", "RecordInfo"),
            "variants" => ("variants", "VariantsInfo"),
            _ => return Ok(None),
        };
        let tree = self.tree(env.file);
        let c = &self.s.common;
        let tok_ident = |node: NodeId| -> Option<IdentifierId> {
            let tok = tree.token(node)?;
            matches!(
                self.tokens(env.file).get_kind(tok),
                Tok::Identifier | Tok::RawIdentifier
            )
            .then(|| self.tokens(env.file).get_identifier(tok))
        };
        let ty_node = match tree.kind(info_node) {
            K::Member if tok_ident(tree.child(info_node, 1)) == Some(c.info) => tree.child(info_node, 0),
            K::Call => {
                let callee = tree.child(info_node, 0);
                let mut args = tree.nodes(info_node).skip(1);
                let (Some(lookup), Some(arg), None) = (self.s.well_known.type_info, args.next(), args.next()) else {
                    return Ok(None);
                };
                if tree.kind(callee) != K::Name || tok_ident(callee) != self.s.entities.get(lookup).name {
                    return Ok(None);
                }
                if !matches!(self.fold(env, callee)?, CtValue::Function(f) if f == lookup) {
                    return Ok(None);
                }
                arg
            }
            _ => return Ok(None),
        };
        let CtValue::Type(target_ty) = self.fold(env, ty_node)? else {
            return Ok(None);
        };
        if self.s.types.has_param(target_ty)
            || matches!(
                self.s.types.get(target_ty),
                Type::Dependent { .. } | Type::Deferred
            )
        {
            if self.generic {
                return Err(Stop::Generic);
            }
            return Err(Stop::Failed);
        }
        let Some(opt_ent) = self.s.well_known.option else {
            return Err(Stop::Failed);
        };
        let detail_opt = self.cached_type_detail_ct(target_ty)?;
        let (none_idx, some_idx) = match self.header(opt_ent)? {
            Header::Enum(eh) => {
                let none = eh
                    .variants
                    .iter()
                    .position(|v| self.s.stores.identifiers().get(v.name) == "none")
                    .unwrap_or(0) as u32;
                let some = eh
                    .variants
                    .iter()
                    .position(|v| self.s.stores.identifiers().get(v.name) == "some")
                    .unwrap_or(1) as u32;
                (none, some)
            }
            _ => (0, 1),
        };
        if let Some(payload_ent) = crate::lower::typeinfo::reflection_entity(self.s, payload_struct) {
            let pty = self.s.entities.nominal_type(payload_ent, &self.s.types);
            self.last_expr_ty = Some(self.s.types.intern(Type::Nominal {
                entity: opt_ent,
                args: Box::new([CtValue::Type(pty)]),
            }));
        }
        if let Some(CtValue::VariantOf { ty, index, payload }) = detail_opt
            && let Some(Header::Enum(eh)) = self.s.entities.header(ty)
            && eh.variants.get(index as usize).is_some_and(|v| self.s.stores.identifiers().get(v.name) == variant_want)
            && let Some(inner) = payload.first()
        {
            return Ok(Some(CtValue::VariantOf {
                ty: opt_ent,
                index: some_idx,
                payload: std::sync::Arc::from([inner.clone()]),
            }));
        }
        Ok(Some(CtValue::Variant { ty: opt_ent, index: none_idx }))
    }

    /// Folds `T.Info.{size, align, bits, lanes, kind, format, name}` and `T.Info.flags.*`
    /// directly from `type_prim_info` / the cached `TypeSummary` in O(1) with zero blob construction.
    fn try_type_info_field(
        &mut self,
        env: &Env,
        _n: NodeId,
        base_node: NodeId,
        fname: IdentifierId,
    ) -> Result<Option<CtValue>, Stop> {
        use crate::types::layout::{SizeStop, TypeFlags, type_prim_info, type_summary};
        let c = &self.s.common;
        let is_direct = fname == c.size
            || fname == c.align
            || fname == c.bits
            || fname == c.lanes
            || fname == c.kind
            || fname == c.format
            || fname == c.name
            || fname == c.detail;
        let is_flag = fname == c.copy
            || fname == c.needs_drop
            || fname == c.zero_valid
            || fname == c.no_padding
            || fname == c.all_bits_valid
            || fname == c.sized
            || fname == c.pinned
            || fname == c.signed
            || fname == c.scalable
            || fname == c.is_packed
            || fname == c.is_transparent
            || fname == c.comptime_only
            || fname == c.explicit_drop;
        if !is_direct && !is_flag {
            return Ok(None);
        }
        let tree = self.tree(env.file);
        let tok_ident = |node: NodeId| -> Option<IdentifierId> {
            let tok = tree.token(node)?;
            matches!(
                self.tokens(env.file).get_kind(tok),
                Tok::Identifier | Tok::RawIdentifier
            )
            .then(|| self.tokens(env.file).get_identifier(tok))
        };
        let info_node = if is_direct {
            base_node
        } else {
            if tree.kind(base_node) != K::Member
                || tok_ident(tree.child(base_node, 1)) != Some(c.flags)
            {
                return Ok(None);
            }
            tree.child(base_node, 0)
        };
        let ty_node = match tree.kind(info_node) {
            K::Member if tok_ident(tree.child(info_node, 1)) == Some(c.info) => tree.child(info_node, 0),
            // `typeInfo(T)` is `T.Info` written as a call
            K::Call => {
                let callee = tree.child(info_node, 0);
                let mut args = tree.nodes(info_node).skip(1);
                let (Some(lookup), Some(arg), None) = (self.s.well_known.type_info, args.next(), args.next()) else {
                    return Ok(None);
                };
                // (the name first: folding any other callee here would report its problems twice)
                if tree.kind(callee) != K::Name || tok_ident(callee) != self.s.entities.get(lookup).name {
                    return Ok(None);
                }
                if !matches!(self.fold(env, callee)?, CtValue::Function(f) if f == lookup) {
                    return Ok(None);
                }
                arg
            }
            _ => return Ok(None),
        };
        let CtValue::Type(target_ty) = self.fold(env, ty_node)? else {
            return Ok(None);
        };
        if self.s.types.has_param(target_ty)
            || matches!(
                self.s.types.get(target_ty),
                Type::Dependent { .. } | Type::Deferred
            )
        {
            if self.generic {
                return Err(Stop::Generic);
            }
            return Err(Stop::Failed);
        }

        // Fast path: name, detail & primitive fields.
        if fname == c.detail {
            let Some(opt_ent) = self.s.well_known.option else {
                return Err(Stop::Failed);
            };
            let detail_opt = self.cached_type_detail_ct(target_ty)?;
            let (none_idx, some_idx) = match self.s.entities.header(opt_ent) {
                Some(Header::Enum(eh)) => {
                    let none = eh
                        .variants
                        .iter()
                        .position(|v| self.s.stores.identifiers().get(v.name) == "none")
                        .unwrap_or(0) as u32;
                    let some = eh
                        .variants
                        .iter()
                        .position(|v| self.s.stores.identifiers().get(v.name) == "some")
                        .unwrap_or(1) as u32;
                    (none, some)
                }
                _ => (0, 1),
            };
            if let Some(detail_ent) = crate::lower::typeinfo::reflection_entity(self.s, "TypeDetail")
                && let Some(ptr_ent) = self.s.well_known.ptr
            {
                let dty = self.s.entities.nominal_type(detail_ent, &self.s.types);
                let pty = self.s.types.intern(Type::Nominal {
                    entity: ptr_ent,
                    args: Box::new([CtValue::Type(dty)]),
                });
                self.last_expr_ty = Some(self.s.types.intern(Type::Nominal {
                    entity: opt_ent,
                    args: Box::new([CtValue::Type(pty)]),
                }));
            }
            return Ok(Some(match detail_opt {
                Some(dval) => CtValue::VariantOf {
                    ty: opt_ent,
                    index: some_idx,
                    payload: std::sync::Arc::from([CtValue::Ptr(crate::comptime::value::CtPtr::Value(
                        std::sync::Arc::new(dval),
                    ))]),
                },
                None => CtValue::Variant { ty: opt_ent, index: none_idx },
            }));
        }
        if fname == c.name {
            let display = crate::types::display::name(self.s, target_ty);
            if let Some(wk) = self.s.well_known.default_string
                && let Some(Header::Constant(CtValue::Type(str_ty))) = self.s.entities.header(wk)
            {
                self.last_expr_ty = Some(*str_ty);
            }
            return Ok(Some(CtValue::Bytes(std::sync::Arc::from(display.as_bytes()))));
        }
        if fname == c.bits
            || fname == c.lanes
            || fname == c.kind
            || fname == c.format
            || fname == c.signed
            || fname == c.scalable
        {
            let p = type_prim_info(self.s, target_ty);
            if fname == c.bits {
                self.last_expr_ty = Some(self.s.types.intern(Type::Index { signed: false }));
                return Ok(Some(CtValue::Int(i128::from(p.bits))));
            }
            if fname == c.lanes {
                self.last_expr_ty = Some(self.s.types.intern(Type::Index { signed: false }));
                return Ok(Some(CtValue::Int(i128::from(p.lanes))));
            }
            if fname == c.signed {
                self.last_expr_ty = Some(self.s.types.intern(Type::Mask { lanes: 1, scalable: false }));
                return Ok(Some(CtValue::Bool(p.signed)));
            }
            if fname == c.scalable {
                self.last_expr_ty = Some(self.s.types.intern(Type::Mask { lanes: 1, scalable: false }));
                return Ok(Some(CtValue::Bool(p.scalable)));
            }
            if fname == c.kind {
                if let Some(tk) = self.s.well_known.type_kind {
                    self.last_expr_ty = Some(self.s.entities.nominal_type(tk, &self.s.types));
                    return Ok(Some(CtValue::Variant {
                        ty: tk,
                        index: u32::from(p.kind as u8),
                    }));
                }
                return Err(Stop::Failed);
            }
            // `fname == c.format`
            let fmt_id = match p.format {
                0 => c.f16,
                1 => c.bf16,
                2 => c.f32,
                3 => c.f64,
                _ => c.f128,
            };
            if let Some(ff) = self.s.well_known.float_format {
                self.last_expr_ty = Some(self.s.entities.nominal_type(ff, &self.s.types));
                return Ok(Some(CtValue::Variant {
                    ty: ff,
                    index: u32::from(p.format),
                }));
            }
            return Ok(Some(CtValue::Member(fmt_id)));
        }

        // Cached O(1) `TypeSummary` lookup for layout, alignment, hash id, and all remaining flags.
        let summary = match type_summary(self.s, self.stages, target_ty) {
            Ok(s) => s,
            Err(SizeStop::Wait(k)) => return Err(Stop::Wait(k)),
            Err(_) => return Err(Stop::Failed),
        };
        if (fname == c.size || fname == c.align) && !summary.flags.contains(TypeFlags::SIZED) {
            return Err(Stop::Failed);
        }
        if fname == c.size {
            self.last_expr_ty = Some(self.s.types.intern(Type::Index { signed: false }));
            return Ok(Some(CtValue::Int(i128::from(summary.size))));
        }
        if fname == c.align {
            if let Some(align_ent) = self.s.well_known.align_ty {
                self.last_expr_ty = Some(self.s.entities.nominal_type(align_ent, &self.s.types));
            }
            return Ok(Some(CtValue::Record(std::sync::Arc::from([(
                c.log2,
                CtValue::Int(i128::from(summary.align_log2)),
            )]))));
        }
        self.last_expr_ty = Some(self.s.types.intern(Type::Mask {
            lanes: 1,
            scalable: false,
        }));
        let flag = if fname == c.copy {
            TypeFlags::COPY
        } else if fname == c.needs_drop {
            TypeFlags::NEEDS_DROP
        } else if fname == c.zero_valid {
            TypeFlags::ZERO_VALID
        } else if fname == c.no_padding {
            TypeFlags::NO_PADDING
        } else if fname == c.all_bits_valid {
            TypeFlags::ALL_BITS_VALID
        } else if fname == c.sized {
            TypeFlags::SIZED
        } else if fname == c.pinned {
            TypeFlags::PINNED
        } else if fname == c.is_packed {
            TypeFlags::IS_PACKED
        } else if fname == c.is_transparent {
            TypeFlags::IS_TRANSPARENT
        } else if fname == c.explicit_drop {
            TypeFlags::EXPLICIT_DROP
        } else {
            TypeFlags::COMPTIME_ONLY
        };
        Ok(Some(CtValue::Bool(summary.flags.contains(flag))))
    }

    /// Tiny bootstrap fast path for `core`'s primitive 1-line type constructors and queries (`SInt`, `UInt`, `Float`,
    /// `Mask`, `Integer`, `Signed`, `Unsigned`, `Base`, `Floating`, `MaskType`, `intSpec`, `floatSpec`, `maskLanes`,
    /// `maskScalable`) so `core` headers fold with zero bootstrap cycles and zero lowering overhead.
    fn is_bootstrap_type_fn(&self, f: EntityId, h: &crate::types::header::FnHeader) -> bool {
        if h.body.is_none() {
            return false;
        }
        let ent = self.s.entities.get(f);
        let pkg = self.s.sources.get(ent.file).package;
        if self.s.workspace.core != Some(pkg) {
            return false;
        }
        let Some(name_id) = ent.name else {
            return false;
        };
        matches!(
            self.text(name_id),
            "SInt"
                | "UInt"
                | "Float"
                | "Mask"
                | "Integer"
                | "Signed"
                | "Unsigned"
                | "Base"
                | "Floating"
                | "MaskType"
                | "SimdType"
                | "ScalableSimd"
                | "FixedSimd"
                | "SimdMaskType"
                | "FixedMask"
                | "NonZero"
                | "isIndexInt"
                | "defaultIntType"
                | "sizeOf"
                | "alignOf"
                | "isZst"
                | "isCopy"
                | "needsDrop"
                | "ZeroValid"
                | "NoPadding"
                | "AllBitPatternsValid"
        )
    }

    /// Whether `ty` is a concrete runtime-representable type that can be marshaled across the DIL VM boundary.
    fn is_vm_runtime_type(&mut self, root: TypeId) -> Result<bool, Stop> {
        // Zero-allocation fast path for primitive/leaf types (the common case for params and returns).
        match self.s.types.get(root) {
            Type::Int { .. }
            | Type::Index { .. }
            | Type::Mask { .. }
            | Type::Float { .. }
            | Type::Type
            | Type::Unit
            | Type::Never
            | Type::Fn { .. } => return Ok(true),
            Type::Ptr { pointee } => return Ok(!self.s.types.is_open(*pointee)),
            _ => {}
        }
        let mut seen = SmallVec::<[TypeId; 16]>::new();
        let mut work = SmallVec::<[TypeId; 8]>::new();
        work.push(root);
        while let Some(ty) = work.pop() {
            if seen.contains(&ty) {
                continue;
            }
            seen.push(ty);
            match self.s.types.get(ty).clone() {
                Type::Int { .. }
                | Type::Index { .. }
                | Type::Mask { .. }
                | Type::Float { .. }
                | Type::Type
                | Type::Unit
                | Type::Never
                | Type::Fn { .. } => {}
                Type::SomeFn { owner, closure, .. } => {
                    let Some(caps) = self.s.closure_captures.get(&(owner, closure)) else {
                        let body_key = self.stages.key(UnitId::Entity(owner), EntityStage::Body);
                        match self.stages.status(body_key) {
                            (false, false) => return Err(Stop::Wait(body_key)),
                            _ => return Ok(false),
                        }
                    };
                    let caps = caps.clone();
                    for cap in caps.iter() {
                        if !cap.by_val {
                            return Ok(false);
                        }
                        work.push(cap.ty);
                    }
                }
                Type::Within { base, .. } => work.push(base),
                Type::Tuple { elems, .. } => work.extend(elems.iter().copied()),
                Type::Array { elem, len } => {
                    if !matches!(len, CtValue::Int(_)) {
                        return Ok(false);
                    }
                    work.push(elem);
                }
                Type::Ptr { pointee } => {
                    // Any concrete pointer is a 64-bit address in DIL VM; only reject open/generic pointees.
                    if self.s.types.is_open(pointee) {
                        return Ok(false);
                    }
                }
                Type::MemRef { elem, .. } => work.push(elem),
                Type::Nominal { entity, args } => {
                    if self.s.types.has_param(ty) {
                        return Ok(false);
                    }
                    if let Some(wk) = self.s.well_known.default_string
                        && let Some(Header::Constant(CtValue::Type(str_ty))) =
                            self.s.entities.header(wk)
                        && *str_ty == ty
                    {
                        continue;
                    }
                    if Some(entity) == self.s.well_known.slice {
                        match args.first() {
                            Some(CtValue::Type(elem)) => {
                                work.push(*elem);
                                continue;
                            }
                            _ => return Ok(false),
                        }
                    }
                    if Some(entity) == self.s.well_known.diag.diag
                        || Some(entity) == self.s.well_known.span
                        || Some(entity) == self.s.well_known.code
                        || Some(entity) == self.s.well_known.loc
                        || Some(entity) == self.s.well_known.token_stream.stream
                        || Some(entity) == self.s.well_known.token_stream.token
                        || Some(entity) == self.s.well_known.schema.schema
                        || Some(entity) == self.s.well_known.schema.ct_val
                        || Some(entity) == self.s.well_known.meta.decl
                    {
                        continue;
                    }
                    let kind = self.s.entities.get(entity).kind;
                    if !matches!(kind, EntityKind::Struct | EntityKind::Enum | EntityKind::Union) {
                        return Ok(false);
                    }
                    let header = match self.header(entity) {
                        Ok(h) => h,
                        Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                        Err(_) => return Ok(false),
                    };
                    match (kind, header) {
                        (EntityKind::Struct | EntityKind::Union, Header::Record(h)) => {
                            let fields = match self.s.resolve_record_fields_cached(self.stages, entity, &args, h) {
                                Ok(fields) => fields,
                                Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                                Err(_) => return Ok(false),
                            };
                            for f in fields.iter().filter(|f| !f.compile_time) {
                                work.push(crate::types::subst::subst(self.s, f.ty, entity, &args));
                            }
                        }
                        (EntityKind::Enum, Header::Enum(h)) => {
                            for p in h.variants.iter().flat_map(|v| v.payload.iter().copied()) {
                                work.push(crate::types::subst::subst(self.s, p, entity, &args));
                            }
                        }
                        _ => return Ok(false),
                    }
                }
                _ => return Ok(false),
            }
        }
        Ok(true)
    }

    /// Resolves a signature parameter or return `TypeId` against bound extension and call arguments, folding
    /// `Type::Dependent` nodes in `inner` and substituting `Type::Param` references. Returns `Ok(None)` when the type
    /// remains non-concrete (e.g. an open generic parameter or non-runtime type).
    fn resolve_sig_type(
        &mut self,
        inner: &Env,
        f: EntityId,
        ext_owner: Option<EntityId>,
        ext_args: &[CtValue],
        values: &[CtValue],
        raw_ty: TypeId,
    ) -> Result<Option<TypeId>, Stop> {
        let resolved = match self.s.types.get(raw_ty) {
            Type::Dependent { node, .. } => {
                let node = *node;
                let saved_problems = self.problems.len();
                match self.fold(inner, node) {
                    Ok(CtValue::Type(t)) => t,
                    Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                    Err(Stop::Generic) => return Err(Stop::Generic),
                    _ => {
                        self.problems.truncate(saved_problems);
                        return Ok(None);
                    }
                }
            }
            _ => {
                let mut t = raw_ty;
                if !values.is_empty() {
                    t = crate::types::subst::subst(self.s, t, f, values);
                }
                if let Some(ext) = ext_owner
                    && !ext_args.is_empty()
                {
                    t = crate::types::subst::subst(self.s, t, ext, ext_args);
                }
                t
            }
        };
        if matches!(
            self.s.types.get(resolved),
            Type::Param { .. } | Type::Dependent { .. } | Type::Deferred | Type::Error
        ) || self.s.types.has_param(resolved)
        {
            Ok(None)
        } else {
            Ok(Some(resolved))
        }
    }

    /// The compiler's type builders: `builtin.integer.make(bits, lanes, sign)`, `builtin.index.make(sign)`,
    /// `builtin.mask.make(lanes)`, `builtin.float.make(format, lanes)`. A sign or a format is an enum variant whose
    /// `@compiler(...)` binding names it (`Integer.signed`, `Float.f32`), or a bare `.member`.
    fn builtin(
        &mut self,
        env: &Env,
        n: NodeId,
        path: &[IdentifierId],
        args: &[CtValue],
    ) -> Result<CtValue, Stop> {
        let c = &self.s.common;
        // the compound builders hold their parts as they are: an extension's `Ptr($T)` is a pointer to its parameter
        if let &[ns, op] = path
            && op == c.make
            && (ns == c.array || ns == c.ptr || ns == c.memref)
        {
            if self.binders.is_none() {
                self.generic_stop(args)?;
            }
            if ns == c.memref {
                return match args {
                    [CtValue::Type(t)] => {
                        if crate::types::layout::type_contains_scalable(self.s, *t) {
                            return self.bad(
                                env,
                                n,
                                "a sized element type (scalable SIMD vectors cannot be stored in a Slice; use a fixed width like `Simd(T, .fixed(N))`)",
                            );
                        }
                        Ok(CtValue::Type(
                            self.s.types.intern(Type::MemRef { elem: *t, dims: None }),
                        ))
                    }
                    [CtValue::Type(t), dims @ (CtValue::Param { .. } | CtValue::Array(_))] => {
                        if crate::types::layout::type_contains_scalable(self.s, *t) {
                            return self.bad(
                                env,
                                n,
                                "a sized element type (scalable SIMD vectors cannot be stored in a Tensor; use a fixed width like `Simd(T, .fixed(N))`)",
                            );
                        }
                        if let CtValue::Array(elems) = dims {
                            if elems.is_empty() {
                                return self.bad(env, n, "a non-empty shape array (rank >= 1)");
                            }
                            for e in elems.iter() {
                                match e {
                                    CtValue::Int(d) if *d >= -1 => {}
                                    _ => return self.bad(env, n, "dimension sizes >= 0 or -1 for dynamic"),
                                }
                            }
                        }
                        Ok(CtValue::Type(
                            self.s.types.intern(Type::MemRef { elem: *t, dims: Some(dims.clone()) }),
                        ))
                    }
                    _ => self.bad(env, n, "memref.make(a type) or memref.make(a type, dims)"),
                };
            }
            if ns == c.array
                && let Some(CtValue::Type(t)) = args.first()
                && crate::types::layout::type_contains_scalable(self.s, *t)
            {
                return self.bad(
                    env,
                    n,
                    "a sized element type (scalable SIMD vectors cannot be stored in an array; use a fixed width like `Simd(T, .fixed(N))`)",
                );
            }
            return match (ns == c.ptr, args) {
                (true, [CtValue::Type(t)]) => Ok(CtValue::Type(
                    self.s.types.intern(Type::Ptr { pointee: *t }),
                )),
                (false, [CtValue::Type(t), len @ CtValue::Int(0..)]) => {
                    Ok(CtValue::Type(self.s.types.intern(Type::Array {
                        elem: *t,
                        len: len.clone(),
                    })))
                }
                // a length that is a parameter, in a generic declaration's own types (`$N` of an extension's target too)
                (false, [CtValue::Type(t), len @ CtValue::Param { .. }]) => {
                    Ok(CtValue::Type(self.s.types.intern(Type::Array {
                        elem: *t,
                        len: len.clone(),
                    })))
                }
                (false, [CtValue::Type(t), CtValue::Type(p)])
                    if matches!(self.s.types.get(*p), Type::Param { .. }) =>
                {
                    let Type::Param { owner, index } = *self.s.types.get(*p) else {
                        unreachable!()
                    };
                    let len = CtValue::Param { owner, index };
                    Ok(CtValue::Type(
                        self.s.types.intern(Type::Array { elem: *t, len }),
                    ))
                }
                (false, [CtValue::Type(t), CtValue::Type(d)])
                    if self.allow_infer && *d == self.s.types.deferred() =>
                {
                    Ok(CtValue::Type(self.s.types.intern(Type::Array {
                        elem: *t,
                        len: CtValue::Type(*d),
                    })))
                }
                (true, _) => self.bad(env, n, "ptr.make(a type)"),
                (false, _) => self.bad(env, n, "array.make(a type, a length of 0 or more)"),
            };
        }
        // `builtin.never.make()`: the type of what doesn't return (`panic`'s result)
        if let &[ns, op] = path
            && ns == c.never
            && op == c.make
            && args.is_empty()
        {
            return Ok(CtValue::Type(self.s.types.never()));
        }
        self.generic_stop(args)?;
        let int = |v: &CtValue| match v {
            CtValue::Int(i) => Some(*i),
            _ => None,
        };
        let of = |v: &CtValue| match v {
            CtValue::Type(t) => Some(self.s.types.get(*t)),
            _ => None,
        };
        // the queries: what a type is, and its description (integer-id match, zero allocation)
        if let &[ns, op] = path {
            if ns == c.integer {
                if op == c.is
                    && let [t] = args
                {
                    if self.is_generic(t) {
                        return self.fail(env, n, Problem::NeedsVm);
                    }
                    return Ok(CtValue::Bool(matches!(
                        of(t),
                        Some(Type::Int { .. } | Type::Index { .. } | Type::Within { .. })
                    )));
                }
                if op == c.base
                    && let [t] = args
                {
                    self.generic_stop(args)?;
                    return match of(t) {
                        Some(Type::Int { .. } | Type::Index { .. }) => Ok(t.clone()),
                        Some(Type::Within { base, .. }) => Ok(CtValue::Type(*base)),
                        _ => self.bad(env, n, "integer.base(an integer type)"),
                    };
                }
                if (op == c.low || op == c.high)
                    && let [CtValue::Type(t)] = args
                {
                    self.generic_stop(args)?;
                    let Some((lo, hi)) = crate::types::ty::int_bounds(self.s, *t) else {
                        return self.bad(env, n, "a scalar integer type");
                    };
                    return Ok(CtValue::Int(if op == c.low { lo } else { hi }));
                }
                if op == c.within
                    && let [CtValue::Type(t), CtValue::Int(lo), CtValue::Int(hi)] = args
                {
                    return match crate::types::ty::make_within(self.s, *t, *lo, *hi, false) {
                        Ok(ty) => Ok(CtValue::Type(ty)),
                        Err(e) => self.bad(env, n, &e.to_string()),
                    };
                }
                if op == c.make && (args.len() == 3 || args.len() == 4) {
                    let (bits, lanes, sign) = (&args[0], &args[1], &args[2]);
                    let scalable = match args.get(3) {
                        None => false,
                        Some(CtValue::Bool(b)) => *b,
                        Some(_) => {
                            return self.bad(
                                env,
                                n,
                                "integer.make(bits, lanes, sign[, scalable: bool])",
                            );
                        }
                    };
                    let (Some(bits), Some(lanes), Some(sign)) =
                        (int(bits), int(lanes), self.word(sign))
                    else {
                        return self.bad(
                            env,
                            n,
                            "integer.make(bits, lanes, .signed or .unsigned[, scalable])",
                        );
                    };
                    let signed = match sign {
                        "signed" => true,
                        "unsigned" => false,
                        _ => return self.bad(env, n, "a sign: .signed or .unsigned"),
                    };
                    let ty = match (u16::try_from(bits), u32::try_from(lanes)) {
                        (Ok(bits @ 1..), Ok(lanes @ 1..)) => Type::Int {
                            bits,
                            lanes,
                            signed,
                            scalable,
                        },
                        _ => return self.bad(env, n, "at least 1 bit and 1 lane"),
                    };
                    return Ok(CtValue::Type(self.s.types.intern(ty)));
                }
            } else if ns == c.mask {
                if op == c.is
                    && let [t] = args
                {
                    if self.is_generic(t) {
                        return self.fail(env, n, Problem::NeedsVm);
                    }
                    return Ok(CtValue::Bool(matches!(of(t), Some(Type::Mask { .. }))));
                }
                if op == c.make && (args.len() == 1 || args.len() == 2) {
                    let lanes = &args[0];
                    let scalable = match args.get(1) {
                        None => false,
                        Some(CtValue::Bool(b)) => *b,
                        Some(_) => return self.bad(env, n, "mask.make(lanes[, scalable: bool])"),
                    };
                    return match int(lanes).and_then(|l| u32::try_from(l).ok()) {
                        Some(lanes @ 1..) => Ok(CtValue::Type(
                            self.s.types.intern(Type::Mask { lanes, scalable }),
                        )),
                        _ => self.bad(env, n, "mask.make(lanes[, scalable]), at least 1 lane"),
                    };
                }
            } else if ns == c.float {
                if op == c.is
                    && let [t] = args
                {
                    if self.is_generic(t) {
                        return self.fail(env, n, Problem::NeedsVm);
                    }
                    return Ok(CtValue::Bool(matches!(of(t), Some(Type::Float { .. }))));
                }
                if op == c.make && (args.len() == 2 || args.len() == 3) {
                    let (format, lanes) = (&args[0], &args[1]);
                    let scalable = match args.get(2) {
                        None => false,
                        Some(CtValue::Bool(b)) => *b,
                        Some(_) => {
                            return self.bad(
                                env,
                                n,
                                "float.make(a format, lanes[, scalable: bool])",
                            );
                        }
                    };
                    let format = match self.word(format) {
                        Some("f16") => FloatFormat::F16,
                        Some("bf16") => FloatFormat::BF16,
                        Some("f32") => FloatFormat::F32,
                        Some("f64") => FloatFormat::F64,
                        Some("f128") => FloatFormat::F128,
                        _ => return self.bad(env, n, "float.make(a format, lanes[, scalable])"),
                    };
                    return match int(lanes).and_then(|l| u32::try_from(l).ok()) {
                        Some(lanes @ 1..) => Ok(CtValue::Type(self.s.types.intern(Type::Float {
                            format,
                            lanes,
                            scalable,
                        }))),
                        _ => self.bad(env, n, "at least 1 lane"),
                    };
                }
            } else if ns == c.index
                && op == c.make
                && let [sign] = args
            {
                let ty = match self.word(sign) {
                    Some("signed") => Type::Index { signed: true },
                    Some("unsigned") => Type::Index { signed: false },
                    _ => return self.bad(env, n, "index.make(.signed or .unsigned)"),
                };
                return Ok(CtValue::Type(self.s.types.intern(ty)));
            }
        }
        let mut full = String::from("builtin");
        for &p in path {
            full.push('.');
            full.push_str(self.text(p));
        }
        self.fail(env, n, Problem::UnknownBuilder { path: full })
    }

    /// The word a builder reads from a variant (the last segment of its binding, or its name) or a `.member`.
    fn word(&self, v: &CtValue) -> Option<&'a str> {
        match v {
            CtValue::Member(name) => Some(self.text(*name)),
            CtValue::Variant { ty, index } => {
                let Some(Header::Enum(h)) = self.s.entities.header(*ty) else {
                    return None;
                };
                let v = h.variants.get(*index as usize)?;
                Some(match &v.binding {
                    Some(b) => b.rsplit('.').next().unwrap_or(b),
                    None => self.text(v.name),
                })
            }
            _ => None,
        }
    }

    pub(crate) fn bad<T>(&mut self, env: &Env, n: NodeId, what: &str) -> Result<T, Stop> {
        self.fail(
            env,
            n,
            Problem::BadArguments {
                what: what.to_string(),
            },
        )
    }

    // MARK: Operators

    /// [`Self::fold`] of a `where` clause or a part of one.
    fn fold_where(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        let outer = std::mem::replace(&mut self.in_where, true);
        let value = self.fold(env, n);
        self.in_where = outer;
        value
    }

    /// The clause a parameter `v: A | B` stands for: whether the type given for `v` is one of them.
    fn param_choice(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        let Some((name, choice)) = self.param_alternatives(env.file, n) else { return Err(Stop::Failed) };
        let type_name = self.s.stores.identifiers().intern(&format!("{}.Type", self.text(name)));
        let Some(CtValue::Type(given)) = env.get(type_name).cloned() else { return Err(Stop::Generic) };
        self.generic_stop(&[CtValue::Type(given)])?;
        let mut any = false;
        for alternative in choice {
            any |= self.ty(env, alternative)? == given;
        }
        Ok(CtValue::Bool(any))
    }

    /// The name and the types of a parameter written `name: A | B`.
    pub(crate) fn param_alternatives(&self, file: FileId, param: NodeId) -> Option<(IdentifierId, SmallVec<[NodeId; 4]>)> {
        let tree = self.tree(file);
        if tree.kind(param) != K::Param {
            return None;
        }
        let mut ty = tree.child(param, 3);
        while tree.kind(ty) == K::WithMode {
            ty = tree.child(ty, 0);
        }
        let choice = self.alternatives(file, ty)?;
        Some((self.ident(file, tree.child(param, 2)).0, choice))
    }

    /// The sides of `a | b | …` as written (not in brackets); None for anything else.
    pub(crate) fn alternatives(&self, file: FileId, n: NodeId) -> Option<SmallVec<[NodeId; 4]>> {
        let tree = self.tree(file);
        let or = |n: NodeId| {
            tree.kind(n) == K::Binary && tree.token(n).is_some_and(|at| self.tokens(file).get_token_text(at) == "|")
        };
        if !or(n) {
            return None;
        }
        let mut found = SmallVec::new();
        let mut pending: SmallVec<[NodeId; 4]> = smallvec::smallvec![n];
        while let Some(n) = pending.pop() {
            if or(n) {
                pending.push(tree.child(n, 1));
                pending.push(tree.child(n, 0));
            } else {
                found.push(n);
            }
        }
        Some(found)
    }

    /// Evaluates `lhs ?? rhs` at compile time.
    ///
    /// - When `lhs` is `.some(v)` or `.ok(v)`, yields `v` without evaluating `rhs`.
    /// - When `lhs` is `.none` or `.err(e)`:
    ///   - Evaluates `rhs` (binding `|e|` for `K::Handler`) if it is a pure comptime expression.
    ///   - When `allow_ct_escape` is set and `rhs` is a diverging block/handler (e.g. `{ return ... }`,
    ///     `{ #continue }`, `{ #break }`, or a runtime block), records `self.ct_escape` and unwinds.
    fn fold_coalesce(
        &mut self,
        env: &Env,
        n: NodeId,
        lhs_node: NodeId,
        rhs_node: NodeId,
    ) -> Result<CtValue, Stop> {
        let tree = self.tree(env.file);
        let a = self.fold(env, lhs_node)?;
        let a_ty = self.last_expr_ty;
        self.generic_stop(std::slice::from_ref(&a))?;
        let (ty, index, payload) = match &a {
            CtValue::Variant { ty, index } => (*ty, *index, None),
            CtValue::VariantOf { ty, index, payload } => (*ty, *index, payload.first().cloned()),
            _ => return self.bad(env, n, "`??` of an `Option` or a `Result`"),
        };
        let Header::Enum(h) = self.header(ty)? else {
            return Err(Stop::Failed);
        };
        let name = h.variants.get(index as usize).map(|v| v.name);
        if name == Some(self.s.common.some) || name == Some(self.s.common.ok) {
            self.last_expr_ty = a_ty.and_then(|t| match self.s.types.get(t) {
                Type::Nominal { args, .. } => match args.first() {
                    Some(CtValue::Type(inner_ty)) => Some(*inner_ty),
                    _ => None,
                },
                _ => None,
            });
            return payload.ok_or(Stop::Failed);
        }
        let is_none_or_err =
            name == Some(self.s.common.none) || name == Some(self.s.common.err);
        if !is_none_or_err {
            return self.bad(env, n, "`??` of an `Option` or a `Result`");
        }
        if tree.kind(rhs_node) == K::Handler {
            let params = tree.child(rhs_node, 1);
            let fallback_body = tree.child(rhs_node, 3);
            let mut bindings: SmallVec<[(IdentifierId, CtValue); 2]> = SmallVec::new();
            if let Some(err_val) = payload
                && let Some(param) = tree.nodes(params).next()
            {
                let root = tree.child(param, 0);
                let bind_tok = if tree.kind(root) == K::PatBind {
                    tree.token(tree.child(root, 1))
                } else {
                    tree.token(root)
                };
                if let Some(tok) = bind_tok {
                    let id = self.tokens(env.file).get_identifier(tok);
                    if id != self.s.common.wildcard {
                        bindings.push((id, err_val));
                    }
                }
            }
            if self.allow_ct_escape && block_has_escape(tree, fallback_body) {
                self.ct_escape = Some(CtEscape {
                    body: fallback_body,
                    bindings,
                });
                return Err(Stop::Failed);
            }
            let mut local = env.clone();
            for (id, val) in &bindings {
                local.vars.push((*id, val.clone()));
            }
            let prob_mark = self.problems.len();
            match self.fold(&local, fallback_body) {
                Ok(v) => return Ok(v),
                Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                Err(Stop::Generic) => return Err(Stop::Generic),
                Err(Stop::Failed) => {
                    if self.ct_escape.is_some() {
                        return Err(Stop::Failed);
                    }
                    if self.allow_ct_escape {
                        self.problems.truncate(prob_mark);
                        self.ct_escape = Some(CtEscape {
                            body: fallback_body,
                            bindings,
                        });
                    }
                    return Err(Stop::Failed);
                }
            }
        }
        if tree.kind(rhs_node) == K::Block {
            if self.allow_ct_escape && block_has_escape(tree, rhs_node) {
                self.ct_escape = Some(CtEscape {
                    body: rhs_node,
                    bindings: SmallVec::new(),
                });
                return Err(Stop::Failed);
            }
            let prob_mark = self.problems.len();
            match self.fold(env, rhs_node) {
                Ok(v) => return Ok(v),
                Err(Stop::Wait(k)) => return Err(Stop::Wait(k)),
                Err(Stop::Generic) => return Err(Stop::Generic),
                Err(Stop::Failed) => {
                    if self.ct_escape.is_some() {
                        return Err(Stop::Failed);
                    }
                    if self.allow_ct_escape {
                        self.problems.truncate(prob_mark);
                        self.ct_escape = Some(CtEscape {
                            body: rhs_node,
                            bindings: SmallVec::new(),
                        });
                    }
                    return Err(Stop::Failed);
                }
            }
        }
        if self.allow_ct_escape
            && matches!(
                tree.kind(rhs_node),
                K::Return | K::Break | K::Continue
            )
            || (self.allow_ct_escape
                && tree.kind(rhs_node) == K::Form
                && matches!(
                    tree.builtin_form(rhs_node),
                    Some(BuiltinForm::CtContinue | BuiltinForm::CtBreak)
                ))
        {
            self.ct_escape = Some(CtEscape {
                body: rhs_node,
                bindings: SmallVec::new(),
            });
            return Err(Stop::Failed);
        }
        self.fold(env, rhs_node)
    }

    /// Resolves a `fn.op` overload for `op_id` with concrete operand types and executes its
    /// cached VM body via [`Self::try_run_on_vm`]. Respects user-defined and shadowed `fn.op`
    /// overloads (non-core candidates are checked before `core`).
    ///
    /// Returns `Ok(None)` when operands are untyped comptime literals (e.g. `1 + 2` in a type
    /// expression), inside `where` clauses, or when no concrete `fn.op` matches.
    fn try_eval_fn_op(
        &mut self,
        env: &Env,
        n: NodeId,
        op_id: IdentifierId,
        operand_vals: &[CtValue],
        operand_tys: &[Option<TypeId>],
        expected: Option<TypeId>,
    ) -> Result<Option<(CtValue, TypeId)>, Stop> {
        use crate::names::scope::{Lookup, lookup_overloads};
        use crate::types::header::ParamKind;
        use crate::units::entity::Flavour;

        if self.in_where {
            return Ok(None);
        }
        let in_core_file = self.s.workspace.core == Some(self.s.sources.get(env.file).package);
        // Determine concrete operand types; untyped integer literals inherit their peer's or expected type.
        let mut eff_tys: SmallVec<[Option<TypeId>; 2]> = SmallVec::from_slice(operand_tys);
        let peer_ty = eff_tys.iter().copied().flatten().next().or(expected);
        for (ty_slot, val) in eff_tys.iter_mut().zip(operand_vals) {
            if ty_slot.is_none() {
                match val {
                    CtValue::Int(_) => {
                        if let Some(pt) = peer_ty
                            && matches!(
                                self.s.types.get(pt),
                                Type::Int { lanes: 1, scalable: false, .. }
                                    | Type::Float { lanes: 1, scalable: false, .. }
                            )
                        {
                            *ty_slot = Some(pt);
                        }
                    }
                    CtValue::Bool(_) => {
                        *ty_slot = Some(self.s.types.intern(Type::Mask {
                            lanes: 1,
                            scalable: false,
                        }));
                    }
                    CtValue::Float(_) => {
                        *ty_slot = Some(expected.unwrap_or_else(|| {
                            self.s.types.intern(Type::Float {
                                format: FloatFormat::F64,
                                lanes: 1,
                                scalable: false,
                            })
                        }));
                    }
                    _ => {}
                }
            }
        }
        if eff_tys.iter().any(|t| t.is_none()) {
            return Ok(None);
        }
        let concrete_tys: SmallVec<[TypeId; 2]> = eff_tys.into_iter().map(Option::unwrap).collect();
        let type_ty = self.s.types.type_type();
        if concrete_tys
            .iter()
            .any(|&t| t == type_ty || self.s.types.is_open(t))
        {
            return Ok(None);
        }

        let candidates = match lookup_overloads(&self.s.sources, &self.s.entities, env.file, op_id) {
            Lookup::Found(ids) => ids,
            Lookup::Wait(_) | Lookup::Missing | Lookup::Ambiguous(_) => return Ok(None),
        };
        let mut local_cands: SmallVec<[EntityId; 4]> = SmallVec::new();
        let mut core_cands: SmallVec<[EntityId; 8]> = SmallVec::new();
        for cand in candidates {
            let ent = self.s.entities.get(cand);
            if ent.kind != EntityKind::Function(Flavour::Op) {
                continue;
            }
            if self.s.workspace.core == Some(self.s.sources.get(ent.file).package) {
                core_cands.push(cand);
            } else {
                local_cands.push(cand);
            }
        }
        // During `core` bootstrap, skip `core` `fn.op` VM calls on pure ints/bools to avoid
        // header-check cycles; non-core files and float ops always go through cached `fn.op` VM bodies.
        let is_plain_int_or_bool = concrete_tys.iter().all(|&t| {
            matches!(
                self.s.types.get(t),
                Type::Int { lanes: 1, scalable: false, .. }
                    | Type::Mask { lanes: 1, scalable: false }
            )
        });
        let try_core = !(in_core_file && is_plain_int_or_bool);

        let ordered = local_cands
            .into_iter()
            .chain(if try_core { core_cands.into_iter() } else { SmallVec::new().into_iter() });

        for cand in ordered {
            let h = match self.header(cand) {
                Ok(Header::Function(h)) => h,
                Ok(_) => continue,
                Err(Stop::Wait(_)) if in_core_file => continue,
                Err(e) => return Err(e),
            };
            let run_indices: SmallVec<[usize; 2]> = h
                .params
                .iter()
                .enumerate()
                .filter_map(|(i, p)| matches!(p.kind, ParamKind::Run).then_some(i))
                .collect();
            if run_indices.len() != operand_vals.len() {
                continue;
            }
            // Match:
            // (a) inline param binder `a: in $T` (`p.binder == Some(T)` as in `std.core.arith`),
            // (b) explicit `$T: type` param in `h.params`,
            // (c) monomorphic `fn.op(a: Vec2, b: Vec2) -> Vec2`.
            enum GenericKind {
                None,
                InlineBinder(usize, IdentifierId),
                Param(usize, IdentifierId),
            }
            if !h.nested_binders.is_empty() {
                continue;
            }
            let generic_kind = {
                let mut found_param = None;
                let mut found_inline = None;
                let mut ok = true;
                for (i, p) in h.params.iter().enumerate() {
                    match p.kind {
                        ParamKind::Run => {
                            if let Some(bname) = p.binder {
                                if found_inline.is_none() && found_param.is_none() {
                                    found_inline = Some((i, bname));
                                } else {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        ParamKind::Const | ParamKind::Bake if p.ty == type_ty && found_param.is_none() && found_inline.is_none() => {
                            found_param = Some((i, p.name));
                        }
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok {
                    continue;
                }
                match (found_inline, found_param) {
                    (Some((i, name)), None) => GenericKind::InlineBinder(i, name),
                    (None, Some((i, name))) => GenericKind::Param(i, name),
                    _ => GenericKind::None,
                }
            };

            let (inferred_param, ret_ty) = match generic_kind {
                GenericKind::Param(ti, t_name) | GenericKind::InlineBinder(ti, t_name) => {
                    let is_inline = matches!(generic_kind, GenericKind::InlineBinder(_, _));
                    let mut bound_t: Option<TypeId> = None;
                    let mut matched = true;
                    for (&pi, &ct) in run_indices.iter().zip(&concrete_tys) {
                        let pty = h.params[pi].ty;
                        match *self.s.types.get(pty) {
                            Type::Param { owner, index } if owner == cand && index as usize == ti => {
                                if let Some(prev) = bound_t {
                                    if prev != ct {
                                        matched = false;
                                        break;
                                    }
                                } else {
                                    bound_t = Some(ct);
                                }
                            }
                            _ if pty == ct => {}
                            _ => {
                                matched = false;
                                break;
                            }
                        }
                    }
                    let Some(t_val) = bound_t else { continue };
                    if !matched {
                        continue;
                    }
                    let decl_file = self.s.entities.get(cand).file;
                    let p = &h.params[ti];
                    if let Some(pred) = p.bound {
                        let ok = if crate::types::traits::is_trait(self.s.entities.get(pred).kind) {
                            match crate::types::traits::satisfies_trait(self, decl_file, pred, t_val) {
                                Ok(b) => b,
                                Err(Stop::Wait(_)) if in_core_file => false,
                                Err(e) => return Err(e),
                            }
                        } else {
                            let decl_env = Env::new(decl_file);
                            match self.apply(&decl_env, n, pred, &[CtValue::Type(t_val)]) {
                                Ok(CtValue::Bool(b)) => b,
                                Ok(_) => false,
                                Err(Stop::Wait(_)) if in_core_file => false,
                                Err(e) => return Err(e),
                            }
                        };
                        if !ok {
                            continue;
                        }
                    }
                    if !h.where_.is_empty() {
                        let mut inner = Env::new(decl_file);
                        inner.bind(t_name, CtValue::Type(t_val));
                        let mut where_ok = true;
                        for &w in &h.where_ {
                            let res = if self.has_trait_question(&inner, w).unwrap_or(false) {
                                self.fold_question(&inner, w)
                            } else {
                                self.fold_where(&inner, w)
                            };
                            match res {
                                Ok(CtValue::Bool(true)) => {}
                                Ok(_) => {
                                    where_ok = false;
                                    break;
                                }
                                Err(Stop::Wait(_)) if in_core_file => {
                                    where_ok = false;
                                    break;
                                }
                                Err(e) => return Err(e),
                            }
                        }
                        if !where_ok {
                            continue;
                        }
                    }
                    let Some(raw_ret) = h.result else { continue };
                    let ret_ty = match *self.s.types.get(raw_ret) {
                        Type::Param { owner, index } if owner == cand && index as usize == ti => t_val,
                        _ if !self.s.types.is_open(raw_ret) => raw_ret,
                        _ => {
                            let mut inner = Env::new(decl_file);
                            inner.bind(t_name, CtValue::Type(t_val));
                            let mut sig_args: SmallVec<[CtValue; 3]> = SmallVec::with_capacity(h.params.len());
                            let mut oi = 0;
                            for k in 0..h.params.len() {
                                if k == ti {
                                    sig_args.push(CtValue::Type(t_val));
                                    if is_inline {
                                        oi += 1;
                                    }
                                } else {
                                    sig_args.push(operand_vals[oi].clone());
                                    oi += 1;
                                }
                            }
                            match self.resolve_sig_type(&inner, cand, None, &[], &sig_args, raw_ret) {
                                Ok(Some(rt)) if !self.s.types.is_open(rt) => rt,
                                Ok(_) => {
                                    // Resolve trait associated return types such as `T.Output` via `inferred_assoc_of`.
                                    let assoc_rt = if let Type::Dependent { node, .. } = *self.s.types.get(raw_ret) {
                                        let dtree = self.tree(decl_file);
                                        if dtree.kind(node) == K::Member && dtree.arity(node) >= 2 {
                                            let member_id = self.ident(decl_file, dtree.child(node, 1)).0;
                                            match crate::types::traits::inferred_assoc_of(self, decl_file, t_val, member_id) {
                                                Ok(Some(CtValue::Type(rt))) if !self.s.types.is_open(rt) => Some(rt),
                                                Err(Stop::Wait(_)) if in_core_file => None,
                                                Err(e) => return Err(e),
                                                _ => None,
                                            }
                                        } else {
                                            None
                                        }
                                    } else {
                                        None
                                    };
                                    let Some(rt) = assoc_rt.or_else(|| expected.filter(|&e| e == t_val)) else {
                                        continue;
                                    };
                                    rt
                                }
                                Err(Stop::Wait(_)) if in_core_file => continue,
                                Err(e) => return Err(e),
                            }
                        }
                    };
                    if is_inline {
                        (None, ret_ty)
                    } else {
                        (Some((ti, t_val)), ret_ty)
                    }
                }
                GenericKind::None => {
                    if !run_indices
                        .iter()
                        .zip(&concrete_tys)
                        .all(|(&pi, &ct)| h.params[pi].ty == ct)
                    {
                        continue;
                    }
                    let Some(raw_ret) = h.result else { continue };
                    if self.s.types.is_open(raw_ret) {
                        continue;
                    }
                    (None, raw_ret)
                }
            };

            let mut full_vals: SmallVec<[CtValue; 3]> = SmallVec::with_capacity(h.params.len());
            let mut param_tys: SmallVec<[Option<TypeId>; 3]> = SmallVec::with_capacity(h.params.len());
            let mut op_i = 0;
            for i in 0..h.params.len() {
                if let Some((ti, t_val)) = inferred_param
                    && i == ti
                {
                    full_vals.push(CtValue::Type(t_val));
                    param_tys.push(Some(type_ty));
                } else {
                    let mut v = operand_vals[op_i].clone();
                    let ct = concrete_tys[op_i];
                    if let (CtValue::Int(k), Type::Float { format, lanes: 1, scalable: false }) =
                        (&v, self.s.types.get(ct))
                    {
                        v = if *format == FloatFormat::F128 {
                            CtValue::Float128(int_to_quad_bits(*k))
                        } else {
                            CtValue::float(*k as f64)
                        };
                    }
                    full_vals.push(v);
                    param_tys.push(Some(ct));
                    op_i += 1;
                }
            }

            match self.try_run_on_vm(env, n, cand, h, &param_tys, &full_vals, &[], ret_ty) {
                Ok(Some((val, _))) => return Ok(Some((val, ret_ty))),
                Ok(None) => continue,
                Err(Stop::Wait(_)) if in_core_file => continue,
                Err(e) => return Err(e),
            }
        }
        Ok(None)
    }

    fn binary(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        self.binary_expected(env, n, None)
    }

    fn binary_expected(&mut self, env: &Env, n: NodeId, expected: Option<TypeId>) -> Result<CtValue, Stop> {
        let tree = self.tree(env.file);
        let tok = tree.token(n).expect("an operator");
        let op_id = self.tokens(env.file).get_identifier(tok);
        // `T ! E` -> `Result(T, E)` (do not hit `generic_stop` on type parameters so generic signatures fold cleanly).
        if op_id == self.s.common.bang {
            self.ensure_trusted_declared()?;
            let ok_ty = self.ty(env, tree.child(n, 0))?;
            let err_ty = self.ty(env, tree.child(n, 1))?;
            let Some(entity) = self.s.well_known.result else {
                return self.bad(env, n, "`Result` in `core`");
            };
            return Ok(CtValue::Type(self.s.types.intern(Type::Nominal {
                entity,
                args: Box::new([CtValue::Type(ok_ty), CtValue::Type(err_ty)]),
            })));
        }
        let lhs_node = tree.child(n, 0);
        let rhs_node = tree.child(n, 1);
        // `a ?? b`: the payload of `some` or `ok`, else `b` (or a diverging escape block in `x :: expr`).
        if op_id == self.s.common.coalesce {
            return self.fold_coalesce(env, n, lhs_node, rhs_node);
        }
        let is_eq = op_id == self.s.common.eq_eq || op_id == self.s.common.not_eq;
        let operand_exp = if expected.is_some_and(|t| {
            matches!(self.s.types.get(t), Type::Float { lanes: 1, scalable: false, .. })
        }) {
            expected
        } else {
            None
        };
        let (a, a_ty, b, b_ty) = if is_eq
            && self.is_implicit_enum_node(env.file, lhs_node)
            && !self.is_implicit_enum_node(env.file, rhs_node)
        {
            let b = self.fold(env, rhs_node)?;
            let b_ty = self.last_expr_ty;
            self.generic_stop(std::slice::from_ref(&b))?;
            let exp = self.enum_type_of_val(&b, b_ty);
            let a = self.fold_expected(env, lhs_node, exp)?;
            let a_ty = self.last_expr_ty;
            self.generic_stop(std::slice::from_ref(&a))?;
            (a, a_ty, b, b_ty)
        } else {
            let a = self.fold_expected(env, lhs_node, operand_exp)?;
            let a_ty = self.last_expr_ty;
            self.generic_stop(std::slice::from_ref(&a))?;
            // `x == a | b` in a `where`: whether `x` is one of them (types, literals, variants, constants). In brackets,
            // `(a | b)` is the operator.
            if is_eq
                && self.in_where
                && let Some(alternatives) = self.alternatives(env.file, rhs_node)
            {
                // no value yet, only its type: as `==` does
                if matches!(a, CtValue::Typed(_) | CtValue::Param { .. }) {
                    return self.fail(env, n, Problem::NeedsVm);
                }
                let mut any = false;
                for alternative in alternatives {
                    let other = match a {
                        CtValue::Type(_) => CtValue::Type(self.ty(env, alternative)?),
                        _ => self.fold_expected(env, alternative, a_ty)?,
                    };
                    self.generic_stop(std::slice::from_ref(&other))?;
                    any |= other == a;
                }
                self.last_expr_ty = Some(self.s.types.intern(Type::Mask { lanes: 1, scalable: false }));
                return Ok(CtValue::Bool(any == (op_id == self.s.common.eq_eq)));
            }
            // `&&` and `||` look at their right side only when they must
            if op_id == self.s.common.and_and && matches!(a, CtValue::Bool(false)) {
                self.last_expr_ty = Some(self.s.types.intern(Type::Mask {
                    lanes: 1,
                    scalable: false,
                }));
                return Ok(a);
            }
            if op_id == self.s.common.or_or && matches!(a, CtValue::Bool(true)) {
                self.last_expr_ty = Some(self.s.types.intern(Type::Mask {
                    lanes: 1,
                    scalable: false,
                }));
                return Ok(a);
            }
            let exp = if is_eq {
                self.enum_type_of_val(&a, a_ty)
            } else {
                operand_exp
            };
            let b = self.fold_expected(env, rhs_node, exp)?;
            let b_ty = self.last_expr_ty;
            self.generic_stop(std::slice::from_ref(&b))?;
            (a, a_ty, b, b_ty)
        };
        let bool_ty = || {
            Some(self.s.types.intern(Type::Mask {
                lanes: 1,
                scalable: false,
            }))
        };
        // Short-circuit booleans and symbolic/header-time comparisons (`Type`, `Variant`, `Member`).
        if (op_id == self.s.common.and_and || op_id == self.s.common.or_or)
            && let CtValue::Bool(bv) = b
        {
            self.last_expr_ty = bool_ty();
            return Ok(CtValue::Bool(bv));
        }
        if is_eq {
            match (&a, &b) {
                (CtValue::Variant { ty, index }, CtValue::Member(name))
                | (CtValue::Member(name), CtValue::Variant { ty, index }) => {
                    let resolved = self.variant(env, n, *ty, *name)?;
                    let eq = resolved == Some(CtValue::Variant { ty: *ty, index: *index });
                    self.last_expr_ty = bool_ty();
                    return Ok(CtValue::Bool(if op_id == self.s.common.eq_eq { eq } else { !eq }));
                }
                (CtValue::VariantOf { ty, .. }, CtValue::Member(name))
                | (CtValue::Member(name), CtValue::VariantOf { ty, .. }) => {
                    let _ = self.variant(env, n, *ty, *name)?;
                    self.last_expr_ty = bool_ty();
                    return Ok(CtValue::Bool(op_id != self.s.common.eq_eq));
                }
                (a_v, b_v)
                    if matches!(a_v, CtValue::Typed(_) | CtValue::Param { .. })
                        || matches!(b_v, CtValue::Typed(_) | CtValue::Param { .. }) =>
                {
                    return self.fail(env, n, Problem::NeedsVm);
                }
                (CtValue::Type(_), CtValue::Type(_)) => {
                    let eq = a == b;
                    self.last_expr_ty = bool_ty();
                    return Ok(CtValue::Bool(if op_id == self.s.common.eq_eq { eq } else { !eq }));
                }
                _ => {}
            }
        }
        // Dispatch concrete runtime operators through resolved `fn.op` cached VM bodies so user
        // operators (`Vec2 + Vec2`), shadowed operators, and float ops all share one semantic path.
        if let Some((val, res_ty)) = self.try_eval_fn_op(
            env,
            n,
            op_id,
            &[a.clone(), b.clone()],
            &[a_ty, b_ty],
            expected,
        )? {
            self.last_expr_ty = Some(res_ty);
            return Ok(val);
        }
        let op = self.tokens(env.file).get_token_text(tok);
        let (v, res_ty) = match (op.as_ref(), a, b) {
            ("==", a, b) => (CtValue::Bool(a == b), bool_ty()),
            ("!=", a, b) => (CtValue::Bool(a != b), bool_ty()),
            (op, CtValue::Int(a), CtValue::Int(b)) => {
                let is_u128 = |ty: Option<TypeId>| {
                    ty.is_some_and(|t| {
                        matches!(
                            self.s.types.get(t),
                            Type::Int {
                                bits: 128,
                                lanes: 1,
                                signed: false,
                                scalable: false
                            }
                        )
                    })
                };
                let unsigned_128 = is_u128(a_ty) || is_u128(b_ty);
                let arith = match op {
                    "+" if unsigned_128 => {
                        Some((a as u128).checked_add(b as u128).map(|v| v as i128))
                    }
                    "-" if unsigned_128 => {
                        Some((a as u128).checked_sub(b as u128).map(|v| v as i128))
                    }
                    "*" if unsigned_128 => {
                        Some((a as u128).checked_mul(b as u128).map(|v| v as i128))
                    }
                    "/" if unsigned_128 => {
                        Some((a as u128).checked_div(b as u128).map(|v| v as i128))
                    }
                    "%" if unsigned_128 => {
                        Some((a as u128).checked_rem(b as u128).map(|v| v as i128))
                    }
                    "+" => Some(a.checked_add(b)),
                    "-" => Some(a.checked_sub(b)),
                    "*" => Some(a.checked_mul(b)),
                    "/" => Some(a.checked_div(b)),
                    "%" => Some(a.checked_rem(b)),
                    "&" => Some(Some(a & b)),
                    "|" => Some(Some(a | b)),
                    "^" => Some(Some(a ^ b)),
                    "<<" => Some(u32::try_from(b).ok().and_then(|s| {
                        if unsigned_128 {
                            (a as u128).checked_shl(s).map(|v| v as i128)
                        } else {
                            a.checked_shl(s)
                        }
                    })),
                    ">>" => Some(u32::try_from(b).ok().and_then(|s| {
                        if unsigned_128 {
                            (a as u128).checked_shr(s).map(|v| v as i128)
                        } else {
                            a.checked_shr(s)
                        }
                    })),
                    _ => None,
                };
                match (arith, op) {
                    (Some(Some(v)), _) => (CtValue::Int(v), a_ty.or(b_ty)),
                    (Some(None), _) => {
                        return self.bad(
                            env,
                            n,
                            "a result that fits in 128 bits (or a divisor that isn't 0)",
                        );
                    }
                    (None, "<") => (
                        CtValue::Bool(if unsigned_128 {
                            (a as u128) < (b as u128)
                        } else {
                            a < b
                        }),
                        bool_ty(),
                    ),
                    (None, "<=") => (
                        CtValue::Bool(if unsigned_128 {
                            (a as u128) <= (b as u128)
                        } else {
                            a <= b
                        }),
                        bool_ty(),
                    ),
                    (None, ">") => (
                        CtValue::Bool(if unsigned_128 {
                            (a as u128) > (b as u128)
                        } else {
                            a > b
                        }),
                        bool_ty(),
                    ),
                    (None, ">=") => (
                        CtValue::Bool(if unsigned_128 {
                            (a as u128) >= (b as u128)
                        } else {
                            a >= b
                        }),
                        bool_ty(),
                    ),
                    _ => return self.fail(env, n, Problem::NeedsVm),
                }
            }
            _ => return self.fail(env, n, Problem::NeedsVm),
        };
        self.last_expr_ty = res_ty;
        Ok(v)
    }

    /// `(A, B)`, `(x: A, y: B)` as a type, or `("x", i32)` as a compile-time value tuple.
    fn tuple_type(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        let tree = self.tree(env.file);
        let items: SmallVec<[NodeId; 4]> = tree.nodes(n).collect();
        if items.iter().any(|&e| tree.kind(e) == K::TupleField) {
            let (mut elems, mut names) = (
                Vec::with_capacity(items.len()),
                Vec::with_capacity(items.len()),
            );
            for e in items {
                let ty = if tree.kind(e) == K::TupleField {
                    names.push(self.ident(env.file, tree.child(e, 0)).0);
                    tree.child(e, 1)
                } else {
                    e
                };
                elems.push(self.ty(env, ty)?);
            }
            if !names.is_empty() && names.len() != elems.len() {
                return self.bad(
                    env,
                    n,
                    "names for every element of a tuple type, or for none",
                );
            }
            let ty = Type::Tuple {
                elems: elems.into(),
                names: names.into(),
            };
            return Ok(CtValue::Type(self.s.types.intern(ty)));
        }
        let mut vals = Vec::with_capacity(items.len());
        let mut all_types = !items.is_empty();
        for e in items {
            // `(x = 1)`: a named element is its value (the names are the tuple type's)
            let e = if tree.kind(e) == K::NamedArg { tree.child(e, 1) } else { e };
            let v = self.fold(env, e)?;
            if !matches!(v, CtValue::Type(_)) {
                all_types = false;
            }
            vals.push(v);
        }
        if all_types {
            let elems: Box<[TypeId]> = vals
                .into_iter()
                .map(|v| match v {
                    CtValue::Type(t) => t,
                    _ => unreachable!(),
                })
                .collect();
            let ty = Type::Tuple {
                elems,
                names: Box::new([]),
            };
            Ok(CtValue::Type(self.s.types.intern(ty)))
        } else {
            Ok(CtValue::Tuple(vals.into()))
        }
    }

    /// `fn(A, B) -> R` / `fn.thin(A, B) -> R`: (`Params`, result | None); a parameter is its type, named or not (`fn(x: i32)`, `fn(i32)`).
    fn fn_type(
        &mut self,
        env: &Env,
        n: NodeId,
        params_slot: usize,
        result_slot: usize,
        thin: bool,
        contextless: bool,
        once: bool,
    ) -> Result<CtValue, Stop> {
        let tree = self.tree(env.file);
        let mut params = Vec::new();
        for p in tree.nodes(tree.child(n, params_slot)) {
            if tree.kind(p) != K::Param {
                return self.fail(env, p, Problem::NotAType);
            }
            let Some(ty) = tree.nodes(p).nth(3) else {
                return self.fail(env, p, Problem::NotAType);
            };
            let ty = if tree.kind(ty) != K::None {
                ty
            } else {
                // In `K::Fn` parsed as an expression (`fn(Writer, i32)`), an unnamed param type sits in slot 2 (`name`).
                let name = tree.child(p, 2);
                if tree.kind(name) == K::None {
                    return self.fail(env, p, Problem::NotAType);
                }
                name
            };
            params.push(self.ty(env, ty)?);
        }
        let result = tree.child(n, result_slot);
        let result = if tree.kind(result) == K::None {
            self.s.types.unit()
        } else {
            self.ty(env, result)?
        };
        if params.len() <= 1
            && !contextless
            && !once
            && let Some(caches) = self.caches.as_deref_mut()
        {
            let p0 = params.first().copied().unwrap_or(TypeId::INVALID);
            let ty = *caches.fn1_types.entry((p0, result, thin)).or_insert_with(|| {
                self.s.types.intern(Type::Fn {
                    params: params.into(),
                    result,
                    thin,
                    contextless: false,
                    once: false,
                })
            });
            return Ok(CtValue::Type(ty));
        }
        Ok(CtValue::Type(self.s.types.intern(Type::Fn {
            params: params.into(),
            result,
            thin,
            contextless,
            once,
        })))
    }

    fn fold_within(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        let tree = self.tree(env.file);
        let tokens = self.tokens(env.file);
        let c = &self.s.common;
        let base_node = tree.child(n, 0);
        let range_node = tree.child(n, 1);
        if tree.kind(range_node) != K::Binary {
            return self.bad(env, range_node, "a range (`lo..=hi` or `lo..hi`)");
        }
        let op_tok = tree.token(range_node).expect("a range operator");
        let op_id = tokens.get_identifier(op_tok);
        let exclusive = if op_id == c.dot_dot_eq {
            false
        } else if op_id == c.dot_dot {
            true
        } else {
            return self.bad(env, range_node, "a range (`lo..=hi` or `lo..hi`)");
        };
        let base_ty = self.ty(env, base_node)?;
        let lo_val = self.fold_or_vm(env, tree.child(range_node, 0))?;
        let hi_val = self.fold_or_vm(env, tree.child(range_node, 1))?;
        let norm_bound = |v: CtValue| -> CtValue {
            match v {
                CtValue::Type(p) if matches!(self.s.types.get(p), Type::Param { .. }) => {
                    let Type::Param { owner, index } = *self.s.types.get(p) else {
                        unreachable!()
                    };
                    CtValue::Param { owner, index }
                }
                other => other,
            }
        };
        let lo_val = norm_bound(lo_val);
        let hi_val = norm_bound(hi_val);
        if self.binders.is_none() {
            self.generic_stop(&[CtValue::Type(base_ty), lo_val.clone(), hi_val.clone()])?;
        } else if self.s.types.is_open(base_ty)
            || matches!(lo_val, CtValue::Param { .. })
            || matches!(hi_val, CtValue::Param { .. })
        {
            if exclusive {
                return self.bad(
                    env,
                    range_node,
                    "an inclusive range (`$Lo..=$Hi`) when bounds are generic",
                );
            }
            return Ok(CtValue::Type(self.s.types.intern(Type::Within {
                base: base_ty,
                lo: lo_val,
                hi: hi_val,
            })));
        }
        let (CtValue::Int(lo), CtValue::Int(hi)) = (lo_val, hi_val) else {
            return self.bad(
                env,
                range_node,
                "integer range bounds (`lo..=hi` or `lo..hi`)",
            );
        };
        match crate::types::ty::make_within(self.s, base_ty, lo, hi, exclusive) {
            Ok(ty) => Ok(CtValue::Type(ty)),
            Err(e) => self.bad(env, n, &e.to_string()),
        }
    }

    /// Folds `n`, falling back to an implicit DIL VM `Comptime` entity when `Folder` hits `Problem::NeedsVm`
    /// in a concrete, env-free position (e.g. `[{ for ... }]f32` or `FixedArray(i32, 1.5.to(usize, .clamp))`).
    pub(crate) fn fold_or_vm(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        self.fold_expected_or_vm(env, n, None)
    }

    /// Folds `n` with an optional expected type, falling back to an implicit DIL VM `Comptime` entity when
    /// `Folder` hits `Problem::NeedsVm` in a concrete, env-free position.
    pub(crate) fn fold_expected_or_vm(
        &mut self,
        env: &Env,
        n: NodeId,
        expected: Option<TypeId>,
    ) -> Result<CtValue, Stop> {
        let saved_problems = self.problems.len();
        let res = match expected {
            Some(ty) => self.fold_expected(env, n, Some(ty)),
            None => self.fold(env, n),
        };
        match res {
            Ok(v) => Ok(v),
            Err(Stop::Failed)
                if !self.generic
                    && env.vars.is_empty()
                    && self.s.workspace.core != Some(self.s.sources.get(env.file).package)
                    && self.problems.len() > saved_problems
                    && self.problems[saved_problems..]
                        .iter()
                        .all(|p| matches!(p.problem, Problem::NeedsVm)) =>
            {
                let cid = self
                    .s
                    .entities
                    .get_or_create_implicit_comptime(self.stages, env.file, n);
                match self.computed(cid) {
                    Ok(Some(v)) => {
                        self.problems.truncate(saved_problems);
                        if let Some(ty) = self.s.sides.get(&env.file).and_then(|s| s.ty(n)) {
                            self.last_expr_ty = Some(ty);
                        }
                        Ok(v.clone())
                    }
                    Err(Stop::Wait(k)) => {
                        self.problems.truncate(saved_problems);
                        Err(Stop::Wait(k))
                    }
                    Ok(None) | Err(Stop::Failed) | Err(Stop::Generic) => Err(Stop::Failed),
                }
            }
            Err(e) => Err(e),
        }
    }

    /// `[N]T` -> `FixedArray(T, N)`.
    fn fold_array_type(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        self.ensure_trusted_declared()?;
        let tree = self.tree(env.file);
        let len_node = tree.child(n, 0);
        let elem_node = tree.child(n, 1);
        let len_v = match self.fold_or_vm(env, len_node) {
            Ok(v) => v,
            Err(Stop::Generic) if self.allow_infer => CtValue::Param {
                owner: EntityId::INVALID,
                index: u16::MAX,
            },
            Err(e) => return Err(e),
        };
        let len_v = match len_v {
            CtValue::Type(p) if matches!(self.s.types.get(p), Type::Param { .. }) => {
                let Type::Param { owner, index } = *self.s.types.get(p) else {
                    unreachable!()
                };
                CtValue::Param { owner, index }
            }
            other => other,
        };
        match &len_v {
            CtValue::Int(k) if *k >= 0 => {}
            CtValue::Int(_) => return self.bad(env, len_node, "a non-negative array length"),
            CtValue::Param { .. } => {}
            CtValue::Type(t) if self.allow_infer && *t == self.s.types.deferred() => {}
            _ => return self.bad(env, len_node, "a compile-time integer array length"),
        }
        let elem_ty = self.ty(env, elem_node)?;
        let Some(entity) = self.s.well_known.fixed_array else {
            return self.bad(env, n, "`FixedArray` in `core`");
        };
        Ok(CtValue::Type(self.s.types.intern(Type::Nominal {
            entity,
            args: Box::new([CtValue::Type(elem_ty), len_v]),
        })))
    }

    /// `[]T` -> `Slice(T)`.
    fn fold_slice_type(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        self.ensure_trusted_declared()?;
        let tree = self.tree(env.file);
        let elem_ty = self.ty(env, tree.child(n, 0))?;
        let Some(entity) = self.s.well_known.slice else {
            return self.bad(env, n, "`Slice` in `core`");
        };
        Ok(CtValue::Type(self.s.types.intern(Type::Nominal {
            entity,
            args: Box::new([CtValue::Type(elem_ty)]),
        })))
    }

    /// `[..]T` -> `Vec(T)`.
    fn fold_vec_type(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        self.ensure_trusted_declared()?;
        let tree = self.tree(env.file);
        let elem_ty = self.ty(env, tree.child(n, 0))?;
        let Some(entity) = self.resolve_vec_entity()? else {
            return self.bad(env, n, "`Vec` in `std`");
        };
        Ok(CtValue::Type(self.s.types.intern(Type::Nominal {
            entity,
            args: Box::new([CtValue::Type(elem_ty)]),
        })))
    }

    fn resolve_vec_entity(&self) -> Result<Option<EntityId>, Stop> {
        if let Some(e) = self.s.well_known.vec {
            return Ok(Some(e));
        }
        let Some(std_pkg) = self.s.sources.package_named("std") else {
            return Ok(None);
        };
        let Some(vec_file) = self.s.sources.module(std_pkg, "vec") else {
            return Ok(None);
        };
        let Some(scope) = self.s.sources.get(vec_file).scope.get() else {
            return Err(self.wait_declared(vec_file));
        };
        let ids = scope.get(self.s.common.vec_type);
        Ok((ids.len() == 1).then(|| ids[0]))
    }

    /// `[d0, d1, ...]T` / `[?]T` -> `Tensor(T, [d0, d1, ...])` (`?` maps to `-1`).
    fn fold_tensor_type(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        self.ensure_trusted_declared()?;
        let children: SmallVec<[NodeId; 8]> = self.tree(env.file).nodes(n).collect();
        if children.len() < 2 {
            return self.bad(env, n, "tensor dimensions and element type");
        }
        let elem_ty = self.ty(env, *children.last().unwrap())?;
        let mut dims: Vec<CtValue> = Vec::with_capacity(children.len() - 1);
        for &dim_node in &children[..children.len() - 1] {
            if self.tree(env.file).kind(dim_node) == K::DynDim {
                dims.push(CtValue::Int(-1));
            } else {
                match self.fold_or_vm(env, dim_node)? {
                    CtValue::Int(d) if d >= -1 => dims.push(CtValue::Int(d)),
                    v @ CtValue::Param { .. } => dims.push(v),
                    CtValue::Type(t) if matches!(self.s.types.get(t), Type::Param { .. }) => {
                        if let Type::Param { owner, index } = *self.s.types.get(t) {
                            dims.push(CtValue::Param { owner, index });
                        }
                    }
                    _ => return self.bad(env, dim_node, "a dimension size >= 0 or `?`"),
                }
            }
        }
        let Some(entity) = self.resolve_tensor_entity()? else {
            return self.bad(env, n, "`Tensor` in `std.core.tensor`");
        };
        Ok(CtValue::Type(self.s.types.intern(Type::Nominal {
            entity,
            args: Box::new([CtValue::Type(elem_ty), CtValue::Array(std::sync::Arc::from(dims))]),
        })))
    }

    fn resolve_tensor_entity(&self) -> Result<Option<EntityId>, Stop> {
        let Some(std_pkg) = self.s.sources.package_named("std") else {
            return Ok(None);
        };
        let Some(tensor_file) = self.s.sources.module(std_pkg, "tensor") else {
            return Ok(None);
        };
        let Some(scope) = self.s.sources.get(tensor_file).scope.get() else {
            return Err(self.wait_declared(tensor_file));
        };
        let sym = self.s.stores.identifiers().intern("Tensor");
        let ids = scope.get(sym);
        Ok((ids.len() == 1).then(|| ids[0]))
    }

    /// `[K: V]` -> `Dict(K, V)`.
    fn fold_dict_type(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        self.ensure_trusted_declared()?;
        let tree = self.tree(env.file);
        let mut entries = tree.nodes(n);
        let Some(entry) = entries.next() else {
            return self.bad(env, n, "a dictionary type `[K: V]`");
        };
        if entries.next().is_some() || tree.kind(entry) != K::Entry {
            return self.bad(env, n, "a dictionary type `[K: V]`");
        }
        let key_ty = self.ty(env, tree.child(entry, 0))?;
        let val_ty = self.ty(env, tree.child(entry, 1))?;
        let Some(entity) = self.resolve_dict_entity()? else {
            return self.bad(env, n, "`Dict` in `std`");
        };
        Ok(CtValue::Type(self.s.types.intern(Type::Nominal {
            entity,
            args: Box::new([CtValue::Type(key_ty), CtValue::Type(val_ty)]),
        })))
    }

    fn resolve_dict_entity(&self) -> Result<Option<EntityId>, Stop> {
        if let Some(e) = self.s.dict_entity() {
            return Ok(Some(e));
        }
        let Some(std_pkg) = self.s.sources.package_named("std") else {
            return Ok(None);
        };
        let Some(dict_file) = self.s.sources.module(std_pkg, "dict") else {
            return Ok(None);
        };
        if self.s.sources.get(dict_file).scope.get().is_none() {
            return Err(self.wait_declared(dict_file));
        }
        Ok(self.s.dict_entity())
    }

    fn prefix(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        let tree = self.tree(env.file);
        // `..` alone is the full range: a prefix with no operand, which no operator here applies to
        if tree.arity(n) == 0 {
            return self.fail(env, n, Problem::NeedsVm);
        }
        let op = self
            .tokens(env.file)
            .get_token_text(tree.token(n).expect("an operator"));
        // `?T` -> `Option(T)`, `*T` -> `Ptr(T)`, and compound runs like `**T`, `?*T`, `*?T`, `??T`
        // (do not hit `generic_stop` on type parameters so generic signatures fold cleanly).
        if !op.is_empty() && op.bytes().all(|b| b == b'?' || b == b'*') {
            self.ensure_trusted_declared()?;
            let mut ty = self.ty(env, tree.child(n, 0))?;
            for b in op.bytes().rev() {
                let (entity, what) = match b {
                    b'?' => (self.s.well_known.option, "`Option` in `core`"),
                    b'*' => (self.s.well_known.ptr, "`Ptr` in `core`"),
                    _ => unreachable!(),
                };
                let Some(entity) = entity else {
                    return self.bad(env, n, what);
                };
                ty = self.s.types.intern(Type::Nominal {
                    entity,
                    args: Box::new([CtValue::Type(ty)]),
                });
            }
            return Ok(CtValue::Type(ty));
        }
        let tok = tree.token(n).expect("an operator");
        let op_id = self.tokens(env.file).get_identifier(tok);
        let v = self.fold(env, tree.child(n, 0))?;
        let op_ty = self.last_expr_ty;
        self.generic_stop(std::slice::from_ref(&v))?;
        if let Some((val, res_ty)) = self.try_eval_fn_op(
            env,
            n,
            op_id,
            std::slice::from_ref(&v),
            std::slice::from_ref(&op_ty),
            None,
        )? {
            self.last_expr_ty = Some(res_ty);
            return Ok(val);
        }
        let out = match (op.as_ref(), v) {
            ("!", CtValue::Bool(b)) => CtValue::Bool(!b),
            ("-", CtValue::Int(i)) => CtValue::Int(-i),
            ("-", CtValue::Float(bits)) => CtValue::float(-f64::from_bits(bits)),
            ("~", CtValue::Int(i)) => CtValue::Int(!i),
            _ => return self.fail(env, n, Problem::NeedsVm),
        };
        self.last_expr_ty = op_ty;
        Ok(out)
    }

    fn int(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        let tokens = self.tokens(env.file);
        let at = self.tree(env.file).token(n).expect("a literal's token");
        let value = tokens
            .value_store
            .get_int(&tokens.get_int_literal(at))
            .to_i128();
        match value {
            Some(i) => Ok(CtValue::Int(i)),
            None => self.bad(env, n, "an integer that fits in 128 bits"),
        }
    }

    fn real(&mut self, env: &Env, n: NodeId) -> Result<CtValue, Stop> {
        let tokens = self.tokens(env.file);
        let at = self.tree(env.file).token(n).expect("a literal's token");
        let r = tokens.value_store.get_real(&tokens.get_real_literal(at));
        match dark_lang_dil::vm::num::literal(
            dark_lang_dil::parser::ir::types::FloatKind::F64,
            &r.mantissa,
            &r.exponent,
            r.is_decimal,
        )
        .and_then(|v| v.float())
        {
            Ok(f) => {
                self.last_expr_ty = Some(self.s.types.intern(Type::Float {
                    format: FloatFormat::F64,
                    lanes: 1,
                    scalable: false,
                }));
                Ok(CtValue::float(f))
            }
            Err(_) => self.bad(env, n, "a finite floating-point literal"),
        }
    }

    // MARK: Units

    /// The header of `e`, or a stop: wait for it, or it failed.
    #[inline]
    pub fn header(&self, e: EntityId) -> Result<&'a Header, Stop> {
        match self
            .stages
            .check_stage(UnitId::Entity(e), EntityStage::Header)
        {
            Ok(()) => self.s.entities.header(e).ok_or(Stop::Failed),
            Err(None) => Err(Stop::Failed),
            Err(Some(key)) => Err(Stop::Wait(key)),
        }
    }

    #[inline]
    /// A computed argument's value (section 3): once it has run at compile time; a wait for it before; `Failed` when it
    /// failed (reported where it is).
    pub fn computed(&self, e: EntityId) -> Result<Option<&'a CtValue>, Stop> {
        let key = self.stages.key(UnitId::Entity(e), EntityStage::Runnable);
        match self.stages.status(key) {
            (true, _) => Ok(self.s.comptime.get(&e)),
            (false, true) => Err(Stop::Failed),
            (false, false) => Err(Stop::Wait(key)),
        }
    }

    pub(crate) fn wait_declared(&self, f: FileId) -> Stop {
        let key = self.stages.key(UnitId::File(f), FileStage::Declared);
        if self.stages.failed(key) {
            Stop::Failed
        } else {
            Stop::Wait(key)
        }
    }

    /// Waits for every trusted package file to reach `Declared` so `s.well_known` bindings are populated.
    pub(crate) fn ensure_trusted_declared(&self) -> Result<(), Stop> {
        if self.s.trusted_declared {
            return Ok(());
        }
        for &p in &self.s.workspace.trusted {
            for file in self.s.sources.files_of(p) {
                let key = self.stages.key(UnitId::File(file), FileStage::Declared);
                let (done, failed) = self.stages.status(key);
                if !done && !failed && self.s.sources.get(file).lookup_scope().is_none() {
                    return Err(Stop::Wait(key));
                }
            }
        }
        Ok(())
    }

    pub(crate) fn fail<T>(&mut self, env: &Env, n: NodeId, problem: Problem) -> Result<T, Stop> {
        let at = self.tree(env.file).span(n).start_index();
        self.problems.push(Located {
            file: env.file,
            at,
            node: Some(n),
            problem,
        });
        Err(Stop::Failed)
    }

    #[inline]
    pub fn tree(&self, f: FileId) -> &'a Tree {
        self.s.sources.tree(f)
    }

    #[inline]
    pub fn tokens(&self, f: FileId) -> &'a Tokens {
        self.s.sources.lexed(f)
    }

    /// A name leaf's identifier and token.
    #[inline]
    pub fn ident(&self, f: FileId, n: NodeId) -> (IdentifierId, TokenIndex) {
        let tree = self.tree(f);
        let tokens = self.tokens(f);
        // a name that is missing (`x.` and nothing after it) has no token: the parser has reported it, and the empty
        // name here finds nothing, so folding fails instead of crashing
        match tree.token(n) {
            Some(at) if matches!(tokens.get_kind(at), Tok::Identifier | Tok::RawIdentifier) => {
                (tokens.get_identifier(at), at)
            }
            other => (self.s.stores.identifiers().intern(""), other.unwrap_or_else(|| tree.span(n).start_index())),
        }
    }

    #[inline]
    pub fn text(&self, name: IdentifierId) -> &'a str {
        self.s.stores.identifiers().get(name)
    }
}

/// Matches an identifier spelling against a `fn.ident(...)` pattern (`["i", $bits, "x", $lanes]`),
/// returning the captured `CtValue::Int` arguments in parameter order on a full match.
fn match_ident_pattern(
    text: &str,
    parts: &[crate::types::header::IdentPart],
) -> Option<SmallVec<[CtValue; 4]>> {
    use crate::types::header::IdentPart;
    if parts.is_empty() {
        return None;
    }
    let mut rem = text;
    let mut args: SmallVec<[CtValue; 4]> = SmallVec::new();
    for part in parts {
        match part {
            IdentPart::Literal(lit) => {
                rem = rem.strip_prefix(lit.as_ref())?;
            }
            IdentPart::Int { .. } => {
                let digits = rem.bytes().take_while(|b| b.is_ascii_digit()).count();
                if digits == 0 {
                    return None;
                }
                // Reject leading zeros on multi-digit captures (`i08`), while allowing single `"0"` so `where` decides.
                if digits > 1 && rem.as_bytes()[0] == b'0' {
                    return None;
                }
                let val: i128 = rem[..digits].parse().ok()?;
                rem = &rem[digits..];
                args.push(CtValue::Int(val));
            }
        }
    }
    rem.is_empty().then_some(args)
}

/// The IEEE quad bits of a whole number (exact for every `i128` with at most 113 significant bits, which the checker
/// requires of a literal written where an `f128` is expected).
fn int_to_quad_bits(i: i128) -> u128 {
    if i == 0 {
        return 0;
    }
    let sign = u128::from(i < 0) << 127;
    let m = i.unsigned_abs();
    let e = m.ilog2();
    let frac = if e <= 112 { m << (112 - e) } else { m >> (e - 112) } & ((1u128 << 112) - 1);
    sign | (u128::from(e + 16383) << 112) | frac
}
