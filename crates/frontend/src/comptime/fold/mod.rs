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


mod call;
mod ext;
mod generics;
mod keypath;
mod ops;
mod vm_dispatch;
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

    /// Whether a non-`core`, env-free runtime expression should defer directly to the DIL VM
    /// rather than running the AST interpreter.
    #[inline]
    pub(super) fn should_defer_to_vm(&self, env: &Env) -> bool {
        let in_core = self.s.workspace.core == Some(self.s.sources.get(env.file).package);
        !in_core && !self.generic && env.vars.is_empty() && !self.allow_ct_escape
    }

    #[inline]
    pub(super) fn lookup_memo(&mut self, key: &(EntityId, SmallVec<[CtValue; 4]>)) -> Option<CtValue> {
        if let Some(caches) = self.caches.as_deref()
            && let Some(v) = caches.memo.get(key)
        {
            return Some(v.clone());
        }
        if let Some(v) = self.s.memo.results.get(key) {
            let v = v.clone();
            if let Some(caches) = self.caches.as_deref_mut() {
                caches.memo.insert(key.clone(), v.clone());
            }
            return Some(v);
        }
        None
    }

    #[inline]
    pub(super) fn store_memo(&mut self, key: (EntityId, SmallVec<[CtValue; 4]>), val: &CtValue) {
        self.s.memo.record_result(key.clone(), val.clone());
        if let Some(caches) = self.caches.as_deref_mut() {
            caches.memo.insert(key, val.clone());
        }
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
                if self.should_defer_to_vm(env) {
                    return self.fail(env, n, Problem::NeedsVm);
                }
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
                    && self.tokens(env.file).get_identifier(tok) == self.s.common.dot_star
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
            K::Interp => {
                if self.should_defer_to_vm(env) {
                    return self.fail(env, n, Problem::NeedsVm);
                }
                self.fold_interp(env, n)
            }
            K::Array => self.fold_array(env, n),
            K::Index => {
                if self.should_defer_to_vm(env) {
                    return self.fail(env, n, Problem::NeedsVm);
                }
                self.fold_index(env, n)
            }
            K::StructLit | K::ImplicitStruct => self.fold_struct_lit(env, n),
            K::Block => {
                if self.should_defer_to_vm(env) {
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
                if self.should_defer_to_vm(env) {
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
                if self.should_defer_to_vm(env) {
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
                let in_core = self.s.workspace.core == Some(self.s.sources.get(env.file).package);
                if !in_core
                    && !self.generic
                    && env.vars.is_empty()
                    && !self.allow_ct_escape
                    && self.is_vm_runtime_type(exp_ty)?
                {
                    return self.fail(env, n, Problem::NeedsVm);
                }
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
                let in_core = self.s.workspace.core == Some(self.s.sources.get(env.file).package);
                if tree.builtin_form(n) == Some(BuiltinForm::If)
                    && !in_core
                    && !self.generic
                    && env.vars.is_empty()
                    && !self.allow_ct_escape
                    && self.is_vm_runtime_type(exp_ty)?
                {
                    return self.fail(env, n, Problem::NeedsVm);
                }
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
                let in_core = self.s.workspace.core == Some(self.s.sources.get(env.file).package);
                if tree.builtin_form(n) == Some(BuiltinForm::Match)
                    && !in_core
                    && !self.generic
                    && env.vars.is_empty()
                    && !self.allow_ct_escape
                    && self.is_vm_runtime_type(exp_ty)?
                {
                    return self.fail(env, n, Problem::NeedsVm);
                }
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

    pub(super) fn call_variant(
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
    pub(super) fn member(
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
