//! Closures, shorthand `{ $0 }` / `{ ... }` blocks, `move { ... }`, inline `fn(...)` expressions, and function values.

use crate::types::ty::FnModes;
use dark_lang_common::index::Index;
use smallvec::SmallVec;

use super::side::{NodeState, PartialCallPlan, PartialSlot, Resolution};
use super::{Checker, PosOwner, Problem, Val, Visit, first};
use crate::comptime::fold::Problem as FoldProblem;
use crate::ids::{EntityId, TypeId};
use crate::names::scope::{Lookup, suggest};
use crate::syntax::{NodeId, NodeKind as K};
use crate::types::header::{Header, Mode, ParamKind};
use crate::types::ty::Type;
use crate::units::entity::EntityKind;

impl<'a> Checker<'a> {
    /// A closure's parameter: typed by its written type, or (when it has none) by the closure's reader.
    pub(super) fn closure_param(&mut self, n: NodeId) -> Visit {
        let (pat, ty_node) = (self.tree.child(n, 0), self.tree.child(n, 1));
        if self.tree.kind(ty_node) == K::None {
            return Visit::Soft;
        }
        let ty = match self.fold_type(ty_node) {
            Ok(t) => t,
            Err(v) => return v,
        };
        if let Err(v) = self.bind_pattern(pat, ty) {
            return v;
        }
        Visit::Done(ty)
    }

    /// An inline `fn(...)` expression's parameter: typed by its written type, or soft until seeded by its reader.
    pub(super) fn inline_fn_param(&mut self, n: NodeId) -> Visit {
        let ty_node = self.tree.child(n, if self.tree.kind(n) == K::VariadicParam { 4 } else { 3 });
        if self.tree.kind(ty_node) == K::None {
            return Visit::Soft;
        }
        match self.fold_type(ty_node) {
            Ok(t) => Visit::Done(t),
            Err(v) => v,
        }
    }

    /// `$0`, `$1`, ...: resolves from its owning shorthand `{ ... }` closure once seeded by an expected function type.
    pub(super) fn positional_param(&mut self, n: NodeId) -> Visit {
        match self.walk.pos_owners.get(&n).copied() {
            Some(PosOwner::Block { owner, index }) => match self.walk.shorthand_blocks.get(&owner) {
                Some(sc) if sc.poisoned => Visit::Error,
                Some(sc) => match sc.params.as_ref() {
                    Some(params) => match params.get(index) {
                        Some(&ty) => Visit::Done(ty),
                        None => Visit::Error,
                    },
                    None => Visit::Blocked,
                },
                None => Visit::Error,
            },
            Some(PosOwner::Explicit(index)) => {
                let help = "use the named parameter, or omit `|...|` to use positional parameters `$0`, `$1`, ...";
                self.report(
                    n,
                    Problem::BadPositionalParam(format!(
                        "`${index}` cannot be used inside a closure with an explicit parameter list"
                    ))
                    .help(help),
                )
            }
            Some(PosOwner::Outside(index)) => {
                let help = "positional parameters `$0`, `$1`, ... are only available inside shorthand closures like `xs.map { $0 + 1 }`";
                self.report(
                    n,
                    Problem::BadPositionalParam(format!(
                        "`${index}` can only be used inside a shorthand `{{ ... }}` closure"
                    ))
                    .help(help),
                )
            }
            None => {
                let help = "positional parameters `$0`, `$1`, ... are only available inside shorthand closures like `xs.map { $0 + 1 }`";
                self.report(
                    n,
                    Problem::BadPositionalParam(
                        "positional parameter can only be used inside a shorthand `{ ... }` closure".into(),
                    )
                    .help(help),
                )
            }
        }
    }

    /// A closure's parameter's pattern gets its type: its binding(s) (including tuple/struct destructuring or `_`) are done.
    fn bind_pattern(&mut self, pat: NodeId, ty: TypeId) -> Result<(), Visit> {
        if self.tree.kind(pat) == K::Name {
            self.side.set(pat, NodeState::Done, Some(ty));
            return Ok(());
        }
        self.pattern(pat, ty)
    }

    /// Interns a closure's finished type: preserves `Type::SomeFn` when fitted to an opaque `-> some fn(...)`
    /// return type, preserves `thin: true` when fitted to `fn.thin(...)`, otherwise interns fat `Type::Fn`.
    fn intern_closure_type(&mut self, owner: NodeId, tys: SmallVec<[TypeId; 4]>, result: TypeId) -> TypeId {
        if let Some(&some_ty) = self.walk.closure_some_fn.get(&owner) {
            return some_ty;
        }
        // what it is wanted to take, and what it says it does
        let modes = self.walk.closure_modes.get(&owner).copied().unwrap_or_default().with(self.written_modes(owner));
        let thin = self.walk.closure_thin.contains(&owner);
        let once = self.walk.closure_once.contains(&owner);
        if self.walk.closure_contextless.contains(&owner) || once || !modes.is_plain() {
            let contextless = self.walk.closure_contextless.contains(&owner);
            return self.s.types.intern(Type::Fn { params: tys.into_iter().collect(), result, modes, thin, contextless, once });
        }
        self.intern_fn_type_with_thin(tys, result, thin)
    }

    /// The modes a closure literal writes on its parameters.
    fn written_modes(&self, owner: NodeId) -> FnModes {
        let t = self.tree;
        if !matches!(t.kind(owner), K::Closure | K::Fn) {
            return FnModes::default();
        }
        let params = t.child(owner, 1);
        if t.kind(params) == K::None {
            return FnModes::default();
        }
        let mode_of = |c: NodeId| {
            let word = matches!(t.kind(c), K::Mode | K::WithMode).then(|| t.token(c)).flatten()?;
            let word = self.tokens.get_identifier(word);
            [(self.s.common.move_, Mode::Move), (self.s.common.inout, Mode::Inout), (self.s.common.out, Mode::Out)]
                .into_iter()
                .find_map(|(name, mode)| (word == name).then_some(mode))
        };
        t.nodes(params)
            .filter(|&p| !matches!(t.kind(params), K::Params) || matches!(t.kind(p), K::Param | K::VariadicParam))
            .map(|p| {
                t.nodes(p)
                    .find_map(|c| mode_of(c).or_else(|| (t.kind(c) == K::PatBind).then(|| mode_of(t.child(c, 0))).flatten()))
                    .unwrap_or_default()
            })
            .collect()
    }

    /// Interns `fn(tys...) -> result` (fat closure), using the fast 0-/1-arg cache.
    fn intern_fn_type(&mut self, tys: SmallVec<[TypeId; 4]>, result: TypeId) -> TypeId {
        self.intern_fn_type_with_thin(tys, result, false)
    }

    /// Interns `fn(tys...) -> result` or `fn.thin(tys...) -> result`, using the fast 0-/1-arg cache.
    fn intern_fn_type_with_thin(&mut self, tys: SmallVec<[TypeId; 4]>, result: TypeId, thin: bool) -> TypeId {
        match tys.as_slice() {
            [] => *self.caches.fn1_types.entry((TypeId::INVALID, result, thin)).or_insert_with(|| {
                self.s.types.intern(Type::Fn { params: Box::new([]), result, modes: Default::default(), thin, contextless: false, once: false })
            }),
            [p0] => *self.caches.fn1_types.entry((*p0, result, thin)).or_insert_with(|| {
                self.s.types.intern(Type::Fn { params: Box::new([*p0]), result, modes: Default::default(), thin, contextless: false, once: false })
            }),
            _ => self.s.types.intern(Type::Fn { params: tys.into_iter().collect(), result, modes: Default::default(), thin, contextless: false, once: false }),
        }
    }

    /// Synthesizes a return type from one or more return / trailing-expression value candidates.
    fn synthesize_return_type(&mut self, ret_vals: &[(NodeId, Option<Val>)]) -> Result<TypeId, Visit> {
        let never = self.never();
        let live: SmallVec<[(NodeId, Option<Val>); 4]> = ret_vals
            .iter()
            .copied()
            .filter(|(_, v)| !matches!(v, Some(Val::Typed(t)) if *t == never))
            .collect();
        if live.is_empty() {
            return Ok(never);
        }
        if live.iter().all(|(_, v)| v.is_none()) {
            return Ok(self.unit());
        }
        if let Some(t) = live.iter().find_map(|(_, v)| match v {
            Some(Val::Typed(t)) => Some(*t),
            _ => None,
        }) {
            return Ok(t);
        }
        if let Some(&(at, Some(v))) = live.iter().find(|(_, v)| v.is_some()) {
            return self.settle(at, v);
        }
        Ok(self.unit())
    }

    /// Settles any non-last soft expression statements in a block (or all statements when `include_last` is true).
    pub(super) fn settle_block_statements(&mut self, blk: NodeId, include_last: bool) -> Result<(), Visit> {
        let children: SmallVec<[NodeId; 8]> = self.tree.nodes(blk).collect();
        let count = if include_last { children.len() } else { children.len().saturating_sub(1) };
        for &child in children.iter().take(count) {
            if self.tree.kind(child) == K::Return {
                continue;
            }
            match self.side.state(child) {
                NodeState::Deferred | NodeState::Unvisited => return Err(Visit::Blocked),
                NodeState::Soft => {
                    let v = self.value(child)?;
                    // An unevaluated `#if` / `comptime` statement in a generic body has no type until instantiated.
                    if let Val::Opaque(o) = v
                        && !self.walk.by_result.contains_key(&o)
                    {
                        continue;
                    }
                    self.settle(child, v)?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Shared body-checking logic for `{ |...| ... }`, shorthand `{ $0 ... }` / `{ ... }` closures, and inline `fn(...)`.
    /// When `yield_last` is false (multi-statement inline `fn(...) { ... }` block), explicit `return` is required for
    /// non-unit return types (Option 4A).
    fn finish_callable_body(
        &mut self,
        owner: NodeId,
        tys: SmallVec<[TypeId; 4]>,
        written: Option<TypeId>,
        given: Option<TypeId>,
        body: NodeId,
        yield_last: bool,
    ) -> Visit {
        let given_concrete = given.filter(|&r| r != self.s.types.deferred());
        let known_ret = written
            .or(given_concrete)
            .or_else(|| self.walk.closure_ret.get(&owner).copied());

        if let Some(r) = known_ret {
            self.walk.closure_ret.insert(owner, r);
            if let Some(returns) = self.walk.owner_returns.get(&owner)
                && returns
                    .iter()
                    .any(|&ret| matches!(self.side.state(ret), NodeState::Deferred | NodeState::Unvisited))
            {
                return Visit::Blocked;
            }
            if yield_last {
                let value = match self.branch_value(body) {
                    Ok(v) => v,
                    Err(v) => return v,
                };
                let tail = if self.tree.kind(body) == K::Block {
                    self.tree.nodes(body).last().unwrap_or(body)
                } else {
                    body
                };
                match value {
                    Some(Val::Typed(t)) if t == self.never() => {}
                    Some(v) => {
                        if let Err(v) = self.fit(tail, v, r) {
                            return v;
                        }
                    }
                    None => {
                        if r != self.unit() && r != self.s.types.error() {
                            let expected = self.ty_name(r);
                            return self.report(body, Problem::Mismatch { expected, found: "no value".into() });
                        }
                    }
                }
            } else {
                // Multi-statement `fn(...) { ... }` block: does not implicitly yield its last expression.
                if let Err(v) = self.settle_block_statements(body, true) {
                    return v;
                }
                if r != self.unit() && r != self.s.types.error() {
                    let ends_never = self
                        .tree
                        .nodes(body)
                        .last()
                        .is_some_and(|last| self.side.ty(last) == Some(self.never()));
                    if !ends_never {
                        let expected = self.ty_name(r);
                        let help = "multi-statement `fn` blocks require an explicit `return`; write `return ...`, use `fn(...) = ...`, or use a `{ |...| ... }` closure";
                        return self.report(
                            body,
                            Problem::Mismatch { expected, found: "no value".into() }.help(help),
                        );
                    }
                }
            }
            return Visit::Done(self.intern_closure_type(owner, tys, r));
        }

        // No written or expected return type yet: synthesize from `return` statements and/or trailing expression.
        let returns: SmallVec<[NodeId; 2]> =
            self.walk.owner_returns.get(&owner).cloned().unwrap_or_default();
        let mut ret_vals: SmallVec<[(NodeId, Option<Val>); 4]> = SmallVec::new();
        for &r_node in &returns {
            let (_, v_node) = self.tree.return_parts(r_node);
            if self.tree.kind(v_node) == K::None {
                ret_vals.push((r_node, None));
            } else {
                match self.value(v_node) {
                    Ok(v) => ret_vals.push((v_node, Some(v))),
                    Err(v) => return v,
                }
            }
        }
        if yield_last {
            match self.branch_value(body) {
                Ok(Some(Val::Typed(t))) if t == self.never() => {}
                Ok(Some(v)) => {
                    let tail = if self.tree.kind(body) == K::Block {
                        self.tree.nodes(body).last().unwrap_or(body)
                    } else {
                        body
                    };
                    ret_vals.push((tail, Some(v)));
                }
                Ok(None) => {
                    if !ret_vals.is_empty() {
                        ret_vals.push((body, None));
                    }
                }
                Err(Visit::Blocked) if !ret_vals.is_empty() => {
                    // Break cycle when `body` waits on an `if`/`match` that waits on an owned `return`.
                    let r = match self.synthesize_return_type(&ret_vals) {
                        Ok(r) => r,
                        Err(v) => return v,
                    };
                    self.walk.closure_ret.insert(owner, r);
                    return Visit::Blocked;
                }
                Err(v) => return v,
            }
        } else if let Err(v) = self.settle_block_statements(body, true) {
            return v;
        }

        // If no written or expected return type has arrived yet, and the body returns only soft values that
        // require an expected type (e.g. `.a`, `.b(x)`, `.{ ... }`, `if c { .a } else { .b }`), keep this
        // callable `Soft` so an enclosing call / variable / return site can push its expected return type.
        if given.is_none() && self.returns_need_expected_type(&ret_vals) {
            return Visit::Soft;
        }

        let r = if ret_vals.is_empty() {
            self.unit()
        } else {
            match self.synthesize_return_type(&ret_vals) {
                Ok(r) => r,
                Err(v) => return v,
            }
        };
        self.walk.closure_ret.insert(owner, r);
        if !returns.is_empty() {
            return Visit::Blocked;
        }
        if yield_last && let Some(&(tail, Some(v))) = ret_vals.last() {
            if !matches!(v, Val::Typed(_))
                && let Err(v) = self.fit(tail, v, r)
            {
                return v;
            }
        }
        Visit::Done(self.intern_closure_type(owner, tys, r))
    }

    /// True when `ret_vals` has no concrete (`Val::Typed`, non-never) return value and at least one soft value
    /// that cannot settle on its own without an expected type (`.a`, `.b(x)`, `.{ ... }`, soft `if`/`match`, etc.).
    fn returns_need_expected_type(&mut self, ret_vals: &[(NodeId, Option<Val>)]) -> bool {
        let never = self.never();
        let mut needs = false;
        for &(_, v) in ret_vals {
            match v {
                Some(Val::Typed(t)) if t == never => {}
                Some(Val::Typed(_)) | None => return false,
                Some(Val::Member(_) | Val::Variant(_) | Val::Struct(_) | Val::KeyPath(_)) => {
                    needs = true;
                }
                Some(Val::Branch(br)) => {
                    let bodies = self.branch_bodies(br);
                    let mut branch_has_typed = false;
                    let mut branch_needs = false;
                    for b in bodies {
                        match self.branch_value(b) {
                            Ok(Some(Val::Typed(t))) if t == never => {}
                            Ok(Some(Val::Typed(_))) | Ok(None) => {
                                branch_has_typed = true;
                                break;
                            }
                            Ok(Some(Val::Member(_) | Val::Variant(_) | Val::Struct(_) | Val::KeyPath(_))) => {
                                branch_needs = true;
                            }
                            _ => {}
                        }
                    }
                    if branch_has_typed {
                        return false;
                    }
                    if branch_needs {
                        needs = true;
                    }
                }
                Some(_) => {}
            }
        }
        needs
    }

    /// True when all parameter types of `inner` (`K::Fn` or `K::Closure`) are already concrete (`Done`),
    /// meaning it is only `Soft` because its return expression needs an expected return type.
    fn callable_params_known(&self, inner: NodeId) -> bool {
        let t = self.tree;
        match t.kind(inner) {
            K::Fn => t
                .nodes(t.child(inner, 1))
                .filter(|&p| matches!(t.kind(p), K::Param | K::VariadicParam))
                .all(|p| self.side.state(p) == NodeState::Done),
            K::Closure => {
                let params = t.child(inner, 1);
                if t.kind(params) == K::None {
                    self.walk
                        .shorthand_blocks
                        .get(&inner)
                        .map_or(true, |sc| sc.params.is_some())
                } else {
                    t.nodes(params).all(|p| self.side.state(p) == NodeState::Done)
                }
            }
            _ => false,
        }
    }

    /// Explicit capture item `[move x, in y, &z, inout z, n = expr]` inside `{ [...] ... }`.
    pub(super) fn capture_item(&mut self, n: NodeId) -> Visit {
        let t = self.tree;
        let (mode_node, name_node, init_node) = t.children3(n);
        if t.kind(init_node) != K::None {
            if t.kind(mode_node) != K::None {
                return self.report(
                    mode_node,
                    Problem::ClosureCaptureNotAllowed(
                        "a capture initializer (`name = expr`) cannot also have a capture mode".into(),
                    )
                    .help("remove the mode prefix, or capture a variable directly (`move x`, `&x`, `in x`)"),
                );
            }
            let val = match self.value(init_node) {
                Ok(v) => v,
                Err(v) => return v,
            };
            let ty = match self.settle(init_node, val) {
                Ok(ty) => ty,
                Err(v) => return v,
            };
            return Visit::Done(ty);
        }
        let val = match self.value(name_node) {
            Ok(v) => v,
            Err(v) => return v,
        };
        let ty = match self.settle(name_node, val) {
            Ok(ty) => ty,
            Err(v) => return v,
        };
        if t.kind(mode_node) != K::None
            && let Some(tok) = t.token(mode_node)
        {
            let txt = self.tokens.get_token_text(tok);
            if txt == "inout" || txt == "&" {
                if let Err(v) = self.place(name_node) {
                    return v;
                }
            } else if txt == "move" {
                if let Err(v) = self.check_not_pinned_move(name_node, ty) {
                    return v;
                }
            } else if txt == "out" {
                return self.report(
                    mode_node,
                    Problem::ClosureCaptureNotAllowed("`out` is not a valid closure capture mode".into())
                        .help("use `move`, `in`, `inout`, or `&` in a capture list"),
                );
            }
        }
        Visit::Done(ty)
    }

    /// `{ [captures] |a: A| -> R body }` or `{ [captures] $0 ... }`: a function of its parameters' types giving its
    /// body's value (its result's type when written). A parameter with no type (or shorthand `$0`) makes it soft:
    /// its reader's function type gives them, and the body is checked once they have them.
    pub(super) fn closure(&mut self, n: NodeId) -> Visit {
        let t = self.tree;
        let (_captures, params, result_node, body) = t.children4(n);
        let given = self.walk.finished.iter().find(|(c, _)| *c == n).map(|&(_, r)| r);
        let mut tys = SmallVec::<[TypeId; 4]>::new();
        if t.kind(params) == K::None {
            if let Some(sc) = self.walk.shorthand_blocks.get(&n) {
                if sc.poisoned {
                    return Visit::Error;
                }
                let Some(seeded) = sc.params.clone() else {
                    return if given.is_none() { Visit::Soft } else { Visit::Blocked };
                };
                tys = seeded;
            }
            // Otherwise: 0-parameter closure with explicit capture list (e.g. `{ [] 42 }` or `{ [move x] work(x) }`).
        } else {
            for p in t.nodes(params) {
                match self.side.state(p) {
                    NodeState::Done => tys.push(self.side.ty(p).expect("a parameter's type")),
                    NodeState::Soft if given.is_none() => return Visit::Soft,
                    NodeState::Soft | NodeState::Deferred | NodeState::Unvisited => return Visit::Blocked,
                    _ => return Visit::Error,
                }
            }
        }
        let written = if t.kind(result_node) == K::None {
            None
        } else {
            match self.fold_type(result_node) {
                Ok(r) => Some(r),
                Err(v) => return v,
            }
        };
        if let Err(v) = self.settle_block_statements(body, false) {
            return v;
        }
        self.finish_callable_body(n, tys, written, given, body, true)
    }

    /// Inline anonymous `fn(p) = expr`, `fn(x: i32) -> i32 = x + 1`, `fn(x: i32) -> i32 { return x + 1 }`,
    /// or type-level `fn(i32) -> i32` (no body).
    pub(super) fn inline_fn(&mut self, n: NodeId) -> Visit {
        let t = self.tree;
        let body_node = t.child(n, 4);
        if t.kind(body_node) == K::None {
            return Visit::Done(self.s.types.type_type());
        }
        let params = t.child(n, 1);
        let result_node = t.child(n, 2);
        let given = self.walk.finished.iter().find(|(c, _)| *c == n).map(|&(_, r)| r);
        let mut tys = SmallVec::<[TypeId; 4]>::new();
        for p in t.nodes(params) {
            if !matches!(t.kind(p), K::Param | K::VariadicParam) {
                continue;
            }
            match self.side.state(p) {
                NodeState::Done => tys.push(self.side.ty(p).expect("a parameter's type")),
                NodeState::Soft if given.is_none() => return Visit::Soft,
                NodeState::Soft | NodeState::Deferred | NodeState::Unvisited => return Visit::Blocked,
                _ => return Visit::Error,
            }
        }
        let written = if t.kind(result_node) == K::None {
            None
        } else {
            match self.fold_type(result_node) {
                Ok(r) => Some(r),
                Err(v) => return v,
            }
        };
        match t.kind(body_node) {
            K::ExprBody => {
                let expr = t.child(body_node, 0);
                self.finish_callable_body(n, tys, written, given, expr, true)
            }
            K::Block => self.finish_callable_body(n, tys, written, given, body_node, false),
            _ => self.unchecked(n, "a local function body"),
        }
    }

    /// `K::Block`: either a shorthand positional closure `{ $0 + 1 }`, a plain value block `{ ... }` (0-arg closure or
    /// eager block expression), or a structural body block (statement-boundary wall).
    pub(super) fn block(&mut self, n: NodeId) -> Visit {
        // A computed expression whose root is a block (`#run { ...; val }` or `X :: { ...; val }`)
        // evaluates to its tail expression rather than `()` or a 0-arg closure.
        let is_computed_root = n.index() == self.walk.end
            && (self.s.entities.is_computed(self.me)
                || self.instance.as_ref().is_some_and(|of| of.run.is_some()));
        if is_computed_root {
            if let Err(v) = self.settle_block_statements(n, false) {
                return v;
            }
            return match self.settle_block(n) {
                Ok(ty) => Visit::Done(ty),
                Err(v) => v,
            };
        }
        if let Some(sc) = self.walk.shorthand_blocks.get(&n) {
            if sc.poisoned {
                return Visit::Error;
            }
            let given = self.walk.finished.iter().find(|(c, _)| *c == n).map(|&(_, r)| r);
            let Some(params) = sc.params.clone() else {
                return if given.is_none() { Visit::Soft } else { Visit::Blocked };
            };
            if let Err(v) = self.settle_block_statements(n, false) {
                return v;
            }
            return self.finish_callable_body(n, params, None, given, n, true);
        }
        if self.walk.value_blocks.contains(&n) {
            if let Err(v) = self.settle_block_statements(n, false) {
                return v;
            }
            let given = self.walk.finished.iter().find(|(c, _)| *c == n).map(|&(_, r)| r);
            if given.is_some() {
                return self.finish_callable_body(n, SmallVec::new(), None, given, n, true);
            }
            return Visit::Soft;
        }
        // Structural block: statement-boundary wall settles non-last soft statements (and last on the root body).
        if let Err(v) = self.settle_block_statements(n, n.index() == self.walk.end) {
            return v;
        }
        Visit::Done(self.unit())
    }

    /// `move { ... }` or `move { |x| ... }`: delegates to its inner closure or shorthand/0-arg block.
    pub(super) fn move_closure(&mut self, n: NodeId) -> Visit {
        let inner = self.tree.child(n, 0);
        match self.side.state(inner) {
            NodeState::Done => Visit::Done(self.side.ty(inner).expect("a closure's type")),
            NodeState::Soft => Visit::Soft,
            NodeState::Deferred | NodeState::Unvisited => Visit::Blocked,
            _ => Visit::Error,
        }
    }

    /// Lifts curried placeholder argument(s) of `n` (`f(g(_))`, `a(b(c(_)))`, `add(g(_), h(_))`,
    /// `f(_ + 1)`) so `n` itself becomes the composed curried closure `{ |x, ...| f(g(x), ...) }`.
    pub(super) fn lift_curried_call(&mut self, n: NodeId, curried_args: &[NodeId]) -> Visit {
        let mut combined_params = SmallVec::<[TypeId; 4]>::new();
        let mut all_params_known = true;
        let mut total_arity = 0usize;

        for &arg in curried_args {
            let mut holes: SmallVec<[(NodeId, usize); 4]> = self
                .walk
                .pos_owners
                .iter()
                .filter_map(|(&h, &owner)| match owner {
                    PosOwner::Block { owner: o, index } if o == arg => Some((h, index)),
                    _ => None,
                })
                .collect();
            holes.sort_by_key(|&(_, idx)| idx);

            let known = self
                .walk
                .shorthand_blocks
                .get(&arg)
                .and_then(|sc| sc.params.clone())
                .filter(|tys| tys.len() == holes.len());
            let arg_tys = if let Some(ref tys) = known {
                combined_params.extend_from_slice(tys);
                Some(tys.as_slice())
            } else {
                all_params_known = false;
                None
            };

            for (hole_pos, (h, _)) in holes.into_iter().enumerate() {
                let new_idx = total_arity;
                total_arity += 1;
                self.walk.pos_owners.insert(h, PosOwner::Block { owner: n, index: new_idx });
                self.side.set_hole_index(h, new_idx as u16);
                if let Some(tys) = arg_tys {
                    self.side.set(h, NodeState::Done, Some(tys[hole_pos]));
                } else {
                    self.side.set(h, NodeState::Unvisited, None);
                }
            }

            self.walk.curried_exprs.remove(&arg);
            self.walk.shorthand_blocks.remove(&arg);
            self.walk.partial_calls.remove(&arg);
            self.walk.closure_ret.remove(&arg);
            self.side.remove_curried_body(arg);
            self.side.remove_partial_call(arg);
        }

        if total_arity == 0 {
            return Visit::Error;
        }

        if !all_params_known {
            for &arg in curried_args {
                self.side.set(arg, NodeState::Deferred, None);
                if !self.walk.deferred.contains(&arg) {
                    self.walk.deferred.push(arg);
                }
            }
            self.walk.curried_exprs.insert(n);
            self.walk.shorthand_blocks.insert(
                n,
                super::ShorthandClosure { min_arity: total_arity, params: None, poisoned: false },
            );
            return Visit::Soft;
        }

        self.walk.curried_exprs.insert(n);
        self.walk.shorthand_blocks.insert(
            n,
            super::ShorthandClosure {
                min_arity: total_arity,
                params: Some(combined_params),
                poisoned: false,
            },
        );
        for &arg in curried_args {
            self.side.set(arg, NodeState::Unvisited, None);
            match self.visit_expr_kind(arg) {
                Visit::Done(ty) => self.side.set(arg, NodeState::Done, Some(ty)),
                Visit::Soft => self.side.set(arg, NodeState::Soft, None),
                v @ (Visit::Wait(_) | Visit::Blocked) => {
                    self.side.set(arg, NodeState::Deferred, None);
                    if !self.walk.deferred.contains(&arg) {
                        self.walk.deferred.push(arg);
                    }
                    return v;
                }
                Visit::Error => {
                    self.side.set(arg, NodeState::Poison, None);
                    return Visit::Error;
                }
            }
        }
        self.visit_curried_expr(n)
    }

    /// Typechecks a curried placeholder expression (`_ > 0`, `_ * 2 + 1`, `add(1, _)`, `_.len()`):
    /// remains `Visit::Soft` (`Val::Closure`) until its parameter types are seeded by the reader,
    /// then checks its inner expression normally and returns `fn(params...) -> body_ty`.
    /// Partial-application calls (`f(1, _)`, `f(_, a, ..)`, `f(a, .., b = 4)`) with a concrete callee
    /// resolve immediately without needing an expected function type.
    pub(super) fn visit_curried_expr(&mut self, n: NodeId) -> Visit {
        if self.walk.partial_calls.contains(&n) && self.tree.kind(n) == K::Call {
            if let Some(v) = self.try_type_hole_call(n, true) {
                return v;
            }
            if let Some(v) = self.try_resolve_partial_call(n) {
                return v;
            }
        }
        let Some(sc) = self.walk.shorthand_blocks.get(&n) else {
            return self.visit_expr_kind(n);
        };
        if sc.poisoned {
            return Visit::Error;
        }
        let Some(tys) = sc.params.clone() else {
            return Visit::Soft;
        };
        let given = self
            .walk
            .closure_ret
            .get(&n)
            .copied()
            .filter(|&r| r != self.s.types.deferred());
        match self.visit_expr_kind(n) {
            Visit::Done(body_ty) => {
                let final_ret = if let Some(expected) = given {
                    if let Err(v) = self.fit(n, Val::Typed(body_ty), expected) {
                        return v;
                    }
                    expected
                } else {
                    body_ty
                };
                self.side.set_curried_body(n, final_ret);
                Visit::Done(self.intern_closure_type(n, tys, final_ret))
            }
            Visit::Soft => {
                let inner_val = match self.tree.kind(n) {
                    K::Tuple => Val::Tuple(n),
                    K::Array => Val::Array(n),
                    K::Dict => Val::Dict(n),
                    K::Paren => match self.value(self.tree.child(n, 0)) {
                        Ok(v) => v,
                        Err(v) => return v,
                    },
                    K::Call | K::Binary | K::Prefix | K::Postfix if self.walk.deferred_calls.contains_key(&n) => {
                        Val::DeferredCall(n)
                    }
                    K::Call if self.tree.kind(self.tree.child(n, 0)) == K::ImplicitMember => Val::Variant(n),
                    _ => return Visit::Soft,
                };
                let body_ty = if let Some(expected) = given {
                    if let Err(v) = self.fit(n, inner_val, expected) {
                        return v;
                    }
                    expected
                } else {
                    match self.settle(n, inner_val) {
                        Ok(t) => t,
                        Err(v) => return v,
                    }
                };
                self.side.set_curried_body(n, body_ty);
                Visit::Done(self.intern_closure_type(n, tys, body_ty))
            }
            other => other,
        }
    }

    /// Checks whether a `K::Call` containing `_` (`K::Hole`) arguments (and no `..`) is a call with
    /// inferred comptime type-argument holes (e.g. `zeroed(_)`, `cast(_, x)`) rather than a partial-application
    /// closure. When `require_all_candidates` is true (unconstrained expression position), every matching
    /// candidate must take a comptime `type` parameter at each `_` position; when false (disambiguated by a
    /// non-function expected type in `finish_closure`), any matching candidate suffices.
    fn try_type_hole_call(&mut self, call: NodeId, require_all_candidates: bool) -> Option<Visit> {
        let t = self.tree;
        let callee = t.child(call, 0);
        let raw_args: SmallVec<[NodeId; 6]> = t.nodes(call).skip(1).collect();
        if raw_args.iter().any(|&a| t.kind(a) == K::Rest) {
            return None;
        }
        let mut hole_nodes = SmallVec::<[NodeId; 2]>::new();
        let mut hole_pos = SmallVec::<[usize; 2]>::new();
        let mut hole_named = SmallVec::<[dark_lang_common::value_store::IdentifierId; 2]>::new();
        for (idx, &a) in raw_args.iter().enumerate() {
            match t.kind(a) {
                K::Hole => {
                    hole_nodes.push(a);
                    hole_pos.push(idx);
                }
                K::NamedArg if t.kind(t.child(a, 1)) == K::Hole => {
                    let name_node = t.child(a, 0);
                    let tok = t.token(name_node)?;
                    hole_nodes.push(t.child(a, 1));
                    hole_named.push(self.tokens.get_identifier(tok));
                }
                _ => {}
            }
        }
        if hole_nodes.is_empty() {
            return None;
        }

        let candidates: SmallVec<[EntityId; 4]> = match t.kind(callee) {
            K::Name => {
                let at = t.token(callee)?;
                let id = self.tokens.get_identifier(at);
                if t.local(id, callee).is_some() {
                    return None;
                }
                if let Some(hit) = self.caches.lookups.get(&(self.walk.file, id)) {
                    hit.iter().copied().collect()
                } else {
                    match self.lookup_module(id) {
                        Lookup::Found(ids) => ids.into_iter().collect(),
                        Lookup::Wait(file) => return Some(Visit::Wait(self.declared_key(file))),
                        _ => return None,
                    }
                }
            }
            K::Member => {
                let Some(ids) = self.module_member_candidates(callee) else {
                    return None;
                };
                match ids {
                    Ok(ids) => ids,
                    Err(v) => return Some(v),
                }
            }
            _ => return None,
        };
        if candidates.is_empty() {
            return None;
        }

        let type_ty = self.s.types.type_type();
        let mut matched_any = false;
        for &f in &candidates {
            if !matches!(self.s.entities.get(f).kind, EntityKind::Function(_)) {
                if require_all_candidates {
                    return None;
                }
                continue;
            }
            let h = match self.header(f) {
                Ok(Header::Function(h)) => h,
                Ok(_) => {
                    if require_all_candidates {
                        return None;
                    }
                    continue;
                }
                Err(v) => return Some(v),
            };
            let pos_ok = hole_pos.iter().all(|&i| {
                h.params
                    .get(i)
                    .is_some_and(|p| p.kind != ParamKind::Run && p.ty == type_ty)
            });
            let named_ok = hole_named.iter().all(|&id| {
                h.params
                    .iter()
                    .any(|p| p.name == id && p.kind != ParamKind::Run && p.ty == type_ty)
            });
            if pos_ok && named_ok {
                matched_any = true;
            } else if require_all_candidates {
                return None;
            }
        }
        if !matched_any {
            return None;
        }

        self.walk.partial_calls.remove(&call);
        self.walk.shorthand_blocks.remove(&call);
        self.walk.curried_exprs.remove(&call);
        self.walk.deferred.retain(|d| !hole_nodes.contains(d));
        for h in hole_nodes {
            self.walk.pos_owners.remove(&h);
            self.side.set(h, NodeState::Done, Some(type_ty));
        }
        Some(self.call(call))
    }

    fn module_member_candidates(&mut self, member: NodeId) -> Option<Result<SmallVec<[EntityId; 4]>, Visit>> {
        let t = self.tree;
        let (base, field) = (t.child(member, 0), t.child(member, 1));
        let tok = t.token(field)?;
        let name = self.tokens.get_identifier(tok);
        let module = match self.resolve_module_path(base) {
            Ok(Some(m)) => m,
            Ok(None) => return None,
            Err(v) => return Some(Err(v)),
        };
        match crate::names::scope::offered(&self.s.sources, &self.s.entities, module, name, self.walk.file) {
            crate::names::scope::Offered::Found(ids) => Some(Ok(ids.into_iter().collect())),
            crate::names::scope::Offered::Wait(w) => Some(Err(Visit::Wait(self.declared_key(w)))),
            _ => None,
        }
    }

    /// Resolves a partial-application call (`f(1, _)`, `f(_, a, ..)`, `f(a, .., b = 4)`, `f(a = _, .., _)`,
    /// `obj.m(1, ..)`, `fn_val(1, ..)`) when the callee has a concrete signature.
    /// Returns `None` when the callee is generic or overloaded and there is no `..`, falling back to
    /// bidirectional inference once expected parameter types arrive.
    fn try_resolve_partial_call(&mut self, call: NodeId) -> Option<Visit> {
        use dark_lang_common::value_store::IdentifierId;

        #[derive(Clone, Copy)]
        struct ParamSpec {
            name: Option<IdentifierId>,
            ty: TypeId,
            mode: Mode,
            has_default: bool,
            orig_index: u16,
        }

        let t = self.tree;
        let callee = t.child(call, 0);
        let raw_args: SmallVec<[NodeId; 6]> = t.nodes(call).skip(1).collect();
        let rest_count = raw_args.iter().filter(|&&a| t.kind(a) == K::Rest).count();
        let has_rest = rest_count > 0;

        if rest_count > 1 {
            let second_rest = raw_args.iter().copied().filter(|&a| t.kind(a) == K::Rest).nth(1).unwrap();
            return Some(self.report(
                second_rest,
                Problem::Arguments("at most one `..` placeholder is allowed in a partial application".into()),
            ));
        }
        if raw_args.iter().any(|&a| matches!(t.kind(a), K::Spread | K::ArgSplice)) {
            return if has_rest {
                Some(self.report(
                    call,
                    Problem::Arguments("cannot combine `..` partial application with spread or splice arguments".into()),
                ))
            } else {
                None
            };
        }

        let mut target_entity: Option<EntityId> = None;
        let mut receiver: Option<NodeId> = None;
        let mut params = SmallVec::<[ParamSpec; 6]>::new();
        let result_ty: TypeId;

        match t.kind(callee) {
            K::Name => {
                let at = t.token(callee)?;
                let id = self.tokens.get_identifier(at);
                if t.local(id, callee).is_some() {
                    let ty = match self.value(callee) {
                        Ok(Val::Typed(ty)) => ty,
                        Ok(_) => return Some(self.unchecked(call, "a call of a literal")),
                        Err(v) => return Some(v),
                    };
                    let eff_ty = match self.s.types.get(ty) {
                        Type::Param { owner, index } if *owner == self.me => self
                            .header
                            .params
                            .get(*index as usize)
                            .and_then(|p| p.some_fn)
                            .unwrap_or(ty),
                        _ => ty,
                    };
                    let (fn_params, res) = match self.s.types.get(eff_ty) {
                        Type::Fn { params, result, .. } | Type::SomeFn { params, result, .. } => {
                            (params.to_vec(), *result)
                        }
                        Type::Param { .. } | Type::Dependent { .. } if !has_rest => return None,
                        _ if eff_ty == self.s.types.deferred() && !has_rest => return None,
                        _ if ty == self.s.types.error() => return Some(Visit::Error),
                        _ => {
                            let found = self.ty_name(ty);
                            return Some(self.report(callee, Problem::NotCallable(found)));
                        }
                    };
                    for (i, pty) in fn_params.into_iter().enumerate() {
                        params.push(ParamSpec {
                            name: None,
                            ty: pty,
                            mode: Mode::Default,
                            has_default: false,
                            orig_index: i as u16,
                        });
                    }
                    result_ty = res;
                } else {
                    let f = if let Some(hit) = self.caches.lookups.get(&(self.walk.file, id)) {
                        if hit.len() == 1 {
                            hit[0]
                        } else if has_rest {
                            return Some(self.report(
                                call,
                                Problem::Arguments("partial application with `..` cannot resolve an overloaded function".into()),
                            ));
                        } else {
                            return None;
                        }
                    } else {
                        match self.lookup_module(id) {
                            Lookup::Found(ids) if ids.len() == 1 => ids[0],
                            Lookup::Found(_) => {
                                return if has_rest {
                                    Some(self.report(
                                        call,
                                        Problem::Arguments("partial application with `..` cannot resolve an overloaded function".into()),
                                    ))
                                } else {
                                    None
                                };
                            }
                            Lookup::Wait(file) => return Some(Visit::Wait(self.declared_key(file))),
                            Lookup::Ambiguous(_) => {
                                let name = self.text(callee);
                                return Some(self.report(callee, Problem::Fold(FoldProblem::AmbiguousName { name })));
                            }
                            Lookup::Missing => {
                                let suggestion = self.suggest_module(id);
                                let name = self.text(callee);
                                return Some(self.report(callee, Problem::Fold(FoldProblem::UnknownName { name, suggestion })));
                            }
                        }
                    };
                    if !matches!(self.s.entities.get(f).kind, EntityKind::Function(_)) {
                        return if has_rest {
                            let name = self.text(callee);
                            Some(self.report(callee, Problem::NotCallable(name)))
                        } else {
                            None
                        };
                    }
                    let h = match self.header(f) {
                        Ok(Header::Function(h)) => h,
                        Ok(_) => return Some(Visit::Error),
                        Err(v) => return Some(v),
                    };
                    if h.has_generic_params || h.has_variadic() || (h.has_code_params && h.returns_code) {
                        return if has_rest {
                            Some(self.report(
                                call,
                                Problem::Arguments("partial application with `..` requires a non-generic, non-variadic function".into()),
                            ))
                        } else {
                            None
                        };
                    }
                    for (i, p) in h.params.iter().enumerate() {
                        params.push(ParamSpec {
                            name: Some(p.name),
                            ty: p.ty,
                            mode: p.mode,
                            has_default: p.default.is_some() || p.default_val.is_some(),
                            orig_index: i as u16,
                        });
                    }
                    target_entity = Some(f);
                    result_ty = h.result.unwrap_or_else(|| self.unit());
                }
            }
            K::Member => {
                let (base, field) = t.children2(callee);
                let field_tok = t.token(field)?;
                let name = self.tokens.get_identifier(field_tok);
                let base_ty = match self.value(base) {
                    Ok(Val::Typed(ty)) => ty,
                    Ok(v) => match self.settle(base, v) {
                        Ok(ty) => ty,
                        Err(v) => return Some(v),
                    },
                    Err(v) => return Some(v),
                };
                let (target_ty, has_recv) = if base_ty == self.s.types.type_type() {
                    match self.fold_type(base) {
                        Ok(ty) => (ty, false),
                        Err(v) => return Some(v),
                    }
                } else {
                    (base_ty, true)
                };
                let methods = match self.methods(target_ty, name) {
                    Ok(m) => m,
                    Err(v) => return Some(v),
                };
                if methods.len() != 1 || methods[0].inst.is_some() {
                    return if has_rest {
                        Some(self.report(
                            call,
                            Problem::Arguments("partial application with `..` requires a single non-generic method".into()),
                        ))
                    } else {
                        None
                    };
                }
                let f = methods[0].f;
                let h = match self.header(f) {
                    Ok(Header::Function(h)) => h,
                    Ok(_) => return Some(Visit::Error),
                    Err(v) => return Some(v),
                };
                if h.has_generic_params || h.has_variadic() || (has_recv && h.params.is_empty()) {
                    return if has_rest {
                        Some(self.report(
                            call,
                            Problem::Arguments("partial application with `..` requires a non-generic, non-variadic method".into()),
                        ))
                    } else {
                        None
                    };
                }
                let skip = usize::from(has_recv);
                if has_recv {
                    receiver = Some(base);
                }
                for (i, p) in h.params.iter().enumerate().skip(skip) {
                    params.push(ParamSpec {
                        name: Some(p.name),
                        ty: p.ty,
                        mode: p.mode,
                        has_default: p.default.is_some() || p.default_val.is_some(),
                        orig_index: i as u16,
                    });
                }
                target_entity = Some(f);
                result_ty = h.result.unwrap_or_else(|| self.unit());
            }
            _ => {
                let ty = match self.value(callee) {
                    Ok(Val::Typed(ty)) => ty,
                    Ok(_) => return Some(self.unchecked(call, "a call of a literal")),
                    Err(v) => return Some(v),
                };
                let eff_ty = match self.s.types.get(ty) {
                    Type::Param { owner, index } if *owner == self.me => self
                        .header
                        .params
                        .get(*index as usize)
                        .and_then(|p| p.some_fn)
                        .unwrap_or(ty),
                    _ => ty,
                };
                let (fn_params, res) = match self.s.types.get(eff_ty) {
                    Type::Fn { params, result, .. } | Type::SomeFn { params, result, .. } => {
                        (params.to_vec(), *result)
                    }
                    Type::Param { .. } | Type::Dependent { .. } if !has_rest => return None,
                    _ if eff_ty == self.s.types.deferred() && !has_rest => return None,
                    _ if ty == self.s.types.error() => return Some(Visit::Error),
                    _ => {
                        let found = self.ty_name(ty);
                        return Some(self.report(callee, Problem::NotCallable(found)));
                    }
                };
                for (i, pty) in fn_params.into_iter().enumerate() {
                    params.push(ParamSpec {
                        name: None,
                        ty: pty,
                        mode: Mode::Default,
                        has_default: false,
                        orig_index: i as u16,
                    });
                }
                result_ty = res;
            }
        }

        // Split call arguments into pre-`..` positional, post-`..` positional, and named, tracking syntactic order
        // of every placeholder (`_` or `..`) so closure parameter indices match left-to-right source order.
        #[derive(Clone, Copy)]
        enum ArgPiece {
            Expr { node: NodeId, val: Val },
            Hole { node: NodeId, order: u32 },
        }

        let mut pre_pos = SmallVec::<[ArgPiece; 4]>::new();
        let mut post_pos = SmallVec::<[ArgPiece; 4]>::new();
        let mut named = SmallVec::<[(NodeId, IdentifierId, ArgPiece); 4]>::new();
        let mut rest_order: Option<u32> = None;
        let mut seen_rest = false;
        let mut next_order: u32 = 0;

        for &a in &raw_args {
            match t.kind(a) {
                K::Rest => {
                    seen_rest = true;
                    rest_order = Some(next_order);
                    next_order += 1;
                }
                K::Hole => {
                    let piece = ArgPiece::Hole { node: a, order: next_order };
                    next_order += 1;
                    if seen_rest {
                        post_pos.push(piece);
                    } else {
                        pre_pos.push(piece);
                    }
                }
                K::NamedArg => {
                    if target_entity.is_none() {
                        return Some(self.unchecked(call, "a named argument to a function value"));
                    }
                    let name_node = t.child(a, 0);
                    let val_node = t.child(a, 1);
                    let Some(tok) = t.token(name_node) else { return Some(Visit::Error) };
                    let id = self.tokens.get_identifier(tok);
                    let piece = if t.kind(val_node) == K::Hole {
                        let p = ArgPiece::Hole { node: val_node, order: next_order };
                        next_order += 1;
                        p
                    } else {
                        match self.arg_value(a) {
                            Ok(val) => ArgPiece::Expr { node: val_node, val },
                            Err(v) => return Some(v),
                        }
                    };
                    named.push((name_node, id, piece));
                }
                _ => {
                    let val = match self.arg_value(a) {
                        Ok(val) => val,
                        Err(v) => return Some(v),
                    };
                    let piece = ArgPiece::Expr { node: a, val };
                    if seen_rest {
                        post_pos.push(piece);
                    } else {
                        pre_pos.push(piece);
                    }
                }
            }
        }

        // Map arguments to callee parameter slots:
        // 1. Named arguments bind their named slots first.
        // 2. Pre-`..` positional arguments fill unbound slots left-to-right.
        // 3. Post-`..` positional arguments fill unbound slots right-to-left.
        // 4. Remaining unbound slots become `..` parameters (when `has_rest`) or defaults.
        #[derive(Clone, Copy)]
        enum BoundSlot {
            Expr { node: NodeId, val: Val },
            Hole { node: NodeId, order: u32 },
            Rest { order: u32, slot_idx: usize },
            Default(u16),
        }

        let mut bound: SmallVec<[Option<BoundSlot>; 6]> = smallvec::smallvec![None; params.len()];

        // 1. Named arguments
        for &(name_node, id, piece) in &named {
            let Some(slot_idx) = params.iter().position(|p| p.name == Some(id)) else {
                let ids = self.s.stores.identifiers();
                let wrong = ids.get(id);
                let what = format!("no parameter `{wrong}`");
                let mut p = Problem::Arguments(what);
                if let Some(f) = target_entity {
                    p = p.help(self.signature_help(f));
                }
                if let Some(s) = suggest(wrong, params.iter().filter_map(|p| p.name.map(|n| ids.get(n)))) {
                    let at = t.token(name_node).expect("a name");
                    p = p.fixed(crate::report::replace(self.tokens, at, &s, format!("did you mean `{s}`?")));
                }
                return Some(self.report(name_node, p));
            };
            if bound[slot_idx].is_some() {
                let pname = self.s.stores.identifiers().get(id);
                return Some(self.report(
                    name_node,
                    Problem::Arguments(format!("parameter `{pname}` specified more than once")),
                ));
            }
            bound[slot_idx] = Some(match piece {
                ArgPiece::Expr { node, val } => BoundSlot::Expr { node, val },
                ArgPiece::Hole { node, order } => BoundSlot::Hole { node, order },
            });
        }

        // 2. Pre-`..` positional arguments left-to-right into unbound slots
        let mut cursor = 0usize;
        for &piece in &pre_pos {
            while cursor < bound.len() && bound[cursor].is_some() {
                cursor += 1;
            }
            if cursor >= bound.len() {
                let what = format!("at most {} argument(s)", params.len());
                let p = match target_entity {
                    Some(f) => Problem::Arguments(what).help(self.signature_help(f)),
                    None => Problem::Arguments(what),
                };
                return Some(self.report(call, p));
            }
            bound[cursor] = Some(match piece {
                ArgPiece::Expr { node, val } => BoundSlot::Expr { node, val },
                ArgPiece::Hole { node, order } => BoundSlot::Hole { node, order },
            });
            cursor += 1;
        }

        // 3. Post-`..` positional arguments right-to-left into unbound slots
        let mut rcursor = bound.len();
        for &piece in post_pos.iter().rev() {
            while rcursor > 0 && bound[rcursor - 1].is_some() {
                rcursor -= 1;
            }
            if rcursor == 0 {
                let what = format!("at most {} argument(s)", params.len());
                let p = match target_entity {
                    Some(f) => Problem::Arguments(what).help(self.signature_help(f)),
                    None => Problem::Arguments(what),
                };
                return Some(self.report(call, p));
            }
            rcursor -= 1;
            bound[rcursor] = Some(match piece {
                ArgPiece::Expr { node, val } => BoundSlot::Expr { node, val },
                ArgPiece::Hole { node, order } => BoundSlot::Hole { node, order },
            });
        }

        // 4. Fill remaining unbound slots from `..` or parameter defaults
        for (i, slot) in bound.iter_mut().enumerate() {
            if slot.is_some() {
                continue;
            }
            if let Some(order) = rest_order {
                *slot = Some(BoundSlot::Rest { order, slot_idx: i });
            } else if params[i].has_default {
                *slot = Some(BoundSlot::Default(params[i].orig_index));
            } else {
                let what = match params[i].name {
                    Some(id) => format!("an argument for `{}`", self.s.stores.identifiers().get(id)),
                    None => format!("{} argument(s)", params.len()),
                };
                let p = match target_entity {
                    Some(f) => Problem::Arguments(what).help(self.signature_help(f)),
                    None => Problem::Arguments(what),
                };
                return Some(self.report(call, p));
            }
        }

        // Fit every fixed expression argument against its target parameter type and mode.
        let mut failed = false;
        for (i, slot) in bound.iter().enumerate() {
            if let Some(BoundSlot::Expr { node, val }) = *slot {
                let p = params[i];
                match self.fit_call_arg_with_mode(node, val, p.ty, p.mode) {
                    Ok(()) => {
                        if let Err(v) = self.check_call_arg_mode(call, node, p.mode, p.ty, false) {
                            match v {
                                Visit::Wait(_) | Visit::Blocked => return Some(v),
                                _ => failed = true,
                            }
                        }
                    }
                    Err(v @ (Visit::Wait(_) | Visit::Blocked)) => return Some(v),
                    Err(_) => failed = true,
                }
            }
        }
        if failed {
            return Some(Visit::Error);
        }

        // Assign closure parameter indices `0, 1, ...` strictly in left-to-right syntactic order.
        let mut placeholders = SmallVec::<[(u32, usize, Option<NodeId>, TypeId); 6]>::new();
        for (slot_idx, slot) in bound.iter().enumerate() {
            match *slot {
                Some(BoundSlot::Hole { node, order }) => {
                    placeholders.push((order, slot_idx, Some(node), params[slot_idx].ty));
                }
                Some(BoundSlot::Rest { order, slot_idx: si }) => {
                    placeholders.push((order, si, None, params[si].ty));
                }
                _ => {}
            }
        }
        placeholders.sort_by_key(|&(order, slot_idx, _, _)| (order, slot_idx));

        let mut closure_param_tys = SmallVec::<[TypeId; 4]>::new();
        let mut slot_param_idx: SmallVec<[Option<u16>; 6]> = smallvec::smallvec![None; params.len()];
        for (p_idx, &(_, slot_idx, hole_node, pty)) in placeholders.iter().enumerate() {
            let idx = p_idx as u16;
            closure_param_tys.push(pty);
            slot_param_idx[slot_idx] = Some(idx);
            if let Some(h) = hole_node {
                self.side.set(h, NodeState::Done, Some(pty));
                self.side.set_hole_index(h, idx);
            }
        }

        let mut plan_slots = SmallVec::<[PartialSlot; 6]>::new();
        for (i, slot) in bound.iter().enumerate() {
            match slot.expect("every slot bound") {
                BoundSlot::Expr { node, .. } => plan_slots.push(PartialSlot::Expr(node)),
                BoundSlot::Hole { .. } | BoundSlot::Rest { .. } => {
                    let idx = slot_param_idx[i].expect("placeholder index");
                    plan_slots.push(PartialSlot::Param(idx, params[i].ty));
                }
                BoundSlot::Default(orig_idx) => plan_slots.push(PartialSlot::Default(orig_idx)),
            }
        }

        if let Some(f) = target_entity {
            if let Err(v) = self.check_callee(call, f) {
                return Some(v);
            }
            if t.kind(callee) == K::Name {
                self.side.resolve(callee, Resolution::Entity(f));
            }
            self.side.resolve(call, Resolution::Entity(f));
        }
        if let Some(sc) = self.walk.shorthand_blocks.get_mut(&call) {
            sc.min_arity = closure_param_tys.len();
            sc.params = Some(closure_param_tys.clone());
        }
        self.side.set_partial_call(
            call,
            PartialCallPlan {
                callee: target_entity,
                receiver,
                body_ty: result_ty,
                slots: plan_slots,
            },
        );
        self.side.set_curried_body(call, result_ty);
        Some(Visit::Done(self.intern_closure_type(call, closure_param_tys, result_ty)))
    }

    /// Unwraps `K::MoveClosure` and closure-wrapping `K::Labeled` (`work@{ |x| ... }`) to the inner closure/block.
    #[inline]
    pub(super) fn unwrap_closure(&self, mut c: NodeId) -> NodeId {
        loop {
            match self.tree.kind(c) {
                K::MoveClosure => c = self.tree.child(c, 0),
                K::Attributed => c = self.tree.child(c, 1),
                K::Labeled => {
                    let inner = self.tree.child(c, 1);
                    if matches!(self.tree.kind(inner), K::Closure | K::MoveClosure | K::Fn) {
                        c = inner;
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
        c
    }

    /// Whether a soft closure `c` (`K::Closure`, `K::Fn`, shorthand `K::Block`, or `K::MoveClosure`) can accept a
    /// `Type::Fn` with `param_count` parameters.
    pub(super) fn closure_arity_fits(&self, c: NodeId, param_count: usize) -> bool {
        let inner = self.unwrap_closure(c);
        match self.tree.kind(inner) {
            K::Closure => {
                let params = self.tree.child(inner, 1);
                if self.tree.kind(params) == K::None {
                    match self.walk.shorthand_blocks.get(&inner) {
                        Some(sc) => param_count >= sc.min_arity,
                        None => param_count == 0,
                    }
                } else {
                    self.tree.nodes(params).count() == param_count
                }
            }
            K::Fn => self
                .tree
                .nodes(self.tree.child(inner, 1))
                .filter(|&p| matches!(self.tree.kind(p), K::Param | K::VariadicParam))
                .count()
                == param_count,
            K::Block => match self.walk.shorthand_blocks.get(&inner) {
                Some(sc) => param_count >= sc.min_arity,
                None => param_count == 0,
            },
            _ if self.walk.curried_exprs.contains(&inner) => self
                .walk
                .shorthand_blocks
                .get(&inner)
                .is_some_and(|sc| param_count == sc.min_arity),
            _ => false,
        }
    }

    /// A soft closure given the function type `expected`: its parameters take their types, and it is checked again
    /// (its body, then itself) once they have them.
    pub(super) fn finish_closure(&mut self, at: NodeId, c: NodeId, expected: TypeId) -> Result<(), Visit> {
        let (params, result): (&'a [TypeId], TypeId) = match self.s.types.get(expected) {
            Type::Fn { params, result, .. } | Type::SomeFn { params, result, .. } => (params, *result),
            _ => {
                // Disambiguate `f(_)` when a non-function expected type is provided (e.g. `x: i32 = h(_)`
                // where `h` has an overload taking `$T: type`): treat `_` as an inferred type hole.
                if self.walk.partial_calls.contains(&c)
                    && self.tree.kind(c) == K::Call
                    && let Some(visit) = self.try_type_hole_call(c, false)
                {
                    return match visit {
                        Visit::Soft if self.walk.deferred_calls.contains_key(&c) => {
                            self.fit_deferred_call(at, c, expected)
                        }
                        Visit::Done(ty) => self.fit(at, Val::Typed(ty), expected),
                        Visit::Soft => Ok(()),
                        v @ (Visit::Wait(_) | Visit::Blocked | Visit::Error) => Err(v),
                    };
                }
                self.poison_closure(c);
                return self.emit_mismatch(at, expected, None, Some("a closure".into()), None);
            }
        };
        let inner = self.unwrap_closure(c);
        if matches!(self.s.types.get(expected), Type::SomeFn { .. }) {
            self.walk.closure_some_fn.insert(inner, expected);
        } else {
            if let Type::Fn { modes, .. } = *self.s.types.get(expected)
                && !modes.is_plain()
            {
                self.walk.closure_modes.insert(inner, modes);
            }
            if matches!(self.s.types.get(expected), Type::Fn { thin: true, .. }) {
                self.walk.closure_thin.insert(inner);
            }
            if matches!(self.s.types.get(expected), Type::Fn { once: true, .. }) {
                self.walk.closure_once.insert(inner);
            }
            if matches!(self.s.types.get(expected), Type::Fn { contextless: true, .. }) {
                self.walk.closure_contextless.insert(inner);
            }
        }
        match self.tree.kind(inner) {
            K::Closure => {
                let params_node = self.tree.child(inner, 1);
                if self.tree.kind(params_node) == K::None {
                    if let Some(sc) = self.walk.shorthand_blocks.get_mut(&inner) {
                        if params.len() < sc.min_arity {
                            let min_arity = sc.min_arity;
                            self.poison_closure(c);
                            let expected = self.ty_name(expected);
                            let found = format!("a closure of at least {min_arity} parameter(s)");
                            return self.problem(at, Problem::Mismatch { expected, found });
                        }
                        sc.params = Some(params.iter().copied().collect());
                    } else if !params.is_empty() {
                        self.poison_closure(c);
                        let expected = self.ty_name(expected);
                        return self.problem(
                            at,
                            Problem::Mismatch { expected, found: "a closure of 0 parameter(s)".into() },
                        );
                    }
                } else {
                    let mine: SmallVec<[NodeId; 4]> = self.tree.nodes(params_node).collect();
                    if mine.len() != params.len() {
                        self.poison_closure(c);
                        let expected = self.ty_name(expected);
                        let found = format!("a closure of {} parameter(s)", mine.len());
                        return self.problem(at, Problem::Mismatch { expected, found });
                    }
                    for (&p, &ty) in mine.iter().zip(params.iter()) {
                        match self.side.state(p) {
                            NodeState::Done if self.side.ty(p) != Some(ty) => {
                                let (expected, found) =
                                    (self.ty_name(ty), self.ty_name(self.side.ty(p).expect("a type")));
                                return self.problem(p, Problem::Mismatch { expected, found });
                            }
                            NodeState::Done => {}
                            _ => {
                                self.bind_pattern(self.tree.child(p, 0), ty)?;
                                self.side.set(p, NodeState::Done, Some(ty));
                            }
                        }
                    }
                }
            }
            K::Fn => {
                let mine: SmallVec<[NodeId; 4]> = self
                    .tree
                    .nodes(self.tree.child(inner, 1))
                    .filter(|&p| matches!(self.tree.kind(p), K::Param | K::VariadicParam))
                    .collect();
                if mine.len() != params.len() {
                    self.poison_closure(c);
                    let expected = self.ty_name(expected);
                    let found = format!("a function of {} parameter(s)", mine.len());
                    return self.problem(at, Problem::Mismatch { expected, found });
                }
                for (&p, &ty) in mine.iter().zip(params.iter()) {
                    match self.side.state(p) {
                        NodeState::Done if self.side.ty(p) != Some(ty) => {
                            let (expected, found) =
                                (self.ty_name(ty), self.ty_name(self.side.ty(p).expect("a type")));
                            return self.problem(p, Problem::Mismatch { expected, found });
                        }
                        NodeState::Done => {}
                        _ => {
                            self.side.set(p, NodeState::Done, Some(ty));
                        }
                    }
                }
            }
            K::Block => {
                if let Some(sc) = self.walk.shorthand_blocks.get_mut(&inner) {
                    if params.len() < sc.min_arity {
                        let min_arity = sc.min_arity;
                        self.poison_closure(c);
                        let expected = self.ty_name(expected);
                        let found = format!("a closure of at least {min_arity} parameter(s)");
                        return self.problem(at, Problem::Mismatch { expected, found });
                    }
                    sc.params = Some(params.iter().copied().collect());
                } else if !params.is_empty() {
                    self.poison_closure(c);
                    let expected = self.ty_name(expected);
                    return self.problem(
                        at,
                        Problem::Mismatch { expected, found: "a closure of 0 parameter(s)".into() },
                    );
                }
            }
            _ if self.walk.curried_exprs.contains(&inner) => {
                if let Some(sc) = self.walk.shorthand_blocks.get_mut(&inner) {
                    if params.len() != sc.min_arity {
                        let min_arity = sc.min_arity;
                        self.poison_closure(c);
                        let expected = self.ty_name(expected);
                        let found = format!("a curried expression of {min_arity} parameter(s)");
                        return self.problem(at, Problem::Mismatch { expected, found });
                    }
                    sc.params = Some(params.iter().copied().collect());
                }
            }
            _ => {
                let expected = self.ty_name(expected);
                return self.problem(at, Problem::Mismatch { expected, found: "a closure".into() });
            }
        }
        if result != self.s.types.deferred() {
            self.walk.closure_ret.insert(inner, result);
        }
        self.walk.finished.push((inner, result));
        // checked again once its body has run with its parameters' types
        self.side.set(inner, NodeState::Deferred, None);
        self.walk.deferred.push(inner);
        if c != inner {
            self.side.set(c, NodeState::Deferred, None);
            self.walk.deferred.push(c);
        }
        Ok(())
    }

    /// Seeds only the parameter types of a soft closure `c` (leaving its return type to be synthesized from its body),
    /// enabling left-to-right generic call inference (`apply(10i64, { $0 + 1 })`, `opt.map(fn(x) = x * 2)`).
    pub(super) fn seed_closure_params(&mut self, c: NodeId, params: &[TypeId]) -> Result<(), Visit> {
        let inner = self.unwrap_closure(c);
        match self.tree.kind(inner) {
            K::Closure => {
                let params_node = self.tree.child(inner, 1);
                if self.tree.kind(params_node) == K::None {
                    if let Some(sc) = self.walk.shorthand_blocks.get_mut(&inner) {
                        if params.len() < sc.min_arity {
                            return Ok(());
                        }
                        sc.params = Some(params.iter().copied().collect());
                    } else if !params.is_empty() {
                        return Ok(());
                    }
                } else {
                    let mine: SmallVec<[NodeId; 4]> = self.tree.nodes(params_node).collect();
                    if mine.len() != params.len() {
                        return Ok(());
                    }
                    for (&p, &ty) in mine.iter().zip(params.iter()) {
                        match self.side.state(p) {
                            NodeState::Done if self.side.ty(p) != Some(ty) => {
                                let (expected, found) =
                                    (self.ty_name(ty), self.ty_name(self.side.ty(p).expect("a type")));
                                return self.problem(p, Problem::Mismatch { expected, found });
                            }
                            NodeState::Done => {}
                            _ => {
                                self.bind_pattern(self.tree.child(p, 0), ty)?;
                                self.side.set(p, NodeState::Done, Some(ty));
                            }
                        }
                    }
                }
            }
            K::Fn => {
                let mine: SmallVec<[NodeId; 4]> = self
                    .tree
                    .nodes(self.tree.child(inner, 1))
                    .filter(|&p| matches!(self.tree.kind(p), K::Param | K::VariadicParam))
                    .collect();
                if mine.len() != params.len() {
                    return Ok(());
                }
                for (&p, &ty) in mine.iter().zip(params.iter()) {
                    match self.side.state(p) {
                        NodeState::Done if self.side.ty(p) != Some(ty) => {
                            let (expected, found) =
                                (self.ty_name(ty), self.ty_name(self.side.ty(p).expect("a type")));
                            return self.problem(p, Problem::Mismatch { expected, found });
                        }
                        NodeState::Done => {}
                        _ => {
                            self.side.set(p, NodeState::Done, Some(ty));
                        }
                    }
                }
            }
            K::Block => {
                if let Some(sc) = self.walk.shorthand_blocks.get_mut(&inner) {
                    if params.len() < sc.min_arity {
                        return Ok(());
                    }
                    sc.params = Some(params.iter().copied().collect());
                } else if !params.is_empty() {
                    return Ok(());
                }
            }
            _ if self.walk.curried_exprs.contains(&inner) => {
                if let Some(sc) = self.walk.shorthand_blocks.get_mut(&inner) {
                    if params.len() != sc.min_arity {
                        return Ok(());
                    }
                    sc.params = Some(params.iter().copied().collect());
                }
            }
            _ => return Ok(()),
        }
        self.walk.finished.push((inner, self.s.types.deferred()));
        self.side.set(inner, NodeState::Deferred, None);
        self.walk.deferred.push(inner);
        if c != inner {
            self.side.set(c, NodeState::Deferred, None);
            self.walk.deferred.push(c);
        }
        Ok(())
    }

    /// Settles an unconstrained soft `Val::Closure`: 0-arg `move { ... }` settles as `fn() -> R`;
    /// anything needing parameter types is poisoned and reported with `E287`.
    pub(super) fn settle_closure(&mut self, at: NodeId, c: NodeId) -> Result<TypeId, Visit> {
        let inner = self.unwrap_closure(c);
        if self.tree.kind(c) == K::MoveClosure
            && self.tree.kind(inner) == K::Block
            && !self.walk.shorthand_blocks.contains_key(&inner)
        {
            // Standalone 0-arg `move { ... }`: synthesize its return type as `fn() -> R`.
            if self.walk.owner_returns.contains_key(&inner) {
                self.seed_closure_params(c, &[])?;
                return Err(Visit::Blocked);
            }
            let result = match self.branch_value(inner)? {
                Some(v) => {
                    let tail = self.tree.nodes(inner).last().unwrap_or(inner);
                    self.settle(tail, v)?
                }
                None => self.unit(),
            };
            let fn_ty = self.intern_fn_type(SmallVec::new(), result);
            self.side.set(inner, NodeState::Done, Some(fn_ty));
            self.side.set(c, NodeState::Done, Some(fn_ty));
            return Ok(fn_ty);
        }
        if self.callable_params_known(inner) {
            self.walk.finished.push((inner, self.s.types.deferred()));
            self.side.set(inner, NodeState::Deferred, None);
            self.walk.deferred.push(inner);
            if c != inner {
                self.side.set(c, NodeState::Deferred, None);
                self.walk.deferred.push(c);
            }
            return Err(Visit::Blocked);
        }
        self.poison_closure(c);
        let help = "write their types: `{ |x: i32| x + 1 }`, or pass it where a function type is expected";
        self.problem(at, Problem::ClosureNeedsTypes.help(help))
    }

    /// Fast `&self` check for whether `ty` has a `fromBlock` extension method (i.e. implements `FromBlock`).
    pub(super) fn has_from_block_hook(&self, ty: TypeId) -> bool {
        let name = self.s.common.from_block;
        if let Some(hit) = self.caches.methods.get(&(self.walk.file, ty, name)) {
            return !hit.is_empty();
        }
        let s = self.s;
        let mut files = crate::names::scope::visible_modules(&s.sources, self.walk.file);
        if let Type::Nominal { entity, .. } = s.types.get(ty) {
            files.push(s.entities.get(*entity).file);
        }
        for f in files {
            let Some(scope) = s.sources.get(f).lookup_scope() else {
                continue;
            };
            if !scope.may_have_ext_member(name) {
                continue;
            }
            for (ext, members) in scope.extensions() {
                if !members.iter().any(|&(n, _)| n == name) {
                    continue;
                }
                if let Ok(Header::Extension { target, binders, .. }) = self.header(*ext) {
                    let mut binds: SmallVec<[Option<crate::comptime::value::CtValue>; 4]> =
                        SmallVec::from_elem(None, binders.len());
                    if crate::types::subst::unify(s, *target, ty, *ext, &mut binds) {
                        return true;
                    }
                } else {
                    return true;
                }
            }
        }
        false
    }

    /// Resolves `ty`'s `FromBlock.fromBlock(block: Code) -> Code` hook, if any.
    pub(super) fn from_block_hook(&mut self, ty: TypeId) -> Result<Option<crate::ids::EntityId>, Visit> {
        let hooks = self.methods(ty, self.s.common.from_block)?;
        for hook in hooks {
            let Header::Function(h) = self.header(hook.f)? else {
                continue;
            };
            if h.params.len() == 1
                && self.is_code_ty(h.params[0].ty)
                && h.result.is_some_and(|r| self.is_code_ty(r))
            {
                return Ok(Some(hook.f));
            }
        }
        Ok(None)
    }

    /// Fast candidate check for a plain `{ ... }` value block: fits 0-arg `Type::Fn` as a shorthand closure,
    /// any type implementing `FromBlock`, or checks its tail expression against any non-`Fn` type as an eager
    /// block expression.
    pub(super) fn block_fits(&self, b: NodeId, ty: TypeId) -> bool {
        let is_wrapper = matches!(self.tree.kind(b), K::Unsafe | K::Scoped);
        let inner_b = if is_wrapper { self.tree.contained(b) } else { b };
        if !is_wrapper {
            if let Type::Fn { params, .. } | Type::SomeFn { params, .. } = self.s.types.get(ty) {
                return params.is_empty();
            }
            if self.walk.active_from_block.is_none() && self.has_from_block_hook(ty) {
                return true;
            }
        }
        let Some(last) = self.tree.nodes(inner_b).last() else {
            return ty == self.unit() || ty == self.s.types.error();
        };
        if matches!(
            self.tree.kind(last),
            K::Discard | K::Var | K::Const | K::Assign | K::Use | K::UseSyntax | K::UseExport | K::Extend
        ) {
            return ty == self.unit() || ty == self.s.types.error();
        }
        if let Some(t) = self.side.ty(last) {
            return t == self.never() || self.fits(Val::Typed(t), ty);
        }
        match self.tree.kind(last) {
            K::Int => {
                if ty == self.s.types.deferred() || matches!(self.s.types.get(ty), Type::Param { .. }) {
                    return true;
                }
                self.tree
                    .token(last)
                    .and_then(|at| self.tokens.value_store.get_int(&self.tokens.get_int_literal(at)).to_i128())
                    .is_some_and(|v| self.literal_fits(v, ty) == Some(true))
            }
            K::Real => {
                ty == self.s.types.deferred()
                    || matches!(self.s.types.get(ty), Type::Float { .. } | Type::Param { .. } | Type::Error)
            }
            _ => true,
        }
    }

    /// Fits a plain `{ ... }` value block `b`: as a 0-arg shorthand closure when `expected` is `Type::Fn`,
    /// via `FromBlock.fromBlock(Code) -> Code` when `expected` implements `FromBlock`, or as an eager block
    /// expression otherwise.
    pub(super) fn fit_block(&mut self, at: NodeId, b: NodeId, expected: TypeId) -> Result<(), Visit> {
        if matches!(self.tree.kind(b), K::Unsafe | K::Scoped) {
            let inner = self.tree.contained(b);
            self.eager_block(inner, expected)?;
            self.side.set(b, NodeState::Done, Some(expected));
            return Ok(());
        }
        if matches!(self.s.types.get(expected), Type::Fn { .. } | Type::SomeFn { .. }) {
            return self.finish_closure(at, b, expected);
        }
        if let Some(hook_f) = self.from_block_hook(expected)?
            && self.walk.active_from_block != Some(hook_f)
        {
            let prev = self.walk.active_from_block;
            self.walk.active_from_block = Some(hook_f);
            let visit = self.expand_code_call(b, hook_f, &[b], false);
            self.walk.active_from_block = prev;
            match visit {
                Visit::Done(result_ty) => {
                    if result_ty != expected
                        && result_ty != self.never()
                        && result_ty != self.s.types.error()
                        && expected != self.s.types.error()
                    {
                        self.fit(b, Val::Typed(result_ty), expected)?;
                    }
                    self.side.set(b, NodeState::Done, Some(expected));
                    return Ok(());
                }
                Visit::Soft => {
                    self.side.set(b, NodeState::Done, Some(expected));
                    return Ok(());
                }
                v @ (Visit::Wait(_) | Visit::Blocked | Visit::Error) => return Err(v),
            }
        }
        self.eager_block(b, expected)
    }

    /// Fits the block `b`, run where it stands, to `expected`.
    pub(super) fn eager_block(&mut self, b: NodeId, expected: TypeId) -> Result<(), Visit> {
        self.walk.eager_blocks.insert(b);
        let value = self.branch_value(b)?;
        let tail = self.tree.nodes(b).last().unwrap_or(b);
        match value {
            Some(Val::Typed(t)) if t == self.never() => {}
            Some(v) => self.fit(tail, v, expected)?,
            None => {
                if expected != self.unit() && expected != self.s.types.error() {
                    let expected = self.ty_name(expected);
                    return self.problem(b, Problem::Mismatch { expected, found: "()".into() });
                }
            }
        }
        self.side.set(b, NodeState::Done, Some(expected));
        Ok(())
    }

    /// Settles an unconstrained plain `{ ... }` value block as an eager block expression.
    pub(super) fn settle_block(&mut self, b: NodeId) -> Result<TypeId, Visit> {
        if matches!(self.tree.kind(b), K::Unsafe | K::Scoped) {
            let inner = self.tree.contained(b);
            let ty = self.settle_block(inner)?;
            self.side.set(b, NodeState::Done, Some(ty));
            return Ok(ty);
        }
        self.walk.eager_blocks.insert(b);
        let ty = match self.branch_value(b)? {
            Some(v) => {
                let tail = self.tree.nodes(b).last().unwrap_or(b);
                self.settle(tail, v)?
            }
            None => self.unit(),
        };
        self.side.set(b, NodeState::Done, Some(ty));
        Ok(ty)
    }

    /// A closure that will get no types: its parameters' bindings are poisoned, so its body stops waiting on them.
    pub(super) fn poison_closure(&mut self, c: NodeId) {
        let inner = self.unwrap_closure(c);
        match self.tree.kind(inner) {
            K::Closure => {
                let params_node = self.tree.child(inner, 1);
                if self.tree.kind(params_node) == K::None {
                    if let Some(sc) = self.walk.shorthand_blocks.get_mut(&inner) {
                        sc.poisoned = true;
                    }
                } else {
                    for p in self.tree.nodes(params_node) {
                        let pat = self.tree.child(p, 0);
                        for i in first(self.tree, pat).index()..=pat.index() {
                            if self.side.state(NodeId::new(i as i32)) != NodeState::Done {
                                self.side.set(NodeId::new(i as i32), NodeState::Poison, None);
                            }
                        }
                        if self.side.state(p) != NodeState::Done {
                            self.side.set(p, NodeState::Poison, None);
                        }
                    }
                }
            }
            K::Fn => {
                for p in self.tree.nodes(self.tree.child(inner, 1)) {
                    if matches!(self.tree.kind(p), K::Param | K::VariadicParam)
                        && self.side.state(p) != NodeState::Done
                    {
                        self.side.set(p, NodeState::Poison, None);
                    }
                }
            }
            K::Block => {
                if let Some(sc) = self.walk.shorthand_blocks.get_mut(&inner) {
                    sc.poisoned = true;
                }
            }
            _ if self.walk.curried_exprs.contains(&inner) => {
                if let Some(sc) = self.walk.shorthand_blocks.get_mut(&inner) {
                    sc.poisoned = true;
                }
            }
            _ => {}
        }
        if c != inner {
            self.side.set(inner, NodeState::Poison, None);
        }
    }

    /// The body waits on itself with nothing left to come: what can't get a type is reported (a closure nothing
    /// gives a function type), so what waits on it goes on. False when there is nothing to do.
    pub(super) fn unstick(&mut self) -> bool {
        let soft: SmallVec<[NodeId; 4]> = (self.walk.start..=self.walk.end)
            .map(|i| NodeId::new(i as i32))
            .filter(|&n| {
                self.side.state(n) == NodeState::Soft
                    && match self.tree.kind(n) {
                        K::Closure => true,
                        K::Fn => n.index() < self.walk.end && self.tree.kind(self.tree.child(n, 4)) != K::None,
                        K::Block => self.walk.shorthand_blocks.contains_key(&n),
                        _ => self.walk.curried_exprs.contains(&n),
                    }
            })
            .collect();
        if soft.is_empty() {
            // nothing of this body can move: what waits is poisoned quietly (its cause was reported)
            for n in std::mem::take(&mut self.walk.deferred) {
                self.side.set(n, NodeState::Poison, None);
            }
            return true;
        }
        // a generic body: a closure whose parameters its binders decide (`assertWith(a[k], b[k]) { |l, r| ... }` with
        // `a: T`) is typed by each instance
        let generic_body = self.instance.is_none()
            && (!self.header.is_plain
                || self.extension.is_some_and(|ext| {
                    matches!(self.s.entities.header(ext), Some(crate::types::header::Header::Extension { binders, .. }) if !binders.is_empty())
                }));
        for c in soft {
            if self.callable_params_known(c) {
                self.walk.finished.push((c, self.s.types.deferred()));
                self.side.set(c, NodeState::Deferred, None);
                self.walk.deferred.push(c);
                continue;
            }
            if generic_body {
                self.side.set(c, NodeState::Done, Some(self.s.types.deferred()));
                continue;
            }
            self.poison_closure(c);
            self.side.set(c, NodeState::Poison, None);
            // If immediately wrapped by `K::MoveClosure`, poison the wrapper too so it doesn't stay soft.
            if c.index() + 1 <= self.walk.end {
                let next = NodeId::new(c.index() as i32 + 1);
                if self.tree.kind(next) == K::MoveClosure && self.tree.child(next, 0) == c {
                    self.side.set(next, NodeState::Poison, None);
                }
            }
            let help = "write their types: `{ |x: i32| x + 1 }`, or pass it where a function type is expected";
            let at = self.tokens_at(c);
            self.walk.problems.push((at, Problem::ClosureNeedsTypes.help(help)));
        }
        true
    }

    /// A function's type as a value: its parameters' and its result's (a generic one has none).
    pub(super) fn fn_value_type(&self, f: EntityId) -> Result<Option<TypeId>, Visit> {
        let Header::Function(h) = self.header(f)? else { return Ok(None) };
        let generic = h.params.iter().any(|p| {
            p.kind != ParamKind::Run
                || p.bound.is_some()
                || p.binder.is_some()
                || matches!(self.s.types.get(p.ty), Type::Dependent { .. } | Type::Param { .. })
        });
        if generic {
            return Ok(None);
        }
        let params: Box<[TypeId]> = h.params.iter().map(|p| p.ty).collect();
        let result = if h.result_bound.is_some() {
            if let Some(ty) = self.s.opaque_returns.get(&f).map(|r| *r) {
                ty
            } else {
                let key = self.stages.key(crate::units::UnitId::Entity(f), crate::units::EntityStage::Body);
                let (done, failed) = self.stages.status(key);
                if !done && !failed {
                    return Err(Visit::Wait(key));
                }
                self.s.opaque_returns.get(&f).map(|r| *r).unwrap_or_else(|| self.s.types.error())
            }
        } else {
            h.result.unwrap_or_else(|| self.unit())
        };
        let modes = h.params.iter().map(|p| p.mode).collect();
        Ok(Some(self.s.types.intern(Type::Fn { params, result, modes, thin: false, contextless: h.contextless, once: false })))
    }

    /// A call of a value of function type (a local, a parameter, a call's result): its arguments by position.
    pub(super) fn value_call(&mut self, n: NodeId, callee: NodeId) -> Visit {
        let ty = match self.value(callee) {
            Ok(Val::Typed(t)) => t,
            Ok(_) => return self.unchecked(n, "a call of a literal"),
            Err(v) => return v,
        };
        self.call_of_type(n, callee, ty)
    }

    /// A call of a value of type `ty` (a function value, a field holding one): its arguments by position.
    pub(super) fn call_of_type(&mut self, n: NodeId, callee: NodeId, ty: TypeId) -> Visit {
        if ty == self.s.types.deferred() || matches!(self.s.types.get(ty), Type::Dependent { .. }) {
            return Visit::Done(self.s.types.deferred());
        }
        let eff_ty = match self.s.types.get(ty) {
            Type::Param { owner, index } if *owner == self.me => self
                .header
                .params
                .get(*index as usize)
                .and_then(|p| p.some_fn)
                .unwrap_or(ty),
            _ => ty,
        };
        let (params, result, modes): (&'a [TypeId], TypeId, FnModes) = match self.s.types.get(eff_ty) {
            Type::Fn { params, result, modes, .. } | Type::SomeFn { params, result, modes, .. } => (params, *result, *modes),
            Type::Param { .. } => return Visit::Done(self.s.types.deferred()),
            _ => {
                if ty == self.s.types.error() {
                    return Visit::Error;
                }
                let found = self.ty_name(ty);
                return self.report(callee, Problem::NotCallable(found));
            }
        };
        let t = self.tree;
        let mut vals = SmallVec::<[(NodeId, Val); 4]>::new();
        for a in t.nodes(n).skip(1) {
            if t.kind(a) == K::NamedArg {
                return self.unchecked(n, "a named argument to a function value");
            }
            match self.arg_value(a) {
                Ok(v) => vals.push((a, v)),
                Err(v) => return v,
            }
        }
        if vals.len() != params.len() {
            let what = format!("{} argument(s), not {}", params.len(), vals.len());
            let help = format!("it is `{}`", self.ty_name(ty));
            return self.report(n, Problem::Arguments(what).help(help));
        }
        let mut failed = false;
        for (i, (&(a, v), &p)) in vals.iter().zip(params.iter()).enumerate() {
            // (marked as a direct call's argument is: the type is all there is to say how it is passed)
            let mode = modes.get(i);
            match self.fit_call_arg_with_mode(a, v, p, mode).and_then(|()| self.check_call_arg_mode(n, a, mode, p, false)) {
                Ok(()) => {}
                // a wait (a header not made yet) or a node not checked yet: resumed, not failed
                Err(v @ (Visit::Wait(_) | Visit::Blocked)) => return v,
                Err(_) => failed = true,
            }
        }
        if failed { Visit::Error } else { Visit::Done(result) }
    }
}
