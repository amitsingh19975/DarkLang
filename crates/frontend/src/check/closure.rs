//! Closures, shorthand `{ $0 }` / `{ ... }` blocks, `move { ... }`, inline `fn(...)` expressions, and function values.

use dark_lang_common::index::Index;
use smallvec::SmallVec;

use super::side::NodeState;
use super::{Checker, PosOwner, Problem, Val, Visit, first};
use crate::ids::{EntityId, TypeId};
use crate::syntax::{NodeId, NodeKind as K};
use crate::types::header::{Header, ParamKind};
use crate::types::ty::Type;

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
    /// return type, otherwise interns `Type::Fn`.
    fn intern_closure_type(&mut self, owner: NodeId, tys: SmallVec<[TypeId; 4]>, result: TypeId) -> TypeId {
        if let Some(&some_ty) = self.walk.closure_some_fn.get(&owner) {
            return some_ty;
        }
        self.intern_fn_type(tys, result)
    }

    /// Interns `fn(tys...) -> result`, using the fast 0-/1-arg cache.
    fn intern_fn_type(&mut self, tys: SmallVec<[TypeId; 4]>, result: TypeId) -> TypeId {
        match tys.as_slice() {
            [] => *self.caches.fn1_types.entry((TypeId::INVALID, result)).or_insert_with(|| {
                self.s.types.intern(Type::Fn { params: Box::new([]), result })
            }),
            [p0] => *self.caches.fn1_types.entry((*p0, result)).or_insert_with(|| {
                self.s.types.intern(Type::Fn { params: Box::new([*p0]), result })
            }),
            _ => self.s.types.intern(Type::Fn { params: tys.into_iter().collect(), result }),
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
    fn settle_block_statements(&mut self, blk: NodeId, include_last: bool) -> Result<(), Visit> {
        let children: SmallVec<[NodeId; 8]> = self.tree.nodes(blk).collect();
        let count = if include_last { children.len() } else { children.len().saturating_sub(1) };
        for &child in children.iter().take(count) {
            if self.side.state(child) == NodeState::Soft
                && let Ok(v) = self.value(child)
            {
                self.settle(child, v)?;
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
            let v_node = self.tree.child(r_node, 0);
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

    /// Unwraps `K::MoveClosure` to its inner `K::Closure` or `K::Block`.
    #[inline]
    pub(super) fn unwrap_closure(&self, c: NodeId) -> NodeId {
        if self.tree.kind(c) == K::MoveClosure {
            self.tree.child(c, 0)
        } else {
            c
        }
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
            _ => false,
        }
    }

    /// A soft closure given the function type `expected`: its parameters take their types, and it is checked again
    /// (its body, then itself) once they have them.
    pub(super) fn finish_closure(&mut self, at: NodeId, c: NodeId, expected: TypeId) -> Result<(), Visit> {
        let (params, result): (&'a [TypeId], TypeId) = match self.s.types.get(expected) {
            Type::Fn { params, result } | Type::SomeFn { params, result, .. } => (params, *result),
            _ => {
                self.poison_closure(c);
                let expected = self.ty_name(expected);
                return self.problem(at, Problem::Mismatch { expected, found: "a closure".into() });
            }
        };
        let inner = self.unwrap_closure(c);
        if matches!(self.s.types.get(expected), Type::SomeFn { .. }) {
            self.walk.closure_some_fn.insert(inner, expected);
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
        if c != inner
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
        self.poison_closure(c);
        let help = "write their types: `{ |x: i32| x + 1 }`, or pass it where a function type is expected";
        self.problem(at, Problem::ClosureNeedsTypes.help(help))
    }

    /// Fast candidate check for a plain `{ ... }` value block: fits 0-arg `Type::Fn` as a shorthand closure,
    /// or checks its tail expression against any non-`Fn` type as an eager block expression.
    pub(super) fn block_fits(&self, b: NodeId, ty: TypeId) -> bool {
        if let Type::Fn { params, .. } | Type::SomeFn { params, .. } = self.s.types.get(ty) {
            return params.is_empty();
        }
        let Some(last) = self.tree.nodes(b).last() else {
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
    /// or as an eager block expression otherwise.
    pub(super) fn fit_block(&mut self, at: NodeId, b: NodeId, expected: TypeId) -> Result<(), Visit> {
        if matches!(self.s.types.get(expected), Type::Fn { .. } | Type::SomeFn { .. }) {
            return self.finish_closure(at, b, expected);
        }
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
                        _ => false,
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
        for c in soft {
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
        let result = h.result.unwrap_or_else(|| self.unit());
        Ok(Some(self.s.types.intern(Type::Fn { params, result })))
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
        let (params, result): (&'a [TypeId], TypeId) = match self.s.types.get(ty) {
            Type::Fn { params, result } | Type::SomeFn { params, result, .. } => (params, *result),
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
        for (&(a, v), &p) in vals.iter().zip(params.iter()) {
            match self.fit_call_arg(a, v, p) {
                Ok(()) => {}
                // a wait (a header not made yet) or a node not checked yet: resumed, not failed
                Err(v @ (Visit::Wait(_) | Visit::Blocked)) => return v,
                Err(_) => failed = true,
            }
        }
        if failed { Visit::Error } else { Visit::Done(result) }
    }
}
