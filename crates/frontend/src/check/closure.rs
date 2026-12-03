//! Closures and function values.

use dark_lang_common::index::Index;
use smallvec::SmallVec;

use super::side::NodeState;
use super::{Checker, Problem, Val, Visit, first};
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
        self.bind_pattern(pat, ty);
        Visit::Done(ty)
    }

    /// A closure's parameter's pattern gets its type: its binding (or `_`) is done.
    fn bind_pattern(&mut self, pat: NodeId, ty: TypeId) {
        for i in first(self.tree, pat).index()..=pat.index() {
            self.side.set(NodeId::new(i as i32), NodeState::Done, Some(ty));
        }
    }

    /// `{ |a: A| -> R body }`: a function of its parameters' types giving its body's value (its result's type when
    /// written). A parameter with no type makes it soft: its reader's function type gives them, and the body is
    /// checked once they have them.
    pub(super) fn closure(&mut self, n: NodeId) -> Visit {
        let t = self.tree;
        let (params, result_node, body) = t.children3(n);
        let given = self.walk.finished.iter().find(|(c, _)| *c == n).map(|&(_, r)| r);
        let mut tys = SmallVec::<[TypeId; 4]>::new();
        for p in t.nodes(params) {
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
        let value = match self.branch_value(body) {
            Ok(v) => v,
            Err(v) => return v,
        };
        // the result: written, or what its reader gives (when not `Deferred`, which means synthesize from body), or its body's value
        let given_concrete = given.filter(|&r| r != self.s.types.deferred());
        let result = match (written.or(given_concrete), value) {
            (Some(r), Some(v)) => match self.fit(body, v, r) {
                Ok(()) => r,
                Err(v) => return v,
            },
            (Some(r), None) => {
                if r != self.unit() {
                    let expected = self.ty_name(r);
                    return self.report(body, Problem::Mismatch { expected, found: "no value".into() });
                }
                r
            }
            (None, Some(v)) => match self.settle(body, v) {
                Ok(r) => r,
                Err(v) => return v,
            },
            (None, None) => self.unit(),
        };
        // Fast cache for 0- and 1-parameter closure function types (avoids `Box<[TypeId]>` + `DashMap` lock).
        let fn_ty = match tys.as_slice() {
            [] => *self.caches.fn1_types.entry((TypeId::INVALID, result)).or_insert_with(|| {
                self.s.types.intern(Type::Fn { params: Box::new([]), result })
            }),
            [p0] => *self.caches.fn1_types.entry((*p0, result)).or_insert_with(|| {
                self.s.types.intern(Type::Fn { params: Box::new([*p0]), result })
            }),
            _ => self.s.types.intern(Type::Fn { params: tys.into_iter().collect(), result }),
        };
        Visit::Done(fn_ty)
    }

    /// A soft closure given the function type `expected`: its parameters take their types, and it is checked again
    /// (its body, then itself) once they have them.
    pub(super) fn finish_closure(&mut self, at: NodeId, c: NodeId, expected: TypeId) -> Result<(), Visit> {
        let Type::Fn { params, result } = self.s.types.get(expected) else {
            self.poison_closure(c);
            let expected = self.ty_name(expected);
            return self.problem(at, Problem::Mismatch { expected, found: "a closure".into() });
        };
        let (params, result): (&'a [TypeId], TypeId) = (params, *result);
        let mine: SmallVec<[NodeId; 4]> = self.tree.nodes(self.tree.child(c, 0)).collect();
        if mine.len() != params.len() {
            self.poison_closure(c);
            let expected = self.ty_name(expected);
            let found = format!("a closure of {} parameter(s)", mine.len());
            return self.problem(at, Problem::Mismatch { expected, found });
        }
        for (&p, &ty) in mine.iter().zip(params.iter()) {
            match self.side.state(p) {
                NodeState::Done if self.side.ty(p) != Some(ty) => {
                    let (expected, found) = (self.ty_name(ty), self.ty_name(self.side.ty(p).expect("a type")));
                    return self.problem(p, Problem::Mismatch { expected, found });
                }
                NodeState::Done => {}
                _ => {
                    self.bind_pattern(self.tree.child(p, 0), ty);
                    self.side.set(p, NodeState::Done, Some(ty));
                }
            }
        }
        self.walk.finished.push((c, result));
        // checked again once its body has run with its parameters' types
        self.side.set(c, NodeState::Deferred, None);
        self.walk.deferred.push(c);
        Ok(())
    }

    /// Seeds only the parameter types of a soft closure `c` (leaving its return type to be synthesized from its body),
    /// enabling left-to-right generic call inference (`apply(10i64, { |x| x + 1 })`, `opt.map({ |x| x * 2 })`).
    pub(super) fn seed_closure_params(&mut self, c: NodeId, params: &[TypeId]) -> Result<(), Visit> {
        let mine: SmallVec<[NodeId; 4]> = self.tree.nodes(self.tree.child(c, 0)).collect();
        if mine.len() != params.len() {
            return Ok(());
        }
        for (&p, &ty) in mine.iter().zip(params.iter()) {
            match self.side.state(p) {
                NodeState::Done if self.side.ty(p) != Some(ty) => {
                    let (expected, found) = (self.ty_name(ty), self.ty_name(self.side.ty(p).expect("a type")));
                    return self.problem(p, Problem::Mismatch { expected, found });
                }
                NodeState::Done => {}
                _ => {
                    self.bind_pattern(self.tree.child(p, 0), ty);
                    self.side.set(p, NodeState::Done, Some(ty));
                }
            }
        }
        self.walk.finished.push((c, self.s.types.deferred()));
        self.side.set(c, NodeState::Deferred, None);
        self.walk.deferred.push(c);
        Ok(())
    }

    /// A closure that will get no types: its parameters' bindings are poisoned, so its body stops waiting on them.
    pub(super) fn poison_closure(&mut self, c: NodeId) {
        for p in self.tree.nodes(self.tree.child(c, 0)) {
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

    /// The body waits on itself with nothing left to come: what can't get a type is reported (a closure nothing
    /// gives a function type), so what waits on it goes on. False when there is nothing to do.
    pub(super) fn unstick(&mut self) -> bool {
        let soft: SmallVec<[NodeId; 4]> = (self.walk.start..=self.walk.end)
            .map(|i| NodeId::new(i as i32))
            .filter(|&n| self.tree.kind(n) == K::Closure && self.side.state(n) == NodeState::Soft)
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
        if ty == self.s.types.deferred() {
            return Visit::Done(ty);
        }
        let Type::Fn { params, result } = self.s.types.get(ty) else {
            if ty == self.s.types.error() {
                return Visit::Error;
            }
            let found = self.ty_name(ty);
            return self.report(callee, Problem::NotCallable(found));
        };
        let (params, result): (&'a [TypeId], TypeId) = (params, *result);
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
