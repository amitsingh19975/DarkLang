//! Control flow (`if` / `#if`, `while`, `for` ranges / indexed / `next` iterators) desugaring for [`Desugarer`].

use smallvec::SmallVec;

use super::core::{Arg, CoreId, CoreRange, Kind, LocalId, Place, Root};
use super::{Desugarer, Tests, strip_parens};
use crate::check::side::Iteration;
use crate::comptime::value::CtValue;
use crate::ids::{EntityId, TypeId};
use crate::syntax::{NodeId, NodeKind as K};
use crate::types::header::Header;
use crate::types::ty::Type;

/// Bounds and optional indexed-access info for a `Counted` `for` loop.
struct CountedBounds {
    inclusive: bool,
    start: CoreId,
    end: CoreId,
    pre: SmallVec<[CoreId; 2]>,
    at: Option<(LocalId, TypeId, EntityId)>,
}

impl<'a> Desugarer<'a> {
    /// `if c { } else if d { } else { }`: nested `If`s, each `else if` the `else` of the one before.
    pub(super) fn if_chain(&mut self, n: NodeId) -> Result<CoreId, String> {
        let t = self.tree;
        let captures: SmallVec<[NodeId; 4]> = t.nodes(n).collect();
        let ty = self.side.ty(n).unwrap_or(self.unit());
        let mut arms: SmallVec<[(NodeId, NodeId, NodeId); 4]> = SmallVec::new();
        arms.push((n, captures[0], captures[1]));
        for arm in t.nodes(captures[2]) {
            let parts: SmallVec<[NodeId; 2]> = t.nodes(arm).collect();
            arms.push((arm, parts[0], parts[1]));
        }
        // an arm whose condition is known (an instance's `if T == i32`): dropped when false; when true, it is the rest
        let mut otherwise = None;
        let mut decided = false;
        let mut kept: SmallVec<[(NodeId, NodeId, NodeId); 4]> = SmallVec::new();
        for &arm in &arms {
            match self.side.known(arm.1) {
                Some(false) => {}
                Some(true) => {
                    otherwise = Some(self.expr(arm.2)?);
                    decided = true;
                    break;
                }
                None => kept.push(arm),
            }
        }
        if !decided && t.kind(captures[3]) != K::None {
            otherwise = Some(self.expr(captures[3])?);
        }
        if kept.is_empty() {
            return Ok(otherwise.unwrap_or_else(|| self.node(Kind::Unit, ty, n)));
        }
        // built from the last arm out, so each `else if` is the `else` of the arm before it
        let mut built: SmallVec<[(NodeId, CoreId, CoreId); 4]> = SmallVec::with_capacity(kept.len());
        for &(at, c, body) in &kept {
            built.push((at, self.expr(c)?, self.expr(body)?));
        }
        for (at, cond, then) in built.into_iter().rev() {
            otherwise = Some(self.node(Kind::If { cond, then, otherwise }, ty, at));
        }
        Ok(otherwise.expect("an `if` has an arm"))
    }

    /// `while c { }`, `for { }`.
    pub(super) fn while_loop(&mut self, n: NodeId, cond: Option<NodeId>, body: NodeId) -> Result<CoreId, String> {
        let cond = match cond {
            Some(c) => Some(self.expr(c)?),
            None => None,
        };
        let id = self.enter(true, true);
        let body = self.block(body);
        let exits = self.leave();
        let body = body?;
        // a loop with a value (`break v`) is left by its `break`s
        let ty = self.side.ty(n).unwrap_or(self.unit());
        let ty = if ty == self.s.types.never() { self.unit() } else { ty };
        Ok(self.node(Kind::While { id, cond, body, exits: exits || ty != self.unit() }, ty, n))
    }

    /// `for p in it, q in jt { }`: a loop per clause, the later inside the earlier; a `break` leaves them all.
    pub(super) fn for_loop(&mut self, n: NodeId) -> Result<CoreId, String> {
        let t = self.tree;
        let captures: SmallVec<[NodeId; 3]> = t.nodes(n).collect();
        let (clauses, body) = (captures[0], captures[2]);
        let clauses: SmallVec<[NodeId; 2]> = t.nodes(clauses).collect();
        self.clauses(n, &clauses, body, true)
    }

    fn clauses(&mut self, n: NodeId, clauses: &[NodeId], body: NodeId, head: bool) -> Result<CoreId, String> {
        let t = self.tree;
        let Some((&clause, rest)) = clauses.split_first() else {
            return self.block(body);
        };
        let parts: SmallVec<[NodeId; 2]> = t.nodes(clause).collect();
        let (pattern, iterable) = (parts[0], parts[1]);
        let elem = self.side.ty(pattern).ok_or_else(|| self.not_yet(pattern, "a loop pattern of no type"))?;
        let mut stmts = Vec::new();
        let unit = self.unit();
        // a range, a slice, or an iterator with `len` and `at`: counted
        let counted = match self.range(iterable)? {
            Some(r) => Some(r),
            None => self.indexed(iterable)?,
        };
        if let Some(CountedBounds { inclusive, start, end, pre, at }) = counted {
            stmts.extend(pre);
            let var = match (t.kind(pattern), &at) {
                (K::PatBind | K::Wildcard, None)
                    if t.kind(pattern) == K::Wildcard || t.kind(t.child(pattern, 0)) == K::None =>
                {
                    self.local(pattern, elem)
                }
                _ => {
                    let ity = self.ty_of(start);
                    self.hidden(pattern, ity, false)
                }
            };
            let id = self.enter(head, true);
            let inner = (|| {
                let mut inner = SmallVec::<[CoreId; 4]>::new();
                // the element: `at(i)` of the iterator, then the pattern's bindings
                if let Some((it_local, it_ty, f)) = at {
                    let ity = self.ty_of(start);
                    let i = self.node(Kind::Local(var), ity, pattern);
                    let it = self.node(Kind::Local(it_local), it_ty, iterable);
                    let args = self.push_args(&[Arg::Value(it), Arg::Value(i)]);
                    let x = self.node(Kind::Call { f, args }, elem, pattern);
                    let mut tests = Tests::default();
                    self.pattern(pattern, x, elem, &mut tests)?;
                    if !tests.conds.is_empty() {
                        return Err(self.not_yet(pattern, "a `for` pattern that can fail"));
                    }
                    for (local, v) in tests.binds {
                        inner.push(self.node(Kind::Let { local, value: v }, unit, pattern));
                    }
                }
                inner.push(self.clauses(n, rest, body, false)?);
                let inner_stmts = self.push_items(&inner);
                Ok::<_, String>(self.node(Kind::Block { stmts: inner_stmts, value: None }, unit, n))
            })();
            let exits = self.leave();
            let inner = inner?;
            stmts.push(self.node(Kind::Counted { id, var, start, end, step: 1, inclusive, body: inner, exits }, unit, n));
            let stmts = self.push_items(&stmts);
            return Ok(self.node(Kind::Block { stmts, value: None }, unit, n));
        }
        // any other iterator: `next` until it gives `.none`
        let Some(Iteration::Next { iter, next }) = self.side.iteration(iterable) else {
            return Err(self.not_yet(iterable, "a `for` over a value the checker found no iteration for"));
        };
        let (it_local, it_ty) = self.iterator(iterable, iter, &mut stmts)?;
        let option_ty = self.call_result(next).ok_or_else(|| self.not_yet(iterable, "a `next` of no result"))?;
        let option_ty = self.instance_of_option(option_ty, elem);
        let some = self
            .variant_index(option_ty, self.s.common.some)
            .ok_or_else(|| self.not_yet(iterable, "a `next` that gives no `Option`"))?;
        let bool_ty = self.bool_ty();
        let id = self.enter(head, true);
        let inner = (|| {
            let mut inner = SmallVec::<[CoreId; 8]>::new();
            let place = Place { root: Root::Local(it_local), fields: CoreRange::EMPTY, ty: it_ty };
            let args = self.push_args(&[Arg::Place(place)]);
            let got = self.node(Kind::Call { f: next, args }, option_ty, iterable);
            let got_local = self.hidden(iterable, option_ty, false);
            inner.push(self.node(Kind::Let { local: got_local, value: got }, unit, iterable));
            let read = self.node(Kind::Local(got_local), option_ty, iterable);
            let is_some = self.node(Kind::Is { value: read, index: some }, bool_ty, iterable);
            let none = self.node(Kind::Not(is_some), bool_ty, iterable);
            let stop = self.node(Kind::Break { to: id, value: None }, unit, iterable);
            inner.push(self.node(Kind::If { cond: none, then: stop, otherwise: None }, unit, iterable));
            let x = self.node(Kind::Payload { value: read, index: some, field: 0 }, elem, pattern);
            let mut tests = Tests::default();
            self.pattern(pattern, x, elem, &mut tests)?;
            if !tests.conds.is_empty() {
                return Err(self.not_yet(pattern, "a `for` pattern that can fail"));
            }
            for (local, v) in tests.binds {
                inner.push(self.node(Kind::Let { local, value: v }, unit, pattern));
            }
            inner.push(self.clauses(n, rest, body, false)?);
            let inner_stmts = self.push_items(&inner);
            Ok::<_, String>(self.node(Kind::Block { stmts: inner_stmts, value: None }, unit, n))
        })();
        self.leave();
        let inner = inner?;
        // it leaves by its `break` when `next` gives `.none`
        stmts.push(self.node(Kind::While { id, cond: None, body: inner, exits: true }, unit, n));
        let stmts = self.push_items(&stmts);
        Ok(self.node(Kind::Block { stmts, value: None }, unit, n))
    }

    /// The iterator a loop calls `next` (or `at`) on, in a slot of its own: `iter(x)` when the type has one, else `x`.
    fn iterator(&mut self, iterable: NodeId, iter: Option<EntityId>, stmts: &mut impl Extend<CoreId>) -> Result<(LocalId, TypeId), String> {
        let v = self.expr(iterable)?;
        let (v, ty) = match iter {
            Some(f) => {
                let ty = self.call_result(f).ok_or_else(|| self.not_yet(iterable, "an `iter` of no result"))?;
                let ty = if self.s.types.is_open(ty) { self.ty_of(v) } else { ty };
                let args = self.push_args(&[Arg::Value(v)]);
                (self.node(Kind::Call { f, args }, ty, iterable), ty)
            }
            None => (v, self.ty_of(v)),
        };
        let local = self.hidden(iterable, ty, true);
        stmts.extend(std::iter::once(self.node(Kind::Let { local, value: v }, self.unit(), iterable)));
        Ok((local, ty))
    }

    /// The result type a function declares.
    fn call_result(&self, f: EntityId) -> Option<TypeId> {
        match self.header(f) {
            Some(Header::Function(h)) => h.result,
            _ => None,
        }
    }

    /// `Option(E)` for the element type `E` when `ty` is an open `Option(T)` (a generic extension's `next`).
    fn instance_of_option(&self, ty: TypeId, elem: TypeId) -> TypeId {
        match (self.s.well_known.option, self.s.types.get(ty)) {
            (Some(o), Type::Nominal { entity, .. }) if *entity == o && self.s.types.is_open(ty) => {
                self.s.types.intern(Type::Nominal { entity: o, args: Box::new([CtValue::Type(elem)]) })
            }
            _ => ty,
        }
    }

    /// What iterating `it` counts when it is a range: `a..b` (`..=`) by its operands, or a `Range`/`RangeInclusive` value
    /// by its fields (read once).
    fn range(&mut self, it: NodeId) -> Result<Option<CountedBounds>, String> {
        let t = self.tree;
        let ty = self.ty(it)?;
        let (entity, elem) = match self.s.types.get(ty) {
            Type::Nominal { entity, args } => match args.first() {
                Some(CtValue::Type(elem)) => (*entity, *elem),
                _ => return Ok(None),
            },
            _ => return Ok(None),
        };
        let inclusive = if Some(entity) == self.s.well_known.range {
            false
        } else if Some(entity) == self.s.well_known.range_inclusive {
            true
        } else {
            return Ok(None);
        };
        let it = strip_parens(t, it);
        // `a..b` written here: its operands are the bounds
        if t.kind(it) == K::Binary {
            let operands: SmallVec<[NodeId; 2]> = t.nodes(it).collect();
            let (start, end) = (self.expr(operands[0])?, self.expr(operands[1])?);
            return Ok(Some(CountedBounds { inclusive, start, end, pre: SmallVec::new(), at: None }));
        }
        let v = self.expr(it)?;
        let local = self.hidden(it, ty, false);
        let bind = self.node(Kind::Let { local, value: v }, self.unit(), it);
        let c = &self.s.common;
        let (start_name, end_name) = (c.start, c.end);
        let read = self.node(Kind::Local(local), ty, it);
        let start = self.node(Kind::Field { base: read, name: start_name }, elem, it);
        let read = self.node(Kind::Local(local), ty, it);
        let end = self.node(Kind::Field { base: read, name: end_name }, elem, it);
        Ok(Some(CountedBounds {
            inclusive,
            start,
            end,
            pre: smallvec::smallvec![bind],
            at: None,
        }))
    }

    /// What iterating `it` counts when its iterator has `len` and `at` (a slice, an adapter over one): `0..len`, with the
    /// element `at(i)`.
    fn indexed(&mut self, it: NodeId) -> Result<Option<CountedBounds>, String> {
        let Some(Iteration::Indexed { iter, len, at }) = self.side.iteration(it) else { return Ok(None) };
        let mut pre = SmallVec::new();
        let (local, ty) = self.iterator(it, iter, &mut pre)?;
        let index_ty = self.call_result(len).ok_or_else(|| self.not_yet(it, "a `len` of no result"))?;
        let read = self.node(Kind::Local(local), ty, it);
        let args = self.push_args(&[Arg::Value(read)]);
        let end = self.node(Kind::Call { f: len, args }, index_ty, it);
        let start = self.node(Kind::Int(0), index_ty, it);
        Ok(Some(CountedBounds { inclusive: false, start, end, pre, at: Some((local, ty, at)) }))
    }
}
