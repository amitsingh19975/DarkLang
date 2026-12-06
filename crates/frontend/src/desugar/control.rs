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

/// Element access strategy for a counted `for` loop (range, 1D indexed, or Rank-N indexed).
enum CountedAccess {
    /// Range (`start..end` / `start..=end`): the induction variable IS the element.
    Range,
    /// Indexed access via `at(self, ...coords)` (1D or Rank-N, read-only or `for inout` by-ref).
    Indexed {
        /// Direct caller place when `by_ref && iter.is_none()` (mutates caller's storage with zero copy).
        it_place: Option<Place>,
        /// Hidden iterator local when not using a direct caller place.
        it_local: Option<(LocalId, TypeId)>,
        at: EntityId,
        by_ref: bool,
    },
}

/// Bounds and access info for a 1D or Rank-N counted `for` loop.
struct CountedBounds {
    /// One `(start, end, inclusive)` bound per axis (length 1 for Range / 1D, length `R` for Rank-N).
    axes: SmallVec<[(CoreId, CoreId, bool); 4]>,
    pre: SmallVec<[CoreId; 4]>,
    access: CountedAccess,
}

impl<'a> Desugarer<'a> {
    /// `if c { } else if d { } else { }`: nested `If`s, each `else if` the `else` of the one before.
    /// Value-returning `if` without `else` wraps branch values in `Option.some(...)` and synthesizes an implicit
    /// `Option.none` else branch. Wraps in `Kind::Scope` only when targeted by a `break@if` / `break@label`.
    pub(super) fn if_chain(&mut self, n: NodeId) -> Result<CoreId, String> {
        let t = self.tree;
        let unit = self.unit();
        let never = self.s.types.never();
        let captures: SmallVec<[NodeId; 4]> = t.nodes(n).collect();
        let ty = self.side.ty(n).unwrap_or(unit);
        let has_else = t.kind(captures[3]) != K::None;
        let is_opt_if = !has_else && ty != unit && ty != never;
        let opt_ty = is_opt_if.then_some(ty);
        let value_target = has_else || is_opt_if;
        let mut arms: SmallVec<[(NodeId, NodeId, NodeId); 4]> = SmallVec::new();
        arms.push((n, captures[0], captures[1]));
        for arm in t.nodes(captures[2]) {
            let parts: SmallVec<[NodeId; 2]> = t.nodes(arm).collect();
            arms.push((arm, parts[0], parts[1]));
        }
        let id = self.enter_frame(false, false, Some(self.s.common.if_), opt_ty, value_target);
        let built_res: Result<CoreId, String> = (|| {
            let wrap_arm = |this: &mut Self, body_node: NodeId, at: NodeId| -> Result<CoreId, String> {
                let v = this.expr(body_node)?;
                if is_opt_if && this.ty_of(v) != never {
                    let some_idx = this.variant_index(ty, this.s.common.some).unwrap_or(1);
                    let payload = this.push_items(&[v]);
                    return Ok(this.node(Kind::Variant { index: some_idx, payload }, ty, at));
                }
                Ok(v)
            };
            // an arm whose condition is known (an instance's `if T == i32`): dropped when false; when true, it is the rest
            let mut otherwise = None;
            let mut decided = false;
            let mut kept: SmallVec<[(NodeId, NodeId, NodeId); 4]> = SmallVec::new();
            for &arm in &arms {
                match self.side.known(arm.1) {
                    Some(false) => {}
                    Some(true) => {
                        otherwise = Some(wrap_arm(self, arm.2, arm.0)?);
                        decided = true;
                        break;
                    }
                    None => kept.push(arm),
                }
            }
            if !decided && has_else {
                otherwise = Some(self.expr(captures[3])?);
            } else if !decided && is_opt_if {
                otherwise = Some(self.node(Kind::Variant { index: 0, payload: CoreRange::EMPTY }, ty, n));
            }
            if kept.is_empty() {
                return Ok(otherwise.unwrap_or_else(|| self.node(Kind::Unit, ty, n)));
            }
            // built from the last arm out, so each `else if` is the `else` of the arm before it
            let mut built: SmallVec<[(NodeId, CoreId, CoreId); 4]> = SmallVec::with_capacity(kept.len());
            for &(at, c, body) in &kept {
                let cond = self.expr(c)?;
                let then = wrap_arm(self, body, at)?;
                built.push((at, cond, then));
            }
            for (at, cond, then) in built.into_iter().rev() {
                otherwise = Some(self.node(Kind::If { cond, then, otherwise }, ty, at));
            }
            Ok(otherwise.expect("an `if` has an arm"))
        })();
        let exits = self.leave();
        let res = built_res?;
        if exits {
            Ok(self.node(Kind::Scope { id, body: res }, ty, n))
        } else {
            Ok(res)
        }
    }

    /// If `body` is a body-attached labeled block (`while c test@{ ... }`, `for x in xs test@{ ... }`),
    /// attaches `test` as the loop's label and unwraps the inner `K::Block`.
    fn unwrap_loop_body(&mut self, body: NodeId) -> NodeId {
        if self.tree.kind(body) == K::Labeled {
            self.label = self.ident(self.tree.child(body, 0));
            return self.tree.child(body, 1);
        }
        body
    }

    /// `while c { }`, `for { }`.
    pub(super) fn while_loop(&mut self, n: NodeId, cond: Option<NodeId>, body: NodeId) -> Result<CoreId, String> {
        let kw = if cond.is_some() { self.s.common.while_ } else { self.s.common.for_ };
        let unit = self.unit();
        let ty = self.side.ty(n).unwrap_or(unit);
        let ty = if ty == self.s.types.never() { unit } else { ty };
        let opt_ty = (cond.is_some() && ty != unit).then_some(ty);
        let cond = match cond {
            Some(c) => Some(self.expr(c)?),
            None => None,
        };
        let body = self.unwrap_loop_body(body);
        let id = self.enter_loop(true, true, Some(kw), opt_ty);
        let body = self.block(body);
        let exits = self.leave();
        let body = body?;
        // a loop with a value (`break v`) is left by its `break`s
        Ok(self.node(Kind::While { id, cond, body, exits: exits || ty != unit }, ty, n))
    }

    /// `for p in it, q in jt { }`: a loop per clause, the later inside the earlier; a `break` leaves them all.
    pub(super) fn for_loop(&mut self, n: NodeId) -> Result<CoreId, String> {
        let t = self.tree;
        let captures: SmallVec<[NodeId; 3]> = t.nodes(n).collect();
        let (clauses, body) = (captures[0], captures[2]);
        let body = self.unwrap_loop_body(body);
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
        let loop_ty = if head {
            let t = self.side.ty(n).unwrap_or(unit);
            if t == self.s.types.never() { unit } else { t }
        } else {
            unit
        };
        let opt_ty = (loop_ty != unit).then_some(loop_ty);
        if let Some(CountedBounds { axes, pre, access }) = counted {
            stmts.extend(pre);
            let mut coord_vars = SmallVec::<[LocalId; 4]>::new();
            let loop_node = self.emit_counted_axes(
                n,
                pattern,
                iterable,
                elem,
                rest,
                body,
                head,
                &axes,
                &access,
                0,
                &mut coord_vars,
            )?;
            if loop_ty != unit {
                let pre_stmts = self.push_items(&stmts);
                return Ok(self.node(Kind::Block { stmts: pre_stmts, value: Some(loop_node) }, loop_ty, n));
            }
            stmts.push(loop_node);
            let stmts = self.push_items(&stmts);
            return Ok(self.node(Kind::Block { stmts, value: None }, unit, n));
        }
        // any other iterator: `next` until it gives `.none`
        let Some(Iteration::Next { iter, next }) = self.side.iteration(iterable) else {
            return Err(self.not_yet(iterable, "a `for` over a value the checker found no iteration for"));
        };
        let (it_local, it_ty) = self.iterator(iterable, iter, true, &mut stmts)?;
        let option_ty = self.call_result(next).ok_or_else(|| self.not_yet(iterable, "a `next` of no result"))?;
        let option_ty = self.instance_of_option(option_ty, elem);
        let some = self
            .variant_index(option_ty, self.s.common.some)
            .ok_or_else(|| self.not_yet(iterable, "a `next` that gives no `Option`"))?;
        let bool_ty = self.bool_ty();
        let id = self.enter_loop(head, true, head.then_some(self.s.common.for_), opt_ty);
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
            let stop_val = opt_ty.map(|ot| self.node(Kind::Variant { index: 0, payload: CoreRange::EMPTY }, ot, iterable));
            let stop = self.node(Kind::Break { to: id, value: stop_val }, unit, iterable);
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
        let while_node = self.node(Kind::While { id, cond: None, body: inner, exits: true }, loop_ty, n);
        if loop_ty != unit {
            let pre_stmts = self.push_items(&stmts);
            return Ok(self.node(Kind::Block { stmts: pre_stmts, value: Some(while_node) }, loop_ty, n));
        }
        stmts.push(while_node);
        let stmts = self.push_items(&stmts);
        Ok(self.node(Kind::Block { stmts, value: None }, unit, n))
    }

    /// The iterator a loop calls `next` (or `at`) on, in a slot of its own: `iter(x)` when the type has one, else `x`.
    fn iterator(
        &mut self,
        iterable: NodeId,
        iter: Option<EntityId>,
        mutable: bool,
        stmts: &mut impl Extend<CoreId>,
    ) -> Result<(LocalId, TypeId), String> {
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
        let local = self.hidden(iterable, ty, mutable);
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
            (Some(o), Type::Dependent { .. }) => {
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
            return Ok(Some(CountedBounds {
                axes: smallvec::smallvec![(start, end, inclusive)],
                pre: SmallVec::new(),
                access: CountedAccess::Range,
            }));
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
            axes: smallvec::smallvec![(start, end, inclusive)],
            pre: smallvec::smallvec![bind],
            access: CountedAccess::Range,
        }))
    }

    /// Recursively emits nested `Kind::Counted` loops for each axis `axis_idx..axes.len()` of a 1D or Rank-N
    /// counted loop, then binds the element (by value or pointer-backed `for inout`) and lowers `rest` / `body`.
    #[allow(clippy::too_many_arguments)]
    fn emit_counted_axes(
        &mut self,
        n: NodeId,
        pattern: NodeId,
        iterable: NodeId,
        elem: TypeId,
        rest: &[NodeId],
        body: NodeId,
        outer_head: bool,
        axes: &[(CoreId, CoreId, bool)],
        access: &CountedAccess,
        axis_idx: usize,
        coord_vars: &mut SmallVec<[LocalId; 4]>,
    ) -> Result<CoreId, String> {
        let t = self.tree;
        let unit = self.unit();
        let (start, end, inclusive) = axes[axis_idx];
        let is_outer = axis_idx == 0;
        let is_inner = axis_idx + 1 == axes.len();

        let var = match (t.kind(pattern), access) {
            (K::PatBind | K::Wildcard, CountedAccess::Range)
                if t.kind(pattern) == K::Wildcard || t.kind(t.child(pattern, 0)) == K::None =>
            {
                self.local(pattern, elem)
            }
            _ => {
                let ity = self.ty_of(start);
                self.hidden(pattern, ity, false)
            }
        };
        coord_vars.push(var);

        let is_head = is_outer && outer_head;
        let loop_ty = if is_head {
            let t = self.side.ty(n).unwrap_or(unit);
            if t == self.s.types.never() { unit } else { t }
        } else {
            unit
        };
        let opt_ty = (loop_ty != unit).then_some(loop_ty);
        let id = self.enter_loop(is_head, is_inner, is_head.then_some(self.s.common.for_), opt_ty);
        let loop_body = (|| {
            if !is_inner {
                return self.emit_counted_axes(
                    n,
                    pattern,
                    iterable,
                    elem,
                    rest,
                    body,
                    outer_head,
                    axes,
                    access,
                    axis_idx + 1,
                    coord_vars,
                );
            }
            let mut inner = SmallVec::<[CoreId; 4]>::new();
            let saved_refs = self.ref_locals.len();
            if let CountedAccess::Indexed { it_place, it_local, at, by_ref } = access {
                let ity = self.ty_of(start);
                let mut call_args = SmallVec::<[Arg; 4]>::new();
                let at_self_inout = matches!(
                    self.header(*at),
                    Some(Header::Function(h))
                        if h.params.first().is_some_and(|p| p.mode == crate::types::header::Mode::Inout)
                );
                if at_self_inout {
                    let place = match (it_place, it_local) {
                        (Some(p), _) => *p,
                        (None, Some((l, ty))) => Place { root: Root::Local(*l), fields: CoreRange::EMPTY, ty: *ty },
                        _ => return Err(self.not_yet(iterable, "mutable loop without addressable receiver")),
                    };
                    call_args.push(Arg::Place(place));
                } else {
                    let it_val = match (it_place, it_local) {
                        (Some(p), _) => self.read_place(p, iterable),
                        (None, Some((l, ty))) => self.node(Kind::Local(*l), *ty, iterable),
                        _ => return Err(self.not_yet(iterable, "indexed loop without iterator local")),
                    };
                    call_args.push(Arg::Value(it_val));
                }
                let at_is_variadic = matches!(
                    self.header(*at),
                    Some(Header::Function(h)) if h.params.len() == 2 && h.params[1].variadic.is_some()
                );
                if at_is_variadic {
                    let mut coord_nodes = SmallVec::<[CoreId; 4]>::with_capacity(coord_vars.len());
                    for &cv in coord_vars.iter() {
                        coord_nodes.push(self.node(Kind::Local(cv), ity, pattern));
                    }
                    let items = self.push_items(&coord_nodes);
                    let arr_ty = crate::types::header::fixed_array_type(
                        self.s,
                        ity,
                        CtValue::Int(coord_vars.len() as i128),
                    );
                    let arr = self.node(Kind::Array(items), arr_ty, pattern);
                    call_args.push(Arg::Value(arr));
                } else {
                    for &cv in coord_vars.iter() {
                        call_args.push(Arg::Value(self.node(Kind::Local(cv), ity, pattern)));
                    }
                }
                let args = self.push_args(&call_args);
                let x = self.node(Kind::Call { f: *at, args }, elem, pattern);
                if *by_ref {
                    // `for inout x in xs`: capture the `!llvm.ptr` returned by `indexMut` and bind `x` as a ref-local!
                    let ptr_ty = self.s.types.intern(Type::Ptr { pointee: elem });
                    let addr = self.node(Kind::AddrOf(x), ptr_ty, pattern);
                    let ptr_local = self.hidden(pattern, ptr_ty, false);
                    inner.push(self.node(Kind::Let { local: ptr_local, value: addr }, unit, pattern));
                    self.ref_locals.push((self.current_scope, pattern, ptr_local, elem));
                } else {
                    let mut tests = Tests::default();
                    self.pattern(pattern, x, elem, &mut tests)?;
                    if !tests.conds.is_empty() {
                        return Err(self.not_yet(pattern, "a `for` pattern that can fail"));
                    }
                    for (local, v) in tests.binds {
                        inner.push(self.node(Kind::Let { local, value: v }, unit, pattern));
                    }
                }
            }
            let body_res = self.clauses(n, rest, body, false);
            self.ref_locals.truncate(saved_refs);
            inner.push(body_res?);
            let inner_stmts = self.push_items(&inner);
            Ok::<_, String>(self.node(Kind::Block { stmts: inner_stmts, value: None }, unit, n))
        })();
        let exits = self.leave();
        coord_vars.pop();
        let loop_body = loop_body?;
        Ok(self.node(
            Kind::Counted { id, var, start, end, step: 1, inclusive, body: loop_body, exits: exits || loop_ty != unit },
            loop_ty,
            n,
        ))
    }

    /// What iterating `it` counts when its iterator has `shape` (Rank-N) or `len` (1D) and `index`/`at`/`indexMut`:
    /// `0..shape[0] × ... × 0..shape[R-1]`, or `0..len`.
    fn indexed(&mut self, it: NodeId) -> Result<Option<CountedBounds>, String> {
        let mut pre = SmallVec::<[CoreId; 4]>::new();
        match self.side.iteration(it) {
            Some(Iteration::IndexedNd { iter, shape, at, rank, by_ref }) => {
                let at_mutates = by_ref
                    || matches!(
                        self.header(at),
                        Some(Header::Function(h))
                            if h.params.first().is_some_and(|p| p.mode == crate::types::header::Mode::Inout)
                    );
                let (it_place, it_local, shape_recv) = if by_ref && iter.is_none() {
                    let place = self.place(it)?;
                    let read = self.read_place(&place, it);
                    (Some(place), None, read)
                } else {
                    self.indexed_receiver(it, iter, by_ref, at_mutates, &mut pre)?
                };
                let usize_ty = self.s.types.intern(Type::Index { signed: false });
                let dims_ty = crate::types::header::fixed_array_type(self.s, usize_ty, CtValue::Int(i128::from(rank)));
                let shape_args = self.push_args(&[Arg::Value(shape_recv)]);
                let dims_val = self.node(Kind::Call { f: shape, args: shape_args }, dims_ty, it);
                let dims_local = self.hidden(it, dims_ty, false);
                pre.push(self.node(Kind::Let { local: dims_local, value: dims_val }, self.unit(), it));
                let mut axes = SmallVec::<[(CoreId, CoreId, bool); 4]>::with_capacity(rank as usize);
                for k in 0..u64::from(rank) {
                    let dims_read = self.node(Kind::Local(dims_local), dims_ty, it);
                    let end = self.node(Kind::ArrayElem { base: dims_read, index: k }, usize_ty, it);
                    let start = self.node(Kind::Int(0), usize_ty, it);
                    axes.push((start, end, false));
                }
                Ok(Some(CountedBounds {
                    axes,
                    pre,
                    access: CountedAccess::Indexed { it_place, it_local, at, by_ref },
                }))
            }
            Some(Iteration::Indexed { iter, len, at, by_ref }) => {
                let at_mutates = by_ref
                    || matches!(
                        self.header(at),
                        Some(Header::Function(h))
                            if h.params.first().is_some_and(|p| p.mode == crate::types::header::Mode::Inout)
                    );
                let (it_place, it_local, len_recv) = if by_ref && iter.is_none() {
                    let place = self.place(it)?;
                    let read = self.read_place(&place, it);
                    (Some(place), None, read)
                } else {
                    self.indexed_receiver(it, iter, by_ref, at_mutates, &mut pre)?
                };
                let index_ty = self.call_result(len).ok_or_else(|| self.not_yet(it, "a `len` of no result"))?;
                let args = self.push_args(&[Arg::Value(len_recv)]);
                let end = self.node(Kind::Call { f: len, args }, index_ty, it);
                let start = self.node(Kind::Int(0), index_ty, it);
                Ok(Some(CountedBounds {
                    axes: smallvec::smallvec![(start, end, false)],
                    pre,
                    access: CountedAccess::Indexed { it_place, it_local, at, by_ref },
                }))
            }
            _ => Ok(None),
        }
    }

    /// Evaluates the receiver of an `Indexed`/`IndexedNd` `for` loop. When `iter.is_none()` and
    /// `!at_mutates` and the desugared iterable is a bare immutable parameter (`Kind::Param`), borrows
    /// it directly via `Place` without copying large aggregates (`FixedArray`, structs) into a temp local.
    fn indexed_receiver(
        &mut self,
        it: NodeId,
        iter: Option<EntityId>,
        by_ref: bool,
        at_mutates: bool,
        pre: &mut SmallVec<[CoreId; 4]>,
    ) -> Result<(Option<Place>, Option<(LocalId, TypeId)>, CoreId), String> {
        if iter.is_none() && !at_mutates {
            let v = self.expr(it)?;
            let ty = self.ty_of(v);
            if let Kind::Param(pi) = self.nodes[v.0 as usize].kind
                && self.closure_state.is_none()
                && self.h.params.get(pi as usize).is_some_and(|p| {
                    !matches!(p.mode, crate::types::header::Mode::Inout | crate::types::header::Mode::Out)
                })
            {
                let place = Place { root: Root::Param(pi), fields: CoreRange::EMPTY, ty };
                return Ok((Some(place), None, v));
            }
            let local = self.hidden(it, ty, false);
            pre.push(self.node(Kind::Let { local, value: v }, self.unit(), it));
            let read = self.node(Kind::Local(local), ty, it);
            return Ok((None, Some((local, ty)), read));
        }
        let (local, ty) = self.iterator_with_mode(it, iter, by_ref, at_mutates, pre)?;
        let read = self.node(Kind::Local(local), ty, it);
        Ok((None, Some((local, ty)), read))
    }

    /// Evaluates the iterator for a `for` loop, passing `&iterable` as `Arg::Place` when `iter_fn` takes `inout self`.
    fn iterator_with_mode(
        &mut self,
        iterable: NodeId,
        iter: Option<EntityId>,
        by_ref: bool,
        mutable: bool,
        stmts: &mut impl Extend<CoreId>,
    ) -> Result<(LocalId, TypeId), String> {
        let Some(f) = iter else {
            return self.iterator(iterable, None, mutable, stmts);
        };
        let iter_takes_inout = by_ref
            || matches!(
                self.header(f),
                Some(Header::Function(h))
                    if h.params.first().is_some_and(|p| p.mode == crate::types::header::Mode::Inout)
            );
        let recv_arg = if iter_takes_inout {
            Arg::Place(self.place(iterable)?)
        } else {
            Arg::Value(self.expr(iterable)?)
        };
        let ty = self.call_result(f).ok_or_else(|| self.not_yet(iterable, "an `iter` of no result"))?;
        let ty = if self.s.types.is_open(ty) { self.ty(iterable)? } else { ty };
        let args = self.push_args(&[recv_arg]);
        let v = self.node(Kind::Call { f, args }, ty, iterable);
        let local = self.hidden(iterable, ty, mutable);
        stmts.extend(std::iter::once(self.node(Kind::Let { local, value: v }, self.unit(), iterable)));
        Ok((local, ty))
    }
}
