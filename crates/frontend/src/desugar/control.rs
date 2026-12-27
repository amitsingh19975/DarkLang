//! Control flow (`if` / `#if`, `while`, `for` ranges / indexed / `next` iterators) desugaring for [`Desugarer`].

use smallvec::SmallVec;

use super::core::{
    Arg, CoreId, CoreRange, Kind, LocalId, LoopHints, ParallelAxis, ParallelLoop, ParallelReduction,
    Place, ReduceOp, Root,
};
use super::{Desugarer, Tests, strip_parens};
use crate::check::side::{Iteration, Resolution};
use crate::comptime::value::CtValue;
use crate::ids::{EntityId, TypeId};
use crate::syntax::forms::BuiltinForm;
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
        at_mode_binder: Option<u16>,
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

/// The condition of an `if`'s arm, lowered.
enum Arm {
    Test(CoreId),
    /// Binds names, where it holds or (the flag) where it does not.
    Binding(super::chain::Levels, bool),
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
        let has_else = captures.get(3).is_some_and(|&en| t.kind(en) != K::None);
        let is_opt_if = !has_else && ty != unit && ty != never;
        let opt_ty = is_opt_if.then_some(ty);
        let value_target = has_else || is_opt_if;
        let mut arms: SmallVec<[(NodeId, NodeId, NodeId); 4]> = SmallVec::new();
        arms.push((n, captures[0], captures[1]));
        if let Some(&el) = captures.get(2) {
            for arm in t.nodes(el) {
                let parts: SmallVec<[NodeId; 2]> = t.nodes(arm).collect();
                arms.push((arm, parts[0], parts[1]));
            }
        }
        // `if x !is .some(v) { return }`: nothing else to it, so the names are bound for what follows
        let guard = (ty == unit && !has_else && arms.len() == 1 && self.context_statement.contains(&Some(n))
            && self.side.ty(captures[1]) == Some(never) && self.side.known(captures[0]).is_none())
        .then(|| self.binding_links(captures[0]))
        .flatten()
        .filter(|&(_, negated)| negated);
        if let Some((links, _)) = guard {
            for link in links {
                let level = self.lower_links(&smallvec::smallvec![link])?.pop().expect("a link has a level");
                // (lowered for each link: each leaves by itself, and runs what is deferred)
                let leave = self.expr(captures[1])?;
                let leave = self.discard(leave, n);
                self.guard(level, leave, n);
            }
            return Ok(self.node(Kind::Unit, unit, n));
        }
        let id = self.enter_frame(false, false, Some(self.s.common.if_), opt_ty, value_target);
        let built_res: Result<CoreId, String> = (|| {
            let wrap_arm = |this: &mut Self, body_node: NodeId, at: NodeId| -> Result<CoreId, String> {
                let v = this.expr(body_node)?;
                if ty == unit {
                    return Ok(this.discard(v, at));
                }
                if is_opt_if && this.ty_of(v) != never {
                    let some_idx = this.variant_index(ty, this.s.common.some).unwrap_or(0);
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
                        // a condition that binds names (`x is .some(a)`) still guards the body: the body reads what it
                        // binds, which is declared only where the test holds (a statement `if`; one with a value keeps
                        // the plain body)
                        if ty == unit && has_binding(t, arm.1) {
                            kept.push(arm);
                        } else {
                            otherwise = Some(wrap_arm(self, arm.2, arm.0)?);
                        }
                        decided = true;
                        break;
                    }
                    None => kept.push(arm),
                }
            }
            // in the order written: each arm declares what its condition binds before its body, and the `else` comes last
            let mut built: SmallVec<[(NodeId, Arm, CoreId); 4]> = SmallVec::with_capacity(kept.len());
            for &(at, c, body) in &kept {
                let cond = match self.binding_links(c) {
                    Some((links, negated)) => Arm::Binding(self.lower_links(&links)?, negated),
                    None => Arm::Test(self.expr(c)?),
                };
                let then = wrap_arm(self, body, at)?;
                built.push((at, cond, then));
            }
            if !decided && has_else {
                let v = self.expr(captures[3])?;
                otherwise = Some(if ty == unit { self.discard(v, n) } else { v });
            } else if !decided && is_opt_if {
                let none = self.variant_index(ty, self.s.common.none).unwrap_or(1);
                otherwise = Some(self.node(Kind::Variant { index: none, payload: CoreRange::EMPTY }, ty, n));
            }
            // built from the last arm out, so each `else if` is the `else` of the arm before it
            for (at, cond, then) in built.into_iter().rev() {
                otherwise = Some(match cond {
                    Arm::Test(cond) => self.node(Kind::If { cond, then, otherwise }, ty, at),
                    Arm::Binding(levels, false) => self.chain(levels, then, otherwise, ty, at),
                    // (`!is`: the names are of the `else`)
                    Arm::Binding(levels, true) => {
                        let success = otherwise.unwrap_or_else(|| self.node(Kind::Unit, unit, at));
                        self.chain(levels, success, Some(then), ty, at)
                    }
                });
            }
            Ok(otherwise.unwrap_or_else(|| self.node(Kind::Unit, ty, n)))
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

    /// Extracts compile-time loop optimization hints (`unroll`, `vectorize`, `deterministic`, `device`)
    /// from a loop's optional `with opts` expression (`LoopOptions` / `ParallelOptions`).
    fn extract_loop_hints(&self, opts: NodeId) -> LoopHints {
        let mut hints = LoopHints::default();
        self.collect_loop_hints(opts, &mut hints);
        hints
    }

    fn collect_loop_hints(&self, opts: NodeId, hints: &mut LoopHints) {
        let t = self.tree;
        if t.kind(opts) == K::None {
            return;
        }
        let opts = strip_parens(t, opts);
        if !matches!(t.kind(opts), K::ImplicitStruct | K::StructLit) {
            return;
        }
        let ids = self.s.stores.identifiers();
        for init in t.nodes(opts) {
            if t.kind(init) != K::FieldInit {
                continue;
            }
            let Some(fname) = self.ident(t.child(init, 0)) else { continue };
            let val = strip_parens(t, t.child(init, 1));
            if t.kind(val) == K::None {
                continue;
            }
            match ids.get(fname) {
                "loop" => self.collect_loop_hints(val, hints),
                "unroll" => {
                    if let Some(n) = self.extract_opt_u32(val) {
                        hints.unroll = Some(n);
                    }
                }
                "vectorize" => {
                    if let Some(n) = self.extract_opt_u32(val) {
                        hints.vectorize = Some(n);
                    }
                }
                "deterministic" => {
                    if t.kind(val) == K::Bool
                        && let Some(tok) = t.token(val)
                    {
                        hints.deterministic = self.tokens.get_token_text(tok).as_ref() == "true";
                    }
                }
                _ => {}
            }
        }
    }

    fn extract_opt_u32(&self, n: NodeId) -> Option<u32> {
        let t = self.tree;
        let n = strip_parens(t, n);
        if t.kind(n) == K::Call {
            let callee = t.child(n, 0);
            if t.kind(callee) == K::ImplicitMember
                && let Some(tok) = t.tokens(callee).find(|&tk| self.tokens.get_kind(tk) == crate::syntax::Tok::Identifier)
                && self.tokens.get_token_text(tok).as_ref() == "some"
                && let Some(arg) = t.nodes(n).nth(1)
            {
                let arg = strip_parens(t, arg);
                if t.kind(arg) == K::Int
                    && let Some(at) = t.token(arg)
                {
                    return self.tokens.value_store.get_int(&self.tokens.get_int_literal(at)).to_u32();
                }
            }
        }
        None
    }

    /// `while c [with opts] { }`, `for { }`.
    pub(super) fn while_loop(
        &mut self,
        n: NodeId,
        cond: Option<NodeId>,
        opts: Option<NodeId>,
        checks: Option<NodeId>,
        body: NodeId,
    ) -> Result<CoreId, String> {
        let kw = if cond.is_some() { self.s.common.while_ } else { self.s.common.for_ };
        let unit = self.unit();
        let ty = self.side.ty(n).unwrap_or(unit);
        let ty = if ty == self.s.types.never() { unit } else { ty };
        let opt_ty = (cond.is_some() && ty != unit).then_some(ty);
        let hints = opts.map(|o| self.extract_loop_hints(o)).unwrap_or_default();
        let body = self.unwrap_loop_body(body);
        let id = self.enter_loop(true, true, Some(kw), opt_ty);
        // `while x is .some(v)`: a loop that is left where the test fails, with the names declared in what it guards
        let tested = cond.is_some();
        let mut levels = None;
        let cond = match cond {
            Some(c) => match self.binding_links(c) {
                Some((links, false)) => {
                    levels = Some(self.lower_links(&links)?);
                    None
                }
                _ => Some(self.expr(c)?),
            },
            None => None,
        };
        // (checked in the order they are run: what the header says, then the body)
        let checks = self.loop_checks(n, checks);
        let body = self.block(body).map(|b| self.discard(b, n));
        let mut exits = self.leave();
        let (checks, mut body) = (checks?, body?);
        // the header's checks need a header of their own, which only a loop of jumps has
        if let Some(checks) = checks {
            let stmts = self.push_items(&[checks, body]);
            body = self.node(Kind::Block { stmts, value: None }, unit, n);
            exits = true;
        }
        if let Some(levels) = levels {
            let value = opt_ty.map(|opt| {
                let none = self.variant_index(opt, self.s.common.none).unwrap_or(1);
                self.node(Kind::Variant { index: none, payload: CoreRange::EMPTY }, opt, n)
            });
            let leave = self.node(Kind::Break { to: id, value }, self.s.types.never(), n);
            body = self.chain(levels, body, Some(leave), unit, n);
            exits = true;
        }
        exits |= self.proved() && tested;
        // a loop with a value (`break v`) is left by its `break`s
        let node = self.node(Kind::While { id, cond, body, exits: exits || ty != unit }, ty, n);
        if !hints.is_empty() {
            self.loop_hints.push((node, hints));
        }
        Ok(node)
    }

    /// `for p in it, q in jt [with opts] { }`: a loop per clause, the later inside the earlier; a `break` leaves them all.
    pub(super) fn for_loop(&mut self, n: NodeId) -> Result<CoreId, String> {
        let t = self.tree;
        let captures: SmallVec<[NodeId; 3]> = t.nodes(n).collect();
        // (a `for` declared with other parts than the standard one has)
        let &[clauses, opts, checks, body] = captures.as_slice() else {
            return Err(self.not_yet(n, "a `for` form of another shape"));
        };
        let hints = self.extract_loop_hints(opts);
        let body = self.unwrap_loop_body(body);
        let clauses: SmallVec<[NodeId; 2]> = t.nodes(clauses).collect();
        let written = t.nodes(checks).next().is_some();
        let single_range = clauses.len() == 1 && {
            let ty = self.ty(t.child(clauses[0], 1))?;
            matches!(self.s.types.get(ty), Type::Nominal { entity, .. }
                if Some(*entity) == self.s.well_known.range || Some(*entity) == self.s.well_known.range_inclusive)
        };
        if written && !single_range {
            return Err(self.not_yet(checks, "`invariant`, `decreases` or `increases` on a `for` that is not over one range"));
        }
        self.pending_checks = Some(checks);
        let out = self.clauses(n, &clauses, body, true)?;
        if !hints.is_empty() {
            // Attach hints to the outermost Counted/While loop node (which may sit inside a Block of pre-stmts).
            let target = match &self.nodes[out.0 as usize].kind {
                Kind::Block { stmts, value } => {
                    value.or_else(|| self.items[stmts.as_usize_range()].last().copied()).unwrap_or(out)
                }
                _ => out,
            };
            self.loop_hints.push((target, hints));
        }
        Ok(out)
    }

    /// What the header of a loop checks, from its `invariant`, `decreases` and `increases`; where the function is to be proved
    /// there is one even when none is written, for what the loop itself can say.
    /// An [`Kind::Assert`] that says something other than to check `cond`, named by `tag`: whatever walks the body sees what
    /// it reads.
    fn clause_node(&mut self, tag: &'static str, cond: CoreId, msg: Option<CoreId>, n: NodeId) -> CoreId {
        let unit = self.unit();
        self.node(Kind::Assert { cond, msg, loc: None, labels: Box::default(), clause: Some(tag), stripped: false }, unit, n)
    }

    fn loop_checks(&mut self, n: NodeId, list: Option<NodeId>) -> Result<Option<CoreId>, String> {
        let t = self.tree;
        let unit = self.unit();
        let mut checks = SmallVec::<[CoreId; 4]>::new();
        for clause in list.into_iter().flat_map(|list| t.nodes(list)) {
            let parts: SmallVec<[NodeId; 2]> = t.nodes(clause).collect();
            let value = self.expr(parts[0])?;
            let word = self.tokens.get_token_text(t.token(clause).expect("a clause's word"));
            let bound = parts.get(1).copied().filter(|&b| t.kind(b) != K::None);
            let (tag, bound) = match (word.as_ref(), bound) {
                ("invariant", _) => ("contract.requires", None),
                ("decreases", _) => ("measureDown", None),
                (_, None) => ("measureUp", None),
                (_, Some(bound)) => ("measureUpTo", Some(self.expr(bound)?)),
            };
            checks.push(self.clause_node(tag, value, bound, clause));
        }
        if checks.is_empty() && !self.proved() {
            return Ok(None);
        }
        let stmts = self.push_items(&checks);
        let block = self.node(Kind::Block { stmts, value: None }, unit, n);
        Ok(Some(self.clause_node("loopChecks", block, None, n)))
    }

    fn clauses(&mut self, n: NodeId, clauses: &[NodeId], body: NodeId, head: bool) -> Result<CoreId, String> {
        let t = self.tree;
        let Some((&clause, rest)) = clauses.split_first() else {
            let body = self.block(body)?;
            return Ok(self.discard(body, n));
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
        let Some(Iteration::Next { iter, iter_mode_binder, iter_access, next }) = self.side.iteration(iterable) else {
            return Err(self.not_yet(iterable, "a `for` over a value the checker found no iteration for"));
        };
        let (it_local, it_ty) = self.iterator_with_mode(iterable, iter, iter_mode_binder, iter_access, true, &mut stmts)?;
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
            let stop_val = opt_ty.map(|ot| {
                let index = self.variant_index(ot, self.s.common.none).unwrap_or(1);
                self.node(Kind::Variant { index, payload: CoreRange::EMPTY }, ot, iterable)
            });
            let stop = self.node(Kind::Break { to: id, value: stop_val }, unit, iterable);
            inner.push(self.node(Kind::If { cond: none, then: stop, otherwise: None }, unit, iterable));
            let x = self.node(Kind::Payload { value: read, index: some, field: 0 }, elem, pattern);
            let mut tests = Tests::default();
            self.pattern(pattern, x, elem, &mut tests)?;
            if !tests.conds.is_empty() {
                let cond = self.all(&tests.conds, pattern);
                let mut then_stmts: SmallVec<[CoreId; 4]> = SmallVec::new();
                for (local, v) in tests.binds {
                    then_stmts.push(self.node(Kind::Let { local, value: v }, unit, pattern));
                }
                then_stmts.push(self.clauses(n, rest, body, false)?);
                let then_range = self.push_items(&then_stmts);
                let then_blk = self.node(Kind::Block { stmts: then_range, value: None }, unit, n);
                inner.push(self.node(Kind::If { cond, then: then_blk, otherwise: None }, unit, pattern));
            } else {
                for (local, v) in tests.binds {
                    inner.push(self.node(Kind::Let { local, value: v }, unit, pattern));
                }
                inner.push(self.clauses(n, rest, body, false)?);
            }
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
        // (read here, where the counter has its name and the body has not yet run)
        let checks = self.pending_checks.map(|list| self.loop_checks(n, Some(list)));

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
            if let CountedAccess::Indexed { it_place, it_local, at, at_mode_binder, by_ref } = access {
                let ity = self.ty_of(start);
                let mut call_args = SmallVec::<[Arg; 4]>::new();
                let at_self_inout = (*by_ref && at_mode_binder.is_some())
                    || matches!(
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
                if let Some(binder) = *at_mode_binder {
                    call_args.push(Arg::ModeBind { binder, access: u8::from(*by_ref) });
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
                        let cond = self.all(&tests.conds, pattern);
                        let mut then_stmts: SmallVec<[CoreId; 4]> = SmallVec::new();
                        for (local, v) in tests.binds {
                            then_stmts.push(self.node(Kind::Let { local, value: v }, unit, pattern));
                        }
                        let body_res = self.clauses(n, rest, body, false);
                        self.ref_locals.truncate(saved_refs);
                        then_stmts.push(body_res?);
                        let then_range = self.push_items(&then_stmts);
                        let then_blk = self.node(Kind::Block { stmts: then_range, value: None }, unit, n);
                        inner.push(self.node(Kind::If { cond, then: then_blk, otherwise: None }, unit, pattern));
                        let inner_stmts = self.push_items(&inner);
                        return Ok::<_, String>(self.node(Kind::Block { stmts: inner_stmts, value: None }, unit, n));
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
        let mut loop_body = loop_body?;
        let checks = match checks {
            Some(checks) => checks?,
            None => None,
        };
        if let Some(checks) = checks {
            let stmts = self.push_items(&[checks, loop_body]);
            loop_body = self.node(Kind::Block { stmts, value: None }, unit, n);
        }
        Ok(self.node(
            Kind::Counted { id, var, start, end, step: 1, inclusive, body: loop_body, exits: exits || loop_ty != unit || checks.is_some() },
            loop_ty,
            n,
        ))
    }

    /// What iterating `it` counts when its iterator has `shape` (Rank-N) or `len` (1D) and `index`/`at`/`indexMut`:
    /// `0..shape[0] × ... × 0..shape[R-1]`, or `0..len`.
    fn indexed(&mut self, it: NodeId) -> Result<Option<CountedBounds>, String> {
        let mut pre = SmallVec::<[CoreId; 4]>::new();
        match self.side.iteration(it) {
            Some(Iteration::IndexedNd {
                iter,
                iter_mode_binder,
                iter_access,
                shape,
                at,
                at_mode_binder,
                rank,
                by_ref,
            }) => {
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
                    self.indexed_receiver(it, iter, iter_mode_binder, iter_access, at_mutates, &mut pre)?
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
                    access: CountedAccess::Indexed { it_place, it_local, at, at_mode_binder, by_ref },
                }))
            }
            Some(Iteration::Indexed {
                iter,
                iter_mode_binder,
                iter_access,
                len,
                at,
                at_mode_binder,
                by_ref,
            }) => {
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
                    self.indexed_receiver(it, iter, iter_mode_binder, iter_access, at_mutates, &mut pre)?
                };
                let index_ty = self.call_result(len).ok_or_else(|| self.not_yet(it, "a `len` of no result"))?;
                let args = self.push_args(&[Arg::Value(len_recv)]);
                let end = self.node(Kind::Call { f: len, args }, index_ty, it);
                let start = self.node(Kind::Int(0), index_ty, it);
                Ok(Some(CountedBounds {
                    axes: smallvec::smallvec![(start, end, false)],
                    pre,
                    access: CountedAccess::Indexed { it_place, it_local, at, at_mode_binder, by_ref },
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
        iter_mode_binder: Option<u16>,
        iter_access: u8,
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
        let (local, ty) = self.iterator_with_mode(it, iter, iter_mode_binder, iter_access, at_mutates, pre)?;
        let read = self.node(Kind::Local(local), ty, it);
        Ok((None, Some((local, ty)), read))
    }

    /// Evaluates the iterator for a `for` loop, passing `&iterable` as `Arg::Place` when `iter_fn` takes `inout self`.
    fn iterator_with_mode(
        &mut self,
        iterable: NodeId,
        iter: Option<EntityId>,
        iter_mode_binder: Option<u16>,
        iter_access: u8,
        mutable: bool,
        stmts: &mut impl Extend<CoreId>,
    ) -> Result<(LocalId, TypeId), String> {
        let Some(f) = iter else {
            return self.iterator(iterable, None, mutable, stmts);
        };
        let iter_takes_inout = iter_access == 1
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
        let args = if let Some(binder) = iter_mode_binder {
            self.push_args(&[recv_arg, Arg::ModeBind { binder, access: iter_access }])
        } else {
            self.push_args(&[recv_arg])
        };
        let v = self.node(Kind::Call { f, args }, ty, iterable);
        let local = self.hidden(iterable, ty, mutable);
        stmts.extend(std::iter::once(self.node(Kind::Let { local, value: v }, self.unit(), iterable)));
        Ok((local, ty))
    }

    /// Desugars `for.parallel p in it, ... [with opts] { ... [for.reduce { ... }] ... }` into
    /// `Kind::Parallel`, collecting reduction targets (`+=`, `*=`, `&=`, `|=`, `^=`) and allocating
    /// thread-private per-iteration accumulators.
    pub(super) fn for_parallel(&mut self, n: NodeId) -> Result<CoreId, String> {
        let t = self.tree;
        let unit = self.unit();
        let captures: SmallVec<[NodeId; 3]> = t.nodes(n).collect();
        let (clauses_node, opts_node, raw_body) = (captures[0], captures[1], captures[2]);
        let hints = self.extract_loop_hints(opts_node);
        let body = self.unwrap_loop_body(raw_body);
        let clauses: SmallVec<[NodeId; 4]> = t.nodes(clauses_node).collect();

        let mut pre_stmts: SmallVec<[CoreId; 4]> = SmallVec::new();
        let mut axes: Vec<ParallelAxis> = Vec::new();
        let mut clause_binds: SmallVec<[(NodeId, TypeId, CountedAccess, SmallVec<[LocalId; 4]>); 4]> =
            SmallVec::new();

        for &clause in &clauses {
            let parts: SmallVec<[NodeId; 2]> = t.nodes(clause).collect();
            let (pattern, iterable) = (parts[0], parts[1]);
            let elem = self.side.ty(pattern).ok_or_else(|| self.not_yet(pattern, "a parallel loop pattern of no type"))?;
            let counted = match self.range(iterable)? {
                Some(r) => Some(r),
                None => self.indexed(iterable)?,
            };
            let Some(CountedBounds { axes: caxes, pre, access }) = counted else {
                return Err(self.not_yet(iterable, "a `for.parallel` over a non-counted iterator"));
            };
            pre_stmts.extend(pre);
            let mut coord_vars: SmallVec<[LocalId; 4]> = SmallVec::new();
            for (start, end, inclusive) in caxes {
                let var_ty = self.ty_of(start);
                let var = self.hidden(pattern, var_ty, false);
                axes.push(ParallelAxis { var, start, end, step: 1, inclusive });
                coord_vars.push(var);
            }
            clause_binds.push((pattern, elem, access, coord_vars));
        }

        // Snapshot local count BEFORE allocating per-iteration locals & reduction accumulators so
        // lowering allocates all body-private locals inside the `scf.parallel` region (thread-private).
        let body_local_start = self.locals.len();

        // Pre-scan `for.reduce` blocks inside `body` to discover all reduced outer locals.
        let reduce_mark = self.parallel_reduces.len();
        let mut reductions: Vec<ParallelReduction> = Vec::new();
        self.scan_parallel_reductions(body, &mut reductions)?;

        // Desugar body preamble (binding each clause's pattern from its induction variables) + body.
        let saved_refs = self.ref_locals.len();
        let body_res: Result<CoreId, String> = (|| {
            let mut inner: SmallVec<[CoreId; 8]> = SmallVec::new();
            for (pattern, elem, access, coord_vars) in &clause_binds {
                match access {
                    CountedAccess::Range => {
                        let var = coord_vars[0];
                        let x = self.node(Kind::Local(var), *elem, *pattern);
                        let mut tests = Tests::default();
                        self.pattern(*pattern, x, *elem, &mut tests)?;
                        if !tests.conds.is_empty() {
                            return Err(self.not_yet(*pattern, "a `for.parallel` pattern that can fail"));
                        }
                        for (local, v) in tests.binds {
                            inner.push(self.node(Kind::Let { local, value: v }, unit, *pattern));
                        }
                    }
                    CountedAccess::Indexed { it_place, it_local, at, at_mode_binder, by_ref } => {
                        let mut call_args = SmallVec::<[Arg; 6]>::with_capacity(2 + coord_vars.len());
                        if let Some(place) = *it_place {
                            call_args.push(Arg::Place(place));
                        } else if let Some((it_l, it_ty)) = *it_local {
                            let recv_is_place = *by_ref
                                || matches!(
                                    self.header(*at),
                                    Some(Header::Function(h))
                                        if h.params.first().is_some_and(|p| p.mode == crate::types::header::Mode::Inout)
                                );
                            if recv_is_place {
                                let p = Place { root: Root::Local(it_l), fields: CoreRange::EMPTY, ty: it_ty };
                                call_args.push(Arg::Place(p));
                            } else {
                                call_args.push(Arg::Value(self.node(Kind::Local(it_l), it_ty, *pattern)));
                            }
                        }
                        let ity = self.locals[coord_vars[0].0 as usize].ty;
                        if coord_vars.len() > 1 {
                            let mut coord_nodes = SmallVec::<[CoreId; 4]>::with_capacity(coord_vars.len());
                            for &cv in coord_vars.iter() {
                                coord_nodes.push(self.node(Kind::Local(cv), ity, *pattern));
                            }
                            let items = self.push_items(&coord_nodes);
                            let arr_ty = crate::types::header::fixed_array_type(
                                self.s,
                                ity,
                                CtValue::Int(coord_vars.len() as i128),
                            );
                            let arr = self.node(Kind::Array(items), arr_ty, *pattern);
                            call_args.push(Arg::Value(arr));
                        } else {
                            call_args.push(Arg::Value(self.node(Kind::Local(coord_vars[0]), ity, *pattern)));
                        }
                        if let Some(binder) = *at_mode_binder {
                            call_args.push(Arg::ModeBind { binder, access: u8::from(*by_ref) });
                        }
                        let args = self.push_args(&call_args);
                        let x = self.node(Kind::Call { f: *at, args }, *elem, *pattern);
                        if *by_ref {
                            let ptr_ty = self.s.types.intern(Type::Ptr { pointee: *elem });
                            let addr = self.node(Kind::AddrOf(x), ptr_ty, *pattern);
                            let ptr_local = self.hidden(*pattern, ptr_ty, false);
                            inner.push(self.node(Kind::Let { local: ptr_local, value: addr }, unit, *pattern));
                            self.ref_locals.push((self.current_scope, *pattern, ptr_local, *elem));
                        } else {
                            let mut tests = Tests::default();
                            self.pattern(*pattern, x, *elem, &mut tests)?;
                            if !tests.conds.is_empty() {
                                return Err(self.not_yet(*pattern, "a `for.parallel` pattern that can fail"));
                            }
                            for (local, v) in tests.binds {
                                inner.push(self.node(Kind::Let { local, value: v }, unit, *pattern));
                            }
                        }
                    }
                }
            }
            let body = self.block(body)?;
            inner.push(self.discard(body, n));
            let stmts = self.push_items(&inner);
            Ok(self.node(Kind::Block { stmts, value: None }, unit, n))
        })();
        self.ref_locals.truncate(saved_refs);
        self.parallel_reduces.truncate(reduce_mark);
        let body_core = body_res?;

        let body_locals: Box<[LocalId]> = (body_local_start..self.locals.len())
            .map(|i| LocalId(i as u32))
            .collect();
        let par_node = self.node(
            Kind::Parallel(Box::new(ParallelLoop {
                axes: axes.into_boxed_slice(),
                reductions: reductions.into_boxed_slice(),
                body_locals,
                body: body_core,
                hints,
            })),
            unit,
            n,
        );
        if pre_stmts.is_empty() {
            Ok(par_node)
        } else {
            pre_stmts.push(par_node);
            let stmts = self.push_items(&pre_stmts);
            Ok(self.node(Kind::Block { stmts, value: None }, unit, n))
        }
    }

    /// Recursively scans `node` for `for.reduce` blocks belonging to the current `for.parallel` loop
    /// (stopping at nested `for.parallel` loops) and registers each reduced outer local.
    fn scan_parallel_reductions(
        &mut self,
        node: NodeId,
        out: &mut Vec<ParallelReduction>,
    ) -> Result<(), String> {
        let t = self.tree;
        if t.kind(node) == K::Form {
            match t.builtin_form(node) {
                Some(BuiltinForm::ForParallel) => return Ok(()),
                Some(BuiltinForm::ForReduce) => {
                    if let Some(body) = t.nodes(node).next() {
                        let stmts: SmallVec<[NodeId; 4]> = if t.kind(body) == K::Block {
                            t.nodes(body).collect()
                        } else {
                            smallvec::smallvec![body]
                        };
                        for st in stmts {
                            self.register_reduction_stmt(st, out)?;
                        }
                    }
                    return Ok(());
                }
                _ => {}
            }
        }
        let children: SmallVec<[NodeId; 4]> = t.nodes(node).collect();
        for c in children {
            self.scan_parallel_reductions(c, out)?;
        }
        Ok(())
    }

    fn register_reduction_stmt(
        &mut self,
        st: NodeId,
        out: &mut Vec<ParallelReduction>,
    ) -> Result<(), String> {
        let t = self.tree;
        let st = strip_parens(t, st);
        // Compound assignment `acc += expr`, `acc *= expr`, `acc &= expr`, `acc |= expr`, `acc ^= expr`.
        if t.kind(st) == K::Binary
            && let Some(op_tok) = t.token(st)
        {
            let op_txt = self.tokens.get_token_text(op_tok);
            let op = match op_txt.as_ref() {
                "+=" => Some(ReduceOp::Add),
                "*=" => Some(ReduceOp::Mul),
                "&=" => Some(ReduceOp::BitAnd),
                "|=" => Some(ReduceOp::BitOr),
                "^=" => Some(ReduceOp::BitXor),
                _ => None,
            };
            if let Some(op) = op {
                let lhs = strip_parens(t, t.child(st, 0));
                if t.kind(lhs) == K::Name
                    && let Resolution::Local(decl) = self.side.res(lhs)
                    && let Some(target) = self.lookup_local(decl)
                {
                    if let Some(&(_, _, _, existing_op, _)) =
                        self.parallel_reduces.iter().find(|&&(d, _, _, _, _)| d == decl)
                    {
                        if existing_op != op {
                            return Err(self.not_yet(st, "conflicting reduction operators on the same variable"));
                        }
                        return Ok(());
                    }
                    let ty = self.locals[target.0 as usize].ty;
                    self.locals[target.0 as usize].assigned = true;
                    let contrib_local = self.hidden(st, ty, true);
                    self.parallel_reduces.push((decl, target, contrib_local, op, ty));
                    out.push(ParallelReduction { target, ty, op, contrib_local });
                    return Ok(());
                }
            }
        }
        Err(self.not_yet(st, "a `for.reduce` statement other than `+=`, `*=`, `&=`, `|=`, or `^=` on an outer local"))
    }

    /// Desugars `for.reduce { ... }` inside `for.parallel`, redirecting compound updates of reduced
    /// outer locals onto their per-iteration accumulator slots.
    pub(super) fn for_reduce(&mut self, n: NodeId) -> Result<CoreId, String> {
        let Some(body) = self.tree.nodes(n).next() else {
            return Ok(self.node(Kind::Unit, self.unit(), n));
        };
        let saved = self.in_reduce;
        self.in_reduce = true;
        let res = if self.tree.kind(body) == K::Block {
            self.block(body)
        } else {
            self.stmt(body)
        };
        self.in_reduce = saved;
        res
    }
}

/// Whether `n` declares a name in a pattern (`x is .some(a)`).
pub(super) fn has_binding(t: &crate::syntax::Tree, n: NodeId) -> bool {
    t.kind(n) == K::PatBind || t.nodes(n).any(|c| has_binding(t, c))
}
