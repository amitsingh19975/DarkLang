//! Control-flow lowering for [`FnCx`]: `affine.for` / `affine.if`, `scf.for` / `scf.while`, `cf` loops and branches,
//! and `Scope` blocks (`match`, labeled blocks).

use dark_lang_dil::builder::prelude::*;
use smallvec::SmallVec;

use super::{FnCx, Lowerer, Slot};
use crate::comptime::value::CtValue;
use crate::desugar::core::{Arg, CoreId, Kind, LocalId, LoopHints, LoopId, ParallelLoop, ReduceOp, Root};
use crate::ids::TypeId;
use crate::syntax::NodeId;
use crate::types::ty::Type;

/// Where a loop's `continue` and `break` go, when it is `cf` blocks (a scope's `next` is its exit too); `value`: its exit
/// takes the value a `break` gives.
#[derive(Clone, Copy)]
pub(crate) struct Targets {
    pub(super) next: Block,
    pub(super) exit: Block,
    pub(super) value: bool,
    pub(super) dst_ptr: Option<Value>,
    /// A `match` or labeled block in a structured loop's body: its exit also takes the loop-carried locals
    /// (`iter_arg_locals`), after its value, so a path that rebound one hands its value on.
    pub(super) carried: bool,
}

/// A counted loop's parts.
#[derive(Clone, Copy)]
pub(super) struct Counted {
    pub(super) var: LocalId,
    pub(super) start: CoreId,
    pub(super) end: CoreId,
    pub(super) step: i128,
    pub(super) inclusive: bool,
}

/// An affine expression over loop counters: `constant + Σ coef * counter`.
#[derive(Clone, Default, Debug)]
struct Linear {
    constant: i128,
    terms: SmallVec<[(LocalId, i128); 2]>,
}

impl Linear {
    fn add(&self, other: &Linear) -> Linear {
        let mut out = self.clone();
        out.constant += other.constant;
        for &(l, c) in &other.terms {
            match out.terms.iter_mut().find(|(m, _)| *m == l) {
                Some((_, k)) => *k += c,
                None => out.terms.push((l, c)),
            }
        }
        out.terms.retain(|(_, k)| *k != 0);
        out
    }

    fn sub(&self, other: &Linear) -> Linear {
        self.add(&other.scale(-1))
    }

    fn scale(&self, k: i128) -> Linear {
        Linear {
            constant: self.constant * k,
            terms: self.terms.iter().map(|&(l, c)| (l, c * k)).filter(|(_, c)| *c != 0).collect(),
        }
    }
}

/// Arithmetic/comparison operators recognized in affine conditions (matched by `IdentifierId`, zero string lookups).
#[derive(Clone, Copy, PartialEq, Eq)]
enum AffineOp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
    Add,
    Sub,
    Mul,
}

impl<'a> FnCx<'a> {
    /// `if`: `cf` branches to a join block that takes the value; inside `scf.execute_region` where the region must stay one
    /// block; inside an affine loop, an affine condition becomes `affine.if`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn if_(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        ty: TypeId,
        cond: CoreId,
        then: CoreId,
        otherwise: Option<CoreId>,
    ) -> Result<Option<Value>, String> {
        // inside an affine loop, an affine condition keeps the body affine
        if self.affine_depth > 0
            && self.iter_arg_locals.is_empty()
            && let Some((constraints, swap)) = self.affine_condition(cond)
        {
            let (first, second) = if swap { (otherwise, Some(then)) } else { (Some(then), otherwise) };
            return self.affine_branches(lw, b, source, at, ty, &constraints, first, second);
        }
        if !self.single_block {
            return self.branches(lw, b, source, at, ty, cond, then, otherwise);
        }
        let result_ty = self.ir(lw, at, ty)?;
        let mut results: SmallVec<[Ty; 4]> = result_ty.into_iter().collect();
        let carried_locals: SmallVec<[LocalId; 4]> = self.iter_arg_locals.clone();
        for &l in &carried_locals {
            if let Slot::Value(v) = self.slots[l.0 as usize] {
                results.push(v.ty());
            }
        }
        let mut failed = None;
        let saved = (self.single_block, self.top);
        (self.single_block, self.top) = (false, false);
        let out = b.execute_region(&results, |b| match self.branches(lw, b, source, at, ty, cond, then, otherwise) {
            Ok(v) => {
                let mut vals: SmallVec<[Value; 4]> = SmallVec::new();
                if let Some(v) = v {
                    vals.push(v);
                }
                for &l in &carried_locals {
                    if let Slot::Value(cv) = self.slots[l.0 as usize] {
                        vals.push(cv);
                    }
                }
                vals.into_iter().collect::<Values>()
            }
            Err(e) => {
                failed = Some(e);
                Values::new()
            }
        });
        (self.single_block, self.top) = saved;
        if let Some(e) = failed {
            return Err(e);
        }
        let offset = usize::from(result_ty.is_some());
        for (k, &l) in carried_locals.iter().enumerate() {
            if let Some(&v) = out.get(offset + k) {
                self.slots[l.0 as usize] = Slot::Value(v);
            }
        }
        Ok(if result_ty.is_some() { out.iter().next().copied() } else { None })
    }

    /// The loop-carried locals (`iter_arg_locals`) held as values: what a region inside a loop body gives back after its
    /// own results, so a block argument one of its paths made is not read past it.
    fn carried_value_locals(&self) -> SmallVec<[LocalId; 4]> {
        self.iter_arg_locals.iter().copied().filter(|l| matches!(self.slots[l.0 as usize], Slot::Value(_))).collect()
    }

    /// The current values of `locals`, as the region's last results.
    fn carried_values(&self, locals: &[LocalId]) -> SmallVec<[Value; 4]> {
        locals
            .iter()
            .filter_map(|l| match self.slots[l.0 as usize] {
                Slot::Value(v) => Some(v),
                _ => None,
            })
            .collect()
    }

    /// The loop-carried values a jump to `targets`' exit hands on, when that exit takes them.
    pub(super) fn exit_carried(&self, targets: Option<Targets>) -> SmallVec<[Value; 4]> {
        match targets {
            Some(t) if t.carried => self.carried_values(&self.carried_value_locals()),
            _ => SmallVec::new(),
        }
    }

    /// After a region: each of `locals` is the region's result at `offset + k`.
    fn rebind_carried(&mut self, locals: &[LocalId], out: &Values, offset: usize) {
        for (k, &l) in locals.iter().enumerate() {
            if let Some(&v) = out.get(offset + k) {
                self.slots[l.0 as usize] = Slot::Value(v);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn branches(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        ty: TypeId,
        cond: CoreId,
        then: CoreId,
        otherwise: Option<CoreId>,
    ) -> Result<Option<Value>, String> {
        // a condition made of tests (`&&`, `||`, `x is p`) is jumps to the arms; any other is a value to branch on
        let c = if self.chooses_branches(cond) {
            None
        } else {
            Some(self.lower(lw, b, source, cond)?.ok_or_else(|| self.not_yet(at, "a condition of no value"))?)
        };
        let result = self.ir(lw, at, ty)?;
        let carried_locals: SmallVec<[LocalId; 4]> = self.iter_arg_locals.clone();
        let pre_carried: SmallVec<[Value; 4]> = carried_locals
            .iter()
            .filter_map(|&l| match self.slots[l.0 as usize] {
                Slot::Value(v) => Some(v),
                _ => None,
            })
            .collect();
        let mut args: SmallVec<[Ty; 4]> = result.into_iter().collect();
        for &v in &pre_carried {
            args.push(v.ty());
        }
        let then_block = b.block(&[]);
        let else_block = otherwise.map(|_| b.block(&[]));
        // the join: made now when the `else` edge goes to it, else when a branch first falls through
        let mut join = if else_block.is_none() { Some(b.block(&args)) } else { None };
        let false_edge = else_block.or(join).expect("an else edge");
        let false_args: &[Value] = if else_block.is_none() { &pre_carried } else { &[] };
        match c {
            Some(c) => b.cond_br(c, (then_block, &[]), (false_edge, false_args)),
            None => {
                let no = b.block(&[]);
                self.branch_on(lw, b, source, cond, then_block, no)?;
                b.at(no);
                b.br(false_edge, false_args);
            }
        }
        for (block, arm) in std::iter::once((then_block, then)).chain(else_block.zip(otherwise)) {
            for (&l, &pv) in carried_locals.iter().zip(&pre_carried) {
                self.slots[l.0 as usize] = Slot::Value(pv);
            }
            b.at(block);
            let v = self.lower(lw, b, source, arm)?;
            if !b.is_terminated() {
                let target = *join.get_or_insert_with(|| b.block(&args));
                let mut values: SmallVec<[Value; 4]> =
                    if result.is_some() { v.into_iter().collect() } else { SmallVec::new() };
                for &l in &carried_locals {
                    if let Slot::Value(cv) = self.slots[l.0 as usize] {
                        values.push(cv);
                    }
                }
                b.br(target, &values);
            }
        }
        match join {
            Some(j) => {
                b.at(j);
                let offset = usize::from(result.is_some());
                for (k, &l) in carried_locals.iter().enumerate() {
                    self.slots[l.0 as usize] = Slot::Value(b.block_arg(j, offset + k));
                }
                Ok(result.map(|_| b.block_arg(j, 0)))
            }
            // every branch left: what follows isn't reached
            None => Ok(None),
        }
    }

    /// Whether `cond` chooses between tests (`a && b`, `a || b`, `x is p` that binds): [`Self::branch_on`] lowers it.
    pub(super) fn chooses_branches(&self, cond: CoreId) -> bool {
        match &self.core.node(cond).kind {
            Kind::If { otherwise: Some(_), .. } => true,
            Kind::Not(c) => self.chooses_branches(*c),
            Kind::Block { value: Some(v), .. } => self.chooses_branches(*v),
            _ => false,
        }
    }

    /// Goes to `yes` where `cond` holds and to `no` where it doesn't, without making it a value first. What a pattern
    /// binds is then stored on the only way to where it is read; joining the two ways into a `bool` and testing that
    /// would leave a path, as the ownership checks see it, on which a bound buffer was never stored.
    fn branch_on(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        cond: CoreId,
        yes: Block,
        no: Block,
    ) -> Result<(), String> {
        let core = self.core;
        let at = core.node(cond).at;
        match &core.node(cond).kind {
            Kind::If { cond, then, otherwise: Some(otherwise) } => {
                let (first, second) = (b.block(&[]), b.block(&[]));
                self.branch_on(lw, b, source, *cond, first, second)?;
                b.at(first);
                self.branch_on(lw, b, source, *then, yes, no)?;
                b.at(second);
                self.branch_on(lw, b, source, *otherwise, yes, no)
            }
            Kind::Not(c) => self.branch_on(lw, b, source, *c, no, yes),
            Kind::Bool(v) => {
                b.br(if *v { yes } else { no }, &[]);
                Ok(())
            }
            Kind::Block { stmts, value: Some(value) } => {
                for &st in core.items(*stmts) {
                    if b.is_terminated() {
                        return Ok(());
                    }
                    self.lower(lw, b, source, st)?;
                }
                if b.is_terminated() {
                    return Ok(());
                }
                self.branch_on(lw, b, source, *value, yes, no)
            }
            _ => {
                let v = self.lower(lw, b, source, cond)?.ok_or_else(|| self.not_yet(at, "a condition of no value"))?;
                if !b.is_terminated() {
                    b.cond_br(v, (yes, &[]), (no, &[]));
                }
                Ok(())
            }
        }
    }

    /// `affine.if`: `first` where the constraints hold, `second` where they don't; each region stays one block.
    #[allow(clippy::too_many_arguments)]
    fn affine_branches(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        ty: TypeId,
        constraints: &[(Linear, bool)],
        first: Option<CoreId>,
        second: Option<CoreId>,
    ) -> Result<Option<Value>, String> {
        // the dimensions: the counters the constraints name, in order
        let mut dims: SmallVec<[LocalId; 4]> = SmallVec::new();
        for (lin, _) in constraints {
            for &(l, _) in &lin.terms {
                if !dims.contains(&l) {
                    dims.push(l);
                }
            }
        }
        let operands: SmallVec<[Value; 4]> = dims.iter().map(|l| self.ivs[l]).collect();
        let set = b.affine_set(dims.len() as u32, 0, |e| {
            constraints
                .iter()
                .map(|(lin, eq)| {
                    let mut acc = e.c(lin.constant as i64);
                    for &(l, coef) in &lin.terms {
                        let pos = dims.iter().position(|d| *d == l).expect("a dimension") as u32;
                        let mut term = e.d(pos);
                        if coef != 1 {
                            let k = e.c(coef as i64);
                            term = e.mul(term, k);
                        }
                        acc = e.add(acc, term);
                    }
                    (acc, *eq)
                })
                .collect()
        });
        let results: SmallVec<[Ty; 1]> = self.ir(lw, at, ty)?.into_iter().collect();
        let has_value = !results.is_empty();
        let saved = self.top;
        self.top = false;
        // the builder runs the two regions' closures one after the other: they share the lowering through a cell
        let state = std::cell::RefCell::new((&mut *self, &mut *lw, None::<String>));
        let arm = |b: &mut Builder, arm: Option<CoreId>| -> Values {
            let (fx, lw, failed) = &mut *state.borrow_mut();
            let Some(arm) = arm else { return Values::new() };
            match fx.lower(lw, b, source, arm) {
                Ok(Some(v)) if has_value => [v].into_iter().collect(),
                Ok(_) => Values::new(),
                Err(e) => {
                    *failed = Some(e);
                    Values::new()
                }
            }
        };
        let out = b.affine_if(set, &operands, &[], &results, |b| arm(b, first), |b| arm(b, second));
        let failed = state.into_inner().2;
        self.top = saved;
        match failed {
            Some(e) => Err(e),
            None => Ok(out.iter().next().copied()),
        }
    }

    /// `c` as affine constraints over the enclosing affine loops' counters, each `== 0` (true) or `>= 0` (false): a
    /// comparison of integers, or several joined by `&&`. The flag: the constraints hold where `c` is false (`!=`).
    fn affine_condition(&self, c: CoreId) -> Option<(SmallVec<[(Linear, bool); 4]>, bool)> {
        let core = self.core;
        // `a && b` (desugared to `if a { b } else { false }`): both sets of constraints
        if let Kind::If { cond, then, otherwise: Some(o) } = &core.node(c).kind
            && matches!(core.node(*o).kind, Kind::Bool(false))
        {
            let (mut left, false) = self.affine_condition(*cond)? else { return None };
            let (right, false) = self.affine_condition(*then)? else { return None };
            left.extend(right);
            return Some((left, false));
        }
        let Kind::Call { f, args } = &core.node(c).kind else { return None };
        let [Arg::Value(a), Arg::Value(b)] = core.args(*args) else { return None };
        let op = self.affine_op(*f)?;
        if !self.is_integer(*a) || !self.is_integer(*b) {
            return None;
        }
        let (x, y) = (self.linear(*a)?, self.linear(*b)?);
        let one = Linear { constant: 1, terms: SmallVec::new() };
        let constraint = match op {
            AffineOp::Lt => (y.sub(&x).sub(&one), false),
            AffineOp::Le => (y.sub(&x), false),
            AffineOp::Gt => (x.sub(&y).sub(&one), false),
            AffineOp::Ge => (x.sub(&y), false),
            AffineOp::Eq | AffineOp::Ne => (x.sub(&y), true),
            _ => return None,
        };
        Some((smallvec::smallvec![constraint], op == AffineOp::Ne))
    }

    /// An integer expression as `constant + Σ coef * counter`: constants, affine loop counters, `+`, `-`, `*` by a
    /// constant. Its value is the exact one (an affine condition doesn't trap where `+` of the type would overflow).
    fn linear(&self, id: CoreId) -> Option<Linear> {
        match &self.core.node(id).kind {
            Kind::Int(v) | Kind::Const(CtValue::Int(v)) => Some(Linear { constant: *v, terms: SmallVec::new() }),
            Kind::Local(l) if self.affine_ivs.contains(l) => Some(Linear { constant: 0, terms: smallvec::smallvec![(*l, 1)] }),
            Kind::Call { f, args } => {
                let op = self.affine_op(*f)?;
                match (op, self.core.args(*args)) {
                    (AffineOp::Sub, [Arg::Value(a)]) => Some(Linear::default().sub(&self.linear(*a)?)),
                    (AffineOp::Add, [Arg::Value(a), Arg::Value(b)]) => Some(self.linear(*a)?.add(&self.linear(*b)?)),
                    (AffineOp::Sub, [Arg::Value(a), Arg::Value(b)]) => Some(self.linear(*a)?.sub(&self.linear(*b)?)),
                    (AffineOp::Mul, [Arg::Value(a), Arg::Value(b)]) => {
                        let (x, y) = (self.linear(*a)?, self.linear(*b)?);
                        match (x.terms.is_empty(), y.terms.is_empty()) {
                            (true, _) => Some(y.scale(x.constant)),
                            (_, true) => Some(x.scale(y.constant)),
                            _ => None,
                        }
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Classifies an operator function (`<`, `+`, ...) by pre-interned `IdentifierId`.
    #[inline]
    fn affine_op(&self, f: crate::ids::EntityId) -> Option<AffineOp> {
        let name = self.s.entities.get(f).name?;
        let c = &self.s.common;
        if name == c.lt {
            Some(AffineOp::Lt)
        } else if name == c.le {
            Some(AffineOp::Le)
        } else if name == c.gt {
            Some(AffineOp::Gt)
        } else if name == c.ge {
            Some(AffineOp::Ge)
        } else if name == c.eq_eq {
            Some(AffineOp::Eq)
        } else if name == c.not_eq {
            Some(AffineOp::Ne)
        } else if name == c.plus {
            Some(AffineOp::Add)
        } else if name == c.minus {
            Some(AffineOp::Sub)
        } else if name == c.star {
            Some(AffineOp::Mul)
        } else {
            None
        }
    }

    /// Whether core node `id` is a scalar integer.
    #[inline]
    fn is_integer(&self, id: CoreId) -> bool {
        matches!(
            self.s.types.get(self.concrete(self.core.node(id).ty)),
            Type::Int { lanes: 1, scalable: false, .. } | Type::Index { .. } | Type::Within { .. }
        )
    }

    /// `while c { }` that nothing leaves: `scf.while`.
    pub(super) fn scf_while(&mut self, lw: &mut Lowerer, b: &mut Builder, source: u32, cond: Option<CoreId>, body: CoreId) -> Result<Option<Value>, String> {
        let saved = (self.single_block, self.top);
        (self.single_block, self.top) = (true, false);
        // the builder runs the two regions' closures one after the other: they share the lowering through a cell
        let state = std::cell::RefCell::new((&mut *self, &mut *lw, None::<String>));
        b.while_loop(
            &[],
            &[],
            |b, _| {
                let (fx, lw, failed) = &mut *state.borrow_mut();
                let c = match cond {
                    Some(c) => match fx.lower(lw, b, source, c) {
                        Ok(Some(v)) => v,
                        Ok(None) => b.const_bool(false),
                        Err(e) => {
                            *failed = Some(e);
                            b.const_bool(false)
                        }
                    },
                    None => b.const_bool(true),
                };
                (c, Values::new())
            },
            |b, _| {
                let (fx, lw, failed) = &mut *state.borrow_mut();
                if failed.is_none()
                    && let Err(e) = fx.lower(lw, b, source, body)
                {
                    *failed = Some(e);
                }
                Values::new()
            },
        );
        let failed = state.into_inner().2;
        (self.single_block, self.top) = saved;
        failed.map_or(Ok(None), Err)
    }

    /// A counted loop nothing leaves: `affine.for` when its bounds are affine operands, else `scf.for`.
    pub(super) fn counted(&mut self, lw: &mut Lowerer, b: &mut Builder, source: u32, at: NodeId, c: Counted, body: CoreId) -> Result<Option<Value>, String> {
        let var_ty = self.concrete(self.core.local(c.var).ty);
        let signed = crate::types::ty::int_base_info(self.s, var_ty).is_some_and(|(_, _, s)| s);
        let var_ir = self.ir(lw, at, var_ty)?.ok_or_else(|| self.not_yet(at, "a counter of no run-time value"))?;
        let index = b.index();
        let step = i64::try_from(c.step).ok().filter(|s| *s > 0).ok_or_else(|| self.not_yet(at, "a loop counting by other than a positive step"))?;
        let in_entry = self.top && self.entry_block == Some(b.current_block());
        let affine = (in_entry || self.affine_depth > 0)
            && self.affine_operand(c.start, false, in_entry)
            && self.affine_operand(c.end, c.inclusive, in_entry);
        // the bounds as `index`, read once before the loop (hoisted to `affine_preheader` when
        // computing a top-level invariant bound of a nested `affine.for` so it stays a valid symbol).
        let hoist_start = affine && !in_entry && self.is_top_invariant(c.start);
        let hoist_end = affine && !in_entry && self.is_top_invariant(c.end);
        let start = if hoist_start && let Some(pre) = self.affine_preheader {
            b.in_before_tail(pre, |b| self.bound(lw, b, source, c.start, signed))?
        } else {
            self.bound(lw, b, source, c.start, signed)?
        };
        let mut end = if hoist_end && let Some(pre) = self.affine_preheader {
            b.in_before_tail(pre, |b| self.bound(lw, b, source, c.end, signed))?
        } else {
            self.bound(lw, b, source, c.end, signed)?
        };
        if c.inclusive {
            end = match end {
                Bound::Const(v) => Bound::Const(v + 1),
                Bound::Value(v) => {
                    if hoist_end && let Some(pre) = self.affine_preheader {
                        b.in_before_tail(pre, |b| {
                            let one = b.const_index(1);
                            Bound::Value(b.addi(v, one))
                        })
                    } else if affine && !in_entry {
                        // `v` is an enclosing `affine.for` IV (a valid dimension): compute `v + 1`
                        // with `affine.apply` so it remains a legal affine bound inside the nest.
                        let plus_one = b.affine_map(1, 0, |e| {
                            let (d, one) = (e.d(0), e.c(1));
                            vec![e.add(d, one)]
                        });
                        Bound::Value(b.affine_apply(plus_one, &[v], &[]))
                    } else {
                        let one = b.const_index(1);
                        Bound::Value(b.addi(v, one))
                    }
                }
            };
        }
        let mut failed: Option<String> = None;
        let saved = (self.single_block, self.top, self.affine_preheader);
        if affine && self.affine_depth == 0 {
            self.affine_preheader = Some(b.current_block());
        }
        (self.single_block, self.top) = (true, false);
        let mut run_body = |fx: &mut Self, b: &mut Builder, iv: Value| {
            let v = if var_ir == index { iv } else if signed { b.index_cast(iv, var_ir) } else { b.index_castui(iv, var_ir) };
            fx.slots[c.var.0 as usize] = Slot::Value(v);
            fx.ivs.insert(c.var, iv);
            if affine {
                fx.affine_ivs.insert(c.var);
            }
            if let Err(e) = fx.lower(lw, b, source, body) {
                failed = Some(e);
            }
            fx.ivs.remove(&c.var);
            fx.affine_ivs.remove(&c.var);
        };
        if affine {
            self.affine_depth += 1;
            b.affine_for(start, end, step, |b, iv| run_body(self, b, iv));
            self.affine_depth -= 1;
        } else {
            let (lo, hi) = (self.index_value(b, start), self.index_value(b, end));
            let step = b.const_index(step);
            // Promote outer scalar `Slot::Mem` loop-carried accumulators to `scf.for` `iter_args`,
            // eliminating per-iteration memory loads/stores and unlocking `niche-simd` & LLVM vectorization.
            let promoted = self.collect_scf_iter_args(body);
            if promoted.is_empty() {
                b.for_loop(lo, hi, step, &[], |b, iv, _| {
                    run_body(self, b, iv);
                    Values::new()
                });
            } else {
                let mut mems: SmallVec<[Value; 4]> = SmallVec::with_capacity(promoted.len());
                let mut inits: SmallVec<[Value; 4]> = SmallVec::with_capacity(promoted.len());
                for &l in &promoted {
                    let Slot::Mem(m) = self.slots[l.0 as usize] else { unreachable!() };
                    mems.push(m);
                    inits.push(b.load(m, &[]));
                }
                let prev_iter_args = std::mem::replace(&mut self.iter_arg_locals, promoted.clone());
                let results = b.for_loop(lo, hi, step, &inits, |b, iv, carried| {
                    for (&l, &cv) in promoted.iter().zip(carried.iter()) {
                        self.slots[l.0 as usize] = Slot::Value(cv);
                    }
                    run_body(self, b, iv);
                    let mut out: SmallVec<[Value; 4]> = SmallVec::new();
                    for &l in &promoted {
                        if let Slot::Value(v) = self.slots[l.0 as usize] {
                            out.push(v);
                        }
                    }
                    out.into_iter().collect::<Values>()
                });
                self.iter_arg_locals = prev_iter_args;
                for ((&l, &m), &res_v) in promoted.iter().zip(&mems).zip(results.iter()) {
                    self.slots[l.0 as usize] = Slot::Mem(m);
                    b.store(res_v, m, &[]);
                }
            }
        }
        (self.single_block, self.top, self.affine_preheader) = saved;
        failed.map_or(Ok(None), Err)
    }

    /// Finds outer `Slot::Mem` accumulators mutated via whole-local `Kind::Assign` inside `body`
    /// (at straight-line level or inside `Kind::If`, never inside nested loops/`Scope`/drops) so they
    /// can be promoted safely to `scf.for` `iter_args`.
    fn collect_scf_iter_args(&self, body: CoreId) -> SmallVec<[LocalId; 4]> {
        if !self.has_mem_slots {
            return SmallVec::new();
        }
        let mut candidates: SmallVec<[LocalId; 4]> = SmallVec::new();
        let mut forbidden: SmallVec<[LocalId; 8]> = SmallVec::new();

        #[inline]
        fn forbid_if_mem(fx: &FnCx<'_>, l: LocalId, forbidden: &mut SmallVec<[LocalId; 8]>) {
            if matches!(fx.slots[l.0 as usize], Slot::Mem(_)) && !forbidden.contains(&l) {
                forbidden.push(l);
            }
        }

        fn scan(
            fx: &FnCx<'_>,
            id: CoreId,
            in_nested_cf: bool,
            candidates: &mut SmallVec<[LocalId; 4]>,
            forbidden: &mut SmallVec<[LocalId; 8]>,
        ) {
            let core = fx.core;
            match &core.node(id).kind {
                Kind::Let { local, value } => {
                    forbid_if_mem(fx, *local, forbidden);
                    scan(fx, *value, in_nested_cf, candidates, forbidden);
                }
                Kind::Assign { place, value } => {
                    scan(fx, *value, in_nested_cf, candidates, forbidden);
                    if let Root::Local(l) = place.root {
                        if matches!(fx.slots[l.0 as usize], Slot::Mem(_)) {
                            if in_nested_cf || !place.fields.is_empty() {
                                if !forbidden.contains(&l) {
                                    forbidden.push(l);
                                }
                            } else if !candidates.contains(&l) {
                                candidates.push(l);
                            }
                        }
                    } else if let Root::Expr(e) = place.root {
                        scan(fx, e, in_nested_cf, candidates, forbidden);
                    }
                }
                Kind::Drop { target: crate::desugar::core::DropTarget::Local(l), .. }
                | Kind::MarkMoved(crate::desugar::core::DropTarget::Local(l)) => {
                    forbid_if_mem(fx, *l, forbidden);
                }
                Kind::IfAlive { target, body } => {
                    if let crate::desugar::core::DropTarget::Local(l) = target {
                        forbid_if_mem(fx, *l, forbidden);
                    }
                    scan(fx, *body, true, candidates, forbidden);
                }
                Kind::Block { stmts, value } => {
                    for &s in core.items(*stmts) {
                        scan(fx, s, in_nested_cf, candidates, forbidden);
                    }
                    if let Some(v) = value {
                        scan(fx, *v, in_nested_cf, candidates, forbidden);
                    }
                }
                Kind::If { cond, then, otherwise } => {
                    // what a condition assigns is what its pattern binds, not a running value of the loop
                    scan(fx, *cond, true, candidates, forbidden);
                    scan(fx, *then, in_nested_cf, candidates, forbidden);
                    if let Some(els) = otherwise {
                        scan(fx, *els, in_nested_cf, candidates, forbidden);
                    }
                }
                Kind::Scope { body, .. } => {
                    scan(fx, *body, true, candidates, forbidden);
                }
                Kind::While { cond, body, .. } => {
                    if let Some(c) = cond {
                        scan(fx, *c, true, candidates, forbidden);
                    }
                    scan(fx, *body, true, candidates, forbidden);
                }
                Kind::Counted { start, end, body, .. } => {
                    scan(fx, *start, true, candidates, forbidden);
                    scan(fx, *end, true, candidates, forbidden);
                    scan(fx, *body, true, candidates, forbidden);
                }
                Kind::Parallel(pl) => {
                    scan(fx, pl.body, true, candidates, forbidden);
                }
                Kind::Call { args, .. }
                | Kind::MakeClosure { captures: args, .. }
                | Kind::CallClosure { args, .. } => {
                    for a in core.args(*args) {
                        match a {
                            crate::desugar::core::Arg::Value(v) => scan(fx, *v, in_nested_cf, candidates, forbidden),
                            crate::desugar::core::Arg::Place(p) => {
                                if let Root::Local(l) = p.root
                                    && !forbidden.contains(&l)
                                {
                                    forbidden.push(l);
                                } else if let Root::Expr(e) = p.root {
                                    scan(fx, e, in_nested_cf, candidates, forbidden);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                Kind::OutlinedLoop(ol) => {
                    for col in &ol.cols {
                        match col {
                            crate::desugar::core::OutlinedCol::Invariant(crate::desugar::core::Arg::Value(v)) => {
                                scan(fx, *v, true, candidates, forbidden);
                            }
                            crate::desugar::core::OutlinedCol::Invariant(crate::desugar::core::Arg::Place(p)) => {
                                if let Root::Local(l) = p.root && !forbidden.contains(&l) {
                                    forbidden.push(l);
                                } else if let Root::Expr(e) = p.root {
                                    scan(fx, e, true, candidates, forbidden);
                                }
                            }
                            crate::desugar::core::OutlinedCol::FieldOffset {
                                root: crate::desugar::core::OutlinedRoot::Local(l),
                                ..
                            } => {
                                if !forbidden.contains(l) {
                                    forbidden.push(*l);
                                }
                            }
                            _ => {}
                        }
                    }
                    if let crate::desugar::core::OutlinedReturn::Valued { local, .. } = ol.ret
                        && !forbidden.contains(&local)
                    {
                        forbidden.push(local);
                    }
                }
                Kind::IndirectCall { callee, args, .. } => {
                    scan(fx, *callee, in_nested_cf, candidates, forbidden);
                    for a in core.args(*args) {
                        match a {
                            crate::desugar::core::Arg::Value(v) => scan(fx, *v, in_nested_cf, candidates, forbidden),
                            crate::desugar::core::Arg::Place(p) => {
                                if let Root::Local(l) = p.root
                                    && !forbidden.contains(&l)
                                {
                                    forbidden.push(l);
                                } else if let Root::Expr(e) = p.root {
                                    scan(fx, e, in_nested_cf, candidates, forbidden);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                Kind::Struct(items)
                | Kind::Tuple(items)
                | Kind::Array(items)
                | Kind::Variant { payload: items, .. }
                | Kind::CtBuiltin { args: items, .. } => {
                    for &it in core.items(*items) {
                        scan(fx, it, in_nested_cf, candidates, forbidden);
                    }
                }
                Kind::DynCall { receiver, args, .. } => {
                    scan(fx, *receiver, in_nested_cf, candidates, forbidden);
                    for a in core.args(*args) {
                        match a {
                            crate::desugar::core::Arg::Value(v) => scan(fx, *v, in_nested_cf, candidates, forbidden),
                            crate::desugar::core::Arg::Place(p) => {
                                if let Root::Local(l) = p.root
                                    && !forbidden.contains(&l)
                                {
                                    forbidden.push(l);
                                } else if let Root::Expr(e) = p.root {
                                    scan(fx, e, in_nested_cf, candidates, forbidden);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                Kind::MakeDyn { source, .. } => match source {
                    crate::desugar::core::DynSource::Value(v) => scan(fx, *v, in_nested_cf, candidates, forbidden),
                    crate::desugar::core::DynSource::Place(p) => {
                        if let Root::Local(l) = p.root
                            && !forbidden.contains(&l)
                        {
                            forbidden.push(l);
                        } else if let Root::Expr(e) = p.root {
                            scan(fx, e, in_nested_cf, candidates, forbidden);
                        }
                    }
                },
                Kind::Field { base, .. }
                | Kind::Element { base, .. }
                | Kind::ArrayElem { base, .. }
                | Kind::Deref(base)
                | Kind::AddrOf(base)
                | Kind::Is { value: base, .. }
                | Kind::Payload { value: base, .. }
                | Kind::Not(base)
                | Kind::IntAssume(base)
                | Kind::IntBase(base)
                | Kind::IntHolds { val: base, .. }
                | Kind::DynField { receiver: base, .. }
                | Kind::VTableMeta { vtable: base, .. }
                | Kind::DynUpcast { source: base, .. }
                | Kind::Union { value: base, .. } => {
                    scan(fx, *base, in_nested_cf, candidates, forbidden);
                }
                Kind::ArrayIndex { base, index } => {
                    scan(fx, *base, in_nested_cf, candidates, forbidden);
                    scan(fx, *index, in_nested_cf, candidates, forbidden);
                }
                Kind::Compare { a, b, .. } | Kind::TypeCmp { lhs: a, rhs: b, .. } => {
                    scan(fx, *a, in_nested_cf, candidates, forbidden);
                    scan(fx, *b, in_nested_cf, candidates, forbidden);
                }
                Kind::KeyPathGet { base, kp } => {
                    scan(fx, *base, in_nested_cf, candidates, forbidden);
                    scan(fx, *kp, in_nested_cf, candidates, forbidden);
                }
                Kind::KeyPathSet { place, kp, value } => {
                    if let Root::Local(l) = place.root
                        && !forbidden.contains(&l)
                    {
                        forbidden.push(l);
                    }
                    scan(fx, *kp, in_nested_cf, candidates, forbidden);
                    scan(fx, *value, in_nested_cf, candidates, forbidden);
                }
                Kind::SliceFromArray { array: Some(a), .. } => {
                    scan(fx, *a, in_nested_cf, candidates, forbidden);
                }
                Kind::VariadicSliceConcat { parts, .. } => {
                    for &p in fx.core.items(*parts) {
                        scan(fx, p, in_nested_cf, candidates, forbidden);
                    }
                }
                Kind::Assert { cond, msg, labels, .. } => {
                    scan(fx, *cond, in_nested_cf, candidates, forbidden);
                    if let Some(m) = msg {
                        scan(fx, *m, in_nested_cf, candidates, forbidden);
                    }
                    for lbl in labels.iter() {
                        if let crate::desugar::core::AssertLabel::Value { val, .. } = lbl {
                            scan(fx, *val, in_nested_cf, candidates, forbidden);
                        }
                    }
                }
                Kind::Return(Some(v))
                | Kind::Break { value: Some(v), .. }
                | Kind::Panic { msg: Some(v) }
                | Kind::TypeInfoField { ty_expr: Some(v), .. } => {
                    scan(fx, *v, in_nested_cf, candidates, forbidden);
                }
                Kind::Ir { values, .. } => {
                    for &(_, v) in values.iter() {
                        scan(fx, v, in_nested_cf, candidates, forbidden);
                    }
                }
                _ => {}
            }
        }

        scan(self, body, false, &mut candidates, &mut forbidden);
        candidates.retain(|l| !forbidden.contains(l));
        candidates
    }

    /// Stamps compile-time loop hint attributes (`dark.unroll`, `dark.vectorize`, `dark.deterministic`)
    /// onto the most recently emitted loop op.
    pub(super) fn stamp_loop_hints(&self, b: &mut Builder, hints: LoopHints) {
        if let Some(u) = hints.unroll {
            b.set_last_op_attr("dark.unroll", Attr::int(i64::from(u)));
        }
        if let Some(v) = hints.vectorize {
            b.set_last_op_attr("dark.vectorize", Attr::int(i64::from(v)));
        }
        if hints.deterministic {
            b.set_last_op_attr("dark.deterministic", Attr::bool(true));
        }
    }

    /// Lowers `for.parallel` with optional `for.reduce` clauses directly to `scf.parallel` + `scf.reduce`,
    /// allocating thread-private stack slots for all body-local variables inside the parallel region.
    pub(super) fn parallel_loop(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        pl: &ParallelLoop,
    ) -> Result<Option<Value>, String> {
        let index = b.index();
        let mut lowers: SmallVec<[Value; 4]> = SmallVec::with_capacity(pl.axes.len());
        let mut uppers: SmallVec<[Value; 4]> = SmallVec::with_capacity(pl.axes.len());
        let mut steps: SmallVec<[Value; 4]> = SmallVec::with_capacity(pl.axes.len());
        let mut axis_info: SmallVec<[(LocalId, Ty, bool); 4]> = SmallVec::with_capacity(pl.axes.len());

        for ax in pl.axes.iter() {
            let var_ty = self.concrete(self.core.local(ax.var).ty);
            let signed = crate::types::ty::int_base_info(self.s, var_ty).is_some_and(|(_, _, s)| s);
            let var_ir = self.ir(lw, at, var_ty)?.ok_or_else(|| self.not_yet(at, "a parallel counter of no run-time value"))?;
            let step = i64::try_from(ax.step)
                .ok()
                .filter(|s| *s > 0)
                .ok_or_else(|| self.not_yet(at, "a parallel loop counting by other than a positive step"))?;
            let start = self.bound(lw, b, source, ax.start, signed)?;
            let mut end = self.bound(lw, b, source, ax.end, signed)?;
            if ax.inclusive {
                end = match end {
                    Bound::Const(v) => Bound::Const(v + 1),
                    Bound::Value(v) => {
                        let one = b.const_index(1);
                        Bound::Value(b.addi(v, one))
                    }
                };
            }
            lowers.push(self.index_value(b, start));
            uppers.push(self.index_value(b, end));
            steps.push(b.const_index(step));
            axis_info.push((ax.var, var_ir, signed));
        }

        // Read initial accumulator values from each reduced outer local before entering `scf.parallel`.
        let mut inits: SmallVec<[Value; 4]> = SmallVec::with_capacity(pl.reductions.len());
        let mut red_info: SmallVec<[(LocalId, LocalId, ReduceOp, Ty, bool); 4]> =
            SmallVec::with_capacity(pl.reductions.len());
        for r in pl.reductions.iter() {
            let rty = self.concrete(r.ty);
            let is_float = matches!(self.s.types.get(rty), Type::Float { .. });
            let ir_ty = self.ir(lw, at, rty)?.ok_or_else(|| self.not_yet(at, "a reduction of no run-time value"))?;
            let init_val = match self.slots[r.target.0 as usize] {
                Slot::Mem(m) => b.load(m, &[]),
                Slot::Ptr(p, t) => b
                    .op("llvm.load")
                    .operand(p)
                    .result(t)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .unwrap_or(Value::POISON),
                Slot::Value(v) => v,
                Slot::None => return Err(self.not_yet(at, "uninitialized reduction target")),
            };
            inits.push(init_val);
            red_info.push((r.target, r.contrib_local, r.op, ir_ty, is_float));
        }

        let mut attrs: SmallVec<[(&str, Attr); 4]> = SmallVec::new();
        if let Some(u) = pl.hints.unroll {
            attrs.push(("dark.unroll", Attr::int(i64::from(u))));
        }
        if let Some(v) = pl.hints.vectorize {
            attrs.push(("dark.vectorize", Attr::int(i64::from(v))));
        }
        if pl.hints.deterministic {
            attrs.push(("dark.deterministic", Attr::bool(true)));
        }

        let saved_flags = (self.single_block, self.top);
        let saved_entry_block = self.entry_block;
        let saved_scratch = std::mem::take(&mut self.scratch);
        (self.single_block, self.top) = (true, false);
        let mut failed: Option<String> = None;

        // Snapshot outer slots for all body-private locals so we can replace them with fresh
        // per-iteration allocas inside the `scf.parallel` region (preventing cross-thread data races).
        let saved_slots: SmallVec<[(LocalId, Slot); 8]> = pl
            .body_locals
            .iter()
            .map(|&l| (l, self.slots[l.0 as usize]))
            .collect();

        let results = b.parallel_reduce(
            &lowers,
            &uppers,
            &steps,
            &inits,
            &attrs,
            |b, ivs| {
                // Rebind entry_block to this parallel body block so any temporary `alloc_local_ptr`
                // stays thread-private instead of hoisting into the outer function's entry block.
                self.entry_block = Some(b.current_block());
                // Allocate thread-private slots for body locals inside the parallel body.
                for &(l, old_slot) in &saved_slots {
                    self.slots[l.0 as usize] = match old_slot {
                        Slot::Ptr(_, ty) => {
                            let one = b.const_int(b.i64(), 1);
                            let ptr_ty = b.ptr();
                            let ptr = b
                                .op("llvm.alloca")
                                .operand(one)
                                .attr("elem_type", Attr::ty(ty))
                                .result(ptr_ty)
                                .build()
                                .iter()
                                .next()
                                .copied()
                                .unwrap_or(Value::POISON);
                            Slot::Ptr(ptr, ty)
                        }
                        Slot::Mem(_) => {
                            let lty = self.concrete(self.core.local(l).ty);
                            match self.ir(lw, self.core.local(l).at, lty) {
                                Ok(Some(ty)) => {
                                    let m = b.memref::<i64>(&[], ty);
                                    Slot::Mem(b.alloca(m, &[]))
                                }
                                _ => Slot::None,
                            }
                        }
                        other => other,
                    };
                }

                // Bind induction variables.
                for (&(var, var_ir, signed), &iv) in axis_info.iter().zip(ivs.iter()) {
                    let v = if var_ir == index {
                        iv
                    } else if signed {
                        b.index_cast(iv, var_ir)
                    } else {
                        b.index_castui(iv, var_ir)
                    };
                    self.slots[var.0 as usize] = Slot::Value(v);
                    self.ivs.insert(var, iv);
                }

                // Initialize each per-iteration reduction accumulator to its algebraic identity.
                for &(_, contrib, op, ir_ty, is_float) in &red_info {
                    let id_val = if is_float {
                        match op {
                            ReduceOp::Add => b.const_float(ir_ty, 0.0),
                            ReduceOp::Mul => b.const_float(ir_ty, 1.0),
                            _ => b.const_float(ir_ty, 0.0),
                        }
                    } else {
                        match op {
                            ReduceOp::Add | ReduceOp::BitOr | ReduceOp::BitXor => b.const_int(ir_ty, 0),
                            ReduceOp::Mul => b.const_int(ir_ty, 1),
                            ReduceOp::BitAnd => b.const_int(ir_ty, -1),
                        }
                    };
                    match self.slots[contrib.0 as usize] {
                        Slot::Mem(m) => b.store(id_val, m, &[]),
                        Slot::Ptr(p, _) => {
                            b.op("llvm.store").operand(id_val).operand(p).build();
                        }
                        _ => self.slots[contrib.0 as usize] = Slot::Value(id_val),
                    }
                }

                if let Err(e) = self.lower(lw, b, source, pl.body) {
                    failed = Some(e);
                }

                for &(var, _, _) in &axis_info {
                    self.ivs.remove(&var);
                }

                // Read per-iteration reduction contributions to pass to `scf.reduce(...)`.
                let mut contribs = Vec::with_capacity(red_info.len());
                for &(_, contrib, _, ir_ty, is_float) in &red_info {
                    let v = match self.slots[contrib.0 as usize] {
                        Slot::Mem(m) => b.load(m, &[]),
                        Slot::Ptr(p, t) => b
                            .op("llvm.load")
                            .operand(p)
                            .result(t)
                            .build()
                            .iter()
                            .next()
                            .copied()
                            .unwrap_or(Value::POISON),
                        Slot::Value(v) => v,
                        Slot::None => {
                            if is_float {
                                b.const_float(ir_ty, 0.0)
                            } else {
                                b.const_int(ir_ty, 0)
                            }
                        }
                    };
                    contribs.push(v);
                }
                contribs
            },
            |rb, idx, lhs, rhs| {
                let (_, _, op, _, is_float) = red_info[idx];
                if is_float {
                    match op {
                        ReduceOp::Add => rb.addf(lhs, rhs),
                        ReduceOp::Mul => rb.mulf(lhs, rhs),
                        _ => rb.addf(lhs, rhs),
                    }
                } else {
                    match op {
                        ReduceOp::Add => rb.addi(lhs, rhs),
                        ReduceOp::Mul => rb.muli(lhs, rhs),
                        ReduceOp::BitAnd => rb.andi(lhs, rhs),
                        ReduceOp::BitOr => rb.ori(lhs, rhs),
                        ReduceOp::BitXor => rb.xori(lhs, rhs),
                    }
                }
            },
        );

        for (l, old_slot) in saved_slots {
            self.slots[l.0 as usize] = old_slot;
        }
        self.entry_block = saved_entry_block;
        self.scratch = saved_scratch;
        (self.single_block, self.top) = saved_flags;

        if let Some(e) = failed {
            return Err(e);
        }

        // Write reduced results back into each outer target local's slot.
        for (&(target, _, _, _, _), &res_val) in red_info.iter().zip(results.iter()) {
            match self.slots[target.0 as usize] {
                Slot::Mem(m) => b.store(res_val, m, &[]),
                Slot::Ptr(p, _) => {
                    b.op("llvm.store").operand(res_val).operand(p).build();
                }
                _ => self.slots[target.0 as usize] = Slot::Value(res_val),
            }
        }
        Ok(None)
    }

    /// True when `id` is a side-effect-free expression depending only on compile-time constants,
    /// function parameters, or immutable locals defined before the outermost `affine.for`, so it
    /// can be hoisted into `affine_preheader` as a valid MLIR affine symbol for nested `affine.for`s.
    fn is_top_invariant(&self, id: CoreId) -> bool {
        match &self.core.node(id).kind {
            Kind::Int(_) | Kind::Const(CtValue::Int(_)) => true,
            Kind::Fold { file, node } => matches!(self.fold_value_in(*file, *node), Ok(CtValue::Int(_))),
            Kind::Param(p) => {
                // Only value-passed params (no memory load needed to read).
                !self.param_by_ptr(*p)
            }
            Kind::Local(l) => self.top_locals.contains(l),
            Kind::ArrayElem { base, .. }
            | Kind::Field { base, .. }
            | Kind::Element { base, .. } => self.is_top_invariant(*base),
            _ => false,
        }
    }

    /// Whether a bound can be an `affine.for` operand. At the function's top level any value can: it is read there, before
    /// the loop, so it is a valid symbol. Inside an affine loop: a constant, any top-level invariant expression (hoisted
    /// into `affine_preheader` as a valid symbol), or an enclosing affine loop's counter (a valid dimension, using
    /// `affine.apply (d0) -> (d0 + 1)` when inclusive).
    fn affine_operand(&self, id: CoreId, _plus_one: bool, in_entry: bool) -> bool {
        if in_entry {
            return true;
        }
        if self.affine_preheader.is_some() && self.is_top_invariant(id) {
            return true;
        }
        match &self.core.node(id).kind {
            Kind::Int(_) | Kind::Const(CtValue::Int(_)) => true,
            Kind::Fold { file, node } => matches!(self.fold_value_in(*file, *node), Ok(CtValue::Int(_))),
            Kind::Local(l) => self.affine_ivs.contains(l),
            _ => false,
        }
    }

    /// A loop bound as `index`: a constant as is, an enclosing loop's counter as its `index`, a value cast.
    fn bound(&mut self, lw: &mut Lowerer, b: &mut Builder, source: u32, id: CoreId, signed: bool) -> Result<Bound, String> {
        let node = self.core.node(id);
        match &node.kind {
            Kind::Int(v) | Kind::Const(CtValue::Int(v)) if i64::try_from(*v).is_ok() => return Ok(Bound::Const(*v as i64)),
            Kind::Fold { file, node } => {
                if let Ok(CtValue::Int(v)) = self.fold_value_in(*file, *node)
                    && i64::try_from(v).is_ok()
                {
                    return Ok(Bound::Const(v as i64));
                }
            }
            Kind::Local(l) if self.ivs.contains_key(l) => return Ok(Bound::Value(self.ivs[l])),
            _ => {}
        }
        let at = node.at;
        let v = self.lower(lw, b, source, id)?.ok_or_else(|| self.not_yet(at, "a bound of no value"))?;
        let index = b.index();
        Ok(Bound::Value(if v.ty() == index { v } else if signed { b.index_cast(v, index) } else { b.index_castui(v, index) }))
    }

    fn index_value(&mut self, b: &mut Builder, bound: Bound) -> Value {
        match bound {
            Bound::Const(v) => b.const_index(v),
            Bound::Value(v) => v,
        }
    }

    /// A loop something leaves (`break`, `continue`, `return`): `cf` blocks. A counted one keeps its counter in a slot and
    /// tests the end before stepping, so `a..=MAX` ends.
    #[allow(clippy::too_many_arguments)]
    /// The checks a loop's body begins with, which its header runs.
    fn loop_checks_of(&self, body: CoreId) -> Option<CoreId> {
        match &self.core.node(body).kind {
            Kind::Assert { cond, clause: Some("loopChecks"), .. } => Some(*cond),
            Kind::Block { stmts, value } => self.loop_checks_of(self.core.items(*stmts).first().copied().or(*value)?),
            _ => None,
        }
    }

    /// The header's checks in a region of their own, marked, which the verifier runs on entry, assumes, and runs again where
    /// the loop goes round. A counter stepping by one also stays on its side of the start, and reaches the end.
    fn loop_checks(&mut self, lw: &mut Lowerer, b: &mut Builder, source: u32, checks: CoreId, counter: Option<(Counted, Slot, Value)>) -> Result<(), String> {
        use dark_lang_dil::parser::ir::template::Template;
        let bounded = counter.filter(|(c, ..)| c.step == 1 || c.step == -1).map(|(c, slot, start)| {
            let signed = crate::types::ty::int_base_info(self.s, self.concrete(self.core.local(c.var).ty)).is_some_and(|(_, _, s)| s);
            (c, slot, start, signed)
        });
        let saved = (self.single_block, self.top);
        (self.single_block, self.top) = (false, false);
        let mut failed = None;
        b.execute_region(&[], |b| {
            let i1 = b.i1();
            b.op("arith.constant").attr("value", Attr::Bool(true)).attr("loopChecks", Attr::unit()).result(i1).build();
            if let Some((c, slot, start, signed)) = bounded {
                let current = match slot {
                    Slot::Mem(m) => b.load(m, &[]),
                    Slot::Ptr(p, ty) => b.op("llvm.load").operand(p).result(ty).build().one(),
                    _ => unreachable!("a counter with a slot"),
                };
                let predicate = match (c.step > 0, signed) {
                    (true, true) => IntPredicate::Sge,
                    (true, false) => IntPredicate::Uge,
                    (false, true) => IntPredicate::Sle,
                    (false, false) => IntPredicate::Ule,
                };
                let held = b.cmpi(predicate, current, start);
                b.op("arith.constant").attr("value", Attr::Bool(true)).attr("measureBounded", Attr::unit()).result(i1).build();
                b.trap_unless("contract.requires", held, &Template::new().text("the counter left its range"), &[], &[]);
            }
            if let Err(e) = self.lower(lw, b, source, checks) {
                failed = Some(e);
            }
            Values::new()
        });
        (self.single_block, self.top) = saved;
        failed.map_or(Ok(()), Err)
    }

    pub(super) fn cf_loop(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        ty: TypeId,
        id: LoopId,
        counted: Option<Counted>,
        cond: Option<CoreId>,
        body: CoreId,
    ) -> Result<Option<Value>, String> {
        let results: SmallVec<[Ty; 1]> = self.ir(lw, at, ty)?.into_iter().collect();
        if self.single_block {
            // its blocks go in a region of their own
            let mut failed = None;
            let saved = (self.single_block, self.top);
            (self.single_block, self.top) = (false, false);
            let out = b.execute_region(&results, |b| match self.cf_loop(lw, b, source, at, ty, id, counted, cond, body) {
                Ok(v) => v.into_iter().collect::<Values>(),
                Err(e) => {
                    failed = Some(e);
                    Values::new()
                }
            });
            (self.single_block, self.top) = saved;
            return failed.map_or(Ok(out.iter().next().copied()), Err);
        }
        let (mut counter, mut first) = (None, None);
        if let Some(c) = counted {
            let at = self.core.node(c.start).at;
            let start = self.lower(lw, b, source, c.start)?.ok_or_else(|| self.not_yet(at, "a bound of no value"))?;
            let end = self.lower(lw, b, source, c.end)?.ok_or_else(|| self.not_yet(at, "a bound of no value"))?;
            let slot = self.slots[c.var.0 as usize];
            match slot {
                Slot::Mem(m) => b.store(start, m, &[]),
                Slot::Ptr(p, _) => {
                    b.op("llvm.store").operand(start).operand(p).build();
                }
                _ => return Err(self.not_yet(at, "a counter with no slot")),
            }
            let signed = crate::types::ty::int_base_info(
                self.s,
                self.concrete(self.core.local(c.var).ty),
            )
            .is_some_and(|(_, _, s)| s);
            counter = Some((c, slot, end, signed));
            first = Some(start);
        }
        let header = b.block(&[]);
        let body_block = b.block(&[]);
        // a loop with a value (`break v`) gives it to its exit; a finite `while` / `for` that exhausts yields `Option.none`
        let exit = b.block(&results);
        let exhausted = if !results.is_empty() && (counter.is_some() || cond.is_some()) {
            Some(b.block(&[]))
        } else {
            None
        };
        let fall_out = exhausted.unwrap_or(exit);
        let latch = if counter.is_some() { b.block(&[]) } else { header };
        b.br(header, &[]);
        b.at(header);
        if let Some(checks) = self.loop_checks_of(body) {
            self.loop_checks(lw, b, source, checks, counter.zip(first).map(|((c, slot, ..), start)| (c, slot, start)))?;
        }
        let go = match (counter, cond) {
            (Some((c, slot, end, signed)), _) => {
                let cur = match slot {
                    Slot::Mem(m) => b.load(m, &[]),
                    Slot::Ptr(p, ty) => b
                        .op("llvm.load")
                        .operand(p)
                        .result(ty)
                        .build()
                        .iter()
                        .next()
                        .copied()
                        .expect("counter load"),
                    _ => unreachable!(),
                };
                let pred = if c.step < 0 {
                    match (c.inclusive, signed) {
                        (false, true) => IntPredicate::Sgt,
                        (false, false) => IntPredicate::Ugt,
                        (true, true) => IntPredicate::Sge,
                        (true, false) => IntPredicate::Uge,
                    }
                } else {
                    match (c.inclusive, signed) {
                        (false, true) => IntPredicate::Slt,
                        (false, false) => IntPredicate::Ult,
                        (true, true) => IntPredicate::Sle,
                        (true, false) => IntPredicate::Ule,
                    }
                };
                b.cmpi(pred, cur, end)
            }
            (None, Some(c)) if self.chooses_branches(c) => {
                self.branch_on(lw, b, source, c, body_block, fall_out)?;
                Value::POISON
            }
            (None, Some(c)) => {
                let at = self.core.node(c).at;
                self.lower(lw, b, source, c)?.ok_or_else(|| self.not_yet(at, "a condition of no value"))?
            }
            (None, None) => {
                // `for { }`: only a `break` leaves it
                b.br(body_block, &[]);
                Value::POISON
            }
        };
        if !b.is_terminated() {
            b.cond_br(go, (body_block, &[]), (fall_out, &[]));
        }
        self.loops.insert(id, Targets { next: latch, exit, value: !results.is_empty(), dst_ptr: None, carried: false });
        b.at(body_block);
        self.lower(lw, b, source, body)?;
        if !b.is_terminated() {
            b.br(latch, &[]);
        }
        if let Some((c, slot, end, _)) = counter {
            // the step: an inclusive loop ends at `end` before stepping past it
            b.at(latch);
            let cur = match slot {
                Slot::Mem(m) => b.load(m, &[]),
                Slot::Ptr(p, ty) => b
                    .op("llvm.load")
                    .operand(p)
                    .result(ty)
                    .build()
                    .iter()
                    .next()
                    .copied()
                    .expect("counter load"),
                _ => unreachable!(),
            };
            let step_block = b.block(&[]);
            if c.inclusive {
                let last = b.cmpi(IntPredicate::Eq, cur, end);
                b.cond_br(last, (fall_out, &[]), (step_block, &[]));
            } else {
                b.br(step_block, &[]);
            }
            b.at(step_block);
            let ty = cur.ty();
            let step = b.const_int(ty, c.step);
            let next = b.addi(cur, step);
            match slot {
                Slot::Mem(m) => b.store(next, m, &[]),
                Slot::Ptr(p, _) => {
                    b.op("llvm.store").operand(next).operand(p).build();
                }
                _ => unreachable!(),
            }
            b.br(header, &[]);
        }
        if let Some(exh) = exhausted {
            b.at(exh);
            let none = match self.s.types.get(ty) {
                crate::types::ty::Type::Nominal { entity, .. } => self.s.enum_variant_index(*entity, self.s.common.none),
                _ => None,
            };
            let none = none.ok_or_else(|| self.not_yet(at, "a loop value that is no `Option`"))?;
            let none_val = self
                .variant(lw, b, source, at, ty, none, &[])?
                .ok_or_else(|| self.not_yet(at, "loop exhaustion `Option.none` value"))?;
            b.br(exit, &[none_val]);
        }
        b.at(exit);
        Ok((!results.is_empty()).then(|| b.block_arg(exit, 0)))
    }

    /// A labeled block or a `match`: its exit takes the value its `break`s give.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn scope(&mut self, lw: &mut Lowerer, b: &mut Builder, source: u32, at: NodeId, ty: TypeId, id: LoopId, body: CoreId) -> Result<Option<Value>, String> {
        let results: SmallVec<[Ty; 1]> = self.ir(lw, at, ty)?.into_iter().collect();
        if self.single_block {
            // the region gives the value and, after it, the loop-carried locals its arms may rebind (as `if_` does):
            // a value an arm's block made does not reach past the region
            let mut region_results: SmallVec<[Ty; 4]> = results.iter().copied().collect();
            let carried_locals: SmallVec<[LocalId; 4]> = self.carried_value_locals();
            for &l in &carried_locals {
                if let Slot::Value(v) = self.slots[l.0 as usize] {
                    region_results.push(v.ty());
                }
            }
            let mut failed = None;
            let saved = (self.single_block, self.top);
            (self.single_block, self.top) = (false, false);
            let out = b.execute_region(&region_results, |b| match self.scope(lw, b, source, at, ty, id, body) {
                Ok(v) => {
                    let mut vals: SmallVec<[Value; 4]> = v.into_iter().collect();
                    vals.extend(self.carried_values(&carried_locals));
                    vals.into_iter().collect::<Values>()
                }
                Err(e) => {
                    failed = Some(e);
                    Values::new()
                }
            });
            (self.single_block, self.top) = saved;
            if let Some(e) = failed {
                return Err(e);
            }
            self.rebind_carried(&carried_locals, &out, results.len());
            return Ok(if results.is_empty() { None } else { out.iter().next().copied() });
        }
        let carried_locals: SmallVec<[LocalId; 4]> = self.carried_value_locals();
        let mut exit_args: SmallVec<[Ty; 4]> = results.iter().copied().collect();
        exit_args.extend(self.carried_values(&carried_locals).iter().map(|v| v.ty()));
        let exit = b.block(&exit_args);
        let carried = !carried_locals.is_empty();
        self.loops.insert(id, Targets { next: exit, exit, value: !results.is_empty(), dst_ptr: None, carried });
        if !self.try_lower_switch(lw, b, source, at, id, body, exit)? {
            let v = self.lower(lw, b, source, body)?;
            if !b.is_terminated() {
                if !results.is_empty() && v.is_none() {
                    b.op("llvm.unreachable").build();
                } else {
                    let mut values: SmallVec<[Value; 4]> = if results.is_empty() { SmallVec::new() } else { v.into_iter().collect() };
                    values.extend(self.carried_values(&carried_locals));
                    b.br(exit, &values);
                }
            }
        }
        b.at(exit);
        for (k, &l) in carried_locals.iter().enumerate() {
            self.slots[l.0 as usize] = Slot::Value(b.block_arg(exit, results.len() + k));
        }
        Ok((!results.is_empty()).then(|| b.block_arg(exit, 0)))
    }

    /// Result Location Semantics (RLS) for `Kind::Scope` (`match` / labeled block): lowers every
    /// `Break { to: id, value }` directly into `dst_ptr` (using `cf.switch` when applicable).
    pub(super) fn scope_into(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        id: LoopId,
        body: CoreId,
        dst_ptr: Value,
    ) -> Result<(), String> {
        if self.single_block {
            // the loop-carried locals the arms may rebind come out of the region (see `scope`)
            let carried_locals: SmallVec<[LocalId; 4]> = self.carried_value_locals();
            let region_results: SmallVec<[Ty; 4]> = carried_locals
                .iter()
                .filter_map(|&l| match self.slots[l.0 as usize] {
                    Slot::Value(v) => Some(v.ty()),
                    _ => None,
                })
                .collect();
            let mut failed = None;
            let saved = (self.single_block, self.top);
            (self.single_block, self.top) = (false, false);
            let out = b.execute_region(&region_results, |b| {
                if let Err(e) = self.scope_into(lw, b, source, at, id, body, dst_ptr) {
                    failed = Some(e);
                    return Values::new();
                }
                self.carried_values(&carried_locals).into_iter().collect::<Values>()
            });
            (self.single_block, self.top) = saved;
            if let Some(e) = failed {
                return Err(e);
            }
            self.rebind_carried(&carried_locals, &out, 0);
            return Ok(());
        }
        let carried_locals: SmallVec<[LocalId; 4]> = self.carried_value_locals();
        let exit_args: SmallVec<[Ty; 4]> = self.carried_values(&carried_locals).iter().map(|v| v.ty()).collect();
        let exit = b.block(&exit_args);
        let carried = !carried_locals.is_empty();
        self.loops.insert(id, Targets { next: exit, exit, value: false, dst_ptr: Some(dst_ptr), carried });
        if !self.try_lower_switch(lw, b, source, at, id, body, exit)? {
            // a `break` writes the slot itself; so does the value the body ends with, when it falls through
            self.lower_into(lw, b, source, body, dst_ptr)?;
            if !b.is_terminated() {
                let values = self.carried_values(&carried_locals);
                b.br(exit, &values);
            }
        }
        b.at(exit);
        for (k, &l) in carried_locals.iter().enumerate() {
            self.slots[l.0 as usize] = Slot::Value(b.block_arg(exit, k));
        }
        Ok(())
    }

    /// Detects a desugared `match` block of `>= 3` arms testing the same integer or enum-tag scrutinee
    /// against distinct constants (without guards) and emits a single `cf.switch` dispatch table.
    fn try_lower_switch(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        at: NodeId,
        scope_id: LoopId,
        body: CoreId,
        exit: Block,
    ) -> Result<bool, String> {
        let Kind::Block { stmts, value: None } = self.core.node(body).kind else {
            return Ok(false);
        };
        let items = self.core.items(stmts);
        if items.len() < 3 {
            return Ok(false);
        }
        if items.len() >= 5 && self.try_lower_string_switch(lw, b, source, at, scope_id, items, exit)? {
            return Ok(true);
        }

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum SwitchVar {
            Local(LocalId),
            Param(u16),
        }

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum SwitchSubject {
            Int(SwitchVar, TypeId),
            Enum(SwitchVar, TypeId),
        }

        let switch_var = |core: &crate::desugar::core::Body, id: CoreId| -> Option<SwitchVar> {
            match core.node(id).kind {
                Kind::Local(l) => Some(SwitchVar::Local(l)),
                Kind::Param(i) => Some(SwitchVar::Param(i)),
                _ => None,
            }
        };

        // Helper: verifies an arm unconditionally exits `scope_id` (no guard that could fall through).
        fn arm_is_unguarded(core: &crate::desugar::core::Body, id: CoreId, scope_id: LoopId) -> bool {
            match &core.node(id).kind {
                Kind::Break { to, .. } => *to == scope_id,
                Kind::Unreachable => true,
                Kind::Block { stmts, value: None } => {
                    let s = core.items(*stmts);
                    s.last().is_some_and(|&last| arm_is_unguarded(core, last, scope_id))
                }
                _ => false,
            }
        }

        // Extract `(subject, case_value)` from a simple equality or `Kind::Is` test on a local/param.
        let mut subject: Option<(SwitchSubject, CoreId)> = None;
        let mut arm_cases: SmallVec<[(SmallVec<[i128; 2]>, CoreId); 8]> = SmallVec::new();
        let mut seen_vals: SmallVec<[i128; 16]> = SmallVec::new();

        for &stmt in &items[..items.len() - 1] {
            let Kind::If { cond, then, otherwise: None } = self.core.node(stmt).kind else {
                return Ok(false);
            };
            if !arm_is_unguarded(self.core, then, scope_id) {
                return Ok(false);
            }
            let mut keys: SmallVec<[i128; 2]> = SmallVec::new();
            match &self.core.node(cond).kind {
                Kind::Compare { op: crate::desugar::core::Cmp::Eq, a, b: rhs } => {
                    let pair = match (switch_var(self.core, *a), &self.core.node(*rhs).kind, &self.core.node(*a).kind, switch_var(self.core, *rhs)) {
                        (Some(v), Kind::Int(k), _, _) => Some((v, *a, *k)),
                        (_, _, Kind::Int(k), Some(v)) => Some((v, *rhs, *k)),
                        _ => None,
                    };
                    let Some((v, v_node, k)) = pair else {
                        return Ok(false);
                    };
                    let vty = self.concrete(self.core.node(v_node).ty);
                    let is_switch_int = match self.s.types.get(vty) {
                        Type::Int { bits, lanes: 1, scalable: false, .. } => *bits <= 64,
                        Type::Index { .. } => true,
                        Type::Within { base, .. } => matches!(
                            self.s.types.get(*base),
                            Type::Int { bits, lanes: 1, scalable: false, .. } if *bits <= 64
                        ) || matches!(self.s.types.get(*base), Type::Index { .. }),
                        _ => false,
                    };
                    if !is_switch_int {
                        return Ok(false);
                    }
                    let subj = SwitchSubject::Int(v, vty);
                    match subject {
                        None => subject = Some((subj, v_node)),
                        Some((prev, _)) if prev != subj => return Ok(false),
                        _ => {}
                    }
                    if !seen_vals.contains(&k) {
                        seen_vals.push(k);
                        keys.push(k);
                    }
                }
                Kind::Is { value, index } => {
                    let Some(v) = switch_var(self.core, *value) else {
                        return Ok(false);
                    };
                    let ety = self.concrete(self.core.node(*value).ty);
                    let subj = SwitchSubject::Enum(v, ety);
                    match subject {
                        None => subject = Some((subj, *value)),
                        Some((prev, _)) if prev != subj => return Ok(false),
                        _ => {}
                    }
                    let tag = self.tag_value(at, ety, *index)?;
                    if !seen_vals.contains(&tag) {
                        seen_vals.push(tag);
                        keys.push(tag);
                    }
                }
                _ => return Ok(false),
            }
            if !keys.is_empty() {
                arm_cases.push((keys, then));
            }
        }

        let Some((subj, subj_node)) = subject else {
            return Ok(false);
        };
        if arm_cases.len() < 2 {
            return Ok(false);
        }

        let raw_flag = match subj {
            SwitchSubject::Int(_, _) => {
                let Some(v) = self.lower(lw, b, source, subj_node)? else {
                    return Ok(false);
                };
                v
            }
            SwitchSubject::Enum(_, ety) => {
                let Some(tag) = self.extract_enum_tag_for_switch(lw, b, source, at, subj_node, ety)? else {
                    return Ok(false);
                };
                tag
            }
        };

        // MLIR `cf.switch` requires a signless integer type (not `index`).
        let flag = if matches!(
            self.s.vm.context().get_type(raw_flag.ty().ir().base()),
            Some(dark_lang_dil::parser::ir::types::Type::Index)
        ) {
            let word = Ty::from_ir(
                self.s
                    .vm
                    .context()
                    .intern_type(dark_lang_dil::parser::ir::types::Type::Integer(self.s.rules.pointer_width)),
            );
            b.op("arith.index_cast")
                .operand(raw_flag)
                .result(word)
                .build()
                .iter()
                .next()
                .copied()
                .unwrap_or(Value::POISON)
        } else {
            raw_flag
        };

        let default_stmt = items[items.len() - 1];
        let default_blk = b.block(&[]);
        let mut arm_blocks: SmallVec<[(Block, CoreId); 8]> = SmallVec::with_capacity(arm_cases.len());
        let mut switch_cases: SmallVec<[(i128, Block, &[Value]); 16]> = SmallVec::with_capacity(seen_vals.len());
        for (keys, then) in arm_cases {
            let blk = b.block(&[]);
            for k in keys {
                switch_cases.push((k, blk, &[]));
            }
            arm_blocks.push((blk, then));
        }

        b.switch(flag, (default_blk, &[]), &switch_cases);
        let targets = self.loops.get(&scope_id).copied();
        for (blk, then) in arm_blocks {
            b.at(blk);
            let _ = self.lower(lw, b, source, then)?;
            if !b.is_terminated() && targets.is_some_and(|t| !t.value) {
                let values = self.exit_carried(targets);
                b.br(exit, &values);
            }
        }
        b.at(default_blk);
        let _ = self.lower(lw, b, source, default_stmt)?;
        if !b.is_terminated() && targets.is_some_and(|t| !t.value) {
            let values = self.exit_carried(targets);
            b.br(exit, &values);
        }
        Ok(true)
    }

    /// Compares a lowered `str` (`memref<?xi8>`) against a compile-time byte literal `lit` inline.
    pub(super) fn emit_str_eq_const(&self, b: &mut Builder, sval: Value, lit: &[u8]) -> Value {
        let idx_ty = Ty::from_ir(self.s.vm.context().intern_type(dark_lang_dil::parser::ir::types::Type::Index));
        let i8_ty = Ty::from_ir(self.s.vm.context().intern_type(dark_lang_dil::parser::ir::types::Type::Integer(8)));
        let i1_ty = Ty::from_ir(self.s.vm.context().intern_type(dark_lang_dil::parser::ir::types::Type::Integer(1)));
        let zero = b.const_index(0);
        let len = b
            .op("memref.dim")
            .operand(sval)
            .operand(zero)
            .result(idx_ty)
            .build()
            .iter()
            .next()
            .copied()
            .unwrap_or(Value::POISON);
        let expected_len = b.const_index(lit.len() as i64);
        let len_eq = b.cmpi(IntPredicate::Eq, len, expected_len);
        if lit.is_empty() {
            return len_eq;
        }
        let check_blk = b.block(&[]);
        let done_blk = b.block(&[i1_ty]);
        let false_val = b.const_bool(false);
        b.cond_br(len_eq, (check_blk, &[]), (done_blk, &[false_val]));

        b.at(check_blk);
        let mut all_eq = b.const_bool(true);
        for (i, &byte) in lit.iter().enumerate() {
            let idx = b.const_index(i as i64);
            let loaded = b
                .op("memref.load")
                .operand(sval)
                .operand(idx)
                .result(i8_ty)
                .build()
                .iter()
                .next()
                .copied()
                .unwrap_or(Value::POISON);
            let expected = b.const_int(i8_ty, i64::from(byte as i8));
            let eq = b.cmpi(IntPredicate::Eq, loaded, expected);
            all_eq = if i == 0 { eq } else { b.andi(all_eq, eq) };
        }
        b.br(done_blk, &[all_eq]);
        b.at(done_blk);
        b.block_arg(done_blk, 0)
    }

    /// Emits an inline verification that `sval` (already known to have length `lit.len()` and byte
    /// `checked_pos` equal to `lit[checked_pos]`) equals `lit`, branching to `on_match` or `on_miss`.
    fn emit_str_bytes_verify(
        &self,
        b: &mut Builder,
        sval: Value,
        lit: &[u8],
        checked_pos: Option<usize>,
        on_match: Block,
        on_miss: Block,
    ) {
        let i8_ty = Ty::from_ir(self.s.vm.context().intern_type(dark_lang_dil::parser::ir::types::Type::Integer(8)));
        let mut acc: Option<Value> = None;
        for (i, &byte) in lit.iter().enumerate() {
            if Some(i) == checked_pos {
                continue;
            }
            let idx = b.const_index(i as i64);
            let loaded = b
                .op("memref.load")
                .operand(sval)
                .operand(idx)
                .result(i8_ty)
                .build()
                .iter()
                .next()
                .copied()
                .unwrap_or(Value::POISON);
            let expected = b.const_int(i8_ty, i64::from(byte as i8));
            let eq = b.cmpi(IntPredicate::Eq, loaded, expected);
            acc = Some(match acc {
                None => eq,
                Some(prev) => b.andi(prev, eq),
            });
        }
        match acc {
            None => b.br(on_match, &[]),
            Some(cond) => b.cond_br(cond, (on_match, &[]), (on_miss, &[])),
        }
    }

    /// Compile-time O(1) length + optimal distinguishing-byte dispatch for multi-arm (`>= 4`)
    /// constant `str` `match` statements:
    ///
    /// 1. `cf.switch %len : i64` jumps directly to the length bucket.
    /// 2. Inside each length bucket with `>= 2` strings of length `L > 0`, picks the byte position
    ///    `pos in 0..L` maximizing unique byte values and emits a nested `cf.switch %byte_at_pos : i8`.
    /// 3. At each leaf, verifies only the remaining unchecked bytes inline before branching to the
    ///    arm body (or `default_blk` on mismatch).
    fn try_lower_string_switch(
        &mut self,
        lw: &mut Lowerer,
        b: &mut Builder,
        source: u32,
        _at: NodeId,
        scope_id: LoopId,
        items: &[CoreId],
        exit: Block,
    ) -> Result<bool, String> {
        use std::collections::BTreeMap;

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum StrVar {
            Local(LocalId),
            Param(u16),
        }

        let str_var = |core: &crate::desugar::core::Body, id: CoreId| -> Option<StrVar> {
            match core.node(id).kind {
                Kind::Local(l) => Some(StrVar::Local(l)),
                Kind::Param(i) => Some(StrVar::Param(i)),
                _ => None,
            }
        };

        fn arm_is_unguarded(core: &crate::desugar::core::Body, id: CoreId, scope_id: LoopId) -> bool {
            match &core.node(id).kind {
                Kind::Break { to, .. } => *to == scope_id,
                Kind::Unreachable => true,
                Kind::Block { stmts, value: None } => {
                    let s = core.items(*stmts);
                    s.last().is_some_and(|&last| arm_is_unguarded(core, last, scope_id))
                }
                _ => false,
            }
        }

        let mut subject: Option<(StrVar, CoreId)> = None;
        let mut seen_lits: Vec<std::sync::Arc<[u8]>> = Vec::new();
        // Group by byte length: len -> Vec<(lit_bytes, arm_body_core_id)>
        let mut by_len: BTreeMap<usize, Vec<(std::sync::Arc<[u8]>, CoreId)>> = BTreeMap::new();
        let mut arm_count = 0usize;

        for &stmt in &items[..items.len() - 1] {
            let Kind::If { cond, then, otherwise: None } = self.core.node(stmt).kind else {
                return Ok(false);
            };
            if !arm_is_unguarded(self.core, then, scope_id) {
                return Ok(false);
            }
            let Kind::Compare { op: crate::desugar::core::Cmp::Eq, a, b: rhs } =
                &self.core.node(cond).kind
            else {
                return Ok(false);
            };
            let pair = match (
                str_var(self.core, *a),
                &self.core.node(*rhs).kind,
                &self.core.node(*a).kind,
                str_var(self.core, *rhs),
            ) {
                (Some(v), Kind::Bytes(lit), _, _) => Some((v, *a, lit.clone())),
                (_, _, Kind::Bytes(lit), Some(v)) => Some((v, *rhs, lit.clone())),
                _ => None,
            };
            let Some((v, v_node, lit)) = pair else {
                return Ok(false);
            };
            match subject {
                None => subject = Some((v, v_node)),
                Some((prev, _)) if prev != v => return Ok(false),
                _ => {}
            }
            if !seen_lits.iter().any(|s| s.as_ref() == lit.as_ref()) {
                seen_lits.push(lit.clone());
                by_len.entry(lit.len()).or_default().push((lit, then));
                arm_count += 1;
            }
        }

        if arm_count < 4 {
            return Ok(false);
        }
        let Some((_, subj_node)) = subject else {
            return Ok(false);
        };
        let Some(sval) = self.lower(lw, b, source, subj_node)? else {
            return Ok(false);
        };
        if !matches!(
            self.s.vm.context().get_type(sval.ty().ir().base()),
            Some(dark_lang_dil::parser::ir::types::Type::Memref { .. })
        ) {
            return Ok(false);
        }

        let idx_ty = Ty::from_ir(self.s.vm.context().intern_type(dark_lang_dil::parser::ir::types::Type::Index));
        let word_ty = Ty::from_ir(
            self.s
                .vm
                .context()
                .intern_type(dark_lang_dil::parser::ir::types::Type::Integer(
                    self.s.rules.pointer_width,
                )),
        );
        let i8_ty = Ty::from_ir(self.s.vm.context().intern_type(dark_lang_dil::parser::ir::types::Type::Integer(8)));
        let zero = b.const_index(0);
        let raw_len = b
            .op("memref.dim")
            .operand(sval)
            .operand(zero)
            .result(idx_ty)
            .build()
            .iter()
            .next()
            .copied()
            .unwrap_or(Value::POISON);
        let len_int = b
            .op("arith.index_cast")
            .operand(raw_len)
            .result(word_ty)
            .build()
            .iter()
            .next()
            .copied()
            .unwrap_or(Value::POISON);

        let default_stmt = items[items.len() - 1];
        let default_blk = b.block(&[]);
        let targets = self.loops.get(&scope_id).copied();

        // Create one top-level dispatch block per distinct string length.
        let mut len_cases: SmallVec<[(i128, Block, &[Value]); 16]> = SmallVec::new();
        let mut bucket_blocks: Vec<(usize, Block, Vec<(std::sync::Arc<[u8]>, CoreId)>)> = Vec::new();
        for (len, entries) in by_len {
            let blk = b.block(&[]);
            len_cases.push((len as i128, blk, &[]));
            bucket_blocks.push((len, blk, entries));
        }

        b.switch(len_int, (default_blk, &[]), &len_cases);

        // Emit each length bucket.
        let mut pending_arms: Vec<(Block, CoreId)> = Vec::new();
        for (len, blk, entries) in bucket_blocks {
            b.at(blk);
            if len == 0 {
                let arm_blk = b.block(&[]);
                b.br(arm_blk, &[]);
                pending_arms.push((arm_blk, entries[0].1));
                continue;
            }
            if entries.len() == 1 {
                let arm_blk = b.block(&[]);
                self.emit_str_bytes_verify(b, sval, &entries[0].0, None, arm_blk, default_blk);
                pending_arms.push((arm_blk, entries[0].1));
                continue;
            }
            // Pick optimal distinguishing byte position `pos in 0..len` maximizing distinct byte count!
            let mut best_pos = 0usize;
            let mut best_distinct = 0usize;
            for pos in 0..len {
                let mut seen = [false; 256];
                let mut distinct = 0usize;
                for (lit, _) in &entries {
                    let byte = lit[pos] as usize;
                    if !seen[byte] {
                        seen[byte] = true;
                        distinct += 1;
                    }
                }
                if distinct > best_distinct {
                    best_distinct = distinct;
                    best_pos = pos;
                    if distinct == entries.len() {
                        break; // perfect hash on a single byte!
                    }
                }
            }
            let pos_val = b.const_index(best_pos as i64);
            let ch = b
                .op("memref.load")
                .operand(sval)
                .operand(pos_val)
                .result(i8_ty)
                .build()
                .iter()
                .next()
                .copied()
                .unwrap_or(Value::POISON);

            let mut by_byte: BTreeMap<i8, Vec<(std::sync::Arc<[u8]>, CoreId)>> = BTreeMap::new();
            for (lit, arm) in entries {
                by_byte.entry(lit[best_pos] as i8).or_default().push((lit, arm));
            }
            let mut byte_cases: SmallVec<[(i128, Block, &[Value]); 16]> = SmallVec::new();
            let mut sub_blocks: Vec<(Block, Vec<(std::sync::Arc<[u8]>, CoreId)>)> = Vec::new();
            for (byte_val, sub_entries) in by_byte {
                let sblk = b.block(&[]);
                byte_cases.push((i128::from(byte_val), sblk, &[]));
                sub_blocks.push((sblk, sub_entries));
            }
            b.switch(ch, (default_blk, &[]), &byte_cases);

            for (sblk, sub_entries) in sub_blocks {
                b.at(sblk);
                for (idx, (lit, arm)) in sub_entries.iter().enumerate() {
                    let arm_blk = b.block(&[]);
                    let next_miss = if idx + 1 < sub_entries.len() {
                        b.block(&[])
                    } else {
                        default_blk
                    };
                    self.emit_str_bytes_verify(b, sval, lit, Some(best_pos), arm_blk, next_miss);
                    pending_arms.push((arm_blk, *arm));
                    if idx + 1 < sub_entries.len() {
                        b.at(next_miss);
                    }
                }
            }
        }

        // Lower all arm bodies and default arm.
        for (arm_blk, then) in pending_arms {
            b.at(arm_blk);
            let _ = self.lower(lw, b, source, then)?;
            if !b.is_terminated() && targets.is_some_and(|t| !t.value) {
                let values = self.exit_carried(targets);
                b.br(exit, &values);
            }
        }
        b.at(default_blk);
        let _ = self.lower(lw, b, source, default_stmt)?;
        if !b.is_terminated() && targets.is_some_and(|t| !t.value) {
            let values = self.exit_carried(targets);
            b.br(exit, &values);
        }
        Ok(true)
    }
}
