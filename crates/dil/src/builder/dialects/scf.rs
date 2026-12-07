//! `scf`: structured control flow, with regions as closures.

use std::panic::Location;

use super::super::{Attr, Builder, IntoValues, OpBuilder, Ty, TyKind, Value, Values};
use crate::parser::ir::op::RegionKind;

impl Builder {
    /// `scf.yield` with `values`, checked against the types the op around the region produces.
    fn yield_checked(
        &mut self,
        owner: &str,
        values: &[Value],
        expected: &[Ty],
        at: &'static Location<'static>,
    ) {
        if values.iter().any(|v| v.is_poison()) {
            return;
        }
        if values.len() != expected.len() {
            self.fail(
                Some(owner),
                format!(
                    "the region yields {} value(s), the op produces {}",
                    values.len(),
                    expected.len()
                ),
                at,
            );
            return;
        }
        for (i, (v, want)) in values.iter().zip(expected).enumerate() {
            if v.ty != *want {
                let (have, want) = (self.type_string(v.ty), self.type_string(*want));
                self.fail(
                    Some(owner),
                    format!("value {} yielded is {have}, the op produces {want}", i + 1),
                    at,
                );
                return;
            }
        }
        OpBuilder::start(self, "scf.yield", at)
            .operands(values)
            .build();
    }

    /// `scf.condition(%cond) forwarded`, checked against the types the loop produces.
    fn condition_checked(
        &mut self,
        cond: Value,
        forwarded: &[Value],
        expected: &[Ty],
        at: &'static Location<'static>,
    ) {
        if cond.is_poison() || forwarded.iter().any(|v| v.is_poison()) {
            return;
        }
        if self.kind(cond.ty) != TyKind::Int(1) {
            let found = self.type_string(cond.ty);
            self.fail(
                Some("scf.while"),
                format!("the condition must be i1, found {found}"),
                at,
            );
            return;
        }
        if forwarded.len() != expected.len() {
            self.fail(
                Some("scf.while"),
                format!(
                    "the condition forwards {} value(s), the loop produces {}",
                    forwarded.len(),
                    expected.len()
                ),
                at,
            );
            return;
        }
        for (i, (v, want)) in forwarded.iter().zip(expected).enumerate() {
            if v.ty != *want {
                let (have, want) = (self.type_string(v.ty), self.type_string(*want));
                self.fail(
                    Some("scf.while"),
                    format!(
                        "value {} forwarded is {have}, the loop produces {want}",
                        i + 1
                    ),
                    at,
                );
                return;
            }
        }
        OpBuilder::start(self, "scf.condition", at)
            .operand(cond)
            .operands(forwarded)
            .build();
    }
}

/// The `scf` dialect. Each region is a closure that builds its body and returns what it yields.
///
/// ```
/// # use dark_lang_dil::builder::prelude::*;
/// let mut b = Builder::new();
/// let (i64, index) = (b.i64(), b.index());
/// b.func("clamp_sum").arg("n", index).returns(&[i64]).define(|b, a| {
///     let (zero, one) = (b.const_index(0), b.const_index(1));
///     let init = b.const_int(i64, 0);
///     let total = b.for_loop(zero, a[0], one, &[init], |b, i, carried| {
///         let i = b.index_cast(i, i64);
///         let sum = b.addi(carried[0], i);
///         sum
///     });
///     total[0]
/// });
/// ```
/// The body of one case of `index_switch`.
pub type CaseBody<'a> = Box<dyn FnOnce(&mut Builder) -> Values + 'a>;

pub trait ScfOps {
    /// `scf.for %i = %lb to %ub step %step iter_args(…)`: runs `body` with the index and the
    /// values carried from the last round (`inits` the first time); it returns the values for
    /// the next. Returns the values after the last round.
    fn for_loop<R: IntoValues>(
        &mut self,
        lower: Value,
        upper: Value,
        step: Value,
        inits: &[Value],
        body: impl FnOnce(&mut Builder, Value, &Values) -> R,
    ) -> Values;

    /// `scf.while (%x = init…) : (ins) -> (result_types) { before } do { after }`.
    ///
    /// `before` gets the carried values (typed like `inits`) and returns the condition (`i1`)
    /// and the values to forward. The forwarded values are the loop's results when the condition
    /// fails and the arguments of `after` when it holds, so both have the types `result_types`.
    /// `after` returns the values for the next round, typed like `inits`.
    fn while_loop<C: IntoValues, A: IntoValues>(
        &mut self,
        inits: &[Value],
        result_types: &[Ty],
        before: impl FnOnce(&mut Builder, &Values) -> (Value, C),
        after: impl FnOnce(&mut Builder, &Values) -> A,
    ) -> Values;

    /// `scf.condition(%cond) args`, for a `before` region that ends some other way.
    fn scf_condition(&mut self, cond: Value, forwarded: &[Value]);

    /// `scf.yield`, for a region that ends some other way than by its closure returning values.
    fn scf_yield(&mut self, values: &[Value]);

    /// `scf.execute_region -> types { … }`: `body` runs once, and may branch among blocks of its own.
    fn execute_region<R: IntoValues>(
        &mut self,
        result_types: &[Ty],
        body: impl FnOnce(&mut Builder) -> R,
    ) -> Values;

    /// `scf.index_switch %selector -> types case 2 { … } … default { … }`: the body of the case that is the selector
    /// runs, else `default`. Each returns the values the op gives.
    fn index_switch<R: IntoValues>(
        &mut self,
        selector: Value,
        result_types: &[Ty],
        cases: Vec<(i64, CaseBody<'_>)>,
        default: impl FnOnce(&mut Builder) -> R,
    ) -> Values;

    /// `scf.forall (%i, …) in (%n, …) { … }`: `body` runs for every index below the bounds, in any order.
    fn forall(&mut self, upper_bounds: &[Value], body: impl FnOnce(&mut Builder, &Values));

    /// `scf.parallel (%i, …) = (lbs) to (ubs) step (steps) { … }`, with nothing to combine.
    fn parallel(
        &mut self,
        lower: &[Value],
        upper: &[Value],
        step: &[Value],
        body: impl FnOnce(&mut Builder, &Values),
    );

    /// `scf.parallel (%i, …) = (lbs) to (ubs) step (steps) init (inits) -> (T…) { … scf.reduce(…) … }`.
    #[allow(clippy::too_many_arguments)]
    fn parallel_reduce(
        &mut self,
        lower: &[Value],
        upper: &[Value],
        step: &[Value],
        inits: &[Value],
        attrs: &[(&str, Attr)],
        body: impl FnOnce(&mut Builder, &Values) -> Vec<Value>,
        combine: impl FnMut(&mut Builder, usize, Value, Value) -> Value,
    ) -> Values;
}

impl ScfOps for Builder {
    #[track_caller]
    fn for_loop<R: IntoValues>(
        &mut self,
        lower: Value,
        upper: Value,
        step: Value,
        inits: &[Value],
        body: impl FnOnce(&mut Builder, Value, &Values) -> R,
    ) -> Values {
        let at = Location::caller();
        let poison = || inits.iter().map(|_| Value::POISON).collect::<Values>();
        if [lower, upper, step]
            .iter()
            .chain(inits)
            .any(|v| v.is_poison())
        {
            return poison();
        }
        let iv_ty = lower.ty;
        let problem = if !self.is_int_like(iv_ty) || self.element(iv_ty) != iv_ty {
            Some(format!(
                "the bounds must be integers or `index`, found {}",
                self.type_string(iv_ty)
            ))
        } else if upper.ty != iv_ty || step.ty != iv_ty {
            Some(format!(
                "the bounds and step must have one type: {}, {}, {}",
                self.type_string(lower.ty),
                self.type_string(upper.ty),
                self.type_string(step.ty)
            ))
        } else {
            None
        };
        if let Some(p) = problem {
            self.fail(Some("scf.for"), p, at);
            return poison();
        }

        let carried_types: Vec<Ty> = inits.iter().map(|v| v.ty).collect();
        let mut op = OpBuilder::start(self, "scf.for", at)
            .operand(lower)
            .operand(upper)
            .operand(step)
            .operands(inits)
            .results(&carried_types);
        let mut entry = vec![(None, iv_ty)];
        entry.extend(carried_types.iter().map(|&t| (None, t)));
        let types = carried_types.clone();
        op.with_region(RegionKind::SsaCfg, &entry, |b, args| {
            let iv = args[0];
            let carried: Values = args.iter().skip(1).copied().collect();
            let next = body(b, iv, &carried).into_values();
            if !b.is_terminated() {
                b.yield_checked("scf.for", &next, &types, at);
            }
        });
        op.build()
    }

    #[track_caller]
    fn while_loop<C: IntoValues, A: IntoValues>(
        &mut self,
        inits: &[Value],
        result_types: &[Ty],
        before: impl FnOnce(&mut Builder, &Values) -> (Value, C),
        after: impl FnOnce(&mut Builder, &Values) -> A,
    ) -> Values {
        let at = Location::caller();
        let poison = || {
            result_types
                .iter()
                .map(|_| Value::POISON)
                .collect::<Values>()
        };
        if inits.iter().any(|v| v.is_poison()) {
            return poison();
        }
        let init_types: Vec<Ty> = inits.iter().map(|v| v.ty).collect();
        let results = result_types.to_vec();
        let mut op = OpBuilder::start(self, "scf.while", at)
            .operands(inits)
            .results(result_types);
        let entry: Vec<_> = init_types.iter().map(|&t| (None, t)).collect();
        op.with_region(RegionKind::SsaCfg, &entry, |b, args| {
            let (cond, forwarded) = before(b, args);
            if !b.is_terminated() {
                let forwarded = forwarded.into_values();
                b.condition_checked(cond, &forwarded, &results, at);
            }
        });
        let entry: Vec<_> = result_types.iter().map(|&t| (None, t)).collect();
        op.with_region(RegionKind::SsaCfg, &entry, |b, args| {
            let next = after(b, args).into_values();
            if !b.is_terminated() {
                b.yield_checked("scf.while", &next, &init_types, at);
            }
        });
        op.build()
    }

    #[track_caller]
    fn scf_condition(&mut self, cond: Value, forwarded: &[Value]) {
        let at = Location::caller();
        if cond.is_poison() || forwarded.iter().any(|v| v.is_poison()) {
            return;
        }
        OpBuilder::start(self, "scf.condition", at)
            .operand(cond)
            .operands(forwarded)
            .build();
    }

    #[track_caller]
    fn scf_yield(&mut self, values: &[Value]) {
        let at = Location::caller();
        if values.iter().any(|v| v.is_poison()) {
            return;
        }
        OpBuilder::start(self, "scf.yield", at)
            .operands(values)
            .build();
    }

    #[track_caller]
    fn execute_region<R: IntoValues>(
        &mut self,
        result_types: &[Ty],
        body: impl FnOnce(&mut Builder) -> R,
    ) -> Values {
        let at = Location::caller();
        let types = result_types.to_vec();
        let mut op = OpBuilder::start(self, "scf.execute_region", at).results(result_types);
        op.with_region(RegionKind::SsaCfg, &[], |b, _| {
            let values = body(b).into_values();
            if !b.is_terminated() {
                b.yield_checked("scf.execute_region", &values, &types, at);
            }
        });
        op.build()
    }

    #[track_caller]
    fn index_switch<R: IntoValues>(
        &mut self,
        selector: Value,
        result_types: &[Ty],
        cases: Vec<(i64, CaseBody<'_>)>,
        default: impl FnOnce(&mut Builder) -> R,
    ) -> Values {
        let at = Location::caller();
        let poison = || {
            result_types
                .iter()
                .map(|_| Value::POISON)
                .collect::<Values>()
        };
        if selector.is_poison() {
            return poison();
        }
        let types = result_types.to_vec();
        let values: Vec<i64> = cases.iter().map(|(v, _)| *v).collect();
        let mut op = OpBuilder::start(self, "scf.index_switch", at)
            .operand(selector)
            .results(result_types)
            .attr("cases", Attr::list(values.iter().map(|&v| Attr::int(v))));
        for (_, body) in cases {
            op.with_region(RegionKind::SsaCfg, &[], |b, _| {
                let values = body(b);
                if !b.is_terminated() {
                    b.yield_checked("scf.index_switch", &values, &types, at);
                }
            });
        }
        op.with_region(RegionKind::SsaCfg, &[], |b, _| {
            let values = default(b).into_values();
            if !b.is_terminated() {
                b.yield_checked("scf.index_switch", &values, &types, at);
            }
        });
        op.build()
    }

    #[track_caller]
    fn forall(&mut self, upper_bounds: &[Value], body: impl FnOnce(&mut Builder, &Values)) {
        let at = Location::caller();
        if upper_bounds.iter().any(|v| v.is_poison()) {
            return;
        }
        let index = self.index();
        let entry: Vec<_> = upper_bounds.iter().map(|_| (None, index)).collect();
        let mut op = OpBuilder::start(self, "scf.forall", at).operands(upper_bounds);
        op.with_region(RegionKind::SsaCfg, &entry, |b, args| {
            body(b, &args.iter().copied().collect::<Values>());
            if !b.is_terminated() {
                b.yield_checked("scf.forall", &[], &[], at);
            }
        });
        op.build();
    }

    #[track_caller]
    fn parallel(
        &mut self,
        lower: &[Value],
        upper: &[Value],
        step: &[Value],
        body: impl FnOnce(&mut Builder, &Values),
    ) {
        let at = Location::caller();
        if lower.iter().chain(upper).chain(step).any(|v| v.is_poison()) {
            return;
        }
        if lower.len() != upper.len() || lower.len() != step.len() {
            self.fail(
                Some("scf.parallel"),
                "one lower bound, upper bound and step for each induction variable".to_owned(),
                at,
            );
            return;
        }
        let index = self.index();
        let entry: Vec<_> = lower.iter().map(|_| (None, index)).collect();
        let mut op = OpBuilder::start(self, "scf.parallel", at)
            .operands(lower)
            .operands(upper)
            .operands(step);
        op.with_region(RegionKind::SsaCfg, &entry, |b, args| {
            body(b, &args.iter().copied().collect::<Values>());
            if !b.is_terminated() {
                OpBuilder::start(b, "scf.reduce", at).build();
            }
        });
        op.build();
    }

    #[track_caller]
    fn parallel_reduce(
        &mut self,
        lower: &[Value],
        upper: &[Value],
        step: &[Value],
        inits: &[Value],
        attrs: &[(&str, Attr)],
        body: impl FnOnce(&mut Builder, &Values) -> Vec<Value>,
        mut combine: impl FnMut(&mut Builder, usize, Value, Value) -> Value,
    ) -> Values {
        let at = Location::caller();
        let poison = || inits.iter().map(|_| Value::POISON).collect::<Values>();
        if lower
            .iter()
            .chain(upper)
            .chain(step)
            .chain(inits)
            .any(|v| v.is_poison())
        {
            return poison();
        }
        if lower.len() != upper.len() || lower.len() != step.len() {
            self.fail(
                Some("scf.parallel"),
                "one lower bound, upper bound and step for each induction variable".to_owned(),
                at,
            );
            return poison();
        }
        let index = self.index();
        let entry: Vec<_> = lower.iter().map(|_| (None, index)).collect();
        let res_tys: Vec<Ty> = inits.iter().map(|&v| v.ty).collect();
        let mut op = OpBuilder::start(self, "scf.parallel", at)
            .operands(lower)
            .operands(upper)
            .operands(step)
            .operands(inits)
            .results(&res_tys);
        for (k, v) in attrs {
            op = op.attr(k, v.clone());
        }
        op.with_region(RegionKind::SsaCfg, &entry, |b, args| {
            let contribs = body(b, &args.iter().copied().collect::<Values>());
            if !b.is_terminated() {
                let mut red = OpBuilder::start(b, "scf.reduce", at).operands(&contribs);
                for (idx, &cval) in contribs.iter().enumerate() {
                    let cty = cval.ty;
                    red.with_region(RegionKind::SsaCfg, &[(None, cty), (None, cty)], |rb, rargs| {
                        let out = combine(rb, idx, rargs[0], rargs[1]);
                        OpBuilder::start(rb, "scf.reduce.return", at).operand(out).build();
                    });
                }
                red.build();
            }
        });
        op.build()
    }
}
