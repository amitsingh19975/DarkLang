//! `affine`: maps, sets and the loops and applies that use them.

use std::panic::Location;

use super::super::{Attr, Builder, IntoValues, OpBuilder, Ty, TyKind, Value, Values};
use crate::parser::{
    dialects::affine::{AffineExprId, AffineMapId, AffineSetId, AffineStore},
    ir::op::RegionKind,
};

/// An affine expression, made by an [`AffineCx`]. Cheap to copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Aff(AffineExprId);

/// A map `(d0..)[s0..] -> (…)` made by [`AffineOps::affine_map`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AffMap {
    id: AffineMapId,
    dims: u32,
    symbols: u32,
    results: u32,
}

impl AffMap {
    pub fn dims(&self) -> usize {
        self.dims as usize
    }

    pub fn symbols(&self) -> usize {
        self.symbols as usize
    }

    pub fn results(&self) -> usize {
        self.results as usize
    }
}

/// A set `(d0..)[s0..] : (…)` made by [`AffineOps::affine_set`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AffSet(AffineSetId);

/// A bound of an `affine.for`: a constant, or an `index` value.
#[derive(Debug, Clone, Copy)]
pub enum Bound {
    Const(i64),
    Value(Value),
}

impl From<i64> for Bound {
    fn from(v: i64) -> Bound {
        Bound::Const(v)
    }
}

impl From<Value> for Bound {
    fn from(v: Value) -> Bound {
        Bound::Value(v)
    }
}

/// Builds the expressions of one map or set. Mistakes (a product of two dimensions, a divisor
/// that is not a positive constant, a dimension out of range) are reported where the map or set
/// is made.
pub struct AffineCx {
    store: std::sync::Arc<AffineStore>,
    problems: Vec<String>,
}

impl AffineCx {
    fn ok(&mut self, r: Result<AffineExprId, crate::parser::dialects::affine::AffineError>) -> Aff {
        match r {
            Ok(id) => Aff(id),
            Err(e) => {
                self.problems.push(e.to_string());
                Aff(self.store.constant(0))
            }
        }
    }

    /// The constant `v`.
    pub fn c(&mut self, v: i64) -> Aff {
        Aff(self.store.constant(v))
    }

    /// The dimension `d<pos>`.
    pub fn d(&mut self, pos: u32) -> Aff {
        Aff(self.store.dim(pos))
    }

    /// The symbol `s<pos>`.
    pub fn s(&mut self, pos: u32) -> Aff {
        Aff(self.store.symbol(pos))
    }

    pub fn add(&mut self, a: Aff, b: Aff) -> Aff {
        let r = self.store.add(a.0, b.0);
        self.ok(r)
    }

    pub fn sub(&mut self, a: Aff, b: Aff) -> Aff {
        let r = self.store.sub(a.0, b.0);
        self.ok(r)
    }

    pub fn neg(&mut self, a: Aff) -> Aff {
        let r = self.store.neg(a.0);
        self.ok(r)
    }

    /// `a * b`: one side must be a constant or symbols only.
    pub fn mul(&mut self, a: Aff, b: Aff) -> Aff {
        let r = self.store.mul(a.0, b.0);
        self.ok(r)
    }

    pub fn floordiv(&mut self, a: Aff, b: Aff) -> Aff {
        let r = self.store.floordiv(a.0, b.0);
        self.ok(r)
    }

    pub fn ceildiv(&mut self, a: Aff, b: Aff) -> Aff {
        let r = self.store.ceildiv(a.0, b.0);
        self.ok(r)
    }

    pub fn rem(&mut self, a: Aff, b: Aff) -> Aff {
        let r = self.store.rem(a.0, b.0);
        self.ok(r)
    }
}

/// The `affine` dialect.
///
/// ```
/// # use dark_lang_dil::builder::prelude::*;
/// let mut b = Builder::new();
/// let index = b.index();
/// b.func("f").arg("n", index).define(|b, a| {
///     // (d0)[s0] -> (d0 * 2 + s0)
///     let map = b.affine_map(1, 1, |e| {
///         let (d, s, two) = (e.d(0), e.s(0), e.c(2));
///         let twice = e.mul(d, two);
///         vec![e.add(twice, s)]
///     });
///     b.affine_for(0, 10, 1, |b, i| {
///         b.affine_apply(map, &[i], &[a[0]]);
///     });
/// });
/// ```
pub trait AffineOps {
    /// Makes a map of `dims` dimensions and `symbols` symbols; `results` builds its results.
    fn affine_map(
        &mut self,
        dims: u32,
        symbols: u32,
        results: impl FnOnce(&mut AffineCx) -> Vec<Aff>,
    ) -> AffMap;

    /// Makes a set; `constraints` pairs each expression with `true` for `== 0` or `false`
    /// for `>= 0`.
    fn affine_set(
        &mut self,
        dims: u32,
        symbols: u32,
        constraints: impl FnOnce(&mut AffineCx) -> Vec<(Aff, bool)>,
    ) -> AffSet;

    /// `affine.apply #map(dims)[symbols]`: a map with one result, applied to `index` values.
    fn affine_apply(&mut self, map: AffMap, dims: &[Value], symbols: &[Value]) -> Value;

    /// `affine.for %i = lower to upper step step { body }`: runs `body` with the induction
    /// variable. The step is a positive constant.
    fn affine_for(
        &mut self,
        lower: impl Into<Bound>,
        upper: impl Into<Bound>,
        step: i64,
        body: impl FnOnce(&mut Builder, Value),
    );

    /// `affine.yield`, for a loop body that ends some other way.
    fn affine_yield(&mut self);

    /// `affine.if #set(dims)[symbols] -> results { then } else { otherwise }`: `then` runs where the set holds for the
    /// operands (`index` values), `otherwise` where it doesn't; each gives the values its region yields.
    fn affine_if<T: IntoValues, E: IntoValues>(
        &mut self,
        set: AffSet,
        dims: &[Value],
        symbols: &[Value],
        results: &[Ty],
        then: impl FnOnce(&mut Builder) -> T,
        otherwise: impl FnOnce(&mut Builder) -> E,
    ) -> Values;
}

impl Builder {
    fn affine_cx(&self) -> AffineCx {
        AffineCx {
            store: self.ctx.extension::<AffineStore>(),
            problems: Vec::new(),
        }
    }

    fn report_affine(
        &mut self,
        owner: &str,
        problems: Vec<String>,
        at: &'static Location<'static>,
    ) -> bool {
        let bad = !problems.is_empty();
        for p in problems {
            self.fail(Some(owner), p, at);
        }
        bad
    }
}

impl AffineOps for Builder {
    #[track_caller]
    fn affine_map(
        &mut self,
        dims: u32,
        symbols: u32,
        results: impl FnOnce(&mut AffineCx) -> Vec<Aff>,
    ) -> AffMap {
        let at = Location::caller();
        let mut cx = self.affine_cx();
        let exprs = results(&mut cx);
        let problems = std::mem::take(&mut cx.problems);
        let count = exprs.len() as u32;
        let made = cx.store.make_map(dims, symbols, exprs.iter().map(|e| e.0));
        let bad = self.report_affine("affine.map", problems, at);
        let id = match made {
            Ok(id) if !bad => id,
            Ok(_) => cx.store.identity_map(dims),
            Err(e) => {
                self.fail(Some("affine.map"), e.to_string(), at);
                cx.store.identity_map(dims)
            }
        };
        AffMap {
            id,
            dims,
            symbols,
            results: count,
        }
    }

    #[track_caller]
    fn affine_set(
        &mut self,
        dims: u32,
        symbols: u32,
        constraints: impl FnOnce(&mut AffineCx) -> Vec<(Aff, bool)>,
    ) -> AffSet {
        let at = Location::caller();
        let mut cx = self.affine_cx();
        let list = constraints(&mut cx);
        let problems = std::mem::take(&mut cx.problems);
        let made = cx
            .store
            .make_set(dims, symbols, list.iter().map(|(e, eq)| (e.0, *eq)));
        self.report_affine("affine.set", problems, at);
        match made {
            Ok(id) => AffSet(id),
            Err(e) => {
                self.fail(Some("affine.set"), e.to_string(), at);
                AffSet(
                    cx.store
                        .make_set(dims, symbols, [])
                        .expect("an empty set is valid"),
                )
            }
        }
    }

    #[track_caller]
    fn affine_apply(&mut self, map: AffMap, dims: &[Value], symbols: &[Value]) -> Value {
        let at = Location::caller();
        let index = self.index();
        if dims.iter().chain(symbols).any(|v| v.is_poison()) {
            return Value::POISON;
        }
        let problem = if dims.len() != map.dims() {
            Some(format!(
                "the map has {} dimension(s), {} given",
                map.dims(),
                dims.len()
            ))
        } else if symbols.len() != map.symbols() {
            Some(format!(
                "the map has {} symbol(s), {} given",
                map.symbols(),
                symbols.len()
            ))
        } else if map.results() != 1 {
            Some(format!(
                "needs a map with exactly one result, this has {}",
                map.results()
            ))
        } else {
            dims.iter()
                .chain(symbols)
                .find(|v| v.ty != index)
                .map(|v| format!("operands must be `index`, found {}", self.type_string(v.ty)))
        };
        if let Some(p) = problem {
            self.fail(Some("affine.apply"), p, at);
            return Value::POISON;
        }
        OpBuilder::start(self, "affine.apply", at)
            .operands(dims)
            .operands(symbols)
            .result(index)
            .attr("map", Attr::AffineMap(map.id))
            .build()
            .one()
    }

    #[track_caller]
    fn affine_for(
        &mut self,
        lower: impl Into<Bound>,
        upper: impl Into<Bound>,
        step: i64,
        body: impl FnOnce(&mut Builder, Value),
    ) {
        let at = Location::caller();
        let index = self.index();
        let (lower, upper) = (lower.into(), upper.into());
        if step < 1 {
            self.fail(
                Some("affine.for"),
                format!("the step must be positive, found {step}"),
                at,
            );
            return;
        }
        let mut op = OpBuilder::start(self, "affine.for", at);
        for (key, bound) in [("lower_bound", lower), ("upper_bound", upper)] {
            op = match bound {
                Bound::Const(v) => op.attr(key, Attr::int_of(index, v)),
                Bound::Value(v) => {
                    if !v.is_poison() && v.ty != index {
                        let found = op.builder().type_string(v.ty);
                        op.error(format!(
                            "a bound must be an integer constant or `index`, found {found}"
                        ));
                    }
                    op.operand(v)
                }
            };
        }
        let mut op = op.attr("step", Attr::int_of(index, step));
        op.with_region(RegionKind::SsaCfg, &[(None, index)], |b, args| {
            body(b, args[0]);
            if !b.is_terminated() {
                b.affine_yield();
            }
        });
        op.build();
    }

    #[track_caller]
    fn affine_yield(&mut self) {
        let at = Location::caller();
        OpBuilder::start(self, "affine.yield", at).build();
    }

    #[track_caller]
    fn affine_if<T: IntoValues, E: IntoValues>(
        &mut self,
        set: AffSet,
        dims: &[Value],
        symbols: &[Value],
        results: &[Ty],
        then: impl FnOnce(&mut Builder) -> T,
        otherwise: impl FnOnce(&mut Builder) -> E,
    ) -> Values {
        let at = Location::caller();
        let index = self.index();
        let poison = || results.iter().map(|_| Value::POISON).collect::<Values>();
        if dims.iter().chain(symbols).any(|v| v.is_poison()) {
            return poison();
        }
        if let Some(v) = dims.iter().chain(symbols).find(|v| v.ty != index) {
            let found = self.type_string(v.ty);
            self.fail(Some("affine.if"), format!("operands must be `index`, found {found}"), at);
            return poison();
        }
        let mut op = OpBuilder::start(self, "affine.if", at)
            .operands(dims)
            .operands(symbols)
            .results(results)
            .attr("condition", Attr::AffineSet(set.0));
        op.with_region(RegionKind::SsaCfg, &[], |b, _| {
            let values = then(b).into_values();
            if !b.is_terminated() {
                OpBuilder::start(b, "affine.yield", at).operands(&values).build();
            }
        });
        op.with_region(RegionKind::SsaCfg, &[], |b, _| {
            let values = otherwise(b).into_values();
            if !b.is_terminated() {
                OpBuilder::start(b, "affine.yield", at).operands(&values).build();
            }
        });
        op.build()
    }
}

fn _kinds(_: Ty, _: TyKind) {}
