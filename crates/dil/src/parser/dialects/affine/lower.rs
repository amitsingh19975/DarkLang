//! `affine` to `scf` and `arith`: an affine map becomes index arithmetic and an affine loop a
//! structured one.
//!
//! ```text
//! %r = affine.apply #affine.map<(d0)[s0] -> (d0 * 2 + s0)>(%i)[%n]
//!    =>  %c = arith.constant 2 : index   %m = arith.muli %i, %c   %r = arith.addi %m, %n
//!
//! affine.for %i = 0 to %n step 2 { … affine.yield }
//!    =>  %lb = arith.constant 0   %st = arith.constant 2   scf.for %i = %lb to %n step %st { … scf.yield }
//! ```
//!
//! `mod`, `floordiv` and `ceildiv` become `remsi`, `floordivsi` and `ceildivsi` (an affine `mod` by
//! a positive number is never negative, which `remsi` alone would not give, so it is the remainder
//! taken again after adding the divisor back). The loop op is renamed in place, so its body is the
//! body it had.

use rug::Integer;

use crate::parser::{
    ir::{
        attr::AttrValue,
        ids::{OpId, ValueId},
        loc::TokenSpanIndex,
        types::Type,
    },
    rewrite::{OpSpec, Outcome, PatternSet, Rewriter},
};

use super::{AffineBinOp, AffineExpr, AffineExprId, AffineMapId, AffineStore, convert::MAP};

pub(super) fn patterns(set: &mut PatternSet) {
    super::more::patterns(set);
    set.on("affine.apply")
        .named("affine-apply-to-arith")
        .run(lower_apply);
    set.on("affine.for")
        .named("affine-for-to-scf")
        .run(lower_for);
    set.on("affine.yield")
        .named("affine-yield-to-scf")
        .run(|rw, op| {
            let yielded = operands_of(rw, op);
            rw.replace_with(op, OpSpec::new("scf.yield").operands(&yielded))
        });
}

/// The values an op takes.
fn operands_of(rw: &Rewriter<'_, '_>, op: OpId) -> Vec<ValueId> {
    rw.module().op(op).operands.iter().map(|u| u.value).collect()
}

/// Makes the ops of one lowering before `anchor`, remembering the constants it made.
pub(super) struct Emit<'a, 'e, 'd> {
    pub(super) rw: &'a mut Rewriter<'e, 'd>,
    pub(super) anchor: OpId,
    pub(super) index: crate::parser::ir::ids::TypeId,
    constants: Vec<(i64, ValueId)>,
}

impl Emit<'_, '_, '_> {
    pub(super) fn new<'a, 'e, 'd>(rw: &'a mut Rewriter<'e, 'd>, anchor: OpId) -> Emit<'a, 'e, 'd> {
        let index = rw.ctx().intern_type(Type::Index);
        Emit {
            rw,
            anchor,
            index,
            constants: Vec::new(),
        }
    }

    pub(super) fn constant(&mut self, n: i64) -> ValueId {
        if let Some(&(_, v)) = self.constants.iter().find(|(c, _)| *c == n) {
            return v;
        }
        let id = self.rw.module().intern_int(i128::from(n));
        let inner = self
            .rw
            .ctx()
            .intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
        let typed = self.rw.ctx().intern_attr(AttrValue::Typed {
            value: inner,
            ty: self.index,
            span: TokenSpanIndex::INVALID,
        });
        let made = self.rw.create_before(
            self.anchor,
            OpSpec::new("arith.constant")
                .result(self.index)
                .attr("value", typed),
        );
        let value = self.rw.results(made)[0];
        self.constants.push((n, value));
        value
    }

    pub(super) fn binary(&mut self, name: &'static str, lhs: ValueId, rhs: ValueId) -> ValueId {
        let made = self.rw.create_before(
            self.anchor,
            OpSpec::new(name).operands(&[lhs, rhs]).result(self.index),
        );
        self.rw.results(made)[0]
    }

    /// The value of `expr`, for dimensions and symbols `operands` (dimensions first).
    pub(super) fn expr(
        &mut self,
        store: &AffineStore,
        expr: AffineExprId,
        operands: &[ValueId],
        dims: usize,
    ) -> ValueId {
        match store.expr(expr).clone() {
            AffineExpr::Const(n) => self.constant(n),
            AffineExpr::Dim(i) => operands[i as usize],
            AffineExpr::Symbol(i) => operands[dims + i as usize],
            AffineExpr::Binary { op, lhs, rhs } => {
                let (l, r) = (
                    self.expr(store, lhs, operands, dims),
                    self.expr(store, rhs, operands, dims),
                );
                match op {
                    AffineBinOp::Add => self.binary("arith.addi", l, r),
                    AffineBinOp::Mul => self.binary("arith.muli", l, r),
                    AffineBinOp::FloorDiv => self.binary("arith.floordivsi", l, r),
                    AffineBinOp::CeilDiv => self.binary("arith.ceildivsi", l, r),
                    AffineBinOp::Mod => {
                        let rem = self.binary("arith.remsi", l, r);
                        let shifted = self.binary("arith.addi", rem, r);
                        self.binary("arith.remsi", shifted, r)
                    }
                }
            }
        }
    }
}

fn lower_apply(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let AttrValue::Dialect { payload, .. } = rw.m().attr(op, "map")?.clone() else {
        return None;
    };
    let (kind, id) = payload.to_u32s();
    if kind != MAP {
        return None;
    }
    let store = rw.ctx().extension::<AffineStore>();
    let map = store.map(AffineMapId::new(id as i32)).clone();
    let operands: Vec<ValueId> = rw
        .module()
        .op(op)
        .operands
        .iter()
        .map(|u| u.value)
        .collect();
    let [result] = map.results.as_slice() else {
        return None;
    };
    if operands.len() != (map.dims + map.symbols) as usize || rw.results(op).len() != 1 {
        return None;
    }
    let mut emit = Emit::new(rw, op);
    let value = emit.expr(&store, *result, &operands, map.dims as usize);
    rw.replace(op, &[value])
}

fn lower_for(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let literal = |rw: &Rewriter<'_, '_>, key: &str| -> Option<Option<i64>> {
        match rw.m().attr(op, key) {
            None => Some(None),
            Some(_) => rw.m().int_attr(op, key).and_then(Integer::to_i64).map(Some),
        }
    };
    let (lower, upper, step) = (
        literal(rw, "lower_bound")?,
        literal(rw, "upper_bound")?,
        literal(rw, "step")??,
    );
    let given: Vec<ValueId> = rw
        .module()
        .op(op)
        .operands
        .iter()
        .map(|u| u.value)
        .collect();
    // a bound that is not a literal is an operand, the lower one first
    let wanted = usize::from(lower.is_none()) + usize::from(upper.is_none());
    if given.len() < wanted || rw.module().op(op).regions.len() != 1 {
        return None;
    }
    // the loop-carried initial values follow the bound operands
    let carried: Vec<ValueId> = given[wanted..].to_vec();
    let mut from_operands = given.into_iter();
    let mut emit = Emit::new(rw, op);
    let lb = match lower {
        Some(n) => emit.constant(n),
        None => from_operands.next()?,
    };
    let ub = match upper {
        Some(n) => emit.constant(n),
        None => from_operands.next()?,
    };
    let st = emit.constant(step);
    // the body ends in `scf.yield` before the op is an `scf.for`: the `scf` rewrites may take it
    // in this very round, and must find a loop that is whole
    let region = rw.module().op(op).regions[0];
    for block in rw.blocks_of(region) {
        if let Some(term) = rw
            .terminator(block)
            .filter(|&t| rw.module().get_string(rw.module().op(t).name) == "affine.yield")
        {
            let yielded = operands_of(rw, term);
            rw.replace_with(term, OpSpec::new("scf.yield").operands(&yielded))?;
        }
    }
    rw.modify(op, |m| {
        m.rename("scf.for");
        let mut operands = vec![lb, ub, st];
        operands.extend_from_slice(&carried);
        m.set_operands(&operands);
        for key in ["lower_bound", "upper_bound", "step"] {
            m.remove_attr(key);
        }
    })
}
