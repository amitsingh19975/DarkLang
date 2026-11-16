//! `linalg.generic` on sparse tensors, and the ops that live in its body: `sparse_tensor.unary`, `binary`, `reduce` and `select`.
//!
//! The generic is a loop over every point of its iteration space (the sizes are those of the operands' dimensions), in order, so a reduction is right. At a
//! point each operand gives its value and, for a sparse one, whether the element is stored; the body is moved into the loop, and a value that comes out of
//! it is stored (or not) by how it is made, as the sparsifier would have it:
//!
//! * a product is stored where both its operands are, a sum or anything else where one of them is (a constant is nothing);
//! * `unary`, `binary`, `reduce` and `select` say it by their regions: an empty region gives no value;
//! * what `linalg.yield` gives to a sparse output is stored where it is, and the output is left as it was elsewhere.

use std::collections::HashMap;

use crate::parser::{
    dialects::affine::{AffineBinOp, AffineExpr, AffineExprId, AffineMapId, AffineStore, MAP_KIND},
    ir::{
        attr::AttrValue,
        ids::{OpId, RegionId, ValueId},
        types::Type,
    },
    rewrite::{PatternSet, Rewriter},
};

use super::{
    sparse::{info_of, lower},
    sparse_gen::{G, Scalar, dim_values, with_channel},
};

pub(super) fn patterns(set: &mut PatternSet) {
    set.on("linalg.generic").named("sparse-generic").run(generic_op);
}

/// The dimension that stands for a constant in a subscript.
const CONSTANT: usize = usize::MAX;

/// A subscript: the iteration dimensions it sums, each with its factor.
type Sub = Vec<(usize, i64)>;

fn terms(store: &AffineStore, e: AffineExprId) -> Option<Sub> {
    match store.expr(e) {
        AffineExpr::Dim(d) => Some(vec![(*d as usize, 1)]),
        AffineExpr::Const(0) => Some(Vec::new()),
        AffineExpr::Const(c) => Some(vec![(CONSTANT, *c)]),
        AffineExpr::Binary { op: AffineBinOp::Add, lhs, rhs } => {
            let mut t = terms(store, *lhs)?;
            t.extend(terms(store, *rhs)?);
            Some(t)
        }
        AffineExpr::Binary { op: AffineBinOp::Mul, lhs, rhs } => match (store.expr(*lhs), store.expr(*rhs)) {
            (AffineExpr::Const(c), _) => Some(terms(store, *rhs)?.into_iter().map(|(d, f)| (d, f * c)).collect()),
            (_, AffineExpr::Const(c)) => Some(terms(store, *lhs)?.into_iter().map(|(d, f)| (d, f * c)).collect()),
            _ => None,
        },
        _ => None,
    }
}

fn subscripts(g: &mut G<'_, '_, '_>, access: &[Sub], ivs: &[ValueId]) -> Vec<ValueId> {
    access
        .iter()
        .map(|sub| {
            let mut total = g.c(0);
            for &(d, f) in sub {
                let term = if d == CONSTANT {
                    g.c(f)
                } else {
                    let k = g.c(f);
                    g.mul(ivs[d], k)
                };
                total = g.add(total, term);
            }
            total
        })
        .collect()
}

/// The sizes of the dimensions of a tensor.
fn shape_of(g: &mut G<'_, '_, '_>, t: ValueId) -> Option<Vec<ValueId>> {
    if let Some((info, _)) = info_of(g.rw.ctx(), g.rw.module(), g.ty_of(t)) {
        return Some(dim_values(g, t, &info));
    }
    let Some(Type::Tensor { dims, .. }) = g.rw.ctx().get_type(g.ty_of(t).base()) else { return None };
    let dims: Vec<Option<u64>> = dims.iter().map(|d| d.value()).collect();
    Some(dims.iter().enumerate().map(|(i, d)| match d { Some(n) => g.c(*n as i64), None => g.dim(t, i) }).collect())
}

fn is_sparse(g: &G<'_, '_, '_>, v: ValueId) -> bool {
    info_of(g.rw.ctx(), g.rw.module(), g.ty_of(v)).is_some()
}

/// Whether a region does nothing: its block only has a `sparse_tensor.yield` that gives no value.
fn empty_region(rw: &Rewriter<'_, '_>, region: RegionId) -> bool {
    let Some(&block) = rw.blocks_of(region).first() else { return true };
    let ops: Vec<OpId> = rw.module().block_ops(block).collect();
    match ops.as_slice() {
        [] => true,
        [only] => rw.module().op(*only).operands.is_empty(),
        _ => false,
    }
}

/// The ops of a region moved before the current place, with `args` for its arguments; what it yields (nothing for a region that is empty or whose block
/// takes other arguments).
fn inline(g: &mut G<'_, '_, '_>, region: RegionId, args: &[ValueId]) -> Vec<ValueId> {
    let Some(&block) = g.rw.blocks_of(region).first() else { return Vec::new() };
    let params = g.rw.block_args(block);
    for (p, a) in params.iter().zip(args) {
        g.rw.replace_all_uses(*p, *a);
    }
    let ops: Vec<OpId> = g.rw.module().block_ops(block).collect();
    let Some((&tail, inner)) = ops.split_last() else { return Vec::new() };
    let anchor = g.anchor();
    for &o in inner {
        g.rw.move_before(o, anchor);
    }
    g.rw.module().op(tail).operands.iter().map(|u| u.value).collect()
}

/// Which of two values is where a body ops' values are stored: `None` is everywhere.
type Marks = HashMap<ValueId, ValueId>;

fn both(g: &mut G<'_, '_, '_>, a: Option<ValueId>, b: Option<ValueId>, and: bool) -> Option<ValueId> {
    match (a, b) {
        (Some(a), Some(b)) => Some(if and { g.and(a, b) } else { g.or(a, b) }),
        (Some(a), None) | (None, Some(a)) => Some(a),
        (None, None) => None,
    }
}

fn generic_op(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let results = rw.results(op);
    if results.is_empty() || rw.module().op(op).regions.len() != 1 {
        return None;
    }
    let operands: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
    let n_out = results.len();
    let n_in = operands.len().checked_sub(n_out)?;
    let touches_sparse = operands.iter().chain(results.iter()).any(|&v| info_of(rw.ctx(), rw.module(), rw.module().value(v).ty).is_some());
    if !touches_sparse {
        return None;
    }
    let AttrValue::List(maps, _) = rw.m().attr(op, "indexing_maps")?.clone() else { return None };
    let store = rw.ctx().extension::<AffineStore>();
    let mut access: Vec<Vec<Sub>> = Vec::new();
    let mut nd = 0usize;
    for m in &maps {
        let AttrValue::Dialect { payload, .. } = m else { return None };
        let (kind, id) = payload.to_u32s();
        if kind != MAP_KIND {
            return None;
        }
        let map = store.map(AffineMapId::new(id as i32)).clone();
        if map.symbols != 0 {
            return None;
        }
        nd = map.dims as usize;
        access.push(map.results.iter().map(|&e| terms(&store, e)).collect::<Option<Vec<_>>>()?);
    }
    if access.len() != operands.len() {
        return None;
    }
    let region = rw.module().op(op).regions[0];
    let block = *rw.blocks_of(region).first()?;
    let params = rw.block_args(block);
    let body: Vec<OpId> = rw.module().block_ops(block).collect();
    let (&tail, inner) = body.split_last()?;
    if params.len() != operands.len() || rw.module().get_string(rw.module().op(tail).name) != "linalg.yield" {
        return None;
    }
    let yielded: Vec<ValueId> = rw.module().op(tail).operands.iter().map(|u| u.value).collect();
    if yielded.len() != n_out {
        return None;
    }
    // the ops of the body that are made here have what they need
    for &o in inner {
        let regions = rw.module().op(o).regions.clone();
        let n = rw.module().op(o).operands.len();
        let ok = match rw.module().get_string(rw.module().op(o).name) {
            "linalg.index" => rw.m().int_attr(o, "dim").and_then(|v| v.to_usize()).is_some_and(|d| d < nd),
            "sparse_tensor.unary" => regions.len() == 2 && n == 1,
            "sparse_tensor.binary" => {
                let (l, r) = (rw.m().attr(o, "left_identity").is_some(), rw.m().attr(o, "right_identity").is_some());
                let some = !regions.is_empty() && (l || r || regions.iter().any(|&g| !empty_region(rw, g)) || !empty_region(rw, regions[0]));
                regions.len() == 1 + usize::from(!l) + usize::from(!r) && n == 2 && (some || l || r)
            }
            "sparse_tensor.reduce" => regions.len() == 1 && n == 3,
            "sparse_tensor.select" => regions.len() == 1 && n == 1,
            _ => true,
        };
        if !ok {
            return None;
        }
    }
    lower(rw, op, |g| {
        // the size of each loop dimension is that of the first operand that is subscripted by it alone
        let shapes: Vec<Option<Vec<ValueId>>> = operands.iter().map(|&v| shape_of(g, v)).collect();
        let mut sizes: Vec<Option<ValueId>> = vec![None; nd];
        for (o, acc) in access.iter().enumerate() {
            let Some(shape) = &shapes[o] else { continue };
            for (k, sub) in acc.iter().enumerate() {
                if let [(d, 1)] = sub[..]
                    && d != CONSTANT
                    && sizes[d].is_none()
                {
                    sizes[d] = shape.get(k).copied();
                }
            }
        }
        let sizes: Vec<ValueId> = sizes.into_iter().collect::<Option<_>>()?;
        let total = g.product(&sizes);
        let outs: Vec<ValueId> = operands[n_in..].to_vec();
        let state = g.count(total, &outs, |g, t, st| {
            let ivs = g.delinearize(t, &sizes);
            let mut marks: Marks = HashMap::new();
            // what the operands give at this point
            let mut given: Vec<ValueId> = Vec::new();
            for (o, &v) in operands.iter().enumerate() {
                let from = if o >= n_in { st[o - n_in] } else { v };
                if shapes[o].is_none() {
                    given.push(v);
                    continue;
                }
                let at = subscripts(g, &access[o], &ivs);
                if is_sparse(g, from) {
                    let (c0, c1) = (with_channel(g, &at, 0), with_channel(g, &at, 1));
                    let value = g.extract(from, &c0);
                    let mark = g.extract(from, &c1);
                    let elem = g.elem_of(from);
                    let (zero, _) = g.zero_one(elem);
                    let stored = g.differs(mark, zero);
                    marks.insert(value, stored);
                    given.push(value);
                } else {
                    given.push(g.extract(from, &at));
                }
            }
            for (p, v) in params.iter().zip(&given) {
                g.rw.replace_all_uses(*p, *v);
            }
            let yes = g.scalar(Scalar::I(1), g.i1);
            let no = g.scalar(Scalar::I(0), g.i1);
            let not = |g: &mut G<'_, '_, '_>, p: ValueId| g.bin("arith.xori", p, yes);
            for &o in inner {
                let name = g.rw.module().get_string(g.rw.module().op(o).name).to_owned();
                let ops: Vec<ValueId> = g.rw.module().op(o).operands.iter().map(|u| u.value).collect();
                let res = g.rw.results(o);
                match name.as_str() {
                    "linalg.index" => {
                        let d = g.rw.m().int_attr(o, "dim").and_then(|v| v.to_usize()).unwrap_or(0);
                        g.rw.replace_all_uses(res[0], ivs[d]);
                    }
                    "sparse_tensor.unary" => {
                        let (x, regions) = (ops[0], g.rw.module().op(o).regions.clone());
                        let px = marks.get(&x).copied();
                        let present = if empty_region(g.rw, regions[0]) { None } else { inline(g, regions[0], &[x]).first().copied() };
                        let absent = if empty_region(g.rw, regions[1]) { None } else { inline(g, regions[1], &[]).first().copied() };
                        let (value, mark) = match (present, absent) {
                            (Some(p), Some(a)) => {
                                let value = match px {
                                    Some(px) => g.select(px, p, a),
                                    None => p,
                                };
                                (value, None)
                            }
                            (Some(p), None) => (p, px),
                            (None, Some(a)) => (a, Some(px.map_or(no, |px| not(g, px)))),
                            (None, None) => (g.select(yes, x, x), Some(no)),
                        };
                        g.rw.replace_all_uses(res[0], value);
                        if let Some(m) = mark {
                            marks.insert(value, m);
                        }
                    }
                    "sparse_tensor.binary" => {
                        let (x, y) = (ops[0], ops[1]);
                        let regions = g.rw.module().op(o).regions.clone();
                        let (left_id, right_id) = (g.rw.m().attr(o, "left_identity").is_some(), g.rw.m().attr(o, "right_identity").is_some());
                        let mut next = 1;
                        let overlap = if empty_region(g.rw, regions[0]) { None } else { inline(g, regions[0], &[x, y]).first().copied() };
                        let left = if left_id {
                            Some(x)
                        } else {
                            let r = regions[next];
                            next += 1;
                            if empty_region(g.rw, r) { None } else { inline(g, r, &[x]).first().copied() }
                        };
                        let right = if right_id {
                            Some(y)
                        } else {
                            let r = regions[next];
                            if empty_region(g.rw, r) { None } else { inline(g, r, &[y]).first().copied() }
                        };
                        let (px, py) = (marks.get(&x).copied().unwrap_or(yes), marks.get(&y).copied().unwrap_or(yes));
                        let (nx, ny) = (not(g, px), not(g, py));
                        let only_x = g.and(px, ny);
                        let only_y = g.and(nx, py);
                        let both_here = g.and(px, py);
                        let filler = overlap.or(left).or(right).unwrap_or(x);
                        let (ov, lv, rv) = (overlap.unwrap_or(filler), left.unwrap_or(filler), right.unwrap_or(filler));
                        let inner = g.select(only_x, lv, rv);
                        let value = g.select(both_here, ov, inner);
                        let flag = |present: bool| if present { yes } else { no };
                        let (b, l, r) = (g.select(both_here, flag(overlap.is_some()), no), g.select(only_x, flag(left.is_some()), no), g.select(only_y, flag(right.is_some()), no));
                        let lr = g.or(l, r);
                        let mark = g.or(b, lr);
                        g.rw.replace_all_uses(res[0], value);
                        marks.insert(value, mark);
                    }
                    "sparse_tensor.reduce" => {
                        let (x, y, identity) = (ops[0], ops[1], ops[2]);
                        let regions = g.rw.module().op(o).regions.clone();
                        let (px, py) = (marks.get(&x).copied(), marks.get(&y).copied());
                        let xe = match px {
                            Some(p) => g.select(p, x, identity),
                            None => x,
                        };
                        let ye = match py {
                            Some(p) => g.select(p, y, identity),
                            None => y,
                        };
                        let value = inline(g, regions[0], &[xe, ye])[0];
                        let mark = both(g, px, py, false);
                        g.rw.replace_all_uses(res[0], value);
                        if let Some(m) = mark {
                            marks.insert(value, m);
                        }
                    }
                    "sparse_tensor.select" => {
                        let x = ops[0];
                        let regions = g.rw.module().op(o).regions.clone();
                        let keep = inline(g, regions[0], &[x])[0];
                        let mark = both(g, marks.get(&x).copied(), Some(keep), true);
                        let value = g.select(yes, x, x);
                        g.rw.replace_all_uses(res[0], value);
                        if let Some(m) = mark {
                            marks.insert(value, m);
                        }
                    }
                    _ => {
                        // an op of the body: its values are stored where its operands are (all of them for a product, one of them for the rest)
                        let anchor = g.anchor();
                        g.rw.move_before(o, anchor);
                        let product = matches!(name.as_str(), "arith.mulf" | "arith.muli" | "arith.andi" | "arith.divf" | "arith.divsi" | "arith.divui");
                        let mut mark: Option<ValueId> = None;
                        for v in &ops {
                            mark = both(g, mark, marks.get(v).copied(), product);
                        }
                        if let Some(m) = mark {
                            for &r in res.iter() {
                                marks.insert(r, m);
                            }
                        }
                    }
                }
            }
            // what the body gives is stored in the outputs where it is stored
            let mut next = Vec::new();
            // (what the body yields, now that its special ops are replaced)
            let yielded: Vec<ValueId> = g.rw.module().op(tail).operands.iter().map(|u| u.value).collect();
            for (j, &v) in yielded.iter().enumerate() {
                let out = st[j];
                let at = subscripts(g, &access[n_in + j], &ivs);
                let mark = marks.get(&v).copied();
                if is_sparse(g, out) {
                    let (c0, c1) = (with_channel(g, &at, 0), with_channel(g, &at, 1));
                    let (old_v, old_m) = (g.extract(out, &c0), g.extract(out, &c1));
                    let elem = g.elem_of(out);
                    let (_, one) = g.zero_one(elem);
                    let (nv, nm) = match mark {
                        Some(m) => (g.select(m, v, old_v), g.select(m, one, old_m)),
                        None => (v, one),
                    };
                    let a = g.insert(nv, out, &c0);
                    next.push(g.insert(nm, a, &c1));
                } else {
                    let old = g.extract(out, &at);
                    let nv = match mark {
                        Some(m) => g.select(m, v, old),
                        None => v,
                    };
                    next.push(g.insert(nv, out, &at));
                }
            }
            next
        });
        Some(state)
    })
}
