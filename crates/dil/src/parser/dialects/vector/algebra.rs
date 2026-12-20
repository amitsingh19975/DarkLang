//! Algebraic and canonicalization patterns for the `vector` dialect:
//!
//! - **Identity shuffle elimination**: `vector.shuffle %a, %b [0, 1, ..., N-1]` → `%a` (and `[N, ..., 2N-1]` → `%b`).
//! - **Chained shuffle / swizzle fusion**: `vector.shuffle(vector.shuffle(%a, %b, m1), %c, m2)` → single
//!   `vector.shuffle` whenever the composed mask references at most 2 distinct source vectors (collapses chained
//!   swizzles like `v.wzyx.wzyx` directly to `%v`).
//! - **Extract-of-splat / broadcast / insert / shuffle**: folds scalar lane reads through vector constructors
//!   and shuffles without materializing intermediate vectors.
//! - **Redundant bitcast elimination**: `vector.bitcast(vector.bitcast %v)` → `%v` or single bitcast.

use smallvec::SmallVec;

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{AttrId, OpId, TypeId, ValueId},
        loc::TokenSpanIndex,
        module::Module,
        types::{Type, VecDim},
    },
    rewrite::{OpSpec, PatternSet},
};

/// Returns the fixed 1D lane count of `ty`, or `None` if `ty` is not a 1D fixed-width vector.
fn fixed_1d_lanes(ctx: &Context, ty: TypeId) -> Option<usize> {
    match ctx.get_type(ty.base())? {
        Type::Vector { dims, .. } => match dims.as_slice() {
            [VecDim::Fixed(n)] => Some(*n as usize),
            _ => None,
        },
        _ => None,
    }
}

/// Extracts an integer list attribute (`mask` or `position`) from `op`.
fn int_list_attr(module: &Module, ctx: &Context, op: OpId, key: &str) -> Option<SmallVec<[i64; 8]>> {
    let key = module.attr_key(key);
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(op).attrs)? else {
        return None;
    };
    let (_, val_id) = items.iter().find(|(k, _)| *k == key)?;
    let AttrValue::List(elems, _) = ctx.get_attr(*val_id)? else {
        return None;
    };
    let mut out = SmallVec::with_capacity(elems.len());
    for e in elems {
        let AttrValue::Int(id, _) = e else {
            return None;
        };
        let v = module.get_int(*id)?;
        out.push(i64::try_from(v).ok()?);
    }
    Some(out)
}

/// Interns an integer list attribute (`mask` or `position`) into `ctx`.
fn make_int_list_attr(module: &Module, ctx: &Context, vals: &[i64]) -> AttrId {
    let items: Vec<AttrValue> = vals
        .iter()
        .map(|&v| AttrValue::Int(module.intern_int(i128::from(v)), TokenSpanIndex::INVALID))
        .collect();
    ctx.intern_attr(AttrValue::List(items, TokenSpanIndex::INVALID))
}

/// Registers all `vector` dialect algebraic and swizzle-fusion patterns.
pub fn add_patterns(set: &mut PatternSet) {
    // 1. Identity shuffle: `vector.shuffle %a, %b [0, 1, ..., N-1]` -> `%a` (or `[N, ..., N+M-1]` -> `%b`).
    set.on("vector.shuffle")
        .named("vector-shuffle-identity")
        .run(|rw, op| {
            let replacement = {
                let m = rw.m();
                let [a, b] = m.operands::<2>(op)?;
                let res_ty = m.module().value(m.results(op)[0]).ty;
                let mask = int_list_attr(m.module(), m.ctx, op, "mask")?;
                let len_a = fixed_1d_lanes(m.ctx, m.module().value(a).ty)?;
                let len_b = fixed_1d_lanes(m.ctx, m.module().value(b).ty)?;
                if mask.len() == len_a
                    && m.module().value(a).ty == res_ty
                    && mask.iter().enumerate().all(|(i, &l)| l == i as i64)
                {
                    Some(a)
                } else if mask.len() == len_b
                    && m.module().value(b).ty == res_ty
                    && mask.iter().enumerate().all(|(i, &l)| l == (len_a + i) as i64)
                {
                    Some(b)
                } else {
                    None
                }
            }?;
            rw.replace(op, &[replacement])
        });

    // 2. Chained shuffle / swizzle fusion: fold `vector.shuffle` over `vector.shuffle` operands
    //    into a single `vector.shuffle` when at most 2 distinct source vectors are referenced.
    set.on("vector.shuffle")
        .named("vector-shuffle-compose")
        .run(|rw, op| {
            let (src0, src1, new_mask, res_ty) = {
                let m = rw.m();
                let [a, b] = m.operands::<2>(op)?;
                let a_def = m.defined_by(a, "vector.shuffle");
                let b_def = m.defined_by(b, "vector.shuffle");
                if a_def.is_none() && b_def.is_none() {
                    return None;
                }
                let mask = int_list_attr(m.module(), m.ctx, op, "mask")?;
                let len_a = fixed_1d_lanes(m.ctx, m.module().value(a).ty)?;
                let res_ty = m.module().value(m.results(op)[0]).ty;

                let resolve_lane = |val: ValueId, def: Option<OpId>, lane: usize| -> Option<(ValueId, usize)> {
                    if let Some(shuf) = def {
                        let [sa, sb] = m.operands::<2>(shuf)?;
                        let inner_mask = int_list_attr(m.module(), m.ctx, shuf, "mask")?;
                        let inner_lane = usize::try_from(*inner_mask.get(lane)?).ok()?;
                        let inner_len_a = fixed_1d_lanes(m.ctx, m.module().value(sa).ty)?;
                        if inner_lane < inner_len_a {
                            Some((sa, inner_lane))
                        } else {
                            Some((sb, inner_lane - inner_len_a))
                        }
                    } else {
                        Some((val, lane))
                    }
                };

                let mut resolved: SmallVec<[(ValueId, usize); 8]> = SmallVec::with_capacity(mask.len());
                let mut sources: SmallVec<[ValueId; 2]> = SmallVec::new();
                for &idx in &mask {
                    let u = usize::try_from(idx).ok()?;
                    let (src, lane) = if u < len_a {
                        resolve_lane(a, a_def, u)?
                    } else {
                        resolve_lane(b, b_def, u - len_a)?
                    };
                    if !sources.contains(&src) {
                        if sources.len() == 2 {
                            return None;
                        }
                        sources.push(src);
                    }
                    resolved.push((src, lane));
                }
                let src0 = *sources.first()?;
                let src1 = *sources.get(1).unwrap_or(&src0);
                // Avoid non-terminating rewrites if we ended up with the exact same operands.
                if (src0 == a && src1 == b) || (src0 == b && src1 == a && a == b) {
                    return None;
                }
                let len0 = fixed_1d_lanes(m.ctx, m.module().value(src0).ty)?;
                let mut new_mask: SmallVec<[i64; 8]> = SmallVec::with_capacity(resolved.len());
                for (src, lane) in resolved {
                    let mapped = if src == src0 { lane } else { len0 + lane };
                    new_mask.push(mapped as i64);
                }
                (src0, src1, new_mask, res_ty)
            };
            let mask_attr = make_int_list_attr(rw.module(), rw.ctx(), &new_mask);
            rw.replace_with(
                op,
                OpSpec::new("vector.shuffle")
                    .operands(&[src0, src1])
                    .result(res_ty)
                    .attr("mask", mask_attr),
            )
        });

    // 3. `vector.extract (vector.splat %x)[...]` -> `%x` and `vector.extract (vector.broadcast %x)[...]` -> `%x`.
    set.on("vector.extract")
        .named("vector-extract-of-splat")
        .run(|rw, op| {
            let scalar = {
                let m = rw.m();
                let [v] = m.operands::<1>(op)?;
                let res_ty = m.module().value(m.results(op)[0]).ty;
                let producer = m
                    .defined_by(v, "vector.splat")
                    .or_else(|| m.defined_by(v, "vector.broadcast"))?;
                let [src] = m.operands::<1>(producer)?;
                (m.module().value(src).ty == res_ty).then_some(src)?
            };
            rw.replace(op, &[scalar])
        });

    // 4. `vector.extractelement (vector.splat %x)[%i]` -> `%x`.
    set.on("vector.extractelement")
        .named("vector-extractelement-of-splat")
        .run(|rw, op| {
            let scalar = {
                let m = rw.m();
                let [v, _idx] = m.operands::<2>(op)?;
                let res_ty = m.module().value(m.results(op)[0]).ty;
                let splat = m.defined_by(v, "vector.splat")?;
                let [src] = m.operands::<1>(splat)?;
                (m.module().value(src).ty == res_ty).then_some(src)?
            };
            rw.replace(op, &[scalar])
        });

    // 5. `vector.extract (vector.insert %x, %v[p1])[p2]` -> `%x` if `p1 == p2`, else `vector.extract %v[p2]`.
    set.on("vector.extract")
        .named("vector-extract-of-insert")
        .run(|rw, op| {
            enum Action {
                Direct(ValueId),
                Forward { base: ValueId, pos: SmallVec<[i64; 8]>, res_ty: TypeId },
            }
            let action = {
                let m = rw.m();
                let [v] = m.operands::<1>(op)?;
                let ins = m.defined_by(v, "vector.insert")?;
                let [val, base] = m.operands::<2>(ins)?;
                let ex_pos = int_list_attr(m.module(), m.ctx, op, "position")?;
                let ins_pos = int_list_attr(m.module(), m.ctx, ins, "position")?;
                let res_ty = m.module().value(m.results(op)[0]).ty;
                if ex_pos == ins_pos && m.module().value(val).ty == res_ty {
                    Some(Action::Direct(val))
                } else if ex_pos.len() == ins_pos.len() && ex_pos != ins_pos {
                    Some(Action::Forward { base, pos: ex_pos, res_ty })
                } else {
                    None
                }
            }?;
            match action {
                Action::Direct(val) => rw.replace(op, &[val]),
                Action::Forward { base, pos, res_ty } => {
                    let pos_attr = make_int_list_attr(rw.module(), rw.ctx(), &pos);
                    rw.replace_with(
                        op,
                        OpSpec::new("vector.extract")
                            .operands(&[base])
                            .result(res_ty)
                            .attr("position", pos_attr),
                    )
                }
            }
        });

    // 6. `vector.extract (vector.shuffle %a, %b [mask])[i]` -> `vector.extract %a[mask[i]]` (or `%b[...]`).
    set.on("vector.extract")
        .named("vector-extract-of-shuffle")
        .run(|rw, op| {
            let (src, lane, res_ty) = {
                let m = rw.m();
                let [v] = m.operands::<1>(op)?;
                let shuf = m.defined_by(v, "vector.shuffle")?;
                let [a, b] = m.operands::<2>(shuf)?;
                let ex_pos = int_list_attr(m.module(), m.ctx, op, "position")?;
                let [i] = ex_pos.as_slice() else {
                    return None;
                };
                let mask = int_list_attr(m.module(), m.ctx, shuf, "mask")?;
                let mapped = usize::try_from(*mask.get(usize::try_from(*i).ok()?)?).ok()?;
                let len_a = fixed_1d_lanes(m.ctx, m.module().value(a).ty)?;
                let res_ty = m.module().value(m.results(op)[0]).ty;
                if mapped < len_a {
                    (a, mapped as i64, res_ty)
                } else {
                    (b, (mapped - len_a) as i64, res_ty)
                }
            };
            let pos_attr = make_int_list_attr(rw.module(), rw.ctx(), &[lane]);
            rw.replace_with(
                op,
                OpSpec::new("vector.extract")
                    .operands(&[src])
                    .result(res_ty)
                    .attr("position", pos_attr),
            )
        });

    // 7. `vector.bitcast (vector.bitcast %v : A to B) : B to C` -> `%v` (if A == C) or `vector.bitcast %v : A to C`.
    set.on("vector.bitcast")
        .named("vector-bitcast-compose")
        .run(|rw, op| {
            let (src, res_ty, identity) = {
                let m = rw.m();
                let [v] = m.operands::<1>(op)?;
                let inner = m.defined_by(v, "vector.bitcast")?;
                let [src] = m.operands::<1>(inner)?;
                let src_ty = m.module().value(src).ty;
                let res_ty = m.module().value(m.results(op)[0]).ty;
                (src, res_ty, src_ty == res_ty)
            };
            if identity {
                rw.replace(op, &[src])
            } else {
                rw.replace_with(op, OpSpec::new("vector.bitcast").operands(&[src]).result(res_ty))
            }
        });
}
