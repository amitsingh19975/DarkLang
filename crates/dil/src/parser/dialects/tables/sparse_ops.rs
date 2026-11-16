//! The rest of the `sparse_tensor` ops that run: the ones that build, move or reshape storage (`concatenate`, `push_back`, `sort`, `expand`, `compress`,
//! `coordinates_buffer`, `crd_translate`, `reorder_coo`, `slice.*`, `print`) and the storage specifier.
//!
//! They are written over the carried form of a sparse tensor (see [`super::sparse_gen`]) and the buffers the storage is made of.

use crate::parser::{
    dialects::affine::AffineStore,
    ir::{
        attr::AttrValue,
        ids::{OpId, ValueId},
        types::Type,
    },
    rewrite::{OpSpec, PatternSet, Rewriter},
};

use super::{
    sparse::{encoding_of_attr, info_of, lower, plan_of, unsupported},
    sparse_gen::{G, Info, Plan, carry_of_dense, dim_values, empty_carry, pack, put, with_channel},
};

pub(super) fn patterns(set: &mut PatternSet) {
    set.on("sparse_tensor.coordinates_buffer").named("sparse-lower").run(coordinates_buffer);
    set.on("sparse_tensor.crd_translate").named("sparse-lower").run(crd_translate);
    set.on("sparse_tensor.concatenate").named("sparse-lower").run(concatenate);
    set.on("sparse_tensor.push_back").named("sparse-lower").run(push_back);
    set.on("sparse_tensor.sort").named("sparse-lower").run(sort);
    set.on("sparse_tensor.expand").named("sparse-lower").run(expand);
    set.on("sparse_tensor.compress").named("sparse-lower").run(compress);
    set.on("sparse_tensor.slice.offset").named("sparse-lower").run(|rw, op| slice(rw, op, 0));
    set.on("sparse_tensor.slice.stride").named("sparse-lower").run(|rw, op| slice(rw, op, 2));
    set.on("sparse_tensor.print").named("sparse-lower").run(print);
    set.on("sparse_tensor.iterate").named("sparse-lower").run(iterate);
    set.on("sparse_tensor.extract_value").named("sparse-lower").run(extract_value);
    set.on("sparse_tensor.storage_specifier.init").named("sparse-lower").run(specifier_init);
    set.on("sparse_tensor.storage_specifier.get").named("sparse-lower").run(specifier_get);
    set.on("sparse_tensor.storage_specifier.set").named("sparse-lower").run(specifier_set);
}

fn operands(rw: &Rewriter<'_, '_>, op: OpId) -> Vec<ValueId> {
    rw.module().op(op).operands.iter().map(|u| u.value).collect()
}

/// `coordinates_buffer`: the coordinates of a trailing COO region as one array, an entry after another.
fn coordinates_buffer(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let [t] = rw.operands::<1>(op)?;
    let result = *rw.results(op).first()?;
    let (info, _) = info_of(rw.ctx(), rw.module(), rw.module().value(t).ty)?;
    let elem = match rw.ctx().get_type(rw.module().value(result).ty.base())? {
        Type::Memref { elem, .. } => *elem,
        _ => return None,
    };
    let (start, width) = *info.enc.interleaved().last()?;
    lower(rw, op, |g| {
        let plan = plan_of(g, t, &info)?;
        let packed = pack(g, t, &plan, start + width - 1)?;
        let first = packed.crd[start]?;
        let w = g.c(width as i64);
        let len = g.mul(first.len, w);
        let out = g.alloc(elem, len);
        g.count(first.len, &[], |g, e, _| {
            for k in 0..width {
                let a = packed.crd[start + k].expect("a coordinates array");
                let v = g.load(a.buf, &[e]);
                let v = g.cast(v, elem);
                let base = g.mul(e, w);
                let col = g.c(k as i64);
                let at = g.add(base, col);
                g.store(v, out, &[at]);
            }
            Vec::new()
        });
        packed.free(g);
        Some(vec![out])
    })
}

/// `crd_translate dim_to_lvl [%d0, %d1] as #enc`: the level coordinates of dimension coordinates, or the other way.
fn crd_translate(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let ins = operands(rw, op);
    let enc = {
        let a = rw.m().attr(op, "encoder")?;
        let id = rw.ctx().intern_attr(a.clone());
        encoding_of_attr(rw.ctx(), rw.module(), id)?
    };
    let direction = match rw.m().attr(op, "direction")? {
        AttrValue::Str(s, _) => rw.module().get_string(*s).to_owned(),
        _ => return None,
    };
    let to_lvl = direction == "dim_to_lvl";
    if (to_lvl && ins.len() != enc.dim_rank) || (!to_lvl && ins.len() != enc.levels.len()) {
        return None;
    }
    lower(rw, op, |g| {
        let zero = g.c(0);
        let index = g.index;
        // (the sizes are not needed to translate coordinates)
        let plan = Plan::new(g, &enc, index, vec![zero; enc.dim_rank])?;
        Some(if to_lvl { plan.to_level(g, &ins) } else { plan.to_dim(g, &ins) })
    })
}

/// `concatenate` along a dimension: the elements of each input at their place in the result.
fn concatenate(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let inputs = operands(rw, op);
    let result = *rw.results(op).first()?;
    let (d, _) = info_of(rw.ctx(), rw.module(), rw.module().value(result).ty)?;
    let dimension = rw.m().int_attr(op, "dimension")?.to_usize()?;
    if dimension >= d.dims.len() || inputs.is_empty() {
        return None;
    }
    lower(rw, op, |g| {
        // every input as a carried tensor, with its sizes
        let mut parts: Vec<(ValueId, Info)> = Vec::new();
        for &v in &inputs {
            match info_of(g.rw.ctx(), g.rw.module(), g.ty_of(v)) {
                Some((i, _)) => parts.push((v, i)),
                None => {
                    let Some(Type::Tensor { dims, .. }) = g.rw.ctx().get_type(g.ty_of(v).base()) else { return None };
                    let dims = dims.iter().map(|x| x.value().map(|n| n as i64)).collect();
                    let info = Info { dims, ..d.clone() };
                    parts.push((carry_of_dense(g, v, &info), info));
                }
            }
        }
        let sizes: Vec<Vec<ValueId>> = parts.iter().map(|(v, i)| dim_values(g, *v, i)).collect();
        // the sizes of the result: the dimension is the sum, the others are the first input's
        let mut out_dims = sizes[0].clone();
        for s in &sizes[1..] {
            out_dims[dimension] = g.add(out_dims[dimension], s[dimension]);
        }
        let mut carry = empty_carry(g, &d, &out_dims);
        let mut offset = g.c(0);
        for ((v, info), size) in parts.iter().zip(&sizes) {
            let total = g.product(size);
            let (v, offset_here) = (*v, offset);
            let _ = info;
            let out = g.count(total, &[carry], |g, t, st| {
                let at = g.delinearize(t, size);
                let (mut c0, mut c1) = (at.clone(), at.clone());
                c0.push(g.c(0));
                c1.push(g.c(1));
                let (value, mark) = (g.extract(v, &c0), g.extract(v, &c1));
                // (the elements of the inputs do not overlap: what was not stored is nothing in the result too)
                let mut to = at;
                to[dimension] = g.add(to[dimension], offset_here);
                let (t0, t1) = (with_channel(g, &to, 0), with_channel(g, &to, 1));
                let a = g.insert(value, st[0], &t0);
                vec![g.insert(mark, a, &t1)]
            });
            carry = out[0];
            offset = g.add(offset, size[dimension]);
        }
        Some(vec![carry])
    })
}

/// `push_back`: the value (`n` times) at the end of the buffer; a buffer that is too small is replaced by a larger one.
fn push_back(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let ops = operands(rw, op);
    let (&cur, &buffer, &value) = (ops.first()?, ops.get(1)?, ops.get(2)?);
    let times = ops.get(3).copied();
    lower(rw, op, |g| {
        let n = match times {
            Some(n) => n,
            None => g.c(1),
        };
        let need = g.add(cur, n);
        let cap = g.mdim(buffer, 0);
        let twice = g.add(cap, cap);
        let larger = g.cmp("ugt", need, twice);
        let grown = g.select(larger, need, twice);
        let small = g.cmp("ugt", need, cap);
        let new_cap = g.select(small, grown, cap);
        let elem = g.elem_of(buffer);
        let out = g.alloc(elem, new_cap);
        g.count(cap, &[], |g, i, _| {
            let v = g.load(buffer, &[i]);
            g.store(v, out, &[i]);
            Vec::new()
        });
        g.count(n, &[], |g, i, _| {
            let at = g.add(cur, i);
            g.store(value, out, &[at]);
            Vec::new()
        });
        g.free(buffer);
        Some(vec![out, need])
    })
}

/// The permutation a `perm_map` is: the key `k` of an entry is its element `perm[k]`.
fn permutation(rw: &Rewriter<'_, '_>, op: OpId) -> Option<Vec<usize>> {
    let AttrValue::Dialect { payload, .. } = rw.m().attr(op, "perm_map")? else { return None };
    let (_, id) = payload.to_u32s();
    let store = rw.ctx().extension::<AffineStore>();
    let map = crate::parser::dialects::affine::AffineMapId::new(id as i32);
    let dims = store.map(map).dims as usize;
    let probe: Vec<i64> = (0..dims as i64).collect();
    let got = store.eval_map(map, &probe, &[])?;
    got.into_iter().map(|d| usize::try_from(d).ok().filter(|&d| d < dims)).collect()
}

/// `sort`: the entries (of `rank(perm_map) + ny` elements, in one buffer) ordered by their keys, with the `ys` buffers moved along; stable.
fn sort(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let ops = operands(rw, op);
    let (&n, &xy) = (ops.first()?, ops.get(1)?);
    let ys: Vec<ValueId> = ops[2..].to_vec();
    let perm = permutation(rw, op)?;
    let ny = rw.m().int_attr(op, "ny").and_then(|v| v.to_usize()).unwrap_or(0);
    let stride = perm.len() + ny;
    if perm.is_empty() {
        return None;
    }
    lower(rw, op, |g| {
        let (one, st) = (g.c(1), g.c(stride as i64));
        // n passes of a bubble sort: stable, and every swap is a pair of stores
        g.count(n, &[], |g, _, _| {
            g.forloop(one, n, one, &[], |g, j, _| {
                let before = g.sub(j, one);
                let (a, b) = (g.mul(before, st), g.mul(j, st));
                // whether the entry before has the larger key: from the last key to the first
                let mut greater: Option<ValueId> = None;
                for &k in perm.iter().rev() {
                    let kk = g.c(k as i64);
                    let (ia, ib) = (g.add(a, kk), g.add(b, kk));
                    let (x, y) = (g.load(xy, &[ia]), g.load(xy, &[ib]));
                    let gt = g.cmp("ugt", x, y);
                    greater = Some(match greater {
                        None => gt,
                        Some(rest) => {
                            let same = g.cmp("eq", x, y);
                            let tail = g.and(same, rest);
                            g.or(gt, tail)
                        }
                    });
                }
                let swap = greater.expect("a key");
                let swap_in = |g: &mut G<'_, '_, '_>, buf: ValueId, ia: ValueId, ib: ValueId| {
                    let (x, y) = (g.load(buf, &[ia]), g.load(buf, &[ib]));
                    let (first, second) = (g.select(swap, y, x), g.select(swap, x, y));
                    g.store(first, buf, &[ia]);
                    g.store(second, buf, &[ib]);
                };
                for f in 0..stride {
                    let ff = g.c(f as i64);
                    let (ia, ib) = (g.add(a, ff), g.add(b, ff));
                    swap_in(g, xy, ia, ib);
                }
                for &y in &ys {
                    swap_in(g, y, before, j);
                }
                Vec::new()
            });
            Vec::new()
        });
        Some(Vec::new())
    })
}

/// `expand`: the workspace of an access pattern for the innermost level: its values (zero), what is filled (false) and the coordinates added (none).
fn expand(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let [t] = rw.operands::<1>(op)?;
    let (info, _) = info_of(rw.ctx(), rw.module(), rw.module().value(t).ty)?;
    let results = rw.results(op);
    let filled_elem = match rw.ctx().get_type(rw.module().value(*results.get(1)?).ty.base())? {
        Type::Memref { elem, .. } => *elem,
        _ => return None,
    };
    lower(rw, op, |g| {
        let plan = plan_of(g, t, &info)?;
        let size = *plan.lvl.last()?;
        let values = g.alloc_zero(info.elem, size);
        let (no, _) = g.zero_one(filled_elem);
        let filled = g.alloc_filled(filled_elem, size, no);
        let index = g.index;
        let added = g.alloc(index, size);
        let count = g.c(0);
        Some(vec![values, filled, added, count])
    })
}

/// `compress`: the elements the workspace holds go into the tensor, and the workspace is reset where it was set.
fn compress(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let ops = operands(rw, op);
    let [values, filled, added, count, t] = ops.get(..5)?.try_into().ok()?;
    let coords: Vec<ValueId> = ops[5..].to_vec();
    let (info, _) = info_of(rw.ctx(), rw.module(), rw.module().value(t).ty)?;
    if coords.len() + 1 != info.enc.levels.len() {
        return None;
    }
    lower(rw, op, |g| {
        let plan = plan_of(g, t, &info)?;
        let filled_elem = g.elem_of(filled);
        let (no, _) = g.zero_one(filled_elem);
        let (zero, _) = g.zero_one(info.elem);
        let out = g.count(count, &[t], |g, k, st| {
            let c = g.load(added, &[k]);
            let v = g.load(values, &[c]);
            let mut lc = coords.clone();
            lc.push(c);
            let dc = plan.to_dim(g, &lc);
            let next = put(g, &plan, st[0], &dc, v);
            g.store(zero, values, &[c]);
            g.store(no, filled, &[c]);
            vec![next]
        });
        Some(out)
    })
}

/// `slice.offset` and `slice.stride`: what the encoding of a slice says about a dimension (`part` 0 is the offset, 2 the stride).
fn slice(rw: &mut Rewriter<'_, '_>, op: OpId, part: usize) -> Option<()> {
    let [t] = rw.operands::<1>(op)?;
    let (info, _) = info_of(rw.ctx(), rw.module(), rw.module().value(t).ty)?;
    let dim = rw.m().int_attr(op, "dim")?.to_usize()?;
    let n = info.enc.slices.get(dim)?[part]?;
    lower(rw, op, |g| Some(vec![g.c(n)]))
}

/// `print`: the components of the storage, one number a line: the number of entries, then the positions and coordinates of each level and the values.
fn print(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let [t] = rw.operands::<1>(op)?;
    let (info, _) = info_of(rw.ctx(), rw.module(), rw.module().value(t).ty)?;
    let last = info.enc.levels.len() - 1;
    if unsupported(&info.enc, last) {
        return None;
    }
    lower(rw, op, |g| {
        let plan = plan_of(g, t, &info)?;
        let packed = pack(g, t, &plan, last)?;
        let i64t = g.rw.ctx().intern_type(Type::Integer(64));
        let vals = packed.vals?;
        // the number of entries
        let n = g.cast(vals.len, i64t);
        g.emit(OpSpec::new("vector.print").operand(n));
        for a in packed.pos.iter().chain(&packed.crd).flatten() {
            g.count(a.len, &[], |g, i, _| {
                let v = g.load(a.buf, &[i]);
                let v = g.cast(v, i64t);
                g.emit(OpSpec::new("vector.print").operand(v));
                Vec::new()
            });
        }
        g.count(vals.len, &[], |g, i, _| {
            let v = g.load(vals.buf, &[i]);
            g.emit(OpSpec::new("vector.print").operand(v));
            Vec::new()
        });
        packed.free(g);
        Some(Vec::new())
    })
}

/// How many fields of one kind a specifier has room for (the levels, or the dimensions).
const SPECIFIER_ROW: i64 = 8;

/// The place in the tensor of indices that stands for a specifier, of a kind (`lvl_sz` 0, `pos_mem_sz` 1, `crd_mem_sz` 2, `val_mem_sz` 3, `dim_offset` 4,
/// `dim_stride` 5) at a level.
fn specifier_slot(rw: &Rewriter<'_, '_>, op: OpId) -> Option<i64> {
    let kind = match rw.m().attr(op, "specifier_kind")? {
        AttrValue::Str(s, _) => rw.module().get_string(*s).to_owned(),
        _ => return None,
    };
    let kind = ["lvl_sz", "pos_mem_sz", "crd_mem_sz", "val_mem_sz", "dim_offset", "dim_stride"].iter().position(|k| *k == kind)? as i64;
    let level = rw.m().int_attr(op, "level").and_then(|l| l.to_usize()).unwrap_or(0) as i64;
    (level < SPECIFIER_ROW).then_some(kind * SPECIFIER_ROW + level)
}

/// `storage_specifier.init`: every field zero (or the fields of the specifier it is made `with`).
fn specifier_init(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let from = operands(rw, op).first().copied();
    let ty = rw.module().value(*rw.results(op).first()?).ty;
    lower(rw, op, |g| {
        if let Some(from) = from {
            return Some(vec![from]);
        }
        let zero = g.c(0);
        let size = g.c(6 * SPECIFIER_ROW);
        Some(vec![g.val(OpSpec::new("tensor.splat").operands(&[zero, size]).result(ty))])
    })
}

fn specifier_get(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let [s] = rw.operands::<1>(op)?;
    let slot = specifier_slot(rw, op)?;
    lower(rw, op, |g| {
        let at = g.c(slot);
        Some(vec![g.extract(s, &[at])])
    })
}

fn specifier_set(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let [s, v] = rw.operands::<2>(op)?;
    let slot = specifier_slot(rw, op)?;
    lower(rw, op, |g| {
        let at = g.c(slot);
        Some(vec![g.insert(v, s, &[at])])
    })
}

/// `extract_value %t at %it`: the value at the node an iterator is at.
fn extract_value(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let [t, it] = rw.operands::<2>(op)?;
    let (info, _) = info_of(rw.ctx(), rw.module(), rw.module().value(t).ty)?;
    let last = info.enc.levels.len() - 1;
    if unsupported(&info.enc, last) {
        return None;
    }
    lower(rw, op, |g| {
        let plan = plan_of(g, t, &info)?;
        let packed = pack(g, t, &plan, last)?;
        let v = g.load(packed.vals?.buf, &[it]);
        packed.free(g);
        Some(vec![v])
    })
}

/// `iterate %it in %space`: a loop over the nodes of the level the space was extracted from, whose body gets the node (the iterator), the coordinate when it is
/// used, and the loop-carried values. The space is read through the `extract_iteration_space` that made it (one level of it).
fn iterate(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let ops = operands(rw, op);
    let (&space, inits) = ops.split_first()?;
    let crate::parser::ir::value::ValueDef::OpResult { op: extract } = rw.module().value(space).def else { return None };
    if rw.m().name(extract) != "sparse_tensor.extract_iteration_space" {
        return None;
    }
    let ex = operands(rw, extract);
    let (&t, parent) = (ex.first()?, ex.get(1).copied());
    let level = rw.m().int_attr(extract, "loLvl")?.to_usize()?;
    let hi = rw.m().int_attr(extract, "hiLvl").and_then(|h| h.to_usize()).unwrap_or(level + 1);
    if hi != level + 1 {
        return None;
    }
    let (info, _) = info_of(rw.ctx(), rw.module(), rw.module().value(t).ty)?;
    if level >= info.enc.levels.len() || unsupported(&info.enc, level) {
        return None;
    }
    let uses_crd = rw.m().int_attr(op, "crdUsedLvls").and_then(|v| v.to_usize()).is_some_and(|bits| bits & (1 << level) != 0);
    let region = *rw.module().op(op).regions.first()?;
    let block = *rw.blocks_of(region).first()?;
    let params = rw.block_args(block);
    if params.len() != 1 + usize::from(uses_crd) + inits.len() {
        return None;
    }
    let body: Vec<OpId> = rw.module().block_ops(block).collect();
    let tail = *body.last()?;
    let inits = inits.to_vec();
    lower(rw, op, |g| {
        let plan = plan_of(g, t, &info)?;
        let packed = pack(g, t, &plan, level)?;
        let one = g.c(1);
        let node = match parent {
            Some(p) => p,
            None => g.c(0),
        };
        // the nodes of the level that hang from the parent
        let fmt = info.enc.levels[level].format;
        use super::sparse_storage::Format;
        let (lo, hi) = match fmt {
            Format::Dense => {
                let size = plan.lvl[level];
                let lo = g.mul(node, size);
                (lo, g.add(lo, size))
            }
            Format::Compressed => {
                let pos = packed.pos[level]?;
                let next = g.add(node, one);
                (g.load(pos.buf, &[node]), g.load(pos.buf, &[next]))
            }
            Format::LooseCompressed => {
                let pos = packed.pos[level]?;
                let two = g.c(2);
                let first = g.mul(node, two);
                let second = g.add(first, one);
                (g.load(pos.buf, &[first]), g.load(pos.buf, &[second]))
            }
            Format::Singleton => (node, g.add(node, one)),
            Format::Structured { .. } => return None,
        };
        let crd = packed.crd[level];
        let out = g.forloop(lo, hi, one, &inits, |g, p, st| {
            let mut given = vec![p];
            if uses_crd {
                given.push(match crd {
                    Some(c) => {
                        let v = g.load(c.buf, &[p]);
                        g.cast(v, g.index)
                    }
                    None => g.sub(p, lo),
                });
            }
            given.extend_from_slice(st);
            for (o, n) in params.iter().zip(&given) {
                g.rw.replace_all_uses(*o, *n);
            }
            let yielded: Vec<ValueId> = g.rw.module().op(tail).operands.iter().map(|u| u.value).collect();
            let anchor = g.anchor();
            for &o in &body[..body.len() - 1] {
                g.rw.move_before(o, anchor);
            }
            yielded
        });
        packed.free(g);
        Some(out)
    })
}
