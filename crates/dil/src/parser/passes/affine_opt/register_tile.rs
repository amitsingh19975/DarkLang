//! `affine-loop-register-tile`: a nest that gathers into `c[i][j]` over `k` is cut into blocks of `c` that stay in vector registers
//! while `k` runs, so that `c` is loaded and stored once for each block and not once for each `k` (see "Register tiling" in
//! `doc/affine.md`).

use dark_lang_common::index::Index;
use dark_lang_features::cpu::CpuArch;
use smallvec::smallvec;

use super::*;
use crate::parser::dialects::affine::MAP_KIND;
use crate::parser::ir::{
    dialect::ids::DialectPayload,
    ids::TypeId,
    types::{FloatKind, VecDim},
};

/// Rows of a block, at most: more make the loop body long without saving more loads.
const MAX_ROWS: usize = 6;

/// One access of the nest: which loop each subscript is the variable of, `None` for a value the nest does not change.
struct Shape {
    memref: ValueId,
    indices: Vec<(ValueId, Option<usize>)>,
}

/// What the rule found: the loops that go along the rows and the columns of `c`, the one that gathers, and the block.
struct Plan {
    nest: [Loop; 3],
    row: usize,
    column: usize,
    store: OpId,
    body: Vec<OpId>,
    elem: TypeId,
    lanes: usize,
    rows: usize,
    vectors: usize,
    /// How many `k`s a pass over the blocks takes: what they read of the other memrefs then stays in the closest cache.
    depth: i64,
}

/// The memref and subscripts of an `affine.load` or `affine.store` whose map is the identity, over variables of the nest and
/// values from outside it.
fn shape(rw: &Rewriter<'_, '_>, op: OpId, nest: &[Loop; 3]) -> Option<Shape> {
    let module = rw.module();
    let leading = usize::from(is_named(module, op, "affine.store"));
    let operands: Vec<ValueId> = module.op(op).operands.iter().map(|u| u.value).collect();
    let memref = *operands.get(leading)?;
    let AttrValue::Dialect { payload, .. } = rw.m().attr(op, "map")?.clone() else {
        return None;
    };
    let store = rw.ctx().extension::<AffineStore>();
    let map = store.map(AffineMapId::new(payload.to_u32s().1 as i32)).clone();
    let subscripts = &operands[leading + 1..];
    let identity = map.results.len() == subscripts.len()
        && map.dims as usize == subscripts.len()
        && map.results.iter().enumerate().all(|(k, &e)| matches!(store.expr(e), AffineExpr::Dim(d) if *d as usize == k));
    if !identity {
        return None;
    }
    let indices = subscripts
        .iter()
        .map(|&v| match nest.iter().position(|l| l.iv == v) {
            Some(k) => Some((v, Some(k))),
            None => (!defined_inside(module, v, nest[0].op)).then_some((v, None)),
        })
        .collect::<Option<Vec<_>>>()?;
    Some(Shape { memref, indices })
}

/// The element type of a memref with the plain row-major layout.
fn element_of(rw: &Rewriter<'_, '_>, memref: ValueId) -> Option<TypeId> {
    match rw.ctx().get_type(rw.module().value(memref).ty.base()) {
        Some(Type::Memref { elem, attrs, .. }) if !attrs.is_valid() => Some(*elem),
        _ => None,
    }
}

fn arithmetic(name: &str) -> Option<&'static str> {
    ["arith.addf", "arith.subf", "arith.mulf"].into_iter().find(|&n| n == name)
}

fn plan(rw: &Rewriter<'_, '_>, op: OpId) -> Option<Plan> {
    if marked(rw, op, "register_tiled") || inside_loop(rw, op) {
        return None;
    }
    let outer = read_loop(rw, op)?;
    let nest: [Loop; 3] = perfect_nest(rw, &outer).try_into().ok()?;
    let constant = |l: &Loop| {
        matches!((l.lower, l.upper), (Bound::Const(_), Bound::Const(_))) && l.step == 1 && rw.module().op(l.op).results.is_empty()
    };
    if !nest.iter().all(constant) {
        return None;
    }
    let module = rw.module();
    let body = body_ops(rw, &nest[2]);
    let mut stores = body.iter().copied().filter(|&o| is_named(module, o, "affine.store"));
    let (Some(store), None) = (stores.next(), stores.next()) else {
        return None;
    };
    let target = shape(rw, store, &nest)?;
    let [(_, Some(row)), (_, Some(column))] = target.indices[..] else {
        return None;
    };
    if row == column {
        return None;
    }
    let elem = element_of(rw, target.memref)?;
    let bits = match rw.ctx().get_type(elem) {
        Some(Type::Float(FloatKind::F32)) => 32,
        Some(Type::Float(FloatKind::F64)) => 64,
        _ => return None,
    };

    let (mut accumulators, mut streams) = (0, 0usize);
    for &o in &body {
        if o == store {
            continue;
        }
        let name = module.get_string(module.op(o).name);
        let result = module.op(o).results.first().map(|r| r.0)?;
        if name == "affine.load" {
            let load = shape(rw, o, &nest)?;
            if element_of(rw, load.memref)? != elem {
                return None;
            }
            if load.memref == target.memref {
                // the element that is being gathered, and no other
                if load.indices != target.indices {
                    return None;
                }
                accumulators += 1;
                continue;
            }
            // along the columns a load either moves to the next element or stays
            let (last, earlier) = load.indices.split_last()?;
            if earlier.iter().any(|&(_, l)| l == Some(column)) {
                return None;
            }
            streams += usize::from(last.1 == Some(column));
        } else {
            arithmetic(name)?;
            if module.value(result).ty != elem {
                return None;
            }
        }
    }
    if accumulators != 1 || !defined_inside(module, module.op(store).operands[0].value, op) {
        return None;
    }

    let target_machine = &module.target;
    let lanes = target_machine.recommended_lanes(bits) as usize;
    let wide = matches!(target_machine.arch(), CpuArch::AArch64) || target_machine.vec_ext.register_bits() == Some(512);
    let registers: usize = if wide { 32 } else { 16 };
    let vectors = if wide { 4 } else { 2 };
    // the block, a vector for each load that moves along it, and one for what is broadcast
    let rows = (registers.checked_sub(vectors * streams + 1)? / vectors).min(MAX_ROWS);
    let k = 3 - row - column;
    if lanes < 2
        || rows < 2
        || trips(&nest[row])? < rows as i64
        || trips(&nest[column])? < (vectors * lanes) as i64
        || trips(&nest[k])? < 4
    {
        return None;
    }
    // a `k` reads a line of each load that does not walk along it, and these take half of the closest cache
    let cache = match target_machine.l1_data_bytes() {
        0 => 32 * 1024,
        n => n,
    };
    let depth = (cache / 2 / target_machine.cache_line_bytes().max(1)).max(64) as i64;
    Some(Plan { nest, row, column, store, body, elem, lanes, rows, vectors, depth })
}

pub(super) fn register_tile(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let plan = plan(rw, op)?;
    let Plan { nest, row, column, .. } = plan;
    let bounds: Vec<(i64, i64)> = nest
        .iter()
        .map(|l| match (l.lower, l.upper) {
            (Bound::Const(lo), Bound::Const(hi)) => Some((lo, hi)),
            _ => None,
        })
        .collect::<Option<_>>()?;
    // where the whole blocks end
    let end_of = |k: usize, block: usize| {
        let (lo, hi) = bounds[k];
        lo + (hi - lo) / block as i64 * block as i64
    };
    let (row_end, column_end) = (end_of(row, plan.rows), end_of(column, plan.vectors * plan.lanes));

    let k = 3 - row - column;
    let (first, last) = bounds[k];
    // every element still takes its `k`s in order: a cut of them is done for all the blocks before the next, and what no
    // whole cut covers after that. (The last cut is not one that stops at a `min`: MLIR takes no such value as a bound.)
    let whole = if last - first > plan.depth { first + (last - first) / plan.depth * plan.depth } else { first };
    if whole > first {
        let (_, start, end) = new_loop(rw, op, Bound::Const(first), Bound::Const(whole), plan.depth, &["register_tiled"]);
        let stop = cut_end(rw, end, start, plan.depth)?;
        blocks(rw, end, &plan, &bounds, (row_end, column_end), (Bound::Value(start), Bound::Value(stop)))?;
    }
    if last > whole {
        blocks(rw, op, &plan, &bounds, (row_end, column_end), (Bound::Const(whole), Bound::Const(last)))?;
    }
    // what no whole block covers: the columns left beside the blocks, then the rows left under them
    for (rows, columns) in [((bounds[row].0, row_end), (column_end, bounds[column].1)), ((row_end, bounds[row].1), bounds[column])] {
        if rows.0 >= rows.1 || columns.0 >= columns.1 {
            continue;
        }
        let mut anchor = op;
        let mut renamed = AHashMap::new();
        for (k, l) in nest.iter().enumerate() {
            let (lo, hi) = if k == row { rows } else if k == column { columns } else { bounds[k] };
            let markers: &[&'static str] = if k == 0 { &["register_tiled"] } else { &[] };
            let (_, iv, end) = new_loop(rw, anchor, Bound::Const(lo), Bound::Const(hi), 1, markers);
            renamed.insert(l.iv, iv);
            anchor = end;
        }
        clone_ops(rw, &plan.body, anchor, &mut renamed);
    }
    rw.erase(op)?;
    Some(())
}

/// Where the cut of `size` iterations that starts at `start` ends: before `anchor`.
fn cut_end(rw: &mut Rewriter<'_, '_>, anchor: OpId, start: ValueId, size: i64) -> Option<ValueId> {
    let store = rw.ctx().extension::<AffineStore>();
    let end = store.add(store.dim(0), store.constant(size)).ok()?;
    let map = store.make_map(1, 0, [end]).ok()?;
    let dialect = rw.module().op(anchor).dialect;
    let attr = rw.ctx().intern_attr(AttrValue::Dialect {
        name: rw.module().intern_ident("#affine.map"),
        id: dialect,
        body: AttrId::INVALID,
        payload: DialectPayload::from_u32s(MAP_KIND, map.value() as u32),
    });
    let index = rw.ctx().intern_type(Type::Index);
    let made = rw.create_before(anchor, OpSpec::new("affine.apply").operand(start).result(index).attr("map", attr));
    Some(rw.results(made)[0])
}

/// The loops over whole blocks, before `at`, that gather the `k`s in `gathered`.
fn blocks(
    rw: &mut Rewriter<'_, '_>,
    at: OpId,
    plan: &Plan,
    bounds: &[(i64, i64)],
    (row_end, column_end): (i64, i64),
    gathered: (Bound, Bound),
) -> Option<()> {
    let Plan { nest, row, column, store, ref body, elem, lanes, rows, vectors, .. } = *plan;
    let dialect = rw.module().op(nest[0].op).dialect;
    let vector = rw.ctx().intern_type(Type::Vector { elem, dims: smallvec![VecDim::Fixed(lanes as u32)] });
    let (_, row_iv, row_body) = new_loop(rw, at, Bound::Const(bounds[row].0), Bound::Const(row_end), rows as i64, &["register_tiled"]);
    let (_, column_iv, end) =
        new_loop(rw, row_body, Bound::Const(bounds[column].0), Bound::Const(column_end), (vectors * lanes) as i64, &[]);

    let mut row_at = vec![row_iv];
    for r in 1..rows {
        row_at.push(shifted(rw, end, row_iv, r as i64, dialect)?);
    }
    let mut column_at = vec![column_iv];
    for w in 1..vectors {
        column_at.push(shifted(rw, end, column_iv, (w * lanes) as i64, dialect)?);
    }

    let target = shape(rw, store, &nest)?;
    let mut initial = Vec::new();
    for r in 0..rows {
        for w in 0..vectors {
            let load = rw.create_before(end, OpSpec::new("vector.load").operands(&[target.memref, row_at[r], column_at[w]]).result(vector));
            initial.push(rw.results(load)[0]);
        }
    }

    // a value from outside the nest is the same in every lane, and is spread once, before the loop
    let mut spread: AHashMap<ValueId, ValueId> = AHashMap::new();
    for &o in body {
        if arithmetic(rw.module().get_string(rw.module().op(o).name)).is_none() {
            continue;
        }
        let operands: Vec<ValueId> = rw.module().op(o).operands.iter().map(|u| u.value).collect();
        for v in operands {
            if !defined_inside(rw.module(), v, nest[0].op) && !spread.contains_key(&v) {
                let made = rw.create_before(end, OpSpec::new("vector.broadcast").operand(v).result(vector));
                let value = rw.results(made)[0];
                spread.insert(v, value);
            }
        }
    }

    // the gathering loop carries the block
    let mut spec = OpSpec::new("affine.for");
    // bounds that are values come before what is carried
    for (key, bound) in [("lower_bound", gathered.0), ("upper_bound", gathered.1)] {
        match bound {
            Bound::Const(n) => {
                let attr = index_attr(rw, n);
                spec = spec.attr(key, attr);
            }
            Bound::Value(v) => spec = spec.operand(v),
        }
    }
    let step = index_attr(rw, 1);
    spec = spec.attr("step", step).operands(&initial);
    for _ in &initial {
        spec = spec.result(vector);
    }
    let gather = rw.create_before(end, spec);
    let index = rw.ctx().intern_type(Type::Index);
    let mut types = vec![index];
    types.extend(std::iter::repeat_n(vector, initial.len()));
    let (_, block) = rw.create_region(gather, &types);
    let arguments = rw.block_args(block);
    let gather_iv = arguments[0];
    let yielded = rw.create_at_end(block, OpSpec::new("affine.yield"));

    // a load is made once for each row and each vector it differs in
    let mut loaded: AHashMap<(OpId, usize, usize), ValueId> = AHashMap::new();
    let mut next = Vec::new();
    for r in 0..rows {
        for w in 0..vectors {
            let mut values: AHashMap<ValueId, ValueId> = AHashMap::new();
            for &o in body {
                let name = rw.module().get_string(rw.module().op(o).name).to_owned();
                if o == store {
                    let stored = rw.module().op(o).operands[0].value;
                    next.push(values.get(&stored).copied()?);
                    continue;
                }
                let result = rw.results(o)[0];
                if name == "affine.load" {
                    let load = shape(rw, o, &nest)?;
                    if load.memref == target.memref {
                        values.insert(result, arguments[1 + r * vectors + w]);
                        continue;
                    }
                    let along = load.indices.last().is_some_and(|&(_, l)| l == Some(column));
                    let by_row = load.indices.iter().any(|&(_, l)| l == Some(row));
                    let key = (o, if by_row { r } else { 0 }, if along { w } else { 0 });
                    if let Some(&v) = loaded.get(&key) {
                        values.insert(result, v);
                        continue;
                    }
                    let mut operands = vec![load.memref];
                    operands.extend(load.indices.iter().map(|&(v, l)| match l {
                        Some(l) if l == row => row_at[r],
                        Some(l) if l == column => column_at[w],
                        Some(_) => gather_iv,
                        None => v,
                    }));
                    let value = if along {
                        let made = rw.create_before(yielded, OpSpec::new("vector.load").operands(&operands).result(vector));
                        rw.results(made)[0]
                    } else {
                        let map = attr_of(rw, o, "map")?;
                        let made = rw.create_before(yielded, OpSpec::new("affine.load").operands(&operands).result(elem).attr("map", map));
                        let scalar = rw.results(made)[0];
                        let made = rw.create_before(yielded, OpSpec::new("vector.broadcast").operand(scalar).result(vector));
                        rw.results(made)[0]
                    };
                    loaded.insert(key, value);
                    values.insert(result, value);
                    continue;
                }
                let operands = rw
                    .module()
                    .op(o)
                    .operands
                    .iter()
                    .map(|u| values.get(&u.value).or_else(|| spread.get(&u.value)).copied())
                    .collect::<Option<Vec<_>>>()?;
                let mut spec = OpSpec::new(arithmetic(&name)?).operands(&operands).result(vector);
                if let Some(flags) = attr_of(rw, o, "fastmath") {
                    spec = spec.attr("fastmath", flags);
                }
                let made = rw.create_before(yielded, spec);
                values.insert(result, rw.results(made)[0]);
            }
        }
    }
    rw.modify(yielded, |m| m.set_operands(&next))?;

    let results = rw.results(gather);
    for r in 0..rows {
        for w in 0..vectors {
            let operands = [results[r * vectors + w], target.memref, row_at[r], column_at[w]];
            rw.create_before(end, OpSpec::new("vector.store").operands(&operands));
        }
    }
    Some(())
}

fn attr_of(rw: &Rewriter<'_, '_>, op: OpId, key: &str) -> Option<AttrId> {
    let key = rw.module().attr_key(key);
    match rw.ctx().get_attr(rw.module().op(op).attrs)? {
        AttrValue::Dict(items, _) => items.iter().find(|(k, _)| *k == key).map(|(_, v)| *v),
        _ => None,
    }
}
