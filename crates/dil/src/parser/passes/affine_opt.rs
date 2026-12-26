//! Loop transformations on `affine.for`: fusion, fission, interchange, tiling and unrolling, as MLIR's affine passes do, with
//! a dependence analysis deciding what is legal.
//!
//! A backend that does not transform loops (Cranelift) gets its cache behaviour from here. Everything works on nests of
//! `affine.for` whose bodies hold `affine.load`, `affine.store`, arithmetic and further loops; a nest with any other access to
//! memory (a call, a `memref.load`, a vector access) is left alone, because what it touches is not known.
//!
//! **Dependences.** Each access is a memref and one affine expression for each subscript, in the loop variables and in values
//! that do not change in the nest (symbols). For two accesses to one memref, at least one a write, the distance of every loop
//! (the iteration of the later access minus the iteration of the earlier one) is found a dimension at a time: a subscript with
//! no loop variable must be equal on both sides (else they never meet); one loop variable with the same coefficient on both
//! sides gives an exact distance `(c₁ - c₂) / a` (not an integer, or longer than the loop is, and they never meet); anything
//! else (a loop variable with two coefficients, several in one subscript, a value computed in the body) says nothing, and the
//! distance of the loops it involves, and of the ones no subscript mentions, is *any*. So `A[i]` written and `A[i - 1]` read
//! make a distance of 1 in `i`; `A[i]` and `A[2 * i]` make *any*. Testing exactly (Fourier-Motzkin over the iteration
//! polytope) would find more independences; none of the tests here is ever wrong.
//!
//! **Legality.** *Interchange* permutes loops when every dependence stays lexicographically non-negative; *tiling* needs the
//! band to be fully permutable (every distance in it `>= 0`); *fusion* of two loops needs no dependence from an iteration of
//! the second to a later one of the first (no negative distance); *fission* needs none from a later iteration of the second
//! part back to the first. A dependence of unknown distance forbids all of them.

use std::collections::BTreeMap;

use ahash::{AHashMap, AHashSet};
use dark_lang_adt::arena::ArenaKey;

use crate::parser::{
    dialects::{
        affine::{AffineBinOp, AffineExpr, AffineExprId, AffineMapId, AffineStore},
        arith::fastmath::FastMath,
    },
    ir::{
        attr::AttrValue,
        flags::OpFlags,
        ids::{AttrId, BlockId, OpId, ValueId},
        loc::TokenSpanIndex,
        module::Module,
        types::Type,
        walk::ops_under,
    },
    rewrite::{GreedyConfig, OpSpec, PatternPass, PatternSet, Rewriter},
};

mod register_tile;

// MARK: Loops

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Bound {
    Const(i64),
    Value(ValueId),
}

#[derive(Clone, Copy, Debug)]
struct Loop {
    op: OpId,
    iv: ValueId,
    lower: Bound,
    upper: Bound,
    step: i64,
    body: BlockId,
}

fn is_named(module: &Module, op: OpId, name: &str) -> bool {
    module.get_string(module.op(op).name) == name
}

fn marked(rw: &Rewriter<'_, '_>, op: OpId, key: &str) -> bool {
    rw.m().attr(op, key).is_some()
}

fn read_loop(rw: &Rewriter<'_, '_>, op: OpId) -> Option<Loop> {
    // (a loop that carries values is left alone: these rewrites move whole iterations)
    if !is_named(rw.module(), op, "affine.for") || !rw.module().op(op).results.is_empty() {
        return None;
    }
    let region = *rw.module().op(op).regions.first()?;
    let body = *rw.module().region(region).blocks.first()?;
    let iv = *rw.module().block(body).args.first()?;
    let operands: Vec<ValueId> = rw
        .module()
        .op(op)
        .operands
        .iter()
        .map(|u| u.value)
        .collect();
    let mut from_operands = operands.into_iter();
    let mut bound = |key: &str| -> Option<Bound> {
        match rw.m().attr(op, key) {
            Some(_) => rw
                .m()
                .int_attr(op, key)
                .and_then(|n| n.to_i64())
                .map(Bound::Const),
            None => from_operands.next().map(Bound::Value),
        }
    };
    let (lower, upper) = (bound("lower_bound")?, bound("upper_bound")?);
    let step = rw.m().int_attr(op, "step").and_then(|n| n.to_i64())?;
    Some(Loop {
        op,
        iv,
        lower,
        upper,
        step,
        body,
    })
}

/// The number of iterations, when both bounds are constants.
fn trips(l: &Loop) -> Option<i64> {
    match (l.lower, l.upper) {
        (Bound::Const(a), Bound::Const(b)) if l.step > 0 => {
            Some(((b - a) + l.step - 1).div_euclid(l.step).max(0))
        }
        _ => None,
    }
}

/// The ops of a loop body but its terminator.
fn body_ops(rw: &Rewriter<'_, '_>, l: &Loop) -> Vec<OpId> {
    let all: Vec<OpId> = rw.module().block_ops(l.body).collect();
    all.into_iter()
        .filter(|&o| !is_named(rw.module(), o, "affine.yield"))
        .collect()
}

fn terminator_of(rw: &Rewriter<'_, '_>, l: &Loop) -> Option<OpId> {
    rw.module()
        .block_ops(l.body)
        .filter(|&o| is_named(rw.module(), o, "affine.yield"))
        .last()
}

/// Whether `v` is defined by an op somewhere inside `ancestor`, or is a block argument of a block inside it.
fn defined_inside(module: &Module, v: ValueId, ancestor: OpId) -> bool {
    use crate::parser::ir::value::ValueDef;
    let mut block = match module.value(v).def {
        ValueDef::OpResult { op } => module.op(op).parent,
        ValueDef::BlockArg { block, .. } => block,
        _ => return false,
    };
    while block.is_valid() {
        let region = module.block(block).parent;
        let owner = module.region(region).parent;
        if owner == ancestor {
            return true;
        }
        if !owner.is_valid() {
            return false;
        }
        block = module.op(owner).parent;
    }
    false
}

fn inside_op(module: &Module, op: OpId, ancestor: OpId) -> bool {
    let mut at = op;
    loop {
        if at == ancestor {
            return true;
        }
        let block = module.op(at).parent;
        if !block.is_valid() {
            return false;
        }
        let owner = module.region(module.block(block).parent).parent;
        if !owner.is_valid() {
            return false;
        }
        at = owner;
    }
}

// MARK: Accesses and dependences

/// What a subscript is made of: the loops of the nest, values that stay the same in it, and whether anything else is in it.
#[derive(Clone, Default, Debug)]
struct Lin {
    nest: BTreeMap<usize, i64>,
    symbols: BTreeMap<u32, i64>,
    free: bool,
    constant: i64,
}

impl Lin {
    fn constant(c: i64) -> Lin {
        Lin {
            constant: c,
            ..Lin::default()
        }
    }

    fn add(mut self, other: &Lin, sign: i64) -> Lin {
        for (&k, &v) in &other.nest {
            *self.nest.entry(k).or_insert(0) += sign * v;
        }
        for (&k, &v) in &other.symbols {
            *self.symbols.entry(k).or_insert(0) += sign * v;
        }
        self.nest.retain(|_, v| *v != 0);
        self.symbols.retain(|_, v| *v != 0);
        self.free |= other.free;
        self.constant += sign * other.constant;
        self
    }

    fn scale(mut self, by: i64) -> Lin {
        for v in self.nest.values_mut().chain(self.symbols.values_mut()) {
            *v *= by;
        }
        self.nest.retain(|_, v| *v != 0);
        self.symbols.retain(|_, v| *v != 0);
        self.constant *= by;
        self
    }

    fn is_constant(&self) -> bool {
        self.nest.is_empty() && self.symbols.is_empty() && !self.free
    }
}

#[derive(Clone, Debug)]
struct Access {
    op: OpId,
    memref: ValueId,
    write: bool,
    subs: Vec<Lin>,
    /// The store of the reduction this load or store is one end of (see [`reduction_load`]).
    reduction: Option<OpId>,
}

/// The expression `id` of a map over `operands` (dimensions, then symbols) as a [`Lin`]: `None` when it is not linear.
fn linear(store: &AffineStore, id: AffineExprId, operands: &[Lin], dims: usize) -> Option<Lin> {
    Some(match store.expr(id).clone() {
        AffineExpr::Const(c) => Lin::constant(c),
        AffineExpr::Dim(i) => operands.get(i as usize)?.clone(),
        AffineExpr::Symbol(i) => operands.get(dims + i as usize)?.clone(),
        AffineExpr::Binary { op, lhs, rhs } => {
            let (l, r) = (
                linear(store, lhs, operands, dims)?,
                linear(store, rhs, operands, dims)?,
            );
            match op {
                AffineBinOp::Add => l.add(&r, 1),
                AffineBinOp::Mul if l.is_constant() => r.scale(l.constant),
                AffineBinOp::Mul if r.is_constant() => l.scale(r.constant),
                _ if l.is_constant() && r.is_constant() && r.constant > 0 => {
                    Lin::constant(match op {
                        AffineBinOp::FloorDiv => l.constant.div_euclid(r.constant),
                        AffineBinOp::CeilDiv => -((-l.constant).div_euclid(r.constant)),
                        _ => l.constant.rem_euclid(r.constant),
                    })
                }
                _ => return None,
            }
        }
    })
}

/// How a value in a subscript counts: the position of the loop in the nest it is the variable of, a value that is the same in
/// every iteration of the nest, or something computed inside it. What an `affine.apply` makes of such values is read through, so a
/// loop variable that was shifted or skewed still counts as the loop's.
fn classify(
    rw: &Rewriter<'_, '_>,
    v: ValueId,
    nest: &dyn Fn(ValueId) -> Option<usize>,
    outermost: OpId,
    depth: u8,
) -> Lin {
    if let Some(k) = nest(v) {
        return Lin {
            nest: BTreeMap::from([(k, 1)]),
            ..Lin::default()
        };
    }
    let module = rw.module();
    if depth < 8 {
        if let Some(def) = rw
            .m()
            .defining_op(v)
            .filter(|&d| is_named(module, d, "affine.apply"))
        {
            if let Some(AttrValue::Dialect { payload, .. }) = rw.m().attr(def, "map").cloned() {
                let store = rw.ctx().extension::<AffineStore>();
                let (_, id) = payload.to_u32s();
                let map = store.map(AffineMapId::new(id as i32)).clone();
                let lins: Vec<Lin> = module
                    .op(def)
                    .operands
                    .iter()
                    .map(|u| classify(rw, u.value, nest, outermost, depth + 1))
                    .collect();
                if let Some(lin) = map
                    .results
                    .first()
                    .and_then(|&e| linear(&store, e, &lins, map.dims as usize))
                {
                    return lin;
                }
            }
        }
    }
    if defined_inside(module, v, outermost) {
        return Lin {
            free: true,
            ..Lin::default()
        };
    }
    Lin {
        symbols: BTreeMap::from([(ArenaKey::index(v) as u32, 1)]),
        ..Lin::default()
    }
}

/// The memory accesses under `root`, or `None` when something there touches memory in a way that is not an affine access.
fn accesses(
    rw: &Rewriter<'_, '_>,
    root: OpId,
    nest: &dyn Fn(ValueId) -> Option<usize>,
    outermost: OpId,
) -> Option<Vec<Access>> {
    let module = rw.module();
    let store = rw.ctx().extension::<AffineStore>();
    let mut out = Vec::new();
    for op in ops_under(module, root) {
        if op == root {
            continue;
        }
        let name = module.get_string(module.op(op).name);
        let flags = module.op(op).flags;
        let access = matches!(name, "affine.load" | "affine.store");
        if !access
            && (flags.may_access_memory()
                || flags.intersects(OpFlags::CALL | OpFlags::MAY_STORE | OpFlags::WRITES_FLAGS))
        {
            return None;
        }
        if !access {
            continue;
        }
        let leading = if name == "affine.store" { 2 } else { 1 };
        let operands: Vec<ValueId> = module.op(op).operands.iter().map(|u| u.value).collect();
        let memref = *operands.get(leading - 1)?;
        let AttrValue::Dialect { payload, .. } = rw.m().attr(op, "map")?.clone() else {
            return None;
        };
        let (_, id) = payload.to_u32s();
        let map = store.map(AffineMapId::new(id as i32)).clone();
        let lins: Vec<Lin> = operands[leading..]
            .iter()
            .map(|&v| classify(rw, v, nest, outermost, 0))
            .collect();
        let subs = map
            .results
            .iter()
            .map(|&e| {
                linear(&store, e, &lins, map.dims as usize).unwrap_or(Lin {
                    free: true,
                    ..Lin::default()
                })
            })
            .collect();
        out.push(Access {
            op,
            memref,
            write: name == "affine.store",
            subs,
            reduction: None,
        });
    }
    for i in 0..out.len() {
        if !out[i].write {
            continue;
        }
        let store_op = out[i].op;
        if let Some(load) = reduction_load(rw, store_op) {
            for a in &mut out {
                if a.op == store_op || a.op == load {
                    a.reduction = Some(store_op);
                }
            }
        }
    }
    Some(out)
}

/// The load of a reduction that ends in `store`: what is stored is a chain of `addf`s (or of `mulf`s), each saying `reassoc`
/// and read by nothing else, over a load of the very element stored to, in the same block. The iterations that meet at that
/// element each add their own share to it, so they may run in any order.
fn reduction_load(rw: &Rewriter<'_, '_>, store: OpId) -> Option<OpId> {
    let module = rw.module();
    let [stored, memref, indices @ ..] = &module.op(store).operands[..] else {
        return None;
    };
    let map = rw.m().attr(store, "map")?;
    let is_load = |v: ValueId| {
        rw.m().defining_op(v).filter(|&l| {
            let load = module.op(l);
            is_named(module, l, "affine.load")
                && load.parent == module.op(store).parent
                && rw.m().attr(l, "map") == Some(map)
                && load
                    .operands
                    .iter()
                    .map(|u| u.value)
                    .eq(std::iter::once(memref).chain(indices).map(|u| u.value))
        })
    };
    let link = |v: ValueId, name: &str| {
        rw.has_one_use(v)
            .then(|| rw.m().defined_by(v, name))
            .flatten()
            .filter(|&o| FastMath::of(module, rw.m().attr(o, "fastmath")).has(FastMath::REASSOC))
    };
    ["arith.addf", "arith.mulf"].into_iter().find_map(|name| {
        let mut work: Vec<OpId> = link(stored.value, name).into_iter().collect();
        while let Some(op) = work.pop() {
            for u in module.op(op).operands.iter() {
                if let Some(load) = is_load(u.value).filter(|_| rw.has_one_use(u.value)) {
                    return Some(load);
                }
                work.extend(link(u.value, name));
            }
        }
        None
    })
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Comp {
    Exact(i64),
    Any,
}

/// The distance of each of the `n` loops of the nest from an iteration of `a` to one of `b` that touch one place, or `None`
fn gcd_i64(mut a: i64, mut b: i64) -> i64 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// when they never touch one. `trips` bounds the distances that can be.
fn distance(
    a: &Access,
    b: &Access,
    n: usize,
    trips: &[Option<i64>],
    steps: &[i64],
) -> Option<Vec<Comp>> {
    let mut fixed: Vec<Option<i64>> = vec![None; n];
    for (la, lb) in a.subs.iter().zip(&b.subs) {
        // a value computed in the body, or symbols that differ: nothing is learnt
        if la.free || lb.free || la.symbols != lb.symbols {
            continue;
        }
        // GCD dependence test: if `g = gcd(|c_a * step_k|, |c_b * step_k|)` does not divide
        // `c_b - c_a`, the Diophantine equation has no integer solution -> zero dependence!
        let mut g: i64 = 0;
        for (&k, &c) in &la.nest {
            let step = steps.get(k).copied().unwrap_or(1).max(1);
            g = gcd_i64(g, c.saturating_mul(step));
        }
        for (&k, &c) in &lb.nest {
            let step = steps.get(k).copied().unwrap_or(1).max(1);
            g = gcd_i64(g, c.saturating_mul(step));
        }
        if g > 1 && (la.constant - lb.constant).rem_euclid(g) != 0 {
            return None;
        }
        let involved: Vec<usize> = la
            .nest
            .keys()
            .chain(lb.nest.keys())
            .copied()
            .collect::<AHashSet<_>>()
            .into_iter()
            .collect();
        match involved[..] {
            [] => {
                if la.constant != lb.constant {
                    return None;
                }
            }
            [k] => {
                let (ca, cb) = (
                    la.nest.get(&k).copied().unwrap_or(0),
                    lb.nest.get(&k).copied().unwrap_or(0),
                );
                if ca == cb && ca != 0 {
                    let diff = la.constant - lb.constant;
                    if diff % ca != 0 {
                        return None;
                    }
                    let mut d = diff / ca;
                    // a loop that steps by more than 1 only meets the distances that are a number of its steps
                    let step = steps.get(k).copied().unwrap_or(1).max(1);
                    if d % step != 0 {
                        return None;
                    }
                    d /= step;
                    if trips
                        .get(k)
                        .copied()
                        .flatten()
                        .is_some_and(|t| d.abs() >= t)
                    {
                        return None;
                    }
                    match fixed[k] {
                        Some(e) if e != d => return None,
                        _ => fixed[k] = Some(d),
                    }
                }
            }
            _ => {}
        }
    }
    Some(
        fixed
            .into_iter()
            .map(|f| f.map_or(Comp::Any, Comp::Exact))
            .collect(),
    )
}

/// `v` the way it points from the iteration that comes first to the one that comes later: the first distance that is not
/// zero is made positive.
fn oriented(v: Vec<Comp>) -> Vec<Comp> {
    for c in &v {
        match c {
            Comp::Exact(0) => continue,
            Comp::Exact(d) if *d < 0 => {
                return v
                    .into_iter()
                    .map(|c| {
                        if let Comp::Exact(d) = c {
                            Comp::Exact(-d)
                        } else {
                            c
                        }
                    })
                    .collect();
            }
            _ => return v,
        }
    }
    v
}

/// The dependences among the accesses of a nest of `n` loops: a vector for each pair, at least one of which writes. With
/// `reorder_sums` the two ends of one reduction make none: any order of its iterations is allowed.
fn dependences(all: &[Access], n: usize, trips: &[Option<i64>], steps: &[i64], reorder_sums: bool) -> Vec<Vec<Comp>> {
    let mut out = Vec::new();
    for (i, a) in all.iter().enumerate() {
        for b in &all[i..] {
            if a.memref != b.memref || !(a.write || b.write) {
                continue;
            }
            if reorder_sums && a.reduction.is_some() && a.reduction == b.reduction {
                continue;
            }
            if let Some(v) = distance(a, b, n, trips, steps) {
                out.push(oriented(v));
            }
        }
    }
    out
}

/// Whether the loops of the nest, taken in the order `perm`, still see every dependence go forward.
fn forward_after(deps: &[Vec<Comp>], perm: &[usize]) -> bool {
    deps.iter().all(|v| {
        for &k in perm {
            match v.get(k) {
                Some(Comp::Exact(0)) => continue,
                Some(Comp::Exact(d)) => return *d > 0,
                _ => return false,
            }
        }
        true
    })
}

/// Whether every distance of the band is `>= 0`: its loops can be taken in any order, and tiled.
fn permutable(deps: &[Vec<Comp>]) -> bool {
    deps.iter()
        .all(|v| v.iter().all(|c| matches!(c, Comp::Exact(d) if *d >= 0)))
}

// MARK: Making loops

fn index_attr(rw: &mut Rewriter<'_, '_>, n: i64) -> AttrId {
    let index = rw.ctx().intern_type(Type::Index);
    let id = rw.module().intern_int(i128::from(n));
    let inner = rw
        .ctx()
        .intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
    rw.ctx().intern_attr(AttrValue::Typed {
        value: inner,
        ty: index,
        span: TokenSpanIndex::INVALID,
    })
}

/// A new loop before `anchor` with the bounds and step of `like`, empty but for its terminator. Returns the loop and its
/// variable.
fn new_loop(
    rw: &mut Rewriter<'_, '_>,
    anchor: OpId,
    lower: Bound,
    upper: Bound,
    step: i64,
    markers: &[&'static str],
) -> (OpId, ValueId, OpId) {
    let index = rw.ctx().intern_type(Type::Index);
    let mut spec = OpSpec::new("affine.for");
    let mut operands = Vec::new();
    for (key, bound) in [("lower_bound", lower), ("upper_bound", upper)] {
        match bound {
            Bound::Const(n) => {
                let a = index_attr(rw, n);
                spec = spec.attr(key, a);
            }
            Bound::Value(v) => operands.push(v),
        }
    }
    let step_attr = index_attr(rw, step);
    let unit = rw
        .ctx()
        .intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID));
    spec = spec.operands(&operands).attr("step", step_attr);
    for &m in markers {
        spec = spec.attr(m, unit);
    }
    let op = rw.create_before(anchor, spec);
    let (_, block) = rw.create_region(op, &[index]);
    let iv = rw.block_args(block)[0];
    let end = rw.create_at_end(block, OpSpec::new("affine.yield"));
    (op, iv, end)
}

/// The operands of `op` with `from` read as `to`, for every op of `users` (and the ops inside them).
fn replace_in(rw: &mut Rewriter<'_, '_>, from: ValueId, to: ValueId, scope: &AHashSet<OpId>) {
    let users: Vec<OpId> = rw.user_ops(from);
    let mut seen = AHashSet::new();
    for u in users {
        if !seen.insert(u) || !scope.iter().any(|&s| inside_op(rw.module(), u, s)) {
            continue;
        }
        let operands: Vec<ValueId> = rw
            .module()
            .op(u)
            .operands
            .iter()
            .map(|x| if x.value == from { to } else { x.value })
            .collect();
        rw.modify(u, |m| m.set_operands(&operands));
    }
}

/// Whether `op` is in the body of another `affine.for`.
fn inside_loop(rw: &Rewriter<'_, '_>, op: OpId) -> bool {
    let block = rw.module().op(op).parent;
    block.is_valid() && {
        let owner = rw.module().region(rw.module().block(block).parent).parent;
        owner.is_valid() && is_named(rw.module(), owner, "affine.for")
    }
}

fn same_header(a: &Loop, b: &Loop) -> bool {
    a.lower == b.lower && a.upper == b.upper && a.step == b.step
}

// MARK: Fusion

/// Two loops that follow each other and run over the same range become one, when no iteration of the second needs what a later
/// iteration of the first writes.
fn fuse(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let first = read_loop(rw, op)?;
    let next = rw.module().op(op).next;
    if !next.is_valid() {
        return None;
    }
    let second = read_loop(rw, next)?;
    if !same_header(&first, &second) {
        return None;
    }
    // the bounds, if values, must be known before the first loop starts: they are, as the second loop's were
    let (iv1, iv2) = (first.iv, second.iv);
    let a = accesses(rw, op, &|v| (v == iv1).then_some(0), op)?;
    let b = accesses(rw, next, &|v| (v == iv2).then_some(0), next)?;
    let trip = [trips(&first)];
    for x in &a {
        for y in &b {
            if x.memref != y.memref || !(x.write || y.write) {
                continue;
            }
            // from an iteration of the first loop to one of the second: a negative distance would run backwards once fused
            match distance(x, y, 1, &trip, &[first.step]) {
                None => {}
                Some(v) => match v[0] {
                    Comp::Exact(d) if d >= 0 => {}
                    _ => return None,
                },
            }
        }
    }
    let yield1 = terminator_of(rw, &first)?;
    let moved = body_ops(rw, &second);
    rw.replace_all_uses(iv2, iv1);
    for m in moved {
        rw.move_before(m, yield1)?;
    }
    rw.erase(next)?;
    Some(())
}

// MARK: Fission

/// The body of a loop becomes a loop for each group of statements that do not share a value and have no dependence running
/// from a later iteration of a later statement back to an earlier one.
fn fission(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let l = read_loop(rw, op)?;
    // constants are the same in every iteration: they go out, so that each part can use them
    let consts: Vec<OpId> = body_ops(rw, &l)
        .into_iter()
        .filter(|&o| {
            rw.module().op(o).flags.contains(OpFlags::IS_CONST)
                && rw.module().op(o).regions.is_empty()
        })
        .collect();
    if !consts.is_empty() {
        for c in consts {
            rw.move_before(c, op)?;
        }
        return Some(());
    }
    let stmts = body_ops(rw, &l);
    if stmts.len() < 2 {
        return None;
    }
    // statements that share a value stay together
    let mut uf = dark_lang_adt::union_find::UnionFind::with_len(stmts.len());
    for (i, &s) in stmts.iter().enumerate() {
        let results: Vec<ValueId> = std::iter::once(s)
            .chain(ops_under(rw.module(), s))
            .flat_map(|o| rw.results(o).to_vec())
            .collect();
        for r in results {
            for user in rw.user_ops(r) {
                if let Some(j) = stmts.iter().position(|&t| inside_op(rw.module(), user, t)) {
                    let (x, y) = (uf.find_mut(i as u32), uf.find_mut(j as u32));
                    if x != y {
                        uf.union_into(x.max(y), x.min(y));
                    }
                }
            }
        }
    }
    // memory: a later statement's access must not reach an earlier iteration's later statement
    let iv = l.iv;
    let all = accesses(rw, op, &|v| (v == iv).then_some(0), op)?;
    let owner = |a: &Access| stmts.iter().position(|&s| inside_op(rw.module(), a.op, s));
    let trip = [trips(&l)];
    // groups, in order: each a set of statement indexes
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut seen_roots: Vec<usize> = Vec::new();
    for i in 0..stmts.len() {
        let root = uf.find_mut(i as u32) as usize;
        match seen_roots.iter().position(|&r| r == root) {
            Some(g) => groups[g].push(i),
            None => {
                seen_roots.push(root);
                groups.push(vec![i]);
            }
        }
    }
    // a later group that reaches back into an earlier one joins everything between
    let backward = |later: &[usize], earlier: &[usize]| -> bool {
        for x in all
            .iter()
            .filter(|a| owner(a).is_some_and(|o| later.contains(&o)))
        {
            for y in all
                .iter()
                .filter(|a| owner(a).is_some_and(|o| earlier.contains(&o)))
            {
                if x.memref != y.memref || !(x.write || y.write) {
                    continue;
                }
                // from an iteration of the later statement to an iteration of the earlier one that is after it
                if let Some(v) = distance(x, y, 1, &trip, &[l.step]) {
                    if !matches!(v[0], Comp::Exact(d) if d <= 0) {
                        return true;
                    }
                }
            }
        }
        false
    };
    let mut merged: Vec<Vec<usize>> = Vec::new();
    for g in groups {
        let conflict = merged.iter().position(|earlier| backward(&g, earlier));
        match conflict {
            Some(f) => {
                let mut joined: Vec<usize> = merged.split_off(f).into_iter().flatten().collect();
                joined.extend(g);
                joined.sort_unstable();
                merged.push(joined);
            }
            None => merged.push(g),
        }
    }
    if merged.len() < 2 {
        return None;
    }
    // the first group stays in the loop; each other gets a loop of its own, after the one before
    let mut after = op;
    for group in merged.iter().skip(1) {
        let next_anchor = rw.module().op(after).next;
        if !next_anchor.is_valid() {
            return None;
        }
        let (new_op, new_iv, end) = new_loop(rw, next_anchor, l.lower, l.upper, l.step, &[]);
        let moved: Vec<OpId> = group.iter().map(|&i| stmts[i]).collect();
        let scope: AHashSet<OpId> = moved.iter().copied().collect();
        replace_in(rw, l.iv, new_iv, &scope);
        for m in moved {
            rw.move_before(m, end)?;
        }
        after = new_op;
    }
    Some(())
}

// MARK: Interchange

/// The loops of a perfect nest: each the only op, but its terminator, of the one around it.
fn perfect_nest(rw: &Rewriter<'_, '_>, outer: &Loop) -> Vec<Loop> {
    let mut nest = vec![*outer];
    loop {
        let last = *nest.last().expect("not empty");
        let body = body_ops(rw, &last);
        let [only] = body[..] else { break };
        match read_loop(rw, only) {
            Some(inner) => nest.push(inner),
            None => break,
        }
    }
    nest
}

/// The memory ops of the innermost loop count their subscripts: a loop is good as the innermost when it moves the last
/// subscript (the one the elements are next to each other in) and no other.
fn stride_score(all: &[Access], k: usize) -> i64 {
    let mut score = 0;
    for a in all {
        let last = a.subs.len().saturating_sub(1);
        for (d, s) in a.subs.iter().enumerate() {
            if s.nest.contains_key(&k) {
                score += if d == last { 1 } else { -1 };
            }
        }
    }
    score
}

/// Two loops that are a perfect nest of constant bounds change places when that puts the one that walks along the last
/// subscript innermost and every dependence still goes forward.
fn interchange(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let outer = read_loop(rw, op)?;
    let nest = perfect_nest(rw, &outer);
    let [_, inner] = nest[..2.min(nest.len())] else {
        return None;
    };
    if nest.len() < 2
        || !matches!(outer.lower, Bound::Const(_))
        || !matches!(outer.upper, Bound::Const(_))
        || !matches!(inner.lower, Bound::Const(_))
        || !matches!(inner.upper, Bound::Const(_))
    {
        return None;
    }
    // only the innermost pair: what is further in is not touched
    if nest.len() != 2
        && read_loop(rw, body_ops(rw, &inner).first().copied().unwrap_or(op)).is_some()
    {
        return None;
    }
    let (ivo, ivi) = (outer.iv, inner.iv);
    let nest_of = move |v: ValueId| {
        if v == ivo {
            Some(0)
        } else if v == ivi {
            Some(1)
        } else {
            None
        }
    };
    let all = accesses(rw, op, &nest_of, op)?;
    if all.is_empty() {
        return None;
    }
    // the inner loop is the one that should walk the last subscript
    if stride_score(&all, 1) >= stride_score(&all, 0) {
        return None;
    }
    let deps = dependences(
        &all,
        2,
        &[trips(&outer), trips(&inner)],
        &[outer.step, inner.step],
        true,
    );
    if !forward_after(&deps, &[1, 0]) {
        return None;
    }
    // swap the ranges, and swap what the variables mean
    let keys = ["lower_bound", "upper_bound", "step"];
    let read = |rw: &Rewriter<'_, '_>, o: OpId| -> Vec<Option<AttrValue>> {
        keys.iter().map(|k| rw.m().attr(o, k).cloned()).collect()
    };
    let (a, b) = (read(rw, outer.op), read(rw, inner.op));
    for (target, values) in [(outer.op, b), (inner.op, a)] {
        let ids: Vec<Option<AttrId>> = values
            .into_iter()
            .map(|v| v.map(|v| rw.ctx().intern_attr(v)))
            .collect();
        rw.modify(target, |m| {
            for (k, v) in keys.iter().zip(ids) {
                if let Some(v) = v {
                    m.set_attr(k, v);
                }
            }
        })?;
    }
    let scope: AHashSet<OpId> = body_ops(rw, &inner).into_iter().collect();
    let users_o = rw.user_ops(ivo);
    let users_i = rw.user_ops(ivi);
    // an op that reads both variables is in both lists, and its operands are swapped once
    let mut done: AHashSet<OpId> = AHashSet::new();
    for u in users_o.into_iter().chain(users_i) {
        if !done.insert(u) || !scope.iter().any(|&s| inside_op(rw.module(), u, s)) {
            continue;
        }
        let operands: Vec<ValueId> = rw
            .module()
            .op(u)
            .operands
            .iter()
            .map(|x| {
                if x.value == ivo {
                    ivi
                } else if x.value == ivi {
                    ivo
                } else {
                    x.value
                }
            })
            .collect();
        rw.modify(u, |m| m.set_operands(&operands));
    }
    Some(())
}

// MARK: Tiling

/// How many iterations a tile takes: the side of a `depth`-dimensional tile whose three live arrays of `f32`s fit the closest
/// data cache of the target, a power of two, at least a line of elements and at most 256.
fn tile_size(rw: &Rewriter<'_, '_>, depth: usize) -> i64 {
    let target = &rw.module().target;
    let cache = match target.l1_data_bytes() {
        0 => 32 * 1024,
        n => n,
    } as f64;
    let side = (cache / 12.0).powf(1.0 / depth.max(1) as f64);
    let floor_pow2 = 1i64 << (side.max(1.0).log2().floor() as u32);
    let line_elements = (target.cache_line_bytes() as i64 / 4).max(8);
    floor_pow2.clamp(line_elements, 256)
}

/// A perfect nest of constant bounds and unit steps is cut into tiles when its loops can be taken in any order: a loop of each
/// tile, outermost, and the loops of the nest inside, over one tile each.
fn tile(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let outer = read_loop(rw, op)?;
    if marked(rw, op, "tiled") || inside_loop(rw, op) {
        return None;
    }
    // what `skew` leaves: the bound computations, then the inner loop
    let body = body_ops(rw, &outer);
    if let Some((&last, rest)) = body.split_last() {
        if marked(rw, op, "skewed")
            && rest
                .iter()
                .all(|&o| is_named(rw.module(), o, "affine.apply"))
        {
            if let Some(inner) = read_loop(rw, last)
                .filter(|i| marked(rw, i.op, "skewed") && !marked(rw, i.op, "tiled"))
            {
                return tile_skewed(rw, op, &outer, &inner);
            }
        }
    }
    let nest = perfect_nest(rw, &outer);
    let size = tile_size(rw, nest.len());
    let ok = |l: &Loop| {
        matches!((l.lower, l.upper), (Bound::Const(_), Bound::Const(_)))
            && l.step == 1
            && !marked(rw, l.op, "tiled")
    };
    if !nest.iter().all(ok) {
        return None;
    }
    let tiled: Vec<usize> = (0..nest.len())
        .filter(|&k| trips(&nest[k]).is_some_and(|t| t > size))
        .collect();
    if tiled.is_empty() {
        return None;
    }
    let ivs: Vec<ValueId> = nest.iter().map(|l| l.iv).collect();
    let nest_of = move |v: ValueId| ivs.iter().position(|&x| x == v);
    let all = accesses(rw, op, &nest_of, op)?;
    let trip_counts: Vec<Option<i64>> = nest.iter().map(trips).collect();
    if !permutable(&dependences(
        &all,
        nest.len(),
        &trip_counts,
        &vec![1; nest.len()],
        // a sum is not tiled: the short loops a tile leaves are unrolled whole, and their sums then stay in registers, one by one
        false,
    )) {
        return None;
    }
    let dialect = rw.module().op(op).dialect;
    let store = rw.ctx().extension::<AffineStore>();
    let index = rw.ctx().intern_type(Type::Index);
    // the tile loops, nested, outermost around the first loop of the nest
    let mut anchor = op;
    let mut tile_ivs: Vec<(usize, ValueId)> = Vec::new();
    let mut innermost_end: Option<OpId> = None;
    for &k in &tiled {
        let (Bound::Const(lo), Bound::Const(hi)) = (nest[k].lower, nest[k].upper) else {
            return None;
        };
        let (t_op, t_iv, end) = new_loop(
            rw,
            anchor,
            Bound::Const(lo),
            Bound::Const(hi),
            size,
            &["tiled"],
        );
        tile_ivs.push((k, t_iv));
        anchor = end;
        innermost_end = Some(end);
        let _ = t_op;
    }
    let end = innermost_end?;
    // what each point loop runs to: the end of its tile, or the end of the range when that is nearer
    for &(k, t_iv) in &tile_ivs {
        let Bound::Const(hi) = nest[k].upper else {
            return None;
        };
        let Bound::Const(lo) = nest[k].lower else {
            return None;
        };
        let upper = if (hi - lo) % size == 0 {
            let map = store
                .make_map(1, 0, [store.add(store.dim(0), store.constant(size)).ok()?])
                .ok()?;
            let attr = rw.ctx().intern_attr(AttrValue::Dialect {
                name: rw.module().intern_ident("#affine.map"),
                id: dialect,
                body: AttrId::INVALID,
                payload: crate::parser::ir::dialect::ids::DialectPayload::from_u32s(
                    crate::parser::dialects::affine::MAP_KIND,
                    dark_lang_common::index::Index::value(&map) as u32,
                ),
            });
            let made = rw.create_before(
                end,
                OpSpec::new("affine.apply")
                    .operand(t_iv)
                    .result(index)
                    .attr("map", attr),
            );
            rw.results(made)[0]
        } else {
            let map = store
                .make_map(
                    1,
                    0,
                    [
                        store.add(store.dim(0), store.constant(size)).ok()?,
                        store.constant(hi),
                    ],
                )
                .ok()?;
            let attr = rw.ctx().intern_attr(AttrValue::Dialect {
                name: rw.module().intern_ident("#affine.map"),
                id: dialect,
                body: AttrId::INVALID,
                payload: crate::parser::ir::dialect::ids::DialectPayload::from_u32s(
                    crate::parser::dialects::affine::MAP_KIND,
                    dark_lang_common::index::Index::value(&map) as u32,
                ),
            });
            let made = rw.create_before(
                end,
                OpSpec::new("affine.min")
                    .operand(t_iv)
                    .result(index)
                    .attr("map", attr),
            );
            rw.results(made)[0]
        };
        let unit = rw
            .ctx()
            .intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID));
        rw.modify(nest[k].op, |m| {
            m.remove_attr("lower_bound");
            m.remove_attr("upper_bound");
            m.set_operands(&[t_iv, upper]);
            m.set_attr("tiled", unit);
        })?;
    }
    // the loops of the nest go inside the innermost tile loop
    rw.move_before(op, end)?;
    Some(())
}

// MARK: Skewing

/// A perfect nest of constant bounds with a dependence that goes one way in the outer loop and backwards in the inner one is
/// skewed: the inner variable becomes `j + f * i`, which adds `f` times the outer distance to the inner one, for the least `f`
/// (up to 4) that makes every distance `>= 0`. The loops can then be taken in any order. The inner loop's range now moves with `i`
/// (its bounds are values), and `j` is `jj - f * i` where the body reads it.
fn skew(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let outer = read_loop(rw, op)?;
    if marked(rw, op, "skewed") || inside_loop(rw, op) {
        return None;
    }
    let nest = perfect_nest(rw, &outer);
    let [_, inner] = nest[..] else { return None };
    let (Bound::Const(lb), Bound::Const(ub)) = (inner.lower, inner.upper) else {
        return None;
    };
    if outer.step != 1
        || inner.step != 1
        || trips(&outer).is_none()
        || marked(rw, inner.op, "skewed")
    {
        return None;
    }
    let (ivo, ivi) = (outer.iv, inner.iv);
    let nest_of = move |v: ValueId| {
        if v == ivo {
            Some(0)
        } else if v == ivi {
            Some(1)
        } else {
            None
        }
    };
    let all = accesses(rw, op, &nest_of, op)?;
    let deps = dependences(&all, 2, &[trips(&outer), trips(&inner)], &[1, 1], false);
    // only when something goes backwards in the inner loop, and every distance is known
    if permutable(&deps) || deps.iter().any(|v| v.iter().any(|c| *c == Comp::Any)) {
        return None;
    }
    let factor = (1..=4i64).find(|&f| deps.iter().all(|v| matches!((v[0], v[1]), (Comp::Exact(d), Comp::Exact(e)) if d >= 0 && e + f * d >= 0)))?;
    let dialect = rw.module().op(op).dialect;
    let index = rw.ctx().intern_type(Type::Index);
    let store = rw.ctx().extension::<AffineStore>();
    let make = |rw: &mut Rewriter<'_, '_>, dims: u32, expr: AffineExprId| -> Option<AttrId> {
        let map = store.make_map(dims, 0, [expr]).ok()?;
        Some(rw.ctx().intern_attr(AttrValue::Dialect {
            name: rw.module().intern_ident("#affine.map"),
            id: dialect,
            body: AttrId::INVALID,
            payload: crate::parser::ir::dialect::ids::DialectPayload::from_u32s(
                crate::parser::dialects::affine::MAP_KIND,
                dark_lang_common::index::Index::value(&map) as u32,
            ),
        }))
    };
    // the range of `jj`: where `j` started and ended, moved on by `f * i`
    let (scaled, _) = (store.mul(store.dim(0), store.constant(factor)).ok()?, ());
    let lower_attr = make(rw, 1, store.add(scaled, store.constant(lb)).ok()?)?;
    let upper_attr = make(rw, 1, store.add(scaled, store.constant(ub)).ok()?)?;
    let lower = rw.create_before(
        inner.op,
        OpSpec::new("affine.apply")
            .operand(ivo)
            .result(index)
            .attr("map", lower_attr),
    );
    let upper = rw.create_before(
        inner.op,
        OpSpec::new("affine.apply")
            .operand(ivo)
            .result(index)
            .attr("map", upper_attr),
    );
    let (lower, upper) = (rw.results(lower)[0], rw.results(upper)[0]);
    // `j = jj - f * i`, at the top of the body
    let first = body_ops(rw, &inner).first().copied()?;
    let back = store
        .sub(
            store.dim(0),
            store.mul(store.dim(1), store.constant(factor)).ok()?,
        )
        .ok()?;
    let back_attr = make(rw, 2, back)?;
    let j = rw.create_before(
        first,
        OpSpec::new("affine.apply")
            .operands(&[ivi, ivo])
            .result(index)
            .attr("map", back_attr),
    );
    let j = rw.results(j)[0];
    let made = rw.m().defining_op(j);
    let scope: AHashSet<OpId> = body_ops(rw, &inner)
        .into_iter()
        .filter(|&o| Some(o) != made)
        .collect();
    replace_in(rw, ivi, j, &scope);
    let unit = rw
        .ctx()
        .intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID));
    rw.modify(inner.op, |m| {
        m.remove_attr("lower_bound");
        m.remove_attr("upper_bound");
        m.set_operands(&[lower, upper]);
        m.set_attr("skewed", unit);
    })?;
    rw.modify(op, |m| m.set_attr("skewed", unit))?;
    Some(())
}

// MARK: Tiling a skewed nest

/// `a * iv + c` for a bound that is a value, when it is that of the outer loop: what `skew` leaves of a bound.
fn skewed_bound(rw: &Rewriter<'_, '_>, bound: Bound, outer: &Loop) -> Option<(i64, i64)> {
    let Bound::Value(v) = bound else { return None };
    let ivo = outer.iv;
    let lin = classify(rw, v, &|x| (x == ivo).then_some(0), outer.op, 0);
    (!lin.free && lin.symbols.is_empty() && lin.nest.len() == 1)
        .then(|| (lin.nest.get(&0).copied().unwrap_or(0), lin.constant))
}

/// The nest `skew` made, whose inner range moves with the outer variable, is cut into tiles of the box that holds it: a tile loop
/// for each, and inside them the outer loop over its tile and the inner over what is in both the tile and the moving range
/// (`max` of the two starts, `min` of the two ends).
fn tile_skewed(rw: &mut Rewriter<'_, '_>, op: OpId, outer: &Loop, inner: &Loop) -> Option<()> {
    let (Bound::Const(ilo), Bound::Const(ihi)) = (outer.lower, outer.upper) else {
        return None;
    };
    if outer.step != 1 || inner.step != 1 {
        return None;
    }
    let (f, lb) = skewed_bound(rw, inner.lower, outer)?;
    let (f2, ub) = skewed_bound(rw, inner.upper, outer)?;
    if f != f2 || f <= 0 {
        return None;
    }
    // `skew` marked it only after making every distance non-negative, so the loops can be cut in any order
    let ivo = outer.iv;
    // the box: `jj` runs from where `j` started at the first `i` to where it ends at the last
    let (jlo, jhi) = (f * ilo + lb, f * (ihi - 1) + ub);
    let size = tile_size(rw, 2);
    if ihi - ilo <= size && jhi - jlo <= size {
        return None;
    }
    let dialect = rw.module().op(op).dialect;
    let index = rw.ctx().intern_type(Type::Index);
    let store = rw.ctx().extension::<AffineStore>();
    let map_attr =
        |rw: &mut Rewriter<'_, '_>, dims: u32, exprs: Vec<AffineExprId>| -> Option<AttrId> {
            let map = store.make_map(dims, 0, exprs).ok()?;
            Some(rw.ctx().intern_attr(AttrValue::Dialect {
                name: rw.module().intern_ident("#affine.map"),
                id: dialect,
                body: AttrId::INVALID,
                payload: crate::parser::ir::dialect::ids::DialectPayload::from_u32s(
                    crate::parser::dialects::affine::MAP_KIND,
                    dark_lang_common::index::Index::value(&map) as u32,
                ),
            }))
        };
    let (ti_op, ti, ti_end) = new_loop(
        rw,
        op,
        Bound::Const(ilo),
        Bound::Const(ihi),
        size,
        &["tiled"],
    );
    let (tj_op, tj, tj_end) = new_loop(
        rw,
        ti_end,
        Bound::Const(jlo),
        Bound::Const(jhi),
        size,
        &["tiled"],
    );
    let _ = (ti_op, tj_op);
    // the outer loop: from the start of its tile to the end of it, or of its range
    let outer_end = {
        let map = map_attr(
            rw,
            1,
            vec![
                store.add(store.dim(0), store.constant(size)).ok()?,
                store.constant(ihi),
            ],
        )?;
        let made = rw.create_before(
            tj_end,
            OpSpec::new("affine.min")
                .operand(ti)
                .result(index)
                .attr("map", map),
        );
        rw.results(made)[0]
    };
    let unit = rw
        .ctx()
        .intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID));
    rw.modify(op, |m| {
        m.remove_attr("lower_bound");
        m.remove_attr("upper_bound");
        m.set_operands(&[ti, outer_end]);
        m.set_attr("tiled", unit);
    })?;
    // the inner loop: where its tile starts or the moving range does, and where either ends
    let scaled = store.mul(store.dim(1), store.constant(f)).ok()?;
    let start = map_attr(
        rw,
        2,
        vec![store.dim(0), store.add(scaled, store.constant(lb)).ok()?],
    )?;
    let end = map_attr(
        rw,
        2,
        vec![
            store.add(store.dim(0), store.constant(size)).ok()?,
            store.add(scaled, store.constant(ub)).ok()?,
        ],
    )?;
    let lower = rw.create_before(
        inner.op,
        OpSpec::new("affine.max")
            .operands(&[tj, ivo])
            .result(index)
            .attr("map", start),
    );
    let upper = rw.create_before(
        inner.op,
        OpSpec::new("affine.min")
            .operands(&[tj, ivo])
            .result(index)
            .attr("map", end),
    );
    let (lower, upper) = (rw.results(lower)[0], rw.results(upper)[0]);
    rw.modify(inner.op, |m| {
        m.set_operands(&[lower, upper]);
        m.set_attr("tiled", unit);
    })?;
    rw.move_before(op, tj_end)?;
    Some(())
}

// MARK: Unrolling

/// Copies of `ops` made before `anchor`, each reading what `renamed` says (a variable that stands for another value), and
/// adding what its results stand for to `renamed`.
fn clone_ops(
    rw: &mut Rewriter<'_, '_>,
    ops: &[OpId],
    anchor: OpId,
    renamed: &mut AHashMap<ValueId, ValueId>,
) {
    for &o in ops {
        let operands: Vec<ValueId> = rw
            .module()
            .op(o)
            .operands
            .iter()
            .map(|u| renamed.get(&u.value).copied().unwrap_or(u.value))
            .collect();
        let result_types: Vec<crate::parser::ir::ids::TypeId> = rw
            .results(o)
            .iter()
            .map(|&r| rw.module().value(r).ty)
            .collect();
        let attrs: Vec<(String, AttrId)> = match rw.ctx().get_attr(rw.module().op(o).attrs) {
            Some(AttrValue::Dict(items, _)) => items
                .iter()
                .map(|(key, v)| (rw.module().get_string(*key).to_owned(), *v))
                .collect(),
            _ => Vec::new(),
        };
        let name = rw.module().get_string(rw.module().op(o).name);
        let mut spec = OpSpec::new(name).operands(&operands);
        for ty in &result_types {
            spec = spec.result(*ty);
        }
        for (key, v) in &attrs {
            // the names live as long as the module
            let key: &'static str = rw.module().get_string(rw.module().intern_string(key));
            spec = spec.attr(key, *v);
        }
        let made = rw.create_before(anchor, spec);
        let (old, new) = (rw.results(o), rw.results(made));
        for (a, b) in old.iter().zip(new.iter()) {
            renamed.insert(*a, *b);
        }
    }
}

/// `iv + by`, made before `anchor`.
fn shifted(
    rw: &mut Rewriter<'_, '_>,
    anchor: OpId,
    iv: ValueId,
    by: i64,
    dialect: crate::parser::ir::dialect::reg::DialectId,
) -> Option<ValueId> {
    let index = rw.ctx().intern_type(Type::Index);
    let store = rw.ctx().extension::<AffineStore>();
    let map = store
        .make_map(1, 0, [store.add(store.dim(0), store.constant(by)).ok()?])
        .ok()?;
    let attr = rw.ctx().intern_attr(AttrValue::Dialect {
        name: rw.module().intern_ident("#affine.map"),
        id: dialect,
        body: AttrId::INVALID,
        payload: crate::parser::ir::dialect::ids::DialectPayload::from_u32s(
            crate::parser::dialects::affine::MAP_KIND,
            dark_lang_common::index::Index::value(&map) as u32,
        ),
    });
    let made = rw.create_before(
        anchor,
        OpSpec::new("affine.apply")
            .operand(iv)
            .result(index)
            .attr("map", attr),
    );
    Some(rw.results(made)[0])
}

/// Whether each access of the loop either stays at one element or moves to the next one in memory at each iteration.
fn contiguous(rw: &Rewriter<'_, '_>, op: OpId, l: &Loop) -> bool {
    let iv = l.iv;
    l.step == 1
        && accesses(rw, op, &|v| (v == iv).then_some(0), op).is_some_and(|all| {
            !all.is_empty()
                && all.iter().all(|a| {
                    a.subs.split_last().is_none_or(|(last, outer)| {
                        outer.iter().all(|s| !s.free && s.nest.is_empty())
                            && !last.free
                            && matches!(last.nest.get(&0), None | Some(1))
                    })
                })
        })
}

/// A loop with few iterations is written out; any other innermost loop of constant bounds is unrolled by the largest of 4, 3 or
/// 2 that divides its trip count, or, when none does and it is long, by 4 with the iterations that are left in a loop after it.
/// The copies of the body each read the variable as `iv + k * step`. A loop whose accesses are [`contiguous`] is left: LLVM
/// vectorizes it as it is, and takes the copies for separate streams it has to shuffle apart.
fn unroll(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let l = read_loop(rw, op)?;
    if marked(rw, op, "unrolled") {
        return None;
    }
    let trip = trips(&l)?;
    let body = body_ops(rw, &l);
    if trip < 1
        || body.is_empty()
        || body.iter().any(|&o| !rw.module().op(o).regions.is_empty())
        || body.len() > 24
    {
        return None;
    }
    let Bound::Const(lower) = l.lower else {
        return None;
    };
    let dialect = rw.module().op(op).dialect;
    let index = rw.ctx().intern_type(Type::Index);

    // a handful of iterations: each is written out with its own constant, and the loop goes
    if trip <= 4 {
        for k in 0..trip {
            let value = index_attr(rw, lower + k * l.step);
            let c = rw.constant(op, value, index);
            let mut renamed = AHashMap::new();
            renamed.insert(l.iv, c);
            clone_ops(rw, &body, op, &mut renamed);
        }
        rw.erase(op)?;
        return Some(());
    }

    if contiguous(rw, op, &l) {
        return None;
    }

    let end = terminator_of(rw, &l)?;
    let (factor, rest) = match [4i64, 3, 2].into_iter().find(|f| trip % f == 0) {
        Some(f) => (f, 0),
        None if trip >= 8 => (4, trip % 4),
        None => return None,
    };
    // the iterations that do not fill a group of `factor` run in a loop of their own after this one
    if rest > 0 {
        let main_end = lower + (trip - rest) * l.step;
        let after = rw.module().op(op).next;
        if !after.is_valid() {
            return None;
        }
        let (tail, tail_iv, tail_end) = new_loop(
            rw,
            after,
            Bound::Const(main_end),
            l.upper,
            l.step,
            &["unrolled"],
        );
        let mut renamed = AHashMap::new();
        renamed.insert(l.iv, tail_iv);
        clone_ops(rw, &body, tail_end, &mut renamed);
        let _ = tail;
        let upper = index_attr(rw, main_end);
        rw.modify(op, |m| m.set_attr("upper_bound", upper))?;
    }
    for k in 1..factor {
        let at = shifted(rw, end, l.iv, k * l.step, dialect)?;
        let mut renamed = AHashMap::new();
        renamed.insert(l.iv, at);
        clone_ops(rw, &body, end, &mut renamed);
    }
    let step = index_attr(rw, l.step * factor);
    let unit = rw
        .ctx()
        .intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID));
    rw.modify(op, |m| {
        m.set_attr("step", step);
        m.set_attr("unrolled", unit);
    })?;
    Some(())
}

/// The outer loop of a perfect nest is unrolled by 4 or 2 and the copies of the inner loop are fused (unroll and jam): the
/// body of the inner loop is there once for each copy, each for its own value of the outer variable. That reorders the iterations
/// of the inner loop, so no dependence may carry a distance of 1 to `factor - 1` in the outer loop while going backwards in the
/// inner one.
fn unroll_and_jam(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let outer = read_loop(rw, op)?;
    if marked(rw, op, "unrolled") || inside_loop(rw, op) {
        return None;
    }
    let nest = perfect_nest(rw, &outer);
    let [_, inner] = nest[..] else { return None };
    let body = body_ops(rw, &inner);
    if body.is_empty()
        || body.iter().any(|&o| !rw.module().op(o).regions.is_empty())
        || body.len() > 24
    {
        return None;
    }
    let trip = trips(&outer)?;
    trips(&inner)?;
    let factor = [4i64, 2]
        .into_iter()
        .find(|f| trip % f == 0 && trip / f >= 2)?;
    let (ivo, ivi) = (outer.iv, inner.iv);
    let nest_of = move |v: ValueId| {
        if v == ivo {
            Some(0)
        } else if v == ivi {
            Some(1)
        } else {
            None
        }
    };
    let all = accesses(rw, op, &nest_of, op)?;
    let deps = dependences(
        &all,
        2,
        &[trips(&outer), trips(&inner)],
        &[outer.step, inner.step],
        false,
    );
    for v in &deps {
        match (v[0], v[1]) {
            (Comp::Exact(0), _) => {}
            (Comp::Exact(d), Comp::Exact(e)) if d >= factor || e >= 0 => {}
            (Comp::Exact(_), _) | (Comp::Any, _) => return None,
        }
    }
    let end = terminator_of(rw, &inner)?;
    let dialect = rw.module().op(op).dialect;
    for k in 1..factor {
        let at = shifted(rw, end, ivo, k * outer.step, dialect)?;
        let mut renamed = AHashMap::new();
        renamed.insert(ivo, at);
        clone_ops(rw, &body, end, &mut renamed);
    }
    let step = index_attr(rw, outer.step * factor);
    let unit = rw
        .ctx()
        .intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID));
    rw.modify(op, |m| {
        m.set_attr("step", step);
        m.set_attr("unrolled", unit);
    })?;
    Some(())
}

// MARK: Scalar replacement

fn accesses_of_one(rw: &Rewriter<'_, '_>, op: OpId) -> Option<Access> {
    let module = rw.module();
    let name = module.get_string(module.op(op).name);
    if !matches!(name, "affine.load" | "affine.store") {
        return None;
    }
    let store = rw.ctx().extension::<AffineStore>();
    let leading = if name == "affine.store" { 2 } else { 1 };
    let operands: Vec<ValueId> = module.op(op).operands.iter().map(|u| u.value).collect();
    let memref = *operands.get(leading - 1)?;
    let AttrValue::Dialect { payload, .. } = rw.m().attr(op, "map")?.clone() else {
        return None;
    };
    let (_, id) = payload.to_u32s();
    let map = store.map(AffineMapId::new(id as i32)).clone();
    let lins: Vec<Lin> = operands[leading..]
        .iter()
        .map(|&v| classify(rw, v, &|_| None, op, 0))
        .collect();
    let subs = map
        .results
        .iter()
        .map(|&e| {
            linear(&store, e, &lins, map.dims as usize).unwrap_or(Lin {
                free: true,
                ..Lin::default()
            })
        })
        .collect();
    Some(Access {
        op,
        memref,
        write: name == "affine.store",
        subs,
        reduction: None,
    })
}

/// Whether two accesses to one memref are certainly the same element: the same map and the same values.
fn same_element(rw: &Rewriter<'_, '_>, a: OpId, b: OpId) -> bool {
    let leading = |o: OpId| {
        if is_named(rw.module(), o, "affine.store") {
            2
        } else {
            1
        }
    };
    let ops = |o: OpId| -> Vec<ValueId> {
        rw.module()
            .op(o)
            .operands
            .iter()
            .skip(leading(o) - 1)
            .map(|u| u.value)
            .collect()
    };
    rw.m().attr(a, "map") == rw.m().attr(b, "map") && ops(a) == ops(b)
}

/// Whether two accesses are certainly different elements of a memref: one subscript is a different constant away.
fn different_elements(a: &Access, b: &Access) -> bool {
    a.subs.len() == b.subs.len()
        && a.subs.iter().zip(&b.subs).any(|(x, y)| {
            if x.free || y.free {
                return false;
            }
            let d = x.clone().add(y, -1);
            d.is_constant() && d.constant != 0
        })
}

/// A load of what was stored, or loaded, a moment ago in the same block is that value: reading again is not needed unless
/// something between may have written the place.
fn scalar_replace(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    if !is_named(rw.module(), op, "affine.load") {
        return None;
    }
    let mine = accesses_of_one(rw, op)?;
    let [result] = rw.results(op)[..] else {
        return None;
    };
    let mut at = rw.module().op(op).prev;
    while at.is_valid() {
        let name = rw.module().get_string(rw.module().op(at).name);
        let flags = rw.module().op(at).flags;
        match name {
            "affine.store" | "affine.load" => {
                let other = accesses_of_one(rw, at)?;
                let found = if name == "affine.store" {
                    rw.module().op(at).operands.first().map(|u| u.value)
                } else {
                    rw.results(at).first().copied()
                };
                if other.memref == mine.memref && same_element(rw, at, op) {
                    let value = found?;
                    if rw.module().value(value).ty != rw.module().value(result).ty {
                        return None;
                    }
                    rw.replace(op, &[value])?;
                    return Some(());
                }
                // a store that may be to the place ends the search; a load, or a store to somewhere else, does not
                if name == "affine.store"
                    && (other.memref != mine.memref || !different_elements(&other, &mine))
                {
                    return None;
                }
            }
            _ => {
                if flags.may_access_memory()
                    || flags.intersects(OpFlags::CALL | OpFlags::MAY_STORE | OpFlags::WRITES_FLAGS)
                    || !rw.module().op(at).regions.is_empty()
                {
                    return None;
                }
            }
        }
        at = rw.module().op(at).prev;
    }
    None
}

// MARK: Passes

fn pass(name: &'static str, rule: fn(&mut Rewriter<'_, '_>, OpId) -> Option<()>) -> PatternPass {
    let mut set = PatternSet::new();
    set.on("affine.for").named(name).run(rule);
    PatternPass::new(name, set).with_config(GreedyConfig {
        reseed: false,
        ..GreedyConfig::default()
    })
}

/// `affine-loop-fusion`
pub fn fusion() -> PatternPass {
    pass("affine-loop-fusion", fuse)
}

/// `affine-loop-fission`
pub fn distribution() -> PatternPass {
    pass("affine-loop-fission", fission)
}

/// `affine-loop-interchange`
pub fn permutation() -> PatternPass {
    pass("affine-loop-interchange", interchange)
}

/// `affine-loop-tile`
pub fn tiling() -> PatternPass {
    pass("affine-loop-tile", tile)
}

/// `affine-loop-register-tile`
pub fn register_tiling() -> PatternPass {
    pass("affine-loop-register-tile", register_tile::register_tile)
}

/// `affine-scalrep`
pub fn scalar_replacement() -> PatternPass {
    let mut set = PatternSet::new();
    set.on("affine.load")
        .named("affine-scalrep")
        .run(scalar_replace);
    PatternPass::new("affine-scalrep", set).with_config(GreedyConfig {
        reseed: false,
        ..GreedyConfig::default()
    })
}

/// `affine-loop-skew`
pub fn skewing() -> PatternPass {
    pass("affine-loop-skew", skew)
}

/// `affine-loop-unroll-jam`
pub fn unrolling_and_jamming() -> PatternPass {
    pass("affine-loop-unroll-jam", unroll_and_jam)
}

/// `affine-loop-unroll`
pub fn unrolling() -> PatternPass {
    pass("affine-loop-unroll", unroll)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    use crate::{
        parser::{
            pass::{PassManager, PassRegistry, Pipeline},
            passes::register_standard,
        },
        testing::convert::run,
    };

    fn after(src: &str, passes: &str) -> String {
        let mut c = run(src);
        assert!(!c.has_error, "{}", c.diagnostics);
        c.module.target = "x86_64-unknown-linux-gnu".parse().unwrap();
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut registry = PassRegistry::new();
        register_standard(&mut registry);
        let mut manager = PassManager::new();
        manager
            .set_pipeline(Pipeline::parse(passes, &registry).unwrap())
            .keep_going(true);
        let ok = manager
            .run(&c.ctx, &mut c.module, &consumer, &codes)
            .is_ok();
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text)
            .write_module(&c.ctx, &c.module)
            .expect("prints");
        assert!(ok, "{}\n{text}", capture.take());
        text
    }

    fn loops(text: &str) -> usize {
        text.matches("affine.for").count()
    }

    const CHECK: &str = "verify-structure, verify-types";

    #[test]
    fn a_loop_that_carries_values_is_printed_as_written_and_the_loop_passes_leave_it() {
        let src = "func.func @f(%x: i64) -> i64 {\n %z = arith.constant 0 : i64\n \
            %r = affine.for %i = 0 to 8 iter_args(%a = %z) -> (i64) {\n %n = arith.addi %a, %x : i64\n affine.yield %n : i64\n }\n func.return %r : i64\n}";
        for pass in ["affine-loop-unroll", "affine-loop-tile", "affine-loop-interchange", "affine-loop-fission", "affine-loop-skew"] {
            let text = after(src, &format!("{pass}, {CHECK}"));
            assert!(text.contains("affine.for %i = 0 to 8 iter_args(%a = %z) -> (i64)"), "{pass}: {text}");
        }
    }

    #[test]
    fn two_loops_over_one_range_are_fused_when_the_second_needs_nothing_from_a_later_iteration() {
        let src = |read: &str| {
            format!(
                "func.func @f(%a: memref<8xf32> {{mut}}, %b: memref<8xf32> {{mut}}, %x: f32) {{\n affine.for %i = 0 to 8 {{\n affine.store %x, %a[%i] : memref<8xf32>\n }}\n affine.for %j = 0 to 8 {{\n %v = affine.load %a[{read}] : memref<8xf32>\n affine.store %v, %b[%j] : memref<8xf32>\n }}\n func.return\n}}"
            )
        };
        // the same element: fused
        let text = after(&src("%j"), &format!("affine-loop-fusion, {CHECK}"));
        assert_eq!(loops(&text), 1, "{text}");
        // an earlier one: fused
        let text = after(&src("%j - 1"), &format!("affine-loop-fusion, {CHECK}"));
        assert_eq!(loops(&text), 1, "{text}");
        // one a later iteration writes: not
        let text = after(&src("%j + 1"), &format!("affine-loop-fusion, {CHECK}"));
        assert_eq!(loops(&text), 2, "{text}");
        // a range that differs: not
        let text = after(
            "func.func @f(%a: memref<8xf32> {mut}, %x: f32) {\n affine.for %i = 0 to 8 {\n affine.store %x, %a[%i] : memref<8xf32>\n }\n affine.for %j = 0 to 4 {\n affine.store %x, %a[%j] : memref<8xf32>\n }\n func.return\n}",
            &format!("affine-loop-fusion, {CHECK}"),
        );
        assert_eq!(loops(&text), 2, "{text}");
    }

    #[test]
    fn a_loop_with_two_independent_statements_is_split() {
        let text = after(
            "func.func @f(%a: memref<8xf32> {mut}, %b: memref<8xf32> {mut}, %x: f32, %y: f32) {\n affine.for %i = 0 to 8 {\n affine.store %x, %a[%i] : memref<8xf32>\n affine.store %y, %b[%i] : memref<8xf32>\n }\n func.return\n}",
            &format!("affine-loop-fission, {CHECK}"),
        );
        assert_eq!(loops(&text), 2, "{text}");
        // a statement that needs what a later iteration of the next one writes stays with it
        let text = after(
            "func.func @f(%a: memref<9xf32> {mut}, %b: memref<8xf32> {mut}, %w: f32) {\n affine.for %i = 0 to 8 {\n %v = affine.load %a[%i] : memref<9xf32>\n affine.store %v, %b[%i] : memref<8xf32>\n affine.store %w, %a[%i + 1] : memref<9xf32>\n }\n func.return\n}",
            &format!("affine-loop-fission, {CHECK}"),
        );
        assert_eq!(loops(&text), 1, "{text}");
        // statements that share a value stay together
        let text = after(
            "func.func @f(%a: memref<8xf32> {mut}, %b: memref<8xf32> {mut}, %x: f32) {\n affine.for %i = 0 to 8 {\n %v = arith.addf %x, %x : f32\n affine.store %v, %a[%i] : memref<8xf32>\n affine.store %v, %b[%i] : memref<8xf32>\n }\n func.return\n}",
            &format!("affine-loop-fission, {CHECK}"),
        );
        assert_eq!(loops(&text), 1, "{text}");
    }

    #[test]
    fn the_loop_that_walks_the_last_subscript_goes_innermost_when_that_is_legal() {
        let body = |write: &str, read: &str| {
            format!(
                "func.func @f(%a: memref<6x4xf32> {{mut}}, %x: f32) {{\n affine.for %i = 0 to 4 {{\n affine.for %j = 0 to 6 {{\n {read}\n affine.store %x, %a[{write}] : memref<6x4xf32>\n }}\n }}\n func.return\n}}"
            )
        };
        // %j walks the first subscript: the loops change places
        let text = after(
            &body("%j, %i", "%v = affine.load %a[%j, %i] : memref<6x4xf32>"),
            &format!("affine-loop-interchange, {CHECK}"),
        );
        let outer = text.find("affine.for %i = 0 to 6").unwrap_or(usize::MAX);
        let inner = text.find("affine.for %j = 0 to 4").unwrap_or(usize::MAX);
        assert!(outer < inner, "{text}");
        // already right: left alone
        let text = after(
            &body("%i, %j", "%v = affine.load %a[%i, %j] : memref<6x4xf32>"),
            &format!("affine-loop-interchange, {CHECK}"),
        );
        assert!(
            text.contains("affine.for %i = 0 to 4") && text.contains("affine.for %j = 0 to 6"),
            "{text}"
        );
        // a dependence that would run backwards: left alone
        let text = after(
            &body(
                "%j, %i",
                "%v = affine.load %a[%j + 1, %i - 1] : memref<6x4xf32>",
            ),
            &format!("affine-loop-interchange, {CHECK}"),
        );
        assert!(
            text.contains("affine.for %i = 0 to 4") && text.contains("affine.for %j = 0 to 6"),
            "{text}"
        );
    }

    #[test]
    fn a_big_nest_is_cut_into_tiles_with_the_end_of_the_range_kept() {
        let src = |hi: i32| {
            format!(
                "func.func @f(%a: memref<{hi}x{hi}xf32> {{mut}}, %x: f32) {{\n affine.for %i = 0 to {hi} {{\n affine.for %j = 0 to {hi} {{\n affine.store %x, %a[%i, %j] : memref<{hi}x{hi}xf32>\n }}\n }}\n func.return\n}}"
            )
        };
        // 64 is two whole tiles of 32 (a 64 byte line, half of it): an `apply` ends each tile
        let text = after(&src(64), &format!("affine-loop-tile, {CHECK}"));
        assert_eq!(loops(&text), 4, "{text}");
        assert!(
            text.contains("step 32")
                && text.contains("affine.apply")
                && !text.contains("affine.min"),
            "{text}"
        );
        // 100 is not: the last tile is cut at 100
        let text = after(&src(100), &format!("affine-loop-tile, {CHECK}"));
        assert!(text.contains("affine.min"), "{text}");
        // and it lowers, and does not tile again
        let again = after(
            &src(100),
            &format!("affine-loop-tile, affine-loop-tile, {CHECK}"),
        );
        assert_eq!(loops(&again), 4, "{again}");
        let lowered = after(
            &src(100),
            "affine-loop-tile, lower-control, verify-structure, verify-types",
        );
        assert!(!lowered.contains("affine."), "{lowered}");
        // a small one is not worth it
        let text = after(&src(16), &format!("affine-loop-tile, {CHECK}"));
        assert_eq!(loops(&text), 2, "{text}");
    }

    #[test]
    fn a_nest_with_a_dependence_that_cannot_be_reordered_is_not_tiled() {
        // A[i][j] depends on A[i - 1][j + 1]: the distance (1, -1)
        let text = after(
            "func.func @f(%a: memref<100x100xf32> {mut}) {\n affine.for %i = 1 to 100 {\n affine.for %j = 0 to 99 {\n %v = affine.load %a[%i - 1, %j + 1] : memref<100x100xf32>\n affine.store %v, %a[%i, %j] : memref<100x100xf32>\n }\n }\n func.return\n}",
            &format!("affine-loop-tile, {CHECK}"),
        );
        // the band is not cut: the loop of `i` stays outermost, with nothing around it
        assert!(
            !text.contains("step 32")
                || text.find("affine.for %i").unwrap_or(usize::MAX)
                    < text.find("step 32").unwrap_or(0),
            "{text}"
        );
    }

    #[test]
    fn an_innermost_loop_is_unrolled_by_what_divides_its_trip_count() {
        let src = |hi: i32| {
            format!(
                "func.func @f(%a: memref<{hi}x2xf32> {{mut}}, %x: f32) {{\n affine.for %i = 0 to {hi} {{\n affine.store %x, %a[%i, 0] : memref<{hi}x2xf32>\n }}\n func.return\n}}"
            )
        };
        let text = after(&src(8), &format!("affine-loop-unroll, {CHECK}"));
        assert!(
            text.contains("step 4") && text.matches("affine.store").count() == 4,
            "{text}"
        );
        let text = after(&src(9), &format!("affine-loop-unroll, {CHECK}"));
        assert!(
            text.contains("step 3") && text.matches("affine.store").count() == 3,
            "{text}"
        );
        // a prime count has no factor
        let text = after(&src(7), &format!("affine-loop-unroll, {CHECK}"));
        assert!(
            !text.contains("step") && text.matches("affine.store").count() == 1,
            "{text}"
        );
        // it lowers to the same loop, four times wider
        let lowered = after(
            &src(8),
            "affine-loop-unroll, lower-control, verify-structure, verify-types",
        );
        assert!(
            !lowered.contains("affine.") && lowered.matches("memref.store").count() == 4,
            "{lowered}"
        );
    }

    /// A matrix product of sizes no block divides, filled and summed up in the program itself: `order` is the order of its
    /// loops, `product` what is added to `%c`.
    fn product(order: &str, product: &str) -> String {
        deep_product(9, order, product)
    }

    /// [`product`] with `depth` iterations of `%k`.
    fn deep_product(depth: i32, order: &str, product: &str) -> String {
        let size = |v: char| match v {
            'i' => 13,
            'j' => 37,
            _ => depth,
        };
        let loops: String = order.chars().map(|v| format!("affine.for %{v} = 0 to {} {{\n", size(v))).collect();
        let fill = |m: &str, rows: i32, columns: i32, by: i32| {
            format!(
                "affine.for %r{m} = 0 to {rows} {{\n affine.for %s{m} = 0 to {columns} {{\n %t{m} = affine.apply #affine.map<(d0, d1) -> ((d0 * {by} + d1 * 3) mod 11)>(%r{m}, %s{m})\n %u{m} = arith.index_cast %t{m} : index to i32\n %v{m} = arith.sitofp %u{m} : i32 to f32\n %w{m} = arith.divf %v{m}, %seven : f32\n affine.store %w{m}, %{m}[%r{m}, %s{m}] : memref<{rows}x{columns}xf32>\n }}\n }}\n"
            )
        };
        format!(
            "func.func @f() -> f32 {{\n %seven = arith.constant 7.0 : f32\n %a = memref.alloc() : memref<13x{depth}xf32>\n %b = memref.alloc() : memref<{depth}x37xf32>\n %c = memref.alloc() : memref<13x37xf32>\n {}{}{}{loops} %x = affine.load %a[%i, %k] : memref<13x{depth}xf32>\n %z = affine.load %c[%i, %j] : memref<13x37xf32>\n {product}\n affine.store %s, %c[%i, %j] : memref<13x37xf32>\n }}\n }}\n }}\n %zero = arith.constant 0.0 : f32\n %sum = affine.for %p = 0 to 13 iter_args(%o = %zero) -> (f32) {{\n %line = affine.for %q = 0 to 37 iter_args(%h = %o) -> (f32) {{\n %e = affine.load %c[%p, %q] : memref<13x37xf32>\n %scale = arith.mulf %h, %seven : f32\n %part = arith.divf %scale, %seven : f32\n %more = arith.addf %part, %e : f32\n affine.yield %more : f32\n }}\n affine.yield %line : f32\n }}\n memref.dealloc %a : memref<13x{depth}xf32>\n memref.dealloc %b : memref<{depth}x37xf32>\n memref.dealloc %c : memref<13x37xf32>\n func.return %sum : f32\n}}",
            fill("a", 13, depth, 5),
            fill("b", depth, 37, 7),
            fill("c", 13, 37, 2),
        )
    }

    const PRODUCT: &str = "%y = affine.load %b[%k, %j] : memref<9x37xf32>\n %m = arith.mulf %x, %y : f32\n %s = arith.addf %z, %m : f32";

    fn in_the_vm(src: &str) -> u64 {
        let vm = crate::vm::Vm::new();
        vm.add_source(src).expect("loads");
        match vm.call("f", &[]).expect("runs") {
            crate::vm::Value::Float(x) => x.to_bits(),
            other => panic!("not a float: {other:?}"),
        }
    }

    #[test]
    fn a_product_kept_in_registers_gives_the_same_bits() {
        for order in ["ijk", "ikj", "kij", "jik"] {
            let src = product(order, PRODUCT);
            let text = after(&src, &format!("affine-loop-register-tile, {CHECK}"));
            assert!(text.contains("vector.load") && text.contains("iter_args"), "{order}: {text}");
            assert_eq!(in_the_vm(&src), in_the_vm(&text), "{order}: {text}");
            // and once is enough
            let again = after(&src, &format!("affine-loop-register-tile, affine-loop-register-tile, {CHECK}"));
            assert_eq!(loops(&again), loops(&text), "{order}: {again}");
        }
        // a value from outside the nest, and a subtraction
        let src = product(
            "ijk",
            "%y = affine.load %b[%k, %j] : memref<9x37xf32>\n %m = arith.mulf %x, %y : f32\n %d = arith.mulf %m, %seven : f32\n %s = arith.subf %z, %d : f32",
        );
        let text = after(&src, &format!("affine-loop-register-tile, {CHECK}"));
        assert!(text.contains("vector.broadcast %seven"), "{text}");
        assert_eq!(in_the_vm(&src), in_the_vm(&text), "{text}");
    }

    #[test]
    fn a_deep_product_is_gathered_in_cuts_and_gives_the_same_bits() {
        // 1100 is not a whole number of cuts on any target (the rest has blocks of its own), 4096 is
        for depth in [1100, 4096] {
            let src = deep_product(depth, "ijk", &PRODUCT.replace("9x37xf32", &format!("{depth}x37xf32")));
            let text = after(&src, &format!("affine-loop-register-tile, {CHECK}"));
            assert!(text.contains("vector.load"), "{text}");
            // MLIR takes no `min` as the bound of a loop
            assert!(!text.contains("affine.min"), "{text}");
            assert_eq!(in_the_vm(&src), in_the_vm(&text), "{depth}: {text}");
        }
    }

    #[test]
    fn a_nest_that_cannot_be_kept_in_registers_is_left() {
        let left = |src: String| {
            let text = after(&src, &format!("affine-loop-register-tile, {CHECK}"));
            assert!(!text.contains("vector."), "{text}");
        };
        // `b` jumps a row at a time along `j`
        left(product("ijk", &PRODUCT.replace("%b[%k, %j]", "%b[%j, %k]")).replace("memref<9x37xf32>", "memref<37x37xf32>"));
        // what is added reads another element of `%c`
        left(product("ijk", &PRODUCT.replace("%b[%k, %j] : memref<9x37xf32>", "%c[%k, %j] : memref<13x37xf32>")));
        // an operation that has no vector form here
        left(product("ijk", &PRODUCT.replace("arith.mulf", "arith.maximumf")));
    }

    #[test]
    fn a_loop_that_walks_memory_in_order_is_not_unrolled() {
        let src = |at: &str| {
            format!(
                "func.func @f(%a: memref<8x8xf32> {{mut}}, %b: memref<8xf32> {{mut}}) {{\n affine.for %i = 0 to 8 {{\n %x = affine.load %b[%i] : memref<8xf32>\n affine.store %x, %a[{at}] : memref<8x8xf32>\n }}\n func.return\n}}"
            )
        };
        // both walk the last subscript
        let text = after(&src("0, %i"), &format!("affine-loop-unroll, {CHECK}"));
        assert!(!text.contains("step"), "{text}");
        // the store jumps a row at a time
        let text = after(&src("%i, 0"), &format!("affine-loop-unroll, {CHECK}"));
        assert!(text.contains("step 4"), "{text}");
    }

    #[test]
    fn a_load_of_what_was_just_stored_or_loaded_is_that_value() {
        let text = after(
            "func.func @f(%a: memref<8xf32> {mut}, %b: memref<8xf32> {mut}, %x: f32) {\n affine.for %i = 0 to 8 {\n affine.store %x, %a[%i] : memref<8xf32>\n affine.store %x, %a[%i + 1] : memref<8xf32>\n %v = affine.load %a[%i] : memref<8xf32>\n %w = affine.load %a[%i] : memref<8xf32>\n %s = arith.addf %v, %w : f32\n affine.store %s, %b[%i] : memref<8xf32>\n }\n func.return\n}",
            &format!("affine-scalrep, {CHECK}"),
        );
        // the store of `a[i + 1]` is another element, so both loads are `%x`
        assert_eq!(text.matches("affine.load").count(), 0, "{text}");
        // a store that may be to the place: not
        let text = after(
            "func.func @f(%a: memref<8xf32> {mut}, %c: memref<8xf32> {mut}, %x: f32) {\n affine.for %i = 0 to 8 {\n affine.store %x, %a[%i] : memref<8xf32>\n affine.store %x, %c[%i] : memref<8xf32>\n %v = affine.load %a[%i] : memref<8xf32>\n affine.store %v, %a[%i + 2] : memref<8xf32>\n }\n func.return\n}",
            &format!("affine-scalrep, {CHECK}"),
        );
        assert_eq!(text.matches("affine.load").count(), 1, "{text}");
        // a second read of one place, with nothing written between, is the first
        let text = after(
            "func.func @f(%a: memref<8xf32> {mut}, %b: memref<8xf32> {mut}) {\n affine.for %i = 0 to 8 {\n %v = affine.load %a[%i] : memref<8xf32>\n %w = affine.load %a[%i] : memref<8xf32>\n %s = arith.addf %v, %w : f32\n affine.store %s, %b[%i] : memref<8xf32>\n }\n func.return\n}",
            &format!("affine-scalrep, {CHECK}"),
        );
        assert_eq!(text.matches("affine.load").count(), 1, "{text}");
    }

    #[test]
    fn a_short_loop_is_written_out_and_a_long_one_keeps_a_loop_for_what_is_left() {
        let src = |hi: i32| {
            format!(
                "func.func @f(%a: memref<{hi}x2xf32> {{mut}}, %x: f32) {{\n affine.for %i = 0 to {hi} {{\n affine.store %x, %a[%i, 0] : memref<{hi}x2xf32>\n }}\n func.return\n}}"
            )
        };
        let text = after(&src(3), &format!("affine-loop-unroll, {CHECK}"));
        assert!(
            loops(&text) == 0 && text.matches("affine.store").count() == 3,
            "{text}"
        );
        // 11 iterations (no factor divides them): eight in groups of four, and three after
        let text = after(&src(11), &format!("affine-loop-unroll, {CHECK}"));
        assert!(
            loops(&text) == 2
                && text.contains("step 4")
                && text.matches("affine.store").count() == 5,
            "{text}"
        );
        assert!(
            text.contains("affine.for %i = 0 to 8") && text.contains("= 8 to 11"),
            "{text}"
        );
        // and it lowers
        let lowered = after(
            &src(11),
            "affine-loop-unroll, lower-control, verify-structure, verify-types",
        );
        assert!(
            !lowered.contains("affine.") && lowered.matches("memref.store").count() == 5,
            "{lowered}"
        );
    }

    #[test]
    fn the_outer_loop_is_unrolled_and_its_copies_of_the_inner_loop_fused() {
        let src = |read: &str| {
            format!(
                "func.func @f(%a: memref<9x4xf32> {{mut}}, %b: memref<8x4xf32> {{mut}}) {{\n affine.for %i = 1 to 9 {{\n affine.for %j = 0 to 4 {{\n %v = affine.load %a[{read}] : memref<9x4xf32>\n affine.store %v, %b[%i - 1, %j] : memref<8x4xf32>\n }}\n }}\n func.return\n}}"
            )
        };
        let text = after(&src("%i, %j"), &format!("affine-loop-unroll-jam, {CHECK}"));
        // 8 outer iterations by 4: one inner loop holding the body four times
        assert!(
            loops(&text) == 2
                && text.contains("step 4")
                && text.matches("affine.store").count() == 4,
            "{text}"
        );
        // a dependence that goes one outer step on and backwards in the inner loop forbids it
        let text = after(
            "func.func @f(%a: memref<9x5xf32> {mut}) {\n affine.for %i = 1 to 9 {\n affine.for %j = 0 to 4 {\n %v = affine.load %a[%i - 1, %j + 1] : memref<9x5xf32>\n affine.store %v, %a[%i, %j] : memref<9x5xf32>\n }\n }\n func.return\n}",
            &format!("affine-loop-unroll-jam, {CHECK}"),
        );
        assert!(
            !text.contains("step 4") && text.matches("affine.store").count() == 1,
            "{text}"
        );
    }

    #[test]
    fn a_dependence_that_goes_backwards_in_the_inner_loop_is_skewed_away() {
        // A[i][j] reads A[i - 1][j + 1]: the distance (1, -1), which no tiling or interchange may take
        let src = "func.func @f(%a: memref<9x9xf32> {mut}) {\n affine.for %i = 1 to 8 {\n affine.for %j = 0 to 7 {\n %v = affine.load %a[%i - 1, %j + 1] : memref<9x9xf32>\n affine.store %v, %a[%i, %j] : memref<9x9xf32>\n }\n }\n func.return\n}";
        let text = after(src, &format!("affine-loop-skew, {CHECK}"));
        // the inner loop runs over `jj = j + i` now, and j is `jj - i` where it is read
        assert!(
            text.contains("affine.for %j = %")
                && text.contains("d0 - d1")
                && text.matches("affine.apply").count() == 3,
            "{text}"
        );
        // once is enough
        let again = after(src, &format!("affine-loop-skew, affine-loop-skew, {CHECK}"));
        assert_eq!(again.matches("affine.apply").count(), 3, "{again}");
        // and it lowers
        let lowered = after(
            src,
            "affine-loop-skew, lower-control, verify-structure, verify-types",
        );
        assert!(!lowered.contains("affine."), "{lowered}");
        // a nest that is fine as it is is not skewed
        let text = after(
            "func.func @f(%a: memref<9x9xf32> {mut}) {\n affine.for %i = 1 to 8 {\n affine.for %j = 0 to 7 {\n %v = affine.load %a[%i - 1, %j] : memref<9x9xf32>\n affine.store %v, %a[%i, %j] : memref<9x9xf32>\n }\n }\n func.return\n}",
            &format!("affine-loop-skew, {CHECK}"),
        );
        assert!(!text.contains("affine.apply"), "{text}");
    }

    #[test]
    fn a_shifted_variable_still_counts_as_the_loops_in_the_analysis() {
        // after unrolling, the copies read `%i + 1`: fusing the loop with one that follows must still see the distances
        let text = after(
            "func.func @f(%a: memref<8x2xf32> {mut}, %b: memref<8x2xf32> {mut}, %x: f32) {\n affine.for %i = 0 to 8 {\n affine.store %x, %a[%i, 0] : memref<8x2xf32>\n }\n affine.for %j = 0 to 8 {\n %v = affine.load %a[%j, 0] : memref<8x2xf32>\n affine.store %v, %b[%j, 0] : memref<8x2xf32>\n }\n func.return\n}",
            &format!("affine-loop-unroll, affine-loop-fusion, {CHECK}"),
        );
        // unrolled by 4 each (steps of 4): the headers still match, and what the copies touch is read through the shift: one loop
        assert_eq!(loops(&text), 1, "{text}");
    }

    // MARK: what the program computes does not change

    fn computed(src: &str) -> Vec<Vec<f64>> {
        let c = run(src);
        assert!(!c.has_error, "{}", c.diagnostics);
        crate::testing::affine_interp::run(&c.module, &c.ctx)
    }

    /// The memory a program ends with, before and after `passes`; the passes must have changed the text.
    fn same_after(src: &str, passes: &str) -> String {
        let before = computed(src);
        let text = after(src, &format!("{passes}, {CHECK}"));
        assert_ne!(
            text.split_whitespace().collect::<Vec<_>>(),
            src.split_whitespace().collect::<Vec<_>>(),
            "the passes changed nothing: {text}"
        );
        assert_eq!(
            before,
            computed(&text),
            "the passes {passes} changed the result of\n{text}"
        );
        text
    }

    const COPY: &str = "func.func @f(%a: memref<70x70xf32> {mut}, %b: memref<70x70xf32> {mut}, %c: memref<70x70xf32> {mut}) {\n affine.for %i = 0 to 70 {\n affine.for %j = 0 to 70 {\n %x = affine.load %a[%i, %j] : memref<70x70xf32>\n %y = affine.load %b[%j, %i] : memref<70x70xf32>\n %s = arith.addf %x, %y : f32\n affine.store %s, %c[%i, %j] : memref<70x70xf32>\n }\n }\n func.return\n}";

    #[test]
    fn tiling_unrolling_and_interchange_keep_the_result() {
        same_after(COPY, "affine-loop-tile");
        same_after(COPY, "affine-loop-unroll");
        same_after(COPY, "affine-loop-tile, affine-loop-unroll");
        same_after(COPY, "affine-loop-unroll-jam");
        same_after(
            COPY,
            "affine-loop-fusion, affine-loop-interchange, affine-loop-tile, affine-loop-unroll, affine-scalrep",
        );
        // a transposed write: the loops change places
        same_after(
            "func.func @f(%a: memref<6x5xf32> {mut}, %b: memref<5x6xf32> {mut}) {\n affine.for %i = 0 to 5 {\n affine.for %j = 0 to 6 {\n %x = affine.load %a[%j, %i] : memref<6x5xf32>\n affine.store %x, %b[%i, %j] : memref<5x6xf32>\n }\n }\n func.return\n}",
            "affine-loop-interchange",
        );
    }

    /// A matrix product into `%c`, with `flags` on its arithmetic; `other` is what is multiplied by `a[i][k]`.
    fn matmul(flags: &str, other: &str) -> String {
        format!(
            "func.func @f(%a: memref<70x70xf32> {{mut}}, %b: memref<70x70xf32> {{mut}}, %c: memref<70x70xf32> {{mut}}) {{\n affine.for %i = 0 to 70 {{\n affine.for %j = 0 to 70 {{\n affine.for %k = 0 to 70 {{\n %x = affine.load %a[%i, %k] : memref<70x70xf32>\n %y = affine.load {other} : memref<70x70xf32>\n %z = affine.load %c[%i, %j] : memref<70x70xf32>\n %p = arith.mulf %x, %y {flags} : f32\n %s = arith.addf %z, %p {flags} : f32\n affine.store %s, %c[%i, %j] : memref<70x70xf32>\n }}\n }}\n }}\n func.return\n}}"
        )
    }

    #[test]
    fn a_sum_that_may_be_reordered_lets_its_loops_be_interchanged_but_not_tiled() {
        let src = matmul("{fastmath = \"reassoc\"}", "%b[%k, %j]");
        let text = after(
            &src,
            &format!("affine-loop-interchange, affine-loop-tile, {CHECK}"),
        );
        assert_eq!(loops(&text), 3, "{text}");
        // %k and %j changed what they index: the innermost loop walks the last subscripts
        assert!(text.contains("(%i, %j) : memref") && text.contains("%a, #affine.map<(d0, d1) -> (d0, d1)>(%i, %j)"), "{text}");
        // the sums are rounded in another order, so the results are close, not equal
        for (before, after) in computed(&src).iter().zip(computed(&text)) {
            for (x, y) in before.iter().zip(after) {
                assert!((x - y).abs() <= 1e-4 * x.abs().max(1.0), "{x} {y}\n{text}");
            }
        }
    }

    #[test]
    fn a_sum_that_must_keep_its_order_or_is_read_elsewhere_is_left() {
        let left = |src: String| {
            let text = after(
                &src,
                &format!("affine-loop-interchange, affine-loop-tile, {CHECK}"),
            );
            assert_eq!(loops(&text), 3, "{text}");
            assert!(text.contains("(%i, %k) : memref") || text.contains("(%i, %k)"), "{text}");
        };
        // no `reassoc`
        left(matmul("", "%b[%k, %j]"));
        left(matmul("{fastmath = \"contract\"}", "%b[%k, %j]"));
        // what is summed reads the sums so far
        left(matmul("{fastmath = \"reassoc\"}", "%c[%k, %j]"));
    }

    #[test]
    fn unrolling_with_a_leftover_and_in_full_keeps_the_result() {
        let src = |n: i32| {
            format!(
                "func.func @f(%a: memref<{n}x2xf32> {{mut}}, %b: memref<{n}x2xf32> {{mut}}) {{\n affine.for %i = 0 to {n} {{\n %x = affine.load %b[%i, 0] : memref<{n}x2xf32>\n %y = arith.addf %x, %x : f32\n affine.store %y, %a[%i, 1] : memref<{n}x2xf32>\n }}\n func.return\n}}"
            )
        };
        for n in [3, 8, 9, 11, 13, 26] {
            same_after(&src(n), "affine-loop-unroll");
        }
    }

    #[test]
    fn fusion_and_fission_keep_the_result() {
        same_after(
            "func.func @f(%a: memref<20xf32> {mut}, %b: memref<20xf32> {mut}, %x: f32) {\n affine.for %i = 0 to 20 {\n affine.store %x, %a[%i] : memref<20xf32>\n }\n affine.for %j = 0 to 20 {\n %v = affine.load %a[%j] : memref<20xf32>\n %w = arith.mulf %v, %v : f32\n affine.store %w, %b[%j] : memref<20xf32>\n }\n func.return\n}",
            "affine-loop-fusion",
        );
        // the second reads the element before: still fine
        same_after(
            "func.func @f(%a: memref<21xf32> {mut}, %b: memref<21xf32> {mut}, %x: f32) {\n affine.for %i = 0 to 20 {\n affine.store %x, %a[%i + 1] : memref<21xf32>\n }\n affine.for %j = 0 to 20 {\n %v = affine.load %a[%j] : memref<21xf32>\n affine.store %v, %b[%j] : memref<21xf32>\n }\n func.return\n}",
            "affine-loop-fusion",
        );
        same_after(
            "func.func @f(%a: memref<20xf32> {mut}, %b: memref<20xf32> {mut}, %c: memref<20xf32> {mut}) {\n affine.for %i = 0 to 20 {\n %x = affine.load %c[%i] : memref<20xf32>\n affine.store %x, %a[%i] : memref<20xf32>\n %y = arith.addf %x, %x : f32\n affine.store %y, %b[%i] : memref<20xf32>\n }\n func.return\n}",
            "affine-loop-fission",
        );
    }

    #[test]
    fn scalar_replacement_keeps_the_result() {
        same_after(
            "func.func @f(%a: memref<10xf32> {mut}, %b: memref<10xf32> {mut}, %x: f32) {\n affine.for %i = 0 to 9 {\n affine.store %x, %a[%i] : memref<10xf32>\n affine.store %x, %a[%i + 1] : memref<10xf32>\n %v = affine.load %a[%i] : memref<10xf32>\n %w = affine.load %a[%i + 1] : memref<10xf32>\n %s = arith.addf %v, %w : f32\n affine.store %s, %b[%i] : memref<10xf32>\n }\n func.return\n}",
            "affine-scalrep",
        );
    }

    #[test]
    fn skewing_keeps_the_result() {
        // A[i][j] = A[i - 1][j + 1] + 1: a dependence of (1, -1)
        same_after(
            "func.func @f(%a: memref<12x12xf32> {mut}, %one: f32) {\n affine.for %i = 1 to 11 {\n affine.for %j = 0 to 10 {\n %v = affine.load %a[%i - 1, %j + 1] : memref<12x12xf32>\n %w = arith.addf %v, %one : f32\n affine.store %w, %a[%i, %j] : memref<12x12xf32>\n }\n }\n func.return\n}",
            "affine-loop-skew",
        );
    }

    #[test]
    fn the_interpreter_sees_a_difference() {
        let a = computed(
            "func.func @f(%a: memref<4xf32> {mut}, %x: f32) {\n affine.for %i = 0 to 4 {\n affine.store %x, %a[%i] : memref<4xf32>\n }\n func.return\n}",
        );
        let b = computed(
            "func.func @f(%a: memref<4xf32> {mut}, %x: f32) {\n affine.for %i = 0 to 3 {\n affine.store %x, %a[%i] : memref<4xf32>\n }\n func.return\n}",
        );
        assert_ne!(a, b);
    }

    #[test]
    fn a_skewed_nest_is_tiled_over_the_box_that_holds_it() {
        // A[i][j] = A[i - 1][j + 1] + 1, big enough for tiles: skewed, then cut
        let src = "func.func @f(%a: memref<80x80xf32> {mut}, %one: f32) {\n affine.for %i = 1 to 79 {\n affine.for %j = 0 to 70 {\n %v = affine.load %a[%i - 1, %j + 1] : memref<80x80xf32>\n %w = arith.addf %v, %one : f32\n affine.store %w, %a[%i, %j] : memref<80x80xf32>\n }\n }\n func.return\n}";
        let text = same_after(src, "affine-loop-skew, affine-loop-tile");
        // two tile loops outside, the nest inside, the inner range cut by max and min
        assert!(
            loops(&text) == 4
                && text.contains("affine.max")
                && text.contains("affine.min")
                && text.contains("step 32"),
            "{text}"
        );
        // and it lowers
        let lowered = after(
            src,
            "affine-loop-skew, affine-loop-tile, lower-control, verify-structure, verify-types",
        );
        assert!(!lowered.contains("affine."), "{lowered}");
    }

    #[test]
    fn gcd_dependence_test_fuses_disjoint_even_odd_strided_loops() {
        let gcd_src = "func.func @interleaved(%a: memref<16xf32> {mut}, %x: f32) {\n \
            affine.for %i = 0 to 8 {\n \
              %r = affine.load %a[%i * 2] : memref<16xf32>\n \
              %s = arith.addf %r, %x : f32\n \
              affine.store %s, %a[%i * 2] : memref<16xf32>\n \
            }\n \
            affine.for %j = 0 to 8 {\n \
              %im = affine.load %a[%j * 2 + 1] : memref<16xf32>\n \
              %t = arith.mulf %im, %x : f32\n \
              affine.store %t, %a[%j * 2 + 1] : memref<16xf32>\n \
            }\n \
            func.return\n}";
        let gcd_fused = after(gcd_src, "affine-loop-fusion, verify-structure, verify-types");
        assert_eq!(
            loops(&gcd_fused),
            1,
            "GCD test should prove a[2*i] and a[2*j+1] disjoint and fuse loops:\n{gcd_fused}"
        );
    }
}
