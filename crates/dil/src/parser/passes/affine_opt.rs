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
    dialects::affine::{AffineBinOp, AffineExpr, AffineExprId, AffineMapId, AffineStore},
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
    if !is_named(rw.module(), op, "affine.for") {
        return None;
    }
    let region = *rw.module().op(op).regions.first()?;
    let body = *rw.module().region(region).blocks.first()?;
    let iv = *rw.module().block(body).args.first()?;
    let operands: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
    let mut from_operands = operands.into_iter();
    let mut bound = |key: &str| -> Option<Bound> {
        match rw.m().attr(op, key) {
            Some(_) => rw.m().int_attr(op, key).and_then(|n| n.to_i64()).map(Bound::Const),
            None => from_operands.next().map(Bound::Value),
        }
    };
    let (lower, upper) = (bound("lower_bound")?, bound("upper_bound")?);
    let step = rw.m().int_attr(op, "step").and_then(|n| n.to_i64())?;
    Some(Loop { op, iv, lower, upper, step, body })
}

/// The number of iterations, when both bounds are constants.
fn trips(l: &Loop) -> Option<i64> {
    match (l.lower, l.upper) {
        (Bound::Const(a), Bound::Const(b)) if l.step > 0 => Some(((b - a) + l.step - 1).div_euclid(l.step).max(0)),
        _ => None,
    }
}

/// The ops of a loop body but its terminator.
fn body_ops(rw: &Rewriter<'_, '_>, l: &Loop) -> Vec<OpId> {
    let all: Vec<OpId> = rw.module().block_ops(l.body).collect();
    all.into_iter().filter(|&o| !is_named(rw.module(), o, "affine.yield")).collect()
}

fn terminator_of(rw: &Rewriter<'_, '_>, l: &Loop) -> Option<OpId> {
    rw.module().block_ops(l.body).filter(|&o| is_named(rw.module(), o, "affine.yield")).last()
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
        Lin { constant: c, ..Lin::default() }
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
}

/// The expression `id` of a map over `operands` (dimensions, then symbols) as a [`Lin`]: `None` when it is not linear.
fn linear(store: &AffineStore, id: AffineExprId, operands: &[Lin], dims: usize) -> Option<Lin> {
    Some(match store.expr(id).clone() {
        AffineExpr::Const(c) => Lin::constant(c),
        AffineExpr::Dim(i) => operands.get(i as usize)?.clone(),
        AffineExpr::Symbol(i) => operands.get(dims + i as usize)?.clone(),
        AffineExpr::Binary { op, lhs, rhs } => {
            let (l, r) = (linear(store, lhs, operands, dims)?, linear(store, rhs, operands, dims)?);
            match op {
                AffineBinOp::Add => l.add(&r, 1),
                AffineBinOp::Mul if l.is_constant() => r.scale(l.constant),
                AffineBinOp::Mul if r.is_constant() => l.scale(r.constant),
                _ if l.is_constant() && r.is_constant() && r.constant > 0 => Lin::constant(match op {
                    AffineBinOp::FloorDiv => l.constant.div_euclid(r.constant),
                    AffineBinOp::CeilDiv => -((-l.constant).div_euclid(r.constant)),
                    _ => l.constant.rem_euclid(r.constant),
                }),
                _ => return None,
            }
        }
    })
}

/// How a value in a subscript counts: the position of the loop in the nest it is the variable of, a value that is the same in
/// every iteration of the nest, or something computed inside it.
fn classify(module: &Module, v: ValueId, nest: &dyn Fn(ValueId) -> Option<usize>, outermost: OpId) -> Lin {
    if let Some(k) = nest(v) {
        return Lin { nest: BTreeMap::from([(k, 1)]), ..Lin::default() };
    }
    if defined_inside(module, v, outermost) {
        return Lin { free: true, ..Lin::default() };
    }
    Lin { symbols: BTreeMap::from([(ArenaKey::index(v) as u32, 1)]), ..Lin::default() }
}

/// The memory accesses under `root`, or `None` when something there touches memory in a way that is not an affine access.
fn accesses(rw: &Rewriter<'_, '_>, root: OpId, nest: &dyn Fn(ValueId) -> Option<usize>, outermost: OpId) -> Option<Vec<Access>> {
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
        if !access && (flags.may_access_memory() || flags.intersects(OpFlags::CALL | OpFlags::MAY_STORE | OpFlags::WRITES_FLAGS)) {
            return None;
        }
        if !access {
            continue;
        }
        let leading = if name == "affine.store" { 2 } else { 1 };
        let operands: Vec<ValueId> = module.op(op).operands.iter().map(|u| u.value).collect();
        let memref = *operands.get(leading - 1)?;
        let AttrValue::Dialect { payload, .. } = rw.m().attr(op, "map")?.clone() else { return None };
        let (_, id) = payload.to_u32s();
        let map = store.map(AffineMapId::new(id as i32)).clone();
        let lins: Vec<Lin> = operands[leading..].iter().map(|&v| classify(module, v, nest, outermost)).collect();
        let subs = map
            .results
            .iter()
            .map(|&e| linear(&store, e, &lins, map.dims as usize).unwrap_or(Lin { free: true, ..Lin::default() }))
            .collect();
        out.push(Access { op, memref, write: name == "affine.store", subs });
    }
    Some(out)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Comp {
    Exact(i64),
    Any,
}

/// The distance of each of the `n` loops of the nest from an iteration of `a` to one of `b` that touch one place, or `None`
/// when they never touch one. `trips` bounds the distances that can be.
fn distance(a: &Access, b: &Access, n: usize, trips: &[Option<i64>]) -> Option<Vec<Comp>> {
    let mut fixed: Vec<Option<i64>> = vec![None; n];
    for (la, lb) in a.subs.iter().zip(&b.subs) {
        // a value computed in the body, or symbols that differ: nothing is learnt
        if la.free || lb.free || la.symbols != lb.symbols {
            continue;
        }
        let involved: Vec<usize> = la.nest.keys().chain(lb.nest.keys()).copied().collect::<AHashSet<_>>().into_iter().collect();
        match involved[..] {
            [] => {
                if la.constant != lb.constant {
                    return None;
                }
            }
            [k] => {
                let (ca, cb) = (la.nest.get(&k).copied().unwrap_or(0), lb.nest.get(&k).copied().unwrap_or(0));
                if ca == cb && ca != 0 {
                    let diff = la.constant - lb.constant;
                    if diff % ca != 0 {
                        return None;
                    }
                    let d = diff / ca;
                    if trips.get(k).copied().flatten().is_some_and(|t| d.abs() >= t) {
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
    Some(fixed.into_iter().map(|f| f.map_or(Comp::Any, Comp::Exact)).collect())
}

/// `v` the way it points from the iteration that comes first to the one that comes later: the first distance that is not
/// zero is made positive.
fn oriented(v: Vec<Comp>) -> Vec<Comp> {
    for c in &v {
        match c {
            Comp::Exact(0) => continue,
            Comp::Exact(d) if *d < 0 => return v.into_iter().map(|c| if let Comp::Exact(d) = c { Comp::Exact(-d) } else { c }).collect(),
            _ => return v,
        }
    }
    v
}

/// The dependences among the accesses of a nest of `n` loops: a vector for each pair, at least one of which writes.
fn dependences(all: &[Access], n: usize, trips: &[Option<i64>]) -> Vec<Vec<Comp>> {
    let mut out = Vec::new();
    for (i, a) in all.iter().enumerate() {
        for b in &all[i..] {
            if a.memref != b.memref || !(a.write || b.write) {
                continue;
            }
            if let Some(v) = distance(a, b, n, trips) {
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
    deps.iter().all(|v| v.iter().all(|c| matches!(c, Comp::Exact(d) if *d >= 0)))
}

// MARK: Making loops

fn index_attr(rw: &mut Rewriter<'_, '_>, n: i64) -> AttrId {
    let index = rw.ctx().intern_type(Type::Index);
    let id = rw.module().intern_int(i128::from(n));
    let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
    rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: index, span: TokenSpanIndex::INVALID })
}

/// A new loop before `anchor` with the bounds and step of `like`, empty but for its terminator. Returns the loop and its
/// variable.
fn new_loop(rw: &mut Rewriter<'_, '_>, anchor: OpId, lower: Bound, upper: Bound, step: i64, markers: &[&'static str]) -> (OpId, ValueId, OpId) {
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
    let unit = rw.ctx().intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID));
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
        let operands: Vec<ValueId> = rw.module().op(u).operands.iter().map(|x| if x.value == from { to } else { x.value }).collect();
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
            match distance(x, y, 1, &trip) {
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
    let consts: Vec<OpId> = body_ops(rw, &l).into_iter().filter(|&o| rw.module().op(o).flags.contains(OpFlags::IS_CONST) && rw.module().op(o).regions.is_empty()).collect();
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
    let mut parent: Vec<usize> = (0..stmts.len()).collect();
    fn find(parent: &mut Vec<usize>, x: usize) -> usize {
        if parent[x] != x {
            let r = find(parent, parent[x]);
            parent[x] = r;
        }
        parent[x]
    }
    for (i, &s) in stmts.iter().enumerate() {
        let results: Vec<ValueId> = std::iter::once(s).chain(ops_under(rw.module(), s)).flat_map(|o| rw.results(o).to_vec()).collect();
        for r in results {
            for user in rw.user_ops(r) {
                if let Some(j) = stmts.iter().position(|&t| inside_op(rw.module(), user, t)) {
                    let (x, y) = (find(&mut parent, i), find(&mut parent, j));
                    parent[x.max(y)] = x.min(y);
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
        let root = find(&mut parent, i);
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
        for x in all.iter().filter(|a| owner(a).is_some_and(|o| later.contains(&o))) {
            for y in all.iter().filter(|a| owner(a).is_some_and(|o| earlier.contains(&o))) {
                if x.memref != y.memref || !(x.write || y.write) {
                    continue;
                }
                // from an iteration of the later statement to an iteration of the earlier one that is after it
                if let Some(v) = distance(x, y, 1, &trip) {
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
    let [_, inner] = nest[..2.min(nest.len())] else { return None };
    if nest.len() < 2 || !matches!(outer.lower, Bound::Const(_)) || !matches!(outer.upper, Bound::Const(_)) || !matches!(inner.lower, Bound::Const(_)) || !matches!(inner.upper, Bound::Const(_)) {
        return None;
    }
    // only the innermost pair: what is further in is not touched
    if nest.len() != 2 && read_loop(rw, body_ops(rw, &inner).first().copied().unwrap_or(op)).is_some() {
        return None;
    }
    let (ivo, ivi) = (outer.iv, inner.iv);
    let nest_of = move |v: ValueId| if v == ivo { Some(0) } else if v == ivi { Some(1) } else { None };
    let all = accesses(rw, op, &nest_of, op)?;
    if all.is_empty() {
        return None;
    }
    // the inner loop is the one that should walk the last subscript
    if stride_score(&all, 1) >= stride_score(&all, 0) {
        return None;
    }
    let deps = dependences(&all, 2, &[trips(&outer), trips(&inner)]);
    if !forward_after(&deps, &[1, 0]) {
        return None;
    }
    // swap the ranges, and swap what the variables mean
    let keys = ["lower_bound", "upper_bound", "step"];
    let read = |rw: &Rewriter<'_, '_>, o: OpId| -> Vec<Option<AttrValue>> { keys.iter().map(|k| rw.m().attr(o, k).cloned()).collect() };
    let (a, b) = (read(rw, outer.op), read(rw, inner.op));
    for (target, values) in [(outer.op, b), (inner.op, a)] {
        let ids: Vec<Option<AttrId>> = values.into_iter().map(|v| v.map(|v| rw.ctx().intern_attr(v))).collect();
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
        let operands: Vec<ValueId> = rw.module().op(u).operands.iter().map(|x| if x.value == ivo { ivi } else if x.value == ivi { ivo } else { x.value }).collect();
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
    let nest = perfect_nest(rw, &outer);
    let size = tile_size(rw, nest.len());
    let ok = |l: &Loop| matches!((l.lower, l.upper), (Bound::Const(_), Bound::Const(_))) && l.step == 1 && !marked(rw, l.op, "tiled");
    if !nest.iter().all(ok) {
        return None;
    }
    let tiled: Vec<usize> = (0..nest.len()).filter(|&k| trips(&nest[k]).is_some_and(|t| t > size)).collect();
    if tiled.is_empty() {
        return None;
    }
    let ivs: Vec<ValueId> = nest.iter().map(|l| l.iv).collect();
    let nest_of = move |v: ValueId| ivs.iter().position(|&x| x == v);
    let all = accesses(rw, op, &nest_of, op)?;
    let trip_counts: Vec<Option<i64>> = nest.iter().map(trips).collect();
    if !permutable(&dependences(&all, nest.len(), &trip_counts)) {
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
        let (Bound::Const(lo), Bound::Const(hi)) = (nest[k].lower, nest[k].upper) else { return None };
        let (t_op, t_iv, end) = new_loop(rw, anchor, Bound::Const(lo), Bound::Const(hi), size, &["tiled"]);
        tile_ivs.push((k, t_iv));
        anchor = end;
        innermost_end = Some(end);
        let _ = t_op;
    }
    let end = innermost_end?;
    // what each point loop runs to: the end of its tile, or the end of the range when that is nearer
    for &(k, t_iv) in &tile_ivs {
        let Bound::Const(hi) = nest[k].upper else { return None };
        let Bound::Const(lo) = nest[k].lower else { return None };
        let upper = if (hi - lo) % size == 0 {
            let map = store.make_map(1, 0, [store.add(store.dim(0), store.constant(size)).ok()?]).ok()?;
            let attr = rw.ctx().intern_attr(AttrValue::Dialect {
                name: rw.module().intern_ident("#affine.map"),
                id: dialect,
                body: AttrId::INVALID,
                payload: crate::parser::ir::dialect::ids::DialectPayload::from_u32s(crate::parser::dialects::affine::MAP_KIND, dark_lang_common::index::Index::value(&map) as u32),
            });
            let made = rw.create_before(end, OpSpec::new("affine.apply").operand(t_iv).result(index).attr("map", attr));
            rw.results(made)[0]
        } else {
            let map = store.make_map(1, 0, [store.add(store.dim(0), store.constant(size)).ok()?, store.constant(hi)]).ok()?;
            let attr = rw.ctx().intern_attr(AttrValue::Dialect {
                name: rw.module().intern_ident("#affine.map"),
                id: dialect,
                body: AttrId::INVALID,
                payload: crate::parser::ir::dialect::ids::DialectPayload::from_u32s(crate::parser::dialects::affine::MAP_KIND, dark_lang_common::index::Index::value(&map) as u32),
            });
            let made = rw.create_before(end, OpSpec::new("affine.min").operand(t_iv).result(index).attr("map", attr));
            rw.results(made)[0]
        };
        let unit = rw.ctx().intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID));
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

// MARK: Unrolling

/// An innermost loop of constant bounds is unrolled by the largest of 2, 3 or 4 that divides its trip count: the body is
/// there that many times, each for its own value of the variable.
fn unroll(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let l = read_loop(rw, op)?;
    if marked(rw, op, "unrolled") {
        return None;
    }
    let trip = trips(&l)?;
    let body = body_ops(rw, &l);
    if body.is_empty() || body.iter().any(|&o| !rw.module().op(o).regions.is_empty()) || body.len() > 24 {
        return None;
    }
    let factor = [4i64, 3, 2].into_iter().find(|f| trip % f == 0 && trip / f >= 1)?;
    if trip / factor < 1 || factor < 2 {
        return None;
    }
    let end = terminator_of(rw, &l)?;
    let index = rw.ctx().intern_type(Type::Index);
    let store = rw.ctx().extension::<AffineStore>();
    let dialect = rw.module().op(op).dialect;
    // copy k reads the variable as `iv + k * step`
    for k in 1..factor {
        let shifted = {
            let map = store.make_map(1, 0, [store.add(store.dim(0), store.constant(k * l.step)).ok()?]).ok()?;
            let attr = rw.ctx().intern_attr(AttrValue::Dialect {
                name: rw.module().intern_ident("#affine.map"),
                id: dialect,
                body: AttrId::INVALID,
                payload: crate::parser::ir::dialect::ids::DialectPayload::from_u32s(crate::parser::dialects::affine::MAP_KIND, dark_lang_common::index::Index::value(&map) as u32),
            });
            let made = rw.create_before(end, OpSpec::new("affine.apply").operand(l.iv).result(index).attr("map", attr));
            rw.results(made)[0]
        };
        let mut renamed: AHashMap<ValueId, ValueId> = AHashMap::new();
        renamed.insert(l.iv, shifted);
        for &o in &body {
            let operands: Vec<ValueId> = rw.module().op(o).operands.iter().map(|u| renamed.get(&u.value).copied().unwrap_or(u.value)).collect();
            let result_types: Vec<crate::parser::ir::ids::TypeId> = rw.results(o).iter().map(|&r| rw.module().value(r).ty).collect();
            let attrs: Vec<(String, AttrId)> = match rw.ctx().get_attr(rw.module().op(o).attrs) {
                Some(AttrValue::Dict(items, _)) => items.iter().map(|(key, v)| (rw.module().get_string(*key).to_owned(), *v)).collect(),
                _ => Vec::new(),
            };
            let name = rw.module().get_string(rw.module().op(o).name);
            let mut spec = OpSpec::new(name).operands(&operands);
            for ty in &result_types {
                spec = spec.result(*ty);
            }
            for (key, v) in &attrs {
                // the keys live as long as the module: leak-free by interning the name once as a static
                let key: &'static str = rw.module().get_string(rw.module().intern_string(key));
                spec = spec.attr(key, *v);
            }
            let made = rw.create_before(end, spec);
            let old = rw.results(o);
            let new = rw.results(made);
            for (a, b) in old.iter().zip(new.iter()) {
                renamed.insert(*a, *b);
            }
        }
    }
    let step = index_attr(rw, l.step * factor);
    let unit = rw.ctx().intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID));
    rw.modify(op, |m| {
        m.set_attr("step", step);
        m.set_attr("unrolled", unit);
    })?;
    Some(())
}

// MARK: Passes

fn pass(name: &'static str, rule: fn(&mut Rewriter<'_, '_>, OpId) -> Option<()>) -> PatternPass {
    let mut set = PatternSet::new();
    set.on("affine.for").named(name).run(rule);
    PatternPass::new(name, set).with_config(GreedyConfig { reseed: false, ..GreedyConfig::default() })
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
        manager.set_pipeline(Pipeline::parse(passes, &registry).unwrap()).keep_going(true);
        let ok = manager.run(&c.ctx, &mut c.module, &consumer, &codes).is_ok();
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text).write_module(&c.ctx, &c.module).expect("prints");
        assert!(ok, "{}\n{text}", capture.take());
        text
    }

    fn loops(text: &str) -> usize {
        text.matches("affine.for").count()
    }

    const CHECK: &str = "verify-structure, verify-types";

    #[test]
    fn two_loops_over_one_range_are_fused_when_the_second_needs_nothing_from_a_later_iteration() {
        let src = |read: &str| {
            format!("func.func @f(%a: memref<8xf32> {{mut}}, %b: memref<8xf32> {{mut}}, %x: f32) {{\n affine.for %i = 0 to 8 {{\n affine.store %x, %a[%i] : memref<8xf32>\n }}\n affine.for %j = 0 to 8 {{\n %v = affine.load %a[{read}] : memref<8xf32>\n affine.store %v, %b[%j] : memref<8xf32>\n }}\n func.return\n}}")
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
        let text = after("func.func @f(%a: memref<8xf32> {mut}, %x: f32) {\n affine.for %i = 0 to 8 {\n affine.store %x, %a[%i] : memref<8xf32>\n }\n affine.for %j = 0 to 4 {\n affine.store %x, %a[%j] : memref<8xf32>\n }\n func.return\n}", &format!("affine-loop-fusion, {CHECK}"));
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
            format!("func.func @f(%a: memref<6x4xf32> {{mut}}, %x: f32) {{\n affine.for %i = 0 to 4 {{\n affine.for %j = 0 to 6 {{\n {read}\n affine.store %x, %a[{write}] : memref<6x4xf32>\n }}\n }}\n func.return\n}}")
        };
        // %j walks the first subscript: the loops change places
        let text = after(&body("%j, %i", "%v = affine.load %a[%j, %i] : memref<6x4xf32>"), &format!("affine-loop-interchange, {CHECK}"));
        let outer = text.find("affine.for %i = 0 to 6").unwrap_or(usize::MAX);
        let inner = text.find("affine.for %j = 0 to 4").unwrap_or(usize::MAX);
        assert!(outer < inner, "{text}");
        // already right: left alone
        let text = after(&body("%i, %j", "%v = affine.load %a[%i, %j] : memref<6x4xf32>"), &format!("affine-loop-interchange, {CHECK}"));
        assert!(text.contains("affine.for %i = 0 to 4") && text.contains("affine.for %j = 0 to 6"), "{text}");
        // a dependence that would run backwards: left alone
        let text = after(&body("%j, %i", "%v = affine.load %a[%j + 1, %i - 1] : memref<6x4xf32>"), &format!("affine-loop-interchange, {CHECK}"));
        assert!(text.contains("affine.for %i = 0 to 4") && text.contains("affine.for %j = 0 to 6"), "{text}");
    }

    #[test]
    fn a_big_nest_is_cut_into_tiles_with_the_end_of_the_range_kept() {
        let src = |hi: i32| format!("func.func @f(%a: memref<{hi}x{hi}xf32> {{mut}}, %x: f32) {{\n affine.for %i = 0 to {hi} {{\n affine.for %j = 0 to {hi} {{\n affine.store %x, %a[%i, %j] : memref<{hi}x{hi}xf32>\n }}\n }}\n func.return\n}}");
        // 64 is two whole tiles of 32 (a 64 byte line, half of it): an `apply` ends each tile
        let text = after(&src(64), &format!("affine-loop-tile, {CHECK}"));
        assert_eq!(loops(&text), 4, "{text}");
        assert!(text.contains("step 32") && text.contains("affine.apply") && !text.contains("affine.min"), "{text}");
        // 100 is not: the last tile is cut at 100
        let text = after(&src(100), &format!("affine-loop-tile, {CHECK}"));
        assert!(text.contains("affine.min"), "{text}");
        // and it lowers, and does not tile again
        let again = after(&src(100), &format!("affine-loop-tile, affine-loop-tile, {CHECK}"));
        assert_eq!(loops(&again), 4, "{again}");
        let lowered = after(&src(100), "affine-loop-tile, lower-control, verify-structure, verify-types");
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
        assert!(!text.contains("step 32") || text.find("affine.for %i").unwrap_or(usize::MAX) < text.find("step 32").unwrap_or(0), "{text}");
    }

    #[test]
    fn an_innermost_loop_is_unrolled_by_what_divides_its_trip_count() {
        let src = |hi: i32| format!("func.func @f(%a: memref<{hi}xf32> {{mut}}, %x: f32) {{\n affine.for %i = 0 to {hi} {{\n affine.store %x, %a[%i] : memref<{hi}xf32>\n }}\n func.return\n}}");
        let text = after(&src(8), &format!("affine-loop-unroll, {CHECK}"));
        assert!(text.contains("step 4") && text.matches("affine.store").count() == 4, "{text}");
        let text = after(&src(9), &format!("affine-loop-unroll, {CHECK}"));
        assert!(text.contains("step 3") && text.matches("affine.store").count() == 3, "{text}");
        // a prime count has no factor
        let text = after(&src(7), &format!("affine-loop-unroll, {CHECK}"));
        assert!(!text.contains("step") && text.matches("affine.store").count() == 1, "{text}");
        // it lowers to the same loop, four times wider
        let lowered = after(&src(8), "affine-loop-unroll, lower-control, verify-structure, verify-types");
        assert!(!lowered.contains("affine.") && lowered.matches("memref.store").count() == 4, "{lowered}");
    }
}
