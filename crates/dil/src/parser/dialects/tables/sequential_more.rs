//! The rest of `omp` on one thread: cancellation, scans, `ordered`, iterators, interop, and the loop transformations of the canonical loops.
//!
//! * `omp.cancel T [if(%c)]` ends the innermost enclosing construct of type `T` (`parallel`, `sections`, `taskgroup`, `loop`) when the condition holds: what follows it in
//!   the construct does not run. For `sections` and `loop` the construct is many units (a section, an iteration): a flag is set, the rest of the unit is skipped and so
//!   is every later unit. A cancel is found where the construct's own body holds it, also inside `single`, `master`, `masked`, `critical`, `scope` and `ordered`
//!   regions, which are run in place. `omp.cancellation_point T` skips what follows when the flag is set (a construct that runs once never has it set).
//! * `omp.scan` separates the input phase from the scan phase of a loop with an `inscan` reduction. One thread runs the iterations in order and the reduction copy keeps
//!   its value from one to the next, so the scan phase already sees the prefix: the op does nothing.
//! * `omp.ordered` (the doacross `depend(source)` and `depend(sink: …)`) and `omp.ordered.region` order iterations: they are run in order, so a sink dependence is always met
//!   and the region is run in place.
//! * `omp.iterator` runs its body for every point of its ranges (an empty range, none) and its result is the number of points. Whatever takes a list handle (`depend`,
//!   `affinity`, `map`) has nothing to schedule or map here.
//! * `omp.interop.init`, `use`, `destroy` have no foreign runtime to talk to: they do nothing, and the interop variable is left as it is.
//! * `omp.new_cli` makes a name for a canonical loop; `omp.canonical_loop(%cli) %iv : T in range(%tc)` is a loop of `%tc` iterations (`scf.for` from 0 by 1). A loop whose
//!   `%cli` a transformation is to consume stays until it has: `omp.tile` (grid loops over the tiles, then intratile loops, the body seeing `grid * size + intratile`),
//!   `omp.fuse` (one loop of as many iterations as the longest, each body run while the iteration is inside its own loop), `omp.reverse` (the iterations backwards),
//!   `omp.interchange permutation(…)` (the loops of a perfect nest in the order the 1-based permutation says) and `omp.stripe sizes(…)` (an outer loop over the offsets
//!   `0 .. size` of a stripe and an inner loop over `offset, offset + size, …`), then `omp.unroll_full`, `unroll_partial`, `unroll_heuristic` (unrolling changes no
//!   result: the loop is run as it is). `interchange`, `reverse` and `stripe` follow OpenMP 6.0; the page of the dialect this was built from lists `tile`, `fuse` and the
//!   unrolls only, so the textual form of those three is `omp.interchange (%g…) <- (%a…) permutation(…)`, `omp.reverse (%g) <- (%a)` and `omp.stripe (%g…) <- (%a…) sizes(…)`.
//!   A canonical loop nest that is transformed is perfect (the inner loop is all the body of the outer one) and its trip counts are defined outside of it.

use crate::{
    lexer::tokens::IrTokenKind::{self, *},
    parser::{
        convert::dialect::{ConvertResult, OpConv},
        cst::{dialect::CstParserResult, node::NodeKind, parser::Parser},
        ir::{
            attr::AttrValue,
            ids::{BlockId, OpId, TypeId, ValueId},
            loc::TokenSpanIndex,
            types::Type,
        },
        rewrite::{OpSpec, PatternSet, Rewriter},
    },
};

use super::{
    sequential::{clause_list, collect_clauses_with},
    sequential_data::{self, int_constant, load_value, store_value},
};

pub(super) const TRANSFORMS: &[&str] = &["omp.tile", "omp.fuse", "omp.interchange", "omp.reverse", "omp.stripe", "omp.unroll_full", "omp.unroll_heuristic", "omp.unroll_partial"];
/// Ops that are clauses and nothing else here.
const CLAUSE_OPS: &[&str] = &["omp.cancel", "omp.cancellation_point", "omp.scan", "omp.ordered"];
const INTEROP: &[&str] = &["omp.interop.init", "omp.interop.use", "omp.interop.destroy"];

pub(super) fn types(name: &str, params: &[TypeId], _text: &str) -> Option<crate::parser::ir::dialect::dialect::Builtin> {
    use crate::parser::ir::dialect::dialect::Builtin;
    let _ = params;
    match name {
        // a canonical loop is a name for the lowering: it takes no space
        "omp.cli" => Some(Builtin::New(Type::Token)),
        // a list handle is how many values the list holds
        "omp.iterated" => Some(Builtin::New(Type::Index)),
        _ => None,
    }
}

// MARK: Syntax

pub(super) fn parse(p: &mut Parser, name: &str) -> Option<CstParserResult> {
    match name {
        "omp.new_cli" => {
            if p.at(Colon) {
                p.colon_type();
            }
            p.opt_attr_dict();
        }
        // `omp.canonical_loop [(%cli)] %iv : i32 in range(%tc) { … }`
        "omp.canonical_loop" => {
            if p.at(LParen) {
                p.operands_in(LParen, RParen);
            }
            p.value_def();
            if p.at(Colon) {
                p.colon_type();
            }
            p.expect_kw("in");
            p.expect_kw("range");
            p.operands_in(LParen, RParen);
            p.region();
            p.opt_attr_dict();
        }
        n if TRANSFORMS.contains(&n) => {
            // `[(%generatees) <-] (%applyees)`
            let arrow = |p: &Parser| p.at(LAngle) && p.nth_at(1, Minus);
            if p.at(LParen) {
                let list = p.start();
                p.operands_in(LParen, RParen);
                if arrow(p) {
                    p.bump_any();
                    p.bump_any();
                }
                list.complete(p, NodeKind::Field);
            }
            if arrow(p) {
                p.bump_any();
                p.bump_any();
            }
            if p.at(LParen) {
                let list = p.start();
                p.operands_in(LParen, RParen);
                list.complete(p, NodeKind::Field);
            }
            while p.at(Identifier) && p.nth_at(1, LParen) {
                super::sequential::clause(p, true);
            }
            p.opt_result_types();
            p.opt_attr_dict();
        }
        n if CLAUSE_OPS.contains(&n) => clause_list(p),
        n if INTEROP.contains(&n) => {
            p.value_use();
            if p.at(Colon) {
                p.colon_type();
            }
            clause_list(p);
        }
        // `omp.iterator(%i: i32, %j: i32) = (%lb to %ub step %st, …) [inclusive] { … } -> !omp.iterated<T>`
        "omp.iterator" => {
            let names = p.start();
            p.bump_any();
            p.delimited(RParen, Some(Comma), |p| {
                p.value_def();
                if p.eat(Colon) {
                    p.ty();
                }
            });
            names.complete(p, NodeKind::ParamList);
            p.expect(Eq);
            if p.expect(LParen) {
                p.delimited(RParen, Some(Comma), |p| {
                    let item = p.start();
                    p.value_use();
                    p.expect_kw("to");
                    p.value_use();
                    p.expect_kw("step");
                    p.value_use();
                    item.complete(p, NodeKind::ParamItem);
                });
            }
            p.opt_keyword("inclusive");
            p.region();
            if p.eat(Arrow) {
                p.ty();
            }
            p.opt_attr_dict();
        }
        _ => return None,
    }
    Some(CstParserResult::Success)
}

fn is_type_node(kind: NodeKind) -> bool {
    matches!(kind, NodeKind::BuiltinType | NodeKind::Type | NodeKind::TypeRef | NodeKind::FuncType)
}

fn names_of(cx: &mut OpConv<'_, '_>, list: crate::parser::cst::NodeId) -> Vec<(String, Option<TypeId>)> {
    // the names and the types written after them: `(%i: i32, %j)`
    let mut out: Vec<(String, Option<TypeId>)> = Vec::new();
    for n in cx.children(list) {
        if cx.kind(n) == NodeKind::ValueDef {
            let name: String = cx.tokens_of(n).iter().skip(1).map(|&t| cx.token_text(t)).collect();
            out.push((name, None));
        } else if is_type_node(cx.kind(n)) {
            let ty = cx.ty(n);
            if let Some(last) = out.last_mut() {
                last.1 = Some(ty);
            }
        }
    }
    out
}

pub(super) fn convert(cx: &mut OpConv<'_, '_>, name: &str) -> Option<ConvertResult> {
    use crate::parser::ir::op::RegionKind;
    match name {
        "omp.new_cli" => {
            let written = cx.colon_type();
            let ty = written.unwrap_or_else(|| cx.intern_type(Type::Token));
            cx.results(&[ty]);
        }
        "omp.canonical_loop" => {
            let ty = cx.colon_type();
            let lists = cx.find_all(NodeKind::OperandList);
            let (cli, count) = if lists.len() == 2 { (Some(lists[0]), lists[1]) } else { (None, *lists.first()?) };
            cx.operands(count, ty);
            if let Some(c) = cli {
                cx.operands(c, None);
            }
            let iv: String = cx.find(NodeKind::ValueDef).map(|d| cx.tokens_of(d).iter().skip(1).map(|&t| cx.token_text(t)).collect()).unwrap_or_default();
            if let Some(region) = cx.find(NodeKind::Region) {
                let r = cx.region_with(region, RegionKind::SsaCfg, &[(iv, ty.unwrap_or(TypeId::POISON))]);
                cx.ensure_terminator(r, "omp.terminator");
            }
            cx.results(&[]);
        }
        n if TRANSFORMS.contains(&n) => {
            let mut tags: Vec<String> = Vec::new();
            let fields: Vec<_> = cx.nodes().into_iter().filter(|&f| cx.kind(f) == NodeKind::Field).collect();
            for f in &fields {
                let Some(list) = cx.find_in(*f, NodeKind::OperandList) else { continue };
                let tag = if cx.tokens_of(*f).is_empty() { "applyee" } else { "generatee" };
                for v in cx.operands(list, None) {
                    let _ = v;
                    tags.push(format!("{tag}||0"));
                }
            }
            // `looprange(first = 1, count = 2)`, `permutation(2, 1)`: whole numbers
            for f in &fields {
                let word = cx.tokens_of(*f).first().map(|&t| cx.token_text(t)).unwrap_or_default();
                let numbers: Vec<_> = cx.tokens_of(*f).iter().copied().filter(|&t| cx.token_kind(t) == IrTokenKind::IntLiteral).collect();
                let value = |cx: &OpConv<'_, '_>, t| AttrValue::Int(cx.int_literal(t), TokenSpanIndex::INVALID);
                match word.as_str() {
                    "looprange" if numbers.len() == 2 => {
                        for (key, &t) in ["first", "count"].iter().zip(&numbers) {
                            let a = cx.intern_attr(value(cx, t));
                            cx.set_attr(key, a);
                        }
                    }
                    "permutation" => {
                        let list = numbers.iter().map(|&t| value(cx, t)).collect();
                        let a = cx.intern_attr(AttrValue::List(list, TokenSpanIndex::INVALID));
                        cx.set_attr("permutation", a);
                    }
                    _ => {}
                }
            }
            collect_clauses_with(cx, tags);
            cx.results(&[]);
        }
        n if CLAUSE_OPS.contains(&n) => {
            // `cancellation_construct_type(parallel)`: the type of the construct that is cancelled
            let fields: Vec<_> = cx.nodes().into_iter().filter(|&f| cx.kind(f) == NodeKind::Field).collect();
            for f in fields {
                let toks = cx.tokens_of(f);
                if toks.first().map(|&t| cx.token_text(t)).as_deref() == Some("cancellation_construct_type") {
                    if let Some(&t) = toks.get(2) {
                        let a = cx.str_attr(&cx.token_text(t));
                        cx.set_attr("cancel_directive", a);
                    }
                }
            }
            collect_clauses_with(cx, Vec::new());
            cx.results(&[]);
        }
        n if INTEROP.contains(&n) => {
            let ty = cx.colon_type();
            let mut tags = Vec::new();
            if let Some(u) = cx.children(cx.node()).into_iter().find(|&c| cx.kind(c) == NodeKind::ValueUse) {
                cx.operand(u, ty);
                tags.push("interop_var||0".to_owned());
            }
            collect_clauses_with(cx, tags);
            cx.results(&[]);
        }
        "omp.iterator" => {
            let inclusive = cx.tokens().iter().any(|&t| cx.token_text(t) == "inclusive");
            let names = cx.find(NodeKind::ParamList).map(|l| names_of(cx, l)).unwrap_or_default();
            let items: Vec<_> = cx.nodes().into_iter().filter(|&n| cx.kind(n) == NodeKind::ParamItem).collect();
            // each range's lower bound, upper bound and step, in turn
            let mut ty = None;
            for item in items {
                let uses: Vec<_> = cx.children(item).into_iter().filter(|&c| cx.kind(c) == NodeKind::ValueUse).collect();
                for u in uses.into_iter().take(3) {
                    let v = cx.operand(u, ty);
                    ty = ty.or_else(|| Some(cx.value_ty(v)));
                }
            }
            let type_nodes: Vec<_> = cx.nodes().into_iter().filter(|&n| is_type_node(cx.kind(n))).collect();
            let result = type_nodes.last().map(|&n| cx.ty(n));
            let default_ty = ty.unwrap_or(TypeId::POISON);
            let entry: Vec<(String, TypeId)> = names.into_iter().map(|(n, t)| (n, t.unwrap_or(default_ty))).collect();
            if let Some(region) = cx.find(NodeKind::Region) {
                let r = cx.region_with(region, RegionKind::SsaCfg, &entry);
                cx.ensure_terminator(r, "omp.yield");
            }
            if inclusive {
                let u = cx.intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID));
                cx.set_attr("loop_inclusive", u);
            }
            let index = cx.intern_type(Type::Index);
            cx.results(&[result.unwrap_or(index)]);
        }
        _ => return None,
    }
    Some(ConvertResult::Success)
}

// MARK: Lowering

pub(super) fn patterns(set: &mut PatternSet) {
    set.on("omp.new_cli").named("omp-loops").run(|rw, op| {
        if rw.results(op).iter().all(|&r| rw.user_ops(r).is_empty()) { rw.erase(op) } else { None }
    });
    set.on("omp.canonical_loop").named("omp-loops").run(canonical_loop);
    for name in ["omp.unroll_full", "omp.unroll_heuristic", "omp.unroll_partial"] {
        set.on(name).named("omp-loops").run(|rw, op| rw.erase(op));
    }
    set.on("omp.reverse").named("omp-loops").run(reverse);
    set.on("omp.tile").named("omp-loops").run(|rw, op| tile(rw, op, false));
    set.on("omp.stripe").named("omp-loops").run(|rw, op| tile(rw, op, true));
    set.on("omp.interchange").named("omp-loops").run(interchange);
    set.on("omp.fuse").named("omp-loops").run(fuse);
    for name in ["omp.scan", "omp.ordered", "omp.interop.init", "omp.interop.use", "omp.interop.destroy", "omp.cancellation_point"] {
        set.on(name).named("omp-sequential").run(|rw, op| rw.erase(op));
    }
    set.on("omp.iterator").named("omp-sequential").run(iterator);
    // a cancel is taken by the construct it ends, which looks for it in its body (see `cancel_in_construct`); one that is not found is left, and reported
    set.on("omp.cancel").named("omp-sequential").run(|_, _| None);
}

fn name_of(rw: &Rewriter<'_, '_>, op: OpId) -> &'static str {
    rw.m().name(op)
}

fn operands(rw: &Rewriter<'_, '_>, op: OpId) -> Vec<ValueId> {
    rw.module().op(op).operands.iter().map(|u| u.value).collect()
}

fn value_type(rw: &Rewriter<'_, '_>, v: ValueId) -> TypeId {
    rw.module().value(v).ty
}

fn make(rw: &mut Rewriter<'_, '_>, anchor: OpId, name: &'static str, args: &[ValueId], ty: TypeId) -> ValueId {
    let made = rw.create_before(anchor, OpSpec::new(name).operands(args).result(ty));
    rw.results(made)[0]
}

fn compare(rw: &mut Rewriter<'_, '_>, anchor: OpId, predicate: &str, a: ValueId, b: ValueId) -> ValueId {
    let i1 = rw.ctx().intern_type(Type::Integer(1));
    let id = rw.module().intern_string(predicate);
    let p = rw.ctx().intern_attr(AttrValue::Str(id, TokenSpanIndex::INVALID));
    let made = rw.create_before(anchor, OpSpec::new("arith.cmpi").operands(&[a, b]).result(i1).attr("predicate", p));
    rw.results(made)[0]
}

/// What the tags of `clause.items` say of the operands: the ones tagged `clause`.
fn tagged(rw: &Rewriter<'_, '_>, op: OpId, clause: &str) -> Vec<ValueId> {
    sequential_data::operands_of_clause(rw, op, clause)
}

/// The `omp.canonical_loop` that `cli` names (the one that takes it as its loop info).
fn loop_of(rw: &Rewriter<'_, '_>, cli: ValueId) -> Option<OpId> {
    let mut found = None;
    for user in rw.user_ops(cli) {
        if name_of(rw, user) == "omp.canonical_loop" {
            if found.is_some() {
                return None;
            }
            found = Some(user);
        }
    }
    found
}

/// The block of a canonical loop, its induction variable, its trip count, and the ops of its body (the terminator is not one).
struct Loop {
    op: OpId,
    iv: ValueId,
    trips: ValueId,
    body: Vec<OpId>,
}

fn read_loop(rw: &Rewriter<'_, '_>, op: OpId) -> Option<Loop> {
    let region = *rw.module().op(op).regions.first()?;
    let block = *rw.blocks_of(region).first()?;
    let iv = *rw.block_args(block).first()?;
    let trips = *operands(rw, op).first()?;
    let mut body: Vec<OpId> = rw.module().block_ops(block).collect();
    if body.last().is_some_and(|&l| name_of(rw, l) == "omp.terminator") {
        body.pop();
    }
    Some(Loop { op, iv, trips, body })
}

/// Whether `v` is made outside `inside` (an op): a trip count that the loops of a nest can all be made of before the nest.
fn made_outside(rw: &Rewriter<'_, '_>, v: ValueId, inside: OpId) -> bool {
    let module = rw.module();
    let mut block = match module.value(v).def {
        crate::parser::ir::value::ValueDef::OpResult { op } => module.op(op).parent,
        crate::parser::ir::value::ValueDef::BlockArg { block, .. } => block,
        _ => return false,
    };
    for _ in 0..64 {
        if !BlockId::is_valid(block) {
            return true;
        }
        let owner = module.region(module.block(block).parent).parent;
        if owner == inside {
            return false;
        }
        if !OpId::is_valid(owner) {
            return true;
        }
        block = module.op(owner).parent;
    }
    false
}

/// A new canonical loop before `anchor` of `trips` iterations: the loop, its body block, its induction variable and the terminator of the body.
fn new_loop(rw: &mut Rewriter<'_, '_>, anchor: OpId, trips: ValueId, cli: Option<ValueId>) -> (OpId, BlockId, ValueId, OpId) {
    let ty = value_type(rw, trips);
    let mut spec = OpSpec::new("omp.canonical_loop").operand(trips);
    if let Some(c) = cli {
        spec = spec.operand(c);
    }
    let made = rw.create_before(anchor, spec);
    let (_, block) = rw.create_region(made, &[ty]);
    let iv = rw.block_args(block)[0];
    let end = rw.create_at_end(block, OpSpec::new("omp.terminator"));
    (made, block, iv, end)
}

/// A new canonical loop at the end of `block` (before its terminator `end`).
fn new_inner_loop(rw: &mut Rewriter<'_, '_>, end: OpId, trips: ValueId, cli: Option<ValueId>) -> (OpId, BlockId, ValueId, OpId) {
    new_loop(rw, end, trips, cli)
}

fn canonical_loop(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    // the loop around goes first: once an inner loop is lowered the body of the one around is no longer one block
    let around = rw.module().region(rw.module().block(rw.module().op(op).parent).parent).parent;
    if OpId::is_valid(around) && name_of(rw, around) == "omp.canonical_loop" {
        return None;
    }
    read_loop(rw, op)?;
    // a transformation of this loop comes first
    let all = operands(rw, op);
    if let Some(&cli) = all.get(1) {
        if rw.user_ops(cli).into_iter().any(|u| TRANSFORMS.contains(&name_of(rw, u))) {
            return None;
        }
    }
    loop_to_scf(rw, op)
}

/// The loop as an `scf.for` of its trip count.
fn loop_to_scf(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let l = read_loop(rw, op)?;
    let ty = value_type(rw, l.trips);
    let zero = int_constant(rw, op, ty, 0);
    let one = int_constant(rw, op, ty, 1);
    let made = rw.create_before(op, OpSpec::new("scf.for").operands(&[zero, l.trips, one]));
    let (_, block) = rw.create_region(made, &[ty]);
    let iv = rw.block_args(block)[0];
    let end = rw.create_at_end(block, OpSpec::new("scf.yield"));
    rw.replace_all_uses(l.iv, iv);
    for o in l.body {
        rw.move_before(o, end)?;
    }
    rw.erase(op)
}

/// The loops and the other operands a transformation was given.
struct Transform {
    generatees: Vec<ValueId>,
    applyees: Vec<ValueId>,
}

fn transform(rw: &Rewriter<'_, '_>, op: OpId) -> Transform {
    Transform { generatees: tagged(rw, op, "generatee"), applyees: tagged(rw, op, "applyee") }
}

/// The loops of a perfect nest the applyees name, outermost first.
fn nest_of(rw: &Rewriter<'_, '_>, applyees: &[ValueId]) -> Option<Vec<Loop>> {
    let mut loops: Vec<Loop> = Vec::new();
    for &cli in applyees {
        loops.push(read_loop(rw, loop_of(rw, cli)?)?);
    }
    let outer = loops.first()?.op;
    for (k, l) in loops.iter().enumerate() {
        if !made_outside(rw, l.trips, outer) {
            return None;
        }
        // the next loop is all of the body of this one
        if let Some(next) = loops.get(k + 1) {
            if l.body != [next.op] {
                return None;
            }
        }
    }
    Some(loops)
}

fn reverse(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let t = transform(rw, op);
    let l = read_loop(rw, loop_of(rw, *t.applyees.first()?)?)?;
    let ty = value_type(rw, l.trips);
    let (_, _, iv, end) = new_loop(rw, l.op, l.trips, t.generatees.first().copied());
    let one = int_constant(rw, end, ty, 1);
    let last = make(rw, end, "arith.subi", &[l.trips, one], ty);
    let back = make(rw, end, "arith.subi", &[last, iv], ty);
    rw.replace_all_uses(l.iv, back);
    for o in &l.body {
        rw.move_before(*o, end)?;
    }
    rw.erase(l.op)?;
    rw.erase(op)
}

/// `tile` (grid loops over the tiles, intratile loops inside them) and `stripe` (an outer loop over the offsets in a stripe, an inner loop that steps by the size).
fn tile(rw: &mut Rewriter<'_, '_>, op: OpId, stripe: bool) -> Option<()> {
    let t = transform(rw, op);
    let sizes = tagged(rw, op, "sizes");
    let nest = nest_of(rw, &t.applyees)?;
    let d = nest.len();
    if sizes.len() != d || d == 0 {
        return None;
    }
    let ty = value_type(rw, nest[0].trips);
    if sizes.iter().chain(nest.iter().map(|l| &l.trips)).any(|&v| value_type(rw, v) != ty) {
        return None;
    }
    let outer = nest[0].op;
    let one = int_constant(rw, outer, ty, 1);
    // the trip counts of the grid loops: ceil(trips / size) for a tile; the size, at most the trips, for a stripe
    let mut grid = Vec::new();
    for k in 0..d {
        let (n, s) = (nest[k].trips, sizes[k]);
        if stripe {
            let small = compare(rw, outer, "ult", s, n);
            let made = rw.create_before(outer, OpSpec::new("arith.select").operands(&[small, s, n]).result(ty));
            grid.push(rw.results(made)[0]);
        } else {
            let up = make(rw, outer, "arith.addi", &[n, s], ty);
            let up = make(rw, outer, "arith.subi", &[up, one], ty);
            grid.push(make(rw, outer, "arith.divui", &[up, s], ty));
        }
    }
    // the grid loops, one inside the other
    let mut gens = t.generatees.iter().copied();
    let mut grid_ivs = Vec::new();
    let mut end = None;
    for k in 0..d {
        let (_, _, iv, e) = match end {
            None => new_loop(rw, outer, grid[k], gens.next()),
            Some(e) => new_inner_loop(rw, e, grid[k], gens.next()),
        };
        grid_ivs.push(iv);
        end = Some(e);
    }
    let mut end = end?;
    // the trip counts of the loops inside
    let mut inner = Vec::new();
    for k in 0..d {
        let (n, s, g) = (nest[k].trips, sizes[k], grid_ivs[k]);
        if stripe {
            // the offsets g, g + s, … below n: (n - g + s - 1) / s
            let rest = make(rw, end, "arith.subi", &[n, g], ty);
            let up = make(rw, end, "arith.addi", &[rest, s], ty);
            let up = make(rw, end, "arith.subi", &[up, one], ty);
            inner.push(make(rw, end, "arith.divui", &[up, s], ty));
        } else {
            // min(s, n - g * s)
            let start = make(rw, end, "arith.muli", &[g, s], ty);
            let rest = make(rw, end, "arith.subi", &[n, start], ty);
            let small = compare(rw, end, "ult", s, rest);
            let made = rw.create_before(end, OpSpec::new("arith.select").operands(&[small, s, rest]).result(ty));
            inner.push(rw.results(made)[0]);
        }
    }
    let mut inner_ivs = Vec::new();
    for k in 0..d {
        let (_, _, iv, e) = new_inner_loop(rw, end, inner[k], gens.next());
        inner_ivs.push(iv);
        end = e;
    }
    // what the body sees
    for k in 0..d {
        let (s, g, i) = (sizes[k], grid_ivs[k], inner_ivs[k]);
        let value = if stripe {
            let step = make(rw, end, "arith.muli", &[i, s], ty);
            make(rw, end, "arith.addi", &[g, step], ty)
        } else {
            let start = make(rw, end, "arith.muli", &[g, s], ty);
            make(rw, end, "arith.addi", &[start, i], ty)
        };
        rw.replace_all_uses(nest[k].iv, value);
    }
    let last = nest.last()?;
    for o in &last.body {
        rw.move_before(*o, end)?;
    }
    for l in nest.iter().rev() {
        rw.erase(l.op)?;
    }
    rw.erase(op)
}

fn interchange(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let t = transform(rw, op);
    let nest = nest_of(rw, &t.applyees)?;
    let d = nest.len();
    let permutation: Vec<usize> = match rw.m().attr(op, "permutation")? {
        AttrValue::List(list, _) => list
            .iter()
            .filter_map(|a| match a {
                AttrValue::Int(id, _) => rw.module().get_int(*id).and_then(|n| usize::try_from(n).ok()),
                _ => None,
            })
            .collect(),
        _ => return None,
    };
    let mut seen = vec![false; d];
    if permutation.len() != d || permutation.iter().any(|&p| p == 0 || p > d || std::mem::replace(&mut seen[p - 1], true)) {
        return None;
    }
    let outer = nest[0].op;
    let mut gens = t.generatees.iter().copied();
    let mut end: Option<OpId> = None;
    let mut ivs = Vec::new();
    for &p in &permutation {
        let trips = nest[p - 1].trips;
        let (_, _, iv, e) = match end {
            None => new_loop(rw, outer, trips, gens.next()),
            Some(e) => new_inner_loop(rw, e, trips, gens.next()),
        };
        ivs.push((p - 1, iv));
        end = Some(e);
    }
    let end = end?;
    for (original, iv) in ivs {
        rw.replace_all_uses(nest[original].iv, iv);
    }
    for o in &nest.last()?.body {
        rw.move_before(*o, end)?;
    }
    for l in nest.iter().rev() {
        rw.erase(l.op)?;
    }
    rw.erase(op)
}

/// One loop in place of loops that follow one another: as many iterations as the longest, and each body run while the iteration is one of its own loop's.
fn fuse(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let t = transform(rw, op);
    let first = rw.m().int_attr(op, "first").and_then(|n| n.to_usize()).unwrap_or(1).max(1) - 1;
    let count = rw.m().int_attr(op, "count").and_then(|n| n.to_usize()).unwrap_or(t.applyees.len().saturating_sub(first));
    let chosen = t.applyees.get(first..first + count)?;
    let mut loops = Vec::new();
    for &cli in chosen {
        loops.push(read_loop(rw, loop_of(rw, cli)?)?);
    }
    let head = loops.first()?.op;
    // they follow one another
    for w in loops.windows(2) {
        if rw.module().op(w[0].op).next != w[1].op {
            return None;
        }
    }
    let ty = value_type(rw, loops[0].trips);
    if loops.iter().any(|l| value_type(rw, l.trips) != ty || !made_outside(rw, l.trips, head)) {
        return None;
    }
    // the guards are control flow that is lowered as soon as it is seen, and the fused loop has to be lowered with them in it: it is not to be transformed again
    let generatee = t.generatees.first().copied();
    if loops.iter().any(|l| l.trips != loops[0].trips) && generatee.is_some_and(|g| rw.user_ops(g).into_iter().any(|u| TRANSFORMS.contains(&name_of(rw, u)) && u != op)) {
        return None;
    }
    let mut longest = loops[0].trips;
    for l in &loops[1..] {
        if l.trips != longest {
            let longer = compare(rw, head, "ult", longest, l.trips);
            let made = rw.create_before(head, OpSpec::new("arith.select").operands(&[longer, l.trips, longest]).result(ty));
            longest = rw.results(made)[0];
        }
    }
    let guarded = loops.iter().any(|l| l.trips != longest);
    let (fused, _, iv, end) = new_loop(rw, head, longest, generatee);
    for l in &loops {
        rw.replace_all_uses(l.iv, iv);
        if l.trips == longest {
            for o in &l.body {
                rw.move_before(*o, end)?;
            }
        } else {
            let inside = compare(rw, end, "ult", iv, l.trips);
            guard(rw, end, inside, &l.body)?;
        }
    }
    for l in &loops {
        rw.erase(l.op)?;
    }
    rw.erase(op)?;
    if guarded {
        loop_to_scf(rw, fused)?;
    }
    Some(())
}

/// `ops`, moved into a `scf.index_switch` before `anchor` that runs them when `go` holds.
pub(super) fn guard(rw: &mut Rewriter<'_, '_>, anchor: OpId, go: ValueId, ops: &[OpId]) -> Option<BlockId> {
    let i64t = rw.ctx().intern_type(Type::Integer(64));
    let index = rw.ctx().intern_type(Type::Index);
    let wide = make(rw, anchor, "arith.extui", &[go], i64t);
    let selector = make(rw, anchor, "arith.index_cast", &[wide], index);
    let one = rw.module().intern_int(1);
    let cases = rw.ctx().intern_attr(AttrValue::List(vec![AttrValue::Int(one, TokenSpanIndex::INVALID)], TokenSpanIndex::INVALID));
    let made = rw.create_before(anchor, OpSpec::new("scf.index_switch").operand(selector).attr("cases", cases));
    let (_, then) = rw.create_region(made, &[]);
    let done = rw.create_at_end(then, OpSpec::new("scf.yield"));
    for &o in ops {
        rw.move_before(o, done)?;
    }
    let (_, other) = rw.create_region(made, &[]);
    rw.create_at_end(other, OpSpec::new("scf.yield"));
    Some(then)
}

// MARK: Iterators

fn iterator(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let all = operands(rw, op);
    // as the items were read: lower bound, upper bound and step of each range in turn
    let n = all.len() / 3;
    if n == 0 || all.len() % 3 != 0 || rw.module().op(op).regions.len() != 1 {
        return None;
    }
    let ranges: Vec<[ValueId; 3]> = all.chunks(3).map(|c| [c[0], c[1], c[2]]).collect();
    let inclusive = rw.m().attr(op, "loop_inclusive").is_some();
    let region = rw.module().op(op).regions[0];
    let block = *rw.blocks_of(region).first()?;
    let args = rw.block_args(block);
    if args.len() != n {
        return None;
    }
    let ty = value_type(rw, ranges[0][0]);
    let zero = int_constant(rw, op, ty, 0);
    let one = int_constant(rw, op, ty, 1);
    // how many points a range has, whichever way its step goes
    let mut trips = Vec::new();
    for [lb, ub, step] in &ranges {
        let backwards = compare(rw, op, "slt", *step, zero);
        let up = make(rw, op, "arith.subi", &[*ub, *lb], ty);
        let down = make(rw, op, "arith.subi", &[*lb, *ub], ty);
        let neg = make(rw, op, "arith.subi", &[zero, *step], ty);
        let pick = |rw: &mut Rewriter<'_, '_>, a: ValueId, b: ValueId| {
            let made = rw.create_before(op, OpSpec::new("arith.select").operands(&[backwards, a, b]).result(ty));
            rw.results(made)[0]
        };
        let span = pick(rw, down, up);
        let by = pick(rw, neg, *step);
        let count = if inclusive {
            let q = make(rw, op, "arith.divsi", &[span, by], ty);
            let q = make(rw, op, "arith.addi", &[q, one], ty);
            let some = compare(rw, op, "sge", span, zero);
            let made = rw.create_before(op, OpSpec::new("arith.select").operands(&[some, q, zero]).result(ty));
            rw.results(made)[0]
        } else {
            let up = make(rw, op, "arith.addi", &[span, by], ty);
            let up = make(rw, op, "arith.subi", &[up, one], ty);
            let q = make(rw, op, "arith.divsi", &[up, by], ty);
            let some = compare(rw, op, "sgt", span, zero);
            let made = rw.create_before(op, OpSpec::new("arith.select").operands(&[some, q, zero]).result(ty));
            rw.results(made)[0]
        };
        trips.push(count);
    }
    let mut blocks: Vec<BlockId> = Vec::new();
    let mut points = Vec::new();
    for (d, [lb, _, step]) in ranges.iter().enumerate() {
        let spec = OpSpec::new("scf.for").operands(&[zero, trips[d], one]);
        let made = match blocks.last() {
            None => rw.create_before(op, spec),
            Some(&b) => rw.create_at_end(b, spec),
        };
        let (_, body) = rw.create_region(made, &[ty]);
        let k = rw.block_args(body)[0];
        points.push((body, k, *lb, *step));
        blocks.push(body);
    }
    let inner = *blocks.last()?;
    let end = rw.create_at_end(inner, OpSpec::new("scf.yield"));
    for (d, &(body, k, lb, step)) in points.iter().enumerate() {
        // the point of the range: lb + k * step, made where the body is (inside the loops it depends on)
        let _ = body;
        let by = make(rw, end, "arith.muli", &[k, step], ty);
        let at = make(rw, end, "arith.addi", &[lb, by], ty);
        rw.replace_all_uses(args[d], at);
    }
    let ops: Vec<OpId> = rw.module().block_ops(block).collect();
    for o in ops {
        if name_of(rw, o) == "omp.yield" {
            continue;
        }
        rw.move_before(o, end)?;
    }
    for &b in blocks.iter().rev().skip(1) {
        rw.create_at_end(b, OpSpec::new("scf.yield"));
    }
    // the handle is how many points there are
    let index = rw.ctx().intern_type(Type::Index);
    let mut total = trips[0];
    for &t in &trips[1..] {
        total = make(rw, op, "arith.muli", &[total, t], ty);
    }
    let count = if ty == index { total } else { make(rw, op, "arith.index_cast", &[total], index) };
    rw.replace(op, &[count])
}

// MARK: Cancellation

/// The `omp.cancel` and `omp.cancellation_point` of type `kind` that sit in `block`, and the ops that are run in place (`single`, `master`, …) which hold some.
fn cancels_in(rw: &Rewriter<'_, '_>, block: BlockId, kind: &str) -> Vec<OpId> {
    rw.module()
        .block_ops(block)
        .filter(|&o| matches!(name_of(rw, o), "omp.cancel" | "omp.cancellation_point") && cancel_kind(rw, o).as_deref() == Some(kind))
        .collect()
}

fn cancel_kind(rw: &Rewriter<'_, '_>, op: OpId) -> Option<String> {
    // `cancellation_construct_type(parallel)` is kept as the words of the clause
    sequential_data::text_attr(rw, op, "cancellation_construct_type").or_else(|| sequential_data::text_attr(rw, op, "cancel_directive"))
}

fn runs_in_place(name: &str) -> bool {
    matches!(name, "omp.single" | "omp.master" | "omp.masked" | "omp.critical" | "omp.scope" | "omp.ordered.region")
}

/// The ops of `block` that hold, in their own bodies, a cancel of `kind`, flattened into `block`.
fn flatten_for_cancel(rw: &mut Rewriter<'_, '_>, block: BlockId, kind: &str) -> Option<()> {
    for _ in 0..8 {
        let candidate = rw.module().block_ops(block).find(|&o| {
            runs_in_place(name_of(rw, o))
                && operands(rw, o).is_empty()
                && rw.module().op(o).regions.len() == 1
                && rw.blocks_of(rw.module().op(o).regions[0]).first().is_some_and(|&b| !cancels_in(rw, b, kind).is_empty() || holds_cancel(rw, b, kind))
        });
        let Some(o) = candidate else { return Some(()) };
        let inner = *rw.blocks_of(rw.module().op(o).regions[0]).first()?;
        let ops: Vec<OpId> = rw.module().block_ops(inner).collect();
        for x in ops {
            if matches!(name_of(rw, x), "omp.terminator" | "omp.yield") {
                continue;
            }
            rw.move_before(x, o)?;
        }
        rw.erase(o)?;
    }
    Some(())
}

fn holds_cancel(rw: &Rewriter<'_, '_>, block: BlockId, kind: &str) -> bool {
    rw.module().block_ops(block).any(|o| {
        runs_in_place(name_of(rw, o))
            && rw.module().op(o).regions.first().and_then(|&r| rw.blocks_of(r).first().copied()).is_some_and(|b| !cancels_in(rw, b, kind).is_empty() || holds_cancel(rw, b, kind))
    })
}

/// Makes the cancels of `kind` in `block` take effect: what follows one is run only if it does not hold; with a `flag`, it is set when it holds.
fn apply_cancels(rw: &mut Rewriter<'_, '_>, block: BlockId, kind: &str, flag: Option<ValueId>) -> Option<()> {
    flatten_for_cancel(rw, block, kind)?;
    let i1 = rw.ctx().intern_type(Type::Integer(1));
    while let Some(&site) = cancels_in(rw, block, kind).first() {
        let condition = tagged(rw, site, "if").first().copied();
        let point = name_of(rw, site) == "omp.cancellation_point";
        // everything after the cancel, but the terminator
        let mut rest: Vec<OpId> = Vec::new();
        let mut at = rw.module().op(site).next;
        while OpId::is_valid(at) {
            rest.push(at);
            at = rw.module().op(at).next;
        }
        if rest.last().is_some_and(|&l| matches!(name_of(rw, l), "omp.terminator" | "omp.yield" | "scf.yield")) {
            rest.pop();
        }
        let go = if point {
            match flag {
                Some(f) => {
                    let set = load_value(rw, site, f, i1);
                    let yes = int_constant(rw, site, i1, 1);
                    make(rw, site, "arith.xori", &[set, yes], i1)
                }
                None => yes_const(rw, site, i1),
            }
        } else {
            let yes = int_constant(rw, site, i1, 1);
            let holds = condition.unwrap_or(yes);
            if let Some(f) = flag {
                let old = load_value(rw, site, f, i1);
                let now = make(rw, site, "arith.ori", &[old, holds], i1);
                store_value(rw, site, now, f);
            }
            make(rw, site, "arith.xori", &[holds, yes], i1)
        };
        if !rest.is_empty() {
            // what follows is run when the cancel did not hold; a later cancel is in what moved
            let then = guard(rw, rest[0], go, &rest)?;
            apply_cancels(rw, then, kind, flag)?;
        }
        rw.erase(site)?;
    }
    Some(())
}

fn yes_const(rw: &mut Rewriter<'_, '_>, anchor: OpId, i1: TypeId) -> ValueId {
    int_constant(rw, anchor, i1, 1)
}

/// A flag a construct of many units keeps: false before it, set by the cancel.
fn new_flag(rw: &mut Rewriter<'_, '_>, anchor: OpId) -> ValueId {
    let i1 = rw.ctx().intern_type(Type::Integer(1));
    let ty = rw.ctx().intern_type(Type::Memref { elem: i1, dims: Default::default(), attrs: crate::parser::ir::ids::AttrId::INVALID });
    let made = rw.create_before(anchor, OpSpec::new("memref.alloca").result(ty));
    let flag = rw.results(made)[0];
    let no = int_constant(rw, anchor, i1, 0);
    store_value(rw, anchor, no, flag);
    flag
}

/// `go` is whether the flag is not set; the body of one unit (a section, an iteration) is run when it holds.
fn skip_when_cancelled(rw: &mut Rewriter<'_, '_>, block: BlockId, flag: ValueId) -> Option<()> {
    let i1 = rw.ctx().intern_type(Type::Integer(1));
    let mut ops: Vec<OpId> = rw.module().block_ops(block).collect();
    if ops.last().is_some_and(|&l| matches!(name_of(rw, l), "omp.terminator" | "omp.yield")) {
        let end = ops.pop()?;
        let first = *ops.first()?;
        let set = load_value(rw, first, flag, i1);
        let yes = int_constant(rw, first, i1, 1);
        let go = make(rw, first, "arith.xori", &[set, yes], i1);
        guard(rw, end, go, &ops)?;
    }
    Some(())
}

/// Before a construct (`omp.parallel`, `taskgroup`, `sections`) is run in place: the cancels of its own type take effect.
pub(super) fn cancel_in_construct(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let kind = match name_of(rw, op) {
        "omp.parallel" => "parallel",
        "omp.taskgroup" => "taskgroup",
        "omp.sections" => "sections",
        _ => return Some(()),
    };
    let region = *rw.module().op(op).regions.first()?;
    let block = *rw.blocks_of(region).first()?;
    if kind == "sections" {
        let sections: Vec<OpId> = rw.module().block_ops(block).filter(|&o| name_of(rw, o) == "omp.section").collect();
        let any = sections.iter().any(|&s| {
            rw.module().op(s).regions.first().and_then(|&r| rw.blocks_of(r).first().copied()).is_some_and(|b| !cancels_in(rw, b, kind).is_empty() || holds_cancel(rw, b, kind))
        });
        if !any {
            return Some(());
        }
        let flag = new_flag(rw, op);
        for s in sections {
            let inner = *rw.blocks_of(*rw.module().op(s).regions.first()?).first()?;
            apply_cancels(rw, inner, kind, Some(flag))?;
            skip_when_cancelled(rw, inner, flag)?;
            // the section is run in place, now: what it holds has control flow of its own, which is lowered where it stands
            let ops: Vec<OpId> = rw.module().block_ops(inner).collect();
            for o in ops {
                if name_of(rw, o) != "omp.terminator" {
                    rw.move_before(o, s)?;
                }
            }
            rw.erase(s)?;
        }
        return Some(());
    }
    apply_cancels(rw, block, kind, None)
}

/// Before a loop nest becomes loops: a cancel of the loop skips what is left of the iteration, and every iteration after it.
pub(super) fn cancel_in_loop(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    if name_of(rw, op) != "omp.loop_nest" {
        return Some(());
    }
    let region = *rw.module().op(op).regions.first()?;
    let block = *rw.blocks_of(region).first()?;
    if cancels_in(rw, block, "loop").is_empty() && !holds_cancel(rw, block, "loop") {
        return Some(());
    }
    let flag = new_flag(rw, op);
    apply_cancels(rw, block, "loop", Some(flag))?;
    skip_when_cancelled(rw, block, flag)
}
