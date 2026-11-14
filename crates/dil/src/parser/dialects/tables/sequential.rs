//! `omp` and `acc` run in sequence on one thread: a region op (`omp.parallel`, `omp.single`, `acc.parallel`, …) is run once where it stands, a worksharing loop is a
//! `scf.for`, and what only orders or synchronizes threads (`barrier`, `taskwait`, `flush`) does nothing. The clauses (`num_threads(…)`, `private(…)`,
//! `reduction(…)`, `copyin(…)`) are skipped: with one thread they change nothing a program can see. Not here: `omp.loop_nest` of more than one dimension,
//! `acc.loop`, the data-entry ops of `acc` (`acc.copyin`, …), tasks, `omp.target` offloading, and the atomic ops.
//!
//! ```text
//! omp.parallel { omp.wsloop { omp.loop_nest (%i) : i32 = (%lb) to (%ub) step (%s) { …  omp.yield } } omp.terminator }
//! acc.parallel { … acc.yield }
//! ```

use crate::{
    lexer::tokens::IrTokenKind::*,
    parser::{
        convert::dialect::{ConvertResult, OpConv},
        cst::{dialect::CstParserResult, node::NodeKind, parser::Parser},
        ir::{
            attr::AttrValue,
            flags::OpFlags,
            ids::{OpId, TypeId, ValueId},
            loc::TokenSpanIndex,
            op::RegionKind,
        },
        rewrite::{OpSpec, PatternSet, Rewriter},
    },
};

use super::Hooks;

const OMP_REGIONS: &[&str] = &["omp.parallel", "omp.wsloop", "omp.single", "omp.master", "omp.critical", "omp.teams", "omp.simd", "omp.ordered.region", "omp.taskgroup", "omp.sections", "omp.section", "omp.distribute", "omp.workshare"];
const ACC_REGIONS: &[&str] = &["acc.parallel", "acc.kernels", "acc.serial", "acc.data", "acc.host_data"];
const NOTHING: &[&str] = &["omp.barrier", "omp.taskwait", "omp.flush", "omp.taskyield"];

pub(super) fn omp() -> Hooks {
    Hooks { parse: Some(parse), convert: Some(convert), lower: Some(("scf", patterns)), exec: None, lowered: OMP_LOWERED, types: None }
}

pub(super) fn acc() -> Hooks {
    Hooks { parse: Some(parse), convert: Some(convert), lower: Some(("scf", patterns)), exec: None, lowered: ACC_LOWERED, types: None }
}

const OMP_LOWERED: &[&str] = &[
    "omp.parallel", "omp.wsloop", "omp.single", "omp.master", "omp.critical", "omp.teams", "omp.simd", "omp.taskgroup", "omp.sections", "omp.section", "omp.distribute",
    "omp.workshare", "omp.barrier", "omp.taskwait", "omp.flush", "omp.taskyield", "omp.loop_nest", "omp.yield", "omp.terminator",
];
const ACC_LOWERED: &[&str] = &["acc.parallel", "acc.kernels", "acc.serial", "acc.data", "acc.host_data", "acc.yield", "acc.terminator"];

fn terminator_of(name: &str) -> &'static str {
    if name.starts_with("acc.") { "acc.terminator" } else { "omp.terminator" }
}

fn parse(p: &mut Parser, name: &str) -> CstParserResult {
    if OMP_REGIONS.contains(&name) || ACC_REGIONS.contains(&name) {
        // the clauses are skipped up to the body
        while !p.at(LBrace) && !p.at_eof() {
            p.bump_any();
        }
        p.region();
        p.opt_attr_dict();
        return CstParserResult::Success;
    }
    if NOTHING.contains(&name) {
        // `omp.flush(%x : i32)`: a parenthesis is skipped
        if p.at(LParen) {
            let mut depth = 0;
            loop {
                if p.at(LParen) {
                    depth += 1;
                } else if p.at(RParen) {
                    depth -= 1;
                }
                p.bump_any();
                if depth == 0 || p.at_eof() {
                    break;
                }
            }
        }
        return CstParserResult::Success;
    }
    match name {
        "omp.terminator" | "acc.terminator" => {}
        "omp.yield" | "acc.yield" => {
            p.operands();
            if p.at(Colon) {
                p.colon_types();
            }
        }
        // `omp.loop_nest (%i) : i32 = (%lb) to (%ub) [inclusive] step (%s) { … }`
        "omp.loop_nest" => {
            let names = p.start();
            p.bump_any();
            p.delimited(RParen, Some(Comma), |p| {
                p.value_def();
            });
            names.complete(p, NodeKind::ParamList);
            if p.at(Colon) {
                p.colon_type();
            }
            p.expect(Eq);
            p.operands_in(LParen, RParen);
            p.expect_kw("to");
            p.operands_in(LParen, RParen);
            let inclusive = p.opt_keyword("inclusive");
            let _ = inclusive;
            p.expect_kw("step");
            p.operands_in(LParen, RParen);
            p.region();
        }
        _ => return CstParserResult::Skip,
    }
    CstParserResult::Success
}

fn convert(cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
    cx.add_flags(OpFlags::empty());
    if OMP_REGIONS.contains(&name) || ACC_REGIONS.contains(&name) {
        if let Some(region) = cx.find(NodeKind::Region) {
            let r = cx.region(region);
            cx.ensure_terminator(r, terminator_of(name));
        }
        cx.results(&[]);
        return ConvertResult::Success;
    }
    if NOTHING.contains(&name) || name.ends_with("terminator") {
        cx.results(&[]);
        if name.ends_with("terminator") {
            cx.add_flags(OpFlags::TERMINATOR);
        }
        return ConvertResult::Success;
    }
    match name {
        "omp.yield" | "acc.yield" => {
            let mut types: Vec<TypeId> = Vec::new();
            let mut list = None;
            for n in cx.nodes() {
                match cx.kind(n) {
                    NodeKind::OperandList => list = Some(n),
                    NodeKind::ExprList => types = cx.types(n),
                    _ => {}
                }
            }
            if let Some(list) = list {
                let uses: Vec<_> = cx.children(list).into_iter().filter(|&n| cx.kind(n) == NodeKind::ValueUse).collect();
                for (i, u) in uses.into_iter().enumerate() {
                    cx.operand(u, types.get(i).copied());
                }
            }
            cx.results(&[]);
            cx.add_flags(OpFlags::TERMINATOR);
        }
        "omp.loop_nest" => {
            let ty = cx.colon_type();
            let names: Vec<String> = cx
                .find(NodeKind::ParamList)
                .map(|l| cx.children(l).into_iter().filter(|&n| cx.kind(n) == NodeKind::ValueDef).map(|d| cx.tokens_of(d).iter().skip(1).map(|&t| cx.token_text(t)).collect()).collect())
                .unwrap_or_default();
            // the three lists of bounds, in order
            let lists = cx.find_all(NodeKind::OperandList);
            for list in lists {
                cx.operands(list, ty);
            }
            if let (Some(ty), Some(region)) = (ty, cx.find(NodeKind::Region)) {
                let entry: Vec<(String, TypeId)> = names.into_iter().map(|n| (n, ty)).collect();
                let r = cx.region_with(region, RegionKind::SsaCfg, &entry);
                cx.ensure_terminator(r, "omp.yield");
            }
            cx.results(&[]);
        }
        _ => return ConvertResult::Skip,
    }
    ConvertResult::Success
}

fn patterns(set: &mut PatternSet) {
    for name in OMP_REGIONS.iter().chain(ACC_REGIONS) {
        set.on(name).named("sequential-region").run(|rw, op| inline_region(rw, op));
    }
    for name in NOTHING {
        set.on(name).named("sequential-nothing").run(|rw, op| rw.erase(op));
    }
    for name in ["omp.yield", "acc.yield", "omp.terminator", "acc.terminator"] {
        set.on(name).named("sequential-yield").run(|rw, op| {
            let values: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
            rw.replace_with(op, OpSpec::new("scf.yield").operands(&values))
        });
    }
    set.on("omp.loop_nest").named("sequential-loop").run(|rw, op| {
        let operands: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
        let [lb, ub, step] = <[ValueId; 3]>::try_from(operands).ok()?;
        if rw.module().op(op).regions.len() != 1 {
            return None;
        }
        // the body ends in `scf.yield` before the loop is lowered further
        let region = rw.module().op(op).regions[0];
        for block in rw.blocks_of(region) {
            if let Some(term) = rw.terminator(block).filter(|&t| rw.module().get_string(rw.module().op(t).name) == "omp.yield") {
                let values: Vec<ValueId> = rw.module().op(term).operands.iter().map(|u| u.value).collect();
                rw.replace_with(term, OpSpec::new("scf.yield").operands(&values))?;
            }
        }
        let inclusive = rw.m().attr(op, "loop_inclusive").is_some();
        let ty = rw.module().value(ub).ty;
        let ub = if inclusive {
            let id = rw.module().intern_int(1);
            let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
            let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID });
            let one = rw.constant(op, typed, ty);
            let sum = rw.create_before(op, OpSpec::new("arith.addi").operands(&[ub, one]).result(ty));
            rw.results(sum)[0]
        } else {
            ub
        };
        rw.modify(op, |m| {
            m.rename("scf.for");
            m.set_operands(&[lb, ub, step]);
            m.remove_attr("loop_inclusive");
        })
    });
}

/// The region op as an `scf.execute_region` that holds its body, the body's own terminators made `scf.yield`.
fn inline_region(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    if rw.module().op(op).regions.len() != 1 || !rw.module().op(op).results.is_empty() {
        return None;
    }
    let made = rw.create_before(op, OpSpec::new("scf.execute_region"));
    let region = rw.adopt_region(made, op, 0)?;
    for block in rw.blocks_of(region) {
        if let Some(term) = rw.terminator(block).filter(|&t| matches!(rw.module().get_string(rw.module().op(t).name), "omp.terminator" | "acc.terminator" | "omp.yield" | "acc.yield")) {
            let values: Vec<ValueId> = rw.module().op(term).operands.iter().map(|u| u.value).collect();
            rw.replace_with(term, OpSpec::new("scf.yield").operands(&values))?;
        }
    }
    rw.erase(op)
}

