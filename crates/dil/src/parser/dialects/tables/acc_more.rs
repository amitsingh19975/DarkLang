//! The rest of `acc` on the host, which is the only device there is:
//!
//! * `acc.bounds` and `acc.get_lowerbound`, `get_upperbound`, `get_extent`, `get_stride`: the bounds of a clause are known where it is written, so the getters are
//!   made of its operands: a lower bound that is missing is 0, a stride 1, an extent the upper bound less the lower bound plus one (the upper bound of `acc` is
//!   inclusive), and an upper bound the lower bound plus the extent less one.
//! * `acc.compute_region launch(…) ins(…)` is the region run once, in place: a launch argument is the width it was given (`acc.par_width %w` is `%w`, an unknown width
//!   is 1: there is one thread in each dimension), an `ins` argument is its operand, and what `acc.yield` gives are the results.
//! * `acc.gpu_shared_memory` is an alloca of the memref it says (workgroup memory is the host's memory, shared by the one thread that there is). The memref is written
//!   without a memory space (`#gpu.address_space<workgroup>` is not a space this lowers: a value cannot change its type).
//! * `acc.privatize` is storage for one thread (an alloca of the type the handle holds, `!acc.private_type<T>` is `T`), and `acc.private_local` and `acc.unwrap_private`
//!   are the storage itself.
//! * `acc.reduction_init` runs its region (it yields the private variable), `acc.reduction_combine_region` runs its region, `acc.reduction_accumulate %v to %m <op>` stores
//!   `m op v` in `m`, `acc.reduction_combine %src into %dest <op>` stores `dest op src` (element by element for an array), and `acc.reduction_accumulate_array`, which folds the
//!   elements a team of threads left into one, has nothing to fold with one thread. The operators are `add`, `mul`, `max`, `min`, `iand`/`and`, `ior`/`or`, `ieor`/`xor`,
//!   `land`, `lor`, `eqv`, `neqv`.
//! * `acc.on_device %d` is `acc_on_device(d)`: true for `acc_device_host` (2), what the code runs on.
//! * `acc.loop` with `tile(…)` runs its iterations tile by tile (the tile loops, then the loops inside a tile; the first size is the innermost loop's, as the specification
//!   says, and a size below 1 is the `*` that takes the whole range); `gang`, `worker` and `vector` change nothing a single thread can see.

use crate::{
    lexer::tokens::IrTokenKind::*,
    parser::{
        convert::dialect::{ConvertResult, OpConv},
        cst::{dialect::CstParserResult, node::NodeKind, parser::Parser},
        ir::{
            attr::AttrValue,
            ids::{OpId, TypeId, ValueId},
            loc::TokenSpanIndex,
            op::RegionKind,
            types::{Dim, Type},
        },
        rewrite::{OpSpec, PatternSet, Rewriter},
    },
};

use super::{
    sequential::{clause_list, collect_clauses_with},
    sequential_data::{self, int_constant},
};

const GETTERS: &[&str] = &["acc.get_lowerbound", "acc.get_upperbound", "acc.get_extent", "acc.get_stride"];
/// `acc.reduction_accumulate` and the other ops that take a value and the variable: `%a to %b <op> …`, `%a into %b <op> …`.
const ACCUMULATE: &[&str] = &["acc.reduction_accumulate", "acc.reduction_combine"];

pub(super) fn types(name: &str, params: &[TypeId], _text: &str) -> Option<crate::parser::ir::dialect::dialect::Builtin> {
    use crate::parser::ir::dialect::dialect::Builtin;
    match name {
        // bounds are read where they are written: the value has no storage
        "acc.data_bounds_ty" => Some(Builtin::New(Type::Token)),
        // the storage of one thread is the storage
        "acc.private_type" => params.first().map(|t| Builtin::Of(*t)),
        _ => None,
    }
}

// MARK: Syntax

/// `<add>`: the operator of a reduction, as a `Field`.
fn operator(p: &mut Parser) {
    if p.at(LAngle) {
        let field = p.start();
        p.bump_any();
        while !p.at(RAngle) && !p.at_eof() {
            p.bump_any();
        }
        p.eat(RAngle);
        field.complete(p, NodeKind::Field);
    }
}

/// `%arg = %value, …` inside parentheses, as `ParamItem`s of the clause `launch` or `ins`.
fn bindings(p: &mut Parser) {
    let field = p.start();
    p.bump_any();
    p.expect(LParen);
    p.delimited(RParen, Some(Comma), |p| {
        let item = p.start();
        p.value_def();
        p.expect(Eq);
        p.value_use();
        item.complete(p, NodeKind::ParamItem);
    });
    field.complete(p, NodeKind::Field);
}

pub(super) fn parse(p: &mut Parser, name: &str) -> Option<CstParserResult> {
    match name {
        n if GETTERS.contains(&n) || matches!(n, "acc.private_local" | "acc.unwrap_private") => {
            p.value_use();
            if p.at(Colon) {
                p.colon_type();
            }
            p.opt_attr_dict();
        }
        "acc.par_width" => {
            if p.at(Percentage) {
                p.value_use();
            }
            clause_list(p);
        }
        "acc.on_device" => {
            p.value_use();
            if p.eat(Colon) {
                p.ty();
                if p.eat(Arrow) {
                    p.ty();
                }
            }
            p.opt_attr_dict();
        }
        "acc.privatize" => {
            if p.at(LParen) {
                p.operands_in(LParen, RParen);
            }
            while p.at(Identifier) && p.nth_at(1, LParen) {
                super::sequential::clause(p, false);
            }
            if p.at(Colon) {
                p.colon_type();
            }
            p.opt_attr_dict();
        }
        "acc.gpu_shared_memory" => {
            if p.at(LParen) {
                p.operands_in(LParen, RParen);
            }
            props(p);
            if p.at(Colon) {
                p.colon_type();
            }
            p.opt_attr_dict();
        }
        // `acc.compute_region launch(%a = %w, …) ins(%b = %v, …) : (types) [-> (types)] { … } [<{…}>]`
        "acc.compute_region" => {
            while p.at(Identifier) && p.nth_at(1, LParen) && matches!(&*p.cur_text(), "launch" | "ins") {
                bindings(p);
            }
            if p.at(Colon) {
                let field = p.start();
                p.bump_any();
                if p.eat(LParen) {
                    p.delimited(RParen, Some(Comma), |p| {
                        p.ty();
                    });
                }
                field.complete(p, NodeKind::Field);
            }
            p.opt_result_types();
            p.region();
            props(p);
            p.opt_attr_dict();
        }
        // `acc.reduction_init %var [bounds(%b…)] <add> : T { … }`
        "acc.reduction_init" => {
            p.value_use();
            if p.at(Identifier) && p.nth_at(1, LParen) {
                super::sequential::clause(p, true);
            }
            operator(p);
            if p.at(Colon) {
                p.colon_type();
            }
            p.region();
            p.opt_attr_dict();
        }
        // `acc.reduction_combine_region %src into %dest : T { … }`
        "acc.reduction_combine_region" => {
            p.value_use();
            p.expect_kw("into");
            p.value_use();
            if p.at(Colon) {
                p.colon_type();
            }
            p.region();
            p.opt_attr_dict();
        }
        n if ACCUMULATE.contains(&n) => {
            p.value_use();
            if !p.opt_keyword("to") {
                p.expect_kw("into");
            }
            p.value_use();
            operator(p);
            while p.at(Identifier) && p.nth_at(1, LParen) {
                super::sequential::clause(p, false);
            }
            if p.eat(Colon) {
                p.ty();
                if p.eat(Arrow) {
                    p.ty();
                }
            }
            p.opt_attr_dict();
        }
        // `acc.reduction_accumulate_array %m bounds(%b) <add> par_dims(…) : T`
        "acc.reduction_accumulate_array" => {
            p.value_use();
            while p.at(Identifier) && p.nth_at(1, LParen) {
                super::sequential::clause(p, true);
            }
            operator(p);
            while p.at(Identifier) && p.nth_at(1, LParen) {
                super::sequential::clause(p, false);
            }
            if p.at(Colon) {
                p.colon_type();
            }
            p.opt_attr_dict();
        }
        _ => return None,
    }
    Some(CstParserResult::Success)
}

/// `<{ … }>`: the properties of an op, kept as its attributes.
fn props(p: &mut Parser) {
    if p.at(LAngle) && p.nth_at(1, LBrace) {
        p.bump_any();
        p.attr_dict();
        p.expect(RAngle);
    }
}

/// The result types a `: (A, B) -> (C)` or `: A -> C` says.
fn written_results(cx: &mut OpConv<'_, '_>) -> Vec<TypeId> {
    match cx.colon_type().and_then(|t| cx.type_of(t).map(|ty| (t, ty))) {
        Some((_, Type::Func(sig))) => sig.outputs.to_vec(),
        Some((t, _)) => vec![t],
        None => Vec::new(),
    }
}

/// The text of the operator written between `<` and `>`.
fn operator_text(cx: &mut OpConv<'_, '_>) {
    let fields: Vec<_> = cx.nodes().into_iter().filter(|&f| cx.kind(f) == NodeKind::Field).collect();
    for f in fields {
        let toks = cx.tokens_of(f);
        if toks.first().map(|&t| cx.token_text(t)).as_deref() == Some("<") {
            let text: String = toks.iter().skip(1).map(|&t| cx.token_text(t)).filter(|t| t != ">").collect();
            let a = cx.str_attr(&text);
            cx.set_attr("reduction_operator", a);
        }
    }
}

pub(super) fn convert(cx: &mut OpConv<'_, '_>, name: &str) -> Option<ConvertResult> {
    let index = cx.intern_type(Type::Index);
    match name {
        n if GETTERS.contains(&n) => {
            let ty = cx.colon_type();
            if let Some(u) = cx.children(cx.node()).into_iter().find(|&c| cx.kind(c) == NodeKind::ValueUse) {
                cx.operand(u, None);
            }
            let _ = ty;
            cx.results(&[index]);
        }
        "acc.private_local" | "acc.unwrap_private" => {
            let result = written_results(cx);
            if let Some(u) = cx.children(cx.node()).into_iter().find(|&c| cx.kind(c) == NodeKind::ValueUse) {
                cx.operand(u, None);
            }
            cx.results(&result);
        }
        "acc.par_width" => {
            let mut tags = Vec::new();
            if let Some(u) = cx.children(cx.node()).into_iter().find(|&c| cx.kind(c) == NodeKind::ValueUse) {
                cx.operand(u, Some(index));
                tags.push("launchArg||0".to_owned());
            }
            collect_clauses_with(cx, tags);
            cx.results(&[index]);
        }
        "acc.on_device" => {
            if let Some(u) = cx.children(cx.node()).into_iter().find(|&c| cx.kind(c) == NodeKind::ValueUse) {
                cx.operand(u, None);
            }
            let i1 = cx.intern_type(Type::Integer(1));
            cx.results(&[i1]);
        }
        "acc.privatize" => {
            let result = written_results(cx);
            let mut tags = Vec::new();
            if let Some(list) = cx.find(NodeKind::OperandList) {
                for _ in cx.operands(list, Some(index)) {
                    tags.push("dynamicSizes||0".to_owned());
                }
            }
            collect_clauses_with(cx, tags);
            cx.results(&result);
        }
        "acc.gpu_shared_memory" => {
            let result = written_results(cx);
            if let Some(list) = cx.find(NodeKind::OperandList) {
                cx.operands(list, Some(index));
            }
            cx.results(&result);
        }
        "acc.compute_region" => {
            // the types after the colon are the types of the `ins`
            let fields: Vec<_> = cx.nodes().into_iter().filter(|&f| cx.kind(f) == NodeKind::Field).collect();
            let mut ins_types: Vec<TypeId> = Vec::new();
            for f in &fields {
                if cx.tokens_of(*f).first().map(|&t| cx.token_text(t)).as_deref() == Some(":") {
                    let kids: Vec<_> = cx.children(*f).into_iter().filter(|&k| matches!(cx.kind(k), NodeKind::BuiltinType | NodeKind::Type | NodeKind::TypeRef)).collect();
                    for k in kids {
                        ins_types.push(cx.ty(k));
                    }
                }
            }
            let mut entry: Vec<(String, TypeId)> = Vec::new();
            let mut tags: Vec<String> = Vec::new();
            let mut seen_ins = 0;
            for f in &fields {
                let word = cx.tokens_of(*f).first().map(|&t| cx.token_text(t)).unwrap_or_default();
                if word != "launch" && word != "ins" {
                    continue;
                }
                let kids: Vec<_> = cx.children(*f).into_iter().filter(|&k| cx.kind(k) == NodeKind::ParamItem).collect();
                for item in kids {
                    let (Some(def), Some(u)) = (cx.find_in(item, NodeKind::ValueDef), cx.find_in(item, NodeKind::ValueUse)) else { continue };
                    let arg: String = cx.tokens_of(def).iter().skip(1).map(|&t| cx.token_text(t)).collect();
                    let ty = if word == "launch" {
                        index
                    } else {
                        seen_ins += 1;
                        ins_types.get(seen_ins - 1).copied().unwrap_or(TypeId::POISON)
                    };
                    cx.operand(u, Some(ty));
                    entry.push((arg, ty));
                    tags.push(format!("{word}||1"));
                }
            }
            super::sequential::set_items(cx, &tags);
            if let Some(region) = cx.find(NodeKind::Region) {
                let r = cx.region_with(region, RegionKind::SsaCfg, &entry);
                cx.ensure_terminator(r, "acc.yield");
            }
            let results = match cx.find(NodeKind::ExprList) {
                Some(l) => cx.types(l),
                None => Vec::new(),
            };
            cx.results(&results);
        }
        "acc.reduction_init" => {
            let result = written_results(cx);
            let mut tags = Vec::new();
            if let Some(u) = cx.children(cx.node()).into_iter().find(|&c| cx.kind(c) == NodeKind::ValueUse) {
                cx.operand(u, None);
                tags.push("var||0".to_owned());
            }
            operator_text(cx);
            collect_clauses_with(cx, tags);
            if let Some(region) = cx.find(NodeKind::Region) {
                let r = cx.region(region);
                cx.ensure_terminator(r, "acc.yield");
            }
            cx.results(&result);
        }
        "acc.reduction_combine_region" => {
            let _ = cx.colon_type();
            for u in cx.children(cx.node()).into_iter().filter(|&c| cx.kind(c) == NodeKind::ValueUse).collect::<Vec<_>>() {
                cx.operand(u, None);
            }
            if let Some(region) = cx.find(NodeKind::Region) {
                let r = cx.region(region);
                cx.ensure_terminator(r, "acc.yield");
            }
            cx.results(&[]);
        }
        n if ACCUMULATE.contains(&n) || n == "acc.reduction_accumulate_array" => {
            let mut tags = Vec::new();
            for u in cx.children(cx.node()).into_iter().filter(|&c| cx.kind(c) == NodeKind::ValueUse).collect::<Vec<_>>() {
                cx.operand(u, None);
                tags.push("operand||0".to_owned());
            }
            operator_text(cx);
            collect_clauses_with(cx, tags);
            cx.results(&[]);
        }
        _ => return None,
    }
    Some(ConvertResult::Success)
}

// MARK: Lowering

pub(super) fn patterns(set: &mut PatternSet) {
    for name in GETTERS {
        set.on(name).named("acc-bounds").run(move |rw, op| getter(rw, op, name));
    }
    set.on("acc.par_width").named("acc-device").run(|rw, op| {
        let value = match sequential_data::operands_of_clause(rw, op, "launchArg").first() {
            Some(&v) => v,
            None => {
                let index = rw.ctx().intern_type(Type::Index);
                int_constant(rw, op, index, 1)
            }
        };
        rw.replace(op, &[value])
    });
    set.on("acc.compute_region").named("acc-device").run(compute_region);
    set.on("acc.gpu_shared_memory").named("acc-device").run(|rw, op| {
        let sizes: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
        let ty = rw.module().value(*rw.results(op).first()?).ty;
        rw.replace_with(op, OpSpec::new("memref.alloca").operands(&sizes).result(ty))
    });
    set.on("acc.privatize").named("acc-device").run(|rw, op| {
        let sizes = sequential_data::operands_of_clause(rw, op, "dynamicSizes");
        let ty = rw.module().value(*rw.results(op).first()?).ty;
        rw.replace_with(op, OpSpec::new("memref.alloca").operands(&sizes).result(ty))
    });
    for name in ["acc.private_local", "acc.unwrap_private"] {
        set.on(name).named("acc-device").run(|rw, op| {
            let v = rw.module().op(op).operands.first()?.value;
            rw.replace(op, &[v])
        });
    }
    set.on("acc.on_device").named("acc-device").run(|rw, op| {
        let v = rw.module().op(op).operands.first()?.value;
        let ty = rw.module().value(v).ty;
        let host = int_constant(rw, op, ty, 2);
        let i1 = rw.ctx().intern_type(Type::Integer(1));
        let id = rw.module().intern_string("eq");
        let p = rw.ctx().intern_attr(AttrValue::Str(id, TokenSpanIndex::INVALID));
        rw.replace_with(op, OpSpec::new("arith.cmpi").operands(&[v, host]).result(i1).attr("predicate", p))
    });
    set.on("acc.reduction_accumulate_array").named("acc-reduction").run(|rw, op| rw.erase(op));
    set.on("acc.reduction_init").named("acc-reduction").run(reduction_init);
    set.on("acc.reduction_combine_region").named("acc-reduction").run(reduction_combine_region);
    set.on("acc.reduction_accumulate").named("acc-reduction").run(|rw, op| accumulate(rw, op, false));
    set.on("acc.reduction_combine").named("acc-reduction").run(|rw, op| accumulate(rw, op, true));
}

fn index_of(rw: &mut Rewriter<'_, '_>, anchor: OpId, v: ValueId) -> ValueId {
    let index = rw.ctx().intern_type(Type::Index);
    if rw.module().value(v).ty == index {
        return v;
    }
    let made = rw.create_before(anchor, OpSpec::new("arith.index_cast").operand(v).result(index));
    rw.results(made)[0]
}

fn getter(rw: &mut Rewriter<'_, '_>, op: OpId, name: &str) -> Option<()> {
    let bounds = rw.module().op(op).operands.first()?.value;
    let def = rw.m().defined_by(bounds, "acc.bounds")?;
    let index = rw.ctx().intern_type(Type::Index);
    let get = |rw: &mut Rewriter<'_, '_>, clause: &str| -> Option<ValueId> {
        let v = *sequential_data::operands_of_clause(rw, def, clause).first()?;
        Some(index_of(rw, op, v))
    };
    let lower = get(rw, "lowerbound");
    let upper = get(rw, "upperbound");
    let extent = get(rw, "extent");
    let stride = get(rw, "stride");
    let zero = |rw: &mut Rewriter<'_, '_>| int_constant(rw, op, index, 0);
    let one = |rw: &mut Rewriter<'_, '_>| int_constant(rw, op, index, 1);
    let lb = match lower {
        Some(v) => v,
        None => zero(rw),
    };
    let sub = |rw: &mut Rewriter<'_, '_>, name: &'static str, a: ValueId, b: ValueId| {
        let made = rw.create_before(op, OpSpec::new(name).operands(&[a, b]).result(index));
        rw.results(made)[0]
    };
    let value = match name {
        "acc.get_lowerbound" => lb,
        "acc.get_stride" => match stride {
            Some(v) => v,
            None => one(rw),
        },
        "acc.get_extent" => match (extent, upper) {
            (Some(e), _) => e,
            (None, Some(u)) => {
                let d = sub(rw, "arith.subi", u, lb);
                let o = one(rw);
                sub(rw, "arith.addi", d, o)
            }
            _ => return None,
        },
        _ => match (upper, extent) {
            (Some(u), _) => u,
            (None, Some(e)) => {
                let s = sub(rw, "arith.addi", lb, e);
                let o = one(rw);
                sub(rw, "arith.subi", s, o)
            }
            _ => return None,
        },
    };
    rw.replace(op, &[value])
}

fn compute_region(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let region = *rw.module().op(op).regions.first()?;
    let block = *rw.blocks_of(region).first()?;
    let params = rw.block_args(block);
    let operands: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
    if params.len() != operands.len() {
        return None;
    }
    for (p, v) in params.iter().zip(&operands) {
        rw.replace_all_uses(*p, *v);
    }
    let types: Vec<TypeId> = rw.results(op).iter().map(|&r| rw.module().value(r).ty).collect();
    let mut spec = OpSpec::new("scf.execute_region");
    for t in &types {
        spec = spec.result(*t);
    }
    let made = rw.create_before(op, spec);
    let (_, inner) = rw.create_region(made, &[]);
    let end = rw.create_at_end(inner, OpSpec::new("scf.yield"));
    let ops: Vec<OpId> = rw.module().block_ops(block).collect();
    let (&last, rest) = ops.split_last()?;
    let given: Vec<ValueId> = rw.module().op(last).operands.iter().map(|u| u.value).collect();
    for &o in rest {
        rw.move_before(o, end)?;
    }
    rw.modify(end, |m| m.set_operands(&given))?;
    let results = rw.results(made).to_vec();
    rw.replace(op, &results)
}

/// The region of an op that is run in place: its ops (all but the terminator) before `op`; the values the terminator gives.
fn run_region(rw: &mut Rewriter<'_, '_>, op: OpId, args: &[ValueId]) -> Option<Vec<ValueId>> {
    let region = *rw.module().op(op).regions.first()?;
    let block = *rw.blocks_of(region).first()?;
    let params = rw.block_args(block);
    for (p, v) in params.iter().zip(args) {
        rw.replace_all_uses(*p, *v);
    }
    let ops: Vec<OpId> = rw.module().block_ops(block).collect();
    let (&last, inner) = ops.split_last()?;
    let given: Vec<ValueId> = rw.module().op(last).operands.iter().map(|u| u.value).collect();
    for &o in inner {
        rw.move_before(o, op)?;
    }
    Some(given)
}

fn reduction_init(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let var = *sequential_data::operands_of_clause(rw, op, "var").first()?;
    let given = run_region(rw, op, &[var])?;
    rw.replace(op, &[*given.first()?])
}

fn reduction_combine_region(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let args: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
    run_region(rw, op, &args)?;
    rw.erase(op)
}

fn is_float(rw: &Rewriter<'_, '_>, ty: TypeId) -> bool {
    matches!(rw.ctx().get_type(ty.base()), Some(Type::Float(_)))
}

/// `a <op> b` for the operator of a reduction.
fn combine(rw: &mut Rewriter<'_, '_>, anchor: OpId, operator: &str, a: ValueId, b: ValueId, ty: TypeId) -> Option<ValueId> {
    let float = is_float(rw, ty);
    let name = match (operator, float) {
        ("add", false) => "arith.addi",
        ("add", true) => "arith.addf",
        ("mul", false) => "arith.muli",
        ("mul", true) => "arith.mulf",
        ("max", false) => "arith.maxsi",
        ("max", true) => "arith.maximumf",
        ("min", false) => "arith.minsi",
        ("min", true) => "arith.minimumf",
        ("iand" | "and" | "land", false) => "arith.andi",
        ("ior" | "or" | "lor", false) => "arith.ori",
        ("ieor" | "xor" | "neqv", false) => "arith.xori",
        ("eqv", false) => {
            let x = rw.create_before(anchor, OpSpec::new("arith.xori").operands(&[a, b]).result(ty));
            let x = rw.results(x)[0];
            let all = int_constant(rw, anchor, ty, -1);
            let made = rw.create_before(anchor, OpSpec::new("arith.xori").operands(&[x, all]).result(ty));
            return Some(rw.results(made)[0]);
        }
        _ => return None,
    };
    let made = rw.create_before(anchor, OpSpec::new(name).operands(&[a, b]).result(ty));
    Some(rw.results(made)[0])
}

/// `acc.reduction_accumulate %v to %m <op>` (`m = m op v`) and `acc.reduction_combine %src into %dest <op>` (`dest = dest op src`; every element of an array).
fn accumulate(rw: &mut Rewriter<'_, '_>, op: OpId, whole: bool) -> Option<()> {
    let operator = sequential_data::text_attr(rw, op, "reduction_operator")?;
    let [first, second] = <[ValueId; 2]>::try_from(rw.module().op(op).operands.iter().map(|u| u.value).collect::<Vec<_>>()).ok()?;
    let target = second;
    let ty = rw.module().value(target).ty.base();
    let (elem, dims) = match rw.ctx().get_type(ty)?.clone() {
        Type::Memref { elem, dims, .. } => (elem, dims),
        _ => return None,
    };
    // the loops over the elements of an array
    let index = rw.ctx().intern_type(Type::Index);
    let mut ivs: Vec<ValueId> = Vec::new();
    let mut blocks = Vec::new();
    let zero = int_constant(rw, op, index, 0);
    let one = int_constant(rw, op, index, 1);
    for (d, dim) in dims.iter().enumerate() {
        let Dim::Fixed(n) = dim else { return None };
        let n = int_constant(rw, op, index, i128::from(*n));
        let _ = d;
        let spec = OpSpec::new("scf.for").operands(&[zero, n, one]);
        let made = match blocks.last() {
            None => rw.create_before(op, spec),
            Some(&b) => rw.create_at_end(b, spec),
        };
        let (_, body) = rw.create_region(made, &[index]);
        ivs.push(rw.block_args(body)[0]);
        blocks.push(body);
    }
    let end = match blocks.last() {
        Some(&b) => rw.create_at_end(b, OpSpec::new("scf.yield")),
        None => op,
    };
    let at = |rw: &mut Rewriter<'_, '_>, m: ValueId| {
        let mut args = vec![m];
        args.extend(ivs.iter().copied());
        let made = rw.create_before(end, OpSpec::new("memref.load").operands(&args).result(elem));
        rw.results(made)[0]
    };
    let current = at(rw, target);
    // `acc.reduction_accumulate` has a scalar to take in; the other has the elements of the source
    let incoming = if whole { at(rw, first) } else { first };
    let value = combine(rw, end, &operator, current, incoming, elem)?;
    let mut args = vec![value, target];
    args.extend(ivs.iter().copied());
    rw.create_before(end, OpSpec::new("memref.store").operands(&args));
    for &b in blocks.iter().rev().skip(1) {
        rw.create_at_end(b, OpSpec::new("scf.yield"));
    }
    rw.erase(op)
}
