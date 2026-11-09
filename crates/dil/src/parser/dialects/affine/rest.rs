//! The rest of MLIR's affine ops: `prefetch`, `linearize_index`, `delinearize_index`, `vector_load`, `vector_store`,
//! `parallel`, `dma_start` and `dma_wait`. Like `more.rs` they write a map out in full (`#affine.map<…>(%dims)[%symbols]`)
//! instead of MLIR's inline subscripts, and they lower to the dialects below.
//!
//! ```text
//! affine.prefetch %m, #affine.map<(d0) -> (d0 + 8)>(%i), read, locality<3>, data : memref<?xf32>
//! %k = affine.linearize_index [%i, %j] by (3, 4)                 i * 4 + j: the first size only bounds
//! %a, %b = affine.delinearize_index %k into (3, 4)               k floordiv 4, k mod 4
//! %v = affine.vector_load %m, #affine.map<(d0) -> (d0 * 4)>(%i) : memref<?xf32>, vector<4xf32>
//! affine.vector_store %v, %m, #affine.map<(d0) -> (d0 * 4)>(%i) : memref<?xf32>, vector<4xf32>
//! affine.parallel (%i, %j) = (0, %a) to (8, %n) step (1, 2) { … }       bounds are integers or index values
//! affine.dma_start %src, #map(%i), %dst, #map(%j), %tag, #map(%k), %n : memref<64xf32>, memref<64xf32>, memref<1xi32>
//! affine.dma_wait %tag, #map(%k), %n : memref<1xi32>
//! ```
//!
//! `parallel` can reduce: `affine.parallel (%i) = (0) to (%n) reduce ("addf") -> (f32) { … affine.yield %x : f32 }` combines
//! what each iteration yields with the named operation (`addf mulf addi muli andi ori maxs mins maxu minu maximumf minimumf maxnumf minnumf assign`; a float maximum starts from minus infinity). It lowers to an
//! `scf.parallel` with the identity of each operation as its start and an `scf.reduce` region for each.

use std::fmt;

use dark_lang_diagnostics::errors::diganostic_error::{InvalidAffine, UnexpectedOperandCount};

use crate::lexer::tokens::IrTokenKind::{
    Comma, Eq, IntLiteral, LAngle, LBracket, LParen, Percentage, RAngle, RBracket, RParen,
};
use crate::parser::{
    convert::dialect::{ConvertResult, Item, OpConv},
    cst::{dialect::CstParserResult, node::NodeKind, parser::Parser},
    dialects::shaped::{Kind, colon_shaped},
    ir::{
        attr::AttrValue,
        context::Context,
        dumper::Writer,
        ids::{OpId, ValueId},
        loc::TokenSpanIndex,
        module::Module,
        op::{Op, RegionKind},
        types::Type,
    },
    rewrite::{OpSpec, Outcome, PatternSet, Rewriter},
};

use super::{
    AffineMapId, AffineStore,
    convert::MAP,
    lower::Emit,
    more::{
        attr_of, attribute_and_operands, described, evaluated_with, map_operands, map_part,
        operands_of, payload, subscripts_or_map,
    },
};

// MARK: Syntax

/// `(a, b, c)`: each an integer or a value.
fn bounds(p: &mut Parser) {
    let m = p.start();
    if p.expect(LParen) {
        p.delimited(RParen, Some(Comma), |p| {
            if p.at(Percentage) {
                p.value_use();
            } else {
                p.attr_value_untyped();
            }
        });
    }
    m.complete(p, NodeKind::ExprList);
}

/// `(%i, %j)`: the induction variables.
fn names(p: &mut Parser) {
    let m = p.start();
    if p.expect(LParen) {
        p.delimited(RParen, Some(Comma), |p| {
            p.value_def();
        });
    }
    m.complete(p, NodeKind::ParamList);
}

/// `(3, 4)`: the sizes of a basis.
fn basis(p: &mut Parser) {
    let m = p.start();
    if p.expect(LParen) {
        p.delimited(RParen, Some(Comma), |p| {
            p.attr_value_untyped();
        });
    }
    m.complete(p, NodeKind::ExprList);
}

pub(super) fn parse(p: &mut Parser, name: &str) -> Option<CstParserResult> {
    match name {
        "affine.prefetch" => {
            p.value_use();
            subscripts_or_map(p);
            p.expect(Comma);
            p.expect(crate::lexer::tokens::IrTokenKind::Identifier);
            p.expect(Comma);
            p.expect_kw("locality");
            p.expect(LAngle);
            p.expect(IntLiteral);
            p.expect(RAngle);
            p.expect(Comma);
            p.expect(crate::lexer::tokens::IrTokenKind::Identifier);
            p.colon_type();
        }
        "affine.linearize_index" => {
            p.operands_in(LBracket, RBracket);
            p.expect_kw("by");
            basis(p);
        }
        "affine.delinearize_index" => {
            p.value_use();
            p.expect_kw("into");
            basis(p);
        }
        "affine.vector_load" => {
            p.value_use();
            subscripts_or_map(p);
            p.colon_types();
        }
        "affine.vector_store" => {
            p.value_use();
            p.expect(Comma);
            p.value_use();
            subscripts_or_map(p);
            p.colon_types();
        }
        "affine.parallel" => {
            names(p);
            p.expect(Eq);
            bounds(p);
            p.expect_kw("to");
            bounds(p);
            if p.opt_keyword("step") {
                bounds(p);
            }
            if p.opt_keyword("reduce") {
                let m = p.start();
                if p.expect(LParen) {
                    p.delimited(RParen, Some(Comma), |p| {
                        p.attr_value_untyped();
                    });
                }
                m.complete(p, NodeKind::ParamList);
                p.opt_result_types();
            }
            p.region();
            p.opt_attributes();
        }
        "affine.dma_start" => {
            for _ in 0..3 {
                p.value_use();
                p.expect(Comma);
                map_operands(p);
                p.expect(Comma);
            }
            p.value_use();
            p.colon_types();
        }
        "affine.dma_wait" => {
            p.value_use();
            p.expect(Comma);
            map_operands(p);
            p.expect(Comma);
            p.value_use();
            p.colon_type();
        }
        _ => return None,
    }
    Some(CstParserResult::Success)
}

// MARK: Conversion

/// The integers of the `ExprList` that holds a basis.
fn basis_of(cx: &mut OpConv) -> Vec<AttrValue> {
    let Some(list) = cx.find(NodeKind::ExprList) else {
        return Vec::new();
    };
    let nodes: Vec<_> = cx
        .children(list)
        .into_iter()
        .filter(|&n| cx.kind(n) == NodeKind::AttrValue)
        .collect();
    nodes
        .into_iter()
        .filter_map(|n| {
            let a = cx.attr(n);
            cx.ctx().get_attr(a).cloned()
        })
        .filter(|a| matches!(a, AttrValue::Int(..)))
        .collect()
}

fn leading_uses(cx: &OpConv) -> Vec<crate::parser::cst::NodeId> {
    cx.nodes()
        .into_iter()
        .filter(|&n| cx.kind(n) == NodeKind::ValueUse)
        .collect()
}

pub(super) fn convert(cx: &mut OpConv, name: &str) -> Option<ConvertResult> {
    let index = cx.intern_type(Type::Index);
    match name {
        "affine.prefetch" => {
            use dark_lang_diagnostics::errors::diganostic_error::UnknownPredicate;
            let Some((ty, shaped)) = colon_shaped(cx, name, Kind::Memref) else {
                return Some(ConvertResult::Success);
            };
            if let Some(&m) = leading_uses(cx).first() {
                cx.operand(m, Some(ty));
            }
            if let Some((_, _, id)) = attribute_and_operands(cx, name, "map", MAP) {
                {
                    let results = cx
                        .ctx()
                        .extension::<AffineStore>()
                        .map(AffineMapId::new(id as i32))
                        .results
                        .len();
                    if results != shaped.rank() {
                        let at = cx.at();
                        cx.error(
                            at,
                            UnexpectedOperandCount::diag(
                                "affine.prefetch map results",
                                &shaped.rank().to_string(),
                                results,
                            ),
                        );
                    }
                }
            }
            let words: Vec<String> = cx.tokens().iter().map(|&t| cx.token_text(t)).collect();
            let pick =
                |wanted: &[&str]| words.iter().find(|w| wanted.contains(&w.as_str())).cloned();
            match pick(&["read", "write"]) {
                Some(w) => {
                    let v = cx.intern_attr(AttrValue::Bool(w == "write", TokenSpanIndex::INVALID));
                    cx.set_attr("is_write", v);
                }
                None => {
                    let at = cx.at();
                    cx.error(at, UnknownPredicate::diag("(none)", name, "read, write"));
                }
            }
            match pick(&["data", "instr"]) {
                Some(w) => {
                    let v = cx.intern_attr(AttrValue::Bool(w == "data", TokenSpanIndex::INVALID));
                    cx.set_attr("is_data_cache", v);
                }
                None => {
                    let at = cx.at();
                    cx.error(at, UnknownPredicate::diag("(none)", name, "data, instr"));
                }
            }
            if let Some(n) = words
                .iter()
                .find(|w| !w.is_empty() && w.chars().all(|c| c.is_ascii_digit()))
                .and_then(|w| w.parse::<i128>().ok())
            {
                let id = cx.int_id(n);
                let v = cx.intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
                cx.set_attr("locality_hint", v);
            }
            cx.results(&[]);
        }
        "affine.linearize_index" => {
            let sizes = basis_of(cx);
            if let Some(list) = cx.find(NodeKind::OperandList) {
                let got = cx.operands(list, Some(index)).len();
                if got != sizes.len() {
                    let at = cx.at();
                    cx.error(
                        at,
                        UnexpectedOperandCount::diag(
                            "affine.linearize_index operands",
                            &sizes.len().to_string(),
                            got,
                        ),
                    );
                }
            }
            let list = cx.intern_attr(AttrValue::List(sizes, TokenSpanIndex::INVALID));
            cx.set_attr("basis", list);
            cx.results(&[index]);
        }
        "affine.delinearize_index" => {
            let sizes = basis_of(cx);
            if let Some(&v) = leading_uses(cx).first() {
                cx.operand(v, Some(index));
            }
            let n = sizes.len();
            let list = cx.intern_attr(AttrValue::List(sizes, TokenSpanIndex::INVALID));
            cx.set_attr("basis", list);
            cx.results(&vec![index; n]);
        }
        "affine.vector_load" | "affine.vector_store" => {
            let store = name == "affine.vector_store";
            let tys = cx.colon_types();
            let [memory, vector] = tys[..] else {
                let at = cx.at();
                cx.error(
                    at,
                    UnexpectedOperandCount::diag(
                        name,
                        "2 types (the memref and the vector)",
                        tys.len(),
                    ),
                );
                return Some(ConvertResult::Success);
            };
            let Some(shaped) =
                crate::parser::dialects::shaped::shaped(cx.ctx(), memory, Kind::Memref)
            else {
                let at = cx.at();
                cx.error(at, InvalidAffine::diag(&format!("{name} needs a memref")));
                return Some(ConvertResult::Success);
            };
            let uses = leading_uses(cx);
            if store {
                if let (Some(&v), Some(&m)) = (uses.first(), uses.get(1)) {
                    cx.operand(v, Some(vector));
                    cx.operand(m, Some(memory));
                }
            } else if let Some(&m) = uses.first() {
                cx.operand(m, Some(memory));
            }
            if let Some((_, _, id)) = attribute_and_operands(cx, name, "map", MAP) {
                {
                    let results = cx
                        .ctx()
                        .extension::<AffineStore>()
                        .map(AffineMapId::new(id as i32))
                        .results
                        .len();
                    if results != shaped.rank() {
                        let at = cx.at();
                        cx.error(
                            at,
                            UnexpectedOperandCount::diag(
                                &format!("{name} map results"),
                                &shaped.rank().to_string(),
                                results,
                            ),
                        );
                    }
                }
            }
            cx.results(&if store { Vec::new() } else { vec![vector] });
        }
        "affine.parallel" => parallel(cx),
        "affine.dma_start" | "affine.dma_wait" => dma(cx, name),
        _ => return None,
    }
    Some(ConvertResult::Success)
}

/// The reductions `affine.parallel` knows, and what each starts from (`None`: the type decides).
const REDUCTIONS: &[&str] = &[
    "addf", "mulf", "addi", "muli", "andi", "ori", "maxs", "mins", "maxu", "minu", "maximumf",
    "minimumf", "maxnumf", "minnumf", "assign",
];

/// `affine.parallel (%i, %j) = (0, %a) to (8, %n) [step (1, 2)] [reduce ("addf") -> (f32)] { … }`
fn parallel(cx: &mut OpConv) {
    let index = cx.intern_type(Type::Index);
    let unit = |cx: &mut OpConv| {
        let u = cx.intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID));
        cx.ctx()
            .get_attr(u)
            .cloned()
            .unwrap_or(AttrValue::Unit(TokenSpanIndex::INVALID))
    };
    let lists = cx.find_all(NodeKind::ParamList);
    let names: Vec<String> = lists
        .first()
        .map(|&l| {
            cx.children(l)
                .into_iter()
                .filter(|&n| cx.kind(n) == NodeKind::ValueDef)
                .map(|d| {
                    cx.tokens_of(d)
                        .iter()
                        .skip(1)
                        .map(|&t| cx.token_text(t))
                        .collect::<String>()
                })
                .collect()
        })
        .unwrap_or_default();
    let reductions: Vec<AttrValue> = lists
        .get(1)
        .map(|&l| {
            let nodes: Vec<_> = cx
                .children(l)
                .into_iter()
                .filter(|&n| cx.kind(n) == NodeKind::AttrValue)
                .collect();
            nodes
                .into_iter()
                .filter_map(|n| {
                    let a = cx.attr(n);
                    cx.ctx().get_attr(a).cloned()
                })
                .collect()
        })
        .unwrap_or_default();
    let has_step = cx.tokens().iter().any(|&t| cx.token_text(t) == "step");
    let bound_lists = 2 + usize::from(has_step);
    let expr_lists = cx.find_all(NodeKind::ExprList);
    let at = cx.at();
    for (slot, key) in ["lower_bounds", "upper_bounds", "steps"]
        .into_iter()
        .enumerate()
    {
        let Some(&list) = expr_lists.get(slot).filter(|_| slot < bound_lists) else {
            if slot == 2 {
                // no step: one in every dimension
                let one = cx.int_id(1);
                let items = vec![AttrValue::Int(one, TokenSpanIndex::INVALID); names.len()];
                let v = cx.intern_attr(AttrValue::List(items, TokenSpanIndex::INVALID));
                cx.set_attr(key, v);
            }
            continue;
        };
        let mut items = Vec::new();
        for n in cx.children(list) {
            match cx.kind(n) {
                NodeKind::AttrValue => {
                    let a = cx.attr(n);
                    items.push(
                        cx.ctx()
                            .get_attr(a)
                            .cloned()
                            .unwrap_or(AttrValue::Unit(TokenSpanIndex::INVALID)),
                    );
                }
                NodeKind::ValueUse if slot < 2 => {
                    cx.operand(n, Some(index));
                    items.push(unit(cx));
                }
                NodeKind::ValueUse => {
                    let there = cx.loc_of(n);
                    cx.unsupported(there, "a step that is not a constant");
                }
                _ => {}
            }
        }
        if items.len() != names.len() {
            cx.error(
                at,
                UnexpectedOperandCount::diag(
                    &format!("affine.parallel {key}"),
                    &format!("{} (one per induction variable)", names.len()),
                    items.len(),
                ),
            );
        }
        let v = cx.intern_attr(AttrValue::List(items, TokenSpanIndex::INVALID));
        cx.set_attr(key, v);
    }
    // what comes out: one value for each reduction
    let types = {
        let mut found = Vec::new();
        let mut skipped = 0;
        for node in cx.nodes() {
            let kind = cx.kind(node);
            if kind == NodeKind::ExprList {
                if skipped < bound_lists {
                    skipped += 1;
                    continue;
                }
                found = cx.types(node);
                break;
            }
            if matches!(
                kind,
                NodeKind::BuiltinType | NodeKind::Type | NodeKind::TypeRef | NodeKind::FuncType
            ) {
                found = cx.types(node);
                break;
            }
        }
        found
    };
    if reductions.len() != types.len() {
        cx.error(
            at,
            UnexpectedOperandCount::diag(
                "affine.parallel results",
                &format!("{} (one per reduction)", reductions.len()),
                types.len(),
            ),
        );
    }
    let spelled: Vec<String> = lists
        .get(1)
        .map(|&l| {
            let nodes: Vec<_> = cx
                .children(l)
                .into_iter()
                .filter(|&n| cx.kind(n) == NodeKind::AttrValue)
                .collect();
            nodes
                .into_iter()
                .map(|n| cx.text_of(n).trim().trim_matches('"').to_owned())
                .collect()
        })
        .unwrap_or_default();
    for name in &spelled {
        if !REDUCTIONS.contains(&name.as_str()) {
            cx.unsupported(
                at,
                &format!("a reduction other than {}", REDUCTIONS.join(", ")),
            );
        }
    }
    let list = cx.intern_attr(AttrValue::List(reductions, TokenSpanIndex::INVALID));
    cx.set_attr("reductions", list);
    if let Some(region) = cx.find(NodeKind::Region) {
        let entry: Vec<(String, _)> = names.into_iter().map(|n| (n, index)).collect();
        let r = cx.region_with(region, RegionKind::SsaCfg, &entry);
        cx.ensure_terminator(r, "affine.yield");
    }
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
    cx.results(&types);
}

/// `affine.dma_start %src, #m(…), %dst, #m(…), %tag, #m(…), %n : S, D, T` and `affine.dma_wait %tag, #m(…), %n : T`: the
/// operands are in the order of the text, each memref followed by what its map takes.
fn dma(cx: &mut OpConv, name: &str) {
    let index = cx.intern_type(Type::Index);
    let start = name == "affine.dma_start";
    let tys = cx.colon_types();
    let wanted = if start { 3 } else { 1 };
    if tys.len() != wanted {
        let at = cx.at();
        cx.error(
            at,
            UnexpectedOperandCount::diag(name, &format!("{wanted} memref types"), tys.len()),
        );
        return;
    }
    let keys: &[&str] = if start {
        &["src_map", "dst_map", "tag_map"]
    } else {
        &["tag_map"]
    };
    let store = cx.ctx().extension::<AffineStore>();
    let (mut memrefs, mut maps) = (0usize, 0usize);
    // the lists the last map still wants: dimensions, then symbols
    let mut pending: std::collections::VecDeque<(usize, &'static str)> =
        std::collections::VecDeque::new();
    let at = cx.at();
    for item in cx.items() {
        let Item::Node(n) = item else { continue };
        match cx.kind(n) {
            NodeKind::ValueUse => {
                // a memref first, and after the maps the count
                let ty = if memrefs < wanted {
                    Some(tys[memrefs])
                } else {
                    Some(index)
                };
                memrefs += 1;
                cx.operand(n, ty);
            }
            NodeKind::AttrValue => {
                let attr = cx.attr(n);
                let Some(id) = payload(cx, attr, MAP) else {
                    if !matches!(cx.ctx().get_attr(attr), Some(AttrValue::Unit(_))) {
                        cx.error(
                            at,
                            InvalidAffine::diag(&format!("{name} needs affine maps")),
                        );
                    }
                    return;
                };
                let Some(&key) = keys.get(maps) else { return };
                cx.set_attr(key, attr);
                maps += 1;
                let map = store.map(AffineMapId::new(id as i32));
                pending.push_back((map.dims as usize, "dimensions"));
                if map.symbols > 0 {
                    pending.push_back((map.symbols as usize, "symbols"));
                }
            }
            NodeKind::OperandList => {
                let got = cx.operands(n, Some(index)).len();
                if let Some((want, what)) = pending.pop_front() {
                    if got != want {
                        cx.error(
                            at,
                            UnexpectedOperandCount::diag(
                                &format!("{name} {what}"),
                                &want.to_string(),
                                got,
                            ),
                        );
                    }
                }
            }
            _ => {}
        }
    }
    cx.results(&[]);
}

// MARK: Printing

fn types_of(
    w: &mut Writer<'_>,
    ctx: &Context,
    module: &Module,
    op: &Op,
    operands: &[usize],
) -> fmt::Result {
    for (i, &at) in operands.iter().enumerate() {
        if i != 0 {
            w.write_str(", ")?;
        }
        w.write_type(ctx, module, module.value(op.operands[at].value).ty)?;
    }
    Ok(())
}

fn ints(module: &Module, ctx: &Context, op: &Op, key: &str) -> Option<Vec<String>> {
    let AttrValue::List(items, _) = attr_of(ctx, module, op, key)? else {
        return None;
    };
    Some(
        items
            .iter()
            .map(|a| match a {
                AttrValue::Int(id, _) => module
                    .get_int(*id)
                    .map_or("?".to_owned(), |n| n.to_string()),
                _ => "_".to_owned(),
            })
            .collect(),
    )
}

pub(super) fn dump(
    w: &mut Writer<'_>,
    ctx: &Context,
    module: &Module,
    op: &Op,
) -> Option<fmt::Result> {
    let name = module.get_string(op.name);
    let mlir = w.mlir();
    // none of these is written as MLIR writes it: the generic form is
    if mlir {
        return None;
    }
    match name {
        "affine.prefetch" => {
            let (dims, symbols, text) = described(mlir, ctx, module, op, "map", MAP)?;
            if op.operands.len() != 1 + dims + symbols {
                return None;
            }
            let get = |key: &str| attr_of(ctx, module, op, key);
            let write = matches!(get("is_write"), Some(AttrValue::Bool(true, _)));
            let data = !matches!(get("is_data_cache"), Some(AttrValue::Bool(false, _)));
            let locality = match get("locality_hint") {
                Some(AttrValue::Int(id, _)) => module.get_int(*id).map_or(3, |n| n as i64),
                _ => 3,
            };
            Some((|| {
                w.write_str("affine.prefetch ")?;
                w.write_uses(module, &op.operands[..1])?;
                w.write_str(", ")?;
                map_part(w, module, op, 1, dims, symbols, &text)?;
                write!(
                    w,
                    ", {}, locality<{locality}>, {} : ",
                    if write { "write" } else { "read" },
                    if data { "data" } else { "instr" }
                )?;
                w.write_type(ctx, module, module.value(op.operands[0].value).ty)
            })())
        }
        "affine.linearize_index" => {
            let sizes = ints(module, ctx, op, "basis")?;
            if op.operands.len() != sizes.len() || op.results.len() != 1 {
                return None;
            }
            Some((|| {
                w.write_str("affine.linearize_index [")?;
                w.write_uses(module, &op.operands)?;
                write!(w, "] by ({})", sizes.join(", "))
            })())
        }
        "affine.delinearize_index" => {
            let sizes = ints(module, ctx, op, "basis")?;
            if op.operands.len() != 1 || op.results.len() != sizes.len() {
                return None;
            }
            Some((|| {
                w.write_str("affine.delinearize_index ")?;
                w.write_uses(module, &op.operands)?;
                write!(w, " into ({})", sizes.join(", "))
            })())
        }
        "affine.vector_load" | "affine.vector_store" => {
            let store = name == "affine.vector_store";
            let leading = if store { 2 } else { 1 };
            let (dims, symbols, text) = described(mlir, ctx, module, op, "map", MAP)?;
            if op.operands.len() != leading + dims + symbols {
                return None;
            }
            let memory = module.value(op.operands[leading - 1].value).ty;
            let vector = if store {
                module.value(op.operands[0].value).ty
            } else {
                module.value(op.results.first()?.0).ty
            };
            Some((|| {
                w.write_str(name)?;
                w.write_str(" ")?;
                w.write_uses(module, &op.operands[..leading])?;
                w.write_str(", ")?;
                map_part(w, module, op, leading, dims, symbols, &text)?;
                w.write_str(" : ")?;
                w.write_type(ctx, module, memory)?;
                w.write_str(", ")?;
                w.write_type(ctx, module, vector)
            })())
        }
        "affine.parallel" => {
            let region = *op.regions.first()?;
            let entry = *module.region(region).blocks.first()?;
            let (lower, upper, steps) = (
                ints(module, ctx, op, "lower_bounds")?,
                ints(module, ctx, op, "upper_bounds")?,
                ints(module, ctx, op, "steps")?,
            );
            let ivs = &module.block(entry).args;
            if lower.len() != ivs.len() || upper.len() != ivs.len() || steps.len() != ivs.len() {
                return None;
            }
            let mut values = op.operands.iter();
            let mut list = |w: &mut Writer<'_>, items: &[String]| -> fmt::Result {
                w.write_str("(")?;
                for (i, item) in items.iter().enumerate() {
                    if i != 0 {
                        w.write_str(", ")?;
                    }
                    if item == "_" {
                        if let Some(u) = values.next() {
                            w.write_uses(module, std::slice::from_ref(u))?;
                        }
                    } else {
                        w.write_str(item)?;
                    }
                }
                w.write_str(")")
            };
            Some((|| {
                w.write_str("affine.parallel (")?;
                for (i, iv) in ivs.iter().enumerate() {
                    if i != 0 {
                        w.write_str(", ")?;
                    }
                    w.write_value_ref(module, *iv)?;
                }
                w.write_str(") = ")?;
                list(w, &lower)?;
                w.write_str(" to ")?;
                list(w, &upper)?;
                if steps.iter().any(|s| s != "1") {
                    w.write_str(" step ")?;
                    list(w, &steps)?;
                }
                if let Some(AttrValue::List(kinds, _)) = attr_of(ctx, module, op, "reductions") {
                    if !kinds.is_empty() {
                        w.write_str(" reduce (")?;
                        for (i, k) in kinds.iter().enumerate() {
                            if i != 0 {
                                w.write_str(", ")?;
                            }
                            if let AttrValue::Str(id, _) = k {
                                write!(w, "\"{}\"", module.get_string(*id))?;
                            }
                        }
                        w.write_str(") -> (")?;
                        for (i, (r, _)) in op.results.iter().enumerate() {
                            if i != 0 {
                                w.write_str(", ")?;
                            }
                            w.write_type(ctx, module, module.value(*r).ty)?;
                        }
                        w.write_str(")")?;
                    }
                }
                w.write_str(" ")?;
                w.write_region_body(ctx, module, region, false, Some("affine.yield"))
            })())
        }
        "affine.dma_start" | "affine.dma_wait" => {
            let start = name == "affine.dma_start";
            let keys: &[&str] = if start {
                &["src_map", "dst_map", "tag_map"]
            } else {
                &["tag_map"]
            };
            let maps: Vec<(usize, usize, String)> = keys
                .iter()
                .map(|k| described(mlir, ctx, module, op, k, MAP))
                .collect::<Option<_>>()?;
            let used: usize = maps.iter().map(|(d, s, _)| 1 + d + s).sum::<usize>() + 1;
            if op.operands.len() != used {
                return None;
            }
            Some((|| {
                w.write_str(name)?;
                w.write_str(" ")?;
                let mut at = 0;
                let mut memrefs = Vec::new();
                for (d, s, text) in &maps {
                    memrefs.push(at);
                    w.write_uses(module, &op.operands[at..at + 1])?;
                    w.write_str(", ")?;
                    map_part(w, module, op, at + 1, *d, *s, text)?;
                    w.write_str(", ")?;
                    at += 1 + d + s;
                }
                w.write_uses(module, &op.operands[at..])?;
                w.write_str(" : ")?;
                types_of(w, ctx, module, op, &memrefs)
            })())
        }
        _ => None,
    }
}

// MARK: Lowering

pub(super) fn patterns(set: &mut PatternSet) {
    set.on("affine.prefetch")
        .named("affine-prefetch-to-memref")
        .run(lower_prefetch);
    set.on("affine.linearize_index")
        .named("affine-linearize-to-arith")
        .run(lower_linearize);
    set.on("affine.delinearize_index")
        .named("affine-delinearize-to-arith")
        .run(lower_delinearize);
    set.on("affine.vector_load")
        .named("affine-vector-load-to-vector")
        .run(lower_vector_load);
    set.on("affine.vector_store")
        .named("affine-vector-store-to-vector")
        .run(lower_vector_store);
    set.on("affine.parallel")
        .named("affine-parallel-to-scf")
        .run(lower_parallel);
    set.on("affine.dma_start")
        .named("affine-dma-start-to-memref")
        .run(lower_dma_start);
    set.on("affine.dma_wait")
        .named("affine-dma-wait-to-memref")
        .run(lower_dma_wait);
}

fn lower_prefetch(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let memref = *operands_of(rw, op).first()?;
    let indices = evaluated_with(rw, op, "map", 1)?;
    let mut spec = OpSpec::new("memref.prefetch")
        .operand(memref)
        .operands(&indices);
    for key in ["is_write", "is_data_cache", "locality_hint"] {
        if let Some(v) = rw.m().attr(op, key).cloned() {
            let id = rw.ctx().intern_attr(v);
            spec = spec.attr(key, id);
        }
    }
    rw.replace_with(op, spec)
}

fn basis_values(rw: &Rewriter<'_, '_>, op: OpId) -> Option<Vec<i64>> {
    let AttrValue::List(items, _) = rw.m().attr(op, "basis")?.clone() else {
        return None;
    };
    items
        .iter()
        .map(|a| match a {
            AttrValue::Int(id, _) => rw.module().get_int(*id).and_then(|n| i64::try_from(n).ok()),
            _ => None,
        })
        .collect()
}

/// What each position of the basis steps by: the product of the sizes after it.
fn strides(sizes: &[i64]) -> Vec<i64> {
    (0..sizes.len())
        .map(|i| sizes[i + 1..].iter().product())
        .collect()
}

fn lower_linearize(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let sizes = basis_values(rw, op)?;
    let given = operands_of(rw, op);
    if given.len() != sizes.len() || given.is_empty() {
        return None;
    }
    let mut emit = Emit::new(rw, op);
    let mut sum: Option<ValueId> = None;
    for (&v, stride) in given.iter().zip(strides(&sizes)) {
        let term = if stride == 1 {
            v
        } else {
            let k = emit.constant(stride);
            emit.binary("arith.muli", v, k)
        };
        sum = Some(match sum {
            None => term,
            Some(all) => emit.binary("arith.addi", all, term),
        });
    }
    rw.replace(op, &[sum?])
}

fn lower_delinearize(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let sizes = basis_values(rw, op)?;
    let [linear] = operands_of(rw, op)[..] else {
        return None;
    };
    if sizes.is_empty() || rw.results(op).len() != sizes.len() {
        return None;
    }
    let mut emit = Emit::new(rw, op);
    let mut out = Vec::new();
    for (i, stride) in strides(&sizes).into_iter().enumerate() {
        let quotient = if stride == 1 {
            linear
        } else {
            let k = emit.constant(stride);
            emit.binary("arith.floordivsi", linear, k)
        };
        // the outermost position is not wrapped: its size only bounds it
        out.push(if i == 0 {
            quotient
        } else {
            let k = emit.constant(sizes[i]);
            emit.binary("arith.remsi", quotient, k)
        });
    }
    rw.replace(op, &out)
}

fn lower_vector_load(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let memref = *operands_of(rw, op).first()?;
    let [result] = rw.results(op)[..] else {
        return None;
    };
    let ty = rw.module().value(result).ty;
    let indices = evaluated_with(rw, op, "map", 1)?;
    rw.replace_with(
        op,
        OpSpec::new("vector.load")
            .operand(memref)
            .operands(&indices)
            .result(ty),
    )
}

fn lower_vector_store(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let given = operands_of(rw, op);
    let [value, memref, ..] = given[..] else {
        return None;
    };
    let indices = evaluated_with(rw, op, "map", 2)?;
    let mut all = vec![value, memref];
    all.extend(indices);
    rw.replace_with(op, OpSpec::new("vector.store").operands(&all))
}

/// What the reduction `kind` starts from in `ty`, and the `arith` op that combines two values.
fn reduction(
    rw: &mut Rewriter<'_, '_>,
    anchor: OpId,
    kind: &str,
    ty: crate::parser::ir::ids::TypeId,
) -> Option<(ValueId, &'static str)> {
    // a float maximum starts from minus infinity and a minimum from plus infinity, which no literal is: `1.0 / 0.0` is one,
    // and `0.0 - inf` the other
    if let Some(combine) = match kind {
        "maximumf" => Some("arith.maximumf"),
        "minimumf" => Some("arith.minimumf"),
        "maxnumf" => Some("arith.maxnumf"),
        "minnumf" => Some("arith.minnumf"),
        _ => None,
    } {
        if !matches!(rw.ctx().get_type(ty.base())?, Type::Float(_)) {
            return None;
        }
        let float = |rw: &mut Rewriter<'_, '_>, tenths: i64| {
            let real = dark_lang_common::value_store::Real::new(
                rug::Integer::from(tenths),
                rug::Integer::from(-1),
                true,
            );
            let inner = rw.ctx().intern_attr(AttrValue::Real(
                rw.module().buf.value_store.intern_real(real),
                TokenSpanIndex::INVALID,
            ));
            let typed = rw.ctx().intern_attr(AttrValue::Typed {
                value: inner,
                ty,
                span: TokenSpanIndex::INVALID,
            });
            rw.constant(anchor, typed, ty)
        };
        let (one, zero) = (float(rw, 10), float(rw, 0));
        let infinity = rw.create_before(
            anchor,
            OpSpec::new("arith.divf").operands(&[one, zero]).result(ty),
        );
        let infinity = rw.results(infinity)[0];
        let start = if kind.starts_with("max") {
            let negative = rw.create_before(
                anchor,
                OpSpec::new("arith.subf")
                    .operands(&[zero, infinity])
                    .result(ty),
            );
            rw.results(negative)[0]
        } else {
            infinity
        };
        return Some((start, combine));
    }
    // `assign`: what an iteration gives replaces what there was (the last one, when they run in turn); it starts from zero
    if kind == "assign" {
        let zero = match rw.ctx().get_type(ty.base())? {
            Type::Float(_) => {
                let real = dark_lang_common::value_store::Real::new(
                    rug::Integer::from(0),
                    rug::Integer::from(-1),
                    true,
                );
                AttrValue::Real(
                    rw.module().buf.value_store.intern_real(real),
                    TokenSpanIndex::INVALID,
                )
            }
            Type::Integer(_) | Type::Signed(_) | Type::Unsigned(_) | Type::Index => {
                AttrValue::Int(rw.module().intern_int(0), TokenSpanIndex::INVALID)
            }
            _ => return None,
        };
        let inner = rw.ctx().intern_attr(zero);
        let typed = rw.ctx().intern_attr(AttrValue::Typed {
            value: inner,
            ty,
            span: TokenSpanIndex::INVALID,
        });
        return Some((rw.constant(anchor, typed, ty), "assign"));
    }
    let (identity, combine): (Identity, &'static str) = match kind {
        "addf" => (Identity::Float(0), "arith.addf"),
        "mulf" => (Identity::Float(1), "arith.mulf"),
        "addi" => (Identity::Int(0), "arith.addi"),
        "ori" => (Identity::Int(0), "arith.ori"),
        "muli" => (Identity::Int(1), "arith.muli"),
        "andi" | "minu" => (
            Identity::Int(-1),
            if kind == "andi" {
                "arith.andi"
            } else {
                "arith.minui"
            },
        ),
        "maxu" => (Identity::Int(0), "arith.maxui"),
        "maxs" => (Identity::Smallest, "arith.maxsi"),
        "mins" => (Identity::Largest, "arith.minsi"),
        _ => return None,
    };
    let inner = match identity {
        Identity::Float(n) => {
            let real = dark_lang_common::value_store::Real::new(
                rug::Integer::from(n * 10),
                rug::Integer::from(-1),
                true,
            );
            AttrValue::Real(
                rw.module().buf.value_store.intern_real(real),
                TokenSpanIndex::INVALID,
            )
        }
        other => {
            let bits = match rw.ctx().get_type(ty.base())? {
                Type::Integer(b) => i128::from(*b),
                Type::Index => 64,
                _ => return None,
            };
            let n: i128 = match other {
                Identity::Int(n) => i128::from(n),
                Identity::Smallest => -(1i128 << (bits - 1)),
                _ => (1i128 << (bits - 1)) - 1,
            };
            AttrValue::Int(rw.module().intern_int(n), TokenSpanIndex::INVALID)
        }
    };
    let inner = rw.ctx().intern_attr(inner);
    let typed = rw.ctx().intern_attr(AttrValue::Typed {
        value: inner,
        ty,
        span: TokenSpanIndex::INVALID,
    });
    Some((rw.constant(anchor, typed, ty), combine))
}

#[derive(Clone, Copy)]
enum Identity {
    Float(i64),
    Int(i64),
    Smallest,
    Largest,
}

fn lower_parallel(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let lists = ["lower_bounds", "upper_bounds", "steps"].map(|key| match rw.m().attr(op, key) {
        Some(AttrValue::List(items, _)) => Some(items.clone()),
        _ => None,
    });
    let [Some(lower), Some(upper), Some(steps)] = lists else {
        return None;
    };
    let kinds: Vec<String> = match rw.m().attr(op, "reductions") {
        Some(AttrValue::List(items, _)) => items
            .iter()
            .filter_map(|a| match a {
                AttrValue::Str(id, _) => Some(rw.module().get_string(*id).to_owned()),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    };
    let region = *rw.module().op(op).regions.first()?;
    let n = lower.len();
    if upper.len() != n || steps.len() != n {
        return None;
    }
    let result_types: Vec<crate::parser::ir::ids::TypeId> = rw
        .results(op)
        .iter()
        .map(|&r| rw.module().value(r).ty)
        .collect();
    if kinds.len() != result_types.len() {
        return None;
    }
    let mut from_operands = operands_of(rw, op).into_iter();
    let mut emit = Emit::new(rw, op);
    let pick = |items: &[AttrValue],
                emit: &mut Emit<'_, '_, '_>,
                values: &mut std::vec::IntoIter<ValueId>|
     -> Option<Vec<ValueId>> {
        items
            .iter()
            .map(|a| match a {
                AttrValue::Int(id, _) => emit
                    .rw
                    .module()
                    .get_int(*id)
                    .and_then(|n| i64::try_from(n).ok())
                    .map(|n| emit.constant(n)),
                _ => values.next(),
            })
            .collect()
    };
    let lbs = pick(&lower, &mut emit, &mut from_operands)?;
    let ubs = pick(&upper, &mut emit, &mut from_operands)?;
    let sts = pick(&steps, &mut emit, &mut from_operands)?;
    // what each reduction starts from
    let mut inits = Vec::new();
    let mut combines = Vec::new();
    for (kind, &ty) in kinds.iter().zip(&result_types) {
        let (start, combine) = reduction(rw, op, kind, ty)?;
        inits.push(start);
        combines.push(combine);
    }
    // each body ends in `scf.reduce` before the op is an `scf.parallel`: the `scf` rewrites may take it this round. What
    // `affine.yield` gives is combined into each result by a region of its own
    for block in rw.blocks_of(region) {
        let Some(term) = rw
            .terminator(block)
            .filter(|&t| rw.module().get_string(rw.module().op(t).name) == "affine.yield")
        else {
            continue;
        };
        let values = operands_of(rw, term);
        if values.len() != combines.len() {
            return None;
        }
        let reduce = rw.create_before(term, OpSpec::new("scf.reduce").operands(&values));
        for (&combine, &ty) in combines.iter().zip(&result_types) {
            let (_, inside) = rw.create_region(reduce, &[ty, ty]);
            let [a, b] = rw.block_args(inside)[..] else {
                return None;
            };
            let joined = if combine == "assign" {
                b
            } else {
                let made =
                    rw.create_at_end(inside, OpSpec::new(combine).operands(&[a, b]).result(ty));
                rw.results(made)[0]
            };
            rw.create_at_end(inside, OpSpec::new("scf.reduce.return").operand(joined));
        }
        rw.erase(term);
    }
    let mut all = lbs;
    all.extend(ubs);
    all.extend(sts);
    all.extend(inits);
    rw.modify(op, |m| {
        m.rename("scf.parallel");
        m.set_operands(&all);
        for key in ["lower_bounds", "upper_bounds", "steps", "reductions"] {
            m.remove_attr(key);
        }
    })
}

/// The memref, its indices, and where the next group of operands starts, for one `memref[map]` of a DMA op at `at`.
fn group(
    rw: &mut Rewriter<'_, '_>,
    op: OpId,
    key: &str,
    at: usize,
) -> Option<(ValueId, Vec<ValueId>, usize)> {
    let id = {
        let AttrValue::Dialect { payload, .. } = rw.m().attr(op, key)?.clone() else {
            return None;
        };
        let (kind, id) = payload.to_u32s();
        (kind == MAP).then_some(id)?
    };
    let map = rw
        .ctx()
        .extension::<AffineStore>()
        .map(AffineMapId::new(id as i32))
        .clone();
    let used = (map.dims + map.symbols) as usize;
    let memref = *operands_of(rw, op).get(at)?;
    let indices = evaluated_with(rw, op, key, at + 1).map(|mut all| {
        all.truncate(map.results.len());
        all
    })?;
    Some((memref, indices, at + 1 + used))
}

fn lower_dma_start(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let (src, src_indices, next) = group(rw, op, "src_map", 0)?;
    let (dst, dst_indices, next) = group(rw, op, "dst_map", next)?;
    let (tag, tag_indices, next) = group(rw, op, "tag_map", next)?;
    let count = *operands_of(rw, op).get(next)?;
    let mut all = vec![src];
    all.extend(src_indices);
    all.push(dst);
    all.extend(dst_indices);
    all.push(count);
    all.push(tag);
    all.extend(tag_indices);
    rw.replace_with(op, OpSpec::new("memref.dma_start").operands(&all))
}

fn lower_dma_wait(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let (tag, tag_indices, next) = group(rw, op, "tag_map", 0)?;
    let count = *operands_of(rw, op).get(next)?;
    let mut all = vec![tag];
    all.extend(tag_indices);
    all.push(count);
    rw.replace_with(op, OpSpec::new("memref.dma_wait").operands(&all))
}
