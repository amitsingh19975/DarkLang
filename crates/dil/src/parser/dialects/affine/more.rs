//! The affine ops that use a map or a set: `load`, `store`, `min`, `max` and `if`. As in MLIR they lower to the dialects
//! below (`affine.load` to `memref.load` at the indices the map computes, and so on). Syntax follows `affine.apply`
//! instead of MLIR's inline subscripts: the map is written out, then its dimensions and symbols.
//!
//! ```text
//! %v = affine.load %m, #affine.map<(d0)[s0] -> (d0 + s0)>(%i)[%n] : memref<?xf32>
//! affine.store %v, %m, #affine.map<(d0) -> (d0 * 2)>(%i) : memref<?xf32>
//! %lo = affine.min #affine.map<(d0)[s0] -> (d0 + 4, s0)>(%i)[%n]
//! %hi = affine.max #affine.map<(d0) -> (d0, 0)>(%i)
//! %r = affine.if #affine.set<(d0)[s0] : (d0 - s0 >= 0)>(%i)[%n] -> (f32) { … affine.yield %a : f32 } else { … affine.yield %b : f32 }
//! ```
//!
//! The map of `load` and `store` has one result for each dimension of the memref; `min` and `max` take the smallest or
//! largest of the results of their map. An `if` runs its first region when every constraint of the set holds (`>= 0`
//! or `== 0`), else the second (it has none when the `if` has no results). It lowers to a `cf.cond_br` directly, as
//! there is no `scf.if` to go through.

use std::fmt;

use dark_lang_diagnostics::errors::diganostic_error::{InvalidAffine, UnexpectedOperandCount};

use crate::lexer::Tok::{Comma, LBracket, LParen, RBracket, RParen};
use crate::parser::{
    convert::dialect::{ConvertResult, OpConv},
    cst::{dialect::CstParserResult, node::NodeKind, parser::Parser},
    dialects::shaped::{Kind, colon_shaped},
    ir::{
        attr::AttrValue,
        context::Context,
        dumper::Writer,
        ids::{AttrId, OpId, TypeId, ValueId},
        loc::TokenSpanIndex,
        module::Module,
        op::{Op, RegionKind},
        types::Type,
    },
    rewrite::{OpSpec, Outcome, PatternSet, Rewriter},
};

use super::{
    AffineMap, AffineMapId, AffineSet, AffineSetId, AffineStore,
    convert::{MAP, SET},
    lower::Emit,
};

// MARK: Syntax

/// `#affine.map<…>(%dims)[%symbols]`, or the same with a set.
pub(super) fn map_operands(p: &mut Parser) {
    p.attr_value_untyped();
    p.operands_in(LParen, RParen);
    if p.at(LBracket) {
        p.operands_in(LBracket, RBracket);
    }
}

/// What follows the memref of an access: `[%i + 1, symbol(%n)]` as MLIR writes it, or `, #affine.map<…>(%dims)[%symbols]`.
pub(super) fn subscripts_or_map(p: &mut Parser) {
    if p.at(LBracket) {
        let m = p.start();
        p.bump(LBracket);
        p.delimited(RBracket, Some(Comma), |p| {
            p.expr(&SubscriptGrammar);
        });
        m.complete(p, NodeKind::ExprList);
    } else {
        p.expect(Comma);
        map_operands(p);
    }
}

/// An affine expression over values: `%i` is a dimension, `symbol(%n)` a symbol, and the operators are those of a map.
struct SubscriptGrammar;

impl crate::parser::cst::expr::ExprGrammar for SubscriptGrammar {
    fn infix(&self, p: &Parser) -> Option<crate::parser::cst::expr::Infix> {
        use crate::lexer::Tok::{Identifier, Minus, Plus, Star};
        use crate::parser::cst::expr::Infix;
        Some(match p.peek() {
            Plus | Minus => Infix::left(1, 1),
            Star => Infix::left(2, 1),
            Identifier if matches!(&*p.cur_text(), "floordiv" | "ceildiv" | "mod") => {
                Infix::left(2, 1)
            }
            _ => return None,
        })
    }

    fn prefix(&self, p: &Parser) -> Option<crate::parser::cst::expr::Prefix> {
        use crate::lexer::Tok::{Identifier, Minus};
        use crate::parser::cst::expr::Prefix;
        if p.at(Minus) {
            return Some(Prefix::new(3));
        }
        (p.at(Identifier) && p.cur_text() == "symbol" && p.nth_at(1, LParen))
            .then(|| Prefix::new(4))
    }

    fn atom(&self, p: &mut Parser) -> Option<crate::parser::cst::marker::CompletedMarker> {
        use crate::lexer::Tok::{IntLiteral, Percentage};
        if p.at(Percentage) {
            return Some(p.value_use());
        }
        if p.at(IntLiteral) {
            let m = p.start();
            p.bump_any();
            return Some(m.complete(p, NodeKind::Literal));
        }
        None
    }

    fn stops(&self) -> crate::parser::cst::parser::TokenSet {
        use crate::lexer::Tok::RAngle;
        crate::parser::cst::parser::TokenSet::new(&[Comma, RBracket, RParen, RAngle])
    }

    fn what(&self) -> &'static str {
        "an affine subscript"
    }
}

pub(super) fn parse(p: &mut Parser, name: &str) -> Option<CstParserResult> {
    match name {
        "affine.load" => {
            p.value_use();
            subscripts_or_map(p);
            p.colon_type();
        }
        "affine.store" => {
            p.value_use();
            p.expect(Comma);
            p.value_use();
            subscripts_or_map(p);
            p.colon_type();
        }
        "affine.min" | "affine.max" => map_operands(p),
        "affine.if" => {
            map_operands(p);
            p.opt_result_types();
            p.region();
            if p.opt_keyword("else") {
                p.region();
            }
            p.opt_attributes();
        }
        _ => return super::rest::parse(p, name),
    }
    Some(CstParserResult::Success)
}

// MARK: Conversion

/// The map or the set the attribute stands for, with its kind checked.
pub(super) fn payload(cx: &OpConv, attr: AttrId, want: u32) -> Option<u32> {
    let AttrValue::Dialect { payload, .. } = cx.ctx().get_attr(attr)? else {
        return None;
    };
    let (kind, id) = payload.to_u32s();
    (kind == want).then_some(id)
}

/// Reads `#affine.map<…>(%dims)[%symbols]` into the attribute `key` and the operands, checking the counts. Returns the
/// number of dimensions and of symbols the attribute asks for, or `None` when it is not what was wanted.
pub(super) fn attribute_and_operands(
    cx: &mut OpConv,
    name: &str,
    key: &str,
    want: u32,
) -> Option<(u32, u32, u32)> {
    // subscripts written as MLIR does: the map is made from them
    if want == MAP {
        if let Some(done) = inline_subscripts(cx, name, key) {
            return done;
        }
    }
    let index = cx.intern_type(Type::Index);
    let node = cx.find(NodeKind::AttrValue)?;
    let attr = cx.attr(node);
    let at = cx.at();
    let Some(id) = payload(cx, attr, want) else {
        // a poison attribute was already reported
        if !matches!(cx.ctx().get_attr(attr), Some(AttrValue::Unit(_))) {
            cx.error(
                at,
                InvalidAffine::diag(&format!(
                    "{name} needs an affine {}",
                    if want == MAP { "map" } else { "set" }
                )),
            );
        }
        return None;
    };
    cx.set_attr(key, attr);
    let store = cx.ctx().extension::<AffineStore>();
    let (dims, symbols) = if want == MAP {
        let m = store.map(AffineMapId::new(id as i32));
        (m.dims, m.symbols)
    } else {
        let s = store.set(AffineSetId::new(id as i32));
        (s.dims, s.symbols)
    };
    let lists: Vec<_> = cx
        .nodes()
        .into_iter()
        .filter(|&n| cx.kind(n) == NodeKind::OperandList)
        .collect();
    let take = |cx: &mut OpConv, list: Option<&crate::parser::cst::NodeId>| -> usize {
        let Some(&list) = list else { return 0 };
        cx.operands(list, Some(index)).len()
    };
    let (got_dims, got_symbols) = (take(cx, lists.first()), take(cx, lists.get(1)));
    if got_dims != dims as usize {
        cx.error(
            at,
            UnexpectedOperandCount::diag(
                &format!("{name} dimensions"),
                &dims.to_string(),
                got_dims,
            ),
        );
    }
    if got_symbols != symbols as usize {
        cx.error(
            at,
            UnexpectedOperandCount::diag(
                &format!("{name} symbols"),
                &symbols.to_string(),
                got_symbols,
            ),
        );
    }
    Some((dims, symbols, id))
}

/// The `[…]` of an access written as subscripts (`None` when it is not: the map is written out). Each value in them is a
/// dimension of the map, in the order they first appear, or a symbol when it is written `symbol(%n)`; the map is what they
/// make, and the operands follow, dimensions and then symbols.
fn inline_subscripts(cx: &mut OpConv, name: &str, key: &str) -> Option<Option<(u32, u32, u32)>> {
    use crate::parser::cst::NodeId;
    let list = cx.find(NodeKind::ExprList)?;
    let exprs: Vec<NodeId> = cx.children(list).into_iter().collect();
    let first = *exprs.first()?;
    if !matches!(
        cx.kind(first),
        NodeKind::InfixOp
            | NodeKind::PrefixOp
            | NodeKind::Paren
            | NodeKind::Literal
            | NodeKind::ValueUse
    ) {
        return None;
    }
    let index = cx.intern_type(Type::Index);
    let at = cx.at();

    // the values: dimensions and symbols, by name, in order of first use
    fn walk(
        cx: &OpConv,
        node: NodeId,
        symbol: bool,
        dims: &mut Vec<(String, NodeId)>,
        syms: &mut Vec<(String, NodeId)>,
    ) {
        match cx.kind(node) {
            NodeKind::ValueUse => {
                let n = cx.text_of(node).trim().to_owned();
                let list = if symbol { syms } else { dims };
                if !list.iter().any(|(k, _)| *k == n) {
                    list.push((n, node));
                }
            }
            NodeKind::PrefixOp => {
                let is_symbol = cx
                    .tokens_of(node)
                    .first()
                    .is_some_and(|&t| cx.token_text(t) == "symbol");
                for c in cx.children(node) {
                    walk(cx, c, symbol || is_symbol, dims, syms);
                }
            }
            _ => {
                for c in cx.children(node) {
                    walk(cx, c, symbol, dims, syms);
                }
            }
        }
    }
    let (mut dims, mut syms): (Vec<(String, NodeId)>, Vec<(String, NodeId)>) =
        (Vec::new(), Vec::new());
    for &e in &exprs {
        walk(cx, e, false, &mut dims, &mut syms);
    }
    if let Some((n, _)) = dims.iter().find(|(n, _)| syms.iter().any(|(s, _)| s == n)) {
        cx.error(
            at,
            InvalidAffine::diag(&format!("{n} is both a dimension and a symbol in {name}")),
        );
        return Some(None);
    }

    // the expressions
    let store = cx.ctx().extension::<AffineStore>();
    fn build(
        cx: &mut OpConv,
        store: &AffineStore,
        node: NodeId,
        dims: &[(String, NodeId)],
        syms: &[(String, NodeId)],
    ) -> Option<super::AffineExprId> {
        let at = cx.at();
        let fail = |cx: &mut OpConv, e: super::AffineError| {
            cx.error(at, InvalidAffine::diag(&e.to_string()));
        };
        match cx.kind(node) {
            NodeKind::Literal => match cx.text_of(node).trim().parse::<i64>() {
                Ok(n) => Some(store.constant(n)),
                Err(_) => {
                    cx.error(
                        at,
                        InvalidAffine::diag("a subscript has an integer that is not a 64-bit one"),
                    );
                    None
                }
            },
            NodeKind::ValueUse => {
                let n = cx.text_of(node).trim().to_owned();
                dims.iter()
                    .position(|(k, _)| *k == n)
                    .map(|i| store.dim(i as u32))
            }
            NodeKind::Paren => {
                let inner = cx.children(node).first().copied()?;
                build(cx, store, inner, dims, syms)
            }
            NodeKind::PrefixOp => {
                let operand = cx.children(node).first().copied()?;
                let is_symbol = cx
                    .tokens_of(node)
                    .first()
                    .is_some_and(|&t| cx.token_text(t) == "symbol");
                if is_symbol {
                    let mut inner = operand;
                    while cx.kind(inner) == NodeKind::Paren {
                        inner = cx.children(inner).first().copied()?;
                    }
                    let n = cx.text_of(inner).trim().to_owned();
                    return syms
                        .iter()
                        .position(|(k, _)| *k == n)
                        .map(|i| store.symbol(i as u32));
                }
                let v = build(cx, store, operand, dims, syms)?;
                store.neg(v).map_err(|e| fail(cx, e)).ok()
            }
            NodeKind::InfixOp => {
                let parts = cx.children(node);
                let [lhs, rhs] = parts[..] else { return None };
                let op = cx
                    .items_of(node)
                    .into_iter()
                    .find_map(|i| match i {
                        crate::parser::convert::dialect::Item::Token(t) => Some(cx.token_text(t)),
                        _ => None,
                    })
                    .unwrap_or_default();
                let (l, r) = (
                    build(cx, store, lhs, dims, syms)?,
                    build(cx, store, rhs, dims, syms)?,
                );
                match op.as_str() {
                    "+" => store.add(l, r),
                    "-" => store.sub(l, r),
                    "*" => store.mul(l, r),
                    "floordiv" => store.floordiv(l, r),
                    "ceildiv" => store.ceildiv(l, r),
                    "mod" => store.rem(l, r),
                    _ => return None,
                }
                .map_err(|e| fail(cx, e))
                .ok()
            }
            _ => None,
        }
    }
    let mut results = Vec::new();
    for &e in &exprs {
        results.push(build(cx, &store, e, &dims, &syms)?);
    }
    let map = match store.make_map(dims.len() as u32, syms.len() as u32, results) {
        Ok(m) => m,
        Err(e) => {
            cx.error(at, InvalidAffine::diag(&e.to_string()));
            return Some(None);
        }
    };
    let attr = cx.dialect_attr(
        "#affine.map",
        crate::parser::ir::dialect::ids::DialectPayload::from_u32s(
            MAP,
            dark_lang_common::index::Index::value(&map) as u32,
        ),
    );
    cx.set_attr(key, attr);
    for (_, node) in dims.iter().chain(&syms) {
        cx.operand(*node, Some(index));
    }
    Some(Some((
        dims.len() as u32,
        syms.len() as u32,
        dark_lang_common::index::Index::value(&map) as u32,
    )))
}

pub(super) fn convert(cx: &mut OpConv, name: &str) -> Option<ConvertResult> {
    let index = cx.intern_type(Type::Index);
    let leading = |cx: &OpConv| -> Vec<crate::parser::cst::NodeId> {
        cx.nodes()
            .into_iter()
            .filter(|&n| cx.kind(n) == NodeKind::ValueUse)
            .collect()
    };
    match name {
        // %v = affine.load %m, #map(%dims)[%symbols] : memref<…>
        "affine.load" | "affine.store" => {
            let store = name == "affine.store";
            let Some((ty, shaped)) = colon_shaped(cx, name, Kind::Memref) else {
                return Some(ConvertResult::Success);
            };
            let uses = leading(cx);
            let (value, memref) = if store {
                (uses.first().copied(), uses.get(1).copied())
            } else {
                (None, uses.first().copied())
            };
            // the order of the operands is the order of the text: what is stored, the memref, the map operands
            if let Some(v) = value {
                cx.operand(v, Some(shaped.elem));
            }
            if let Some(m) = memref {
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
                                &format!("{name} map results"),
                                &format!(
                                    "{} (a result for each dimension of the memref)",
                                    shaped.rank()
                                ),
                                results,
                            ),
                        );
                    }
                }
            }
            cx.results(&if store { Vec::new() } else { vec![shaped.elem] });
        }
        // %r = affine.min #map(%dims)[%symbols]
        "affine.min" | "affine.max" => {
            attribute_and_operands(cx, name, "map", MAP);
            cx.results(&[index]);
        }
        // %r = affine.if #set(%dims)[%symbols] [-> types] { … } [else { … }]
        "affine.if" => {
            attribute_and_operands(cx, name, "condition", SET);
            let types = {
                let mut found = Vec::new();
                for node in cx.nodes() {
                    let kind = cx.kind(node);
                    if kind == NodeKind::ExprList
                        || matches!(
                            kind,
                            NodeKind::BuiltinType
                                | NodeKind::Type
                                | NodeKind::TypeRef
                                | NodeKind::FuncType
                        )
                    {
                        found = cx.types(node);
                        break;
                    }
                }
                found
            };
            let regions = cx.find_all(NodeKind::Region);
            if regions.len() == 1 && !types.is_empty() {
                let at = cx.at();
                cx.error(
                    at,
                    UnexpectedOperandCount::diag(
                        "affine.if regions",
                        "2 (an else region when it gives values)",
                        1,
                    ),
                );
            }
            for region in regions {
                let r = cx.region_with(region, RegionKind::SsaCfg, &[]);
                cx.ensure_terminator(r, "affine.yield");
            }
            if let Some(dict) = cx.find(NodeKind::AttrDict) {
                cx.attrs_from(dict);
            }
            cx.results(&types);
        }
        _ => return super::rest::convert(cx, name),
    }
    Some(ConvertResult::Success)
}

// MARK: Printing

pub(super) fn attr_of<'c>(
    ctx: &'c Context,
    module: &Module,
    op: &Op,
    key: &str,
) -> Option<&'c AttrValue> {
    let key = module.attr_key(key);
    match ctx.get_attr(op.attrs)? {
        AttrValue::Dict(items, _) => {
            let (_, v) = items.iter().find(|(k, _)| *k == key)?;
            ctx.get_attr(*v)
        }
        _ => None,
    }
}

/// The dimensions and symbols the attribute `key` asks for, and its text.
/// An affine map or set as written: `#affine.map<…>` for us, `affine_map<…>` for MLIR.
pub(super) fn spell(mlir: bool, display: String) -> String {
    if mlir {
        display
            .replacen("affine.map<", "affine_map<", 1)
            .replacen("affine.set<", "affine_set<", 1)
    } else {
        format!("#{display}")
    }
}

pub(super) fn described(
    mlir: bool,
    ctx: &Context,
    module: &Module,
    op: &Op,
    key: &str,
    want: u32,
) -> Option<(usize, usize, String)> {
    let AttrValue::Dialect { payload, .. } = attr_of(ctx, module, op, key)? else {
        return None;
    };
    let (kind, id) = payload.to_u32s();
    if kind != want {
        return None;
    }
    let store = ctx.extension::<AffineStore>();
    Some(if want == MAP {
        let m = store.map(AffineMapId::new(id as i32));
        (
            m.dims as usize,
            m.symbols as usize,
            spell(
                mlir,
                store.display_map(AffineMapId::new(id as i32)).to_string(),
            ),
        )
    } else {
        let s = store.set(AffineSetId::new(id as i32));
        (
            s.dims as usize,
            s.symbols as usize,
            spell(
                mlir,
                store.display_set(AffineSetId::new(id as i32)).to_string(),
            ),
        )
    })
}

/// `#map(%dims)[%symbols]`, the operands from `from` on.
pub(super) fn map_part(
    w: &mut Writer<'_>,
    module: &Module,
    op: &Op,
    from: usize,
    dims: usize,
    symbols: usize,
    text: &str,
) -> fmt::Result {
    w.write_str(text)?;
    w.write_str("(")?;
    w.write_uses(module, &op.operands[from..from + dims])?;
    w.write_str(")")?;
    if symbols > 0 {
        w.write_str("[")?;
        w.write_uses(module, &op.operands[from + dims..from + dims + symbols])?;
        w.write_str("]")?;
    }
    Ok(())
}

pub(super) fn dump(
    w: &mut Writer<'_>,
    ctx: &Context,
    module: &Module,
    op: &Op,
) -> Option<fmt::Result> {
    let mlir = w.mlir();
    match module.get_string(op.name) {
        // MLIR writes an access with inline subscripts; the generic form says the same with the map as an attribute
        "affine.load" | "affine.store" if mlir => None,
        "affine.load" | "affine.store" => {
            let store = module.get_string(op.name) == "affine.store";
            let leading = if store { 2 } else { 1 };
            let (dims, symbols, text) = described(mlir, ctx, module, op, "map", MAP)?;
            if op.operands.len() != leading + dims + symbols
                || op.results.len() != usize::from(!store)
            {
                return None;
            }
            Some((|| {
                w.write_str(if store {
                    "affine.store "
                } else {
                    "affine.load "
                })?;
                w.write_uses(module, &op.operands[..leading])?;
                w.write_str(", ")?;
                map_part(w, module, op, leading, dims, symbols, &text)?;
                w.write_str(" : ")?;
                w.write_type(ctx, module, module.value(op.operands[leading - 1].value).ty)
            })())
        }
        "affine.min" | "affine.max" => {
            let (dims, symbols, text) = described(mlir, ctx, module, op, "map", MAP)?;
            if op.operands.len() != dims + symbols || op.results.len() != 1 {
                return None;
            }
            Some((|| {
                w.write_str(module.get_string(op.name))?;
                w.write_str(" ")?;
                map_part(w, module, op, 0, dims, symbols, &text)
            })())
        }
        "affine.if" => {
            let (dims, symbols, text) = described(mlir, ctx, module, op, "condition", SET)?;
            if op.operands.len() != dims + symbols || op.regions.is_empty() || op.regions.len() > 2
            {
                return None;
            }
            Some((|| {
                w.write_str("affine.if ")?;
                map_part(w, module, op, 0, dims, symbols, &text)?;
                if !op.results.is_empty() {
                    w.write_str(" -> (")?;
                    for (i, (r, _)) in op.results.iter().enumerate() {
                        if i != 0 {
                            w.write_str(", ")?;
                        }
                        w.write_type(ctx, module, module.value(*r).ty)?;
                    }
                    w.write_str(")")?;
                }
                w.write_str(" ")?;
                w.write_region_body(ctx, module, op.regions[0], false, Some("affine.yield"))?;
                if let Some(&other) = op.regions.get(1) {
                    w.write_str(" else ")?;
                    w.write_region_body(ctx, module, other, false, Some("affine.yield"))?;
                }
                w.write_extra_attrs(ctx, module, op.attrs, &["condition"], " attributes ")
            })())
        }
        _ => super::rest::dump(w, ctx, module, op),
    }
}

// MARK: Lowering

pub(super) fn patterns(set: &mut PatternSet) {
    super::rest::patterns(set);
    set.on("affine.load")
        .named("affine-load-to-memref")
        .run(lower_load);
    set.on("affine.store")
        .named("affine-store-to-memref")
        .run(lower_store);
    set.on("affine.min")
        .named("affine-min-to-arith")
        .run(|rw, op| lower_extreme(rw, op, "arith.minsi"));
    set.on("affine.max")
        .named("affine-max-to-arith")
        .run(|rw, op| lower_extreme(rw, op, "arith.maxsi"));
    set.on("affine.if").named("affine-if-to-cf").run(lower_if);
}

/// Whether the region `block` is in may hold several blocks: a function's body or an `scf.execute_region`'s (a loop's
/// or an `if`'s body is one block).
fn allows_blocks(rw: &Rewriter<'_, '_>, block: crate::parser::ir::ids::BlockId) -> bool {
    let m = rw.module();
    let region = m.block(block).parent;
    if !region.is_valid() {
        return true;
    }
    let owner = m.region(region).parent;
    if !owner.is_valid() {
        return true;
    }
    matches!(
        m.get_string(m.op(owner).name),
        "func.func" | "llvm.func" | "gpu.func" | "scf.execute_region"
    )
}

fn map_of(rw: &Rewriter<'_, '_>, op: OpId, key: &str, want: u32) -> Option<u32> {
    let AttrValue::Dialect { payload, .. } = rw.m().attr(op, key)?.clone() else {
        return None;
    };
    let (kind, id) = payload.to_u32s();
    (kind == want).then_some(id)
}

pub(super) fn operands_of(rw: &Rewriter<'_, '_>, op: OpId) -> Vec<ValueId> {
    rw.module()
        .op(op)
        .operands
        .iter()
        .map(|u| u.value)
        .collect()
}

/// The value of each result of the map `key` of `op`, for the operands from `leading` on.
pub(super) fn evaluated_with(
    rw: &mut Rewriter<'_, '_>,
    op: OpId,
    key: &str,
    leading: usize,
) -> Option<Vec<ValueId>> {
    evaluated_in(rw, op, key, leading).map(|(values, _)| values)
}

fn evaluated(
    rw: &mut Rewriter<'_, '_>,
    op: OpId,
    leading: usize,
) -> Option<(Vec<ValueId>, AffineMap)> {
    evaluated_in(rw, op, "map", leading)
}

fn evaluated_in(
    rw: &mut Rewriter<'_, '_>,
    op: OpId,
    key: &str,
    leading: usize,
) -> Option<(Vec<ValueId>, AffineMap)> {
    let id = map_of(rw, op, key, MAP)?;
    let store = rw.ctx().extension::<AffineStore>();
    let map = store.map(AffineMapId::new(id as i32)).clone();
    let operands = operands_of(rw, op);
    if operands.len() < leading + (map.dims + map.symbols) as usize {
        return None;
    }
    let mut emit = Emit::new(rw, op);
    let values = map
        .results
        .iter()
        .map(|&e| emit.expr(&store, e, &operands[leading..], map.dims as usize))
        .collect();
    Some((values, map))
}

fn lower_load(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let memref = *operands_of(rw, op).first()?;
    let [result] = rw.results(op)[..] else {
        return None;
    };
    let ty = rw.module().value(result).ty;
    let (indices, _) = evaluated(rw, op, 1)?;
    rw.replace_with(
        op,
        OpSpec::new("memref.load")
            .operand(memref)
            .operands(&indices)
            .result(ty),
    )
}

fn lower_store(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let given = operands_of(rw, op);
    let [value, memref, ..] = given[..] else {
        return None;
    };
    let (indices, _) = evaluated(rw, op, 2)?;
    let mut all = vec![value, memref];
    all.extend(indices);
    rw.replace_with(op, OpSpec::new("memref.store").operands(&all))
}

fn lower_extreme(rw: &mut Rewriter<'_, '_>, op: OpId, name: &'static str) -> Outcome {
    let (values, _) = evaluated(rw, op, 0)?;
    let (&first, rest) = values.split_first()?;
    let mut emit = Emit::new(rw, op);
    let folded = rest.iter().fold(first, |acc, &v| emit.binary(name, acc, v));
    rw.replace(op, &[folded])
}

/// `affine.if`: the constraints are compared with zero and joined, and a `cf.cond_br` picks the region; the values a
/// region yields are the arguments of the block after.
fn lower_if(rw: &mut Rewriter<'_, '_>, op: OpId) -> Outcome {
    let id = map_of(rw, op, "condition", SET)?;
    let store = rw.ctx().extension::<AffineStore>();
    let set: AffineSet = store.set(AffineSetId::new(id as i32)).clone();
    let operands = operands_of(rw, op);
    if operands.len() != (set.dims + set.symbols) as usize {
        return None;
    }
    let regions: Vec<_> = rw.module().op(op).regions.to_vec();
    if regions.is_empty() || regions.len() > 2 {
        return None;
    }
    let (block, next) = (rw.module().op(op).parent, rw.module().op(op).next);
    if !block.is_valid() || !next.is_valid() {
        return None;
    }
    let result_types: Vec<TypeId> = rw
        .results(op)
        .iter()
        .map(|&r| rw.module().value(r).ty)
        .collect();
    // the branches are blocks: in a region that must stay one block (a loop's body), they go in an
    // `scf.execute_region` of their own first, and are lowered there
    if !allows_blocks(rw, block) {
        let mut spec = OpSpec::new("scf.execute_region");
        spec.result_types.extend_from_slice(&result_types);
        let wrap = rw.create_before(op, spec);
        let outer = rw.results(wrap);
        let inner = rw.results(op);
        for (&from, &to) in inner.iter().zip(&outer) {
            rw.replace_all_uses(from, to);
        }
        let (_, body) = rw.create_region(wrap, &[]);
        let yielded = rw.create_at_end(body, OpSpec::new("scf.yield").operands(&inner));
        return rw.move_before(op, yielded);
    }
    let i1 = rw.ctx().intern_type(Type::Integer(1));

    // every constraint holds
    let condition = {
        let mut emit = Emit::new(rw, op);
        let zero = emit.constant(0);
        let mut holds: Option<ValueId> = None;
        for (&constraint, &equal) in set.constraints.iter().zip(&set.eq_flags) {
            let value = emit.expr(&store, constraint, &operands, set.dims as usize);
            let predicate = emit
                .rw
                .module()
                .intern_string(if equal { "eq" } else { "sge" });
            let predicate = emit
                .rw
                .ctx()
                .intern_attr(AttrValue::Str(predicate, TokenSpanIndex::INVALID));
            let test = emit.rw.create_before(
                emit.anchor,
                OpSpec::new("arith.cmpi")
                    .operands(&[value, zero])
                    .result(i1)
                    .attr("predicate", predicate),
            );
            let test = emit.rw.results(test)[0];
            holds = Some(match holds {
                None => test,
                Some(all) => {
                    let both = emit.rw.create_before(
                        emit.anchor,
                        OpSpec::new("arith.andi").operands(&[all, test]).result(i1),
                    );
                    emit.rw.results(both)[0]
                }
            });
        }
        match holds {
            Some(v) => v,
            None => {
                // no constraints: always true
                let id = emit.rw.module().intern_int(1);
                let inner = emit
                    .rw
                    .ctx()
                    .intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
                let typed = emit.rw.ctx().intern_attr(AttrValue::Typed {
                    value: inner,
                    ty: i1,
                    span: TokenSpanIndex::INVALID,
                });
                let made = emit.rw.create_before(
                    emit.anchor,
                    OpSpec::new("arith.constant")
                        .result(i1)
                        .attr("value", typed),
                );
                emit.rw.results(made)[0]
            }
        }
    };

    let then_blocks = rw.blocks_of(regions[0]);
    let else_blocks = regions.get(1).map(|&r| rw.blocks_of(r)).unwrap_or_default();
    let end = rw.split_block(next);
    let results: Vec<ValueId> = result_types
        .iter()
        .map(|&ty| rw.add_block_arg(end, ty))
        .collect();
    let then_entry = rw.inline_region_after(regions[0], block)?;
    let else_entry = match regions.get(1) {
        Some(&r) => rw.inline_region_after(r, *then_blocks.last()?)?,
        None => end,
    };
    // each `affine.yield` goes on to the block after, with what it yielded
    for b in then_blocks.into_iter().chain(else_blocks) {
        let Some(term) = rw
            .terminator(b)
            .filter(|&t| rw.module().get_string(rw.module().op(t).name) == "affine.yield")
        else {
            continue;
        };
        let yielded = operands_of(rw, term);
        rw.create_before(term, OpSpec::new("cf.br").successor(end, &yielded));
        rw.erase(term);
    }
    rw.create_at_end(
        block,
        OpSpec::new("cf.cond_br")
            .operand(condition)
            .successor(then_entry, &[])
            .successor(else_entry, &[]),
    );
    rw.replace(op, &results)
}
