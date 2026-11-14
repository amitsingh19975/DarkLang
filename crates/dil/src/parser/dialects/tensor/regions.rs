//! The `tensor` ops that compute elements with a region: `generate` and `pad`.
//!
//! ```text
//! %t = tensor.generate %n {
//! ^bb0(%i: index, %j: index):
//!   %v = arith.addi %i, %j : index
//!   tensor.yield %v : index
//! } : tensor<?x4xindex>
//!
//! %p = tensor.pad %src low[1, %a] high[2, 3] {
//! ^bb0(%i: index, %j: index):
//!   tensor.yield %cst : f32
//! } : tensor<4x4xf32> to tensor<?x?xf32>
//! ```
//!
//! `generate` is given one size for each `?` of its type and runs the region once for each index, the value yielded
//! being the element there. `pad` puts a border of `low` before and `high` after each dimension; the region is given
//! the position in the result and yields the value to put there.

use std::fmt;

use dark_lang_diagnostics::errors::diganostic_error::{
    TypeMismatch, UnexpectedOperandCount, YieldTypeMismatch,
};

use crate::parser::{
    convert::dialect::{CheckCx, ConvertResult, OpConv},
    cst::{dialect::CstParserResult, node::NodeKind, parser::Parser},
    dialects::shaped::{
        Kind, cast_shaped, colon_shaped, entries, list_attr, op_uses, parse_flat_list,
        parse_type_pair, uses_of, write_entries,
    },
    ir::{
        attr::AttrValue, context::Context, dumper::Writer, ids::OpId, loc::TokenSpanIndex,
        module::Module, op::Op, types::Type,
    },
};

pub(super) const OPS: &[&str] = &["tensor.generate", "tensor.pad", "tensor.yield"];

pub(super) fn parse(p: &mut Parser, name: &str) -> Option<CstParserResult> {
    match name {
        "tensor.generate" => {
            p.operands();
            p.region();
            p.colon_type();
        }
        "tensor.pad" => {
            p.value_use();
            p.opt_keyword("nofold");
            p.expect_kw("low");
            parse_flat_list(p);
            p.expect_kw("high");
            parse_flat_list(p);
            p.region();
            parse_type_pair(p, "to");
        }
        "tensor.yield" => {
            p.value_use();
            p.colon_type();
        }
        _ => return None,
    }
    Some(CstParserResult::Success)
}

pub(super) fn convert(cx: &mut OpConv<'_, '_>, name: &str) -> Option<ConvertResult> {
    let index = cx.intern_type(Type::Index);
    match name {
        "tensor.generate" => {
            let Some((ty, s)) = colon_shaped(cx, name, Kind::Tensor) else {
                return Some(ConvertResult::Success);
            };
            let list = cx.find(NodeKind::OperandList);
            let given = list.map(|l| uses_of(cx, l)).unwrap_or_default();
            let got = given.len();
            for u in given {
                cx.operand(u, Some(index));
            }
            if got != s.dynamic() {
                let at = cx.at();
                cx.error(
                    at,
                    UnexpectedOperandCount::diag(
                        name,
                        &format!("{} (one per `?` dimension)", s.dynamic()),
                        got,
                    ),
                );
            }
            if let Some(region) = cx.find(NodeKind::Region) {
                cx.region(region);
            }
            cx.results(&[ty]);
        }
        "tensor.pad" => {
            let Some((a, b)) = cast_shaped(cx, name, Kind::Tensor) else {
                return Some(ConvertResult::Success);
            };
            if let Some(&t) = op_uses(cx).first() {
                cx.operand(t, Some(a.0));
            }
            // `nofold`: the padding is kept even when it is of nothing
            if cx.tokens().iter().any(|&t| cx.token_text(t) == "nofold") {
                let unit = cx.intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID));
                cx.set_attr("nofold", unit);
            }
            let lists: Vec<_> = cx
                .children(cx.node())
                .into_iter()
                .filter(|&n| cx.kind(n) == NodeKind::ExprList)
                .collect();
            let mut counts = [0usize; 2];
            for (k, (list, key)) in lists
                .into_iter()
                .zip(["static_low", "static_high"])
                .enumerate()
            {
                let found = entries(cx, list);
                counts[k] = found.len();
                let attr = cx.intern_attr(AttrValue::List(found, TokenSpanIndex::INVALID));
                cx.set_attr(key, attr);
            }
            let rank = a.1.rank();
            if counts != [rank, rank] || b.1.rank() != rank || a.1.elem != b.1.elem {
                let (at, to) = (cx.at(), cx.type_string(b.0));
                cx.error(at, TypeMismatch::diag("the result", name, &to, "a tensor of the source's element and rank, with a low and a high padding for each dimension"));
            }
            if let Some(region) = cx.find(NodeKind::Region) {
                cx.region(region);
            }
            cx.results(&[b.0]);
        }
        "tensor.yield" => {
            let ty = cx.colon_type();
            if let (Some(&v), Some(ty)) = (op_uses(cx).first(), ty) {
                cx.operand(v, Some(ty));
            }
            cx.results(&[]);
        }
        _ => return None,
    }
    Some(ConvertResult::Success)
}

/// What the region yields is an element of the tensor, and the region takes one index for each dimension.
pub(super) fn check(cx: &mut CheckCx<'_>, ops: &[OpId]) {
    for &op in ops {
        let m = cx.module();
        if m.get_string(m.op(op).name) != "tensor.yield" {
            continue;
        }
        let Some(block) = m.blocks.get(m.op(op).parent) else {
            continue;
        };
        let Some(owner) = m
            .regions
            .get(block.parent)
            .map(|r| r.parent)
            .and_then(|o| m.ops.get(o))
        else {
            continue;
        };
        if !matches!(m.get_string(owner.name), "tensor.generate" | "tensor.pad") {
            continue;
        }
        let Some((result, _)) = owner.results.first() else {
            continue;
        };
        let Some(Type::Tensor { elem, .. }) = cx.ctx().get_type(m.value(*result).ty.base()) else {
            continue;
        };
        let got: Vec<_> = m
            .op(op)
            .operands
            .iter()
            .map(|u| m.value(u.value).ty)
            .collect();
        if got.as_slice() != [*elem] {
            let found = got
                .first()
                .map_or("nothing".to_owned(), |t| cx.type_string(*t));
            let want = cx.type_string(*elem);
            cx.error_at_op(op, YieldTypeMismatch::diag(0, &found, &want));
        }
    }
}

pub(super) fn dump(
    w: &mut Writer<'_>,
    ctx: &Context,
    module: &Module,
    op: &Op,
) -> Option<fmt::Result> {
    let name = module.get_string(op.name);
    if !OPS.contains(&name) {
        return None;
    }
    let result = || op.results.first().map(|(v, _)| module.value(*v).ty);
    Some((|| match name {
        "tensor.generate" if op.regions.len() == 1 => {
            w.write_str("tensor.generate")?;
            if !op.operands.is_empty() {
                w.write_str(" ")?;
                w.write_uses(module, &op.operands)?;
            }
            w.write_str(" ")?;
            w.write_region_body(ctx, module, op.regions[0], true, None)?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, result().ok_or(fmt::Error)?)
        }
        "tensor.pad" if op.regions.len() == 1 && !op.operands.is_empty() => {
            w.write_str("tensor.pad ")?;
            w.write_uses(module, &op.operands[0..1])?;
            let key = module.attr_key("nofold");
            if matches!(ctx.get_attr(op.attrs), Some(AttrValue::Dict(items, _)) if items.iter().any(|(k, _)| *k == key)) {
                w.write_str(" nofold")?;
            }
            let low = list_attr(ctx, module, op, "static_low").unwrap_or_default();
            let high = list_attr(ctx, module, op, "static_high").unwrap_or_default();
            w.write_str(" low")?;
            let next = write_entries(w, module, op, &low, 1)?;
            w.write_str(" high")?;
            write_entries(w, module, op, &high, next)?;
            w.write_str(" ")?;
            w.write_region_body(ctx, module, op.regions[0], true, None)?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, module.value(op.operands[0].value).ty)?;
            w.write_str(" to ")?;
            w.write_type(ctx, module, result().ok_or(fmt::Error)?)
        }
        "tensor.yield" if op.operands.len() == 1 => {
            w.write_str("tensor.yield ")?;
            w.write_uses(module, &op.operands)?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, module.value(op.operands[0].value).ty)
        }
        _ => Err(fmt::Error),
    })())
}
