//! The `tensor` ops that move elements by index or by tile: `gather`, `scatter`, `bitcast`, `pack` and `unpack`.
//!
//! ```text
//! %r = tensor.gather %src[%idx] gather_dims([0]) : (tensor<4x4xf32>, tensor<2x1xindex>) -> tensor<2x4xf32>
//! %r = tensor.scatter %v into %dest[%idx] scatter_dims([0]) : (tensor<2x4xf32>, tensor<4x4xf32>, tensor<2x1xindex>) -> tensor<4x4xf32>
//! %r = tensor.bitcast %t : tensor<4xi32> to tensor<4xf32>
//! %p = tensor.pack %src inner_dims_pos = [0, 1] inner_tiles = [8, 8] into %dest : tensor<64x64xf32> -> tensor<8x8x8x8xf32>
//! %u = tensor.unpack %p inner_dims_pos = [0, 1] inner_tiles = [8, 8] into %dest : tensor<8x8x8x8xf32> -> tensor<64x64xf32>
//! ```
//!
//! `gather` reads the elements the rows of the index tensor name along `gather_dims`; `scatter` writes them. `bitcast`
//! keeps the bits and changes the type, of the same width. `pack` cuts the dimensions at `inner_dims_pos` into tiles
//! of `inner_tiles` and moves the tile to the inside; `unpack` is the other way. A `?` is not checked.

use std::fmt;

use dark_lang_diagnostics::errors::diganostic_error::{OperandTypeMismatch, TypeMismatch};

use crate::{
    lexer::tokens::IrTokenKind::*,
    parser::{
        convert::dialect::{ConvertResult, OpConv},
        cst::{dialect::CstParserResult, node::NodeKind, parser::Parser},
        dialects::shaped::{Kind, cast_shaped, list_attr, op_uses, parse_flat_list, shaped},
        ir::{
            attr::AttrValue,
            context::Context,
            dumper::Writer,
            ids::TypeId,
            loc::TokenSpanIndex,
            module::Module,
            op::Op,
            types::{Dim, FloatKind, Type},
        },
    },
};

pub(super) const OPS: &[&str] = &[
    "tensor.gather",
    "tensor.scatter",
    "tensor.bitcast",
    "tensor.pack",
    "tensor.unpack",
];

fn parenthesized_list(p: &mut Parser) {
    if p.expect(LParen) {
        parse_flat_list(p);
        p.expect(RParen);
    }
}

pub(crate) fn parse(p: &mut Parser, name: &str) -> Option<CstParserResult> {
    match name {
        "tensor.gather" => {
            p.value_use();
            p.operands_in(LBracket, RBracket);
            p.expect_kw("gather_dims");
            parenthesized_list(p);
            p.opt_keyword("unique");
            p.colon_type();
        }
        "tensor.scatter" => {
            p.value_use();
            p.expect_kw("into");
            p.value_use();
            p.operands_in(LBracket, RBracket);
            p.expect_kw("scatter_dims");
            parenthesized_list(p);
            p.opt_keyword("unique");
            p.colon_type();
        }
        "tensor.bitcast" => {
            p.value_use();
            let m = p.start();
            if p.expect(Colon) {
                p.ty();
                p.expect_kw("to");
                p.ty();
            }
            m.complete(p, NodeKind::CastTypeSig);
        }
        "tensor.pack" | "tensor.unpack" => {
            p.value_use();
            // padding_value(%v : T): what a tile that sticks out of the source is filled with
            if p.opt_keyword("padding_value") && p.expect(LParen) {
                p.value_use();
                p.expect(Colon);
                p.ty();
                p.expect(RParen);
            }
            // outer_dims_perm = […]: the order of the outer dimensions of the packed side
            if p.opt_keyword("outer_dims_perm") {
                p.expect(Eq);
                parse_flat_list(p);
            }
            p.expect_kw("inner_dims_pos");
            p.expect(Eq);
            parse_flat_list(p);
            p.expect_kw("inner_tiles");
            p.expect(Eq);
            parse_flat_list(p);
            p.expect_kw("into");
            p.value_use();
            let m = p.start();
            if p.expect(Colon) {
                p.ty();
                p.expect(Arrow);
                p.ty();
            }
            m.complete(p, NodeKind::CastTypeSig);
        }
        _ => return None,
    }
    Some(CstParserResult::Success)
}

fn bits(cx: &OpConv, ty: TypeId) -> Option<u32> {
    Some(match cx.type_of(ty)? {
        Type::Integer(n) => n,
        Type::Float(FloatKind::F16 | FloatKind::BF16) => 16,
        Type::Float(FloatKind::F32) => 32,
        Type::Float(FloatKind::F64) => 64,
        Type::Float(k) if k.format().is_some() => k.width(),
        _ => return None,
    })
}

fn flat_lists(cx: &mut OpConv) -> Vec<Vec<i64>> {
    let lists: Vec<_> = cx
        .children(cx.node())
        .into_iter()
        .filter(|&n| cx.kind(n) == NodeKind::ExprList)
        .collect();
    lists
        .into_iter()
        .map(|l| {
            cx.children(l)
                .into_iter()
                .filter_map(|n| cx.text_of(n).trim().parse::<i64>().ok())
                .collect()
        })
        .collect()
}

fn set_ints(cx: &mut OpConv, key: &str, values: &[i64]) {
    let attr = AttrValue::List(
        values
            .iter()
            .map(|n| AttrValue::Int(cx.int_id(i128::from(*n)), TokenSpanIndex::INVALID))
            .collect(),
        TokenSpanIndex::INVALID,
    );
    let attr = cx.intern_attr(attr);
    cx.set_attr(key, attr);
}

fn function_signature(cx: &mut OpConv, name: &str, inputs: usize) -> Option<(Vec<TypeId>, TypeId)> {
    let sig = cx.colon_type()?;
    let Some(Type::Func(sig)) = cx.type_of(sig) else {
        let (at, found) = (cx.at(), cx.type_string(sig));
        cx.error(
            at,
            OperandTypeMismatch::diag(
                "the signature",
                name,
                "a function type, (A, B) -> R",
                &found,
            ),
        );
        return None;
    };
    match (sig.inputs.len() == inputs, sig.outputs.as_slice()) {
        (true, [out]) => Some((sig.inputs.to_vec(), *out)),
        _ => {
            let at = cx.at();
            cx.error(
                at,
                dark_lang_diagnostics::errors::diganostic_error::UnexpectedOperandCount::diag(
                    name,
                    &format!("{inputs} inputs and 1 result"),
                    sig.inputs.len(),
                ),
            );
            None
        }
    }
}

pub(crate) fn convert(cx: &mut OpConv<'_, '_>, name: &str) -> Option<ConvertResult> {
    match name {
        "tensor.gather" | "tensor.scatter" => {
            let scatter = name == "tensor.scatter";
            let (inputs, out) = function_signature(cx, name, if scatter { 3 } else { 2 })?;
            let dims = flat_lists(cx).pop().unwrap_or_default();
            set_ints(
                cx,
                if scatter {
                    "scatter_dims"
                } else {
                    "gather_dims"
                },
                &dims,
            );
            let uses = op_uses(cx);
            let list = cx.find(NodeKind::OperandList);
            let index_use = list
                .map(|l| crate::parser::dialects::shaped::uses_of(cx, l))
                .unwrap_or_default();
            // gather: source, indices; scatter: value, destination, indices
            let order: Vec<_> = if scatter {
                vec![(uses.first(), 0), (uses.get(1), 1), (index_use.first(), 2)]
            } else {
                vec![(uses.first(), 0), (index_use.first(), 1)]
            };
            for (u, i) in order {
                if let Some(&u) = u {
                    cx.operand(u, Some(inputs[i]));
                }
            }
            let (source, indices) = if scatter {
                (inputs[1], inputs[2])
            } else {
                (inputs[0], inputs[1])
            };
            let (Some(s), Some(ix), Some(r)) = (
                shaped(cx.ctx(), source, Kind::Tensor),
                shaped(cx.ctx(), indices, Kind::Tensor),
                shaped(cx.ctx(), out, Kind::Tensor),
            ) else {
                let (at, found) = (cx.at(), cx.type_string(out));
                cx.error(
                    at,
                    OperandTypeMismatch::diag("the operands", name, "tensor types", &found),
                );
                return Some(ConvertResult::Success);
            };
            let index = cx.intern_type(Type::Index);
            let last = ix.dims.last().and_then(Dim::value);
            let fits = ix.elem == index
                && s.elem == r.elem
                && dims.iter().all(|&d| d >= 0 && (d as usize) < s.rank())
                && last.is_none_or(|n| n as usize == dims.len());
            if !fits {
                let (at, found) = (cx.at(), cx.type_string(indices));
                cx.error(at, TypeMismatch::diag("the indices", name, &found, "an index tensor whose last dimension is one entry for each of the dimensions named"));
            }
            if scatter && out != source {
                let (at, found) = (cx.at(), cx.type_string(out));
                cx.error(
                    at,
                    TypeMismatch::diag("the result", name, &found, "the type of the destination"),
                );
            }
            cx.results(&[out]);
        }
        "tensor.bitcast" => {
            let Some((a, b)) = cast_shaped(cx, name, Kind::Tensor) else {
                return Some(ConvertResult::Success);
            };
            if let Some(&t) = op_uses(cx).first() {
                cx.operand(t, Some(a.0));
            }
            if a.1.dims != b.1.dims
                || bits(cx, a.1.elem).is_none()
                || bits(cx, a.1.elem) != bits(cx, b.1.elem)
            {
                let (at, to) = (cx.at(), cx.type_string(b.0));
                cx.error(
                    at,
                    TypeMismatch::diag(
                        "the result",
                        name,
                        &to,
                        "a tensor of the same shape, with elements as wide as the source's",
                    ),
                );
            }
            cx.results(&[b.0]);
        }
        "tensor.pack" | "tensor.unpack" => {
            let pack = name == "tensor.pack";
            let sign = cx.find(NodeKind::CastTypeSig)?;
            let nodes = cx.children(sign);
            let [a, b] = nodes.as_slice() else {
                return Some(ConvertResult::Success);
            };
            let (from, to) = (cx.ty(*a), cx.ty(*b));
            // `linalg.pack` and `linalg.unpack` also work on buffers: the destination is written, and the op has no result
            let on_buffers = cx.name().starts_with("linalg.") && shaped(cx.ctx(), from, Kind::Memref).is_some();
            let kind = if on_buffers { Kind::Memref } else { Kind::Tensor };
            let lists = flat_lists(cx);
            // three lists: the permutation of the outer dimensions comes first
            let (perm, lists) = if lists.len() >= 3 { (Some(lists[0].clone()), &lists[1..]) } else { (None, &lists[..]) };
            let (positions, tiles) = (
                lists.first().cloned().unwrap_or_default(),
                lists.get(1).cloned().unwrap_or_default(),
            );
            if let Some(perm) = &perm {
                set_ints(cx, "outer_dims_perm", perm);
            }
            set_ints(cx, "inner_dims_pos", &positions);
            set_ints(cx, "inner_tiles", &tiles);
            // the operands are the source, the destination and (a pack's) padding value; written, the padding comes between
            let uses = op_uses(cx);
            let padded = uses.len() == 3;
            let (src, dest, pad) = if padded { (uses.first(), uses.get(2), uses.get(1)) } else { (uses.first(), uses.get(1), None) };
            if let (Some(&src), Some(&dest)) = (src, dest) {
                cx.operand(src, Some(from));
                cx.operand(dest, Some(to));
                if let (Some(&pad), Some(e)) = (pad, shaped(cx.ctx(), from, kind).map(|f| f.elem)) {
                    cx.operand(pad, Some(e));
                }
            }
            if padded && !pack {
                let at = cx.at();
                cx.error(at, TypeMismatch::diag("the operands", name, "a padding value", "an unpack has none"));
            }
            let (Some(f), Some(t)) = (
                shaped(cx.ctx(), from, kind),
                shaped(cx.ctx(), to, kind),
            ) else {
                let (at, found) = (cx.at(), cx.type_string(from));
                cx.error(
                    at,
                    OperandTypeMismatch::diag("the operands", name, "tensor types", &found),
                );
                return Some(ConvertResult::Success);
            };
            // the packed side has the tiles after the outer dimensions, the unpacked side the dimensions they came from
            let (plain, packed) = if pack { (&f, &t) } else { (&t, &f) };
            let outer = plain.rank();
            let perm: Vec<i64> = perm.clone().unwrap_or_else(|| (0..outer as i64).collect());
            let is_perm = perm.len() == outer && {
                let mut seen = vec![false; outer];
                perm.iter().all(|&p| p >= 0 && (p as usize) < outer && !std::mem::replace(&mut seen[p as usize], true))
            };
            // the packed side's outer dimension that holds plain dimension `d`
            let at_outer = |d: usize| perm.iter().position(|&p| p as usize == d).unwrap_or(d);
            let mut ok = is_perm
                && f.elem == t.elem
                && positions.len() == tiles.len()
                && positions.iter().all(|&p| p >= 0 && (p as usize) < outer)
                && packed.rank() == outer + tiles.len();
            if ok {
                for (k, (&p, &tile)) in positions.iter().zip(&tiles).enumerate() {
                    ok &= tile > 0
                        && packed.dims[outer + k]
                            .value()
                            .is_none_or(|n| n as i64 == tile);
                    if let (Some(d), Some(o)) = (
                        plain.dims[p as usize].value(),
                        packed.dims[at_outer(p as usize)].value(),
                    ) {
                        ok &= (d as i64 + tile - 1) / tile == o as i64;
                    }
                }
            }
            if !ok {
                let (at, found) = (cx.at(), cx.type_string(to));
                cx.error(
                    at,
                    TypeMismatch::diag(
                        "the result",
                        name,
                        &found,
                        "outer dimensions that count the tiles, then the tiles themselves",
                    ),
                );
            }
            if on_buffers {
                cx.results(&[]);
            } else {
                cx.results(&[to]);
            }
        }
        _ => return None,
    }
    Some(ConvertResult::Success)
}

fn write_ints(
    w: &mut Writer<'_>,
    ctx: &Context,
    module: &Module,
    op: &Op,
    key: &str,
) -> fmt::Result {
    w.write_str("[")?;
    for (i, item) in list_attr(ctx, module, op, key)
        .unwrap_or_default()
        .iter()
        .enumerate()
    {
        if i != 0 {
            w.write_str(", ")?;
        }
        if let AttrValue::Int(id, _) = item {
            w.write_str(
                &module
                    .get_int(*id)
                    .map_or("?".to_owned(), |n| n.to_string()),
            )?;
        }
    }
    w.write_str("]")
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
    let ty = |i: usize| module.value(op.operands[i].value).ty;
    let result = || module.value(op.results[0].0).ty;
    let n = op.operands.len();
    Some((|| match name {
        "tensor.gather" if n == 2 => {
            w.write_str("tensor.gather ")?;
            w.write_uses(module, &op.operands[0..1])?;
            w.write_str("[")?;
            w.write_uses(module, &op.operands[1..])?;
            w.write_str("] gather_dims(")?;
            write_ints(w, ctx, module, op, "gather_dims")?;
            w.write_str(") : (")?;
            w.write_type(ctx, module, ty(0))?;
            w.write_str(", ")?;
            w.write_type(ctx, module, ty(1))?;
            w.write_str(") -> ")?;
            w.write_type(ctx, module, result())
        }
        "tensor.scatter" if n == 3 => {
            w.write_str("tensor.scatter ")?;
            w.write_uses(module, &op.operands[0..1])?;
            w.write_str(" into ")?;
            w.write_uses(module, &op.operands[1..2])?;
            w.write_str("[")?;
            w.write_uses(module, &op.operands[2..])?;
            w.write_str("] scatter_dims(")?;
            write_ints(w, ctx, module, op, "scatter_dims")?;
            w.write_str(") : (")?;
            w.write_type(ctx, module, ty(0))?;
            w.write_str(", ")?;
            w.write_type(ctx, module, ty(1))?;
            w.write_str(", ")?;
            w.write_type(ctx, module, ty(2))?;
            w.write_str(") -> ")?;
            w.write_type(ctx, module, result())
        }
        "tensor.bitcast" if n == 1 => {
            w.write_str("tensor.bitcast ")?;
            w.write_uses(module, &op.operands)?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty(0))?;
            w.write_str(" to ")?;
            w.write_type(ctx, module, result())
        }
        "tensor.pack" | "tensor.unpack" if n == 2 || n == 3 => {
            write!(w, "{name} ")?;
            w.write_uses(module, &op.operands[0..1])?;
            if n == 3 {
                w.write_str(" padding_value(")?;
                w.write_uses(module, &op.operands[2..3])?;
                w.write_str(" : ")?;
                w.write_type(ctx, module, module.value(op.operands[2].value).ty)?;
                w.write_str(")")?;
            }
            if list_attr(ctx, module, op, "outer_dims_perm").is_some() {
                w.write_str(" outer_dims_perm = ")?;
                write_ints(w, ctx, module, op, "outer_dims_perm")?;
            }
            w.write_str(" inner_dims_pos = ")?;
            write_ints(w, ctx, module, op, "inner_dims_pos")?;
            w.write_str(" inner_tiles = ")?;
            write_ints(w, ctx, module, op, "inner_tiles")?;
            w.write_str(" into ")?;
            w.write_uses(module, &op.operands[1..2])?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty(0))?;
            w.write_str(" -> ")?;
            w.write_type(ctx, module, ty(1))
        }
        _ => Err(fmt::Error),
    })())
}
