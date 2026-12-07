//! The rest of `vector`: moving vectors to and from memory, rearranging lanes, and the product ops.
//!
//! ```text
//! %v = vector.load %m[%i, %j] : memref<8x8xf32>, vector<4xf32>
//! vector.store %v, %m[%i] : memref<?xf32>, vector<4xf32>
//! %v = vector.transfer_read %m[%i], %pad : memref<?xf32>, vector<4xf32>      (out of bounds lanes are %pad)
//! vector.transfer_write %v, %m[%i] : vector<4xf32>, memref<?xf32>            (out of bounds lanes are not written)
//! %r = vector.shuffle %a, %b [0, 5, 1] : vector<4xf32>, vector<4xf32>        (-> vector<3xf32>)
//! %r = vector.swizzle %table, %indices : vector<16xi8>                       (idx < N ? table[idx] : 0)
//! %r = vector.shape_cast %v : vector<2x4xf32> to vector<8xf32>               %r = vector.bitcast %v : vector<4xi32> to vector<4xf32>
//! %r = vector.transpose %v, [1, 0] : vector<2x3xf32> to vector<3x2xf32>
//! %r = vector.outerproduct %a, %b : vector<4xf32>, vector<8xf32>             (-> vector<4x8xf32>)
//! %x = vector.extract %v[1, 2] : f32 from vector<2x3xf32>                    %w = vector.insert %x, %v[1, 2] : f32 into vector<2x3xf32>
//! %m = vector.create_mask %n : vector<4xi1>                                  vector.print %v : vector<4xf32>
//! %r = vector.contract {indexing_maps = […], iterator_types = […]} %a, %b, %c : vector<…>, vector<…> into vector<…>
//! ```

use std::fmt;

use dark_lang_diagnostics::errors::diganostic_error::{
    OperandTypeMismatch, TypeMismatch, UnexpectedOperandCount,
};
use smallvec::SmallVec;

use crate::{
    lexer::Tok::*,
    parser::{
        convert::dialect::{ConvertResult, OpConv},
        cst::{dialect::CstParserResult, node::NodeKind, parser::Parser},
        dialects::shaped::{
            Kind, indices, op_uses, parse_flat_list, parse_type_pair, shaped, uses_of,
        },
        ir::{
            attr::AttrValue,
            context::Context,
            dumper::Writer,
            ids::TypeId,
            loc::TokenSpanIndex,
            module::Module,
            op::Op,
            types::{Type, VecDim},
        },
    },
};

pub(super) const OPS: &[&str] = &[
    "vector.load",
    "vector.store",
    "vector.transfer_read",
    "vector.transfer_write",
    "vector.shuffle",
    "vector.swizzle",
    "vector.shape_cast",
    "vector.bitcast",
    "vector.transpose",
    "vector.outerproduct",
    "vector.extract",
    "vector.insert",
    "vector.create_mask",
    "vector.print",
    "vector.contract",
];

pub(super) fn parse(p: &mut Parser, name: &str) -> Option<CstParserResult> {
    match name {
        "vector.load" => {
            p.value_use();
            p.operands_in(LBracket, RBracket);
            p.colon_types();
        }
        "vector.store" => {
            p.value_use();
            p.expect(Comma);
            p.value_use();
            p.operands_in(LBracket, RBracket);
            p.colon_types();
        }
        "vector.transfer_read" => {
            p.value_use();
            p.operands_in(LBracket, RBracket);
            p.expect(Comma);
            p.value_use();
            p.colon_types();
        }
        "vector.transfer_write" => {
            p.value_use();
            p.expect(Comma);
            p.value_use();
            p.operands_in(LBracket, RBracket);
            p.colon_types();
        }
        "vector.shuffle" => {
            p.value_use();
            p.expect(Comma);
            p.value_use();
            parse_flat_list(p);
            p.colon_types();
        }
        "vector.swizzle" => {
            p.value_use();
            p.expect(Comma);
            p.value_use();
            p.colon_types();
        }
        "vector.shape_cast" | "vector.bitcast" => {
            p.value_use();
            parse_type_pair(p, "to");
        }
        "vector.transpose" => {
            p.value_use();
            p.expect(Comma);
            parse_flat_list(p);
            parse_type_pair(p, "to");
        }
        "vector.outerproduct" => {
            p.value_use();
            p.expect(Comma);
            p.value_use();
            p.colon_types();
        }
        "vector.extract" => {
            p.value_use();
            parse_flat_list(p);
            parse_type_pair(p, "from");
        }
        "vector.insert" => {
            p.value_use();
            p.expect(Comma);
            p.value_use();
            parse_flat_list(p);
            parse_type_pair(p, "into");
        }
        "vector.create_mask" => {
            p.operands();
            p.colon_type();
        }
        "vector.print" => {
            p.value_use();
            p.colon_type();
        }
        "vector.contract" => {
            p.opt_attr_dict();
            p.operands();
            let sign = p.start();
            if p.expect(Colon) {
                p.ty();
                p.expect(Comma);
                p.ty();
                p.expect_kw("into");
                p.ty();
            }
            sign.complete(p, NodeKind::ExprList);
        }
        _ => return None,
    }
    Some(CstParserResult::Success)
}

fn vector_parts(cx: &OpConv, ty: TypeId) -> Option<(TypeId, SmallVec<[VecDim; 2]>)> {
    match cx.type_of(ty)? {
        Type::Vector { elem, dims } => Some((elem, dims)),
        _ => None,
    }
}

fn require_vector(
    cx: &mut OpConv,
    name: &str,
    ty: TypeId,
) -> Option<(TypeId, SmallVec<[VecDim; 2]>)> {
    let parts = vector_parts(cx, ty);
    if parts.is_none() {
        let (at, found) = (cx.at(), cx.type_string(ty));
        cx.error(
            at,
            OperandTypeMismatch::diag("the operand", name, "a vector type", &found),
        );
    }
    parts
}

fn lanes(dims: &[VecDim]) -> Option<u64> {
    dims.iter().try_fold(1u64, |n, d| match d {
        VecDim::Fixed(k) => n.checked_mul(u64::from(*k)),
        _ => None,
    })
}

fn ints(cx: &mut OpConv, list: crate::parser::cst::NodeId) -> Vec<i64> {
    cx.children(list)
        .into_iter()
        .filter_map(|n| cx.text_of(n).trim().parse::<i64>().ok())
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

fn flat_list(cx: &mut OpConv) -> Vec<i64> {
    let list = cx
        .children(cx.node())
        .into_iter()
        .find(|&n| cx.kind(n) == NodeKind::ExprList);
    list.map(|l| ints(cx, l)).unwrap_or_default()
}

/// The two types of a `: A <word> B` signature.
fn type_pair(cx: &mut OpConv) -> Option<(TypeId, TypeId)> {
    let sign = cx.find(NodeKind::CastTypeSig)?;
    let nodes = cx.children(sign);
    let [a, b] = nodes.as_slice() else {
        return None;
    };
    Some((cx.ty(*a), cx.ty(*b)))
}

fn mismatch(cx: &mut OpConv, name: &str, got: TypeId, wanted: &str) {
    let (at, found) = (cx.at(), cx.type_string(got));
    cx.error(at, TypeMismatch::diag("the result", name, &found, wanted));
}

pub(super) fn convert(cx: &mut OpConv<'_, '_>, name: &str) -> Option<ConvertResult> {
    let index = cx.intern_type(Type::Index);
    match name {
        // vector.load %m[i…] : memref<…>, vector<…>
        "vector.load" => {
            let tys = cx.colon_types();
            let [memory, vector] = tys[..] else {
                return arity(cx, name, 2, tys.len());
            };
            let Some(s) = shaped(cx.ctx(), memory, Kind::Memref) else {
                return not_memref(cx, name, memory);
            };
            if let Some(&m) = op_uses(cx).first() {
                cx.operand(m, Some(memory));
            }
            indices(cx, name, s.rank());
            if let Some((elem, _)) = require_vector(cx, name, vector) {
                if elem != s.elem {
                    mismatch(
                        cx,
                        name,
                        vector,
                        "a vector of the element type of the memory",
                    );
                }
            }
            cx.results(&[vector]);
        }
        // vector.store %v, %m[i…] : memref<…>, vector<…>
        "vector.store" => {
            let tys = cx.colon_types();
            let [memory, vector] = tys[..] else {
                return arity(cx, name, 2, tys.len());
            };
            let Some(s) = shaped(cx.ctx(), memory, Kind::Memref) else {
                return not_memref(cx, name, memory);
            };
            let uses = op_uses(cx);
            if let (Some(&v), Some(&m)) = (uses.first(), uses.get(1)) {
                cx.operand(v, Some(vector));
                cx.operand(m, Some(memory));
            }
            indices(cx, name, s.rank());
            if let Some((elem, _)) = require_vector(cx, name, vector) {
                if elem != s.elem {
                    mismatch(
                        cx,
                        name,
                        vector,
                        "a vector of the element type of the memory",
                    );
                }
            }
            cx.results(&[]);
        }
        // %v = vector.transfer_read %m[i…], %pad : memref<…>, vector<…>
        "vector.transfer_read" => {
            let tys = cx.colon_types();
            let [memory, vector] = tys[..] else {
                return arity(cx, name, 2, tys.len());
            };
            let Some(s) = shaped(cx.ctx(), memory, Kind::Memref) else {
                return not_memref(cx, name, memory);
            };
            let uses = op_uses(cx);
            if let (Some(&m), Some(&pad)) = (uses.first(), uses.get(1)) {
                cx.operand(m, Some(memory));
                indices(cx, name, s.rank());
                cx.operand(pad, Some(s.elem));
            }
            if let Some((elem, _)) = require_vector(cx, name, vector) {
                if elem != s.elem {
                    mismatch(
                        cx,
                        name,
                        vector,
                        "a vector of the element type of the memory",
                    );
                }
            }
            cx.results(&[vector]);
        }
        // vector.transfer_write %v, %m[i…] : vector<…>, memref<…>
        "vector.transfer_write" => {
            let tys = cx.colon_types();
            let [vector, memory] = tys[..] else {
                return arity(cx, name, 2, tys.len());
            };
            let Some(s) = shaped(cx.ctx(), memory, Kind::Memref) else {
                return not_memref(cx, name, memory);
            };
            let uses = op_uses(cx);
            if let (Some(&v), Some(&m)) = (uses.first(), uses.get(1)) {
                cx.operand(v, Some(vector));
                cx.operand(m, Some(memory));
            }
            indices(cx, name, s.rank());
            if let Some((elem, _)) = require_vector(cx, name, vector) {
                if elem != s.elem {
                    mismatch(
                        cx,
                        name,
                        vector,
                        "a vector of the element type of the memory",
                    );
                }
            }
            cx.results(&[]);
        }
        // %r = vector.swizzle %table, %indices : vector<16xi8>
        "vector.swizzle" => {
            let tys = cx.colon_types();
            let [ty] = tys[..] else {
                return arity(cx, name, 1, tys.len());
            };
            let uses = op_uses(cx);
            if let (Some(&t), Some(&idx)) = (uses.first(), uses.get(1)) {
                cx.operand(t, Some(ty));
                cx.operand(idx, Some(ty));
            }
            let Some((elem, dims)) = require_vector(cx, name, ty) else {
                return Some(ConvertResult::Success);
            };
            let valid_shape = matches!(dims.as_slice(), [VecDim::Fixed(n)] if *n > 0);
            let valid_elem = matches!(cx.ctx().get_type(elem.base()), Some(Type::Integer(_)));
            if !valid_shape || !valid_elem {
                mismatch(
                    cx,
                    name,
                    ty,
                    "a 1D fixed integer vector (such as vector<16xi8>)",
                );
            }
            cx.results(&[ty]);
        }
        // %r = vector.shuffle %a, %b [mask] : vector<n x T>, vector<m x T>
        "vector.shuffle" => {
            let tys = cx.colon_types();
            let [a_ty, b_ty] = tys[..] else {
                return arity(cx, name, 2, tys.len());
            };
            let mask = flat_list(cx);
            set_ints(cx, "mask", &mask);
            let uses = op_uses(cx);
            if let (Some(&a), Some(&b)) = (uses.first(), uses.get(1)) {
                cx.operand(a, Some(a_ty));
                cx.operand(b, Some(b_ty));
            }
            let (Some((ea, da)), Some((eb, db))) = (
                require_vector(cx, name, a_ty),
                require_vector(cx, name, b_ty),
            ) else {
                return Some(ConvertResult::Success);
            };
            let available = lanes(&da).unwrap_or(0) + lanes(&db).unwrap_or(0);
            if ea != eb
                || da.len() != 1
                || db.len() != 1
                || mask.iter().any(|&i| i < 0 || i as u64 >= available)
            {
                mismatch(
                    cx,
                    name,
                    b_ty,
                    "one dimensional vectors of one element type, with a mask that names lanes of them",
                );
            }
            let result = cx.intern_type(Type::Vector {
                elem: ea,
                dims: SmallVec::from_elem(VecDim::Fixed(mask.len() as u32), 1),
            });
            cx.results(&[result]);
        }
        "vector.shape_cast" | "vector.bitcast" => {
            let Some((from, to)) = type_pair(cx) else {
                return Some(ConvertResult::Success);
            };
            if let Some(&v) = op_uses(cx).first() {
                cx.operand(v, Some(from));
            }
            if let (Some((ea, da)), Some((eb, db))) =
                (require_vector(cx, name, from), require_vector(cx, name, to))
            {
                let fits = if name == "vector.shape_cast" {
                    ea == eb && lanes(&da).is_some() && lanes(&da) == lanes(&db)
                } else {
                    da == db
                };
                if !fits {
                    mismatch(
                        cx,
                        name,
                        to,
                        if name == "vector.shape_cast" {
                            "a vector of the same element with as many lanes"
                        } else {
                            "a vector of the same shape"
                        },
                    );
                }
            }
            cx.results(&[to]);
        }
        "vector.transpose" => {
            let Some((from, to)) = type_pair(cx) else {
                return Some(ConvertResult::Success);
            };
            let perm = flat_list(cx);
            set_ints(cx, "permutation", &perm);
            if let Some(&v) = op_uses(cx).first() {
                cx.operand(v, Some(from));
            }
            if let (Some((ea, da)), Some((eb, db))) =
                (require_vector(cx, name, from), require_vector(cx, name, to))
            {
                let mut sorted = perm.clone();
                sorted.sort_unstable();
                let ok = sorted.iter().copied().eq(0..da.len() as i64)
                    && ea == eb
                    && db.len() == da.len()
                    && perm
                        .iter()
                        .enumerate()
                        .all(|(k, &p)| db[k] == da[p as usize]);
                if !ok {
                    mismatch(
                        cx,
                        name,
                        to,
                        "the dimensions of the source in the order of the permutation",
                    );
                }
            }
            cx.results(&[to]);
        }
        // %r = vector.outerproduct %a, %b : vector<n>, vector<m>
        "vector.outerproduct" => {
            let tys = cx.colon_types();
            let [a_ty, b_ty] = tys[..] else {
                return arity(cx, name, 2, tys.len());
            };
            let uses = op_uses(cx);
            if let (Some(&a), Some(&b)) = (uses.first(), uses.get(1)) {
                cx.operand(a, Some(a_ty));
                cx.operand(b, Some(b_ty));
            }
            let (Some((ea, da)), Some((eb, db))) = (
                require_vector(cx, name, a_ty),
                require_vector(cx, name, b_ty),
            ) else {
                return Some(ConvertResult::Success);
            };
            if ea != eb || da.len() != 1 || db.len() != 1 {
                mismatch(
                    cx,
                    name,
                    b_ty,
                    "a one dimensional vector of the element type of the first",
                );
            }
            let mut dims = da.clone();
            dims.extend(db.iter().copied());
            let result = cx.intern_type(Type::Vector { elem: ea, dims });
            cx.results(&[result]);
        }
        // %x = vector.extract %v[pos…] : T from vector<…>
        "vector.extract" => {
            let Some((result, from)) = type_pair(cx) else {
                return Some(ConvertResult::Success);
            };
            let position = flat_list(cx);
            set_ints(cx, "position", &position);
            if let Some(&v) = op_uses(cx).first() {
                cx.operand(v, Some(from));
            }
            if let Some((elem, dims)) = require_vector(cx, name, from) {
                let in_range = position.len() <= dims.len()
                    && position.iter().zip(dims.iter()).all(|(&p, d)| in_bounds(p, d));
                let rest: SmallVec<[VecDim; 2]> =
                    dims.iter().skip(position.len()).copied().collect();
                let expected = if rest.is_empty() {
                    elem
                } else {
                    cx.intern_type(Type::Vector { elem, dims: rest })
                };
                if !in_range || expected != result {
                    mismatch(
                        cx,
                        name,
                        result,
                        "what is left of the vector after the positions",
                    );
                }
            }
            cx.results(&[result]);
        }
        // %w = vector.insert %x, %v[pos…] : T into vector<…>
        "vector.insert" => {
            let Some((value_ty, into)) = type_pair(cx) else {
                return Some(ConvertResult::Success);
            };
            let position = flat_list(cx);
            set_ints(cx, "position", &position);
            let uses = op_uses(cx);
            if let (Some(&x), Some(&v)) = (uses.first(), uses.get(1)) {
                cx.operand(x, Some(value_ty));
                cx.operand(v, Some(into));
            }
            if let Some((elem, dims)) = require_vector(cx, name, into) {
                let rest: SmallVec<[VecDim; 2]> =
                    dims.iter().skip(position.len()).copied().collect();
                let expected = if rest.is_empty() {
                    elem
                } else {
                    cx.intern_type(Type::Vector { elem, dims: rest })
                };
                let in_range = position.len() <= dims.len()
                    && position.iter().zip(dims.iter()).all(|(&p, d)| in_bounds(p, d));
                if !in_range || expected != value_ty {
                    mismatch(
                        cx,
                        name,
                        value_ty,
                        "what is left of the vector after the positions",
                    );
                }
            }
            cx.results(&[into]);
        }
        // %m = vector.create_mask %n, … : vector<…xi1>
        "vector.create_mask" => {
            let Some(ty) = cx.colon_type() else {
                return Some(ConvertResult::Success);
            };
            let list = cx.find(NodeKind::OperandList);
            let given = list.map(|l| uses_of(cx, l)).unwrap_or_default();
            let rank = vector_parts(cx, ty).map_or(0, |(_, d)| d.len());
            let got = given.len();
            for u in given {
                cx.operand(u, Some(index));
            }
            if got != rank {
                return arity(cx, name, rank, got);
            }
            if !matches!(vector_parts(cx, ty), Some((e, _)) if matches!(cx.type_of(e), Some(Type::Integer(1))))
            {
                mismatch(cx, name, ty, "a vector of i1");
            }
            cx.results(&[ty]);
        }
        "vector.print" => {
            if let Some(ty) = cx.colon_type() {
                if let Some(&v) = op_uses(cx).first() {
                    cx.operand(v, Some(ty));
                }
            }
            cx.results(&[]);
        }
        // %r = vector.contract {…} %a, %b, %c : A, B into C
        "vector.contract" => {
            if let Some(dict) = cx.find(NodeKind::AttrDict) {
                cx.attrs_from(dict);
            }
            let sign = cx.children(cx.node()).into_iter().find(|&n| {
                cx.kind(n) == NodeKind::ExprList
                    && !cx.children(n).is_empty()
                    && cx
                        .children(n)
                        .iter()
                        .all(|&c| cx.kind(c) != NodeKind::ValueUse)
            });
            let tys: Vec<TypeId> = sign
                .map(|s| cx.children(s))
                .unwrap_or_default()
                .into_iter()
                .map(|n| cx.ty(n))
                .collect();
            let [a_ty, b_ty, c_ty] = tys[..] else {
                return arity(cx, name, 3, tys.len());
            };
            let list = cx.find(NodeKind::OperandList);
            let given = list.map(|l| uses_of(cx, l)).unwrap_or_default();
            if given.len() != 3 {
                return arity(cx, name, 3, given.len());
            }
            for (u, t) in given.into_iter().zip([a_ty, b_ty, c_ty]) {
                cx.operand(u, Some(t));
            }
            let elems = [a_ty, b_ty, c_ty].map(|t| vector_parts(cx, t).map(|(e, _)| e));
            if elems.iter().any(Option::is_none) || elems[0] != elems[1] && elems[0] != elems[2] {
                mismatch(
                    cx,
                    name,
                    c_ty,
                    "vectors, the accumulator of the element type of the products",
                );
            }
            cx.results(&[c_ty]);
        }
        _ => return None,
    }
    Some(ConvertResult::Success)
}

fn arity(cx: &mut OpConv, name: &str, want: usize, got: usize) -> Option<ConvertResult> {
    let at = cx.at();
    cx.error(
        at,
        UnexpectedOperandCount::diag(name, &want.to_string(), got),
    );
    Some(ConvertResult::Success)
}

fn not_memref(cx: &mut OpConv, name: &str, ty: TypeId) -> Option<ConvertResult> {
    let (at, found) = (cx.at(), cx.type_string(ty));
    cx.error(
        at,
        OperandTypeMismatch::diag("the memory", name, "a memref type", &found),
    );
    Some(ConvertResult::Success)
}

fn attr<'c>(ctx: &'c Context, module: &Module, op: &Op, key: &str) -> Option<&'c AttrValue> {
    let key = module.attr_key(key);
    match ctx.get_attr(op.attrs)? {
        AttrValue::Dict(items, _) => items
            .iter()
            .find(|(k, _)| *k == key)
            .and_then(|(_, v)| ctx.get_attr(*v)),
        _ => None,
    }
}

fn write_ints(
    w: &mut Writer<'_>,
    ctx: &Context,
    module: &Module,
    op: &Op,
    key: &str,
) -> fmt::Result {
    w.write_str("[")?;
    if let Some(AttrValue::List(items, _)) = attr(ctx, module, op, key) {
        for (i, item) in items.iter().enumerate() {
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
    let types = |w: &mut Writer<'_>, tys: &[TypeId]| -> fmt::Result {
        for (i, t) in tys.iter().enumerate() {
            if i != 0 {
                w.write_str(", ")?;
            }
            w.write_type(ctx, module, *t)?;
        }
        Ok(())
    };
    Some((|| match name {
        "vector.load" if n >= 1 => {
            w.write_str("vector.load ")?;
            w.write_uses(module, &op.operands[0..1])?;
            w.write_str("[")?;
            w.write_uses(module, &op.operands[1..])?;
            w.write_str("] : ")?;
            types(w, &[ty(0), result()])
        }
        "vector.store" if n >= 2 => {
            w.write_str("vector.store ")?;
            w.write_uses(module, &op.operands[0..1])?;
            w.write_str(", ")?;
            w.write_uses(module, &op.operands[1..2])?;
            w.write_str("[")?;
            w.write_uses(module, &op.operands[2..])?;
            w.write_str("] : ")?;
            types(w, &[ty(1), ty(0)])
        }
        "vector.transfer_read" if n >= 2 => {
            w.write_str("vector.transfer_read ")?;
            w.write_uses(module, &op.operands[0..1])?;
            w.write_str("[")?;
            w.write_uses(module, &op.operands[1..n - 1])?;
            w.write_str("], ")?;
            w.write_uses(module, &op.operands[n - 1..])?;
            w.write_str(" : ")?;
            types(w, &[ty(0), result()])
        }
        "vector.transfer_write" if n >= 2 => {
            w.write_str("vector.transfer_write ")?;
            w.write_uses(module, &op.operands[0..1])?;
            w.write_str(", ")?;
            w.write_uses(module, &op.operands[1..2])?;
            w.write_str("[")?;
            w.write_uses(module, &op.operands[2..])?;
            w.write_str("] : ")?;
            types(w, &[ty(0), ty(1)])
        }
        "vector.shuffle" if n == 2 => {
            w.write_str("vector.shuffle ")?;
            w.write_uses(module, &op.operands)?;
            w.write_str(" ")?;
            write_ints(w, ctx, module, op, "mask")?;
            w.write_str(" : ")?;
            types(w, &[ty(0), ty(1)])
        }
        "vector.swizzle" if n == 2 => {
            w.write_str("vector.swizzle ")?;
            w.write_uses(module, &op.operands)?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty(0))
        }
        "vector.shape_cast" | "vector.bitcast" if n == 1 => {
            write!(w, "{name} ")?;
            w.write_uses(module, &op.operands)?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty(0))?;
            w.write_str(" to ")?;
            w.write_type(ctx, module, result())
        }
        "vector.transpose" if n == 1 => {
            w.write_str("vector.transpose ")?;
            w.write_uses(module, &op.operands)?;
            w.write_str(", ")?;
            write_ints(w, ctx, module, op, "permutation")?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty(0))?;
            w.write_str(" to ")?;
            w.write_type(ctx, module, result())
        }
        "vector.outerproduct" if n == 2 => {
            w.write_str("vector.outerproduct ")?;
            w.write_uses(module, &op.operands)?;
            w.write_str(" : ")?;
            types(w, &[ty(0), ty(1)])
        }
        "vector.extract" if n == 1 => {
            w.write_str("vector.extract ")?;
            w.write_uses(module, &op.operands)?;
            write_ints(w, ctx, module, op, "position")?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, result())?;
            w.write_str(" from ")?;
            w.write_type(ctx, module, ty(0))
        }
        "vector.insert" if n == 2 => {
            w.write_str("vector.insert ")?;
            w.write_uses(module, &op.operands[0..1])?;
            w.write_str(", ")?;
            w.write_uses(module, &op.operands[1..2])?;
            write_ints(w, ctx, module, op, "position")?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty(0))?;
            w.write_str(" into ")?;
            w.write_type(ctx, module, ty(1))
        }
        "vector.create_mask" => {
            w.write_str("vector.create_mask ")?;
            w.write_uses(module, &op.operands)?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, result())
        }
        "vector.print" if n == 1 => {
            w.write_str("vector.print ")?;
            w.write_uses(module, &op.operands)?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty(0))
        }
        "vector.contract" if n == 3 => {
            w.write_str("vector.contract")?;
            w.write_extra_attrs(ctx, module, op.attrs, &[], " ")?;
            w.write_str(" ")?;
            w.write_uses(module, &op.operands)?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty(0))?;
            w.write_str(", ")?;
            w.write_type(ctx, module, ty(1))?;
            w.write_str(" into ")?;
            w.write_type(ctx, module, ty(2))
        }
        _ => Err(fmt::Error),
    })())
}

/// Whether position `p` is inside dimension `d`. A size that is a value parameter is known only in an instance, where MLIR checks it again;
/// in the generic body any position that is not negative may be.
fn in_bounds(p: i64, d: &VecDim) -> bool {
    match d {
        VecDim::Fixed(k) => p >= 0 && (p as u64) < u64::from(*k),
        VecDim::Param(_) => p >= 0,
        VecDim::Scalable(_) => false,
    }
}
