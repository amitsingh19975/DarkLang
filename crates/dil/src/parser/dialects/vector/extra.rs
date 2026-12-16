//! The rest of MLIR's `vector` ops: slices and elements of vectors, interleaving, `step`, `vscale`, masks, multi-dimensional reductions and scans,
//! the masked, expanding, compressing, gathering and scattering memory ops, the matrix ops, `type_cast`, `reshape` and `vector.mask`.
//!
//! ```text
//! %r = vector.extract_strided_slice %v {offsets = [2], sizes = [2], strides = [1]} : vector<4xf32> to vector<2xf32>
//! %r = vector.insert_strided_slice %s, %d {offsets = [0, 2], strides = [1]} : vector<2xf32> into vector<4x4xf32>
//! %v = vector.from_elements %a, %b : vector<2xf32>             %a, %b = vector.to_elements %v : vector<2xf32>
//! %i = vector.step : vector<4xindex>                           %n = vector.vscale
//! %m = vector.constant_mask [3, 2] : vector<4x3xi1>
//! %r = vector.interleave %a, %b : vector<4xi32> -> vector<8xi32>      %a, %b = vector.deinterleave %v : vector<8xi32> -> vector<4xi32>
//! %r = vector.multi_reduction <add>, %v, %acc [1] : vector<4x8xf32> to vector<4xf32>
//! %r, %t = vector.scan <add>, %v, %init {inclusive = true, reduction_dim = 1} : vector<4x8xf32>, vector<4xf32>
//! %r = vector.maskedload %m[%i], %mask, %pass : memref<?xf32>, vector<4xi1>, vector<4xf32> into vector<4xf32>
//! vector.maskedstore %m[%i], %mask, %v : memref<?xf32>, vector<4xi1>, vector<4xf32>
//! %r = vector.expandload %m[%i], %mask, %pass : …    vector.compressstore %m[%i], %mask, %v : …
//! %r = vector.gather %m[%i][%idx], %mask, %pass : memref<?xf32>, vector<4xi32>, vector<4xi1>, vector<4xf32> into vector<4xf32>
//! vector.scatter %m[%i][%idx], %mask, %v : memref<?xf32>, vector<4xi32>, vector<4xi1>, vector<4xf32>
//! %r = vector.flat_transpose %m {rows = 2 : i32, columns = 4 : i32} : vector<8xf32> -> vector<8xf32>
//! %r = vector.matrix_multiply %a, %b {lhs_rows = 2 : i32, lhs_columns = 3 : i32, rhs_columns = 4 : i32} : (vector<6xf32>, vector<12xf32>) -> vector<8xf32>
//! %r = vector.reshape %v, [%n], [%m], [4] : vector<4x2xf32> to vector<2x4xf32>
//! %t = vector.type_cast %m : memref<4x8xf32> to memref<vector<4x8xf32>>
//! %r = vector.mask %m { vector.reduction <add>, %v : vector<4xf32> into f32 } : vector<4xi1> -> f32
//! ```
//!
//! A combining kind may be written `<add>` or `add`. The matrix ops take their matrices column-major, flat, as LLVM's matrix intrinsics do. `scan`
//! and `multi_reduction` fold along the dimensions named, row-major. Under `vector.mask` a `reduction`, `multi_reduction`, `transfer_read` and
//! `transfer_write` are defined (masked-off lanes are skipped, read as the pass-through, or give the neutral element).

use std::fmt;
use std::sync::Arc;

use smallvec::SmallVec;

use crate::{
    lexer::Tok::*,
    parser::{
        convert::dialect::{ConvertResult, OpConv},
        cst::{dialect::CstParserResult, node::NodeKind, parser::Parser},
        declarative::{Arity, Constraint, OpSpec, OperandSpec, ResultSpec, TypeRule},
        dialects::shaped::{Kind, indices, op_uses, parse_flat_list, parse_type_pair, shaped, uses_of},
        ir::{
            attr::AttrValue,
            context::Context,
            dumper::Writer,
            flags::OpFlags,
            ids::{OpId, TypeId},
            loc::TokenSpanIndex,
            module::Module,
            op::Op,
            types::{Type, VecDim},
        },
        verify::{DialectVerify, Severity, VerifyCx, report_diag},
    },
    vm::{
        Flow, Value, VmFrame,
        memory::{lanes, make_vector},
    },
};
use dark_lang_diagnostics::errors::diganostic_error::BadVectorOp;

use super::VectorDialect;

const fn operand(name: &'static str, arity: Arity, constraint: Constraint, ty: TypeRule) -> OperandSpec {
    OperandSpec { name, arity, constraint, ty }
}

const fn vector_result(name: &'static str, ty: TypeRule) -> ResultSpec {
    ResultSpec { name, ty, constraint: Constraint::Vector }
}

static EXTRACT_STRIDED_SLICE: OpSpec = OpSpec {
    name: "vector.extract_strided_slice",
    operands: &[operand("source", Arity::One, Constraint::Vector, TypeRule::Free)],
    results: &[vector_result("result", TypeRule::Free)],
    format: "$source attr-dict : type($source) to type($result)",
    flags: OpFlags::PURE,
    hidden: &[],
    type_attrs: &[],
};

static INSERT_STRIDED_SLICE: OpSpec = OpSpec {
    name: "vector.insert_strided_slice",
    operands: &[
        operand("source", Arity::One, Constraint::Vector, TypeRule::Free),
        operand("dest", Arity::One, Constraint::Vector, TypeRule::Free),
    ],
    results: &[vector_result("result", TypeRule::Same("dest"))],
    format: "$source, $dest attr-dict : type($source) into type($dest)",
    flags: OpFlags::PURE,
    hidden: &[],
    type_attrs: &[],
};

static FROM_ELEMENTS: OpSpec = OpSpec {
    name: "vector.from_elements",
    operands: &[operand("elements", Arity::Variadic, Constraint::Any, TypeRule::Free)],
    results: &[vector_result("result", TypeRule::Free)],
    format: "$elements attr-dict : type($result)",
    flags: OpFlags::PURE,
    hidden: &[],
    type_attrs: &[],
};

static STEP: OpSpec = OpSpec {
    name: "vector.step",
    operands: &[],
    results: &[vector_result("result", TypeRule::Free)],
    format: "attr-dict : type($result)",
    flags: OpFlags::PURE,
    hidden: &[],
    type_attrs: &[],
};

static VSCALE: OpSpec = OpSpec {
    name: "vector.vscale",
    operands: &[],
    results: &[ResultSpec { name: "result", ty: TypeRule::Index, constraint: Constraint::Any }],
    format: "attr-dict",
    flags: OpFlags::PURE,
    hidden: &[],
    type_attrs: &[],
};

static INTERLEAVE: OpSpec = OpSpec {
    name: "vector.interleave",
    operands: &[operand("operands", Arity::Exactly(2), Constraint::Vector, TypeRule::Free)],
    results: &[vector_result("result", TypeRule::Free)],
    format: "$operands attr-dict : type($operands) -> type($result)",
    flags: OpFlags::PURE,
    hidden: &[],
    type_attrs: &[],
};

static DEINTERLEAVE: OpSpec = OpSpec {
    name: "vector.deinterleave",
    operands: &[operand("source", Arity::One, Constraint::Vector, TypeRule::Free)],
    results: &[vector_result("res1", TypeRule::Free), vector_result("res2", TypeRule::Same("res1"))],
    format: "$source attr-dict : type($source) -> type($res1)",
    flags: OpFlags::PURE,
    hidden: &[],
    type_attrs: &[],
};

static FLAT_TRANSPOSE: OpSpec = OpSpec {
    name: "vector.flat_transpose",
    operands: &[operand("matrix", Arity::One, Constraint::Vector, TypeRule::Free)],
    results: &[vector_result("result", TypeRule::Free)],
    format: "$matrix attr-dict : type($matrix) -> type($result)",
    flags: OpFlags::PURE,
    hidden: &[],
    type_attrs: &[],
};

static MATRIX_MULTIPLY: OpSpec = OpSpec {
    name: "vector.matrix_multiply",
    operands: &[
        operand("lhs", Arity::One, Constraint::Vector, TypeRule::Free),
        operand("rhs", Arity::One, Constraint::Vector, TypeRule::Free),
    ],
    results: &[vector_result("result", TypeRule::Free)],
    format: "$lhs, $rhs attr-dict : ( type($lhs) , type($rhs) ) -> type($result)",
    flags: OpFlags::PURE,
    hidden: &[],
    type_attrs: &[],
};

/// The ops that a table describes.
pub(super) static DECLARATIVE: &[&OpSpec] = &[
    &EXTRACT_STRIDED_SLICE,
    &INSERT_STRIDED_SLICE,
    &FROM_ELEMENTS,
    &STEP,
    &VSCALE,
    &INTERLEAVE,
    &DEINTERLEAVE,
    &FLAT_TRANSPOSE,
    &MATRIX_MULTIPLY,
];

/// The ops with a syntax of their own.
pub(super) const CUSTOM: &[&str] = &[
    "vector.to_elements",
    "vector.constant_mask",
    "vector.multi_reduction",
    "vector.scan",
    "vector.maskedload",
    "vector.maskedstore",
    "vector.expandload",
    "vector.compressstore",
    "vector.gather",
    "vector.scatter",
    "vector.reshape",
    "vector.type_cast",
    "vector.mask",
    "vector.yield",
];

pub(super) fn names(out: &mut Vec<&'static str>) {
    out.extend(DECLARATIVE.iter().map(|s| s.name));
    out.extend(CUSTOM);
}

pub(super) fn flags(name: &str) -> Option<OpFlags> {
    Some(match name {
        "vector.maskedload" | "vector.expandload" | "vector.gather" => OpFlags::MAY_LOAD,
        "vector.maskedstore" | "vector.compressstore" | "vector.scatter" => OpFlags::MAY_STORE,
        "vector.yield" => OpFlags::TERMINATOR | OpFlags::YIELD,
        "vector.mask" => OpFlags::empty(),
        "vector.to_elements" | "vector.constant_mask" | "vector.multi_reduction" | "vector.scan" | "vector.reshape" | "vector.type_cast" => OpFlags::PURE,
        _ => return None,
    })
}

// ── syntax ───────────────────────────────────────────────────────────────────

/// `<add>` or `add`.
fn kind(p: &mut Parser) {
    if p.at(LAngle) {
        p.expect(LAngle);
        p.expect(Identifier);
        p.expect(RAngle);
    } else {
        p.expect(Identifier);
    }
}

/// `: A, B, C` and then maybe `into D`, as one node.
fn signature(p: &mut Parser, into: bool) {
    let m = p.start();
    if p.expect(Colon) {
        p.ty();
        while p.eat(Comma) {
            p.ty();
        }
        if into && p.opt_keyword("into") {
            p.ty();
        }
    }
    m.complete(p, NodeKind::CastTypeSig);
}

pub(super) fn parse(p: &mut Parser, name: &str) -> Option<CstParserResult> {
    match name {
        "vector.to_elements" => {
            p.value_use();
            p.colon_type();
        }
        "vector.constant_mask" => {
            parse_flat_list(p);
            p.colon_type();
        }
        "vector.multi_reduction" => {
            kind(p);
            p.expect(Comma);
            p.value_use();
            p.expect(Comma);
            p.value_use();
            parse_flat_list(p);
            parse_type_pair(p, "to");
        }
        "vector.scan" => {
            kind(p);
            p.expect(Comma);
            p.value_use();
            p.expect(Comma);
            p.value_use();
            p.opt_attr_dict();
            signature(p, false);
        }
        "vector.maskedload" | "vector.expandload" | "vector.maskedstore" | "vector.compressstore" => {
            p.value_use();
            p.operands_in(LBracket, RBracket);
            p.expect(Comma);
            p.value_use();
            p.expect(Comma);
            p.value_use();
            signature(p, name.ends_with("load"));
        }
        "vector.gather" | "vector.scatter" => {
            p.value_use();
            p.operands_in(LBracket, RBracket);
            p.operands_in(LBracket, RBracket);
            p.expect(Comma);
            p.value_use();
            p.expect(Comma);
            p.value_use();
            p.opt_attr_dict();
            signature(p, name == "vector.gather");
        }
        "vector.reshape" => {
            p.value_use();
            p.expect(Comma);
            p.operands_in(LBracket, RBracket);
            p.expect(Comma);
            p.operands_in(LBracket, RBracket);
            p.expect(Comma);
            parse_flat_list(p);
            parse_type_pair(p, "to");
        }
        "vector.type_cast" => {
            p.value_use();
            parse_type_pair(p, "to");
        }
        "vector.mask" => {
            p.value_use();
            if p.eat(Comma) {
                p.value_use();
            }
            p.region();
            p.opt_attr_dict();
            // `: vector<4xi1> -> T`, or just `: vector<4xi1>`
            let m = p.start();
            if p.expect(Colon) {
                p.ty();
                if p.eat(Arrow) {
                    p.ty();
                    while p.eat(Comma) {
                        p.ty();
                    }
                }
            }
            m.complete(p, NodeKind::CastTypeSig);
        }
        "vector.yield" => {
            p.operands();
            if p.at(Colon) {
                p.colon_types();
            }
        }
        _ => return None,
    }
    Some(CstParserResult::Success)
}

// ── conversion ───────────────────────────────────────────────────────────────

fn ints(cx: &mut OpConv, list: crate::parser::cst::NodeId) -> Vec<i64> {
    cx.children(list).into_iter().filter_map(|n| cx.text_of(n).trim().parse::<i64>().ok()).collect()
}

fn set_ints(cx: &mut OpConv, key: &str, values: &[i64]) {
    let attr = AttrValue::List(values.iter().map(|n| AttrValue::Int(cx.int_id(i128::from(*n)), TokenSpanIndex::INVALID)).collect(), TokenSpanIndex::INVALID);
    let attr = cx.intern_attr(attr);
    cx.set_attr(key, attr);
}

fn flat_list(cx: &mut OpConv) -> Vec<i64> {
    let list = cx.children(cx.node()).into_iter().find(|&n| cx.kind(n) == NodeKind::ExprList);
    list.map(|l| ints(cx, l)).unwrap_or_default()
}

/// The combining kind: the word of the first token that is one.
fn kind_of(cx: &mut OpConv) -> Option<String> {
    let tokens = cx.tokens();
    tokens.iter().map(|&t| cx.token_text(t)).find(|t| t.chars().all(|c| c.is_ascii_alphabetic()) && !t.is_empty())
}

/// The types of a `: A, B into C` signature.
fn types(cx: &mut OpConv) -> Vec<TypeId> {
    let Some(sign) = cx.find(NodeKind::CastTypeSig) else { return Vec::new() };
    cx.children(sign).into_iter().map(|n| cx.ty(n)).collect()
}

fn vector_parts(cx: &OpConv, ty: TypeId) -> Option<(TypeId, SmallVec<[VecDim; 2]>)> {
    match cx.type_of(ty)? {
        Type::Vector { elem, dims } => Some((elem, dims)),
        _ => None,
    }
}

fn bad(cx: &mut OpConv, name: &str, why: &str) -> Option<ConvertResult> {
    let at = cx.at();
    cx.error(at, BadVectorOp::diag(name, why));
    Some(ConvertResult::Success)
}

fn attr_dict(cx: &mut OpConv) {
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
}

pub(super) fn convert(cx: &mut OpConv<'_, '_>, name: &str) -> Option<ConvertResult> {
    let index = cx.intern_type(Type::Index);
    match name {
        "vector.to_elements" => {
            let ty = cx.colon_type()?;
            let (elem, dims) = vector_parts(cx, ty)?;
            if let Some(&v) = op_uses(cx).first() {
                cx.operand(v, Some(ty));
            }
            let n: u64 = dims.iter().map(|d| if let VecDim::Fixed(k) = d { u64::from(*k) } else { 0 }).product();
            let results = vec![elem; n as usize];
            cx.results(&results);
        }
        "vector.constant_mask" => {
            let ty = cx.colon_type()?;
            let sizes = flat_list(cx);
            set_ints(cx, "mask_dim_sizes", &sizes);
            cx.results(&[ty]);
        }
        "vector.multi_reduction" => {
            let kind = kind_of(cx)?;
            let attr = cx.str_attr(&kind);
            cx.set_attr("kind", attr);
            let dims = flat_list(cx);
            set_ints(cx, "reduction_dims", &dims);
            let sign = cx.find(NodeKind::CastTypeSig)?;
            let nodes = cx.children(sign);
            let [a, b] = nodes.as_slice() else { return bad(cx, name, "a source type and a result type") };
            let (from, to) = (cx.ty(*a), cx.ty(*b));
            let uses = op_uses(cx);
            if let (Some(&src), Some(&acc)) = (uses.first(), uses.get(1)) {
                cx.operand(src, Some(from));
                cx.operand(acc, Some(to));
            }
            cx.results(&[to]);
        }
        "vector.scan" => {
            let kind = kind_of(cx)?;
            let attr = cx.str_attr(&kind);
            cx.set_attr("kind", attr);
            attr_dict(cx);
            let tys = types(cx);
            let [source, initial] = tys[..] else { return bad(cx, name, "a source type and an initial value type") };
            let uses = op_uses(cx);
            if let (Some(&src), Some(&init)) = (uses.first(), uses.get(1)) {
                cx.operand(src, Some(source));
                cx.operand(init, Some(initial));
            }
            cx.results(&[source, initial]);
        }
        "vector.maskedload" | "vector.expandload" | "vector.maskedstore" | "vector.compressstore" => {
            let load = name.ends_with("load");
            let tys = types(cx);
            let (memory, mask, value) = match (&tys[..], load) {
                ([m, k, v, _], true) => (*m, *k, *v),
                ([m, k, v], false) => (*m, *k, *v),
                _ => return bad(cx, name, "the types of the memory, the mask and the vector"),
            };
            let Some(s) = shaped(cx.ctx(), memory, Kind::Memref) else { return bad(cx, name, "the base is a memref") };
            let uses = op_uses(cx);
            if let (Some(&base), Some(&k), Some(&v)) = (uses.first(), uses.get(1), uses.get(2)) {
                cx.operand(base, Some(memory));
                indices(cx, name, s.rank());
                cx.operand(k, Some(mask));
                cx.operand(v, Some(value));
            }
            cx.results(&if load { vec![tys[3]] } else { vec![] });
        }
        "vector.gather" | "vector.scatter" => {
            let load = name == "vector.gather";
            attr_dict(cx);
            let tys = types(cx);
            let (memory, idx, mask, value) = match (&tys[..], load) {
                ([m, i, k, v, _], true) => (*m, *i, *k, *v),
                ([m, i, k, v], false) => (*m, *i, *k, *v),
                _ => return bad(cx, name, "the types of the base, the index vector, the mask and the vector"),
            };
            let Some(s) = shaped(cx.ctx(), memory, Kind::Memref) else { return bad(cx, name, "the base is a memref") };
            let uses = op_uses(cx);
            let lists = cx.find_all(NodeKind::OperandList);
            if let (Some(&base), Some(&k), Some(&v), [first, second]) = (uses.first(), uses.get(1), uses.get(2), &lists[..]) {
                cx.operand(base, Some(memory));
                let at = uses_of(cx, *first);
                let got = at.len();
                for u in at {
                    cx.operand(u, Some(index));
                }
                if got != s.rank() {
                    return bad(cx, name, "one index for each dimension of the base");
                }
                for u in uses_of(cx, *second) {
                    cx.operand(u, Some(idx));
                }
                cx.operand(k, Some(mask));
                cx.operand(v, Some(value));
            }
            cx.results(&if load { vec![tys[4]] } else { vec![] });
        }
        "vector.reshape" => {
            let sign = cx.find(NodeKind::CastTypeSig)?;
            let nodes = cx.children(sign);
            let [a, b] = nodes.as_slice() else { return bad(cx, name, "a source type and a result type") };
            let (from, to) = (cx.ty(*a), cx.ty(*b));
            let fixed = flat_list(cx);
            set_ints(cx, "fixed_vector_sizes", &fixed);
            let uses = op_uses(cx);
            if let Some(&v) = uses.first() {
                cx.operand(v, Some(from));
            }
            let lists = cx.find_all(NodeKind::OperandList);
            for l in lists {
                for u in uses_of(cx, l) {
                    cx.operand(u, Some(index));
                }
            }
            cx.results(&[to]);
        }
        "vector.type_cast" => {
            let sign = cx.find(NodeKind::CastTypeSig)?;
            let nodes = cx.children(sign);
            let [a, b] = nodes.as_slice() else { return bad(cx, name, "a source type and a result type") };
            let (from, to) = (cx.ty(*a), cx.ty(*b));
            if let Some(&m) = op_uses(cx).first() {
                cx.operand(m, Some(from));
            }
            cx.results(&[to]);
        }
        "vector.mask" => {
            let uses = op_uses(cx);
            let sign = cx.find(NodeKind::CastTypeSig)?;
            let nodes = cx.children(sign);
            let tys: Vec<TypeId> = nodes.iter().map(|&n| cx.ty(n)).collect();
            let (mask, results) = (*tys.first()?, tys[1..].to_vec());
            if let Some(&m) = uses.first() {
                cx.operand(m, Some(mask));
            }
            if let Some(&pass) = uses.get(1) {
                cx.operand(pass, results.first().copied());
            }
            if let Some(region) = cx.find(NodeKind::Region) {
                let r = cx.region(region);
                // the end of the body gives what the masked op gives
                cx.ensure_terminator_yielding_last(r, "vector.yield");
            }
            attr_dict(cx);
            cx.results(&results);
        }
        "vector.yield" => {
            let tys = cx.colon_types();
            let uses = cx.find(NodeKind::OperandList).map(|l| uses_of(cx, l)).unwrap_or_else(|| op_uses(cx));
            for (u, t) in uses.into_iter().zip(tys.iter().map(|t| Some(*t)).chain(std::iter::repeat(None))) {
                cx.operand(u, t);
            }
            cx.results(&[]);
        }
        _ => return None,
    }
    Some(ConvertResult::Success)
}

// ── printing ─────────────────────────────────────────────────────────────────

fn list(ctx: &Context, module: &Module, op: &Op, key: &str) -> Vec<i64> {
    crate::parser::dialects::shaped::list_attr(ctx, module, op, key)
        .unwrap_or_default()
        .iter()
        .filter_map(|a| match a {
            AttrValue::Int(id, _) => module.get_int(*id).and_then(|n| i64::try_from(n).ok()),
            _ => None,
        })
        .collect()
}

fn write_list(w: &mut Writer<'_>, values: &[i64]) -> fmt::Result {
    w.write_str("[")?;
    for (i, v) in values.iter().enumerate() {
        if i != 0 {
            w.write_str(", ")?;
        }
        write!(w, "{v}")?;
    }
    w.write_str("]")
}

fn text_attr(ctx: &Context, module: &Module, op: &Op, key: &str) -> Option<String> {
    let k = module.attr_key(key);
    match ctx.get_attr(op.attrs)? {
        AttrValue::Dict(items, _) => items.iter().find(|(x, _)| *x == k).and_then(|(_, v)| match ctx.get_attr(*v) {
            Some(AttrValue::Str(s, _)) => Some(module.get_string(*s).to_owned()),
            Some(AttrValue::Id(s, _)) => Some(module.get_ident(*s).to_owned()),
            _ => None,
        }),
        _ => None,
    }
}

/// The attributes of `op` but `skip`, as ` {k = v, …}` (nothing when there are none).
fn extras(w: &mut Writer<'_>, ctx: &Context, module: &Module, op: &Op, skip: &[&str]) -> fmt::Result {
    w.write_extra_attrs(ctx, module, op.attrs, skip, " ")
}

pub(super) fn dump(w: &mut Writer<'_>, ctx: &Context, module: &Module, op: &Op) -> Option<fmt::Result> {
    let name = module.get_string(op.name);
    if !CUSTOM.contains(&name) {
        return None;
    }
    let ty = |i: usize| module.value(op.operands[i].value).ty;
    let result = |i: usize| module.value(op.results[i].0).ty;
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
        "vector.to_elements" if op.operands.len() == 1 => {
            w.write_str("vector.to_elements ")?;
            w.write_uses(module, &op.operands)?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty(0))
        }
        "vector.constant_mask" if op.results.len() == 1 => {
            w.write_str("vector.constant_mask ")?;
            write_list(w, &list(ctx, module, op, "mask_dim_sizes"))?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, result(0))
        }
        "vector.multi_reduction" if op.operands.len() == 2 => {
            write!(w, "vector.multi_reduction <{}>, ", text_attr(ctx, module, op, "kind").unwrap_or_default())?;
            w.write_uses(module, &op.operands)?;
            w.write_str(" ")?;
            write_list(w, &list(ctx, module, op, "reduction_dims"))?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty(0))?;
            w.write_str(" to ")?;
            w.write_type(ctx, module, result(0))
        }
        "vector.scan" if op.operands.len() == 2 => {
            write!(w, "vector.scan <{}>, ", text_attr(ctx, module, op, "kind").unwrap_or_default())?;
            w.write_uses(module, &op.operands)?;
            extras(w, ctx, module, op, &["kind"])?;
            w.write_str(" : ")?;
            types(w, &[ty(0), ty(1)])
        }
        "vector.maskedload" | "vector.expandload" | "vector.maskedstore" | "vector.compressstore" => {
            let load = name.ends_with("load");
            let n = op.operands.len();
            let rank = n.checked_sub(3).ok_or(fmt::Error)?;
            write!(w, "{name} ")?;
            w.write_uses(module, &op.operands[0..1])?;
            w.write_str("[")?;
            w.write_uses(module, &op.operands[1..1 + rank])?;
            w.write_str("], ")?;
            w.write_uses(module, &op.operands[1 + rank..])?;
            w.write_str(" : ")?;
            types(w, &[ty(0), ty(1 + rank), ty(2 + rank)])?;
            if load {
                w.write_str(" into ")?;
                w.write_type(ctx, module, result(0))?;
            }
            Ok(())
        }
        "vector.gather" | "vector.scatter" => {
            let load = name == "vector.gather";
            let n = op.operands.len();
            let memory = module.value(op.operands[0].value).ty;
            let rank = match ctx.get_type(memory.base()) {
                Some(Type::Memref { dims, .. }) => dims.len(),
                _ => return Err(fmt::Error),
            };
            if n != rank + 4 {
                return Err(fmt::Error);
            }
            write!(w, "{name} ")?;
            w.write_uses(module, &op.operands[0..1])?;
            w.write_str("[")?;
            w.write_uses(module, &op.operands[1..1 + rank])?;
            w.write_str("][")?;
            w.write_uses(module, &op.operands[1 + rank..2 + rank])?;
            w.write_str("], ")?;
            w.write_uses(module, &op.operands[2 + rank..])?;
            extras(w, ctx, module, op, &[])?;
            w.write_str(" : ")?;
            types(w, &[memory, ty(1 + rank), ty(2 + rank), ty(3 + rank)])?;
            if load {
                w.write_str(" into ")?;
                w.write_type(ctx, module, result(0))?;
            }
            Ok(())
        }
        "vector.reshape" if !op.operands.is_empty() => {
            let fixed = list(ctx, module, op, "fixed_vector_sizes");
            let (input, output) = (module.value(op.operands[0].value).ty, result(0));
            let rest = &op.operands[1..];
            let rank_in = match ctx.get_type(input.base()) {
                Some(Type::Vector { dims, .. }) => dims.len(),
                _ => return Err(fmt::Error),
            };
            let (a, b) = rest.split_at(rank_in.min(rest.len()));
            w.write_str("vector.reshape ")?;
            w.write_uses(module, &op.operands[0..1])?;
            w.write_str(", [")?;
            w.write_uses(module, a)?;
            w.write_str("], [")?;
            w.write_uses(module, b)?;
            w.write_str("], ")?;
            write_list(w, &fixed)?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, input)?;
            w.write_str(" to ")?;
            w.write_type(ctx, module, output)
        }
        "vector.type_cast" if op.operands.len() == 1 => {
            w.write_str("vector.type_cast ")?;
            w.write_uses(module, &op.operands)?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty(0))?;
            w.write_str(" to ")?;
            w.write_type(ctx, module, result(0))
        }
        "vector.mask" if !op.operands.is_empty() && op.regions.len() == 1 => {
            w.write_str("vector.mask ")?;
            w.write_uses(module, &op.operands)?;
            w.write_str(" ")?;
            // (the `vector.yield` that ends the body is written as it is: MLIR elides it only when the masked op gives what is yielded)
            w.write_region_body(ctx, module, op.regions[0], false, None)?;
            w.write_str(" : ")?;
            w.write_type(ctx, module, ty(0))?;
            if !op.results.is_empty() {
                w.write_str(" -> ")?;
                let tys: Vec<TypeId> = op.results.iter().map(|(v, _)| module.value(*v).ty).collect();
                types(w, &tys)?;
            }
            Ok(())
        }
        "vector.yield" => {
            w.write_str("vector.yield")?;
            if !op.operands.is_empty() {
                w.write_str(" ")?;
                w.write_uses(module, &op.operands)?;
                w.write_str(" : ")?;
                let tys: Vec<TypeId> = op.operands.iter().map(|u| module.value(u.value).ty).collect();
                types(w, &tys)?;
            }
            Ok(())
        }
        _ => Err(fmt::Error),
    })())
}

// ── verification ─────────────────────────────────────────────────────────────

fn vector_shape(ctx: &Context, ty: TypeId) -> Option<(TypeId, Vec<u32>)> {
    match ctx.get_type(ty.base())? {
        Type::Vector { elem, dims } => {
            let fixed: Option<Vec<u32>> = dims.iter().map(|d| if let VecDim::Fixed(n) = d { Some(*n) } else { None }).collect();
            Some((*elem, fixed?))
        }
        _ => None,
    }
}

fn int_list(ctx: &Context, module: &Module, op: OpId, key: &str) -> Option<Vec<i64>> {
    let data = module.op(op);
    let k = module.attr_key(key);
    let AttrValue::Dict(items, _) = ctx.get_attr(data.attrs)? else { return None };
    let AttrValue::List(values, _) = ctx.get_attr(items.iter().find(|(x, _)| *x == k)?.1)? else { return None };
    values
        .iter()
        .map(|v| match v {
            AttrValue::Int(id, _) => module.get_int(*id).and_then(|n| i64::try_from(n).ok()),
            AttrValue::Typed { value, .. } => match ctx.get_attr(*value) {
                Some(AttrValue::Int(id, _)) => module.get_int(*id).and_then(|n| i64::try_from(n).ok()),
                _ => None,
            },
            _ => None,
        })
        .collect()
}

fn int_attr(ctx: &Context, module: &Module, op: OpId, key: &str) -> Option<i64> {
    let k = module.attr_key(key);
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(op).attrs)? else { return None };
    let mut a = ctx.get_attr(items.iter().find(|(x, _)| *x == k)?.1)?;
    loop {
        match a {
            AttrValue::Typed { value, .. } => a = ctx.get_attr(*value)?,
            AttrValue::Int(id, _) => return module.get_int(*id).and_then(|n| i64::try_from(n).ok()),
            _ => return None,
        }
    }
}

fn is_bool(ctx: &Context, ty: TypeId) -> bool {
    matches!(ctx.get_type(ty.base()), Some(Type::Integer(1)))
}

/// What is wrong with `op`, when it is one of these ops and something is.
fn check(module: &Module, ctx: &Context, op: OpId) -> Option<String> {
    let data = module.op(op);
    let name = module.get_string(data.name);
    let ty = |i: usize| module.value(data.operands[i].value).ty;
    let result = |i: usize| module.value(data.results[i].0).ty;
    let shape = |t: TypeId| vector_shape(ctx, t);
    let product = |d: &[u32]| d.iter().map(|&n| u64::from(n)).product::<u64>();
    Some(match name {
        "vector.extract_strided_slice" => {
            let ((e, d), (e2, d2)) = (shape(ty(0))?, shape(result(0))?);
            let (offsets, sizes, strides) = (int_list(ctx, module, op, "offsets")?, int_list(ctx, module, op, "sizes")?, int_list(ctx, module, op, "strides")?);
            if e != e2 || d2.len() != d.len() {
                "the result is a vector of the same element and rank as the source".into()
            } else if offsets.len() != sizes.len() || sizes.len() != strides.len() || offsets.len() > d.len() {
                "offsets, sizes and strides are as long as each other and no longer than the rank".into()
            } else if strides.iter().any(|&s| s != 1) {
                "the strides are all 1".into()
            } else if (0..d.len()).any(|i| match (offsets.get(i), sizes.get(i)) {
                (Some(&o), Some(&s)) => o < 0 || s < 0 || o + s > i64::from(d[i]) || i64::from(d2[i]) != s,
                _ => d2[i] != d[i],
            }) {
                "a slice that fits the source, and the sizes are those of the result".into()
            } else {
                return None;
            }
        }
        "vector.insert_strided_slice" => {
            let ((e, sd), (e2, dd)) = (shape(ty(0))?, shape(ty(1))?);
            let (offsets, strides) = (int_list(ctx, module, op, "offsets")?, int_list(ctx, module, op, "strides")?);
            if e != e2 || sd.len() > dd.len() {
                "the source has the element of the destination and no more dimensions".into()
            } else if offsets.len() != dd.len() || strides.len() != sd.len() || strides.iter().any(|&s| s != 1) {
                "one offset for each dimension of the destination, and a stride of 1 for each of the source".into()
            } else {
                let lead = dd.len() - sd.len();
                if (0..sd.len()).any(|i| offsets[lead + i] < 0 || offsets[lead + i] + i64::from(sd[i]) > i64::from(dd[lead + i])) || offsets[..lead].iter().zip(&dd).any(|(&o, &d)| o < 0 || o >= i64::from(d)) {
                    "the source fits the destination at the offsets".into()
                } else {
                    return None;
                }
            }
        }
        "vector.from_elements" => {
            let (e, d) = shape(result(0))?;
            if data.operands.len() as u64 != product(&d) {
                format!("{} elements for a vector of {} lanes", data.operands.len(), product(&d))
            } else if (0..data.operands.len()).any(|i| ty(i) != e) {
                "every element has the element type of the vector".into()
            } else {
                return None;
            }
        }
        "vector.step" => {
            let (e, d) = shape(result(0))?;
            if d.len() != 1 || !matches!(ctx.get_type(e.base()), Some(Type::Index)) {
                "a vector of one dimension of `index`".into()
            } else {
                return None;
            }
        }
        "vector.interleave" => {
            let ((e, a), (_, b), (e2, r)) = (shape(ty(0))?, shape(ty(1))?, shape(result(0))?);
            let mut want = a.clone();
            if let Some(last) = want.last_mut() {
                *last *= 2;
            }
            if a != b || e != e2 || r != want || a.is_empty() {
                "two vectors alike and a result twice as long in the last dimension".into()
            } else {
                return None;
            }
        }
        "vector.deinterleave" => {
            let ((e, s), (e2, r1), (_, r2)) = (shape(ty(0))?, shape(result(0))?, shape(result(1))?);
            let mut want = s.clone();
            if let Some(last) = want.last_mut() {
                *last /= 2;
            }
            if s.last().is_none_or(|n| n % 2 != 0) || e != e2 || r1 != want || r2 != want {
                "a source with an even last dimension and two results of half of it".into()
            } else {
                return None;
            }
        }
        "vector.flat_transpose" => {
            let (rows, columns) = (int_attr(ctx, module, op, "rows")?, int_attr(ctx, module, op, "columns")?);
            let (_, d) = shape(ty(0))?;
            if ty(0) != result(0) || rows < 1 || columns < 1 || product(&d) != (rows * columns) as u64 {
                "a flat vector of rows × columns lanes, and a result of the same type".into()
            } else {
                return None;
            }
        }
        "vector.matrix_multiply" => {
            let (lr, lc, rc) = (int_attr(ctx, module, op, "lhs_rows")?, int_attr(ctx, module, op, "lhs_columns")?, int_attr(ctx, module, op, "rhs_columns")?);
            let ((e, a), (e2, b), (e3, r)) = (shape(ty(0))?, shape(ty(1))?, shape(result(0))?);
            if e != e2 || e != e3 || lr < 1 || lc < 1 || rc < 1 || product(&a) != (lr * lc) as u64 || product(&b) != (lc * rc) as u64 || product(&r) != (lr * rc) as u64 {
                "flat matrices of lhs_rows × lhs_columns, lhs_columns × rhs_columns and lhs_rows × rhs_columns lanes of one element type".into()
            } else {
                return None;
            }
        }
        "vector.to_elements" => return None,
        "vector.constant_mask" => {
            let (e, d) = shape(result(0))?;
            let sizes = int_list(ctx, module, op, "mask_dim_sizes")?;
            if !is_bool(ctx, e) || sizes.len() != d.len() || sizes.iter().zip(&d).any(|(&s, &n)| s < 0 || s > i64::from(n)) {
                "a mask of `i1`s with a size no more than the dimension for each dimension".into()
            } else {
                return None;
            }
        }
        "vector.multi_reduction" => {
            let (e, d) = shape(ty(0))?;
            let dims = int_list(ctx, module, op, "reduction_dims")?;
            let mut seen = vec![false; d.len()];
            let valid = dims.iter().all(|&k| k >= 0 && (k as usize) < d.len() && !std::mem::replace(&mut seen[k as usize], true));
            let rest: Vec<u32> = d.iter().enumerate().filter(|(i, _)| !seen[*i]).map(|(_, &n)| n).collect();
            let result_ok = match shape(result(0)) {
                Some((e2, r)) => e2 == e && r == rest && !rest.is_empty(),
                None => result(0) == e && rest.is_empty(),
            };
            if !valid || !result_ok || ty(1) != result(0) {
                "dimensions of the source that are reduced once each, a result of the others, and an accumulator of the result's type".into()
            } else {
                return None;
            }
        }
        "vector.scan" => {
            let (e, d) = shape(ty(0))?;
            let dim = int_attr(ctx, module, op, "reduction_dim")?;
            if dim < 0 || dim as usize >= d.len() {
                "a reduction_dim inside the rank".into()
            } else {
                let rest: Vec<u32> = d.iter().enumerate().filter(|(i, _)| *i != dim as usize).map(|(_, &n)| n).collect();
                let init_ok = match shape(ty(1)) {
                    Some((e2, r)) => e2 == e && r == rest && !rest.is_empty(),
                    None => ty(1) == e && rest.is_empty(),
                };
                if !init_ok || result(0) != ty(0) || result(1) != ty(1) {
                    "an initial value of the source without the reduced dimension, and results of the types of the source and of the initial value".into()
                } else {
                    return None;
                }
            }
        }
        "vector.maskedload" | "vector.expandload" | "vector.maskedstore" | "vector.compressstore" => {
            let load = name.ends_with("load");
            let n = data.operands.len();
            let rank = n.checked_sub(3)?;
            let (mask, value) = (ty(1 + rank), if load { result(0) } else { ty(2 + rank) });
            let ((me, md), (ve, vd)) = (shape(mask)?, shape(value)?);
            let memory = ctx.get_type(ty(0).base())?;
            let Type::Memref { elem, dims, .. } = memory else { return Some("the base is a memref".into()) };
            if dims.len() != rank || *elem != ve || !is_bool(ctx, me) || md != vd || vd.len() != 1 || (load && ty(2 + rank) != value) {
                "a memref of the vector's element, one index for each dimension, a mask of `i1`s as long as the vector, and a pass-through of the vector's type".into()
            } else {
                return None;
            }
        }
        "vector.gather" | "vector.scatter" => {
            let load = name == "vector.gather";
            let n = data.operands.len();
            let rank = n.checked_sub(4)?;
            let (idx, mask, value) = (ty(1 + rank), ty(2 + rank), if load { result(0) } else { ty(3 + rank) });
            let ((ie, id), (me, md), (ve, vd)) = (shape(idx)?, shape(mask)?, shape(value)?);
            let Some(Type::Memref { elem, dims, .. }) = ctx.get_type(ty(0).base()) else { return Some("the base is a memref".into()) };
            let integral = matches!(ctx.get_type(ie.base()), Some(Type::Integer(_) | Type::Index));
            if dims.len() != rank || *elem != ve || !integral || !is_bool(ctx, me) || id != vd || md != vd || (load && ty(3 + rank) != value) {
                "a memref of the vector's element, one index for each dimension, an index vector and a mask as long as the vector, and a pass-through of its type".into()
            } else {
                return None;
            }
        }
        "vector.reshape" => {
            let ((e, a), (e2, b)) = (shape(ty(0))?, shape(result(0))?);
            if e != e2 || product(&a) != product(&b) {
                "a result with as many lanes as the source".into()
            } else {
                return None;
            }
        }
        "vector.type_cast" => {
            let (Some(Type::Memref { elem, dims, .. }), Some(Type::Memref { elem: velem, dims: rdims, .. })) = (ctx.get_type(ty(0).base()), ctx.get_type(result(0).base())) else {
                return Some("a memref cast to a memref".into());
            };
            let fixed: Option<Vec<u32>> = dims.iter().map(|d| d.value().map(|n| n as u32)).collect();
            let (ve, vd) = shape(*velem)?;
            if !rdims.is_empty() || fixed.as_deref() != Some(&vd[..]) || ve != *elem {
                "a memref of static shape cast to a memref with no dimensions that holds a vector of that shape".into()
            } else {
                return None;
            }
        }
        "vector.mask" => {
            let (me, _) = shape(ty(0))?;
            if !is_bool(ctx, me) || data.regions.len() != 1 {
                "a mask of `i1`s and a body".into()
            } else {
                return None;
            }
        }
        _ => return None,
    })
}

impl DialectVerify for VectorDialect {
    fn verify(&self, cx: &VerifyCx<'_>, ops: &[OpId]) {
        for &op in ops {
            if let Some(why) = check(cx.module(), cx.ctx(), op) {
                let name = cx.module().get_string(cx.module().op(op).name);
                report_diag(cx, op, Severity::Error, BadVectorOp::diag(name, &why));
            }
        }
    }
}

// ── the VM ───────────────────────────────────────────────────────────────────

fn dims(frame: &VmFrame<'_>, ty: TypeId) -> Result<Vec<usize>, String> {
    match frame.ctx.get_type(ty.base()) {
        Some(Type::Vector { dims, .. }) => dims
            .iter()
            .map(|d| match d {
                VecDim::Fixed(n) => Ok(*n as usize),
                VecDim::Scalable(n) => Ok(*n as usize * crate::vm::memory::vscale()),
                VecDim::Param(_) => Err("a generic vector size".to_owned()),
            })
            .collect(),
        _ => Err("not a vector type".into()),
    }
}

fn vector(value: Value) -> Result<Vec<Value>, String> {
    value.lanes().ok_or_else(|| "not a vector value".to_owned())
}

fn attr_ints(frame: &VmFrame<'_>, op: OpId, key: &str) -> Result<Vec<usize>, String> {
    int_list(frame.ctx, frame.module, op, key)
        .ok_or_else(|| format!("no `{key}`"))?
        .into_iter()
        .map(|n| usize::try_from(n).map_err(|_| format!("`{key}` holds a negative number")))
        .collect()
}

/// The index of lane `flat` in a row-major array of `dims`.
fn unravel(mut flat: usize, dims: &[usize]) -> Vec<usize> {
    let mut at = vec![0; dims.len()];
    for (k, d) in dims.iter().enumerate().rev() {
        at[k] = flat % d.max(&1);
        flat /= d.max(&1);
    }
    at
}

fn ravel(at: &[usize], dims: &[usize]) -> usize {
    at.iter().zip(dims).fold(0, |flat, (i, d)| flat * d + i)
}

fn product(dims: &[usize]) -> usize {
    dims.iter().product()
}

/// A memref operand's descriptor: `(aligned, offset, sizes, strides)`.
fn descriptor(frame: &VmFrame<'_>, op: OpId, at: usize) -> Result<(i64, i64, Vec<i64>, Vec<i64>), String> {
    let Value::Struct(fields) = frame.operand(op, at)? else {
        return Err("the memory is a memref descriptor".into());
    };
    let words = crate::vm::boxed::descriptor_words(&fields)?;
    let rank = words.len().saturating_sub(3) / 2;
    let word = |i: usize| words.get(i).copied().ok_or_else(|| "a short descriptor".to_owned());
    Ok((word(1)?, word(2)?, (0..rank).map(|k| word(3 + k)).collect::<Result<_, _>>()?, (0..rank).map(|k| word(3 + rank + k)).collect::<Result<_, _>>()?))
}

/// The address of the element at `indices` of the memref operand `at`, with `bump` added to the last index.
fn address(frame: &VmFrame<'_>, op: OpId, at: usize, step: i64, bump: i64) -> Result<usize, String> {
    let (aligned, offset, _, strides) = descriptor(frame, op, at)?;
    let rank = strides.len();
    let mut element = offset;
    for k in 0..rank {
        let mut i = frame.operand(op, at + 1 + k)?.int()?;
        if k + 1 == rank {
            i += bump;
        }
        element += i * strides[k];
    }
    Ok((aligned + element * step) as usize)
}

fn element_of(frame: &VmFrame<'_>, ty: TypeId) -> Result<TypeId, String> {
    lanes(frame.ctx, ty).map(|(_, e)| e).ok_or_else(|| "a vector type".to_owned())
}

fn size_of(frame: &VmFrame<'_>, ty: TypeId) -> Result<i64, String> {
    Ok(crate::vm::memory::size_of(frame.module, frame.ctx, ty)? as i64)
}

fn make(frame: &VmFrame<'_>, ty: TypeId, items: Vec<Value>) -> Value {
    make_vector(frame.ctx, ty, items)
}

fn active(mask: &Value) -> Result<Vec<bool>, String> {
    Ok(vector(mask.clone())?.iter().map(|v| v.int().map(|n| n & 1 != 0)).collect::<Result<_, _>>()?)
}

/// The fold of `kind` over `items`, starting from `start` (or the first of them).
fn fold(frame: &VmFrame<'_>, op: OpId, kind: &str, element: TypeId, start: Option<Value>, items: &[Value]) -> Result<Option<Value>, String> {
    let float = crate::vm::num::float_kind(frame.ctx, element).is_some();
    let arith = super::vm::combine_op(kind, float)?;
    let mut folded = start;
    for item in items {
        folded = Some(match folded {
            None => item.clone(),
            Some(acc) => crate::parser::dialects::arith::vm::apply(frame, op, arith, element, vec![acc, item.clone()])?,
        });
    }
    Ok(folded)
}

pub(super) fn exec(frame: &mut VmFrame<'_>, op: OpId, name: &str) -> Result<Option<Flow>, String> {
    let ty0 = |frame: &VmFrame<'_>| frame.operand_type(op, 0);
    match name {
        "vector.vscale" => frame.set(op, 0, Value::Int(crate::vm::memory::vscale() as i64))?,
        "vector.step" => {
            let result = frame.result_type(op, 0)?;
            let n = product(&dims(frame, result)?);
            let items = (0..n as i64).map(Value::Int).collect();
            frame.set(op, 0, make(frame, result, items))?;
        }
        "vector.from_elements" => {
            let result = frame.result_type(op, 0)?;
            let items = frame.operands(op)?;
            frame.set(op, 0, make(frame, result, items))?;
        }
        "vector.to_elements" => {
            let items = vector(frame.operand(op, 0)?)?;
            for (i, item) in items.into_iter().enumerate() {
                frame.set(op, i, item)?;
            }
        }
        "vector.extract_strided_slice" => {
            let (source, result) = (ty0(frame)?, frame.result_type(op, 0)?);
            let (sd, rd) = (dims(frame, source)?, dims(frame, result)?);
            let (offsets, strides) = (attr_ints(frame, op, "offsets")?, attr_ints(frame, op, "strides")?);
            let items = vector(frame.operand(op, 0)?)?;
            let out = (0..product(&rd))
                .map(|flat| {
                    let at: Vec<usize> = unravel(flat, &rd).iter().enumerate().map(|(i, &x)| offsets.get(i).copied().unwrap_or(0) + x * strides.get(i).copied().unwrap_or(1)).collect();
                    items.get(ravel(&at, &sd)).cloned().ok_or_else(|| "a slice outside the vector".to_owned())
                })
                .collect::<Result<Vec<_>, _>>()?;
            frame.set(op, 0, make(frame, result, out))?;
        }
        "vector.insert_strided_slice" => {
            let (source, dest) = (ty0(frame)?, frame.operand_type(op, 1)?);
            let (sd, dd) = (dims(frame, source)?, dims(frame, dest)?);
            let (offsets, strides) = (attr_ints(frame, op, "offsets")?, attr_ints(frame, op, "strides")?);
            let (small, mut out) = (vector(frame.operand(op, 0)?)?, vector(frame.operand(op, 1)?)?);
            let lead = dd.len() - sd.len();
            for (flat, item) in small.into_iter().enumerate() {
                let idx = unravel(flat, &sd);
                let at: Vec<usize> = (0..dd.len()).map(|j| offsets[j] + if j >= lead { idx[j - lead] * strides[j - lead] } else { 0 }).collect();
                *out.get_mut(ravel(&at, &dd)).ok_or("a slice outside the vector")? = item;
            }
            frame.set(op, 0, make(frame, dest, out))?;
        }
        "vector.interleave" => {
            let result = frame.result_type(op, 0)?;
            let d = dims(frame, ty0(frame)?)?;
            let (a, b) = (vector(frame.operand(op, 0)?)?, vector(frame.operand(op, 1)?)?);
            let last = *d.last().ok_or("a vector with no dimension")?;
            let mut out = Vec::with_capacity(a.len() * 2);
            for row in 0..a.len() / last.max(1) {
                for i in 0..last {
                    out.push(a[row * last + i].clone());
                    out.push(b[row * last + i].clone());
                }
            }
            frame.set(op, 0, make(frame, result, out))?;
        }
        "vector.deinterleave" => {
            let result = frame.result_type(op, 0)?;
            let d = dims(frame, ty0(frame)?)?;
            let items = vector(frame.operand(op, 0)?)?;
            let last = *d.last().ok_or("a vector with no dimension")?;
            let (mut even, mut odd) = (Vec::new(), Vec::new());
            for row in 0..items.len() / last.max(1) {
                for i in 0..last / 2 {
                    even.push(items[row * last + 2 * i].clone());
                    odd.push(items[row * last + 2 * i + 1].clone());
                }
            }
            frame.set(op, 0, make(frame, result, even))?;
            frame.set(op, 1, make(frame, result, odd))?;
        }
        "vector.constant_mask" => {
            let result = frame.result_type(op, 0)?;
            let d = dims(frame, result)?;
            let sizes = attr_ints(frame, op, "mask_dim_sizes")?;
            let items = (0..product(&d)).map(|flat| Value::Int(unravel(flat, &d).iter().zip(&sizes).all(|(i, s)| i < s) as i64)).collect();
            frame.set(op, 0, make(frame, result, items))?;
        }
        "vector.multi_reduction" => {
            let kind = frame.attr_name(op, "kind").ok_or("a reduction with no kind")?;
            let (source, result) = (ty0(frame)?, frame.result_type(op, 0)?);
            let (sd, element) = (dims(frame, source)?, element_of(frame, source)?);
            let reduced = attr_ints(frame, op, "reduction_dims")?;
            let kept: Vec<usize> = (0..sd.len()).filter(|i| !reduced.contains(i)).collect();
            let kept_dims: Vec<usize> = kept.iter().map(|&i| sd[i]).collect();
            let items = vector(frame.operand(op, 0)?)?;
            let acc = frame.operand(op, 1)?;
            let mut folded: Vec<Option<Value>> = match acc.lanes() {
                Some(lanes) => lanes.into_iter().map(Some).collect(),
                None => vec![Some(acc)],
            };
            for (flat, item) in items.iter().enumerate() {
                let at = unravel(flat, &sd);
                let r = ravel(&kept.iter().map(|&i| at[i]).collect::<Vec<_>>(), &kept_dims);
                let slot = folded.get_mut(r).ok_or("an accumulator of the wrong size")?;
                *slot = fold(frame, op, &kind, element, slot.take(), std::slice::from_ref(item))?;
            }
            let out: Vec<Value> = folded.into_iter().map(|v| v.ok_or_else(|| "an empty reduction".to_owned())).collect::<Result<_, _>>()?;
            let value = if kept.is_empty() { out.into_iter().next().ok_or("an empty reduction")? } else { make(frame, result, out) };
            frame.set(op, 0, value)?;
        }
        "vector.scan" => {
            let kind = frame.attr_name(op, "kind").ok_or("a scan with no kind")?;
            let (source, initial) = (ty0(frame)?, frame.operand_type(op, 1)?);
            let (sd, element) = (dims(frame, source)?, element_of(frame, source).or_else(|_| Ok::<_, String>(source))?);
            let dim = frame.attr_int(op, "reduction_dim").filter(|n| *n >= 0).ok_or("no reduction_dim")? as usize;
            let inclusive = !matches!(frame.attr(op, "inclusive"), Some(AttrValue::Bool(false, _)));
            let items = vector(frame.operand(op, 0)?)?;
            let init = frame.operand(op, 1)?;
            let init_lanes = match init.lanes() {
                Some(l) => l,
                None => vec![init],
            };
            let kept: Vec<usize> = (0..sd.len()).filter(|&i| i != dim).collect();
            let kept_dims: Vec<usize> = kept.iter().map(|&i| sd[i]).collect();
            let mut dest = items.clone();
            let mut finals = Vec::new();
            for line in 0..product(&kept_dims).max(1) {
                let outer = unravel(line, &kept_dims);
                let mut running = init_lanes.get(line).cloned().ok_or("an initial value of the wrong size")?;
                for k in 0..sd[dim] {
                    let mut at = vec![0; sd.len()];
                    for (n, &i) in kept.iter().enumerate() {
                        at[i] = outer[n];
                    }
                    at[dim] = k;
                    let flat = ravel(&at, &sd);
                    let x = items[flat].clone();
                    if inclusive {
                        running = fold(frame, op, &kind, element, Some(running), &[x])?.ok_or("a scan")?;
                        dest[flat] = running.clone();
                    } else {
                        dest[flat] = running.clone();
                        running = fold(frame, op, &kind, element, Some(running), &[x])?.ok_or("a scan")?;
                    }
                }
                finals.push(running);
            }
            frame.set(op, 0, make(frame, source, dest))?;
            let last = if kept.is_empty() { finals.into_iter().next().ok_or("a scan")? } else { make(frame, initial, finals) };
            frame.set(op, 1, last)?;
        }
        "vector.maskedload" | "vector.expandload" => {
            let result = frame.result_type(op, 0)?;
            let element = element_of(frame, result)?;
            let step = size_of(frame, element)?;
            let n = frame.module.op(op).operands.len();
            let rank = n - 3;
            let (mask, pass) = (active(&frame.operand(op, 1 + rank)?)?, vector(frame.operand(op, 2 + rank)?)?);
            let expand = name == "vector.expandload";
            let mut taken = 0i64;
            let mut out = Vec::with_capacity(mask.len());
            for (i, on) in mask.iter().enumerate() {
                if !*on {
                    out.push(pass[i].clone());
                    continue;
                }
                let at = address(frame, op, 0, step, if expand { taken } else { i as i64 })?;
                taken += 1;
                // SAFETY: an active lane is in the program's memref
                out.push(unsafe { crate::vm::memory::load(frame.module, frame.ctx, at, element)? });
            }
            frame.set(op, 0, make(frame, result, out))?;
        }
        "vector.maskedstore" | "vector.compressstore" => {
            let n = frame.module.op(op).operands.len();
            let rank = n - 3;
            let value_ty = frame.operand_type(op, 2 + rank)?;
            let element = element_of(frame, value_ty)?;
            let step = size_of(frame, element)?;
            let (mask, items) = (active(&frame.operand(op, 1 + rank)?)?, vector(frame.operand(op, 2 + rank)?)?);
            let compress = name == "vector.compressstore";
            let mut taken = 0i64;
            for (i, on) in mask.iter().enumerate() {
                if !*on {
                    continue;
                }
                let at = address(frame, op, 0, step, if compress { taken } else { i as i64 })?;
                taken += 1;
                // SAFETY: an active lane is in the program's memref
                unsafe { crate::vm::memory::store(frame.module, frame.ctx, at, element, &items[i])? };
            }
            return Ok(Some(Flow::Next));
        }
        "vector.gather" => {
            let result = frame.result_type(op, 0)?;
            let element = element_of(frame, result)?;
            let step = size_of(frame, element)?;
            let rank = frame.module.op(op).operands.len() - 4;
            let (index, mask, pass) = (vector(frame.operand(op, 1 + rank)?)?, active(&frame.operand(op, 2 + rank)?)?, vector(frame.operand(op, 3 + rank)?)?);
            let mut out = Vec::new();
            for (i, on) in mask.iter().enumerate() {
                out.push(if *on {
                    let at = address(frame, op, 0, step, index[i].int()?)?;
                    // SAFETY: an active lane is in the program's memref
                    unsafe { crate::vm::memory::load(frame.module, frame.ctx, at, element)? }
                } else {
                    pass[i].clone()
                });
            }
            frame.set(op, 0, make(frame, result, out))?;
        }
        "vector.scatter" => {
            let rank = frame.module.op(op).operands.len() - 4;
            let value_ty = frame.operand_type(op, 3 + rank)?;
            let element = element_of(frame, value_ty)?;
            let step = size_of(frame, element)?;
            let (index, mask, items) = (vector(frame.operand(op, 1 + rank)?)?, active(&frame.operand(op, 2 + rank)?)?, vector(frame.operand(op, 3 + rank)?)?);
            for (i, on) in mask.iter().enumerate() {
                if *on {
                    let at = address(frame, op, 0, step, index[i].int()?)?;
                    // SAFETY: an active lane is in the program's memref
                    unsafe { crate::vm::memory::store(frame.module, frame.ctx, at, element, &items[i])? };
                }
            }
            return Ok(Some(Flow::Next));
        }
        "vector.flat_transpose" => {
            let ty = ty0(frame)?;
            let (rows, columns) = (frame.attr_int(op, "rows").ok_or("no rows")? as usize, frame.attr_int(op, "columns").ok_or("no columns")? as usize);
            let items = vector(frame.operand(op, 0)?)?;
            // column-major: element (r, c) is at c·rows + r; the transpose has `columns` rows
            let out = (0..rows * columns).map(|k| items[(k % columns) * rows + k / columns].clone()).collect();
            frame.set(op, 0, make(frame, ty, out))?;
        }
        "vector.matrix_multiply" => {
            let result = frame.result_type(op, 0)?;
            let element = element_of(frame, result)?;
            let float = crate::vm::num::float_kind(frame.ctx, element).is_some();
            let (lr, lc, rc) = (frame.attr_int(op, "lhs_rows").ok_or("no lhs_rows")? as usize, frame.attr_int(op, "lhs_columns").ok_or("no lhs_columns")? as usize, frame.attr_int(op, "rhs_columns").ok_or("no rhs_columns")? as usize);
            let (lhs, rhs) = (vector(frame.operand(op, 0)?)?, vector(frame.operand(op, 1)?)?);
            let (mul, add) = (super::vm::combine_op("mul", float)?, super::vm::combine_op("add", float)?);
            let mut out = Vec::with_capacity(lr * rc);
            for j in 0..rc {
                for i in 0..lr {
                    let mut sum: Option<Value> = None;
                    for k in 0..lc {
                        let product = crate::parser::dialects::arith::vm::apply(frame, op, mul, element, vec![lhs[k * lr + i].clone(), rhs[j * lc + k].clone()])?;
                        sum = Some(match sum {
                            None => product,
                            Some(s) => crate::parser::dialects::arith::vm::apply(frame, op, add, element, vec![s, product])?,
                        });
                    }
                    out.push(sum.ok_or("a matrix with no columns")?);
                }
            }
            frame.set(op, 0, make(frame, result, out))?;
        }
        "vector.reshape" => {
            let result = frame.result_type(op, 0)?;
            let items = vector(frame.operand(op, 0)?)?;
            frame.set(op, 0, make(frame, result, items))?;
        }
        "vector.type_cast" => {
            let Value::Struct(fields) = frame.operand(op, 0)? else { return Err("the memory is a memref descriptor".into()) };
            let words = crate::vm::boxed::descriptor_words(&fields)?;
            frame.set(op, 0, crate::vm::boxed::descriptor_value(&words[..3], 0))?;
        }
        "vector.yield" => {
            let values = frame.operands(op)?;
            return Ok(Some(Flow::Return(Some(Value::Struct(Arc::new(values))))));
        }
        "vector.mask" => {
            masked(frame, op)?;
        }
        _ => return Ok(None),
    }
    Ok(Some(Flow::Next))
}

/// `vector.mask %m [, %pass] { op } : …`: the one op the body holds, with the lanes the mask turns off left out of it.
fn masked(frame: &mut VmFrame<'_>, mask_op: OpId) -> Result<(), String> {
    let module = frame.module;
    let body = *module.op(mask_op).regions.first().ok_or("a vector.mask with no body")?;
    let entry = *module.region(body).blocks.first().ok_or("a vector.mask with no body")?;
    let inner = module.block_ops(entry).next().ok_or("a vector.mask with an empty body")?;
    let inner_name = module.get_string(module.op(inner).name);
    let mask = active(&frame.operand(mask_op, 0)?)?;
    let pass = if module.op(mask_op).operands.len() > 1 { Some(frame.operand(mask_op, 1)?) } else { None };
    let value_of = |frame: &VmFrame<'_>, v| frame.value(v);
    let operand = |frame: &VmFrame<'_>, i: usize| value_of(frame, module.op(inner).operands[i].value);
    let operand_ty = |i: usize| module.value(module.op(inner).operands[i].value).ty;
    match inner_name {
        "vector.reduction" => {
            let element = element_of(frame, operand_ty(0))?;
            let kind = frame.attr_name(inner, "kind").ok_or("a reduction with no kind")?;
            let items = vector(operand(frame, 0)?)?;
            let on: Vec<Value> = items.into_iter().zip(&mask).filter(|(_, m)| **m).map(|(v, _)| v).collect();
            let start = if module.op(inner).operands.len() > 1 { Some(operand(frame, 1)?) } else { None };
            let folded = fold(frame, mask_op, &kind, element, start.clone(), &on)?;
            // no lane on: the pass-through, else the accumulator, else the neutral element of the kind
            let value = match (folded, pass) {
                (Some(v), _) if !on.is_empty() || start.is_some() => v,
                (_, Some(p)) => p,
                _ => neutral(frame, &kind, element)?,
            };
            frame.set(mask_op, 0, value)?;
        }
        "vector.multi_reduction" => {
            let kind = frame.attr_name(inner, "kind").ok_or("a reduction with no kind")?;
            let source = operand_ty(0);
            let (sd, element) = (dims(frame, source)?, element_of(frame, source)?);
            let reduced = attr_ints_of(frame, inner, "reduction_dims")?;
            let kept: Vec<usize> = (0..sd.len()).filter(|i| !reduced.contains(i)).collect();
            let kept_dims: Vec<usize> = kept.iter().map(|&i| sd[i]).collect();
            let items = vector(operand(frame, 0)?)?;
            let acc = operand(frame, 1)?;
            let mut folded: Vec<Option<Value>> = match acc.lanes() {
                Some(l) => l.into_iter().map(Some).collect(),
                None => vec![Some(acc)],
            };
            for (flat, item) in items.iter().enumerate() {
                if !mask[flat] {
                    continue;
                }
                let at = unravel(flat, &sd);
                let r = ravel(&kept.iter().map(|&i| at[i]).collect::<Vec<_>>(), &kept_dims);
                let slot = folded.get_mut(r).ok_or("an accumulator of the wrong size")?;
                *slot = fold(frame, mask_op, &kind, element, slot.take(), std::slice::from_ref(item))?;
            }
            let out: Vec<Value> = folded.into_iter().map(|v| v.ok_or_else(|| "an empty reduction".to_owned())).collect::<Result<_, _>>()?;
            let result = frame.result_type(mask_op, 0)?;
            let value = if kept.is_empty() { out.into_iter().next().ok_or("an empty reduction")? } else { make(frame, result, out) };
            frame.set(mask_op, 0, value)?;
        }
        "vector.transfer_read" => {
            let vector_ty = frame.result_type(mask_op, 0)?;
            let shape = dims(frame, vector_ty)?;
            let element = element_of(frame, vector_ty)?;
            let padding = operand(frame, module.op(inner).operands.len() - 1)?;
            let pass_lanes = pass.as_ref().and_then(|p| vector(p.clone()).ok());
            let access = super::vm::Transfer::new(frame, inner, 0, &shape, element)?;
            let mut out = Vec::with_capacity(access.count);
            for flat in 0..access.count {
                if !mask.get(flat).copied().unwrap_or(false) {
                    let fallback = pass_lanes
                        .as_ref()
                        .and_then(|lanes| lanes.get(flat))
                        .cloned()
                        .unwrap_or_else(|| padding.clone());
                    out.push(fallback);
                } else {
                    out.push(match access.address(flat)? {
                        // SAFETY: inside the memref's bounds, in the program's memory
                        Some(at) => unsafe {
                            crate::vm::memory::load(frame.module, frame.ctx, at, element)?
                        },
                        None => padding.clone(),
                    });
                }
            }
            frame.set(mask_op, 0, make(frame, vector_ty, out))?;
        }
        "vector.transfer_write" => {
            let vector_ty = operand_ty(0);
            let shape = dims(frame, vector_ty)?;
            let element = element_of(frame, vector_ty)?;
            let items = vector(operand(frame, 0)?)?;
            let access = super::vm::Transfer::new(frame, inner, 1, &shape, element)?;
            for (flat, item) in items.iter().enumerate().take(access.count) {
                if mask.get(flat).copied().unwrap_or(false)
                    && let Some(at) = access.address(flat)?
                {
                    // SAFETY: inside the memref's bounds, in the program's memory
                    unsafe {
                        crate::vm::memory::store(frame.module, frame.ctx, at, element, item)?
                    };
                }
            }
        }
        other => return Err(format!("no mask semantics for {other} yet")),
    }
    Ok(())
}

fn attr_ints_of(frame: &VmFrame<'_>, op: OpId, key: &str) -> Result<Vec<usize>, String> {
    attr_ints(frame, op, key)
}

/// The neutral element of a combining kind, for a mask that turns every lane off.
fn neutral(frame: &VmFrame<'_>, kind: &str, element: TypeId) -> Result<Value, String> {
    let float = crate::vm::num::float_kind(frame.ctx, element);
    let bits = frame.int_bits(element).ok();
    Ok(match (kind, float, bits) {
        ("add" | "or" | "xor", None, _) => Value::Int(0),
        ("mul", None, _) => Value::Int(1),
        ("and", None, Some(b)) => Value::Int(if b >= 64 { -1 } else { (1i64 << b) - 1 }),
        ("minui", None, Some(b)) => Value::Int(if b >= 64 { -1 } else { (1i64 << b) - 1 }),
        ("maxui", None, _) => Value::Int(0),
        ("minsi", None, Some(b)) => Value::Int(if b >= 64 { i64::MAX } else { (1i64 << (b - 1)) - 1 }),
        ("maxsi", None, Some(b)) => Value::Int(if b >= 64 { i64::MIN } else { (1i64 << b) - (1i64 << (b - 1)) }),
        ("add", Some(_), _) => Value::Float(0.0),
        ("mul", Some(_), _) => Value::Float(1.0),
        ("minnumf" | "minimumf", Some(_), _) => Value::Float(f64::INFINITY),
        ("maxnumf" | "maximumf", Some(_), _) => Value::Float(f64::NEG_INFINITY),
        _ => return Err(format!("no neutral element for `{kind}`")),
    })
}
