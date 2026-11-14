//! `shape` on what runs: `!shape.size` is an `index` and `!shape.shape` an extent tensor `tensor<?xindex>`, so a shape is data. Lowered, before `bufferize`, to
//! `tensor` and `arith`: `const_size`, `const_shape`, `shape_of`, `get_extent`, `rank`, `num_elements` (of a shape of known length), `add`, `mul`, `div`,
//! `from_extents` and `to_extent_tensor`. The ops that reason about shapes that are errors or unknown (`witness`, `assuming`, `broadcast`, `cstr_*`) are
//! known, not lowered.
//!
//! ```text
//! %n = shape.const_size 5               %s = shape.shape_of %t : tensor<?x4xf32> -> tensor<2xindex>
//! %e = shape.get_extent %s, %i : tensor<2xindex>, index -> index
//! ```

use crate::parser::{
    convert::dialect::{ConvertResult, OpConv},
    cst::{dialect::CstParserResult, node::NodeKind, parser::Parser},
    ir::{
        attr::AttrValue,
        dialect::dialect::Builtin,
        flags::OpFlags,
        ids::{OpId, TypeId, ValueId},
        loc::TokenSpanIndex,
        types::{Dim, Type},
    },
    rewrite::{OpSpec, PatternSet, Rewriter},
};

use crate::lexer::tokens::IrTokenKind::*;

use super::Hooks;

pub(super) fn hooks() -> Hooks {
    Hooks { parse: Some(parse), convert: Some(convert), lower: Some(("tensor", patterns)), exec: None, lowered: &["shape.const_size", "shape.add", "shape.mul", "shape.div", "shape.const_shape", "shape.from_extents", "shape.get_extent", "shape.rank", "shape.shape_of", "shape.to_extent_tensor", "shape.num_elements"], types: Some((&["shape.size", "shape.shape"], builtin)) }
}

fn builtin(name: &str, _params: &[TypeId], _text: &str) -> Option<Builtin> {
    match name {
        "shape.size" => Some(Builtin::New(Type::Index)),
        // `tensor<?xindex>`: made where the index type is known
        "shape.shape" => None,
        _ => None,
    }
}

fn parse(p: &mut Parser, name: &str) -> CstParserResult {
    match name {
        "shape.const_size" => {
            p.attr_value();
            p.opt_attr_dict();
        }
        "shape.const_shape" => {
            p.attr_value();
            p.opt_attr_dict();
            if p.at(Colon) {
                p.colon_type();
            }
        }
        "shape.shape_of" | "shape.get_extent" | "shape.rank" | "shape.num_elements" | "shape.add" | "shape.mul" | "shape.div" | "shape.from_extents"
        | "shape.to_extent_tensor" => {
            p.operands();
            p.opt_attr_dict();
            if p.at(Colon) {
                p.colon_types();
            }
            if p.eat(Arrow) {
                // the result types, in a node of their own
                let m = p.start();
                p.types();
                m.complete(p, NodeKind::Field);
            }
        }
        _ => return CstParserResult::Skip,
    }
    CstParserResult::Success
}

fn is_type_node(kind: NodeKind) -> bool {
    matches!(kind, NodeKind::BuiltinType | NodeKind::Type | NodeKind::TypeRef | NodeKind::FuncType)
}

fn convert(cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
    let index = cx.intern_type(Type::Index);
    let extents = |cx: &mut OpConv, n: Option<usize>| {
        let len = n.map_or(crate::parser::ir::types::Dim::Dynamic, |n| Dim::Fixed(n as u64));
        let attrs = crate::parser::ir::ids::AttrId::INVALID;
        cx.intern_type(Type::Tensor { elem: index, dims: smallvec::smallvec![len], attrs })
    };
    // the types written: those before the arrow come from `colon_types`, those after it are nodes of the op
    let mut written: Vec<TypeId> = Vec::new();
    let mut inputs: Vec<TypeId> = Vec::new();
    for n in cx.nodes() {
        match cx.kind(n) {
            NodeKind::Field => {
                let inner: Vec<_> = cx.children(n).into_iter().filter(|&c| is_type_node(cx.kind(c)) || cx.kind(c) == NodeKind::ExprList).collect();
                for c in inner {
                    if cx.kind(c) == NodeKind::ExprList {
                        written.extend(cx.types(c));
                    } else {
                        written.push(cx.ty(c));
                    }
                }
            }
            NodeKind::ExprList => inputs = cx.types(n),
            _ => {}
        }
    }
    if inputs.is_empty() {
        inputs = cx.colon_types();
    }
    match name {
        "shape.const_size" => {
            let Some(node) = cx.find(NodeKind::AttrValue) else { return ConvertResult::Success };
            let value = cx.attr(node);
            cx.set_attr("value", value);
            cx.results(&[index]);
        }
        "shape.const_shape" => {
            let Some(node) = cx.find(NodeKind::AttrValue) else { return ConvertResult::Success };
            let value = cx.attr(node);
            cx.set_attr("shape", value);
            let n = match cx.ctx().get_attr(value) {
                Some(AttrValue::List(items, _)) => Some(items.len()),
                _ => None,
            };
            let ty = extents(cx, n);
            cx.results(&[ty]);
        }
        _ => {
            if let Some(list) = cx.find(NodeKind::OperandList) {
                let uses: Vec<_> = cx.children(list).into_iter().filter(|&n| cx.kind(n) == NodeKind::ValueUse).collect();
                let count = uses.len();
                for (i, u) in uses.into_iter().enumerate() {
                    let want = match name {
                        "shape.from_extents" | "shape.add" | "shape.mul" | "shape.div" => Some(index),
                        _ => inputs.get(i).copied(),
                    };
                    cx.operand(u, want);
                }
                let result = match name {
                    "shape.shape_of" => {
                        let rank = inputs.first().and_then(|&t| match cx.type_of(t) {
                            Some(Type::Tensor { dims, .. }) => Some(dims.len()),
                            _ => None,
                        });
                        extents(cx, rank)
                    }
                    "shape.from_extents" => extents(cx, Some(count)),
                    "shape.to_extent_tensor" => written.last().copied().unwrap_or_else(|| extents(cx, None)),
                    _ => index,
                };
                cx.results(&[result]);
            }
        }
    }
    cx.add_flags(OpFlags::PURE);
    ConvertResult::Success
}

type Rw<'a, 'b> = Rewriter<'a, 'b>;

fn operands_of(rw: &Rw, op: OpId) -> Vec<ValueId> {
    rw.module().op(op).operands.iter().map(|u| u.value).collect()
}

fn index_attr(rw: &Rw, n: i64) -> crate::parser::ir::ids::AttrId {
    let index = rw.ctx().intern_type(Type::Index);
    let id = rw.module().intern_int(i128::from(n));
    let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
    rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: index, span: TokenSpanIndex::INVALID })
}

fn patterns(set: &mut PatternSet) {
    set.on("shape.const_size").named("shape-to-arith").run(|rw, op| {
        let value = rw.m().attr(op, "value")?.clone();
        let index = rw.ctx().intern_type(Type::Index);
        let inner = rw.ctx().intern_attr(value);
        let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: index, span: TokenSpanIndex::INVALID });
        rw.replace_with(op, OpSpec::new("arith.constant").result(index).attr("value", typed))
    });
    for (name, target) in [("shape.add", "arith.addi"), ("shape.mul", "arith.muli"), ("shape.div", "arith.divsi")] {
        set.on(name).named("shape-to-arith").run(move |rw, op| {
            let [a, b] = rw.operands::<2>(op)?;
            let index = rw.ctx().intern_type(Type::Index);
            rw.replace_with(op, OpSpec::new(target).operands(&[a, b]).result(index))
        });
    }
    set.on("shape.const_shape").named("shape-to-tensor").run(|rw, op| {
        let AttrValue::List(items, _) = rw.m().attr(op, "shape")?.clone() else { return None };
        let ty = rw.module().value(*rw.results(op).first()?).ty;
        let mut values = Vec::new();
        for item in items {
            let AttrValue::Int(id, _) = item else { return None };
            let n = rw.module().integer(id)?.to_i64()?;
            let attr = index_attr(rw, n);
            values.push(rw.constant(op, attr, rw.ctx().intern_type(Type::Index)));
        }
        rw.replace_with(op, OpSpec::new("tensor.from_elements").operands(&values).result(ty))
    });
    set.on("shape.from_extents").named("shape-to-tensor").run(|rw, op| {
        let values = operands_of(rw, op);
        let ty = rw.module().value(*rw.results(op).first()?).ty;
        rw.replace_with(op, OpSpec::new("tensor.from_elements").operands(&values).result(ty))
    });
    set.on("shape.get_extent").named("shape-to-tensor").run(|rw, op| {
        let [s, i] = rw.operands::<2>(op)?;
        let index = rw.ctx().intern_type(Type::Index);
        rw.replace_with(op, OpSpec::new("tensor.extract").operands(&[s, i]).result(index))
    });
    set.on("shape.rank").named("shape-to-tensor").run(|rw, op| {
        let [s] = rw.operands::<1>(op)?;
        let index = rw.ctx().intern_type(Type::Index);
        let zero = index_attr(rw, 0);
        let zero = rw.constant(op, zero, index);
        rw.replace_with(op, OpSpec::new("tensor.dim").operands(&[s, zero]).result(index))
    });
    set.on("shape.shape_of").named("shape-to-tensor").run(|rw, op| {
        let [t] = rw.operands::<1>(op)?;
        let Some(Type::Tensor { dims, .. }) = rw.ctx().get_type(rw.module().value(t).ty.base()).cloned() else { return None };
        let ty = rw.module().value(*rw.results(op).first()?).ty;
        let index = rw.ctx().intern_type(Type::Index);
        let mut values = Vec::new();
        for (d, dim) in dims.iter().enumerate() {
            let at = index_attr(rw, d as i64);
            let value = match dim {
                Dim::Fixed(n) => {
                    let attr = index_attr(rw, *n as i64);
                    rw.constant(op, attr, index)
                }
                _ => {
                    let at = rw.constant(op, at, index);
                    let made = rw.create_before(op, OpSpec::new("tensor.dim").operands(&[t, at]).result(index));
                    rw.results(made)[0]
                }
            };
            values.push(value);
        }
        rw.replace_with(op, OpSpec::new("tensor.from_elements").operands(&values).result(ty))
    });
    set.on("shape.to_extent_tensor").named("shape-to-tensor").run(|rw, op| {
        let [s] = rw.operands::<1>(op)?;
        let ty = rw.module().value(*rw.results(op).first()?).ty;
        if rw.module().value(s).ty == ty {
            return rw.replace(op, &[s]);
        }
        rw.replace_with(op, OpSpec::new("tensor.cast").operand(s).result(ty))
    });
    set.on("shape.num_elements").named("shape-to-tensor").run(|rw, op| {
        let [s] = rw.operands::<1>(op)?;
        let Some(Type::Tensor { dims, .. }) = rw.ctx().get_type(rw.module().value(s).ty.base()).cloned() else { return None };
        let Some(Dim::Fixed(n)) = dims.first().copied() else { return None };
        let index = rw.ctx().intern_type(Type::Index);
        let one = index_attr(rw, 1);
        let mut product = rw.constant(op, one, index);
        for d in 0..n {
            let at = index_attr(rw, d as i64);
            let at = rw.constant(op, at, index);
            let e = rw.create_before(op, OpSpec::new("tensor.extract").operands(&[s, at]).result(index));
            let e = rw.results(e)[0];
            let m = rw.create_before(op, OpSpec::new("arith.muli").operands(&[product, e]).result(index));
            product = rw.results(m)[0];
        }
        rw.replace(op, &[product])
    });
}

/// The patterns, for `bufferize`, which runs them first.
pub fn lowering() -> PatternSet {
    let mut set = PatternSet::new();
    patterns(&mut set);
    set
}
