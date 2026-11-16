//! `shape` on what runs: `!shape.size` is an `index`, `!shape.shape` an extent tensor `tensor<?xindex>` and `!shape.witness` an `i1` (true when it holds), so a
//! shape is data. Lowered, before `bufferize`, to `tensor`, `arith` and `scf`: `const_size`, `const_shape`, `shape_of`, `get_extent`, `dim`, `rank`,
//! `num_elements`, `add`, `mul`, `div`, `min`, `max`, `from_extents`, `to_extent_tensor`, `from_extent_tensor`, `size_to_index`, `index_to_size`,
//! `value_as_shape`, `debug_print` (nothing but the value), `concat`, `broadcast`, `is_broadcastable`, `shape_eq`, `meet` and `any`
//! (the value when the operands agree, as they have to), the witnesses (`const_witness`, `cstr_broadcastable`, `cstr_eq`, `cstr_require`, `assuming_all`),
//! `assuming` (its region is run where it stands: a witness that does not hold is an error in MLIR and here the region runs anyway) and `reduce` (a loop over
//! the extents). The ops that take apart shapes (`broadcast`, `concat`, `split_at`, `is_broadcastable`, `cstr_eq`, `shape_eq`, `cstr_broadcastable`, `min`, `max`, `num_elements`)
//! are a fixed list of extents when the length of their operands is known where they are lowered (it is written in the type: `from_extents`, `const_shape`, `shape_of` of a ranked
//! tensor, a `tensor.cast` of those) and, when it is not, a `tensor.generate` or a loop over the length that `tensor.dim` gives (`shape_dynamic`). A witness that does not hold
//! is a value (`false`), and `assuming` runs its region where it stands whatever the witness is: MLIR says such a program is in error, and a program that is in error has
//! no result to match. `function_library` and `shape.func` say how shapes are inferred when a program is compiled; a running program has no use for them and the library is dropped.
//!
//! ```text
//! %n = shape.const_size 5               %s = shape.shape_of %t : tensor<?x4xf32> -> tensor<2xindex>
//! %e = shape.get_extent %s, %i : tensor<2xindex>, index -> index
//! %b = shape.broadcast %s, %u : tensor<2xindex>, tensor<3xindex> -> tensor<3xindex>
//! %w = shape.cstr_broadcastable %s, %u : tensor<2xindex>, tensor<3xindex>
//! %r = shape.assuming %w -> (index) { %x = shape.rank %s : tensor<2xindex> -> index  shape.assuming_yield %x : index }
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

const LOWERED: &[&str] = &[
    "shape.const_size", "shape.add", "shape.mul", "shape.div", "shape.const_shape", "shape.from_extents", "shape.get_extent", "shape.rank", "shape.shape_of",
    "shape.to_extent_tensor", "shape.num_elements", "shape.from_extent_tensor", "shape.size_to_index", "shape.index_to_size", "shape.value_as_shape",
    "shape.debug_print", "shape.dim", "shape.min", "shape.max", "shape.concat", "shape.split_at", "shape.broadcast", "shape.is_broadcastable", "shape.shape_eq",
    "shape.meet", "shape.any", "shape.const_witness", "shape.cstr_broadcastable", "shape.cstr_eq", "shape.cstr_require", "shape.assuming_all", "shape.assuming",
    "shape.assuming_yield", "shape.reduce", "shape.yield", "shape.function_library",
];

/// The ops written as `%a, %b : types -> types` (the arrow and its types are optional).
const SIMPLE: &[&str] = &[
    "shape.shape_of", "shape.get_extent", "shape.rank", "shape.num_elements", "shape.add", "shape.mul", "shape.div", "shape.from_extents", "shape.to_extent_tensor",
    "shape.from_extent_tensor", "shape.size_to_index", "shape.index_to_size", "shape.value_as_shape", "shape.debug_print", "shape.dim", "shape.min", "shape.max",
    "shape.concat", "shape.split_at", "shape.broadcast", "shape.is_broadcastable", "shape.shape_eq", "shape.meet", "shape.any", "shape.cstr_broadcastable",
    "shape.cstr_eq", "shape.assuming_all",
];

pub(super) fn hooks() -> Hooks {
    Hooks { parse: Some(parse), convert: Some(convert), lower: Some(("tensor", patterns)), exec: None, lowered: LOWERED, types: Some((&["shape.size", "shape.shape", "shape.witness"], builtin)) }
}

fn builtin(name: &str, _params: &[TypeId], _text: &str) -> Option<Builtin> {
    match name {
        "shape.size" => Some(Builtin::New(Type::Index)),
        "shape.shape" => Some(Builtin::Extents),
        "shape.witness" => Some(Builtin::New(Type::Integer(1))),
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
        "shape.const_witness" => {
            p.attr_value();
            p.opt_attr_dict();
        }
        // `shape.cstr_require %pred, "message"`
        "shape.cstr_require" => {
            p.value_use();
            if p.eat(Comma) {
                p.attr_value();
            }
            p.opt_attr_dict();
        }
        // `shape.assuming %w -> (types) { … }`
        "shape.assuming" => {
            p.value_use();
            if p.eat(Arrow) {
                let m = p.start();
                if p.at(LParen) {
                    p.bump_any();
                    p.types();
                    p.expect(RParen);
                } else {
                    p.types();
                }
                m.complete(p, NodeKind::Field);
            }
            p.region();
            p.opt_attr_dict();
        }
        "shape.assuming_yield" | "shape.yield" | "shape.return" => {
            p.operands();
            p.opt_attr_dict();
            if p.at(Colon) {
                p.colon_types();
            }
        }
        // `shape.reduce(%shape, %init) : tensor<?xindex> -> index { ^bb0(…): … }`
        "shape.reduce" => {
            p.operands_in(LParen, RParen);
            p.opt_attr_dict();
            if p.at(Colon) {
                p.colon_type();
            }
            if p.eat(Arrow) {
                let m = p.start();
                p.types();
                m.complete(p, NodeKind::Field);
            }
            p.region();
        }
        _ if SIMPLE.contains(&name) => {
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
    let i1 = cx.intern_type(Type::Integer(1));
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
            let ty = match inputs.first().copied() { Some(t) if matches!(cx.type_of(t), Some(Type::Tensor { .. })) => t, _ => extents(cx, n) };
            cx.results(&[ty]);
        }
        "shape.const_witness" => {
            let Some(node) = cx.find(NodeKind::AttrValue) else { return ConvertResult::Success };
            let value = cx.attr(node);
            cx.set_attr("passing", value);
            cx.results(&[i1]);
        }
        "shape.cstr_require" => {
            if let Some(u) = cx.find(NodeKind::ValueUse) {
                cx.operand(u, Some(i1));
            }
            if let Some(node) = cx.find(NodeKind::AttrValue) {
                let value = cx.attr(node);
                cx.set_attr("msg", value);
            }
            cx.results(&[i1]);
        }
        "shape.assuming" => {
            if let Some(u) = cx.find(NodeKind::ValueUse) {
                cx.operand(u, Some(i1));
            }
            if let Some(r) = cx.find(NodeKind::Region) {
                let r = cx.region(r);
                cx.ensure_terminator(r, "shape.assuming_yield");
            }
            cx.results(&written);
            cx.add_flags(OpFlags::empty());
            return ConvertResult::Success;
        }
        "shape.assuming_yield" | "shape.yield" | "shape.return" => {
            if let Some(list) = cx.find(NodeKind::OperandList) {
                let uses: Vec<_> = cx.children(list).into_iter().filter(|&n| cx.kind(n) == NodeKind::ValueUse).collect();
                for (i, u) in uses.into_iter().enumerate() {
                    cx.operand(u, inputs.get(i).copied());
                }
            }
            cx.results(&[]);
            cx.add_flags(OpFlags::TERMINATOR);
            return ConvertResult::Success;
        }
        "shape.reduce" => {
            if let Some(list) = cx.find(NodeKind::OperandList) {
                let uses: Vec<_> = cx.children(list).into_iter().filter(|&n| cx.kind(n) == NodeKind::ValueUse).collect();
                for (i, u) in uses.into_iter().enumerate() {
                    // the shape, then the initial values, which are what the loop gives back
                    let want = if i == 0 { inputs.first().copied() } else { written.get(i - 1).copied() };
                    cx.operand(u, want);
                }
            }
            if let Some(r) = cx.find(NodeKind::Region) {
                let r = cx.region(r);
                cx.ensure_terminator(r, "shape.yield");
            }
            cx.results(&written);
            cx.add_flags(OpFlags::empty());
            return ConvertResult::Success;
        }
        _ => {
            if let Some(list) = cx.find(NodeKind::OperandList) {
                let uses: Vec<_> = cx.children(list).into_iter().filter(|&n| cx.kind(n) == NodeKind::ValueUse).collect();
                let count = uses.len();
                for (i, u) in uses.into_iter().enumerate() {
                    let want = match name {
                        "shape.from_extents" | "shape.add" | "shape.mul" | "shape.div" => Some(index),
                        "shape.assuming_all" => Some(i1),
                        _ => inputs.get(i).copied(),
                    };
                    cx.operand(u, want);
                }
                let last = written.last().copied();
                let results: Vec<TypeId> = match name {
                    "shape.shape_of" => {
                        let rank = inputs.first().and_then(|&t| match cx.type_of(t) {
                            Some(Type::Tensor { dims, .. }) => Some(dims.len()),
                            _ => None,
                        });
                        vec![last.unwrap_or_else(|| extents(cx, rank))]
                    }
                    "shape.from_extents" => vec![extents(cx, Some(count))],
                    "shape.to_extent_tensor" => vec![last.unwrap_or_else(|| extents(cx, None))],
                    "shape.is_broadcastable" | "shape.shape_eq" | "shape.cstr_broadcastable" | "shape.cstr_eq" | "shape.assuming_all" => vec![i1],
                    "shape.split_at" => {
                        let t = extents(cx, None);
                        vec![written.first().copied().unwrap_or(t), written.get(1).copied().unwrap_or(t)]
                    }
                    "shape.min" | "shape.max" | "shape.meet" => vec![last.or_else(|| inputs.first().copied()).unwrap_or(index)],
                    "shape.broadcast" | "shape.any" | "shape.concat" | "shape.from_extent_tensor" | "shape.value_as_shape" | "shape.debug_print" => {
                        vec![last.or_else(|| inputs.first().copied()).unwrap_or_else(|| extents(cx, None))]
                    }
                    _ => vec![index],
                };
                cx.results(&results);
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
    more(set);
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
        let mut values = Vec::new();
        for item in items {
            let AttrValue::Int(id, _) = item else { return None };
            let n = rw.module().integer(id)?.to_i64()?;
            let attr = index_attr(rw, n);
            values.push(rw.constant(op, attr, rw.ctx().intern_type(Type::Index)));
        }
        finish(rw, op, &values)
    });
    set.on("shape.from_extents").named("shape-to-tensor").run(|rw, op| {
        let values = operands_of(rw, op);
        finish(rw, op, &values)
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
        finish(rw, op, &values)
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
        let Some(Dim::Fixed(n)) = dims.first().copied() else {
            return super::shape_dynamic::num_elements(rw, op);
        };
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

fn index_ty(rw: &Rw) -> TypeId {
    rw.ctx().intern_type(Type::Index)
}

fn int_const(rw: &mut Rw, at: OpId, ty: TypeId, n: i128) -> ValueId {
    let id = rw.module().intern_int(n);
    let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
    let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID });
    rw.constant(at, typed, ty)
}

/// The op `name` over `args` just before `at`.
fn make(rw: &mut Rw, at: OpId, name: &'static str, args: &[ValueId], ty: TypeId) -> ValueId {
    let made = rw.create_before(at, OpSpec::new(name).operands(args).result(ty));
    rw.results(made)[0]
}

fn compare(rw: &mut Rw, at: OpId, pred: &str, a: ValueId, b: ValueId) -> ValueId {
    let i1 = rw.ctx().intern_type(Type::Integer(1));
    let text = rw.module().intern_string(pred);
    let p = rw.ctx().intern_attr(AttrValue::Str(text, TokenSpanIndex::INVALID));
    let made = rw.create_before(at, OpSpec::new("arith.cmpi").operands(&[a, b]).result(i1).attr("predicate", p));
    rw.results(made)[0]
}

/// Whether the length of a shape is known where it is lowered: written in its type, or cast from one that does.
fn static_length(rw: &Rw, shape: ValueId) -> bool {
    let mut source = shape;
    for _ in 0..4 {
        if let Some(Type::Tensor { dims, .. }) = rw.ctx().get_type(rw.module().value(source).ty.base()) {
            if matches!(dims.first(), Some(Dim::Fixed(_))) {
                return true;
            }
        }
        let Some(def) = rw.m().defining_op(source) else { return false };
        if rw.m().name(def) != "tensor.cast" {
            return false;
        }
        let Some(next) = rw.module().op(def).operands.first() else { return false };
        source = next.value;
    }
    false
}

/// The extents of a shape whose length is known (it is written in its type, or it is cast from one that does), as values.
fn extents_of(rw: &mut Rw, at: OpId, shape: ValueId) -> Option<Vec<ValueId>> {
    let mut source = shape;
    // a `tensor.cast` hides a length that is known
    for _ in 0..4 {
        match rw.ctx().get_type(rw.module().value(source).ty.base()) {
            Some(Type::Tensor { dims, .. }) if matches!(dims.first(), Some(Dim::Fixed(_))) => break,
            _ => {}
        }
        let def = rw.m().defining_op(source)?;
        if rw.m().name(def) != "tensor.cast" {
            return None;
        }
        source = rw.module().op(def).operands.first()?.value;
    }
    let Some(Type::Tensor { dims, .. }) = rw.ctx().get_type(rw.module().value(source).ty.base()).cloned() else { return None };
    let Some(Dim::Fixed(n)) = dims.first().copied() else { return None };
    let index = index_ty(rw);
    let mut out = Vec::new();
    for d in 0..n {
        let at_d = int_const(rw, at, index, i128::from(d));
        out.push(make(rw, at, "tensor.extract", &[shape, at_d], index));
    }
    Some(out)
}

/// The result of `op`, a shape made of `values`, as the type it is written with.
fn finish(rw: &mut Rw, op: OpId, values: &[ValueId]) -> Option<()> {
    let want = rw.module().value(*rw.results(op).first()?).ty;
    let index = index_ty(rw);
    let fixed = rw.ctx().intern_type(Type::Tensor { elem: index, dims: smallvec::smallvec![Dim::Fixed(values.len() as u64)], attrs: crate::parser::ir::ids::AttrId::INVALID });
    let made = rw.create_before(op, OpSpec::new("tensor.from_elements").operands(values).result(fixed));
    let made = rw.results(made)[0];
    if fixed == want {
        return rw.replace(op, &[made]);
    }
    rw.replace_with(op, OpSpec::new("tensor.cast").operand(made).result(want))
}

fn is_index(rw: &Rw, v: ValueId) -> bool {
    matches!(rw.ctx().get_type(rw.module().value(v).ty.base()), Some(Type::Index))
}

/// The value `x` as a result of the type `to` (a cast between tensors of extents when they differ).
fn as_type(rw: &mut Rw, op: OpId, x: ValueId, to: TypeId) -> Option<()> {
    if rw.module().value(x).ty == to {
        return rw.replace(op, &[x]);
    }
    rw.replace_with(op, OpSpec::new("tensor.cast").operand(x).result(to))
}

/// All of `conditions` (true when there are none).
fn all(rw: &mut Rw, at: OpId, conditions: &[ValueId]) -> ValueId {
    let i1 = rw.ctx().intern_type(Type::Integer(1));
    let mut value = int_const(rw, at, i1, 1);
    for &c in conditions {
        value = make(rw, at, "arith.andi", &[value, c], i1);
    }
    value
}

/// For each position of the broadcast of `shapes` (aligned at the end): the extent it gives, and whether the extents agree there.
fn broadcast_of(rw: &mut Rw, op: OpId, shapes: &[ValueId]) -> Option<(Vec<ValueId>, ValueId)> {
    let i1 = rw.ctx().intern_type(Type::Integer(1));
    let index = index_ty(rw);
    let lists: Vec<Vec<ValueId>> = shapes.iter().map(|&s| extents_of(rw, op, s)).collect::<Option<_>>()?;
    let rank = lists.iter().map(Vec::len).max().unwrap_or(0);
    let one = int_const(rw, op, index, 1);
    let mut result = Vec::new();
    let mut agree = Vec::new();
    for i in 0..rank {
        let mut at_i: Vec<ValueId> = Vec::new();
        for l in &lists {
            if i + l.len() >= rank {
                at_i.push(l[i + l.len() - rank]);
            }
        }
        // the first extent that is not 1 wins
        let mut value = at_i[0];
        for &e in &at_i[1..] {
            let is_one = compare(rw, op, "eq", value, one);
            value = make(rw, op, "arith.select", &[is_one, e, value], index);
        }
        for &e in &at_i {
            let is_one = compare(rw, op, "eq", e, one);
            let same = compare(rw, op, "eq", e, value);
            agree.push(make(rw, op, "arith.ori", &[is_one, same], i1));
        }
        result.push(value);
    }
    let ok = all(rw, op, &agree);
    Some((result, ok))
}

fn more(set: &mut PatternSet) {
    set.on("shape.const_witness").named("shape-to-tensor").run(|rw, op| {
        let value = rw.m().attr(op, "passing")?.clone();
        let i1 = rw.ctx().intern_type(Type::Integer(1));
        let n = match value {
            AttrValue::Bool(b, _) => i128::from(b),
            AttrValue::Int(id, _) => rw.module().integer(id)?.to_i64()?.into(),
            _ => return None,
        };
        let c = int_const(rw, op, i1, n);
        rw.replace(op, &[c])
    });
    set.on("shape.cstr_require").named("shape-to-tensor").run(|rw, op| {
        let [pred] = rw.operands::<1>(op)?;
        rw.replace(op, &[pred])
    });
    set.on("shape.assuming_all").named("shape-to-tensor").run(|rw, op| {
        let values = operands_of(rw, op);
        let all = all(rw, op, &values);
        rw.replace(op, &[all])
    });
    for name in ["shape.from_extent_tensor", "shape.to_extent_tensor_", "shape.value_as_shape", "shape.debug_print", "shape.any", "shape.meet"] {
        set.on(name).named("shape-to-tensor").run(|rw, op| {
            let x = *operands_of(rw, op).first()?;
            let to = rw.module().value(*rw.results(op).first()?).ty;
            // the elements of a value that is not of index (`value_as_shape` of an `i32` tensor) are cast
            if let Some(Type::Tensor { elem, dims, .. }) = rw.ctx().get_type(rw.module().value(x).ty.base()).cloned() {
                if !matches!(rw.ctx().get_type(elem.base()), Some(Type::Index)) {
                    let index = index_ty(rw);
                    let fixed = rw.ctx().intern_type(Type::Tensor { elem: index, dims, attrs: crate::parser::ir::ids::AttrId::INVALID });
                    let cast = make(rw, op, "arith.index_cast", &[x], fixed);
                    return as_type(rw, op, cast, to);
                }
            }
            as_type(rw, op, x, to)
        });
    }
    for name in ["shape.size_to_index", "shape.index_to_size"] {
        set.on(name).named("shape-to-tensor").run(|rw, op| {
            let [x] = rw.operands::<1>(op)?;
            rw.replace(op, &[x])
        });
    }
    set.on("shape.dim").named("shape-to-tensor").run(|rw, op| {
        let [t, i] = rw.operands::<2>(op)?;
        let index = index_ty(rw);
        rw.replace_with(op, OpSpec::new("tensor.dim").operands(&[t, i]).result(index))
    });
    for (name, int_op) in [("shape.min", "arith.minsi"), ("shape.max", "arith.maxsi")] {
        set.on(name).named("shape-to-tensor").run(move |rw, op| {
            let [a, b] = rw.operands::<2>(op)?;
            let index = index_ty(rw);
            if is_index(rw, a) {
                return rw.replace_with(op, OpSpec::new(int_op).operands(&[a, b]).result(index));
            }
            if !static_length(rw, a) || !static_length(rw, b) {
                return super::shape_dynamic::extremum(rw, op, int_op);
            }
            let (ea, eb) = (extents_of(rw, op, a)?, extents_of(rw, op, b)?);
            if ea.len() != eb.len() {
                return None;
            }
            let values: Vec<ValueId> = ea.iter().zip(&eb).map(|(&x, &y)| make(rw, op, int_op, &[x, y], index)).collect();
            finish(rw, op, &values)
        });
    }
    set.on("shape.concat").named("shape-to-tensor").run(|rw, op| {
        let [a, b] = rw.operands::<2>(op)?;
        if !static_length(rw, a) || !static_length(rw, b) {
            return super::shape_dynamic::concat(rw, op);
        }
        let mut values = extents_of(rw, op, a)?;
        values.extend(extents_of(rw, op, b)?);
        finish(rw, op, &values)
    });
    // the first `index` extents, and the rest (a negative index counts from the end)
    set.on("shape.split_at").named("shape-to-tensor").run(|rw, op| {
        let [shape, at] = rw.operands::<2>(op)?;
        if !static_length(rw, shape) || rw.const_int(at).is_none() {
            return super::shape_dynamic::split_at(rw, op);
        }
        let values = extents_of(rw, op, shape)?;
        let n = rw.const_int(at)?;
        let n = if n < 0 { values.len() as i128 + n } else { n };
        let n = usize::try_from(n).ok().filter(|&n| n <= values.len())?;
        let results = rw.results(op);
        let index = index_ty(rw);
        let mut made = Vec::new();
        for (part, want) in [(&values[..n], results[0]), (&values[n..], results[1])] {
            let want = rw.module().value(want).ty;
            let fixed = rw.ctx().intern_type(Type::Tensor { elem: index, dims: smallvec::smallvec![Dim::Fixed(part.len() as u64)], attrs: crate::parser::ir::ids::AttrId::INVALID });
            let t = make(rw, op, "tensor.from_elements", part, fixed);
            made.push(if fixed == want { t } else { make(rw, op, "tensor.cast", &[t], want) });
        }
        rw.replace(op, &made)
    });
    set.on("shape.broadcast").named("shape-to-tensor").run(|rw, op| {
        let shapes = operands_of(rw, op);
        if !shapes.iter().all(|&s| static_length(rw, s)) {
            return super::shape_dynamic::broadcast(rw, op);
        }
        let (values, _) = broadcast_of(rw, op, &shapes)?;
        finish(rw, op, &values)
    });
    for name in ["shape.is_broadcastable", "shape.cstr_broadcastable"] {
        set.on(name).named("shape-to-tensor").run(|rw, op| {
            let shapes = operands_of(rw, op);
            if !shapes.iter().all(|&s| static_length(rw, s)) {
                return super::shape_dynamic::is_broadcastable(rw, op);
            }
            let (_, ok) = broadcast_of(rw, op, &shapes)?;
            rw.replace(op, &[ok])
        });
    }
    for name in ["shape.shape_eq", "shape.cstr_eq"] {
        set.on(name).named("shape-to-tensor").run(|rw, op| {
            let shapes = operands_of(rw, op);
            if !shapes.iter().all(|&s| static_length(rw, s)) {
                return super::shape_dynamic::equal(rw, op);
            }
            let lists: Vec<Vec<ValueId>> = shapes.iter().map(|&s| extents_of(rw, op, s)).collect::<Option<_>>()?;
            let i1 = rw.ctx().intern_type(Type::Integer(1));
            let mut checks = Vec::new();
            for l in lists.windows(2) {
                if l[0].len() != l[1].len() {
                    checks.push(int_const(rw, op, i1, 0));
                    continue;
                }
                for (&x, &y) in l[0].iter().zip(&l[1]) {
                    checks.push(compare(rw, op, "eq", x, y));
                }
            }
            let ok = all(rw, op, &checks);
            rw.replace(op, &[ok])
        });
    }
    // the region is run where it stands: a witness that does not hold would be an error
    set.on("shape.assuming").named("shape-to-tensor").run(|rw, op| {
        if rw.module().op(op).regions.len() != 1 {
            return None;
        }
        let mut spec = OpSpec::new("scf.execute_region");
        for r in rw.results(op) {
            spec = spec.result(rw.module().value(r).ty);
        }
        let made = rw.create_before(op, spec);
        let region = rw.adopt_region(made, op, 0)?;
        for block in rw.blocks_of(region) {
            if let Some(term) = rw.terminator(block).filter(|&t| rw.m().name(t) == "shape.assuming_yield") {
                let values = operands_of(rw, term);
                rw.replace_with(term, OpSpec::new("scf.yield").operands(&values))?;
            }
        }
        let results = rw.results(made).to_vec();
        rw.replace(op, &results)
    });
    set.on("shape.assuming_yield").named("shape-to-tensor").run(|rw, op| {
        let values = operands_of(rw, op);
        rw.replace_with(op, OpSpec::new("scf.yield").operands(&values))
    });
    // a loop over the extents: the body gets the position, the extent and what has been computed
    set.on("shape.reduce").named("shape-to-tensor").run(|rw, op| {
        let operands = operands_of(rw, op);
        let shape = *operands.first()?;
        let inits = &operands[1..];
        let result_tys: Vec<TypeId> = rw.results(op).iter().map(|&r| rw.module().value(r).ty).collect();
        if rw.module().op(op).regions.len() != 1 || result_tys.len() != inits.len() {
            return None;
        }
        let index = index_ty(rw);
        let zero = int_const(rw, op, index, 0);
        let one = int_const(rw, op, index, 1);
        let end = make(rw, op, "tensor.dim", &[shape, zero], index);
        let all_operands: Vec<ValueId> = [&[zero, end, one][..], inits].concat();
        let mut spec = OpSpec::new("scf.for").operands(&all_operands);
        for &t in &result_tys {
            spec = spec.result(t);
        }
        let looped = rw.create_before(op, spec);
        let mut args = vec![index];
        args.extend(&result_tys);
        let (_, body) = rw.create_region(looped, &args);
        let new_args = rw.block_args(body).to_vec();
        let old = rw.module().op(op).regions[0];
        let old_block = *rw.blocks_of(old).first()?;
        let old_args = rw.block_args(old_block).to_vec();
        if old_args.len() != 2 + inits.len() {
            return None;
        }
        let extent = rw.create_at_end(body, OpSpec::new("tensor.extract").operands(&[shape, new_args[0]]).result(index));
        let extent = rw.results(extent)[0];
        rw.replace_all_uses(old_args[0], new_args[0]);
        rw.replace_all_uses(old_args[1], extent);
        for (k, &a) in old_args[2..].iter().enumerate() {
            rw.replace_all_uses(a, new_args[1 + k]);
        }
        let anchor = rw.create_at_end(body, OpSpec::new("scf.yield"));
        let ops: Vec<OpId> = rw.module().block_ops(old_block).collect();
        let (last, rest) = ops.split_last()?;
        for &o in rest {
            rw.move_before(o, anchor);
        }
        let values = operands_of(rw, *last);
        rw.create_before(anchor, OpSpec::new("scf.yield").operands(&values));
        rw.erase(*last);
        rw.erase(anchor);
        let results = rw.results(looped).to_vec();
        rw.replace(op, &results)
    });
    set.on("shape.yield").named("shape-to-tensor").run(|rw, op| {
        let values = operands_of(rw, op);
        rw.replace_with(op, OpSpec::new("scf.yield").operands(&values))
    });
    set.on("shape.function_library").named("shape-to-tensor").run(|rw, op| rw.erase(op));
}
