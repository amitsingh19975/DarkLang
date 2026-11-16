//! `shard` on one device: the grid has one process, so a sharded tensor is the whole tensor and every collective has nothing to exchange. `shard.shard`, `all_reduce`, `all_gather`,
//! `all_slice`, `all_to_all`, `reduce_scatter`, `broadcast`, `gather`, `scatter`, `reduce`, `shift`, `send`, `recv` and `update_halo` give their input back (through `tensor.cast` when
//! only the written type differs); `process_linear_index` is 0, `process_multi_index` is zeros and `grid_shape` is ones; `!shard.sharding` is an `i1` that `shard.sharding` and
//! `shard.get_sharding` make as `false` (it is a description of how a tensor is split, which a single process has no use for). Written in the generic form.
//! `neighbors_linear_indices` gives -1 (no neighbour) for each result, and `shard_shape` is its `dims` (a dynamic extent is the next `dims_dynamic` operand): with one process the shard is the whole tensor.

use crate::parser::{
    ir::{
        attr::AttrValue,
        dialect::dialect::Builtin,
        ids::{ValueId, TypeId},
        loc::TokenSpanIndex,
        types::Type,
    },
    rewrite::{OpSpec, PatternSet},
};

use super::Hooks;

const IDENTITY: &[&str] = &[
    "shard.shard",
    "shard.all_reduce",
    "shard.all_gather",
    "shard.all_slice",
    "shard.all_to_all",
    "shard.reduce_scatter",
    "shard.broadcast",
    "shard.gather",
    "shard.scatter",
    "shard.reduce",
    "shard.shift",
    "shard.send",
    "shard.recv",
    "shard.update_halo",
];

pub(super) fn hooks() -> Hooks {
    Hooks { parse: Some(parse), convert: Some(convert), lower: Some(("tensor", patterns)), exec: None, lowered: LOWERED, types: Some((&["shard.sharding"], builtin)) }
}

/// `shard.grid @g(shape = 2x2)`: the name of a grid; with one device its shape is not needed, so what is in the parentheses is skipped.
fn parse(p: &mut crate::parser::cst::parser::Parser, name: &str) -> crate::parser::cst::dialect::CstParserResult {
    use crate::{lexer::tokens::IrTokenKind::*, parser::cst::dialect::CstParserResult};
    if name != "shard.grid" {
        return CstParserResult::Skip;
    }
    p.symbol_ref();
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
    p.opt_attr_dict();
    CstParserResult::Success
}

fn convert(cx: &mut crate::parser::convert::dialect::OpConv<'_, '_>, name: &str) -> crate::parser::convert::dialect::ConvertResult {
    use crate::parser::{convert::dialect::ConvertResult, cst::node::NodeKind};
    if name != "shard.grid" {
        return ConvertResult::Skip;
    }
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
    if let Some(sym) = cx.find(NodeKind::SymboldRef) {
        if let Some(name_node) = cx.find_in(sym, NodeKind::Name) {
            let text = cx.name_text(name_node);
            let at = cx.at_node(name_node);
            cx.set_sym_name_at(&text, at);
            let attr = cx.str_attr(&text);
            cx.set_attr("sym_name", attr);
        }
    }
    cx.results(&[]);
    cx.add_flags(crate::parser::ir::flags::OpFlags::SYMBOL);
    ConvertResult::Success
}

const LOWERED: &[&str] = &[
    "shard.shard", "shard.all_reduce", "shard.all_gather", "shard.all_slice", "shard.all_to_all", "shard.reduce_scatter", "shard.broadcast", "shard.gather",
    "shard.scatter", "shard.reduce", "shard.shift", "shard.send", "shard.recv", "shard.update_halo", "shard.process_linear_index", "shard.process_multi_index",
    "shard.grid_shape", "shard.sharding", "shard.get_sharding", "shard.grid", "shard.neighbors_linear_indices", "shard.shard_shape",
];

fn builtin(name: &str, _params: &[TypeId], _text: &str) -> Option<Builtin> {
    (name == "shard.sharding").then_some(Builtin::New(Type::Integer(1)))
}

/// The tensors of a pass over the module come as they are for one device, so the same ops run before `bufferize` (see [`lowering`]).
pub fn lowering() -> PatternSet {
    let mut set = PatternSet::new();
    patterns(&mut set);
    set
}

fn patterns(set: &mut PatternSet) {
    for &name in IDENTITY {
        set.on(name).named("shard-one-device").run(|rw, op| {
            let first = rw.module().op(op).operands.first()?.value;
            let result = *rw.results(op).first()?;
            let (have, want) = (rw.module().value(first).ty, rw.module().value(result).ty);
            if have == want {
                return rw.replace(op, &[first]);
            }
            rw.replace_with(op, OpSpec::new("tensor.cast").operand(first).result(want))
        });
    }
    set.on("shard.process_linear_index").named("shard-one-device").run(|rw, op| {
        let ty = rw.module().value(*rw.results(op).first()?).ty;
        let id = rw.module().intern_int(0);
        let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
        let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID });
        let zero = rw.constant(op, typed, ty);
        rw.replace(op, &[zero])
    });
    // one index per dimension of the grid: 0 for the process, 1 for the size of each dimension
    for (name, value) in [("shard.process_multi_index", 0i128), ("shard.grid_shape", 1)] {
        set.on(name).named("shard-one-device").run(move |rw, op| {
            let results = rw.results(op);
            let mut values: Vec<ValueId> = Vec::new();
            for &r in &results {
                let ty = rw.module().value(r).ty;
                let id = rw.module().intern_int(value);
                let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
                let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID });
                values.push(rw.constant(op, typed, ty));
            }
            rw.replace(op, &values)
        });
    }
    // the neighbours of the one process along any axes: there are none, which MLIR writes as -1
    set.on("shard.neighbors_linear_indices").named("shard-one-device").run(|rw, op| {
        let mut values: Vec<ValueId> = Vec::new();
        for r in rw.results(op) {
            let ty = rw.module().value(r).ty;
            let id = rw.module().intern_int(-1);
            let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
            let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID });
            values.push(rw.constant(op, typed, ty));
        }
        rw.replace(op, &values)
    });
    // the shard of the one process is the whole tensor: the shape `dims` gives, a dynamic one (`i64::MIN`) taking the next of the operands
    set.on("shard.shard_shape").named("shard-one-device").run(|rw, op| {
        let dims: Vec<i64> = match rw.m().attr(op, "dims")?.clone() {
            AttrValue::DenseArray { values, .. } | AttrValue::List(values, _) => {
                let mut out = Vec::new();
                for v in values {
                    let AttrValue::Int(id, _) = v else { return None };
                    out.push(rw.module().integer(id)?.to_i64()?);
                }
                out
            }
            _ => return None,
        };
        let results = rw.results(op);
        if results.len() != dims.len() {
            return None;
        }
        let mut dynamic = rw.module().op(op).operands.iter().map(|u| u.value).collect::<Vec<_>>().into_iter();
        let mut values: Vec<ValueId> = Vec::new();
        for (&r, &d) in results.iter().zip(&dims) {
            if d == i64::MIN {
                values.push(dynamic.next()?);
            } else {
                let ty = rw.module().value(r).ty;
                let id = rw.module().intern_int(i128::from(d));
                let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
                let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID });
                values.push(rw.constant(op, typed, ty));
            }
        }
        rw.replace(op, &values)
    });
    // the grid is only a name for what the collectives are on
    set.on("shard.grid").named("shard-one-device").run(|rw, op| rw.erase(op));
    for name in ["shard.sharding", "shard.get_sharding"] {
        set.on(name).named("shard-one-device").run(|rw, op| {
            let ty = rw.module().value(*rw.results(op).first()?).ty;
            let inner = rw.ctx().intern_attr(AttrValue::Bool(false, TokenSpanIndex::INVALID));
            let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID });
            let no = rw.constant(op, typed, ty);
            rw.replace(op, &[no])
        });
    }
}
