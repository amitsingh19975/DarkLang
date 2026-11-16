//! `sparse_tensor`: the encoding on a tensor type, and what runs.
//!
//! ```text
//! #CSR = #sparse_tensor.encoding<{ map = (d0, d1) -> (d0 : dense, d1 : compressed) }>
//! %s = sparse_tensor.assemble (%pos, %crd), %vals : (tensor<?xindex>, tensor<?xindex>), tensor<?xf32> to tensor<4x4xf32, #CSR>
//! %v = sparse_tensor.values %s : tensor<4x4xf32, #CSR> to memref<?xf32>
//! sparse_tensor.foreach in %s : tensor<4x4xf32, #CSR> do { ^bb0(%i: index, %j: index, %x: f32): … sparse_tensor.yield }
//! ```
//!
//! # What a sparse tensor is here
//!
//! A sparse tensor is carried as the dense tensor of its shape with a channel more (`tensor<3x4xf32, #CSR>` is `tensor<3x4x2xf32>`: the value, and a `1`
//! where the element is stored), so that an explicit zero is told from an absent element for any tensor: a function parameter, a result, a loop-carried
//! value. The storage the encoding says ([`super::sparse_storage`]: positions, coordinates and values per level, for any rank, any map of dimensions to
//! levels (permutations, blocks with `floordiv`/`mod`), the formats `dense`, `compressed`, `loose_compressed`, `singleton`, with `nonunique`, `nonordered`
//! and `soa`, and a COO region as one interleaved coordinates array) is made from it at run time by the ops that expose it (`assemble`, `disassemble`,
//! `positions`, `coordinates`, `values`, `number_of_entries`, `foreach`, `convert`, `reinterpret_map`, `load`, `lvl`), as loops ([`super::sparse_gen`]).
//! `structured[n, m]` is not made at run time: those ops are left (`E184`).
//!
//! Known, not run: `new`, `out`, `print`, `push_back`, `sort`, `expand`, `compress`, `concatenate`, `coordinates_buffer`, `crd_translate`, `extract_iteration_space`,
//! `extract_value`, `iterate`, `coiterate`, `reorder_coo`, `slice.*`, `storage_specifier.*`, and `unary`/`binary`/`reduce`/`select`.

use dark_lang_common::index::Index;
use std::collections::HashMap;

use crate::{
    lexer::tokens::IrTokenKind::*,
    parser::{
        convert::dialect::{ConvertResult, OpConv},
        cst::{dialect::CstParserResult, node::NodeKind, parser::Parser},
        ir::{
            attr::{AttrValue, DenseData},
            context::Context,
            dense::{unpack_float, unpack_int},
            flags::OpFlags,
            ids::{AttrId, OpId, TypeId, ValueId},
            loc::TokenSpanIndex,
            module::Module,
            types::{Dim, Type},
        },
        pass::{PassCx, PassResult},
        rewrite::{OpSpec, PatternSet, Rewriter, apply_patterns_once},
    },
};

use super::{
    Hooks,
    sparse_gen::{Arrays, G, Info, Plan, Scalar, Src, carry_of_dense, carry_type, copy_carry, dense_of_carry, dim_values, empty_carry, exact, pack, walk},
    sparse_storage::{Encoding, Expr, Format, LevelArray},
};

/// The ops the lowering at `bufferize` removes.
const LOWERED: &[&str] = &[
    "sparse_tensor.has_runtime_library",
    "sparse_tensor.convert",
    "sparse_tensor.reinterpret_map",
    "sparse_tensor.load",
    "sparse_tensor.assemble",
    "sparse_tensor.disassemble",
    "sparse_tensor.positions",
    "sparse_tensor.coordinates",
    "sparse_tensor.values",
    "sparse_tensor.number_of_entries",
    "sparse_tensor.lvl",
    "sparse_tensor.foreach",
    "sparse_tensor.yield",
    "sparse_tensor.coordinates_buffer",
    "sparse_tensor.reorder_coo",
    "sparse_tensor.crd_translate",
    "sparse_tensor.concatenate",
    "sparse_tensor.push_back",
    "sparse_tensor.sort",
    "sparse_tensor.expand",
    "sparse_tensor.compress",
    "sparse_tensor.slice.offset",
    "sparse_tensor.slice.stride",
    "sparse_tensor.print",
    "sparse_tensor.storage_specifier.init",
    "sparse_tensor.storage_specifier.get",
    "sparse_tensor.storage_specifier.set",
    "sparse_tensor.unary",
    "sparse_tensor.binary",
    "sparse_tensor.reduce",
    "sparse_tensor.select",
    "sparse_tensor.extract_iteration_space",
    "sparse_tensor.extract_value",
    "sparse_tensor.iterate",
];

pub(super) fn hooks() -> Hooks {
    Hooks { parse: Some(parse), convert: Some(convert), lower: Some(("tensor", marker_patterns)), exec: None, lowered: LOWERED, types: Some((&["sparse_tensor.storage_specifier", "sparse_tensor.iter_space", "sparse_tensor.iterator"], builtin_type)) }
}

/// `!sparse_tensor.storage_specifier<#enc>`: the sizes, offsets and strides of a storage, as a tensor of indices (a value, as the type is).
fn builtin_type(name: &str, _params: &[TypeId], _text: &str) -> Option<crate::parser::ir::dialect::dialect::Builtin> {
    use crate::parser::ir::dialect::dialect::Builtin;
    match name {
        // an iteration space is the range of nodes to visit and the node they hang from; an iterator is the node it is at
        "sparse_tensor.storage_specifier" | "sparse_tensor.iter_space" => Some(Builtin::Extents),
        "sparse_tensor.iterator" => Some(Builtin::New(Type::Index)),
        _ => None,
    }
}

/// Says the ops have a lowering (it runs inside `bufferize`, which has to retype the tensors first), so that checking a module for MLIR does not take them for ops with none.
fn marker_patterns(set: &mut PatternSet) {
    for &name in LOWERED {
        set.on(name).named("sparse-in-bufferize").run(|_, _| None);
    }
}

// ---- syntax ----

/// The body of `#sparse_tensor.encoding<{ … }>`: kept as its text, which [`Encoding::parse`] reads.
pub(super) fn parse_attr(p: &mut Parser, name: &str) -> CstParserResult {
    if name != "sparse_tensor.encoding" || !p.at(LAngle) {
        return CstParserResult::Skip;
    }
    let m = p.start();
    p.bump(LAngle);
    let run = p.start();
    let mut depth = 0i32;
    while !p.at_eof() {
        match p.peek() {
            LParen | LBrace | LBracket | LAngle => depth += 1,
            RParen | RBrace | RBracket => depth -= 1,
            RAngle if depth == 0 => break,
            RAngle => depth -= 1,
            _ => {}
        }
        p.bump_any();
    }
    run.complete(p, NodeKind::ShapeDims);
    p.expect(RAngle);
    m.complete(p, NodeKind::AttrDialect);
    CstParserResult::Success
}

fn types_list(p: &mut Parser) {
    p.ty();
    while p.eat(Comma) {
        p.ty();
    }
}

fn parse(p: &mut Parser, name: &str) -> CstParserResult {
    match name {
        "sparse_tensor.has_runtime_library" => {
            p.opt_attr_dict();
        }
        "sparse_tensor.convert" | "sparse_tensor.reinterpret_map" | "sparse_tensor.values" | "sparse_tensor.coordinates_buffer" => {
            p.value_use();
            p.opt_attr_dict();
            p.expect(Colon);
            p.ty();
            p.expect_kw("to");
            p.ty();
        }
        "sparse_tensor.positions" | "sparse_tensor.coordinates" => {
            p.value_use();
            p.expect_kw("level");
            p.expect(Eq);
            p.attr_value_untyped();
            p.opt_attr_dict();
            p.expect(Colon);
            p.ty();
            p.expect_kw("to");
            p.ty();
        }
        "sparse_tensor.reorder_coo" => {
            p.bump_any();
            p.value_use();
            p.opt_attr_dict();
            p.expect(Colon);
            p.ty();
            p.expect_kw("to");
            p.ty();
        }
        "sparse_tensor.crd_translate" => {
            p.bump_any();
            p.operands_in(LBracket, RBracket);
            p.expect_kw("as");
            p.attr_value_untyped();
            p.opt_attr_dict();
            p.expect(Colon);
            types_list(p);
        }
        "sparse_tensor.push_back" => {
            p.opt_keyword("inbounds");
            p.operands();
            p.opt_attr_dict();
            p.expect(Colon);
            types_list(p);
        }
        "sparse_tensor.expand" => {
            p.value_use();
            p.opt_attr_dict();
            p.expect(Colon);
            p.ty();
            p.expect_kw("to");
            types_list(p);
        }
        "sparse_tensor.compress" => {
            p.operands();
            p.expect_kw("into");
            p.value_use();
            p.operands_in(LBracket, RBracket);
            p.opt_attr_dict();
            p.expect(Colon);
            types_list(p);
        }
        "sparse_tensor.sort" => {
            p.bump_any();
            p.operands();
            if p.opt_keyword("jointly") {
                p.operands();
            }
            p.expect_kw("perm_map");
            p.expect(Eq);
            p.attr_value_untyped();
            if p.opt_keyword("ny") {
                p.expect(Eq);
                p.attr_value_untyped();
            }
            p.opt_attr_dict();
            p.expect(Colon);
            types_list(p);
            if p.opt_keyword("jointly") {
                types_list(p);
            }
        }
        "sparse_tensor.slice.offset" | "sparse_tensor.slice.stride" => {
            p.value_use();
            p.expect_kw("at");
            p.attr_value_untyped();
            p.opt_attr_dict();
            p.expect(Colon);
            p.ty();
        }
        "sparse_tensor.storage_specifier.init" => {
            p.opt_attr_dict();
            if p.opt_keyword("with") {
                p.value_use();
            }
            p.expect(Colon);
            if p.opt_keyword("from") {
                p.ty();
                p.expect_kw("to");
            }
            p.ty();
        }
        "sparse_tensor.storage_specifier.get" | "sparse_tensor.storage_specifier.set" => {
            p.value_use();
            p.bump_any();
            if p.opt_keyword("at") {
                p.attr_value_untyped();
            }
            if name.ends_with(".set") {
                p.expect_kw("with");
                p.value_use();
            }
            p.opt_attr_dict();
            p.expect(Colon);
            p.ty();
        }
        "sparse_tensor.extract_iteration_space" => {
            p.value_use();
            if p.opt_keyword("at") {
                p.value_use();
            }
            p.expect_kw("lvls");
            p.expect(Eq);
            p.attr_value_untyped();
            if p.opt_keyword("to") {
                p.attr_value_untyped();
            }
            p.opt_attr_dict();
            p.expect(Colon);
            types_list(p);
            p.expect(Arrow);
            p.ty();
        }
        "sparse_tensor.extract_value" => {
            p.value_use();
            p.expect_kw("at");
            p.value_use();
            p.opt_attr_dict();
            p.expect(Colon);
            types_list(p);
        }
        "sparse_tensor.unary" => {
            p.value_use();
            p.opt_attr_dict();
            p.expect(Colon);
            p.ty();
            p.expect_kw("to");
            p.ty();
            p.expect_kw("present");
            p.expect(Eq);
            p.region();
            p.expect_kw("absent");
            p.expect(Eq);
            p.region();
        }
        "sparse_tensor.binary" => {
            p.value_use();
            p.expect(Comma);
            p.value_use();
            p.opt_attr_dict();
            p.expect(Colon);
            p.ty();
            p.expect(Comma);
            p.ty();
            p.expect_kw("to");
            p.ty();
            p.expect_kw("overlap");
            p.expect(Eq);
            p.region();
            for side in ["left", "right"] {
                p.expect_kw(side);
                p.expect(Eq);
                if !p.opt_keyword("identity") {
                    p.region();
                }
            }
        }
        "sparse_tensor.reduce" => {
            p.operands();
            p.opt_attr_dict();
            p.expect(Colon);
            p.ty();
            p.region();
        }
        "sparse_tensor.select" => {
            p.value_use();
            p.opt_attr_dict();
            p.expect(Colon);
            p.ty();
            p.region();
        }
        "sparse_tensor.print" => {
            p.value_use();
            p.opt_attr_dict();
            p.expect(Colon);
            p.ty();
        }
        "sparse_tensor.load" => {
            p.value_use();
            p.opt_keyword("hasInserts");
            p.opt_attr_dict();
            p.expect(Colon);
            p.ty();
        }
        "sparse_tensor.number_of_entries" => {
            p.value_use();
            p.opt_attr_dict();
            p.expect(Colon);
            p.ty();
        }
        "sparse_tensor.lvl" => {
            p.opt_attr_dict();
            p.operands();
            p.expect(Colon);
            p.ty();
        }
        "sparse_tensor.assemble" => {
            p.operands_in(LParen, RParen);
            p.expect(Comma);
            p.value_use();
            p.opt_attr_dict();
            p.expect(Colon);
            p.expect(LParen);
            p.delimited(RParen, Some(Comma), |p| {
                p.ty();
            });
            p.expect(Comma);
            p.ty();
            p.expect_kw("to");
            p.ty();
        }
        "sparse_tensor.disassemble" => {
            p.value_use();
            p.opt_attr_dict();
            p.expect(Colon);
            p.ty();
            p.expect_kw("out_lvls");
            p.expect(LParen);
            p.operands();
            p.expect(Colon);
            types_list(p);
            p.expect(RParen);
            p.expect_kw("out_vals");
            p.expect(LParen);
            p.value_use();
            p.expect(Colon);
            p.ty();
            p.expect(RParen);
            p.expect(Arrow);
            // `(T0, T1), T2, (index, index), index`
            loop {
                if p.eat(LParen) {
                    p.delimited(RParen, Some(Comma), |p| {
                        p.ty();
                    });
                } else {
                    p.ty();
                }
                if !p.eat(Comma) {
                    break;
                }
            }
        }
        "sparse_tensor.concatenate" => {
            p.operands();
            p.expect_kw("dimension");
            p.expect(Eq);
            p.attr_value_untyped();
            p.opt_attr_dict();
            p.expect(Colon);
            types_list(p);
            p.expect_kw("to");
            p.ty();
        }
        "sparse_tensor.foreach" => {
            p.expect_kw("in");
            p.value_use();
            if p.opt_keyword("init") {
                p.operands_in(LParen, RParen);
            }
            if p.opt_keyword("order") {
                p.expect(Eq);
                p.attr_value_untyped();
            }
            p.opt_attr_dict();
            p.expect(Colon);
            types_list(p);
            if p.eat(Arrow) {
                let m = p.start();
                types_list(p);
                m.complete(p, NodeKind::Field);
            }
            p.expect_kw("do");
            p.region();
        }
        "sparse_tensor.yield" => {
            if !p.at(RBrace) && !p.at(Caret) && !p.at_eof() {
                p.operands();
                if p.at(Colon) {
                    p.colon_types();
                }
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
    if !LOWERED.contains(&name) {
        return ConvertResult::Skip;
    }
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
    let nodes = cx.nodes();
    let mut uses = Vec::new();
    let mut written: Vec<TypeId> = Vec::new();
    let mut results: Vec<TypeId> = Vec::new();
    for &n in &nodes {
        match cx.kind(n) {
            NodeKind::ValueUse => uses.push(n),
            NodeKind::OperandList => uses.extend(cx.children(n).into_iter().filter(|&c| cx.kind(c) == NodeKind::ValueUse)),
            NodeKind::Field => {
                for c in cx.children(n) {
                    if is_type_node(cx.kind(c)) {
                        results.push(cx.ty(c));
                    }
                }
            }
            k if is_type_node(k) => written.push(cx.ty(n)),
            _ => {}
        }
    }
    let operand_count = uses.len();
    for u in uses {
        cx.operand(u, None);
    }
    // the number an op carries
    let keys: &[&str] = match name {
        "sparse_tensor.positions" | "sparse_tensor.coordinates" => &["level"],
        "sparse_tensor.concatenate" => &["dimension"],
        "sparse_tensor.slice.offset" | "sparse_tensor.slice.stride" => &["dim"],
        "sparse_tensor.crd_translate" => &["encoder"],
        "sparse_tensor.sort" => &["perm_map", "ny"],
        "sparse_tensor.extract_iteration_space" => &["loLvl", "hiLvl"],
        "sparse_tensor.storage_specifier.get" | "sparse_tensor.storage_specifier.set" => &["level"],
        _ => &[],
    };
    let attr_nodes: Vec<_> = nodes.iter().copied().filter(|&n| matches!(cx.kind(n), NodeKind::AttrValue | NodeKind::AttrRef)).collect();
    for (key, &node) in keys.iter().zip(&attr_nodes) {
        let a = cx.attr(node);
        cx.set_attr(key, a);
    }
    if name.starts_with("sparse_tensor.storage_specifier.") {
        for t in cx.tokens() {
            let text = cx.token_text(t);
            if ["lvl_sz", "pos_mem_sz", "crd_mem_sz", "val_mem_sz", "dim_offset", "dim_stride"].contains(&text.as_str()) {
                let a = cx.str_attr(&text);
                cx.set_attr("specifier_kind", a);
            }
        }
    }
    if name == "sparse_tensor.binary" {
        let words: Vec<String> = cx.tokens().iter().map(|&t| cx.token_text(t)).collect();
        for side in ["left", "right"] {
            if words.windows(3).any(|w| w[0] == side && w[1] == "=" && w[2] == "identity") {
                let unit = cx.intern_attr(AttrValue::Unit(TokenSpanIndex::INVALID));
                cx.set_attr(&format!("{side}_identity"), unit);
            }
        }
    }
    if name == "sparse_tensor.crd_translate" {
        for t in cx.tokens() {
            let text = cx.token_text(t);
            if text == "dim_to_lvl" || text == "lvl_to_dim" {
                let a = cx.str_attr(&text);
                cx.set_attr("direction", a);
            }
        }
    }
    for node in nodes.iter().copied().filter(|&n| cx.kind(n) == NodeKind::Region).collect::<Vec<_>>() {
        let r = cx.region(node);
        cx.ensure_terminator(r, "sparse_tensor.yield");
    }
    let index = cx.intern_type(Type::Index);
    let types: Vec<TypeId> = match name {
        "sparse_tensor.has_runtime_library" => vec![cx.intern_type(Type::Integer(1))],
        "sparse_tensor.convert" | "sparse_tensor.reinterpret_map" | "sparse_tensor.values" | "sparse_tensor.positions" | "sparse_tensor.coordinates"
        | "sparse_tensor.assemble" | "sparse_tensor.concatenate" | "sparse_tensor.coordinates_buffer" | "sparse_tensor.reorder_coo"
        | "sparse_tensor.compress" => written.last().copied().into_iter().collect(),
        "sparse_tensor.crd_translate" => written.clone(),
        "sparse_tensor.push_back" => vec![written.get(1).copied().unwrap_or(index), index],
        "sparse_tensor.expand" => {
            let mut v: Vec<TypeId> = written.get(1..).map(<[TypeId]>::to_vec).unwrap_or_default();
            v.push(index);
            v
        }
        "sparse_tensor.slice.offset" | "sparse_tensor.slice.stride" => vec![index],
        "sparse_tensor.unary" | "sparse_tensor.binary" | "sparse_tensor.reduce" => written.last().copied().into_iter().collect(),
        "sparse_tensor.select" => written.first().copied().into_iter().collect(),
        "sparse_tensor.extract_iteration_space" => written.last().copied().into_iter().collect(),
        "sparse_tensor.extract_value" => {
            let elem = written.first().and_then(|&t| match cx.type_of(t) {
                Some(Type::Tensor { elem, .. }) => Some(elem),
                _ => None,
            });
            elem.into_iter().collect()
        }
        "sparse_tensor.storage_specifier.init" | "sparse_tensor.storage_specifier.set" => written.last().copied().into_iter().collect(),
        "sparse_tensor.storage_specifier.get" => vec![index],
        "sparse_tensor.load" => written.first().copied().into_iter().collect(),
        "sparse_tensor.number_of_entries" | "sparse_tensor.lvl" => vec![index],
        "sparse_tensor.disassemble" => {
            // the tensor and what comes in, then the results: `1 + n + 1` written before the arrow
            let n = operand_count.saturating_sub(2);
            written.get(n + 2..).map(<[TypeId]>::to_vec).unwrap_or_default()
        }
        "sparse_tensor.foreach" => results,
        _ => Vec::new(),
    };
    cx.results(&types);
    if name == "sparse_tensor.yield" {
        cx.add_flags(OpFlags::TERMINATOR);
    }
    ConvertResult::Success
}

// ---- the lowering, inside `bufferize` ----

/// The encoding an attribute says (`#sparse_tensor.encoding<{ … }>`, or an alias of it).
pub(super) fn encoding_of_attr(ctx: &Context, module: &Module, attr: AttrId) -> Option<Encoding> {
    if !attr.is_valid() {
        return None;
    }
    let AttrValue::Dialect { name, body, .. } = ctx.get_attr(attr)? else { return None };
    if module.get_ident(*name).trim_start_matches('#') != "sparse_tensor.encoding" {
        return None;
    }
    let AttrValue::List(items, _) = ctx.get_attr(*body)? else { return None };
    let AttrValue::Id(text, _) = items.first()? else { return None };
    Encoding::parse(module.get_ident(*text)).ok()
}

/// The sparse tensor a type is: its encoding, dimensions and element; and whether it is the carried form (one dimension more, of 2) or the type as written.
pub(super) fn info_of(ctx: &Context, module: &Module, ty: TypeId) -> Option<(Info, bool)> {
    let Type::Tensor { elem, dims, attrs } = ctx.get_type(ty.base())? else { return None };
    let enc = encoding_of_attr(ctx, module, *attrs)?;
    let sizes: Vec<Option<i64>> = dims.iter().map(|d| d.value().map(|n| n as i64)).collect();
    if sizes.len() == enc.dim_rank + 1 && sizes.last() == Some(&Some(2)) {
        return Some((Info { enc, dims: sizes[..sizes.len() - 1].to_vec(), elem: *elem, attr: *attrs }, true));
    }
    (sizes.len() == enc.dim_rank).then_some((Info { enc, dims: sizes, elem: *elem, attr: *attrs }, false))
}

fn mentions_sparse(ctx: &Context, module: &Module, ty: TypeId) -> bool {
    match ctx.get_type(ty.base()) {
        Some(Type::Func(sig)) => sig.inputs.iter().chain(&sig.outputs).any(|&t| mentions_sparse(ctx, module, t)),
        _ => info_of(ctx, module, ty).is_some(),
    }
}

/// The type with the tensors in it carried: the dimension of 2 added to the ones written as in the source, and, when `strip`, the encodings dropped.
fn carried(ctx: &Context, module: &Module, ty: TypeId, strip: bool) -> TypeId {
    match ctx.get_type(ty.base()) {
        Some(Type::Tensor { elem, dims, attrs }) => match info_of(ctx, module, ty) {
            Some((_, is_carried)) => {
                let mut dims = dims.clone();
                if !is_carried {
                    dims.push(Dim::Fixed(2));
                }
                ctx.intern_type(Type::Tensor { elem: *elem, dims, attrs: if strip { AttrId::INVALID } else { *attrs } })
            }
            None => ty,
        },
        Some(Type::Func(sig)) => {
            let mut sig = sig.clone();
            sig.inputs = sig.inputs.iter().map(|&t| carried(ctx, module, t, strip)).collect();
            sig.outputs = sig.outputs.iter().map(|&t| carried(ctx, module, t, strip)).collect();
            ctx.intern_type(Type::Func(sig))
        }
        _ => ty,
    }
}

/// Retypes every value, and the types of the functions, with [`carried`].
fn retype(cx: &mut PassCx<'_>, target: OpId, strip: bool) -> PassResult {
    let ctx_shared = cx.ctx_shared();
    let (new_types, attr_edits) = {
        let (module, ctx) = (cx.module(), cx.ctx());
        let mut new_types: HashMap<TypeId, TypeId> = HashMap::new();
        for (_, v) in module.values.iter() {
            if mentions_sparse(ctx, module, v.ty) {
                new_types.insert(v.ty, carried(ctx, module, v.ty, strip));
            }
        }
        for (_, region) in module.regions.iter() {
            for param in &region.params {
                if mentions_sparse(ctx, module, param.ty) {
                    new_types.insert(param.ty, carried(ctx, module, param.ty, strip));
                }
            }
        }
        let mut attr_edits: Vec<(OpId, AttrId)> = Vec::new();
        let m = crate::parser::rewrite::Matchers::new(module, ctx);
        for f in crate::parser::ir::walk::ops_under(module, target) {
            if module.get_string(module.op(f).name) != "func.func" {
                continue;
            }
            if let Some(AttrValue::Type(fty, span)) = m.attr(f, "function_type")
                && mentions_sparse(ctx, module, *fty)
            {
                attr_edits.push((f, ctx.intern_attr(AttrValue::Type(carried(ctx, module, *fty, strip), *span))));
            }
        }
        (new_types, attr_edits)
    };
    if !new_types.is_empty() {
        let mut editor = cx.edit()?;
        editor.retype_values(&mut |ty| new_types.get(&ty).copied().unwrap_or(ty));
        for (op, value) in attr_edits {
            editor.set_attr(&ctx_shared, op, "function_type", value);
        }
    }
    Ok(())
}

/// Whether a module has anything for [`run`]: a `sparse_tensor` op, or a tensor with an encoding.
pub fn has_sparse(module: &Module, ctx: &Context) -> bool {
    module.ops.iter().any(|(_, op)| module.get_string(op.name).starts_with("sparse_tensor.")) || module.values.iter().any(|(_, v)| mentions_sparse(ctx, module, v.ty))
}

/// Lowers the `sparse_tensor` ops that run (see the module), then drops the encodings from the types. Called by `bufferize` before it looks at the tensors.
pub fn run(cx: &mut PassCx<'_>, target: OpId) -> PassResult {
    // the tensors become the carried ones (still with their encodings, which the ops are lowered by), then the encodings go
    retype(cx, target, false)?;
    // the constant tensors have no buffer form: they become the ops that make them (`tensor.empty` and `tensor.insert`), which have
    let mut constants = PatternSet::new();
    constants.on("arith.constant").named("sparse-constant-tensor").run(constant_tensor);
    apply_patterns_once(cx, target, constants)?;
    let mut set = PatternSet::new();
    patterns(&mut set);
    apply_patterns_once(cx, target, set)?;
    // an iteration space is read where it is iterated: what is left of it is not needed
    let mut dead = PatternSet::new();
    dead.on("sparse_tensor.extract_iteration_space").named("sparse-dead-space").run(|rw, op| {
        let r = *rw.results(op).first()?;
        if rw.m().is_unused(r) { rw.erase(op) } else { None }
    });
    apply_patterns_once(cx, target, dead)?;
    retype(cx, target, true)
}

fn scalar_of_attr(module: &Module, ctx: &Context, a: &AttrValue) -> Option<Scalar> {
    match a {
        AttrValue::Int(id, _) => Some(Scalar::I(module.get_int(*id)? as i64)),
        AttrValue::Bool(b, _) => Some(Scalar::I(*b as i64)),
        AttrValue::Real(id, _) => Some(Scalar::F(crate::parser::convert::attrs::real_to_f64(module.real(*id)?))),
        AttrValue::Typed { value, .. } => scalar_of_attr(module, ctx, ctx.get_attr(*value)?),
        _ => None,
    }
}

/// The most elements of a constant tensor that are written out one by one.
const CONSTANT_LIMIT: i64 = 1 << 16;

/// `arith.constant dense<…> : tensor<…>` as the ops that make the tensor.
fn constant_tensor(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let result = *rw.results(op).first()?;
    let ty = rw.module().value(result).ty;
    let Some(Type::Tensor { elem, dims, .. }) = rw.ctx().get_type(ty.base()) else { return None };
    let (elem, dims) = (*elem, dims.clone());
    let shape: Vec<i64> = dims.iter().map(|d| d.value().map(|n| n as i64)).collect::<Option<_>>()?;
    let count: i64 = shape.iter().product();
    if count == 0 || count > CONSTANT_LIMIT {
        return None;
    }
    let data = {
        let (module, ctx) = (rw.module(), rw.ctx());
        let AttrValue::Dense { data, .. } = rw.m().attr(op, "value")? else { return None };
        match data {
            DenseData::Splat(one) => vec![scalar_of_attr(module, ctx, one)?],
            DenseData::Packed { kind, .. } => {
                let mut out = Vec::new();
                for i in 0..count as u64 {
                    out.push(match kind {
                        crate::parser::ir::attr::ElemKind::Float => Scalar::F(unpack_float(ctx, data, i)?),
                        crate::parser::ir::attr::ElemKind::Int => Scalar::I(unpack_int(ctx, data, i)?),
                    });
                }
                out
            }
            DenseData::Floats(bits) => bits.iter().map(|&b| Scalar::F(f64::from_bits(b))).collect(),
            DenseData::Ints(v) => v.iter().map(|&n| Scalar::I(n as i64)).collect(),
            DenseData::Strings(_) => return None,
        }
    };
    if data.len() != 1 && data.len() as i64 != count {
        return None;
    }
    let made = {
        let mut g = G::before(rw, op);
        if data.len() == 1 {
            // one value everywhere: a splat that is given its (dynamic) shape is a loop, whatever the size
            let v = g.scalar(data[0], elem);
            let sizes: Vec<ValueId> = shape.iter().map(|&n| g.c(n)).collect();
            let dynamic = g.rw.ctx().intern_type(Type::Tensor { elem, dims: dims.iter().map(|_| Dim::Dynamic).collect(), attrs: AttrId::INVALID });
            let mut ops = vec![v];
            ops.extend(sizes);
            let splat = g.val(OpSpec::new("tensor.splat").operands(&ops).result(dynamic));
            if dynamic == ty { splat } else { g.val(OpSpec::new("tensor.cast").operand(splat).result(ty)) }
        } else {
            let mut t = g.val(OpSpec::new("tensor.empty").result(ty));
            for (i, &s) in data.iter().enumerate() {
                let v = g.scalar(s, elem);
                let mut rest = i as i64;
                let mut at = vec![0i64; shape.len()];
                for d in (0..shape.len()).rev() {
                    at[d] = rest % shape[d];
                    rest /= shape[d];
                }
                let at: Vec<ValueId> = at.iter().map(|&n| g.c(n)).collect();
                t = g.insert(v, t, &at);
            }
            t
        }
    };
    rw.replace(op, &[made])
}

/// Runs `body` with a builder before `op`, and replaces `op` by what it gives.
pub(super) fn lower(rw: &mut Rewriter<'_, '_>, op: OpId, body: impl FnOnce(&mut G<'_, '_, '_>) -> Option<Vec<ValueId>>) -> Option<()> {
    let values = {
        let mut g = G::before(rw, op);
        body(&mut g)?
    };
    rw.replace(op, &values)
}

pub(super) fn plan_of(g: &mut G<'_, '_, '_>, t: ValueId, info: &Info) -> Option<Plan> {
    let dims = dim_values(g, t, info);
    Plan::new(g, &info.enc, info.elem, dims)
}

/// A format that is not made at run time (`structured[n, m]`), among the levels up to `upto`.
pub(super) fn unsupported(enc: &Encoding, upto: usize) -> bool {
    enc.levels[..=upto].iter().any(|l| matches!(l.format, Format::Structured { .. }))
}

fn patterns(set: &mut PatternSet) {
    set.on("sparse_tensor.has_runtime_library").named("sparse-lower").run(|rw, op| {
        let i1 = rw.ctx().intern_type(Type::Integer(1));
        let inner = rw.ctx().intern_attr(AttrValue::Bool(false, TokenSpanIndex::INVALID));
        let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: i1, span: TokenSpanIndex::INVALID });
        let c = rw.constant(op, typed, i1);
        rw.replace(op, &[c])
    });
    set.on("sparse_tensor.load").named("sparse-lower").run(|rw, op| {
        let [src] = rw.operands::<1>(op)?;
        rw.replace(op, &[src])
    });
    set.on("sparse_tensor.convert").named("sparse-lower").run(convert_op);
    set.on("sparse_tensor.reorder_coo").named("sparse-lower").run(convert_op);
    super::sparse_ops::patterns(set);
    super::sparse_generic::patterns(set);
    set.on("sparse_tensor.reinterpret_map").named("sparse-lower").run(reinterpret_op);
    set.on("sparse_tensor.assemble").named("sparse-lower").run(assemble_op);
    set.on("sparse_tensor.disassemble").named("sparse-lower").run(disassemble_op);
    for name in ["sparse_tensor.positions", "sparse_tensor.coordinates", "sparse_tensor.values"] {
        set.on(name).named("sparse-lower").run(level_array_op);
    }
    set.on("sparse_tensor.number_of_entries").named("sparse-lower").run(|rw, op| {
        let [t] = rw.operands::<1>(op)?;
        let (info, _) = info_of(rw.ctx(), rw.module(), rw.module().value(t).ty)?;
        let last = info.enc.levels.len() - 1;
        if unsupported(&info.enc, last) {
            return None;
        }
        lower(rw, op, |g| {
            let plan = plan_of(g, t, &info)?;
            let packed = pack(g, t, &plan, last)?;
            let n = packed.vals?.len;
            packed.free(g);
            Some(vec![n])
        })
    });
    set.on("sparse_tensor.lvl").named("sparse-lower").run(|rw, op| {
        let [t, i] = rw.operands::<2>(op)?;
        let (info, _) = info_of(rw.ctx(), rw.module(), rw.module().value(t).ty)?;
        let known = rw.const_int(i);
        lower(rw, op, |g| {
            let plan = plan_of(g, t, &info)?;
            let index = g.index;
            if let Some(l) = known {
                return plan.lvl.get(l as usize).map(|&v| vec![v]);
            }
            // a level not known: the sizes are read from a buffer
            let n = g.c(plan.lvl.len() as i64);
            let sizes = g.alloc(index, n);
            for (l, &size) in plan.lvl.iter().enumerate() {
                let at = g.c(l as i64);
                g.store(size, sizes, &[at]);
            }
            let v = g.load(sizes, &[i]);
            g.free(sizes);
            Some(vec![v])
        })
    });
    set.on("sparse_tensor.foreach").named("sparse-lower").run(foreach_op);
    set.on("tensor.extract").named("sparse-lower").run(|rw, op| {
        let operands: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
        let t = *operands.first()?;
        let (info, _) = info_of(rw.ctx(), rw.module(), rw.module().value(t).ty)?;
        // (the ops made here take the channel too)
        if operands.len() != info.enc.dim_rank + 1 {
            return None;
        }
        lower(rw, op, |g| {
            let mut at = operands[1..].to_vec();
            at.push(g.c(0));
            Some(vec![g.extract(t, &at)])
        })
    });
    set.on("tensor.insert").named("sparse-lower").run(|rw, op| {
        let operands: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
        let t = *operands.get(1)?;
        let (info, _) = info_of(rw.ctx(), rw.module(), rw.module().value(t).ty)?;
        if operands.len() != info.enc.dim_rank + 2 {
            return None;
        }
        lower(rw, op, |g| {
            let (_, one) = g.zero_one(info.elem);
            let (mut c0, mut c1) = (operands[2..].to_vec(), operands[2..].to_vec());
            c0.push(g.c(0));
            c1.push(g.c(1));
            let a = g.insert(operands[0], t, &c0);
            Some(vec![g.insert(one, a, &c1)])
        })
    });
    set.on("tensor.empty").named("sparse-lower").run(|rw, op| {
        let result = *rw.results(op).first()?;
        let (info, _) = info_of(rw.ctx(), rw.module(), rw.module().value(result).ty)?;
        let sizes: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
        lower(rw, op, |g| {
            let mut given = sizes.iter();
            let dims: Vec<ValueId> = info.dims.iter().map(|d| match d {
                Some(n) => g.c(*n),
                None => *given.next().expect("a size for each ?"),
            }).collect();
            Some(vec![empty_carry(g, &info, &dims)])
        })
    });
}

fn convert_op(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let [src] = rw.operands::<1>(op)?;
    let result = *rw.results(op).first()?;
    let dty = rw.module().value(result).ty;
    let (sinfo, dinfo) = (info_of(rw.ctx(), rw.module(), rw.module().value(src).ty), info_of(rw.ctx(), rw.module(), dty));
    lower(rw, op, |g| {
        let out = match (sinfo, dinfo) {
            (Some((s, _)), Some((d, _))) => {
                // the same elements under another encoding: a copy (a cast would hand the buffer over, and the source can still be used)
                if g.ty_of(src) == carry_type(g, &d) { src } else { copy_carry(g, src, &s, &d) }
            }
            (None, Some((d, _))) => carry_of_dense(g, src, &d),
            (Some((s, _)), None) => {
                let dense = dense_of_carry(g, src, &s);
                if g.ty_of(dense) == dty { dense } else { g.val(OpSpec::new("tensor.cast").operand(dense).result(dty)) }
            }
            (None, None) => {
                if g.ty_of(src) == dty { src } else { g.val(OpSpec::new("tensor.cast").operand(src).result(dty)) }
            }
        };
        Some(vec![out])
    })
}

/// A tensor seen by its dimensions, or by its levels (the shape that its levels have): the elements are the same, at other coordinates.
fn reinterpret_op(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let [src] = rw.operands::<1>(op)?;
    let result = *rw.results(op).first()?;
    let (s, _) = info_of(rw.ctx(), rw.module(), rw.module().value(src).ty)?;
    let (d, _) = info_of(rw.ctx(), rw.module(), rw.module().value(result).ty)?;
    let identity = |e: &Encoding| e.map.iter().enumerate().all(|(i, x)| *x == Expr::Dim(i));
    lower(rw, op, |g| {
        let splan = plan_of(g, src, &s)?;
        // the shape of the result: written, or the levels of the source when the result is its level view
        let dims: Vec<ValueId> = d
            .dims
            .iter()
            .enumerate()
            .map(|(i, n)| match n {
                Some(n) => Some(g.c(*n)),
                None if identity(&d.enc) && !identity(&s.enc) => splan.lvl.get(i).copied(),
                None => None,
            })
            .collect::<Option<_>>()?;
        let dplan = Plan::new(g, &d.enc, d.elem, dims.clone())?;
        let init = empty_carry(g, &d, &dims);
        let total = g.product(&dims);
        let (zero, _) = g.zero_one(d.elem);
        let from_levels = !identity(&s.enc);
        let out = g.count(total, &[init], |g, t, st| {
            let at = g.delinearize(t, &dims);
            // where the element is in the source
            let from = if from_levels { splan.to_dim(g, &at) } else { dplan.to_level(g, &at) };
            let inside = splan.inside(g, &from);
            let safe = splan.clamped(g, &from, inside);
            let (mut a0, mut a1) = (safe.clone(), safe);
            a0.push(g.c(0));
            a1.push(g.c(1));
            let v = g.extract(src, &a0);
            let m = g.extract(src, &a1);
            let v = g.select(inside, v, zero);
            let m = g.select(inside, m, zero);
            let (mut c0, mut c1) = (at.clone(), at);
            c0.push(g.c(0));
            c1.push(g.c(1));
            let a = g.insert(v, st[0], &c0);
            vec![g.insert(m, a, &c1)]
        });
        Some(out)
    })
}

/// The arrays an `assemble` is given, as the storage reads them.
fn arrays_of(enc: &Encoding, levels: &[ValueId], values: ValueId) -> Option<Arrays> {
    let wanted = enc.level_arrays();
    if wanted.len() != levels.len() {
        return None;
    }
    let n = enc.levels.len();
    let mut arrays = Arrays { pos: vec![None; n], crd: vec![None; n], vals: Src::Tensor { t: values, width: 0, col: 0 } };
    for (which, &t) in wanted.into_iter().zip(levels) {
        match which {
            LevelArray::Positions(l) => arrays.pos[l] = Some(Src::Tensor { t, width: 0, col: 0 }),
            LevelArray::Coordinates(l) => arrays.crd[l] = Some(Src::Tensor { t, width: 0, col: 0 }),
            LevelArray::Interleaved { start, width } => {
                for k in 0..width {
                    arrays.crd[start + k] = Some(Src::Tensor { t, width, col: k });
                }
            }
        }
    }
    Some(arrays)
}

fn assemble_op(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let operands: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
    let (values, levels) = operands.split_last()?;
    let result = *rw.results(op).first()?;
    let (d, _) = info_of(rw.ctx(), rw.module(), rw.module().value(result).ty)?;
    let sizes: Vec<i64> = d.dims.iter().copied().collect::<Option<_>>()?;
    if unsupported(&d.enc, d.enc.levels.len() - 1) {
        return None;
    }
    let arrays = arrays_of(&d.enc, levels, *values)?;
    lower(rw, op, |g| {
        let dims: Vec<ValueId> = sizes.iter().map(|&n| g.c(n)).collect();
        let plan = Plan::new(g, &d.enc, d.elem, dims.clone())?;
        let init = empty_carry(g, &d, &dims);
        let mut leaf = |g: &mut G<'_, '_, '_>, lc: &[ValueId], node: ValueId, st: Vec<ValueId>| {
            let v = arrays.vals.load(g, node, false);
            let dc = plan.to_dim(g, lc);
            let inside = plan.inside(g, &dc);
            let safe = plan.clamped(g, &dc, inside);
            let (mut a0, mut a1) = (safe.clone(), safe);
            a0.push(g.c(0));
            a1.push(g.c(1));
            let (old_v, old_m) = (g.extract(st[0], &a0), g.extract(st[0], &a1));
            let (_, one) = g.zero_one(plan.elem);
            let v = g.select(inside, v, old_v);
            let m = g.select(inside, one, old_m);
            let a = g.insert(v, st[0], &a0);
            vec![g.insert(m, a, &a1)]
        };
        Some(walk(g, &plan, &arrays, vec![init], &mut leaf))
    })
}

fn level_array_op(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let [t] = rw.operands::<1>(op)?;
    let name = rw.module().get_string(rw.module().op(op).name).to_owned();
    let result = *rw.results(op).first()?;
    let (elem, _) = elements_of_type(rw, rw.module().value(result).ty)?;
    let (info, _) = info_of(rw.ctx(), rw.module(), rw.module().value(t).ty)?;
    let last = info.enc.levels.len() - 1;
    let level = if name == "sparse_tensor.values" { last } else { rw.m().int_attr(op, "level")?.to_usize()? };
    if level > last || unsupported(&info.enc, level) {
        return None;
    }
    if name == "sparse_tensor.positions" && !info.enc.levels[level].has_positions() {
        return None;
    }
    if name == "sparse_tensor.coordinates" && !info.enc.levels[level].has_coordinates() {
        return None;
    }
    lower(rw, op, |g| {
        let plan = plan_of(g, t, &info)?;
        let packed = pack(g, t, &plan, level)?;
        let array = match name.as_str() {
            "sparse_tensor.positions" => packed.pos[level]?,
            "sparse_tensor.coordinates" => packed.crd[level]?,
            _ => packed.vals?,
        };
        let out = exact(g, array, elem);
        packed.free(g);
        Some(vec![out])
    })
}

fn elements_of_type(rw: &Rewriter<'_, '_>, ty: TypeId) -> Option<(TypeId, Vec<Option<i64>>)> {
    match rw.ctx().get_type(ty.base())? {
        Type::Tensor { elem, dims, .. } | Type::Memref { elem, dims, .. } => Some((*elem, dims.iter().map(|d| d.value().map(|n| n as i64)).collect())),
        _ => None,
    }
}

/// `disassemble`: the arrays of the storage copied into the buffers given.
fn disassemble_op(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let operands: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
    let t = *operands.first()?;
    let (info, _) = info_of(rw.ctx(), rw.module(), rw.module().value(t).ty)?;
    let n = operands.len().checked_sub(2)?;
    let wanted = info.enc.level_arrays();
    if wanted.len() != n || unsupported(&info.enc, info.enc.levels.len() - 1) {
        return None;
    }
    let (outs, out_vals) = (&operands[1..=n], operands[n + 1]);
    lower(rw, op, |g| {
        let plan = plan_of(g, t, &info)?;
        let packed = pack(g, t, &plan, info.enc.levels.len() - 1)?;
        let mut tensors = Vec::new();
        let mut lens = Vec::new();
        for (which, &out) in wanted.iter().zip(outs) {
            let elem = g.elem_of(out);
            let rank = match g.rw.ctx().get_type(g.ty_of(out).base()) {
                Some(Type::Tensor { dims, .. }) => dims.len(),
                _ => 1,
            };
            match *which {
                LevelArray::Positions(l) | LevelArray::Coordinates(l) => {
                    let a = if matches!(which, LevelArray::Positions(_)) { packed.pos[l]? } else { packed.crd[l]? };
                    let copied = g.count(a.len, &[out], |g, i, st| {
                        let v = g.load(a.buf, &[i]);
                        let v = g.cast(v, elem);
                        vec![g.insert(v, st[0], &[i])]
                    });
                    tensors.push(copied[0]);
                    lens.push(a.len);
                }
                LevelArray::Interleaved { start, width } => {
                    let first = packed.crd[start]?;
                    let w = g.c(width as i64);
                    let copied = g.count(first.len, &[out], |g, e, st| {
                        let mut t = st[0];
                        for k in 0..width {
                            let a = packed.crd[start + k].expect("a coordinates array");
                            let v = g.load(a.buf, &[e]);
                            let v = g.cast(v, elem);
                            let col = g.c(k as i64);
                            t = if rank == 2 {
                                g.insert(v, t, &[e, col])
                            } else {
                                let base = g.mul(e, w);
                                let at = g.add(base, col);
                                g.insert(v, t, &[at])
                            };
                        }
                        vec![t]
                    });
                    tensors.push(copied[0]);
                    lens.push(g.mul(first.len, w));
                }
            }
        }
        let vals = packed.vals?;
        let copied = g.count(vals.len, &[out_vals], |g, i, st| {
            let v = g.load(vals.buf, &[i]);
            vec![g.insert(v, st[0], &[i])]
        });
        tensors.push(copied[0]);
        lens.push(vals.len);
        packed.free(g);
        tensors.extend(lens);
        Some(tensors)
    })
}

/// `foreach` over the entries stored, in the order of the storage.
fn foreach_op(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let operands: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
    let t = *operands.first()?;
    let inits: Vec<ValueId> = operands[1..].to_vec();
    let (info, _) = info_of(rw.ctx(), rw.module(), rw.module().value(t).ty)?;
    let last = info.enc.levels.len() - 1;
    if unsupported(&info.enc, last) {
        return None;
    }
    let old_region = *rw.module().op(op).regions.first()?;
    let old_block = *rw.blocks_of(old_region).first()?;
    let old_args = rw.block_args(old_block);
    let body: Vec<OpId> = rw.module().block_ops(old_block).collect();
    let tail = *body.last()?;
    if old_args.len() != info.dims.len() + 1 + inits.len() {
        return None;
    }
    lower(rw, op, |g| {
        let plan = plan_of(g, t, &info)?;
        let packed = pack(g, t, &plan, last)?;
        let arrays = packed.arrays()?;
        let mut leaf = |g: &mut G<'_, '_, '_>, lc: &[ValueId], node: ValueId, st: Vec<ValueId>| {
            let dc = plan.to_dim(g, lc);
            let v = arrays.vals.load(g, node, false);
            let mut given = dc;
            given.push(v);
            given.extend(st);
            for (o, n) in old_args.iter().zip(&given) {
                g.rw.replace_all_uses(*o, *n);
            }
            let yielded: Vec<ValueId> = g.rw.module().op(tail).operands.iter().map(|u| u.value).collect();
            let anchor = g.anchor();
            for &o in &body[..body.len() - 1] {
                g.rw.move_before(o, anchor);
            }
            yielded
        };
        let out = walk(g, &plan, &arrays, inits.clone(), &mut leaf);
        packed.free(g);
        Some(out)
    })
}
