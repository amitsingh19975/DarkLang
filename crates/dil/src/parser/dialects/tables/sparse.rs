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
//! The storage is the one the encoding says ([`super::sparse_storage`]): positions, coordinates and values per level, for any rank, any map of dimensions to
//! levels (permutations, blocks with `floordiv`/`mod`) and the formats `dense`, `compressed`, `loose_compressed`, `singleton`, `structured[n, m]`, with
//! `nonunique` and `nonordered`. The ops that expose the storage (`assemble`, `disassemble`, `positions`, `coordinates`, `values`, `number_of_entries`,
//! `lvl`, `convert`, `reinterpret_map`, `foreach`) are evaluated on that storage, **when the tensor's contents are known where the program is lowered**: it comes
//! from constants (`arith.constant dense<…>`, `tensor.from_elements`) through these same ops. Their results are what the storage holds, exactly, including the
//! entries that are explicit zeros (a dense level stores its zeros, `assemble` of a zero value keeps it) and the order of the storage (the order `foreach`
//! visits).
//!
//! A sparse tensor itself is carried as the dense tensor of its shape (`bufferize` retypes `tensor<4x4xf32, #CSR>` to `tensor<4x4xf32>`), so a function
//! can take one, give one, loop with one and index it (`tensor.extract`), and a computation on it is a computation on the dense tensor: that is the
//! densify-compute-resparsify fallback, and it is the whole of what is done for a tensor whose contents are not known when lowering (a function parameter, the
//! result of a loop): `convert`, `reinterpret_map`, `load` between tensors of one shape are the identity there, and the ops that need its storage (`positions`,
//! `coordinates`, `values`, `number_of_entries`, `disassemble`, `foreach`) are left, which is `E184`. What is lost in that fallback is the storage itself: an
//! explicit zero is not told from an absent element.
//!
//! Known, not run: `new`, `out`, `print`, `push_back`, `sort`, `expand`, `compress`, `coordinates_buffer`, `crd_translate`, `extract_iteration_space`,
//! `extract_value`, `iterate`, `coiterate`, `reorder_coo`, `slice.*`, `storage_specifier.*`, and `unary`/`binary`/`reduce`/`select` (which live in the body
//! of a `linalg.generic` on tensors, which is not run).

use dark_lang_common::index::Index;
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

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
            value::ValueDef,
        },
        pass::{PassCx, PassResult},
        rewrite::{OpSpec, PatternSet, Rewriter, apply_patterns_once},
    },
};

use super::{
    Hooks,
    sparse_storage::{Encoding, Storage},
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
];

pub(super) fn hooks() -> Hooks {
    Hooks { parse: Some(parse), convert: Some(convert), lower: Some(("tensor", marker_patterns)), exec: None, lowered: LOWERED, types: None }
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
        "sparse_tensor.convert" | "sparse_tensor.reinterpret_map" | "sparse_tensor.values" => {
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
    if !LOWERED.contains(&name) && name != "sparse_tensor.concatenate" {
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
    if let Some(node) = cx.find(NodeKind::AttrValue) {
        let key = match name {
            "sparse_tensor.positions" | "sparse_tensor.coordinates" => Some("level"),
            "sparse_tensor.concatenate" => Some("dimension"),
            _ => None,
        };
        if let Some(key) = key {
            let a = cx.attr(node);
            cx.set_attr(key, a);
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
        | "sparse_tensor.assemble" | "sparse_tensor.concatenate" => written.last().copied().into_iter().collect(),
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

#[derive(Clone, Copy, Debug, PartialEq)]
enum Scalar {
    I(i64),
    F(f64),
}

struct State {
    /// The types the values had before the encodings were dropped.
    originals: HashMap<ValueId, TypeId>,
    /// The storage of the sparse tensors made here.
    sparse: Mutex<HashMap<ValueId, Storage<Scalar>>>,
}

fn encoding_of(ctx: &Context, module: &Module, ty: TypeId) -> Option<(Encoding, Vec<Option<i64>>, TypeId)> {
    let Type::Tensor { elem, dims, attrs } = ctx.get_type(ty.base())? else { return None };
    if !attrs.is_valid() {
        return None;
    }
    let AttrValue::Dialect { name, body, .. } = ctx.get_attr(*attrs)? else { return None };
    if module.get_ident(*name).trim_start_matches('#') != "sparse_tensor.encoding" {
        return None;
    }
    let AttrValue::List(items, _) = ctx.get_attr(*body)? else { return None };
    let AttrValue::Id(text, _) = items.first()? else { return None };
    let enc = Encoding::parse(module.get_ident(*text)).ok()?;
    Some((enc, dims.iter().map(|d| d.value().map(|n| n as i64)).collect(), *elem))
}

fn is_sparse_type(ctx: &Context, module: &Module, ty: TypeId) -> bool {
    encoding_of(ctx, module, ty).is_some()
}

/// The type with the encodings of the tensors in it dropped.
fn plain(ctx: &Context, module: &Module, ty: TypeId) -> TypeId {
    match ctx.get_type(ty.base()) {
        Some(Type::Tensor { elem, dims, attrs }) if attrs.is_valid() && is_sparse_type(ctx, module, ty) => {
            ctx.intern_type(Type::Tensor { elem: *elem, dims: dims.clone(), attrs: AttrId::INVALID })
        }
        Some(Type::Func(sig)) => {
            let mut sig = sig.clone();
            sig.inputs = sig.inputs.iter().map(|&t| plain(ctx, module, t)).collect();
            sig.outputs = sig.outputs.iter().map(|&t| plain(ctx, module, t)).collect();
            ctx.intern_type(Type::Func(sig))
        }
        _ => ty,
    }
}

fn mentions_sparse(ctx: &Context, module: &Module, ty: TypeId) -> bool {
    match ctx.get_type(ty.base()) {
        Some(Type::Func(sig)) => sig.inputs.iter().chain(&sig.outputs).any(|&t| mentions_sparse(ctx, module, t)),
        _ => is_sparse_type(ctx, module, ty),
    }
}

/// Lowers the `sparse_tensor` ops that run (see the module), after dropping the encodings from the types. Called by `bufferize` before it looks at the tensors.
pub fn run(cx: &mut PassCx<'_>, target: OpId) -> PassResult {
    let ctx_shared = cx.ctx_shared();
    let (originals, new_types, attr_edits) = {
        let (module, ctx) = (cx.module(), cx.ctx());
        let mut originals = HashMap::new();
        let mut new_types: HashMap<TypeId, TypeId> = HashMap::new();
        for (id, v) in module.values.iter() {
            if mentions_sparse(ctx, module, v.ty) {
                originals.insert(id, v.ty);
                new_types.insert(v.ty, plain(ctx, module, v.ty));
            }
        }
        for (_, region) in module.regions.iter() {
            for param in &region.params {
                if mentions_sparse(ctx, module, param.ty) {
                    new_types.insert(param.ty, plain(ctx, module, param.ty));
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
                attr_edits.push((f, ctx.intern_attr(AttrValue::Type(plain(ctx, module, *fty), *span))));
            }
        }
        (originals, new_types, attr_edits)
    };
    if !new_types.is_empty() {
        let mut editor = cx.edit()?;
        editor.retype_values(&mut |ty| new_types.get(&ty).copied().unwrap_or(ty));
        for (op, value) in attr_edits {
            editor.set_attr(&ctx_shared, op, "function_type", value);
        }
    }
    let state = Arc::new(State { originals, sparse: Mutex::new(HashMap::new()) });
    let mut set = PatternSet::new();
    patterns(&mut set, &state);
    apply_patterns_once(cx, target, set)?;
    // the constant tensors the ops took their contents from are not needed (and a constant tensor has no buffer form)
    let mut dead = PatternSet::new();
    dead.on("arith.constant").named("sparse-dead-constant").run(|rw, op| {
        let [r] = [*rw.results(op).first()?];
        let tensor = matches!(rw.ctx().get_type(rw.module().value(r).ty.base()), Some(Type::Tensor { .. }));
        if tensor && rw.m().is_unused(r) { rw.erase(op) } else { None }
    });
    apply_patterns_once(cx, target, dead)?;
    Ok(())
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

/// The static shape and the elements of a tensor whose contents are constants: `arith.constant dense<…>`, `tensor.from_elements` of constants.
fn known(rw: &Rewriter<'_, '_>, v: ValueId) -> Option<(Vec<i64>, Vec<Scalar>)> {
    let (module, ctx) = (rw.module(), rw.ctx());
    let ValueDef::OpResult { op } = module.value(v).def else { return None };
    let Some(Type::Tensor { dims, .. }) = ctx.get_type(module.value(v).ty.base()) else { return None };
    let shape: Vec<i64> = dims.iter().map(|d| d.value().map(|n| n as i64)).collect::<Option<_>>()?;
    let count: i64 = shape.iter().product();
    let m = rw.m();
    match module.get_string(module.op(op).name) {
        "arith.constant" => {
            let AttrValue::Dense { data, .. } = m.attr(op, "value")? else { return None };
            let mut out = Vec::new();
            match data {
                DenseData::Splat(one) => out = vec![scalar_of_attr(module, ctx, one)?; count as usize],
                DenseData::Packed { kind, .. } => {
                    for i in 0..count as u64 {
                        out.push(match kind {
                            crate::parser::ir::attr::ElemKind::Float => Scalar::F(unpack_float(ctx, data, i)?),
                            crate::parser::ir::attr::ElemKind::Int => Scalar::I(unpack_int(ctx, data, i)?),
                        });
                    }
                }
                DenseData::Floats(bits) => out = bits.iter().map(|&b| Scalar::F(f64::from_bits(b))).collect(),
                DenseData::Ints(v) => out = v.iter().map(|&n| Scalar::I(n as i64)).collect(),
                DenseData::Strings(_) => return None,
            }
            (out.len() as i64 == count).then_some((shape, out))
        }
        "tensor.from_elements" => {
            let mut out = Vec::new();
            for u in &module.op(op).operands {
                out.push(match m.const_value(u.value) {
                    Some(n) => Scalar::I(n.to_i64()?),
                    None => Scalar::F(m.const_float(u.value)?),
                });
            }
            (out.len() as i64 == count).then_some((shape, out))
        }
        _ => None,
    }
}

fn zero_of(float: bool) -> Scalar {
    if float { Scalar::F(0.0) } else { Scalar::I(0) }
}

fn is_float(rw: &Rewriter<'_, '_>, elem: TypeId) -> bool {
    matches!(rw.ctx().get_type(elem.base()), Some(Type::Float(_)))
}

/// The storage of a sparse tensor value: the one made here, or the packing of a tensor of known contents.
fn storage_of(state: &State, rw: &Rewriter<'_, '_>, v: ValueId) -> Option<Storage<Scalar>> {
    if let Some(s) = state.sparse.lock().ok()?.get(&v) {
        return Some(s.clone());
    }
    let original = *state.originals.get(&v).unwrap_or(&rw.module().value(v).ty);
    let (enc, _, elem) = encoding_of(rw.ctx(), rw.module(), original).or_else(|| {
        // a dense tensor: all its elements are stored
        let Type::Tensor { elem, dims, .. } = rw.ctx().get_type(original.base())? else { return None };
        Some((Encoding::dense(dims.len()), Vec::new(), *elem))
    })?;
    let (shape, elements) = known(rw, v)?;
    Storage::pack(&enc, &shape, &elements, &zero_of(is_float(rw, elem))).ok()
}

fn scalar_const(rw: &mut Rewriter<'_, '_>, anchor: OpId, s: Scalar, ty: TypeId) -> ValueId {
    let attr = match s {
        Scalar::I(n) => AttrValue::Int(rw.module().intern_int(i128::from(n)), TokenSpanIndex::INVALID),
        Scalar::F(f) => {
            let text = format!("{f}");
            let (whole, frac) = text.split_once('.').unwrap_or((&text, ""));
            let digits: rug::Integer = format!("{whole}{frac}").parse().unwrap_or_else(|_| rug::Integer::from(0));
            let real = dark_lang_common::value_store::Real::new(digits, rug::Integer::from(-(frac.len() as i64)), true);
            AttrValue::Real(rw.module().buf.value_store.intern_real(real), TokenSpanIndex::INVALID)
        }
    };
    let inner = rw.ctx().intern_attr(attr);
    let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID });
    rw.constant(anchor, typed, ty)
}

/// A tensor of known elements (at most as many as `bufferize` writes out) of type `ty`, static.
fn make_tensor(rw: &mut Rewriter<'_, '_>, anchor: OpId, elem: TypeId, elements: &[Scalar], ty: TypeId) -> Option<ValueId> {
    if elements.is_empty() || elements.len() > 256 {
        return None;
    }
    let values: Vec<ValueId> = elements.iter().map(|&s| scalar_const(rw, anchor, s, elem)).collect();
    let made = rw.create_before(anchor, OpSpec::new("tensor.from_elements").operands(&values).result(ty));
    Some(rw.results(made)[0])
}

fn tensor_type(rw: &Rewriter<'_, '_>, elem: TypeId, dims: &[i64]) -> TypeId {
    rw.ctx().intern_type(Type::Tensor { elem, dims: dims.iter().map(|&n| Dim::Fixed(n as u64)).collect(), attrs: AttrId::INVALID })
}

fn elements_of_type(rw: &Rewriter<'_, '_>, ty: TypeId) -> Option<(TypeId, Vec<Option<i64>>)> {
    match rw.ctx().get_type(ty.base())? {
        Type::Tensor { elem, dims, .. } => Some((*elem, dims.iter().map(|d| d.value().map(|n| n as i64)).collect())),
        Type::Memref { elem, dims, .. } => Some((*elem, dims.iter().map(|d| d.value().map(|n| n as i64)).collect())),
        _ => None,
    }
}

fn index_const(rw: &mut Rewriter<'_, '_>, anchor: OpId, n: i64) -> ValueId {
    let index = rw.ctx().intern_type(Type::Index);
    scalar_const(rw, anchor, Scalar::I(n), index)
}

/// A new memref of the result type of `op` holding `elements`.
fn make_buffer(rw: &mut Rewriter<'_, '_>, op: OpId, elem: TypeId, elements: &[Scalar]) -> Option<ValueId> {
    let result = *rw.results(op).first()?;
    let ty = rw.module().value(result).ty;
    let (_, dims) = elements_of_type(rw, ty)?;
    let mut alloca = OpSpec::new("memref.alloca").result(ty);
    if dims.first() == Some(&None) {
        let n = index_const(rw, op, elements.len() as i64);
        alloca = alloca.operand(n);
    } else if dims.first() != Some(&Some(elements.len() as i64)) {
        return None;
    }
    let made = rw.create_before(op, alloca);
    let buffer = rw.results(made)[0];
    for (i, &s) in elements.iter().enumerate() {
        let v = scalar_const(rw, op, s, elem);
        let at = index_const(rw, op, i as i64);
        rw.create_before(op, OpSpec::new("memref.store").operands(&[v, buffer, at]));
    }
    Some(buffer)
}

fn patterns(set: &mut PatternSet, state: &Arc<State>) {
    set.on("sparse_tensor.has_runtime_library").named("sparse-lower").run(|rw, op| {
        let i1 = rw.ctx().intern_type(Type::Integer(1));
        let inner = rw.ctx().intern_attr(AttrValue::Bool(false, TokenSpanIndex::INVALID));
        let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: i1, span: TokenSpanIndex::INVALID });
        let c = rw.constant(op, typed, i1);
        rw.replace(op, &[c])
    });
    for name in ["sparse_tensor.convert", "sparse_tensor.reinterpret_map", "sparse_tensor.load"] {
        let state = state.clone();
        set.on(name).named("sparse-lower").run(move |rw, op| convert_tensor(&state, rw, op));
    }
    {
        let state = state.clone();
        set.on("sparse_tensor.assemble").named("sparse-lower").run(move |rw, op| assemble(&state, rw, op));
    }
    {
        let state = state.clone();
        set.on("sparse_tensor.disassemble").named("sparse-lower").run(move |rw, op| disassemble(&state, rw, op));
    }
    for name in ["sparse_tensor.positions", "sparse_tensor.coordinates", "sparse_tensor.values"] {
        let state = state.clone();
        set.on(name).named("sparse-lower").run(move |rw, op| level_array(&state, rw, op));
    }
    {
        let state = state.clone();
        set.on("sparse_tensor.number_of_entries").named("sparse-lower").run(move |rw, op| {
            let [t] = rw.operands::<1>(op)?;
            let n = storage_of(&state, rw, t)?.entries();
            let c = index_const(rw, op, n as i64);
            rw.replace(op, &[c])
        });
    }
    {
        let state = state.clone();
        set.on("sparse_tensor.lvl").named("sparse-lower").run(move |rw, op| {
            let [t, i] = rw.operands::<2>(op)?;
            let l = rw.const_int(i)? as usize;
            let size = match state.sparse.lock().ok()?.get(&t) {
                Some(s) => *s.lvl_sizes().get(l)?,
                None => {
                    let original = *state.originals.get(&t).unwrap_or(&rw.module().value(t).ty);
                    let (enc, dims, _) = encoding_of(rw.ctx(), rw.module(), original)?;
                    let dims: Vec<i64> = dims.into_iter().collect::<Option<_>>()?;
                    *enc.level_sizes(&dims).get(l)?
                }
            };
            let c = index_const(rw, op, size);
            rw.replace(op, &[c])
        });
    }
    {
        let state = state.clone();
        set.on("sparse_tensor.foreach").named("sparse-lower").run(move |rw, op| foreach(&state, rw, op));
    }
}

fn convert_tensor(state: &State, rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let [src] = rw.operands::<1>(op)?;
    let result = *rw.results(op).first()?;
    let dest_ty = rw.module().value(result).ty;
    let original = *state.originals.get(&result)?;
    let (dest_enc, dims, elem) = match encoding_of(rw.ctx(), rw.module(), original) {
        Some(e) => e,
        None => {
            let (elem, dims) = elements_of_type(rw, original)?;
            let rank = dims.len();
            (Encoding::dense(rank), dims, elem)
        }
    };
    if let (Some(from), Some(to)) = (storage_of(state, rw, src), dims.iter().copied().collect::<Option<Vec<i64>>>()) {
        let zero = zero_of(is_float(rw, elem));
        // a dimension that was dynamic in the source and is known now: the source's own sizes
        if from.dim_sizes == to {
            let dest = from.convert(&dest_enc, &zero).ok()?;
            let dense = dest.to_dense(&zero).ok()?;
            let made = make_tensor(rw, op, elem, &dense, dest_ty)?;
            state.sparse.lock().ok()?.insert(made, dest);
            return rw.replace(op, &[made]);
        }
    }
    // not known: the dense tensor is the same value
    if rw.module().value(src).ty == dest_ty {
        return rw.replace(op, &[src]);
    }
    None
}

fn assemble(state: &State, rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let operands: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
    let (values, levels) = operands.split_last()?;
    let result = *rw.results(op).first()?;
    let dest_ty = rw.module().value(result).ty;
    let original = *state.originals.get(&result)?;
    let (enc, dims, elem) = encoding_of(rw.ctx(), rw.module(), original)?;
    let dims: Vec<i64> = dims.into_iter().collect::<Option<_>>()?;
    let mut arrays = Vec::new();
    for &l in levels {
        let (_, a) = known(rw, l)?;
        arrays.push(a.into_iter().map(|s| if let Scalar::I(n) = s { Some(n) } else { None }).collect::<Option<Vec<i64>>>()?);
    }
    let (_, vals) = known(rw, *values)?;
    let storage = Storage::assemble(&enc, &dims, arrays, vals).ok()?;
    let dense = storage.to_dense(&zero_of(is_float(rw, elem))).ok()?;
    let made = make_tensor(rw, op, elem, &dense, dest_ty)?;
    state.sparse.lock().ok()?.insert(made, storage);
    rw.replace(op, &[made])
}

fn level_array(state: &State, rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let [t] = rw.operands::<1>(op)?;
    let storage = storage_of(state, rw, t)?;
    let name = rw.module().get_string(rw.module().op(op).name).to_owned();
    let result = *rw.results(op).first()?;
    let (elem, _) = elements_of_type(rw, rw.module().value(result).ty)?;
    let elements: Vec<Scalar> = if name == "sparse_tensor.values" {
        storage.values.clone()
    } else {
        let level = rw.m().int_attr(op, "level")?.to_usize()?;
        let array = if name == "sparse_tensor.positions" { storage.positions.get(level)? } else { storage.coordinates.get(level)? };
        array.iter().map(|&n| Scalar::I(n)).collect()
    };
    if elements.is_empty() {
        return None;
    }
    let buffer = make_buffer(rw, op, elem, &elements)?;
    rw.replace(op, &[buffer])
}

fn disassemble(state: &State, rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let operands: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
    let storage = storage_of(state, rw, *operands.first()?)?;
    let n = operands.len().checked_sub(2)?;
    let arrays = storage.arrays();
    if arrays.len() != n {
        return None;
    }
    let results: Vec<ValueId> = rw.results(op).to_vec();
    let mut replacement = Vec::new();
    // the arrays, then the values, then their lengths
    for (i, array) in arrays.iter().enumerate() {
        let ty = rw.module().value(results[i]).ty;
        let (elem, dims) = elements_of_type(rw, ty)?;
        let elements: Vec<Scalar> = array.iter().map(|&n| Scalar::I(n)).collect();
        replacement.push(fill_tensor(rw, op, elem, &dims, &elements, ty)?);
    }
    let ty = rw.module().value(results[n]).ty;
    let (elem, dims) = elements_of_type(rw, ty)?;
    replacement.push(fill_tensor(rw, op, elem, &dims, &storage.values, ty)?);
    for array in &arrays {
        replacement.push(index_const(rw, op, array.len() as i64));
    }
    replacement.push(index_const(rw, op, storage.values.len() as i64));
    rw.replace(op, &replacement)
}

/// The out buffer of `disassemble`, with `elements` at its start (a tensor of any size that holds them; the rest is zero).
fn fill_tensor(rw: &mut Rewriter<'_, '_>, op: OpId, elem: TypeId, dims: &[Option<i64>], elements: &[Scalar], ty: TypeId) -> Option<ValueId> {
    let float = is_float(rw, elem);
    let len = match dims {
        [Some(n)] => *n as usize,
        [None] => elements.len(),
        _ => return None,
    };
    if len < elements.len() {
        return None;
    }
    let mut all = elements.to_vec();
    all.resize(len, zero_of(float));
    let fixed = tensor_type(rw, elem, &[len as i64]);
    let made = make_tensor(rw, op, elem, &all, fixed)?;
    if fixed == ty {
        return Some(made);
    }
    let cast = rw.create_before(op, OpSpec::new("tensor.cast").operand(made).result(ty));
    Some(rw.results(cast)[0])
}

/// `foreach` over the entries stored: a loop over the entries, whose coordinates and values are read from tensors of constants.
fn foreach(state: &State, rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let operands: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
    let storage = storage_of(state, rw, *operands.first()?)?;
    let inits: Vec<ValueId> = operands[1..].to_vec();
    let entries = storage.each_in_dimensions().ok()?;
    let rank = storage.dim_sizes.len();
    let original = *state.originals.get(operands.first()?).unwrap_or(&rw.module().value(operands[0]).ty);
    let (elem, _) = elements_of_type(rw, original)?;
    let index = rw.ctx().intern_type(Type::Index);
    let n = entries.len();
    if n == 0 || n > 256 {
        return None;
    }
    // one tensor of coordinates for each dimension, one of values
    let mut coords = Vec::new();
    for d in 0..rank {
        let col: Vec<Scalar> = entries.iter().map(|(c, _)| Scalar::I(c[d])).collect();
        let ty = tensor_type(rw, index, &[n as i64]);
        coords.push(make_tensor(rw, op, index, &col, ty)?);
    }
    let vals: Vec<Scalar> = entries.iter().map(|(_, v)| *v).collect();
    let vty = tensor_type(rw, elem, &[n as i64]);
    let values = make_tensor(rw, op, elem, &vals, vty)?;

    let result_types: Vec<TypeId> = rw.results(op).iter().map(|&r| rw.module().value(r).ty).collect();
    let (lb, ub, step) = (index_const(rw, op, 0), index_const(rw, op, n as i64), index_const(rw, op, 1));
    let mut all = vec![lb, ub, step];
    all.extend(&inits);
    let mut spec = OpSpec::new("scf.for").operands(&all);
    for &t in &result_types {
        spec = spec.result(t);
    }
    let for_op = rw.create_before(op, spec);
    let mut arg_types = vec![index];
    arg_types.extend(result_types.iter().copied());
    let (_, block) = rw.create_region(for_op, &arg_types);
    let new_args = rw.block_args(block);
    let iv = new_args[0];
    // what the body is given: the coordinates and the value of entry `iv`
    let mut given = Vec::new();
    for &c in &coords {
        let e = rw.create_at_end(block, OpSpec::new("tensor.extract").operands(&[c, iv]).result(index));
        given.push(rw.results(e)[0]);
    }
    let e = rw.create_at_end(block, OpSpec::new("tensor.extract").operands(&[values, iv]).result(elem));
    given.push(rw.results(e)[0]);
    given.extend(new_args.iter().skip(1).copied());
    // the body of the foreach: its block takes `rank` coordinates, the value, and the loop-carried values
    let old_region = *rw.module().op(op).regions.first()?;
    let old_block = *rw.blocks_of(old_region).first()?;
    let old_args = rw.block_args(old_block);
    if old_args.len() != given.len() {
        return None;
    }
    for (o, n) in old_args.iter().zip(&given) {
        rw.replace_all_uses(*o, *n);
    }
    let body: Vec<OpId> = rw.module().block_ops(old_block).collect();
    let tail = *body.last()?;
    let yielded: Vec<ValueId> = rw.module().op(tail).operands.iter().map(|u| u.value).collect();
    let end = rw.create_at_end(block, OpSpec::new("scf.yield").operands(&yielded));
    for &o in &body[..body.len() - 1] {
        rw.move_before(o, end)?;
    }
    let outs = rw.results(for_op).to_vec();
    rw.replace(op, &outs)
}
