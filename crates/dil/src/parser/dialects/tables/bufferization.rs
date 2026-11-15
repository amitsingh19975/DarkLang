//! `bufferization` on what the VM has: `alloc_tensor(%sizes)` is `tensor.empty`, `clone` is an allocation and a copy, `dealloc_tensor` is nothing
//! (tensors are values here), and `materialize_in_destination` of buffers is a copy. `to_tensor` and `to_buffer` are the boundary of MLIR's one-shot
//! bufferization, which `bufferize` replaces here. `alloc_tensor(%sizes) copy(%t) size_hint = %h` is the tensor `%t` (a tensor is a value; the size hint is
//! only a hint), and the `restrict` and `writable` words of `to_tensor`, `to_buffer` and `materialize_in_destination` are kept as attributes and say nothing a
//! single run can see. `dealloc (%m0, %m1 : T0, T1) if (%c0, %c1) retain (%r : T)` frees each memref whose condition holds, unless it is the same buffer as a
//! retained one (or as an earlier freed one), and gives for each retained memref whether one of the memrefs it aliases was owned (`updatedConditions`).
//!
//! ```text
//! %t = bufferization.alloc_tensor(%n) : tensor<?xf32>
//! %c = bufferization.clone %m : memref<4xf32> to memref<4xf32>
//! bufferization.dealloc_tensor %t : tensor<4xf32>
//! bufferization.materialize_in_destination %a in %b : (memref<4xf32>, memref<4xf32>) -> ()
//! ```

use crate::{
    lexer::tokens::IrTokenKind::*,
    parser::{
        convert::dialect::{ConvertResult, OpConv},
        cst::{dialect::CstParserResult, node::NodeKind, parser::Parser},
        ir::{
            attr::AttrValue,
            flags::OpFlags,
            ids::{AttrId, OpId, TypeId, ValueId},
            loc::TokenSpanIndex,
            types::{Dim, Type},
        },
        rewrite::{OpSpec, PatternSet, Rewriter},
    },
};

use super::Hooks;

pub(super) fn hooks() -> Hooks {
    Hooks { parse: Some(parse), convert: Some(convert), lower: Some(("scf", patterns)),
        exec: None,
        lowered: &["bufferization.clone", "bufferization.dealloc_tensor", "bufferization.materialize_in_destination", "bufferization.to_tensor", "bufferization.to_buffer", "bufferization.dealloc", "bufferization.alloc_tensor"],
        types: None,
    }
}

fn parse(p: &mut Parser, name: &str) -> CstParserResult {
    match name {
        "bufferization.alloc_tensor" => {
            p.operands_in(LParen, RParen);
            // `copy(%t)` and `size_hint = %h`, in any order
            loop {
                if p.at(Identifier) && p.cur_text() == "copy" {
                    p.bump_any();
                    let m = p.start();
                    p.bump(LParen);
                    p.value_use();
                    p.expect(RParen);
                    m.complete(p, NodeKind::Field);
                } else if p.at(Identifier) && p.cur_text() == "size_hint" {
                    p.bump_any();
                    p.expect(Eq);
                    let m = p.start();
                    p.value_use();
                    m.complete(p, NodeKind::ParamList);
                } else {
                    break;
                }
            }
            p.opt_attr_dict();
            p.colon_type();
        }
        // `(%m0, %m1 : T0, T1) if (%c0, %c1) retain (%r : T)`, each part optional
        "bufferization.dealloc" => {
            if p.at(LParen) {
                let m = p.start();
                p.bump(LParen);
                p.operands();
                if p.at(Colon) {
                    p.colon_types();
                }
                p.expect(RParen);
                m.complete(p, NodeKind::Field);
                p.opt_keyword("if");
                p.operands_in(LParen, RParen);
            }
            if p.opt_keyword("retain") {
                let m = p.start();
                p.bump(LParen);
                p.operands();
                if p.at(Colon) {
                    p.colon_types();
                }
                p.expect(RParen);
                m.complete(p, NodeKind::ParamList);
            }
            p.opt_attr_dict();
        }
        "bufferization.clone" => {
            p.value_use();
            p.opt_attr_dict();
            cast_sign(p);
        }
        "bufferization.dealloc_tensor" => {
            p.value_use();
            p.opt_attr_dict();
            p.colon_type();
        }
        "bufferization.to_tensor" | "bufferization.to_buffer" => {
            p.value_use();
            p.opt_keyword("restrict");
            p.opt_keyword("writable");
            p.opt_attr_dict();
            cast_sign(p);
        }
        "bufferization.materialize_in_destination" => {
            p.value_use();
            p.expect_kw("in");
            p.opt_keyword("restrict");
            p.opt_keyword("writable");
            p.value_use();
            p.opt_attr_dict();
            p.colon_type();
        }
        _ => return CstParserResult::Skip,
    }
    CstParserResult::Success
}

/// `: S to D`
fn cast_sign(p: &mut Parser) {
    let m = p.start();
    if p.expect(Colon) {
        p.ty();
        p.expect_kw("to");
        p.ty();
    }
    m.complete(p, NodeKind::CastTypeSig);
}

fn convert(cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
    let index = cx.intern_type(Type::Index);
    match name {
        "bufferization.alloc_tensor" => {
            let tys = cx.colon_types();
            let Some(&ty) = tys.first() else { return ConvertResult::Success };
            if let Some(list) = cx.find(NodeKind::OperandList) {
                cx.operands(list, Some(index));
            }
            let copy = cx.find(NodeKind::Field).and_then(|f| cx.find_in(f, NodeKind::ValueUse));
            let hint = cx.find(NodeKind::ParamList).and_then(|f| cx.find_in(f, NodeKind::ValueUse));
            if let Some(u) = copy {
                cx.operand(u, Some(ty));
            }
            if let Some(u) = hint {
                cx.operand(u, Some(index));
            }
            cx.results(&[ty]);
            if copy.is_none() && hint.is_none() {
                // a tensor with only a shape is `tensor.empty`
                cx.rename("tensor.empty");
            } else {
                // which of the operands are the sizes and the copy
                let n = cx.find(NodeKind::OperandList).map_or(0, |l| cx.children(l).into_iter().filter(|&c| cx.kind(c) == NodeKind::ValueUse).count());
                let id = cx.int_id(n as i128);
                let v = cx.intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
                cx.set_attr("sizes", v);
                let id = cx.int_id(i128::from(copy.is_some()));
                let v = cx.intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
                cx.set_attr("has_copy", v);
            }
        }
        "bufferization.dealloc" => {
            let group = |cx: &mut OpConv<'_, '_>, node: Option<crate::parser::cst::NodeId>| -> usize {
                let Some(node) = node else { return 0 };
                let uses: Vec<_> = cx.children(node).into_iter().filter(|&c| cx.kind(c) == NodeKind::OperandList).flat_map(|l| cx.children(l)).filter(|&c| cx.kind(c) == NodeKind::ValueUse).collect();
                let types: Vec<TypeId> = match cx.find_in(node, NodeKind::TypeSign).and_then(|t| cx.find_in(t, NodeKind::ExprList)) {
                    Some(list) => cx.types(list),
                    None => Vec::new(),
                };
                let n = uses.len();
                for (i, u) in uses.into_iter().enumerate() {
                    cx.operand(u, types.get(i).copied());
                }
                n
            };
            let i1 = cx.intern_type(Type::Integer(1));
            let memrefs = cx.find(NodeKind::Field);
            let m = group(cx, memrefs);
            // the conditions are a list of their own, directly under the op
            if let Some(list) = cx.find(NodeKind::OperandList) {
                cx.operands(list, Some(i1));
            }
            let retained = cx.find(NodeKind::ParamList);
            let r = group(cx, retained);
            let id = cx.int_id(m as i128);
            let v = cx.intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
            cx.set_attr("memrefs", v);
            cx.results(&vec![i1; r]);
        }
        "bufferization.to_tensor" | "bufferization.to_buffer" | "bufferization.clone" => {
            let Some(sign) = cx.find(NodeKind::CastTypeSig) else { return ConvertResult::Success };
            let tys: Vec<_> = cx.children(sign).into_iter().map(|n| cx.ty(n)).collect();
            let [src, dst] = tys.as_slice() else { return ConvertResult::Success };
            if let Some(u) = cx.find(NodeKind::ValueUse) {
                cx.operand(u, Some(*src));
            }
            cx.results(&[*dst]);
        }
        "bufferization.dealloc_tensor" => {
            let ty = cx.colon_type();
            if let Some(u) = cx.find(NodeKind::ValueUse) {
                cx.operand(u, ty);
            }
            cx.results(&[]);
        }
        "bufferization.materialize_in_destination" => {
            // `: (source, dest) -> result`
            let sig = cx.colon_type().and_then(|t| cx.type_of(t));
            let (inputs, outputs) = match sig {
                Some(Type::Func(sig)) => (sig.inputs.to_vec(), sig.outputs.to_vec()),
                _ => return ConvertResult::Success,
            };
            let uses = cx.find_all(NodeKind::ValueUse);
            for (i, u) in uses.into_iter().enumerate() {
                cx.operand(u, inputs.get(i).copied());
            }
            cx.results(&outputs);
        }
        _ => return ConvertResult::Skip,
    }
    cx.add_flags(OpFlags::empty());
    ConvertResult::Success
}

fn patterns(set: &mut PatternSet) {
    set.on("bufferization.dealloc_tensor").named("dealloc-tensor-is-nothing").run(|rw, op| rw.erase(op));
    set.on("bufferization.dealloc").named("dealloc-is-conditional-frees").run(dealloc);
    set.on("bufferization.clone").named("clone-is-alloc-copy").run(|rw, op| {
        let [src] = rw.operands::<1>(op)?;
        let ty = rw.module().value(src).ty;
        let Some(Type::Memref { dims, .. }) = rw.ctx().get_type(ty.base()).cloned() else { return None };
        let index = rw.ctx().intern_type(Type::Index);
        let mut sizes: Vec<ValueId> = Vec::new();
        for (i, d) in dims.iter().enumerate() {
            if !matches!(d, Dim::Fixed(_)) {
                let id = rw.module().intern_int(i as i128);
                let inner = rw.ctx().intern_attr(crate::parser::ir::attr::AttrValue::Int(id, crate::parser::ir::loc::TokenSpanIndex::INVALID));
                let typed = rw.ctx().intern_attr(crate::parser::ir::attr::AttrValue::Typed { value: inner, ty: index, span: crate::parser::ir::loc::TokenSpanIndex::INVALID });
                let at = rw.constant(op, typed, index);
                let dim = rw.create_before(op, OpSpec::new("memref.dim").operands(&[src, at]).result(index));
                sizes.push(rw.results(dim)[0]);
            }
        }
        let out = rw.module().value(rw.results(op)[0]).ty;
        let made = rw.create_before(op, OpSpec::new("memref.alloc").operands(&sizes).result(out));
        let dst = rw.results(made)[0];
        rw.create_before(op, OpSpec::new("memref.copy").operands(&[src, dst]));
        rw.replace(op, &[dst])
    });
    set.on("bufferization.materialize_in_destination").named("materialize-is-copy").run(|rw: &mut Rewriter, op: OpId| {
        let [src, dst] = rw.operands::<2>(op)?;
        if !matches!(rw.ctx().get_type(rw.module().value(src).ty.base()), Some(Type::Memref { .. })) {
            return None;
        }
        rw.replace_with(op, OpSpec::new("memref.copy").operands(&[src, dst]))
    });
}

/// `bufferization.to_tensor %m : memref<…> to tensor<…>`, before the tensors are buffers: the tensor is the memref's elements as they are now, read by a
/// `tensor.generate` (a tensor is a value, so what is read is a snapshot).
pub fn lowering() -> PatternSet {
    let mut set = PatternSet::new();
    // a tensor is a value: the copy of one is the tensor
    set.on("bufferization.alloc_tensor").named("alloc-tensor-copy-is-the-tensor").run(|rw, op| {
        let n = usize::try_from(rw.m().int_attr(op, "sizes")?.to_i64()?).ok()?;
        if rw.m().int_attr(op, "has_copy")?.to_i64()? == 0 {
            return None;
        }
        let copy = rw.module().op(op).operands.get(n)?.value;
        let out = rw.results(op)[0];
        let (from, to) = (rw.module().value(copy).ty, rw.module().value(out).ty);
        if from == to {
            return rw.replace(op, &[copy]);
        }
        rw.replace_with(op, OpSpec::new("tensor.cast").operand(copy).result(to))
    });
    set.on("bufferization.to_tensor").named("to-tensor-is-a-snapshot").run(|rw, op| {
        let [buffer] = rw.operands::<1>(op)?;
        let result = *rw.results(op).first()?;
        let result_ty = rw.module().value(result).ty;
        let Some(Type::Memref { elem, dims, .. }) = rw.ctx().get_type(rw.module().value(buffer).ty.base()).cloned() else { return None };
        let index = rw.ctx().intern_type(Type::Index);
        let mut sizes: Vec<ValueId> = Vec::new();
        for (d, dim) in dims.iter().enumerate() {
            if !matches!(dim, Dim::Fixed(_)) {
                let id = rw.module().intern_int(d as i128);
                let inner = rw.ctx().intern_attr(crate::parser::ir::attr::AttrValue::Int(id, crate::parser::ir::loc::TokenSpanIndex::INVALID));
                let typed = rw.ctx().intern_attr(crate::parser::ir::attr::AttrValue::Typed { value: inner, ty: index, span: crate::parser::ir::loc::TokenSpanIndex::INVALID });
                let at = rw.constant(op, typed, index);
                let made = rw.create_before(op, OpSpec::new("memref.dim").operands(&[buffer, at]).result(index));
                sizes.push(rw.results(made)[0]);
            }
        }
        let each = rw.create_before(op, OpSpec::new("tensor.generate").operands(&sizes).result(result_ty));
        let (_, block) = rw.create_region(each, &vec![index; dims.len()]);
        let ivs: Vec<ValueId> = rw.block_args(block).to_vec();
        let mut args = vec![buffer];
        args.extend(ivs);
        let load = rw.create_at_end(block, OpSpec::new("memref.load").operands(&args).result(elem));
        let value = rw.results(load)[0];
        rw.create_at_end(block, OpSpec::new("tensor.yield").operand(value));
        let made = rw.results(each)[0];
        rw.replace(op, &[made])
    });
    set
}

fn int_const(rw: &mut Rewriter<'_, '_>, at: OpId, ty: TypeId, value: i128) -> ValueId {
    let id = rw.module().intern_int(value);
    let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
    let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID });
    rw.constant(at, typed, ty)
}

fn binary(rw: &mut Rewriter<'_, '_>, at: OpId, name: &'static str, a: ValueId, b: ValueId, ty: TypeId) -> ValueId {
    let made = rw.create_before(at, OpSpec::new(name).operands(&[a, b]).result(ty));
    rw.results(made)[0]
}

fn dealloc(rw: &mut Rewriter<'_, '_>, op: OpId) -> Option<()> {
    let operands: Vec<ValueId> = rw.module().op(op).operands.iter().map(|u| u.value).collect();
    let retained_n = rw.results(op).len();
    let m = match rw.m().int_attr(op, "memrefs") {
        Some(n) => usize::try_from(n.to_i64()?).ok()?,
        None => operands.len().checked_sub(retained_n)? / 2,
    };
    if operands.len() != 2 * m + retained_n {
        return None;
    }
    let (memrefs, rest) = operands.split_at(m);
    let (conds, retained) = rest.split_at(m);
    let i1 = rw.ctx().intern_type(Type::Integer(1));
    let index = rw.ctx().intern_type(Type::Index);
    let pointer = |rw: &mut Rewriter<'_, '_>, v: ValueId| {
        let made = rw.create_before(op, OpSpec::new("memref.extract_aligned_pointer_as_index").operand(v).result(index));
        rw.results(made)[0]
    };
    let eq = rw.module().intern_string("eq");
    let ne = rw.module().intern_string("ne");
    let eq: AttrId = rw.ctx().intern_attr(AttrValue::Str(eq, TokenSpanIndex::INVALID));
    let ne: AttrId = rw.ctx().intern_attr(AttrValue::Str(ne, TokenSpanIndex::INVALID));
    let ptrs: Vec<ValueId> = memrefs.iter().map(|&v| pointer(rw, v)).collect();
    let rptrs: Vec<ValueId> = retained.iter().map(|&v| pointer(rw, v)).collect();
    let cmp = |rw: &mut Rewriter<'_, '_>, p: AttrId, a: ValueId, b: ValueId| {
        let made = rw.create_before(op, OpSpec::new("arith.cmpi").operands(&[a, b]).result(i1).attr("predicate", p));
        rw.results(made)[0]
    };
    // each memref is freed when its condition holds and it is not a retained buffer nor an earlier memref
    for i in 0..m {
        let mut free = conds[i];
        for &r in &rptrs {
            let different = cmp(rw, ne, ptrs[i], r);
            free = binary(rw, op, "arith.andi", free, different, i1);
        }
        for j in 0..i {
            let different = cmp(rw, ne, ptrs[i], ptrs[j]);
            free = binary(rw, op, "arith.andi", free, different, i1);
        }
        // there is no `scf.if`: a loop of one pass when the condition holds, of none when it does not
        let i64t = rw.ctx().intern_type(Type::Integer(64));
        let wide = rw.create_before(op, OpSpec::new("arith.extui").operand(free).result(i64t));
        let wide = rw.results(wide)[0];
        let once = rw.create_before(op, OpSpec::new("arith.index_cast").operand(wide).result(index));
        let once = rw.results(once)[0];
        let (zero, one) = (int_const(rw, op, index, 0), int_const(rw, op, index, 1));
        let branch = rw.create_before(op, OpSpec::new("scf.for").operands(&[zero, once, one]));
        let (_, body) = rw.create_region(branch, &[index]);
        rw.create_at_end(body, OpSpec::new("memref.dealloc").operand(memrefs[i]));
        rw.create_at_end(body, OpSpec::new("scf.yield"));
    }
    // a retained memref is owned when the condition of a memref that is the same buffer holds
    let mut updated: Vec<ValueId> = Vec::new();
    for &r in &rptrs {
        let mut owned = int_const(rw, op, i1, 0);
        for i in 0..m {
            let same = cmp(rw, eq, ptrs[i], r);
            let held = binary(rw, op, "arith.andi", conds[i], same, i1);
            owned = binary(rw, op, "arith.ori", owned, held, i1);
        }
        updated.push(owned);
    }
    rw.replace(op, &updated)
}
