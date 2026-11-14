//! `bufferization` on what the VM has: `alloc_tensor(%sizes)` is `tensor.empty`, `clone` is an allocation and a copy, `dealloc_tensor` is nothing
//! (tensors are values here), and `materialize_in_destination` of buffers is a copy. `to_tensor`, `to_buffer`, `dealloc` and the `copy` form of
//! `alloc_tensor` are the boundary of MLIR's one-shot bufferization, which `bufferize` replaces here: they are known but not lowered.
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
            flags::OpFlags,
            ids::{OpId, ValueId},
            types::{Dim, Type},
        },
        rewrite::{OpSpec, PatternSet, Rewriter},
    },
};

use super::Hooks;

pub(super) fn hooks() -> Hooks {
    Hooks { parse: Some(parse), convert: Some(convert), lower: Some(("memref", patterns)),
        exec: None,
        lowered: &["bufferization.clone", "bufferization.dealloc_tensor", "bufferization.materialize_in_destination", "bufferization.to_tensor", "bufferization.to_buffer"],
        types: None,
    }
}

fn parse(p: &mut Parser, name: &str) -> CstParserResult {
    match name {
        "bufferization.alloc_tensor" => {
            p.operands_in(LParen, RParen);
            p.opt_attr_dict();
            p.colon_type();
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
            cx.results(&[ty]);
            // a tensor with only a shape is `tensor.empty`
            cx.rename("tensor.empty");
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
