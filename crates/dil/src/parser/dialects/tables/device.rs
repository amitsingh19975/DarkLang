//! `nvvm` and `rocdl`: the ids and barriers of a device, as the `gpu` dialect's. Inside a `gpu.launch` the VM (or a device) runs the kernel, and the ids a
//! kernel reads from NVIDIA's special registers (`nvvm.read.ptx.sreg.tid.x`, `ntid`, `ctaid`, `nctaid`, `laneid`, `warpsize`) or AMD's (`rocdl.workitem.id.x`,
//! `workgroup.id.x`, `wavefrontsize`) are `gpu.thread_id`, `gpu.block_dim`, `gpu.block_id`, `gpu.grid_dim`, converted to the `i32` they are; `nvvm.barrier`,
//! `rocdl.barrier`, `rocdl.s.barrier` and `rocdl.wave.barrier` are `gpu.barrier`. The instructions that name a chip's features (tensor cores, async copies, cluster
//! registers, the `envreg`s) are known, not run. A kernel has no JIT form, so these ops have no MLIR lowering of their own.
//!
//! ```text
//! %t = nvvm.read.ptx.sreg.tid.x : i32            %w = rocdl.workitem.id.x : i32            nvvm.barrier
//! ```

use crate::parser::{
    convert::dialect::{ConvertResult, OpConv},
    cst::{dialect::CstParserResult, node::NodeKind, parser::Parser},
    ir::{attr::AttrValue, flags::OpFlags, loc::TokenSpanIndex, types::Type},
    rewrite::{OpSpec, PatternSet},
};

use super::Hooks;
use crate::lexer::tokens::IrTokenKind::Colon;

/// (device op, `gpu` op, dimension)
const IDS: &[(&str, &str, &str)] = &[
    ("nvvm.read.ptx.sreg.tid.x", "gpu.thread_id", "x"),
    ("nvvm.read.ptx.sreg.tid.y", "gpu.thread_id", "y"),
    ("nvvm.read.ptx.sreg.tid.z", "gpu.thread_id", "z"),
    ("nvvm.read.ptx.sreg.ntid.x", "gpu.block_dim", "x"),
    ("nvvm.read.ptx.sreg.ntid.y", "gpu.block_dim", "y"),
    ("nvvm.read.ptx.sreg.ntid.z", "gpu.block_dim", "z"),
    ("nvvm.read.ptx.sreg.ctaid.x", "gpu.block_id", "x"),
    ("nvvm.read.ptx.sreg.ctaid.y", "gpu.block_id", "y"),
    ("nvvm.read.ptx.sreg.ctaid.z", "gpu.block_id", "z"),
    ("nvvm.read.ptx.sreg.nctaid.x", "gpu.grid_dim", "x"),
    ("nvvm.read.ptx.sreg.nctaid.y", "gpu.grid_dim", "y"),
    ("nvvm.read.ptx.sreg.nctaid.z", "gpu.grid_dim", "z"),
    ("rocdl.workitem.id.x", "gpu.thread_id", "x"),
    ("rocdl.workitem.id.y", "gpu.thread_id", "y"),
    ("rocdl.workitem.id.z", "gpu.thread_id", "z"),
    ("rocdl.workgroup.id.x", "gpu.block_id", "x"),
    ("rocdl.workgroup.id.y", "gpu.block_id", "y"),
    ("rocdl.workgroup.id.z", "gpu.block_id", "z"),
];

const BARRIERS: &[&str] = &["nvvm.barrier", "rocdl.barrier", "rocdl.s.barrier", "rocdl.wave.barrier"];
/// A constant: the lanes of a warp (32) or of a wave (64).
const LANES: &[(&str, i64)] = &[("nvvm.read.ptx.sreg.warpsize", 32), ("rocdl.wavefrontsize", 64)];

pub(super) fn nvvm() -> Hooks {
    Hooks { parse: Some(parse), convert: Some(convert), lower: Some(("gpu", patterns)), exec: None, lowered: NVVM_LOWERED, types: None }
}

pub(super) fn rocdl() -> Hooks {
    Hooks { parse: Some(parse), convert: Some(convert), lower: Some(("gpu", patterns)), exec: None, lowered: ROCDL_LOWERED, types: None }
}

const NVVM_LOWERED: &[&str] = &[
    "nvvm.read.ptx.sreg.tid.x", "nvvm.read.ptx.sreg.tid.y", "nvvm.read.ptx.sreg.tid.z", "nvvm.read.ptx.sreg.ntid.x", "nvvm.read.ptx.sreg.ntid.y",
    "nvvm.read.ptx.sreg.ntid.z", "nvvm.read.ptx.sreg.ctaid.x", "nvvm.read.ptx.sreg.ctaid.y", "nvvm.read.ptx.sreg.ctaid.z", "nvvm.read.ptx.sreg.nctaid.x",
    "nvvm.read.ptx.sreg.nctaid.y", "nvvm.read.ptx.sreg.nctaid.z", "nvvm.read.ptx.sreg.warpsize", "nvvm.read.ptx.sreg.laneid", "nvvm.barrier",
];
const ROCDL_LOWERED: &[&str] = &[
    "rocdl.workitem.id.x", "rocdl.workitem.id.y", "rocdl.workitem.id.z", "rocdl.workgroup.id.x", "rocdl.workgroup.id.y", "rocdl.workgroup.id.z",
    "rocdl.wavefrontsize", "rocdl.barrier", "rocdl.s.barrier", "rocdl.wave.barrier",
];

fn ours(name: &str) -> bool {
    IDS.iter().any(|(n, _, _)| *n == name) || BARRIERS.contains(&name) || LANES.iter().any(|(n, _)| *n == name) || name == "nvvm.read.ptx.sreg.laneid"
}

fn parse(p: &mut Parser, name: &str) -> CstParserResult {
    if !ours(name) {
        return CstParserResult::Skip;
    }
    p.opt_attr_dict();
    if p.at(Colon) {
        p.colon_type();
    }
    CstParserResult::Success
}

fn convert(cx: &mut OpConv<'_, '_>, name: &str) -> ConvertResult {
    if !ours(name) {
        return ConvertResult::Skip;
    }
    if let Some(dict) = cx.find(NodeKind::AttrDict) {
        cx.attrs_from(dict);
    }
    if BARRIERS.contains(&name) {
        cx.results(&[]);
        return ConvertResult::Success;
    }
    let i32t = cx.intern_type(Type::Integer(32));
    // `: i32`, or the `i64` an AMD id may be written as
    let ty = cx.colon_type().unwrap_or(i32t);
    cx.results(&[ty]);
    cx.add_flags(OpFlags::PURE);
    ConvertResult::Success
}

fn patterns(set: &mut PatternSet) {
    for &(name, gpu, dim) in IDS {
        set.on(name).named("device-ids-are-gpu-ids").run(move |rw, op| {
            let ty = rw.module().value(*rw.results(op).first()?).ty;
            let index = rw.ctx().intern_type(Type::Index);
            let text = rw.module().intern_string(dim);
            let d = rw.ctx().intern_attr(AttrValue::Str(text, TokenSpanIndex::INVALID));
            let id = rw.create_before(op, OpSpec::new(gpu).result(index).attr("dim", d));
            let id = rw.results(id)[0];
            rw.replace_with(op, OpSpec::new("arith.index_cast").operand(id).result(ty))
        });
    }
    for &(name, lanes) in LANES {
        set.on(name).named("device-ids-are-gpu-ids").run(move |rw, op| {
            let ty = rw.module().value(*rw.results(op).first()?).ty;
            let id = rw.module().intern_int(i128::from(lanes));
            let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
            let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty, span: TokenSpanIndex::INVALID });
            rw.replace_with(op, OpSpec::new("arith.constant").result(ty).attr("value", typed))
        });
    }
    // the lane of a thread: its linear id in the block, modulo the warp
    set.on("nvvm.read.ptx.sreg.laneid").named("device-ids-are-gpu-ids").run(|rw, op| {
        let ty = rw.module().value(*rw.results(op).first()?).ty;
        let index = rw.ctx().intern_type(Type::Index);
        let dim = |rw: &mut crate::parser::rewrite::Rewriter<'_, '_>, gpu: &'static str, d: &str| {
            let text = rw.module().intern_string(d);
            let a = rw.ctx().intern_attr(AttrValue::Str(text, TokenSpanIndex::INVALID));
            let made = rw.create_before(op, OpSpec::new(gpu).result(index).attr("dim", a));
            rw.results(made)[0]
        };
        let int = |rw: &mut crate::parser::rewrite::Rewriter<'_, '_>, n: i64| {
            let id = rw.module().intern_int(i128::from(n));
            let inner = rw.ctx().intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
            let typed = rw.ctx().intern_attr(AttrValue::Typed { value: inner, ty: index, span: TokenSpanIndex::INVALID });
            rw.constant(op, typed, index)
        };
        let bin = |rw: &mut crate::parser::rewrite::Rewriter<'_, '_>, name: &'static str, a, b| {
            let made = rw.create_before(op, OpSpec::new(name).operands(&[a, b]).result(index));
            rw.results(made)[0]
        };
        let (tx, ty_, tz) = (dim(rw, "gpu.thread_id", "x"), dim(rw, "gpu.thread_id", "y"), dim(rw, "gpu.thread_id", "z"));
        let (bx, by) = (dim(rw, "gpu.block_dim", "x"), dim(rw, "gpu.block_dim", "y"));
        let row = bin(rw, "arith.muli", tz, by);
        let row = bin(rw, "arith.addi", row, ty_);
        let plane = bin(rw, "arith.muli", row, bx);
        let linear = bin(rw, "arith.addi", plane, tx);
        let warp = int(rw, 32);
        let lane = bin(rw, "arith.remui", linear, warp);
        rw.replace_with(op, OpSpec::new("arith.index_cast").operand(lane).result(ty))
    });
    for &name in BARRIERS {
        set.on(name).named("device-barriers-are-gpu-barriers").run(|rw, op| rw.replace_with(op, OpSpec::new("gpu.barrier")));
    }
}
