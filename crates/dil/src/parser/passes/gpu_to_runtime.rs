//! Lowering pass (`gpu-to-runtime`) that converts `gpu.*` DIL ops into calls to the
//! stdlib AOT/JIT GPU runtime hooks (`@__dark_gpu_*` in `std.gpu.rt`) plus outlined host
//! CPU fallback functions (`@__dark_gpu_cpu_k<N>`) and static `KernelArtifact` descriptors.
//!
//! Runs right before MLIR/LLVM lowering so GPU programs compile and run natively via AOT
//! (`dark <file> -o <exe>`) and ORC JIT, even on platforms where LLVM cannot emit GPU bitcode
//! directly (such as Apple Silicon / Metal AIR).

use ahash::AHashMap;
use dark_lang_common::index::Index;
use smallvec::SmallVec;

use crate::parser::ir::attr::AttrValue;
use crate::parser::ir::context::Context;
use crate::parser::ir::ids::{AttrId, BlockId, OpId, RegionId, TypeId, ValueId};
use crate::parser::ir::loc::TokenSpanIndex;
use crate::parser::ir::module::Module;
use crate::parser::ir::op::RegionKind;
use crate::parser::ir::types::{Dim, Field, StructLayout, Type, TypeSig};
use crate::parser::ir::value::ValueDef;
use crate::parser::pass::{Editor, Pass, PassCx, PassResult, Place};

/// Lowers `gpu.*` DIL ops to stdlib AOT/JIT runtime hook calls (`@__dark_gpu_*`) and
/// outlined host CPU fallback functions.
#[derive(Default)]
pub struct GpuToRuntimePass;

impl Pass for GpuToRuntimePass {
    fn name(&self) -> &'static str {
        "gpu-to-runtime"
    }

    fn run(&mut self, cx: &mut PassCx<'_>, _target: OpId) -> PassResult {
        if !module_has_gpu_ops(cx.module()) {
            return Ok(());
        }
        let ctx = cx.ctx;
        let mut ed = cx.edit()?;
        run_gpu_to_runtime(&mut ed, ctx);
        Ok(())
    }
}

/// Checks if the module contains any `gpu.*` op.
fn module_has_gpu_ops(module: &Module) -> bool {
    module.ops.iter().any(|(_, d)| {
        d.parent.is_valid() && module.get_string(d.name).starts_with("gpu.")
    })
}

fn func_has_gpu_ops(module: &Module, func_op: OpId) -> bool {
    let mut stack: Vec<OpId> = Vec::new();
    for &reg in &module.op(func_op).regions {
        for &blk in &module.region(reg).blocks {
            stack.extend(module.block_ops(blk));
        }
    }
    while let Some(op) = stack.pop() {
        let d = module.op(op);
        if module.get_string(d.name).starts_with("gpu.") {
            return true;
        }
        for &reg in &d.regions {
            for &blk in &module.region(reg).blocks {
                stack.extend(module.block_ops(blk));
            }
        }
    }
    false
}

fn is_defined_inside(module: &Module, v: ValueId, ancestor: OpId) -> bool {
    let mut blk = match module.value(v).def {
        ValueDef::OpResult { op } => module.op(op).parent,
        ValueDef::BlockArg { block, .. } => block,
        _ => return false,
    };
    while blk.is_valid() {
        let reg = module.block(blk).parent;
        if !reg.is_valid() {
            break;
        }
        let owner = module.region(reg).parent;
        if owner == ancestor {
            return true;
        }
        if !owner.is_valid() {
            break;
        }
        blk = module.op(owner).parent;
    }
    false
}

fn string_attr(ctx: &Context, module: &Module, op: OpId, key: &str) -> Option<String> {
    let k = module.attr_key(key);
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(op).attrs)? else {
        return None;
    };
    let (_, av) = items.iter().find(|(ak, _)| *ak == k)?;
    match ctx.get_attr(*av)? {
        AttrValue::Str(sid, _) => Some(module.get_string(*sid).to_owned()),
        AttrValue::SymbolRef(parts, _) => parts.last().map(|id| module.get_ident(*id).to_owned()),
        _ => None,
    }
}

fn device_prop_code(name: &str) -> i32 {
    match name {
        "backend" => 0,
        "kind" => 1,
        "unified_memory" => 2,
        "total_memory" => 3,
        "max_threads_per_block" => 4,
        "max_block_dim_x" => 5,
        "max_block_dim_y" => 6,
        "max_block_dim_z" => 7,
        "max_grid_dim_x" => 8,
        "max_grid_dim_y" => 9,
        "max_grid_dim_z" => 10,
        "shared_mem_per_block" => 11,
        "subgroup_size" => 12,
        "compute_units" => 13,
        "has_f16" => 14,
        "has_f64" => 15,
        "has_mma" => 16,
        _ => -1,
    }
}

fn target_kind_code(name: Option<&str>) -> i8 {
    match name {
        Some("cpu") => 1,
        Some("apple") => 2,
        Some("nvidia") => 3,
        Some("amd") => 4,
        Some("khronos") | Some("webgpu") => 5,
        _ => 0,
    }
}

fn emit_int_const_at(
    ed: &mut Editor<'_>,
    ctx: &Context,
    place: Place,
    ty: TypeId,
    val: i128,
) -> ValueId {
    let id = ed.module().intern_int(val);
    let raw = ctx.intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
    let typed = ctx.intern_attr(AttrValue::Typed {
        value: raw,
        ty,
        span: TokenSpanIndex::INVALID,
    });
    let op = ed.create_op_at(ctx, place, "arith.constant", &[], &[ty], &[("value", typed)], &[]);
    ed.module().op(op).results[0].0
}

fn emit_index_const_before(ed: &mut Editor<'_>, ctx: &Context, before: OpId, val: i64) -> ValueId {
    let idx_ty = ctx.intern_type(Type::Index);
    emit_int_const_at(ed, ctx, Place::Before(before), idx_ty, i128::from(val))
}

fn emit_index_const_end(ed: &mut Editor<'_>, ctx: &Context, blk: BlockId, val: i64) -> ValueId {
    let idx_ty = ctx.intern_type(Type::Index);
    emit_int_const_at(ed, ctx, Place::End(blk), idx_ty, i128::from(val))
}

fn emit_call(
    ed: &mut Editor<'_>,
    ctx: &Context,
    place: Place,
    callee: &str,
    operands: &[ValueId],
    res_tys: &[TypeId],
) -> OpId {
    let sid = ed.module().intern_ident(callee);
    let sym = ctx.intern_attr(AttrValue::SymbolRef(
        SmallVec::from_elem(sid, 1),
        TokenSpanIndex::INVALID,
    ));
    ed.create_op_at(ctx, place, "func.call", operands, res_tys, &[("callee", sym)], &[])
}

/// Ensures a `func.func private @name(...)` declaration exists if `@name` is not already in the module.
fn ensure_decl(
    ed: &mut Editor<'_>,
    ctx: &Context,
    root_blk: BlockId,
    name: &str,
    inputs: &[TypeId],
    outputs: &[TypeId],
) {
    let already = ed.module().block_ops(root_blk).any(|op| {
        let d = ed.module().op(op);
        ed.module().get_string(d.name) == "func.func"
            && d.sym_name.is_valid()
            && ed.module().get_ident(d.sym_name) == name
    });
    if already {
        return;
    }
    let vis = ed.module().intern_string("private");
    let vis_attr = ctx.intern_attr(AttrValue::Str(vis, TokenSpanIndex::INVALID));
    let fty = ctx.intern_type(Type::Func(TypeSig {
        inputs: SmallVec::from_slice(inputs),
        outputs: SmallVec::from_slice(outputs),
    }));
    let fty_attr = ctx.intern_attr(AttrValue::Type(fty, TokenSpanIndex::INVALID));
    let op = ed.create_op_at(
        ctx,
        Place::End(root_blk),
        "func.func",
        &[],
        &[],
        &[("sym_visibility", vis_attr), ("function_type", fty_attr)],
        &[],
    );
    ed.set_sym_name(ctx, op, name);
}

/// Collects all defined `func.func`s in `root_blk` that directly or transitively use `gpu.*` ops
/// (e.g. `fn.gpu` helpers and trailing `gpu.launch` closures that call `gpu.globalId`).
fn collect_transitive_gpu_funcs(
    ctx: &Context,
    module: &Module,
    root_blk: BlockId,
) -> AHashMap<String, OpId> {
    let mut all_funcs: Vec<(String, OpId)> = Vec::new();
    let mut gpu_funcs: AHashMap<String, OpId> = AHashMap::new();
    for op in module.block_ops(root_blk) {
        let d = module.op(op);
        if module.get_string(d.name) == "func.func"
            && d.sym_name.is_valid()
            && !d.regions.is_empty()
        {
            let name = module.get_ident(d.sym_name).to_owned();
            if func_has_gpu_ops(module, op) {
                gpu_funcs.insert(name.clone(), op);
            }
            all_funcs.push((name, op));
        }
    }
    loop {
        let mut added = false;
        for (name, fop) in &all_funcs {
            if gpu_funcs.contains_key(name) || name.starts_with("__dark_gpu_") {
                continue;
            }
            let mut stack: Vec<OpId> = Vec::new();
            for &reg in &module.op(*fop).regions {
                for &blk in &module.region(reg).blocks {
                    stack.extend(module.block_ops(blk));
                }
            }
            let mut calls_gpu = false;
            while let Some(op) = stack.pop() {
                let d = module.op(op);
                if module.get_string(d.name) == "func.call"
                    && let Some(callee) = string_attr(ctx, module, op, "callee")
                    && gpu_funcs.contains_key(&callee)
                {
                    calls_gpu = true;
                    break;
                }
                for &reg in &d.regions {
                    for &blk in &module.region(reg).blocks {
                        stack.extend(module.block_ops(blk));
                    }
                }
            }
            if calls_gpu {
                gpu_funcs.insert(name.clone(), *fop);
                added = true;
            }
        }
        if !added {
            break;
        }
    }
    gpu_funcs
}

/// Inlines any direct `func.call` inside `launch_op` whose callee directly or transitively
/// contains `gpu.*` ops (such as `fn.gpu` helpers and trailing `gpu.launch` closures).
fn inline_gpu_helper_calls(ed: &mut Editor<'_>, ctx: &Context, root_blk: BlockId, launch_op: OpId) {
    let gpu_funcs = collect_transitive_gpu_funcs(ctx, ed.module(), root_blk);
    if gpu_funcs.is_empty() {
        return;
    }
    for _ in 0..16 {
        // Find one `func.call` inside `launch_op` targeting a `gpu_funcs` callee.
        let mut found: Option<(OpId, OpId)> = None;
        let mut stack: Vec<OpId> = Vec::new();
        for &reg in &ed.module().op(launch_op).regions {
            for &blk in &ed.module().region(reg).blocks {
                stack.extend(ed.module().block_ops(blk));
            }
        }
        while let Some(op) = stack.pop() {
            let d = ed.module().op(op);
            if ed.module().get_string(d.name) == "func.call"
                && let Some(callee) = string_attr(ctx, ed.module(), op, "callee")
                && let Some(&callee_op) = gpu_funcs.get(&callee)
            {
                found = Some((op, callee_op));
                break;
            }
            for &reg in &d.regions {
                for &blk in &ed.module().region(reg).blocks {
                    stack.extend(ed.module().block_ops(blk));
                }
            }
        }
        let Some((call_op, callee_op)) = found else {
            break;
        };
        // Wrap the callee body in an `scf.execute_region` at `call_op` (replacing `func.return` with `scf.yield`).
        let (call_args, call_res_tys, call_res, call_loc, callee_reg) = {
            let m = ed.module();
            let cd = m.op(call_op);
            let args: Vec<ValueId> = cd.operands.iter().map(|u| u.value).collect();
            let rtys: Vec<TypeId> = cd.results.iter().map(|&(v, _)| m.value(v).ty).collect();
            let res: Vec<ValueId> = cd.results.iter().map(|&(v, _)| v).collect();
            (args, rtys, res, cd.loc, m.op(callee_op).regions[0])
        };
        ed.set_loc(call_loc);
        let exec = ed.create_op_before(ctx, call_op, "scf.execute_region", &[], &call_res_tys, &[]);
        let orig_blocks: Vec<BlockId> = ed.module().region(callee_reg).blocks.to_vec();
        let (_, new_entry) = ed.create_region(exec, RegionKind::SsaCfg, &[]);
        let mut bmap: AHashMap<BlockId, BlockId> = AHashMap::new();
        let mut vmap: AHashMap<ValueId, ValueId> = AHashMap::new();
        bmap.insert(orig_blocks[0], new_entry);
        let entry_args: Vec<ValueId> = ed.module().block(orig_blocks[0]).args.to_vec();
        for (o, a) in entry_args.into_iter().zip(call_args.into_iter()) {
            vmap.insert(o, a);
        }
        let new_reg = ed.module().block(new_entry).parent;
        let mut prev_blk = new_entry;
        for &ob in &orig_blocks[1..] {
            let atys: Vec<TypeId> = ed.module().block(ob).args.iter().map(|&v| ed.module().value(v).ty).collect();
            let nb = ed.create_block(new_reg, Some(prev_blk), &atys);
            bmap.insert(ob, nb);
            let oargs: Vec<ValueId> = ed.module().block(ob).args.to_vec();
            let nargs: Vec<ValueId> = ed.module().block(nb).args.to_vec();
            for (o, n) in oargs.into_iter().zip(nargs.into_iter()) {
                vmap.insert(o, n);
            }
            prev_blk = nb;
        }
        for &ob in &orig_blocks {
            let nb = bmap[&ob];
            let bops: Vec<OpId> = ed.module().block_ops(ob).collect();
            clone_ops_rewriting_return(ed, ctx, &bops, nb, &mut vmap, &bmap);
        }
        let exec_res: Vec<ValueId> = ed.module().op(exec).results.iter().map(|&(v, _)| v).collect();
        for (old, new) in call_res.into_iter().zip(exec_res.into_iter()) {
            ed.replace_all_uses(old, new);
        }
        ed.erase_op(call_op);
    }
}

fn clone_ops_rewriting_return(
    ed: &mut Editor<'_>,
    ctx: &Context,
    ops: &[OpId],
    dst_blk: BlockId,
    vmap: &mut AHashMap<ValueId, ValueId>,
    bmap: &AHashMap<BlockId, BlockId>,
) {
    for &op in ops {
        let (name, operands, res_tys, orig_res, attrs, orig_regions, orig_succs, loc) = {
            let m = ed.module();
            let d = m.op(op);
            let name = m.get_string(d.name).to_owned();
            let operands: Vec<ValueId> = d.operands.iter().map(|u| vmap.get(&u.value).copied().unwrap_or(u.value)).collect();
            let res_tys: Vec<TypeId> = d.results.iter().map(|&(v, _)| m.value(v).ty).collect();
            let orig_res: Vec<ValueId> = d.results.iter().map(|&(v, _)| v).collect();
            let mut attrs = Vec::new();
            if let Some(AttrValue::Dict(items, _)) = ctx.get_attr(d.attrs) {
                for &(ak, av) in items {
                    attrs.push((m.get_string(ak).to_owned(), av));
                }
            }
            let orig_regions: Vec<RegionId> = d.regions.to_vec();
            let orig_succs: Vec<(BlockId, Vec<ValueId>)> = d
                .successors
                .iter()
                .map(|s| {
                    let tb = bmap.get(&s.block).copied().unwrap_or(s.block);
                    let args = s.args.iter().map(|u| vmap.get(&u.value).copied().unwrap_or(u.value)).collect();
                    (tb, args)
                })
                .collect();
            (name, operands, res_tys, orig_res, attrs, orig_regions, orig_succs, d.loc)
        };
        ed.set_loc(loc);
        let target_name = if name == "func.return" { "scf.yield" } else { name.as_str() };
        let attr_refs: Vec<(&str, AttrId)> = attrs.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        let succ_refs: Vec<(BlockId, &[ValueId])> = orig_succs.iter().map(|(b, a)| (*b, a.as_slice())).collect();
        let nop = ed.create_op_at(ctx, Place::End(dst_blk), target_name, &operands, &res_tys, &attr_refs, &succ_refs);
        let nres: Vec<ValueId> = ed.module().op(nop).results.iter().map(|&(v, _)| v).collect();
        for (o, n) in orig_res.into_iter().zip(nres.into_iter()) {
            vmap.insert(o, n);
        }
        for orig_reg in orig_regions {
            let (kind, oblocks) = {
                let m = ed.module();
                let r = m.region(orig_reg);
                (r.kind, r.blocks.clone())
            };
            if oblocks.is_empty() {
                continue;
            }
            let entry_tys: Vec<TypeId> = ed.module().block(oblocks[0]).args.iter().map(|&v| ed.module().value(v).ty).collect();
            let (nreg, nentry) = ed.create_region(nop, kind, &entry_tys);
            let mut inner_bmap = bmap.clone();
            inner_bmap.insert(oblocks[0], nentry);
            for (o, n) in ed.module().block(oblocks[0]).args.to_vec().into_iter().zip(ed.module().block(nentry).args.to_vec()) {
                vmap.insert(o, n);
            }
            let mut prev = nentry;
            for &ob in &oblocks[1..] {
                let atys: Vec<TypeId> = ed.module().block(ob).args.iter().map(|&v| ed.module().value(v).ty).collect();
                let nb = ed.create_block(nreg, Some(prev), &atys);
                inner_bmap.insert(ob, nb);
                for (o, n) in ed.module().block(ob).args.to_vec().into_iter().zip(ed.module().block(nb).args.to_vec()) {
                    vmap.insert(o, n);
                }
                prev = nb;
            }
            for &ob in &oblocks {
                let nb = inner_bmap[&ob];
                let bops: Vec<OpId> = ed.module().block_ops(ob).collect();
                clone_ops_rewriting_return(ed, ctx, &bops, nb, vmap, &inner_bmap);
            }
        }
    }
}

/// Collects all SSA values used inside `launch_op`'s region that are defined outside `launch_op`.
fn collect_captures(module: &Module, launch_op: OpId) -> Vec<ValueId> {
    let mut caps = Vec::new();
    let mut stack: Vec<OpId> = Vec::new();
    for &reg in &module.op(launch_op).regions {
        for &blk in &module.region(reg).blocks {
            stack.extend(module.block_ops(blk));
        }
    }
    while let Some(op) = stack.pop() {
        let d = module.op(op);
        for u in &d.operands {
            if !is_defined_inside(module, u.value, launch_op) && !caps.contains(&u.value) {
                caps.push(u.value);
            }
        }
        for s in &d.successors {
            for u in &s.args {
                if !is_defined_inside(module, u.value, launch_op) && !caps.contains(&u.value) {
                    caps.push(u.value);
                }
            }
        }
        for &reg in &d.regions {
            for &blk in &module.region(reg).blocks {
                stack.extend(module.block_ops(blk));
            }
        }
    }
    caps
}

struct CpuThreadVars {
    gx: ValueId,
    gy: ValueId,
    gz: ValueId,
    bx: ValueId,
    by: ValueId,
    bz: ValueId,
    bxi: ValueId,
    byi: ValueId,
    bzi: ValueId,
    txi: ValueId,
    tyi: ValueId,
    tzi: ValueId,
}

fn emit_thread_coord(
    ed: &mut Editor<'_>,
    ctx: &Context,
    dst_blk: BlockId,
    op_name: &str,
    dim: &str,
    tv: &CpuThreadVars,
) -> ValueId {
    let idx_ty = ctx.intern_type(Type::Index);
    match (op_name, dim) {
        ("gpu.thread_id", "x") => tv.txi,
        ("gpu.thread_id", "y") => tv.tyi,
        ("gpu.thread_id", "z") => tv.tzi,
        ("gpu.block_id", "x") => tv.bxi,
        ("gpu.block_id", "y") => tv.byi,
        ("gpu.block_id", "z") => tv.bzi,
        ("gpu.block_dim", "x") => tv.bx,
        ("gpu.block_dim", "y") => tv.by,
        ("gpu.block_dim", "z") => tv.bz,
        ("gpu.grid_dim", "x") => tv.gx,
        ("gpu.grid_dim", "y") => tv.gy,
        ("gpu.grid_dim", "z") => tv.gz,
        ("gpu.global_id", d) => {
            let (bi, bd, ti) = match d {
                "y" => (tv.byi, tv.by, tv.tyi),
                "z" => (tv.bzi, tv.bz, tv.tzi),
                _ => (tv.bxi, tv.bx, tv.txi),
            };
            let mul = ed.create_op_at(ctx, Place::End(dst_blk), "arith.muli", &[bi, bd], &[idx_ty], &[], &[]);
            let mv = ed.module().op(mul).results[0].0;
            let add = ed.create_op_at(ctx, Place::End(dst_blk), "arith.addi", &[mv, ti], &[idx_ty], &[], &[]);
            ed.module().op(add).results[0].0
        }
        _ => tv.txi,
    }
}

/// Clones `ops` into `dst_blk` inside the outlined CPU fallback function, lowering
/// `gpu.thread_id`/`block_id`/`block_dim`/`grid_dim`/`global_id`/`terminator`/`shared`/`barrier`
/// to host IR.
fn clone_kernel_ops_for_cpu(
    ed: &mut Editor<'_>,
    ctx: &Context,
    ops: &[OpId],
    dst_blk: BlockId,
    vmap: &mut AHashMap<ValueId, ValueId>,
    bmap: &AHashMap<BlockId, BlockId>,
    tv: &CpuThreadVars,
    shared_map: &AHashMap<OpId, ValueId>,
) {
    for &op in ops {
        let (name, operands, res_tys, orig_res, attrs, orig_regions, orig_succs, loc) = {
            let m = ed.module();
            let d = m.op(op);
            let name = m.get_string(d.name).to_owned();
            let operands: Vec<ValueId> = d.operands.iter().map(|u| vmap.get(&u.value).copied().unwrap_or(u.value)).collect();
            let res_tys: Vec<TypeId> = d.results.iter().map(|&(v, _)| m.value(v).ty).collect();
            let orig_res: Vec<ValueId> = d.results.iter().map(|&(v, _)| v).collect();
            let mut attrs = Vec::new();
            if let Some(AttrValue::Dict(items, _)) = ctx.get_attr(d.attrs) {
                for &(ak, av) in items {
                    attrs.push((m.get_string(ak).to_owned(), av));
                }
            }
            let orig_regions: Vec<RegionId> = d.regions.to_vec();
            let orig_succs: Vec<(BlockId, Vec<ValueId>)> = d
                .successors
                .iter()
                .map(|s| {
                    let tb = bmap.get(&s.block).copied().unwrap_or(s.block);
                    let args = s.args.iter().map(|u| vmap.get(&u.value).copied().unwrap_or(u.value)).collect();
                    (tb, args)
                })
                .collect();
            (name, operands, res_tys, orig_res, attrs, orig_regions, orig_succs, d.loc)
        };
        ed.set_loc(loc);
        match name.as_str() {
            "gpu.thread_id" | "gpu.block_id" | "gpu.block_dim" | "gpu.grid_dim" | "gpu.global_id" => {
                let dim = string_attr(ctx, ed.module(), op, "dim").unwrap_or_else(|| "x".to_owned());
                let val = emit_thread_coord(ed, ctx, dst_blk, &name, &dim, tv);
                if let Some(&o) = orig_res.first() {
                    vmap.insert(o, val);
                }
                continue;
            }
            "gpu.shared" => {
                if let (Some(&o), Some(&ptr)) = (orig_res.first(), shared_map.get(&op)) {
                    vmap.insert(o, ptr);
                }
                continue;
            }
            "gpu.barrier" => {
                continue;
            }
            "gpu.terminator" => {
                ed.create_op_at(ctx, Place::End(dst_blk), "scf.yield", &[], &[], &[], &[]);
                continue;
            }
            _ => {}
        }
        let attr_refs: Vec<(&str, AttrId)> = attrs.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        let succ_refs: Vec<(BlockId, &[ValueId])> = orig_succs.iter().map(|(b, a)| (*b, a.as_slice())).collect();
        let nop = ed.create_op_at(ctx, Place::End(dst_blk), &name, &operands, &res_tys, &attr_refs, &succ_refs);
        let nres: Vec<ValueId> = ed.module().op(nop).results.iter().map(|&(v, _)| v).collect();
        for (o, n) in orig_res.into_iter().zip(nres.into_iter()) {
            vmap.insert(o, n);
        }
        for orig_reg in orig_regions {
            let (kind, oblocks) = {
                let m = ed.module();
                let r = m.region(orig_reg);
                (r.kind, r.blocks.clone())
            };
            if oblocks.is_empty() {
                continue;
            }
            let entry_tys: Vec<TypeId> = ed.module().block(oblocks[0]).args.iter().map(|&v| ed.module().value(v).ty).collect();
            let (nreg, nentry) = ed.create_region(nop, kind, &entry_tys);
            let mut inner_bmap = bmap.clone();
            inner_bmap.insert(oblocks[0], nentry);
            for (o, n) in ed.module().block(oblocks[0]).args.to_vec().into_iter().zip(ed.module().block(nentry).args.to_vec()) {
                vmap.insert(o, n);
            }
            let mut prev = nentry;
            for &ob in &oblocks[1..] {
                let atys: Vec<TypeId> = ed.module().block(ob).args.iter().map(|&v| ed.module().value(v).ty).collect();
                let nb = ed.create_block(nreg, Some(prev), &atys);
                inner_bmap.insert(ob, nb);
                for (o, n) in ed.module().block(ob).args.to_vec().into_iter().zip(ed.module().block(nb).args.to_vec()) {
                    vmap.insert(o, n);
                }
                prev = nb;
            }
            for &ob in &oblocks {
                let nb = inner_bmap[&ob];
                let bops: Vec<OpId> = ed.module().block_ops(ob).collect();
                clone_kernel_ops_for_cpu(ed, ctx, &bops, nb, vmap, &inner_bmap, tv, shared_map);
            }
        }
    }
}

fn emit_reduce_combine(
    ed: &mut Editor<'_>,
    ctx: &Context,
    blk: BlockId,
    op_kind: &str,
    ty: TypeId,
    a: ValueId,
    b: ValueId,
) -> ValueId {
    let is_float = matches!(ctx.get_type(ty.base()), Some(Type::Float(_)));
    let op_name = match (op_kind, is_float) {
        ("add", true) => "arith.addf",
        ("add", false) => "arith.addi",
        ("mul", true) => "arith.mulf",
        ("mul", false) => "arith.muli",
        ("min", true) => "arith.minimumf",
        ("min", false) => "arith.minsi",
        ("max", true) => "arith.maximumf",
        ("max", false) => "arith.maxsi",
        ("and", false) => "arith.andi",
        ("or", false) => "arith.ori",
        ("xor", false) => "arith.xori",
        _ => if is_float { "arith.addf" } else { "arith.addi" },
    };
    let op = ed.create_op_at(ctx, Place::End(blk), op_name, &[a, b], &[ty], &[], &[]);
    ed.module().op(op).results[0].0
}

fn emit_neutral_val(ed: &mut Editor<'_>, ctx: &Context, blk: BlockId, op_kind: &str, ty: TypeId) -> ValueId {
    match ctx.get_type(ty.base()) {
        Some(Type::Float(_)) => {
            let v = if op_kind == "mul" { 1i64 } else { 0i64 };
            let real = dark_lang_common::value_store::Real::new(
                rug::Integer::from(v),
                rug::Integer::from(0),
                true,
            );
            let rid = ed.module().buf.value_store.intern_real(real);
            let raw = ctx.intern_attr(AttrValue::Real(rid, TokenSpanIndex::INVALID));
            let typed = ctx.intern_attr(AttrValue::Typed {
                value: raw,
                ty,
                span: TokenSpanIndex::INVALID,
            });
            let op = ed.create_op_at(ctx, Place::End(blk), "arith.constant", &[], &[ty], &[("value", typed)], &[]);
            ed.module().op(op).results[0].0
        }
        Some(Type::Integer(bits)) => {
            let bits = (*bits).min(64);
            let nv: i128 = match op_kind {
                "mul" => 1,
                "min" => (1i128 << (bits - 1)) - 1,
                "max" => -(1i128 << (bits - 1)),
                "and" => -1,
                _ => 0,
            };
            emit_int_const_at(ed, ctx, Place::End(blk), ty, nv)
        }
        _ => emit_int_const_at(ed, ctx, Place::End(blk), ty, 0),
    }
}

/// Outlines `launch_op` into a host CPU fallback function `@__dark_gpu_cpu_k<id>`.
/// Handles both standard parallel kernels and 1-phase `gpu.all_reduce` reduction kernels.
fn outline_cpu_fallback(
    ed: &mut Editor<'_>,
    ctx: &Context,
    root_blk: BlockId,
    launch_op: OpId,
    kernel_idx: usize,
    captures: &[ValueId],
    params_struct_ty: Option<TypeId>,
) -> String {
    let fn_name = format!("__dark_gpu_cpu_k{kernel_idx}");
    let idx_ty = ctx.intern_type(Type::Index);
    let ptr_ty = ctx.intern_type(Type::Ptr);
    let i32_ty = ctx.intern_type(Type::Integer(32));
    let inputs = [idx_ty, idx_ty, idx_ty, idx_ty, idx_ty, idx_ty, ptr_ty, ptr_ty, idx_ty];
    let vis = ed.module().intern_string("private");
    let vis_attr = ctx.intern_attr(AttrValue::Str(vis, TokenSpanIndex::INVALID));
    let fty = ctx.intern_type(Type::Func(TypeSig {
        inputs: SmallVec::from_slice(&inputs),
        outputs: SmallVec::new(),
    }));
    let fty_attr = ctx.intern_attr(AttrValue::Type(fty, TokenSpanIndex::INVALID));
    let func_op = ed.create_op_at(
        ctx,
        Place::End(root_blk),
        "func.func",
        &[],
        &[],
        &[("sym_visibility", vis_attr), ("function_type", fty_attr)],
        &[],
    );
    ed.set_sym_name(ctx, func_op, &fn_name);
    let (_, fblk) = ed.create_region(func_op, RegionKind::SsaCfg, &inputs);
    let fargs: Vec<ValueId> = ed.module().block(fblk).args.to_vec();
    let (gx, gy, gz, bx, by, bz, params_ptr) = (fargs[0], fargs[1], fargs[2], fargs[3], fargs[4], fargs[5], fargs[6]);

    // Unpack captured values from `%params_ptr`.
    let mut base_vmap: AHashMap<ValueId, ValueId> = AHashMap::new();
    if let Some(sty) = params_struct_ty {
        let loaded_op = ed.create_op_at(ctx, Place::End(fblk), "llvm.load", &[params_ptr], &[sty], &[], &[]);
        let loaded = ed.module().op(loaded_op).results[0].0;
        for (i, &cap) in captures.iter().enumerate() {
            let cap_ty = ed.module().value(cap).ty;
            let field_name = ed.module().intern_string(&format!("f{i}"));
            let field_attr = ctx.intern_attr(AttrValue::Str(field_name, TokenSpanIndex::INVALID));
            let ext = ed.create_op_at(
                ctx,
                Place::End(fblk),
                "struct.extract",
                &[loaded],
                &[cap_ty],
                &[("field", field_attr)],
                &[],
            );
            base_vmap.insert(cap, ed.module().op(ext).results[0].0);
        }
    }

    let c0 = emit_index_const_end(ed, ctx, fblk, 0);
    let c1 = emit_index_const_end(ed, ctx, fblk, 1);

    // Build 3 outer block loops: bzi in 0..gz, byi in 0..gy, bxi in 0..gx.
    let make_for = |ed: &mut Editor<'_>, parent_blk: BlockId, ub: ValueId| -> (OpId, BlockId, ValueId) {
        let fop = ed.create_op_at(ctx, Place::End(parent_blk), "scf.for", &[c0, ub, c1], &[], &[], &[]);
        let (_, b) = ed.create_region(fop, RegionKind::SsaCfg, &[idx_ty]);
        let iv = ed.module().block(b).args[0];
        (fop, b, iv)
    };
    let (_, bzb, bzi) = make_for(ed, fblk, gz);
    let (_, byb, byi) = make_for(ed, bzb, gy);
    let (_, bxb, bxi) = make_for(ed, byb, gx);

    // Collect any `gpu.shared` ops inside the launch body and allocate per-block storage in `bxb`.
    let launch_reg = ed.module().op(launch_op).regions[0];
    let launch_blocks: Vec<BlockId> = ed.module().region(launch_reg).blocks.to_vec();
    let mut shared_ops: Vec<(OpId, ValueId)> = Vec::new();
    {
        let m = ed.module();
        let mut stack: Vec<OpId> = Vec::new();
        for &lb in &launch_blocks {
            stack.extend(m.block_ops(lb));
        }
        while let Some(op) = stack.pop() {
            let d = m.op(op);
            if m.get_string(d.name) == "gpu.shared"
                && let Some(u) = d.operands.first()
            {
                shared_ops.push((op, u.value));
            }
            for &r in &d.regions {
                for &b in &m.region(r).blocks {
                    stack.extend(m.block_ops(b));
                }
            }
        }
    }
    let mut shared_map: AHashMap<OpId, ValueId> = AHashMap::new();
    let mut shared_ptrs: Vec<ValueId> = Vec::new();
    for (sop, bytes_v) in shared_ops {
        let bv = base_vmap.get(&bytes_v).copied().unwrap_or_else(|| {
            // If `bytes_v` is a constant inside the launch, re-materialize it.
            if let ValueDef::OpResult { op: cop } = ed.module().value(bytes_v).def
                && ed.module().get_string(ed.module().op(cop).name) == "arith.constant"
            {
                let d = ed.module().op(cop);
                let mut attrs = Vec::new();
                if let Some(AttrValue::Dict(items, _)) = ctx.get_attr(d.attrs) {
                    for &(ak, av) in items {
                        attrs.push((ed.module().get_string(ak).to_owned(), av));
                    }
                }
                let refs: Vec<(&str, AttrId)> = attrs.iter().map(|(k, v)| (k.as_str(), *v)).collect();
                let nop = ed.create_op_at(ctx, Place::End(bxb), "arith.constant", &[], &[idx_ty], &refs, &[]);
                ed.module().op(nop).results[0].0
            } else {
                emit_index_const_end(ed, ctx, bxb, 4096)
            }
        });
        let alloc = emit_call(ed, ctx, Place::End(bxb), "__dark_gpu_alloc", &[bv], &[ptr_ty]);
        let ptr = ed.module().op(alloc).results[0].0;
        shared_map.insert(sop, ptr);
        shared_ptrs.push(ptr);
    }

    // Check for a top-level `gpu.all_reduce` in the entry block (as emitted by `gpu.run` 1D reductions).
    let entry_ops: Vec<OpId> = ed.module().block_ops(launch_blocks[0]).collect();
    let all_reduce_pos = entry_ops
        .iter()
        .position(|&op| ed.module().get_string(ed.module().op(op).name) == "gpu.all_reduce");

    if let Some(ar_pos) = all_reduce_pos {
        let ar_op = entry_ops[ar_pos];
        let ar_in = ed.module().op(ar_op).operands[0].value;
        let ar_out = ed.module().op(ar_op).results[0].0;
        let ar_ty = ed.module().value(ar_out).ty;
        let ar_kind = string_attr(ctx, ed.module(), ar_op, "op").unwrap_or_else(|| "add".to_owned());

        // Allocate a block-level accumulator slot initialized to the neutral element.
        let one_i32 = emit_int_const_at(ed, ctx, Place::End(bxb), i32_ty, 1);
        let elem_attr = ctx.intern_attr(AttrValue::Type(ar_ty, TokenSpanIndex::INVALID));
        let acc_slot_op = ed.create_op_at(
            ctx,
            Place::End(bxb),
            "llvm.alloca",
            &[one_i32],
            &[ptr_ty],
            &[("elem_type", elem_attr)],
            &[],
        );
        let acc_slot = ed.module().op(acc_slot_op).results[0].0;
        let neutral = emit_neutral_val(ed, ctx, bxb, &ar_kind, ar_ty);
        ed.create_op_at(ctx, Place::End(bxb), "llvm.store", &[neutral, acc_slot], &[], &[], &[]);

        // Phase A: run pre-all_reduce ops for every thread in the block and accumulate into `acc_slot`.
        let (_, tzb1, tzi1) = make_for(ed, bxb, bz);
        let (_, tyb1, tyi1) = make_for(ed, tzb1, by);
        let (_, txb1, txi1) = make_for(ed, tyb1, bx);
        let tv1 = CpuThreadVars { gx, gy, gz, bx, by, bz, bxi, byi, bzi, txi: txi1, tyi: tyi1, tzi: tzi1 };
        let mut vmap1 = base_vmap.clone();
        clone_kernel_ops_for_cpu(ed, ctx, &entry_ops[..ar_pos], txb1, &mut vmap1, &AHashMap::new(), &tv1, &shared_map);
        let contrib = vmap1.get(&ar_in).copied().unwrap_or(ar_in);
        let cur_op = ed.create_op_at(ctx, Place::End(txb1), "llvm.load", &[acc_slot], &[ar_ty], &[], &[]);
        let cur = ed.module().op(cur_op).results[0].0;
        let next = emit_reduce_combine(ed, ctx, txb1, &ar_kind, ar_ty, cur, contrib);
        ed.create_op_at(ctx, Place::End(txb1), "llvm.store", &[next, acc_slot], &[], &[], &[]);
        ed.create_op_at(ctx, Place::End(txb1), "scf.yield", &[], &[], &[], &[]);
        ed.create_op_at(ctx, Place::End(tyb1), "scf.yield", &[], &[], &[], &[]);
        ed.create_op_at(ctx, Place::End(tzb1), "scf.yield", &[], &[], &[], &[]);

        // Phase B: load final `block_acc` and run post-all_reduce ops for every thread in the block.
        let final_op = ed.create_op_at(ctx, Place::End(bxb), "llvm.load", &[acc_slot], &[ar_ty], &[], &[]);
        let block_acc = ed.module().op(final_op).results[0].0;
        let (_, tzb2, tzi2) = make_for(ed, bxb, bz);
        let (_, tyb2, tyi2) = make_for(ed, tzb2, by);
        let (_, txb2, txi2) = make_for(ed, tyb2, bx);
        let tv2 = CpuThreadVars { gx, gy, gz, bx, by, bz, bxi, byi, bzi, txi: txi2, tyi: tyi2, tzi: tzi2 };
        let exec = ed.create_op_at(ctx, Place::End(txb2), "scf.execute_region", &[], &[], &[], &[]);
        let (ereg, eentry) = ed.create_region(exec, RegionKind::SsaCfg, &[]);
        let mut bmap2: AHashMap<BlockId, BlockId> = AHashMap::new();
        let mut vmap2 = base_vmap.clone();
        vmap2.insert(ar_out, block_acc);
        bmap2.insert(launch_blocks[0], eentry);
        let mut prev = eentry;
        for &lb in &launch_blocks[1..] {
            let atys: Vec<TypeId> = ed.module().block(lb).args.iter().map(|&v| ed.module().value(v).ty).collect();
            let nb = ed.create_block(ereg, Some(prev), &atys);
            bmap2.insert(lb, nb);
            for (o, n) in ed.module().block(lb).args.to_vec().into_iter().zip(ed.module().block(nb).args.to_vec()) {
                vmap2.insert(o, n);
            }
            prev = nb;
        }
        // Re-materialize any pure/coord ops from pre-all_reduce that post-all_reduce uses (like `tid`, `c0`).
        for &op in &entry_ops[..ar_pos] {
            let nm = ed.module().get_string(ed.module().op(op).name);
            if matches!(nm, "arith.constant" | "gpu.thread_id" | "gpu.block_id" | "gpu.block_dim" | "gpu.grid_dim" | "gpu.global_id") {
                clone_kernel_ops_for_cpu(ed, ctx, &[op], eentry, &mut vmap2, &bmap2, &tv2, &shared_map);
            }
        }
        clone_kernel_ops_for_cpu(ed, ctx, &entry_ops[ar_pos + 1..], eentry, &mut vmap2, &bmap2, &tv2, &shared_map);
        for &lb in &launch_blocks[1..] {
            let nb = bmap2[&lb];
            let bops: Vec<OpId> = ed.module().block_ops(lb).collect();
            clone_kernel_ops_for_cpu(ed, ctx, &bops, nb, &mut vmap2, &bmap2, &tv2, &shared_map);
        }
        ed.create_op_at(ctx, Place::End(txb2), "scf.yield", &[], &[], &[], &[]);
        ed.create_op_at(ctx, Place::End(tyb2), "scf.yield", &[], &[], &[], &[]);
        ed.create_op_at(ctx, Place::End(tzb2), "scf.yield", &[], &[], &[], &[]);
    } else {
        // Standard thread loop: tzi in 0..bz, tyi in 0..by, txi in 0..bx.
        let (_, tzb, tzi) = make_for(ed, bxb, bz);
        let (_, tyb, tyi) = make_for(ed, tzb, by);
        let (_, txb, txi) = make_for(ed, tyb, bx);
        let tv = CpuThreadVars { gx, gy, gz, bx, by, bz, bxi, byi, bzi, txi, tyi, tzi };

        let exec = ed.create_op_at(ctx, Place::End(txb), "scf.execute_region", &[], &[], &[], &[]);
        let (ereg, eentry) = ed.create_region(exec, RegionKind::SsaCfg, &[]);
        let mut bmap: AHashMap<BlockId, BlockId> = AHashMap::new();
        let mut vmap = base_vmap;
        bmap.insert(launch_blocks[0], eentry);
        let mut prev = eentry;
        for &lb in &launch_blocks[1..] {
            let atys: Vec<TypeId> = ed.module().block(lb).args.iter().map(|&v| ed.module().value(v).ty).collect();
            let nb = ed.create_block(ereg, Some(prev), &atys);
            bmap.insert(lb, nb);
            for (o, n) in ed.module().block(lb).args.to_vec().into_iter().zip(ed.module().block(nb).args.to_vec()) {
                vmap.insert(o, n);
            }
            prev = nb;
        }
        for &lb in &launch_blocks {
            let nb = bmap[&lb];
            let bops: Vec<OpId> = ed.module().block_ops(lb).collect();
            clone_kernel_ops_for_cpu(ed, ctx, &bops, nb, &mut vmap, &bmap, &tv, &shared_map);
        }
        ed.create_op_at(ctx, Place::End(txb), "scf.yield", &[], &[], &[], &[]);
        ed.create_op_at(ctx, Place::End(tyb), "scf.yield", &[], &[], &[], &[]);
        ed.create_op_at(ctx, Place::End(tzb), "scf.yield", &[], &[], &[], &[]);
    }

    // Free per-block `gpu.shared` buffers at the end of `bxb`.
    for ptr in shared_ptrs {
        emit_call(ed, ctx, Place::End(bxb), "__dark_gpu_dealloc", &[ptr], &[]);
    }
    ed.create_op_at(ctx, Place::End(bxb), "scf.yield", &[], &[], &[], &[]);
    ed.create_op_at(ctx, Place::End(byb), "scf.yield", &[], &[], &[], &[]);
    ed.create_op_at(ctx, Place::End(bzb), "scf.yield", &[], &[], &[], &[]);
    ed.create_op_at(ctx, Place::End(fblk), "func.return", &[], &[], &[], &[]);
    fn_name
}

fn run_gpu_to_runtime(ed: &mut Editor<'_>, ctx: &Context) {
    let root_blk = ed.module().region(ed.module().op(ed.module().root).regions[0]).blocks[0];
    let idx_ty = ctx.intern_type(Type::Index);
    let ptr_ty = ctx.intern_type(Type::Ptr);
    let i1_ty = ctx.intern_type(Type::Integer(1));
    let i8_ty = ctx.intern_type(Type::Integer(8));
    let i32_ty = ctx.intern_type(Type::Integer(32));
    let i64_ty = ctx.intern_type(Type::Integer(64));

    // Ensure all `@__dark_gpu_*` hook declarations exist in the module.
    ensure_decl(ed, ctx, root_blk, "__dark_gpu_launch", &[ptr_ty, ptr_ty, ptr_ty, idx_ty, ptr_ty, idx_ty, ptr_ty], &[i64_ty]);
    ensure_decl(ed, ctx, root_blk, "__dark_gpu_alloc", &[idx_ty], &[ptr_ty]);
    ensure_decl(ed, ctx, root_blk, "__dark_gpu_dealloc", &[ptr_ty], &[]);
    ensure_decl(ed, ctx, root_blk, "__dark_gpu_memcpy", &[ptr_ty, ptr_ty, idx_ty], &[]);
    ensure_decl(ed, ctx, root_blk, "__dark_gpu_wait", &[], &[]);
    ensure_decl(ed, ctx, root_blk, "__dark_gpu_wait_on", &[i64_ty], &[]);
    ensure_decl(ed, ctx, root_blk, "__dark_gpu_is_ready", &[i64_ty], &[i1_ty]);
    ensure_decl(ed, ctx, root_blk, "__dark_gpu_create_stream", &[], &[i64_ty]);
    ensure_decl(ed, ctx, root_blk, "__dark_gpu_destroy_stream", &[i64_ty], &[]);
    ensure_decl(ed, ctx, root_blk, "__dark_gpu_device_count", &[], &[idx_ty]);
    ensure_decl(ed, ctx, root_blk, "__dark_gpu_device_prop", &[idx_ty, i32_ty], &[i64_ty]);
    ensure_decl(ed, ctx, root_blk, "__dark_gpu_device_name", &[idx_ty, ptr_ty, idx_ty], &[idx_ty]);

    // 1. Collect all `gpu.launch` ops first (before mutating).
    let launches: Vec<OpId> = ed
        .module()
        .ops
        .iter()
        .filter(|(_, d)| d.parent.is_valid() && ed.module().get_string(d.name) == "gpu.launch")
        .map(|(id, _)| id)
        .collect();

    // Layout for `LaunchConfig`:
    //   @repr(c) struct { grid: [3]usize, block: [3]usize, stream: i64, target: u8, isAsync: bool }
    let arr3_idx = ctx.intern_type(Type::Array {
        elem: idx_ty,
        len: Dim::Fixed(3),
    });
    let cfg_ty = ctx.intern_type(Type::Struct {
        fields: SmallVec::from_slice(&[
            Field { name: ed.module().intern_string("grid"), ty: arr3_idx },
            Field { name: ed.module().intern_string("block"), ty: arr3_idx },
            Field { name: ed.module().intern_string("stream"), ty: i64_ty },
            Field { name: ed.module().intern_string("target"), ty: i8_ty },
            Field { name: ed.module().intern_string("isAsync"), ty: i1_ty },
        ]),
        layout: StructLayout::empty(),
    });
    let buf_arg_ty = ctx.intern_type(Type::Struct {
        fields: SmallVec::from_slice(&[
            Field { name: ed.module().intern_string("ptr"), ty: ptr_ty },
            Field { name: ed.module().intern_string("bytes"), ty: idx_ty },
            Field { name: ed.module().intern_string("written"), ty: i1_ty },
        ]),
        layout: StructLayout::empty(),
    });

    for (kernel_idx, launch_op) in launches.into_iter().enumerate() {
        if !ed.module().ops.contains(launch_op) {
            continue;
        }
        // Inline any `fn.gpu` helper calls inside the launch body first.
        inline_gpu_helper_calls(ed, ctx, root_blk, launch_op);

        let loc = ed.module().op(launch_op).loc;
        ed.set_loc(loc);

        let (operands, is_async, async_res, device_attr) = {
            let m = ed.module();
            let d = m.op(launch_op);
            let ops: Vec<ValueId> = d.operands.iter().map(|u| u.value).collect();
            let is_async = !d.results.is_empty();
            let res = d.results.first().map(|&(v, _)| v);
            let dev = string_attr(ctx, m, launch_op, "device");
            (ops, is_async, res, dev)
        };
        if operands.len() < 6 {
            continue;
        }
        let has_stream = operands.len() % 2 == 1;
        let buf_end = operands.len() - usize::from(has_stream);
        let (gx, gy, gz, bx, by, bz) = (operands[0], operands[1], operands[2], operands[3], operands[4], operands[5]);
        let stream_val = if has_stream {
            operands[operands.len() - 1]
        } else {
            emit_int_const_at(ed, ctx, Place::Before(launch_op), i64_ty, 0)
        };

        // Collect captured SSA values and pack them into a stack struct.
        let captures = collect_captures(ed.module(), launch_op);
        let (params_ptr, params_len, params_struct_ty) = if captures.is_empty() {
            let z = ed.create_op_before(ctx, launch_op, "llvm.mlir.zero", &[], &[ptr_ty], &[]);
            let zp = ed.module().op(z).results[0].0;
            let zero_len = emit_index_const_before(ed, ctx, launch_op, 0);
            (zp, zero_len, None)
        } else {
            let fields: SmallVec<[Field; 3]> = captures
                .iter()
                .enumerate()
                .map(|(i, &v)| Field {
                    name: ed.module().intern_string(&format!("f{i}")),
                    ty: ed.module().value(v).ty,
                })
                .collect();
            let sty = ctx.intern_type(Type::Struct {
                fields,
                layout: StructLayout::empty(),
            });
            let mk = ed.create_op_before(ctx, launch_op, "struct.make", &captures, &[sty], &[]);
            let sval = ed.module().op(mk).results[0].0;
            let one_i32 = emit_int_const_at(ed, ctx, Place::Before(launch_op), i32_ty, 1);
            let sty_attr = ctx.intern_attr(AttrValue::Type(sty, TokenSpanIndex::INVALID));
            let slot_op = ed.create_op_before(
                ctx,
                launch_op,
                "llvm.alloca",
                &[one_i32],
                &[ptr_ty],
                &[("elem_type", sty_attr)],
            );
            let slot = ed.module().op(slot_op).results[0].0;
            ed.create_op_before(ctx, launch_op, "llvm.store", &[sval, slot], &[], &[]);
            let sz = emit_index_const_before(ed, ctx, launch_op, (captures.len() * 8) as i64);
            (slot, sz, Some(sty))
        };

        // Outline CPU fallback function.
        let cpu_fn_name = outline_cpu_fallback(
            ed,
            ctx,
            root_blk,
            launch_op,
            kernel_idx,
            &captures,
            params_struct_ty,
        );

        // Build `LaunchConfig` on stack.
        let grid_arr = ed.create_op_before(ctx, launch_op, "array.make", &[gx, gy, gz], &[arr3_idx], &[]);
        let grid_v = ed.module().op(grid_arr).results[0].0;
        let blk_arr = ed.create_op_before(ctx, launch_op, "array.make", &[bx, by, bz], &[arr3_idx], &[]);
        let blk_v = ed.module().op(blk_arr).results[0].0;
        let tgt_v = emit_int_const_at(
            ed,
            ctx,
            Place::Before(launch_op),
            i8_ty,
            i128::from(target_kind_code(device_attr.as_deref())),
        );
        let async_v = emit_int_const_at(ed, ctx, Place::Before(launch_op), i1_ty, i128::from(is_async));
        let cfg_mk = ed.create_op_before(
            ctx,
            launch_op,
            "struct.make",
            &[grid_v, blk_v, stream_val, tgt_v, async_v],
            &[cfg_ty],
            &[],
        );
        let cfg_v = ed.module().op(cfg_mk).results[0].0;
        let one_i32 = emit_int_const_at(ed, ctx, Place::Before(launch_op), i32_ty, 1);
        let cfg_attr = ctx.intern_attr(AttrValue::Type(cfg_ty, TokenSpanIndex::INVALID));
        let cfg_slot_op = ed.create_op_before(
            ctx,
            launch_op,
            "llvm.alloca",
            &[one_i32],
            &[ptr_ty],
            &[("elem_type", cfg_attr)],
        );
        let cfg_ptr = ed.module().op(cfg_slot_op).results[0].0;
        ed.create_op_before(ctx, launch_op, "llvm.store", &[cfg_v, cfg_ptr], &[], &[]);

        // Build `BufArg` array on stack if `buffers(...)` were provided.
        let buf_count = (buf_end - 6) / 2;
        let (bufs_ptr, buf_count_v) = if buf_count == 0 {
            let z = ed.create_op_before(ctx, launch_op, "llvm.mlir.zero", &[], &[ptr_ty], &[]);
            let zp = ed.module().op(z).results[0].0;
            let bc = emit_index_const_before(ed, ctx, launch_op, 0);
            (zp, bc)
        } else {
            let arr_ty = ctx.intern_type(Type::Array {
                elem: buf_arg_ty,
                len: Dim::Fixed(buf_count as u64),
            });
            let true_v = emit_int_const_at(ed, ctx, Place::Before(launch_op), i1_ty, 1);
            let mut elems = Vec::with_capacity(buf_count);
            for i in 0..buf_count {
                let bp = operands[6 + 2 * i];
                let bb = operands[6 + 2 * i + 1];
                let mk = ed.create_op_before(ctx, launch_op, "struct.make", &[bp, bb, true_v], &[buf_arg_ty], &[]);
                elems.push(ed.module().op(mk).results[0].0);
            }
            let amk = ed.create_op_before(ctx, launch_op, "array.make", &elems, &[arr_ty], &[]);
            let av = ed.module().op(amk).results[0].0;
            let one = emit_int_const_at(ed, ctx, Place::Before(launch_op), i32_ty, 1);
            let aty_attr = ctx.intern_attr(AttrValue::Type(arr_ty, TokenSpanIndex::INVALID));
            let slot_op = ed.create_op_before(
                ctx,
                launch_op,
                "llvm.alloca",
                &[one],
                &[ptr_ty],
                &[("elem_type", aty_attr)],
            );
            let slot = ed.module().op(slot_op).results[0].0;
            ed.create_op_before(ctx, launch_op, "llvm.store", &[av, slot], &[], &[]);
            let bc = emit_index_const_before(ed, ctx, launch_op, buf_count as i64);
            (slot, bc)
        };

        // Null artifact pointer for Phase 1 CPU fallback (populated with MSL/PTX global in Phase 2).
        let art_zero = ed.create_op_before(ctx, launch_op, "llvm.mlir.zero", &[], &[ptr_ty], &[]);
        let art_ptr = ed.module().op(art_zero).results[0].0;

        // Address of outlined CPU fallback function via `func.constant` + `unrealized_conversion_cast` to `!llvm.ptr`.
        let cpu_fn_inputs = [idx_ty, idx_ty, idx_ty, idx_ty, idx_ty, idx_ty, ptr_ty, ptr_ty, idx_ty];
        let cpu_fn_ty = ctx.intern_type(Type::Func(TypeSig {
            inputs: SmallVec::from_slice(&cpu_fn_inputs),
            outputs: SmallVec::new(),
        }));
        let cpu_sym = ed.module().intern_ident(&cpu_fn_name);
        let cpu_sym_attr = ctx.intern_attr(AttrValue::SymbolRef(
            SmallVec::from_elem(cpu_sym, 1),
            TokenSpanIndex::INVALID,
        ));
        let cpu_const_op = ed.create_op_before(
            ctx,
            launch_op,
            "func.constant",
            &[],
            &[cpu_fn_ty],
            &[("value", cpu_sym_attr)],
        );
        let cpu_fn_val = ed.module().op(cpu_const_op).results[0].0;
        let cpu_cast_op = ed.create_op_before(
            ctx,
            launch_op,
            "builtin.unrealized_conversion_cast",
            &[cpu_fn_val],
            &[ptr_ty],
            &[],
        );
        let cpu_ptr = ed.module().op(cpu_cast_op).results[0].0;

        let call = emit_call(
            ed,
            ctx,
            Place::Before(launch_op),
            "__dark_gpu_launch",
            &[art_ptr, cfg_ptr, params_ptr, params_len, bufs_ptr, buf_count_v, cpu_ptr],
            &[i64_ty],
        );
        let tok = ed.module().op(call).results[0].0;
        if let Some(old_res) = async_res {
            ed.replace_all_uses(old_res, tok);
        }
        ed.erase_op(launch_op);
    }

    // 2. Lower all remaining host `gpu.*` ops to `@__dark_gpu_*` calls.
    let host_gpu_ops: Vec<OpId> = ed
        .module()
        .ops
        .iter()
        .filter(|(_, d)| {
            d.parent.is_valid()
                && matches!(
                    ed.module().get_string(d.name),
                    "gpu.alloc"
                        | "gpu.dealloc"
                        | "gpu.memcpy"
                        | "gpu.wait"
                        | "gpu.wait_on"
                        | "gpu.is_ready"
                        | "gpu.create_stream"
                        | "gpu.destroy_stream"
                        | "gpu.device_count"
                        | "gpu.device_prop"
                        | "gpu.device_name"
                )
        })
        .map(|(id, _)| id)
        .collect();

    for op in host_gpu_ops {
        if !ed.module().ops.contains(op) {
            continue;
        }
        let (name, operands, orig_res, loc) = {
            let m = ed.module();
            let d = m.op(op);
            (
                m.get_string(d.name).to_owned(),
                d.operands.iter().map(|u| u.value).collect::<Vec<_>>(),
                d.results.first().map(|&(v, _)| v),
                d.loc,
            )
        };
        ed.set_loc(loc);
        let call = match name.as_str() {
            "gpu.alloc" => Some(emit_call(ed, ctx, Place::Before(op), "__dark_gpu_alloc", &operands, &[ptr_ty])),
            "gpu.dealloc" => Some(emit_call(ed, ctx, Place::Before(op), "__dark_gpu_dealloc", &operands, &[])),
            "gpu.memcpy" => Some(emit_call(ed, ctx, Place::Before(op), "__dark_gpu_memcpy", &operands, &[])),
            "gpu.wait" => Some(emit_call(ed, ctx, Place::Before(op), "__dark_gpu_wait", &[], &[])),
            "gpu.wait_on" => {
                for tok in operands {
                    emit_call(ed, ctx, Place::Before(op), "__dark_gpu_wait_on", &[tok], &[]);
                }
                None
            }
            "gpu.is_ready" => Some(emit_call(ed, ctx, Place::Before(op), "__dark_gpu_is_ready", &operands, &[i1_ty])),
            "gpu.create_stream" => Some(emit_call(ed, ctx, Place::Before(op), "__dark_gpu_create_stream", &[], &[i64_ty])),
            "gpu.destroy_stream" => Some(emit_call(ed, ctx, Place::Before(op), "__dark_gpu_destroy_stream", &operands, &[])),
            "gpu.device_count" => Some(emit_call(ed, ctx, Place::Before(op), "__dark_gpu_device_count", &[], &[idx_ty])),
            "gpu.device_prop" => {
                let prop_name = string_attr(ctx, ed.module(), op, "prop").unwrap_or_default();
                let code = emit_int_const_at(
                    ed,
                    ctx,
                    Place::Before(op),
                    i32_ty,
                    i128::from(device_prop_code(&prop_name)),
                );
                Some(emit_call(
                    ed,
                    ctx,
                    Place::Before(op),
                    "__dark_gpu_device_prop",
                    &[operands[0], code],
                    &[i64_ty],
                ))
            }
            "gpu.device_name" => Some(emit_call(ed, ctx, Place::Before(op), "__dark_gpu_device_name", &operands, &[idx_ty])),
            _ => None,
        };
        if let (Some(old), Some(c)) = (orig_res, call) {
            let new = ed.module().op(c).results[0].0;
            ed.replace_all_uses(old, new);
        }
        ed.erase_op(op);
    }

    // 3. Remove any dead `fn.gpu` helper functions / closures that directly or transitively
    //    contained `gpu.*` ops (they were already inlined into their `gpu.launch` callers).
    let dead_gpu_funcs: Vec<OpId> = collect_transitive_gpu_funcs(ctx, ed.module(), root_blk)
        .into_values()
        .collect();
    for fop in dead_gpu_funcs {
        if ed.module().ops.contains(fop) {
            ed.erase_op(fop);
        }
    }
}
