//! Rank-N `Shaped` Producer-Consumer Autoscheduling (`shaped-schedule`):
//!
//! Runs after Stage 1 `hl-egraph` algebraic simplification to optimize chains of `Map`/`Zip`/
//! `Rev`/`Transpose` kernels lowered to `affine.for` nests:
//!
//! 1. **Producer-Consumer Fusion**: runs dependence-verified `affine-loop-fusion` across adjacent
//!    `affine.for` nests.
//! 2. **Register Promotion (`affine-scalrep`) & Temporary Buffer Elimination**: forwards fused
//!    `affine.store` -> `affine.load` values into SSA registers and deletes intermediate local
//!    `memref.alloc` / `memref.alloca` buffers that now have zero reads (eliminating intermediate
//!    heap traffic completely).
//! 3. **Cost-Driven Schedule Selection (CPU SIMD / Cache Tiling vs GPU `gpu.launch`)**:
//!    - **GPU Dispatch** (when targeting a GPU triple such as `nvptx`/`amdgcn`/`spirv` with large
//!      parallel extent, or explicitly requested via `schedule = "gpu"` on `func.func`): lowers
//!      parallel 1D `affine.for` kernels into a `gpu.launch` grid/block kernel with `gpu.global_id`.
//!    - **CPU 1D SIMD Vectorization**: lowers dependence-free unit-stride 1D `affine.for` elementwise
//!      kernels (`N >= W`, `N % W == 0`) directly to `vector.load` / vectorized `arith.*` /
//!      `vector.store` (`vector<8xf32>`, `vector<4xi64>`, etc.).
//!    - **CPU 2D+ Interchange & Cache Tiling**: applies `affine-loop-interchange` for unit-stride
//!      inner memory locality and `affine-loop-tile` when problem extent exceeds the L1 working set.

use ahash::AHashMap;
use smallvec::SmallVec;

use super::affine_opt;
use crate::parser::{
    dialects::affine::{AffineExpr, AffineStore},
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{OpId, TypeId, ValueId},
        loc::TokenSpanIndex,
        module::Module,
        op::RegionKind,
        types::{FloatKind, Type, VecDim},
        value::ValueDef,
    },
    pass::{Editor, Effect, Pass, PassCx, PassResult, Place, UseSlot},
};

/// Minimum problem extent (elements) before auto-tiling 2D+ CPU nests for L1 cache locality.
const CPU_TILE_MIN_ELEMENTS: i64 = 1024;
/// Minimum problem extent before automatically offloading to `gpu.launch` on GPU targets.
const GPU_AUTO_MIN_ELEMENTS: i64 = 4096;
/// Minimum problem extent when `schedule = "gpu"` is explicitly requested on a function.
const GPU_EXPLICIT_MIN_ELEMENTS: i64 = 32;

#[derive(Clone, Copy, Default)]
pub struct ShapedSchedulePass;

impl Pass for ShapedSchedulePass {
    fn name(&self) -> &'static str {
        "shaped-schedule"
    }

    fn effect(&self) -> Effect {
        Effect::Mutates
    }

    fn fork(&self) -> Option<Box<dyn Pass>> {
        Some(Box::new(*self))
    }

    fn run(&mut self, cx: &mut PassCx<'_>, target: OpId) -> PassResult {
        // Fast check: only run affine pipeline when the module actually contains `affine.for`.
        let has_affine = {
            let m = cx.module();
            m.ops.iter().any(|(id, op)| {
                (op.parent.is_valid() || id == m.root) && m.get_string(op.name) == "affine.for"
            })
        };
        if !has_affine {
            return Ok(());
        }

        // 1. Producer-consumer fusion + scalar replacement (register promotion of fused temps).
        affine_opt::fusion().run(cx, target)?;
        affine_opt::scalar_replacement().run(cx, target)?;

        let ctx = cx.ctx_shared();
        let is_gpu_target = {
            let triple = cx.module().target.triple.llvm_string();
            triple.starts_with("nvptx")
                || triple.starts_with("amdgcn")
                || triple.starts_with("spirv")
        };

        // 2. Eliminate dead temporary buffers (whose loads were promoted away by fusion + scalrep).
        let (dead_temps, gpu_launches, simd_loops, needs_2d_tile) = {
            let funcs: Vec<(OpId, bool)> = {
                let m = cx.module();
                let Some(&reg) = m.op(target).regions.first() else {
                    return Ok(());
                };
                let Some(&blk) = m.region(reg).blocks.first() else {
                    return Ok(());
                };
                m.block_ops(blk)
                    .filter(|&o| {
                        m.get_string(m.op(o).name) == "func.func" && !m.op(o).regions.is_empty()
                    })
                    .map(|f| (f, has_gpu_schedule_attr(ctx, m, f)))
                    .collect()
            };

            let mut ed = cx.edit()?;
            let mut dead_temps = 0u64;
            let mut gpu_launches = 0u64;
            let mut simd_loops = 0u64;
            let mut needs_2d_tile = false;

            for (func, explicit_gpu) in funcs {
                dead_temps += eliminate_dead_temp_buffers(&mut ed, func);
                let (gl, sl, has_big_2d) =
                    schedule_func_nests(&mut ed, ctx, func, is_gpu_target, explicit_gpu);
                gpu_launches += gl;
                simd_loops += sl;
                needs_2d_tile |= has_big_2d;
                if explicit_gpu && ed.module().ops.contains(func) {
                    ed.remove_attr(ctx, func, "schedule");
                }
            }
            (dead_temps, gpu_launches, simd_loops, needs_2d_tile)
        };

        // 3. For 2D+ CPU nests, interchange for unit-stride inner loops and tile when > L1 budget.
        if !is_gpu_target {
            affine_opt::permutation().run(cx, target)?;
            if needs_2d_tile {
                affine_opt::tiling().run(cx, target)?;
            }
        }

        cx.stat("dead_temp_buffers", dead_temps);
        cx.stat("gpu_kernels_scheduled", gpu_launches);
        cx.stat("simd_kernels_scheduled", simd_loops);
        Ok(())
    }
}

// ============================================================================
// Dead Temporary Buffer Elimination
// ============================================================================

fn eliminate_dead_temp_buffers(ed: &mut Editor<'_>, func: OpId) -> u64 {
    let allocs: Vec<OpId> = {
        let m = ed.module();
        let mut out = Vec::new();
        let mut stack = vec![func];
        while let Some(cur) = stack.pop() {
            for &reg in &m.op(cur).regions {
                for &blk in &m.region(reg).blocks {
                    for op in m.block_ops(blk) {
                        let name = m.get_string(m.op(op).name);
                        if name == "memref.alloc" || name == "memref.alloca" {
                            out.push(op);
                        }
                        if !m.op(op).regions.is_empty() {
                            stack.push(op);
                        }
                    }
                }
            }
        }
        out
    };

    let mut eliminated = 0u64;
    for alloc_op in allocs {
        if !ed.module().ops.contains(alloc_op) {
            continue;
        }
        let buf = ed.module().op(alloc_op).results[0].0;
        let mut dead_uses: Vec<OpId> = Vec::new();
        let mut read_or_escaped = false;
        for u in ed.uses().uses_of(buf) {
            let uname = ed.module().get_string(ed.module().op(u.op).name);
            if matches!(uname, "affine.store" | "memref.store") && u.slot == UseSlot::Operand(1) {
                dead_uses.push(u.op);
            } else if uname == "memref.dealloc" && u.slot == UseSlot::Operand(0) {
                dead_uses.push(u.op);
            } else {
                read_or_escaped = true;
                break;
            }
        }
        if read_or_escaped {
            continue;
        }
        for uop in dead_uses {
            if ed.module().ops.contains(uop) {
                ed.erase_op(uop);
            }
        }
        if ed.uses().uses_of(buf).is_empty() {
            ed.erase_op(alloc_op);
            eliminated += 1;
        }
    }
    eliminated
}

// ============================================================================
// Cost-Driven Schedule Analysis & Lowering (1D SIMD vs GPU Launch vs 2D Tiling)
// ============================================================================

fn has_gpu_schedule_attr(ctx: &Context, module: &Module, func: OpId) -> bool {
    let Some(AttrValue::Dict(items, _)) = ctx.get_attr(module.op(func).attrs) else {
        return false;
    };
    let sk = module.attr_key("schedule");
    let Some((_, av)) = items.iter().find(|(k, _)| *k == sk) else {
        return false;
    };
    match ctx.get_attr(*av) {
        Some(AttrValue::Str(s, _)) => module.get_string(*s) == "gpu",
        Some(AttrValue::Id(id, _)) => module.get_ident(*id) == "gpu",
        _ => false,
    }
}

fn int_attr_i64(ctx: &Context, module: &Module, op: OpId, key: &str) -> Option<i64> {
    let AttrValue::Dict(items, _) = ctx.get_attr(module.op(op).attrs)? else {
        return None;
    };
    let k = module.attr_key(key);
    let (_, av) = items.iter().find(|(ik, _)| *ik == k)?;
    match ctx.get_attr(*av)? {
        AttrValue::Int(id, _) => module.get_int(*id).and_then(|n| i64::try_from(n).ok()),
        AttrValue::Typed { value, .. } => match ctx.get_attr(*value)? {
            AttrValue::Int(id, _) => module.get_int(*id).and_then(|n| i64::try_from(n).ok()),
            _ => None,
        },
        _ => None,
    }
}

fn affine_loop_trips(ctx: &Context, module: &Module, op: OpId) -> Option<(i64, i64, i64)> {
    if module.get_string(module.op(op).name) != "affine.for" || !module.op(op).results.is_empty() {
        return None;
    }
    let lb = int_attr_i64(ctx, module, op, "lower_bound")?;
    let ub = int_attr_i64(ctx, module, op, "upper_bound")?;
    let step = int_attr_i64(ctx, module, op, "step").unwrap_or(1);
    if step <= 0 || ub < lb {
        return None;
    }
    Some((lb, ub, step))
}

/// Checks that an `affine.load` / `affine.store` uses the identity 1D map `(d0) -> (d0)` (or no
/// map attr) directly indexed by `iv`!
fn is_identity_1d_affine_access(
    ctx: &Context,
    module: &Module,
    op: OpId,
    iv: ValueId,
    is_store: bool,
) -> Option<(ValueId, TypeId)> {
    let d = module.op(op);
    let (mem_idx, idx_pos) = if is_store { (1, 2) } else { (0, 1) };
    if d.operands.len() != idx_pos + 1 {
        return None;
    }
    let mem = d.operands[mem_idx].value;
    let idx = d.operands[idx_pos].value;
    if idx != iv {
        return None;
    }
    let Type::Memref { elem, dims, .. } = ctx.get_type(module.value(mem).ty.base())? else {
        return None;
    };
    if dims.len() != 1 {
        return None;
    }
    // Check optional `map` attribute is strictly identity `(d0) -> (d0)`.
    if let Some(AttrValue::Dict(items, _)) = ctx.get_attr(d.attrs) {
        let mk = module.attr_key("map");
        if let Some((_, av)) = items.iter().find(|(k, _)| *k == mk) {
            let store = ctx.extension::<AffineStore>();
            let AttrValue::Dialect { payload, .. } = ctx.get_attr(*av)? else {
                return None;
            };
            let (_, id) = payload.to_u32s();
            let map = store.map(crate::parser::dialects::affine::AffineMapId::new(id as i32));
            if map.dims != 1 || map.symbols != 0 || map.results.len() != 1 {
                return None;
            }
            if !matches!(store.expr(map.results[0]), AffineExpr::Dim(0)) {
                return None;
            }
        }
    }
    Some((mem, *elem))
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

fn is_pure_arith_elementwise(name: &str) -> bool {
    matches!(
        name,
        "arith.addi"
            | "arith.subi"
            | "arith.muli"
            | "arith.andi"
            | "arith.ori"
            | "arith.xori"
            | "arith.addf"
            | "arith.subf"
            | "arith.mulf"
            | "arith.divf"
            | "arith.negf"
            | "arith.maximumf"
            | "arith.minimumf"
            | "arith.minsi"
            | "arith.maxsi"
            | "arith.constant"
    )
}

fn preferred_simd_width(ctx: &Context, ty: TypeId) -> Option<u32> {
    match ctx.get_type(ty.base())? {
        Type::Integer(8) => Some(16),
        Type::Integer(16) => Some(8),
        Type::Integer(32) | Type::Float(FloatKind::F32) => Some(8),
        Type::Integer(64) | Type::Float(FloatKind::F64) => Some(4),
        _ => None,
    }
}

struct Parallel1DKernel {
    loop_op: OpId,
    lb: i64,
    ub: i64,
    iv: ValueId,
    elem_ty: TypeId,
    body_ops: Vec<OpId>,
}

/// Checks if `loop_op` is a flat 1D unit-stride parallel `affine.for` kernel whose body consists
/// solely of identity `[%iv]` `affine.load`/`affine.store` and pure elementwise `arith.*` ops.
fn match_parallel_1d_kernel(ctx: &Context, module: &Module, loop_op: OpId) -> Option<Parallel1DKernel> {
    let (lb, ub, step) = affine_loop_trips(ctx, module, loop_op)?;
    if step != 1 || lb != 0 || ub <= 0 {
        return None;
    }
    let reg = *module.op(loop_op).regions.first()?;
    if module.region(reg).blocks.len() != 1 {
        return None;
    }
    let body = module.region(reg).blocks[0];
    let iv = *module.block(body).args.first()?;
    let all_ops: Vec<OpId> = module.block_ops(body).collect();
    if all_ops.len() < 2 {
        return None;
    }
    let last = *all_ops.last()?;
    if module.get_string(module.op(last).name) != "affine.yield" {
        return None;
    }

    let mut elem_ty: Option<TypeId> = None;
    let mut has_store = false;
    let body_ops = all_ops[..all_ops.len() - 1].to_vec();
    for &op in &body_ops {
        let d = module.op(op);
        if !d.regions.is_empty() {
            return None;
        }
        let name = module.get_string(d.name);
        match name {
            "affine.load" => {
                let (mem, ety) = is_identity_1d_affine_access(ctx, module, op, iv, false)?;
                if is_defined_inside(module, mem, loop_op) {
                    return None;
                }
                if let Some(prev) = elem_ty
                    && prev != ety
                {
                    return None;
                }
                elem_ty = Some(ety);
            }
            "affine.store" => {
                let (mem, ety) = is_identity_1d_affine_access(ctx, module, op, iv, true)?;
                if is_defined_inside(module, mem, loop_op) {
                    return None;
                }
                if let Some(prev) = elem_ty
                    && prev != ety
                {
                    return None;
                }
                elem_ty = Some(ety);
                has_store = true;
            }
            other if is_pure_arith_elementwise(other) => {
                if let Some(&(rv, _)) = d.results.first() {
                    let rty = module.value(rv).ty;
                    if let Some(prev) = elem_ty
                        && prev != rty
                    {
                        return None;
                    }
                    elem_ty = Some(rty);
                }
            }
            _ => return None,
        }
    }
    if !has_store {
        return None;
    }
    Some(Parallel1DKernel {
        loop_op,
        lb,
        ub,
        iv,
        elem_ty: elem_ty?,
        body_ops,
    })
}

/// Computes the total element extent of a nested `affine.for` band if depth >= 2.
fn nested_2d_extent(ctx: &Context, module: &Module, outer: OpId) -> Option<i64> {
    let (lb0, ub0, s0) = affine_loop_trips(ctx, module, outer)?;
    let t0 = ((ub0 - lb0) + s0 - 1) / s0;
    let reg = *module.op(outer).regions.first()?;
    let blk = *module.region(reg).blocks.first()?;
    for op in module.block_ops(blk) {
        if let Some((lb1, ub1, s1)) = affine_loop_trips(ctx, module, op) {
            let t1 = ((ub1 - lb1) + s1 - 1) / s1;
            return Some(t0.saturating_mul(t1));
        }
    }
    None
}

fn emit_index_const_before(ed: &mut Editor<'_>, ctx: &Context, before: OpId, val: i64) -> ValueId {
    let idx_ty = ctx.intern_type(Type::Index);
    let id = ed.module().intern_int(i128::from(val));
    let raw = ctx.intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
    let typed = ctx.intern_attr(AttrValue::Typed { value: raw, ty: idx_ty, span: TokenSpanIndex::INVALID });
    let op = ed.create_op_before(ctx, before, "arith.constant", &[], &[idx_ty], &[("value", typed)]);
    ed.module().op(op).results[0].0
}

fn lower_1d_kernel_to_gpu(ed: &mut Editor<'_>, ctx: &Context, k: &Parallel1DKernel) {
    let loc = ed.module().op(k.loop_op).loc;
    ed.set_loc(loc);

    let threads = k.ub.min(256).max(1);
    let blocks = (k.ub + threads - 1) / threads;
    let gx = emit_index_const_before(ed, ctx, k.loop_op, blocks);
    let bx = emit_index_const_before(ed, ctx, k.loop_op, threads);
    let c1 = emit_index_const_before(ed, ctx, k.loop_op, 1);
    let cn = emit_index_const_before(ed, ctx, k.loop_op, k.ub);

    let idx_ty = ctx.intern_type(Type::Index);
    let i1_ty = ctx.intern_type(Type::Integer(1));
    let launch = ed.create_op_before(
        ctx,
        k.loop_op,
        "gpu.launch",
        &[gx, c1, c1, bx, c1, c1],
        &[],
        &[],
    );
    let (_, lblk) = ed.create_region(launch, RegionKind::SsaCfg, &[]);

    let dim_x = ed.module().intern_string("x");
    let dim_attr = ctx.intern_attr(AttrValue::Str(dim_x, TokenSpanIndex::INVALID));
    let gid_op = ed.create_op_at(
        ctx,
        Place::End(lblk),
        "gpu.global_id",
        &[],
        &[idx_ty],
        &[("dim", dim_attr)],
        &[],
    );
    let gid = ed.module().op(gid_op).results[0].0;

    let ult = ed.module().intern_string("ult");
    let pattr = ctx.intern_attr(AttrValue::Str(ult, TokenSpanIndex::INVALID));
    let inb_op = ed.create_op_at(
        ctx,
        Place::End(lblk),
        "arith.cmpi",
        &[gid, cn],
        &[i1_ty],
        &[("predicate", pattr)],
        &[],
    );
    let inb = ed.module().op(inb_op).results[0].0;

    let lreg = ed.module().block(lblk).parent;
    let iblk = ed.create_block(lreg, Some(lblk), &[]);
    let done_blk = ed.create_block(lreg, Some(iblk), &[]);
    ed.create_op_at(
        ctx,
        Place::End(lblk),
        "cf.cond_br",
        &[inb],
        &[],
        &[],
        &[(iblk, &[]), (done_blk, &[])],
    );

    let mut remap: AHashMap<ValueId, ValueId> = AHashMap::new();
    remap.insert(k.iv, gid);

    for &bop in &k.body_ops {
        let (name, operands, res_tys, orig_res, attrs) = {
            let m = ed.module();
            let d = m.op(bop);
            let name = m.get_string(d.name).to_owned();
            let operands: Vec<ValueId> = d
                .operands
                .iter()
                .map(|u| remap.get(&u.value).copied().unwrap_or(u.value))
                .collect();
            let res_tys: Vec<TypeId> = d.results.iter().map(|&(v, _)| m.value(v).ty).collect();
            let orig_res: Vec<ValueId> = d.results.iter().map(|&(v, _)| v).collect();
            let mut attrs = Vec::new();
            if name != "affine.load" && name != "affine.store"
                && let Some(AttrValue::Dict(items, _)) = ctx.get_attr(d.attrs)
            {
                for &(ak, av) in items {
                    attrs.push((m.get_string(ak).to_owned(), av));
                }
            }
            (name, operands, res_tys, orig_res, attrs)
        };
        let target_name = match name.as_str() {
            "affine.load" => "memref.load",
            "affine.store" => "memref.store",
            other => other,
        };
        let attr_refs: Vec<(&str, crate::parser::ir::ids::AttrId)> =
            attrs.iter().map(|(ak, av)| (ak.as_str(), *av)).collect();
        let new_op = ed.create_op_at(ctx, Place::End(iblk), target_name, &operands, &res_tys, &attr_refs, &[]);
        let new_res: Vec<ValueId> = ed.module().op(new_op).results.iter().map(|&(v, _)| v).collect();
        for (o, n) in orig_res.into_iter().zip(new_res.into_iter()) {
            remap.insert(o, n);
        }
    }
    ed.create_op_at(ctx, Place::End(iblk), "cf.br", &[], &[], &[], &[(done_blk, &[])]);
    ed.create_op_at(ctx, Place::End(done_blk), "gpu.terminator", &[], &[], &[], &[]);
    ed.erase_op(k.loop_op);
}

fn lower_1d_kernel_to_cpu_simd(ed: &mut Editor<'_>, ctx: &Context, k: &Parallel1DKernel, width: u32) {
    let loc = ed.module().op(k.loop_op).loc;
    ed.set_loc(loc);

    let idx_ty = ctx.intern_type(Type::Index);
    let vec_ty = ctx.intern_type(Type::Vector {
        elem: k.elem_ty,
        dims: SmallVec::from_slice(&[VecDim::Fixed(width)]),
    });
    let clb = emit_index_const_before(ed, ctx, k.loop_op, k.lb);
    let cub = emit_index_const_before(ed, ctx, k.loop_op, k.ub);
    let cw = emit_index_const_before(ed, ctx, k.loop_op, i64::from(width));

    let vfor = ed.create_op_before(ctx, k.loop_op, "scf.for", &[clb, cub, cw], &[], &[]);
    let (_, vblk) = ed.create_region(vfor, RegionKind::SsaCfg, &[idx_ty]);
    let viv = ed.module().block(vblk).args[0];

    let mut vmap: AHashMap<ValueId, ValueId> = AHashMap::new();
    let mut splatted: AHashMap<ValueId, ValueId> = AHashMap::new();

    for &bop in &k.body_ops {
        let (name, operands, orig_res, res_ty, attrs) = {
            let m = ed.module();
            let d = m.op(bop);
            let name = m.get_string(d.name).to_owned();
            let operands: Vec<ValueId> = d.operands.iter().map(|u| u.value).collect();
            let orig_res = d.results.first().map(|&(v, _)| v);
            let res_ty = orig_res.map(|v| m.value(v).ty);
            let mut attrs = Vec::new();
            if name != "affine.load" && name != "affine.store"
                && let Some(AttrValue::Dict(items, _)) = ctx.get_attr(d.attrs)
            {
                for &(ak, av) in items {
                    attrs.push((m.get_string(ak).to_owned(), av));
                }
            }
            (name, operands, orig_res, res_ty, attrs)
        };

        match name.as_str() {
            "affine.load" => {
                let mem = operands[0];
                let ld = ed.create_op_at(ctx, Place::End(vblk), "vector.load", &[mem, viv], &[vec_ty], &[], &[]);
                if let Some(ores) = orig_res {
                    vmap.insert(ores, ed.module().op(ld).results[0].0);
                }
            }
            "affine.store" => {
                let val = operands[0];
                let mem = operands[1];
                let vval = if let Some(&v) = vmap.get(&val) {
                    v
                } else if let Some(&v) = splatted.get(&val) {
                    v
                } else {
                    let sp = ed.create_op_at(ctx, Place::End(vblk), "vector.splat", &[val], &[vec_ty], &[], &[]);
                    let sv = ed.module().op(sp).results[0].0;
                    splatted.insert(val, sv);
                    sv
                };
                ed.create_op_at(ctx, Place::End(vblk), "vector.store", &[vval, mem, viv], &[], &[], &[]);
            }
            "arith.constant" => {
                let attr_refs: Vec<(&str, crate::parser::ir::ids::AttrId)> =
                    attrs.iter().map(|(ak, av)| (ak.as_str(), *av)).collect();
                let st = res_ty.unwrap_or(k.elem_ty);
                let c = ed.create_op_at(ctx, Place::End(vblk), "arith.constant", &[], &[st], &attr_refs, &[]);
                let cv = ed.module().op(c).results[0].0;
                let sp = ed.create_op_at(ctx, Place::End(vblk), "vector.splat", &[cv], &[vec_ty], &[], &[]);
                if let Some(ores) = orig_res {
                    vmap.insert(ores, ed.module().op(sp).results[0].0);
                }
            }
            other => {
                let mut vops = Vec::with_capacity(operands.len());
                for ov in operands {
                    if let Some(&v) = vmap.get(&ov) {
                        vops.push(v);
                    } else if let Some(&v) = splatted.get(&ov) {
                        vops.push(v);
                    } else {
                        let sp = ed.create_op_at(ctx, Place::End(vblk), "vector.splat", &[ov], &[vec_ty], &[], &[]);
                        let sv = ed.module().op(sp).results[0].0;
                        splatted.insert(ov, sv);
                        vops.push(sv);
                    }
                }
                let attr_refs: Vec<(&str, crate::parser::ir::ids::AttrId)> =
                    attrs.iter().map(|(ak, av)| (ak.as_str(), *av)).collect();
                let new_op = ed.create_op_at(ctx, Place::End(vblk), other, &vops, &[vec_ty], &attr_refs, &[]);
                if let Some(ores) = orig_res {
                    vmap.insert(ores, ed.module().op(new_op).results[0].0);
                }
            }
        }
    }
    ed.create_op_at(ctx, Place::End(vblk), "scf.yield", &[], &[], &[], &[]);
    ed.erase_op(k.loop_op);
}

fn schedule_func_nests(
    ed: &mut Editor<'_>,
    ctx: &Context,
    func: OpId,
    is_gpu_target: bool,
    explicit_gpu: bool,
) -> (u64, u64, bool) {
    let mut gpu_launches = 0u64;
    let mut simd_loops = 0u64;
    let mut has_big_2d = false;

    let top_loops: Vec<OpId> = {
        let m = ed.module();
        let Some(&reg) = m.op(func).regions.first() else {
            return (0, 0, false);
        };
        let mut out = Vec::new();
        for &blk in &m.region(reg).blocks {
            for op in m.block_ops(blk) {
                if m.get_string(m.op(op).name) == "affine.for" {
                    out.push(op);
                }
            }
        }
        out
    };

    for loop_op in top_loops {
        if !ed.module().ops.contains(loop_op) {
            continue;
        }
        if let Some(ext) = nested_2d_extent(ctx, ed.module(), loop_op) {
            if ext >= CPU_TILE_MIN_ELEMENTS {
                has_big_2d = true;
            }
            continue;
        }
        if let Some(kernel) = match_parallel_1d_kernel(ctx, ed.module(), loop_op) {
            let gpu_min = if explicit_gpu {
                GPU_EXPLICIT_MIN_ELEMENTS
            } else {
                GPU_AUTO_MIN_ELEMENTS
            };
            if (is_gpu_target || explicit_gpu) && kernel.ub >= gpu_min {
                lower_1d_kernel_to_gpu(ed, ctx, &kernel);
                gpu_launches += 1;
            } else if let Some(w) = preferred_simd_width(ctx, kernel.elem_ty)
                && kernel.ub >= i64::from(w)
                && kernel.ub % i64::from(w) == 0
            {
                lower_1d_kernel_to_cpu_simd(ed, ctx, &kernel, w);
                simd_loops += 1;
            }
        }
    }

    (gpu_launches, simd_loops, has_big_2d)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

    use crate::{
        parser::{
            ir::dumper::Writer,
            pass::{PassManager, PassRegistry, Pipeline},
            passes::register_standard,
        },
        testing::convert::run,
    };

    fn run_pipeline(src: &str, spec: &str) -> String {
        let mut c = run(src);
        assert!(!c.has_error, "parse/convert error: {}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let codes = dark_lang_diagnostics::code_registry();
        let mut reg = PassRegistry::new();
        register_standard(&mut reg);
        let pipeline = Pipeline::parse(spec, &reg).expect("parse pipeline");
        let mut pm = PassManager::new();
        pm.set_pipeline(pipeline);
        let res = pm.run(&c.ctx, &mut c.module, &consumer, &codes);
        assert!(res.is_ok(), "pipeline `{spec}` failed: {}", capture.take());
        let mut out = String::new();
        Writer::new(&mut out).write_module(&c.ctx, &c.module).unwrap();
        out
    }

    #[test]
    fn shaped_map_zip_fuses_deletes_temp_buffer_and_vectorizes_on_cpu() {
        let src = r#"
func.func @map_then_scale(%a: memref<64xf32>, %b: memref<64xf32>, %out: memref<64xf32> {mut}, %k: f32) {
  %tmp = memref.alloc() : memref<64xf32>
  affine.for %i = 0 to 64 {
    %x = affine.load %a[%i] : memref<64xf32>
    %y = affine.load %b[%i] : memref<64xf32>
    %s = arith.addf %x, %y : f32
    affine.store %s, %tmp[%i] : memref<64xf32>
  }
  affine.for %j = 0 to 64 {
    %v = affine.load %tmp[%j] : memref<64xf32>
    %r = arith.mulf %v, %k : f32
    affine.store %r, %out[%j] : memref<64xf32>
  }
  memref.dealloc %tmp : memref<64xf32>
  func.return
}
"#;
        let out = run_pipeline(src, "shaped-schedule, verify-structure, verify-types");
        assert!(
            !out.contains("memref.alloc"),
            "expected fused temporary buffer to be eliminated:\n{out}"
        );
        assert!(
            out.contains("vector.load") && out.contains("vector<8xf32>") && out.contains("vector.store"),
            "expected fused kernel to vectorize to 8-wide f32 SIMD:\n{out}"
        );
    }

    #[test]
    fn shaped_2d_transpose_and_map_interchanges_and_tiles_for_cache() {
        let src = r#"
func.func @transpose_add(%a: memref<64x64xf32>, %b: memref<64x64xf32>, %out: memref<64x64xf32> {mut}) {
  affine.for %i = 0 to 64 {
    affine.for %j = 0 to 64 {
      %x = affine.load %a[%i, %j] : memref<64x64xf32>
      %y = affine.load %b[%j, %i] : memref<64x64xf32>
      %s = arith.addf %x, %y : f32
      affine.store %s, %out[%i, %j] : memref<64x64xf32>
    }
  }
  func.return
}
"#;
        let out = run_pipeline(src, "shaped-schedule, verify-structure, verify-types");
        assert!(
            out.contains("step 32") && out.matches("affine.for").count() == 4,
            "expected 2D nest above L1 threshold to be cache-tiled (step 32):\n{out}"
        );
    }

    #[test]
    fn shaped_gpu_schedule_fuses_and_lowers_to_gpu_launch_kernel() {
        let src = r#"
func.func @saxpy_gpu(%a: memref<1024xf32>, %b: memref<1024xf32>, %out: memref<1024xf32> {mut}, %k: f32)
    attributes {schedule = "gpu"} {
  %tmp = memref.alloc() : memref<1024xf32>
  affine.for %i = 0 to 1024 {
    %x = affine.load %a[%i] : memref<1024xf32>
    %p = arith.mulf %x, %k : f32
    affine.store %p, %tmp[%i] : memref<1024xf32>
  }
  affine.for %j = 0 to 1024 {
    %t = affine.load %tmp[%j] : memref<1024xf32>
    %y = affine.load %b[%j] : memref<1024xf32>
    %s = arith.addf %t, %y : f32
    affine.store %s, %out[%j] : memref<1024xf32>
  }
  memref.dealloc %tmp : memref<1024xf32>
  func.return
}
"#;
        let out = run_pipeline(src, "shaped-schedule, verify-structure, verify-types");
        assert!(!out.contains("memref.alloc"), "expected temp buffer eliminated:\n{out}");
        assert!(out.contains("gpu.launch"), "expected GPU launch kernel:\n{out}");
        assert!(out.contains("gpu.global_id"), "expected gpu.global_id indexing:\n{out}");
        assert!(!out.contains("schedule ="), "expected temporary schedule attr stripped:\n{out}");
    }
}
