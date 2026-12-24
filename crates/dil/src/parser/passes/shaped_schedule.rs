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
        // Fast check: only run when the module contains `affine.for`, `scf.for`, or `scf.parallel`.
        let (has_affine, has_scf_for, has_scf_parallel) = {
            let m = cx.module();
            let mut af = false;
            let mut sf = false;
            let mut sp = false;
            for (id, op) in m.ops.iter() {
                if op.parent.is_valid() || id == m.root {
                    match m.get_string(op.name) {
                        "affine.for" => af = true,
                        "scf.for" => sf = true,
                        "scf.parallel" => sp = true,
                        _ => {}
                    }
                    if af && sf && sp {
                        break;
                    }
                }
            }
            (af, sf, sp)
        };
        if !has_affine && !has_scf_for && !has_scf_parallel {
            return Ok(());
        }

        // 1. Producer-consumer fusion + scalar replacement (register promotion of fused temps).
        if has_affine {
            affine_opt::fusion().run(cx, target)?;
            affine_opt::scalar_replacement().run(cx, target)?;
        }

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
        if !is_gpu_target && has_affine {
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

fn preferred_simd_width(ctx: &Context, module: &Module, ty: TypeId) -> Option<u32> {
    use dark_lang_features::simd::VecExt;
    let target_bits = match module.target.vec_ext {
        VecExt::Avx512F | VecExt::Avx512Bw => 512,
        VecExt::Simd128 | VecExt::None => 128,
        // AVX/AVX2: 256-bit native; NEON/SSE2: 2x128-bit dual-issue = 256-bit for 32/64-bit lanes.
        _ => 256,
    };
    let elem_bits = match ctx.get_type(ty.base())? {
        Type::Integer(bits @ (8 | 16 | 32 | 64)) => *bits,
        Type::Float(FloatKind::F32) => 32,
        Type::Float(FloatKind::F64) => 64,
        _ => return None,
    };
    let mut w = (target_bits / elem_bits).max(2);
    // Keep narrow integer vectors within 16 lanes unless AVX-512.
    if elem_bits <= 16 && target_bits <= 256 {
        w = w.min(128 / elem_bits);
    }
    Some(w)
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
/// Also recognizes narrow-element (`i8`/`i16`) load -> `extui`/`extsi` -> modular arithmetic
/// (`addi`/`subi`/`muli`/`andi`/`ori`/`xori`) -> `trunci` -> store patterns and narrows the
/// entire SIMD pipeline directly to `i8`/`i16` lanes (2x-4x higher SIMD throughput).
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
    let mut has_narrow_cast = false;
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
            "arith.extui" | "arith.extsi" | "arith.trunci" => {
                has_narrow_cast = true;
            }
            other if is_pure_arith_elementwise(other) => {}
            _ => return None,
        }
    }
    if !has_store {
        return None;
    }
    let elem_ty = elem_ty?;
    // Verify arithmetic op types: either exact `elem_ty`, OR if `has_narrow_cast` and `elem_ty` is
    // `i8`/`i16`, all arithmetic ops must be bit-exact modular ops (`addi`/`subi`/`muli`/`andi`/`ori`/`xori`/`constant`)
    // operating on widened integers and truncated back to `elem_ty` before store!
    if has_narrow_cast {
        let narrow_bits = match ctx.get_type(elem_ty.base())? {
            Type::Integer(b @ (8 | 16)) => *b,
            _ => return None,
        };
        for &op in &body_ops {
            let d = module.op(op);
            let name = module.get_string(d.name);
            match name {
                "affine.load" | "affine.store" => {}
                "arith.extui" | "arith.extsi" => {
                    if d.operands.len() != 1 || d.results.len() != 1 {
                        return None;
                    }
                    if module.value(d.operands[0].value).ty != elem_ty {
                        return None;
                    }
                }
                "arith.trunci" => {
                    if d.operands.len() != 1 || d.results.len() != 1 {
                        return None;
                    }
                    if module.value(d.results[0].0).ty != elem_ty {
                        return None;
                    }
                }
                "arith.addi" | "arith.subi" | "arith.muli" | "arith.andi" | "arith.ori"
                | "arith.xori" => {
                    let rty = module.value(d.results.first()?.0).ty;
                    match ctx.get_type(rty.base())? {
                        Type::Integer(b) if *b >= narrow_bits => {}
                        _ => return None,
                    }
                }
                "arith.constant" => {
                    let rty = module.value(d.results.first()?.0).ty;
                    match ctx.get_type(rty.base())? {
                        Type::Integer(b) if *b >= narrow_bits => {}
                        _ => return None,
                    }
                }
                _ => return None,
            }
        }
    } else {
        for &op in &body_ops {
            let d = module.op(op);
            let name = module.get_string(d.name);
            if is_pure_arith_elementwise(name)
                && let Some(&(rv, _)) = d.results.first()
                && module.value(rv).ty != elem_ty
            {
                return None;
            }
        }
    }
    Some(Parallel1DKernel {
        loop_op,
        lb,
        ub,
        iv,
        elem_ty,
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
    let buffers = collect_gpu_buffers(ed, ctx, k.loop_op, k.loop_op, &k.body_ops);
    let mut launch_ops = vec![gx, c1, c1, bx, c1, c1];
    launch_ops.extend_from_slice(&buffers);
    let launch = ed.create_op_before(
        ctx,
        k.loop_op,
        "gpu.launch",
        &launch_ops,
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
    let w64 = i64::from(width);
    let vec_end_val = k.lb + ((k.ub - k.lb) / w64) * w64;
    let clb = emit_index_const_before(ed, ctx, k.loop_op, k.lb);
    let cvec_end = emit_index_const_before(ed, ctx, k.loop_op, vec_end_val);
    let cw = emit_index_const_before(ed, ctx, k.loop_op, w64);

    let vfor = ed.create_op_before(ctx, k.loop_op, "scf.for", &[clb, cvec_end, cw], &[], &[]);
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
                    // Hoist loop-invariant splat BEFORE `vfor`!
                    let sp = ed.create_op_before(ctx, vfor, "vector.splat", &[val], &[vec_ty], &[]);
                    let sv = ed.module().op(sp).results[0].0;
                    splatted.insert(val, sv);
                    sv
                };
                ed.create_op_at(ctx, Place::End(vblk), "vector.store", &[vval, mem, viv], &[], &[], &[]);
            }
            "arith.extui" | "arith.extsi" | "arith.trunci" => {
                // Narrowing identity: `trunci(ext(x) op ext(y)) == x op y` directly in `vec_ty`!
                let src = operands[0];
                let mapped = if let Some(&v) = vmap.get(&src) {
                    v
                } else if let Some(&v) = splatted.get(&src) {
                    v
                } else {
                    let narrowed_scalar = if ed.module().value(src).ty != k.elem_ty {
                        let tr = ed.create_op_before(ctx, vfor, "arith.trunci", &[src], &[k.elem_ty], &[]);
                        ed.module().op(tr).results[0].0
                    } else {
                        src
                    };
                    let sp = ed.create_op_before(ctx, vfor, "vector.splat", &[narrowed_scalar], &[vec_ty], &[]);
                    let sv = ed.module().op(sp).results[0].0;
                    splatted.insert(src, sv);
                    sv
                };
                if let Some(ores) = orig_res {
                    vmap.insert(ores, mapped);
                }
            }
            "arith.constant" => {
                let attr_refs: Vec<(&str, crate::parser::ir::ids::AttrId)> =
                    attrs.iter().map(|(ak, av)| (ak.as_str(), *av)).collect();
                let st = res_ty.unwrap_or(k.elem_ty);
                // Hoist constant & its splat BEFORE `vfor` (narrowing constant to `k.elem_ty` if needed)!
                let c = ed.create_op_before(ctx, vfor, "arith.constant", &[], &[st], &attr_refs);
                let mut cv = ed.module().op(c).results[0].0;
                if st != k.elem_ty {
                    let tr = ed.create_op_before(ctx, vfor, "arith.trunci", &[cv], &[k.elem_ty], &[]);
                    cv = ed.module().op(tr).results[0].0;
                }
                let sp = ed.create_op_before(ctx, vfor, "vector.splat", &[cv], &[vec_ty], &[]);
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
                        // Hoist loop-invariant operand splat BEFORE `vfor` (narrowing if wider int)!
                        let mut scalar_v = ov;
                        if ed.module().value(scalar_v).ty != k.elem_ty {
                            let tr = ed.create_op_before(ctx, vfor, "arith.trunci", &[scalar_v], &[k.elem_ty], &[]);
                            scalar_v = ed.module().op(tr).results[0].0;
                        }
                        let sp = ed.create_op_before(ctx, vfor, "vector.splat", &[scalar_v], &[vec_ty], &[]);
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

    // Emit scalar tail loop for remaining `vec_end_val .. k.ub` when `N` is not a multiple of `width`.
    if vec_end_val < k.ub {
        let cub = emit_index_const_before(ed, ctx, k.loop_op, k.ub);
        let c1 = emit_index_const_before(ed, ctx, k.loop_op, 1);
        let tfor = ed.create_op_before(ctx, k.loop_op, "scf.for", &[cvec_end, cub, c1], &[], &[]);
        let (_, tblk) = ed.create_region(tfor, RegionKind::SsaCfg, &[idx_ty]);
        let tiv = ed.module().block(tblk).args[0];
        let mut smap: AHashMap<ValueId, ValueId> = AHashMap::new();
        smap.insert(k.iv, tiv);
        for &bop in &k.body_ops {
            let (name, operands, res_tys, orig_res, attrs) = {
                let m = ed.module();
                let d = m.op(bop);
                let name = m.get_string(d.name).to_owned();
                let operands: Vec<ValueId> = d
                    .operands
                    .iter()
                    .map(|u| smap.get(&u.value).copied().unwrap_or(u.value))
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
            let new_op = ed.create_op_at(ctx, Place::End(tblk), target_name, &operands, &res_tys, &attr_refs, &[]);
            let new_res: Vec<ValueId> = ed.module().op(new_op).results.iter().map(|&(v, _)| v).collect();
            for (o, n) in orig_res.into_iter().zip(new_res.into_iter()) {
                smap.insert(o, n);
            }
        }
        ed.create_op_at(ctx, Place::End(tblk), "scf.yield", &[], &[], &[], &[]);
    }

    ed.erase_op(k.loop_op);
}

/// Recognizes and vectorizes flat 1D dynamic `scf.for` horizontal reductions:
/// `scf.for %i = %lb to %ub step 1 iter_args(%acc = %init) -> (T)`
/// with unit-stride `memref.load` + pure elementwise arith + associative reduction (`addi`/`muli`/`minsi`/`maxsi`/`addf`/`mulf`).
fn vectorize_scf_1d_reductions(ed: &mut Editor<'_>, ctx: &Context, func: OpId) -> u64 {
    struct RedPlan {
        for_op: OpId,
        lb: ValueId,
        ub: ValueId,
        init: ValueId,
        acc_ty: TypeId,
        width: u32,
        red_op_name: &'static str,
        vec_kind: &'static str,
        body_ops: Vec<OpId>,
        contrib_val: ValueId,
    }

    let const_idx = |m: &Module, v: ValueId| -> Option<i64> {
        let ValueDef::OpResult { op } = m.value(v).def else { return None };
        if m.get_string(m.op(op).name) != "arith.constant" { return None; }
        int_attr_i64(ctx, m, op, "value")
    };

    let plans: Vec<RedPlan> = {
        let m = ed.module();
        let Some(&reg) = m.op(func).regions.first() else { return 0 };
        let mut out = Vec::new();
        for &blk in &m.region(reg).blocks {
            for op in m.block_ops(blk) {
                let d = m.op(op);
                if m.get_string(d.name) != "scf.for"
                    || d.operands.len() != 4
                    || d.results.len() != 1
                    || d.regions.len() != 1
                {
                    continue;
                }
                let (lb, ub, step, init) = (
                    d.operands[0].value,
                    d.operands[1].value,
                    d.operands[2].value,
                    d.operands[3].value,
                );
                if const_idx(m, step) != Some(1) {
                    continue;
                }
                let lreg = d.regions[0];
                if m.region(lreg).blocks.len() != 1 {
                    continue;
                }
                let lblk = m.region(lreg).blocks[0];
                if m.block(lblk).args.len() != 2 {
                    continue;
                }
                let (iv, acc_arg) = (m.block(lblk).args[0], m.block(lblk).args[1]);
                let acc_ty = m.value(acc_arg).ty;
                let Some(width) = preferred_simd_width(ctx, m, acc_ty) else { continue };
                if let (Some(lbc), Some(ubc)) = (const_idx(m, lb), const_idx(m, ub))
                    && ubc - lbc < i64::from(width)
                {
                    continue;
                }
                let bops: Vec<OpId> = m.block_ops(lblk).collect();
                if bops.len() < 3 {
                    continue;
                }
                let yop = *bops.last().unwrap();
                if m.get_string(m.op(yop).name) != "scf.yield" || m.op(yop).operands.len() != 1 {
                    continue;
                }
                let red_op = bops[bops.len() - 2];
                let rd = m.op(red_op);
                if rd.results.len() != 1
                    || rd.results[0].0 != m.op(yop).operands[0].value
                    || rd.operands.len() != 2
                {
                    continue;
                }
                let (red_op_name, vec_kind) = match m.get_string(rd.name) {
                    "arith.addi" => ("arith.addi", "add"),
                    "arith.muli" => ("arith.muli", "mul"),
                    "arith.minsi" => ("arith.minsi", "minsi"),
                    "arith.maxsi" => ("arith.maxsi", "maxsi"),
                    "arith.addf" => ("arith.addf", "add"),
                    "arith.mulf" => ("arith.mulf", "mul"),
                    _ => continue,
                };
                let contrib_val = if rd.operands[0].value == acc_arg {
                    rd.operands[1].value
                } else if rd.operands[1].value == acc_arg {
                    rd.operands[0].value
                } else {
                    continue;
                };
                let body_ops = bops[..bops.len() - 2].to_vec();
                let mut has_load = false;
                let mut valid = true;
                for &bop in &body_ops {
                    let bd = m.op(bop);
                    if !bd.regions.is_empty() || bd.results.len() != 1 {
                        valid = false;
                        break;
                    }
                    let bname = m.get_string(bd.name);
                    if bname == "memref.load" {
                        if bd.operands.len() != 2
                            || bd.operands[1].value != iv
                            || is_defined_inside(m, bd.operands[0].value, op)
                            || m.value(bd.results[0].0).ty != acc_ty
                        {
                            valid = false;
                            break;
                        }
                        if !matches!(
                            ctx.get_type(m.value(bd.operands[0].value).ty.base()),
                            Some(Type::Memref { dims, attrs, .. }) if dims.len() == 1 && !dark_lang_common::index::Index::is_valid(attrs)
                        ) {
                            valid = false;
                            break;
                        }
                        has_load = true;
                    } else if is_pure_arith_elementwise(bname) {
                        if m.value(bd.results[0].0).ty != acc_ty
                            || bd.operands.iter().any(|u| u.value == acc_arg || u.value == iv)
                        {
                            valid = false;
                            break;
                        }
                    } else {
                        valid = false;
                        break;
                    }
                }
                if !valid || !has_load {
                    continue;
                }
                out.push(RedPlan {
                    for_op: op,
                    lb,
                    ub,
                    init,
                    acc_ty,
                    width,
                    red_op_name,
                    vec_kind,
                    body_ops,
                    contrib_val,
                });
            }
        }
        out
    };

    let mut count = 0u64;
    for p in plans {
        if !ed.module().ops.contains(p.for_op) {
            continue;
        }
        let loc = ed.module().op(p.for_op).loc;
        ed.set_loc(loc);
        let idx_ty = ctx.intern_type(Type::Index);
        let vec_ty = ctx.intern_type(Type::Vector {
            elem: p.acc_ty,
            dims: SmallVec::from_slice(&[VecDim::Fixed(p.width)]),
        });

        // Compute `vec_end = lb + ((ub - lb) / W) * W` safely for dynamic `ub`.
        let cw = emit_index_const_before(ed, ctx, p.for_op, i64::from(p.width));
        let diff_op = ed.create_op_before(ctx, p.for_op, "arith.subi", &[p.ub, p.lb], &[idx_ty], &[]);
        let diff = ed.module().op(diff_op).results[0].0;
        let rem_op = ed.create_op_before(ctx, p.for_op, "arith.remui", &[diff, cw], &[idx_ty], &[]);
        let rem = ed.module().op(rem_op).results[0].0;
        let vec_end_op = ed.create_op_before(ctx, p.for_op, "arith.subi", &[p.ub, rem], &[idx_ty], &[]);
        let vec_end = ed.module().op(vec_end_op).results[0].0;

        // Neutral scalar + splat for vector accumulator.
        let neutral_scalar = match ctx.get_type(p.acc_ty.base()) {
            Some(Type::Integer(bits)) => {
                let bits = (*bits).min(64);
                let nv: i128 = match p.vec_kind {
                    "add" => 0,
                    "mul" => 1,
                    "minsi" => (1i128 << (bits - 1)) - 1,
                    "maxsi" => -(1i128 << (bits - 1)),
                    _ => continue,
                };
                let id = ed.module().intern_int(nv);
                let raw = ctx.intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
                let typed = ctx.intern_attr(AttrValue::Typed { value: raw, ty: p.acc_ty, span: TokenSpanIndex::INVALID });
                let cop = ed.create_op_before(ctx, p.for_op, "arith.constant", &[], &[p.acc_ty], &[("value", typed)]);
                ed.module().op(cop).results[0].0
            }
            Some(Type::Float(_)) => {
                let nv = if p.vec_kind == "mul" { 1i64 } else { 0i64 };
                let real = dark_lang_common::value_store::Real::new(
                    rug::Integer::from(nv),
                    rug::Integer::from(0),
                    true,
                );
                let rid = ed.module().buf.value_store.intern_real(real);
                let raw = ctx.intern_attr(AttrValue::Real(rid, TokenSpanIndex::INVALID));
                let typed = ctx.intern_attr(AttrValue::Typed { value: raw, ty: p.acc_ty, span: TokenSpanIndex::INVALID });
                let cop = ed.create_op_before(ctx, p.for_op, "arith.constant", &[], &[p.acc_ty], &[("value", typed)]);
                ed.module().op(cop).results[0].0
            }
            _ => continue,
        };
        let nsp = ed.create_op_before(ctx, p.for_op, "vector.splat", &[neutral_scalar], &[vec_ty], &[]);
        let neutral_vec = ed.module().op(nsp).results[0].0;

        let vfor = ed.create_op_before(
            ctx,
            p.for_op,
            "scf.for",
            &[p.lb, vec_end, cw, neutral_vec],
            &[vec_ty],
            &[],
        );
        let vfor_res = ed.module().op(vfor).results[0].0;
        let (_, vblk) = ed.create_region(vfor, RegionKind::SsaCfg, &[idx_ty, vec_ty]);
        let viv = ed.module().block(vblk).args[0];
        let vacc = ed.module().block(vblk).args[1];

        let mut vmap: AHashMap<ValueId, ValueId> = AHashMap::new();
        let mut splatted: AHashMap<ValueId, ValueId> = AHashMap::new();
        for &bop in &p.body_ops {
            let (name, operands, orig_res, attrs) = {
                let m = ed.module();
                let d = m.op(bop);
                let name = m.get_string(d.name).to_owned();
                let operands: Vec<ValueId> = d.operands.iter().map(|u| u.value).collect();
                let orig_res = d.results[0].0;
                let mut attrs = Vec::new();
                if name != "memref.load"
                    && let Some(AttrValue::Dict(items, _)) = ctx.get_attr(d.attrs)
                {
                    for &(ak, av) in items {
                        attrs.push((m.get_string(ak).to_owned(), av));
                    }
                }
                (name, operands, orig_res, attrs)
            };
            match name.as_str() {
                "memref.load" => {
                    let ld = ed.create_op_at(ctx, Place::End(vblk), "vector.load", &[operands[0], viv], &[vec_ty], &[], &[]);
                    vmap.insert(orig_res, ed.module().op(ld).results[0].0);
                }
                "arith.constant" => {
                    let attr_refs: Vec<(&str, crate::parser::ir::ids::AttrId)> =
                        attrs.iter().map(|(ak, av)| (ak.as_str(), *av)).collect();
                    let c = ed.create_op_before(ctx, vfor, "arith.constant", &[], &[p.acc_ty], &attr_refs);
                    let cv = ed.module().op(c).results[0].0;
                    let sp = ed.create_op_before(ctx, vfor, "vector.splat", &[cv], &[vec_ty], &[]);
                    vmap.insert(orig_res, ed.module().op(sp).results[0].0);
                }
                other => {
                    let mut vops = Vec::with_capacity(operands.len());
                    for ov in operands {
                        if let Some(&v) = vmap.get(&ov) {
                            vops.push(v);
                        } else if let Some(&v) = splatted.get(&ov) {
                            vops.push(v);
                        } else {
                            let sp = ed.create_op_before(ctx, vfor, "vector.splat", &[ov], &[vec_ty], &[]);
                            let sv = ed.module().op(sp).results[0].0;
                            splatted.insert(ov, sv);
                            vops.push(sv);
                        }
                    }
                    let attr_refs: Vec<(&str, crate::parser::ir::ids::AttrId)> =
                        attrs.iter().map(|(ak, av)| (ak.as_str(), *av)).collect();
                    let nop = ed.create_op_at(ctx, Place::End(vblk), other, &vops, &[vec_ty], &attr_refs, &[]);
                    vmap.insert(orig_res, ed.module().op(nop).results[0].0);
                }
            }
        }
        let vcontrib = *vmap.get(&p.contrib_val).unwrap();
        let vnext_op = ed.create_op_at(ctx, Place::End(vblk), p.red_op_name, &[vacc, vcontrib], &[vec_ty], &[], &[]);
        let vnext = ed.module().op(vnext_op).results[0].0;
        ed.create_op_at(ctx, Place::End(vblk), "scf.yield", &[vnext], &[], &[], &[]);

        // Horizontal reduction + combine with `%init`, then repurpose `p.for_op` as scalar tail!
        let rk = ed.module().intern_string(p.vec_kind);
        let kattr = ctx.intern_attr(AttrValue::Str(rk, TokenSpanIndex::INVALID));
        let vred_op = ed.create_op_before(ctx, p.for_op, "vector.reduction", &[vfor_res], &[p.acc_ty], &[("kind", kattr)]);
        let vred = ed.module().op(vred_op).results[0].0;
        let comb_op = ed.create_op_before(ctx, p.for_op, p.red_op_name, &[p.init, vred], &[p.acc_ty], &[]);
        let combined = ed.module().op(comb_op).results[0].0;
        ed.set_operand(p.for_op, 0, vec_end);
        ed.set_operand(p.for_op, 3, combined);
        count += 1;
    }
    count
}

#[derive(Clone, Copy)]
enum BoundExpr {
    Const(i64),
    Val(ValueId),
}

impl BoundExpr {
    fn materialize(self, ed: &mut Editor<'_>, ctx: &Context, before: OpId) -> ValueId {
        match self {
            BoundExpr::Const(n) => emit_index_const_before(ed, ctx, before, n),
            BoundExpr::Val(v) => v,
        }
    }
}

/// Extracts `(lb, ub, step)` from a static- or dynamic-bound `affine.for` with no loop results.
fn affine_for_bounds(ctx: &Context, module: &Module, op: OpId) -> Option<(BoundExpr, BoundExpr, i64)> {
    let d = module.op(op);
    if module.get_string(d.name) != "affine.for" || !d.results.is_empty() {
        return None;
    }
    let step = int_attr_i64(ctx, module, op, "step").unwrap_or(1);
    if step != 1 {
        return None;
    }
    let lb_static = int_attr_i64(ctx, module, op, "lower_bound");
    let ub_static = int_attr_i64(ctx, module, op, "upper_bound");
    let mut op_idx = 0usize;
    let lb = match lb_static {
        Some(n) => BoundExpr::Const(n),
        None => {
            let v = d.operands.get(op_idx)?.value;
            op_idx += 1;
            BoundExpr::Val(v)
        }
    };
    let ub = match ub_static {
        Some(n) => BoundExpr::Const(n),
        None => {
            let v = d.operands.get(op_idx)?.value;
            BoundExpr::Val(v)
        }
    };
    Some((lb, ub, step))
}

fn is_gpu_safe_pure_op(name: &str) -> bool {
    name.starts_with("arith.")
        || name.starts_with("math.")
        || name.starts_with("llvm.intr.")
        || matches!(
            name,
            "memref.dim"
                | "memref.as_ptr"
                | "index.castu"
                | "index.casts"
                | "index.add"
                | "index.sub"
                | "index.mul"
                | "llvm.mlir.addressof"
                | "llvm.getelementptr"
                | "llvm.extractvalue"
                | "struct.extract"
                | "cf.cond_br"
                | "cf.br"
                | "cf.panic"
                | "cf.assert"
                | "contract.requires"
                | "contract.ensures"
                | "scf.yield"
                | "scf.execute_region"
        )
}

/// Identifies a loop-invariant memory buffer or struct field root so that struct-field accesses
/// (e.g. `self.dims[1]` with `derefs = 0`) never falsely alias dereferenced buffers stored in a
/// struct field (e.g. `self.data[idx]` with `derefs = 1, field_attr = Some(gep_attrs)`).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct MemRoot {
    base: ValueId,
    derefs: u8,
    field_attr: Option<crate::parser::ir::ids::AttrId>,
}

/// Traces a memref or pointer value back to its loop-invariant root (stripping `memref.as_ptr`,
/// `llvm.getelementptr`, `scf.execute_region` yields, and loads of invariant descriptor slots).
fn trace_mem_root(module: &Module, mut v: ValueId, loop_op: OpId) -> Option<MemRoot> {
    let mut derefs = 0u8;
    let mut field_attr = None;
    for _ in 0..12 {
        match module.value(v).def {
            ValueDef::OpResult { op, .. } if is_defined_inside(module, v, loop_op) => {
                let d = module.op(op);
                match module.get_string(d.name) {
                    "memref.as_ptr" => {
                        v = d.operands.first()?.value;
                    }
                    "llvm.getelementptr" => {
                        if field_attr.is_none() && d.operands.len() == 1 {
                            field_attr = Some(d.attrs);
                        }
                        v = d.operands.first()?.value;
                    }
                    "llvm.load" => {
                        // Loading a memref descriptor or pointer from an invariant env/alloca slot.
                        derefs = derefs.saturating_add(1);
                        let src = d.operands.first()?.value;
                        if !is_defined_inside(module, src, loop_op) {
                            return Some(MemRoot { base: src, derefs, field_attr });
                        }
                        v = src;
                    }
                    "scf.execute_region" => {
                        // Trace through the region's `scf.yield` operand.
                        let reg = *d.regions.first()?;
                        let mut yielded = None;
                        for &blk in &module.region(reg).blocks {
                            for bop in module.block_ops(blk) {
                                if module.get_string(module.op(bop).name) == "scf.yield" {
                                    yielded = module.op(bop).operands.first().map(|u| u.value);
                                }
                            }
                        }
                        v = yielded?;
                    }
                    _ => return None,
                }
            }
            _ => return Some(MemRoot { base: v, derefs, field_attr }),
        }
    }
    None
}

/// Traces a `llvm.store` / `llvm.load` target pointer to `(mem_root, index_val)` if it is an
/// indexed element access (`gep(as_ptr(mem), idx)`), possibly wrapped in `scf.execute_region`.
fn trace_gep_access(module: &Module, mut ptr: ValueId, loop_op: OpId) -> Option<(MemRoot, ValueId)> {
    for _ in 0..8 {
        if let ValueDef::OpResult { op, .. } = module.value(ptr).def {
            let d = module.op(op);
            match module.get_string(d.name) {
                "scf.execute_region" => {
                    let reg = *d.regions.first()?;
                    let mut yielded = None;
                    for &blk in &module.region(reg).blocks {
                        for bop in module.block_ops(blk) {
                            if module.get_string(module.op(bop).name) == "scf.yield" {
                                yielded = module.op(bop).operands.first().map(|u| u.value);
                            }
                        }
                    }
                    ptr = yielded?;
                }
                "llvm.getelementptr" if d.operands.len() == 2 => {
                    let root = trace_mem_root(module, d.operands[0].value, loop_op)?;
                    let idx = strip_index_cast(module, d.operands[1].value);
                    return Some((root, idx));
                }
                _ => return None,
            }
        } else {
            return None;
        }
    }
    None
}

/// Strips `arith.index_castui` / `arith.index_cast` / `index.castu` / `index.casts` to recover the
/// underlying `index` value.
fn strip_index_cast(module: &Module, mut v: ValueId) -> ValueId {
    for _ in 0..4 {
        if let ValueDef::OpResult { op, .. } = module.value(v).def {
            let d = module.op(op);
            if matches!(
                module.get_string(d.name),
                "arith.index_castui" | "arith.index_cast" | "index.castu" | "index.casts"
            ) && let Some(u) = d.operands.first()
            {
                v = u.value;
                continue;
            }
        }
        break;
    }
    v
}

/// Collects all ops recursively inside `ops` (descending into `scf.execute_region` only).
fn collect_nested_ops(module: &Module, ops: &[OpId], out: &mut Vec<OpId>) -> bool {
    for &op in ops {
        let d = module.op(op);
        out.push(op);
        if !d.regions.is_empty() {
            if module.get_string(d.name) != "scf.execute_region" {
                return false;
            }
            for &reg in &d.regions {
                for &blk in &module.region(reg).blocks {
                    let bops: Vec<OpId> = module.block_ops(blk).collect();
                    if !collect_nested_ops(module, &bops, out) {
                        return false;
                    }
                }
            }
        }
    }
    true
}

struct Gpu1DKernel {
    loop_op: OpId,
    lb: BoundExpr,
    ub: BoundExpr,
    iv: ValueId,
    body_ops: Vec<OpId>,
}

/// Matches a 1D `affine.for` (static or dynamic bounds) whose body has no loop-carried memory
/// dependencies and can safely execute in parallel on GPU.
fn match_gpu_1d_affine_kernel(ctx: &Context, module: &Module, loop_op: OpId) -> Option<Gpu1DKernel> {
    let (lb, ub, _) = affine_for_bounds(ctx, module, loop_op)?;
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
    if module.get_string(module.op(*all_ops.last()?).name) != "affine.yield" {
        return None;
    }
    let body_ops = all_ops[..all_ops.len() - 1].to_vec();

    let mut nested = Vec::new();
    if !collect_nested_ops(module, &body_ops, &mut nested) {
        return None;
    }

    // Collect all written memrefs/pointers and verify every store uses `iv` as its sole index,
    // and any load from a written root also uses `iv` (no loop-carried dependence).
    let mut written_roots: Vec<MemRoot> = Vec::new();
    let mut loads: Vec<(MemRoot, ValueId)> = Vec::new();
    for &op in &nested {
        let d = module.op(op);
        let name = module.get_string(d.name);
        match name {
            "affine.store" | "memref.store" => {
                if d.operands.len() != 3 {
                    return None;
                }
                let root = trace_mem_root(module, d.operands[1].value, loop_op)?;
                let idx = strip_index_cast(module, d.operands[2].value);
                if idx != iv {
                    return None;
                }
                if name == "affine.store"
                    && is_identity_1d_affine_access(ctx, module, op, iv, true).is_none()
                {
                    return None;
                }
                if !written_roots.contains(&root) {
                    written_roots.push(root);
                }
            }
            "llvm.store" => {
                if d.operands.len() != 2 {
                    return None;
                }
                let (root, idx) = trace_gep_access(module, d.operands[1].value, loop_op)?;
                if idx != iv {
                    return None;
                }
                if !written_roots.contains(&root) {
                    written_roots.push(root);
                }
            }
            "affine.load" | "memref.load" => {
                if d.operands.len() != 2 {
                    return None;
                }
                let root = trace_mem_root(module, d.operands[0].value, loop_op)?;
                let idx = strip_index_cast(module, d.operands[1].value);
                if name == "affine.load"
                    && is_identity_1d_affine_access(ctx, module, op, iv, false).is_none()
                {
                    return None;
                }
                loads.push((root, idx));
            }
            "llvm.load" => {
                if d.operands.len() != 1 {
                    return None;
                }
                let ptr = d.operands[0].value;
                if let Some((root, idx)) = trace_gep_access(module, ptr, loop_op) {
                    loads.push((root, idx));
                } else if is_defined_inside(module, ptr, loop_op) {
                    return None;
                }
                // Loading an invariant descriptor (e.g. `llvm.load %env -> memref<?xf32>`) is read-only.
            }
            other if is_gpu_safe_pure_op(other) => {}
            _ => return None,
        }
    }
    if written_roots.is_empty() {
        return None;
    }
    for (root, idx) in loads {
        if written_roots.contains(&root) && idx != iv {
            return None;
        }
    }
    Some(Gpu1DKernel { loop_op, lb, ub, iv, body_ops })
}

/// Matches a 1D `scf.parallel` (from `for.parallel`) with unit step and no reductions for GPU offload.
fn match_gpu_1d_scf_parallel(_ctx: &Context, module: &Module, loop_op: OpId) -> Option<Gpu1DKernel> {
    let d = module.op(loop_op);
    if module.get_string(d.name) != "scf.parallel" || !d.results.is_empty() || d.operands.len() != 3 {
        return None;
    }
    let lb = d.operands[0].value;
    let ub = d.operands[1].value;
    let step = d.operands[2].value;
    // Require unit step (`arith.constant 1 : index`).
    let step_is_one = match module.value(step).def {
        ValueDef::OpResult { op: sop, .. } if module.get_string(module.op(sop).name) == "arith.constant" => {
            int_attr_i64(_ctx, module, sop, "value") == Some(1)
        }
        _ => false,
    };
    if !step_is_one {
        return None;
    }
    let reg = *d.regions.first()?;
    if module.region(reg).blocks.len() != 1 {
        return None;
    }
    let body = module.region(reg).blocks[0];
    let iv = *module.block(body).args.first()?;
    let all_ops: Vec<OpId> = module.block_ops(body).collect();
    if all_ops.len() < 2 {
        return None;
    }
    if !matches!(module.get_string(module.op(*all_ops.last()?).name), "scf.yield" | "scf.reduce") {
        return None;
    }
    let body_ops = all_ops[..all_ops.len() - 1].to_vec();
    let mut nested = Vec::new();
    if !collect_nested_ops(module, &body_ops, &mut nested) {
        return None;
    }
    for &op in &nested {
        let od = module.op(op);
        let name = module.get_string(od.name);
        if !matches!(
            name,
            "memref.load" | "memref.store" | "affine.load" | "affine.store" | "llvm.load" | "llvm.store"
        ) && !is_gpu_safe_pure_op(name)
        {
            return None;
        }
    }
    Some(Gpu1DKernel {
        loop_op,
        lb: BoundExpr::Val(lb),
        ub: BoundExpr::Val(ub),
        iv,
        body_ops,
    })
}

fn emit_before_val(
    ed: &mut Editor<'_>,
    ctx: &Context,
    before: OpId,
    name: &str,
    operands: &[ValueId],
    res_ty: TypeId,
    attrs: &[(&str, crate::parser::ir::ids::AttrId)],
) -> ValueId {
    let op = ed.create_op_before(ctx, before, name, operands, &[res_ty], attrs);
    ed.module().op(op).results[0].0
}

fn emit_at_val(
    ed: &mut Editor<'_>,
    ctx: &Context,
    blk: crate::parser::ir::ids::BlockId,
    name: &str,
    operands: &[ValueId],
    res_ty: TypeId,
    attrs: &[(&str, crate::parser::ir::ids::AttrId)],
) -> ValueId {
    let op = ed.create_op_at(ctx, Place::End(blk), name, operands, &[res_ty], attrs, &[]);
    ed.module().op(op).results[0].0
}

fn lower_dynamic_1d_kernel_to_gpu(ed: &mut Editor<'_>, ctx: &Context, k: &Gpu1DKernel) {
    let loc = ed.module().op(k.loop_op).loc;
    ed.set_loc(loc);

    let idx_ty = ctx.intern_type(Type::Index);
    let i1_ty = ctx.intern_type(Type::Integer(1));
    let lb_val = k.lb.materialize(ed, ctx, k.loop_op);
    let ub_val = k.ub.materialize(ed, ctx, k.loop_op);
    let c1 = emit_index_const_before(ed, ctx, k.loop_op, 1);
    let c256 = emit_index_const_before(ed, ctx, k.loop_op, 256);

    let ugt = ed.module().intern_string("ugt");
    let ugt_attr = ctx.intern_attr(AttrValue::Str(ugt, TokenSpanIndex::INVALID));
    let has_work = emit_before_val(ed, ctx, k.loop_op, "arith.cmpi", &[ub_val, lb_val], i1_ty, &[("predicate", ugt_attr)]);
    let raw_trip = emit_before_val(ed, ctx, k.loop_op, "arith.subi", &[ub_val, lb_val], idx_ty, &[]);
    let trip = emit_before_val(ed, ctx, k.loop_op, "arith.select", &[has_work, raw_trip, c1], idx_ty, &[]);
    let bx = emit_before_val(ed, ctx, k.loop_op, "arith.minui", &[trip, c256], idx_ty, &[]);
    let bx_m1 = emit_before_val(ed, ctx, k.loop_op, "arith.subi", &[bx, c1], idx_ty, &[]);
    let num = emit_before_val(ed, ctx, k.loop_op, "arith.addi", &[trip, bx_m1], idx_ty, &[]);
    let gx = emit_before_val(ed, ctx, k.loop_op, "arith.divui", &[num, bx], idx_ty, &[]);

    let buffers = collect_gpu_buffers(ed, ctx, k.loop_op, k.loop_op, &k.body_ops);
    let mut launch_ops = vec![gx, c1, c1, bx, c1, c1];
    launch_ops.extend_from_slice(&buffers);
    let launch = ed.create_op_before(
        ctx,
        k.loop_op,
        "gpu.launch",
        &launch_ops,
        &[],
        &[],
    );
    let (_, lblk) = ed.create_region(launch, RegionKind::SsaCfg, &[]);

    let dim_x = ed.module().intern_string("x");
    let dim_attr = ctx.intern_attr(AttrValue::Str(dim_x, TokenSpanIndex::INVALID));
    let gid = emit_at_val(ed, ctx, lblk, "gpu.global_id", &[], idx_ty, &[("dim", dim_attr)]);
    let iv_val = emit_at_val(ed, ctx, lblk, "arith.addi", &[lb_val, gid], idx_ty, &[]);

    let ult = ed.module().intern_string("ult");
    let ult_attr = ctx.intern_attr(AttrValue::Str(ult, TokenSpanIndex::INVALID));
    let lt_ub = emit_at_val(ed, ctx, lblk, "arith.cmpi", &[iv_val, ub_val], i1_ty, &[("predicate", ult_attr)]);
    let inb = emit_at_val(ed, ctx, lblk, "arith.andi", &[has_work, lt_ub], i1_ty, &[]);

    let lreg = ed.module().block(lblk).parent;
    let iblk = ed.create_block(lreg, Some(lblk), &[]);
    let done_blk = ed.create_block(lreg, Some(iblk), &[]);
    ed.create_op_at(ctx, Place::End(lblk), "cf.cond_br", &[inb], &[], &[], &[(iblk, &[]), (done_blk, &[])]);

    let mut remap: AHashMap<ValueId, ValueId> = AHashMap::new();
    remap.insert(k.iv, iv_val);
    clone_kernel_body_ops(ed, ctx, &k.body_ops, iblk, &mut remap);

    ed.create_op_at(ctx, Place::End(iblk), "cf.br", &[], &[], &[], &[(done_blk, &[])]);
    ed.create_op_at(ctx, Place::End(done_blk), "gpu.terminator", &[], &[], &[], &[]);
    ed.erase_op(k.loop_op);
}

/// The ops between the loops of a nest, told apart: those that are the same for every iteration are hoisted before the
/// launch; those that follow the outer index (the overflow check of `i * w`) are done by each thread before the body.
/// `None` when one of the latter can't be: it reads memory or does more than compute or assert.
#[derive(Default)]
struct BetweenLoops {
    hoisted: Vec<OpId>,
    per_thread: Vec<OpId>,
}

impl BetweenLoops {
    fn add(&mut self, module: &Module, ops: &[OpId], ivs: &[ValueId], outer_op: OpId) -> Option<()> {
        let made_by = |list: &[OpId], v: ValueId| matches!(module.value(v).def, ValueDef::OpResult { op, .. } if list.contains(&op));
        for &op in ops {
            let d = module.op(op);
            if !d.regions.is_empty() {
                return None;
            }
            let name = module.get_string(d.name);
            let varies = d.operands.iter().any(|u| ivs.contains(&u.value) || made_by(&self.per_thread, u.value));
            if varies {
                if !is_gpu_safe_pure_op(name) {
                    return None;
                }
                self.per_thread.push(op);
            } else {
                if name != "llvm.load" && !is_gpu_safe_pure_op(name) {
                    return None;
                }
                if d.operands.iter().any(|u| is_defined_inside(module, u.value, outer_op) && !made_by(&self.hoisted, u.value)) {
                    return None;
                }
                self.hoisted.push(op);
            }
        }
        Some(())
    }
}

struct Gpu2DKernel {
    outer_op: OpId,
    pre_inner_ops: Vec<OpId>,
    per_thread_ops: Vec<OpId>,
    private_allocas: Vec<OpId>,
    lb0: BoundExpr,
    ub0: BoundExpr,
    lb1: BoundExpr,
    ub1: BoundExpr,
    iv0: ValueId,
    iv1: ValueId,
    body_ops: Vec<OpId>,
}

/// Matches a perfectly nested 2D loop (`affine.for` outer, `affine.for` or unit-step `scf.for` inner,
/// with optional loop-invariant `llvm.load`s between outer and inner) whose inner body writes each
/// `(i, j)` element independently.
fn match_gpu_2d_affine_kernel(ctx: &Context, module: &Module, outer_op: OpId) -> Option<Gpu2DKernel> {
    let (lb0, ub0, _) = affine_for_bounds(ctx, module, outer_op)?;
    let oreg = *module.op(outer_op).regions.first()?;
    if module.region(oreg).blocks.len() != 1 {
        return None;
    }
    let oblk = module.region(oreg).blocks[0];
    let iv0 = *module.block(oblk).args.first()?;
    let oops: Vec<OpId> = module.block_ops(oblk).collect();
    if oops.len() < 2 || module.get_string(module.op(*oops.last()?).name) != "affine.yield" {
        return None;
    }
    let inner_op = oops[oops.len() - 2];
    let mut between = BetweenLoops::default();
    between.add(module, &oops[..oops.len() - 2], &[iv0], outer_op)?;
    let BetweenLoops { hoisted: pre_inner_ops, per_thread: per_thread_ops } = between;
    let inner_name = module.get_string(module.op(inner_op).name);
    let (lb1, ub1, expected_yield) = if inner_name == "affine.for" {
        let (lb1, ub1, _) = affine_for_bounds(ctx, module, inner_op)?;
        (lb1, ub1, "affine.yield")
    } else if inner_name == "scf.for" {
        let id = module.op(inner_op);
        if !id.results.is_empty() || id.operands.len() != 3 {
            return None;
        }
        let step = id.operands[2].value;
        let step_is_one = match module.value(step).def {
            ValueDef::OpResult { op: sop, .. } if module.get_string(module.op(sop).name) == "arith.constant" => {
                int_attr_i64(ctx, module, sop, "value") == Some(1)
            }
            _ => false,
        };
        if !step_is_one {
            return None;
        }
        (BoundExpr::Val(id.operands[0].value), BoundExpr::Val(id.operands[1].value), "scf.yield")
    } else {
        return None;
    };
    let is_hoistable_bound = |b: BoundExpr| match b {
        BoundExpr::Const(_) => true,
        BoundExpr::Val(v) => {
            !is_defined_inside(module, v, outer_op)
                || matches!(module.value(v).def, ValueDef::OpResult { op, .. } if pre_inner_ops.contains(&op))
        }
    };
    if !is_hoistable_bound(lb1) || !is_hoistable_bound(ub1) {
        return None;
    }
    let ireg = *module.op(inner_op).regions.first()?;
    if module.region(ireg).blocks.len() != 1 {
        return None;
    }
    let iblk = module.region(ireg).blocks[0];
    let iv1 = *module.block(iblk).args.first()?;
    let iops: Vec<OpId> = module.block_ops(iblk).collect();
    if iops.len() < 2 || module.get_string(module.op(*iops.last()?).name) != expected_yield {
        return None;
    }
    let body_ops = iops[..iops.len() - 1].to_vec();
    let mut nested = Vec::new();
    if !collect_nested_ops(module, &body_ops, &mut nested) {
        return None;
    }

    // Check every op is GPU-safe and any written memref/pointer is not read at a different index.
    let mut written: AHashMap<MemRoot, Vec<ValueId>> = AHashMap::new();
    let mut loads: Vec<(MemRoot, Vec<ValueId>)> = Vec::new();
    let mut private_allocas: Vec<OpId> = Vec::new();
    for &op in &nested {
        let d = module.op(op);
        let name = module.get_string(d.name);
        match name {
            "affine.store" | "memref.store" => {
                if d.operands.len() < 3 {
                    return None;
                }
                let root = trace_mem_root(module, d.operands[1].value, outer_op)?;
                let idxs: Vec<ValueId> = d.operands[2..].iter().map(|u| strip_index_cast(module, u.value)).collect();
                if let Some(prev) = written.get(&root)
                    && prev != &idxs
                {
                    return None;
                }
                written.insert(root, idxs);
            }
            "llvm.store" => {
                if d.operands.len() != 2 {
                    return None;
                }
                let dst = d.operands[1].value;
                if let Some(alloca_op) = thread_private_alloca(module, dst, outer_op) {
                    note_private(module, dst, alloca_op, outer_op, &mut private_allocas);
                    continue;
                }
                let (root, idx) = trace_gep_access(module, dst, outer_op)?;
                let idxs = vec![idx];
                if let Some(prev) = written.get(&root)
                    && prev != &idxs
                {
                    return None;
                }
                written.insert(root, idxs);
            }
            "affine.load" | "memref.load" => {
                if d.operands.len() < 2 {
                    return None;
                }
                let root = trace_mem_root(module, d.operands[0].value, outer_op)?;
                let idxs: Vec<ValueId> = d.operands[1..].iter().map(|u| strip_index_cast(module, u.value)).collect();
                loads.push((root, idxs));
            }
            "llvm.load" => {
                if d.operands.len() != 1 {
                    return None;
                }
                let ptr = d.operands[0].value;
                if let Some(alloca_op) = thread_private_alloca(module, ptr, outer_op) {
                    note_private(module, ptr, alloca_op, outer_op, &mut private_allocas);
                    continue;
                }
                if let Some((root, idx)) = trace_gep_access(module, ptr, outer_op) {
                    loads.push((root, vec![idx]));
                } else if trace_mem_root(module, ptr, outer_op).is_none() && is_defined_inside(module, ptr, outer_op) {
                    return None;
                }
            }
            other if is_gpu_safe_pure_op(other) => {}
            _ => return None,
        }
    }
    if written.is_empty() {
        return None;
    }
    for (root, idxs) in loads {
        if let Some(widxs) = written.get(&root)
            && widxs != &idxs
        {
            return None;
        }
    }
    Some(Gpu2DKernel { outer_op, pre_inner_ops, per_thread_ops, private_allocas, lb0, ub0, lb1, ub1, iv0, iv1, body_ops })
}

fn lower_2d_kernel_to_gpu(ed: &mut Editor<'_>, ctx: &Context, k: &Gpu2DKernel) {
    let loc = ed.module().op(k.outer_op).loc;
    ed.set_loc(loc);

    let idx_ty = ctx.intern_type(Type::Index);
    let i1_ty = ctx.intern_type(Type::Integer(1));
    // Hoist any invariant pre-inner ops (e.g. loading inner bound `w`) right before `outer_op`.
    let mut pre_remap: AHashMap<ValueId, ValueId> = AHashMap::new();
    for &pop in &k.pre_inner_ops {
        let (pname, poperands, pres_tys, porig_res, pattrs, ploc) = {
            let m = ed.module();
            let d = m.op(pop);
            let name = m.get_string(d.name).to_owned();
            let operands: Vec<ValueId> = d.operands.iter().map(|u| pre_remap.get(&u.value).copied().unwrap_or(u.value)).collect();
            let res_tys: Vec<TypeId> = d.results.iter().map(|&(v, _)| m.value(v).ty).collect();
            let orig_res: Vec<ValueId> = d.results.iter().map(|&(v, _)| v).collect();
            let mut attrs = Vec::new();
            if let Some(AttrValue::Dict(items, _)) = ctx.get_attr(d.attrs) {
                for &(ak, av) in items {
                    attrs.push((m.get_string(ak).to_owned(), av));
                }
            }
            (name, operands, res_tys, orig_res, attrs, d.loc)
        };
        ed.set_loc(ploc);
        let attr_refs: Vec<(&str, crate::parser::ir::ids::AttrId)> = pattrs.iter().map(|(ak, av)| (ak.as_str(), *av)).collect();
        let nop = ed.create_op_before(ctx, k.outer_op, &pname, &poperands, &pres_tys, &attr_refs);
        let nres: Vec<ValueId> = ed.module().op(nop).results.iter().map(|&(v, _)| v).collect();
        for (o, n) in porig_res.into_iter().zip(nres.into_iter()) {
            pre_remap.insert(o, n);
        }
    }
    ed.set_loc(loc);
    let remap_bound = |b: BoundExpr| match b {
        BoundExpr::Const(n) => BoundExpr::Const(n),
        BoundExpr::Val(v) => BoundExpr::Val(pre_remap.get(&v).copied().unwrap_or(v)),
    };
    let lb0 = remap_bound(k.lb0).materialize(ed, ctx, k.outer_op);
    let ub0 = remap_bound(k.ub0).materialize(ed, ctx, k.outer_op);
    let lb1 = remap_bound(k.lb1).materialize(ed, ctx, k.outer_op);
    let ub1 = remap_bound(k.ub1).materialize(ed, ctx, k.outer_op);
    let c1 = emit_index_const_before(ed, ctx, k.outer_op, 1);
    let c16 = emit_index_const_before(ed, ctx, k.outer_op, 16);

    let ugt = ed.module().intern_string("ugt");
    let ugt_attr = ctx.intern_attr(AttrValue::Str(ugt, TokenSpanIndex::INVALID));
    let h0 = emit_before_val(ed, ctx, k.outer_op, "arith.cmpi", &[ub0, lb0], i1_ty, &[("predicate", ugt_attr)]);
    let h1 = emit_before_val(ed, ctx, k.outer_op, "arith.cmpi", &[ub1, lb1], i1_ty, &[("predicate", ugt_attr)]);
    let has_work = emit_before_val(ed, ctx, k.outer_op, "arith.andi", &[h0, h1], i1_ty, &[]);

    let raw_y = emit_before_val(ed, ctx, k.outer_op, "arith.subi", &[ub0, lb0], idx_ty, &[]);
    let raw_x = emit_before_val(ed, ctx, k.outer_op, "arith.subi", &[ub1, lb1], idx_ty, &[]);
    let trip_y = emit_before_val(ed, ctx, k.outer_op, "arith.select", &[has_work, raw_y, c1], idx_ty, &[]);
    let trip_x = emit_before_val(ed, ctx, k.outer_op, "arith.select", &[has_work, raw_x, c1], idx_ty, &[]);
    let by = emit_before_val(ed, ctx, k.outer_op, "arith.minui", &[trip_y, c16], idx_ty, &[]);
    let bx = emit_before_val(ed, ctx, k.outer_op, "arith.minui", &[trip_x, c16], idx_ty, &[]);
    let by_m1 = emit_before_val(ed, ctx, k.outer_op, "arith.subi", &[by, c1], idx_ty, &[]);
    let bx_m1 = emit_before_val(ed, ctx, k.outer_op, "arith.subi", &[bx, c1], idx_ty, &[]);
    let num_y = emit_before_val(ed, ctx, k.outer_op, "arith.addi", &[trip_y, by_m1], idx_ty, &[]);
    let num_x = emit_before_val(ed, ctx, k.outer_op, "arith.addi", &[trip_x, bx_m1], idx_ty, &[]);
    let gy = emit_before_val(ed, ctx, k.outer_op, "arith.divui", &[num_y, by], idx_ty, &[]);
    let gx = emit_before_val(ed, ctx, k.outer_op, "arith.divui", &[num_x, bx], idx_ty, &[]);

    let buffers = collect_gpu_buffers(ed, ctx, k.outer_op, k.outer_op, &[k.per_thread_ops.as_slice(), &k.body_ops].concat());
    let mut launch_ops = vec![gx, gy, c1, bx, by, c1];
    launch_ops.extend_from_slice(&buffers);
    let launch = ed.create_op_before(ctx, k.outer_op, "gpu.launch", &launch_ops, &[], &[]);
    let (_, lblk) = ed.create_region(launch, RegionKind::SsaCfg, &[]);

    let dx = ed.module().intern_string("x");
    let dy = ed.module().intern_string("y");
    let dx_attr = ctx.intern_attr(AttrValue::Str(dx, TokenSpanIndex::INVALID));
    let dy_attr = ctx.intern_attr(AttrValue::Str(dy, TokenSpanIndex::INVALID));
    let gid_x = emit_at_val(ed, ctx, lblk, "gpu.global_id", &[], idx_ty, &[("dim", dx_attr)]);
    let gid_y = emit_at_val(ed, ctx, lblk, "gpu.global_id", &[], idx_ty, &[("dim", dy_attr)]);
    let i_val = emit_at_val(ed, ctx, lblk, "arith.addi", &[lb0, gid_y], idx_ty, &[]);
    let j_val = emit_at_val(ed, ctx, lblk, "arith.addi", &[lb1, gid_x], idx_ty, &[]);

    let ult = ed.module().intern_string("ult");
    let ult_attr = ctx.intern_attr(AttrValue::Str(ult, TokenSpanIndex::INVALID));
    let ok_i = emit_at_val(ed, ctx, lblk, "arith.cmpi", &[i_val, ub0], i1_ty, &[("predicate", ult_attr)]);
    let ok_j = emit_at_val(ed, ctx, lblk, "arith.cmpi", &[j_val, ub1], i1_ty, &[("predicate", ult_attr)]);
    let ok_ij = emit_at_val(ed, ctx, lblk, "arith.andi", &[ok_i, ok_j], i1_ty, &[]);
    let inb = emit_at_val(ed, ctx, lblk, "arith.andi", &[has_work, ok_ij], i1_ty, &[]);

    let lreg = ed.module().block(lblk).parent;
    let iblk = ed.create_block(lreg, Some(lblk), &[]);
    let done_blk = ed.create_block(lreg, Some(iblk), &[]);
    ed.create_op_at(ctx, Place::End(lblk), "cf.cond_br", &[inb], &[], &[], &[(iblk, &[]), (done_blk, &[])]);

    let mut remap: AHashMap<ValueId, ValueId> = pre_remap;
    remap.insert(k.iv0, i_val);
    remap.insert(k.iv1, j_val);
    clone_kernel_body_ops(ed, ctx, &k.private_allocas, iblk, &mut remap);
    clone_kernel_body_ops(ed, ctx, &k.per_thread_ops, iblk, &mut remap);
    clone_kernel_body_ops(ed, ctx, &k.body_ops, iblk, &mut remap);

    ed.create_op_at(ctx, Place::End(iblk), "cf.br", &[], &[], &[], &[(done_blk, &[])]);
    ed.create_op_at(ctx, Place::End(done_blk), "gpu.terminator", &[], &[], &[], &[]);
    ed.erase_op(k.outer_op);
}

fn clone_kernel_body_ops(
    ed: &mut Editor<'_>,
    ctx: &Context,
    body_ops: &[OpId],
    dst_blk: crate::parser::ir::ids::BlockId,
    remap: &mut AHashMap<ValueId, ValueId>,
) {
    clone_ops_with_blocks(ed, ctx, body_ops, dst_blk, remap, &AHashMap::new());
}

fn clone_ops_with_blocks(
    ed: &mut Editor<'_>,
    ctx: &Context,
    body_ops: &[OpId],
    dst_blk: crate::parser::ir::ids::BlockId,
    remap: &mut AHashMap<ValueId, ValueId>,
    block_map: &AHashMap<crate::parser::ir::ids::BlockId, crate::parser::ir::ids::BlockId>,
) {
    for &bop in body_ops {
        let (name, operands, res_tys, orig_res, attrs, orig_regions, orig_succs, orig_loc) = {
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
            let orig_regions: Vec<crate::parser::ir::ids::RegionId> = d.regions.to_vec();
            let orig_succs: Vec<(crate::parser::ir::ids::BlockId, Vec<ValueId>)> = d
                .successors
                .iter()
                .map(|s| {
                    let target = block_map.get(&s.block).copied().unwrap_or(s.block);
                    let args = s
                        .args
                        .iter()
                        .map(|u| remap.get(&u.value).copied().unwrap_or(u.value))
                        .collect();
                    (target, args)
                })
                .collect();
            (name, operands, res_tys, orig_res, attrs, orig_regions, orig_succs, d.loc)
        };
        ed.set_loc(orig_loc);
        let target_name = match name.as_str() {
            "affine.load" => "memref.load",
            "affine.store" => "memref.store",
            other => other,
        };
        let attr_refs: Vec<(&str, crate::parser::ir::ids::AttrId)> =
            attrs.iter().map(|(ak, av)| (ak.as_str(), *av)).collect();
        let succ_refs: Vec<(crate::parser::ir::ids::BlockId, &[ValueId])> = orig_succs
            .iter()
            .map(|(b, args)| (*b, args.as_slice()))
            .collect();
        let new_op = ed.create_op_at(
            ctx,
            Place::End(dst_blk),
            target_name,
            &operands,
            &res_tys,
            &attr_refs,
            &succ_refs,
        );
        let new_res: Vec<ValueId> = ed.module().op(new_op).results.iter().map(|&(v, _)| v).collect();
        for (o, n) in orig_res.into_iter().zip(new_res.into_iter()) {
            remap.insert(o, n);
        }
        for orig_reg in orig_regions {
            let (kind, orig_blocks) = {
                let m = ed.module();
                let r = m.region(orig_reg);
                (r.kind, r.blocks.clone())
            };
            if orig_blocks.is_empty() {
                continue;
            }
            let entry_arg_tys: Vec<TypeId> = {
                let m = ed.module();
                m.block(orig_blocks[0]).args.iter().map(|&v| m.value(v).ty).collect()
            };
            let (new_reg, new_entry) = ed.create_region(new_op, kind, &entry_arg_tys);
            let mut inner_bmap = block_map.clone();
            inner_bmap.insert(orig_blocks[0], new_entry);
            {
                let orig_args: Vec<ValueId> = ed.module().block(orig_blocks[0]).args.to_vec();
                let new_args: Vec<ValueId> = ed.module().block(new_entry).args.to_vec();
                for (o, n) in orig_args.into_iter().zip(new_args.into_iter()) {
                    remap.insert(o, n);
                }
            }
            let mut prev_blk = new_entry;
            for &ob in &orig_blocks[1..] {
                let arg_tys: Vec<TypeId> = {
                    let m = ed.module();
                    m.block(ob).args.iter().map(|&v| m.value(v).ty).collect()
                };
                let nb = ed.create_block(new_reg, Some(prev_blk), &arg_tys);
                inner_bmap.insert(ob, nb);
                let orig_args: Vec<ValueId> = ed.module().block(ob).args.to_vec();
                let new_args: Vec<ValueId> = ed.module().block(nb).args.to_vec();
                for (o, n) in orig_args.into_iter().zip(new_args.into_iter()) {
                    remap.insert(o, n);
                }
                prev_blk = nb;
            }
            for &ob in &orig_blocks {
                let nb = inner_bmap[&ob];
                let bops: Vec<OpId> = ed.module().block_ops(ob).collect();
                clone_ops_with_blocks(ed, ctx, &bops, nb, remap, &inner_bmap);
            }
        }
    }
}

/// Returns the byte size of a scalar DIL type for `buffers(%ptr[%bytes])` computation.
fn scalar_type_bytes(ctx: &Context, ty: TypeId) -> Option<i64> {
    match ctx.get_type(ty.base())? {
        Type::Integer(bits) => Some(i64::from((*bits + 7) / 8).max(1)),
        Type::Float(fk) => {
            use crate::parser::ir::types::FloatKind;
            Some(match fk {
                FloatKind::F16 | FloatKind::BF16 => 2,
                FloatKind::F32 | FloatKind::TF32 => 4,
                FloatKind::F64 => 8,
                FloatKind::F80 | FloatKind::F128 | FloatKind::PpcF128 => 16,
                _ => 1,
            })
        }
        Type::Index => Some(8),
        Type::Ptr => Some(8),
        _ => None,
    }
}

/// Collects `(ptr, bytes)` operand pairs for `gpu.launch ... buffers(...)` from all memrefs accessed
/// inside `body_ops` (either direct outside `memref` values or outside `!llvm.ptr` slots holding a `memref`).
fn collect_gpu_buffers(
    ed: &mut Editor<'_>,
    ctx: &Context,
    before: OpId,
    loop_op: OpId,
    body_ops: &[OpId],
) -> Vec<ValueId> {
    let mut nested = Vec::new();
    collect_nested_ops(ed.module(), body_ops, &mut nested);

    // Track distinct `(source_val, field_gep_op, is_ptr_slot, memref_ty)` entries.
    let mut entries: Vec<(ValueId, Option<OpId>, bool, TypeId)> = Vec::new();
    {
        let m = ed.module();
        let mut seen: Vec<(ValueId, Option<crate::parser::ir::ids::AttrId>)> = Vec::new();
        for &op in &nested {
            let d = m.op(op);
            let name = m.get_string(d.name);
            let mem_val = match name {
                "affine.load" | "memref.load" | "memref.as_ptr" => d.operands.first().map(|u| u.value),
                "affine.store" | "memref.store" => d.operands.get(1).map(|u| u.value),
                _ => None,
            };
            let Some(mv) = mem_val else { continue };
            let mty = m.value(mv).ty;
            if !matches!(ctx.get_type(mty.base()), Some(Type::Memref { .. })) {
                continue;
            }
            if !is_defined_inside(m, mv, loop_op) {
                if !seen.contains(&(mv, None)) {
                    seen.push((mv, None));
                    entries.push((mv, None, false, mty));
                }
            } else if let ValueDef::OpResult { op: def_op } = m.value(mv).def
                && m.get_string(m.op(def_op).name) == "llvm.load"
                && let Some(slot) = m.op(def_op).operands.first().map(|u| u.value)
            {
                if !is_defined_inside(m, slot, loop_op) {
                    if !seen.contains(&(slot, None)) {
                        seen.push((slot, None));
                        entries.push((slot, None, true, mty));
                    }
                } else if let ValueDef::OpResult { op: gep_op } = m.value(slot).def
                    && m.get_string(m.op(gep_op).name) == "llvm.getelementptr"
                    && m.op(gep_op).operands.len() == 1
                    && let Some(base) = m.op(gep_op).operands.first().map(|u| u.value)
                    && !is_defined_inside(m, base, loop_op)
                {
                    let key = (base, Some(m.op(gep_op).attrs));
                    if !seen.contains(&key) {
                        seen.push(key);
                        entries.push((base, Some(gep_op), true, mty));
                    }
                }
            }
        }
    }

    let ptr_ty = ctx.intern_type(Type::Ptr);
    let idx_ty = ctx.intern_type(Type::Index);
    let mut out = Vec::with_capacity(entries.len() * 2);
    for (src, field_gep_op, is_slot, mty) in entries {
        let Some(Type::Memref { elem, dims, .. }) = ctx.get_type(mty.base()).cloned() else {
            continue;
        };
        let Some(elem_bytes) = scalar_type_bytes(ctx, elem) else {
            continue;
        };
        let slot_val = if let Some(gep_op) = field_gep_op {
            let attrs: Vec<(String, crate::parser::ir::ids::AttrId)> = {
                let m = ed.module();
                let mut v = Vec::new();
                if let Some(AttrValue::Dict(items, _)) = ctx.get_attr(m.op(gep_op).attrs) {
                    for &(ak, av) in items {
                        v.push((m.get_string(ak).to_owned(), av));
                    }
                }
                v
            };
            let attr_refs: Vec<(&str, crate::parser::ir::ids::AttrId)> =
                attrs.iter().map(|(ak, av)| (ak.as_str(), *av)).collect();
            emit_before_val(ed, ctx, before, "llvm.getelementptr", &[src], ptr_ty, &attr_refs)
        } else {
            src
        };
        let mem_val = if is_slot {
            emit_before_val(ed, ctx, before, "llvm.load", &[slot_val], mty, &[])
        } else {
            slot_val
        };
        let base_ptr = emit_before_val(ed, ctx, before, "memref.as_ptr", &[mem_val], ptr_ty, &[]);
        let mut total_elems: Option<ValueId> = None;
        for (dim_i, dim) in dims.iter().enumerate() {
            let dval = match dim {
                crate::parser::ir::types::Dim::Fixed(n) => emit_index_const_before(ed, ctx, before, *n as i64),
                crate::parser::ir::types::Dim::Dynamic | crate::parser::ir::types::Dim::Param(_) => {
                    let ci = emit_index_const_before(ed, ctx, before, dim_i as i64);
                    emit_before_val(ed, ctx, before, "memref.dim", &[mem_val, ci], idx_ty, &[])
                }
            };
            total_elems = Some(match total_elems {
                None => dval,
                Some(prev) => emit_before_val(ed, ctx, before, "arith.muli", &[prev, dval], idx_ty, &[]),
            });
        }
        let elems = total_elems.unwrap_or_else(|| emit_index_const_before(ed, ctx, before, 1));
        let cbytes = emit_index_const_before(ed, ctx, before, elem_bytes);
        let bytes = emit_before_val(ed, ctx, before, "arith.muli", &[elems, cbytes], idx_ty, &[]);
        out.push(base_ptr);
        out.push(bytes);
    }
    out
}

/// Checks whether two loop bounds represent the same runtime value (either equal constants,
/// identical SSA values, or `memref.dim(m, d)` on the same root memref & constant dimension).
fn same_gpu_bound(ctx: &Context, module: &Module, a: BoundExpr, b: BoundExpr) -> bool {
    match (a, b) {
        (BoundExpr::Const(x), BoundExpr::Const(y)) => x == y,
        (BoundExpr::Val(x), BoundExpr::Val(y)) => {
            if x == y {
                return true;
            }
            if let (ValueDef::OpResult { op: ox }, ValueDef::OpResult { op: oy }) =
                (module.value(x).def, module.value(y).def)
            {
                let dx = module.op(ox);
                let dy = module.op(oy);
                if module.get_string(dx.name) == "memref.dim"
                    && module.get_string(dy.name) == "memref.dim"
                    && dx.operands.len() == 2
                    && dy.operands.len() == 2
                {
                    let root_of = |v: ValueId| -> ValueId {
                        if let ValueDef::OpResult { op } = module.value(v).def
                            && module.get_string(module.op(op).name) == "llvm.load"
                            && let Some(u) = module.op(op).operands.first()
                        {
                            return u.value;
                        }
                        v
                    };
                    let const_of = |v: ValueId| -> Option<i64> {
                        if let ValueDef::OpResult { op } = module.value(v).def
                            && module.get_string(module.op(op).name) == "arith.constant"
                        {
                            return int_attr_i64(ctx, module, op, "value");
                        }
                        None
                    };
                    return root_of(dx.operands[0].value) == root_of(dy.operands[0].value)
                        && const_of(dx.operands[1].value).is_some()
                        && const_of(dx.operands[1].value) == const_of(dy.operands[1].value);
                }
            }
            false
        }
        _ => false,
    }
}

/// Fuses adjacent data-parallel 1D `affine.for` loops with identical `(lb, ub)` inside a
/// `schedule = "gpu"` function (e.g. from chained `scale(&xs, 3.0); addBias(&xs, 1.0)`),
/// collapsing multiple kernel launches into a single fused `gpu.launch`.
fn fuse_adjacent_gpu_1d_loops(ed: &mut Editor<'_>, ctx: &Context, func: OpId) {
    let blocks: Vec<crate::parser::ir::ids::BlockId> = {
        let m = ed.module();
        let Some(&reg) = m.op(func).regions.first() else { return };
        m.region(reg).blocks.to_vec()
    };
    for blk in blocks {
        loop {
            let ops: Vec<OpId> = ed.module().block_ops(blk).collect();
            let mut fused_one = false;
            let mut i = 0usize;
            while i < ops.len() {
                let Some(k1) = match_gpu_1d_affine_kernel(ctx, ed.module(), ops[i]) else {
                    i += 1;
                    continue;
                };
                // Scan forward across pure / invariant-descriptor ops for an adjacent 1D GPU loop.
                let mut j = i + 1;
                let mut between_ok = true;
                while j < ops.len() {
                    let op_j = ops[j];
                    let name_j = ed.module().get_string(ed.module().op(op_j).name);
                    if name_j == "affine.for" {
                        break;
                    }
                    if !ed.module().op(op_j).regions.is_empty()
                        || (!is_gpu_safe_pure_op(name_j) && name_j != "llvm.load")
                    {
                        between_ok = false;
                        break;
                    }
                    j += 1;
                }
                if !between_ok || j >= ops.len() {
                    i += 1;
                    continue;
                }
                let Some(k2) = match_gpu_1d_affine_kernel(ctx, ed.module(), ops[j]) else {
                    i += 1;
                    continue;
                };
                if !same_gpu_bound(ctx, ed.module(), k1.lb, k2.lb)
                    || !same_gpu_bound(ctx, ed.module(), k1.ub, k2.ub)
                {
                    i += 1;
                    continue;
                }
                // Move intervening pure/load ops before `k1.loop_op` so `k2`'s body can reference them.
                let mut remap: AHashMap<ValueId, ValueId> = AHashMap::new();
                for &bop in &ops[i + 1..j] {
                    let (bname, boperands, bres_tys, borig_res, battrs, bloc) = {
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
                        if let Some(AttrValue::Dict(items, _)) = ctx.get_attr(d.attrs) {
                            for &(ak, av) in items {
                                attrs.push((m.get_string(ak).to_owned(), av));
                            }
                        }
                        (name, operands, res_tys, orig_res, attrs, d.loc)
                    };
                    ed.set_loc(bloc);
                    let attr_refs: Vec<(&str, crate::parser::ir::ids::AttrId)> =
                        battrs.iter().map(|(ak, av)| (ak.as_str(), *av)).collect();
                    let nop = ed.create_op_before(ctx, k1.loop_op, &bname, &boperands, &bres_tys, &attr_refs);
                    let nres: Vec<ValueId> = ed.module().op(nop).results.iter().map(|&(v, _)| v).collect();
                    for (o, n) in borig_res.into_iter().zip(nres.into_iter()) {
                        remap.insert(o, n);
                    }
                }
                // Append `k2.body_ops` into `k1`'s loop body right before `k1`'s `affine.yield`.
                let k1_body = ed.module().region(ed.module().op(k1.loop_op).regions[0]).blocks[0];
                let k1_yield = ed.module().block_ops(k1_body).last().unwrap();
                let k1_yield_loc = ed.module().op(k1_yield).loc;
                ed.erase_op(k1_yield);
                remap.insert(k2.iv, k1.iv);
                clone_kernel_body_ops(ed, ctx, &k2.body_ops, k1_body, &mut remap);
                ed.set_loc(k1_yield_loc);
                ed.create_op_at(ctx, Place::End(k1_body), "affine.yield", &[], &[], &[], &[]);
                // Erase `k2` and the old intervening ops (if unused).
                ed.erase_op(k2.loop_op);
                for &bop in ops[i + 1..j].iter().rev() {
                    if ed.module().ops.contains(bop) {
                        let used = ed.module().op(bop).results.iter().any(|&(v, _)| !ed.uses().uses_of(v).is_empty());
                        if !used {
                            ed.erase_op(bop);
                        }
                    }
                }
                fused_one = true;
                break;
            }
            if !fused_one {
                break;
            }
        }
    }
}

struct Gpu1DReductionKernel {
    loop_op: OpId,
    lb: BoundExpr,
    ub: BoundExpr,
    iv: ValueId,
    /// Pointer or 0D memref holding the scalar accumulator outside the loop.
    acc_slot: ValueId,
    acc_is_memref: bool,
    acc_ty: TypeId,
    /// Load of the scalar accumulator inside the loop.
    acc_load_op: OpId,
    /// Combining arithmetic op (`arith.addf`, `arith.addi`, `arith.mulf`, `arith.muli`).
    combine_op: OpId,
    combine_op_name: &'static str,
    reduce_kind: &'static str,
    /// Store back to the scalar accumulator inside the loop.
    acc_store_op: OpId,
    /// Element value operand of `combine_op` (the non-accumulator side).
    elem_val: ValueId,
    /// All body ops (before `affine.yield`).
    body_ops: Vec<OpId>,
}

/// Matches a 1D `affine.for` inside a `schedule = "gpu"` function that reduces elements into a
/// single outside scalar accumulator (`total = total + xs[i]`, `prod = prod * xs[i]`, etc.).
fn match_gpu_1d_reduction_kernel(ctx: &Context, module: &Module, loop_op: OpId) -> Option<Gpu1DReductionKernel> {
    let (lb, ub, _) = affine_for_bounds(ctx, module, loop_op)?;
    let reg = *module.op(loop_op).regions.first()?;
    if module.region(reg).blocks.len() != 1 {
        return None;
    }
    let body = module.region(reg).blocks[0];
    let iv = *module.block(body).args.first()?;
    let all_ops: Vec<OpId> = module.block_ops(body).collect();
    if all_ops.len() < 4 || module.get_string(module.op(*all_ops.last()?).name) != "affine.yield" {
        return None;
    }
    let body_ops = all_ops[..all_ops.len() - 1].to_vec();
    let mut nested = Vec::new();
    if !collect_nested_ops(module, &body_ops, &mut nested) {
        return None;
    }

    // Find the single store in the loop; it must write to a loop-invariant scalar slot.
    let mut store_op: Option<(OpId, ValueId, bool, ValueId)> = None;
    for &op in &nested {
        let d = module.op(op);
        let name = module.get_string(d.name);
        match name {
            "llvm.store" if d.operands.len() == 2 => {
                let ptr = d.operands[1].value;
                if is_defined_inside(module, ptr, loop_op) || store_op.is_some() {
                    return None;
                }
                store_op = Some((op, ptr, false, d.operands[0].value));
            }
            "memref.store" if d.operands.len() == 2 => {
                let mem = d.operands[1].value;
                if is_defined_inside(module, mem, loop_op) || store_op.is_some() {
                    return None;
                }
                store_op = Some((op, mem, true, d.operands[0].value));
            }
            "affine.store" | "memref.store" | "llvm.store" => return None,
            "affine.load" | "memref.load" | "llvm.load" => {}
            other if is_gpu_safe_pure_op(other) => {}
            _ => return None,
        }
    }
    let (acc_store_op, acc_slot, acc_is_memref, stored_val) = store_op?;
    // The stored value must be produced by a commutative combining op in the top-level body.
    let ValueDef::OpResult { op: combine_op } = module.value(stored_val).def else {
        return None;
    };
    if !body_ops.contains(&combine_op) {
        return None;
    }
    let cd = module.op(combine_op);
    if cd.operands.len() != 2 {
        return None;
    }
    let (combine_op_name, reduce_kind): (&'static str, &'static str) = match module.get_string(cd.name) {
        "arith.addf" => ("arith.addf", "add"),
        "arith.addi" => ("arith.addi", "add"),
        "arith.mulf" => ("arith.mulf", "mul"),
        "arith.muli" => ("arith.muli", "mul"),
        _ => return None,
    };
    let acc_ty = module.value(stored_val).ty;
    // Only f32/f64/i32/i64 scalar accumulators.
    match ctx.get_type(acc_ty.base())? {
        Type::Float(crate::parser::ir::types::FloatKind::F32 | crate::parser::ir::types::FloatKind::F64)
        | Type::Integer(32 | 64) => {}
        _ => return None,
    }
    let is_acc_load = |v: ValueId| -> Option<OpId> {
        let ValueDef::OpResult { op } = module.value(v).def else { return None };
        let d = module.op(op);
        let name = module.get_string(d.name);
        if !acc_is_memref && name == "llvm.load" && d.operands.len() == 1 && d.operands[0].value == acc_slot {
            Some(op)
        } else if acc_is_memref && name == "memref.load" && d.operands.len() == 1 && d.operands[0].value == acc_slot {
            Some(op)
        } else {
            None
        }
    };
    let (acc_load_op, elem_val) = if let Some(ld) = is_acc_load(cd.operands[0].value) {
        (ld, cd.operands[1].value)
    } else if let Some(ld) = is_acc_load(cd.operands[1].value) {
        (ld, cd.operands[0].value)
    } else {
        return None;
    };
    // Ensure `acc_load_op` is only used by `combine_op` (and overflow check ops if checked integer).
    if is_defined_inside(module, elem_val, loop_op) {
        // Make sure `elem_val` does not depend on `acc_load_op`.
        let acc_val = module.op(acc_load_op).results[0].0;
        let mut work = vec![elem_val];
        let mut seen = Vec::new();
        while let Some(v) = work.pop() {
            if v == acc_val {
                return None;
            }
            if seen.contains(&v) {
                continue;
            }
            seen.push(v);
            if let ValueDef::OpResult { op } = module.value(v).def
                && is_defined_inside(module, v, loop_op)
            {
                for u in &module.op(op).operands {
                    work.push(u.value);
                }
            }
        }
    }
    Some(Gpu1DReductionKernel {
        loop_op,
        lb,
        ub,
        iv,
        acc_slot,
        acc_is_memref,
        acc_ty,
        acc_load_op,
        combine_op,
        combine_op_name,
        reduce_kind,
        acc_store_op,
        elem_val,
        body_ops,
    })
}

fn emit_reduction_identity(ed: &mut Editor<'_>, ctx: &Context, blk: crate::parser::ir::ids::BlockId, ty: TypeId, kind: &str) -> ValueId {
    let val_attr = match ctx.get_type(ty.base()) {
        Some(Type::Float(_)) => {
            let m = if kind == "mul" { 1 } else { 0 };
            let real = dark_lang_common::value_store::Real::new(
                rug::Integer::from(m),
                rug::Integer::from(0),
                true,
            );
            let rid = ed.module().buf.value_store.intern_real(real);
            let raw = ctx.intern_attr(AttrValue::Real(rid, TokenSpanIndex::INVALID));
            ctx.intern_attr(AttrValue::Typed { value: raw, ty, span: TokenSpanIndex::INVALID })
        }
        _ => {
            let n = if kind == "mul" { 1i128 } else { 0i128 };
            let id = ed.module().intern_int(n);
            let raw = ctx.intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
            ctx.intern_attr(AttrValue::Typed { value: raw, ty, span: TokenSpanIndex::INVALID })
        }
    };
    emit_at_val(ed, ctx, blk, "arith.constant", &[], ty, &[("value", val_attr)])
}

fn lower_1d_reduction_to_gpu(ed: &mut Editor<'_>, ctx: &Context, k: &Gpu1DReductionKernel) {
    let loc = ed.module().op(k.loop_op).loc;
    ed.set_loc(loc);

    let idx_ty = ctx.intern_type(Type::Index);
    let i1_ty = ctx.intern_type(Type::Integer(1));
    let lb_val = k.lb.materialize(ed, ctx, k.loop_op);
    let ub_val = k.ub.materialize(ed, ctx, k.loop_op);
    let c0 = emit_index_const_before(ed, ctx, k.loop_op, 0);
    let c1 = emit_index_const_before(ed, ctx, k.loop_op, 1);
    let c256 = emit_index_const_before(ed, ctx, k.loop_op, 256);

    let ugt = ed.module().intern_string("ugt");
    let ugt_attr = ctx.intern_attr(AttrValue::Str(ugt, TokenSpanIndex::INVALID));
    let has_work = emit_before_val(ed, ctx, k.loop_op, "arith.cmpi", &[ub_val, lb_val], i1_ty, &[("predicate", ugt_attr)]);
    let raw_trip = emit_before_val(ed, ctx, k.loop_op, "arith.subi", &[ub_val, lb_val], idx_ty, &[]);
    let trip = emit_before_val(ed, ctx, k.loop_op, "arith.select", &[has_work, raw_trip, c1], idx_ty, &[]);
    let bx = emit_before_val(ed, ctx, k.loop_op, "arith.minui", &[trip, c256], idx_ty, &[]);

    let buffers = collect_gpu_buffers(ed, ctx, k.loop_op, k.loop_op, &k.body_ops);
    let mut launch_ops = vec![c1, c1, c1, bx, c1, c1];
    launch_ops.extend_from_slice(&buffers);
    let launch = ed.create_op_before(ctx, k.loop_op, "gpu.launch", &launch_ops, &[], &[]);
    let (_, lblk) = ed.create_region(launch, RegionKind::SsaCfg, &[]);

    let dim_x = ed.module().intern_string("x");
    let dim_attr = ctx.intern_attr(AttrValue::Str(dim_x, TokenSpanIndex::INVALID));
    let tid = emit_at_val(ed, ctx, lblk, "gpu.thread_id", &[], idx_ty, &[("dim", dim_attr)]);
    let start_iv = emit_at_val(ed, ctx, lblk, "arith.addi", &[lb_val, tid], idx_ty, &[]);
    let identity = emit_reduction_identity(ed, ctx, lblk, k.acc_ty, k.reduce_kind);

    // Filter out accumulator load/combine/store (and checked-int overflow ops on `acc_load_op`)
    // so only the element-computation ops are cloned into the per-thread strided loop.
    let acc_load_val = ed.module().op(k.acc_load_op).results[0].0;
    let elem_body_ops: Vec<OpId> = k
        .body_ops
        .iter()
        .copied()
        .filter(|&op| {
            if op == k.acc_load_op || op == k.combine_op || op == k.acc_store_op {
                return false;
            }
            // Also skip overflow-check helpers attached directly to `acc_load_val`.
            let d = ed.module().op(op);
            let name = ed.module().get_string(d.name);
            if name.starts_with("llvm.intr.") && d.operands.iter().any(|u| u.value == acc_load_val) {
                return false;
            }
            if matches!(name, "llvm.extractvalue" | "arith.xori" | "cf.assert" | "contract.requires" | "contract.ensures") {
                // Skip if its operand traces back to an excluded overflow intrinsic.
                let uses_acc = d.operands.iter().any(|u| {
                    if u.value == acc_load_val {
                        return true;
                    }
                    if let ValueDef::OpResult { op: def } = ed.module().value(u.value).def {
                        let dd = ed.module().op(def);
                        if dd.operands.iter().any(|du| du.value == acc_load_val) {
                            return true;
                        }
                        if let Some(du) = dd.operands.first()
                            && let ValueDef::OpResult { op: def2 } = ed.module().value(du.value).def
                        {
                            return ed.module().op(def2).operands.iter().any(|du2| du2.value == acc_load_val);
                        }
                    }
                    false
                });
                if uses_acc {
                    return false;
                }
            }
            true
        })
        .collect();

    // Per-thread strided accumulation: `scf.for %iv = start_iv to ub step bx iter_args(%acc = identity)`.
    let scf_for = ed.create_op_at(
        ctx,
        Place::End(lblk),
        "scf.for",
        &[start_iv, ub_val, bx, identity],
        &[k.acc_ty],
        &[],
        &[],
    );
    let (_, for_blk) = ed.create_region(scf_for, RegionKind::SsaCfg, &[idx_ty, k.acc_ty]);
    let for_iv = ed.module().block(for_blk).args[0];
    let for_acc = ed.module().block(for_blk).args[1];

    let mut remap: AHashMap<ValueId, ValueId> = AHashMap::new();
    remap.insert(k.iv, for_iv);
    clone_kernel_body_ops(ed, ctx, &elem_body_ops, for_blk, &mut remap);
    let mapped_elem = remap.get(&k.elem_val).copied().unwrap_or(k.elem_val);
    let next_acc = emit_at_val(ed, ctx, for_blk, k.combine_op_name, &[for_acc, mapped_elem], k.acc_ty, &[]);
    ed.create_op_at(ctx, Place::End(for_blk), "scf.yield", &[next_acc], &[], &[], &[]);

    let thread_acc = ed.module().op(scf_for).results[0].0;
    let op_str = ed.module().intern_string(k.reduce_kind);
    let op_attr = ctx.intern_attr(AttrValue::Str(op_str, TokenSpanIndex::INVALID));
    let block_acc = emit_at_val(ed, ctx, lblk, "gpu.all_reduce", &[thread_acc], k.acc_ty, &[("op", op_attr)]);

    // Thread 0 combines `block_acc` with the initial accumulator value (only when `has_work`).
    let eq_str = ed.module().intern_string("eq");
    let eq_attr = ctx.intern_attr(AttrValue::Str(eq_str, TokenSpanIndex::INVALID));
    let is_t0 = emit_at_val(ed, ctx, lblk, "arith.cmpi", &[tid, c0], i1_ty, &[("predicate", eq_attr)]);
    let should_write = emit_at_val(ed, ctx, lblk, "arith.andi", &[has_work, is_t0], i1_ty, &[]);

    let lreg = ed.module().block(lblk).parent;
    let write_blk = ed.create_block(lreg, Some(lblk), &[]);
    let done_blk = ed.create_block(lreg, Some(write_blk), &[]);
    ed.create_op_at(ctx, Place::End(lblk), "cf.cond_br", &[should_write], &[], &[], &[(write_blk, &[]), (done_blk, &[])]);

    let init_acc = if k.acc_is_memref {
        emit_at_val(ed, ctx, write_blk, "memref.load", &[k.acc_slot], k.acc_ty, &[])
    } else {
        emit_at_val(ed, ctx, write_blk, "llvm.load", &[k.acc_slot], k.acc_ty, &[])
    };
    let final_acc = emit_at_val(ed, ctx, write_blk, k.combine_op_name, &[init_acc, block_acc], k.acc_ty, &[]);
    if k.acc_is_memref {
        ed.create_op_at(ctx, Place::End(write_blk), "memref.store", &[final_acc, k.acc_slot], &[], &[], &[]);
    } else {
        ed.create_op_at(ctx, Place::End(write_blk), "llvm.store", &[final_acc, k.acc_slot], &[], &[], &[]);
    }
    ed.create_op_at(ctx, Place::End(write_blk), "cf.br", &[], &[], &[], &[(done_blk, &[])]);
    ed.create_op_at(ctx, Place::End(done_blk), "gpu.terminator", &[], &[], &[], &[]);
    ed.erase_op(k.loop_op);
}

/// Returns the root `llvm.alloca` op if `ptr` is a direct or constant-GEP offset into an
/// `llvm.alloca` that is ONLY ever used inside `loop_op` (safe to privatize per GPU thread).
fn thread_private_alloca(module: &Module, mut ptr: ValueId, loop_op: OpId) -> Option<OpId> {
    for _ in 0..4 {
        let ValueDef::OpResult { op } = module.value(ptr).def else { return None };
        let d = module.op(op);
        match module.get_string(d.name) {
            "llvm.getelementptr" => {
                ptr = d.operands.first()?.value;
            }
            "llvm.alloca" => {
                let v = d.results.first()?.0;
                let mut stack = vec![v];
                let mut seen = Vec::new();
                while let Some(cur) = stack.pop() {
                    if seen.contains(&cur) {
                        continue;
                    }
                    seen.push(cur);
                    for (oid, odata) in module.ops.iter() {
                        if !odata.parent.is_valid() {
                            continue;
                        }
                        if odata.operands.iter().any(|u| u.value == cur) && !op_is_inside(module, oid, loop_op) {
                            if module.get_string(odata.name) == "llvm.getelementptr"
                                && let Some(&(rv, _)) = odata.results.first()
                            {
                                stack.push(rv);
                                continue;
                            }
                            return None;
                        }
                    }
                }
                return Some(op);
            }
            _ => return None,
        }
    }
    None
}

/// Records that a kernel accesses the thread-private `alloca_op` through `ptr`: the alloca is cloned into each thread, and so
/// is every `getelementptr` of it made outside the loop that `ptr` is reached through, or the access would go to the one
/// array every thread shares (a load through a `gep` hoisted above the loop read the original, not the thread's own).
fn note_private(module: &Module, mut ptr: ValueId, alloca_op: OpId, loop_op: OpId, private: &mut Vec<OpId>) {
    if !private.contains(&alloca_op) {
        private.push(alloca_op);
    }
    let mut geps = Vec::new();
    for _ in 0..4 {
        let ValueDef::OpResult { op } = module.value(ptr).def else { break };
        let d = module.op(op);
        if module.get_string(d.name) != "llvm.getelementptr" {
            break;
        }
        if !op_is_inside(module, op, loop_op) {
            geps.push(op);
        }
        let Some(base) = d.operands.first() else { break };
        ptr = base.value;
    }
    // the one nearest the alloca first, so each is cloned after what it is made from
    for gep in geps.into_iter().rev() {
        if !private.contains(&gep) {
            private.push(gep);
        }
    }
}

fn op_is_inside(module: &Module, op: OpId, ancestor: OpId) -> bool {
    let mut blk = module.op(op).parent;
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

struct Gpu3DKernel {
    outer_op: OpId,
    pre_ops: Vec<OpId>,
    per_thread_ops: Vec<OpId>,
    /// Loop-private `llvm.alloca`s (and their outer GEPs) cloned inside each GPU thread's region.
    private_allocas: Vec<OpId>,
    lb0: BoundExpr,
    ub0: BoundExpr,
    lb1: BoundExpr,
    ub1: BoundExpr,
    lb2: BoundExpr,
    ub2: BoundExpr,
    iv0: ValueId,
    iv1: ValueId,
    iv2: ValueId,
    body_ops: Vec<OpId>,
}

/// Extracts `(lb, ub, expected_yield)` from either `affine.for` (step 1) or unit-step `scf.for`
/// with no loop results.
fn loop_bounds_any(ctx: &Context, module: &Module, op: OpId) -> Option<(BoundExpr, BoundExpr, &'static str)> {
    let name = module.get_string(module.op(op).name);
    if name == "affine.for" {
        let (lb, ub, _) = affine_for_bounds(ctx, module, op)?;
        Some((lb, ub, "affine.yield"))
    } else if name == "scf.for" {
        let d = module.op(op);
        if !d.results.is_empty() || d.operands.len() != 3 {
            return None;
        }
        let step = d.operands[2].value;
        let step_is_one = match module.value(step).def {
            ValueDef::OpResult { op: sop, .. } if module.get_string(module.op(sop).name) == "arith.constant" => {
                int_attr_i64(ctx, module, sop, "value") == Some(1)
            }
            _ => false,
        };
        if !step_is_one {
            return None;
        }
        Some((BoundExpr::Val(d.operands[0].value), BoundExpr::Val(d.operands[1].value), "scf.yield"))
    } else {
        None
    }
}

/// Matches a perfectly nested 3D loop (`z` outer, `y` middle, `x` inner; `affine.for` or unit-step
/// `scf.for`) whose inner body writes each `(z, y, x)` element independently, for 3D `gpu.launch`.
fn match_gpu_3d_affine_kernel(ctx: &Context, module: &Module, outer_op: OpId) -> Option<Gpu3DKernel> {
    let (lb0, ub0, _) = affine_for_bounds(ctx, module, outer_op)?;
    let oreg = *module.op(outer_op).regions.first()?;
    if module.region(oreg).blocks.len() != 1 {
        return None;
    }
    let oblk = module.region(oreg).blocks[0];
    let iv0 = *module.block(oblk).args.first()?;
    let oops: Vec<OpId> = module.block_ops(oblk).collect();
    if oops.len() < 2 || module.get_string(module.op(*oops.last()?).name) != "affine.yield" {
        return None;
    }
    let mid_op = oops[oops.len() - 2];
    let mut between = BetweenLoops::default();
    between.add(module, &oops[..oops.len() - 2], &[iv0], outer_op)?;
    let (lb1, ub1, mid_yield) = loop_bounds_any(ctx, module, mid_op)?;
    let mreg = *module.op(mid_op).regions.first()?;
    if module.region(mreg).blocks.len() != 1 {
        return None;
    }
    let mblk = module.region(mreg).blocks[0];
    let iv1 = *module.block(mblk).args.first()?;
    let mops: Vec<OpId> = module.block_ops(mblk).collect();
    if mops.len() < 2 || module.get_string(module.op(*mops.last()?).name) != mid_yield {
        return None;
    }
    let inner_op = mops[mops.len() - 2];
    between.add(module, &mops[..mops.len() - 2], &[iv0, iv1], outer_op)?;
    let BetweenLoops { hoisted: pre_ops, per_thread: per_thread_ops } = between;
    let (lb2, ub2, inner_yield) = loop_bounds_any(ctx, module, inner_op)?;
    let is_hoistable = |b: BoundExpr| match b {
        BoundExpr::Const(_) => true,
        BoundExpr::Val(v) => {
            !is_defined_inside(module, v, outer_op)
                || matches!(module.value(v).def, ValueDef::OpResult { op, .. } if pre_ops.contains(&op))
        }
    };
    if !is_hoistable(lb1) || !is_hoistable(ub1) || !is_hoistable(lb2) || !is_hoistable(ub2) {
        return None;
    }
    let ireg = *module.op(inner_op).regions.first()?;
    if module.region(ireg).blocks.len() != 1 {
        return None;
    }
    let iblk = module.region(ireg).blocks[0];
    let iv2 = *module.block(iblk).args.first()?;
    let iops: Vec<OpId> = module.block_ops(iblk).collect();
    if iops.len() < 2 || module.get_string(module.op(*iops.last()?).name) != inner_yield {
        return None;
    }
    let body_ops = iops[..iops.len() - 1].to_vec();
    let mut nested = Vec::new();
    if !collect_nested_ops(module, &body_ops, &mut nested) {
        return None;
    }

    let mut written: AHashMap<MemRoot, Vec<ValueId>> = AHashMap::new();
    let mut loads: Vec<(MemRoot, Vec<ValueId>)> = Vec::new();
    let mut private_allocas: Vec<OpId> = Vec::new();
    for &op in &nested {
        let d = module.op(op);
        let name = module.get_string(d.name);
        match name {
            "affine.store" | "memref.store" => {
                if d.operands.len() < 3 {
                    return None;
                }
                let root = trace_mem_root(module, d.operands[1].value, outer_op)?;
                let idxs: Vec<ValueId> = d.operands[2..].iter().map(|u| strip_index_cast(module, u.value)).collect();
                if let Some(prev) = written.get(&root)
                    && prev != &idxs
                {
                    return None;
                }
                written.insert(root, idxs);
            }
            "llvm.store" => {
                if d.operands.len() != 2 {
                    return None;
                }
                let dst = d.operands[1].value;
                if let Some(alloca_op) = thread_private_alloca(module, dst, outer_op) {
                    note_private(module, dst, alloca_op, outer_op, &mut private_allocas);
                    continue;
                }
                let (root, idx) = trace_gep_access(module, dst, outer_op)?;
                let idxs = vec![idx];
                if let Some(prev) = written.get(&root)
                    && prev != &idxs
                {
                    return None;
                }
                written.insert(root, idxs);
            }
            "affine.load" | "memref.load" => {
                if d.operands.len() < 2 {
                    return None;
                }
                let root = trace_mem_root(module, d.operands[0].value, outer_op)?;
                let idxs: Vec<ValueId> = d.operands[1..].iter().map(|u| strip_index_cast(module, u.value)).collect();
                loads.push((root, idxs));
            }
            "llvm.load" => {
                if d.operands.len() != 1 {
                    return None;
                }
                let ptr = d.operands[0].value;
                if let Some(alloca_op) = thread_private_alloca(module, ptr, outer_op) {
                    note_private(module, ptr, alloca_op, outer_op, &mut private_allocas);
                    continue;
                }
                if let Some((root, idx)) = trace_gep_access(module, ptr, outer_op) {
                    loads.push((root, vec![idx]));
                } else if trace_mem_root(module, ptr, outer_op).is_none() && is_defined_inside(module, ptr, outer_op) {
                    return None;
                }
            }
            other if is_gpu_safe_pure_op(other) => {}
            _ => return None,
        }
    }
    if written.is_empty() {
        return None;
    }
    for (root, idxs) in loads {
        if let Some(widxs) = written.get(&root)
            && widxs != &idxs
        {
            return None;
        }
    }
    Some(Gpu3DKernel {
        outer_op,
        pre_ops,
        per_thread_ops,
        private_allocas,
        lb0,
        ub0,
        lb1,
        ub1,
        lb2,
        ub2,
        iv0,
        iv1,
        iv2,
        body_ops,
    })
}

fn lower_3d_kernel_to_gpu(ed: &mut Editor<'_>, ctx: &Context, k: &Gpu3DKernel) {
    let loc = ed.module().op(k.outer_op).loc;
    ed.set_loc(loc);

    let idx_ty = ctx.intern_type(Type::Index);
    let i1_ty = ctx.intern_type(Type::Integer(1));
    let mut pre_remap: AHashMap<ValueId, ValueId> = AHashMap::new();
    for &pop in &k.pre_ops {
        let (pname, poperands, pres_tys, porig_res, pattrs, ploc) = {
            let m = ed.module();
            let d = m.op(pop);
            let name = m.get_string(d.name).to_owned();
            let operands: Vec<ValueId> = d.operands.iter().map(|u| pre_remap.get(&u.value).copied().unwrap_or(u.value)).collect();
            let res_tys: Vec<TypeId> = d.results.iter().map(|&(v, _)| m.value(v).ty).collect();
            let orig_res: Vec<ValueId> = d.results.iter().map(|&(v, _)| v).collect();
            let mut attrs = Vec::new();
            if let Some(AttrValue::Dict(items, _)) = ctx.get_attr(d.attrs) {
                for &(ak, av) in items {
                    attrs.push((m.get_string(ak).to_owned(), av));
                }
            }
            (name, operands, res_tys, orig_res, attrs, d.loc)
        };
        ed.set_loc(ploc);
        let attr_refs: Vec<(&str, crate::parser::ir::ids::AttrId)> = pattrs.iter().map(|(ak, av)| (ak.as_str(), *av)).collect();
        let nop = ed.create_op_before(ctx, k.outer_op, &pname, &poperands, &pres_tys, &attr_refs);
        let nres: Vec<ValueId> = ed.module().op(nop).results.iter().map(|&(v, _)| v).collect();
        for (o, n) in porig_res.into_iter().zip(nres.into_iter()) {
            pre_remap.insert(o, n);
        }
    }
    ed.set_loc(loc);
    let remap_bound = |b: BoundExpr| match b {
        BoundExpr::Const(n) => BoundExpr::Const(n),
        BoundExpr::Val(v) => BoundExpr::Val(pre_remap.get(&v).copied().unwrap_or(v)),
    };
    let lb0 = remap_bound(k.lb0).materialize(ed, ctx, k.outer_op);
    let ub0 = remap_bound(k.ub0).materialize(ed, ctx, k.outer_op);
    let lb1 = remap_bound(k.lb1).materialize(ed, ctx, k.outer_op);
    let ub1 = remap_bound(k.ub1).materialize(ed, ctx, k.outer_op);
    let lb2 = remap_bound(k.lb2).materialize(ed, ctx, k.outer_op);
    let ub2 = remap_bound(k.ub2).materialize(ed, ctx, k.outer_op);
    let c1 = emit_index_const_before(ed, ctx, k.outer_op, 1);
    let c4 = emit_index_const_before(ed, ctx, k.outer_op, 4);
    let c8 = emit_index_const_before(ed, ctx, k.outer_op, 8);

    let ugt = ed.module().intern_string("ugt");
    let ugt_attr = ctx.intern_attr(AttrValue::Str(ugt, TokenSpanIndex::INVALID));
    let h0 = emit_before_val(ed, ctx, k.outer_op, "arith.cmpi", &[ub0, lb0], i1_ty, &[("predicate", ugt_attr)]);
    let h1 = emit_before_val(ed, ctx, k.outer_op, "arith.cmpi", &[ub1, lb1], i1_ty, &[("predicate", ugt_attr)]);
    let h2 = emit_before_val(ed, ctx, k.outer_op, "arith.cmpi", &[ub2, lb2], i1_ty, &[("predicate", ugt_attr)]);
    let h01 = emit_before_val(ed, ctx, k.outer_op, "arith.andi", &[h0, h1], i1_ty, &[]);
    let has_work = emit_before_val(ed, ctx, k.outer_op, "arith.andi", &[h01, h2], i1_ty, &[]);

    let raw_z = emit_before_val(ed, ctx, k.outer_op, "arith.subi", &[ub0, lb0], idx_ty, &[]);
    let raw_y = emit_before_val(ed, ctx, k.outer_op, "arith.subi", &[ub1, lb1], idx_ty, &[]);
    let raw_x = emit_before_val(ed, ctx, k.outer_op, "arith.subi", &[ub2, lb2], idx_ty, &[]);
    let trip_z = emit_before_val(ed, ctx, k.outer_op, "arith.select", &[has_work, raw_z, c1], idx_ty, &[]);
    let trip_y = emit_before_val(ed, ctx, k.outer_op, "arith.select", &[has_work, raw_y, c1], idx_ty, &[]);
    let trip_x = emit_before_val(ed, ctx, k.outer_op, "arith.select", &[has_work, raw_x, c1], idx_ty, &[]);
    let bz = emit_before_val(ed, ctx, k.outer_op, "arith.minui", &[trip_z, c4], idx_ty, &[]);
    let by = emit_before_val(ed, ctx, k.outer_op, "arith.minui", &[trip_y, c8], idx_ty, &[]);
    let bx = emit_before_val(ed, ctx, k.outer_op, "arith.minui", &[trip_x, c8], idx_ty, &[]);
    let bz_m1 = emit_before_val(ed, ctx, k.outer_op, "arith.subi", &[bz, c1], idx_ty, &[]);
    let by_m1 = emit_before_val(ed, ctx, k.outer_op, "arith.subi", &[by, c1], idx_ty, &[]);
    let bx_m1 = emit_before_val(ed, ctx, k.outer_op, "arith.subi", &[bx, c1], idx_ty, &[]);
    let num_z = emit_before_val(ed, ctx, k.outer_op, "arith.addi", &[trip_z, bz_m1], idx_ty, &[]);
    let num_y = emit_before_val(ed, ctx, k.outer_op, "arith.addi", &[trip_y, by_m1], idx_ty, &[]);
    let num_x = emit_before_val(ed, ctx, k.outer_op, "arith.addi", &[trip_x, bx_m1], idx_ty, &[]);
    let gz = emit_before_val(ed, ctx, k.outer_op, "arith.divui", &[num_z, bz], idx_ty, &[]);
    let gy = emit_before_val(ed, ctx, k.outer_op, "arith.divui", &[num_y, by], idx_ty, &[]);
    let gx = emit_before_val(ed, ctx, k.outer_op, "arith.divui", &[num_x, bx], idx_ty, &[]);

    let buffers = collect_gpu_buffers(ed, ctx, k.outer_op, k.outer_op, &[k.per_thread_ops.as_slice(), &k.body_ops].concat());
    let mut launch_ops = vec![gx, gy, gz, bx, by, bz];
    launch_ops.extend_from_slice(&buffers);
    let launch = ed.create_op_before(ctx, k.outer_op, "gpu.launch", &launch_ops, &[], &[]);
    let (_, lblk) = ed.create_region(launch, RegionKind::SsaCfg, &[]);

    let dx = ed.module().intern_string("x");
    let dy = ed.module().intern_string("y");
    let dz = ed.module().intern_string("z");
    let dx_attr = ctx.intern_attr(AttrValue::Str(dx, TokenSpanIndex::INVALID));
    let dy_attr = ctx.intern_attr(AttrValue::Str(dy, TokenSpanIndex::INVALID));
    let dz_attr = ctx.intern_attr(AttrValue::Str(dz, TokenSpanIndex::INVALID));
    let gid_x = emit_at_val(ed, ctx, lblk, "gpu.global_id", &[], idx_ty, &[("dim", dx_attr)]);
    let gid_y = emit_at_val(ed, ctx, lblk, "gpu.global_id", &[], idx_ty, &[("dim", dy_attr)]);
    let gid_z = emit_at_val(ed, ctx, lblk, "gpu.global_id", &[], idx_ty, &[("dim", dz_attr)]);
    let z_val = emit_at_val(ed, ctx, lblk, "arith.addi", &[lb0, gid_z], idx_ty, &[]);
    let y_val = emit_at_val(ed, ctx, lblk, "arith.addi", &[lb1, gid_y], idx_ty, &[]);
    let x_val = emit_at_val(ed, ctx, lblk, "arith.addi", &[lb2, gid_x], idx_ty, &[]);

    let ult = ed.module().intern_string("ult");
    let ult_attr = ctx.intern_attr(AttrValue::Str(ult, TokenSpanIndex::INVALID));
    let ok_z = emit_at_val(ed, ctx, lblk, "arith.cmpi", &[z_val, ub0], i1_ty, &[("predicate", ult_attr)]);
    let ok_y = emit_at_val(ed, ctx, lblk, "arith.cmpi", &[y_val, ub1], i1_ty, &[("predicate", ult_attr)]);
    let ok_x = emit_at_val(ed, ctx, lblk, "arith.cmpi", &[x_val, ub2], i1_ty, &[("predicate", ult_attr)]);
    let ok_zy = emit_at_val(ed, ctx, lblk, "arith.andi", &[ok_z, ok_y], i1_ty, &[]);
    let ok_zyx = emit_at_val(ed, ctx, lblk, "arith.andi", &[ok_zy, ok_x], i1_ty, &[]);
    let inb = emit_at_val(ed, ctx, lblk, "arith.andi", &[has_work, ok_zyx], i1_ty, &[]);

    let lreg = ed.module().block(lblk).parent;
    let iblk = ed.create_block(lreg, Some(lblk), &[]);
    let done_blk = ed.create_block(lreg, Some(iblk), &[]);
    ed.create_op_at(ctx, Place::End(lblk), "cf.cond_br", &[inb], &[], &[], &[(iblk, &[]), (done_blk, &[])]);

    let mut remap: AHashMap<ValueId, ValueId> = pre_remap;
    remap.insert(k.iv0, z_val);
    remap.insert(k.iv1, y_val);
    remap.insert(k.iv2, x_val);
    if !k.private_allocas.is_empty() {
        clone_kernel_body_ops(ed, ctx, &k.private_allocas, iblk, &mut remap);
    }
    clone_kernel_body_ops(ed, ctx, &k.per_thread_ops, iblk, &mut remap);
    clone_kernel_body_ops(ed, ctx, &k.body_ops, iblk, &mut remap);

    ed.create_op_at(ctx, Place::End(iblk), "cf.br", &[], &[], &[], &[(done_blk, &[])]);
    ed.create_op_at(ctx, Place::End(done_blk), "gpu.terminator", &[], &[], &[], &[]);
    ed.erase_op(k.outer_op);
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

    if explicit_gpu {
        fuse_adjacent_gpu_1d_loops(ed, ctx, func);
    }

    let top_loops: Vec<OpId> = {
        let m = ed.module();
        let Some(&reg) = m.op(func).regions.first() else {
            return (0, 0, false);
        };
        let mut out = Vec::new();
        for &blk in &m.region(reg).blocks {
            for op in m.block_ops(blk) {
                let name = m.get_string(m.op(op).name);
                if name == "affine.for" || (explicit_gpu && name == "scf.parallel") {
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
        let op_name = ed.module().get_string(ed.module().op(loop_op).name).to_owned();
        if explicit_gpu && op_name == "scf.parallel" {
            if let Some(par) = match_gpu_1d_scf_parallel(ctx, ed.module(), loop_op) {
                lower_dynamic_1d_kernel_to_gpu(ed, ctx, &par);
                gpu_launches += 1;
            }
            continue;
        }
        if explicit_gpu {
            if let Some(k3d) = match_gpu_3d_affine_kernel(ctx, ed.module(), loop_op) {
                lower_3d_kernel_to_gpu(ed, ctx, &k3d);
                gpu_launches += 1;
                continue;
            }
            if let Some(k2d) = match_gpu_2d_affine_kernel(ctx, ed.module(), loop_op) {
                lower_2d_kernel_to_gpu(ed, ctx, &k2d);
                gpu_launches += 1;
                continue;
            }
        }
        if let Some(ext) = nested_2d_extent(ctx, ed.module(), loop_op) {
            if ext >= CPU_TILE_MIN_ELEMENTS {
                has_big_2d = true;
            }
            continue;
        }
        if let Some(kernel) = match_parallel_1d_kernel(ctx, ed.module(), loop_op) {
            let gpu_min = if explicit_gpu {
                1
            } else {
                GPU_AUTO_MIN_ELEMENTS
            };
            if (is_gpu_target || explicit_gpu) && kernel.ub >= gpu_min {
                lower_1d_kernel_to_gpu(ed, ctx, &kernel);
                gpu_launches += 1;
            } else if let Some(w) = preferred_simd_width(ctx, ed.module(), kernel.elem_ty)
                && kernel.ub >= i64::from(w)
            {
                lower_1d_kernel_to_cpu_simd(ed, ctx, &kernel, w);
                simd_loops += 1;
            }
            continue;
        }
        if explicit_gpu {
            if let Some(dyn_k) = match_gpu_1d_affine_kernel(ctx, ed.module(), loop_op) {
                lower_dynamic_1d_kernel_to_gpu(ed, ctx, &dyn_k);
                gpu_launches += 1;
            } else if let Some(red_k) = match_gpu_1d_reduction_kernel(ctx, ed.module(), loop_op) {
                lower_1d_reduction_to_gpu(ed, ctx, &red_k);
                gpu_launches += 1;
            }
        }
    }

    if !is_gpu_target && !explicit_gpu {
        simd_loops += vectorize_scf_1d_reductions(ed, ctx, func);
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
func.func @transpose_add(%a: memref<128x128xf32>, %b: memref<128x128xf32>, %out: memref<128x128xf32> {mut}) {
  affine.for %i = 0 to 128 {
    affine.for %j = 0 to 128 {
      %x = affine.load %a[%i, %j] : memref<128x128xf32>
      %y = affine.load %b[%j, %i] : memref<128x128xf32>
      %s = arith.addf %x, %y : f32
      affine.store %s, %out[%i, %j] : memref<128x128xf32>
    }
  }
  func.return
}
"#;
        let out = run_pipeline(src, "shaped-schedule, verify-structure, verify-types");
        assert!(
            (out.contains("step 32") || out.contains("step 64")) && out.matches("affine.for").count() == 4,
            "expected 2D nest above L1 threshold to be cache-tiled:\n{out}"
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

    #[test]
    fn shaped_non_multiple_size_emits_simd_main_plus_scalar_tail_and_hoists_splat() {
        let src = r#"
func.func @scale_67(%a: memref<67xf32>, %out: memref<67xf32> {mut}, %k: f32) {
  affine.for %i = 0 to 67 {
    %x = affine.load %a[%i] : memref<67xf32>
    %r = arith.mulf %x, %k : f32
    affine.store %r, %out[%i] : memref<67xf32>
  }
  func.return
}
"#;
        let out = run_pipeline(src, "shaped-schedule, verify-structure, verify-types");
        assert!(out.contains("vector.load") && out.contains("vector.store"), "{out}");
        assert_eq!(out.matches("scf.for").count(), 2, "expected SIMD main + scalar tail:\n{out}");
        // `vector.splat` must be hoisted BEFORE the first `scf.for`.
        let splat_pos = out.find("vector.splat").expect("splat");
        let for_pos = out.find("scf.for").expect("scf.for");
        assert!(splat_pos < for_pos, "expected vector.splat hoisted before loop:\n{out}");
    }

    #[test]
    fn shaped_dynamic_scf_horizontal_reduction_vectorizes_with_tail() {
        let src = r#"
func.func @dot_sum(%a: memref<?xf32>, %b: memref<?xf32>, %n: index) -> f32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %z = arith.constant 0.0 : f32
  %sum = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %z) -> (f32) {
    %x = memref.load %a[%i] : memref<?xf32>
    %y = memref.load %b[%i] : memref<?xf32>
    %p = arith.mulf %x, %y : f32
    %next = arith.addf %acc, %p : f32
    scf.yield %next : f32
  }
  func.return %sum : f32
}
"#;
        let out = run_pipeline(src, "shaped-schedule, verify-structure, verify-types");
        assert!(out.contains("vector.load"), "{out}");
        assert!(out.contains("vector.reduction <add>"), "{out}");
        assert_eq!(out.matches("scf.for").count(), 2, "expected SIMD main + scalar tail:\n{out}");
    }

    #[test]
    fn shaped_narrows_widened_i8_elementwise_loop_to_16_wide_i8_simd() {
        let src = r#"
func.func @add_u8_widened(%a: memref<32xi8>, %b: memref<32xi8>, %out: memref<32xi8> {mut}) {
  affine.for %i = 0 to 32 {
    %x = affine.load %a[%i] : memref<32xi8>
    %y = affine.load %b[%i] : memref<32xi8>
    %xw = arith.extui %x : i8 to i64
    %yw = arith.extui %y : i8 to i64
    %sw = arith.addi %xw, %yw : i64
    %s = arith.trunci %sw : i64 to i8
    affine.store %s, %out[%i] : memref<32xi8>
  }
  func.return
}
"#;
        let out = run_pipeline(src, "shaped-schedule, verify-structure, verify-types");
        assert!(out.contains("vector<16xi8>"), "expected narrowed 16-wide i8 SIMD:\n{out}");
        assert!(!out.contains("arith.extui"), "expected widen/narrow casts eliminated:\n{out}");
    }
}
