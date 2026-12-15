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
                | "scf.yield"
                | "scf.execute_region"
        )
}

/// Traces a memref or pointer value back to its loop-invariant root (stripping `memref.as_ptr`,
/// `llvm.getelementptr`, `scf.execute_region` yields, and loads of invariant descriptor slots).
fn trace_mem_root(module: &Module, mut v: ValueId, loop_op: OpId) -> Option<ValueId> {
    for _ in 0..12 {
        match module.value(v).def {
            ValueDef::OpResult { op, .. } if is_defined_inside(module, v, loop_op) => {
                let d = module.op(op);
                match module.get_string(d.name) {
                    "memref.as_ptr" | "llvm.getelementptr" => {
                        v = d.operands.first()?.value;
                    }
                    "llvm.load" => {
                        // Loading a memref descriptor from an invariant env/alloca pointer.
                        let src = d.operands.first()?.value;
                        if !is_defined_inside(module, src, loop_op) {
                            return Some(src);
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
            _ => return Some(v),
        }
    }
    None
}

/// Traces a `llvm.store` / `llvm.load` target pointer to `(mem_root, index_val)` if it is an
/// indexed element access (`gep(as_ptr(mem), idx)`), possibly wrapped in `scf.execute_region`.
fn trace_gep_access(module: &Module, mut ptr: ValueId, loop_op: OpId) -> Option<(ValueId, ValueId)> {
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
    let mut written_roots: Vec<ValueId> = Vec::new();
    let mut loads: Vec<(ValueId, ValueId)> = Vec::new();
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

struct Gpu2DKernel {
    outer_op: OpId,
    pre_inner_ops: Vec<OpId>,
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
    let pre_inner_ops = oops[..oops.len() - 2].to_vec();
    for &pop in &pre_inner_ops {
        let pd = module.op(pop);
        if !pd.regions.is_empty() {
            return None;
        }
        let pname = module.get_string(pd.name);
        if pname != "llvm.load" && !is_gpu_safe_pure_op(pname) {
            return None;
        }
        if pd.operands.iter().any(|u| u.value == iv0 || is_defined_inside(module, u.value, outer_op)) {
            return None;
        }
    }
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
    let mut written: AHashMap<ValueId, Vec<ValueId>> = AHashMap::new();
    let mut loads: Vec<(ValueId, Vec<ValueId>)> = Vec::new();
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
                let (root, idx) = trace_gep_access(module, d.operands[1].value, outer_op)?;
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
                if let Some((root, idx)) = trace_gep_access(module, ptr, outer_op) {
                    loads.push((root, vec![idx]));
                } else if is_defined_inside(module, ptr, outer_op) {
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
    Some(Gpu2DKernel { outer_op, pre_inner_ops, lb0, ub0, lb1, ub1, iv0, iv1, body_ops })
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

    let launch = ed.create_op_before(ctx, k.outer_op, "gpu.launch", &[gx, gy, c1, bx, by, c1], &[], &[]);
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
