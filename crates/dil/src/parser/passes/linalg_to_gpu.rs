//! Lowering pass (`linalg-to-gpu`) that converts bufferized `linalg.matmul`,
//! `linalg.matvec`, and `linalg.batch_matmul` ops into calls to the runtime BLAS /
//! Metal 4 MPP dispatch hooks (`@__dark_gpu_gemm`, `@__dark_gpu_gemv`,
//! `@__dark_gpu_gemm_batched`) implemented in `std.gpu.rt`:
//! - Apple Silicon (macOS 26+): Metal 4 `MetalPerformancePrimitives` (`mpp::tensor_ops::matmul2d`)
//!   + coalesced SIMD-group `simd_sum` GEMV
//! - NVIDIA GPUs: cuBLAS (`libcublas.so.12` / `cublas64_12.dll`)
//! - AMD GPUs: rocBLAS (`librocblas.so` / `rocblas.dll`)
//! - CPU fallback: Apple Accelerate `cblas_sgemm`/`cblas_sgemv` (AMX) or scalar loop.

use dark_lang_common::index::Index;
use smallvec::SmallVec;

use crate::parser::{
    ir::{
        attr::AttrValue,
        context::Context,
        ids::{BlockId, OpId, TypeId, ValueId},
        loc::TokenSpanIndex,
        module::Module,
        types::{Dim, FloatKind, Type, TypeSig},
    },
    pass::{Editor, Pass, PassCx, PassResult, Place},
};

#[derive(Default)]
pub struct LinalgToGpuPass;

impl Pass for LinalgToGpuPass {
    fn name(&self) -> &'static str {
        "linalg-to-gpu"
    }

    fn run(&mut self, cx: &mut PassCx<'_>, _target: OpId) -> PassResult {
        let ctx = cx.ctx;
        let mut ed = cx.edit()?;
        let lowered = run_linalg_to_gpu(&mut ed, ctx);
        cx.stat("linalg_ops_lowered_to_gpu", lowered);
        Ok(())
    }
}

/// Element dtype metadata: `(dtype_name, byte_width, blas_float_code)`.
/// `blas_float_code` is `Some(0..=3)` for f32/f16/bf16/f64 and `None` for integer types.
fn elem_dtype(ctx: &Context, elem: TypeId) -> Option<(&'static str, i64, Option<i64>)> {
    match ctx.get_type(elem.base())? {
        Type::Float(FloatKind::F32) => Some(("f32", 4, Some(0))),
        Type::Float(FloatKind::F16) => Some(("f16", 2, Some(1))),
        Type::Float(FloatKind::BF16) => Some(("bf16", 2, Some(2))),
        Type::Float(FloatKind::F64) => Some(("f64", 8, Some(3))),
        Type::Integer(8) => Some(("i8", 1, None)),
        Type::Integer(16) => Some(("i16", 2, None)),
        Type::Integer(32) => Some(("i32", 4, None)),
        Type::Integer(64) => Some(("i64", 8, None)),
        _ => None,
    }
}

/// Returns true if Apple Metal 4 `mpp::tensor_ops::matmul2d` natively supports `(da, db) -> dc`.
fn is_mpp_supported(da: &str, db: &str, dc: &str) -> bool {
    matches!(
        (da, db, dc),
        ("f32", "f32", "f32")
            | ("f16", "f16", "f16" | "f32")
            | ("bf16", "bf16", "bf16" | "f32")
            | ("f16", "f32", "f32")
            | ("f32", "f16", "f32")
            | ("bf16", "f32", "f32")
            | ("f32", "bf16", "f32")
            | ("f16", "bf16", "f16" | "bf16" | "f32")
            | ("bf16", "f16", "f16" | "bf16" | "f32")
            | ("i8", "i8", "i32")
            | ("f16", "i8", "f16" | "f32")
            | ("i8", "f16", "f16" | "f32")
            | ("f32", "i8", "f32")
            | ("i8", "f32", "f32")
            | ("bf16", "i8", "bf16" | "f32")
            | ("i8", "bf16", "bf16" | "f32")
    )
}

/// Returns `(elem_ty, dims)` if `v` is a contiguous (non-strided) `memref<...xT>`.
fn contiguous_memref(ctx: &Context, m: &Module, v: ValueId) -> Option<(TypeId, Vec<Dim>)> {
    let ty = m.value(v).ty;
    match ctx.get_type(ty.base())? {
        Type::Memref { elem, dims, attrs } if !attrs.is_valid() => {
            Some((*elem, dims.to_vec()))
        }
        _ => None,
    }
}

fn ensure_decl(
    ed: &mut Editor<'_>,
    ctx: &Context,
    root_blk: BlockId,
    name: &str,
    inputs: &[TypeId],
    outputs: &[TypeId],
) {
    let exists = ed.module().block_ops(root_blk).any(|op| {
        let d = ed.module().op(op);
        ed.module().get_string(d.name) == "func.func"
            && d.sym_name.is_valid()
            && ed.module().get_ident(d.sym_name) == name
    });
    if exists {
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

fn emit_const_int(
    ed: &mut Editor<'_>,
    ctx: &Context,
    place: Place,
    ty: TypeId,
    val: i64,
) -> ValueId {
    let id = ed.module().intern_int(i128::from(val));
    let inner = ctx.intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID));
    let typed = ctx.intern_attr(AttrValue::Typed {
        value: inner,
        ty,
        span: TokenSpanIndex::INVALID,
    });
    let op = ed.create_op_at(ctx, place, "arith.constant", &[], &[ty], &[("value", typed)], &[]);
    ed.module().op(op).results[0].0
}

fn emit_const_f32_zero(ed: &mut Editor<'_>, ctx: &Context, place: Place) -> ValueId {
    let i32_ty = ctx.intern_type(Type::Integer(32));
    let f32_ty = ctx.intern_type(Type::Float(FloatKind::F32));
    let zero = emit_const_int(ed, ctx, place, i32_ty, 0);
    let op = ed.create_op_at(ctx, place, "arith.sitofp", &[zero], &[f32_ty], &[], &[]);
    ed.module().op(op).results[0].0
}

fn emit_const_f32_one(ed: &mut Editor<'_>, ctx: &Context, place: Place) -> ValueId {
    let i32_ty = ctx.intern_type(Type::Integer(32));
    let f32_ty = ctx.intern_type(Type::Float(FloatKind::F32));
    let one = emit_const_int(ed, ctx, place, i32_ty, 1);
    let op = ed.create_op_at(ctx, place, "arith.sitofp", &[one], &[f32_ty], &[], &[]);
    ed.module().op(op).results[0].0
}

fn attr_is_zero(ctx: &Context, m: &Module, a: &AttrValue) -> bool {
    match a {
        AttrValue::Int(id, _) => m.integer(*id).and_then(|v| v.to_i128()) == Some(0),
        AttrValue::Real(id, _) => {
            m.real(*id).is_some_and(|r| {
                if r.is_decimal {
                    r.to_string().parse::<f64>().ok() == Some(0.0)
                } else {
                    r.mantissa.to_f64() == 0.0
                }
            })
        }
        AttrValue::Typed { value, .. } => ctx.get_attr(*value).is_some_and(|inner| attr_is_zero(ctx, m, inner)),
        _ => false,
    }
}

fn is_zero_const(ctx: &Context, m: &Module, v: ValueId) -> bool {
    let crate::parser::ir::value::ValueDef::OpResult { op } = m.value(v).def else {
        return false;
    };
    let d = m.op(op);
    match m.get_string(d.name) {
        "arith.constant" => match ctx.get_attr(d.attrs) {
            Some(AttrValue::Dict(items, _)) => items.iter().any(|&(k, a)| {
                m.get_string(k) == "value" && ctx.get_attr(a).is_some_and(|av| attr_is_zero(ctx, m, av))
            }),
            _ => false,
        },
        "arith.sitofp" | "arith.uitofp" | "arith.extf" | "arith.truncf" => {
            d.operands.first().is_some_and(|u| is_zero_const(ctx, m, u.value))
        }
        _ => false,
    }
}

/// If `op` is immediately preceded in its block (ignoring pure index/cast/const ops)
/// by `linalg.fill ins(%zero) outs(%dst)`, returns that fill op so it can be fused
/// into `mode = "multiply"` / `beta = 0.0` (avoiding reading `dst` from memory).
fn find_preceding_zero_fill(ctx: &Context, m: &Module, op: OpId, dst: ValueId) -> Option<OpId> {
    let parent = m.op(op).parent;
    if !parent.is_valid() {
        return None;
    }
    let mut prev_ops: Vec<OpId> = Vec::new();
    for cur in m.block_ops(parent) {
        if cur == op {
            break;
        }
        prev_ops.push(cur);
    }
    for prev in prev_ops.into_iter().rev() {
        let d = m.op(prev);
        let name = m.get_string(d.name);
        if name == "linalg.fill" && d.operands.len() == 2 && d.operands[1].value == dst {
            return is_zero_const(ctx, m, d.operands[0].value).then_some(prev);
        }
        // Any op that touches `dst` or has memory side effects blocks fusion.
        if d.operands.iter().any(|u| u.value == dst) {
            return None;
        }
        let pure = name.starts_with("arith.")
            || matches!(
                name,
                "memref.dim"
                    | "memref.extract_aligned_pointer_as_index"
                    | "llvm.inttoptr"
                    | "llvm.ptrtoint"
                    | "builtin.unrealized_conversion_cast"
            );
        if !pure {
            return None;
        }
    }
    None
}

fn emit_memref_ptr(ed: &mut Editor<'_>, ctx: &Context, before: OpId, mr: ValueId) -> ValueId {
    let idx_ty = ctx.intern_type(Type::Index);
    let ptr_ty = ctx.intern_type(Type::Ptr);
    let i64_ty = ctx.intern_type(Type::Integer(64));
    let ext = ed.create_op_at(
        ctx,
        Place::Before(before),
        "memref.extract_aligned_pointer_as_index",
        &[mr],
        &[idx_ty],
        &[],
        &[],
    );
    let addr_idx = ed.module().op(ext).results[0].0;
    let cast = ed.create_op_at(
        ctx,
        Place::Before(before),
        "arith.index_cast",
        &[addr_idx],
        &[i64_ty],
        &[],
        &[],
    );
    let addr_i64 = ed.module().op(cast).results[0].0;
    let ptr_op = ed.create_op_at(
        ctx,
        Place::Before(before),
        "llvm.inttoptr",
        &[addr_i64],
        &[ptr_ty],
        &[],
        &[],
    );
    ed.module().op(ptr_op).results[0].0
}

fn emit_dim_index(
    ed: &mut Editor<'_>,
    ctx: &Context,
    before: OpId,
    mr: ValueId,
    dim: Dim,
    axis: i64,
) -> ValueId {
    let idx_ty = ctx.intern_type(Type::Index);
    match dim {
        Dim::Fixed(n) => emit_const_int(ed, ctx, Place::Before(before), idx_ty, n as i64),
        Dim::Dynamic | Dim::Param(_) => {
            let ax = emit_const_int(ed, ctx, Place::Before(before), idx_ty, axis);
            let op = ed.create_op_at(
                ctx,
                Place::Before(before),
                "memref.dim",
                &[mr, ax],
                &[idx_ty],
                &[],
                &[],
            );
            ed.module().op(op).results[0].0
        }
    }
}

fn emit_call(
    ed: &mut Editor<'_>,
    ctx: &Context,
    place: Place,
    callee: &str,
    operands: &[ValueId],
) {
    let sym = ed.module().intern_ident(callee);
    let callee_attr = ctx.intern_attr(AttrValue::SymbolRef(SmallVec::from_elem(sym, 1), TokenSpanIndex::INVALID));
    ed.create_op_at(
        ctx,
        place,
        "func.call",
        operands,
        &[],
        &[("callee", callee_attr)],
        &[],
    );
}

fn run_linalg_to_gpu(ed: &mut Editor<'_>, ctx: &Context) -> u64 {
    let root_blk = ed.module().region(ed.module().op(ed.module().root).regions[0]).blocks[0];
    let idx_ty = ctx.intern_type(Type::Index);
    let ptr_ty = ctx.intern_type(Type::Ptr);
    let i32_ty = ctx.intern_type(Type::Integer(32));
    let f32_ty = ctx.intern_type(Type::Float(FloatKind::F32));

    let candidates: Vec<(OpId, String)> = ed
        .module()
        .ops
        .iter()
        .filter_map(|(id, d)| {
            if !d.parent.is_valid() || !d.results.is_empty() || d.operands.len() != 3 {
                return None;
            }
            let name = ed.module().get_string(d.name);
            if matches!(name, "linalg.matmul" | "linalg.matvec" | "linalg.batch_matmul") {
                Some((id, name.to_owned()))
            } else {
                None
            }
        })
        .collect();

    if candidates.is_empty() {
        return 0;
    }

    let mut lowered = 0u64;
    let mut need_gemm = false;
    let mut need_gemv = false;
    let mut need_batched = false;
    let use_metal_launch = cfg!(target_os = "macos");

    let str_attr = |ed: &mut Editor<'_>, s: &str| {
        let id = ed.module().intern_string(s);
        ctx.intern_attr(AttrValue::Str(id, TokenSpanIndex::INVALID))
    };
    let int_attr = |ed: &mut Editor<'_>, v: i64| {
        let id = ed.module().intern_int(i128::from(v));
        ctx.intern_attr(AttrValue::Int(id, TokenSpanIndex::INVALID))
    };
    for (op, name) in candidates {
        let (a, b, c, loc) = {
            let d = ed.module().op(op);
            (d.operands[0].value, d.operands[1].value, d.operands[2].value, d.loc)
        };
        let Some((ea, da)) = contiguous_memref(ctx, ed.module(), a) else { continue };
        let Some((eb, db)) = contiguous_memref(ctx, ed.module(), b) else { continue };
        let Some((ec, dc)) = contiguous_memref(ctx, ed.module(), c) else { continue };
        let Some((dt_a, bytes_elem_a, blas_a)) = elem_dtype(ctx, ea) else { continue };
        let Some((dt_b, bytes_elem_b, blas_b)) = elem_dtype(ctx, eb) else { continue };
        let Some((dt_c, bytes_elem_c, blas_c)) = elem_dtype(ctx, ec) else { continue };
        let mpp_ok = is_mpp_supported(dt_a, dt_b, dt_c);
        let tiled_ok = dt_a != "f64" && dt_b != "f64" && dt_c != "f64";
        let same_blas_float = if ea == eb && ea == ec { blas_a.and(blas_b).and(blas_c) } else { None };
        ed.set_loc(loc);

        match name.as_str() {
            "linalg.matmul" if da.len() == 2 && db.len() == 2 && dc.len() == 2 => {
                // Leave tiny static matmuls (< 4096 MACs) for scalar/SIMD CPU lowering.
                if let (Dim::Fixed(ms), Dim::Fixed(ks), Dim::Fixed(ns)) = (da[0], da[1], db[1]) {
                    if ms.saturating_mul(ks).saturating_mul(ns) < 4096 {
                        continue;
                    }
                }
                if !(use_metal_launch && (mpp_ok || tiled_ok)) && same_blas_float.is_none() {
                    continue;
                }
                let zero_fill = find_preceding_zero_fill(ctx, ed.module(), op, c);
                let pa = emit_memref_ptr(ed, ctx, op, a);
                let pb = emit_memref_ptr(ed, ctx, op, b);
                let pc = emit_memref_ptr(ed, ctx, op, c);
                let m = emit_dim_index(ed, ctx, op, a, da[0], 0);
                let k = emit_dim_index(ed, ctx, op, a, da[1], 1);
                let n = emit_dim_index(ed, ctx, op, b, db[1], 1);
                if use_metal_launch && (mpp_ok || tiled_ok) {
                    let c1 = emit_const_int(ed, ctx, Place::Before(op), idx_ty, 1);
                    let ceb_a = emit_const_int(ed, ctx, Place::Before(op), idx_ty, bytes_elem_a);
                    let ceb_b = emit_const_int(ed, ctx, Place::Before(op), idx_ty, bytes_elem_b);
                    let ceb_c = emit_const_int(ed, ctx, Place::Before(op), idx_ty, bytes_elem_c);
                    let mk = ed.create_op_at(ctx, Place::Before(op), "arith.muli", &[m, k], &[idx_ty], &[], &[]);
                    let ba_op = ed.create_op_at(ctx, Place::Before(op), "arith.muli", &[ed.module().op(mk).results[0].0, ceb_a], &[idx_ty], &[], &[]);
                    let kn = ed.create_op_at(ctx, Place::Before(op), "arith.muli", &[k, n], &[idx_ty], &[], &[]);
                    let bb_op = ed.create_op_at(ctx, Place::Before(op), "arith.muli", &[ed.module().op(kn).results[0].0, ceb_b], &[idx_ty], &[], &[]);
                    let mn = ed.create_op_at(ctx, Place::Before(op), "arith.muli", &[m, n], &[idx_ty], &[], &[]);
                    let bc_op = ed.create_op_at(ctx, Place::Before(op), "arith.muli", &[ed.module().op(mn).results[0].0, ceb_c], &[idx_ty], &[], &[]);
                    let bytes_a = ed.module().op(ba_op).results[0].0;
                    let bytes_b = ed.module().op(bb_op).results[0].0;
                    let bytes_c = ed.module().op(bc_op).results[0].0;
                    let (gx, gy, bx, by, units_name) = if mpp_ok {
                        let c31 = emit_const_int(ed, ctx, Place::Before(op), idx_ty, 31);
                        let c32 = emit_const_int(ed, ctx, Place::Before(op), idx_ty, 32);
                        let c63 = emit_const_int(ed, ctx, Place::Before(op), idx_ty, 63);
                        let c64 = emit_const_int(ed, ctx, Place::Before(op), idx_ty, 64);
                        let c128 = emit_const_int(ed, ctx, Place::Before(op), idx_ty, 128);
                        let n31 = ed.create_op_at(ctx, Place::Before(op), "arith.addi", &[n, c31], &[idx_ty], &[], &[]);
                        let gx_op = ed.create_op_at(ctx, Place::Before(op), "arith.divui", &[ed.module().op(n31).results[0].0, c32], &[idx_ty], &[], &[]);
                        let m63 = ed.create_op_at(ctx, Place::Before(op), "arith.addi", &[m, c63], &[idx_ty], &[], &[]);
                        let gy_op = ed.create_op_at(ctx, Place::Before(op), "arith.divui", &[ed.module().op(m63).results[0].0, c64], &[idx_ty], &[], &[]);
                        (ed.module().op(gx_op).results[0].0, ed.module().op(gy_op).results[0].0, c128, c1, "mpp")
                    } else {
                        let c15 = emit_const_int(ed, ctx, Place::Before(op), idx_ty, 15);
                        let c16 = emit_const_int(ed, ctx, Place::Before(op), idx_ty, 16);
                        let n15 = ed.create_op_at(ctx, Place::Before(op), "arith.addi", &[n, c15], &[idx_ty], &[], &[]);
                        let gx_op = ed.create_op_at(ctx, Place::Before(op), "arith.divui", &[ed.module().op(n15).results[0].0, c16], &[idx_ty], &[], &[]);
                        let m15 = ed.create_op_at(ctx, Place::Before(op), "arith.addi", &[m, c15], &[idx_ty], &[], &[]);
                        let gy_op = ed.create_op_at(ctx, Place::Before(op), "arith.divui", &[ed.module().op(m15).results[0].0, c16], &[idx_ty], &[], &[]);
                        (ed.module().op(gx_op).results[0].0, ed.module().op(gy_op).results[0].0, c16, c16, "tiled")
                    };
                    let launch = ed.create_op_at(
                        ctx,
                        Place::Before(op),
                        "gpu.launch",
                        &[gx, gy, c1, bx, by, c1, pa, bytes_a, pb, bytes_b, pc, bytes_c],
                        &[],
                        &[],
                        &[],
                    );
                    let (_, lblk) = ed.create_region(launch, crate::parser::ir::op::RegionKind::SsaCfg, &[]);
                    let u_attr = str_attr(ed, units_name);
                    let m_mode = str_attr(ed, if zero_fill.is_some() { "multiply" } else { "accumulate" });
                    let dt_sa = str_attr(ed, dt_a);
                    let dt_sb = str_attr(ed, dt_b);
                    let dt_sc = str_attr(ed, dt_c);
                    let tm = int_attr(ed, 64);
                    let tn = int_attr(ed, 32);
                    let sg = int_attr(ed, 4);
                    ed.create_op_at(
                        ctx,
                        Place::End(lblk),
                        "gpu.mma",
                        &[pa, pb, pc, m, n, k],
                        &[],
                        &[
                            ("units", u_attr),
                            ("mode", m_mode),
                            ("dtype_a", dt_sa),
                            ("dtype_b", dt_sb),
                            ("dtype_c", dt_sc),
                            ("tile_m", tm),
                            ("tile_n", tn),
                            ("simd_groups", sg),
                        ],
                        &[],
                    );
                    ed.create_op_at(ctx, Place::End(lblk), "gpu.terminator", &[], &[], &[], &[]);
                } else {
                    let dtype = same_blas_float.unwrap();
                    let dt = emit_const_int(ed, ctx, Place::Before(op), i32_ty, dtype);
                    let beta = if zero_fill.is_some() {
                        emit_const_f32_zero(ed, ctx, Place::Before(op))
                    } else {
                        emit_const_f32_one(ed, ctx, Place::Before(op))
                    };
                    emit_call(ed, ctx, Place::Before(op), "__dark_gpu_gemm", &[pa, pb, pc, m, n, k, dt, beta]);
                    need_gemm = true;
                }
                if let Some(fop) = zero_fill {
                    ed.erase_op(fop);
                }
                ed.erase_op(op);
                lowered += 1;
            }
            "linalg.matvec" if !use_metal_launch && da.len() == 2 && db.len() == 1 && dc.len() == 1 => {
                let Some(dtype) = same_blas_float else { continue };
                if let (Dim::Fixed(ms), Dim::Fixed(ks)) = (da[0], da[1]) {
                    if ms.saturating_mul(ks) < 4096 {
                        continue;
                    }
                }
                let pa = emit_memref_ptr(ed, ctx, op, a);
                let px = emit_memref_ptr(ed, ctx, op, b);
                let py = emit_memref_ptr(ed, ctx, op, c);
                let m = emit_dim_index(ed, ctx, op, a, da[0], 0);
                let k = emit_dim_index(ed, ctx, op, a, da[1], 1);
                let dt = emit_const_int(ed, ctx, Place::Before(op), i32_ty, dtype);
                let beta = emit_const_f32_one(ed, ctx, Place::Before(op));
                emit_call(ed, ctx, Place::Before(op), "__dark_gpu_gemv", &[pa, px, py, m, k, dt, beta]);
                need_gemv = true;
                ed.erase_op(op);
                lowered += 1;
            }
            "linalg.batch_matmul" if da.len() == 3 && db.len() == 3 && dc.len() == 3 => {
                if let (Dim::Fixed(bs), Dim::Fixed(ms), Dim::Fixed(ks), Dim::Fixed(ns)) = (da[0], da[1], da[2], db[2]) {
                    if bs.saturating_mul(ms).saturating_mul(ks).saturating_mul(ns) < 4096 {
                        continue;
                    }
                }
                if !(use_metal_launch && (mpp_ok || tiled_ok)) && same_blas_float.is_none() {
                    continue;
                }
                let zero_fill = find_preceding_zero_fill(ctx, ed.module(), op, c);
                let pa = emit_memref_ptr(ed, ctx, op, a);
                let pb = emit_memref_ptr(ed, ctx, op, b);
                let pc = emit_memref_ptr(ed, ctx, op, c);
                let batch = emit_dim_index(ed, ctx, op, a, da[0], 0);
                let m = emit_dim_index(ed, ctx, op, a, da[1], 1);
                let k = emit_dim_index(ed, ctx, op, a, da[2], 2);
                let n = emit_dim_index(ed, ctx, op, b, db[2], 2);
                if use_metal_launch && (mpp_ok || tiled_ok) {
                    let c1 = emit_const_int(ed, ctx, Place::Before(op), idx_ty, 1);
                    let ceb_a = emit_const_int(ed, ctx, Place::Before(op), idx_ty, bytes_elem_a);
                    let ceb_b = emit_const_int(ed, ctx, Place::Before(op), idx_ty, bytes_elem_b);
                    let ceb_c = emit_const_int(ed, ctx, Place::Before(op), idx_ty, bytes_elem_c);
                    let bmk = ed.create_op_at(ctx, Place::Before(op), "arith.muli", &[batch, m], &[idx_ty], &[], &[]);
                    let mk = ed.create_op_at(ctx, Place::Before(op), "arith.muli", &[ed.module().op(bmk).results[0].0, k], &[idx_ty], &[], &[]);
                    let ba_op = ed.create_op_at(ctx, Place::Before(op), "arith.muli", &[ed.module().op(mk).results[0].0, ceb_a], &[idx_ty], &[], &[]);
                    let bkn = ed.create_op_at(ctx, Place::Before(op), "arith.muli", &[batch, k], &[idx_ty], &[], &[]);
                    let kn = ed.create_op_at(ctx, Place::Before(op), "arith.muli", &[ed.module().op(bkn).results[0].0, n], &[idx_ty], &[], &[]);
                    let bb_op = ed.create_op_at(ctx, Place::Before(op), "arith.muli", &[ed.module().op(kn).results[0].0, ceb_b], &[idx_ty], &[], &[]);
                    let bmn = ed.create_op_at(ctx, Place::Before(op), "arith.muli", &[batch, m], &[idx_ty], &[], &[]);
                    let mn = ed.create_op_at(ctx, Place::Before(op), "arith.muli", &[ed.module().op(bmn).results[0].0, n], &[idx_ty], &[], &[]);
                    let bc_op = ed.create_op_at(ctx, Place::Before(op), "arith.muli", &[ed.module().op(mn).results[0].0, ceb_c], &[idx_ty], &[], &[]);
                    let bytes_a = ed.module().op(ba_op).results[0].0;
                    let bytes_b = ed.module().op(bb_op).results[0].0;
                    let bytes_c = ed.module().op(bc_op).results[0].0;
                    let (gx, gy, bx, by, units_name) = if mpp_ok {
                        let c31 = emit_const_int(ed, ctx, Place::Before(op), idx_ty, 31);
                        let c32 = emit_const_int(ed, ctx, Place::Before(op), idx_ty, 32);
                        let c63 = emit_const_int(ed, ctx, Place::Before(op), idx_ty, 63);
                        let c64 = emit_const_int(ed, ctx, Place::Before(op), idx_ty, 64);
                        let c128 = emit_const_int(ed, ctx, Place::Before(op), idx_ty, 128);
                        let n31 = ed.create_op_at(ctx, Place::Before(op), "arith.addi", &[n, c31], &[idx_ty], &[], &[]);
                        let gx_op = ed.create_op_at(ctx, Place::Before(op), "arith.divui", &[ed.module().op(n31).results[0].0, c32], &[idx_ty], &[], &[]);
                        let m63 = ed.create_op_at(ctx, Place::Before(op), "arith.addi", &[m, c63], &[idx_ty], &[], &[]);
                        let gy_op = ed.create_op_at(ctx, Place::Before(op), "arith.divui", &[ed.module().op(m63).results[0].0, c64], &[idx_ty], &[], &[]);
                        (ed.module().op(gx_op).results[0].0, ed.module().op(gy_op).results[0].0, c128, c1, "mpp")
                    } else {
                        let c15 = emit_const_int(ed, ctx, Place::Before(op), idx_ty, 15);
                        let c16 = emit_const_int(ed, ctx, Place::Before(op), idx_ty, 16);
                        let n15 = ed.create_op_at(ctx, Place::Before(op), "arith.addi", &[n, c15], &[idx_ty], &[], &[]);
                        let gx_op = ed.create_op_at(ctx, Place::Before(op), "arith.divui", &[ed.module().op(n15).results[0].0, c16], &[idx_ty], &[], &[]);
                        let m15 = ed.create_op_at(ctx, Place::Before(op), "arith.addi", &[m, c15], &[idx_ty], &[], &[]);
                        let gy_op = ed.create_op_at(ctx, Place::Before(op), "arith.divui", &[ed.module().op(m15).results[0].0, c16], &[idx_ty], &[], &[]);
                        (ed.module().op(gx_op).results[0].0, ed.module().op(gy_op).results[0].0, c16, c16, "tiled")
                    };
                    let launch = ed.create_op_at(
                        ctx,
                        Place::Before(op),
                        "gpu.launch",
                        &[gx, gy, batch, bx, by, c1, pa, bytes_a, pb, bytes_b, pc, bytes_c],
                        &[],
                        &[],
                        &[],
                    );
                    let (_, lblk) = ed.create_region(launch, crate::parser::ir::op::RegionKind::SsaCfg, &[]);
                    let u_attr = str_attr(ed, units_name);
                    let m_mode = str_attr(ed, if zero_fill.is_some() { "multiply" } else { "accumulate" });
                    let dt_sa = str_attr(ed, dt_a);
                    let dt_sb = str_attr(ed, dt_b);
                    let dt_sc = str_attr(ed, dt_c);
                    let tm = int_attr(ed, 64);
                    let tn = int_attr(ed, 32);
                    let sg = int_attr(ed, 4);
                    let bat = int_attr(ed, 1);
                    ed.create_op_at(
                        ctx,
                        Place::End(lblk),
                        "gpu.mma",
                        &[pa, pb, pc, m, n, k],
                        &[],
                        &[
                            ("units", u_attr),
                            ("mode", m_mode),
                            ("dtype_a", dt_sa),
                            ("dtype_b", dt_sb),
                            ("dtype_c", dt_sc),
                            ("tile_m", tm),
                            ("tile_n", tn),
                            ("simd_groups", sg),
                            ("batched", bat),
                        ],
                        &[],
                    );
                    ed.create_op_at(ctx, Place::End(lblk), "gpu.terminator", &[], &[], &[], &[]);
                } else {
                    let dtype = same_blas_float.unwrap();
                    let dt = emit_const_int(ed, ctx, Place::Before(op), i32_ty, dtype);
                    let beta = if zero_fill.is_some() {
                        emit_const_f32_zero(ed, ctx, Place::Before(op))
                    } else {
                        emit_const_f32_one(ed, ctx, Place::Before(op))
                    };
                    emit_call(
                        ed,
                        ctx,
                        Place::Before(op),
                        "__dark_gpu_gemm_batched",
                        &[pa, pb, pc, batch, m, n, k, dt, beta],
                    );
                    need_batched = true;
                }
                if let Some(fop) = zero_fill {
                    ed.erase_op(fop);
                }
                ed.erase_op(op);
                lowered += 1;
            }
            _ => {}
        }
    }

    if need_gemm {
        ensure_decl(
            ed,
            ctx,
            root_blk,
            "__dark_gpu_gemm",
            &[ptr_ty, ptr_ty, ptr_ty, idx_ty, idx_ty, idx_ty, i32_ty, f32_ty],
            &[],
        );
    }
    if need_gemv {
        ensure_decl(
            ed,
            ctx,
            root_blk,
            "__dark_gpu_gemv",
            &[ptr_ty, ptr_ty, ptr_ty, idx_ty, idx_ty, i32_ty, f32_ty],
            &[],
        );
    }
    if need_batched {
        ensure_decl(
            ed,
            ctx,
            root_blk,
            "__dark_gpu_gemm_batched",
            &[ptr_ty, ptr_ty, ptr_ty, idx_ty, idx_ty, idx_ty, idx_ty, i32_ty, f32_ty],
            &[],
        );
    }

    lowered
}
