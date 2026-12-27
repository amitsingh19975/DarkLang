//! Direct-threaded 16-byte bytecode interpreter for unchecked fast-path execution.
//!
//! Each [`DirectOp`] stores its handler function pointer directly in the first 8 bytes,
//! followed by 8 bytes of inline operands (16 bytes total, 4 ops per cache line).
//! Dispatching to the next instruction compiles on arm64 to just 2 instructions:
//!
//! ```asm
//! ldr x5, [x0, #0x10]!
//! br  x5
//! ```
//!
//! eliminating both the `u8` tag load and the dependent `HANDLERS[tag]` table lookup, and
//! freeing the 6th argument register (`x5`).

use std::sync::Arc;

use smallvec::SmallVec;

use super::{
    Bc, Callable, Frame, FrameStack, IN_VM, NONE16, Op, Ty, Value, Vm,
    code::Dv,
    exec::{cmp64, set_word, word_at},
    heap,
};

type DirectHandler = fn(
    ip: *const DirectOp,
    r: *mut i64,
    ops: *const DirectOp,
    bc: *const Bc,
    ctx: *mut DirectCtx,
);

/// 16-byte direct-threaded instruction: 8-byte handler pointer + 8 bytes of inline operands.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct DirectOp {
    handler: DirectHandler,
    a: u16,
    b: u16,
    c: u16,
    d: u16,
}

const _: () = assert!(std::mem::size_of::<DirectOp>() == 16);

/// Lazily compiled direct-threaded instruction stream for a [`Bc`].
pub(super) struct DirectStream {
    ops: Box<[DirectOp]>,
    pool: Box<[i64]>,
}

// SAFETY: `DirectOp` contains only plain integers and static function pointers.
unsafe impl Send for DirectStream {}
unsafe impl Sync for DirectStream {}

struct DirectCtx {
    vm: *const Vm,
    max: usize,
    call_hook: Option<crate::vm::CallHook>,
    profiling: bool,
    arg_hook: Option<crate::vm::ArgHook>,
    regs: Vec<i64>,
    bregs: Vec<Value>,
    base: usize,
    bbase: usize,
    frames: FrameStack,
    result: Option<Result<Value, String>>,
    next_ip: *const DirectOp,
    next_r: *mut i64,
    next_ops: *const DirectOp,
    next_bc: *const Bc,
}

#[inline(always)]
fn dispatch(
    next: *const DirectOp,
    r: *mut i64,
    ops: *const DirectOp,
    bc: *const Bc,
    ctx: *mut DirectCtx,
) {
    let f = unsafe { (*next).handler };
    f(next, r, ops, bc, ctx)
}

#[inline(always)]
fn cd_u32(op: &DirectOp) -> u32 {
    (op.c as u32) | ((op.d as u32) << 16)
}

#[inline(always)]
fn ab_u32(op: &DirectOp) -> u32 {
    (op.a as u32) | ((op.b as u32) << 16)
}

#[inline(always)]
fn pack_u32(v: u32) -> (u16, u16) {
    (v as u16, (v >> 16) as u16)
}

#[inline(always)]
unsafe fn pc_of(ip: *const DirectOp, ops: *const DirectOp) -> usize {
    unsafe { ip.offset_from(ops) as usize }
}

impl DirectStream {
    fn compile(bc: &Bc) -> Self {
        let mut pool: Vec<i64> = Vec::new();
        let mut ops: Vec<DirectOp> = Vec::with_capacity(bc.ops.len());
        let mut intern = |v: i64| -> Option<u16> {
            let idx = pool.len();
            if idx <= u16::MAX as usize {
                pool.push(v);
                Some(idx as u16)
            } else {
                None
            }
        };

        // Mark all branch targets so superinstructions never straddle a jump target.
        let mut is_target = vec![false; bc.ops.len()];
        for e in &bc.edges {
            if let Some(slot) = is_target.get_mut(e.pc as usize) {
                *slot = true;
            }
        }
        for op in &bc.ops {
            match *op {
                Op::JmpFast { pc, .. } | Op::Jmp1 { pc, .. } | Op::Jmp2 { pc, .. } => {
                    if let Some(slot) = is_target.get_mut(pc as usize) {
                        *slot = true;
                    }
                }
                Op::Cmp64JmpIfFast { then_pc, else_pc, .. }
                | Op::CmpEqJmpIfFast { then_pc, else_pc, .. }
                | Op::CmpNeJmpIfFast { then_pc, else_pc, .. }
                | Op::CmpSltJmpIfFast { then_pc, else_pc, .. }
                | Op::CmpSleJmpIfFast { then_pc, else_pc, .. }
                | Op::CmpSgtJmpIfFast { then_pc, else_pc, .. }
                | Op::CmpSgeJmpIfFast { then_pc, else_pc, .. } => {
                    if let Some(slot) = is_target.get_mut(then_pc as usize) {
                        *slot = true;
                    }
                    if let Some(slot) = is_target.get_mut(else_pc as usize) {
                        *slot = true;
                    }
                }
                _ => {}
            }
        }

        for op in &bc.ops {
            let dop = match *op {
                Op::Const { d, v } => {
                    if let Ok(v32) = i32::try_from(v) {
                        let (c, hi) = pack_u32(v32 as u32);
                        DirectOp { handler: d_const32, a: d, b: 0, c, d: hi }
                    } else if let Some(idx) = intern(v) {
                        DirectOp { handler: d_const_pool, a: d, b: idx, c: 0, d: 0 }
                    } else {
                        DirectOp { handler: d_fallback_op, a: 0, b: 0, c: 0, d: 0 }
                    }
                }
                Op::Add64 { d, a, b } => DirectOp { handler: d_add64, a: d, b: a, c: b, d: 0 },
                Op::Sub64 { d, a, b } => DirectOp { handler: d_sub64, a: d, b: a, c: b, d: 0 },
                Op::Mul64 { d, a, b } => DirectOp { handler: d_mul64, a: d, b: a, c: b, d: 0 },
                Op::Add64Imm { d, a, imm } => {
                    let (c, hi) = pack_u32(imm as u32);
                    DirectOp { handler: d_add64_imm, a: d, b: a, c, d: hi }
                }
                Op::Sub64Imm { d, a, imm } => {
                    let (c, hi) = pack_u32(imm as u32);
                    DirectOp { handler: d_sub64_imm, a: d, b: a, c, d: hi }
                }
                Op::Mul64Imm { d, a, imm } => {
                    let (c, hi) = pack_u32(imm as u32);
                    DirectOp { handler: d_mul64_imm, a: d, b: a, c, d: hi }
                }
                Op::DivPow2 { op, d, a, shift } => {
                    let h: DirectHandler = match op {
                        Dv::SDiv => d_sdiv_pow2,
                        Dv::SRem => d_srem_pow2,
                        Dv::UDiv => d_udiv_pow2,
                        Dv::URem => d_urem_pow2,
                    };
                    DirectOp { handler: h, a: d, b: a, c: shift as u16, d: 0 }
                }
                Op::And { d, a, b } => DirectOp { handler: d_and, a: d, b: a, c: b, d: 0 },
                Op::Or { d, a, b } => DirectOp { handler: d_or, a: d, b: a, c: b, d: 0 },
                Op::Xor { d, a, b } => DirectOp { handler: d_xor, a: d, b: a, c: b, d: 0 },
                Op::Cmp64 { .. } => DirectOp { handler: d_fallback_op, a: 0, b: 0, c: 0, d: 0 },
                Op::FAdd64 { d, a, b } => DirectOp { handler: d_fadd64, a: d, b: a, c: b, d: 0 },
                Op::FSub64 { d, a, b } => DirectOp { handler: d_fsub64, a: d, b: a, c: b, d: 0 },
                Op::FMul64 { d, a, b } => DirectOp { handler: d_fmul64, a: d, b: a, c: b, d: 0 },
                Op::FDiv64 { d, a, b } => DirectOp { handler: d_fdiv64, a: d, b: a, c: b, d: 0 },
                Op::FMulAdd64 { d, a, b, c } => DirectOp { handler: d_fmul_add64, a: d, b: a, c: b, d: c },
                Op::Select { d, c, a, b } => DirectOp { handler: d_select, a: d, b: c, c: a, d: b },
                Op::Offset { d, base, count, step } => {
                    if let Ok(s16) = i16::try_from(step) {
                        DirectOp { handler: d_offset16, a: d, b: base, c: count, d: s16 as u16 }
                    } else {
                        DirectOp { handler: d_fallback_op, a: 0, b: 0, c: 0, d: 0 }
                    }
                }
                Op::Load8 { d, addr } => DirectOp { handler: d_load8, a: d, b: addr, c: 0, d: 0 },
                Op::Load64 { d, addr } => DirectOp { handler: d_load64, a: d, b: addr, c: 0, d: 0 },
                Op::LoadIdx1 { d, base, idx } => DirectOp { handler: d_load_idx1, a: d, b: base, c: idx, d: 0 },
                Op::LoadIdx8 { d, base, idx } => DirectOp { handler: d_load_idx8, a: d, b: base, c: idx, d: 0 },
                Op::Store8 { v, addr } => DirectOp { handler: d_store8, a: v, b: addr, c: 0, d: 0 },
                Op::Store64 { v, addr } => DirectOp { handler: d_store64, a: v, b: addr, c: 0, d: 0 },
                Op::StoreIdx1 { v, base, idx } => DirectOp { handler: d_store_idx1, a: v, b: base, c: idx, d: 0 },
                Op::StoreIdx8 { v, base, idx } => DirectOp { handler: d_store_idx8, a: v, b: base, c: idx, d: 0 },
                Op::Copy1 { d, s } => DirectOp { handler: d_copy1, a: d, b: s, c: 0, d: 0 },
                Op::LoadAgg2 { d, addr, off1 } => DirectOp { handler: d_load_agg2, a: d, b: addr, c: off1, d: 0 },
                Op::StoreAgg2 { v, addr, off1 } => DirectOp { handler: d_store_agg2, a: v, b: addr, c: off1, d: 0 },
                Op::JmpFast { pc, .. } => {
                    let (a, b) = pack_u32(pc);
                    DirectOp { handler: d_jmp_fast, a, b, c: 0, d: 0 }
                }
                Op::Jmp1 { pc, f0, t0, .. } => {
                    let (c, d) = pack_u32(pc);
                    DirectOp { handler: d_jmp1, a: f0, b: t0, c, d }
                }
                Op::Jmp2 { pc, f0, t0, f1, t1, .. } => {
                    if f0 < 256 && t0 < 256 && f1 < 256 && t1 < 256 {
                        let (c, d) = pack_u32(pc);
                        DirectOp {
                            handler: d_jmp2_packed,
                            a: f0 | (t0 << 8),
                            b: f1 | (t1 << 8),
                            c,
                            d,
                        }
                    } else {
                        DirectOp { handler: d_jmp2_wide, a: 0, b: 0, c: 0, d: 0 }
                    }
                }
                Op::Jmp(edge) => {
                    let (a, b) = pack_u32(edge);
                    DirectOp { handler: d_jmp, a, b, c: 0, d: 0 }
                }
                Op::JmpIf { c, then, otherwise } => {
                    if then <= u16::MAX as u32 && otherwise <= u16::MAX as u32 {
                        DirectOp { handler: d_jmp_if, a: c, b: 0, c: then as u16, d: otherwise as u16 }
                    } else {
                        DirectOp { handler: d_fallback_branch, a: 0, b: 0, c: 0, d: 0 }
                    }
                }
                Op::Cmp64JmpIfFast { .. } => DirectOp { handler: d_fallback_branch, a: 0, b: 0, c: 0, d: 0 },
                Op::CmpEqJmpIfFast { a, b, then_pc, else_pc } => pack_cmp_fast(d_cmp_eq_fast, a, b, then_pc, else_pc),
                Op::CmpNeJmpIfFast { a, b, then_pc, else_pc } => pack_cmp_fast(d_cmp_ne_fast, a, b, then_pc, else_pc),
                Op::CmpSltJmpIfFast { a, b, then_pc, else_pc } => pack_cmp_fast(d_cmp_slt_fast, a, b, then_pc, else_pc),
                Op::CmpSleJmpIfFast { a, b, then_pc, else_pc } => pack_cmp_fast(d_cmp_sle_fast, a, b, then_pc, else_pc),
                Op::CmpSgtJmpIfFast { a, b, then_pc, else_pc } => pack_cmp_fast(d_cmp_sgt_fast, a, b, then_pc, else_pc),
                Op::CmpSgeJmpIfFast { a, b, then_pc, else_pc } => pack_cmp_fast(d_cmp_sge_fast, a, b, then_pc, else_pc),
                Op::Cmp64JmpIf { .. } => DirectOp { handler: d_fallback_branch, a: 0, b: 0, c: 0, d: 0 },
                Op::CmpEqJmpIf { a, b, then, otherwise } => pack_cmp_edge(d_cmp_eq_edge, a, b, then, otherwise),
                Op::CmpSltJmpIf { a, b, then, otherwise } => pack_cmp_edge(d_cmp_slt_edge, a, b, then, otherwise),
                Op::CmpSleJmpIf { a, b, then, otherwise } => pack_cmp_edge(d_cmp_sle_edge, a, b, then, otherwise),
                Op::CmpSgeJmpIf { a, b, then, otherwise } => pack_cmp_edge(d_cmp_sge_edge, a, b, then, otherwise),
                Op::Call(idx) => {
                    let (a, b) = pack_u32(idx);
                    DirectOp { handler: d_call, a, b, c: 0, d: 0 }
                }
                Op::Ret { src, hi } => DirectOp { handler: d_ret, a: src, b: hi, c: 0, d: 0 },
                Op::Extra(idx) => {
                    let (a, b) = pack_u32(idx);
                    DirectOp { handler: d_extra, a, b, c: 0, d: 0 }
                }
            };
            ops.push(dop);
        }

        // Peephole superinstruction pass: fuse hot 2-op pairs in-place at `ops[i]` when
        // `i + 1` is not a branch target, keeping all jump target indices unchanged.
        let mut i = 0;
        while i + 1 < bc.ops.len() {
            if is_target[i + 1] {
                i += 1;
                continue;
            }
            let fused = match (bc.ops[i], bc.ops[i + 1]) {
                // `d0 = a0 + imm; d1 = a1 + b1` (e.g. loop counter increment + accumulate).
                (
                    Op::Add64Imm { d: d0, a: a0, imm },
                    Op::Add64 { d: d1, a: a1, b: b1 },
                ) if d0 < 256 && a0 < 256 && d1 < 256 && a1 < 256 && b1 < 256
                    && i16::try_from(imm).is_ok() =>
                {
                    Some(DirectOp {
                        handler: d_add64_imm_add64,
                        a: d0 | (a0 << 8),
                        b: d1 | (a1 << 8),
                        c: b1,
                        d: imm as i16 as u16,
                    })
                }
                // `d0 = load_idx8(base, idx); d1 = fadd(a1, b1)` where one operand is `d0`.
                (
                    Op::LoadIdx8 { d: d0, base, idx },
                    Op::FAdd64 { d: d1, a: a1, b: b1 },
                ) if (a1 == d0 || b1 == d0)
                    && d0 < 256 && base < 256 && idx < 256 && d1 < 256 =>
                {
                    let other = if a1 == d0 { b1 } else { a1 };
                    Some(DirectOp {
                        handler: d_load_idx8_fadd64,
                        a: d0 | (base << 8),
                        b: idx | (d1 << 8),
                        c: other,
                        d: 0,
                    })
                }
                // `d0 = a0 + imm; d1 = fadd(a1, b1)` (e.g. index increment + float step).
                (
                    Op::Add64Imm { d: d0, a: a0, imm },
                    Op::FAdd64 { d: d1, a: a1, b: b1 },
                ) if d0 < 256 && a0 < 256 && d1 < 256 && a1 < 256 && b1 < 256
                    && i16::try_from(imm).is_ok() =>
                {
                    Some(DirectOp {
                        handler: d_add64_imm_fadd64,
                        a: d0 | (a0 << 8),
                        b: d1 | (a1 << 8),
                        c: b1,
                        d: imm as i16 as u16,
                    })
                }
                // `d0 = a0 + 1; jmp2(target, f0->t0, f1->t1)` (loop-tail increment + back-edge).
                (
                    Op::Add64Imm { d: d0, a: a0, imm: 1 },
                    Op::Jmp2 { pc, f0, t0, f1, t1, .. },
                ) if (d0 == f0 || d0 == f1)
                    && d0 != f0 || d0 != f1 =>
                {
                    if d0 < 256 && a0 < 256 && f0 < 256 && t0 < 256 && f1 < 256 && t1 < 256
                        && pc <= u16::MAX as u32
                        && (d0 == f0 || d0 == f1)
                        && f0 != f1
                    {
                        let (t_inc, f_oth, t_oth) = if d0 == f0 { (t0, f1, t1) } else { (t1, f0, t0) };
                        Some(DirectOp {
                            handler: d_inc_jmp2,
                            a: a0 | (d0 << 8),
                            b: f_oth | (t_oth << 8),
                            c: t_inc,
                            d: pc as u16,
                        })
                    } else {
                        None
                    }
                }
                // `d0 = a - i0; d1 = a - i1` (e.g. `fib(n-1)` + `fib(n-2)`).
                (
                    Op::Sub64Imm { d: d0, a: a0, imm: i0 },
                    Op::Sub64Imm { d: d1, a: a1, imm: i1 },
                ) if a0 == a1
                    && d0 != a0
                    && d0 < 256 && a0 < 256 && d1 < 256
                    && i8::try_from(i0).is_ok()
                    && i8::try_from(i1).is_ok() =>
                {
                    Some(DirectOp {
                        handler: d_sub64_imm_pair,
                        a: a0 | (d0 << 8),
                        b: d1 | ((i0 as i8 as u8 as u16) << 8),
                        c: i1 as i8 as u8 as u16,
                        d: 0,
                    })
                }
                _ => None,
            };
            if let Some(super_op) = fused {
                ops[i] = super_op;
                i += 2;
            } else {
                i += 1;
            }
        }

        Self {
            ops: ops.into_boxed_slice(),
            pool: pool.into_boxed_slice(),
        }
    }
}

fn pack_cmp_fast(handler: DirectHandler, a: u16, b: u16, then_pc: u32, else_pc: u32) -> DirectOp {
    if then_pc <= u16::MAX as u32 && else_pc <= u16::MAX as u32 {
        DirectOp { handler, a, b, c: then_pc as u16, d: else_pc as u16 }
    } else {
        DirectOp { handler: d_fallback_branch, a: 0, b: 0, c: 0, d: 0 }
    }
}

fn pack_cmp_edge(handler: DirectHandler, a: u16, b: u16, then: u32, otherwise: u32) -> DirectOp {
    if then <= u16::MAX as u32 && otherwise <= u16::MAX as u32 {
        DirectOp { handler, a, b, c: then as u16, d: otherwise as u16 }
    } else {
        DirectOp { handler: d_fallback_branch, a: 0, b: 0, c: 0, d: 0 }
    }
}

#[inline(always)]
fn stream_for(bc: &Bc) -> &DirectStream {
    bc.direct.get_or_init(|| DirectStream::compile(bc))
}

#[cold]
#[inline(never)]
fn fail_at(ctx: *mut DirectCtx, ip: *const DirectOp, ops: *const DirectOp, err: String) {
    unsafe {
        let c = &mut *ctx;
        let pc = pc_of(ip, ops) + 1;
        let vm = &*c.vm;
        c.result = Some(vm.bc_fail(err, pc, &mut c.frames, &c.regs, &c.bregs));
    }
}

#[cold]
#[inline(never)]
fn take_edge_complex(
    r: *mut i64,
    ops: *const DirectOp,
    bc: *const Bc,
    ctx: *mut DirectCtx,
    edge_idx: u32,
) {
    let target_ip = unsafe {
        let bc_ref = &*bc;
        let e = *bc_ref.edges.get_unchecked(edge_idx as usize);
        let mlen = e.moves_len as usize;
        if mlen == 1 {
            let (from, to) = *bc_ref.moves.get_unchecked(e.moves_start as usize);
            set_word(r, to as usize, word_at(r, from as usize));
        } else if mlen > 1 {
            let ms = e.moves_start as usize;
            let slice = bc_ref.moves.get_unchecked(ms..ms + mlen);
            if !e.parallel {
                for &(from, to) in slice {
                    set_word(r, to as usize, word_at(r, from as usize));
                }
            } else {
                let held: SmallVec<[i64; 4]> =
                    slice.iter().map(|&(from, _)| word_at(r, from as usize)).collect();
                for (&(_, to), v) in slice.iter().zip(held) {
                    set_word(r, to as usize, v);
                }
            }
        }
        if e.bmoves_len != 0 {
            let c = &mut *ctx;
            let bs = e.bmoves_start as usize;
            let blen = e.bmoves_len as usize;
            let slice = &bc_ref.bmoves[bs..bs + blen];
            let held: SmallVec<[Value; 2]> = slice
                .iter()
                .map(|&(from, _)| c.bregs[c.bbase + from as usize].clone())
                .collect();
            for (&(_, to), v) in slice.iter().zip(held) {
                c.bregs[c.bbase + to as usize] = v;
            }
        }
        ops.add(e.pc as usize)
    };
    dispatch(target_ip, r, ops, bc, ctx)
}

#[inline(always)]
fn take_edge_fast(
    r: *mut i64,
    ops: *const DirectOp,
    bc: *const Bc,
    ctx: *mut DirectCtx,
    edge_idx: u32,
) {
    let target_ip = unsafe {
        let bc_ref = &*bc;
        let e = *bc_ref.edges.get_unchecked(edge_idx as usize);
        if e.bmoves_len != 0 || (e.moves_len > 1 && e.parallel) {
            return take_edge_complex(r, ops, bc, ctx, edge_idx);
        }
        let mlen = e.moves_len as usize;
        if mlen == 1 {
            let (from, to) = *bc_ref.moves.get_unchecked(e.moves_start as usize);
            set_word(r, to as usize, word_at(r, from as usize));
        } else if mlen == 2 {
            let ms = e.moves_start as usize;
            let (f0, t0) = *bc_ref.moves.get_unchecked(ms);
            let (f1, t1) = *bc_ref.moves.get_unchecked(ms + 1);
            set_word(r, t0 as usize, word_at(r, f0 as usize));
            set_word(r, t1 as usize, word_at(r, f1 as usize));
        } else if mlen > 2 {
            let ms = e.moves_start as usize;
            let slice = bc_ref.moves.get_unchecked(ms..ms + mlen);
            for &(from, to) in slice {
                set_word(r, to as usize, word_at(r, from as usize));
            }
        }
        ops.add(e.pc as usize)
    };
    dispatch(target_ip, r, ops, bc, ctx)
}

// ---------------------------------------------------------------------------
// Zero-prologue direct-threaded handlers
// ---------------------------------------------------------------------------

fn d_add64_imm_add64(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    let d0 = (op.a & 0xff) as usize;
    let a0 = (op.a >> 8) as usize;
    let d1 = (op.b & 0xff) as usize;
    let a1 = (op.b >> 8) as usize;
    let b1 = op.c as usize;
    let imm = op.d as i16 as i64;
    let v0 = word_at(r, a0).wrapping_add(imm);
    set_word(r, d0, v0);
    let x = if a1 == d0 { v0 } else { word_at(r, a1) };
    let y = if b1 == d0 { v0 } else { word_at(r, b1) };
    set_word(r, d1, x.wrapping_add(y));
    dispatch(unsafe { ip.add(2) }, r, ops, bc, ctx)
}

fn d_load_idx8_fadd64(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    let d0 = (op.a & 0xff) as usize;
    let base = (op.a >> 8) as usize;
    let idx = (op.b & 0xff) as usize;
    let d1 = (op.b >> 8) as usize;
    let other = op.c as usize;
    let at = word_at(r, base).wrapping_add(word_at(r, idx).wrapping_mul(8)) as u64 as usize;
    let loaded = unsafe { (at as *const i64).read_unaligned() };
    set_word(r, d0, loaded);
    let other_v = if other == d0 { loaded } else { word_at(r, other) };
    let sum = f64::from_bits(loaded as u64) + f64::from_bits(other_v as u64);
    set_word(r, d1, sum.to_bits() as i64);
    dispatch(unsafe { ip.add(2) }, r, ops, bc, ctx)
}

fn d_add64_imm_fadd64(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    let d0 = (op.a & 0xff) as usize;
    let a0 = (op.a >> 8) as usize;
    let d1 = (op.b & 0xff) as usize;
    let a1 = (op.b >> 8) as usize;
    let b1 = op.c as usize;
    let imm = op.d as i16 as i64;
    let v0 = word_at(r, a0).wrapping_add(imm);
    set_word(r, d0, v0);
    let x = f64::from_bits(word_at(r, a1) as u64);
    let y = f64::from_bits(word_at(r, b1) as u64);
    set_word(r, d1, (x + y).to_bits() as i64);
    dispatch(unsafe { ip.add(2) }, r, ops, bc, ctx)
}

fn d_inc_jmp2(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    let a0 = (op.a & 0xff) as usize;
    let d0 = (op.a >> 8) as usize;
    let f_oth = (op.b & 0xff) as usize;
    let t_oth = (op.b >> 8) as usize;
    let t_inc = op.c as usize;
    let target = op.d as usize;
    let v_inc = word_at(r, a0).wrapping_add(1);
    set_word(r, d0, v_inc);
    let v_oth = word_at(r, f_oth);
    set_word(r, t_inc, v_inc);
    set_word(r, t_oth, v_oth);
    dispatch(unsafe { ops.add(target) }, r, ops, bc, ctx)
}

fn d_sub64_imm_pair(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    let a0 = (op.a & 0xff) as usize;
    let d0 = (op.a >> 8) as usize;
    let d1 = (op.b & 0xff) as usize;
    let i0 = (op.b >> 8) as u8 as i8 as i64;
    let i1 = op.c as u8 as i8 as i64;
    let x = word_at(r, a0);
    set_word(r, d0, x.wrapping_sub(i0));
    set_word(r, d1, x.wrapping_sub(i1));
    dispatch(unsafe { ip.add(2) }, r, ops, bc, ctx)
}

fn d_const32(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    set_word(r, op.a as usize, cd_u32(&op) as i32 as i64);
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx)
}

fn d_const_pool(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    let v = unsafe { *(*bc).direct.get().unwrap_unchecked().pool.get_unchecked(op.b as usize) };
    set_word(r, op.a as usize, v);
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx)
}

fn d_add64(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    set_word(r, op.a as usize, word_at(r, op.b as usize).wrapping_add(word_at(r, op.c as usize)));
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx)
}

fn d_sub64(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    set_word(r, op.a as usize, word_at(r, op.b as usize).wrapping_sub(word_at(r, op.c as usize)));
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx)
}

fn d_mul64(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    set_word(r, op.a as usize, word_at(r, op.b as usize).wrapping_mul(word_at(r, op.c as usize)));
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx)
}

fn d_add64_imm(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    set_word(r, op.a as usize, word_at(r, op.b as usize).wrapping_add(cd_u32(&op) as i32 as i64));
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx)
}

fn d_sub64_imm(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    set_word(r, op.a as usize, word_at(r, op.b as usize).wrapping_sub(cd_u32(&op) as i32 as i64));
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx)
}

fn d_mul64_imm(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    set_word(r, op.a as usize, word_at(r, op.b as usize).wrapping_mul(cd_u32(&op) as i32 as i64));
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx)
}

fn d_sdiv_pow2(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    let x = word_at(r, op.b as usize);
    let s = op.c as u32;
    let bias = (x >> 63) & ((1i64 << s) - 1);
    set_word(r, op.a as usize, x.wrapping_add(bias) >> s);
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx)
}

fn d_srem_pow2(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    let x = word_at(r, op.b as usize);
    let s = op.c as u32;
    let bias = (x >> 63) & ((1i64 << s) - 1);
    let q = x.wrapping_add(bias) >> s;
    set_word(r, op.a as usize, x.wrapping_sub(q << s));
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx)
}

fn d_udiv_pow2(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    set_word(r, op.a as usize, ((word_at(r, op.b as usize) as u64) >> (op.c as u32)) as i64);
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx)
}

fn d_urem_pow2(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    set_word(r, op.a as usize, ((word_at(r, op.b as usize) as u64) & ((1u64 << (op.c as u32)) - 1)) as i64);
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx)
}

fn d_and(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    set_word(r, op.a as usize, word_at(r, op.b as usize) & word_at(r, op.c as usize));
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx)
}

fn d_or(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    set_word(r, op.a as usize, word_at(r, op.b as usize) | word_at(r, op.c as usize));
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx)
}

fn d_xor(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    set_word(r, op.a as usize, word_at(r, op.b as usize) ^ word_at(r, op.c as usize));
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx)
}

fn d_fadd64(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    let v = f64::from_bits(word_at(r, op.b as usize) as u64) + f64::from_bits(word_at(r, op.c as usize) as u64);
    set_word(r, op.a as usize, v.to_bits() as i64);
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx)
}

fn d_fsub64(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    let v = f64::from_bits(word_at(r, op.b as usize) as u64) - f64::from_bits(word_at(r, op.c as usize) as u64);
    set_word(r, op.a as usize, v.to_bits() as i64);
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx)
}

fn d_fmul64(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    let v = f64::from_bits(word_at(r, op.b as usize) as u64) * f64::from_bits(word_at(r, op.c as usize) as u64);
    set_word(r, op.a as usize, v.to_bits() as i64);
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx)
}

fn d_fdiv64(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    let v = f64::from_bits(word_at(r, op.b as usize) as u64) / f64::from_bits(word_at(r, op.c as usize) as u64);
    set_word(r, op.a as usize, v.to_bits() as i64);
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx)
}

fn d_fmul_add64(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    let prod = f64::from_bits(word_at(r, op.b as usize) as u64) * f64::from_bits(word_at(r, op.c as usize) as u64);
    let sum = f64::from_bits(word_at(r, op.d as usize) as u64) + prod;
    set_word(r, op.a as usize, sum.to_bits() as i64);
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx)
}

fn d_select(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    let v = if word_at(r, op.b as usize) & 1 != 0 {
        word_at(r, op.c as usize)
    } else {
        word_at(r, op.d as usize)
    };
    set_word(r, op.a as usize, v);
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx)
}

fn d_offset16(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    let step = op.d as i16 as i64;
    set_word(r, op.a as usize, word_at(r, op.b as usize).wrapping_add(word_at(r, op.c as usize).wrapping_mul(step)));
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx)
}

fn d_load8(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    let at = word_at(r, op.b as usize) as u64 as usize;
    set_word(r, op.a as usize, unsafe { (at as *const u8).read_unaligned() as i64 });
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx)
}

fn d_load64(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    let at = word_at(r, op.b as usize) as u64 as usize;
    set_word(r, op.a as usize, unsafe { (at as *const i64).read_unaligned() });
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx)
}

fn d_load_idx1(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    let at = word_at(r, op.b as usize).wrapping_add(word_at(r, op.c as usize)) as u64 as usize;
    set_word(r, op.a as usize, unsafe { (at as *const u8).read_unaligned() as i64 });
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx)
}

fn d_load_idx8(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    let at = word_at(r, op.b as usize).wrapping_add(word_at(r, op.c as usize).wrapping_mul(8)) as u64 as usize;
    set_word(r, op.a as usize, unsafe { (at as *const i64).read_unaligned() });
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx)
}

fn d_store8(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    let at = word_at(r, op.b as usize) as u64 as usize;
    unsafe { (at as *mut u8).write_unaligned(word_at(r, op.a as usize) as u8) };
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx)
}

fn d_store64(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    let at = word_at(r, op.b as usize) as u64 as usize;
    unsafe { (at as *mut i64).write_unaligned(word_at(r, op.a as usize)) };
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx)
}

fn d_store_idx1(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    let at = word_at(r, op.b as usize).wrapping_add(word_at(r, op.c as usize)) as u64 as usize;
    unsafe { (at as *mut u8).write_unaligned(word_at(r, op.a as usize) as u8) };
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx)
}

fn d_store_idx8(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    let at = word_at(r, op.b as usize).wrapping_add(word_at(r, op.c as usize).wrapping_mul(8)) as u64 as usize;
    unsafe { (at as *mut i64).write_unaligned(word_at(r, op.a as usize)) };
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx)
}

fn d_copy1(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    set_word(r, op.a as usize, word_at(r, op.b as usize));
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx)
}

fn d_load_agg2(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    let at = word_at(r, op.b as usize) as u64 as usize;
    unsafe {
        set_word(r, op.a as usize, (at as *const i64).read_unaligned());
        set_word(r, op.a as usize + 1, ((at + op.c as usize) as *const i64).read_unaligned());
    }
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx)
}

fn d_store_agg2(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    let at = word_at(r, op.b as usize) as u64 as usize;
    unsafe {
        (at as *mut i64).write_unaligned(word_at(r, op.a as usize));
        ((at + op.c as usize) as *mut i64).write_unaligned(word_at(r, op.a as usize + 1));
    }
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx)
}

fn d_jmp_fast(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    dispatch(unsafe { ops.add(ab_u32(&op) as usize) }, r, ops, bc, ctx)
}

fn d_jmp1(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    set_word(r, op.b as usize, word_at(r, op.a as usize));
    dispatch(unsafe { ops.add(cd_u32(&op) as usize) }, r, ops, bc, ctx)
}

fn d_jmp2_packed(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    let f0 = (op.a & 0xff) as usize;
    let t0 = (op.a >> 8) as usize;
    let f1 = (op.b & 0xff) as usize;
    let t1 = (op.b >> 8) as usize;
    let v0 = word_at(r, f0);
    let v1 = word_at(r, f1);
    set_word(r, t0, v0);
    set_word(r, t1, v1);
    dispatch(unsafe { ops.add(cd_u32(&op) as usize) }, r, ops, bc, ctx)
}

fn d_jmp2_wide(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let pc = unsafe { pc_of(ip, ops) };
    let Op::Jmp2 { pc: target, f0, t0, f1, t1, .. } = (unsafe { *(&*bc).ops.get_unchecked(pc) }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    let v0 = word_at(r, f0 as usize);
    let v1 = word_at(r, f1 as usize);
    set_word(r, t0 as usize, v0);
    set_word(r, t1 as usize, v1);
    dispatch(unsafe { ops.add(target as usize) }, r, ops, bc, ctx)
}

fn d_jmp(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    take_edge_fast(r, ops, bc, ctx, ab_u32(&op))
}

fn d_jmp_if(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    let edge = if word_at(r, op.a as usize) != 0 { op.c } else { op.d } as u32;
    take_edge_fast(r, ops, bc, ctx, edge)
}

macro_rules! def_d_cmp_fast {
    ($name:ident, $op:tt) => {
        fn $name(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
            let op = unsafe { *ip };
            let target = if word_at(r, op.a as usize) $op word_at(r, op.b as usize) { op.c } else { op.d };
            dispatch(unsafe { ops.add(target as usize) }, r, ops, bc, ctx)
        }
    };
}

def_d_cmp_fast!(d_cmp_eq_fast, ==);
def_d_cmp_fast!(d_cmp_ne_fast, !=);
def_d_cmp_fast!(d_cmp_slt_fast, <);
def_d_cmp_fast!(d_cmp_sle_fast, <=);
def_d_cmp_fast!(d_cmp_sgt_fast, >);
def_d_cmp_fast!(d_cmp_sge_fast, >=);

macro_rules! def_d_cmp_edge {
    ($name:ident, $op:tt) => {
        fn $name(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
            let op = unsafe { *ip };
            let edge = if word_at(r, op.a as usize) $op word_at(r, op.b as usize) { op.c } else { op.d } as u32;
            take_edge_fast(r, ops, bc, ctx, edge)
        }
    };
}

def_d_cmp_edge!(d_cmp_eq_edge, ==);
def_d_cmp_edge!(d_cmp_slt_edge, <);
def_d_cmp_edge!(d_cmp_sle_edge, <=);
def_d_cmp_edge!(d_cmp_sge_edge, >=);

fn d_fallback_op(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let pc = unsafe { pc_of(ip, ops) };
    match unsafe { *(&*bc).ops.get_unchecked(pc) } {
        Op::Const { d, v } => set_word(r, d as usize, v),
        Op::Cmp64 { pred, d, a, b } => {
            set_word(r, d as usize, cmp64(pred, word_at(r, a as usize), word_at(r, b as usize)) as i64);
        }
        Op::Offset { d, base, count, step } => {
            set_word(r, d as usize, word_at(r, base as usize).wrapping_add(word_at(r, count as usize).wrapping_mul(step as i64)));
        }
        _ => unsafe { std::hint::unreachable_unchecked() },
    }
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx)
}

fn d_fallback_branch(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let pc = unsafe { pc_of(ip, ops) };
    match unsafe { *(&*bc).ops.get_unchecked(pc) } {
        Op::Cmp64JmpIfFast { pred, a, b, then_pc, else_pc } => {
            let target = if cmp64(pred, word_at(r, a as usize), word_at(r, b as usize)) { then_pc } else { else_pc };
            dispatch(unsafe { ops.add(target as usize) }, r, ops, bc, ctx)
        }
        Op::CmpEqJmpIfFast { a, b, then_pc, else_pc } => {
            let target = if word_at(r, a as usize) == word_at(r, b as usize) { then_pc } else { else_pc };
            dispatch(unsafe { ops.add(target as usize) }, r, ops, bc, ctx)
        }
        Op::CmpNeJmpIfFast { a, b, then_pc, else_pc } => {
            let target = if word_at(r, a as usize) != word_at(r, b as usize) { then_pc } else { else_pc };
            dispatch(unsafe { ops.add(target as usize) }, r, ops, bc, ctx)
        }
        Op::CmpSltJmpIfFast { a, b, then_pc, else_pc } => {
            let target = if word_at(r, a as usize) < word_at(r, b as usize) { then_pc } else { else_pc };
            dispatch(unsafe { ops.add(target as usize) }, r, ops, bc, ctx)
        }
        Op::CmpSleJmpIfFast { a, b, then_pc, else_pc } => {
            let target = if word_at(r, a as usize) <= word_at(r, b as usize) { then_pc } else { else_pc };
            dispatch(unsafe { ops.add(target as usize) }, r, ops, bc, ctx)
        }
        Op::CmpSgtJmpIfFast { a, b, then_pc, else_pc } => {
            let target = if word_at(r, a as usize) > word_at(r, b as usize) { then_pc } else { else_pc };
            dispatch(unsafe { ops.add(target as usize) }, r, ops, bc, ctx)
        }
        Op::CmpSgeJmpIfFast { a, b, then_pc, else_pc } => {
            let target = if word_at(r, a as usize) >= word_at(r, b as usize) { then_pc } else { else_pc };
            dispatch(unsafe { ops.add(target as usize) }, r, ops, bc, ctx)
        }
        Op::Cmp64JmpIf { pred, a, b, then, otherwise } => {
            let edge = if cmp64(pred, word_at(r, a as usize), word_at(r, b as usize)) { then } else { otherwise };
            take_edge_fast(r, ops, bc, ctx, edge)
        }
        Op::CmpEqJmpIf { a, b, then, otherwise } => {
            let edge = if word_at(r, a as usize) == word_at(r, b as usize) { then } else { otherwise };
            take_edge_fast(r, ops, bc, ctx, edge)
        }
        Op::CmpSltJmpIf { a, b, then, otherwise } => {
            let edge = if word_at(r, a as usize) < word_at(r, b as usize) { then } else { otherwise };
            take_edge_fast(r, ops, bc, ctx, edge)
        }
        Op::CmpSleJmpIf { a, b, then, otherwise } => {
            let edge = if word_at(r, a as usize) <= word_at(r, b as usize) { then } else { otherwise };
            take_edge_fast(r, ops, bc, ctx, edge)
        }
        Op::CmpSgeJmpIf { a, b, then, otherwise } => {
            let edge = if word_at(r, a as usize) >= word_at(r, b as usize) { then } else { otherwise };
            take_edge_fast(r, ops, bc, ctx, edge)
        }
        Op::JmpIf { c, then, otherwise } => {
            let edge = if word_at(r, c as usize) != 0 { then } else { otherwise };
            take_edge_fast(r, ops, bc, ctx, edge)
        }
        _ => unsafe { std::hint::unreachable_unchecked() },
    }
}

#[inline(never)]
fn exec_host_call(
    ip: *const DirectOp,
    r: *mut i64,
    ops: *const DirectOp,
    bc: *const Bc,
    ctx: *mut DirectCtx,
    call_idx: u32,
) -> bool {
    unsafe {
        let c = &mut *ctx;
        let vm = &*c.vm;
        let bc_ref = &*bc;
        let call = *bc_ref.calls.get_unchecked(call_idx as usize);
        let s = bc_ref.sites.get_unchecked(call.site as usize);
        let Callable::Host(host_fn) = &*s.callable else {
            return false;
        };
        let args_slice = bc_ref.call_args.get_unchecked(
            call.args_start as usize..call.args_start as usize + call.args_len as usize,
        );
        let values: SmallVec<[Value; 4]> = args_slice
            .iter()
            .map(|&(lo, _)| bc_ref.read(lo as usize, r, &c.bregs[c.bbase..]))
            .collect();
        if vm.inner.heap.checking() {
            for v in &values {
                if let Value::Int(address) = v {
                    vm.inner.heap.escape_containing(*address as u64 as usize);
                }
            }
        }
        match host_fn(&values) {
            Ok(v) => {
                if call.ret_lo != NONE16
                    && !bc_ref.write(call.ret_lo as usize, v, r, &mut c.bregs[c.bbase..])
                {
                    fail_at(ctx, ip, ops, "a result of another kind than its type".into());
                    false
                } else {
                    true
                }
            }
            Err(e) => {
                fail_at(ctx, ip, ops, e);
                false
            }
        }
    }
}

#[cold]
#[inline(never)]
fn exec_call_slow(
    ip: *const DirectOp,
    r: *mut i64,
    ops: *const DirectOp,
    bc: *const Bc,
    ctx: *mut DirectCtx,
    call_idx: u32,
) -> bool {
    let Some((nip, nr, nops, nbc)) = exec_call_slow_inner(ip, r, ops, bc, ctx, call_idx) else {
        return false;
    };
    unsafe {
        let c = &mut *ctx;
        c.next_ip = nip;
        c.next_r = nr;
        c.next_ops = nops;
        c.next_bc = nbc;
    }
    true
}

#[cold]
#[inline(never)]
fn exec_call_slow_inner(
    ip: *const DirectOp,
    r: *mut i64,
    ops: *const DirectOp,
    bc: *const Bc,
    ctx: *mut DirectCtx,
    call_idx: u32,
) -> Option<(*const DirectOp, *mut i64, *const DirectOp, *const Bc)> {
    let next = unsafe {
        let c = &mut *ctx;
        let vm = &*c.vm;
        let bc_ref = &*bc;
        let call = *bc_ref.calls.get_unchecked(call_idx as usize);
        let s = bc_ref.sites.get_unchecked(call.site as usize);
        let args_slice = bc_ref.call_args.get_unchecked(
            call.args_start as usize..call.args_start as usize + call.args_len as usize,
        );
        if let Callable::Host(host_fn) = &*s.callable {
            let failed = {
                let values: SmallVec<[Value; 4]> = args_slice
                    .iter()
                    .map(|&(lo, _)| bc_ref.read(lo as usize, r, &c.bregs[c.bbase..]))
                    .collect();
                if vm.inner.heap.checking() {
                    for v in &values {
                        if let Value::Int(address) = v {
                            vm.inner.heap.escape_containing(*address as u64 as usize);
                        }
                    }
                }
                match host_fn(&values) {
                    Ok(v) => {
                        if call.ret_lo != NONE16
                            && !bc_ref.write(call.ret_lo as usize, v, r, &mut c.bregs[c.bbase..])
                        {
                            fail_at(ctx, ip, ops, "a result of another kind than its type".into());
                            true
                        } else {
                            false
                        }
                    }
                    Err(e) => {
                        fail_at(ctx, ip, ops, e);
                        true
                    }
                }
            };
            if failed {
                return None;
            }
            (ip.add(1), r, ops, bc)
        } else if let Callable::FastHost { fast, fallback } = &*s.callable {
            let mut raw = [0i64; 5];
            let n = args_slice.len();
            let mut bail = 0u8;
            let fast_res = if n == fast.arity()
                && call.ret_hi == NONE16
                && args_slice.iter().all(|&(_, hi)| hi == NONE16)
            {
                for (k, &(lo, _)) in args_slice.iter().enumerate() {
                    raw[k] = *r.add(lo as usize);
                }
                fast.call_raw(&raw[..n], &mut bail)
            } else {
                bail = 1;
                None
            };
            if bail == 0 {
                if let Some(val) = fast_res {
                    if call.ret_lo != NONE16 {
                        *r.add(call.ret_lo as usize) = val;
                    }
                }
            } else {
                let values: SmallVec<[Value; 4]> = args_slice
                    .iter()
                    .map(|&(lo, _)| bc_ref.read(lo as usize, r, &c.bregs[c.bbase..]))
                    .collect();
                match fallback(&values) {
                    Ok(v) => {
                        if call.ret_lo != NONE16
                            && !bc_ref.write(call.ret_lo as usize, v, r, &mut c.bregs[c.bbase..])
                        {
                            fail_at(ctx, ip, ops, "a result of another kind than its type".into());
                            return None;
                        }
                    }
                    Err(e) => {
                        fail_at(ctx, ip, ops, e);
                        return None;
                    }
                }
            }
            (ip.add(1), r, ops, bc)
        } else {
        let Callable::Ir { id, sig, stub, .. } = &*s.callable else {
            fail_at(ctx, ip, ops, "a call of something that is not a function".into());
            return None;
        };
        let entry = match &c.call_hook {
            Some(hook) => hook(*id),
            None => {
                vm.inner.runtime.note_call(*id);
                vm.inner.runtime.entry(*id)
            }
        };
        if entry == *stub || entry <= IN_VM {
            if c.profiling {
                if let Some(ah) = &c.arg_hook {
                    let values: SmallVec<[Value; 4]> = args_slice
                        .iter()
                        .map(|&(lo, _)| bc_ref.read(lo as usize, r, &c.bregs[c.bbase..]))
                        .collect();
                    ah(*id, &values);
                }
            }
            if c.frames.len() >= c.max {
                fail_at(ctx, ip, ops, format!("calls nested deeper than {}", c.max));
                return None;
            }
            let callee: *const Bc = match s.bc.get() {
                // owned by the VM, which outlives the run
                Some(cb) => cb.as_ptr(),
                None => match vm.bc_for(&s.callable) {
                    Some(cb) => {
                        let _ = s.bc.set(Arc::downgrade(&cb));
                        Arc::as_ptr(&cb)
                    }
                    None => {
                        fail_at(ctx, ip, ops, format!("`{}` cannot run here", s.name));
                        return None;
                    }
                },
            };
            let callee_ref = &*callee;
            let callee_ops = stream_for(callee_ref).ops.as_ptr();
            let new_base = c.base + bc_ref.slots;
            let need = new_base + callee_ref.slots;
            if c.regs.len() < need {
                let grown = need.max(c.regs.len() * 2);
                c.regs.resize(grown, 0);
            }
            let new_bbase = c.bbase + bc_ref.nboxed;
            if callee_ref.nboxed > 0 || bc_ref.nboxed > 0 {
                c.bregs.resize(new_bbase + callee_ref.nboxed, Value::Int(0));
            }
            let caller_r = c.regs.as_mut_ptr().add(c.base);
            let callee_r = c.regs.as_mut_ptr().add(new_base);
            if callee_ref.all_scalar_params {
                for (&(lo, _), p) in args_slice.iter().zip(&callee_ref.params) {
                    *callee_r.add(p.lo as usize) = *caller_r.add(lo as usize);
                }
            } else {
                for (&(lo, hi), p) in args_slice.iter().zip(&callee_ref.params) {
                    match p.ty {
                        Ty::Boxed => {
                            c.bregs[new_bbase + p.hi as usize] =
                                c.bregs[c.bbase + hi as usize].clone();
                        }
                        Ty::Agg(n) => {
                            let count = callee_ref.aggs[n as usize].leaves();
                            std::ptr::copy_nonoverlapping(
                                caller_r.add(hi as usize),
                                callee_r.add(p.hi as usize),
                                count,
                            );
                        }
                        Ty::Simd(k) => {
                            std::ptr::copy_nonoverlapping(
                                caller_r.add(hi as usize),
                                callee_r.add(p.hi as usize),
                                k.words(),
                            );
                        }
                        _ => {
                            *callee_r.add(p.lo as usize) = *caller_r.add(lo as usize);
                            if p.hi != NONE16 {
                                *callee_r.add(p.hi as usize) = *caller_r.add(hi as usize);
                            }
                        }
                    }
                }
            }
            c.frames.last_mut().expect("running").pc = pc_of(ip, ops) + 1;
            c.frames.push(Frame {
                bc: callee,
                pc: 0,
                base: new_base,
                bbase: new_bbase,
                ret_lo: call.ret_lo,
                ret_hi: call.ret_hi,
                back: None,
                hot: false,
                _allocas: callee_ref.uses_stack.then(crate::vm::Frame::enter),
            });
            c.base = new_base;
            c.bbase = new_bbase;
            (callee_ops, callee_r, callee_ops, callee)
        } else {
            let Some(sig) = sig.as_ref() else {
                fail_at(
                    ctx,
                    ip,
                    ops,
                    format!(
                        "{}: native code needs a signature of integers, floats and pointers",
                        s.name
                    ),
                );
                return None;
            };
            let values: SmallVec<[Value; 4]> = args_slice
                .iter()
                .map(|&(lo, _)| bc_ref.read(lo as usize, r, &c.bregs[c.bbase..]))
                .collect();
            let _ = crate::vm::take_error();
            let result = vm.native_call(&s.name, entry, sig, &values);
            let result = match crate::vm::take_error() {
                Some(error) => Err(error),
                None => result,
            };
            match result {
                Err(e) => {
                    fail_at(ctx, ip, ops, e);
                    return None;
                }
                Ok(v) => {
                    if call.ret_lo != NONE16
                        && !bc_ref.write(call.ret_lo as usize, v, r, &mut c.bregs[c.bbase..])
                    {
                        fail_at(ctx, ip, ops, "a result of another kind than its type".into());
                        return None;
                    }
                    (ip.add(1), r, ops, bc)
                }
            }
        }
        }
    };
    Some(next)
}

#[inline(never)]
unsafe fn exec_fast_host_call(
    r: *mut i64,
    bc_ref: &Bc,
    call: super::CallData,
    fast: crate::vm::FastHostFn,
) -> bool {
    unsafe {
        let args_slice = bc_ref.call_args.get_unchecked(
            call.args_start as usize..call.args_start as usize + call.args_len as usize,
        );
        let n = args_slice.len();
        if n == fast.arity()
            && call.ret_hi == NONE16
            && args_slice.iter().all(|&(_, hi)| hi == NONE16)
        {
            let mut raw = [0i64; 5];
            for (k, &(lo, _)) in args_slice.iter().enumerate() {
                raw[k] = *r.add(lo as usize);
            }
            let mut bail = 0u8;
            if let Some(val) = fast.call_raw(&raw[..n], &mut bail)
                && bail == 0
            {
                if call.ret_lo != NONE16 {
                    *r.add(call.ret_lo as usize) = val;
                }
                return true;
            }
        }
        false
    }
}

#[inline(never)]
fn push_fast_frame(
    frames: &mut FrameStack,
    callee: *const Bc,
    new_base: usize,
    bbase: usize,
    ret_lo: u16,
    ret_hi: u16,
) {
    frames.push(Frame {
        bc: callee,
        pc: 0,
        base: new_base,
        bbase,
        ret_lo,
        ret_hi,
        back: None,
        hot: false,
        _allocas: None,
    });
}

#[inline(never)]
fn exec_call(
    ip: *const DirectOp,
    r: *mut i64,
    ops: *const DirectOp,
    bc: *const Bc,
    ctx: *mut DirectCtx,
    call_idx: u32,
) -> bool {
    unsafe {
        let c = &mut *ctx;
        let bc_ref = &*bc;
        let call = *bc_ref.calls.get_unchecked(call_idx as usize);
        let s = bc_ref.sites.get_unchecked(call.site as usize);
        if matches!(&*s.callable, Callable::Host(_)) {
            if exec_host_call(ip, r, ops, bc, ctx, call_idx) {
                let c = &mut *ctx;
                c.next_ip = ip.add(1);
                c.next_r = r;
                c.next_ops = ops;
                c.next_bc = bc;
                return true;
            }
            return false;
        }
        if let Callable::FastHost { fast, .. } = &*s.callable {
            if exec_fast_host_call(r, bc_ref, call, *fast) {
                let c = &mut *ctx;
                c.next_ip = ip.add(1);
                c.next_r = r;
                c.next_ops = ops;
                c.next_bc = bc;
                return true;
            }
            return exec_call_slow(ip, r, ops, bc, ctx, call_idx);
        }
        if c.call_hook.is_none() && !c.profiling && bc_ref.nboxed == 0 && c.frames.len() < c.max {
            if let Callable::Ir { id, stub, .. } = &*s.callable {
                if let Some(callee_arc) = s.bc.get() {
                    let callee = callee_arc.as_ptr();
                    let callee_ref = &*callee;
                    if let Some(stream) = callee_ref.direct.get() {
                        let vm = &*c.vm;
                        vm.inner.runtime.note_call(*id);
                        let entry = vm.inner.runtime.entry(*id);
                        let new_base = c.base + bc_ref.slots;
                        let need = new_base + callee_ref.slots;
                        if (entry == *stub || entry <= IN_VM)
                            && callee_ref.all_scalar_params
                            && callee_ref.nboxed == 0
                            && !callee_ref.uses_stack
                            && c.regs.len() >= need
                        {
                            let args_slice = bc_ref.call_args.get_unchecked(
                                call.args_start as usize
                                    ..call.args_start as usize + call.args_len as usize,
                            );
                            let callee_r = c.regs.as_mut_ptr().add(new_base);
                            for (&(lo, _), p) in args_slice.iter().zip(&callee_ref.params) {
                                *callee_r.add(p.lo as usize) = *r.add(lo as usize);
                            }
                            c.frames.last_mut().expect("running").pc = pc_of(ip, ops) + 1;
                            push_fast_frame(
                                &mut c.frames,
                                callee,
                                new_base,
                                c.bbase,
                                call.ret_lo,
                                call.ret_hi,
                            );
                            c.base = new_base;
                            let callee_ops = stream.ops.as_ptr();
                            c.next_ip = callee_ops;
                            c.next_r = callee_r;
                            c.next_ops = callee_ops;
                            c.next_bc = callee;
                            return true;
                        }
                    }
                }
            }
        }
    }
    exec_call_slow(ip, r, ops, bc, ctx, call_idx)
}

fn d_call(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    if !exec_call(ip, r, ops, bc, ctx, ab_u32(&op)) {
        return;
    }
    let c = unsafe { &*ctx };
    dispatch(c.next_ip, c.next_r, c.next_ops, c.next_bc, ctx)
}

#[cold]
#[inline(never)]
fn exec_ret_slow(r: *mut i64, bc: *const Bc, ctx: *mut DirectCtx, src: u16, hi: u16) -> bool {
    let next = unsafe {
        let c = &mut *ctx;
        let done = &*bc;
        if c.frames.len() == 1 {
            let v = match done.ret {
                Some(_) => done.read(src as usize, r, &c.bregs[c.bbase..]),
                None => Value::Int(0),
            };
            c.result = Some(Ok(v));
            return false;
        }
        let done_bbase = c.bbase;
        let finished = c.frames.pop().expect("running");
        let caller = c.frames.last().expect("a caller");
        let caller_bc = caller.bc;
        let caller_ops = stream_for(&*caller_bc).ops.as_ptr();
        let caller_ip = caller_ops.add(caller.pc);
        c.base = caller.base;
        c.bbase = caller.bbase;
        let caller_r = c.regs.as_mut_ptr().add(c.base);
        if finished.ret_lo != NONE16 {
            if done.scalar_ret {
                set_word(caller_r, finished.ret_lo as usize, word_at(r, src as usize));
            } else {
                match done.ret {
                    Some(Ty::Boxed) => {
                        let v = c.bregs[done_bbase + hi as usize].clone();
                        c.bregs[c.bbase + finished.ret_hi as usize] = v;
                    }
                    Some(Ty::Agg(n)) => {
                        let count = done.aggs[n as usize].leaves();
                        std::ptr::copy_nonoverlapping(
                            r.add(hi as usize),
                            caller_r.add(finished.ret_hi as usize),
                            count,
                        );
                    }
                    Some(Ty::Simd(k)) => {
                        std::ptr::copy_nonoverlapping(
                            r.add(hi as usize),
                            caller_r.add(finished.ret_hi as usize),
                            k.words(),
                        );
                    }
                    Some(_) => {
                        set_word(caller_r, finished.ret_lo as usize, word_at(r, src as usize));
                        if finished.ret_hi != NONE16 {
                            set_word(caller_r, finished.ret_hi as usize, word_at(r, hi as usize));
                        }
                    }
                    None => {}
                }
            }
        }
        if finished.bbase < c.bregs.len() {
            c.bregs.truncate(finished.bbase);
        }
        drop(finished);
        (caller_ip, caller_r, caller_ops, caller_bc)
    };
    unsafe {
        let c = &mut *ctx;
        c.next_ip = next.0;
        c.next_r = next.1;
        c.next_ops = next.2;
        c.next_bc = next.3;
    }
    true
}

fn d_ret(ip: *const DirectOp, r: *mut i64, _ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    let src = op.a;
    let hi = op.b;
    unsafe {
        let c = &mut *ctx;
        let done = &*bc;
        let len = c.frames.0.len();
        if len > 1 && done.scalar_ret && c.bregs.is_empty() {
            let finished = c.frames.0.get_unchecked(len - 1);
            if finished.back.is_none() && finished._allocas.is_none() {
                let ret_lo = finished.ret_lo;
                c.frames.0.set_len(len - 1);
                let caller = c.frames.0.get_unchecked(len - 2);
                let caller_bc = caller.bc;
                let caller_ops = (*caller_bc).direct.get().unwrap_unchecked().ops.as_ptr();
                let caller_ip = caller_ops.add(caller.pc);
                c.base = caller.base;
                c.bbase = caller.bbase;
                let caller_r = c.regs.as_mut_ptr().add(c.base);
                if ret_lo != NONE16 {
                    set_word(caller_r, ret_lo as usize, word_at(r, src as usize));
                }
                return dispatch(caller_ip, caller_r, caller_ops, caller_bc, ctx);
            }
        }
    }
    if !exec_ret_slow(r, bc, ctx, src, hi) {
        return;
    }
    let c = unsafe { &*ctx };
    dispatch(c.next_ip, c.next_r, c.next_ops, c.next_bc, ctx)
}

#[cold]
#[inline(never)]
fn exec_extra_slow(
    ip: *const DirectOp,
    r: *mut i64,
    ops: *const DirectOp,
    bc: *const Bc,
    ctx: *mut DirectCtx,
    idx: u32,
) -> bool {
    unsafe {
        let c = &mut *ctx;
        let vm = &*c.vm;
        let bc_ref = &*bc;
        let eop = bc_ref.extra.get_unchecked(idx as usize);
        let pc = pc_of(ip, ops) + 1;
        if let Err(e) = vm.bc_exec_extra(
            eop,
            bc_ref,
            pc,
            r,
            c.bbase,
            &mut c.bregs,
            &mut c.frames,
            false,
        ) {
            fail_at(ctx, ip, ops, e);
            return false;
        }
        true
    }
}

fn d_extra(ip: *const DirectOp, r: *mut i64, ops: *const DirectOp, bc: *const Bc, ctx: *mut DirectCtx) {
    let op = unsafe { *ip };
    if !exec_extra_slow(ip, r, ops, bc, ctx, ab_u32(&op)) {
        return;
    }
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx)
}

impl Vm {
    pub(super) fn exec_bc_direct_threaded(&self, top: &Arc<Bc>, args: &[Value]) -> Result<Value, String> {
        let max = self
            .inner
            .max_depth
            .load(std::sync::atomic::Ordering::Relaxed);
        let call_hook = self.inner.hook.read().expect("not poisoned").clone();
        let profiling = self
            .inner
            .profiling
            .load(std::sync::atomic::Ordering::Relaxed);
        let arg_hook = if profiling {
            self.inner.arg_hook.read().expect("not poisoned").clone()
        } else {
            None
        };

        let _current = heap::enter_native(&self.inner.heap);

        let mut regs: Vec<i64> = vec![0; top.slots.max(64)];
        let mut bregs: Vec<Value> = if top.nboxed > 0 {
            vec![Value::Int(0); top.nboxed]
        } else {
            Vec::new()
        };
        for (p, v) in top.params.iter().zip(args) {
            top.write(p.lo as usize, v.clone(), regs.as_mut_ptr(), &mut bregs);
        }
        let mut frames = FrameStack(Vec::with_capacity(16));
        frames.push(Frame {
            bc: Arc::as_ptr(top),
            pc: 0,
            base: 0,
            bbase: 0,
            ret_lo: NONE16,
            ret_hi: NONE16,
            back: None,
            hot: false,
            _allocas: top.uses_stack.then(crate::vm::Frame::enter),
        });

        let bc: *const Bc = frames[0].bc;
        let ops: *const DirectOp = stream_for(top).ops.as_ptr();
        let r: *mut i64 = regs.as_mut_ptr();

        let mut ctx = DirectCtx {
            vm: self as *const Vm,
            max,
            call_hook,
            profiling,
            arg_hook,
            regs,
            bregs,
            base: 0,
            bbase: 0,
            frames,
            result: None,
            next_ip: std::ptr::null(),
            next_r: std::ptr::null_mut(),
            next_ops: std::ptr::null(),
            next_bc: std::ptr::null(),
        };

        dispatch(ops, r, ops, bc, &mut ctx as *mut DirectCtx);
        ctx.result.expect("bytecode execution terminated without result")
    }
}
