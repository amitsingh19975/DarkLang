//! Tail-call threaded jump-table interpreter for [`Bc`].
//!
//! Instead of a single `loop { match op { ... } }` with one shared indirect branch (which
//! causes heavy BTB/indirect-branch mispredictions across opcode transitions), every [`Op`]
//! variant is a dedicated handler function in [`HANDLERS`] that dispatches directly to the
//! next opcode handler via a tail call (`br` on aarch64 / `jmp` on x86_64).
//!
//! All 6 hot values (`ip`, `r`, `ops`, `bc`, `ctx`, `table`) stay in caller-saved registers
//! across every transition, and handlers return `()` so there is no indirect return pointer
//! (`sret`) or cleanup frame inhibiting sibling tail-call optimization.

use std::sync::Arc;

use dark_lang_common::likely::{likely, unlikely};
use smallvec::SmallVec;

use super::{
    Bc, Callable, Frame, FrameStack, IN_VM, NONE16, Op, Ty, Value, Vm,
    code::Dv,
    exec::{check_mem, cmp64, note_pc_entry, set_word, word_at},
    heap, osr,
};

#[repr(transparent)]
struct Table([Handler; NUM_OPS]);

type Handler = fn(
    ip: *const Op,
    r: *mut i64,
    ops: *const Op,
    bc: *const Bc,
    ctx: *mut ExecCtx,
    table: *const Table,
);

const NUM_OPS: usize = 50;

/// Fast-path jump table used when `!checking && !slow_edge && !deopting`.
/// Memory and branch handlers here have zero cold `bl` calls, so LLVM emits
/// zero-prologue / zero-spill leaf functions ending directly in `br x6`.
static HANDLERS_FAST: Table = Table([
    op_const,                     // 0: Const
    op_add64,                     // 1: Add64
    op_sub64,                     // 2: Sub64
    op_mul64,                     // 3: Mul64
    op_add64_imm,                 // 4: Add64Imm
    op_sub64_imm,                 // 5: Sub64Imm
    op_mul64_imm,                 // 6: Mul64Imm
    op_div_pow2,                  // 7: DivPow2
    op_and,                       // 8: And
    op_or,                        // 9: Or
    op_xor,                       // 10: Xor
    op_cmp64,                     // 11: Cmp64
    op_fadd64,                    // 12: FAdd64
    op_fsub64,                    // 13: FSub64
    op_fmul64,                    // 14: FMul64
    op_fdiv64,                    // 15: FDiv64
    op_fmul_add64,                // 16: FMulAdd64
    op_select,                    // 17: Select
    op_offset,                    // 18: Offset
    op_load8_fast,                // 19: Load8
    op_load64_fast,               // 20: Load64
    op_load_idx1_fast,            // 21: LoadIdx1
    op_load_idx8_fast,            // 22: LoadIdx8
    op_store8_fast,               // 23: Store8
    op_store64_fast,              // 24: Store64
    op_store_idx1_fast,           // 25: StoreIdx1
    op_store_idx8_fast,           // 26: StoreIdx8
    op_copy1,                     // 27: Copy1
    op_load_agg2_fast,            // 28: LoadAgg2
    op_store_agg2_fast,           // 29: StoreAgg2
    op_jmp_fast_unchecked,        // 30: JmpFast
    op_jmp1_fast,                 // 31: Jmp1
    op_jmp2_fast,                 // 32: Jmp2
    op_jmp_edge_fast,             // 33: Jmp
    op_jmp_if_edge_fast,          // 34: JmpIf
    op_cmp64_jmp_if_fast_unchecked,// 35: Cmp64JmpIfFast
    op_cmp_eq_jmp_if_fast_u,      // 36: CmpEqJmpIfFast
    op_cmp_ne_jmp_if_fast_u,      // 37: CmpNeJmpIfFast
    op_cmp_slt_jmp_if_fast_u,     // 38: CmpSltJmpIfFast
    op_cmp_sle_jmp_if_fast_u,     // 39: CmpSleJmpIfFast
    op_cmp_sgt_jmp_if_fast_u,     // 40: CmpSgtJmpIfFast
    op_cmp_sge_jmp_if_fast_u,     // 41: CmpSgeJmpIfFast
    op_cmp64_jmp_if_edge_fast,    // 42: Cmp64JmpIf
    op_cmp_eq_jmp_if_edge_fast,   // 43: CmpEqJmpIf
    op_cmp_slt_jmp_if_edge_fast,  // 44: CmpSltJmpIf
    op_cmp_sle_jmp_if_edge_fast,  // 45: CmpSleJmpIf
    op_cmp_sge_jmp_if_edge_fast,  // 46: CmpSgeJmpIf
    op_call,                      // 47: Call
    op_ret,                       // 48: Ret
    op_extra,                     // 49: Extra
]);

/// Checked jump table used when memory checking, OSR, or deopt tracking is active.
static HANDLERS_CHECKED: Table = Table([
    op_const,            // 0: Const
    op_add64,            // 1: Add64
    op_sub64,            // 2: Sub64
    op_mul64,            // 3: Mul64
    op_add64_imm,        // 4: Add64Imm
    op_sub64_imm,        // 5: Sub64Imm
    op_mul64_imm,        // 6: Mul64Imm
    op_div_pow2,         // 7: DivPow2
    op_and,              // 8: And
    op_or,               // 9: Or
    op_xor,              // 10: Xor
    op_cmp64,            // 11: Cmp64
    op_fadd64,           // 12: FAdd64
    op_fsub64,           // 13: FSub64
    op_fmul64,           // 14: FMul64
    op_fdiv64,           // 15: FDiv64
    op_fmul_add64,       // 16: FMulAdd64
    op_select,           // 17: Select
    op_offset,           // 18: Offset
    op_load8,            // 19: Load8
    op_load64,           // 20: Load64
    op_load_idx1,        // 21: LoadIdx1
    op_load_idx8,        // 22: LoadIdx8
    op_store8,           // 23: Store8
    op_store64,          // 24: Store64
    op_store_idx1,       // 25: StoreIdx1
    op_store_idx8,       // 26: StoreIdx8
    op_copy1,            // 27: Copy1
    op_load_agg2,        // 28: LoadAgg2
    op_store_agg2,       // 29: StoreAgg2
    op_jmp_fast,         // 30: JmpFast
    op_jmp1,             // 31: Jmp1
    op_jmp2,             // 32: Jmp2
    op_jmp,              // 33: Jmp
    op_jmp_if,           // 34: JmpIf
    op_cmp64_jmp_if_fast,// 35: Cmp64JmpIfFast
    op_cmp_eq_jmp_if_fast,// 36: CmpEqJmpIfFast
    op_cmp_ne_jmp_if_fast,// 37: CmpNeJmpIfFast
    op_cmp_slt_jmp_if_fast,// 38: CmpSltJmpIfFast
    op_cmp_sle_jmp_if_fast,// 39: CmpSleJmpIfFast
    op_cmp_sgt_jmp_if_fast,// 40: CmpSgtJmpIfFast
    op_cmp_sge_jmp_if_fast,// 41: CmpSgeJmpIfFast
    op_cmp64_jmp_if,     // 42: Cmp64JmpIf
    op_cmp_eq_jmp_if,    // 43: CmpEqJmpIf
    op_cmp_slt_jmp_if,   // 44: CmpSltJmpIf
    op_cmp_sle_jmp_if,   // 45: CmpSleJmpIf
    op_cmp_sge_jmp_if,   // 46: CmpSgeJmpIf
    op_call,             // 47: Call
    op_ret,              // 48: Ret
    op_extra,            // 49: Extra
]);

struct ExecCtx {
    vm: *const Vm,
    max: usize,
    osr: Option<Arc<dyn osr::OsrHook>>,
    has_osr: bool,
    call_hook: Option<crate::vm::CallHook>,
    deopting: bool,
    profiling: bool,
    arg_hook: Option<crate::vm::ArgHook>,
    checking: bool,
    slow_edge: bool,
    regs: Vec<i64>,
    bregs: Vec<Value>,
    base: usize,
    bbase: usize,
    frames: FrameStack,
    result: Option<Result<Value, String>>,
}

#[inline(always)]
fn op_tag(op: &Op) -> usize {
    match op {
        Op::Const { .. } => 0,
        Op::Add64 { .. } => 1,
        Op::Sub64 { .. } => 2,
        Op::Mul64 { .. } => 3,
        Op::Add64Imm { .. } => 4,
        Op::Sub64Imm { .. } => 5,
        Op::Mul64Imm { .. } => 6,
        Op::DivPow2 { .. } => 7,
        Op::And { .. } => 8,
        Op::Or { .. } => 9,
        Op::Xor { .. } => 10,
        Op::Cmp64 { .. } => 11,
        Op::FAdd64 { .. } => 12,
        Op::FSub64 { .. } => 13,
        Op::FMul64 { .. } => 14,
        Op::FDiv64 { .. } => 15,
        Op::FMulAdd64 { .. } => 16,
        Op::Select { .. } => 17,
        Op::Offset { .. } => 18,
        Op::Load8 { .. } => 19,
        Op::Load64 { .. } => 20,
        Op::LoadIdx1 { .. } => 21,
        Op::LoadIdx8 { .. } => 22,
        Op::Store8 { .. } => 23,
        Op::Store64 { .. } => 24,
        Op::StoreIdx1 { .. } => 25,
        Op::StoreIdx8 { .. } => 26,
        Op::Copy1 { .. } => 27,
        Op::LoadAgg2 { .. } => 28,
        Op::StoreAgg2 { .. } => 29,
        Op::JmpFast { .. } => 30,
        Op::Jmp1 { .. } => 31,
        Op::Jmp2 { .. } => 32,
        Op::Jmp(_) => 33,
        Op::JmpIf { .. } => 34,
        Op::Cmp64JmpIfFast { .. } => 35,
        Op::CmpEqJmpIfFast { .. } => 36,
        Op::CmpNeJmpIfFast { .. } => 37,
        Op::CmpSltJmpIfFast { .. } => 38,
        Op::CmpSleJmpIfFast { .. } => 39,
        Op::CmpSgtJmpIfFast { .. } => 40,
        Op::CmpSgeJmpIfFast { .. } => 41,
        Op::Cmp64JmpIf { .. } => 42,
        Op::CmpEqJmpIf { .. } => 43,
        Op::CmpSltJmpIf { .. } => 44,
        Op::CmpSleJmpIf { .. } => 45,
        Op::CmpSgeJmpIf { .. } => 46,
        Op::Call(_) => 47,
        Op::Ret { .. } => 48,
        Op::Extra(_) => 49,
    }
}

#[inline(always)]
fn dispatch(
    next: *const Op,
    r: *mut i64,
    ops: *const Op,
    bc: *const Bc,
    ctx: *mut ExecCtx,
    table: *const Table,
) {
    // SAFETY: `next` points to a valid `Op` inside `bc.ops`; `op_tag` returns `0..NUM_OPS`.
    let tag = op_tag(unsafe { &*next });
    let f = unsafe { *(*table).0.get_unchecked(tag) };
    f(next, r, ops, bc, ctx, table)
}

#[inline(always)]
unsafe fn pc_of(ip: *const Op, ops: *const Op) -> usize {
    unsafe { ip.offset_from(ops) as usize }
}

#[cold]
#[inline(never)]
fn fail_at(ctx: *mut ExecCtx, ip: *const Op, ops: *const Op, err: String) {
    unsafe {
        let c = &mut *ctx;
        let pc = pc_of(ip, ops) + 1;
        let vm = &*c.vm;
        c.result = Some(vm.bc_fail(err, pc, &mut c.frames, &c.regs, &c.bregs));
    }
}

#[cold]
#[inline(never)]
fn mem_check_fail(ctx: *mut ExecCtx, ip: *const Op, ops: *const Op, at: usize, size: usize, write: bool) -> bool {
    if let Err(e) = check_mem(at, size, write) {
        fail_at(ctx, ip, ops, e);
        true
    } else {
        false
    }
}

/// Slow path for OSR / deopt on back-edges. Tail-calls `dispatch` directly when continuing.
#[cold]
#[inline(never)]
fn handle_slow_edge(
    target_ip: *const Op,
    r: *mut i64,
    ops: *const Op,
    bc: *const Bc,
    ctx: *mut ExecCtx,
    table: *const Table,
    back_block: u16,
) {
    let (nip, nr, nops, nbc) = unsafe {
        let c = &mut *ctx;
        let bc_ref = &*bc;
        if c.deopting {
            note_pc_entry(bc_ref, pc_of(target_ip, ops));
        }
        if back_block != NONE16 && c.has_osr {
            if let Some(hook) = c.osr.as_deref() {
                let frame = c.frames.last_mut().expect("running");
                let words = std::slice::from_raw_parts(r, bc_ref.slots);
                let vm = &*c.vm;
                if let Some(done) = vm.bc_osr(
                    hook,
                    bc_ref,
                    &mut frame.back,
                    &mut frame.hot,
                    words,
                    &c.bregs[c.bbase..],
                    back_block as usize,
                ) {
                    match done {
                        Err(e) => {
                            fail_at(ctx, target_ip, ops, e);
                            return;
                        }
                        Ok(value) => {
                            let finished = c.frames.pop().expect("running");
                            c.regs.truncate(finished.base);
                            c.bregs.truncate(finished.bbase);
                            if c.frames.is_empty() {
                                c.result = Some(Ok(value));
                                return;
                            }
                            let caller = c.frames.last().expect("a caller");
                            let caller_bc = caller.bc;
                            let caller_ops = (*caller_bc).ops.as_ptr();
                            let caller_ip = caller_ops.add(caller.pc);
                            c.base = caller.base;
                            c.bbase = caller.bbase;
                            let caller_r = c.regs.as_mut_ptr().add(c.base);
                            if finished.ret_lo != NONE16
                                && !(*caller_bc).write(
                                    finished.ret_lo as usize,
                                    value,
                                    caller_r,
                                    &mut c.bregs[c.bbase..],
                                )
                            {
                                fail_at(
                                    ctx,
                                    caller_ip,
                                    caller_ops,
                                    "a result of another kind than its type".into(),
                                );
                                return;
                            }
                            drop(finished);
                            return dispatch(caller_ip, caller_r, caller_ops, caller_bc, ctx, table);
                        }
                    }
                }
            }
        }
        (target_ip, r, ops, bc)
    };
    dispatch(nip, nr, nops, nbc, ctx, table)
}

/// Cold helper for parallel register moves and boxed moves on edges; tail-calls `dispatch`
/// directly so callers (`take_edge_fast`, `take_edge`) have ZERO `bl` calls and zero prologue.
#[cold]
#[inline(never)]
fn take_edge_complex(
    r: *mut i64,
    ops: *const Op,
    bc: *const Bc,
    ctx: *mut ExecCtx,
    table: *const Table,
    edge_idx: u32,
) {
    let (target_ip, back, slow_edge) = unsafe {
        let bc_ref = &*bc;
        let e = *bc_ref.edges.get_unchecked(edge_idx as usize);
        let mlen = e.moves_len as usize;
        if mlen == 1 {
            let (from, to) = *bc_ref.moves.get_unchecked(e.moves_start as usize);
            set_word(r, to as usize, word_at(r, from as usize));
        } else if mlen > 1 {
            let ms = e.moves_start as usize;
            let slice = bc_ref.moves.get_unchecked(ms..ms + mlen);
            if likely(!e.parallel) {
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
        let target_ip = ops.add(e.pc as usize);
        let back = if e.back { e.block as u16 } else { NONE16 };
        (target_ip, back, (*ctx).slow_edge)
    };
    if unlikely(slow_edge) {
        return handle_slow_edge(target_ip, r, ops, bc, ctx, table, back);
    }
    dispatch(target_ip, r, ops, bc, ctx, table)
}

/// Fast-path edge jump (no `slow_edge`, zero `bl` calls -> zero prologue).
#[inline(always)]
fn take_edge_fast(
    r: *mut i64,
    ops: *const Op,
    bc: *const Bc,
    ctx: *mut ExecCtx,
    table: *const Table,
    edge_idx: u32,
) {
    let target_ip = unsafe {
        let bc_ref = &*bc;
        let e = *bc_ref.edges.get_unchecked(edge_idx as usize);
        if e.bmoves_len != 0 || (e.moves_len > 1 && e.parallel) {
            return take_edge_complex(r, ops, bc, ctx, table, edge_idx);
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
    dispatch(target_ip, r, ops, bc, ctx, table)
}

/// Checked-path edge jump (with OSR / deopt check).
#[inline(always)]
fn take_edge(
    r: *mut i64,
    ops: *const Op,
    bc: *const Bc,
    ctx: *mut ExecCtx,
    table: *const Table,
    edge_idx: u32,
) {
    let (target_ip, back) = unsafe {
        let bc_ref = &*bc;
        let e = *bc_ref.edges.get_unchecked(edge_idx as usize);
        if unlikely(e.bmoves_len != 0 || (e.moves_len > 1 && e.parallel)) {
            return take_edge_complex(r, ops, bc, ctx, table, edge_idx);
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
        let target_ip = ops.add(e.pc as usize);
        let back = if e.back { e.block as u16 } else { NONE16 };
        (target_ip, back)
    };
    handle_slow_edge(target_ip, r, ops, bc, ctx, table, back)
}

// ---------------------------------------------------------------------------
// Opcode handlers (ordered identically to `enum Op` discriminants 0..NUM_OPS)
// ---------------------------------------------------------------------------

fn op_const(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::Const { d, v } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    set_word(r, d as usize, v);
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_add64(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::Add64 { d, a, b } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    set_word(r, d as usize, word_at(r, a as usize).wrapping_add(word_at(r, b as usize)));
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_sub64(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::Sub64 { d, a, b } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    set_word(r, d as usize, word_at(r, a as usize).wrapping_sub(word_at(r, b as usize)));
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_mul64(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::Mul64 { d, a, b } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    set_word(r, d as usize, word_at(r, a as usize).wrapping_mul(word_at(r, b as usize)));
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_add64_imm(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::Add64Imm { d, a, imm } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    set_word(r, d as usize, word_at(r, a as usize).wrapping_add(imm as i64));
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_sub64_imm(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::Sub64Imm { d, a, imm } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    set_word(r, d as usize, word_at(r, a as usize).wrapping_sub(imm as i64));
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_mul64_imm(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::Mul64Imm { d, a, imm } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    set_word(r, d as usize, word_at(r, a as usize).wrapping_mul(imm as i64));
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_div_pow2(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::DivPow2 { op, d, a, shift } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    let x = word_at(r, a as usize);
    let s = shift as u32;
    let res = match op {
        Dv::SDiv => {
            let bias = (x >> 63) & ((1i64 << s) - 1);
            x.wrapping_add(bias) >> s
        }
        Dv::SRem => {
            let bias = (x >> 63) & ((1i64 << s) - 1);
            let q = x.wrapping_add(bias) >> s;
            x.wrapping_sub(q << s)
        }
        Dv::UDiv => ((x as u64) >> s) as i64,
        Dv::URem => ((x as u64) & ((1u64 << s) - 1)) as i64,
    };
    set_word(r, d as usize, res);
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_and(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::And { d, a, b } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    set_word(r, d as usize, word_at(r, a as usize) & word_at(r, b as usize));
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_or(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::Or { d, a, b } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    set_word(r, d as usize, word_at(r, a as usize) | word_at(r, b as usize));
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_xor(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::Xor { d, a, b } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    set_word(r, d as usize, word_at(r, a as usize) ^ word_at(r, b as usize));
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_cmp64(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::Cmp64 { pred, d, a, b } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    set_word(r, d as usize, cmp64(pred, word_at(r, a as usize), word_at(r, b as usize)) as i64);
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_fadd64(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::FAdd64 { d, a, b } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    let v = f64::from_bits(word_at(r, a as usize) as u64) + f64::from_bits(word_at(r, b as usize) as u64);
    set_word(r, d as usize, v.to_bits() as i64);
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_fsub64(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::FSub64 { d, a, b } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    let v = f64::from_bits(word_at(r, a as usize) as u64) - f64::from_bits(word_at(r, b as usize) as u64);
    set_word(r, d as usize, v.to_bits() as i64);
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_fmul64(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::FMul64 { d, a, b } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    let v = f64::from_bits(word_at(r, a as usize) as u64) * f64::from_bits(word_at(r, b as usize) as u64);
    set_word(r, d as usize, v.to_bits() as i64);
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_fdiv64(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::FDiv64 { d, a, b } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    let v = f64::from_bits(word_at(r, a as usize) as u64) / f64::from_bits(word_at(r, b as usize) as u64);
    set_word(r, d as usize, v.to_bits() as i64);
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_fmul_add64(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::FMulAdd64 { d, a, b, c } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    let prod = f64::from_bits(word_at(r, a as usize) as u64) * f64::from_bits(word_at(r, b as usize) as u64);
    let sum = f64::from_bits(word_at(r, c as usize) as u64) + prod;
    set_word(r, d as usize, sum.to_bits() as i64);
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_select(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::Select { d, c, a, b } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    let v = if word_at(r, c as usize) & 1 != 0 {
        word_at(r, a as usize)
    } else {
        word_at(r, b as usize)
    };
    set_word(r, d as usize, v);
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_offset(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::Offset { d, base, count, step } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    set_word(
        r,
        d as usize,
        word_at(r, base as usize).wrapping_add(word_at(r, count as usize).wrapping_mul(step as i64)),
    );
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_load8_fast(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::Load8 { d, addr } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    let at = word_at(r, addr as usize) as u64 as usize;
    set_word(r, d as usize, unsafe { (at as *const u8).read_unaligned() as i64 });
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_load64_fast(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::Load64 { d, addr } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    let at = word_at(r, addr as usize) as u64 as usize;
    set_word(r, d as usize, unsafe { (at as *const i64).read_unaligned() });
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_load_idx1_fast(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::LoadIdx1 { d, base, idx } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    let at = word_at(r, base as usize).wrapping_add(word_at(r, idx as usize)) as u64 as usize;
    set_word(r, d as usize, unsafe { (at as *const u8).read_unaligned() as i64 });
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_load_idx8_fast(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::LoadIdx8 { d, base, idx } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    let at = word_at(r, base as usize).wrapping_add(word_at(r, idx as usize).wrapping_mul(8)) as u64 as usize;
    set_word(r, d as usize, unsafe { (at as *const i64).read_unaligned() });
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_store8_fast(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::Store8 { v, addr } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    let at = word_at(r, addr as usize) as u64 as usize;
    unsafe { (at as *mut u8).write_unaligned(word_at(r, v as usize) as u8) };
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_store64_fast(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::Store64 { v, addr } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    let at = word_at(r, addr as usize) as u64 as usize;
    unsafe { (at as *mut i64).write_unaligned(word_at(r, v as usize)) };
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_store_idx1_fast(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::StoreIdx1 { v, base, idx } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    let at = word_at(r, base as usize).wrapping_add(word_at(r, idx as usize)) as u64 as usize;
    unsafe { (at as *mut u8).write_unaligned(word_at(r, v as usize) as u8) };
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_store_idx8_fast(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::StoreIdx8 { v, base, idx } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    let at = word_at(r, base as usize).wrapping_add(word_at(r, idx as usize).wrapping_mul(8)) as u64 as usize;
    unsafe { (at as *mut i64).write_unaligned(word_at(r, v as usize)) };
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_load_agg2_fast(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::LoadAgg2 { d, addr, off1 } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    let at = word_at(r, addr as usize) as u64 as usize;
    unsafe {
        set_word(r, d as usize, (at as *const i64).read_unaligned());
        set_word(r, d as usize + 1, ((at + off1 as usize) as *const i64).read_unaligned());
    }
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_store_agg2_fast(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::StoreAgg2 { v, addr, off1 } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    let at = word_at(r, addr as usize) as u64 as usize;
    unsafe {
        (at as *mut i64).write_unaligned(word_at(r, v as usize));
        ((at + off1 as usize) as *mut i64).write_unaligned(word_at(r, v as usize + 1));
    }
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_jmp_fast_unchecked(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::JmpFast { pc: target, .. } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    dispatch(unsafe { ops.add(target as usize) }, r, ops, bc, ctx, table)
}

fn op_jmp1_fast(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::Jmp1 { pc: target, f0, t0, .. } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    set_word(r, t0 as usize, word_at(r, f0 as usize));
    dispatch(unsafe { ops.add(target as usize) }, r, ops, bc, ctx, table)
}

fn op_jmp2_fast(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::Jmp2 { pc: target, f0, t0, f1, t1, .. } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    let v0 = word_at(r, f0 as usize);
    let v1 = word_at(r, f1 as usize);
    set_word(r, t0 as usize, v0);
    set_word(r, t1 as usize, v1);
    dispatch(unsafe { ops.add(target as usize) }, r, ops, bc, ctx, table)
}

fn op_cmp64_jmp_if_fast_unchecked(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::Cmp64JmpIfFast { pred, a, b, then_pc, else_pc } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    let target = if cmp64(pred, word_at(r, a as usize), word_at(r, b as usize)) {
        then_pc
    } else {
        else_pc
    };
    dispatch(unsafe { ops.add(target as usize) }, r, ops, bc, ctx, table)
}

fn op_jmp_edge_fast(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::Jmp(edge_idx) = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    take_edge_fast(r, ops, bc, ctx, table, edge_idx)
}

fn op_jmp_if_edge_fast(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::JmpIf { c, then, otherwise } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    let edge_idx = if word_at(r, c as usize) != 0 { then } else { otherwise };
    take_edge_fast(r, ops, bc, ctx, table, edge_idx)
}

fn op_cmp64_jmp_if_edge_fast(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::Cmp64JmpIf { pred, a, b, then, otherwise } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    let edge_idx = if cmp64(pred, word_at(r, a as usize), word_at(r, b as usize)) {
        then
    } else {
        otherwise
    };
    take_edge_fast(r, ops, bc, ctx, table, edge_idx)
}

macro_rules! def_cmp_jmp_fast {
    ($fast_name:ident, $checked_name:ident, $variant:ident, $op:tt) => {
        fn $fast_name(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
            let Op::$variant { a, b, then_pc, else_pc } = (unsafe { *ip }) else {
                unsafe { std::hint::unreachable_unchecked() }
            };
            let target = if word_at(r, a as usize) $op word_at(r, b as usize) { then_pc } else { else_pc };
            dispatch(unsafe { ops.add(target as usize) }, r, ops, bc, ctx, table)
        }
        fn $checked_name(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
            let Op::$variant { a, b, then_pc, else_pc } = (unsafe { *ip }) else {
                unsafe { std::hint::unreachable_unchecked() }
            };
            let target = if word_at(r, a as usize) $op word_at(r, b as usize) { then_pc } else { else_pc };
            let target_ip = unsafe { ops.add(target as usize) };
            if unlikely(unsafe { (*ctx).deopting }) {
                return handle_slow_edge(target_ip, r, ops, bc, ctx, table, NONE16);
            }
            dispatch(target_ip, r, ops, bc, ctx, table)
        }
    };
}

def_cmp_jmp_fast!(op_cmp_eq_jmp_if_fast_u, op_cmp_eq_jmp_if_fast, CmpEqJmpIfFast, ==);
def_cmp_jmp_fast!(op_cmp_ne_jmp_if_fast_u, op_cmp_ne_jmp_if_fast, CmpNeJmpIfFast, !=);
def_cmp_jmp_fast!(op_cmp_slt_jmp_if_fast_u, op_cmp_slt_jmp_if_fast, CmpSltJmpIfFast, <);
def_cmp_jmp_fast!(op_cmp_sle_jmp_if_fast_u, op_cmp_sle_jmp_if_fast, CmpSleJmpIfFast, <=);
def_cmp_jmp_fast!(op_cmp_sgt_jmp_if_fast_u, op_cmp_sgt_jmp_if_fast, CmpSgtJmpIfFast, >);
def_cmp_jmp_fast!(op_cmp_sge_jmp_if_fast_u, op_cmp_sge_jmp_if_fast, CmpSgeJmpIfFast, >=);

macro_rules! def_cmp_jmp_edge {
    ($fast_name:ident, $checked_name:ident, $variant:ident, $op:tt) => {
        fn $fast_name(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
            let Op::$variant { a, b, then, otherwise } = (unsafe { *ip }) else {
                unsafe { std::hint::unreachable_unchecked() }
            };
            let edge_idx = if word_at(r, a as usize) $op word_at(r, b as usize) { then } else { otherwise };
            take_edge_fast(r, ops, bc, ctx, table, edge_idx)
        }
        fn $checked_name(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
            let Op::$variant { a, b, then, otherwise } = (unsafe { *ip }) else {
                unsafe { std::hint::unreachable_unchecked() }
            };
            let edge_idx = if word_at(r, a as usize) $op word_at(r, b as usize) { then } else { otherwise };
            take_edge(r, ops, bc, ctx, table, edge_idx)
        }
    };
}

def_cmp_jmp_edge!(op_cmp_eq_jmp_if_edge_fast, op_cmp_eq_jmp_if, CmpEqJmpIf, ==);
def_cmp_jmp_edge!(op_cmp_slt_jmp_if_edge_fast, op_cmp_slt_jmp_if, CmpSltJmpIf, <);
def_cmp_jmp_edge!(op_cmp_sle_jmp_if_edge_fast, op_cmp_sle_jmp_if, CmpSleJmpIf, <=);
def_cmp_jmp_edge!(op_cmp_sge_jmp_if_edge_fast, op_cmp_sge_jmp_if, CmpSgeJmpIf, >=);

fn op_load8(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::Load8 { d, addr } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    let at = word_at(r, addr as usize) as u64 as usize;
    if unlikely(unsafe { (*ctx).checking }) && mem_check_fail(ctx, ip, ops, at, 1, false) {
        return;
    }
    set_word(r, d as usize, unsafe { (at as *const u8).read_unaligned() as i64 });
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_load64(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::Load64 { d, addr } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    let at = word_at(r, addr as usize) as u64 as usize;
    if unlikely(unsafe { (*ctx).checking }) && mem_check_fail(ctx, ip, ops, at, 8, false) {
        return;
    }
    set_word(r, d as usize, unsafe { (at as *const i64).read_unaligned() });
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_load_idx1(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::LoadIdx1 { d, base, idx } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    let at = word_at(r, base as usize).wrapping_add(word_at(r, idx as usize)) as u64 as usize;
    if unlikely(unsafe { (*ctx).checking }) && mem_check_fail(ctx, ip, ops, at, 1, false) {
        return;
    }
    set_word(r, d as usize, unsafe { (at as *const u8).read_unaligned() as i64 });
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_load_idx8(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::LoadIdx8 { d, base, idx } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    let at = word_at(r, base as usize).wrapping_add(word_at(r, idx as usize).wrapping_mul(8)) as u64 as usize;
    if unlikely(unsafe { (*ctx).checking }) && mem_check_fail(ctx, ip, ops, at, 8, false) {
        return;
    }
    set_word(r, d as usize, unsafe { (at as *const i64).read_unaligned() });
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_store8(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::Store8 { v, addr } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    let at = word_at(r, addr as usize) as u64 as usize;
    if unlikely(unsafe { (*ctx).checking }) && mem_check_fail(ctx, ip, ops, at, 1, true) {
        return;
    }
    unsafe { (at as *mut u8).write_unaligned(word_at(r, v as usize) as u8) };
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_store64(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::Store64 { v, addr } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    let at = word_at(r, addr as usize) as u64 as usize;
    if unlikely(unsafe { (*ctx).checking }) && mem_check_fail(ctx, ip, ops, at, 8, true) {
        return;
    }
    unsafe { (at as *mut i64).write_unaligned(word_at(r, v as usize)) };
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_store_idx1(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::StoreIdx1 { v, base, idx } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    let at = word_at(r, base as usize).wrapping_add(word_at(r, idx as usize)) as u64 as usize;
    if unlikely(unsafe { (*ctx).checking }) && mem_check_fail(ctx, ip, ops, at, 1, true) {
        return;
    }
    unsafe { (at as *mut u8).write_unaligned(word_at(r, v as usize) as u8) };
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_store_idx8(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::StoreIdx8 { v, base, idx } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    let at = word_at(r, base as usize).wrapping_add(word_at(r, idx as usize).wrapping_mul(8)) as u64 as usize;
    if unlikely(unsafe { (*ctx).checking }) && mem_check_fail(ctx, ip, ops, at, 8, true) {
        return;
    }
    unsafe { (at as *mut i64).write_unaligned(word_at(r, v as usize)) };
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_copy1(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::Copy1 { d, s } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    set_word(r, d as usize, word_at(r, s as usize));
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_load_agg2(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::LoadAgg2 { d, addr, off1 } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    let at = word_at(r, addr as usize) as u64 as usize;
    if unlikely(unsafe { (*ctx).checking }) && mem_check_fail(ctx, ip, ops, at, off1 as usize + 8, false) {
        return;
    }
    unsafe {
        set_word(r, d as usize, (at as *const i64).read_unaligned());
        set_word(r, d as usize + 1, ((at + off1 as usize) as *const i64).read_unaligned());
    }
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_store_agg2(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::StoreAgg2 { v, addr, off1 } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    let at = word_at(r, addr as usize) as u64 as usize;
    if unlikely(unsafe { (*ctx).checking }) && mem_check_fail(ctx, ip, ops, at, off1 as usize + 8, true) {
        return;
    }
    unsafe {
        (at as *mut i64).write_unaligned(word_at(r, v as usize));
        ((at + off1 as usize) as *mut i64).write_unaligned(word_at(r, v as usize + 1));
    }
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

fn op_jmp_fast(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::JmpFast { pc: target, back_block } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    let target_ip = unsafe { ops.add(target as usize) };
    if unlikely(unsafe { (*ctx).slow_edge }) {
        return handle_slow_edge(target_ip, r, ops, bc, ctx, table, back_block);
    }
    dispatch(target_ip, r, ops, bc, ctx, table)
}

fn op_jmp1(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::Jmp1 { pc: target, f0, t0, back_block } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    set_word(r, t0 as usize, word_at(r, f0 as usize));
    let target_ip = unsafe { ops.add(target as usize) };
    if unlikely(unsafe { (*ctx).slow_edge }) {
        return handle_slow_edge(target_ip, r, ops, bc, ctx, table, back_block);
    }
    dispatch(target_ip, r, ops, bc, ctx, table)
}

fn op_jmp2(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::Jmp2 { pc: target, f0, t0, f1, t1, back_block } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    let v0 = word_at(r, f0 as usize);
    let v1 = word_at(r, f1 as usize);
    set_word(r, t0 as usize, v0);
    set_word(r, t1 as usize, v1);
    let target_ip = unsafe { ops.add(target as usize) };
    if unlikely(unsafe { (*ctx).slow_edge }) {
        return handle_slow_edge(target_ip, r, ops, bc, ctx, table, back_block);
    }
    dispatch(target_ip, r, ops, bc, ctx, table)
}

fn op_jmp(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::Jmp(edge_idx) = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    take_edge(r, ops, bc, ctx, table, edge_idx)
}

fn op_jmp_if(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::JmpIf { c, then, otherwise } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    let edge_idx = if word_at(r, c as usize) != 0 { then } else { otherwise };
    take_edge(r, ops, bc, ctx, table, edge_idx)
}

fn op_cmp64_jmp_if_fast(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::Cmp64JmpIfFast { pred, a, b, then_pc, else_pc } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    let target = if cmp64(pred, word_at(r, a as usize), word_at(r, b as usize)) {
        then_pc
    } else {
        else_pc
    };
    let target_ip = unsafe { ops.add(target as usize) };
    if unlikely(unsafe { (*ctx).deopting }) {
        return handle_slow_edge(target_ip, r, ops, bc, ctx, table, NONE16);
    }
    dispatch(target_ip, r, ops, bc, ctx, table)
}

fn op_cmp64_jmp_if(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::Cmp64JmpIf { pred, a, b, then, otherwise } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    let edge_idx = if cmp64(pred, word_at(r, a as usize), word_at(r, b as usize)) {
        then
    } else {
        otherwise
    };
    take_edge(r, ops, bc, ctx, table, edge_idx)
}

/// Out-of-line slow call handler (native calls, first-time callee compilation, non-scalar args,
/// profiling/deopt hooks, stack growth). Tail-calls `dispatch` directly when continuing.
#[cold]
#[inline(never)]
fn exec_call_slow(
    ip: *const Op,
    r: *mut i64,
    ops: *const Op,
    bc: *const Bc,
    ctx: *mut ExecCtx,
    table: *const Table,
    call_idx: u32,
) {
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
                return;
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
                            return;
                        }
                    }
                    Err(e) => {
                        fail_at(ctx, ip, ops, e);
                        return;
                    }
                }
            }
            (ip.add(1), r, ops, bc)
        } else {
        let Callable::Ir {
            unit,
            op: fop,
            id,
            sig,
            stub,
            code: fcode,
            ..
        } = &*s.callable
        else {
            fail_at(ctx, ip, ops, "a call of something that is not a function".into());
            return;
        };
        let entry = match &c.call_hook {
            Some(hook) => hook(*id),
            None => {
                vm.inner.runtime.note_call(*id);
                vm.inner.runtime.entry(*id)
            }
        };
        if likely(entry == *stub || entry <= IN_VM) {
            if unlikely(c.profiling) {
                if let Some(ah) = &c.arg_hook {
                    let values: SmallVec<[Value; 4]> = args_slice
                        .iter()
                        .map(|&(lo, _)| bc_ref.read(lo as usize, r, &c.bregs[c.bbase..]))
                        .collect();
                    ah(*id, &values);
                }
            }
            if unlikely(c.deopting) {
                vm.note_interpreted(&s.name, unit, *fop, fcode);
            }
            if unlikely(c.frames.len() >= c.max) {
                fail_at(ctx, ip, ops, format!("calls nested deeper than {}", c.max));
                return;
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
                        return;
                    }
                },
            };
            let callee_ref = &*callee;
            let new_base = c.base + bc_ref.slots;
            let need = new_base + callee_ref.slots;
            if unlikely(c.regs.len() < need) {
                let grown = need.max(c.regs.len() * 2);
                c.regs.resize(grown, 0);
            }
            let new_bbase = c.bbase + bc_ref.nboxed;
            if unlikely(callee_ref.nboxed > 0 || bc_ref.nboxed > 0) {
                c.bregs.resize(new_bbase + callee_ref.nboxed, Value::Int(0));
            }
            let caller_r = c.regs.as_mut_ptr().add(c.base);
            let callee_r = c.regs.as_mut_ptr().add(new_base);
            if likely(callee_ref.all_scalar_params) {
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
                        Ty::Simd128(_) => {
                            std::ptr::copy_nonoverlapping(
                                caller_r.add(hi as usize),
                                callee_r.add(p.hi as usize),
                                2,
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
            let callee_ops = callee_ref.ops.as_ptr();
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
                return;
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
                    return;
                }
                Ok(v) => {
                    if call.ret_lo != NONE16
                        && !bc_ref.write(call.ret_lo as usize, v, r, &mut c.bregs[c.bbase..])
                    {
                        fail_at(ctx, ip, ops, "a result of another kind than its type".into());
                        return;
                    }
                    (ip.add(1), r, ops, bc)
                }
            }
        }
        }
    };
    dispatch(next.0, next.1, next.2, next.3, ctx, table)
}

fn op_call(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::Call(call_idx) = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    // Fast inline path: already-compiled IR callee, no hooks/profiling/deopt, scalar params,
    // no boxed slots, enough register stack space.
    unsafe {
        let c = &mut *ctx;
        let bc_ref = &*bc;
        let call = *bc_ref.calls.get_unchecked(call_idx as usize);
        let s = bc_ref.sites.get_unchecked(call.site as usize);
        if let Callable::FastHost { fast, .. } = &*s.callable {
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
                    return dispatch(ip.add(1), r, ops, bc, ctx, table);
                }
            }
            return exec_call_slow(ip, r, ops, bc, ctx, table, call_idx);
        }
        if c.call_hook.is_none()
            && !c.profiling
            && !c.deopting
            && bc_ref.nboxed == 0
            && c.frames.len() < c.max
        {
            if let Callable::Ir { id, stub, .. } = &*s.callable {
                if let Some(callee_arc) = s.bc.get() {
                    let vm = &*c.vm;
                    vm.inner.runtime.note_call(*id);
                    let entry = vm.inner.runtime.entry(*id);
                    let callee = callee_arc.as_ptr();
                    let callee_ref = &*callee;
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
                        c.frames.push(Frame {
                            bc: callee,
                            pc: 0,
                            base: new_base,
                            bbase: c.bbase,
                            ret_lo: call.ret_lo,
                            ret_hi: call.ret_hi,
                            back: None,
                            hot: false,
                            _allocas: None,
                        });
                        c.base = new_base;
                        let callee_ops = callee_ref.ops.as_ptr();
                        return dispatch(callee_ops, callee_r, callee_ops, callee, ctx, table);
                    }
                }
            }
        }
    }
    exec_call_slow(ip, r, ops, bc, ctx, table, call_idx)
}

#[cold]
#[inline(never)]
fn exec_ret_slow(
    r: *mut i64,
    bc: *const Bc,
    ctx: *mut ExecCtx,
    table: *const Table,
    src: u16,
    hi: u16,
) {
    let next = unsafe {
        let c = &mut *ctx;
        let done = &*bc;
        if c.frames.len() == 1 {
            let v = match done.ret {
                Some(_) => done.read(src as usize, r, &c.bregs[c.bbase..]),
                None => Value::Int(0),
            };
            c.result = Some(Ok(v));
            return;
        }
        let done_bbase = c.bbase;
        let finished = c.frames.pop().expect("running");
        let caller = c.frames.last().expect("a caller");
        let caller_bc = caller.bc;
        let caller_ops = (*caller_bc).ops.as_ptr();
        let caller_ip = caller_ops.add(caller.pc);
        c.base = caller.base;
        c.bbase = caller.bbase;
        let caller_r = c.regs.as_mut_ptr().add(c.base);
        if finished.ret_lo != NONE16 {
            if likely(done.scalar_ret) {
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
                    Some(Ty::Simd128(_)) => {
                        std::ptr::copy_nonoverlapping(
                            r.add(hi as usize),
                            caller_r.add(finished.ret_hi as usize),
                            2,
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
        if unlikely(finished.bbase < c.bregs.len()) {
            c.bregs.truncate(finished.bbase);
        }
        drop(finished);
        (caller_ip, caller_r, caller_ops, caller_bc)
    };
    dispatch(next.0, next.1, next.2, next.3, ctx, table)
}

fn op_ret(ip: *const Op, r: *mut i64, _ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::Ret { src, hi } = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    unsafe {
        let c = &mut *ctx;
        let done = &*bc;
        let len = c.frames.0.len();
        if len > 1 && done.scalar_ret && c.bregs.is_empty() {
            let finished = c.frames.0.get_unchecked(len - 1);
            if finished.back.is_none() && finished._allocas.is_none() {
                let ret_lo = finished.ret_lo;
                // SAFETY: both Drop fields (`back` and `_allocas`) are `None`, so shrinking
                // `len` leaks nothing and avoids any `Drop` glue that would block TCO.
                c.frames.0.set_len(len - 1);
                let caller = c.frames.0.get_unchecked(len - 2);
                let caller_bc = caller.bc;
                let caller_ops = (*caller_bc).ops.as_ptr();
                let caller_ip = caller_ops.add(caller.pc);
                c.base = caller.base;
                c.bbase = caller.bbase;
                let caller_r = c.regs.as_mut_ptr().add(c.base);
                if ret_lo != NONE16 {
                    set_word(caller_r, ret_lo as usize, word_at(r, src as usize));
                }
                return dispatch(caller_ip, caller_r, caller_ops, caller_bc, ctx, table);
            }
        }
    }
    exec_ret_slow(r, bc, ctx, table, src, hi)
}

#[cold]
#[inline(never)]
fn exec_extra_slow(
    ip: *const Op,
    r: *mut i64,
    ops: *const Op,
    bc: *const Bc,
    ctx: *mut ExecCtx,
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
            c.checking,
        ) {
            fail_at(ctx, ip, ops, e);
            return false;
        }
        true
    }
}

fn op_extra(ip: *const Op, r: *mut i64, ops: *const Op, bc: *const Bc, ctx: *mut ExecCtx, table: *const Table) {
    let Op::Extra(idx) = (unsafe { *ip }) else {
        unsafe { std::hint::unreachable_unchecked() }
    };
    if !exec_extra_slow(ip, r, ops, bc, ctx, idx) {
        return;
    }
    dispatch(unsafe { ip.add(1) }, r, ops, bc, ctx, table)
}

impl Vm {
    pub(super) fn exec_bc_threaded(&self, top: &Arc<Bc>, args: &[Value]) -> Result<Value, String> {
        let checking = self.inner.heap.checking();
        let osr = self.inner.osr.read().expect("not poisoned").clone();
        let has_osr = osr.is_some();
        let deopting = self
            .inner
            .deopting
            .load(std::sync::atomic::Ordering::Relaxed);
        if !checking && !has_osr && !deopting {
            #[cfg(all(
                unix,
                any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "riscv64")
            ))]
            if let Some(res) = self.try_exec_bc_jit(top, args) {
                return res;
            }
            return self.exec_bc_direct_threaded(top, args);
        }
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
        let _checked = checking.then(|| heap::enter_check(self.inner.heap.tracker()));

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
        let ops: *const Op = unsafe { (*bc).ops.as_ptr() };
        let r: *mut i64 = regs.as_mut_ptr();

        let mut ctx = ExecCtx {
            vm: self as *const Vm,
            max,
            osr,
            has_osr,
            call_hook,
            deopting,
            profiling,
            arg_hook,
            checking,
            slow_edge: has_osr || deopting,
            regs,
            bregs,
            base: 0,
            bbase: 0,
            frames,
            result: None,
        };

        let table: *const Table = if checking || has_osr || deopting {
            &HANDLERS_CHECKED
        } else {
            &HANDLERS_FAST
        };
        dispatch(ops, r, ops, bc, &mut ctx as *mut ExecCtx, table);
        ctx.result.expect("bytecode execution terminated without result")
    }
}
