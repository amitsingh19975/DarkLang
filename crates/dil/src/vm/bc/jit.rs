//! Architecture-independent baseline template JIT for [`Bc`] backed by `dark-lang-jit-asm`.
//!
//! Lowers qualifying scalar [`Bc`] functions in a single linear pass through
//! [`dark_lang_jit_asm::MacroAsm`] into native machine code for the active host ISA
//! (`aarch64`, `x86_64`, or `riscv64` on Unix). Functions with unsupported [`ExtraOp`]s or
//! non-self calls return `None` and fall back seamlessly to [`super::direct_threaded`].

use std::sync::Arc;

use dark_lang_jit_asm::{
    Cond, EdgeMoves, ExecMem, FCond, GiveUp, HostBackend, MacroAsm, ShiftDiv, as_entry, safe_stack_depth,
};

use super::{
    Bc, Callable, ExtraOp, NONE16, Op, Ty, Value, Vm,
    code::{Bin, Dv, FBin, FPred, Mem, Pred, Sh},
    Frame, Stopped, heap,
};
use crate::vm::RuntimeFn;
use crate::parser::ir::types::FloatKind;

extern "C" fn jit_bump_alloc(bytes: usize) -> usize {
    crate::vm::bump_alloc(bytes)
}

thread_local! {
    /// The compiled frames that have given up, the innermost first: the function, the op it stopped at, its registers.
    static GIVEN_UP: std::cell::RefCell<Vec<(*const Bc, usize, *mut i64)>> = const { std::cell::RefCell::new(Vec::new()) };
    /// What a host call of a compiled frame that gave up failed with: the call is not made again.
    static HOST_FAILED: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

/// Called by compiled code as each frame gives up (see [`GiveUp`]).
extern "C" fn jit_gave_up(bc: usize, op: usize, regs: *mut i64) {
    GIVEN_UP.with(|g| g.borrow_mut().push((bc as *const Bc, op, regs)));
}

/// Notes why a host call failed, and makes its caller give up.
fn host_failed(error: String, bail: *mut u8) {
    HOST_FAILED.with(|h| *h.borrow_mut() = Some(error));
    // SAFETY: `bail` is the flag of the running compiled code
    unsafe { *bail = 1 };
}

thread_local! {
    /// What releases the stack of each compiled call that is running and takes stack memory.
    static JIT_FRAMES: std::cell::RefCell<Vec<crate::vm::Frame>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Around a compiled call of a function that takes stack memory: it is released when the call returns, as in the interpreter.
extern "C" fn jit_frame_enter() {
    JIT_FRAMES.with(|f| f.borrow_mut().push(crate::vm::Frame::enter()));
}

extern "C" fn jit_frame_leave() {
    let frame = JIT_FRAMES.with(|f| f.borrow_mut().pop());
    drop(frame);
}

extern "C" fn jit_ftoi_checked(f_bits: i64, meta: i64, bail: *mut u8) -> i64 {
    let signed = (meta & 1) != 0;
    let bits = ((meta >> 1) as u32).clamp(1, 64);
    let f = f64::from_bits(f_bits as u64);
    if !f.is_finite() {
        unsafe { *bail = 1; }
        return 0;
    }
    let t = f.trunc();
    let in_range = if signed {
        let min = -(1i128 << (bits - 1)) as f64;
        let max_excl = (1u128 << (bits - 1)) as f64;
        t >= min && t < max_excl
    } else {
        let max_excl = (1u128 << bits) as f64;
        t >= 0.0 && t < max_excl
    };
    if !in_range {
        unsafe { *bail = 1; }
        return 0;
    }
    let raw = if signed { t as i64 } else { (t as u64) as i64 };
    if bits < 64 {
        raw & ((1u64 << bits) - 1) as i64
    } else {
        raw
    }
}

extern "C" fn jit_call_boxed_host(
    bc_ptr: i64,
    call_idx: i64,
    regs_ptr: i64,
    bail: *mut u8,
) -> i64 {
    unsafe {
        let bc = &*(bc_ptr as *const Bc);
        let r = regs_ptr as *mut i64;
        let call = bc.calls[call_idx as usize];
        let s = &bc.sites[call.site as usize];
        let Callable::Host(host_fn) = &*s.callable else {
            *bail = 1;
            return 0;
        };
        let args_slice = &bc.call_args
            [call.args_start as usize..call.args_start as usize + call.args_len as usize];
        let empty_bregs: [Value; 0] = [];
        let values: smallvec::SmallVec<[Value; 4]> = args_slice
            .iter()
            .map(|&(lo, _)| bc.read(lo as usize, r, &empty_bregs))
            .collect();
        heap::with_current_heap(|h| {
            if h.checking() {
                for v in &values {
                    if let Value::Int(address) = v {
                        h.escape_containing(*address as u64 as usize);
                    }
                }
            }
        });
        match host_fn(&values) {
            Ok(v) => {
                let mut empty_bregs_mut: [Value; 0] = [];
                if call.ret_lo != NONE16
                    && !bc.write(call.ret_lo as usize, v, r, &mut empty_bregs_mut)
                {
                    host_failed("a result of another kind than its type".into(), bail);
                }
                0
            }
            Err(e) => {
                host_failed(e, bail);
                0
            }
        }
    }
}

fn map_pred(p: Pred) -> Cond {
    match p {
        Pred::Eq => Cond::Eq,
        Pred::Ne => Cond::Ne,
        Pred::Slt => Cond::Slt,
        Pred::Sle => Cond::Sle,
        Pred::Sgt => Cond::Sgt,
        Pred::Sge => Cond::Sge,
        Pred::Ult => Cond::Ult,
        Pred::Ule => Cond::Ule,
        Pred::Ugt => Cond::Ugt,
        Pred::Uge => Cond::Uge,
    }
}

fn map_fpred(p: FPred) -> FCond {
    match p {
        FPred::False => FCond::False,
        FPred::True => FCond::True,
        FPred::Ord => FCond::Ord,
        FPred::Uno => FCond::Uno,
        FPred::Cmp(0, false) => FCond::Oeq,
        FPred::Cmp(1, false) => FCond::Ogt,
        FPred::Cmp(2, false) => FCond::Oge,
        FPred::Cmp(3, false) => FCond::Olt,
        FPred::Cmp(4, false) => FCond::Ole,
        FPred::Cmp(5, false) => FCond::One,
        FPred::Cmp(0, true) => FCond::Ueq,
        FPred::Cmp(1, true) => FCond::Ugt,
        FPred::Cmp(2, true) => FCond::Uge,
        FPred::Cmp(3, true) => FCond::Ult,
        FPred::Cmp(4, true) => FCond::Ule,
        FPred::Cmp(5, true) => FCond::Une,
        FPred::Cmp(_, _) => FCond::False,
    }
}

fn emit_load_mem<B: MacroAsm>(b: &mut B, dst: u16, addr: u16, mem: Mem, scratch: u16) -> Option<()> {
    match mem {
        Mem::Int(1) => b.load8(dst, addr),
        Mem::Int(2) => b.load16(dst, addr),
        Mem::Int(4) => b.load32(dst, addr),
        Mem::Int(8) | Mem::F64 => b.load64(dst, addr),
        Mem::F32 => {
            b.load32(scratch, addr);
            b.f32_bits_to_f64(dst, scratch);
        }
        _ => return None,
    }
    Some(())
}

fn emit_store_mem<B: MacroAsm>(b: &mut B, val: u16, addr: u16, mem: Mem, scratch: u16) -> Option<()> {
    match mem {
        Mem::Int(1) => b.store8(val, addr),
        Mem::Int(2) => b.store16(val, addr),
        Mem::Int(4) => b.store32(val, addr),
        Mem::Int(8) | Mem::F64 => b.store64(val, addr),
        Mem::F32 => {
            b.f64_to_f32_bits(scratch, val);
            b.store32(scratch, addr);
        }
        _ => return None,
    }
    Some(())
}

fn expand_param_slots(bc: &Bc) -> Option<Vec<u16>> {
    let mut out = Vec::with_capacity(bc.params.len());
    for p in &bc.params {
        match p.ty {
            Ty::Int | Ty::Float => out.push(p.lo),
            Ty::Agg(n) => {
                let leaves = bc.aggs[n as usize].leaves();
                for k in 0..leaves {
                    out.push(p.hi.checked_add(k as u16)?);
                }
            }
            Ty::Simd(k) => {
                for w in 0..k.words() {
                    out.push(p.hi.checked_add(w as u16)?);
                }
            }
            _ => return None,
        }
    }
    Some(out)
}

fn expand_call_args(bc: &Bc, slice: &[(u16, u16)]) -> Option<Vec<u16>> {
    let mut out = Vec::with_capacity(slice.len());
    for &(lo, hi) in slice {
        match bc.ty[lo as usize] {
            Ty::Int | Ty::Float => out.push(lo),
            Ty::Agg(n) => {
                let leaves = bc.aggs[n as usize].leaves();
                for k in 0..leaves {
                    out.push(hi.checked_add(k as u16)?);
                }
            }
            Ty::Simd(k) => {
                for w in 0..k.words() {
                    out.push(hi.checked_add(w as u16)?);
                }
            }
            _ => return None,
        }
    }
    Some(out)
}

fn multi_ret_leaves(bc: &Bc) -> Option<usize> {
    match bc.ret {
        Some(Ty::Agg(n)) => Some(bc.aggs[n as usize].leaves()),
        Some(Ty::Simd(k)) => Some(k.words()),
        _ => None,
    }
}

fn bit_mask(bits: u32) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

fn map_dv(d: Dv) -> ShiftDiv {
    match d {
        Dv::SDiv => ShiftDiv::SDiv,
        Dv::SRem => ShiftDiv::SRem,
        Dv::UDiv => ShiftDiv::UDiv,
        Dv::URem => ShiftDiv::URem,
    }
}

fn edge_moves<'a>(bc: &'a Bc, edge_idx: u32) -> Option<EdgeMoves<'a>> {
    let e = *bc.edges.get(edge_idx as usize)?;
    if e.bmoves_len != 0 {
        return None;
    }
    let ms = e.moves_start as usize;
    let mlen = e.moves_len as usize;
    Some(EdgeMoves {
        moves: &bc.moves[ms..ms + mlen],
        parallel: e.parallel,
        target_op: e.pc as usize,
    })
}

/// Compiles `bc` into native machine code using any [`MacroAsm`] backend `B`.
/// Whether `bc`'s compiled code never gives up: it calls nothing and checks nothing. (Only a call of such a function may
/// be a tail call, which leaves no frame of the caller to go on in.)
fn never_gives_up(bc: &Bc) -> bool {
    bc.calls.is_empty()
        && !bc.extra.iter().any(|e| {
            matches!(
                e,
                ExtraOp::Assert { .. }
                    | ExtraOp::Panic { .. }
                    | ExtraOp::DivDyn { .. }
                    | ExtraOp::ShiftDyn { .. }
                    | ExtraOp::FToI { .. }
                    | ExtraOp::Alloca { .. }
                    | ExtraOp::SimdExtractDyn { .. }
                    | ExtraOp::SimdInsertDyn { .. }
            )
        })
}

/// The slots above its own that compiled code works in.
const SCRATCH: usize = 4;

pub(super) fn compile_with<B: MacroAsm>(vm: &Vm, bc: &Bc) -> Option<ExecMem> {
    thread_local! {
        static COMPILING: std::cell::RefCell<Vec<*const Bc>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let this = std::ptr::from_ref(bc);
    if COMPILING.with(|c| c.borrow().contains(&this)) {
        return None;
    }
    COMPILING.with(|c| c.borrow_mut().push(this));
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            COMPILING.with(|c| {
                c.borrow_mut().pop();
            });
        }
    }
    let _guard = Guard;

    if bc.nboxed != 0 {
        return None;
    }
    if !matches!(bc.ret, None | Some(Ty::Int | Ty::Float | Ty::Agg(_) | Ty::Simd(_))) {
        return None;
    }
    let param_slots = expand_param_slots(bc)?;

    let is_leaf = bc.calls.is_empty()
        && !bc.extra.iter().any(|e| {
            matches!(
                e,
                ExtraOp::Runtime { .. }
                    | ExtraOp::MemOp { .. }
                    | ExtraOp::MathUnary { .. }
                    | ExtraOp::MathBinary { .. }
                    | ExtraOp::MathInt { .. }
                    | ExtraOp::FToI { .. }
            )
        });
    let scratch0 = u16::try_from(bc.slots).ok()?;
    let scratch1 = u16::try_from(bc.slots + 1).ok()?;
    let scratch2 = u16::try_from(bc.slots + 2).ok()?;
    let scratch3 = u16::try_from(bc.slots + 3).ok()?;
    let frame_slots = bc.slots + SCRATCH;
    let mut b = B::new(bc.ops.len(), is_leaf);
    let float_slots: Vec<u16> = bc
        .ty
        .iter()
        .enumerate()
        .filter_map(|(i, ty)| (*ty == Ty::Float).then_some(i as u16))
        .collect();
    b.set_float_slots(&float_slots, bc.slots);
    b.set_give_up(GiveUp { hook: jit_gave_up, context: bc as *const Bc as usize, slots: bc.slots });
    b.emit_prologue(&param_slots);

    for (idx, op) in bc.ops.iter().enumerate() {
        b.bind_op(idx);
        match *op {
            Op::Const { d, v } => b.const_i64(d, v),
            Op::Add64 { d, a, b: rhs } => b.add64(d, a, rhs),
            Op::Sub64 { d, a, b: rhs } => b.sub64(d, a, rhs),
            Op::Mul64 { d, a, b: rhs } => b.mul64(d, a, rhs),
            Op::Add64Imm { d, a, imm } => b.add64_imm(d, a, imm as i64),
            Op::Sub64Imm { d, a, imm } => b.sub64_imm(d, a, imm as i64),
            Op::Mul64Imm { d, a, imm } => b.mul64_imm(d, a, imm as i64),
            Op::DivPow2 { op, d, a, shift } => b.div_pow2(map_dv(op), d, a, shift),
            Op::And { d, a, b: rhs } => b.and64(d, a, rhs),
            Op::Or { d, a, b: rhs } => b.or64(d, a, rhs),
            Op::Xor { d, a, b: rhs } => b.xor64(d, a, rhs),
            Op::Cmp64 { pred, d, a, b: rhs } => b.cmp64(map_pred(pred), d, a, rhs),
            Op::FAdd64 { d, a, b: rhs } => b.fadd64(d, a, rhs),
            Op::FSub64 { d, a, b: rhs } => b.fsub64(d, a, rhs),
            Op::FMul64 { d, a, b: rhs } => b.fmul64(d, a, rhs),
            Op::FDiv64 { d, a, b: rhs } => b.fdiv64(d, a, rhs),
            Op::FMulAdd64 { d, a, b: rhs, c } => b.fmul_add64(d, a, rhs, c),
            Op::Select { d, c, a, b: rhs } => b.select64(d, c, a, rhs),
            Op::Offset { d, base, count, step } => b.offset(d, base, count, step as i64),
            Op::Copy1 { d, s } => b.copy1(d, s),
            Op::Load8 { d, addr } => b.load8(d, addr),
            Op::Load64 { d, addr } => b.load64(d, addr),
            Op::LoadIdx1 { d, base, idx: i } => b.load_idx1(d, base, i),
            Op::LoadIdx8 { d, base, idx: i } => b.load_idx8(d, base, i),
            Op::Store8 { v, addr } => b.store8(v, addr),
            Op::Store64 { v, addr } => b.store64(v, addr),
            Op::StoreIdx1 { v, base, idx: i } => b.store_idx1(v, base, i),
            Op::StoreIdx8 { v, base, idx: i } => b.store_idx8(v, base, i),
            Op::LoadAgg2 { d, addr, off1 } => b.load_agg2(d, addr, off1),
            Op::StoreAgg2 { v, addr, off1 } => b.store_agg2(v, addr, off1),
            Op::JmpFast { pc, .. } => {
                b.jmp(EdgeMoves { moves: &[], parallel: false, target_op: pc as usize }, idx)?;
            }
            Op::Jmp1 { pc, f0, t0, .. } => {
                let m = [(f0, t0)];
                b.jmp(EdgeMoves { moves: &m, parallel: false, target_op: pc as usize }, idx)?;
            }
            Op::Jmp2 { pc, f0, t0, f1, t1, .. } => {
                let m = [(f0, t0), (f1, t1)];
                b.jmp(EdgeMoves { moves: &m, parallel: true, target_op: pc as usize }, idx)?;
            }
            Op::Jmp(edge_idx) => {
                b.jmp(edge_moves(bc, edge_idx)?, idx)?;
            }
            Op::JmpIf { c, then, otherwise } => {
                b.jmp_if(c, edge_moves(bc, then)?, edge_moves(bc, otherwise)?, idx)?;
            }
            Op::Cmp64JmpIfFast { pred, a, b: rhs, then_pc, else_pc } => {
                b.cmp_jmp_fast(map_pred(pred), a, rhs, then_pc as usize, else_pc as usize, idx);
            }
            Op::CmpEqJmpIfFast { a, b: rhs, then_pc, else_pc } => {
                b.cmp_jmp_fast(Cond::Eq, a, rhs, then_pc as usize, else_pc as usize, idx);
            }
            Op::CmpNeJmpIfFast { a, b: rhs, then_pc, else_pc } => {
                b.cmp_jmp_fast(Cond::Ne, a, rhs, then_pc as usize, else_pc as usize, idx);
            }
            Op::CmpSltJmpIfFast { a, b: rhs, then_pc, else_pc } => {
                b.cmp_jmp_fast(Cond::Slt, a, rhs, then_pc as usize, else_pc as usize, idx);
            }
            Op::CmpSleJmpIfFast { a, b: rhs, then_pc, else_pc } => {
                b.cmp_jmp_fast(Cond::Sle, a, rhs, then_pc as usize, else_pc as usize, idx);
            }
            Op::CmpSgtJmpIfFast { a, b: rhs, then_pc, else_pc } => {
                b.cmp_jmp_fast(Cond::Sgt, a, rhs, then_pc as usize, else_pc as usize, idx);
            }
            Op::CmpSgeJmpIfFast { a, b: rhs, then_pc, else_pc } => {
                b.cmp_jmp_fast(Cond::Sge, a, rhs, then_pc as usize, else_pc as usize, idx);
            }
            Op::Cmp64JmpIf { pred, a, b: rhs, then, otherwise } => {
                b.cmp_jmp_edge(map_pred(pred), a, rhs, edge_moves(bc, then)?, edge_moves(bc, otherwise)?, idx)?;
            }
            Op::CmpEqJmpIf { a, b: rhs, then, otherwise } => {
                b.cmp_jmp_edge(Cond::Eq, a, rhs, edge_moves(bc, then)?, edge_moves(bc, otherwise)?, idx)?;
            }
            Op::CmpSltJmpIf { a, b: rhs, then, otherwise } => {
                b.cmp_jmp_edge(Cond::Slt, a, rhs, edge_moves(bc, then)?, edge_moves(bc, otherwise)?, idx)?;
            }
            Op::CmpSleJmpIf { a, b: rhs, then, otherwise } => {
                b.cmp_jmp_edge(Cond::Sle, a, rhs, edge_moves(bc, then)?, edge_moves(bc, otherwise)?, idx)?;
            }
            Op::CmpSgeJmpIf { a, b: rhs, then, otherwise } => {
                b.cmp_jmp_edge(Cond::Sge, a, rhs, edge_moves(bc, then)?, edge_moves(bc, otherwise)?, idx)?;
            }
            Op::Call(call_idx) => {
                let c = bc.calls[call_idx as usize];
                let s = &bc.sites[c.site as usize];
                let raw_args = &bc.call_args
                    [c.args_start as usize..c.args_start as usize + c.args_len as usize];
                let ret_slot = (c.ret_lo != NONE16).then_some(c.ret_lo);
                match &*s.callable {
                    Callable::Host(_) => {
                        let args = expand_call_args(bc, raw_args)?;
                        for &a in &args {
                            b.store_reg_mem(a as usize, a);
                        }
                        b.const_i64(scratch0, bc as *const Bc as i64);
                        b.const_i64(scratch1, call_idx as i64);
                        b.copy_regs_ptr(scratch2);
                        b.call_c(
                            jit_call_boxed_host as *const () as usize,
                            &[scratch0, scratch1, scratch2],
                            true,
                            None,
                        )?;
                        if c.ret_lo != NONE16 {
                            match bc.ty[c.ret_lo as usize] {
                                Ty::Int | Ty::Float => b.load_reg_mem(c.ret_lo, c.ret_lo as usize),
                                Ty::Agg(n) => {
                                    let leaves = bc.aggs[n as usize].leaves();
                                    for k in 0..leaves {
                                        let slot = c.ret_hi + k as u16;
                                        b.load_reg_mem(slot, slot as usize);
                                    }
                                }
                                Ty::Simd(k) => {
                                    for w in 0..k.words() {
                                        let slot = c.ret_hi + w as u16;
                                        b.load_reg_mem(slot, slot as usize);
                                    }
                                }
                                _ => return None,
                            }
                        }
                    }
                    Callable::FastHost { fast, .. } => {
                        if raw_args.len() != fast.arity()
                            || c.ret_hi != NONE16
                            || raw_args.iter().any(|&(_, hi)| hi != NONE16)
                        {
                            return None;
                        }
                        let args: Vec<u16> = raw_args.iter().map(|&(lo, _)| lo).collect();
                        b.call_c(fast.addr(), &args, true, ret_slot)?;
                    }
                    Callable::Ir { unit, op: callee_op, .. } => {
                        let args = expand_call_args(bc, raw_args)?;
                        // (an op is one of its module: the same number in another one is another function)
                        if *callee_op == bc.func && Arc::ptr_eq(unit, &bc.unit) {
                            if args.len() != param_slots.len() {
                                return None;
                            }
                            if bc.uses_stack {
                                b.call_c(jit_frame_enter as *const () as usize, &[], false, None)?;
                            }
                            if let Some(leaves) = multi_ret_leaves(bc) {
                                b.call_self(frame_slots, &args, &param_slots, None)?;
                                if c.ret_hi != NONE16 {
                                    for k in 0..leaves {
                                        b.load_reg_mem(c.ret_hi + k as u16, frame_slots + k);
                                    }
                                }
                            } else {
                                if c.ret_hi != NONE16 {
                                    return None;
                                }
                                b.call_self(frame_slots, &args, &param_slots, ret_slot)?;
                            }
                            if bc.uses_stack {
                                b.call_c(jit_frame_leave as *const () as usize, &[], false, None)?;
                            }
                        } else {
                            let callee_bc = match s.bc.get() {
                                Some(cb) => cb.upgrade()?,
                                None => {
                                    let cb = vm.bc_for(&s.callable)?;
                                    let _ = s.bc.set(Arc::downgrade(&cb));
                                    cb
                                }
                            };
                            if COMPILING.with(|c| c.borrow().contains(&Arc::as_ptr(&callee_bc))) {
                                return None;
                            }
                            let callee_code = callee_bc
                                .jit
                                .get_or_init(|| compile_with::<HostBackend>(vm, &callee_bc))
                                .as_ref()?;
                            let callee_params = expand_param_slots(&callee_bc)?;
                            if args.len() != callee_params.len() {
                                return None;
                            }
                            let callee_frame = callee_bc.slots + SCRATCH;
                            if callee_bc.jit_uses_heap.load(std::sync::atomic::Ordering::Relaxed) {
                                bc.jit_uses_heap.store(true, std::sync::atomic::Ordering::Relaxed);
                            }
                            // (not a tail call, which is only made where neither takes stack memory)
                            if callee_bc.uses_stack {
                                b.call_c(jit_frame_enter as *const () as usize, &[], false, None)?;
                            }
                            if let Some(leaves) = multi_ret_leaves(&callee_bc) {
                                b.call_native(
                                    frame_slots,
                                    callee_frame,
                                    callee_code.as_ptr() as usize,
                                    &args,
                                    &callee_params,
                                    None,
                                )?;
                                if c.ret_hi != NONE16 {
                                    for k in 0..leaves {
                                        b.load_reg_mem(c.ret_hi + k as u16, frame_slots + k);
                                    }
                                }
                            } else {
                                if c.ret_hi != NONE16 {
                                    return None;
                                }
                                let is_tail = !bc.uses_stack
                                    && !callee_bc.uses_stack
                                    && never_gives_up(&callee_bc)
                                    && multi_ret_leaves(bc).is_none()
                                    && matches!(
                                        bc.ops.get(idx + 1),
                                        Some(Op::Ret { src, .. })
                                            if (bc.ret.is_none() && c.ret_lo == NONE16)
                                                || (bc.ret.is_some()
                                                    && c.ret_lo != NONE16
                                                    && *src == c.ret_lo)
                                    );
                                if is_tail && args.len() <= 6 {
                                    b.tail_call_native(
                                        callee_frame,
                                        callee_code.as_ptr() as usize,
                                        &args,
                                        &callee_params,
                                    )?;
                                } else {
                                    b.call_native(
                                        frame_slots,
                                        callee_frame,
                                        callee_code.as_ptr() as usize,
                                        &args,
                                        &callee_params,
                                        ret_slot,
                                    )?;
                                }
                            }
                            if callee_bc.uses_stack {
                                b.call_c(jit_frame_leave as *const () as usize, &[], false, None)?;
                            }
                        }
                    }
                    _ => return None,
                }
            }
            Op::Ret { src, hi } => {
                if let Some(leaves) = multi_ret_leaves(bc) {
                    for k in 0..leaves {
                        b.store_reg_mem(k, hi + k as u16);
                    }
                    b.ret(None);
                } else {
                    b.ret(bc.ret.map(|_| src));
                }
            }
            Op::Extra(eidx) => match bc.extra[eidx as usize] {
                ExtraOp::BinN { op, d, a, b: rhs, bits } if (1..=64).contains(&bits) => {
                    match op {
                        Bin::Add => b.add64(d, a, rhs),
                        Bin::Sub => b.sub64(d, a, rhs),
                        Bin::Mul => b.mul64(d, a, rhs),
                        Bin::And => b.and64(d, a, rhs),
                        Bin::Or => b.or64(d, a, rhs),
                        Bin::Xor => b.xor64(d, a, rhs),
                    }
                    if bits < 64 {
                        b.const_i64(scratch0, bit_mask(bits) as i64);
                        b.and64(d, d, scratch0);
                    }
                }
                ExtraOp::CmpN { pred, d, a, b: rhs, bits } if (1..=64).contains(&bits) => {
                    if bits == 64 {
                        b.cmp64(map_pred(pred), d, a, rhs);
                    } else if matches!(pred, Pred::Slt | Pred::Sle | Pred::Sgt | Pred::Sge) {
                        b.sext64(scratch0, a, bits as u8);
                        b.sext64(scratch1, rhs, bits as u8);
                        b.cmp64(map_pred(pred), d, scratch0, scratch1);
                    } else {
                        b.const_i64(scratch1, bit_mask(bits) as i64);
                        b.and64(scratch0, a, scratch1);
                        b.and64(scratch1, rhs, scratch1);
                        b.cmp64(map_pred(pred), d, scratch0, scratch1);
                    }
                }
                ExtraOp::FCmp { pred, d, a, b: rhs } => {
                    b.fcmp64(map_fpred(pred), d, a, rhs);
                }
                ExtraOp::Float32 { op, d, a, b: rhs } => {
                    match op {
                        FBin::Add => b.fadd64(d, a, rhs),
                        FBin::Sub => b.fsub64(d, a, rhs),
                        FBin::Mul => b.fmul64(d, a, rhs),
                        FBin::Div => b.fdiv64(d, a, rhs),
                    }
                    b.f64_to_f32_bits(scratch0, d);
                    b.f32_bits_to_f64(d, scratch0);
                }
                ExtraOp::Cast { signed, from, to, d, s }
                    if (1..=64).contains(&from) && (1..=64).contains(&to) =>
                {
                    if signed && to > from {
                        b.sext64(d, s, from as u8);
                        if to < 64 {
                            b.const_i64(scratch0, bit_mask(to) as i64);
                            b.and64(d, d, scratch0);
                        }
                    } else {
                        let keep = from.min(to);
                        if keep >= 64 {
                            b.copy1(d, s);
                        } else {
                            b.const_i64(scratch0, bit_mask(keep) as i64);
                            b.and64(d, s, scratch0);
                        }
                    }
                }
                ExtraOp::Load { d, addr, mem } => {
                    emit_load_mem(&mut b, d, addr, mem, scratch0)?;
                }
                ExtraOp::Store { v, addr, mem } => {
                    emit_store_mem(&mut b, v, addr, mem, scratch0)?;
                }
                ExtraOp::Copy { d, s, n } => {
                    for k in 0..n {
                        b.copy1(d + k, s + k);
                    }
                }
                ExtraOp::OffsetWide { d, base, count, step } => {
                    b.offset(d, base, count, step);
                }
                ExtraOp::LoadAgg { addr, d, ref items, .. } => {
                    for (k, &(off, mem)) in items.iter().enumerate() {
                        let ptr = if off == 0 {
                            addr
                        } else {
                            b.add64_imm(scratch1, addr, off as i64);
                            scratch1
                        };
                        emit_load_mem(&mut b, d + k as u16, ptr, mem, scratch0)?;
                    }
                }
                ExtraOp::StoreAgg { v, addr, ref items, .. } => {
                    for (k, &(off, mem)) in items.iter().enumerate() {
                        let ptr = if off == 0 {
                            addr
                        } else {
                            b.add64_imm(scratch1, addr, off as i64);
                            scratch1
                        };
                        emit_store_mem(&mut b, v + k as u16, ptr, mem, scratch0)?;
                    }
                }
                ExtraOp::Assert { cond, .. } => {
                    b.bail_if_zero(cond);
                }
                ExtraOp::ShiftDyn { op, d, a, b: shift_reg, bits }
                    if (1..=64).contains(&bits) =>
                {
                    let by_slot = if bits < 64 {
                        b.const_i64(scratch0, bit_mask(bits) as i64);
                        b.and64(scratch1, shift_reg, scratch0);
                        scratch1
                    } else {
                        shift_reg
                    };
                    b.const_i64(scratch0, bits as i64);
                    b.cmp64(Cond::Ult, scratch2, by_slot, scratch0);
                    b.bail_if_zero(scratch2);
                    match op {
                        Sh::Left => {
                            b.shl64(d, a, by_slot);
                            if bits < 64 {
                                b.const_i64(scratch0, bit_mask(bits) as i64);
                                b.and64(d, d, scratch0);
                            }
                        }
                        Sh::RightLogical => {
                            let src = if bits < 64 {
                                b.const_i64(scratch0, bit_mask(bits) as i64);
                                b.and64(scratch0, a, scratch0);
                                scratch0
                            } else {
                                a
                            };
                            b.lshr64(d, src, by_slot);
                        }
                        Sh::RightArith => {
                            let src = if bits < 64 {
                                b.sext64(scratch0, a, bits as u8);
                                scratch0
                            } else {
                                a
                            };
                            b.ashr64(d, src, by_slot);
                            if bits < 64 {
                                b.const_i64(scratch0, bit_mask(bits) as i64);
                                b.and64(d, d, scratch0);
                            }
                        }
                    }
                }
                ExtraOp::AddUiExt { d_val, d_ovf, a, b: rhs, bits }
                    if (1..=64).contains(&bits) =>
                {
                    if bits == 64 {
                        b.add64(scratch0, a, rhs);
                        b.cmp64(Cond::Ult, d_ovf, scratch0, a);
                        b.copy1(d_val, scratch0);
                    } else {
                        b.const_i64(scratch1, bit_mask(bits) as i64);
                        b.and64(scratch0, a, scratch1);
                        b.and64(scratch2, rhs, scratch1);
                        b.add64(scratch0, scratch0, scratch2);
                        b.cmp64(Cond::Ugt, d_ovf, scratch0, scratch1);
                        b.and64(d_val, scratch0, scratch1);
                    }
                }
                ExtraOp::MulSiExt { d_lo, d_hi, a, b: rhs, bits }
                    if bits == 64 || (1..=32).contains(&bits) =>
                {
                    if bits == 64 {
                        b.mul64(scratch0, a, rhs);
                        b.smulh64(d_hi, a, rhs);
                        b.copy1(d_lo, scratch0);
                    } else {
                        b.sext64(scratch0, a, bits as u8);
                        b.sext64(scratch1, rhs, bits as u8);
                        b.mul64(scratch0, scratch0, scratch1);
                        b.const_i64(scratch1, bit_mask(bits) as i64);
                        b.and64(d_lo, scratch0, scratch1);
                        b.ashr64_imm(scratch0, scratch0, bits as u8);
                        b.and64(d_hi, scratch0, scratch1);
                    }
                }
                ExtraOp::MulUiExt { d_lo, d_hi, a, b: rhs, bits }
                    if bits == 64 || (1..=32).contains(&bits) =>
                {
                    if bits == 64 {
                        b.mul64(scratch0, a, rhs);
                        b.umulh64(d_hi, a, rhs);
                        b.copy1(d_lo, scratch0);
                    } else {
                        b.const_i64(scratch1, bit_mask(bits) as i64);
                        b.and64(scratch0, a, scratch1);
                        b.and64(scratch2, rhs, scratch1);
                        b.mul64(scratch0, scratch0, scratch2);
                        b.and64(d_lo, scratch0, scratch1);
                        b.lshr64_imm(scratch0, scratch0, bits as u8);
                        b.and64(d_hi, scratch0, scratch1);
                    }
                }
                ExtraOp::Shift { op, d, a, by, bits }
                    if (1..=64).contains(&bits) && by < bits =>
                {
                    let by8 = by as u8;
                    match op {
                        Sh::Left => {
                            b.shl64_imm(d, a, by8);
                            if bits < 64 {
                                b.const_i64(scratch0, bit_mask(bits) as i64);
                                b.and64(d, d, scratch0);
                            }
                        }
                        Sh::RightLogical => {
                            let src = if bits < 64 {
                                b.const_i64(scratch0, bit_mask(bits) as i64);
                                b.and64(scratch0, a, scratch0);
                                scratch0
                            } else {
                                a
                            };
                            b.lshr64_imm(d, src, by8);
                        }
                        Sh::RightArith => {
                            let src = if bits < 64 {
                                b.sext64(scratch0, a, bits as u8);
                                scratch0
                            } else {
                                a
                            };
                            b.ashr64_imm(d, src, by8);
                            if bits < 64 {
                                b.const_i64(scratch0, bit_mask(bits) as i64);
                                b.and64(d, d, scratch0);
                            }
                        }
                    }
                }
                ExtraOp::Div { op, d, a, y, bits }
                    if (1..=64).contains(&bits)
                        && y != 0
                        && !(bits == 64 && matches!(op, Dv::SDiv | Dv::SRem) && y == -1) =>
                {
                    let signed = matches!(op, Dv::SDiv | Dv::SRem);
                    let src = if bits < 64 {
                        if signed {
                            b.sext64(scratch0, a, bits as u8);
                        } else {
                            b.const_i64(scratch0, bit_mask(bits) as i64);
                            b.and64(scratch0, a, scratch0);
                        }
                        scratch0
                    } else {
                        a
                    };
                    // (the divisor is extended as the dividend is: it is kept as its bits)
                    let y = match bits {
                        64 => y,
                        _ if signed => (y << (64 - bits)) >> (64 - bits),
                        _ => y & bit_mask(bits) as i64,
                    };
                    b.const_i64(scratch1, y);
                    b.div64(map_dv(op), d, src, scratch1);
                    if bits < 64 {
                        b.const_i64(scratch0, bit_mask(bits) as i64);
                        b.and64(d, d, scratch0);
                    }
                }
                ExtraOp::FRound { d, s, kind: FloatKind::F32 } => {
                    b.f64_to_f32_bits(scratch0, s);
                    b.f32_bits_to_f64(d, scratch0);
                }
                ExtraOp::IToF { signed, d, s, bits, kind }
                    if (1..=64).contains(&bits)
                        && matches!(kind, FloatKind::F32 | FloatKind::F64) =>
                {
                    let src = if bits < 64 {
                        if signed {
                            b.sext64(scratch0, s, bits as u8);
                        } else {
                            b.const_i64(scratch0, bit_mask(bits) as i64);
                            b.and64(scratch0, s, scratch0);
                        }
                        scratch0
                    } else {
                        s
                    };
                    b.itof64(signed, d, src);
                    if kind == FloatKind::F32 {
                        b.f64_to_f32_bits(scratch0, d);
                        b.f32_bits_to_f64(d, scratch0);
                    }
                }
                ExtraOp::Runtime { which, ref args, ret } => {
                    if !matches!(which, RuntimeFn::Memcpy) {
                        bc.jit_uses_heap.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                    let addr = match which {
                        RuntimeFn::Malloc => heap::native_malloc as *const () as usize,
                        RuntimeFn::Calloc => heap::native_calloc as *const () as usize,
                        RuntimeFn::AlignedAlloc => heap::native_aligned_alloc as *const () as usize,
                        RuntimeFn::Realloc => heap::native_realloc as *const () as usize,
                        RuntimeFn::Free => heap::native_free as *const () as usize,
                        RuntimeFn::PosixMemalign => heap::native_posix_memalign as *const () as usize,
                        RuntimeFn::Memcpy => heap::native_memcpy as *const () as usize,
                        _ => return None,
                    };
                    let ret_slot = (ret != NONE16).then_some(ret);
                    b.call_c(addr, args, false, ret_slot)?;
                }
                ExtraOp::WConst { d: (d_lo, d_hi), v } => {
                    b.const_i64(d_lo, v as u64 as i64);
                    b.const_i64(d_hi, (v >> 64) as u64 as i64);
                }
                ExtraOp::WBin { op, d: (d_lo, d_hi), a: (a_lo, a_hi), b: (b_lo, b_hi), bits }
                    if bits > 64 && bits <= 128 =>
                {
                    let hi_bits = bits - 64;
                    match op {
                        Bin::Add => {
                            b.add64(scratch1, a_lo, b_lo);
                            b.cmp64(Cond::Ult, scratch0, scratch1, a_lo);
                            b.copy1(d_lo, scratch1);
                            b.add64(d_hi, a_hi, b_hi);
                            b.add64(d_hi, d_hi, scratch0);
                        }
                        Bin::Sub => {
                            b.cmp64(Cond::Ult, scratch0, a_lo, b_lo);
                            b.sub64(d_lo, a_lo, b_lo);
                            b.sub64(d_hi, a_hi, b_hi);
                            b.sub64(d_hi, d_hi, scratch0);
                        }
                        Bin::And => {
                            b.and64(d_lo, a_lo, b_lo);
                            b.and64(d_hi, a_hi, b_hi);
                        }
                        Bin::Or => {
                            b.or64(d_lo, a_lo, b_lo);
                            b.or64(d_hi, a_hi, b_hi);
                        }
                        Bin::Xor => {
                            b.xor64(d_lo, a_lo, b_lo);
                            b.xor64(d_hi, a_hi, b_hi);
                        }
                        Bin::Mul => return None,
                    }
                    if hi_bits < 64 {
                        b.const_i64(scratch0, bit_mask(hi_bits) as i64);
                        b.and64(d_hi, d_hi, scratch0);
                    }
                }
                ExtraOp::WCmp { pred: pred @ (Pred::Eq | Pred::Ne), d, a: (a_lo, a_hi), b: (b_lo, b_hi), bits }
                    if bits > 64 && bits <= 128 =>
                {
                    let hi_bits = bits - 64;
                    b.xor64(scratch0, a_lo, b_lo);
                    b.xor64(scratch1, a_hi, b_hi);
                    if hi_bits < 64 {
                        b.const_i64(d, bit_mask(hi_bits) as i64);
                        b.and64(scratch1, scratch1, d);
                    }
                    b.or64(scratch0, scratch0, scratch1);
                    b.const_i64(scratch1, 0);
                    b.cmp64(if matches!(pred, Pred::Eq) { Cond::Eq } else { Cond::Ne }, d, scratch0, scratch1);
                }
                ExtraOp::WCast { signed, d: (d_lo, d_hi), s: (s_lo, _), from, to }
                    if (1..=64).contains(&from) && to > 64 && to <= 128 =>
                {
                    let hi_bits = to - 64;
                    if signed {
                        if from < 64 {
                            b.sext64(d_lo, s_lo, from as u8);
                        } else {
                            b.copy1(d_lo, s_lo);
                        }
                        b.ashr64_imm(d_hi, d_lo, 63);
                        if hi_bits < 64 {
                            b.const_i64(scratch0, bit_mask(hi_bits) as i64);
                            b.and64(d_hi, d_hi, scratch0);
                        }
                    } else {
                        if from < 64 {
                            b.const_i64(scratch0, bit_mask(from) as i64);
                            b.and64(d_lo, s_lo, scratch0);
                        } else {
                            b.copy1(d_lo, s_lo);
                        }
                        b.const_i64(d_hi, 0);
                    }
                }
                ExtraOp::WCast { d: (d_lo, _), s: (s_lo, _), from, to, .. }
                    if from > 64 && from <= 128 && (1..=64).contains(&to) =>
                {
                    if to < 64 {
                        b.const_i64(scratch0, bit_mask(to) as i64);
                        b.and64(d_lo, s_lo, scratch0);
                    } else {
                        b.copy1(d_lo, s_lo);
                    }
                }
                ExtraOp::FToI { signed, d, s, bits } if (1..=64).contains(&bits) => {
                    let meta = ((bits as i64) << 1) | i64::from(signed);
                    b.const_i64(scratch0, meta);
                    b.call_c(
                        jit_ftoi_checked as *const () as usize,
                        &[s, scratch0],
                        true,
                        Some(d),
                    )?;
                }
                ExtraOp::FNeg { d, s } => {
                    b.const_i64(scratch0, i64::MIN);
                    b.xor64(d, s, scratch0);
                }
                ExtraOp::Bitcast { d, s, from_f32, to_f32 } => match (from_f32, to_f32) {
                    (true, false) => b.f64_to_f32_bits(d, s),
                    (false, true) => b.f32_bits_to_f64(d, s),
                    _ => b.copy1(d, s),
                },
                ExtraOp::IntMinMax { pred, d, a, b: rhs, bits } if (1..=64).contains(&bits) => {
                    if bits == 64 {
                        b.cmp64(map_pred(pred), scratch0, a, rhs);
                        b.select64(d, scratch0, a, rhs);
                    } else if matches!(pred, Pred::Slt | Pred::Sgt) {
                        b.sext64(scratch0, a, bits as u8);
                        b.sext64(scratch1, rhs, bits as u8);
                        b.cmp64(map_pred(pred), scratch2, scratch0, scratch1);
                        b.select64(d, scratch2, a, rhs);
                        b.const_i64(scratch0, bit_mask(bits) as i64);
                        b.and64(d, d, scratch0);
                    } else {
                        b.const_i64(scratch2, bit_mask(bits) as i64);
                        b.and64(scratch0, a, scratch2);
                        b.and64(scratch1, rhs, scratch2);
                        b.cmp64(map_pred(pred), scratch2, scratch0, scratch1);
                        b.select64(d, scratch2, scratch0, scratch1);
                    }
                }
                ExtraOp::Zero { d, n } => {
                    for k in 0..n {
                        b.const_i64(d + k, 0);
                    }
                }
                ExtraOp::Panic { .. } => {
                    b.const_i64(scratch0, 0);
                    b.bail_if_zero(scratch0);
                }
                ExtraOp::DivDyn { op, d, a, b: rhs, bits } if (1..=64).contains(&bits) => {
                    let signed = matches!(op, Dv::SDiv | Dv::SRem);
                    let src_b = if bits < 64 {
                        if signed {
                            b.sext64(scratch1, rhs, bits as u8);
                        } else {
                            b.const_i64(scratch0, bit_mask(bits) as i64);
                            b.and64(scratch1, rhs, scratch0);
                        }
                        scratch1
                    } else {
                        rhs
                    };
                    // Bail if divisor == 0
                    b.bail_if_zero(src_b);
                    let src_a = if bits < 64 {
                        if signed {
                            b.sext64(scratch0, a, bits as u8);
                        } else {
                            b.const_i64(scratch0, bit_mask(bits) as i64);
                            b.and64(scratch0, a, scratch0);
                        }
                        scratch0
                    } else {
                        a
                    };
                    let src_b = if matches!(op, Dv::SRem) {
                        // a remainder by -1 is that by 1, which a CPU does not trap on
                        b.const_i64(scratch2, -1);
                        b.cmp64(Cond::Eq, scratch2, src_b, scratch2);
                        b.add64(scratch2, scratch2, scratch2);
                        b.add64(scratch1, src_b, scratch2);
                        scratch1
                    } else {
                        src_b
                    };
                    // (nothing writes `d` before the division: where this gives up, the op is done again)
                    if matches!(op, Dv::SDiv) {
                        // Bail if a == MIN && b == -1 (the interpreter says it overflows, and a CPU may trap)
                        let min_val = -1i64 << (bits - 1);
                        b.const_i64(scratch2, min_val);
                        b.cmp64(Cond::Ne, scratch2, src_a, scratch2);
                        // Also check b != -1; ok = (a != MIN) | (b != -1)
                        b.const_i64(scratch3, -1);
                        b.cmp64(Cond::Ne, scratch3, src_b, scratch3);
                        b.or64(scratch2, scratch2, scratch3);
                        b.bail_if_zero(scratch2);
                    }
                    b.div64(map_dv(op), d, src_a, src_b);
                    if bits < 64 {
                        b.const_i64(scratch0, bit_mask(bits) as i64);
                        b.and64(d, d, scratch0);
                    }
                }
                ExtraOp::MemOp { kind, dst, src_or_val, len } => {
                    let addr = match kind {
                        super::MemOpKind::Memcpy => heap::native_memcpy as *const () as usize,
                        super::MemOpKind::Memmove => super::exec::vm_memmove as *const () as usize,
                        super::MemOpKind::Memset => super::exec::vm_memset as *const () as usize,
                    };
                    b.call_c(addr, &[dst, src_or_val, len], false, None)?;
                }
                ExtraOp::MathUnary { op, d, s, is_f32 } => {
                    b.const_i64(scratch0, op as i64);
                    b.const_i64(scratch1, i64::from(is_f32));
                    b.call_c(
                        super::exec::vm_math_unary as *const () as usize,
                        &[s, scratch0, scratch1],
                        false,
                        Some(d),
                    )?;
                }
                ExtraOp::MathBinary { op, d, a, b: rhs, is_f32 } => {
                    b.const_i64(scratch0, op as i64);
                    b.const_i64(scratch1, i64::from(is_f32));
                    b.call_c(
                        super::exec::vm_math_binary as *const () as usize,
                        &[a, rhs, scratch0, scratch1],
                        false,
                        Some(d),
                    )?;
                }
                ExtraOp::MathInt { op, d, s, bits } => {
                    b.const_i64(scratch0, op as i64);
                    b.const_i64(scratch1, i64::from(bits));
                    b.call_c(
                        super::exec::vm_math_int as *const () as usize,
                        &[s, scratch0, scratch1],
                        false,
                        Some(d),
                    )?;
                }
                ExtraOp::AllocaConst { d, bytes } => b.alloca_const(d, bytes, jit_bump_alloc),
                ExtraOp::Alloca { d, count, each } => b.alloca_dyn(d, count, each, jit_bump_alloc),
                ExtraOp::SimdLoad { kind, d, addr } => b.simd_load(kind, d, addr),
                ExtraOp::SimdStore { kind, v, addr } => b.simd_store(kind, v, addr),
                ExtraOp::SimdSplat { kind, d, scalar } => {
                    if kind.is_f32() {
                        b.f64_to_f32_bits(scratch0, scalar);
                        b.simd_splat(kind, d, scratch0);
                    } else {
                        b.simd_splat(kind, d, scalar);
                    }
                }
                ExtraOp::SimdBin { kind, op, d, a, b: rhs } => b.simd_binop(kind, op, d, a, rhs)?,
                ExtraOp::SimdFma { kind, d, a, b: rhs, c } => b.simd_fma(kind, d, a, rhs, c)?,
                ExtraOp::SimdReduceAdd { kind, d, src } => {
                    b.simd_reduce_add(kind, d, src)?;
                    if kind.is_f32() {
                        b.f32_bits_to_f64(d, d);
                    }
                }
                ExtraOp::SimdExtractConst { kind, d, src, lane } => {
                    b.simd_extract_const(kind, d, src, lane);
                    if kind.is_f32() {
                        b.f32_bits_to_f64(d, d);
                    }
                }
                ExtraOp::SimdInsertConst { kind, d, src, val, lane } => {
                    if kind.is_f32() {
                        b.f64_to_f32_bits(scratch0, val);
                        b.simd_insert_const(kind, d, src, scratch0, lane);
                    } else {
                        b.simd_insert_const(kind, d, src, val, lane);
                    }
                }
                ExtraOp::SimdExtractDyn { kind, d, src, idx } => {
                    b.simd_extract_dyn(kind, d, src, idx);
                    if kind.is_f32() {
                        b.f32_bits_to_f64(d, d);
                    }
                }
                ExtraOp::SimdInsertDyn { kind, d, src, val, idx } => {
                    if kind.is_f32() {
                        b.f64_to_f32_bits(scratch0, val);
                        b.simd_insert_dyn(kind, d, src, scratch0, idx);
                    } else {
                        b.simd_insert_dyn(kind, d, src, val, idx);
                    }
                }
                ExtraOp::SimdShuffle { dst_kind, src_kind, d, a, b: rhs, ref mask } => {
                    b.simd_shuffle(dst_kind, src_kind, d, a, rhs, mask)?;
                }
                _ => return None,
            },
        }
    }

    b.finish_exec()
}

impl Vm {
    /// Tries to run `top` via the baseline template JIT for the host ISA; returns `None` if
    /// `top` does not qualify (caller falls back to `direct_threaded`).
    pub(super) fn try_exec_bc_jit(&self, top: &Arc<Bc>, args: &[Value]) -> Option<Result<Value, String>> {
        if self.inner.hook.read().expect("not poisoned").is_some()
            || self.inner.profiling.load(std::sync::atomic::Ordering::Relaxed)
        {
            return None;
        }
        let code = top.jit.get_or_init(|| compile_with::<HostBackend>(self, top)).as_ref()?;
        // a block is reported where the program made it, which only the interpreter can say
        if top.jit_uses_heap.load(std::sync::atomic::Ordering::Relaxed) && self.inner.heap.tracking_sites() {
            return None;
        }
        let max = self
            .inner
            .max_depth
            .load(std::sync::atomic::Ordering::Relaxed);
        let _current = heap::enter_native(&self.inner.heap);
        // (a run given up part of the way leaves the calls it was in: they are released here, the last first)
        struct Frames(usize);
        impl Drop for Frames {
            fn drop(&mut self) {
                while JIT_FRAMES.with(|f| f.borrow().len()) > self.0 {
                    jit_frame_leave();
                }
            }
        }
        let _allocas = (top.uses_stack || !top.calls.is_empty()).then(crate::vm::Frame::enter);
        let _frames = Frames(JIT_FRAMES.with(|f| f.borrow().len()));

        let has_calls = !top.calls.is_empty();
        let ret_leaves = multi_ret_leaves(top).unwrap_or(0);
        let needed = (top.slots + SCRATCH).max(ret_leaves);
        let depth = if has_calls {
            max.saturating_sub(1).min(safe_stack_depth(HostBackend::FRAME_BYTES))
        } else {
            0
        };
        let mut bail: u8 = 0;
        let given_up = GIVEN_UP.with(|g| g.borrow().len());
        let entry = unsafe { as_entry(code) };

        let result = if !has_calls && needed <= 128 {
            let mut stack_regs = [0i64; 128];
            let mut bregs: Vec<Value> = Vec::new();
            for (p, v) in top.params.iter().zip(args) {
                top.write(p.lo as usize, v.clone(), stack_regs.as_mut_ptr(), &mut bregs);
            }
            let limit = unsafe { stack_regs.as_ptr().add(stack_regs.len()) };
            let raw = entry(stack_regs.as_mut_ptr(), limit, 0, &mut bail as *mut u8);
            if bail != 0 {
                Err(stopped(given_up, stack_regs.as_mut_ptr()))
            } else {
                Ok(match top.ret {
                    Some(Ty::Float) => Value::Float(f64::from_bits(raw as u64)),
                    Some(Ty::Int) | None => Value::Int(raw),
                    Some(Ty::Agg(n)) => top.aggs[n as usize].unflatten(&mut stack_regs[..ret_leaves].iter().copied()),
                    Some(Ty::Simd(k)) => super::simd_from_words(k, &stack_regs[..k.words()]),
                    _ => unreachable!("compiled code returns numbers"),
                })
            }
        } else {
            let cap = if has_calls {
                (needed * 64).max(65_536)
            } else {
                needed
            };
            thread_local! {
                static JIT_REGS: std::cell::RefCell<Vec<i64>> = const { std::cell::RefCell::new(Vec::new()) };
            }
            let mut run_with = |regs: &mut Vec<i64>| -> Result<Value, Stopped> {
                if regs.len() < cap {
                    regs.resize(cap, 0);
                }
                let mut bregs: Vec<Value> = Vec::new();
                for (p, v) in top.params.iter().zip(args) {
                    top.write(p.lo as usize, v.clone(), regs.as_mut_ptr(), &mut bregs);
                }
                let limit = unsafe { regs.as_ptr().add(regs.len()) };
                let raw = entry(regs.as_mut_ptr(), limit, depth, &mut bail as *mut u8);
                if bail != 0 {
                    return Err(stopped(given_up, regs.as_mut_ptr()));
                }
                Ok(match top.ret {
                    Some(Ty::Float) => Value::Float(f64::from_bits(raw as u64)),
                    Some(Ty::Int) | None => Value::Int(raw),
                    Some(Ty::Agg(n)) => {
                        top.aggs[n as usize].unflatten(&mut regs[..ret_leaves].iter().copied())
                    }
                    Some(Ty::Simd(k)) => super::simd_from_words(k, &regs[..k.words()]),
                    _ => unreachable!("compiled code returns numbers"),
                })
            };
            JIT_REGS.with(|cell| match cell.try_borrow_mut() {
                Ok(mut regs) => run_with(&mut regs),
                Err(_) => {
                    let mut regs = vec![0i64; cap];
                    run_with(&mut regs)
                }
            })
        };
        // (the stack of the compiled frames is held until the interpreter is done with them)
        Some(match result {
            Ok(value) => Ok(value),
            Err(stopped) => self.exec_bc_from(top, &[], Some(stopped)),
        })
    }
}

/// The frames that gave up since there were `from` of them, as the interpreter goes on in them. `buffer` is where the
/// registers of the outermost compiled function start.
fn stopped(from: usize, buffer: *mut i64) -> Stopped {
    let given_up = GIVEN_UP.with(|g| g.borrow_mut().split_off(from));
    let mut error = HOST_FAILED.with(|h| h.borrow_mut().take());
    let mut frames: Vec<Frame> = Vec::with_capacity(given_up.len());
    let mut size = 0;
    let (mut ret_lo, mut ret_hi) = (NONE16, NONE16);
    for (depth, &(at, op, regs)) in given_up.iter().enumerate().rev() {
        // SAFETY: a frame's `Bc` is alive, and its registers are in `buffer`
        let (bc, base) = unsafe { (&*at, regs.offset_from(buffer) as usize) };
        size = size.max(base + bc.slots);
        let call = match bc.ops[op] {
            Op::Call(call) => Some(bc.calls[call as usize]),
            _ => None,
        };
        // a caller goes on after its call; the innermost frame does its op again, and says what is wrong with it
        let mut pc = if depth > 0 || error.is_some() { op + 1 } else { op };
        // a host function's short form that declines is followed by its long one, as in the interpreter
        if depth == 0
            && let Some(call) = call
            && let Callable::FastHost { fallback, .. } = &*bc.sites[call.site as usize].callable
        {
            let args = &bc.call_args[call.args_start as usize..(call.args_start + call.args_len as u32) as usize];
            let values: smallvec::SmallVec<[Value; 4]> = args.iter().map(|&(lo, _)| bc.read(lo as usize, regs, &[])).collect();
            match fallback(&values) {
                Ok(v) => {
                    if call.ret_lo != NONE16 && !bc.write(call.ret_lo as usize, v, regs, &mut []) {
                        error = Some("a result of another kind than its type".into());
                    }
                }
                Err(e) => error = Some(e),
            }
            pc = op + 1;
        }
        frames.push(Frame { bc: at, pc, base, bbase: 0, ret_lo, ret_hi, back: None, hot: false, _allocas: None });
        if depth > 0 {
            let call = call.expect("a caller stopped at its call");
            (ret_lo, ret_hi) = (call.ret_lo, call.ret_hi);
        }
    }
    // SAFETY: every frame's registers are below `size`
    let regs = unsafe { std::slice::from_raw_parts(buffer, size) }.to_vec();
    (regs, frames, error)
}
