//! x86-64 System V ABI (`Linux` / `macOS x64`) [`MacroAsm`] backend.
//!
//! Register layout:
//! - `rbx` (3): `regs: *mut i64`
//! - `r12` (12): `limit: *const i64`
//! - `r13` (13): `depth: usize`
//! - `r14` (14): `bail: *mut u8`
//! - `r15` (15): pinned slot 0 (callee-saved)
//! - `r8..r11`: pinned slots 1..5 for leaf functions (no calls/allocas)
//! - `rax` (0), `rcx` (1), `rdx` (2): scratch GPRs (`rax` also return value)
//! - `xmm0..xmm2`: scratch `f64` registers

use crate::{GiveUp, Cond, EdgeMoves, FCond, MacroAsm, ShiftDiv, SimdBinOp, SimdKind};

const RAX: u8 = 0;
const RCX: u8 = 1;
const RDX: u8 = 2;
const RBX: u8 = 3;
const RBP: u8 = 5;
const RSI: u8 = 6;
const RDI: u8 = 7;
const R8: u8 = 8;
const R9: u8 = 9;
const R10: u8 = 10;
const R11: u8 = 11;
const R12: u8 = 12;
const R13: u8 = 13;
const R14: u8 = 14;
const R15: u8 = 15;

const PINNED_CALLEE: [u8; 1] = [R15];
const PINNED_LEAF: [u8; 5] = [R15, R8, R9, R10, R11];

fn cc_code(c: Cond) -> u8 {
    match c {
        Cond::Eq => 0x4,  // e
        Cond::Ne => 0x5,  // ne
        Cond::Slt => 0xC, // l
        Cond::Sle => 0xE, // le
        Cond::Sgt => 0xF, // g
        Cond::Sge => 0xD, // ge
        Cond::Ult => 0x2, // b
        Cond::Ule => 0x6, // be
        Cond::Ugt => 0x7, // a
        Cond::Uge => 0x3, // ae
    }
}

struct Rel32Fixup {
    /// Byte offset of the 4-byte `rel32` immediate (relative to `at + 4`).
    at: usize,
    target_op: usize,
}

/// x86-64 SIMD ISA feature flags used to select SSE2/SSE4.1, AVX2 (256-bit VEX), FMA3,
/// or AVX-512 (512-bit EVEX) instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X86Features {
    pub sse41: bool,
    pub avx2: bool,
    pub fma: bool,
    pub avx512f: bool,
    pub avx512bw: bool,
    pub avx512dq: bool,
}

impl X86Features {
    /// Detects host x86-64 CPU features at runtime (falls back to SSE4.1 baseline on non-x86-64 hosts).
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            Self {
                sse41: std::is_x86_feature_detected!("sse4.1"),
                avx2: std::is_x86_feature_detected!("avx2"),
                fma: std::is_x86_feature_detected!("fma"),
                avx512f: std::is_x86_feature_detected!("avx512f"),
                avx512bw: std::is_x86_feature_detected!("avx512bw"),
                avx512dq: std::is_x86_feature_detected!("avx512dq"),
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self::sse41()
        }
    }

    pub const fn sse41() -> Self {
        Self {
            sse41: true,
            avx2: false,
            fma: false,
            avx512f: false,
            avx512bw: false,
            avx512dq: false,
        }
    }

    pub const fn avx2() -> Self {
        Self {
            sse41: true,
            avx2: true,
            fma: true,
            avx512f: false,
            avx512bw: false,
            avx512dq: false,
        }
    }

    pub const fn avx512() -> Self {
        Self {
            sse41: true,
            avx2: true,
            fma: true,
            avx512f: true,
            avx512bw: true,
            avx512dq: true,
        }
    }
}

/// x86-64 System V baseline macro-assembler.
pub struct X86_64Backend {
    code: Vec<u8>,
    op_offsets: Vec<usize>,
    fixups: Vec<Rel32Fixup>,
    /// Where the code leaves to give up, and the op each such place is in.
    bail_fixups: Vec<(usize, usize)>,
    current_op: usize,
    give_up: Option<GiveUp>,
    entry_byte: usize,
    pinned: &'static [u8],
    features: X86Features,
    used_avx: bool,
}

impl X86_64Backend {
    /// Creates a backend with explicit x86-64 SIMD feature flags (for cross-testing AVX2/AVX-512).
    pub fn new_with_features(op_count: usize, is_leaf: bool, features: X86Features) -> Self {
        Self {
            code: Vec::with_capacity(op_count * 16 + 64),
            op_offsets: vec![0; op_count],
            fixups: Vec::new(),
            bail_fixups: Vec::new(),
            current_op: 0,
            give_up: None,
            entry_byte: 0,
            pinned: if is_leaf { &PINNED_LEAF } else { &PINNED_CALLEE },
            features,
            used_avx: false,
        }
    }

    /// 3-byte VEX prefix (`C4`) for registers 0..7 (`R=X=B=1`).
    /// `map`: `1`=`0F`, `2`=`0F38`, `3`=`0F3A`; `pp`: `0`=none, `1`=`66`, `2`=`F3`, `3`=`F2`.
    #[inline(always)]
    fn vex3(&mut self, w: bool, l256: bool, pp: u8, map: u8, vvvv: u8) {
        self.used_avx = true;
        self.code.extend_from_slice(&[
            0xC4,
            0xE0 | (map & 0x1F),
            ((w as u8) << 7) | (((!vvvv) & 0x0F) << 3) | ((l256 as u8) << 2) | (pp & 3),
        ]);
    }

    /// 4-byte EVEX prefix (`62`) for registers 0..7 (`R=X=B=R'=V'=1`, `aaa=0`, `z=0`, `b=0`).
    /// `ll`: `0`=128, `1`=256, `2`=512; `map`: `1`=`0F`, `2`=`0F38`, `3`=`0F3A`.
    #[inline(always)]
    fn evex(&mut self, w: bool, ll: u8, pp: u8, map: u8, vvvv: u8) {
        self.used_avx = true;
        self.code.extend_from_slice(&[
            0x62,
            0xF0 | (map & 0x07),
            ((w as u8) << 7) | (((!vvvv) & 0x0F) << 3) | 0x04 | (pp & 3),
            ((ll & 3) << 5) | 0x08,
        ]);
    }

    #[inline(always)]
    fn flush_slots(&mut self, base: u16, words: usize) {
        for w in 0..words as u16 {
            if let Some(r) = self.reg_of(base + w) {
                self.str_mem(r, base + w);
            }
        }
    }

    #[inline(always)]
    fn reload_slots(&mut self, base: u16, words: usize) {
        for w in 0..words as u16 {
            if let Some(r) = self.reg_of(base + w) {
                self.ldr_mem(r, base + w);
            }
        }
    }

    /// Loads 256-bit vector from `[rbx + slot*8]` into `ymm{reg}` (AVX2).
    fn ldr_ymm256_slot(&mut self, ymm: u8, slot: u16) {
        self.flush_slots(slot, 4);
        let off = (slot as i32) * 8;
        self.vex3(false, true, 2, 1, 0); // vmovdqu ymm, [rbx + off]
        self.code.push(0x6F);
        self.modrm(2, ymm, RBX);
        self.emit_i32(off);
    }

    /// Stores `ymm{reg}` to `[rbx + slot*8]` (AVX2).
    fn str_ymm256_slot(&mut self, ymm: u8, slot: u16) {
        let off = (slot as i32) * 8;
        self.vex3(false, true, 2, 1, 0); // vmovdqu [rbx + off], ymm
        self.code.push(0x7F);
        self.modrm(2, ymm, RBX);
        self.emit_i32(off);
        self.reload_slots(slot, 4);
    }

    /// Loads 512-bit vector from `[rbx + slot*8]` into `zmm{reg}` (AVX-512F).
    fn ldr_zmm512_slot(&mut self, zmm: u8, slot: u16) {
        self.flush_slots(slot, 8);
        let off = (slot as i32) * 8;
        self.evex(true, 2, 2, 1, 0); // vmovdqu64 zmm, [rbx + off]
        self.code.push(0x6F);
        self.modrm(2, zmm, RBX);
        self.emit_i32(off);
    }

    /// Stores `zmm{reg}` to `[rbx + slot*8]` (AVX-512F).
    fn str_zmm512_slot(&mut self, zmm: u8, slot: u16) {
        let off = (slot as i32) * 8;
        self.evex(true, 2, 2, 1, 0); // vmovdqu64 [rbx + off], zmm
        self.code.push(0x7F);
        self.modrm(2, zmm, RBX);
        self.emit_i32(off);
        self.reload_slots(slot, 8);
    }

    #[inline(always)]
    fn rex(&mut self, w: bool, r: u8, x: u8, b: u8) {
        let byte = 0x40
            | ((w as u8) << 3)
            | (((r >> 3) & 1) << 2)
            | (((x >> 3) & 1) << 1)
            | ((b >> 3) & 1);
        if byte != 0x40 {
            self.code.push(byte);
        }
    }

    #[inline(always)]
    fn rex_w(&mut self, r: u8, b: u8) {
        self.rex(true, r, 0, b);
    }

    #[inline(always)]
    fn modrm(&mut self, md: u8, reg: u8, rm: u8) {
        self.code.push((md << 6) | ((reg & 7) << 3) | (rm & 7));
    }

    fn emit_i32(&mut self, v: i32) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    fn emit_u64(&mut self, v: u64) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    fn push_r(&mut self, reg: u8) {
        if reg >= 8 {
            self.code.push(0x41);
        }
        self.code.push(0x50 + (reg & 7));
    }

    fn pop_r(&mut self, reg: u8) {
        if reg >= 8 {
            self.code.push(0x41);
        }
        self.code.push(0x58 + (reg & 7));
    }

    fn mov_rr(&mut self, dst: u8, src: u8) {
        if dst == src {
            return;
        }
        self.rex_w(src, dst);
        self.code.push(0x89);
        self.modrm(3, src, dst);
    }

    fn mov_ri64(&mut self, dst: u8, val: u64) {
        if val == 0 {
            // xor dst32, dst32
            self.rex(false, dst, 0, dst);
            self.code.push(0x31);
            self.modrm(3, dst, dst);
        } else if let Ok(v32) = i32::try_from(val as i64) {
            // mov r64, imm32 (sign-extended)
            self.rex_w(0, dst);
            self.code.push(0xC7);
            self.modrm(3, 0, dst);
            self.emit_i32(v32);
        } else {
            self.rex_w(0, dst);
            self.code.push(0xB8 + (dst & 7));
            self.emit_u64(val);
        }
    }

    #[inline(always)]
    fn reg_of(&self, slot: u16) -> Option<u8> {
        self.pinned.get(slot as usize).copied()
    }

    /// Loads `[rbx + slot*8]` into `dst`.
    fn ldr_mem(&mut self, dst: u8, slot: u16) {
        let off = (slot as i32) * 8;
        self.rex_w(dst, RBX);
        self.code.push(0x8B);
        if off == 0 {
            self.modrm(0, dst, RBX);
        } else if let Ok(o8) = i8::try_from(off) {
            self.modrm(1, dst, RBX);
            self.code.push(o8 as u8);
        } else {
            self.modrm(2, dst, RBX);
            self.emit_i32(off);
        }
    }

    /// Stores `src` into `[rbx + slot*8]`.
    fn str_mem(&mut self, src: u8, slot: u16) {
        let off = (slot as i32) * 8;
        self.rex_w(src, RBX);
        self.code.push(0x89);
        if off == 0 {
            self.modrm(0, src, RBX);
        } else if let Ok(o8) = i8::try_from(off) {
            self.modrm(1, src, RBX);
            self.code.push(o8 as u8);
        } else {
            self.modrm(2, src, RBX);
            self.emit_i32(off);
        }
    }

    fn read_slot(&mut self, slot: u16, scratch: u8) -> u8 {
        if let Some(r) = self.reg_of(slot) {
            r
        } else {
            self.ldr_mem(scratch, slot);
            scratch
        }
    }

    fn ldr_slot(&mut self, dst: u8, slot: u16) {
        if let Some(r) = self.reg_of(slot) {
            self.mov_rr(dst, r);
        } else {
            self.ldr_mem(dst, slot);
        }
    }

    fn write_slot(&mut self, slot: u16, src: u8) {
        if let Some(r) = self.reg_of(slot) {
            self.mov_rr(r, src);
        } else {
            self.str_mem(src, slot);
        }
    }

    fn movq_xmm_gpr(&mut self, xmm: u8, gpr: u8) {
        // 66 REX.W 0F 6E /r  (movq xmm, r/m64)
        self.code.push(0x66);
        self.rex_w(xmm, gpr);
        self.code.extend_from_slice(&[0x0F, 0x6E]);
        self.modrm(3, xmm, gpr);
    }

    fn movq_gpr_xmm(&mut self, gpr: u8, xmm: u8) {
        // 66 REX.W 0F 7E /r  (movq r/m64, xmm)
        self.code.push(0x66);
        self.rex_w(xmm, gpr);
        self.code.extend_from_slice(&[0x0F, 0x7E]);
        self.modrm(3, xmm, gpr);
    }

    fn ldr_f64_slot(&mut self, xmm: u8, slot: u16) {
        let r = self.read_slot(slot, RAX);
        self.movq_xmm_gpr(xmm, r);
    }

    fn str_f64_slot(&mut self, xmm: u8, slot: u16) {
        if let Some(r) = self.reg_of(slot) {
            self.movq_gpr_xmm(r, xmm);
        } else {
            self.movq_gpr_xmm(RAX, xmm);
            self.str_mem(RAX, slot);
        }
    }

    /// Loads 128-bit vector from `(slot, slot + 1)` into `xmm`.
    fn ldr_xmm128_slot(&mut self, xmm: u8, slot: u16) {
        if self.reg_of(slot).is_none() && self.reg_of(slot + 1).is_none() {
            let off = (slot as i32) * 8;
            // F3 0F 6F /r  (movdqu xmm, [rbx + off])
            self.code.push(0xF3);
            self.rex(false, xmm, 0, RBX);
            self.code.extend_from_slice(&[0x0F, 0x6F]);
            if off == 0 {
                self.modrm(0, xmm, RBX);
            } else if let Ok(o8) = i8::try_from(off) {
                self.modrm(1, xmm, RBX);
                self.code.push(o8 as u8);
            } else {
                self.modrm(2, xmm, RBX);
                self.emit_i32(off);
            }
            return;
        }
        let r0 = self.read_slot(slot, RAX);
        self.movq_xmm_gpr(xmm, r0);
        let r1 = self.read_slot(slot + 1, RCX);
        // pinsrq xmm, r1, 1 -> 66 REX.W 0F 3A 22 /r 01 (SSE4.1)
        self.code.push(0x66);
        self.rex_w(xmm, r1);
        self.code.extend_from_slice(&[0x0F, 0x3A, 0x22]);
        self.modrm(3, xmm, r1);
        self.code.push(1);
    }

    /// Stores 128-bit `xmm` into `(slot, slot + 1)`.
    fn str_xmm128_slot(&mut self, xmm: u8, slot: u16) {
        if self.reg_of(slot).is_none() && self.reg_of(slot + 1).is_none() {
            let off = (slot as i32) * 8;
            // F3 0F 7F /r  (movdqu [rbx + off], xmm)
            self.code.push(0xF3);
            self.rex(false, xmm, 0, RBX);
            self.code.extend_from_slice(&[0x0F, 0x7F]);
            if off == 0 {
                self.modrm(0, xmm, RBX);
            } else if let Ok(o8) = i8::try_from(off) {
                self.modrm(1, xmm, RBX);
                self.code.push(o8 as u8);
            } else {
                self.modrm(2, xmm, RBX);
                self.emit_i32(off);
            }
            return;
        }
        self.movq_gpr_xmm(RAX, xmm);
        self.write_slot(slot, RAX);
        // pextrq rax, xmm, 1 -> 66 REX.W 0F 3A 16 /r 01 (SSE4.1)
        self.code.push(0x66);
        self.rex_w(xmm, RAX);
        self.code.extend_from_slice(&[0x0F, 0x3A, 0x16]);
        self.modrm(3, xmm, RAX);
        self.code.push(1);
        self.write_slot(slot + 1, RAX);
    }

    fn alu_rr(&mut self, opcode: u8, dst: u8, src: u8) {
        self.rex_w(src, dst);
        self.code.push(opcode);
        self.modrm(3, src, dst);
    }

    fn imul_rr(&mut self, dst: u8, src: u8) {
        self.rex_w(dst, src);
        self.code.extend_from_slice(&[0x0F, 0xAF]);
        self.modrm(3, dst, src);
    }

    fn cmp_rr(&mut self, a: u8, b: u8) {
        self.alu_rr(0x39, a, b);
    }

    fn jmp_to(&mut self, target_op: usize) {
        self.code.push(0xE9);
        let at = self.code.len();
        self.emit_i32(0);
        self.fixups.push(Rel32Fixup { at, target_op });
    }

    fn jcc_to(&mut self, cond: Cond, target_op: usize) {
        self.code.push(0x0F);
        self.code.push(0x80 + cc_code(cond));
        let at = self.code.len();
        self.emit_i32(0);
        self.fixups.push(Rel32Fixup { at, target_op });
    }

    fn jcc_bail(&mut self, cond: Cond) {
        self.code.push(0x0F);
        self.code.push(0x80 + cc_code(cond));
        let at = self.code.len();
        self.emit_i32(0);
        self.bail_fixups.push((at, self.current_op));
    }

    fn emit_restore_frame(&mut self) {
        if self.used_avx {
            self.code.extend_from_slice(&[0xC5, 0xF8, 0x77]); // vzeroupper
        }
        self.pop_r(R15);
        self.pop_r(R14);
        self.pop_r(R13);
        self.pop_r(R12);
        self.pop_r(RBX);
        self.pop_r(RBP);
    }

    fn emit_epilogue(&mut self) {
        // Stack has 6 pushed regs (48 bytes) + return addr (8 bytes) -> 16-byte aligned before calls.
        self.emit_restore_frame();
        self.code.push(0xC3); // ret
    }

    fn emit_moves(&mut self, edge: EdgeMoves<'_>) -> Option<()> {
        let slice = edge.moves;
        if slice.len() == 1 {
            let (from, to) = slice[0];
            let r = self.read_slot(from, RAX);
            self.write_slot(to, r);
        } else if slice.len() > 1 {
            if !edge.parallel {
                for &(from, to) in slice {
                    let r = self.read_slot(from, RAX);
                    self.write_slot(to, r);
                }
            } else {
                // Parallel move via temp pushes on stack.
                for &(from, _) in slice {
                    let r = self.read_slot(from, RAX);
                    self.push_r(r);
                }
                for &(_, to) in slice.iter().rev() {
                    self.pop_r(RAX);
                    self.write_slot(to, RAX);
                }
            }
        }
        Some(())
    }

    fn patch_rel32(code: &mut [u8], at: usize, target_byte: usize) -> Option<()> {
        let rel = (target_byte as isize) - ((at + 4) as isize);
        let rel32 = i32::try_from(rel).ok()?;
        code[at..at + 4].copy_from_slice(&rel32.to_le_bytes());
        Some(())
    }
}

impl MacroAsm for X86_64Backend {
    // 6 pushed regs (48B) + return address (8B) = 56B (plus alignment pad).
    const FRAME_BYTES: usize = 64;

    fn new(op_count: usize, is_leaf: bool) -> Self {
        Self::new_with_features(op_count, is_leaf, X86Features::detect())
    }

    fn emit_prologue(&mut self, param_slots: &[u16]) {
        self.entry_byte = self.code.len();
        // 5 callee-saved + rbp = 6 pushes -> rsp % 16 == 8 before call -> 8 + 48 = 56 -> aligned?
        // On entry rsp % 16 == 8; 5 pushes makes rsp % 16 == 0, 6 pushes makes rsp % 16 == 8;
        // push rbp, rbx, r12, r13, r14, r15 (6*8=48) + sub rsp, 8 -> 16-byte aligned!
        // Keep it even simpler: push 5 regs (rbx, r12, r13, r14, r15) -> 5*8=40 -> 8+40=48 (16-byte aligned)!
        // Note: emit_epilogue pops rbp too, so push rbp + sub rsp, 8 is cleaner; instead we push 6 regs and
        // only align before external calls (or push 5 regs without rbp). Here we use 6 pushes + no external misalignment:
        self.push_r(RBP);
        self.push_r(RBX);
        self.push_r(R12);
        self.push_r(R13);
        self.push_r(R14);
        self.push_r(R15);
        // SysV args: rdi=regs, rsi=limit, rdx=depth, rcx=bail
        self.mov_rr(RBX, RDI);
        self.mov_rr(R12, RSI);
        self.mov_rr(R13, RDX);
        self.mov_rr(R14, RCX);
        for &slot in param_slots {
            if let Some(reg) = self.reg_of(slot) {
                self.ldr_mem(reg, slot);
            }
        }
    }

    fn set_give_up(&mut self, give_up: GiveUp) {
        self.give_up = Some(give_up);
    }

    fn bind_op(&mut self, op_idx: usize) {
        self.current_op = op_idx;
        self.op_offsets[op_idx] = self.code.len();
    }

    fn const_i64(&mut self, dst: u16, val: i64) {
        if let Some(rd) = self.reg_of(dst) {
            self.mov_ri64(rd, val as u64);
        } else {
            self.mov_ri64(RAX, val as u64);
            self.str_mem(RAX, dst);
        }
    }

    fn add64(&mut self, dst: u16, a: u16, b: u16) {
        self.ldr_slot(RAX, a);
        let rb = self.read_slot(b, RCX);
        self.alu_rr(0x01, RAX, rb); // add rax, rb
        self.write_slot(dst, RAX);
    }

    fn sub64(&mut self, dst: u16, a: u16, b: u16) {
        self.ldr_slot(RAX, a);
        let rb = self.read_slot(b, RCX);
        self.alu_rr(0x29, RAX, rb); // sub rax, rb
        self.write_slot(dst, RAX);
    }

    fn mul64(&mut self, dst: u16, a: u16, b: u16) {
        self.ldr_slot(RAX, a);
        let rb = self.read_slot(b, RCX);
        self.imul_rr(RAX, rb);
        self.write_slot(dst, RAX);
    }

    fn add64_imm(&mut self, dst: u16, a: u16, imm: i64) {
        self.ldr_slot(RAX, a);
        if let Ok(v32) = i32::try_from(imm) {
            self.rex_w(0, RAX);
            self.code.push(0x81);
            self.modrm(3, 0, RAX);
            self.emit_i32(v32);
        } else {
            self.mov_ri64(RCX, imm as u64);
            self.alu_rr(0x01, RAX, RCX);
        }
        self.write_slot(dst, RAX);
    }

    fn sub64_imm(&mut self, dst: u16, a: u16, imm: i64) {
        self.add64_imm(dst, a, imm.wrapping_neg());
    }

    fn mul64_imm(&mut self, dst: u16, a: u16, imm: i64) {
        self.ldr_slot(RAX, a);
        self.mov_ri64(RCX, imm as u64);
        self.imul_rr(RAX, RCX);
        self.write_slot(dst, RAX);
    }

    fn div_pow2(&mut self, kind: ShiftDiv, dst: u16, a: u16, shift: u8) {
        self.ldr_slot(RAX, a);
        match kind {
            ShiftDiv::SDiv => {
                // rcx = (rax >> 63) & ((1 << s) - 1); rax = (rax + rcx) >> s
                self.mov_rr(RCX, RAX);
                self.rex_w(0, RCX);
                self.code.extend_from_slice(&[0xC1, 0xF9, 63]); // sar rcx, 63
                self.mov_ri64(RDX, (1u64 << shift) - 1);
                self.alu_rr(0x21, RCX, RDX); // and rcx, rdx
                self.alu_rr(0x01, RAX, RCX); // add rax, rcx
                self.rex_w(0, RAX);
                self.code.extend_from_slice(&[0xC1, 0xF8, shift]); // sar rax, shift
            }
            ShiftDiv::SRem => {
                self.mov_rr(RCX, RAX);
                self.rex_w(0, RCX);
                self.code.extend_from_slice(&[0xC1, 0xF9, 63]);
                self.mov_ri64(RDX, (1u64 << shift) - 1);
                self.alu_rr(0x21, RCX, RDX);
                self.alu_rr(0x01, RCX, RAX);
                self.rex_w(0, RCX);
                self.code.extend_from_slice(&[0xC1, 0xF9, shift]); // sar rcx, shift
                self.rex_w(0, RCX);
                self.code.extend_from_slice(&[0xC1, 0xE1, shift]); // shl rcx, shift
                self.alu_rr(0x29, RAX, RCX); // sub rax, rcx
            }
            ShiftDiv::UDiv => {
                self.rex_w(0, RAX);
                self.code.extend_from_slice(&[0xC1, 0xE8, shift]); // shr rax, shift
            }
            ShiftDiv::URem => {
                self.mov_ri64(RCX, (1u64 << shift) - 1);
                self.alu_rr(0x21, RAX, RCX);
            }
        }
        self.write_slot(dst, RAX);
    }

    fn and64(&mut self, dst: u16, a: u16, b: u16) {
        self.ldr_slot(RAX, a);
        let rb = self.read_slot(b, RCX);
        self.alu_rr(0x21, RAX, rb);
        self.write_slot(dst, RAX);
    }

    fn or64(&mut self, dst: u16, a: u16, b: u16) {
        self.ldr_slot(RAX, a);
        let rb = self.read_slot(b, RCX);
        self.alu_rr(0x09, RAX, rb);
        self.write_slot(dst, RAX);
    }

    fn xor64(&mut self, dst: u16, a: u16, b: u16) {
        self.ldr_slot(RAX, a);
        let rb = self.read_slot(b, RCX);
        self.alu_rr(0x31, RAX, rb);
        self.write_slot(dst, RAX);
    }

    fn cmp64(&mut self, cond: Cond, dst: u16, a: u16, b: u16) {
        let ra = self.read_slot(a, RAX);
        let rb = self.read_slot(b, RCX);
        self.cmp_rr(ra, rb);
        // setcc al; movzx rax, al
        self.code.extend_from_slice(&[0x0F, 0x90 + cc_code(cond), 0xC0]);
        self.code.extend_from_slice(&[0x48, 0x0F, 0xB6, 0xC0]);
        self.write_slot(dst, RAX);
    }

    fn sext64(&mut self, dst: u16, src: u16, bits: u8) {
        if bits >= 64 {
            self.copy1(dst, src);
            return;
        }
        let shift = 64 - bits;
        self.ldr_slot(RAX, src);
        self.code.extend_from_slice(&[0x48, 0xC1, 0xE0, shift]); // shl rax, shift
        self.code.extend_from_slice(&[0x48, 0xC1, 0xF8, shift]); // sar rax, shift
        self.write_slot(dst, RAX);
    }

    fn fadd64(&mut self, dst: u16, a: u16, b: u16) {
        self.ldr_f64_slot(0, a);
        self.ldr_f64_slot(1, b);
        self.code.extend_from_slice(&[0xF2, 0x0F, 0x58, 0xC1]); // addsd xmm0, xmm1
        self.str_f64_slot(0, dst);
    }

    fn fsub64(&mut self, dst: u16, a: u16, b: u16) {
        self.ldr_f64_slot(0, a);
        self.ldr_f64_slot(1, b);
        self.code.extend_from_slice(&[0xF2, 0x0F, 0x5C, 0xC1]); // subsd xmm0, xmm1
        self.str_f64_slot(0, dst);
    }

    fn fmul64(&mut self, dst: u16, a: u16, b: u16) {
        self.ldr_f64_slot(0, a);
        self.ldr_f64_slot(1, b);
        self.code.extend_from_slice(&[0xF2, 0x0F, 0x59, 0xC1]); // mulsd xmm0, xmm1
        self.str_f64_slot(0, dst);
    }

    fn fdiv64(&mut self, dst: u16, a: u16, b: u16) {
        self.ldr_f64_slot(0, a);
        self.ldr_f64_slot(1, b);
        self.code.extend_from_slice(&[0xF2, 0x0F, 0x5E, 0xC1]); // divsd xmm0, xmm1
        self.str_f64_slot(0, dst);
    }

    fn fmul_add64(&mut self, dst: u16, a: u16, b: u16, c: u16) {
        self.ldr_f64_slot(0, a);
        self.ldr_f64_slot(1, b);
        self.ldr_f64_slot(2, c);
        self.code.extend_from_slice(&[0xF2, 0x0F, 0x59, 0xC1]); // mulsd xmm0, xmm1
        self.code.extend_from_slice(&[0xF2, 0x0F, 0x58, 0xC2]); // addsd xmm0, xmm2
        self.str_f64_slot(0, dst);
    }

    fn fcmp64(&mut self, cond: FCond, dst: u16, a: u16, b: u16) {
        match cond {
            FCond::False => {
                self.const_i64(dst, 0);
                return;
            }
            FCond::True => {
                self.const_i64(dst, 1);
                return;
            }
            _ => {}
        }
        self.ldr_f64_slot(0, a);
        self.ldr_f64_slot(1, b);
        let swap = matches!(cond, FCond::Olt | FCond::Ole | FCond::Ugt | FCond::Uge);
        if swap {
            self.code.extend_from_slice(&[0x66, 0x0F, 0x2E, 0xC8]); // ucomisd xmm1, xmm0
        } else {
            self.code.extend_from_slice(&[0x66, 0x0F, 0x2E, 0xC1]); // ucomisd xmm0, xmm1
        }
        match cond {
            FCond::Ogt | FCond::Olt => self.code.extend_from_slice(&[0x0F, 0x97, 0xC0]), // seta al
            FCond::Oge | FCond::Ole => self.code.extend_from_slice(&[0x0F, 0x93, 0xC0]), // setae al
            FCond::Ult | FCond::Ugt => self.code.extend_from_slice(&[0x0F, 0x92, 0xC0]), // setb al
            FCond::Ule | FCond::Uge => self.code.extend_from_slice(&[0x0F, 0x96, 0xC0]), // setbe al
            FCond::Ueq => self.code.extend_from_slice(&[0x0F, 0x94, 0xC0]),              // sete al
            FCond::Ord => self.code.extend_from_slice(&[0x0F, 0x9B, 0xC0]),              // setnp al
            FCond::Uno => self.code.extend_from_slice(&[0x0F, 0x9A, 0xC0]),              // setp al
            FCond::Oeq => {
                self.code.extend_from_slice(&[0x0F, 0x94, 0xC0, 0x0F, 0x9B, 0xC1, 0x20, 0xC8]); // sete al; setnp cl; and al, cl
            }
            FCond::One => {
                self.code.extend_from_slice(&[0x0F, 0x95, 0xC0, 0x0F, 0x9B, 0xC1, 0x20, 0xC8]); // setne al; setnp cl; and al, cl
            }
            FCond::Une => {
                self.code.extend_from_slice(&[0x0F, 0x95, 0xC0, 0x0F, 0x9A, 0xC1, 0x08, 0xC8]); // setne al; setp cl; or al, cl
            }
            FCond::False | FCond::True => unreachable!(),
        }
        self.code.extend_from_slice(&[0x0F, 0xB6, 0xC0]); // movzx eax, al
        self.write_slot(dst, RAX);
    }

    fn f64_to_f32_bits(&mut self, dst: u16, src: u16) {
        self.ldr_f64_slot(0, src);
        self.code.extend_from_slice(&[0xF2, 0x0F, 0x5A, 0xC0]); // cvtsd2ss xmm0, xmm0
        self.code.extend_from_slice(&[0x66, 0x0F, 0x7E, 0xC0]); // movd eax, xmm0
        self.write_slot(dst, RAX);
    }

    fn div64(&mut self, kind: ShiftDiv, dst: u16, a: u16, b: u16) {
        self.ldr_slot(RAX, a);
        self.ldr_slot(RCX, b);
        match kind {
            ShiftDiv::SDiv | ShiftDiv::SRem => {
                self.code.extend_from_slice(&[0x48, 0x99]); // cqo
                self.code.extend_from_slice(&[0x48, 0xF7, 0xF9]); // idiv rcx
                self.write_slot(dst, if kind == ShiftDiv::SDiv { RAX } else { RDX });
            }
            ShiftDiv::UDiv | ShiftDiv::URem => {
                self.code.extend_from_slice(&[0x31, 0xD2]); // xor edx, edx
                self.code.extend_from_slice(&[0x48, 0xF7, 0xF1]); // div rcx
                self.write_slot(dst, if kind == ShiftDiv::UDiv { RAX } else { RDX });
            }
        }
    }

    fn shl64_imm(&mut self, dst: u16, a: u16, by: u8) {
        if by == 0 {
            self.copy1(dst, a);
            return;
        }
        self.ldr_slot(RAX, a);
        self.code.extend_from_slice(&[0x48, 0xC1, 0xE0, by]); // shl rax, by
        self.write_slot(dst, RAX);
    }

    fn lshr64_imm(&mut self, dst: u16, a: u16, by: u8) {
        if by == 0 {
            self.copy1(dst, a);
            return;
        }
        self.ldr_slot(RAX, a);
        self.code.extend_from_slice(&[0x48, 0xC1, 0xE8, by]); // shr rax, by
        self.write_slot(dst, RAX);
    }

    fn ashr64_imm(&mut self, dst: u16, a: u16, by: u8) {
        if by == 0 {
            self.copy1(dst, a);
            return;
        }
        self.ldr_slot(RAX, a);
        self.code.extend_from_slice(&[0x48, 0xC1, 0xF8, by]); // sar rax, by
        self.write_slot(dst, RAX);
    }

    fn shl64(&mut self, dst: u16, a: u16, b: u16) {
        self.ldr_slot(RAX, a);
        self.ldr_slot(RCX, b);
        self.code.extend_from_slice(&[0x48, 0xD3, 0xE0]); // shl rax, cl
        self.write_slot(dst, RAX);
    }

    fn lshr64(&mut self, dst: u16, a: u16, b: u16) {
        self.ldr_slot(RAX, a);
        self.ldr_slot(RCX, b);
        self.code.extend_from_slice(&[0x48, 0xD3, 0xE8]); // shr rax, cl
        self.write_slot(dst, RAX);
    }

    fn ashr64(&mut self, dst: u16, a: u16, b: u16) {
        self.ldr_slot(RAX, a);
        self.ldr_slot(RCX, b);
        self.code.extend_from_slice(&[0x48, 0xD3, 0xF8]); // sar rax, cl
        self.write_slot(dst, RAX);
    }

    fn smulh64(&mut self, dst: u16, a: u16, b: u16) {
        self.ldr_slot(RAX, a);
        let rb = self.read_slot(b, RCX);
        self.rex_w(0, rb);
        self.code.push(0xF7);
        self.modrm(3, 5, rb); // imul rb (RDX:RAX = RAX * rb)
        self.write_slot(dst, RDX);
    }

    fn umulh64(&mut self, dst: u16, a: u16, b: u16) {
        self.ldr_slot(RAX, a);
        let rb = self.read_slot(b, RCX);
        self.rex_w(0, rb);
        self.code.push(0xF7);
        self.modrm(3, 4, rb); // mul rb (RDX:RAX = RAX * rb)
        self.write_slot(dst, RDX);
    }

    fn bail_if_zero(&mut self, cond: u16) {
        let rc = self.read_slot(cond, RAX);
        self.alu_rr(0x85, rc, rc); // test rc, rc
        self.jcc_bail(Cond::Eq);
    }

    fn f32_bits_to_f64(&mut self, dst: u16, src: u16) {
        self.ldr_slot(RAX, src);
        self.code.extend_from_slice(&[0x66, 0x0F, 0x6E, 0xC0]); // movd xmm0, eax
        self.code.extend_from_slice(&[0xF3, 0x0F, 0x5A, 0xC0]); // cvtss2sd xmm0, xmm0
        self.str_f64_slot(0, dst);
    }

    fn itof64(&mut self, signed: bool, dst: u16, src: u16) {
        self.ldr_slot(RAX, src);
        if signed {
            self.code.extend_from_slice(&[0xF2, 0x48, 0x0F, 0x2A, 0xC0]); // cvtsi2sd xmm0, rax
        } else {
            self.code.extend_from_slice(&[
                0x48, 0x85, 0xC0, // test rax, rax
                0x78, 0x07, // js +7
                0xF2, 0x48, 0x0F, 0x2A, 0xC0, // cvtsi2sd xmm0, rax
                0xEB, 0x15, // jmp +21
                0x48, 0x89, 0xC2, // mov rdx, rax
                0x48, 0xD1, 0xE8, // shr rax, 1
                0x83, 0xE2, 0x01, // and edx, 1
                0x48, 0x09, 0xD0, // or rax, rdx
                0xF2, 0x48, 0x0F, 0x2A, 0xC0, // cvtsi2sd xmm0, rax
                0xF2, 0x0F, 0x58, 0xC0, // addsd xmm0, xmm0
            ]);
        }
        self.str_f64_slot(0, dst);
    }

    fn ftoi64(&mut self, signed: bool, dst: u16, src: u16) {
        self.ldr_f64_slot(0, src);
        if signed {
            self.code.extend_from_slice(&[0xF2, 0x48, 0x0F, 0x2C, 0xC0]); // cvttsd2si rax, xmm0
        } else {
            self.mov_ri64(RDX, 0x43E0_0000_0000_0000u64);
            self.code.extend_from_slice(&[0x66, 0x48, 0x0F, 0x6E, 0xCA]); // movq xmm1, rdx
            self.code.extend_from_slice(&[0x66, 0x0F, 0x2E, 0xC1]); // ucomisd xmm0, xmm1
            self.code.extend_from_slice(&[0x73, 0x07]); // jae +7
            self.code.extend_from_slice(&[0xF2, 0x48, 0x0F, 0x2C, 0xC0]); // cvttsd2si rax, xmm0
            self.code.extend_from_slice(&[0xEB, 0x16]); // jmp +22
            self.code.extend_from_slice(&[0xF2, 0x0F, 0x5C, 0xC1]); // subsd xmm0, xmm1
            self.code.extend_from_slice(&[0xF2, 0x48, 0x0F, 0x2C, 0xC0]); // cvttsd2si rax, xmm0
            self.mov_ri64(RDX, 1u64 << 63);
            self.code.extend_from_slice(&[0x48, 0x31, 0xD0]); // xor rax, rdx
        }
        self.write_slot(dst, RAX);
    }

    fn select64(&mut self, dst: u16, cond: u16, a: u16, b: u16) {
        self.ldr_slot(RAX, b);
        let ra = self.read_slot(a, RDX);
        let rc = self.read_slot(cond, RCX);
        // test cl, 1; cmovne rax, ra
        self.rex(false, 0, 0, rc);
        self.code.push(0xF6);
        self.modrm(3, 0, rc);
        self.code.push(1);
        self.rex_w(RAX, ra);
        self.code.extend_from_slice(&[0x0F, 0x45]);
        self.modrm(3, RAX, ra);
        self.write_slot(dst, RAX);
    }

    fn offset(&mut self, dst: u16, base: u16, count: u16, step: i64) {
        self.ldr_slot(RAX, count);
        self.mov_ri64(RCX, step as u64);
        self.imul_rr(RAX, RCX);
        let rb = self.read_slot(base, RDX);
        self.alu_rr(0x01, RAX, rb);
        self.write_slot(dst, RAX);
    }

    fn copy1(&mut self, dst: u16, src: u16) {
        let rs = self.read_slot(src, RAX);
        self.write_slot(dst, rs);
    }

    fn store_reg_mem(&mut self, offset_slots: usize, src: u16) {
        self.ldr_slot(RAX, src);
        self.str_mem(RAX, offset_slots as u16);
    }

    fn load_reg_mem(&mut self, dst: u16, offset_slots: usize) {
        self.ldr_mem(RAX, offset_slots as u16);
        self.write_slot(dst, RAX);
    }

    fn copy_regs_ptr(&mut self, dst: u16) {
        self.write_slot(dst, RBX);
    }

    fn load8(&mut self, dst: u16, addr: u16) {
        self.ldr_slot(RCX, addr);
        // movzx rax, byte ptr [rcx]
        self.code.extend_from_slice(&[0x48, 0x0F, 0xB6, 0x01]);
        self.write_slot(dst, RAX);
    }

    fn load16(&mut self, dst: u16, addr: u16) {
        self.ldr_slot(RCX, addr);
        // movzx rax, word ptr [rcx]
        self.code.extend_from_slice(&[0x48, 0x0F, 0xB7, 0x01]);
        self.write_slot(dst, RAX);
    }

    fn load32(&mut self, dst: u16, addr: u16) {
        self.ldr_slot(RCX, addr);
        // mov eax, dword ptr [rcx]
        self.code.extend_from_slice(&[0x8B, 0x01]);
        self.write_slot(dst, RAX);
    }

    fn load64(&mut self, dst: u16, addr: u16) {
        self.ldr_slot(RCX, addr);
        // mov rax, qword ptr [rcx]
        self.code.extend_from_slice(&[0x48, 0x8B, 0x01]);
        self.write_slot(dst, RAX);
    }

    fn load_idx1(&mut self, dst: u16, base: u16, idx: u16) {
        self.ldr_slot(RCX, base);
        let ri = self.read_slot(idx, RDX);
        self.alu_rr(0x01, RCX, ri);
        self.code.extend_from_slice(&[0x48, 0x0F, 0xB6, 0x01]);
        self.write_slot(dst, RAX);
    }

    fn load_idx8(&mut self, dst: u16, base: u16, idx: u16) {
        self.ldr_slot(RCX, base);
        self.ldr_slot(RDX, idx);
        // mov rax, [rcx + rdx*8]  -> 48 8B 04 D1
        self.code.extend_from_slice(&[0x48, 0x8B, 0x04, 0xD1]);
        self.write_slot(dst, RAX);
    }

    fn store8(&mut self, val: u16, addr: u16) {
        self.ldr_slot(RAX, val);
        self.ldr_slot(RCX, addr);
        self.code.extend_from_slice(&[0x88, 0x01]); // mov [rcx], al
    }

    fn store16(&mut self, val: u16, addr: u16) {
        self.ldr_slot(RAX, val);
        self.ldr_slot(RCX, addr);
        self.code.extend_from_slice(&[0x66, 0x89, 0x01]); // mov [rcx], ax
    }

    fn store32(&mut self, val: u16, addr: u16) {
        self.ldr_slot(RAX, val);
        self.ldr_slot(RCX, addr);
        self.code.extend_from_slice(&[0x89, 0x01]); // mov [rcx], eax
    }

    fn store64(&mut self, val: u16, addr: u16) {
        self.ldr_slot(RAX, val);
        self.ldr_slot(RCX, addr);
        self.code.extend_from_slice(&[0x48, 0x89, 0x01]); // mov [rcx], rax
    }

    fn store_idx1(&mut self, val: u16, base: u16, idx: u16) {
        self.ldr_slot(RCX, base);
        let ri = self.read_slot(idx, RDX);
        self.alu_rr(0x01, RCX, ri);
        self.ldr_slot(RAX, val);
        self.code.extend_from_slice(&[0x88, 0x01]);
    }

    fn store_idx8(&mut self, val: u16, base: u16, idx: u16) {
        self.ldr_slot(RCX, base);
        self.ldr_slot(RDX, idx);
        self.ldr_slot(RAX, val);
        // mov [rcx + rdx*8], rax -> 48 89 04 D1
        self.code.extend_from_slice(&[0x48, 0x89, 0x04, 0xD1]);
    }

    fn load_agg2(&mut self, dst: u16, addr: u16, off1: u16) {
        self.ldr_slot(RCX, addr);
        self.code.extend_from_slice(&[0x48, 0x8B, 0x01]);
        self.write_slot(dst, RAX);
        self.rex_w(RAX, RCX);
        self.code.push(0x8B);
        self.modrm(2, RAX, RCX);
        self.emit_i32(off1 as i32);
        self.write_slot(dst + 1, RAX);
    }

    fn store_agg2(&mut self, val: u16, addr: u16, off1: u16) {
        self.ldr_slot(RCX, addr);
        self.ldr_slot(RAX, val);
        self.code.extend_from_slice(&[0x48, 0x89, 0x01]);
        self.ldr_slot(RAX, val + 1);
        self.rex_w(RAX, RCX);
        self.code.push(0x89);
        self.modrm(2, RAX, RCX);
        self.emit_i32(off1 as i32);
    }

    fn simd_load(&mut self, kind: SimdKind, dst: u16, addr: u16) {
        self.ldr_slot(RCX, addr);
        let bytes = kind.bytes();
        if bytes == 64 && self.features.avx512f {
            self.evex(true, 2, 2, 1, 0); // vmovdqu64 zmm0, [rcx]
            self.code.extend_from_slice(&[0x6F, 0x01]);
            self.str_zmm512_slot(0, dst);
        } else if bytes == 64 && self.features.avx2 {
            for c in 0..2 {
                self.vex3(false, true, 2, 1, 0); // vmovdqu ymm0, [rcx + c*32]
                self.code.push(0x6F);
                self.modrm(2, 0, RCX);
                self.emit_i32(c * 32);
                self.str_ymm256_slot(0, dst + (c * 4) as u16);
            }
        } else if bytes == 32 && self.features.avx2 {
            self.vex3(false, true, 2, 1, 0); // vmovdqu ymm0, [rcx]
            self.code.extend_from_slice(&[0x6F, 0x01]);
            self.str_ymm256_slot(0, dst);
        } else {
            for c in 0..kind.chunks128() {
                // movdqu xmm0, [rcx + c*16]
                self.code.extend_from_slice(&[0xF3, 0x0F, 0x6F]);
                if c == 0 {
                    self.modrm(0, 0, RCX);
                } else {
                    self.modrm(1, 0, RCX);
                    self.code.push((c * 16) as u8);
                }
                self.str_xmm128_slot(0, dst + (c * 2) as u16);
            }
        }
    }

    fn simd_store(&mut self, kind: SimdKind, val: u16, addr: u16) {
        let bytes = kind.bytes();
        if bytes == 64 && self.features.avx512f {
            self.ldr_zmm512_slot(0, val);
            self.ldr_slot(RCX, addr);
            self.evex(true, 2, 2, 1, 0); // vmovdqu64 [rcx], zmm0
            self.code.extend_from_slice(&[0x7F, 0x01]);
        } else if bytes == 64 && self.features.avx2 {
            self.ldr_slot(RCX, addr);
            for c in 0..2 {
                self.ldr_ymm256_slot(0, val + (c * 4) as u16);
                self.vex3(false, true, 2, 1, 0); // vmovdqu [rcx + c*32], ymm0
                self.code.push(0x7F);
                self.modrm(2, 0, RCX);
                self.emit_i32(c * 32);
            }
        } else if bytes == 32 && self.features.avx2 {
            self.ldr_ymm256_slot(0, val);
            self.ldr_slot(RCX, addr);
            self.vex3(false, true, 2, 1, 0); // vmovdqu [rcx], ymm0
            self.code.extend_from_slice(&[0x7F, 0x01]);
        } else {
            self.ldr_slot(RCX, addr);
            for c in 0..kind.chunks128() {
                self.ldr_xmm128_slot(0, val + (c * 2) as u16);
                self.code.extend_from_slice(&[0xF3, 0x0F, 0x7F]);
                if c == 0 {
                    self.modrm(0, 0, RCX);
                } else {
                    self.modrm(1, 0, RCX);
                    self.code.push((c * 16) as u8);
                }
            }
        }
    }

    fn simd_splat(&mut self, kind: SimdKind, dst: u16, scalar: u16) {
        let rs = self.read_slot(scalar, RAX);
        self.movq_xmm_gpr(0, rs);
        let bytes = kind.bytes();
        let ckind = kind.chunk128();
        let bcast_op = match ckind {
            SimdKind::I8x16 => 0x78u8,  // vpbroadcastb
            SimdKind::I16x8 => 0x79u8,  // vpbroadcastw
            SimdKind::I32x4 | SimdKind::F32x4 => 0x58u8, // vpbroadcastd
            SimdKind::I64x2 | SimdKind::F64x2 => 0x59u8, // vpbroadcastq
            _ => unreachable!(),
        };
        let can_512 = self.features.avx512f
            && (self.features.avx512bw || !matches!(ckind, SimdKind::I8x16 | SimdKind::I16x8));
        if bytes == 64 && can_512 {
            self.evex(false, 2, 1, 2, 0);
            self.code.extend_from_slice(&[bcast_op, 0xC0]);
            self.str_zmm512_slot(0, dst);
        } else if bytes >= 32 && self.features.avx2 {
            self.vex3(false, true, 1, 2, 0);
            self.code.extend_from_slice(&[bcast_op, 0xC0]);
            for c in 0..(bytes / 32) {
                self.str_ymm256_slot(0, dst + (c * 4) as u16);
            }
        } else {
            match ckind {
                SimdKind::I8x16 => {
                    // punpcklbw xmm0, xmm0; punpcklwd xmm0, xmm0; pshufd xmm0, xmm0, 0x00
                    self.code.extend_from_slice(&[0x66, 0x0F, 0x60, 0xC0]);
                    self.code.extend_from_slice(&[0x66, 0x0F, 0x61, 0xC0]);
                    self.code.extend_from_slice(&[0x66, 0x0F, 0x70, 0xC0, 0x00]);
                }
                SimdKind::I16x8 => {
                    // punpcklwd xmm0, xmm0; pshufd xmm0, xmm0, 0x00
                    self.code.extend_from_slice(&[0x66, 0x0F, 0x61, 0xC0]);
                    self.code.extend_from_slice(&[0x66, 0x0F, 0x70, 0xC0, 0x00]);
                }
                SimdKind::I32x4 | SimdKind::F32x4 => {
                    self.code.extend_from_slice(&[0x66, 0x0F, 0x70, 0xC0, 0x00]);
                }
                SimdKind::I64x2 | SimdKind::F64x2 => {
                    self.code.extend_from_slice(&[0x66, 0x0F, 0x6C, 0xC0]);
                }
                _ => unreachable!(),
            }
            for c in 0..kind.chunks128() {
                self.str_xmm128_slot(0, dst + (c * 2) as u16);
            }
        }
    }

    fn simd_binop(&mut self, kind: SimdKind, op: SimdBinOp, dst: u16, a: u16, b: u16) -> Option<()> {
        let ckind = kind.chunk128();
        let bytes = kind.bytes();
        // Fast path 1: 512-bit EVEX (AVX-512F/BW/DQ)
        if bytes == 64 && self.features.avx512f {
            let evex_spec: Option<(bool, u8, u8, u8)> = match (ckind, op) {
                (_, SimdBinOp::And) => Some((true, 1, 1, 0xDB)),  // vpandq
                (_, SimdBinOp::Or) => Some((true, 1, 1, 0xEB)),   // vporq
                (_, SimdBinOp::Xor) => Some((true, 1, 1, 0xEF)),  // vpxorq
                (SimdKind::I8x16, SimdBinOp::Add) if self.features.avx512bw => Some((false, 1, 1, 0xFC)),
                (SimdKind::I16x8, SimdBinOp::Add) if self.features.avx512bw => Some((false, 1, 1, 0xFD)),
                (SimdKind::I32x4, SimdBinOp::Add) => Some((false, 1, 1, 0xFE)),
                (SimdKind::I64x2, SimdBinOp::Add) => Some((true, 1, 1, 0xD4)),
                (SimdKind::I8x16, SimdBinOp::Sub) if self.features.avx512bw => Some((false, 1, 1, 0xF8)),
                (SimdKind::I16x8, SimdBinOp::Sub) if self.features.avx512bw => Some((false, 1, 1, 0xF9)),
                (SimdKind::I32x4, SimdBinOp::Sub) => Some((false, 1, 1, 0xFA)),
                (SimdKind::I64x2, SimdBinOp::Sub) => Some((true, 1, 1, 0xFB)),
                (SimdKind::I16x8, SimdBinOp::Mul) if self.features.avx512bw => Some((false, 1, 1, 0xD5)),
                (SimdKind::I32x4, SimdBinOp::Mul) => Some((false, 1, 2, 0x40)), // vpmulld
                (SimdKind::I64x2, SimdBinOp::Mul) if self.features.avx512dq => Some((true, 1, 2, 0x40)), // vpmullq
                (SimdKind::I32x4, SimdBinOp::Shl) => Some((false, 1, 2, 0x47)),  // vpsllvd
                (SimdKind::I64x2, SimdBinOp::Shl) => Some((true, 1, 2, 0x47)),   // vpsllvq
                (SimdKind::I32x4, SimdBinOp::LShr) => Some((false, 1, 2, 0x45)), // vpsrlvd
                (SimdKind::I64x2, SimdBinOp::LShr) => Some((true, 1, 2, 0x45)),  // vpsrlvq
                (SimdKind::I32x4, SimdBinOp::AShr) => Some((false, 1, 2, 0x46)), // vpsravd
                (SimdKind::I64x2, SimdBinOp::AShr) => Some((true, 1, 2, 0x46)),  // vpsravq
                (SimdKind::F32x4, SimdBinOp::Add) => Some((false, 0, 1, 0x58)),
                (SimdKind::F64x2, SimdBinOp::Add) => Some((true, 1, 1, 0x58)),
                (SimdKind::F32x4, SimdBinOp::Sub) => Some((false, 0, 1, 0x5C)),
                (SimdKind::F64x2, SimdBinOp::Sub) => Some((true, 1, 1, 0x5C)),
                (SimdKind::F32x4, SimdBinOp::Mul) => Some((false, 0, 1, 0x59)),
                (SimdKind::F64x2, SimdBinOp::Mul) => Some((true, 1, 1, 0x59)),
                (SimdKind::F32x4, SimdBinOp::Div) => Some((false, 0, 1, 0x5E)),
                (SimdKind::F64x2, SimdBinOp::Div) => Some((true, 1, 1, 0x5E)),
                _ => None,
            };
            if let Some((w, pp, map, opcode)) = evex_spec {
                self.ldr_zmm512_slot(0, a);
                self.ldr_zmm512_slot(1, b);
                self.evex(w, 2, pp, map, 0);
                self.code.extend_from_slice(&[opcode, 0xC1]);
                self.str_zmm512_slot(0, dst);
                return Some(());
            }
        }
        // Fast path 2: 256-bit VEX (AVX2), also handles 512-bit as 2×256-bit
        if bytes >= 32 && self.features.avx2 {
            let vex_spec: Option<(bool, u8, u8, u8)> = match (ckind, op) {
                (_, SimdBinOp::And) => Some((false, 1, 1, 0xDB)),
                (_, SimdBinOp::Or) => Some((false, 1, 1, 0xEB)),
                (_, SimdBinOp::Xor) => Some((false, 1, 1, 0xEF)),
                (SimdKind::I8x16, SimdBinOp::Add) => Some((false, 1, 1, 0xFC)),
                (SimdKind::I16x8, SimdBinOp::Add) => Some((false, 1, 1, 0xFD)),
                (SimdKind::I32x4, SimdBinOp::Add) => Some((false, 1, 1, 0xFE)),
                (SimdKind::I64x2, SimdBinOp::Add) => Some((false, 1, 1, 0xD4)),
                (SimdKind::I8x16, SimdBinOp::Sub) => Some((false, 1, 1, 0xF8)),
                (SimdKind::I16x8, SimdBinOp::Sub) => Some((false, 1, 1, 0xF9)),
                (SimdKind::I32x4, SimdBinOp::Sub) => Some((false, 1, 1, 0xFA)),
                (SimdKind::I64x2, SimdBinOp::Sub) => Some((false, 1, 1, 0xFB)),
                (SimdKind::I16x8, SimdBinOp::Mul) => Some((false, 1, 1, 0xD5)),
                (SimdKind::I32x4, SimdBinOp::Mul) => Some((false, 1, 2, 0x40)),
                (SimdKind::I32x4, SimdBinOp::Shl) => Some((false, 1, 2, 0x47)),
                (SimdKind::I64x2, SimdBinOp::Shl) => Some((true, 1, 2, 0x47)),
                (SimdKind::I32x4, SimdBinOp::LShr) => Some((false, 1, 2, 0x45)),
                (SimdKind::I64x2, SimdBinOp::LShr) => Some((true, 1, 2, 0x45)),
                (SimdKind::I32x4, SimdBinOp::AShr) => Some((false, 1, 2, 0x46)),
                (SimdKind::F32x4, SimdBinOp::Add) => Some((false, 0, 1, 0x58)),
                (SimdKind::F64x2, SimdBinOp::Add) => Some((false, 1, 1, 0x58)),
                (SimdKind::F32x4, SimdBinOp::Sub) => Some((false, 0, 1, 0x5C)),
                (SimdKind::F64x2, SimdBinOp::Sub) => Some((false, 1, 1, 0x5C)),
                (SimdKind::F32x4, SimdBinOp::Mul) => Some((false, 0, 1, 0x59)),
                (SimdKind::F64x2, SimdBinOp::Mul) => Some((false, 1, 1, 0x59)),
                (SimdKind::F32x4, SimdBinOp::Div) => Some((false, 0, 1, 0x5E)),
                (SimdKind::F64x2, SimdBinOp::Div) => Some((false, 1, 1, 0x5E)),
                _ => None,
            };
            if let Some((w, pp, map, opcode)) = vex_spec {
                for c in 0..(bytes / 32) {
                    let off = (c * 4) as u16;
                    self.ldr_ymm256_slot(0, a + off);
                    self.ldr_ymm256_slot(1, b + off);
                    self.vex3(w, true, pp, map, 0);
                    self.code.extend_from_slice(&[opcode, 0xC1]);
                    self.str_ymm256_slot(0, dst + off);
                }
                return Some(());
            }
        }
        // Fast path 3: 128-bit SSE2/SSE4.1 (and AVX2 VEX-128 for variable shifts)
        let sse_bytes: Option<&[u8]> = match (ckind, op) {
            (_, SimdBinOp::And) => Some(&[0x66, 0x0F, 0xDB, 0xC1]),
            (_, SimdBinOp::Or) => Some(&[0x66, 0x0F, 0xEB, 0xC1]),
            (_, SimdBinOp::Xor) => Some(&[0x66, 0x0F, 0xEF, 0xC1]),
            (SimdKind::I8x16, SimdBinOp::Add) => Some(&[0x66, 0x0F, 0xFC, 0xC1]),
            (SimdKind::I16x8, SimdBinOp::Add) => Some(&[0x66, 0x0F, 0xFD, 0xC1]),
            (SimdKind::I32x4, SimdBinOp::Add) => Some(&[0x66, 0x0F, 0xFE, 0xC1]),
            (SimdKind::I64x2, SimdBinOp::Add) => Some(&[0x66, 0x0F, 0xD4, 0xC1]),
            (SimdKind::I8x16, SimdBinOp::Sub) => Some(&[0x66, 0x0F, 0xF8, 0xC1]),
            (SimdKind::I16x8, SimdBinOp::Sub) => Some(&[0x66, 0x0F, 0xF9, 0xC1]),
            (SimdKind::I32x4, SimdBinOp::Sub) => Some(&[0x66, 0x0F, 0xFA, 0xC1]),
            (SimdKind::I64x2, SimdBinOp::Sub) => Some(&[0x66, 0x0F, 0xFB, 0xC1]),
            (SimdKind::I16x8, SimdBinOp::Mul) => Some(&[0x66, 0x0F, 0xD5, 0xC1]),
            (SimdKind::I32x4, SimdBinOp::Mul) if self.features.sse41 => {
                Some(&[0x66, 0x0F, 0x38, 0x40, 0xC1])
            }
            (SimdKind::F32x4, SimdBinOp::Add) => Some(&[0x0F, 0x58, 0xC1]),
            (SimdKind::F64x2, SimdBinOp::Add) => Some(&[0x66, 0x0F, 0x58, 0xC1]),
            (SimdKind::F32x4, SimdBinOp::Sub) => Some(&[0x0F, 0x5C, 0xC1]),
            (SimdKind::F64x2, SimdBinOp::Sub) => Some(&[0x66, 0x0F, 0x5C, 0xC1]),
            (SimdKind::F32x4, SimdBinOp::Mul) => Some(&[0x0F, 0x59, 0xC1]),
            (SimdKind::F64x2, SimdBinOp::Mul) => Some(&[0x66, 0x0F, 0x59, 0xC1]),
            (SimdKind::F32x4, SimdBinOp::Div) => Some(&[0x0F, 0x5E, 0xC1]),
            (SimdKind::F64x2, SimdBinOp::Div) => Some(&[0x66, 0x0F, 0x5E, 0xC1]),
            _ => None,
        };
        if let Some(insns) = sse_bytes {
            for c in 0..kind.chunks128() {
                let off = (c * 2) as u16;
                self.ldr_xmm128_slot(0, a + off);
                self.ldr_xmm128_slot(1, b + off);
                self.code.extend_from_slice(insns);
                self.str_xmm128_slot(0, dst + off);
            }
            return Some(());
        }
        // Scalar-lane fallback for remaining integer ops (I8/I16 shifts, I64 mul/ashr, SSE2-only shifts)
        if kind.is_float() {
            return None;
        }
        self.flush_slots(a, kind.words());
        self.flush_slots(b, kind.words());
        let eb = kind.elem_bytes();
        // Stage on stack if dst aliases a or b
        self.code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x40]); // sub rsp, 64
        for lane in 0..kind.lanes() {
            let a_off = (a as i32) * 8 + (lane * eb) as i32;
            let b_off = (b as i32) * 8 + (lane * eb) as i32;
            let d_off = (lane * eb) as i32;
            let load_lane = |s: &mut Self, reg: u8, off: i32, signed: bool| match (eb, signed) {
                (1, false) => {
                    s.rex_w(reg, RBX);
                    s.code.extend_from_slice(&[0x0F, 0xB6]);
                    s.modrm(2, reg, RBX);
                    s.emit_i32(off);
                }
                (1, true) => {
                    s.rex_w(reg, RBX);
                    s.code.extend_from_slice(&[0x0F, 0xBE]);
                    s.modrm(2, reg, RBX);
                    s.emit_i32(off);
                }
                (2, false) => {
                    s.rex_w(reg, RBX);
                    s.code.extend_from_slice(&[0x0F, 0xB7]);
                    s.modrm(2, reg, RBX);
                    s.emit_i32(off);
                }
                (2, true) => {
                    s.rex_w(reg, RBX);
                    s.code.extend_from_slice(&[0x0F, 0xBF]);
                    s.modrm(2, reg, RBX);
                    s.emit_i32(off);
                }
                (4, false) => {
                    s.code.push(0x8B);
                    s.modrm(2, reg, RBX);
                    s.emit_i32(off);
                }
                (4, true) => {
                    s.rex_w(reg, RBX);
                    s.code.push(0x63); // movsxd
                    s.modrm(2, reg, RBX);
                    s.emit_i32(off);
                }
                _ => {
                    s.rex_w(reg, RBX);
                    s.code.push(0x8B);
                    s.modrm(2, reg, RBX);
                    s.emit_i32(off);
                }
            };
            let signed = matches!(op, SimdBinOp::AShr);
            load_lane(self, RAX, a_off, signed);
            load_lane(self, RCX, b_off, false);
            match op {
                SimdBinOp::Mul => self.imul_rr(RAX, RCX),
                SimdBinOp::Shl => self.code.extend_from_slice(&[0x48, 0xD3, 0xE0]),
                SimdBinOp::LShr => self.code.extend_from_slice(&[0x48, 0xD3, 0xE8]),
                SimdBinOp::AShr => self.code.extend_from_slice(&[0x48, 0xD3, 0xF8]),
                _ => return None,
            }
            // Store lane to [rsp + d_off]
            match eb {
                1 => {
                    self.code.extend_from_slice(&[0x88, 0x84, 0x24]);
                    self.emit_i32(d_off);
                }
                2 => {
                    self.code.extend_from_slice(&[0x66, 0x89, 0x84, 0x24]);
                    self.emit_i32(d_off);
                }
                4 => {
                    self.code.extend_from_slice(&[0x89, 0x84, 0x24]);
                    self.emit_i32(d_off);
                }
                _ => {
                    self.code.extend_from_slice(&[0x48, 0x89, 0x84, 0x24]);
                    self.emit_i32(d_off);
                }
            }
        }
        for w in 0..kind.words() as u16 {
            self.code.extend_from_slice(&[0x48, 0x8B, 0x84, 0x24]);
            self.emit_i32((w as i32) * 8);
            self.write_slot(dst + w, RAX);
        }
        self.code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x40]); // add rsp, 64
        Some(())
    }

    fn simd_fma(&mut self, kind: SimdKind, dst: u16, a: u16, b: u16, c: u16) -> Option<()> {
        if !kind.is_float() {
            return None;
        }
        let w = kind.is_f64();
        let bytes = kind.bytes();
        if bytes == 64 && self.features.avx512f {
            self.ldr_zmm512_slot(0, a);
            self.ldr_zmm512_slot(1, b);
            self.ldr_zmm512_slot(2, c);
            self.evex(w, 2, 1, 2, 1); // vfmadd213ps/pd zmm0, zmm1, zmm2
            self.code.extend_from_slice(&[0xA8, 0xC2]);
            self.str_zmm512_slot(0, dst);
            return Some(());
        }
        if bytes >= 32 && self.features.avx2 && self.features.fma {
            for ch in 0..(bytes / 32) {
                let off = (ch * 4) as u16;
                self.ldr_ymm256_slot(0, a + off);
                self.ldr_ymm256_slot(1, b + off);
                self.ldr_ymm256_slot(2, c + off);
                self.vex3(w, true, 1, 2, 1); // vfmadd213ps/pd ymm0, ymm1, ymm2
                self.code.extend_from_slice(&[0xA8, 0xC2]);
                self.str_ymm256_slot(0, dst + off);
            }
            return Some(());
        }
        let (mul, add): (&[u8], &[u8]) = if w {
            (&[0x66, 0x0F, 0x59, 0xC1], &[0x66, 0x0F, 0x58, 0xC2])
        } else {
            (&[0x0F, 0x59, 0xC1], &[0x0F, 0x58, 0xC2])
        };
        for ch in 0..kind.chunks128() {
            let off = (ch * 2) as u16;
            self.ldr_xmm128_slot(0, a + off);
            self.ldr_xmm128_slot(1, b + off);
            self.ldr_xmm128_slot(2, c + off);
            self.code.extend_from_slice(mul);
            self.code.extend_from_slice(add);
            self.str_xmm128_slot(0, dst + off);
        }
        Some(())
    }

    fn simd_reduce_add(&mut self, kind: SimdKind, dst: u16, src: u16) -> Option<()> {
        let ckind = kind.chunk128();
        let add_bytes: &[u8] = match ckind {
            SimdKind::I8x16 => &[0x66, 0x0F, 0xFC, 0xC1],
            SimdKind::I16x8 => &[0x66, 0x0F, 0xFD, 0xC1],
            SimdKind::I32x4 => &[0x66, 0x0F, 0xFE, 0xC1],
            SimdKind::I64x2 => &[0x66, 0x0F, 0xD4, 0xC1],
            SimdKind::F32x4 => &[0x0F, 0x58, 0xC1],
            SimdKind::F64x2 => &[0x66, 0x0F, 0x58, 0xC1],
            _ => return None,
        };
        self.ldr_xmm128_slot(0, src);
        for ch in 1..kind.chunks128() {
            self.ldr_xmm128_slot(1, src + (ch * 2) as u16);
            self.code.extend_from_slice(add_bytes);
        }
        match ckind {
            SimdKind::I8x16 => {
                // Fold 16 bytes -> 8 -> 4 -> 2 -> 1
                self.code.extend_from_slice(&[0x66, 0x0F, 0x70, 0xC8, 0x4E]); // pshufd xmm1, xmm0, 0x4E
                self.code.extend_from_slice(&[0x66, 0x0F, 0xFC, 0xC1]); // paddb xmm0, xmm1
                self.code.extend_from_slice(&[0x66, 0x0F, 0x70, 0xC8, 0xB1]); // pshufd xmm1, xmm0, 0xB1
                self.code.extend_from_slice(&[0x66, 0x0F, 0xFC, 0xC1]); // paddb xmm0, xmm1
                self.code.extend_from_slice(&[0x66, 0x0F, 0x7E, 0xC0]); // movd eax, xmm0
                // Sum the 4 bytes of eax using 8-bit `add al, ...` so low-byte carries never pollute higher bytes.
                self.code.extend_from_slice(&[0x89, 0xC1, 0xC1, 0xE9, 0x10]); // mov ecx, eax; shr ecx, 16 (cl=b2, ch=b3)
                self.code.extend_from_slice(&[0x89, 0xC2, 0xC1, 0xEA, 0x08]); // mov edx, eax; shr edx, 8  (dl=b1)
                self.code.extend_from_slice(&[0x00, 0xC8]); // add al, cl
                self.code.extend_from_slice(&[0x00, 0xD0]); // add al, dl
                self.code.extend_from_slice(&[0xC1, 0xE9, 0x08]); // shr ecx, 8 (cl=b3)
                self.code.extend_from_slice(&[0x00, 0xC8]); // add al, cl
                self.code.extend_from_slice(&[0x48, 0x0F, 0xB6, 0xC0]); // movzx rax, al
            }
            SimdKind::I16x8 => {
                self.code.extend_from_slice(&[0x66, 0x0F, 0x70, 0xC8, 0x4E]);
                self.code.extend_from_slice(&[0x66, 0x0F, 0xFD, 0xC1]);
                self.code.extend_from_slice(&[0x66, 0x0F, 0x70, 0xC8, 0xB1]);
                self.code.extend_from_slice(&[0x66, 0x0F, 0xFD, 0xC1]);
                self.code.extend_from_slice(&[0x66, 0x0F, 0x7E, 0xC0]); // movd eax, xmm0
                self.code.extend_from_slice(&[0x89, 0xC1, 0xC1, 0xE9, 0x10, 0x01, 0xC8]); // shr 16; add
                self.code.extend_from_slice(&[0x48, 0x0F, 0xB7, 0xC0]); // movzx rax, ax
            }
            SimdKind::I32x4 => {
                self.code.extend_from_slice(&[0x66, 0x0F, 0x70, 0xC8, 0x4E]);
                self.code.extend_from_slice(&[0x66, 0x0F, 0xFE, 0xC1]);
                self.code.extend_from_slice(&[0x66, 0x0F, 0x70, 0xC8, 0xB1]);
                self.code.extend_from_slice(&[0x66, 0x0F, 0xFE, 0xC1]);
                self.code.extend_from_slice(&[0x66, 0x0F, 0x7E, 0xC0]);
            }
            SimdKind::I64x2 => {
                self.code.extend_from_slice(&[0x66, 0x0F, 0x70, 0xC8, 0x4E]);
                self.code.extend_from_slice(&[0x66, 0x0F, 0xD4, 0xC1]);
                self.movq_gpr_xmm(RAX, 0);
            }
            SimdKind::F32x4 => {
                self.code.extend_from_slice(&[0xF2, 0x0F, 0x7C, 0xC0]);
                self.code.extend_from_slice(&[0xF2, 0x0F, 0x7C, 0xC0]);
                self.code.extend_from_slice(&[0x66, 0x0F, 0x7E, 0xC0]);
            }
            SimdKind::F64x2 => {
                self.code.extend_from_slice(&[0x66, 0x0F, 0x7C, 0xC0]);
                self.movq_gpr_xmm(RAX, 0);
            }
            _ => return None,
        }
        self.write_slot(dst, RAX);
        Some(())
    }

    fn simd_extract_const(&mut self, kind: SimdKind, dst: u16, src: u16, lane: u16) {
        self.flush_slots(src, kind.words());
        let off = (src as i32) * 8 + (lane as usize * kind.elem_bytes()) as i32;
        match kind.elem_bytes() {
            1 => {
                self.rex_w(RAX, RBX);
                self.code.extend_from_slice(&[0x0F, 0xB6]);
                self.modrm(2, RAX, RBX);
                self.emit_i32(off);
            }
            2 => {
                self.rex_w(RAX, RBX);
                self.code.extend_from_slice(&[0x0F, 0xB7]);
                self.modrm(2, RAX, RBX);
                self.emit_i32(off);
            }
            4 => {
                self.code.push(0x8B);
                self.modrm(2, RAX, RBX);
                self.emit_i32(off);
            }
            _ => {
                self.rex_w(RAX, RBX);
                self.code.push(0x8B);
                self.modrm(2, RAX, RBX);
                self.emit_i32(off);
            }
        }
        self.write_slot(dst, RAX);
    }

    fn simd_insert_const(&mut self, kind: SimdKind, dst: u16, src: u16, val: u16, lane: u16) {
        if dst != src {
            for w in 0..kind.words() as u16 {
                self.copy1(dst + w, src + w);
            }
        }
        self.flush_slots(dst, kind.words());
        self.ldr_slot(RAX, val);
        let off = (dst as i32) * 8 + (lane as usize * kind.elem_bytes()) as i32;
        match kind.elem_bytes() {
            1 => {
                self.code.push(0x88);
                self.modrm(2, RAX, RBX);
                self.emit_i32(off);
            }
            2 => {
                self.code.extend_from_slice(&[0x66, 0x89]);
                self.modrm(2, RAX, RBX);
                self.emit_i32(off);
            }
            4 => {
                self.code.push(0x89);
                self.modrm(2, RAX, RBX);
                self.emit_i32(off);
            }
            _ => {
                self.rex_w(RAX, RBX);
                self.code.push(0x89);
                self.modrm(2, RAX, RBX);
                self.emit_i32(off);
            }
        }
        self.reload_slots(dst, kind.words());
    }

    fn simd_extract_dyn(&mut self, kind: SimdKind, dst: u16, src: u16, idx: u16) {
        self.flush_slots(src, kind.words());
        self.ldr_slot(RCX, idx);
        self.mov_ri64(RDX, kind.lanes() as u64);
        self.cmp_rr(RCX, RDX);
        self.jcc_bail(Cond::Uge);
        let shift = kind.elem_bytes().trailing_zeros() as u8;
        if shift > 0 {
            self.code.extend_from_slice(&[0x48, 0xC1, 0xE1, shift]); // shl rcx, shift
        }
        self.rex_w(RCX, RBX);
        self.code.push(0x8D); // lea rcx, [rbx + rcx + src*8]
        self.modrm(2, RCX, 4);
        self.code.push((0 << 6) | (RCX << 3) | RBX); // SIB: scale=1, idx=rcx, base=rbx
        self.emit_i32((src as i32) * 8);
        match kind.elem_bytes() {
            1 => self.code.extend_from_slice(&[0x48, 0x0F, 0xB6, 0x01]),
            2 => self.code.extend_from_slice(&[0x48, 0x0F, 0xB7, 0x01]),
            4 => self.code.extend_from_slice(&[0x8B, 0x01]),
            _ => self.code.extend_from_slice(&[0x48, 0x8B, 0x01]),
        }
        self.write_slot(dst, RAX);
    }

    fn simd_insert_dyn(&mut self, kind: SimdKind, dst: u16, src: u16, val: u16, idx: u16) {
        if dst != src {
            for w in 0..kind.words() as u16 {
                self.copy1(dst + w, src + w);
            }
        }
        self.flush_slots(dst, kind.words());
        self.ldr_slot(RCX, idx);
        self.mov_ri64(RDX, kind.lanes() as u64);
        self.cmp_rr(RCX, RDX);
        self.jcc_bail(Cond::Uge);
        let shift = kind.elem_bytes().trailing_zeros() as u8;
        if shift > 0 {
            self.code.extend_from_slice(&[0x48, 0xC1, 0xE1, shift]);
        }
        self.rex_w(RCX, RBX);
        self.code.push(0x8D);
        self.modrm(2, RCX, 4);
        self.code.push((0 << 6) | (RCX << 3) | RBX);
        self.emit_i32((dst as i32) * 8);
        self.ldr_slot(RAX, val);
        match kind.elem_bytes() {
            1 => self.code.extend_from_slice(&[0x88, 0x01]),
            2 => self.code.extend_from_slice(&[0x66, 0x89, 0x01]),
            4 => self.code.extend_from_slice(&[0x89, 0x01]),
            _ => self.code.extend_from_slice(&[0x48, 0x89, 0x01]),
        }
        self.reload_slots(dst, kind.words());
    }

    fn simd_shuffle(
        &mut self,
        dst_kind: SimdKind,
        src_kind: SimdKind,
        dst: u16,
        a: u16,
        b: u16,
        mask: &[u32],
    ) -> Option<()> {
        if dst_kind.elem_bytes() != src_kind.elem_bytes() || mask.len() != dst_kind.lanes() {
            return None;
        }
        let src_lanes = src_kind.lanes() as u32;
        let eb = dst_kind.elem_bytes();
        self.flush_slots(a, src_kind.words());
        self.flush_slots(b, src_kind.words());
        self.code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x40]); // sub rsp, 64
        for (out_i, &m) in mask.iter().enumerate() {
            let (base_slot, in_lane) = if m < src_lanes {
                (a, m as usize)
            } else if m < 2 * src_lanes {
                (b, (m - src_lanes) as usize)
            } else {
                return None;
            };
            let src_off = (base_slot as i32) * 8 + (in_lane * eb) as i32;
            let dst_off = (out_i * eb) as i32;
            match eb {
                1 => {
                    self.rex_w(RAX, RBX);
                    self.code.extend_from_slice(&[0x0F, 0xB6]);
                    self.modrm(2, RAX, RBX);
                    self.emit_i32(src_off);
                    self.code.extend_from_slice(&[0x88, 0x84, 0x24]);
                    self.emit_i32(dst_off);
                }
                2 => {
                    self.rex_w(RAX, RBX);
                    self.code.extend_from_slice(&[0x0F, 0xB7]);
                    self.modrm(2, RAX, RBX);
                    self.emit_i32(src_off);
                    self.code.extend_from_slice(&[0x66, 0x89, 0x84, 0x24]);
                    self.emit_i32(dst_off);
                }
                4 => {
                    self.code.push(0x8B);
                    self.modrm(2, RAX, RBX);
                    self.emit_i32(src_off);
                    self.code.extend_from_slice(&[0x89, 0x84, 0x24]);
                    self.emit_i32(dst_off);
                }
                _ => {
                    self.rex_w(RAX, RBX);
                    self.code.push(0x8B);
                    self.modrm(2, RAX, RBX);
                    self.emit_i32(src_off);
                    self.code.extend_from_slice(&[0x48, 0x89, 0x84, 0x24]);
                    self.emit_i32(dst_off);
                }
            }
        }
        for w in 0..dst_kind.words() as u16 {
            self.code.extend_from_slice(&[0x48, 0x8B, 0x84, 0x24]);
            self.emit_i32((w as i32) * 8);
            self.write_slot(dst + w, RAX);
        }
        self.code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x40]); // add rsp, 64
        Some(())
    }

    fn jmp(&mut self, edge: EdgeMoves<'_>, cur_op: usize) -> Option<()> {
        self.emit_moves(edge)?;
        if edge.target_op != cur_op + 1 {
            self.jmp_to(edge.target_op);
        }
        Some(())
    }

    fn jmp_if(&mut self, cond_slot: u16, then: EdgeMoves<'_>, otherwise: EdgeMoves<'_>, cur_op: usize) -> Option<()> {
        let rc = self.read_slot(cond_slot, RAX);
        // test rc, rc; je else
        self.alu_rr(0x85, rc, rc);
        self.code.extend_from_slice(&[0x0F, 0x84]);
        let br_else = self.code.len();
        self.emit_i32(0);
        self.emit_moves(then)?;
        self.jmp_to(then.target_op);
        let else_byte = self.code.len();
        Self::patch_rel32(&mut self.code, br_else, else_byte)?;
        self.emit_moves(otherwise)?;
        if otherwise.target_op != cur_op + 1 {
            self.jmp_to(otherwise.target_op);
        }
        Some(())
    }

    fn cmp_jmp_fast(&mut self, cond: Cond, a: u16, b: u16, then_op: usize, else_op: usize, cur_op: usize) {
        let ra = self.read_slot(a, RAX);
        let rb = self.read_slot(b, RCX);
        self.cmp_rr(ra, rb);
        if else_op == cur_op + 1 {
            self.jcc_to(cond, then_op);
        } else if then_op == cur_op + 1 {
            self.jcc_to(cond.invert(), else_op);
        } else {
            self.jcc_to(cond, then_op);
            self.jmp_to(else_op);
        }
    }

    fn cmp_jmp_edge(
        &mut self,
        cond: Cond,
        a: u16,
        b: u16,
        then: EdgeMoves<'_>,
        otherwise: EdgeMoves<'_>,
        cur_op: usize,
    ) -> Option<()> {
        let ra = self.read_slot(a, RAX);
        let rb = self.read_slot(b, RCX);
        self.cmp_rr(ra, rb);
        self.code.push(0x0F);
        self.code.push(0x80 + cc_code(cond.invert()));
        let br_else = self.code.len();
        self.emit_i32(0);
        self.emit_moves(then)?;
        self.jmp_to(then.target_op);
        let else_byte = self.code.len();
        Self::patch_rel32(&mut self.code, br_else, else_byte)?;
        self.emit_moves(otherwise)?;
        if otherwise.target_op != cur_op + 1 {
            self.jmp_to(otherwise.target_op);
        }
        Some(())
    }

    fn call_self(
        &mut self,
        frame_slots: usize,
        arg_slots: &[u16],
        param_slots: &[u16],
        ret_slot: Option<u16>,
    ) -> Option<()> {
        // test r13, r13; je bail
        self.alu_rr(0x85, R13, R13);
        self.jcc_bail(Cond::Eq);
        let frame_bytes = i32::try_from(frame_slots * 8).ok()?;
        // rdi = rbx + frame_bytes; rdx = rdi + frame_bytes; cmp rdx, r12; ja bail
        self.mov_rr(RDI, RBX);
        self.rex_w(0, RDI);
        self.code.push(0x81);
        self.modrm(3, 0, RDI);
        self.emit_i32(frame_bytes);
        self.mov_rr(RDX, RDI);
        self.rex_w(0, RDX);
        self.code.push(0x81);
        self.modrm(3, 0, RDX);
        self.emit_i32(frame_bytes);
        self.cmp_rr(RDX, R12);
        self.jcc_bail(Cond::Ugt);
        for (&arg, &param) in arg_slots.iter().zip(param_slots) {
            let ra = self.read_slot(arg, RAX);
            let off = (param as i32) * 8;
            self.rex_w(ra, RDI);
            self.code.push(0x89);
            self.modrm(2, ra, RDI);
            self.emit_i32(off);
        }
        self.mov_rr(RSI, R12);
        self.mov_rr(RDX, R13);
        self.code.extend_from_slice(&[0x48, 0x83, 0xEA, 0x01]); // sub rdx, 1
        self.mov_rr(RCX, R14);
        // Align stack (sub rsp, 8; call rel32; add rsp, 8)
        self.code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x08]);
        self.code.push(0xE8);
        let call_at = self.code.len();
        self.emit_i32(0);
        Self::patch_rel32(&mut self.code, call_at, self.entry_byte)?;
        self.code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x08]);
        // cmp byte ptr [r14], 0; jne bail
        self.code.extend_from_slice(&[0x41, 0x80, 0x3E, 0x00]);
        self.jcc_bail(Cond::Ne);
        if let Some(rslot) = ret_slot {
            self.write_slot(rslot, RAX);
        }
        Some(())
    }

    fn call_native(
        &mut self,
        caller_slots: usize,
        callee_slots: usize,
        target_addr: usize,
        arg_slots: &[u16],
        param_slots: &[u16],
        ret_slot: Option<u16>,
    ) -> Option<()> {
        self.alu_rr(0x85, R13, R13);
        self.jcc_bail(Cond::Eq);
        let caller_bytes = i32::try_from(caller_slots * 8).ok()?;
        let callee_bytes = i32::try_from(callee_slots * 8).ok()?;
        self.mov_rr(RDI, RBX);
        self.rex_w(0, RDI);
        self.code.push(0x81);
        self.modrm(3, 0, RDI);
        self.emit_i32(caller_bytes);
        self.mov_rr(RDX, RDI);
        self.rex_w(0, RDX);
        self.code.push(0x81);
        self.modrm(3, 0, RDX);
        self.emit_i32(callee_bytes);
        self.cmp_rr(RDX, R12);
        self.jcc_bail(Cond::Ugt);
        for (&arg, &param) in arg_slots.iter().zip(param_slots) {
            let ra = self.read_slot(arg, RAX);
            let off = (param as i32) * 8;
            self.rex_w(ra, RDI);
            self.code.push(0x89);
            self.modrm(2, ra, RDI);
            self.emit_i32(off);
        }
        self.mov_rr(RSI, R12);
        self.mov_rr(RDX, R13);
        self.code.extend_from_slice(&[0x48, 0x83, 0xEA, 0x01]);
        self.mov_rr(RCX, R14);
        self.mov_ri64(RAX, target_addr as u64);
        self.code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x08]);
        self.code.extend_from_slice(&[0xFF, 0xD0]); // call rax
        self.code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x08]);
        self.code.extend_from_slice(&[0x41, 0x80, 0x3E, 0x00]);
        self.jcc_bail(Cond::Ne);
        if let Some(rslot) = ret_slot {
            self.write_slot(rslot, RAX);
        }
        Some(())
    }

    fn tail_call_native(
        &mut self,
        callee_slots: usize,
        target_addr: usize,
        arg_slots: &[u16],
        param_slots: &[u16],
    ) -> Option<()> {
        const STAGE: [u8; 6] = [RAX, RCX, RDX, RSI, R8, R9];
        if arg_slots.len() > STAGE.len() {
            return None;
        }
        let callee_bytes = i32::try_from(callee_slots * 8).ok()?;
        self.mov_rr(RDX, RBX);
        self.rex_w(0, RDX);
        self.code.push(0x81);
        self.modrm(3, 0, RDX);
        self.emit_i32(callee_bytes);
        self.cmp_rr(RDX, R12);
        self.jcc_bail(Cond::Ugt);
        for (k, &arg) in arg_slots.iter().enumerate() {
            self.ldr_slot(STAGE[k], arg);
        }
        for (k, &param) in param_slots.iter().enumerate().take(arg_slots.len()) {
            let off = (param as i32) * 8;
            self.rex_w(STAGE[k], RBX);
            self.code.push(0x89);
            self.modrm(2, STAGE[k], RBX);
            self.emit_i32(off);
        }
        self.mov_rr(RDI, RBX);
        self.mov_rr(RSI, R12);
        self.mov_rr(RDX, R13);
        self.mov_rr(RCX, R14);
        self.mov_ri64(RAX, target_addr as u64);
        self.emit_restore_frame();
        self.code.extend_from_slice(&[0xFF, 0xE0]); // jmp rax
        Some(())
    }

    fn call_c(
        &mut self,
        target_addr: usize,
        arg_slots: &[u16],
        pass_bail: bool,
        ret_slot: Option<u16>,
    ) -> Option<()> {
        const ARG_REGS: [u8; 6] = [RDI, RSI, RDX, RCX, R8, R9];
        let total_args = arg_slots.len() + usize::from(pass_bail);
        if total_args > ARG_REGS.len() || self.pinned.len() > 1 {
            return None;
        }
        for (k, &arg) in arg_slots.iter().enumerate() {
            self.ldr_slot(ARG_REGS[k], arg);
        }
        if pass_bail {
            self.mov_rr(ARG_REGS[arg_slots.len()], R14);
        }
        self.mov_ri64(RAX, target_addr as u64);
        self.code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x08]); // sub rsp, 8
        self.code.extend_from_slice(&[0xFF, 0xD0]); // call rax
        self.code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x08]); // add rsp, 8
        if pass_bail {
            self.code.extend_from_slice(&[0x41, 0x80, 0x3E, 0x00]); // cmp byte ptr [r14], 0
            self.jcc_bail(Cond::Ne);
        }
        if let Some(rslot) = ret_slot {
            self.write_slot(rslot, RAX);
        }
        Some(())
    }

    fn alloca_const(&mut self, dst: u16, bytes: u32, alloc_fn: extern "C" fn(usize) -> usize) {
        let save_leaf = self.pinned.len() > 1;
        if save_leaf {
            self.code.extend_from_slice(&[0x41, 0x50, 0x41, 0x51, 0x41, 0x52, 0x41, 0x53]); // push r8..r11
        }
        self.mov_ri64(RDI, bytes as u64);
        self.mov_ri64(RAX, alloc_fn as *const () as usize as u64);
        self.code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x08]);
        self.code.extend_from_slice(&[0xFF, 0xD0]); // call rax
        self.code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x08]);
        if save_leaf {
            self.code.extend_from_slice(&[0x41, 0x5B, 0x41, 0x5A, 0x41, 0x59, 0x41, 0x58]); // pop r11..r8
        }
        self.write_slot(dst, RAX);
    }

    fn alloca_dyn(&mut self, dst: u16, count: u16, each: u32, alloc_fn: extern "C" fn(usize) -> usize) {
        self.ldr_slot(RDI, count);
        self.mov_ri64(RCX, each as u64);
        self.imul_rr(RDI, RCX);
        self.alu_rr(0x85, RDI, RDI);
        self.jcc_bail(Cond::Slt);
        let save_leaf = self.pinned.len() > 1;
        if save_leaf {
            self.code.extend_from_slice(&[0x41, 0x50, 0x41, 0x51, 0x41, 0x52, 0x41, 0x53]); // push r8..r11
        }
        self.mov_ri64(RAX, alloc_fn as *const () as usize as u64);
        self.code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x08]);
        self.code.extend_from_slice(&[0xFF, 0xD0]);
        self.code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x08]);
        if save_leaf {
            self.code.extend_from_slice(&[0x41, 0x5B, 0x41, 0x5A, 0x41, 0x59, 0x41, 0x58]); // pop r11..r8
        }
        self.write_slot(dst, RAX);
    }

    fn ret(&mut self, src: Option<u16>) {
        if let Some(s) = src {
            self.ldr_slot(RAX, s);
        } else {
            self.mov_ri64(RAX, 0);
        }
        self.emit_epilogue();
    }

    fn finish_bytes(mut self) -> Option<Vec<u8>> {
        if !self.bail_fixups.is_empty() {
            // one stub for each op that gives up: it names the op (`rax`) and goes to the part they share
            let mut stubs: Vec<(usize, usize, usize)> = Vec::new();
            for (at, op) in std::mem::take(&mut self.bail_fixups) {
                let stub = match stubs.iter().find(|&&(o, ..)| o == op) {
                    Some(&(_, stub, _)) => stub,
                    None => {
                        let stub = self.code.len();
                        self.mov_ri64(RAX, op as u64);
                        self.code.push(0xE9); // jmp common
                        stubs.push((op, stub, self.code.len()));
                        self.emit_i32(0);
                        stub
                    }
                };
                Self::patch_rel32(&mut self.code, at, stub)?;
            }
            let common = self.code.len();
            for (_, _, jump) in stubs {
                Self::patch_rel32(&mut self.code, jump, common)?;
            }
            // then the part they share, last: write the registers back, report, raise the flag, return
            if let Some(give_up) = self.give_up {
                for slot in 0..give_up.slots as u16 {
                    if let Some(r) = self.reg_of(slot) {
                        self.str_mem(r, slot);
                    }
                }
                self.mov_ri64(RDI, give_up.context as u64);
                self.mov_rr(RSI, RAX);
                self.mov_rr(RDX, RBX);
                self.mov_ri64(RAX, give_up.hook as usize as u64);
                self.code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x08]); // sub rsp, 8
                self.code.extend_from_slice(&[0xFF, 0xD0]); // call rax
                self.code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x08]); // add rsp, 8
            }
            // mov byte ptr [r14], 1; xor eax, eax; epilogue
            self.code.extend_from_slice(&[0x41, 0xC6, 0x06, 0x01]);
            self.mov_ri64(RAX, 0);
            self.emit_epilogue();
        }
        for f in &self.fixups {
            let target_byte = *self.op_offsets.get(f.target_op)?;
            Self::patch_rel32(&mut self.code, f.at, target_byte)?;
        }
        Some(self.code)
    }
}
