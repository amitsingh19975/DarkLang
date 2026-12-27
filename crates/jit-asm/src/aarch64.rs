//! AArch64 (`arm64`) [`MacroAsm`] backend (macOS Apple Silicon & Linux ARM64).
//!
//! Register layout:
//! - `x19`: `regs: *mut i64`
//! - `x20`: `limit: *const i64`
//! - `x21`: `depth: usize`
//! - `x22`: `bail: *mut u8`
//! - `x23..x28`: pinned scalar slots `0..6` (callee-saved, survive calls & allocas)
//! - `x4..x8, x15`: pinned scalar slots `6..12` for leaf functions (no calls/allocas)
//! - `x9..x14`: scratch GPRs
//! - `d0..d2`: scratch `f64` registers

use crate::{GiveUp, Cond, EdgeMoves, FCond, MacroAsm, ShiftDiv, SimdBinOp, SimdKind};

const COND_EQ: u32 = 0;
const COND_NE: u32 = 1;
const COND_HS: u32 = 2;
const COND_LO: u32 = 3;
const COND_MI: u32 = 4;
const COND_PL: u32 = 5;
const COND_VS: u32 = 6;
const COND_VC: u32 = 7;
const COND_HI: u32 = 8;
const COND_LS: u32 = 9;
const COND_GE: u32 = 10;
const COND_LT: u32 = 11;
const COND_GT: u32 = 12;
const COND_LE: u32 = 13;

const PINNED_CALLEE: [u32; 6] = [23, 24, 25, 26, 27, 28];
const PINNED_LEAF: [u32; 12] = [23, 24, 25, 26, 27, 28, 4, 5, 6, 7, 8, 15];
const FP_PINNED_CALLEE: [u32; 8] = [8, 9, 10, 11, 12, 13, 14, 15];
const FP_PINNED_LEAF: [u32; 16] = [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23];

fn map_cond(c: Cond) -> u32 {
    match c {
        Cond::Eq => COND_EQ,
        Cond::Ne => COND_NE,
        Cond::Slt => COND_LT,
        Cond::Sle => COND_LE,
        Cond::Sgt => COND_GT,
        Cond::Sge => COND_GE,
        Cond::Ult => COND_LO,
        Cond::Ule => COND_LS,
        Cond::Ugt => COND_HI,
        Cond::Uge => COND_HS,
    }
}

enum FixupKind {
    B,
    BCond(u32),
    Cbz(u32),
    Cbnz(u32),
}

struct Fixup {
    at: usize,
    target_op: usize,
    kind: FixupKind,
}

/// AArch64 baseline macro-assembler.
pub struct AArch64Backend {
    code: Vec<u32>,
    op_offsets: Vec<usize>,
    fixups: Vec<Fixup>,
    /// Where the code leaves to give up, and the op each such place is in.
    bail_fixups: Vec<(usize, FixupKind, usize)>,
    current_op: usize,
    give_up: Option<GiveUp>,
    entry_word: usize,
    pinned: &'static [u32],
    gpr_map: Vec<u8>,
    fp_map: Vec<u8>,
    has_fp_saved: bool,
    has_fp_leaf: bool,
}

impl AArch64Backend {
    #[inline(always)]
    fn emit(&mut self, insn: u32) {
        self.code.push(insn);
    }

    #[inline(always)]
    fn reg_of(&self, slot: u16) -> Option<u32> {
        if !self.gpr_map.is_empty() {
            let r = *self.gpr_map.get(slot as usize)?;
            return (r != 0xFF).then_some(r as u32);
        }
        self.pinned.get(slot as usize).copied()
    }

    #[inline(always)]
    fn fp_reg_of(&self, slot: u16) -> Option<u32> {
        let r = *self.fp_map.get(slot as usize)?;
        (r != 0xFF).then_some(r as u32)
    }

    #[inline(always)]
    fn read_slot(&mut self, slot: u16, scratch: u32) -> u32 {
        if let Some(r) = self.reg_of(slot) {
            r
        } else if let Some(d) = self.fp_reg_of(slot) {
            self.emit(0x9E66_0000 | (d << 5) | scratch); // fmov xscratch, d
            scratch
        } else {
            self.ldr_slot_mem(scratch, slot);
            scratch
        }
    }

    #[inline(always)]
    fn dst_reg(&self, slot: u16, scratch: u32) -> u32 {
        self.reg_of(slot).unwrap_or(scratch)
    }

    #[inline(always)]
    fn write_slot(&mut self, slot: u16, val_reg: u32) {
        if let Some(r) = self.reg_of(slot) {
            if r != val_reg {
                self.mov_reg(r, val_reg);
            }
        } else if let Some(d) = self.fp_reg_of(slot) {
            self.emit(0x9E67_0000 | (val_reg << 5) | d); // fmov d, xval
        } else {
            self.str_slot_mem(val_reg, slot);
        }
    }

    fn mov_reg(&mut self, xd: u32, xm: u32) {
        self.emit(0xAA00_03E0 | (xm << 16) | xd);
    }

    fn mov_imm64(&mut self, xd: u32, val: u64) {
        if val == 0 {
            self.emit(0xD280_0000 | xd);
            return;
        }
        if (!val) <= 0xFFFF {
            let imm = ((!val) as u32) & 0xFFFF;
            self.emit(0x9280_0000 | (imm << 5) | xd);
            return;
        }
        let mut first = true;
        for hw in 0..4u32 {
            let chunk = ((val >> (hw * 16)) & 0xFFFF) as u32;
            if chunk != 0 {
                if first {
                    self.emit(0xD280_0000 | (hw << 21) | (chunk << 5) | xd);
                    first = false;
                } else {
                    self.emit(0xF280_0000 | (hw << 21) | (chunk << 5) | xd);
                }
            }
        }
    }

    fn add_reg(&mut self, xd: u32, xn: u32, xm: u32) {
        self.emit(0x8B00_0000 | (xm << 16) | (xn << 5) | xd);
    }

    fn sub_reg(&mut self, xd: u32, xn: u32, xm: u32) {
        self.emit(0xCB00_0000 | (xm << 16) | (xn << 5) | xd);
    }

    fn mul_reg(&mut self, xd: u32, xn: u32, xm: u32) {
        self.emit(0x9B00_7C00 | (xm << 16) | (xn << 5) | xd);
    }

    fn and_reg(&mut self, xd: u32, xn: u32, xm: u32) {
        self.emit(0x8A00_0000 | (xm << 16) | (xn << 5) | xd);
    }

    fn orr_reg(&mut self, xd: u32, xn: u32, xm: u32) {
        self.emit(0xAA00_0000 | (xm << 16) | (xn << 5) | xd);
    }

    fn eor_reg(&mut self, xd: u32, xn: u32, xm: u32) {
        self.emit(0xCA00_0000 | (xm << 16) | (xn << 5) | xd);
    }

    fn add_imm(&mut self, xd: u32, xn: u32, imm: i64) {
        if (0..4096).contains(&imm) {
            self.emit(0x9100_0000 | ((imm as u32) << 10) | (xn << 5) | xd);
        } else if (-4095..0).contains(&imm) {
            self.emit(0xD100_0000 | (((-imm) as u32) << 10) | (xn << 5) | xd);
        } else {
            self.mov_imm64(12, imm as u64);
            self.add_reg(xd, xn, 12);
        }
    }

    fn sub_imm(&mut self, xd: u32, xn: u32, imm: i64) {
        self.add_imm(xd, xn, imm.wrapping_neg());
    }

    fn cmp_reg(&mut self, xn: u32, xm: u32) {
        self.emit(0xEB00_001F | (xm << 16) | (xn << 5));
    }

    fn cset(&mut self, xd: u32, cond: u32) {
        self.emit(0x9A9F_07E0 | (((cond ^ 1) & 0xF) << 12) | xd);
    }

    fn csel(&mut self, xd: u32, xn: u32, xm: u32, cond: u32) {
        self.emit(0x9A80_0000 | (xm << 16) | ((cond & 0xF) << 12) | (xn << 5) | xd);
    }

    fn asr_imm(&mut self, xd: u32, xn: u32, shift: u32) {
        self.emit(0x9340_FC00 | ((shift & 63) << 16) | (xn << 5) | xd);
    }

    fn lsr_imm(&mut self, xd: u32, xn: u32, shift: u32) {
        self.emit(0xD340_FC00 | ((shift & 63) << 16) | (xn << 5) | xd);
    }

    fn lsl_imm(&mut self, xd: u32, xn: u32, shift: u32) {
        self.emit(
            0xD340_0000
                | (((64 - shift) & 63) << 16)
                | (((63 - shift) & 63) << 10)
                | (xn << 5)
                | xd,
        );
    }

    fn ldr_slot_mem(&mut self, xt: u32, slot: u16) {
        if (slot as u32) < 4096 {
            self.emit(0xF940_0000 | ((slot as u32) << 10) | (19 << 5) | xt);
        } else {
            self.mov_imm64(13, (slot as u64) * 8);
            self.emit(0xF860_6800 | (13 << 16) | (19 << 5) | xt);
        }
    }

    fn str_slot_mem(&mut self, xt: u32, slot: u16) {
        if (slot as u32) < 4096 {
            self.emit(0xF900_0000 | ((slot as u32) << 10) | (19 << 5) | xt);
        } else {
            self.mov_imm64(13, (slot as u64) * 8);
            self.emit(0xF820_6800 | (13 << 16) | (19 << 5) | xt);
        }
    }

    fn ldr_slot(&mut self, xt: u32, slot: u16) {
        if let Some(r) = self.reg_of(slot) {
            if r != xt {
                self.mov_reg(xt, r);
            }
        } else if let Some(d) = self.fp_reg_of(slot) {
            self.emit(0x9E66_0000 | (d << 5) | xt);
        } else {
            self.ldr_slot_mem(xt, slot);
        }
    }

    fn ldr_f64_mem(&mut self, dt: u32, slot: u16) {
        if (slot as u32) < 4096 {
            self.emit(0xFD40_0000 | ((slot as u32) << 10) | (19 << 5) | dt);
        } else {
            self.ldr_slot_mem(13, slot);
            self.emit(0x9E67_0000 | (13 << 5) | dt);
        }
    }

    fn read_f64_slot(&mut self, slot: u16, scratch_d: u32) -> u32 {
        if let Some(d) = self.fp_reg_of(slot) {
            d
        } else {
            self.ldr_f64_slot(scratch_d, slot);
            scratch_d
        }
    }

    fn dst_f64_reg(&self, slot: u16, scratch_d: u32) -> u32 {
        self.fp_reg_of(slot).unwrap_or(scratch_d)
    }

    fn ldr_f64_slot(&mut self, dt: u32, slot: u16) {
        if let Some(d) = self.fp_reg_of(slot) {
            if d != dt {
                self.emit(0x1E60_4000 | (d << 5) | dt); // fmov dt, d
            }
        } else if let Some(r) = self.reg_of(slot) {
            self.emit(0x9E67_0000 | (r << 5) | dt);
        } else {
            self.ldr_f64_mem(dt, slot);
        }
    }

    fn str_f64_slot(&mut self, dt: u32, slot: u16) {
        if let Some(d) = self.fp_reg_of(slot) {
            if d != dt {
                self.emit(0x1E60_4000 | (dt << 5) | d); // fmov d, dt
            }
        } else if let Some(r) = self.reg_of(slot) {
            self.emit(0x9E66_0000 | (dt << 5) | r);
        } else if (slot as u32) < 4096 {
            self.emit(0xFD00_0000 | ((slot as u32) << 10) | (19 << 5) | dt);
        } else {
            self.emit(0x9E66_0000 | (dt << 5) | 13);
            self.str_slot_mem(13, slot);
        }
    }

    /// Loads the 128-bit vector in `(slot, slot + 1)` into NEON register `vt`.
    fn ldr_v128_slot(&mut self, vt: u32, slot: u16) {
        if self.reg_of(slot).is_none() && self.reg_of(slot + 1).is_none() {
            let byte_off = (slot as usize) * 8;
            if byte_off % 16 == 0 && (byte_off / 16) < 4096 {
                // LDR Qt, [x19, #(byte_off)]
                self.emit(0x3DC0_0000 | (((byte_off / 16) as u32) << 10) | (19 << 5) | vt);
                return;
            }
            if byte_off <= 255 {
                // LDUR Qt, [x19, #byte_off]
                self.emit(0x3CC0_0000 | ((byte_off as u32) << 12) | (19 << 5) | vt);
                return;
            }
        }
        let r0 = self.read_slot(slot, 9);
        let r1 = self.read_slot(slot + 1, 10);
        self.emit(0x4E08_1C00 | (r0 << 5) | vt); // ins vt.d[0], r0
        self.emit(0x4E18_1C00 | (r1 << 5) | vt); // ins vt.d[1], r1
    }

    /// Stores NEON register `vt` into `(slot, slot + 1)`.
    fn str_v128_slot(&mut self, vt: u32, slot: u16) {
        if self.reg_of(slot).is_none() && self.reg_of(slot + 1).is_none() {
            let byte_off = (slot as usize) * 8;
            if byte_off % 16 == 0 && (byte_off / 16) < 4096 {
                // STR Qt, [x19, #(byte_off)]
                self.emit(0x3D80_0000 | (((byte_off / 16) as u32) << 10) | (19 << 5) | vt);
                return;
            }
            if byte_off <= 255 {
                // STUR Qt, [x19, #byte_off]
                self.emit(0x3C80_0000 | ((byte_off as u32) << 12) | (19 << 5) | vt);
                return;
            }
        }
        let d0 = self.dst_reg(slot, 9);
        let d1 = self.dst_reg(slot + 1, 10);
        self.emit(0x4E08_3C00 | (vt << 5) | d0); // umov d0, vt.d[0]
        self.emit(0x4E18_3C00 | (vt << 5) | d1); // umov d1, vt.d[1]
        self.write_slot(slot, d0);
        self.write_slot(slot + 1, d1);
    }

    fn b_to(&mut self, target_op: usize) {
        let at = self.code.len();
        self.emit(0x1400_0000);
        self.fixups.push(Fixup { at, target_op, kind: FixupKind::B });
    }

    fn b_cond_to(&mut self, cond: u32, target_op: usize) {
        let at = self.code.len();
        self.emit(0x5400_0000 | (cond & 0xF));
        self.fixups.push(Fixup { at, target_op, kind: FixupKind::BCond(cond) });
    }

    fn b_cond_bail(&mut self, cond: u32) {
        let at = self.code.len();
        self.emit(0x5400_0000 | (cond & 0xF));
        self.bail_fixups.push((at, FixupKind::BCond(cond), self.current_op));
    }

    fn cbz_bail(&mut self, xt: u32) {
        let at = self.code.len();
        self.emit(0xB400_0000 | xt);
        self.bail_fixups.push((at, FixupKind::Cbz(xt), self.current_op));
    }

    fn emit_restore_frame(&mut self) {
        if self.has_fp_saved {
            self.emit(0x6D43_3FEE); // ldp d14, d15, [sp, #48]
            self.emit(0x6D42_37EC); // ldp d12, d13, [sp, #32]
            self.emit(0x6D41_2FEA); // ldp d10, d11, [sp, #16]
            self.emit(0x6D40_27E8); // ldp d8, d9, [sp, #0]
            self.emit(0x9101_03FF); // add sp, sp, #64
        }
        self.emit(0xA945_6FFC); // ldp x28, x27, [sp, #80]
        self.emit(0xA944_67FA); // ldp x26, x25, [sp, #64]
        self.emit(0xA943_5FF8); // ldp x24, x23, [sp, #48]
        self.emit(0xA942_5BF5); // ldp x21, x22, [sp, #32]
        self.emit(0xA941_53F3); // ldp x19, x20, [sp, #16]
        self.emit(0xA8C6_7BFD); // ldp x29, x30, [sp], #96
    }

    fn emit_epilogue(&mut self) {
        self.emit_restore_frame();
        self.emit(0xD65F_03C0); // ret
    }

    fn emit_moves(&mut self, edge: EdgeMoves<'_>) -> Option<()> {
        let slice = edge.moves;
        if slice.len() == 1 {
            let (from, to) = slice[0];
            self.copy1(to, from);
        } else if slice.len() > 1 {
            if !edge.parallel {
                for &(from, to) in slice {
                    self.copy1(to, from);
                }
            } else if slice.len() <= 6 {
                for (k, &(from, to)) in slice.iter().enumerate() {
                    if self.fp_reg_of(from).is_some() && self.fp_reg_of(to).is_some() {
                        self.ldr_f64_slot(k as u32, from);
                    } else {
                        self.ldr_slot(9 + k as u32, from);
                    }
                }
                for (k, &(from, to)) in slice.iter().enumerate() {
                    if self.fp_reg_of(from).is_some() && self.fp_reg_of(to).is_some() {
                        self.str_f64_slot(k as u32, to);
                    } else {
                        self.write_slot(to, 9 + k as u32);
                    }
                }
            } else {
                return None;
            }
        }
        Some(())
    }

    fn patch_jump(slot: &mut u32, rel: i32, kind: &FixupKind) -> Option<()> {
        match *kind {
            FixupKind::B => {
                if !(-33_554_432..33_554_432).contains(&rel) {
                    return None;
                }
                *slot = 0x1400_0000 | ((rel as u32) & 0x03FF_FFFF);
            }
            FixupKind::BCond(cond) => {
                if !(-262_144..262_144).contains(&rel) {
                    return None;
                }
                *slot = 0x5400_0000 | (((rel as u32) & 0x7_FFFF) << 5) | (cond & 0xF);
            }
            FixupKind::Cbz(xt) => {
                if !(-262_144..262_144).contains(&rel) {
                    return None;
                }
                *slot = 0xB400_0000 | (((rel as u32) & 0x7_FFFF) << 5) | xt;
            }
            FixupKind::Cbnz(xt) => {
                if !(-262_144..262_144).contains(&rel) {
                    return None;
                }
                *slot = 0xB500_0000 | (((rel as u32) & 0x7_FFFF) << 5) | xt;
            }
        }
        Some(())
    }
}

impl MacroAsm for AArch64Backend {
    const FRAME_BYTES: usize = 160;

    fn new(op_count: usize, is_leaf: bool) -> Self {
        Self {
            code: Vec::with_capacity(op_count * 6 + 32),
            op_offsets: vec![0; op_count],
            fixups: Vec::new(),
            bail_fixups: Vec::new(),
            current_op: 0,
            give_up: None,
            entry_word: 0,
            pinned: if is_leaf { &PINNED_LEAF } else { &PINNED_CALLEE },
            gpr_map: Vec::new(),
            fp_map: Vec::new(),
            has_fp_saved: false,
            has_fp_leaf: false,
        }
    }

    fn set_float_slots(&mut self, float_slots: &[u16], total_slots: usize) {
        if float_slots.is_empty() || total_slots == 0 {
            return;
        }
        let is_leaf = self.pinned.len() > 6;
        let fp_pool: &[u32] = if is_leaf { &FP_PINNED_LEAF } else { &FP_PINNED_CALLEE };
        self.fp_map = vec![0xFF; total_slots];
        self.gpr_map = vec![0xFF; total_slots];
        let mut fp_idx = 0usize;
        for &slot in float_slots {
            if (slot as usize) < total_slots && self.fp_map[slot as usize] == 0xFF && fp_idx < fp_pool.len() {
                self.fp_map[slot as usize] = fp_pool[fp_idx] as u8;
                fp_idx += 1;
            }
        }
        self.has_fp_saved = fp_idx > 0;
        self.has_fp_leaf = is_leaf && fp_idx > 8;
        let mut gpr_idx = 0usize;
        for slot in 0..total_slots {
            if self.fp_map[slot] == 0xFF && gpr_idx < self.pinned.len() {
                self.gpr_map[slot] = self.pinned[gpr_idx] as u8;
                gpr_idx += 1;
            }
        }
    }

    fn emit_prologue(&mut self, param_slots: &[u16]) {
        self.entry_word = self.code.len();
        self.emit(0xA9BA_7BFD); // stp x29, x30, [sp, #-96]!
        self.emit(0xA901_53F3); // stp x19, x20, [sp, #16]
        self.emit(0xA902_5BF5); // stp x21, x22, [sp, #32]
        self.emit(0xA903_5FF8); // stp x24, x23, [sp, #48]
        self.emit(0xA904_67FA); // stp x26, x25, [sp, #64]
        self.emit(0xA905_6FFC); // stp x28, x27, [sp, #80]
        if self.has_fp_saved {
            self.emit(0xD101_03FF); // sub sp, sp, #64
            self.emit(0x6D00_27E8); // stp d8, d9, [sp, #0]
            self.emit(0x6D01_2FEA); // stp d10, d11, [sp, #16]
            self.emit(0x6D02_37EC); // stp d12, d13, [sp, #32]
            self.emit(0x6D03_3FEE); // stp d14, d15, [sp, #48]
        }
        self.mov_reg(19, 0);
        self.mov_reg(20, 1);
        self.mov_reg(21, 2);
        self.mov_reg(22, 3);
        for &slot in param_slots {
            if let Some(reg) = self.reg_of(slot) {
                self.ldr_slot_mem(reg, slot);
            } else if let Some(d) = self.fp_reg_of(slot) {
                self.ldr_f64_mem(d, slot);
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
        let rd = self.dst_reg(dst, 9);
        self.mov_imm64(rd, val as u64);
        self.write_slot(dst, rd);
    }

    fn add64(&mut self, dst: u16, a: u16, b: u16) {
        let ra = self.read_slot(a, 9);
        let rb = self.read_slot(b, 10);
        let rd = self.dst_reg(dst, 9);
        self.add_reg(rd, ra, rb);
        self.write_slot(dst, rd);
    }

    fn sub64(&mut self, dst: u16, a: u16, b: u16) {
        let ra = self.read_slot(a, 9);
        let rb = self.read_slot(b, 10);
        let rd = self.dst_reg(dst, 9);
        self.sub_reg(rd, ra, rb);
        self.write_slot(dst, rd);
    }

    fn mul64(&mut self, dst: u16, a: u16, b: u16) {
        let ra = self.read_slot(a, 9);
        let rb = self.read_slot(b, 10);
        let rd = self.dst_reg(dst, 9);
        self.mul_reg(rd, ra, rb);
        self.write_slot(dst, rd);
    }

    fn add64_imm(&mut self, dst: u16, a: u16, imm: i64) {
        let ra = self.read_slot(a, 9);
        let rd = self.dst_reg(dst, 9);
        self.add_imm(rd, ra, imm);
        self.write_slot(dst, rd);
    }

    fn sub64_imm(&mut self, dst: u16, a: u16, imm: i64) {
        let ra = self.read_slot(a, 9);
        let rd = self.dst_reg(dst, 9);
        self.sub_imm(rd, ra, imm);
        self.write_slot(dst, rd);
    }

    fn mul64_imm(&mut self, dst: u16, a: u16, imm: i64) {
        let ra = self.read_slot(a, 9);
        self.mov_imm64(10, imm as u64);
        let rd = self.dst_reg(dst, 9);
        self.mul_reg(rd, ra, 10);
        self.write_slot(dst, rd);
    }

    fn div_pow2(&mut self, kind: ShiftDiv, dst: u16, a: u16, shift: u8) {
        let s = shift as u32;
        self.ldr_slot(9, a);
        match kind {
            ShiftDiv::SDiv => {
                self.asr_imm(10, 9, 63);
                self.mov_imm64(11, (1u64 << s) - 1);
                self.and_reg(10, 10, 11);
                self.add_reg(9, 9, 10);
                self.asr_imm(9, 9, s);
            }
            ShiftDiv::SRem => {
                self.asr_imm(10, 9, 63);
                self.mov_imm64(11, (1u64 << s) - 1);
                self.and_reg(10, 10, 11);
                self.add_reg(10, 9, 10);
                self.asr_imm(10, 10, s);
                self.lsl_imm(10, 10, s);
                self.sub_reg(9, 9, 10);
            }
            ShiftDiv::UDiv => self.lsr_imm(9, 9, s),
            ShiftDiv::URem => {
                self.mov_imm64(10, (1u64 << s) - 1);
                self.and_reg(9, 9, 10);
            }
        }
        self.write_slot(dst, 9);
    }

    fn and64(&mut self, dst: u16, a: u16, b: u16) {
        let ra = self.read_slot(a, 9);
        let rb = self.read_slot(b, 10);
        let rd = self.dst_reg(dst, 9);
        self.and_reg(rd, ra, rb);
        self.write_slot(dst, rd);
    }

    fn or64(&mut self, dst: u16, a: u16, b: u16) {
        let ra = self.read_slot(a, 9);
        let rb = self.read_slot(b, 10);
        let rd = self.dst_reg(dst, 9);
        self.orr_reg(rd, ra, rb);
        self.write_slot(dst, rd);
    }

    fn xor64(&mut self, dst: u16, a: u16, b: u16) {
        let ra = self.read_slot(a, 9);
        let rb = self.read_slot(b, 10);
        let rd = self.dst_reg(dst, 9);
        self.eor_reg(rd, ra, rb);
        self.write_slot(dst, rd);
    }

    fn cmp64(&mut self, cond: Cond, dst: u16, a: u16, b: u16) {
        let ra = self.read_slot(a, 9);
        let rb = self.read_slot(b, 10);
        self.cmp_reg(ra, rb);
        let rd = self.dst_reg(dst, 9);
        self.cset(rd, map_cond(cond));
        self.write_slot(dst, rd);
    }

    fn sext64(&mut self, dst: u16, src: u16, bits: u8) {
        if bits >= 64 {
            self.copy1(dst, src);
            return;
        }
        let shift = (64 - bits) as u32;
        let rs = self.read_slot(src, 9);
        let rd = self.dst_reg(dst, 9);
        self.lsl_imm(rd, rs, shift);
        self.asr_imm(rd, rd, shift);
        self.write_slot(dst, rd);
    }

    fn fadd64(&mut self, dst: u16, a: u16, b: u16) {
        let da = self.read_f64_slot(a, 0);
        let db = self.read_f64_slot(b, 1);
        let dd = self.dst_f64_reg(dst, 0);
        self.emit(0x1E60_2800 | (db << 16) | (da << 5) | dd);
        self.str_f64_slot(dd, dst);
    }

    fn fsub64(&mut self, dst: u16, a: u16, b: u16) {
        let da = self.read_f64_slot(a, 0);
        let db = self.read_f64_slot(b, 1);
        let dd = self.dst_f64_reg(dst, 0);
        self.emit(0x1E60_3800 | (db << 16) | (da << 5) | dd);
        self.str_f64_slot(dd, dst);
    }

    fn fmul64(&mut self, dst: u16, a: u16, b: u16) {
        let da = self.read_f64_slot(a, 0);
        let db = self.read_f64_slot(b, 1);
        let dd = self.dst_f64_reg(dst, 0);
        self.emit(0x1E60_0800 | (db << 16) | (da << 5) | dd);
        self.str_f64_slot(dd, dst);
    }

    fn fdiv64(&mut self, dst: u16, a: u16, b: u16) {
        let da = self.read_f64_slot(a, 0);
        let db = self.read_f64_slot(b, 1);
        let dd = self.dst_f64_reg(dst, 0);
        self.emit(0x1E60_1800 | (db << 16) | (da << 5) | dd);
        self.str_f64_slot(dd, dst);
    }

    fn fmul_add64(&mut self, dst: u16, a: u16, b: u16, c: u16) {
        let da = self.read_f64_slot(a, 0);
        let db = self.read_f64_slot(b, 1);
        let dc = self.read_f64_slot(c, 2);
        let dd = self.dst_f64_reg(dst, 0);
        self.emit(0x1E60_0800 | (db << 16) | (da << 5)); // fmul d0, da, db
        self.emit(0x1E60_2800 | (dc << 16) | dd); // fadd dd, d0, dc
        self.str_f64_slot(dd, dst);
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
        let da = self.read_f64_slot(a, 0);
        let db = self.read_f64_slot(b, 1);
        self.emit(0x1E60_2000 | (db << 16) | (da << 5)); // fcmp da, db
        let rd = self.dst_reg(dst, 9);
        match cond {
            FCond::Ord => self.cset(rd, COND_VC),
            FCond::Uno => self.cset(rd, COND_VS),
            FCond::Oeq => self.cset(rd, COND_EQ),
            FCond::Ogt => self.cset(rd, COND_GT),
            FCond::Oge => self.cset(rd, COND_GE),
            FCond::Olt => self.cset(rd, COND_MI),
            FCond::Ole => self.cset(rd, COND_LS),
            FCond::Ugt => self.cset(rd, COND_HI),
            FCond::Uge => self.cset(rd, COND_PL),
            FCond::Ult => self.cset(rd, COND_LT),
            FCond::Ule => self.cset(rd, COND_LE),
            FCond::Une => self.cset(rd, COND_NE),
            FCond::One => {
                self.cset(9, COND_NE);
                self.cset(10, COND_VC);
                self.and_reg(rd, 9, 10);
            }
            FCond::Ueq => {
                self.cset(9, COND_EQ);
                self.cset(10, COND_VS);
                self.orr_reg(rd, 9, 10);
            }
            FCond::False | FCond::True => unreachable!(),
        }
        self.write_slot(dst, rd);
    }

    fn f64_to_f32_bits(&mut self, dst: u16, src: u16) {
        self.ldr_f64_slot(0, src);
        self.emit(0x1E62_4000); // fcvt s0, d0
        let rd = self.dst_reg(dst, 9);
        self.emit(0x1E26_0000 | rd); // fmov wrd, s0
        self.write_slot(dst, rd);
    }

    fn div64(&mut self, kind: ShiftDiv, dst: u16, a: u16, b: u16) {
        let ra = self.read_slot(a, 9);
        let rb = self.read_slot(b, 10);
        let rd = self.dst_reg(dst, 9);
        match kind {
            ShiftDiv::SDiv => {
                self.emit(0x9AC0_0C00 | (rb << 16) | (ra << 5) | rd); // sdiv rd, ra, rb
            }
            ShiftDiv::UDiv => {
                self.emit(0x9AC0_0800 | (rb << 16) | (ra << 5) | rd); // udiv rd, ra, rb
            }
            ShiftDiv::SRem => {
                self.emit(0x9AC0_0C00 | (rb << 16) | (ra << 5) | 11); // sdiv x11, ra, rb
                self.emit(0x9B00_8000 | (rb << 16) | (ra << 10) | (11 << 5) | rd); // msub rd, x11, rb, ra
            }
            ShiftDiv::URem => {
                self.emit(0x9AC0_0800 | (rb << 16) | (ra << 5) | 11); // udiv x11, ra, rb
                self.emit(0x9B00_8000 | (rb << 16) | (ra << 10) | (11 << 5) | rd); // msub rd, x11, rb, ra
            }
        }
        self.write_slot(dst, rd);
    }

    fn shl64_imm(&mut self, dst: u16, a: u16, by: u8) {
        if by == 0 {
            self.copy1(dst, a);
            return;
        }
        let ra = self.read_slot(a, 9);
        let rd = self.dst_reg(dst, 9);
        let immr = (64 - by as u32) & 63;
        let imms = 63 - by as u32;
        self.emit(0xD340_0000 | (immr << 16) | (imms << 10) | (ra << 5) | rd); // lsl rd, ra, #by
        self.write_slot(dst, rd);
    }

    fn lshr64_imm(&mut self, dst: u16, a: u16, by: u8) {
        if by == 0 {
            self.copy1(dst, a);
            return;
        }
        let ra = self.read_slot(a, 9);
        let rd = self.dst_reg(dst, 9);
        self.emit(0xD340_FC00 | ((by as u32) << 16) | (ra << 5) | rd); // lsr rd, ra, #by
        self.write_slot(dst, rd);
    }

    fn ashr64_imm(&mut self, dst: u16, a: u16, by: u8) {
        if by == 0 {
            self.copy1(dst, a);
            return;
        }
        let ra = self.read_slot(a, 9);
        let rd = self.dst_reg(dst, 9);
        self.emit(0x9340_FC00 | ((by as u32) << 16) | (ra << 5) | rd); // asr rd, ra, #by
        self.write_slot(dst, rd);
    }

    fn shl64(&mut self, dst: u16, a: u16, b: u16) {
        let ra = self.read_slot(a, 9);
        let rb = self.read_slot(b, 10);
        let rd = self.dst_reg(dst, 9);
        self.emit(0x9AC0_2000 | (rb << 16) | (ra << 5) | rd); // lslv rd, ra, rb
        self.write_slot(dst, rd);
    }

    fn lshr64(&mut self, dst: u16, a: u16, b: u16) {
        let ra = self.read_slot(a, 9);
        let rb = self.read_slot(b, 10);
        let rd = self.dst_reg(dst, 9);
        self.emit(0x9AC0_2400 | (rb << 16) | (ra << 5) | rd); // lsrv rd, ra, rb
        self.write_slot(dst, rd);
    }

    fn ashr64(&mut self, dst: u16, a: u16, b: u16) {
        let ra = self.read_slot(a, 9);
        let rb = self.read_slot(b, 10);
        let rd = self.dst_reg(dst, 9);
        self.emit(0x9AC0_2800 | (rb << 16) | (ra << 5) | rd); // asrv rd, ra, rb
        self.write_slot(dst, rd);
    }

    fn smulh64(&mut self, dst: u16, a: u16, b: u16) {
        let ra = self.read_slot(a, 9);
        let rb = self.read_slot(b, 10);
        let rd = self.dst_reg(dst, 9);
        self.emit(0x9B40_7C00 | (rb << 16) | (ra << 5) | rd); // smulh rd, ra, rb
        self.write_slot(dst, rd);
    }

    fn umulh64(&mut self, dst: u16, a: u16, b: u16) {
        let ra = self.read_slot(a, 9);
        let rb = self.read_slot(b, 10);
        let rd = self.dst_reg(dst, 9);
        self.emit(0x9BC0_7C00 | (rb << 16) | (ra << 5) | rd); // umulh rd, ra, rb
        self.write_slot(dst, rd);
    }

    fn bail_if_zero(&mut self, cond: u16) {
        let rc = self.read_slot(cond, 9);
        self.cbz_bail(rc);
    }

    fn f32_bits_to_f64(&mut self, dst: u16, src: u16) {
        let rs = self.read_slot(src, 9);
        self.emit(0x1E27_0000 | (rs << 5)); // fmov s0, wrs
        self.emit(0x1E22_C000); // fcvt d0, s0
        self.str_f64_slot(0, dst);
    }

    fn itof64(&mut self, signed: bool, dst: u16, src: u16) {
        let rs = self.read_slot(src, 9);
        let op = if signed { 0x9E62_0000 } else { 0x9E63_0000 }; // scvtf / ucvtf d0, xrs
        self.emit(op | (rs << 5));
        self.str_f64_slot(0, dst);
    }

    fn ftoi64(&mut self, signed: bool, dst: u16, src: u16) {
        self.ldr_f64_slot(0, src);
        let rd = self.dst_reg(dst, 9);
        let op = if signed { 0x9E78_0000 } else { 0x9E79_0000 }; // fcvtzs / fcvtzu xrd, d0
        self.emit(op | rd);
        self.write_slot(dst, rd);
    }

    fn select64(&mut self, dst: u16, cond: u16, a: u16, b: u16) {
        let rc = self.read_slot(cond, 9);
        let ra = self.read_slot(a, 10);
        let rb = self.read_slot(b, 11);
        self.emit(0xF240_001F | (rc << 5)); // tst rc, #1
        let rd = self.dst_reg(dst, 9);
        self.csel(rd, ra, rb, COND_NE);
        self.write_slot(dst, rd);
    }

    fn offset(&mut self, dst: u16, base: u16, count: u16, step: i64) {
        let rb = self.read_slot(base, 9);
        let rc = self.read_slot(count, 10);
        self.mov_imm64(11, step as u64);
        let rd = self.dst_reg(dst, 9);
        self.emit(0x9B00_0000 | (11 << 16) | (rb << 10) | (rc << 5) | rd);
        self.write_slot(dst, rd);
    }

    fn copy1(&mut self, dst: u16, src: u16) {
        if let Some(ds) = self.fp_reg_of(src) {
            if let Some(dd) = self.fp_reg_of(dst) {
                if ds != dd {
                    self.emit(0x1E60_4000 | (ds << 5) | dd); // fmov dd, ds
                }
                return;
            }
        }
        let rs = self.read_slot(src, 9);
        self.write_slot(dst, rs);
    }

    fn store_reg_mem(&mut self, offset_slots: usize, src: u16) {
        let rs = self.read_slot(src, 9);
        self.str_slot_mem(rs, offset_slots as u16);
    }

    fn load_reg_mem(&mut self, dst: u16, offset_slots: usize) {
        let rd = self.dst_reg(dst, 9);
        self.ldr_slot_mem(rd, offset_slots as u16);
        self.write_slot(dst, rd);
    }

    fn copy_regs_ptr(&mut self, dst: u16) {
        self.write_slot(dst, 19);
    }

    fn load8(&mut self, dst: u16, addr: u16) {
        let ra = self.read_slot(addr, 9);
        let rd = self.dst_reg(dst, 9);
        self.emit(0x3940_0000 | (ra << 5) | rd);
        self.write_slot(dst, rd);
    }

    fn load16(&mut self, dst: u16, addr: u16) {
        let ra = self.read_slot(addr, 9);
        let rd = self.dst_reg(dst, 9);
        self.emit(0x7940_0000 | (ra << 5) | rd); // ldrh wrd, [ra]
        self.write_slot(dst, rd);
    }

    fn load32(&mut self, dst: u16, addr: u16) {
        let ra = self.read_slot(addr, 9);
        let rd = self.dst_reg(dst, 9);
        self.emit(0xB940_0000 | (ra << 5) | rd); // ldr wrd, [ra]
        self.write_slot(dst, rd);
    }

    fn load64(&mut self, dst: u16, addr: u16) {
        let ra = self.read_slot(addr, 9);
        if let Some(dd) = self.fp_reg_of(dst) {
            self.emit(0xFD40_0000 | (ra << 5) | dd); // ldr dd, [ra]
            return;
        }
        let rd = self.dst_reg(dst, 9);
        self.emit(0xF940_0000 | (ra << 5) | rd);
        self.write_slot(dst, rd);
    }

    fn load_idx1(&mut self, dst: u16, base: u16, idx: u16) {
        let rb = self.read_slot(base, 9);
        let ri = self.read_slot(idx, 10);
        let rd = self.dst_reg(dst, 9);
        self.emit(0x3860_6800 | (ri << 16) | (rb << 5) | rd);
        self.write_slot(dst, rd);
    }

    fn load_idx8(&mut self, dst: u16, base: u16, idx: u16) {
        let rb = self.read_slot(base, 9);
        let ri = self.read_slot(idx, 10);
        if let Some(dd) = self.fp_reg_of(dst) {
            self.emit(0xFC60_7800 | (ri << 16) | (rb << 5) | dd); // ldr dd, [rb, ri, lsl #3]
            return;
        }
        let rd = self.dst_reg(dst, 9);
        self.emit(0xF860_7800 | (ri << 16) | (rb << 5) | rd);
        self.write_slot(dst, rd);
    }

    fn store8(&mut self, val: u16, addr: u16) {
        let rv = self.read_slot(val, 9);
        let ra = self.read_slot(addr, 10);
        self.emit(0x3900_0000 | (ra << 5) | rv);
    }

    fn store16(&mut self, val: u16, addr: u16) {
        let rv = self.read_slot(val, 9);
        let ra = self.read_slot(addr, 10);
        self.emit(0x7900_0000 | (ra << 5) | rv); // strh wrv, [ra]
    }

    fn store32(&mut self, val: u16, addr: u16) {
        let rv = self.read_slot(val, 9);
        let ra = self.read_slot(addr, 10);
        self.emit(0xB900_0000 | (ra << 5) | rv); // str wrv, [ra]
    }

    fn store64(&mut self, val: u16, addr: u16) {
        if let Some(dv) = self.fp_reg_of(val) {
            let ra = self.read_slot(addr, 10);
            self.emit(0xFD00_0000 | (ra << 5) | dv); // str dv, [ra]
            return;
        }
        let rv = self.read_slot(val, 9);
        let ra = self.read_slot(addr, 10);
        self.emit(0xF900_0000 | (ra << 5) | rv);
    }

    fn store_idx1(&mut self, val: u16, base: u16, idx: u16) {
        let rv = self.read_slot(val, 9);
        let rb = self.read_slot(base, 10);
        let ri = self.read_slot(idx, 11);
        self.emit(0x3820_6800 | (ri << 16) | (rb << 5) | rv);
    }

    fn store_idx8(&mut self, val: u16, base: u16, idx: u16) {
        if let Some(dv) = self.fp_reg_of(val) {
            let rb = self.read_slot(base, 10);
            let ri = self.read_slot(idx, 11);
            self.emit(0xFC20_7800 | (ri << 16) | (rb << 5) | dv); // str dv, [rb, ri, lsl #3]
            return;
        }
        let rv = self.read_slot(val, 9);
        let rb = self.read_slot(base, 10);
        let ri = self.read_slot(idx, 11);
        self.emit(0xF820_7800 | (ri << 16) | (rb << 5) | rv);
    }

    fn load_agg2(&mut self, dst: u16, addr: u16, off1: u16) {
        self.ldr_slot(9, addr);
        self.emit(0xF940_012A);
        self.write_slot(dst, 10);
        self.add_imm(9, 9, off1 as i64);
        self.emit(0xF940_012A);
        self.write_slot(dst + 1, 10);
    }

    fn store_agg2(&mut self, val: u16, addr: u16, off1: u16) {
        self.ldr_slot(9, addr);
        let v0 = self.read_slot(val, 10);
        self.emit(0xF900_0120 | v0);
        self.add_imm(9, 9, off1 as i64);
        let v1 = self.read_slot(val + 1, 10);
        self.emit(0xF900_0120 | v1);
    }

    fn simd_load(&mut self, kind: SimdKind, dst: u16, addr: u16) {
        let ra = self.read_slot(addr, 9);
        let chunks = kind.chunks128();
        for c in 0..chunks {
            let imm12 = c as u32;
            self.emit(0x3DC0_0000 | (imm12 << 10) | (ra << 5)); // ldr q0, [ra, #(c*16)]
            self.str_v128_slot(0, dst + (c * 2) as u16);
        }
    }

    fn simd_store(&mut self, kind: SimdKind, val: u16, addr: u16) {
        let ra = self.read_slot(addr, 9);
        let chunks = kind.chunks128();
        for c in 0..chunks {
            self.ldr_v128_slot(0, val + (c * 2) as u16);
            let imm12 = c as u32;
            self.emit(0x3D80_0000 | (imm12 << 10) | (ra << 5)); // str q0, [ra, #(c*16)]
        }
    }

    fn simd_splat(&mut self, kind: SimdKind, dst: u16, scalar: u16) {
        let rs = self.read_slot(scalar, 9);
        match kind.chunk128() {
            SimdKind::I8x16 => self.emit(0x4E01_0C00 | (rs << 5)), // dup v0.16b, wrs
            SimdKind::I16x8 => self.emit(0x4E02_0C00 | (rs << 5)), // dup v0.8h, wrs
            SimdKind::I32x4 | SimdKind::F32x4 => self.emit(0x4E04_0C00 | (rs << 5)), // dup v0.4s, wrs
            SimdKind::I64x2 | SimdKind::F64x2 => self.emit(0x4E08_0C00 | (rs << 5)), // dup v0.2d, xrs
            _ => unreachable!(),
        }
        for c in 0..kind.chunks128() {
            self.str_v128_slot(0, dst + (c * 2) as u16);
        }
    }

    fn simd_binop(&mut self, kind: SimdKind, op: SimdBinOp, dst: u16, a: u16, b: u16) -> Option<()> {
        let ckind = kind.chunk128();
        let chunks = kind.chunks128();
        if ckind == SimdKind::I64x2 && op == SimdBinOp::Mul {
            for w in 0..kind.words() as u16 {
                self.mul64(dst + w, a + w, b + w);
            }
            return Some(());
        }
        for c in 0..chunks {
            let off = (c * 2) as u16;
            self.ldr_v128_slot(0, a + off);
            self.ldr_v128_slot(1, b + off);
            match (ckind, op) {
                (_, SimdBinOp::And) => self.emit(0x4E21_1C00), // and v0.16b, v0.16b, v1.16b
                (_, SimdBinOp::Or) => self.emit(0x4EA1_1C00),  // orr v0.16b, v0.16b, v1.16b
                (_, SimdBinOp::Xor) => self.emit(0x6E21_1C00), // eor v0.16b, v0.16b, v1.16b
                (SimdKind::I8x16, SimdBinOp::Add) => self.emit(0x4E21_8400),
                (SimdKind::I16x8, SimdBinOp::Add) => self.emit(0x4E61_8400),
                (SimdKind::I32x4, SimdBinOp::Add) => self.emit(0x4EA1_8400),
                (SimdKind::I64x2, SimdBinOp::Add) => self.emit(0x4EE1_8400),
                (SimdKind::I8x16, SimdBinOp::Sub) => self.emit(0x6E21_8400),
                (SimdKind::I16x8, SimdBinOp::Sub) => self.emit(0x6E61_8400),
                (SimdKind::I32x4, SimdBinOp::Sub) => self.emit(0x6EA1_8400),
                (SimdKind::I64x2, SimdBinOp::Sub) => self.emit(0x6EE1_8400),
                (SimdKind::I8x16, SimdBinOp::Mul) => self.emit(0x4E21_9C00),
                (SimdKind::I16x8, SimdBinOp::Mul) => self.emit(0x4E61_9C00),
                (SimdKind::I32x4, SimdBinOp::Mul) => self.emit(0x4EA1_9C00),
                (SimdKind::I8x16, SimdBinOp::Shl) => self.emit(0x6E21_4400), // ushl v0.16b
                (SimdKind::I16x8, SimdBinOp::Shl) => self.emit(0x6E61_4400), // ushl v0.8h
                (SimdKind::I32x4, SimdBinOp::Shl) => self.emit(0x6EA1_4400), // ushl v0.4s
                (SimdKind::I64x2, SimdBinOp::Shl) => self.emit(0x6EE1_4400), // ushl v0.2d
                (SimdKind::I8x16, SimdBinOp::LShr) => {
                    self.emit(0x6E20_B821); // neg v1.16b, v1.16b
                    self.emit(0x6E21_4400); // ushl v0.16b, v0.16b, v1.16b
                }
                (SimdKind::I16x8, SimdBinOp::LShr) => {
                    self.emit(0x6E60_B821); // neg v1.8h, v1.8h
                    self.emit(0x6E61_4400); // ushl v0.8h, v0.8h, v1.8h
                }
                (SimdKind::I32x4, SimdBinOp::LShr) => {
                    self.emit(0x6EA0_B821); // neg v1.4s, v1.4s
                    self.emit(0x6EA1_4400); // ushl v0.4s, v0.4s, v1.4s
                }
                (SimdKind::I64x2, SimdBinOp::LShr) => {
                    self.emit(0x6EE0_B821); // neg v1.2d, v1.2d
                    self.emit(0x6EE1_4400); // ushl v0.2d, v0.2d, v1.2d
                }
                (SimdKind::I8x16, SimdBinOp::AShr) => {
                    self.emit(0x6E20_B821); // neg v1.16b, v1.16b
                    self.emit(0x4E21_4400); // sshl v0.16b, v0.16b, v1.16b
                }
                (SimdKind::I16x8, SimdBinOp::AShr) => {
                    self.emit(0x6E60_B821); // neg v1.8h, v1.8h
                    self.emit(0x4E61_4400); // sshl v0.8h, v0.8h, v1.8h
                }
                (SimdKind::I32x4, SimdBinOp::AShr) => {
                    self.emit(0x6EA0_B821); // neg v1.4s, v1.4s
                    self.emit(0x4EA1_4400); // sshl v0.4s, v0.4s, v1.4s
                }
                (SimdKind::I64x2, SimdBinOp::AShr) => {
                    self.emit(0x6EE0_B821); // neg v1.2d, v1.2d
                    self.emit(0x4EE1_4400); // sshl v0.2d, v0.2d, v1.2d
                }
                (SimdKind::F32x4, SimdBinOp::Add) => self.emit(0x4E21_D400),
                (SimdKind::F64x2, SimdBinOp::Add) => self.emit(0x4E61_D400),
                (SimdKind::F32x4, SimdBinOp::Sub) => self.emit(0x4EA1_D400),
                (SimdKind::F64x2, SimdBinOp::Sub) => self.emit(0x4EE1_D400),
                (SimdKind::F32x4, SimdBinOp::Mul) => self.emit(0x6E21_DC00),
                (SimdKind::F64x2, SimdBinOp::Mul) => self.emit(0x6E61_DC00),
                (SimdKind::F32x4, SimdBinOp::Div) => self.emit(0x6E21_FC00),
                (SimdKind::F64x2, SimdBinOp::Div) => self.emit(0x6E61_FC00),
                _ => return None,
            }
            self.str_v128_slot(0, dst + off);
        }
        Some(())
    }

    fn simd_fma(&mut self, kind: SimdKind, dst: u16, a: u16, b: u16, c: u16) -> Option<()> {
        let insn = match kind.chunk128() {
            SimdKind::F32x4 => 0x4E22_CC20, // fmla v0.4s, v1.4s, v2.4s (v0 += v1 * v2)
            SimdKind::F64x2 => 0x4E62_CC20, // fmla v0.2d, v1.2d, v2.2d
            _ => return None,
        };
        for ch in 0..kind.chunks128() {
            let off = (ch * 2) as u16;
            self.ldr_v128_slot(0, c + off);
            self.ldr_v128_slot(1, a + off);
            self.ldr_v128_slot(2, b + off);
            self.emit(insn);
            self.str_v128_slot(0, dst + off);
        }
        Some(())
    }

    fn simd_reduce_add(&mut self, kind: SimdKind, dst: u16, src: u16) -> Option<()> {
        let ckind = kind.chunk128();
        let chunks = kind.chunks128();
        self.ldr_v128_slot(0, src);
        let add_insn = match ckind {
            SimdKind::I8x16 => 0x4E21_8400,
            SimdKind::I16x8 => 0x4E61_8400,
            SimdKind::I32x4 => 0x4EA1_8400,
            SimdKind::I64x2 => 0x4EE1_8400,
            SimdKind::F32x4 => 0x4E21_D400,
            SimdKind::F64x2 => 0x4E61_D400,
            _ => return None,
        };
        for ch in 1..chunks {
            self.ldr_v128_slot(1, src + (ch * 2) as u16);
            self.emit(add_insn);
        }
        let rd = self.dst_reg(dst, 9);
        match ckind {
            SimdKind::I8x16 => {
                self.emit(0x4E31_B800); // addv b0, v0.16b
                self.emit(0x0E01_3C00 | rd); // umov wrd, v0.b[0]
            }
            SimdKind::I16x8 => {
                self.emit(0x4E71_B800); // addv h0, v0.8h
                self.emit(0x0E02_3C00 | rd); // umov wrd, v0.h[0]
            }
            SimdKind::I32x4 => {
                self.emit(0x4EB1_B800); // addv s0, v0.4s
                self.emit(0x1E26_0000 | rd); // fmov wrd, s0
            }
            SimdKind::I64x2 => {
                self.emit(0x5EF1_B800); // addp d0, v0.2d
                self.emit(0x9E66_0000 | rd); // fmov xrd, d0
            }
            SimdKind::F32x4 => {
                self.emit(0x6E20_D400); // faddp v0.4s, v0.4s, v0.4s
                self.emit(0x6E20_D400); // faddp v0.4s, v0.4s, v0.4s
                self.emit(0x1E26_0000 | rd); // fmov wrd, s0
            }
            SimdKind::F64x2 => {
                self.emit(0x7E70_D800); // faddp d0, v0.2d
                self.emit(0x9E66_0000 | rd); // fmov xrd, d0
            }
            _ => return None,
        }
        self.write_slot(dst, rd);
        Some(())
    }

    fn simd_extract_const(&mut self, kind: SimdKind, dst: u16, src: u16, lane: u16) {
        let eb = kind.elem_bytes();
        let word_idx = (lane as usize * eb) / 8;
        let bit_off = ((lane as usize * eb) % 8) * 8;
        let slot = src + word_idx as u16;
        let rs = self.read_slot(slot, 9);
        let rd = self.dst_reg(dst, 9);
        if bit_off > 0 {
            self.emit(0xD340_FC00 | ((bit_off as u32) << 16) | (rs << 5) | rd); // lsr rd, rs, #bit_off
            match eb {
                1 => self.emit(0xD340_1C00 | (rd << 5) | rd), // uxtb rd, rd (ubfm xrd, xrd, #0, #7)
                2 => self.emit(0xD340_3C00 | (rd << 5) | rd), // uxth rd, rd (ubfm xrd, xrd, #0, #15)
                4 => self.emit(0xD340_7C00 | (rd << 5) | rd), // uxtw rd, rd (ubfm xrd, xrd, #0, #31)
                _ => {}
            }
        } else {
            match eb {
                1 => self.emit(0xD340_1C00 | (rs << 5) | rd),
                2 => self.emit(0xD340_3C00 | (rs << 5) | rd),
                4 => self.emit(0xD340_7C00 | (rs << 5) | rd),
                _ => self.mov_reg(rd, rs),
            }
        }
        self.write_slot(dst, rd);
    }

    fn simd_insert_const(&mut self, kind: SimdKind, dst: u16, src: u16, val: u16, lane: u16) {
        if dst != src {
            for w in 0..kind.words() as u16 {
                self.copy1(dst + w, src + w);
            }
        }
        let eb = kind.elem_bytes();
        let word_idx = (lane as usize * eb) / 8;
        let bit_off = ((lane as usize * eb) % 8) * 8;
        let target = dst + word_idx as u16;
        if eb == 8 {
            self.copy1(target, val);
            return;
        }
        let elem_mask: u64 = (1u64 << (eb * 8)) - 1;
        let clear_mask: u64 = !(elem_mask << bit_off);
        self.ldr_slot(9, target);
        self.mov_imm64(10, clear_mask);
        self.emit(0x8A0A_0129); // and x9, x9, x10
        self.ldr_slot(10, val);
        self.mov_imm64(11, elem_mask);
        self.emit(0x8A0B_014A); // and x10, x10, x11
        if bit_off > 0 {
            let immr = (64 - bit_off as u32) & 63;
            let imms = 63 - bit_off as u32;
            self.emit(0xD340_0000 | (immr << 16) | (imms << 10) | (10 << 5) | 10); // lsl x10, x10, #bit_off
        }
        self.emit(0xAA0A_0129); // orr x9, x9, x10
        self.write_slot(target, 9);
    }

    fn simd_extract_dyn(&mut self, kind: SimdKind, dst: u16, src: u16, idx: u16) {
        // Flush any pinned slots of `src` to `[x19 + slot*8]` so we can index directly.
        for w in 0..kind.words() as u16 {
            if let Some(r) = self.reg_of(src + w) {
                self.str_slot_mem(r, src + w);
            }
        }
        let ri = self.read_slot(idx, 9);
        self.mov_imm64(10, kind.lanes() as u64);
        self.cmp_reg(ri, 10);
        self.b_cond_bail(COND_HS); // bail if idx >= lanes (unsigned)
        let shift = kind.elem_bytes().trailing_zeros();
        self.add_imm(10, 19, (src as i64) * 8);
        if shift == 0 {
            self.emit(0x8B00_014A | (ri << 16)); // add x10, x10, xri
        } else {
            self.emit(0x8B00_014A | (ri << 16) | (shift << 10)); // add x10, x10, xri, lsl #shift
        }
        let rd = self.dst_reg(dst, 9);
        match kind.elem_bytes() {
            1 => self.emit(0x3940_0140 | rd), // ldrb wrd, [x10]
            2 => self.emit(0x7940_0140 | rd), // ldrh wrd, [x10]
            4 => self.emit(0xB940_0140 | rd), // ldr wrd, [x10]
            _ => self.emit(0xF940_0140 | rd), // ldr xrd, [x10]
        }
        self.write_slot(dst, rd);
    }

    fn simd_insert_dyn(&mut self, kind: SimdKind, dst: u16, src: u16, val: u16, idx: u16) {
        if dst != src {
            for w in 0..kind.words() as u16 {
                self.copy1(dst + w, src + w);
            }
        }
        for w in 0..kind.words() as u16 {
            if let Some(r) = self.reg_of(dst + w) {
                self.str_slot_mem(r, dst + w);
            }
        }
        let ri = self.read_slot(idx, 9);
        self.mov_imm64(10, kind.lanes() as u64);
        self.cmp_reg(ri, 10);
        self.b_cond_bail(COND_HS);
        let shift = kind.elem_bytes().trailing_zeros();
        self.add_imm(10, 19, (dst as i64) * 8);
        if shift == 0 {
            self.emit(0x8B00_014A | (ri << 16));
        } else {
            self.emit(0x8B00_014A | (ri << 16) | (shift << 10));
        }
        let rv = self.read_slot(val, 11);
        match kind.elem_bytes() {
            1 => self.emit(0x3900_0140 | rv), // strb wrv, [x10]
            2 => self.emit(0x7900_0140 | rv), // strh wrv, [x10]
            4 => self.emit(0xB900_0140 | rv), // str wrv, [x10]
            _ => self.emit(0xF900_0140 | rv), // str xrv, [x10]
        }
        for w in 0..kind.words() as u16 {
            if let Some(r) = self.reg_of(dst + w) {
                self.ldr_slot_mem(r, dst + w);
            }
        }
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
        // Flush `a` and `b` if pinned.
        for w in 0..src_kind.words() as u16 {
            if let Some(r) = self.reg_of(a + w) {
                self.str_slot_mem(r, a + w);
            }
            if let Some(r) = self.reg_of(b + w) {
                self.str_slot_mem(r, b + w);
            }
        }
        // Stage output on the native stack (`sub sp, sp, #64`) so `dst == a || dst == b` is safe.
        self.emit(0xD101_03FF); // sub sp, sp, #64
        for (out_i, &m) in mask.iter().enumerate() {
            let (base_slot, in_lane) = if m < src_lanes {
                (a, m as usize)
            } else if m < 2 * src_lanes {
                (b, (m - src_lanes) as usize)
            } else {
                return None;
            };
            let src_byte = (base_slot as i64) * 8 + (in_lane * eb) as i64;
            let dst_byte = (out_i * eb) as u32;
            self.add_imm(10, 19, src_byte);
            match eb {
                1 => {
                    self.emit(0x3940_0149); // ldrb w9, [x10]
                    self.emit(0x3900_03E9 | (dst_byte << 10)); // strb w9, [sp, #dst_byte]
                }
                2 => {
                    self.emit(0x7940_0149); // ldrh w9, [x10]
                    self.emit(0x7900_03E9 | ((dst_byte / 2) << 10)); // strh w9, [sp, #dst_byte]
                }
                4 => {
                    self.emit(0xB940_0149); // ldr w9, [x10]
                    self.emit(0xB900_03E9 | ((dst_byte / 4) << 10)); // str w9, [sp, #dst_byte]
                }
                _ => {
                    self.emit(0xF940_0149); // ldr x9, [x10]
                    self.emit(0xF900_03E9 | ((dst_byte / 8) << 10)); // str x9, [sp, #dst_byte]
                }
            }
        }
        for w in 0..dst_kind.words() as u16 {
            self.emit(0xF940_03E9 | ((w as u32) << 10)); // ldr x9, [sp, #(w*8)]
            self.write_slot(dst + w, 9);
        }
        self.emit(0x9101_03FF); // add sp, sp, #64
        Some(())
    }

    fn jmp(&mut self, edge: EdgeMoves<'_>, cur_op: usize) -> Option<()> {
        self.emit_moves(edge)?;
        if edge.target_op != cur_op + 1 {
            self.b_to(edge.target_op);
        }
        Some(())
    }

    fn jmp_if(&mut self, cond_slot: u16, then: EdgeMoves<'_>, otherwise: EdgeMoves<'_>, cur_op: usize) -> Option<()> {
        let rc = self.read_slot(cond_slot, 9);
        let br_false = self.code.len();
        self.emit(0xB400_0000 | rc);
        self.emit_moves(then)?;
        self.b_to(then.target_op);
        let else_word = self.code.len();
        let rel = (else_word as i32) - (br_false as i32);
        Self::patch_jump(&mut self.code[br_false], rel, &FixupKind::Cbz(rc))?;
        self.emit_moves(otherwise)?;
        if otherwise.target_op != cur_op + 1 {
            self.b_to(otherwise.target_op);
        }
        Some(())
    }

    fn cmp_jmp_fast(&mut self, cond: Cond, a: u16, b: u16, then_op: usize, else_op: usize, cur_op: usize) {
        let ra = self.read_slot(a, 9);
        let rb = self.read_slot(b, 10);
        self.cmp_reg(ra, rb);
        let c = map_cond(cond);
        if else_op == cur_op + 1 {
            self.b_cond_to(c, then_op);
        } else if then_op == cur_op + 1 {
            self.b_cond_to(c ^ 1, else_op);
        } else {
            self.b_cond_to(c, then_op);
            self.b_to(else_op);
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
        let ra = self.read_slot(a, 9);
        let rb = self.read_slot(b, 10);
        self.cmp_reg(ra, rb);
        let inv = map_cond(cond) ^ 1;
        let br_else = self.code.len();
        self.emit(0x5400_0000 | (inv & 0xF));
        self.emit_moves(then)?;
        self.b_to(then.target_op);
        let else_word = self.code.len();
        let rel = (else_word as i32) - (br_else as i32);
        Self::patch_jump(&mut self.code[br_else], rel, &FixupKind::BCond(inv))?;
        self.emit_moves(otherwise)?;
        if otherwise.target_op != cur_op + 1 {
            self.b_to(otherwise.target_op);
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
        self.cbz_bail(21);
        let frame_bytes = (frame_slots * 8) as i64;
        self.add_imm(0, 19, frame_bytes);
        self.add_imm(10, 0, frame_bytes);
        self.cmp_reg(10, 20);
        self.b_cond_bail(COND_HI);
        for (&arg, &param) in arg_slots.iter().zip(param_slots) {
            let ra = self.read_slot(arg, 9);
            if (param as u32) < 4096 {
                self.emit(0xF900_0000 | ((param as u32) << 10) | ra);
            } else {
                return None;
            }
        }
        self.mov_reg(1, 20);
        self.sub_imm(2, 21, 1);
        self.mov_reg(3, 22);
        let bl_at = self.code.len();
        let rel = (self.entry_word as i32) - (bl_at as i32);
        if !(-33_554_432..33_554_432).contains(&rel) {
            return None;
        }
        self.emit(0x9400_0000 | ((rel as u32) & 0x03FF_FFFF));
        self.emit(0x3940_02C9); // ldrb w9, [x22]
        let bail_chk = self.code.len();
        self.emit(0xB500_0009);
        self.bail_fixups.push((bail_chk, FixupKind::Cbnz(9), self.current_op));
        if let Some(rslot) = ret_slot {
            self.write_slot(rslot, 0);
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
        self.cbz_bail(21);
        let caller_bytes = (caller_slots * 8) as i64;
        let callee_bytes = (callee_slots * 8) as i64;
        self.add_imm(0, 19, caller_bytes);
        self.add_imm(10, 0, callee_bytes);
        self.cmp_reg(10, 20);
        self.b_cond_bail(COND_HI);
        for (&arg, &param) in arg_slots.iter().zip(param_slots) {
            let ra = self.read_slot(arg, 9);
            if (param as u32) < 4096 {
                self.emit(0xF900_0000 | ((param as u32) << 10) | ra);
            } else {
                return None;
            }
        }
        self.mov_reg(1, 20);
        self.sub_imm(2, 21, 1);
        self.mov_reg(3, 22);
        self.mov_imm64(16, target_addr as u64);
        self.emit(0xD63F_0200); // blr x16
        self.emit(0x3940_02C9); // ldrb w9, [x22]
        let bail_chk = self.code.len();
        self.emit(0xB500_0009);
        self.bail_fixups.push((bail_chk, FixupKind::Cbnz(9), self.current_op));
        if let Some(rslot) = ret_slot {
            self.write_slot(rslot, 0);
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
        if arg_slots.len() > 6 {
            return None;
        }
        let callee_bytes = (callee_slots * 8) as i64;
        self.add_imm(10, 19, callee_bytes);
        self.cmp_reg(10, 20);
        self.b_cond_bail(COND_HI);
        // Stage args in x9..x14 first so overlapping param writes into [x19 + param*8] are safe.
        for (k, &arg) in arg_slots.iter().enumerate() {
            self.ldr_slot(9 + k as u32, arg);
        }
        for (k, &param) in param_slots.iter().enumerate().take(arg_slots.len()) {
            if (param as u32) < 4096 {
                self.emit(0xF900_0000 | ((param as u32) << 10) | (19 << 5) | (9 + k as u32));
            } else {
                return None;
            }
        }
        self.mov_reg(0, 19);
        self.mov_reg(1, 20);
        self.mov_reg(2, 21);
        self.mov_reg(3, 22);
        self.mov_imm64(16, target_addr as u64);
        self.emit_restore_frame();
        self.emit(0xD61F_0200); // br x16
        Some(())
    }

    fn call_c(
        &mut self,
        target_addr: usize,
        arg_slots: &[u16],
        pass_bail: bool,
        ret_slot: Option<u16>,
    ) -> Option<()> {
        let total_args = arg_slots.len() + usize::from(pass_bail);
        if total_args > 6 || self.pinned.len() > 6 || self.has_fp_leaf {
            return None;
        }
        for (k, &arg) in arg_slots.iter().enumerate() {
            self.ldr_slot(k as u32, arg);
        }
        if pass_bail {
            self.mov_reg(arg_slots.len() as u32, 22);
        }
        self.mov_imm64(16, target_addr as u64);
        self.emit(0xD63F_0200); // blr x16
        if pass_bail {
            self.emit(0x3940_02C9); // ldrb w9, [x22]
            let bail_chk = self.code.len();
            self.emit(0xB500_0009); // cbnz x9, bail
            self.bail_fixups.push((bail_chk, FixupKind::Cbnz(9), self.current_op));
        }
        if let Some(rslot) = ret_slot {
            self.write_slot(rslot, 0);
        }
        Some(())
    }

    fn alloca_const(&mut self, dst: u16, bytes: u32, alloc_fn: extern "C" fn(usize) -> usize) {
        let save_leaf = self.pinned.len() > 6;
        if save_leaf {
            self.emit(0xA9BD_17E4); // stp x4, x5, [sp, #-48]!
            self.emit(0xA901_1FE6); // stp x6, x7, [sp, #16]
            self.emit(0xA902_3FE8); // stp x8, x15, [sp, #32]
        }
        if self.has_fp_leaf {
            self.emit(0xD101_03FF); // sub sp, sp, #64
            self.emit(0x6D00_47F0); // stp d16, d17, [sp, #0]
            self.emit(0x6D01_4FF2); // stp d18, d19, [sp, #16]
            self.emit(0x6D02_57F4); // stp d20, d21, [sp, #32]
            self.emit(0x6D03_5FF6); // stp d22, d23, [sp, #48]
        }
        self.mov_imm64(0, bytes as u64);
        self.mov_imm64(16, alloc_fn as *const () as usize as u64);
        self.emit(0xD63F_0200); // blr x16
        if self.has_fp_leaf {
            self.emit(0x6D43_5FF6); // ldp d22, d23, [sp, #48]
            self.emit(0x6D42_57F4); // ldp d20, d21, [sp, #32]
            self.emit(0x6D41_4FF2); // ldp d18, d19, [sp, #16]
            self.emit(0x6D40_47F0); // ldp d16, d17, [sp, #0]
            self.emit(0x9101_03FF); // add sp, sp, #64
        }
        if save_leaf {
            self.emit(0xA942_3FE8); // ldp x8, x15, [sp, #32]
            self.emit(0xA941_1FE6); // ldp x6, x7, [sp, #16]
            self.emit(0xA8C3_17E4); // ldp x4, x5, [sp], #48
        }
        self.write_slot(dst, 0);
    }

    fn alloca_dyn(&mut self, dst: u16, count: u16, each: u32, alloc_fn: extern "C" fn(usize) -> usize) {
        let rc = self.read_slot(count, 9);
        self.mov_imm64(10, each as u64);
        self.mul_reg(0, rc, 10);
        self.emit(0xF100_001F); // cmp x0, #0
        self.b_cond_bail(COND_LT);
        let save_leaf = self.pinned.len() > 6;
        if save_leaf {
            self.emit(0xA9BD_17E4); // stp x4, x5, [sp, #-48]!
            self.emit(0xA901_1FE6); // stp x6, x7, [sp, #16]
            self.emit(0xA902_3FE8); // stp x8, x15, [sp, #32]
        }
        if self.has_fp_leaf {
            self.emit(0xD101_03FF); // sub sp, sp, #64
            self.emit(0x6D00_47F0); // stp d16, d17, [sp, #0]
            self.emit(0x6D01_4FF2); // stp d18, d19, [sp, #16]
            self.emit(0x6D02_57F4); // stp d20, d21, [sp, #32]
            self.emit(0x6D03_5FF6); // stp d22, d23, [sp, #48]
        }
        self.mov_imm64(16, alloc_fn as *const () as usize as u64);
        self.emit(0xD63F_0200); // blr x16
        if self.has_fp_leaf {
            self.emit(0x6D43_5FF6); // ldp d22, d23, [sp, #48]
            self.emit(0x6D42_57F4); // ldp d20, d21, [sp, #32]
            self.emit(0x6D41_4FF2); // ldp d18, d19, [sp, #16]
            self.emit(0x6D40_47F0); // ldp d16, d17, [sp, #0]
            self.emit(0x9101_03FF); // add sp, sp, #64
        }
        if save_leaf {
            self.emit(0xA942_3FE8); // ldp x8, x15, [sp, #32]
            self.emit(0xA941_1FE6); // ldp x6, x7, [sp, #16]
            self.emit(0xA8C3_17E4); // ldp x4, x5, [sp], #48
        }
        self.write_slot(dst, 0);
    }

    fn ret(&mut self, src: Option<u16>) {
        if let Some(s) = src {
            self.ldr_slot(0, s);
        } else {
            self.mov_imm64(0, 0);
        }
        self.emit_epilogue();
    }

    fn finish_bytes(mut self) -> Option<Vec<u8>> {
        if !self.bail_fixups.is_empty() {
            // one stub for each op that gives up: it names the op (`x1`) and goes to the part they share
            let mut stubs: Vec<(usize, usize, usize)> = Vec::new();
            for (at, kind, op) in std::mem::take(&mut self.bail_fixups) {
                let stub = match stubs.iter().find(|&&(o, ..)| o == op) {
                    Some(&(_, stub, _)) => stub,
                    None => {
                        let stub = self.code.len();
                        self.mov_imm64(1, op as u64);
                        stubs.push((op, stub, self.code.len()));
                        self.emit(0); // b common
                        stub
                    }
                };
                let rel = (stub as i32) - (at as i32);
                Self::patch_jump(&mut self.code[at], rel, &kind)?;
            }
            let common = self.code.len();
            for (_, _, jump) in stubs {
                let rel = (common as i32) - (jump as i32);
                self.code[jump] = 0x1400_0000 | ((rel as u32) & 0x03FF_FFFF); // b common
            }
            // then the part they share, last: write the registers back, report, raise the flag, return
            if let Some(give_up) = self.give_up {
                for slot in 0..give_up.slots as u16 {
                    if let Some(r) = self.reg_of(slot) {
                        self.str_slot_mem(r, slot);
                    } else if let Some(d) = self.fp_reg_of(slot) {
                        self.emit(0x9E66_0000 | (d << 5) | 9); // fmov x9, d
                        self.str_slot_mem(9, slot);
                    }
                }
                self.mov_imm64(0, give_up.context as u64);
                self.mov_reg(2, 19);
                self.mov_imm64(16, give_up.hook as usize as u64);
                self.emit(0xD63F_0200); // blr x16
            }
            self.mov_imm64(9, 1);
            self.emit(0x3900_02C9);
            self.mov_imm64(0, 0);
            self.emit_epilogue();
        }
        for f in &self.fixups {
            let target_word = *self.op_offsets.get(f.target_op)?;
            let rel = (target_word as i32) - (f.at as i32);
            Self::patch_jump(&mut self.code[f.at], rel, &f.kind)?;
        }
        let mut bytes = Vec::with_capacity(self.code.len() * 4);
        for w in self.code {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        Some(bytes)
    }
}
