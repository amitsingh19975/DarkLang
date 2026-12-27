//! RISC-V 64-bit (`RV64IMFD`) [`MacroAsm`] backend.
//!
//! Register layout:
//! - `s0` (x8): `regs: *mut i64`
//! - `s1` (x9): `limit: *const i64`
//! - `s2` (x18): `depth: usize`
//! - `s3` (x19): `bail: *mut u8`
//! - `s4..s11` (x20..x27): pinned scalar slots `0..8` (callee-saved)
//! - `t0..t6` (x5, x6, x7, x28..x31): scratch GPRs
//! - `fa0..fa2` (f10..f12): scratch `f64` registers

use crate::{GiveUp, Cond, EdgeMoves, FCond, MacroAsm, ShiftDiv, SimdBinOp, SimdKind};

const ZERO: u32 = 0;
const RA: u32 = 1;
const SP: u32 = 2;
const T0: u32 = 5;
const T1: u32 = 6;
const T2: u32 = 7;
const S0: u32 = 8;
const S1: u32 = 9;
const A0: u32 = 10;
const A1: u32 = 11;
const A2: u32 = 12;
const A3: u32 = 13;
const A4: u32 = 14;
const A5: u32 = 15;
const S2: u32 = 18;
const S3: u32 = 19;
const T3: u32 = 28;
const T4: u32 = 29;
const T5: u32 = 30;
const T6: u32 = 31;

const PINNED: [u32; 8] = [20, 21, 22, 23, 24, 25, 26, 27];

enum RvFixupKind {
    Jal,
    Branch { funct3: u32, rs1: u32, rs2: u32 },
}

struct RvFixup {
    at: usize,
    target_op: usize,
    kind: RvFixupKind,
}

/// RISC-V 64-bit (`RV64IMFD`) baseline macro-assembler.
pub struct RiscV64Backend {
    code: Vec<u32>,
    op_offsets: Vec<usize>,
    fixups: Vec<RvFixup>,
    /// Where the code leaves to give up, and the op each such place is in.
    bail_fixups: Vec<(usize, RvFixupKind, usize)>,
    current_op: usize,
    give_up: Option<GiveUp>,
    entry_word: usize,
}

impl RiscV64Backend {
    #[inline(always)]
    fn emit(&mut self, insn: u32) {
        self.code.push(insn);
    }

    fn r_type(&mut self, funct7: u32, rs2: u32, rs1: u32, funct3: u32, rd: u32, opcode: u32) {
        self.emit((funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode);
    }

    fn i_type(&mut self, imm: i32, rs1: u32, funct3: u32, rd: u32, opcode: u32) {
        self.emit((((imm as u32) & 0xFFF) << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode);
    }

    fn s_type(&mut self, imm: i32, rs2: u32, rs1: u32, funct3: u32, opcode: u32) {
        let u = imm as u32;
        let hi = (u >> 5) & 0x7F;
        let lo = u & 0x1F;
        self.emit((hi << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (lo << 7) | opcode);
    }

    fn u_type(&mut self, imm20: u32, rd: u32, opcode: u32) {
        self.emit((imm20 << 12) | (rd << 7) | opcode);
    }

    fn encode_b(offset_bytes: i32, rs2: u32, rs1: u32, funct3: u32) -> Option<u32> {
        if !(-4096..4096).contains(&offset_bytes) || (offset_bytes & 1) != 0 {
            return None;
        }
        let u = offset_bytes as u32;
        let b12 = (u >> 12) & 1;
        let b10_5 = (u >> 5) & 0x3F;
        let b4_1 = (u >> 1) & 0xF;
        let b11 = (u >> 11) & 1;
        Some(
            (b12 << 31)
                | (b10_5 << 25)
                | (rs2 << 20)
                | (rs1 << 15)
                | (funct3 << 12)
                | (b4_1 << 8)
                | (b11 << 7)
                | 0x63,
        )
    }

    fn encode_jal(offset_bytes: i32, rd: u32) -> Option<u32> {
        if !(-1_048_576..1_048_576).contains(&offset_bytes) || (offset_bytes & 1) != 0 {
            return None;
        }
        let u = offset_bytes as u32;
        let b20 = (u >> 20) & 1;
        let b10_1 = (u >> 1) & 0x3FF;
        let b11 = (u >> 11) & 1;
        let b19_12 = (u >> 12) & 0xFF;
        Some((b20 << 31) | (b10_1 << 21) | (b11 << 20) | (b19_12 << 12) | (rd << 7) | 0x6F)
    }

    fn addi(&mut self, rd: u32, rs1: u32, imm: i32) {
        self.i_type(imm, rs1, 0, rd, 0x13);
    }

    fn mv(&mut self, rd: u32, rs: u32) {
        if rd != rs {
            self.addi(rd, rs, 0);
        }
    }

    fn li(&mut self, rd: u32, val: i64) {
        if (-2048..2048).contains(&val) {
            self.addi(rd, ZERO, val as i32);
            return;
        }
        if let Ok(v32) = i32::try_from(val) {
            let hi = ((v32.wrapping_add(0x800)) >> 12) as u32;
            let lo = v32 - ((hi as i32) << 12);
            self.u_type(hi & 0xF_FFFF, rd, 0x37); // lui
            if lo != 0 {
                self.addi(rd, rd, lo);
            }
            return;
        }
        // General 64-bit load via upper 32 + shift + lower chunks.
        let hi32 = (val >> 32) as i32;
        let lo32 = val as u32;
        self.li(rd, hi32 as i64);
        self.i_type(12, rd, 1, rd, 0x13); // slli rd, rd, 12
        self.addi(rd, rd, ((lo32 >> 20) & 0xFFF) as i32);
        // Handle sign-extension of 12-bit chunks cleanly via ori after shifting:
        // Re-do cleanly using ori for unsigned 11-bit chunks:
        self.code.truncate(self.code.len() - 2);
        self.i_type(11, rd, 1, rd, 0x13); // slli 11
        self.i_type(((lo32 >> 21) & 0x7FF) as i32, rd, 6, rd, 0x13); // ori
        self.i_type(11, rd, 1, rd, 0x13); // slli 11
        self.i_type(((lo32 >> 10) & 0x7FF) as i32, rd, 6, rd, 0x13); // ori
        self.i_type(10, rd, 1, rd, 0x13); // slli 10
        self.i_type((lo32 & 0x3FF) as i32, rd, 6, rd, 0x13); // ori
    }

    fn ld(&mut self, rd: u32, base: u32, off: i32) {
        self.i_type(off, base, 3, rd, 0x03);
    }

    fn sd(&mut self, rs2: u32, base: u32, off: i32) {
        self.s_type(off, rs2, base, 3, 0x23);
    }

    #[inline(always)]
    fn reg_of(&self, slot: u16) -> Option<u32> {
        PINNED.get(slot as usize).copied()
    }

    fn ldr_mem(&mut self, rd: u32, slot: u16) {
        let off = (slot as i32) * 8;
        if off < 2048 {
            self.ld(rd, S0, off);
        } else {
            self.li(T3, off as i64);
            self.r_type(0, T3, S0, 0, T3, 0x33);
            self.ld(rd, T3, 0);
        }
    }

    fn str_mem(&mut self, rs: u32, slot: u16) {
        let off = (slot as i32) * 8;
        if off < 2048 {
            self.sd(rs, S0, off);
        } else {
            self.li(T3, off as i64);
            self.r_type(0, T3, S0, 0, T3, 0x33);
            self.sd(rs, T3, 0);
        }
    }

    fn read_slot(&mut self, slot: u16, scratch: u32) -> u32 {
        if let Some(r) = self.reg_of(slot) {
            r
        } else {
            self.ldr_mem(scratch, slot);
            scratch
        }
    }

    fn dst_reg(&self, slot: u16, scratch: u32) -> u32 {
        self.reg_of(slot).unwrap_or(scratch)
    }

    fn write_slot(&mut self, slot: u16, val: u32) {
        if let Some(r) = self.reg_of(slot) {
            self.mv(r, val);
        } else {
            self.str_mem(val, slot);
        }
    }

    fn fmv_d_x(&mut self, fd: u32, rs1: u32) {
        self.r_type(0x79, 0, rs1, 0, fd, 0x53);
    }

    fn fmv_x_d(&mut self, rd: u32, fs1: u32) {
        self.r_type(0x71, 0, fs1, 0, rd, 0x53);
    }

    /// Sets RVV vector configuration (`vsetivli x0, vl, sew, m1, ta, ma`) for `kind`.
    fn vsetivli(&mut self, kind: SimdKind) {
        let (vl, sew_bits) = match kind.chunk128() {
            SimdKind::I8x16 => (16u32, 0b000u32),                // e8, m1
            SimdKind::I16x8 => (8u32, 0b001u32),                 // e16, m1
            SimdKind::I32x4 | SimdKind::F32x4 => (4u32, 0b010u32), // e32, m1
            SimdKind::I64x2 | SimdKind::F64x2 => (2u32, 0b011u32), // e64, m1
            _ => unreachable!(),
        };
        let vtypei = (1 << 7) | (1 << 6) | (sew_bits << 3); // ta=1, ma=1, lmul=m1
        // vsetivli rd=x0, uimm=vl, zimm=vtypei: opcode=0x57, funct3=7, bits[31:30]=11
        self.emit((0b11 << 30) | ((vtypei & 0x3FF) << 20) | ((vl & 0x1F) << 15) | (7 << 12) | 0x57);
    }

    /// Loads 128-bit vector chunk from `(slot, slot + 1)` into RVV register `vd` (clobbers `t3`).
    fn ldr_vreg_slot(&mut self, vd: u32, slot: u16, kind: SimdKind) {
        let width_f3 = match kind.chunk128() {
            SimdKind::I8x16 => 0u32,                 // vle8.v
            SimdKind::I16x8 => 5u32,                 // vle16.v
            SimdKind::I32x4 | SimdKind::F32x4 => 6u32, // vle32.v
            SimdKind::I64x2 | SimdKind::F64x2 => 7u32, // vle64.v
            _ => unreachable!(),
        };
        if self.reg_of(slot).is_some() || self.reg_of(slot + 1).is_some() {
            let r0 = self.read_slot(slot, T0);
            let r1 = self.read_slot(slot + 1, T1);
            self.str_mem(r0, slot);
            self.str_mem(r1, slot + 1);
        }
        let off = (slot as i64) * 8;
        if off < 2048 {
            self.addi(T3, S0, off as i32);
        } else {
            self.li(T3, off);
            self.r_type(0, T3, S0, 0, T3, 0x33);
        }
        // vle{32,64}.v vd, (t3): vm=1 (bit 25), opcode=0x07
        self.emit((1 << 25) | (T3 << 15) | (width_f3 << 12) | (vd << 7) | 0x07);
    }

    /// Stores RVV register `vs` into `(slot, slot + 1)`.
    fn str_vreg_slot(&mut self, vs: u32, slot: u16, kind: SimdKind) {
        let width_f3 = match kind.chunk128() {
            SimdKind::I8x16 => 0u32,                 // vse8.v
            SimdKind::I16x8 => 5u32,                 // vse16.v
            SimdKind::I32x4 | SimdKind::F32x4 => 6u32, // vse32.v
            SimdKind::I64x2 | SimdKind::F64x2 => 7u32, // vse64.v
            _ => unreachable!(),
        };
        let off = (slot as i64) * 8;
        if off < 2048 {
            self.addi(T3, S0, off as i32);
        } else {
            self.li(T3, off);
            self.r_type(0, T3, S0, 0, T3, 0x33);
        }
        // vse{32,64}.v vs, (t3): vm=1 (bit 25), opcode=0x27
        self.emit((1 << 25) | (T3 << 15) | (width_f3 << 12) | (vs << 7) | 0x27);
        if let Some(r0) = self.reg_of(slot) {
            self.ldr_mem(r0, slot);
        }
        if let Some(r1) = self.reg_of(slot + 1) {
            self.ldr_mem(r1, slot + 1);
        }
    }

    /// Encodes an unmasked RVV arithmetic instruction (`OP-V`, opcode `0x57`).
    fn rv_vop(&mut self, funct6: u32, vs2: u32, vs1: u32, funct3: u32, vd: u32) {
        self.emit((funct6 << 26) | (1 << 25) | (vs2 << 20) | (vs1 << 15) | (funct3 << 12) | (vd << 7) | 0x57);
    }

    fn emit_restore_frame(&mut self) {
        self.ld(RA, SP, 0);
        self.ld(S0, SP, 8);
        self.ld(S1, SP, 16);
        self.ld(S2, SP, 24);
        self.ld(S3, SP, 32);
        for (i, &reg) in PINNED.iter().enumerate() {
            self.ld(reg, SP, 40 + (i as i32) * 8);
        }
        self.addi(SP, SP, Self::FRAME_BYTES as i32);
    }

    fn emit_epilogue(&mut self) {
        self.emit_restore_frame();
        self.i_type(0, RA, 0, ZERO, 0x67); // ret (jalr x0, ra, 0)
    }

    fn emit_moves(&mut self, edge: EdgeMoves<'_>) -> Option<()> {
        let slice = edge.moves;
        if slice.len() == 1 {
            let (f, t) = slice[0];
            let r = self.read_slot(f, T0);
            self.write_slot(t, r);
        } else if slice.len() > 1 {
            if !edge.parallel {
                for &(f, t) in slice {
                    let r = self.read_slot(f, T0);
                    self.write_slot(t, r);
                }
            } else if slice.len() <= 5 {
                let temps = [T0, T1, T2, T4, T5];
                for (k, &(f, _)) in slice.iter().enumerate() {
                    let r = self.read_slot(f, temps[k]);
                    self.mv(temps[k], r);
                }
                for (k, &(_, t)) in slice.iter().enumerate() {
                    self.write_slot(t, temps[k]);
                }
            } else {
                return None;
            }
        }
        Some(())
    }

    fn branch_pair(cond: Cond, ra: u32, rb: u32) -> (u32, u32, u32) {
        match cond {
            Cond::Eq => (0, ra, rb),  // beq
            Cond::Ne => (1, ra, rb),  // bne
            Cond::Slt => (4, ra, rb), // blt
            Cond::Sge => (5, ra, rb), // bge
            Cond::Sgt => (4, rb, ra), // blt rb, ra
            Cond::Sle => (5, rb, ra), // bge rb, ra
            Cond::Ult => (6, ra, rb), // bltu
            Cond::Uge => (7, ra, rb), // bgeu
            Cond::Ugt => (6, rb, ra), // bltu rb, ra
            Cond::Ule => (7, rb, ra), // bgeu rb, ra
        }
    }

    fn j_to(&mut self, target_op: usize) {
        let at = self.code.len();
        self.emit(0);
        self.fixups.push(RvFixup { at, target_op, kind: RvFixupKind::Jal });
    }

    fn b_cond_to(&mut self, cond: Cond, ra: u32, rb: u32, target_op: usize) {
        let (funct3, rs1, rs2) = Self::branch_pair(cond, ra, rb);
        let at = self.code.len();
        self.emit(0);
        self.fixups.push(RvFixup {
            at,
            target_op,
            kind: RvFixupKind::Branch { funct3, rs1, rs2 },
        });
    }

    fn b_cond_bail(&mut self, cond: Cond, ra: u32, rb: u32) {
        let (funct3, rs1, rs2) = Self::branch_pair(cond, ra, rb);
        let at = self.code.len();
        self.emit(0);
        self.bail_fixups.push((at, RvFixupKind::Branch { funct3, rs1, rs2 }, self.current_op));
    }

    fn patch(slot: &mut u32, rel_bytes: i32, kind: &RvFixupKind) -> Option<()> {
        *slot = match *kind {
            RvFixupKind::Jal => Self::encode_jal(rel_bytes, ZERO)?,
            RvFixupKind::Branch { funct3, rs1, rs2 } => Self::encode_b(rel_bytes, rs2, rs1, funct3)?,
        };
        Some(())
    }
}

impl MacroAsm for RiscV64Backend {
    // 13 saved regs * 8 = 104 -> rounded to 112 (16-byte aligned).
    const FRAME_BYTES: usize = 112;

    fn new(op_count: usize, _is_leaf: bool) -> Self {
        Self {
            code: Vec::with_capacity(op_count * 6 + 32),
            op_offsets: vec![0; op_count],
            fixups: Vec::new(),
            bail_fixups: Vec::new(),
            current_op: 0,
            give_up: None,
            entry_word: 0,
        }
    }

    fn emit_prologue(&mut self, param_slots: &[u16]) {
        self.entry_word = self.code.len();
        self.addi(SP, SP, -(Self::FRAME_BYTES as i32));
        self.sd(RA, SP, 0);
        self.sd(S0, SP, 8);
        self.sd(S1, SP, 16);
        self.sd(S2, SP, 24);
        self.sd(S3, SP, 32);
        for (i, &reg) in PINNED.iter().enumerate() {
            self.sd(reg, SP, 40 + (i as i32) * 8);
        }
        self.mv(S0, A0);
        self.mv(S1, A1);
        self.mv(S2, A2);
        self.mv(S3, A3);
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
        let rd = self.dst_reg(dst, T0);
        self.li(rd, val);
        self.write_slot(dst, rd);
    }

    fn add64(&mut self, dst: u16, a: u16, b: u16) {
        let ra = self.read_slot(a, T0);
        let rb = self.read_slot(b, T1);
        let rd = self.dst_reg(dst, T0);
        self.r_type(0x00, rb, ra, 0, rd, 0x33);
        self.write_slot(dst, rd);
    }

    fn sub64(&mut self, dst: u16, a: u16, b: u16) {
        let ra = self.read_slot(a, T0);
        let rb = self.read_slot(b, T1);
        let rd = self.dst_reg(dst, T0);
        self.r_type(0x20, rb, ra, 0, rd, 0x33);
        self.write_slot(dst, rd);
    }

    fn mul64(&mut self, dst: u16, a: u16, b: u16) {
        let ra = self.read_slot(a, T0);
        let rb = self.read_slot(b, T1);
        let rd = self.dst_reg(dst, T0);
        self.r_type(0x01, rb, ra, 0, rd, 0x33);
        self.write_slot(dst, rd);
    }

    fn add64_imm(&mut self, dst: u16, a: u16, imm: i64) {
        let ra = self.read_slot(a, T0);
        let rd = self.dst_reg(dst, T0);
        if (-2048..2048).contains(&imm) {
            self.addi(rd, ra, imm as i32);
        } else {
            self.li(T1, imm);
            self.r_type(0x00, T1, ra, 0, rd, 0x33);
        }
        self.write_slot(dst, rd);
    }

    fn sub64_imm(&mut self, dst: u16, a: u16, imm: i64) {
        self.add64_imm(dst, a, imm.wrapping_neg());
    }

    fn mul64_imm(&mut self, dst: u16, a: u16, imm: i64) {
        let ra = self.read_slot(a, T0);
        self.li(T1, imm);
        let rd = self.dst_reg(dst, T0);
        self.r_type(0x01, T1, ra, 0, rd, 0x33);
        self.write_slot(dst, rd);
    }

    fn div_pow2(&mut self, kind: ShiftDiv, dst: u16, a: u16, shift: u8) {
        let ra = self.read_slot(a, T0);
        self.mv(T0, ra);
        let s = shift as i32;
        match kind {
            ShiftDiv::SDiv => {
                self.i_type(0x400 | 63, T0, 5, T1, 0x13); // srai t1, t0, 63
                self.li(T2, ((1u64 << shift) - 1) as i64);
                self.r_type(0, T2, T1, 7, T1, 0x33); // and
                self.r_type(0, T1, T0, 0, T0, 0x33); // add
                self.i_type(0x400 | s, T0, 5, T0, 0x13); // srai
            }
            ShiftDiv::SRem => {
                self.i_type(0x400 | 63, T0, 5, T1, 0x13);
                self.li(T2, ((1u64 << shift) - 1) as i64);
                self.r_type(0, T2, T1, 7, T1, 0x33);
                self.r_type(0, T1, T0, 0, T1, 0x33);
                self.i_type(0x400 | s, T1, 5, T1, 0x13);
                self.i_type(s, T1, 1, T1, 0x13); // slli
                self.r_type(0x20, T1, T0, 0, T0, 0x33); // sub
            }
            ShiftDiv::UDiv => self.i_type(s, T0, 5, T0, 0x13), // srli
            ShiftDiv::URem => {
                self.li(T1, ((1u64 << shift) - 1) as i64);
                self.r_type(0, T1, T0, 7, T0, 0x33);
            }
        }
        self.write_slot(dst, T0);
    }

    fn and64(&mut self, dst: u16, a: u16, b: u16) {
        let ra = self.read_slot(a, T0);
        let rb = self.read_slot(b, T1);
        let rd = self.dst_reg(dst, T0);
        self.r_type(0, rb, ra, 7, rd, 0x33);
        self.write_slot(dst, rd);
    }

    fn or64(&mut self, dst: u16, a: u16, b: u16) {
        let ra = self.read_slot(a, T0);
        let rb = self.read_slot(b, T1);
        let rd = self.dst_reg(dst, T0);
        self.r_type(0, rb, ra, 6, rd, 0x33);
        self.write_slot(dst, rd);
    }

    fn xor64(&mut self, dst: u16, a: u16, b: u16) {
        let ra = self.read_slot(a, T0);
        let rb = self.read_slot(b, T1);
        let rd = self.dst_reg(dst, T0);
        self.r_type(0, rb, ra, 4, rd, 0x33);
        self.write_slot(dst, rd);
    }

    fn cmp64(&mut self, cond: Cond, dst: u16, a: u16, b: u16) {
        let ra = self.read_slot(a, T0);
        let rb = self.read_slot(b, T1);
        let rd = self.dst_reg(dst, T0);
        match cond {
            Cond::Eq => {
                self.r_type(0x20, rb, ra, 0, rd, 0x33);
                self.i_type(1, rd, 3, rd, 0x13); // sltiu rd, rd, 1
            }
            Cond::Ne => {
                self.r_type(0x20, rb, ra, 0, rd, 0x33);
                self.r_type(0, rd, ZERO, 3, rd, 0x33); // sltu rd, x0, rd
            }
            Cond::Slt => self.r_type(0, rb, ra, 2, rd, 0x33),
            Cond::Sgt => self.r_type(0, ra, rb, 2, rd, 0x33),
            Cond::Sle => {
                self.r_type(0, ra, rb, 2, rd, 0x33);
                self.i_type(1, rd, 4, rd, 0x13); // xori 1
            }
            Cond::Sge => {
                self.r_type(0, rb, ra, 2, rd, 0x33);
                self.i_type(1, rd, 4, rd, 0x13);
            }
            Cond::Ult => self.r_type(0, rb, ra, 3, rd, 0x33),
            Cond::Ugt => self.r_type(0, ra, rb, 3, rd, 0x33),
            Cond::Ule => {
                self.r_type(0, ra, rb, 3, rd, 0x33);
                self.i_type(1, rd, 4, rd, 0x13);
            }
            Cond::Uge => {
                self.r_type(0, rb, ra, 3, rd, 0x33);
                self.i_type(1, rd, 4, rd, 0x13);
            }
        }
        self.write_slot(dst, rd);
    }

    fn fadd64(&mut self, dst: u16, a: u16, b: u16) {
        let ra = self.read_slot(a, T0);
        let rb = self.read_slot(b, T1);
        self.fmv_d_x(10, ra);
        self.fmv_d_x(11, rb);
        self.r_type(0x01, 11, 10, 7, 10, 0x53); // fadd.d fa0, fa0, fa1, dyn
        let rd = self.dst_reg(dst, T0);
        self.fmv_x_d(rd, 10);
        self.write_slot(dst, rd);
    }

    fn fsub64(&mut self, dst: u16, a: u16, b: u16) {
        let ra = self.read_slot(a, T0);
        let rb = self.read_slot(b, T1);
        self.fmv_d_x(10, ra);
        self.fmv_d_x(11, rb);
        self.r_type(0x05, 11, 10, 7, 10, 0x53); // fsub.d
        let rd = self.dst_reg(dst, T0);
        self.fmv_x_d(rd, 10);
        self.write_slot(dst, rd);
    }

    fn fmul64(&mut self, dst: u16, a: u16, b: u16) {
        let ra = self.read_slot(a, T0);
        let rb = self.read_slot(b, T1);
        self.fmv_d_x(10, ra);
        self.fmv_d_x(11, rb);
        self.r_type(0x09, 11, 10, 7, 10, 0x53); // fmul.d
        let rd = self.dst_reg(dst, T0);
        self.fmv_x_d(rd, 10);
        self.write_slot(dst, rd);
    }

    fn fdiv64(&mut self, dst: u16, a: u16, b: u16) {
        let ra = self.read_slot(a, T0);
        let rb = self.read_slot(b, T1);
        self.fmv_d_x(10, ra);
        self.fmv_d_x(11, rb);
        self.r_type(0x0D, 11, 10, 7, 10, 0x53); // fdiv.d
        let rd = self.dst_reg(dst, T0);
        self.fmv_x_d(rd, 10);
        self.write_slot(dst, rd);
    }

    fn sext64(&mut self, dst: u16, src: u16, bits: u8) {
        if bits >= 64 {
            self.copy1(dst, src);
            return;
        }
        let shift = (64 - bits) as i32;
        let rs = self.read_slot(src, T0);
        let rd = self.dst_reg(dst, T0);
        self.i_type(shift, rs, 1, rd, 0x13); // slli rd, rs, shift
        self.i_type(0x400 | shift, rd, 5, rd, 0x13); // srai rd, rd, shift
        self.write_slot(dst, rd);
    }

    fn fmul_add64(&mut self, dst: u16, a: u16, b: u16, c: u16) {
        let ra = self.read_slot(a, T0);
        let rb = self.read_slot(b, T1);
        let rc = self.read_slot(c, T2);
        self.fmv_d_x(10, ra);
        self.fmv_d_x(11, rb);
        self.fmv_d_x(12, rc);
        self.r_type(0x09, 11, 10, 7, 10, 0x53);
        self.r_type(0x01, 12, 10, 7, 10, 0x53);
        let rd = self.dst_reg(dst, T0);
        self.fmv_x_d(rd, 10);
        self.write_slot(dst, rd);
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
        let ra = self.read_slot(a, T0);
        let rb = self.read_slot(b, T1);
        self.fmv_d_x(10, ra);
        self.fmv_d_x(11, rb);
        let rd = self.dst_reg(dst, T0);
        match cond {
            FCond::Oeq => self.r_type(0x51, 11, 10, 2, rd, 0x53),
            FCond::Olt => self.r_type(0x51, 11, 10, 1, rd, 0x53),
            FCond::Ole => self.r_type(0x51, 11, 10, 0, rd, 0x53),
            FCond::Ogt => self.r_type(0x51, 10, 11, 1, rd, 0x53),
            FCond::Oge => self.r_type(0x51, 10, 11, 0, rd, 0x53),
            FCond::Une => {
                self.r_type(0x51, 11, 10, 2, rd, 0x53);
                self.i_type(1, rd, 4, rd, 0x13);
            }
            FCond::Uge => {
                self.r_type(0x51, 11, 10, 1, rd, 0x53);
                self.i_type(1, rd, 4, rd, 0x13);
            }
            FCond::Ugt => {
                self.r_type(0x51, 11, 10, 0, rd, 0x53);
                self.i_type(1, rd, 4, rd, 0x13);
            }
            FCond::Ule => {
                self.r_type(0x51, 10, 11, 1, rd, 0x53);
                self.i_type(1, rd, 4, rd, 0x13);
            }
            FCond::Ult => {
                self.r_type(0x51, 10, 11, 0, rd, 0x53);
                self.i_type(1, rd, 4, rd, 0x13);
            }
            FCond::Ord => {
                self.r_type(0x51, 10, 10, 2, T0, 0x53);
                self.r_type(0x51, 11, 11, 2, T1, 0x53);
                self.r_type(0, T1, T0, 7, rd, 0x33); // and rd, t0, t1
            }
            FCond::Uno => {
                self.r_type(0x51, 10, 10, 2, T0, 0x53);
                self.r_type(0x51, 11, 11, 2, T1, 0x53);
                self.r_type(0, T1, T0, 7, rd, 0x33);
                self.i_type(1, rd, 4, rd, 0x13);
            }
            FCond::One => {
                self.r_type(0x51, 11, 10, 1, T0, 0x53);
                self.r_type(0x51, 10, 11, 1, T1, 0x53);
                self.r_type(0, T1, T0, 6, rd, 0x33); // or rd, t0, t1
            }
            FCond::Ueq => {
                self.r_type(0x51, 11, 10, 1, T0, 0x53);
                self.r_type(0x51, 10, 11, 1, T1, 0x53);
                self.r_type(0, T1, T0, 6, rd, 0x33);
                self.i_type(1, rd, 4, rd, 0x13);
            }
            FCond::False | FCond::True => unreachable!(),
        }
        self.write_slot(dst, rd);
    }

    fn f64_to_f32_bits(&mut self, dst: u16, src: u16) {
        let rs = self.read_slot(src, T0);
        self.fmv_d_x(10, rs);
        self.r_type(0x20, 1, 10, 7, 10, 0x53); // fcvt.s.d fa0, fa0
        let rd = self.dst_reg(dst, T0);
        self.r_type(0x70, 0, 10, 0, rd, 0x53); // fmv.x.w rd, fa0
        self.write_slot(dst, rd);
    }

    fn div64(&mut self, kind: ShiftDiv, dst: u16, a: u16, b: u16) {
        let ra = self.read_slot(a, T0);
        let rb = self.read_slot(b, T1);
        let rd = self.dst_reg(dst, T0);
        let f3 = match kind {
            ShiftDiv::SDiv => 4,
            ShiftDiv::UDiv => 5,
            ShiftDiv::SRem => 6,
            ShiftDiv::URem => 7,
        };
        self.r_type(0x01, rb, ra, f3, rd, 0x33);
        self.write_slot(dst, rd);
    }

    fn shl64_imm(&mut self, dst: u16, a: u16, by: u8) {
        if by == 0 {
            self.copy1(dst, a);
            return;
        }
        let ra = self.read_slot(a, T0);
        let rd = self.dst_reg(dst, T0);
        self.i_type(by as i32, ra, 1, rd, 0x13); // slli
        self.write_slot(dst, rd);
    }

    fn lshr64_imm(&mut self, dst: u16, a: u16, by: u8) {
        if by == 0 {
            self.copy1(dst, a);
            return;
        }
        let ra = self.read_slot(a, T0);
        let rd = self.dst_reg(dst, T0);
        self.i_type(by as i32, ra, 5, rd, 0x13); // srli
        self.write_slot(dst, rd);
    }

    fn ashr64_imm(&mut self, dst: u16, a: u16, by: u8) {
        if by == 0 {
            self.copy1(dst, a);
            return;
        }
        let ra = self.read_slot(a, T0);
        let rd = self.dst_reg(dst, T0);
        self.i_type(0x400 | (by as i32), ra, 5, rd, 0x13); // srai
        self.write_slot(dst, rd);
    }

    fn shl64(&mut self, dst: u16, a: u16, b: u16) {
        let ra = self.read_slot(a, T0);
        let rb = self.read_slot(b, T1);
        let rd = self.dst_reg(dst, T0);
        self.r_type(0x00, rb, ra, 1, rd, 0x33); // sll rd, ra, rb
        self.write_slot(dst, rd);
    }

    fn lshr64(&mut self, dst: u16, a: u16, b: u16) {
        let ra = self.read_slot(a, T0);
        let rb = self.read_slot(b, T1);
        let rd = self.dst_reg(dst, T0);
        self.r_type(0x00, rb, ra, 5, rd, 0x33); // srl rd, ra, rb
        self.write_slot(dst, rd);
    }

    fn ashr64(&mut self, dst: u16, a: u16, b: u16) {
        let ra = self.read_slot(a, T0);
        let rb = self.read_slot(b, T1);
        let rd = self.dst_reg(dst, T0);
        self.r_type(0x20, rb, ra, 5, rd, 0x33); // sra rd, ra, rb
        self.write_slot(dst, rd);
    }

    fn smulh64(&mut self, dst: u16, a: u16, b: u16) {
        let ra = self.read_slot(a, T0);
        let rb = self.read_slot(b, T1);
        let rd = self.dst_reg(dst, T0);
        self.r_type(0x01, rb, ra, 1, rd, 0x33); // mulh rd, ra, rb
        self.write_slot(dst, rd);
    }

    fn umulh64(&mut self, dst: u16, a: u16, b: u16) {
        let ra = self.read_slot(a, T0);
        let rb = self.read_slot(b, T1);
        let rd = self.dst_reg(dst, T0);
        self.r_type(0x01, rb, ra, 3, rd, 0x33); // mulhu rd, ra, rb
        self.write_slot(dst, rd);
    }

    fn bail_if_zero(&mut self, cond: u16) {
        let rc = self.read_slot(cond, T0);
        self.b_cond_bail(Cond::Eq, rc, ZERO);
    }

    fn f32_bits_to_f64(&mut self, dst: u16, src: u16) {
        let rs = self.read_slot(src, T0);
        self.r_type(0x78, 0, rs, 0, 10, 0x53); // fmv.w.x fa0, rs
        self.r_type(0x21, 0, 10, 7, 10, 0x53); // fcvt.d.s fa0, fa0
        let rd = self.dst_reg(dst, T0);
        self.fmv_x_d(rd, 10);
        self.write_slot(dst, rd);
    }

    fn itof64(&mut self, signed: bool, dst: u16, src: u16) {
        let rs = self.read_slot(src, T0);
        let rs2 = if signed { 2 } else { 3 }; // fcvt.d.l / fcvt.d.lu
        self.r_type(0x69, rs2, rs, 7, 10, 0x53);
        let rd = self.dst_reg(dst, T0);
        self.fmv_x_d(rd, 10);
        self.write_slot(dst, rd);
    }

    fn ftoi64(&mut self, signed: bool, dst: u16, src: u16) {
        let rs = self.read_slot(src, T0);
        self.fmv_d_x(10, rs);
        let rd = self.dst_reg(dst, T0);
        let rs2 = if signed { 2 } else { 3 }; // fcvt.l.d / fcvt.lu.d (rm=1 rtz)
        self.r_type(0x61, rs2, 10, 1, rd, 0x53);
        self.write_slot(dst, rd);
    }

    fn select64(&mut self, dst: u16, cond: u16, a: u16, b: u16) {
        let rc = self.read_slot(cond, T0);
        let ra = self.read_slot(a, T1);
        let rb = self.read_slot(b, T2);
        self.i_type(1, rc, 7, T6, 0x13); // andi t6, rc, 1
        self.mv(T0, rb);
        self.emit(Self::encode_b(8, ZERO, T6, 0).unwrap()); // beq t6, x0, +8
        self.mv(T0, ra);
        self.write_slot(dst, T0);
    }

    fn offset(&mut self, dst: u16, base: u16, count: u16, step: i64) {
        let rb = self.read_slot(base, T0);
        let rc = self.read_slot(count, T1);
        self.li(T2, step);
        self.r_type(0x01, T2, rc, 0, T1, 0x33);
        let rd = self.dst_reg(dst, T0);
        self.r_type(0x00, T1, rb, 0, rd, 0x33);
        self.write_slot(dst, rd);
    }

    fn copy1(&mut self, dst: u16, src: u16) {
        let rs = self.read_slot(src, T0);
        self.write_slot(dst, rs);
    }

    fn store_reg_mem(&mut self, offset_slots: usize, src: u16) {
        let rs = self.read_slot(src, T0);
        self.str_mem(rs, offset_slots as u16);
    }

    fn load_reg_mem(&mut self, dst: u16, offset_slots: usize) {
        let rd = self.dst_reg(dst, T0);
        self.ldr_mem(rd, offset_slots as u16);
        self.write_slot(dst, rd);
    }

    fn copy_regs_ptr(&mut self, dst: u16) {
        self.write_slot(dst, S0);
    }

    fn load8(&mut self, dst: u16, addr: u16) {
        let ra = self.read_slot(addr, T0);
        let rd = self.dst_reg(dst, T0);
        self.i_type(0, ra, 4, rd, 0x03); // lbu
        self.write_slot(dst, rd);
    }

    fn load16(&mut self, dst: u16, addr: u16) {
        let ra = self.read_slot(addr, T0);
        let rd = self.dst_reg(dst, T0);
        self.i_type(0, ra, 5, rd, 0x03); // lhu
        self.write_slot(dst, rd);
    }

    fn load32(&mut self, dst: u16, addr: u16) {
        let ra = self.read_slot(addr, T0);
        let rd = self.dst_reg(dst, T0);
        self.i_type(0, ra, 6, rd, 0x03); // lwu
        self.write_slot(dst, rd);
    }

    fn load64(&mut self, dst: u16, addr: u16) {
        let ra = self.read_slot(addr, T0);
        let rd = self.dst_reg(dst, T0);
        self.ld(rd, ra, 0);
        self.write_slot(dst, rd);
    }

    fn load_idx1(&mut self, dst: u16, base: u16, idx: u16) {
        let rb = self.read_slot(base, T0);
        let ri = self.read_slot(idx, T1);
        self.r_type(0, ri, rb, 0, T0, 0x33);
        let rd = self.dst_reg(dst, T0);
        self.i_type(0, T0, 4, rd, 0x03);
        self.write_slot(dst, rd);
    }

    fn load_idx8(&mut self, dst: u16, base: u16, idx: u16) {
        let rb = self.read_slot(base, T0);
        let ri = self.read_slot(idx, T1);
        self.i_type(3, ri, 1, T1, 0x13); // slli 3
        self.r_type(0, T1, rb, 0, T0, 0x33);
        let rd = self.dst_reg(dst, T0);
        self.ld(rd, T0, 0);
        self.write_slot(dst, rd);
    }

    fn store8(&mut self, val: u16, addr: u16) {
        let rv = self.read_slot(val, T0);
        let ra = self.read_slot(addr, T1);
        self.s_type(0, rv, ra, 0, 0x23); // sb
    }

    fn store16(&mut self, val: u16, addr: u16) {
        let rv = self.read_slot(val, T0);
        let ra = self.read_slot(addr, T1);
        self.s_type(0, rv, ra, 1, 0x23); // sh
    }

    fn store32(&mut self, val: u16, addr: u16) {
        let rv = self.read_slot(val, T0);
        let ra = self.read_slot(addr, T1);
        self.s_type(0, rv, ra, 2, 0x23); // sw
    }

    fn store64(&mut self, val: u16, addr: u16) {
        let rv = self.read_slot(val, T0);
        let ra = self.read_slot(addr, T1);
        self.sd(rv, ra, 0);
    }

    fn store_idx1(&mut self, val: u16, base: u16, idx: u16) {
        let rb = self.read_slot(base, T0);
        let ri = self.read_slot(idx, T1);
        self.r_type(0, ri, rb, 0, T1, 0x33);
        let rv = self.read_slot(val, T0);
        self.s_type(0, rv, T1, 0, 0x23);
    }

    fn store_idx8(&mut self, val: u16, base: u16, idx: u16) {
        let rb = self.read_slot(base, T0);
        let ri = self.read_slot(idx, T1);
        self.i_type(3, ri, 1, T1, 0x13);
        self.r_type(0, T1, rb, 0, T1, 0x33);
        let rv = self.read_slot(val, T0);
        self.sd(rv, T1, 0);
    }

    fn load_agg2(&mut self, dst: u16, addr: u16, off1: u16) {
        let ra = self.read_slot(addr, T0);
        self.mv(T0, ra);
        self.ld(T1, T0, 0);
        self.write_slot(dst, T1);
        self.addi(T0, T0, off1 as i32);
        self.ld(T1, T0, 0);
        self.write_slot(dst + 1, T1);
    }

    fn store_agg2(&mut self, val: u16, addr: u16, off1: u16) {
        let ra = self.read_slot(addr, T0);
        self.mv(T0, ra);
        let v0 = self.read_slot(val, T1);
        self.sd(v0, T0, 0);
        self.addi(T0, T0, off1 as i32);
        let v1 = self.read_slot(val + 1, T1);
        self.sd(v1, T0, 0);
    }

    fn simd_load(&mut self, kind: SimdKind, dst: u16, addr: u16) {
        self.vsetivli(SimdKind::I64x2);
        let ra = self.read_slot(addr, T0);
        self.mv(T0, ra);
        for c in 0..kind.chunks128() {
            if c > 0 {
                self.addi(T0, T0, 16);
            }
            self.emit((1 << 25) | (T0 << 15) | (7 << 12) | (1 << 7) | 0x07); // vle64.v v1, (t0)
            self.str_vreg_slot(1, dst + (c * 2) as u16, SimdKind::I64x2);
        }
    }

    fn simd_store(&mut self, kind: SimdKind, val: u16, addr: u16) {
        self.vsetivli(SimdKind::I64x2);
        let ra = self.read_slot(addr, T0);
        self.mv(T0, ra);
        for c in 0..kind.chunks128() {
            if c > 0 {
                self.addi(T0, T0, 16);
            }
            self.ldr_vreg_slot(1, val + (c * 2) as u16, SimdKind::I64x2);
            self.emit((1 << 25) | (T0 << 15) | (7 << 12) | (1 << 7) | 0x27); // vse64.v v1, (t0)
        }
    }

    fn simd_splat(&mut self, kind: SimdKind, dst: u16, scalar: u16) {
        let ckind = kind.chunk128();
        self.vsetivli(ckind);
        let rs = self.read_slot(scalar, T0);
        self.rv_vop(0b010111, 0, rs, 4, 1); // vmv.v.x v1, rs
        for c in 0..kind.chunks128() {
            self.str_vreg_slot(1, dst + (c * 2) as u16, ckind);
        }
    }

    fn simd_binop(&mut self, kind: SimdKind, op: SimdBinOp, dst: u16, a: u16, b: u16) -> Option<()> {
        let ckind = kind.chunk128();
        let (f6, f3) = match (ckind.is_float(), op) {
            (_, SimdBinOp::And) => (0b001001, 0),    // vand.vv
            (_, SimdBinOp::Or) => (0b001010, 0),     // vor.vv
            (_, SimdBinOp::Xor) => (0b001011, 0),    // vxor.vv
            (false, SimdBinOp::Add) => (0b000000, 0), // vadd.vv
            (false, SimdBinOp::Sub) => (0b000010, 0), // vsub.vv
            (false, SimdBinOp::Mul) => (0b100101, 2), // vmul.vv
            (false, SimdBinOp::Shl) => (0b100101, 0), // vsll.vv
            (false, SimdBinOp::LShr) => (0b101000, 0), // vsrl.vv
            (false, SimdBinOp::AShr) => (0b101001, 0), // vsra.vv
            (true, SimdBinOp::Add) => (0b000000, 1),  // vfadd.vv
            (true, SimdBinOp::Sub) => (0b000010, 1),  // vfsub.vv
            (true, SimdBinOp::Mul) => (0b100100, 1),  // vfmul.vv
            (true, SimdBinOp::Div) => (0b100000, 1),  // vfdiv.vv
            _ => return None,
        };
        self.vsetivli(ckind);
        for c in 0..kind.chunks128() {
            let off = (c * 2) as u16;
            self.ldr_vreg_slot(1, a + off, ckind);
            self.ldr_vreg_slot(2, b + off, ckind);
            self.rv_vop(f6, 1, 2, f3, 1);
            self.str_vreg_slot(1, dst + off, ckind);
        }
        Some(())
    }

    fn simd_fma(&mut self, kind: SimdKind, dst: u16, a: u16, b: u16, c: u16) -> Option<()> {
        if !kind.is_float() {
            return None;
        }
        let ckind = kind.chunk128();
        self.vsetivli(ckind);
        for ch in 0..kind.chunks128() {
            let off = (ch * 2) as u16;
            self.ldr_vreg_slot(1, c + off, ckind);
            self.ldr_vreg_slot(2, a + off, ckind);
            self.ldr_vreg_slot(3, b + off, ckind);
            self.rv_vop(0b101100, 3, 2, 1, 1); // vfmacc.vv v1, v2, v3
            self.str_vreg_slot(1, dst + off, ckind);
        }
        Some(())
    }

    fn simd_reduce_add(&mut self, kind: SimdKind, dst: u16, src: u16) -> Option<()> {
        let ckind = kind.chunk128();
        self.vsetivli(ckind);
        self.ldr_vreg_slot(1, src, ckind);
        for ch in 1..kind.chunks128() {
            self.ldr_vreg_slot(2, src + (ch * 2) as u16, ckind);
            if ckind.is_float() {
                self.rv_vop(0b000000, 1, 2, 1, 1); // vfadd.vv
            } else {
                self.rv_vop(0b000000, 1, 2, 0, 1); // vadd.vv
            }
        }
        self.rv_vop(0b010111, 0, ZERO, 4, 2); // v2 = 0
        if ckind.is_float() {
            self.rv_vop(0b000001, 1, 2, 1, 3); // vfredusum.vs v3, v1, v2
        } else {
            self.rv_vop(0b000000, 1, 2, 2, 3); // vredsum.vs v3, v1, v2
        }
        self.rv_vop(0b010000, 3, 0, 2, T0); // vmv.x.s t0, v3
        self.write_slot(dst, T0);
        Some(())
    }

    fn simd_extract_const(&mut self, kind: SimdKind, dst: u16, src: u16, lane: u16) {
        let off = (src as i64) * 8 + (lane as usize * kind.elem_bytes()) as i64;
        self.li(T1, off);
        self.r_type(0, T1, S0, 0, T1, 0x33);
        match kind.elem_bytes() {
            1 => self.i_type(0, T1, 4, T0, 0x03), // lbu
            2 => self.i_type(0, T1, 5, T0, 0x03), // lhu
            4 => self.i_type(0, T1, 6, T0, 0x03), // lwu
            _ => self.ld(T0, T1, 0),
        }
        self.write_slot(dst, T0);
    }

    fn simd_insert_const(&mut self, kind: SimdKind, dst: u16, src: u16, val: u16, lane: u16) {
        if dst != src {
            for w in 0..kind.words() as u16 {
                self.copy1(dst + w, src + w);
            }
        }
        let off = (dst as i64) * 8 + (lane as usize * kind.elem_bytes()) as i64;
        self.li(T1, off);
        self.r_type(0, T1, S0, 0, T1, 0x33);
        let rv = self.read_slot(val, T0);
        match kind.elem_bytes() {
            1 => self.s_type(0, rv, T1, 0, 0x23), // sb
            2 => self.s_type(0, rv, T1, 1, 0x23), // sh
            4 => self.s_type(0, rv, T1, 2, 0x23), // sw
            _ => self.sd(rv, T1, 0),
        }
    }

    fn simd_extract_dyn(&mut self, kind: SimdKind, dst: u16, src: u16, idx: u16) {
        let ri = self.read_slot(idx, T0);
        self.li(T1, kind.lanes() as i64);
        self.b_cond_bail(Cond::Uge, ri, T1);
        let shift = kind.elem_bytes().trailing_zeros() as i32;
        if shift > 0 {
            self.i_type(shift, ri, 1, T1, 0x13); // slli t1, ri, shift
        } else {
            self.mv(T1, ri);
        }
        self.li(T2, (src as i64) * 8);
        self.r_type(0, T2, S0, 0, T2, 0x33);
        self.r_type(0, T1, T2, 0, T1, 0x33);
        match kind.elem_bytes() {
            1 => self.i_type(0, T1, 4, T0, 0x03),
            2 => self.i_type(0, T1, 5, T0, 0x03),
            4 => self.i_type(0, T1, 6, T0, 0x03),
            _ => self.ld(T0, T1, 0),
        }
        self.write_slot(dst, T0);
    }

    fn simd_insert_dyn(&mut self, kind: SimdKind, dst: u16, src: u16, val: u16, idx: u16) {
        if dst != src {
            for w in 0..kind.words() as u16 {
                self.copy1(dst + w, src + w);
            }
        }
        let ri = self.read_slot(idx, T0);
        self.li(T1, kind.lanes() as i64);
        self.b_cond_bail(Cond::Uge, ri, T1);
        let shift = kind.elem_bytes().trailing_zeros() as i32;
        if shift > 0 {
            self.i_type(shift, ri, 1, T1, 0x13);
        } else {
            self.mv(T1, ri);
        }
        self.li(T2, (dst as i64) * 8);
        self.r_type(0, T2, S0, 0, T2, 0x33);
        self.r_type(0, T1, T2, 0, T1, 0x33);
        let rv = self.read_slot(val, T0);
        match kind.elem_bytes() {
            1 => self.s_type(0, rv, T1, 0, 0x23),
            2 => self.s_type(0, rv, T1, 1, 0x23),
            4 => self.s_type(0, rv, T1, 2, 0x23),
            _ => self.sd(rv, T1, 0),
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
        self.addi(SP, SP, -64);
        for (out_i, &m) in mask.iter().enumerate() {
            let (base_slot, in_lane) = if m < src_lanes {
                (a, m as usize)
            } else if m < 2 * src_lanes {
                (b, (m - src_lanes) as usize)
            } else {
                return None;
            };
            let src_off = (base_slot as i64) * 8 + (in_lane * eb) as i64;
            let dst_off = (out_i * eb) as i32;
            self.li(T1, src_off);
            self.r_type(0, T1, S0, 0, T1, 0x33);
            match eb {
                1 => {
                    self.i_type(0, T1, 4, T0, 0x03);
                    self.s_type(dst_off, T0, SP, 0, 0x23);
                }
                2 => {
                    self.i_type(0, T1, 5, T0, 0x03);
                    self.s_type(dst_off, T0, SP, 1, 0x23);
                }
                4 => {
                    self.i_type(0, T1, 6, T0, 0x03);
                    self.s_type(dst_off, T0, SP, 2, 0x23);
                }
                _ => {
                    self.ld(T0, T1, 0);
                    self.sd(T0, SP, dst_off);
                }
            }
        }
        for w in 0..dst_kind.words() as u16 {
            self.ld(T0, SP, (w as i32) * 8);
            self.write_slot(dst + w, T0);
        }
        self.addi(SP, SP, 64);
        Some(())
    }

    fn jmp(&mut self, edge: EdgeMoves<'_>, cur_op: usize) -> Option<()> {
        self.emit_moves(edge)?;
        if edge.target_op != cur_op + 1 {
            self.j_to(edge.target_op);
        }
        Some(())
    }

    fn jmp_if(&mut self, cond_slot: u16, then: EdgeMoves<'_>, otherwise: EdgeMoves<'_>, cur_op: usize) -> Option<()> {
        let rc = self.read_slot(cond_slot, T0);
        let br_else = self.code.len();
        self.emit(0);
        self.emit_moves(then)?;
        self.j_to(then.target_op);
        let else_word = self.code.len();
        let rel = ((else_word as i32) - (br_else as i32)) * 4;
        self.code[br_else] = Self::encode_b(rel, ZERO, rc, 0)?;
        self.emit_moves(otherwise)?;
        if otherwise.target_op != cur_op + 1 {
            self.j_to(otherwise.target_op);
        }
        Some(())
    }

    fn cmp_jmp_fast(&mut self, cond: Cond, a: u16, b: u16, then_op: usize, else_op: usize, cur_op: usize) {
        let ra = self.read_slot(a, T0);
        let rb = self.read_slot(b, T1);
        if else_op == cur_op + 1 {
            self.b_cond_to(cond, ra, rb, then_op);
        } else if then_op == cur_op + 1 {
            self.b_cond_to(cond.invert(), ra, rb, else_op);
        } else {
            self.b_cond_to(cond, ra, rb, then_op);
            self.j_to(else_op);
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
        let ra = self.read_slot(a, T0);
        let rb = self.read_slot(b, T1);
        let (f3, rs1, rs2) = Self::branch_pair(cond.invert(), ra, rb);
        let br_else = self.code.len();
        self.emit(0);
        self.emit_moves(then)?;
        self.j_to(then.target_op);
        let else_word = self.code.len();
        let rel = ((else_word as i32) - (br_else as i32)) * 4;
        self.code[br_else] = Self::encode_b(rel, rs2, rs1, f3)?;
        self.emit_moves(otherwise)?;
        if otherwise.target_op != cur_op + 1 {
            self.j_to(otherwise.target_op);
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
        self.b_cond_bail(Cond::Eq, S2, ZERO);
        let frame_bytes = i32::try_from(frame_slots * 8).ok()?;
        self.li(T0, frame_bytes as i64);
        self.r_type(0, T0, S0, 0, A0, 0x33); // a0 = s0 + frame_bytes
        self.r_type(0, T0, A0, 0, T1, 0x33); // t1 = a0 + frame_bytes
        self.b_cond_bail(Cond::Ugt, T1, S1);
        for (&arg, &param) in arg_slots.iter().zip(param_slots) {
            let ra = self.read_slot(arg, T0);
            let off = (param as i32) * 8;
            if off < 2048 {
                self.sd(ra, A0, off);
            } else {
                return None;
            }
        }
        self.mv(A1, S1);
        self.addi(A2, S2, -1);
        self.mv(A3, S3);
        let jal_at = self.code.len();
        let rel = ((self.entry_word as i32) - (jal_at as i32)) * 4;
        self.emit(Self::encode_jal(rel, RA)?);
        self.i_type(0, S3, 4, T0, 0x03); // lbu t0, 0(s3)
        self.b_cond_bail(Cond::Ne, T0, ZERO);
        if let Some(rslot) = ret_slot {
            self.write_slot(rslot, A0);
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
        self.b_cond_bail(Cond::Eq, S2, ZERO);
        let caller_bytes = i32::try_from(caller_slots * 8).ok()?;
        let callee_bytes = i32::try_from(callee_slots * 8).ok()?;
        self.li(T0, caller_bytes as i64);
        self.r_type(0, T0, S0, 0, A0, 0x33); // a0 = s0 + caller_bytes
        self.li(T0, callee_bytes as i64);
        self.r_type(0, T0, A0, 0, T1, 0x33); // t1 = a0 + callee_bytes
        self.b_cond_bail(Cond::Ugt, T1, S1);
        for (&arg, &param) in arg_slots.iter().zip(param_slots) {
            let ra = self.read_slot(arg, T0);
            let off = (param as i32) * 8;
            if off < 2048 {
                self.sd(ra, A0, off);
            } else {
                return None;
            }
        }
        self.mv(A1, S1);
        self.addi(A2, S2, -1);
        self.mv(A3, S3);
        self.li(T6, target_addr as i64);
        self.i_type(0, T6, 0, RA, 0x67); // jalr ra, t6, 0
        self.i_type(0, S3, 4, T0, 0x03); // lbu t0, 0(s3)
        self.b_cond_bail(Cond::Ne, T0, ZERO);
        if let Some(rslot) = ret_slot {
            self.write_slot(rslot, A0);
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
        const STAGE: [u32; 6] = [T0, T1, T2, 28, 29, 30]; // t0..t5
        if arg_slots.len() > STAGE.len() {
            return None;
        }
        let callee_bytes = i32::try_from(callee_slots * 8).ok()?;
        self.li(T0, callee_bytes as i64);
        self.r_type(0, T0, S0, 0, T1, 0x33); // t1 = s0 + callee_bytes
        self.b_cond_bail(Cond::Ugt, T1, S1);
        for (k, &arg) in arg_slots.iter().enumerate() {
            let r = self.read_slot(arg, STAGE[k]);
            if r != STAGE[k] {
                self.mv(STAGE[k], r);
            }
        }
        for (k, &param) in param_slots.iter().enumerate().take(arg_slots.len()) {
            let off = (param as i32) * 8;
            if off < 2048 {
                self.sd(STAGE[k], S0, off);
            } else {
                return None;
            }
        }
        self.mv(A0, S0);
        self.mv(A1, S1);
        self.mv(A2, S2);
        self.mv(A3, S3);
        self.li(T6, target_addr as i64);
        self.emit_restore_frame();
        self.i_type(0, T6, 0, ZERO, 0x67); // jr t6
        Some(())
    }

    fn call_c(
        &mut self,
        target_addr: usize,
        arg_slots: &[u16],
        pass_bail: bool,
        ret_slot: Option<u16>,
    ) -> Option<()> {
        const ARG_REGS: [u32; 6] = [A0, A1, A2, A3, A4, A5];
        let total_args = arg_slots.len() + usize::from(pass_bail);
        if total_args > ARG_REGS.len() {
            return None;
        }
        for (k, &arg) in arg_slots.iter().enumerate() {
            let r = self.read_slot(arg, ARG_REGS[k]);
            if r != ARG_REGS[k] {
                self.mv(ARG_REGS[k], r);
            }
        }
        if pass_bail {
            self.mv(ARG_REGS[arg_slots.len()], S3);
        }
        self.li(T6, target_addr as i64);
        self.i_type(0, T6, 0, RA, 0x67); // jalr ra, t6, 0
        if pass_bail {
            self.i_type(0, S3, 4, T0, 0x03); // lbu t0, 0(s3)
            self.b_cond_bail(Cond::Ne, T0, ZERO);
        }
        if let Some(rslot) = ret_slot {
            self.write_slot(rslot, A0);
        }
        Some(())
    }

    fn alloca_const(&mut self, dst: u16, bytes: u32, alloc_fn: extern "C" fn(usize) -> usize) {
        self.li(A0, bytes as i64);
        self.li(T6, alloc_fn as *const () as usize as i64);
        self.i_type(0, T6, 0, RA, 0x67); // jalr ra, t6, 0
        self.write_slot(dst, A0);
    }

    fn alloca_dyn(&mut self, dst: u16, count: u16, each: u32, alloc_fn: extern "C" fn(usize) -> usize) {
        let rc = self.read_slot(count, T0);
        self.li(T1, each as i64);
        self.r_type(0x01, T1, rc, 0, A0, 0x33);
        self.b_cond_bail(Cond::Slt, A0, ZERO);
        self.li(T6, alloc_fn as *const () as usize as i64);
        self.i_type(0, T6, 0, RA, 0x67);
        self.write_slot(dst, A0);
    }

    fn ret(&mut self, src: Option<u16>) {
        if let Some(s) = src {
            let rs = self.read_slot(s, A0);
            self.mv(A0, rs);
        } else {
            self.li(A0, 0);
        }
        self.emit_epilogue();
    }

    fn finish_bytes(mut self) -> Option<Vec<u8>> {
        if !self.bail_fixups.is_empty() {
            // one stub for each op that gives up: it names the op (`t0`) and goes to the part they share
            let mut stubs: Vec<(usize, usize, usize)> = Vec::new();
            for (at, kind, op) in std::mem::take(&mut self.bail_fixups) {
                let stub = match stubs.iter().find(|&&(o, ..)| o == op) {
                    Some(&(_, stub, _)) => stub,
                    None => {
                        let stub = self.code.len();
                        self.li(T0, op as i64);
                        stubs.push((op, stub, self.code.len()));
                        self.emit(0); // j common
                        stub
                    }
                };
                let rel = ((stub as i32) - (at as i32)) * 4;
                Self::patch(&mut self.code[at], rel, &kind)?;
            }
            let common = self.code.len();
            for (_, _, jump) in stubs {
                let rel = ((common as i32) - (jump as i32)) * 4;
                self.code[jump] = Self::encode_jal(rel, ZERO)?;
            }
            // then the part they share, last: write the registers back, report, raise the flag, return
            if let Some(give_up) = self.give_up {
                for slot in 0..give_up.slots as u16 {
                    if let Some(r) = self.reg_of(slot) {
                        self.str_mem(r, slot);
                    }
                }
                self.li(A0, give_up.context as i64);
                self.mv(A1, T0);
                self.mv(A2, S0);
                self.li(T6, give_up.hook as usize as i64);
                self.i_type(0, T6, 0, RA, 0x67); // jalr ra, t6, 0
            }
            self.li(T0, 1);
            self.s_type(0, T0, S3, 0, 0x23); // sb t0, 0(s3)
            self.li(A0, 0);
            self.emit_epilogue();
        }
        for f in &self.fixups {
            let target_word = *self.op_offsets.get(f.target_op)?;
            let rel = ((target_word as i32) - (f.at as i32)) * 4;
            Self::patch(&mut self.code[f.at], rel, &f.kind)?;
        }
        let mut bytes = Vec::with_capacity(self.code.len() * 4);
        for w in self.code {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        Some(bytes)
    }
}
