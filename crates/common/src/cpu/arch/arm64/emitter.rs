//! AArch64 assembler emitter.
//!
//! All A64 instructions are 32-bit little-endian.
//! GPR width convention:
//!   64 → Xn instructions (MOV, ADD, LDR etc. use 64-bit forms)
//!   32 → Wn instructions
//! Float/SIMD width:
//!   32  → Sn (single)
//!   64  → Dn (double)
//!   128 → Qn / Vn (SIMD vector)

use dark_lang_adt::dual_mapped_vec::{CodePos, CodePtr, DualMappedVec};

use crate::cpu::{
    arch::{AsmError, EmittedFn, Label, Reloc, RelocKind, RelocTarget},
    regs::RegView,
};

use super::{
    arrangement::Arrangement,
    inst::{Cc, EncBit, Extend, Inst, Prfop, Shift, field},
};

pub struct Arm64Emitter<'a> {
    buf: &'a mut DualMappedVec,
    start: CodePos,
    labels: Vec<Option<CodePtr>>,
    relocs: Vec<Reloc>,
}

impl<'a> Arm64Emitter<'a> {
    // SF bit (bit 31): 1 = 64-bit (X) register, 0 = 32-bit (W) register.
    // Present in all data-processing and load/store scalar instructions.
    #[inline(always)]
    fn sf(r: RegView) -> u32 {
        if r.width == 64 { EncBit::SF.bits() } else { 0 }
    }

    // Q bit (bit 30): 1 = 128-bit (V.16B / .8H / .4S / .2D) vector register,
    // 0 = 64-bit (V.8B / .4H / .2S / .1D).
    #[inline(always)]
    fn q(arr: Arrangement) -> u32 {
        if arr.is_128bit() { EncBit::Q.bits() } else { 0 }
    }

    /// U bit for SIMD: `EncBit::U` when u == 1, else 0.
    #[inline(always)]
    fn u_bit(u: u32) -> u32 {
        if u != 0 { EncBit::U.bits() } else { 0 }
    }

    /// `ftype` raw value (0 = S/32-bit, 1 = D/64-bit, 3 = H/16-bit).
    #[inline(always)]
    fn ftype(r: RegView) -> u32 {
        match r.width {
            32 => 0,
            16 => 3,
            _ => 1,
        }
    }

    // size encoding for load/store single-register instructions (bits [31:30]).
    //   0 = byte (8-bit), 1 = halfword (16-bit), 2 = word (32-bit), 3 = doubleword (64-bit).
    // This is a separate 2-bit field from SF and occupies bits [31:30] in the LS encoding class.
    #[inline(always)]
    fn ls_size(width: u16) -> u32 {
        match width {
            8 => 0,
            16 => 1,
            32 => 2,
            64 => 3,
            _ => panic!("invalid LS width"),
        }
    }

    /// Register index as u32.
    #[inline(always)]
    fn ri(r: RegView) -> u32 {
        r.reg.index as u32
    }

    // scalar_ftype: the 2-bit ftype field for FP data-processing instructions.
    //   ftype=0 -> Sn (32-bit / f32)
    //   ftype=1 -> Dn (64-bit / f64)
    //   ftype=3 -> Hn (16-bit / f16, requires FEAT_FP16; also bf16 for BFCVT)
    // Panics for B-width registers which have no float encoding.
    #[inline(always)]
    fn scalar_ftype(r: RegView) -> u32 {
        match r.width {
            32 => 0,
            64 => 1,
            16 => 3,
            w => panic!("no scalar ftype for width {w}"),
        }
    }
}

impl<'a> Arm64Emitter<'a> {
    pub fn new(buf: &'a mut DualMappedVec) -> Self {
        let start = buf.pos();
        Self {
            buf,
            start,
            labels: Vec::new(),
            relocs: Vec::new(),
        }
    }

    // Allocate a forward-reference label. Must be bound before build().
    pub fn label(&mut self) -> Label {
        let id = self.labels.len() as u32;
        self.labels.push(None);
        Label(id)
    }

    /// Bind a label to the current write position.
    pub fn bind(&mut self, lbl: Label) {
        self.labels[lbl.0 as usize] = Some(self.pos());
    }

    pub fn pos(&self) -> CodePtr {
        DualMappedVec::pos_to_ptr(self.buf.pos())
    }

    /// Emit one 32-bit instruction word (all A64 instructions are 4 bytes).
    /// Returns the CodePtr where it was written — useful for immediate patching.
    fn emit(&mut self, insn: u32) -> Result<CodePtr, AsmError> {
        Ok(self.buf.push_u32(insn)?)
    }

    // Emit a branch placeholder (zeroed offset) and queue it for relocation
    // at build() time. The relocation kind determines the offset field width.
    fn emit_placeholder(
        &mut self,
        opcode_bits: u32,
        kind: RelocKind,
        lbl: Label,
    ) -> Result<(), AsmError> {
        let at = self.emit(opcode_bits)?; // zeroed offset field
        self.relocs.push(Reloc {
            at,
            kind,
            target: RelocTarget::Label(lbl),
        });
        Ok(())
    }

    pub fn build(self) -> Result<EmittedFn, AsmError> {
        for reloc in &self.relocs {
            let target_ptr = match &reloc.target {
                RelocTarget::Label(l) => {
                    self.labels[l.0 as usize].ok_or(AsmError::UnboundLabel(*l))?
                }
            };

            let at_addr = self.buf.rx_at(reloc.at) as i64;
            let target_addr = self.buf.rx_at(target_ptr) as i64;
            let delta_bytes = target_addr - at_addr;

            match reloc.kind {
                RelocKind::Rel26 => {
                    // B / BL: delta in units of 4 bytes, 26-bit signed field.
                    // Range: ±128 MiB
                    let delta = delta_bytes / 4;
                    let max = 1 << 25;
                    let min = -max;
                    if delta < min || delta >= max {
                        return Err(AsmError::BranchOutOfRange {
                            kind: reloc.kind,
                            at: reloc.at,
                            target: target_ptr,
                            delta,
                        });
                    }

                    let old = self.buf.read_u32(reloc.at);
                    let patched = (old & !field::IMM26_MASK) | ((delta as u32) & field::IMM26_MASK);
                    self.buf.patch_u32(reloc.at, patched);
                }
                RelocKind::Rel19 => {
                    // B.cond / CBZ / CBNZ: delta in units of 4, 19-bit signed field
                    // at bits [23:5]. Range: ±1 MiB
                    let delta = delta_bytes / 4;

                    let max = 1 << 18;
                    let min = -max;

                    if delta < min || delta >= max {
                        return Err(AsmError::BranchOutOfRange {
                            kind: reloc.kind,
                            at: reloc.at,
                            target: target_ptr,
                            delta,
                        });
                    }

                    let old = self.buf.read_u32(reloc.at);
                    let mask = field::IMM19_MASK << field::IMM19;
                    let patched =
                        (old & !mask) | (((delta as u32) & field::IMM19_MASK) << field::IMM19);
                    self.buf.patch_u32(reloc.at, patched);
                }
                RelocKind::Rel14 => {
                    // TBZ / TBNZ: 14-bit instruction-offset, ±32 KiB.
                    // Field lives at bits [18:5] (shift = field::IMM14 = 5).
                    let delta = delta_bytes / 4;

                    if delta < -(1 << 13) || delta >= (1 << 13) {
                        return Err(AsmError::BranchOutOfRange {
                            kind: reloc.kind,
                            at: reloc.at,
                            target: target_ptr,
                            delta,
                        });
                    }

                    let mask = field::IMM14_MASK << field::IMM14;
                    let old = self.buf.read_u32(reloc.at);
                    let patched =
                        (old & !mask) | (((delta as u32) & field::IMM14_MASK) << field::IMM14);
                    self.buf.patch_u32(reloc.at, patched);
                }
                RelocKind::Abs64 => {
                    self.buf.patch_u64(reloc.at, target_addr as u64);
                }
            }
        }

        let start = DualMappedVec::pos_to_ptr(self.start);
        let end = self.pos();
        Ok(EmittedFn { start, end })
    }
}

// =============================================================================
// MARK: Data movement
// =============================================================================

impl<'a> Arm64Emitter<'a> {
    /// MOV Rd, Rm
    /// Copy register to register. Encoded as ORR Rd, XZR, Rm (shifted register,
    /// shift amount = 0). The zero register XZR provides the identity element
    /// for OR, making this a pure move. W-form truncates to 32 bits.
    pub fn mov_rr(&mut self, dst: RegView, src: RegView) -> Result<(), AsmError> {
        self.emit(
            Inst::MovRr.base() | Self::sf(dst) | (Self::ri(src) << field::RM) | Self::ri(dst),
        )?;
        Ok(())
    }

    /// MOVZ Rd, #imm16, LSL #(hw*16)
    /// Move 16-bit immediate into the halfword selected by hw (0..=3) and
    /// zero all other halfwords. hw=0 targets bits [15:0], hw=1 [31:16], etc.
    /// This is the first instruction in a MOVZ+MOVK sequence for 32/64-bit constants.
    pub fn movz(&mut self, dst: RegView, imm16: u16, hw: u8) -> Result<(), AsmError> {
        self.emit(
            Inst::Movz.base()
                | Self::sf(dst)
                | ((hw as u32 & field::HW_MASK) << field::HW)
                | ((imm16 as u32) << field::IMM16)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// MOVK Rd, #imm16, LSL #(hw*16)
    /// Move 16-bit immediate into the selected halfword and KEEP all other
    /// halfwords unchanged. Used as the follow-on instruction after MOVZ when
    /// a constant requires more than 16 significant bits.
    pub fn movk(&mut self, dst: RegView, imm16: u16, hw: u8) -> Result<(), AsmError> {
        self.emit(
            Inst::Movk.base()
                | Self::sf(dst)
                | ((hw as u32 & field::HW_MASK) << field::HW)
                | ((imm16 as u32) << field::IMM16)
                | Self::ri(dst),
        )?;

        Ok(())
    }

    /// MOVN Rd, #~imm16, LSL #(hw*16)
    /// Move the bitwise NOT of the 16-bit immediate into the selected halfword,
    /// set all other halfwords to 1 (all-ones). Useful for loading negative
    /// constants that are close to -1 without a MOVZ+MOVK sequence.
    pub fn movn(&mut self, dst: RegView, imm16: u16, hw: u8) -> Result<(), AsmError> {
        self.emit(
            Inst::Movn.base()
                | Self::sf(dst)
                | ((hw as u32 & field::HW_MASK) << field::HW)
                | ((imm16 as u32) << field::IMM16)
                | Self::ri(dst),
        )?;

        Ok(())
    }

    /// MOV Xd, SP  (encoded as ADD Xd, SP, #0)
    /// Read the stack pointer into a general-purpose register. SP (index 31 in
    /// the load/store and data-processing address context) is not accessible to
    /// ORR-encoded MOV; ADD with immediate 0 is the architecturally-defined
    /// way to transfer SP to a GPR.
    pub fn mov_sp_to(&mut self, dst: RegView) -> Result<(), AsmError> {
        self.emit(Inst::MovSpToGpr.base() | Self::sf(dst) | Self::ri(dst))?;
        Ok(())
    }

    /// MOV SP, Xn  (encoded as ADD SP, Xn, #0)
    /// Write a general-purpose register value into the stack pointer. Same
    /// reason as mov_sp_to: ORR cannot target SP, so ADD is used.
    pub fn mov_to_sp(&mut self, src: RegView) -> Result<(), AsmError> {
        self.emit(Inst::MovGprToSp.base() | Self::sf(src) | (Self::ri(src) << field::RN))?;
        Ok(())
    }

    /// MRS Xt, sysreg
    /// Move System Register to GPR. Reads a 64-bit system register (identified
    /// by a 15-bit encoding) into Xt. Common uses: reading NZCV, FPCR, FPSR,
    /// or the cycle counter CNTVCT_EL0. The L=1 bit in the encoding indicates
    /// a read operation.
    pub fn mrs(&mut self, dst: RegView, sysreg: u32) -> Result<(), AsmError> {
        self.emit(
            Inst::Mrs.base() | ((sysreg & field::SYSREG_MASK) << field::SYSREG) | Self::ri(dst),
        )?;
        Ok(())
    }

    /// MSR sysreg, Xt
    /// Move GPR to System Register. Writes Xt into the specified system register.
    /// Common uses: setting NZCV flags explicitly, configuring FPCR rounding mode,
    /// or updating thread-local pointer TPIDR_EL0. The L=0 bit indicates a write.
    pub fn msr(&mut self, sysreg: u32, src: RegView) -> Result<(), AsmError> {
        self.emit(
            Inst::Msr.base() | ((sysreg & field::SYSREG_MASK) << field::SYSREG) | Self::ri(src),
        )?;
        Ok(())
    }
}

// =============================================================================
// MARK: Arithmetic
// =============================================================================

impl<'a> Arm64Emitter<'a> {
    /// ADD Rd, Rn, Rm
    /// Integer add (no flags). The shifted-register form with shift=0 is
    /// equivalent to plain register add. Does not set NZCV.
    pub fn add_rr(&mut self, dst: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit(
            Inst::AddRr.base()
                | Self::sf(dst)
                | (Self::ri(b) << field::RM)
                | (Self::ri(a) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// ADD Rd, Rn, Rm, <shift> #imm6
    /// Integer add with the second operand optionally shifted by a 6-bit
    /// immediate amount. Shift types: LSL (logical shift left), LSR (logical
    /// shift right), ASR (arithmetic shift right). ROR is not valid here.
    /// Useful for address arithmetic, e.g. ADD Xd, Xbase, Xidx, LSL #3.
    pub fn add_rr_sh(
        &mut self,
        dst: RegView,
        a: RegView,
        b: RegView,
        sh: Shift,
        imm6: u8,
    ) -> Result<(), AsmError> {
        self.emit(
            Inst::AddRrSh.base()
                | Self::sf(dst)
                | ((sh as u32) << field::SHIFT)
                | (Self::ri(b) << field::RM)
                | ((imm6 as u32 & field::IMM6_MASK) << field::IMM6)
                | (Self::ri(a) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// ADD Rd, Rn, Rm, <extend> #imm3
    /// Integer add with the second operand sign- or zero-extended before
    /// adding. The extend type selects which low bits of Rm to use and how to
    /// widen them: UXTB (zero-extend byte), SXTH (sign-extend halfword), SXTW
    /// (sign-extend word), etc. imm3 is a left-shift amount (0..=4) applied
    /// after extension. Common for pointer arithmetic with mixed-width offsets.
    pub fn add_rr_ext(
        &mut self,
        dst: RegView,
        a: RegView,
        b: RegView,
        ext: Extend,
        imm3: u8,
    ) -> Result<(), AsmError> {
        self.emit(
            Inst::AddRrExt.base()
                | Self::sf(dst)
                | (Self::ri(b) << field::RM)
                | ((ext as u32) << field::EXT_OPT)
                | ((imm3 as u32 & 0x7) << field::IMM6)
                | (Self::ri(a) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// ADD Rd, Rn, #imm12
    /// Add a 12-bit unsigned immediate to a register. imm12 is zero-extended.
    /// The complement is sub_ri. This form is compact and does not require a
    /// second register, making it preferred for stack frame adjustments.
    pub fn add_ri(&mut self, dst: RegView, src: RegView, imm12: u16) -> Result<(), AsmError> {
        self.emit(
            Inst::AddRi.base()
                | Self::sf(dst)
                | ((imm12 as u32 & field::IMM12_MASK) << field::IMM12)
                | (Self::ri(src) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// ADD Rd, Rn, #imm12, LSL #12
    /// Same as add_ri but the immediate is shifted left by 12 bits before
    /// adding, effectively multiplying it by 4096. Allows adding up to
    /// 4095 * 4096 = 16,773,120 in two instructions (add_ri_lsl12 + add_ri).
    /// Used for large stack frame allocations.
    pub fn add_ri_lsl12(&mut self, dst: RegView, src: RegView, imm12: u16) -> Result<(), AsmError> {
        self.emit(
            Inst::AddRiLsl12.base()
                | Self::sf(dst)
                | ((imm12 as u32 & field::IMM12_MASK) << field::IMM12)
                | (Self::ri(src) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// ADDS Rd, Rn, Rm
    /// Integer add and set NZCV condition flags. N=negative, Z=zero,
    /// C=carry out, V=signed overflow. Used when the result needs to be tested
    /// with a subsequent conditional branch or CSEL.
    pub fn adds_rr(&mut self, dst: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit(
            Inst::AddRr.base()
                | Self::sf(dst)
                | (Self::ri(b) << field::RM)
                | (Self::ri(a) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// SUB Rd, Rn, Rm
    /// Integer subtract (no flags). Rd = Rn - Rm. Does not set NZCV.
    pub fn sub_rr(&mut self, dst: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit(
            Inst::SubRr.base()
                | Self::sf(dst)
                | (Self::ri(b) << field::RM)
                | (Self::ri(a) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// SUB Rd, Rn, Rm, <shift> #imm6
    /// Subtract with optional shift on the second operand before subtracting.
    /// Shift types: LSL, LSR, ASR. ROR not valid.
    pub fn sub_rr_sh(
        &mut self,
        dst: RegView,
        a: RegView,
        b: RegView,
        sh: Shift,
        imm6: u8,
    ) -> Result<(), AsmError> {
        self.emit(
            Inst::SubRrSh.base()
                | Self::sf(dst)
                | ((sh as u32) << field::SHIFT)
                | (Self::ri(b) << field::RM)
                | ((imm6 as u32 & field::IMM6_MASK) << field::IMM6)
                | (Self::ri(a) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// SUB Rd, Rn, #imm12
    /// Subtract a 12-bit unsigned immediate. Rd = Rn - imm12.
    pub fn sub_ri(&mut self, dst: RegView, src: RegView, imm12: u16) -> Result<(), AsmError> {
        self.emit(
            Inst::SubRi.base()
                | Self::sf(dst)
                | ((imm12 as u32 & field::IMM12_MASK) << field::IMM12)
                | (Self::ri(src) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// SUBS Rd, Rn, Rm
    /// Subtract and set NZCV flags. The C flag is set to NOT borrow, so a
    /// higher-unsigned result sets C=1. Used before BHI, BLO, BCS, BCC etc.
    pub fn subs_rr(&mut self, dst: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit(
            Inst::SubsRr.base()
                | Self::sf(dst)
                | (Self::ri(b) << field::RM)
                | (Self::ri(a) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// NEG Rd, Rm  (encoded as SUB Rd, XZR, Rm)
    /// Two's-complement negate. Rd = 0 - Rm = ~Rm + 1. Does not set flags.
    pub fn neg(&mut self, dst: RegView, src: RegView) -> Result<(), AsmError> {
        self.emit(Inst::Neg.base() | Self::sf(dst) | (Self::ri(src) << field::RM) | Self::ri(dst))?;
        Ok(())
    }

    /// NEGS Rd, Rm
    /// Two's-complement negate and set NZCV flags.
    pub fn negs(&mut self, dst: RegView, src: RegView) -> Result<(), AsmError> {
        self.emit(
            Inst::Negs.base() | Self::sf(dst) | (Self::ri(src) << field::RM) | Self::ri(dst),
        )?;
        Ok(())
    }

    /// ADC Rd, Rn, Rm
    /// Add with Carry. Rd = Rn + Rm + C_flag. Used as the high-word operation
    /// in multi-precision (128-bit, 256-bit) addition sequences.
    pub fn adc(&mut self, dst: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit(
            Inst::Adc.base()
                | Self::sf(dst)
                | (Self::ri(b) << field::RM)
                | (Self::ri(a) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// ADCS Rd, Rn, Rm
    /// Add with Carry and set NZCV flags. Used in the middle of a carry chain
    /// where the result also needs to propagate flags upward.
    pub fn adcs(&mut self, dst: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit(
            Inst::Adcs.base()
                | Self::sf(dst)
                | (Self::ri(b) << field::RM)
                | (Self::ri(a) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// SBC Rd, Rn, Rm
    /// Subtract with Carry. Rd = Rn - Rm - (1 - C_flag). The C flag acts as
    /// NOT borrow from the previous SUBS. Used for multi-precision subtraction.
    pub fn sbc(&mut self, dst: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit(
            Inst::Sbc.base()
                | Self::sf(dst)
                | (Self::ri(b) << field::RM)
                | (Self::ri(a) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// SBCS Rd, Rn, Rm
    /// Subtract with Carry and set NZCV flags.
    pub fn sbcs(&mut self, dst: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit(
            Inst::Sbcs.base()
                | Self::sf(dst)
                | (Self::ri(b) << field::RM)
                | (Self::ri(a) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// NGC Rd, Rm  (encoded as SBC Rd, XZR, Rm)
    /// Negate with Carry. Rd = 0 - Rm - (1 - C) = ~Rm + C. Used for the
    /// high word of a multi-precision negation after NEGS sets C.
    pub fn ngc(&mut self, dst: RegView, src: RegView) -> Result<(), AsmError> {
        self.emit(Inst::Ngc.base() | Self::sf(dst) | (Self::ri(src) << field::RM) | Self::ri(dst))?;
        Ok(())
    }

    /// MUL Rd, Rn, Rm  (encoded as MADD Rd, Rn, Rm, XZR)
    /// Integer multiply (lower half). Rd = (Rn * Rm)[63:0]. For 64-bit
    /// operands this gives the low 64 bits; use SMULH/UMULH for the high half.
    pub fn mul(&mut self, dst: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit(
            Inst::Mul.base()
                | Self::sf(dst)
                | (Self::ri(b) << field::RM)
                | (Self::ri(a) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// MADD Rd, Rn, Rm, Ra
    /// Multiply-add. Rd = Ra + Rn * Rm. Fused: no intermediate rounding.
    /// If Ra = XZR this is equivalent to MUL.
    pub fn madd(
        &mut self,
        dst: RegView,
        a: RegView,
        b: RegView,
        c: RegView,
    ) -> Result<(), AsmError> {
        self.emit(
            Inst::Madd.base()
                | Self::sf(dst)
                | (Self::ri(b) << field::RM)
                | (Self::ri(c) << field::RA)
                | (Self::ri(a) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// MSUB Rd, Rn, Rm, Ra
    /// Multiply-subtract. Rd = Ra - Rn * Rm. Used for computing remainders
    /// after an integer divide: Ra - (Ra/Rb)*Rb.
    pub fn msub(
        &mut self,
        dst: RegView,
        a: RegView,
        b: RegView,
        c: RegView,
    ) -> Result<(), AsmError> {
        self.emit(
            Inst::Msub.base()
                | Self::sf(dst)
                | (Self::ri(b) << field::RM)
                | (Self::ri(c) << field::RA)
                | (Self::ri(a) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// MNEG Rd, Rn, Rm  (encoded as MSUB Rd, Rn, Rm, XZR)
    /// Multiply-negate. Rd = -(Rn * Rm). Equivalent to NEG(MUL(a,b)).
    pub fn mneg(&mut self, dst: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit(
            Inst::Mneg.base()
                | Self::sf(dst)
                | (Self::ri(b) << field::RM)
                | (Self::ri(a) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// SMULH Xd, Xn, Xm
    /// Signed Multiply High. Returns the upper 64 bits of the full 128-bit
    /// signed product Xn * Xm. Always 64-bit (SF=1 baked into base encoding).
    /// Combined with MUL gives the full 128-bit product.
    pub fn smulh(&mut self, dst: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit(
            Inst::Smulh.base()      // SF=1 baked in
            | (Self::ri(b) << field::RM)
            | (Self::ri(a) << field::RN)
            | Self::ri(dst),
        )?;
        Ok(())
    }

    /// UMULH Xd, Xn, Xm
    /// Unsigned Multiply High. Returns the upper 64 bits of the 128-bit
    /// unsigned product. Always 64-bit.
    pub fn umulh(&mut self, dst: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit(
            Inst::Umulh.base()
                | (Self::ri(b) << field::RM)
                | (Self::ri(a) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// SMADDL Xd, Wn, Wm, Xa
    /// Signed Multiply-Add Long. Sign-extends both 32-bit sources to 64 bits,
    /// multiplies, then adds Xa. Xd = Xa + sign_extend(Wn) * sign_extend(Wm).
    /// Always writes a 64-bit result.
    pub fn smaddl(
        &mut self,
        dst: RegView,
        a: RegView,
        b: RegView,
        c: RegView,
    ) -> Result<(), AsmError> {
        self.emit(
            Inst::Smaddl.base()     // SF=1 baked in
            | (Self::ri(b) << field::RM)
            | (Self::ri(c) << field::RA)
            | (Self::ri(a) << field::RN)
            | Self::ri(dst),
        )?;
        Ok(())
    }

    /// UMADDL Xd, Wn, Wm, Xa
    /// Unsigned Multiply-Add Long. Zero-extends both 32-bit sources, multiplies,
    /// adds Xa. Xd = Xa + zero_extend(Wn) * zero_extend(Wm).
    pub fn umaddl(
        &mut self,
        dst: RegView,
        a: RegView,
        b: RegView,
        c: RegView,
    ) -> Result<(), AsmError> {
        self.emit(
            Inst::Umaddl.base()
                | (Self::ri(b) << field::RM)
                | (Self::ri(c) << field::RA)
                | (Self::ri(a) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// SDIV Rd, Rn, Rm
    /// Signed integer divide. Rd = Rn / Rm (truncated toward zero).
    /// Division by zero returns 0; INT_MIN / -1 returns INT_MIN (no trap).
    pub fn sdiv(&mut self, dst: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit(
            Inst::Sdiv.base()
                | Self::sf(dst)
                | (Self::ri(b) << field::RM)
                | (Self::ri(a) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// UDIV Rd, Rn, Rm
    /// Unsigned integer divide. Rd = Rn / Rm (truncated). Division by zero
    /// returns 0.
    pub fn udiv(&mut self, dst: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit(
            Inst::Udiv.base()
                | Self::sf(dst)
                | (Self::ri(b) << field::RM)
                | (Self::ri(a) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }
}

// =============================================================================
// MARK: Logical
// =============================================================================

impl<'a> Arm64Emitter<'a> {
    // Shared builder for all 3-register logical instructions (AND/ORR/EOR/BIC etc.)
    fn emit_logic_rr(
        &mut self,
        inst: Inst,
        dst: RegView,
        a: RegView,
        b: RegView,
    ) -> Result<(), AsmError> {
        self.emit(
            inst.base()
                | Self::sf(dst)
                | (Self::ri(b) << field::RM)
                | (Self::ri(a) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    // Shared builder for shifted-register logical instructions.
    fn emit_logic_rr_sh(
        &mut self,
        inst: Inst,
        dst: RegView,
        a: RegView,
        b: RegView,
        sh: Shift,
        imm6: u8,
    ) -> Result<(), AsmError> {
        self.emit(
            inst.base()
                | Self::sf(dst)
                | ((sh as u32) << field::SHIFT)
                | (Self::ri(b) << field::RM)
                | ((imm6 as u32 & field::IMM6_MASK) << field::IMM6)
                | (Self::ri(a) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// AND Rd, Rn, Rm
    /// Bitwise AND. Rd = Rn & Rm. Does not set flags (use ANDS/TST for that).
    pub fn and_rr(&mut self, dst: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit_logic_rr(Inst::AndRr, dst, a, b)
    }

    /// ORR Rd, Rn, Rm
    /// Bitwise OR. Rd = Rn | Rm. Also the encoding for MOV Rd, Rm (with Rn=XZR).
    pub fn orr_rr(&mut self, dst: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit_logic_rr(Inst::OrrRr, dst, a, b)
    }

    /// EOR Rd, Rn, Rm
    /// Bitwise exclusive-OR. Rd = Rn ^ Rm. Useful for toggling bits,
    /// computing parity, and cryptographic operations.
    pub fn eor_rr(&mut self, dst: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit_logic_rr(Inst::EorRr, dst, a, b)
    }

    /// ANDS Rd, Rn, Rm
    /// Bitwise AND and set N and Z flags (C=0, V=0). The encoding for TST when
    /// Rd=XZR. Use this when you need both the result and the condition codes.
    pub fn ands_rr(&mut self, dst: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit_logic_rr(Inst::AndsRr, dst, a, b)
    }

    /// BIC Rd, Rn, Rm  (Bit Clear: AND NOT)
    /// Rd = Rn & ~Rm. Clears in Rn the bits that are set in Rm.
    /// Useful for clearing a set of flags: BIC flags, flags, mask.
    pub fn bic_rr(&mut self, dst: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit_logic_rr(Inst::BicRr, dst, a, b)
    }

    /// ORN Rd, Rn, Rm  (OR NOT)
    /// Rd = Rn | ~Rm. Also the encoding for MVN Rd, Rm (with Rn=XZR).
    pub fn orn_rr(&mut self, dst: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit_logic_rr(Inst::OrnRr, dst, a, b)
    }

    /// EON Rd, Rn, Rm  (EOR NOT)
    /// Rd = Rn ^ ~Rm. Bitwise XNOR.
    pub fn eon_rr(&mut self, dst: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit_logic_rr(Inst::EonRr, dst, a, b)
    }

    /// BICS Rd, Rn, Rm
    /// BIC and set N and Z flags.
    pub fn bics_rr(&mut self, dst: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit_logic_rr(Inst::BicsRr, dst, a, b)
    }

    /// MVN Rd, Rm  (encoded as ORN Rd, XZR, Rm)
    /// Bitwise NOT. Rd = ~Rm. Every bit in Rm is inverted.
    pub fn mvn(&mut self, dst: RegView, src: RegView) -> Result<(), AsmError> {
        self.emit(Inst::Mvn.base() | Self::sf(dst) | (Self::ri(src) << field::RM) | Self::ri(dst))?;
        Ok(())
    }

    /// AND Rd, Rn, Rm, <shift> #imm6
    /// AND with the second operand shifted by a constant amount before the operation.
    pub fn and_rr_sh(
        &mut self,
        dst: RegView,
        a: RegView,
        b: RegView,
        sh: Shift,
        imm6: u8,
    ) -> Result<(), AsmError> {
        self.emit_logic_rr_sh(Inst::AndRrSh, dst, a, b, sh, imm6)
    }

    /// ORR Rd, Rn, Rm, <shift> #imm6
    /// OR with shift on the second operand.
    pub fn orr_rr_sh(
        &mut self,
        dst: RegView,
        a: RegView,
        b: RegView,
        sh: Shift,
        imm6: u8,
    ) -> Result<(), AsmError> {
        self.emit_logic_rr_sh(Inst::OrrRrSh, dst, a, b, sh, imm6)
    }

    /// EOR Rd, Rn, Rm, <shift> #imm6
    /// EOR with shift on the second operand.
    pub fn eor_rr_sh(
        &mut self,
        dst: RegView,
        a: RegView,
        b: RegView,
        sh: Shift,
        imm6: u8,
    ) -> Result<(), AsmError> {
        self.emit_logic_rr_sh(Inst::EorRrSh, dst, a, b, sh, imm6)
    }
}

// =============================================================================
// MARK: Shifts
// =============================================================================

impl<'a> Arm64Emitter<'a> {
    // All variable-shift instructions share the same LSLV/LSRV/ASRV/RORV
    // encoding class and differ only in the op2 sub-field at bits [11:10].
    fn emit_shift_rr(
        &mut self,
        op2: Shift,
        dst: RegView,
        a: RegView,
        b: RegView,
    ) -> Result<(), AsmError> {
        // LSLV / LSRV / ASRV / RORV base is the same — op2 selects which.
        self.emit(
            Inst::LslRr.base()          // class bits shared; op2 distinguishes
            | Self::sf(dst)
            | (Self::ri(b) << field::RM)
            | ((op2 as u32) << field::SHIFT_OP2)
            | (Self::ri(a) << field::RN)
            | Self::ri(dst),
        )?;
        Ok(())
    }

    /// LSL Rd, Rn, Rm  (LSLV: logical shift left variable)
    /// Shift Rn left by (Rm mod register_bits) positions.
    /// Vacated bits are filled with zeros. Equivalent to Rn * 2^(Rm & mask).
    pub fn lsl_rr(&mut self, dst: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit_shift_rr(Shift::Lsl, dst, a, b)
    }

    /// LSR Rd, Rn, Rm  (LSRV: logical shift right variable)
    /// Shift Rn right by (Rm mod register_bits) positions. Vacated bits filled
    /// with zeros. Used for unsigned division by powers of two.
    pub fn lsr_rr(&mut self, dst: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit_shift_rr(Shift::Lsr, dst, a, b)
    }

    /// ASR Rd, Rn, Rm  (ASRV: arithmetic shift right variable)
    /// Shift Rn right with sign-extension: vacated bits filled with the sign
    /// bit. Used for signed division by powers of two.
    pub fn asr_rr(&mut self, dst: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit_shift_rr(Shift::Asr, dst, a, b)
    }

    /// ROR Rd, Rn, Rm  (RORV: rotate right variable)
    /// Rotate Rn right by (Rm mod register_bits) bits. Bits shifted off the
    /// right end reappear at the left. Used in cryptographic hash functions.
    pub fn ror_rr(&mut self, dst: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit_shift_rr(Shift::Ror, dst, a, b)
    }

    /// LSL Rd, Rn, #imm  (encoded as UBFM Rd, Rn, #(-imm mod bits), #(bits-1-imm))
    /// Logical shift left by a constant. Equivalent to multiplying by 2^imm.
    /// The UBFM encoding parameters are: immr = (-imm) mod bits, imms = bits-1-imm.
    pub fn lsl_ri(&mut self, dst: RegView, src: RegView, imm: u8) -> Result<(), AsmError> {
        let bits = if dst.width == 64 { 64u32 } else { 32 };
        let immr = (bits - imm as u32) % bits;
        let imms = bits - 1 - imm as u32;
        self.emit(
            Inst::LslRi.base()          // UBFM base
            | Self::sf(dst)
            | if dst.width == 64 { EncBit::OPC0_OR_N.bits() } else { 0 }  // N bit
            | (immr << field::IMMR)
            | (imms << field::IMMS)
            | (Self::ri(src) << field::RN)
            | Self::ri(dst),
        )?;
        Ok(())
    }

    /// LSR Rd, Rn, #imm  (encoded as UBFM Rd, Rn, #imm, #(bits-1))
    /// Logical shift right by a constant. Vacated high bits are zeroed.
    /// imms = bits-1 selects the full high portion after shift.
    pub fn lsr_ri(&mut self, dst: RegView, src: RegView, imm: u8) -> Result<(), AsmError> {
        let bits = if dst.width == 64 { 64u32 } else { 32 };
        let imms = bits - 1;
        self.emit(
            Inst::LsrRi.base()
                | Self::sf(dst)
                | if dst.width == 64 {
                    EncBit::OPC0_OR_N.bits()
                } else {
                    0
                }
                | ((imm as u32) << field::IMMR)
                | (imms << field::IMMS)
                | (Self::ri(src) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// ASR Rd, Rn, #imm  (encoded as SBFM Rd, Rn, #imm, #(bits-1))
    /// Arithmetic shift right by a constant. Vacated high bits filled with
    /// the sign bit. SBFM with imms=bits-1 replicates the top bit downward.
    pub fn asr_ri(&mut self, dst: RegView, src: RegView, imm: u8) -> Result<(), AsmError> {
        let bits = if dst.width == 64 { 64u32 } else { 32 };
        let imms = bits - 1;
        self.emit(
            Inst::AsrRi.base()          // SBFM base
            | Self::sf(dst)
            | if dst.width == 64 { EncBit::OPC0_OR_N.bits() } else { 0 }
            | ((imm as u32) << field::IMMR)
            | (imms << field::IMMS)
            | (Self::ri(src) << field::RN)
            | Self::ri(dst),
        )?;
        Ok(())
    }

    /// ROR Rd, Rn, #imm  (encoded as EXTR Rd, Rn, Rn, #imm)
    /// Rotate right by a constant. EXTR with both source registers being Rn
    /// extracts a field that wraps around, which is exactly a rotation.
    pub fn ror_ri(&mut self, dst: RegView, src: RegView, imm: u8) -> Result<(), AsmError> {
        let n = Self::ri(src);
        self.emit(
            Inst::RorRi.base()          // EXTR base
            | Self::sf(dst)
            | if dst.width == 64 { EncBit::OPC0_OR_N.bits() } else { 0 }
            | (n << field::RM)
            | ((imm as u32 & field::BF_MASK) << field::IMMS)
            | (n << field::RN)
            | Self::ri(dst),
        )?;
        Ok(())
    }
}

// =============================================================================
// MARK: Bit manipulation
// =============================================================================

impl<'a> Arm64Emitter<'a> {
    // Shared builder for 1-source bit-operation instructions (CLZ, CLS, RBIT, REV16).
    fn emit_bit1r(&mut self, inst: Inst, dst: RegView, src: RegView) -> Result<(), AsmError> {
        self.emit(inst.base() | Self::sf(dst) | (Self::ri(src) << field::RN) | Self::ri(dst))?;
        Ok(())
    }

    /// CLZ Rd, Rn  (Count Leading Zeros)
    /// Returns the number of leading zero bits in Rn, from the most-significant
    /// bit downward. If Rn=0, result = register width. Used to normalize
    /// floating-point mantissas and implement integer log2.
    pub fn clz(&mut self, dst: RegView, src: RegView) -> Result<(), AsmError> {
        self.emit_bit1r(Inst::Clz, dst, src)
    }

    /// CLS Rd, Rn  (Count Leading Sign bits)
    /// Returns the number of leading bits that match the sign bit, minus one.
    /// Useful for detecting overflow headroom in fixed-point arithmetic.
    pub fn cls(&mut self, dst: RegView, src: RegView) -> Result<(), AsmError> {
        self.emit_bit1r(Inst::Cls, dst, src)
    }

    /// RBIT Rd, Rn  (Reverse Bits)
    /// Reverses the order of all bits in Rn. Bit 0 becomes bit 63 (or 31),
    /// and so on. Used in CRC computation and bit-reversal permutations.
    pub fn rbit(&mut self, dst: RegView, src: RegView) -> Result<(), AsmError> {
        self.emit_bit1r(Inst::Rbit, dst, src)
    }

    /// REV16 Rd, Rn
    /// Reverses the byte order within each 16-bit halfword independently.
    /// Useful for bulk byte-swap of a stream of 16-bit values.
    pub fn rev16(&mut self, dst: RegView, src: RegView) -> Result<(), AsmError> {
        self.emit_bit1r(Inst::Rev16, dst, src)
    }

    /// REV Wd, Wn  (32-bit form)
    /// Reverses all 4 bytes in a 32-bit register. Byte 0 <-> byte 3,
    /// byte 1 <-> byte 2. Used for converting big-endian/little-endian
    /// 32-bit values.
    pub fn rev_w(&mut self, dst: RegView, src: RegView) -> Result<(), AsmError> {
        self.emit(Inst::RevW.base() | (Self::ri(src) << field::RN) | Self::ri(dst))?;
        Ok(())
    }

    /// REV Xd, Xn  (64-bit form, SF=1 baked into Inst::RevX base)
    /// Reverses all 8 bytes in a 64-bit register.
    pub fn rev_x(&mut self, dst: RegView, src: RegView) -> Result<(), AsmError> {
        self.emit(Inst::RevX.base() | (Self::ri(src) << field::RN) | Self::ri(dst))?;
        Ok(())
    }

    /// REV32 Xd, Xn
    /// Reverses the byte order within each 32-bit word of a 64-bit register.
    /// The two 32-bit halves are byte-swapped independently. Used for
    /// processing pairs of 32-bit big-endian values in a 64-bit register.
    pub fn rev32(&mut self, dst: RegView, src: RegView) -> Result<(), AsmError> {
        self.emit(Inst::Rev32.base() | (Self::ri(src) << field::RN) | Self::ri(dst))?;
        Ok(())
    }

    // Shared builder for all UBFM / SBFM / BFM bitfield instructions.
    // immr: rotation / LSB, imms: MSB / width-1. The N bit mirrors SF for 64-bit forms.
    fn emit_bitfield(
        &mut self,
        inst: Inst,
        dst: RegView,
        src: RegView,
        immr: u8,
        imms: u8,
    ) -> Result<(), AsmError> {
        self.emit(
            inst.base()
                | Self::sf(dst)
                | if dst.width == 64 {
                    EncBit::OPC0_OR_N.bits()
                } else {
                    0
                }
                | ((immr as u32 & field::BF_MASK) << field::IMMR)
                | ((imms as u32 & field::BF_MASK) << field::IMMS)
                | (Self::ri(src) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// EXTR Rd, Rn, Rm, #imm
    /// Extract a contiguous bit field from a register pair [Rn:Rm]. The field
    /// starts at bit imm of Rm and continues through the most-significant bit
    /// of Rm and then through Rn. Used to implement arbitrary-position field
    /// extracts that cross a register boundary, and encodes ROR when Rn=Rm.
    pub fn extr(&mut self, dst: RegView, a: RegView, b: RegView, imm: u8) -> Result<(), AsmError> {
        self.emit(
            Inst::Extr.base()
                | Self::sf(dst)
                | if dst.width == 64 {
                    EncBit::OPC0_OR_N.bits()
                } else {
                    0
                }
                | (Self::ri(b) << field::RM)
                | ((imm as u32 & field::BF_MASK) << field::IMMS)
                | (Self::ri(a) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// UBFX Rd, Rn, #lsb, #width  (Unsigned Bit Field eXtract)
    /// Zero-extends a width-bit field starting at bit lsb of Rn into Rd.
    /// All bits above the extracted field are zeroed. Use for extracting
    /// unsigned sub-fields from packed register values.
    pub fn ubfx(&mut self, dst: RegView, src: RegView, lsb: u8, width: u8) -> Result<(), AsmError> {
        self.emit_bitfield(Inst::Ubfm, dst, src, lsb, lsb + width - 1)
    }

    /// SBFX Rd, Rn, #lsb, #width  (Signed Bit Field eXtract)
    /// Sign-extends a width-bit field. The top bit of the extracted field
    /// propagates to fill the upper bits of Rd. Use for signed sub-field extraction.
    pub fn sbfx(&mut self, dst: RegView, src: RegView, lsb: u8, width: u8) -> Result<(), AsmError> {
        self.emit_bitfield(Inst::Sbfm, dst, src, lsb, lsb + width - 1)
    }

    /// UBFIZ Rd, Rn, #lsb, #width  (Unsigned Bit Field Insert in Zeros)
    /// Places the low width bits of Rn into Rd starting at bit lsb, with all
    /// other bits of Rd set to zero. Used to construct a packed bit field
    /// from an unpacked value.
    pub fn ubfiz(
        &mut self,
        dst: RegView,
        src: RegView,
        lsb: u8,
        width: u8,
    ) -> Result<(), AsmError> {
        let bits = if dst.width == 64 { 64u8 } else { 32 };
        let immr = bits.wrapping_sub(lsb) % bits;
        self.emit_bitfield(Inst::Ubfm, dst, src, immr, width - 1)
    }

    /// BFI Rd, Rn, #lsb, #width  (Bit Field Insert)
    /// Copies the low width bits of Rn into Rd starting at bit lsb.
    /// Unlike UBFIZ, the bits of Rd outside the inserted field are preserved.
    pub fn bfi(&mut self, dst: RegView, src: RegView, lsb: u8, width: u8) -> Result<(), AsmError> {
        let bits = if dst.width == 64 { 64u8 } else { 32 };
        let immr = bits.wrapping_sub(lsb) % bits;
        self.emit_bitfield(Inst::Bfm, dst, src, immr, width - 1)
    }

    /// BFXIL Rd, Rn, #lsb, #width  (Bit Field eXtract and Insert Low)
    /// Copies a width-bit field at bit lsb of Rn into the low bits of Rd,
    /// preserving all other bits of Rd. The complement of BFI.
    pub fn bfxil(
        &mut self,
        dst: RegView,
        src: RegView,
        lsb: u8,
        width: u8,
    ) -> Result<(), AsmError> {
        self.emit_bitfield(Inst::Bfm, dst, src, lsb, lsb + width - 1)
    }

    /// SXTB Xd/Wd, Wn  (Sign-eXTend Byte)
    /// Sign-extends the low 8 bits of Wn into Rd. Rd = sign_extend(Wn[7:0]).
    pub fn sxtb(&mut self, dst: RegView, src: RegView) -> Result<(), AsmError> {
        self.sbfx(dst, src, 0, 8)
    }

    /// SXTH Xd/Wd, Wn  (Sign-eXTend Halfword)
    /// Sign-extends the low 16 bits.
    pub fn sxth(&mut self, dst: RegView, src: RegView) -> Result<(), AsmError> {
        self.sbfx(dst, src, 0, 16)
    }

    /// SXTW Xd, Wn  (Sign-eXTend Word, encoded as SBFM, SF=1 baked into base)
    /// Sign-extends a 32-bit value to 64 bits. Used after 32-bit operations
    /// whose results feed 64-bit arithmetic.
    pub fn sxtw(&mut self, dst: RegView, src: RegView) -> Result<(), AsmError> {
        self.emit(Inst::Sxtw.base() | (Self::ri(src) << field::RN) | Self::ri(dst))?;
        Ok(())
    }

    /// UXTB Wd, Wn  (Zero-eXTend Byte, encoded as UBFX #0, #8)
    /// Zero-extends the low 8 bits of Wn into Rd.
    pub fn uxtb(&mut self, dst: RegView, src: RegView) -> Result<(), AsmError> {
        self.ubfx(dst, src, 0, 8)
    }

    /// UXTH Wd, Wn  (Zero-eXTend Halfword, encoded as UBFX #0, #16)
    /// Zero-extends the low 16 bits.
    pub fn uxth(&mut self, dst: RegView, src: RegView) -> Result<(), AsmError> {
        self.ubfx(dst, src, 0, 16)
    }
}

// =============================================================================
// MARK: Compare / conditional select
// =============================================================================

impl<'a> Arm64Emitter<'a> {
    /// CMP Rn, Rm  (encoded as SUBS XZR, Rn, Rm)
    /// Sets NZCV flags as if subtracting Rm from Rn, discards the result.
    /// Used before conditional branches (BEQ, BLT, etc.) and conditional selects.
    pub fn cmp_rr(&mut self, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit(
            Inst::CmpRr.base()
                | Self::sf(a)
                | (Self::ri(b) << field::RM)
                | (Self::ri(a) << field::RN),
        )?;
        Ok(())
    }

    /// CMP Rn, #imm12  (encoded as SUBS XZR, Rn, #imm12)
    /// Sets NZCV as if subtracting imm12 from Rn.
    pub fn cmp_ri(&mut self, a: RegView, imm12: u16) -> Result<(), AsmError> {
        self.emit(
            Inst::CmpRi.base()
                | Self::sf(a)
                | ((imm12 as u32 & field::IMM12_MASK) << field::IMM12)
                | (Self::ri(a) << field::RN),
        )?;
        Ok(())
    }

    /// CMN Rn, Rm  (encoded as ADDS XZR, Rn, Rm)
    /// Sets NZCV as if adding Rm to Rn. Useful for checking whether a sum
    /// overflows or for comparing against -Rm (cmn against negative literals).
    pub fn cmn_rr(&mut self, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit(
            Inst::CmnRr.base()
                | Self::sf(a)
                | (Self::ri(b) << field::RM)
                | (Self::ri(a) << field::RN),
        )?;
        Ok(())
    }

    /// CMN Rn, #imm12  (encoded as ADDS XZR, Rn, #imm12)
    pub fn cmn_ri(&mut self, a: RegView, imm12: u16) -> Result<(), AsmError> {
        self.emit(
            Inst::CmnRi.base()
                | Self::sf(a)
                | ((imm12 as u32 & field::IMM12_MASK) << field::IMM12)
                | (Self::ri(a) << field::RN),
        )?;
        Ok(())
    }

    /// TST Rn, Rm  (encoded as ANDS XZR, Rn, Rm)
    /// Sets N and Z flags as if ANDing Rn and Rm; discards result. Used to
    /// test whether specific bits in a register are set.
    pub fn tst_rr(&mut self, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit(
            Inst::TstRr.base()
                | Self::sf(a)
                | (Self::ri(b) << field::RM)
                | (Self::ri(a) << field::RN),
        )?;
        Ok(())
    }

    /// CCMP Rn, Rm, #nzcv, cond  (Conditional CoMPare register)
    /// If cond is true, sets NZCV as if comparing Rn with Rm (SUBS).
    /// If cond is false, NZCV is set to the 4-bit default nzcv literal.
    /// Used to combine two comparisons without a branch: LT && GT becomes
    /// CMP a, b / CCMP c, d, #flags, LT / B.GT target.
    pub fn ccmp_rr(&mut self, a: RegView, b: RegView, nzcv: u8, cc: Cc) -> Result<(), AsmError> {
        self.emit(
            Inst::CcmpRr.base()
                | Self::sf(a)
                | (Self::ri(b) << field::RM)
                | ((cc as u32) << field::COND)
                | (Self::ri(a) << field::RN)
                | (nzcv as u32 & field::COND_MASK),
        )?;
        Ok(())
    }

    /// CCMP Rn, #imm5, #nzcv, cond  (Conditional CoMPare immediate)
    /// Like ccmp_rr but the second operand is a 5-bit immediate (0..=31).
    pub fn ccmp_ri(&mut self, a: RegView, imm5: u8, nzcv: u8, cc: Cc) -> Result<(), AsmError> {
        self.emit(
            Inst::CcmpRi.base()
            | Self::sf(a)
            | ((imm5 as u32 & 0x1F) << field::RM)  // imm5 sits in the Rm field position
            | ((cc as u32) << field::COND)
            | (Self::ri(a) << field::RN)
            | (nzcv as u32 & field::COND_MASK),
        )?;
        Ok(())
    }

    // Shared builder for CSEL / CSINC / CSINV / CSNEG.
    fn emit_cond_sel(
        &mut self,
        inst: Inst,
        dst: RegView,
        t: RegView,
        f: RegView,
        cc: Cc,
    ) -> Result<(), AsmError> {
        self.emit(
            inst.base()
                | Self::sf(dst)
                | (Self::ri(f) << field::RM)
                | ((cc as u32) << field::COND)
                | (Self::ri(t) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// CSET Rd, cond  (encoded as CSINC Rd, XZR, XZR, invert(cond))
    /// Sets Rd to 1 if cond is true, else 0. A branchless way to materialise
    /// a boolean result from condition flags.
    pub fn cset(&mut self, dst: RegView, cc: Cc) -> Result<(), AsmError> {
        self.emit(
            Inst::Cset.base()
                | Self::sf(dst)
                | ((cc.invert() as u32) << field::COND)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// CSETM Rd, cond  (encoded as CSINV Rd, XZR, XZR, invert(cond))
    /// Sets Rd to all-ones (-1) if cond is true, else 0. Useful for
    /// generating a bitmask from a condition: AND result, src, CSETM(...).
    pub fn csetm(&mut self, dst: RegView, cc: Cc) -> Result<(), AsmError> {
        self.emit(
            Inst::Csetm.base()
                | Self::sf(dst)
                | ((cc.invert() as u32) << field::COND)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// CSEL Rd, Rn, Rm, cond
    /// Conditional select. Rd = cond ? Rn : Rm. A branchless if-then-else
    /// for values already in registers.
    pub fn csel(&mut self, dst: RegView, t: RegView, f: RegView, cc: Cc) -> Result<(), AsmError> {
        self.emit_cond_sel(Inst::Csel, dst, t, f, cc)
    }

    /// CSINC Rd, Rn, Rm, cond
    /// Conditional select increment. Rd = cond ? Rn : Rm+1.
    /// When Rn=Rm=XZR this becomes CSET (Rd = cond ? 0 : 1 is wrong -- actually
    /// the inversion is handled by flipping the condition).
    pub fn csinc(&mut self, dst: RegView, t: RegView, f: RegView, cc: Cc) -> Result<(), AsmError> {
        self.emit_cond_sel(Inst::Csinc, dst, t, f, cc)
    }

    /// CSINV Rd, Rn, Rm, cond
    /// Conditional select invert. Rd = cond ? Rn : ~Rm.
    pub fn csinv(&mut self, dst: RegView, t: RegView, f: RegView, cc: Cc) -> Result<(), AsmError> {
        self.emit_cond_sel(Inst::Csinv, dst, t, f, cc)
    }

    /// CSNEG Rd, Rn, Rm, cond
    /// Conditional select negate. Rd = cond ? Rn : -Rm.
    pub fn csneg(&mut self, dst: RegView, t: RegView, f: RegView, cc: Cc) -> Result<(), AsmError> {
        self.emit_cond_sel(Inst::Csneg, dst, t, f, cc)
    }
}

// =============================================================================
// MARK: Load / store
// =============================================================================

impl<'a> Arm64Emitter<'a> {
    // == Unsigned scaled offset

    /// LDR Rt, [Xn, #off]
    /// Load register from memory at address Xn + off. The offset is unsigned
    /// and scaled by the access size: for a 64-bit load off must be a multiple
    /// of 8; for 32-bit, a multiple of 4; etc. Range: 0 to (2^12 - 1) * size.
    pub fn ldr(&mut self, dst: RegView, base: RegView, off: u16) -> Result<(), AsmError> {
        let size = Self::ls_size(dst.width);
        let imm12 = (off >> size as u16) as u32;
        // size occupies bits [31:30]; Inst::Ldr.base() has size=0 so we OR it in.
        self.emit(
            Inst::Ldr.base()
                | (size << 30)
                | ((imm12 & field::IMM12_MASK) << field::IMM12)
                | (Self::ri(base) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// STR Rt, [Xn, #off]
    /// Store register to memory. Offset scaling same as LDR.
    pub fn str(&mut self, src: RegView, base: RegView, off: u16) -> Result<(), AsmError> {
        let size = Self::ls_size(src.width);
        let imm12 = (off >> size as u16) as u32;
        self.emit(
            Inst::Str.base()
                | (size << 30)
                | ((imm12 & field::IMM12_MASK) << field::IMM12)
                | (Self::ri(base) << field::RN)
                | Self::ri(src),
        )?;
        Ok(())
    }

    /// LDRB Wt, [Xn, #off]
    /// Load byte (8 bits), zero-extend to 32 bits in Wt. off is unscaled (byte offset).
    pub fn ldrb(&mut self, dst: RegView, base: RegView, off: u16) -> Result<(), AsmError> {
        self.emit(
            Inst::Ldrb.base()
                | ((off as u32 & field::IMM12_MASK) << field::IMM12)
                | (Self::ri(base) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// STRB Wt, [Xn, #off]
    /// Store the low byte of Wt to memory.
    pub fn strb(&mut self, src: RegView, base: RegView, off: u16) -> Result<(), AsmError> {
        self.emit(
            Inst::Strb.base()
                | ((off as u32 & field::IMM12_MASK) << field::IMM12)
                | (Self::ri(base) << field::RN)
                | Self::ri(src),
        )?;
        Ok(())
    }

    /// LDRH Wt, [Xn, #off]
    /// Load halfword (16 bits), zero-extend to 32 bits. off is scaled by 2.
    pub fn ldrh(&mut self, dst: RegView, base: RegView, off: u16) -> Result<(), AsmError> {
        let imm12 = (off >> 1) as u32;
        self.emit(
            Inst::Ldrh.base()
                | ((imm12 & field::IMM12_MASK) << field::IMM12)
                | (Self::ri(base) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// STRH Wt, [Xn, #off]
    /// Store the low halfword (16 bits) of Wt to memory.
    pub fn strh(&mut self, src: RegView, base: RegView, off: u16) -> Result<(), AsmError> {
        let imm12 = (off >> 1) as u32;
        self.emit(
            Inst::Strh.base()
                | ((imm12 & field::IMM12_MASK) << field::IMM12)
                | (Self::ri(base) << field::RN)
                | Self::ri(src),
        )?;
        Ok(())
    }

    /// LDRSB Xt/Wt, [Xn, #off]
    /// Load byte and sign-extend. If dst is 64-bit, sign-extends to 64 bits;
    /// if 32-bit, sign-extends to 32 bits. The two opc encodings (0b10 and 0b11)
    /// are selected automatically from dst.width.
    pub fn ldrsb(&mut self, dst: RegView, base: RegView, off: u16) -> Result<(), AsmError> {
        let inst = if dst.width == 64 {
            Inst::LdrsbX
        } else {
            Inst::LdrsbW
        };
        self.emit(
            inst.base()
                | ((off as u32 & field::IMM12_MASK) << field::IMM12)
                | (Self::ri(base) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// LDRSH Xt/Wt, [Xn, #off]
    /// Load halfword and sign-extend to 64 or 32 bits depending on dst.width.
    /// off is scaled by 2.
    pub fn ldrsh(&mut self, dst: RegView, base: RegView, off: u16) -> Result<(), AsmError> {
        let inst = if dst.width == 64 {
            Inst::LdrshX
        } else {
            Inst::LdrshW
        };
        let imm12 = (off >> 1) as u32;
        self.emit(
            inst.base()
                | ((imm12 & field::IMM12_MASK) << field::IMM12)
                | (Self::ri(base) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// LDRSW Xt, [Xn, #off]
    /// Load word (32 bits) and sign-extend to 64 bits. Always writes a 64-bit
    /// result. off is scaled by 4.
    pub fn ldrsw(&mut self, dst: RegView, base: RegView, off: u16) -> Result<(), AsmError> {
        let imm12 = (off >> 2) as u32;
        self.emit(
            Inst::Ldrsw.base()
                | ((imm12 & field::IMM12_MASK) << field::IMM12)
                | (Self::ri(base) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    // == Register offset

    /// LDR Rt, [Xn, Xm]
    /// Load from address Xn + Xm. The offset register Xm is added without
    /// scaling. Use add_rr_sh with LSL before the load for scaled indexing,
    /// or use the extended-register addressing mode.
    pub fn ldr_reg(&mut self, dst: RegView, base: RegView, off: RegView) -> Result<(), AsmError> {
        let size = Self::ls_size(dst.width);
        self.emit(
            Inst::LdrReg.base()
                | (size << 30)
                | (Self::ri(off) << field::RM)
                | (Self::ri(base) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// STR Rt, [Xn, Xm]
    /// Store to address Xn + Xm.
    pub fn str_reg(&mut self, src: RegView, base: RegView, off: RegView) -> Result<(), AsmError> {
        let size = Self::ls_size(src.width);
        self.emit(
            Inst::StrReg.base()
                | (size << 30)
                | (Self::ri(off) << field::RM)
                | (Self::ri(base) << field::RN)
                | Self::ri(src),
        )?;
        Ok(())
    }

    // == Pre / post indexed

    // Shared builder for pre/post-indexed scalar load/store.
    // imm9 is a signed 9-bit byte offset (range -256..+255).
    fn emit_ls_indexed(
        &mut self,
        inst: Inst,
        rt: RegView,
        base: RegView,
        imm9: i16,
    ) -> Result<(), AsmError> {
        let size = Self::ls_size(rt.width);
        let i = (imm9 as i32 as u32) & field::IMM9_MASK;
        self.emit(
            inst.base()
                | (size << 30)
                | (i << field::IMM9)
                | (Self::ri(base) << field::RN)
                | Self::ri(rt),
        )?;
        Ok(())
    }

    /// LDR Rt, [Xn, #imm9]!  (pre-indexed)
    /// Load from Xn + imm9, then update Xn = Xn + imm9. The address
    /// is computed BEFORE the load. Useful for post-increment array traversal
    /// where you want the updated base available immediately.
    pub fn ldr_pre(&mut self, dst: RegView, base: RegView, imm9: i16) -> Result<(), AsmError> {
        self.emit_ls_indexed(Inst::LdrPre, dst, base, imm9)
    }

    /// LDR Rt, [Xn], #imm9  (post-indexed)
    /// Load from Xn, then update Xn = Xn + imm9. The load uses the ORIGINAL
    /// value of Xn. Classic C pointer dereference-then-advance pattern.
    pub fn ldr_post(&mut self, dst: RegView, base: RegView, imm9: i16) -> Result<(), AsmError> {
        self.emit_ls_indexed(Inst::LdrPost, dst, base, imm9)
    }

    /// STR Rt, [Xn, #imm9]!  (pre-indexed)
    /// Store to Xn + imm9, then update Xn.
    pub fn str_pre(&mut self, src: RegView, base: RegView, imm9: i16) -> Result<(), AsmError> {
        self.emit_ls_indexed(Inst::StrPre, src, base, imm9)
    }

    /// STR Rt, [Xn], #imm9  (post-indexed)
    /// Store to Xn, then update Xn.
    pub fn str_post(&mut self, src: RegView, base: RegView, imm9: i16) -> Result<(), AsmError> {
        self.emit_ls_indexed(Inst::StrPost, src, base, imm9)
    }

    // == Pair

    // Shared builder for STP / LDP in all three addressing modes.
    // imm7 is a signed 7-bit scaled offset. The scale factor is the register
    // width in bytes: 4 for W/S registers, 8 for X/D registers.
    fn emit_pair(
        &mut self,
        inst: Inst,
        r1: RegView,
        r2: RegView,
        base: RegView,
        imm7: i8,
    ) -> Result<(), AsmError> {
        let i = (imm7 as i32 as u32) & field::IMM7_MASK;
        self.emit(
            inst.base()
                | Self::sf(r1)
                | (i << field::IMM7)
                | (Self::ri(r2) << field::RT2)
                | (Self::ri(base) << field::RN)
                | Self::ri(r1),
        )?;
        Ok(())
    }

    /// STP Rt1, Rt2, [Xn, #imm7]
    /// Store pair of registers to memory at Xn + imm7 * size. The two
    /// registers are stored at consecutive aligned addresses. imm7 ranges from
    /// -64 to +63 (for 64-bit pairs, actual byte range -512..+504).
    pub fn stp(
        &mut self,
        r1: RegView,
        r2: RegView,
        base: RegView,
        imm7: i8,
    ) -> Result<(), AsmError> {
        self.emit_pair(Inst::Stp, r1, r2, base, imm7)
    }

    /// STP Rt1, Rt2, [Xn, #imm7]!  (pre-indexed)
    /// Store pair then update Xn = Xn + imm7 * size. Used in function prologues:
    /// STP X29, LR, [SP, #-16]! saves frame pointer and return address.
    pub fn stp_pre(
        &mut self,
        r1: RegView,
        r2: RegView,
        base: RegView,
        imm7: i8,
    ) -> Result<(), AsmError> {
        self.emit_pair(Inst::StpPre, r1, r2, base, imm7)
    }

    /// LDP Rt1, Rt2, [Xn, #imm7]
    /// Load pair of registers from consecutive memory locations.
    pub fn ldp(
        &mut self,
        r1: RegView,
        r2: RegView,
        base: RegView,
        imm7: i8,
    ) -> Result<(), AsmError> {
        self.emit_pair(Inst::Ldp, r1, r2, base, imm7)
    }

    /// LDP Rt1, Rt2, [Xn], #imm7  (post-indexed)
    /// Load pair then update Xn. Used in function epilogues:
    /// LDP X29, LR, [SP], #16 restores frame pointer and return address.
    pub fn ldp_post(
        &mut self,
        r1: RegView,
        r2: RegView,
        base: RegView,
        imm7: i8,
    ) -> Result<(), AsmError> {
        self.emit_pair(Inst::LdpPost, r1, r2, base, imm7)
    }
}

// =============================================================================
// Load / store exclusive (for spinlocks and lock-free primitives)
// =============================================================================

impl<'a> Arm64Emitter<'a> {
    /// LDXR Xt, [Xn]
    /// Load Exclusive Register. Loads from [Xn] and marks the physical address
    /// in the exclusive monitor. A subsequent STXR to the same address will
    /// succeed only if no other processor has written it since.
    pub fn ldxr(&mut self, dst: RegView, base: RegView) -> Result<(), AsmError> {
        let size = Self::ls_size(dst.width);
        self.emit(
            Inst::Ldxr.base() | (size << 30) | (Self::ri(base) << field::RN) | Self::ri(dst),
        )?;
        Ok(())
    }

    /// STXR Ws, Xt, [Xn]
    /// Store Exclusive Register. Attempts to store Xt to [Xn] atomically.
    /// Ws receives 0 on success, 1 on failure (monitor was cleared by another
    /// agent). Ws must be a different register from Xt and Xn.
    pub fn stxr(&mut self, status: RegView, src: RegView, base: RegView) -> Result<(), AsmError> {
        let size = Self::ls_size(src.width);
        self.emit(
            Inst::Stxr.base()
                | (size << 30)
                | (Self::ri(status) << field::RS)
                | (Self::ri(base) << field::RN)
                | Self::ri(src),
        )?;
        Ok(())
    }

    /// LDAXR Xt, [Xn]
    /// Load-Acquire Exclusive Register. Like LDXR but also has acquire semantics:
    /// all subsequent memory accesses in program order will not be reordered
    /// before this load. Used to implement C++ std::atomic acquire loads.
    pub fn ldaxr(&mut self, dst: RegView, base: RegView) -> Result<(), AsmError> {
        let size = Self::ls_size(dst.width);
        self.emit(
            Inst::Ldaxr.base() | (size << 30) | (Self::ri(base) << field::RN) | Self::ri(dst),
        )?;
        Ok(())
    }

    /// STLXR Ws, Xt, [Xn]
    /// Store-Release Exclusive Register. Like STXR but with release semantics:
    /// all prior memory accesses are guaranteed to be visible before the store.
    /// The acquire/release pair (LDAXR + STLXR) implements the full sequentially-
    /// consistent memory ordering required for compare-exchange.
    pub fn stlxr(&mut self, status: RegView, src: RegView, base: RegView) -> Result<(), AsmError> {
        let size = Self::ls_size(src.width);
        self.emit(
            Inst::Stlxr.base()
                | (size << 30)
                | (Self::ri(status) << field::RS)
                | (Self::ri(base) << field::RN)
                | Self::ri(src),
        )?;
        Ok(())
    }

    /// CLREX
    /// Clear Exclusive monitor. Discards the exclusive reservation without
    /// doing a store. Called on exception return paths and context switch
    /// to prevent stale reservations from poisoning unrelated lock attempts.
    pub fn clrex(&mut self) -> Result<(), AsmError> {
        self.emit(Inst::Clrex.base())?;
        Ok(())
    }
}

// =============================================================================
// MARK: Atomics (LSE)
// =============================================================================
//
// These instructions perform read-modify-write operations on memory atomically
// without requiring an LDXR/STXR retry loop. They are available on all
// AArch64 implementations of Armv8.1 and later.
//
// Convention: src is the value to apply, dst receives the OLD memory value
// (before the atomic operation). base is the address register.

impl<'a> Arm64Emitter<'a> {
    // Shared builder for LDADD / LDSET / LDCLR / LDEOR / SWP.
    fn emit_lse(
        &mut self,
        inst: Inst,
        src: RegView,
        dst: RegView,
        base: RegView,
    ) -> Result<(), AsmError> {
        let size = Self::ls_size(src.width);
        self.emit(
            inst.base()
                | (size << 30)
                | (Self::ri(src) << field::RM)
                | (Self::ri(base) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// LDADD Rs, Rt, [Xn]
    /// Atomic add. *Xn += Rs. Rt receives the value of *Xn before the add.
    /// If Rt = XZR the result is discarded (store-only variant: STADD).
    pub fn ldadd(&mut self, src: RegView, dst: RegView, base: RegView) -> Result<(), AsmError> {
        self.emit_lse(Inst::Ldadd, src, dst, base)
    }

    /// LDSET Rs, Rt, [Xn]
    /// Atomic OR (set bits). *Xn |= Rs. Rt receives the old value.
    pub fn ldset(&mut self, src: RegView, dst: RegView, base: RegView) -> Result<(), AsmError> {
        self.emit_lse(Inst::Ldset, src, dst, base)
    }

    /// LDCLR Rs, Rt, [Xn]
    /// Atomic AND-NOT (clear bits). *Xn &= ~Rs. Rt receives the old value.
    /// "Clear bits" matches the name: Rs is treated as a bitmask to clear.
    pub fn ldclr(&mut self, src: RegView, dst: RegView, base: RegView) -> Result<(), AsmError> {
        self.emit_lse(Inst::Ldclr, src, dst, base)
    }

    /// LDEOR Rs, Rt, [Xn]
    /// Atomic XOR. *Xn ^= Rs. Rt receives the old value.
    pub fn ldeor(&mut self, src: RegView, dst: RegView, base: RegView) -> Result<(), AsmError> {
        self.emit_lse(Inst::Ldeor, src, dst, base)
    }

    /// SWP Rs, Rt, [Xn]
    /// Atomic swap. Rt = *Xn; *Xn = Rs. Atomically exchanges Rs with memory.
    /// Useful for implementing test-and-set locks and spinlock acquisition.
    pub fn swp(&mut self, src: RegView, dst: RegView, base: RegView) -> Result<(), AsmError> {
        self.emit_lse(Inst::Swp, src, dst, base)
    }

    /// CAS Rs, Rt, [Xn]
    /// Compare and Swap. If *Xn == Rs, then *Xn = Rt. In all cases Rs is
    /// updated with the original memory value (whether or not the swap occurred).
    /// This is the foundation for all lock-free algorithms. Rs must not be XZR.
    pub fn cas(&mut self, expected: RegView, new: RegView, base: RegView) -> Result<(), AsmError> {
        let size = Self::ls_size(expected.width);
        self.emit(
            Inst::Cas.base()
                | (size << 30)
                | (Self::ri(expected) << field::RS)
                | (Self::ri(base) << field::RN)
                | Self::ri(new),
        )?;
        Ok(())
    }
}

// =============================================================================
// MARK: Control flow
// =============================================================================

impl<'a> Arm64Emitter<'a> {
    /// RET
    /// Return from subroutine via LR (X30). Indirect branch to the address
    /// in X30. The preferred encoding for function returns; treated as a
    /// branch-return hint by the branch predictor.
    pub fn ret(&mut self) -> Result<(), AsmError> {
        self.emit(Inst::Ret.base())?;
        Ok(())
    }

    /// NOP
    /// No operation. Advances PC by 4 bytes. Used for padding, alignment,
    /// and patching.
    pub fn nop(&mut self) -> Result<(), AsmError> {
        self.emit(Inst::Nop.base())?;
        Ok(())
    }

    /// BRK #imm16
    /// Software breakpoint. Generates a debug exception (BKPT on earlier ARM).
    /// The 16-bit immediate is available to the debug handler but does not
    /// affect architectural state. imm=0 is conventional for debugger traps.
    pub fn brk(&mut self, imm16: u16) -> Result<(), AsmError> {
        self.emit(Inst::Brk.base() | ((imm16 as u32) << field::IMM16))?;
        Ok(())
    }

    /// HLT #imm16
    /// Halt instruction. Generates a halt exception, used in debug scenarios
    /// to transfer control to an external debugger. Unlike BRK it can be used
    /// at EL0 without triggering a SVC-type exception.
    pub fn hlt(&mut self, imm16: u16) -> Result<(), AsmError> {
        self.emit(Inst::Hlt.base() | ((imm16 as u32) << field::IMM16))?;
        Ok(())
    }

    /// SVC #imm16
    /// Supervisor Call. Generates a synchronous exception to EL1 (the OS kernel).
    /// The 16-bit immediate is passed to the exception handler as the syscall
    /// number or parameter (OS-defined convention). This is how user-space
    /// programs make system calls on Linux/ARM64.
    pub fn svc(&mut self, imm16: u16) -> Result<(), AsmError> {
        self.emit(Inst::Svc.base() | ((imm16 as u32) << field::IMM16))?;
        Ok(())
    }

    /// B label  (unconditional branch, +-128 MiB)
    /// Unconditional direct branch. The target offset is PC-relative, encoded
    /// as a signed 26-bit instruction count (each instruction is 4 bytes).
    pub fn b(&mut self, lbl: Label) -> Result<(), AsmError> {
        self.emit_placeholder(Inst::B.base(), RelocKind::Rel26, lbl)
    }

    /// BL label  (branch with link, +-128 MiB)
    /// Branch-and-Link: saves return address in X30 (LR), then jumps. The
    /// standard calling convention instruction for function calls. The callee
    /// returns via RET (which branches to X30).
    pub fn bl(&mut self, lbl: Label) -> Result<(), AsmError> {
        self.emit_placeholder(Inst::Bl.base(), RelocKind::Rel26, lbl)
    }

    /// B.cond label  (conditional branch, +-1 MiB)
    /// Branch if the condition code cc is satisfied by the current NZCV flags.
    /// Range is smaller than B/BL because the offset field is 19 bits.
    pub fn b_cond(&mut self, cc: Cc, lbl: Label) -> Result<(), AsmError> {
        // cond occupies bits [3:0] (field::COND_BCOND = 0)
        let base = Inst::BCond.base() | (cc as u32 & field::COND_MASK);
        self.emit_placeholder(base, RelocKind::Rel19, lbl)
    }

    // Condition-code aliases for b_cond. Each names the condition precisely.
    /// BEQ: branch if equal (Z=1).
    pub fn beq(&mut self, l: Label) -> Result<(), AsmError> {
        self.b_cond(Cc::Eq, l)
    }

    /// BNE: branch if not equal (Z=0).
    pub fn bne(&mut self, l: Label) -> Result<(), AsmError> {
        self.b_cond(Cc::Ne, l)
    }

    /// BLT: branch if signed less-than (N != V).
    pub fn blt(&mut self, l: Label) -> Result<(), AsmError> {
        self.b_cond(Cc::Lt, l)
    }

    /// BLE: branch if signed less-than or equal (Z=1 or N!=V).
    pub fn ble(&mut self, l: Label) -> Result<(), AsmError> {
        self.b_cond(Cc::Le, l)
    }

    /// BGT: branch if signed greater-than (Z=0 and N=V).
    pub fn bgt(&mut self, l: Label) -> Result<(), AsmError> {
        self.b_cond(Cc::Gt, l)
    }

    /// BGE: branch if signed greater-than or equal (N=V).
    pub fn bge(&mut self, l: Label) -> Result<(), AsmError> {
        self.b_cond(Cc::Ge, l)
    }

    /// BHI: branch if unsigned higher (C=1 and Z=0).
    pub fn bhi(&mut self, l: Label) -> Result<(), AsmError> {
        self.b_cond(Cc::Hi, l)
    }

    /// BLS: branch if unsigned lower or same (C=0 or Z=1).
    pub fn bls(&mut self, l: Label) -> Result<(), AsmError> {
        self.b_cond(Cc::Ls, l)
    }

    /// BHS / BCS: branch if unsigned higher or same / carry set (C=1).
    pub fn bhs(&mut self, l: Label) -> Result<(), AsmError> {
        self.b_cond(Cc::Hs, l)
    }

    /// BLO / BCC: branch if unsigned lower / carry clear (C=0).
    pub fn blo(&mut self, l: Label) -> Result<(), AsmError> {
        self.b_cond(Cc::Lo, l)
    }

    /// BMI: branch if negative / minus (N=1).
    pub fn bmi(&mut self, l: Label) -> Result<(), AsmError> {
        self.b_cond(Cc::Mi, l)
    }

    /// BPL: branch if positive or zero / plus (N=0).
    pub fn bpl(&mut self, l: Label) -> Result<(), AsmError> {
        self.b_cond(Cc::Pl, l)
    }

    /// BVS: branch if overflow set (V=1).
    pub fn bvs(&mut self, l: Label) -> Result<(), AsmError> {
        self.b_cond(Cc::Vs, l)
    }

    /// BVC: branch if overflow clear (V=0).
    pub fn bvc(&mut self, l: Label) -> Result<(), AsmError> {
        self.b_cond(Cc::Vc, l)
    }

    /// CBZ Rn, label  (Compare and Branch if Zero, +-1 MiB)
    /// Branch to label if Rn == 0. No flags are set. More compact than
    /// CMP Rn, #0 / BEQ because it does not modify NZCV.
    pub fn cbz(&mut self, r: RegView, lbl: Label) -> Result<(), AsmError> {
        let base = Inst::Cbz.base() | Self::sf(r) | Self::ri(r);
        self.emit_placeholder(base, RelocKind::Rel19, lbl)
    }

    /// CBNZ Rn, label  (Compare and Branch if NonZero, +-1 MiB)
    /// Branch to label if Rn != 0. Common loop-back idiom: CBNZ counter, loop_top.
    pub fn cbnz(&mut self, r: RegView, lbl: Label) -> Result<(), AsmError> {
        let base = Inst::Cbnz.base() | Self::sf(r) | Self::ri(r);
        self.emit_placeholder(base, RelocKind::Rel19, lbl)
    }

    /// TBZ Rn, #bit, label  (Test Bit and Branch if Zero, +-32 KiB)
    /// Branch if bit number `bit` of Rn is 0. No flags set. Compact test
    /// for individual flag bits without needing TST/ANDS. Range is +-32 KiB
    /// (14-bit signed instruction offset).
    pub fn tbz(&mut self, r: RegView, bit: u8, lbl: Label) -> Result<(), AsmError> {
        // b5 (bit 5 of the test-bit number) goes to bit 31 (EncBit::B5 / SF position).
        // b40 (bits [4:0]) go to bits [23:19] (field::IMM5_TBZ).
        let b5 = (bit as u32 >> 5) & 1;
        let b40 = (bit as u32) & 0x1F;
        let base = Inst::Tbz.base() | (b5 << 31) | (b40 << field::IMM5_TBZ) | Self::ri(r);
        self.emit_placeholder(base, RelocKind::Rel14, lbl)
    }

    /// TBNZ Rn, #bit, label  (Test Bit and Branch if NonZero, +-32 KiB)
    /// Branch if bit `bit` of Rn is 1. Used for fast single-bit flag checks.
    pub fn tbnz(&mut self, r: RegView, bit: u8, lbl: Label) -> Result<(), AsmError> {
        let b5 = (bit as u32 >> 5) & 1;
        let b40 = (bit as u32) & 0x1F;
        let base = Inst::Tbnz.base() | (b5 << 31) | (b40 << field::IMM5_TBZ) | Self::ri(r);
        self.emit_placeholder(base, RelocKind::Rel14, lbl)
    }

    /// BR Xn  (indirect branch)
    /// Branch to the address in register Xn. Used for function pointer calls,
    /// jump tables, and virtual dispatch. Does not save a return address.
    pub fn br(&mut self, r: RegView) -> Result<(), AsmError> {
        self.emit(Inst::Br.base() | (Self::ri(r) << field::RN))?;
        Ok(())
    }

    /// BLR Xn  (indirect branch with link)
    /// Branch to address in Xn and save return address in X30 (LR). The
    /// indirect equivalent of BL; used for calling function pointers.
    pub fn blr(&mut self, r: RegView) -> Result<(), AsmError> {
        self.emit(Inst::Blr.base() | (Self::ri(r) << field::RN))?;
        Ok(())
    }

    /// RET Xn  (return via specified register)
    /// Return to the address in register Xn rather than the default X30.
    /// Used when the return address has been saved to a register other than LR.
    pub fn ret_r(&mut self, r: RegView) -> Result<(), AsmError> {
        self.emit(Inst::RetR.base() | (Self::ri(r) << field::RN))?;
        Ok(())
    }
}

// =============================================================================
// MARK: System / barriers
// =============================================================================

impl<'a> Arm64Emitter<'a> {
    /// DMB ISH  (Data Memory Barrier, Inner Shareable)
    /// Ensures all memory accesses before the barrier are visible to all
    /// processors in the same inner-shareable domain before any after it.
    /// The most common barrier for SMP synchronization on a single chip.
    pub fn dmb_ish(&mut self) -> Result<(), AsmError> {
        self.emit(Inst::DmbIsh.base())?;
        Ok(())
    }

    /// DMB ISHST  (Data Memory Barrier, stores only, Inner Shareable)
    /// Like DMB ISH but only orders stores relative to subsequent loads and
    /// stores. Lighter than full DMB ISH when only store ordering is needed.
    pub fn dmb_ishst(&mut self) -> Result<(), AsmError> {
        self.emit(Inst::DmbIshst.base())?;
        Ok(())
    }

    /// DMB ISHLD  (Data Memory Barrier, loads only, Inner Shareable)
    /// Orders loads before the barrier relative to loads and stores after.
    pub fn dmb_ishld(&mut self) -> Result<(), AsmError> {
        self.emit(Inst::DmbIshld.base())?;
        Ok(())
    }

    /// DMB SY  (Data Memory Barrier, full system)
    /// Strongest data memory barrier: orders all memory accesses across all
    /// observers in the system, including DMA and device memory.
    pub fn dmb_sy(&mut self) -> Result<(), AsmError> {
        self.emit(Inst::DmbSy.base())?;
        Ok(())
    }

    /// DSB ISH  (Data Synchronisation Barrier, Inner Shareable)
    /// Stronger than DMB: ensures not just ordering but completion. All
    /// memory accesses before DSB must have completed before any instruction
    /// after DSB can execute. Required before cache maintenance operations.
    pub fn dsb_ish(&mut self) -> Result<(), AsmError> {
        self.emit(Inst::DsbIsh.base())?;
        Ok(())
    }

    /// DSB SY  (Data Synchronisation Barrier, full system)
    /// Full-system DSB. Used before major system events like MMU enable/disable.
    pub fn dsb_sy(&mut self) -> Result<(), AsmError> {
        self.emit(Inst::DsbSy.base())?;
        Ok(())
    }

    /// ISB  (Instruction Synchronisation Barrier)
    /// Flushes the CPU pipeline and forces a context synchronisation event.
    /// Any instructions fetched before ISB are discarded; new instructions
    /// are fetched from the instruction cache and memory. Required after
    /// modifying SCTLR, TTBR, or writing self-modifying code.
    pub fn isb(&mut self) -> Result<(), AsmError> {
        self.emit(Inst::Isb.base())?;
        Ok(())
    }

    /// YIELD
    /// Hint to the CPU that the current thread is in a spin-wait loop.
    /// On multi-threaded processors this can cause the thread to pause briefly,
    /// reducing contention on the cache line being polled. Equivalent to
    /// x86 PAUSE.
    pub fn yield_hint(&mut self) -> Result<(), AsmError> {
        self.emit(Inst::Yield.base())?;
        Ok(())
    }

    /// WFE  (Wait For Event)
    /// Puts the CPU into a low-power state until an event is signalled by
    /// another processor (via SEV) or an asynchronous exception occurs.
    /// Used in spin-locks to avoid busy-waiting at full power.
    pub fn wfe(&mut self) -> Result<(), AsmError> {
        self.emit(Inst::Wfe.base())?;
        Ok(())
    }

    /// WFI  (Wait For Interrupt)
    /// Suspends execution until an interrupt occurs. Used in idle loops
    /// and OS scheduler idle threads to save power.
    pub fn wfi(&mut self) -> Result<(), AsmError> {
        self.emit(Inst::Wfi.base())?;
        Ok(())
    }

    /// SEV  (Send EVent, global)
    /// Signals an event to all processors in the system, waking those
    /// suspended in WFE. Used with WFE-based spin-locks: the lock holder
    /// calls SEV on release.
    pub fn sev(&mut self) -> Result<(), AsmError> {
        self.emit(Inst::Sev.base())?;
        Ok(())
    }

    /// SEVL  (Send EVent Local)
    /// Signals an event to the local processor only. Used before WFE to
    /// guarantee the processor checks the wait condition at least once before
    /// potentially suspending.
    pub fn sevl(&mut self) -> Result<(), AsmError> {
        self.emit(Inst::Sevl.base())?;
        Ok(())
    }

    /// PRFM op, [Xn, #off]
    /// Prefetch Memory. Hints to the memory system that data at Xn + off will
    /// be needed soon. op specifies the prefetch type (load/store, L1/L2/L3).
    /// This is advisory; the CPU may ignore it. off is scaled by 8 (64-bit
    /// cache-line granularity).
    pub fn prfm(&mut self, op: Prfop, base: RegView, off: u16) -> Result<(), AsmError> {
        let imm12 = (off >> 3) as u32;
        self.emit(
            Inst::Prfm.base()
                | ((imm12 & field::IMM12_MASK) << field::IMM12)
                | (Self::ri(base) << field::RN)
                | op as u32,
        )?;
        Ok(())
    }
}

// =============================================================================
// Scalar floating-point
// =============================================================================

impl<'a> Arm64Emitter<'a> {
    // Shared builder for 3-register FP instructions (FADD, FSUB, FMUL, etc.)
    // The ftype field selects the precision: 0=S(32), 1=D(64), 3=H(16/FEAT_FP16).
    fn emit_fp3r(
        &mut self,
        inst: Inst,
        d: RegView,
        a: RegView,
        b: RegView,
    ) -> Result<(), AsmError> {
        self.emit(
            inst.base()
                | (Self::scalar_ftype(d) << field::FTYPE)
                | (Self::ri(b) << field::RM)
                | (Self::ri(a) << field::RN)
                | Self::ri(d),
        )?;
        Ok(())
    }

    // Shared builder for 2-register FP instructions (FSQRT, FABS, FNEG, FRINT*).
    fn emit_fp1r(&mut self, inst: Inst, d: RegView, n: RegView) -> Result<(), AsmError> {
        self.emit(
            inst.base()
                | (Self::scalar_ftype(d) << field::FTYPE)
                | (Self::ri(n) << field::RN)
                | Self::ri(d),
        )?;
        Ok(())
    }

    /// FMOV Dd/Sd/Hd, Dn/Sn/Hn
    /// Float register-to-register copy. No conversion; bits are copied directly.
    /// Width of both registers must match.
    pub fn fmov_rr(&mut self, dst: RegView, src: RegView) -> Result<(), AsmError> {
        self.emit_fp1r(Inst::FmovRr, dst, src)
    }

    /// FMOV Xd/Wd, Dn/Sn  (float to GPR, bit-pattern transfer)
    /// Copies the bit pattern of the float register to the GPR with no conversion.
    /// A 64-bit float in Dn becomes its IEEE 754 bit pattern in Xd.
    /// Used to implement bit_cast from float to integer in compilers.
    pub fn fmov_to_gpr(&mut self, dst: RegView, src: RegView) -> Result<(), AsmError> {
        self.emit(
            Inst::FmovToGpr.base()
                | (Self::scalar_ftype(src) << field::FTYPE)
                | (Self::ri(src) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// FMOV Dd/Sd, Xn/Wn  (GPR to float, bit-pattern transfer)
    /// Copies the integer bit pattern into the float register without conversion.
    /// Used to load float constants and for bit_cast in the other direction.
    pub fn fmov_from_gpr(&mut self, dst: RegView, src: RegView) -> Result<(), AsmError> {
        self.emit(
            Inst::FmovFromGpr.base()
                | (Self::scalar_ftype(dst) << field::FTYPE)
                | (Self::ri(src) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// FADD Dd, Dn, Dm  -- IEEE 754 floating-point addition.
    pub fn fadd(&mut self, d: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit_fp3r(Inst::Fadd, d, a, b)
    }

    /// FSUB Dd, Dn, Dm  -- IEEE 754 floating-point subtraction.
    pub fn fsub(&mut self, d: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit_fp3r(Inst::Fsub, d, a, b)
    }

    /// FMUL Dd, Dn, Dm  -- IEEE 754 floating-point multiplication.
    pub fn fmul(&mut self, d: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit_fp3r(Inst::Fmul, d, a, b)
    }

    /// FDIV Dd, Dn, Dm  -- IEEE 754 floating-point division.
    pub fn fdiv(&mut self, d: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit_fp3r(Inst::Fdiv, d, a, b)
    }

    /// FMAX Dd, Dn, Dm  -- IEEE 754 maximum. NaN propagates; +0 > -0.
    pub fn fmax(&mut self, d: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit_fp3r(Inst::Fmax, d, a, b)
    }

    /// FMIN Dd, Dn, Dm  -- IEEE 754 minimum. NaN propagates; -0 < +0.
    pub fn fmin(&mut self, d: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit_fp3r(Inst::Fmin, d, a, b)
    }

    /// FNMUL Dd, Dn, Dm
    /// Negated multiply. Dd = -(Dn * Dm). Equivalent to FNEG(FMUL(a,b))
    /// but may be fused in some microarchitectures.
    pub fn fnmul(&mut self, d: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit_fp3r(Inst::Fnmul, d, a, b)
    }

    /// FSQRT Dd, Dn  -- IEEE 754 square root. Result is correctly rounded.
    pub fn fsqrt(&mut self, d: RegView, n: RegView) -> Result<(), AsmError> {
        self.emit_fp1r(Inst::Fsqrt, d, n)
    }

    /// FABS Dd, Dn  -- Absolute value. Clears the sign bit; no rounding.
    pub fn fabs(&mut self, d: RegView, n: RegView) -> Result<(), AsmError> {
        self.emit_fp1r(Inst::Fabs, d, n)
    }

    /// FNEG Dd, Dn  -- Negate. Toggles the sign bit; no rounding.
    pub fn fneg(&mut self, d: RegView, n: RegView) -> Result<(), AsmError> {
        self.emit_fp1r(Inst::Fneg, d, n)
    }

    /// FRINTA Dd, Dn  -- Round to nearest, ties away from zero (round-half-up).
    pub fn frinta(&mut self, d: RegView, n: RegView) -> Result<(), AsmError> {
        self.emit_fp1r(Inst::Frinta, d, n)
    }

    /// FRINTI Dd, Dn  -- Round using current FPCR rounding mode.
    pub fn frinti(&mut self, d: RegView, n: RegView) -> Result<(), AsmError> {
        self.emit_fp1r(Inst::Frinti, d, n)
    }

    /// FRINTM Dd, Dn  -- Round toward negative infinity (floor).
    pub fn frintm(&mut self, d: RegView, n: RegView) -> Result<(), AsmError> {
        self.emit_fp1r(Inst::Frintm, d, n)
    }

    /// FRINTN Dd, Dn  -- Round to nearest, ties to even (IEEE 754 default).
    pub fn frintn(&mut self, d: RegView, n: RegView) -> Result<(), AsmError> {
        self.emit_fp1r(Inst::Frintn, d, n)
    }

    /// FRINTP Dd, Dn  -- Round toward positive infinity (ceil).
    pub fn frintp(&mut self, d: RegView, n: RegView) -> Result<(), AsmError> {
        self.emit_fp1r(Inst::Frintp, d, n)
    }

    /// FRINTZ Dd, Dn  -- Round toward zero (trunc). Discards the fractional part.
    pub fn frintz(&mut self, d: RegView, n: RegView) -> Result<(), AsmError> {
        self.emit_fp1r(Inst::Frintz, d, n)
    }

    /// FMADD Dd, Dn, Dm, Da
    /// Fused Multiply-Add. Dd = Da + Dn * Dm. A single rounding at the end
    /// gives better precision than a separate multiply followed by add.
    pub fn fmadd(
        &mut self,
        d: RegView,
        a: RegView,
        b: RegView,
        c: RegView,
    ) -> Result<(), AsmError> {
        self.emit(
            Inst::Fmadd.base()
                | (Self::scalar_ftype(d) << field::FTYPE)
                | (Self::ri(b) << field::RM)
                | (Self::ri(c) << field::RA)
                | (Self::ri(a) << field::RN)
                | Self::ri(d),
        )?;
        Ok(())
    }

    /// FMSUB Dd, Dn, Dm, Da
    /// Fused Multiply-Subtract. Dd = Da - Dn * Dm. Single rounding.
    pub fn fmsub(
        &mut self,
        d: RegView,
        a: RegView,
        b: RegView,
        c: RegView,
    ) -> Result<(), AsmError> {
        self.emit(
            Inst::Fmsub.base()
                | (Self::scalar_ftype(d) << field::FTYPE)
                | (Self::ri(b) << field::RM)
                | (Self::ri(c) << field::RA)
                | (Self::ri(a) << field::RN)
                | Self::ri(d),
        )?;
        Ok(())
    }

    /// FNMADD Dd, Dn, Dm, Da
    /// Fused Negated Multiply-Add. Dd = -(Da + Dn * Dm). Single rounding.
    pub fn fnmadd(
        &mut self,
        d: RegView,
        a: RegView,
        b: RegView,
        c: RegView,
    ) -> Result<(), AsmError> {
        self.emit(
            Inst::Fnmadd.base()
                | (Self::scalar_ftype(d) << field::FTYPE)
                | (Self::ri(b) << field::RM)
                | (Self::ri(c) << field::RA)
                | (Self::ri(a) << field::RN)
                | Self::ri(d),
        )?;
        Ok(())
    }

    /// FCMP Dn, Dm
    /// Float compare. Sets NZCV: Z=1 if equal, C=1 if Dn >= Dm (unordered
    /// sets C=1 Z=0), N=1 if less-than. If either operand is NaN all flags
    /// are set to indicate unordered.
    pub fn fcmp(&mut self, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit(
            Inst::Fcmp.base()
                | (Self::scalar_ftype(a) << field::FTYPE)
                | (Self::ri(b) << field::RM)
                | (Self::ri(a) << field::RN),
        )?;
        Ok(())
    }

    /// FCMP Dn, #0.0
    /// Compare float register against positive zero. Cheaper than materialising
    /// 0.0 in a register first. Useful for sign tests.
    pub fn fcmp_zero(&mut self, a: RegView) -> Result<(), AsmError> {
        self.emit(
            Inst::FcmpZero.base()
                | (Self::scalar_ftype(a) << field::FTYPE)
                | (Self::ri(a) << field::RN),
        )?;
        Ok(())
    }

    /// FCSEL Dd, Dn, Dm, cond
    /// Float conditional select. Dd = cond ? Dn : Dm. The branchless float
    /// equivalent of CSEL. Uses the same NZCV condition codes.
    pub fn fcsel(&mut self, d: RegView, t: RegView, f: RegView, cc: Cc) -> Result<(), AsmError> {
        self.emit(
            Inst::Fcsel.base()
                | (Self::scalar_ftype(d) << field::FTYPE)
                | (Self::ri(f) << field::RM)
                | ((cc as u32) << field::COND)
                | (Self::ri(t) << field::RN)
                | Self::ri(d),
        )?;
        Ok(())
    }

    /// FCVT  (float-to-float precision conversion)
    /// Converts between float precisions: S(32) <-> D(64) <-> H(16).
    /// All six direction pairs are supported. The ftype and opc fields in the
    /// instruction word both encode the source and destination precisions.
    pub fn fcvt(&mut self, dst: RegView, src: RegView) -> Result<(), AsmError> {
        // ftype selects the SOURCE precision; opc selects the DESTINATION.
        //   src S(32) -> dst D(64): ftype=0, opc=1
        //   src D(64) -> dst S(32): ftype=1, opc=0
        //   src S(32) -> dst H(16): ftype=0, opc=3
        //   src H(16) -> dst S(32): ftype=3, opc=0
        //   src D(64) -> dst H(16): ftype=1, opc=3
        //   src H(16) -> dst D(64): ftype=3, opc=1
        let (ftype, opc) = match (src.width, dst.width) {
            (32, 64) => (0u32, 1u32),
            (64, 32) => (1u32, 0u32),
            (32, 16) => (0u32, 3u32),
            (16, 32) => (3u32, 0u32),
            (64, 16) => (1u32, 3u32),
            (16, 64) => (3u32, 1u32),
            _ => {
                return Err(AsmError::InvalidDst {
                    dst,
                    reason: "unsupported FCVT width pair",
                });
            }
        };
        self.emit(
            Inst::Fcvt.base()
                | (ftype << field::FTYPE)
                | (opc << field::FP_OPC)
                | (Self::ri(src) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// SCVTF Dd/Sd, Xn/Wn
    /// Signed integer to float. Converts the signed integer in the GPR to
    /// IEEE 754 float in the destination register. The SF bit on the source
    /// selects 32-bit or 64-bit integer input; ftype selects float output width.
    pub fn scvtf(&mut self, dst: RegView, src: RegView) -> Result<(), AsmError> {
        self.emit(
            Inst::Scvtf.base()
                | Self::sf(src)
                | (Self::scalar_ftype(dst) << field::FTYPE)
                | (Self::ri(src) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// UCVTF Dd/Sd, Xn/Wn
    /// Unsigned integer to float. Like SCVTF but treats the GPR as unsigned.
    pub fn ucvtf(&mut self, dst: RegView, src: RegView) -> Result<(), AsmError> {
        self.emit(
            Inst::Ucvtf.base()
                | Self::sf(src)
                | (Self::scalar_ftype(dst) << field::FTYPE)
                | (Self::ri(src) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// FCVTZS Xd/Wd, Dn/Sn
    /// Float to signed integer, rounding toward zero (truncate). The "Z" in
    /// the mnemonic stands for "toward Zero". Out-of-range values saturate to
    /// INT_MIN / INT_MAX; NaN produces 0.
    pub fn fcvtzs(&mut self, dst: RegView, src: RegView) -> Result<(), AsmError> {
        self.emit(
            Inst::Fcvtzs.base()
                | Self::sf(dst)
                | (Self::scalar_ftype(src) << field::FTYPE)
                | (Self::ri(src) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// FCVTZU Xd/Wd, Dn/Sn
    /// Float to unsigned integer, rounding toward zero.
    pub fn fcvtzu(&mut self, dst: RegView, src: RegView) -> Result<(), AsmError> {
        self.emit(
            Inst::Fcvtzu.base()
                | Self::sf(dst)
                | (Self::scalar_ftype(src) << field::FTYPE)
                | (Self::ri(src) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// LDR Dd/Sd, [Xn, #off]  (scalar float load)
    /// Load a float register from memory. off is scaled by the register width:
    /// 8 for Dn (64-bit), 4 for Sn (32-bit).
    pub fn fldr(&mut self, dst: RegView, base: RegView, off: u16) -> Result<(), AsmError> {
        let sh = if dst.width == 64 { 3u16 } else { 2 };
        let imm12 = (off >> sh) as u32;
        // bit 30 of the load/store FP encoding: 0=S(32-bit), 1=D(64-bit).
        let opc_bit = (Self::scalar_ftype(dst) & 1) as u32;
        self.emit(
            Inst::Fldr.base()
                | (opc_bit << 30)
                | ((imm12 & field::IMM12_MASK) << field::IMM12)
                | (Self::ri(base) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// STR Dd/Sd, [Xn, #off]  (scalar float store)
    pub fn fstr(&mut self, src: RegView, base: RegView, off: u16) -> Result<(), AsmError> {
        let sh = if src.width == 64 { 3u16 } else { 2 };
        let imm12 = (off >> sh) as u32;
        let opc_bit = (Self::scalar_ftype(src) & 1) as u32;
        self.emit(
            Inst::Fstr.base()
                | (opc_bit << 30)
                | ((imm12 & field::IMM12_MASK) << field::IMM12)
                | (Self::ri(base) << field::RN)
                | Self::ri(src),
        )?;
        Ok(())
    }

    /// LDP Dd1, Dd2, [Xn, #imm7]  (scalar float load pair)
    /// Load two adjacent float registers. imm7 is a signed 7-bit offset scaled
    /// by the register size (8 for D, 4 for S). Used for bulk float spills/fills.
    pub fn fldp(
        &mut self,
        r1: RegView,
        r2: RegView,
        base: RegView,
        imm7: i8,
    ) -> Result<(), AsmError> {
        let opc = if r1.width == 64 { 1u32 } else { 0 };
        let i = (imm7 as i32 as u32) & field::IMM7_MASK;
        self.emit(
            Inst::Fldp.base()
                | (opc << 30)
                | (i << field::IMM7)
                | (Self::ri(r2) << field::RT2)
                | (Self::ri(base) << field::RN)
                | Self::ri(r1),
        )?;
        Ok(())
    }

    /// STP Dd1, Dd2, [Xn, #imm7]  (scalar float store pair)
    pub fn fstp(
        &mut self,
        r1: RegView,
        r2: RegView,
        base: RegView,
        imm7: i8,
    ) -> Result<(), AsmError> {
        let opc = if r1.width == 64 { 1u32 } else { 0 };
        let i = (imm7 as i32 as u32) & field::IMM7_MASK;
        self.emit(
            Inst::Fstp.base()
                | (opc << 30)
                | (i << field::IMM7)
                | (Self::ri(r2) << field::RT2)
                | (Self::ri(base) << field::RN)
                | Self::ri(r1),
        )?;
        Ok(())
    }
}

// =============================================================================
// SIMD / vector
// =============================================================================

impl<'a> Arm64Emitter<'a> {
    // Emit a 3-register SIMD instruction (most common form: Vd, Vn, Vm + arrangement).
    // The Inst base already encodes the U bit and opcode; caller provides Q + size.
    fn simd3(
        &mut self,
        inst: Inst,
        arr: Arrangement,
        d: RegView,
        a: RegView,
        b: RegView,
    ) -> Result<(), AsmError> {
        self.emit(
            inst.base()
                | Self::q(arr)
                | (arr.size() << field::SIZE)
                | (Self::ri(b) << field::RM)
                | (Self::ri(a) << field::RN)
                | Self::ri(d),
        )?;
        Ok(())
    }

    // Emit a 2-register SIMD instruction (Vd, Vn + arrangement).
    fn simd2(
        &mut self,
        inst: Inst,
        arr: Arrangement,
        d: RegView,
        n: RegView,
    ) -> Result<(), AsmError> {
        self.emit(
            inst.base()
                | Self::q(arr)
                | (arr.size() << field::SIZE)
                | (Self::ri(n) << field::RN)
                | Self::ri(d),
        )?;
        Ok(())
    }

    // Emit a 3-register vector FLOAT instruction. Float vector ops use fp_vec_size()
    // instead of the raw size() field: S lanes -> 0, D lanes -> 1, H lanes -> 1 (FEAT_FP16).
    fn simd_fp3(
        &mut self,
        inst: Inst,
        arr: Arrangement,
        d: RegView,
        a: RegView,
        b: RegView,
    ) -> Result<(), AsmError> {
        let sz = arr.fp_vec_size().ok_or(AsmError::InvalidDst {
            dst: d,
            reason: "arrangement has no float vector encoding (byte lanes)",
        })?;
        self.emit(
            inst.base()
                | Self::q(arr)
                | (sz << field::SIZE)
                | (Self::ri(b) << field::RM)
                | (Self::ri(a) << field::RN)
                | Self::ri(d),
        )?;
        Ok(())
    }

    // Emit a 2-register vector FLOAT instruction.
    fn simd_fp2(
        &mut self,
        inst: Inst,
        arr: Arrangement,
        d: RegView,
        n: RegView,
    ) -> Result<(), AsmError> {
        let sz = arr.fp_vec_size().ok_or(AsmError::InvalidDst {
            dst: d,
            reason: "arrangement has no float vector encoding (byte lanes)",
        })?;
        self.emit(
            inst.base()
                | Self::q(arr)
                | (sz << field::SIZE)
                | (Self::ri(n) << field::RN)
                | Self::ri(d),
        )?;
        Ok(())
    }

    /// MOVI Vd.T, #imm8
    /// Move immediate into all lanes of the vector register. All lanes
    /// receive the same 8-bit value. For example MOVI V0.16B, #0xFF sets
    /// every byte of V0 to 0xFF.
    pub fn movi(&mut self, dst: RegView, arr: Arrangement, imm8: u8) -> Result<(), AsmError> {
        // imm8 is split: hi3 = bits [7:5] sit in the Rm field position [20:16] (top 3 of 5).
        // lo5 = bits [4:0] sit at bits [9:5] (the IMM16 shift = 5).
        let hi3 = (imm8 as u32 >> 5) & 0x7;
        let lo5 = imm8 as u32 & 0x1F;
        self.emit(
            Inst::Movi.base()
                | Self::q(arr)
                | (hi3 << field::RM)
                | (lo5 << field::IMM16)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// MVNI Vd.T, #imm8
    /// Move bitwise NOT of immediate into all lanes. All lanes receive ~imm8.
    pub fn mvni(&mut self, dst: RegView, arr: Arrangement, imm8: u8) -> Result<(), AsmError> {
        let hi3 = (imm8 as u32 >> 5) & 0x7;
        let lo5 = imm8 as u32 & 0x1F;
        self.emit(
            Inst::Mvni.base()
                | Self::q(arr)
                | (hi3 << field::RM)
                | (lo5 << field::IMM16)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    // --- Lane operations ----------------------------------------------------

    // Build the imm5 field that encodes both the element size and lane index
    // for DUP / INS / UMOV / SMOV:
    //   imm5 = (index << (size+1)) | (1 << size)
    // where size = arr.size() (0=B, 1=H, 2=S, 3=D).
    fn lane_imm5(arr: Arrangement, index: u8) -> u32 {
        let size = arr.size();
        ((index as u32) << (size + 1)) | (1 << size)
    }

    /// DUP Vd.T, Vn.T[index]
    /// Duplicate a single lane of Vn to every lane of Vd. Both registers
    /// must have the same element type. Used to broadcast a scalar result
    /// from a vector register to all lanes.
    pub fn dup_lane(
        &mut self,
        dst: RegView,
        arr: Arrangement,
        src: RegView,
        index: u8,
    ) -> Result<(), AsmError> {
        let imm5 = Self::lane_imm5(arr, index);
        self.emit(
            Inst::DupLane.base()
                | Self::q(arr)
                | (imm5 << field::IMM5_LANE)
                | (Self::ri(src) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// DUP Vd.T, Xn  (GPR broadcast)
    /// Broadcast the value in GPR Xn/Wn to every lane of Vd. The low bits
    /// of Xn matching the element width are replicated. Used to splat a
    /// scalar computed in a GPR across a SIMD register.
    pub fn dup_gpr(
        &mut self,
        dst: RegView,
        arr: Arrangement,
        src: RegView,
    ) -> Result<(), AsmError> {
        // imm5 with just the size indicator bit set (index = 0).
        let imm5 = 1u32 << arr.size();
        self.emit(
            Inst::DupGpr.base()
                | Self::q(arr)
                | (imm5 << field::IMM5_LANE)
                | (Self::ri(src) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// INS Vd.T[index], Xn
    /// Insert the value from GPR Xn/Wn into a single lane of Vd at the given
    /// index. All other lanes of Vd are unchanged.
    pub fn ins_gpr(
        &mut self,
        dst: RegView,
        arr: Arrangement,
        index: u8,
        src: RegView,
    ) -> Result<(), AsmError> {
        let imm5 = Self::lane_imm5(arr, index);
        self.emit(
            Inst::InsGpr.base()
                | (imm5 << field::IMM5_LANE)
                | (Self::ri(src) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// UMOV Xd/Wd, Vn.T[index]
    /// Unsigned Move from vector lane to GPR. Extracts a single lane and
    /// zero-extends it into the destination GPR. Q=1 selects a 64-bit
    /// destination (the lane must be a D-element).
    pub fn umov(
        &mut self,
        dst: RegView,
        src: RegView,
        arr: Arrangement,
        index: u8,
    ) -> Result<(), AsmError> {
        let imm5 = Self::lane_imm5(arr, index);
        // Q=1 for D-element -> X register extraction; Q=0 for narrower lanes.
        let q = if dst.width == 64 { EncBit::Q.bits() } else { 0 };
        self.emit(
            Inst::Umov.base()
                | q
                | (imm5 << field::IMM5_LANE)
                | (Self::ri(src) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// SMOV Xd/Wd, Vn.T[index]
    /// Signed Move from vector lane to GPR. Extracts a lane and SIGN-extends
    /// it into the destination. Q=1 selects 64-bit sign extension.
    pub fn smov(
        &mut self,
        dst: RegView,
        src: RegView,
        arr: Arrangement,
        index: u8,
    ) -> Result<(), AsmError> {
        let imm5 = Self::lane_imm5(arr, index);
        let q = if dst.width == 64 { EncBit::Q.bits() } else { 0 };
        self.emit(
            Inst::Smov.base()
                | q
                | (imm5 << field::IMM5_LANE)
                | (Self::ri(src) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    // --- Integer lane-wise arithmetic ----------------------------------------

    /// ADD Vd.T, Vn.T, Vm.T  -- lane-wise integer add (wrapping, no saturation).
    pub fn vadd(
        &mut self,
        d: RegView,
        a: RegView,
        b: RegView,
        arr: Arrangement,
    ) -> Result<(), AsmError> {
        self.simd3(Inst::Vadd, arr, d, a, b)
    }

    /// SUB Vd.T, Vn.T, Vm.T  -- lane-wise integer subtract (wrapping).
    pub fn vsub(
        &mut self,
        d: RegView,
        a: RegView,
        b: RegView,
        arr: Arrangement,
    ) -> Result<(), AsmError> {
        self.simd3(Inst::Vsub, arr, d, a, b)
    }

    /// MUL Vd.T, Vn.T, Vm.T  -- lane-wise integer multiply (low half result).
    pub fn vmul(
        &mut self,
        d: RegView,
        a: RegView,
        b: RegView,
        arr: Arrangement,
    ) -> Result<(), AsmError> {
        self.simd3(Inst::Vmul, arr, d, a, b)
    }

    /// SQADD Vd.T, Vn.T, Vm.T  -- signed saturating add.
    /// Results saturate to INT_MAX/INT_MIN rather than wrapping.
    pub fn vsqadd(
        &mut self,
        d: RegView,
        a: RegView,
        b: RegView,
        arr: Arrangement,
    ) -> Result<(), AsmError> {
        self.simd3(Inst::Vsqadd, arr, d, a, b)
    }

    /// UQADD Vd.T, Vn.T, Vm.T  -- unsigned saturating add.
    pub fn vuqadd(
        &mut self,
        d: RegView,
        a: RegView,
        b: RegView,
        arr: Arrangement,
    ) -> Result<(), AsmError> {
        self.simd3(Inst::Vuqadd, arr, d, a, b)
    }

    /// SQSUB Vd.T, Vn.T, Vm.T  -- signed saturating subtract.
    pub fn vsqsub(
        &mut self,
        d: RegView,
        a: RegView,
        b: RegView,
        arr: Arrangement,
    ) -> Result<(), AsmError> {
        self.simd3(Inst::Vsqsub, arr, d, a, b)
    }

    /// UQSUB Vd.T, Vn.T, Vm.T  -- unsigned saturating subtract.
    pub fn vuqsub(
        &mut self,
        d: RegView,
        a: RegView,
        b: RegView,
        arr: Arrangement,
    ) -> Result<(), AsmError> {
        self.simd3(Inst::Vuqsub, arr, d, a, b)
    }

    // --- Vector bitwise (always 128-bit; Q=1 baked into base encoding) -------

    // For bitwise ops the arrangement is always 16B (128-bit). The Q bit is
    // baked into Inst::Vand / Vorr / Veor / Vbic bases so no Q override needed.
    fn simd_bitwise(
        &mut self,
        inst: Inst,
        d: RegView,
        a: RegView,
        b: RegView,
    ) -> Result<(), AsmError> {
        self.emit(
            inst.base() | (Self::ri(b) << field::RM) | (Self::ri(a) << field::RN) | Self::ri(d),
        )?;
        Ok(())
    }

    /// AND Vd.16B, Vn.16B, Vm.16B  -- 128-bit lane-wise AND.
    pub fn vand(&mut self, d: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.simd_bitwise(Inst::Vand, d, a, b)
    }

    /// ORR Vd.16B, Vn.16B, Vm.16B  -- 128-bit lane-wise OR.
    pub fn vorr(&mut self, d: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.simd_bitwise(Inst::Vorr, d, a, b)
    }

    /// EOR Vd.16B, Vn.16B, Vm.16B  -- 128-bit lane-wise XOR.
    pub fn veor(&mut self, d: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.simd_bitwise(Inst::Veor, d, a, b)
    }

    /// BIC Vd.16B, Vn.16B, Vm.16B  -- 128-bit AND-NOT (Vn & ~Vm).
    pub fn vbic(&mut self, d: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.simd_bitwise(Inst::Vbic, d, a, b)
    }

    /// NOT Vd.16B, Vn.16B  -- 128-bit bitwise NOT.
    pub fn vnot(&mut self, d: RegView, n: RegView) -> Result<(), AsmError> {
        self.emit(Inst::Vnot.base() | (Self::ri(n) << field::RN) | Self::ri(d))?;
        Ok(())
    }

    // --- Permute / shuffle --------------------------------------------------

    /// ZIP1 Vd.T, Vn.T, Vm.T
    /// Interleave the LOWER halves of Vn and Vm. Takes alternate elements from
    /// the low half of each register: [Vn[0], Vm[0], Vn[1], Vm[1], ...].
    /// Used to interleave two streams: e.g. converting planar RGB to packed RGB.
    pub fn zip1(
        &mut self,
        d: RegView,
        a: RegView,
        b: RegView,
        arr: Arrangement,
    ) -> Result<(), AsmError> {
        self.simd3(Inst::Zip1, arr, d, a, b)
    }

    /// ZIP2 Vd.T, Vn.T, Vm.T
    /// Interleave the UPPER halves of Vn and Vm.
    pub fn zip2(
        &mut self,
        d: RegView,
        a: RegView,
        b: RegView,
        arr: Arrangement,
    ) -> Result<(), AsmError> {
        self.simd3(Inst::Zip2, arr, d, a, b)
    }

    /// UZP1 Vd.T, Vn.T, Vm.T
    /// De-interleave: collect even-indexed elements from Vn and Vm.
    /// [Vn[0], Vn[2], ..., Vm[0], Vm[2], ...]. Inverse of ZIP1.
    pub fn uzp1(
        &mut self,
        d: RegView,
        a: RegView,
        b: RegView,
        arr: Arrangement,
    ) -> Result<(), AsmError> {
        self.simd3(Inst::Uzp1, arr, d, a, b)
    }

    /// UZP2 Vd.T, Vn.T, Vm.T
    /// De-interleave: collect odd-indexed elements. Inverse of ZIP2.
    pub fn uzp2(
        &mut self,
        d: RegView,
        a: RegView,
        b: RegView,
        arr: Arrangement,
    ) -> Result<(), AsmError> {
        self.simd3(Inst::Uzp2, arr, d, a, b)
    }

    /// TRN1 Vd.T, Vn.T, Vm.T
    /// Transpose even elements: [Vn[0], Vm[0], Vn[2], Vm[2], ...].
    pub fn trn1(
        &mut self,
        d: RegView,
        a: RegView,
        b: RegView,
        arr: Arrangement,
    ) -> Result<(), AsmError> {
        self.simd3(Inst::Trn1, arr, d, a, b)
    }

    /// TRN2 Vd.T, Vn.T, Vm.T
    /// Transpose odd elements: [Vn[1], Vm[1], Vn[3], Vm[3], ...].
    pub fn trn2(
        &mut self,
        d: RegView,
        a: RegView,
        b: RegView,
        arr: Arrangement,
    ) -> Result<(), AsmError> {
        self.simd3(Inst::Trn2, arr, d, a, b)
    }

    // --- Vector float arithmetic --------------------------------------------

    /// FADD Vd.T, Vn.T, Vm.T  -- lane-wise float add. T must be S2/S4/D2 (or H4/H8 with FEAT_FP16).
    pub fn vfadd(
        &mut self,
        d: RegView,
        a: RegView,
        b: RegView,
        arr: Arrangement,
    ) -> Result<(), AsmError> {
        self.simd_fp3(Inst::Vfadd, arr, d, a, b)
    }

    /// FSUB Vd.T, Vn.T, Vm.T  -- lane-wise float subtract.
    pub fn vfsub(
        &mut self,
        d: RegView,
        a: RegView,
        b: RegView,
        arr: Arrangement,
    ) -> Result<(), AsmError> {
        self.simd_fp3(Inst::Vfsub, arr, d, a, b)
    }

    /// FMUL Vd.T, Vn.T, Vm.T  -- lane-wise float multiply.
    pub fn vfmul(
        &mut self,
        d: RegView,
        a: RegView,
        b: RegView,
        arr: Arrangement,
    ) -> Result<(), AsmError> {
        self.simd_fp3(Inst::Vfmul, arr, d, a, b)
    }

    /// FDIV Vd.T, Vn.T, Vm.T  -- lane-wise float divide.
    pub fn vfdiv(
        &mut self,
        d: RegView,
        a: RegView,
        b: RegView,
        arr: Arrangement,
    ) -> Result<(), AsmError> {
        self.simd_fp3(Inst::Vfdiv, arr, d, a, b)
    }

    /// FMAX Vd.T, Vn.T, Vm.T  -- lane-wise float maximum. NaN propagates.
    pub fn vfmax(
        &mut self,
        d: RegView,
        a: RegView,
        b: RegView,
        arr: Arrangement,
    ) -> Result<(), AsmError> {
        self.simd_fp3(Inst::Vfmax, arr, d, a, b)
    }

    /// FMIN Vd.T, Vn.T, Vm.T  -- lane-wise float minimum. NaN propagates.
    pub fn vfmin(
        &mut self,
        d: RegView,
        a: RegView,
        b: RegView,
        arr: Arrangement,
    ) -> Result<(), AsmError> {
        self.simd_fp3(Inst::Vfmin, arr, d, a, b)
    }

    /// FMLA Vd.T, Vn.T, Vm.T  -- lane-wise fused multiply-add. Vd += Vn * Vm.
    /// No intermediate rounding of the product before accumulation.
    pub fn vfmla(
        &mut self,
        d: RegView,
        a: RegView,
        b: RegView,
        arr: Arrangement,
    ) -> Result<(), AsmError> {
        self.simd_fp3(Inst::Vfmla, arr, d, a, b)
    }

    /// FMLS Vd.T, Vn.T, Vm.T  -- lane-wise fused multiply-subtract. Vd -= Vn * Vm.
    pub fn vfmls(
        &mut self,
        d: RegView,
        a: RegView,
        b: RegView,
        arr: Arrangement,
    ) -> Result<(), AsmError> {
        self.simd_fp3(Inst::Vfmls, arr, d, a, b)
    }

    /// FSQRT Vd.T, Vn.T  -- lane-wise float square root.
    pub fn vfsqrt(&mut self, d: RegView, n: RegView, arr: Arrangement) -> Result<(), AsmError> {
        self.simd_fp2(Inst::Vfsqrt, arr, d, n)
    }

    /// FABS Vd.T, Vn.T  -- lane-wise float absolute value.
    pub fn vfabs(&mut self, d: RegView, n: RegView, arr: Arrangement) -> Result<(), AsmError> {
        self.simd_fp2(Inst::Vfabs, arr, d, n)
    }

    /// FNEG Vd.T, Vn.T  -- lane-wise float negate.
    pub fn vfneg(&mut self, d: RegView, n: RegView, arr: Arrangement) -> Result<(), AsmError> {
        self.simd_fp2(Inst::Vfneg, arr, d, n)
    }

    // --- Horizontal reduce --------------------------------------------------

    /// ADDV Dd/Sd, Vn.T
    /// Add across vector. Sums all lanes of Vn into a single scalar in Vd[0].
    /// The other lanes of Vd are zeroed. Arrangement must not be D2 (ADDV
    /// requires at least 2 lanes of the same width to accumulate).
    pub fn addv(&mut self, d: RegView, n: RegView, arr: Arrangement) -> Result<(), AsmError> {
        self.simd2(Inst::Addv, arr, d, n)
    }

    /// UMAXV Dd/Sd, Vn.T  -- unsigned maximum across all lanes.
    pub fn umaxv(&mut self, d: RegView, n: RegView, arr: Arrangement) -> Result<(), AsmError> {
        self.simd2(Inst::Umaxv, arr, d, n)
    }

    /// UMINV Dd/Sd, Vn.T  -- unsigned minimum across all lanes.
    pub fn uminv(&mut self, d: RegView, n: RegView, arr: Arrangement) -> Result<(), AsmError> {
        self.simd2(Inst::Uminv, arr, d, n)
    }

    // --- Lane-wise compare --------------------------------------------------

    /// CMEQ Vd.T, Vn.T, Vm.T
    /// Compare equal. Vd lane = all-ones if Vn[i] == Vm[i], else all-zeros.
    /// The all-ones mask (0xFF / 0xFFFF / etc.) is the AArch64 SIMD true value.
    pub fn vcmeq(
        &mut self,
        d: RegView,
        a: RegView,
        b: RegView,
        arr: Arrangement,
    ) -> Result<(), AsmError> {
        self.simd3(Inst::Vcmeq, arr, d, a, b)
    }

    /// CMGT Vd.T, Vn.T, Vm.T  -- signed greater-than compare (Vn > Vm).
    pub fn vcmgt(
        &mut self,
        d: RegView,
        a: RegView,
        b: RegView,
        arr: Arrangement,
    ) -> Result<(), AsmError> {
        self.simd3(Inst::Vcmgt, arr, d, a, b)
    }

    /// CMGE Vd.T, Vn.T, Vm.T  -- signed greater-than-or-equal compare.
    pub fn vcmge(
        &mut self,
        d: RegView,
        a: RegView,
        b: RegView,
        arr: Arrangement,
    ) -> Result<(), AsmError> {
        self.simd3(Inst::Vcmge, arr, d, a, b)
    }

    /// CMHI Vd.T, Vn.T, Vm.T  -- unsigned higher compare (Vn > Vm, unsigned).
    pub fn vcmhi(
        &mut self,
        d: RegView,
        a: RegView,
        b: RegView,
        arr: Arrangement,
    ) -> Result<(), AsmError> {
        self.simd3(Inst::Vcmhi, arr, d, a, b)
    }

    /// CMHS Vd.T, Vn.T, Vm.T  -- unsigned higher-or-same compare.
    pub fn vcmhs(
        &mut self,
        d: RegView,
        a: RegView,
        b: RegView,
        arr: Arrangement,
    ) -> Result<(), AsmError> {
        self.simd3(Inst::Vcmhs, arr, d, a, b)
    }

    // --- Vector load / store ------------------------------------------------

    /// LDR Qd, [Xn, #off]
    /// Load 128-bit vector register from memory. off is a byte offset scaled
    /// by 16 (128-bit / 16-byte granularity), so off must be a multiple of 16.
    pub fn vldr(&mut self, d: RegView, base: RegView, off: u16) -> Result<(), AsmError> {
        let imm12 = (off >> 4) as u32;
        self.emit(
            Inst::Vldr.base()
                | ((imm12 & field::IMM12_MASK) << field::IMM12)
                | (Self::ri(base) << field::RN)
                | Self::ri(d),
        )?;
        Ok(())
    }

    /// STR Qd, [Xn, #off]
    /// Store 128-bit vector register to memory. off scaled by 16.
    pub fn vstr(&mut self, d: RegView, base: RegView, off: u16) -> Result<(), AsmError> {
        let imm12 = (off >> 4) as u32;
        self.emit(
            Inst::Vstr.base()
                | ((imm12 & field::IMM12_MASK) << field::IMM12)
                | (Self::ri(base) << field::RN)
                | Self::ri(d),
        )?;
        Ok(())
    }

    /// LD1 {Vt.T}, [Xn]
    /// Load one vector register structure from memory at [Xn]. The arrangement
    /// determines how many bytes are loaded and how they are distributed
    /// across the register. No base-register update.
    pub fn ld1(&mut self, d: RegView, arr: Arrangement, base: RegView) -> Result<(), AsmError> {
        // In the LD1 encoding the size field sits at bits [11:10] (same as field::IMM12
        // bottom bits). The Q bit selects 64 vs 128-bit.
        self.emit(
            Inst::Ld1.base()
                | Self::q(arr)
                | (arr.size() << field::IMM12)
                | (Self::ri(base) << field::RN)
                | Self::ri(d),
        )?;
        Ok(())
    }

    /// ST1 {Vt.T}, [Xn]
    /// Store one vector register structure to memory at [Xn].
    pub fn st1(&mut self, d: RegView, arr: Arrangement, base: RegView) -> Result<(), AsmError> {
        self.emit(
            Inst::St1.base()
                | Self::q(arr)
                | (arr.size() << field::IMM12)
                | (Self::ri(base) << field::RN)
                | Self::ri(d),
        )?;
        Ok(())
    }
}

// =============================================================================
// BFloat16 (FEAT_BF16)
// =============================================================================
//
// bf16 is not general-purpose float arithmetic. There are no FADD/FMUL/etc.
// on bf16 lanes. The model is: bf16 source lanes -> f32 accumulator/result.
//
// These instructions require FEAT_BF16 (Armv8.6+). All use the H arrangement
// (H4 or H8) for bf16 source lanes and the S arrangement for f32 results.

impl<'a> Arm64Emitter<'a> {
    /// BFCVT Hd, Sn  (scalar f32 to bf16)
    /// Converts a single f32 scalar in Sn to bf16 and stores in Hd.
    /// Truncates the low 16 mantissa bits; rounds to nearest, ties to even.
    /// Requires FEAT_BF16.
    pub fn bfcvt(&mut self, dst: RegView, src: RegView) -> Result<(), AsmError> {
        self.emit(Inst::Bfcvt.base() | (Self::ri(src) << field::RN) | Self::ri(dst))?;
        Ok(())
    }

    /// BFCVTN Vd.4H, Vn.4S  (vector f32 to bf16, narrow to lower half)
    /// Converts four f32 lanes in Vn.4S to bf16 and writes them to the
    /// lower half (lanes [3:0]) of Vd.8H. The upper half of Vd is zeroed.
    /// Requires FEAT_BF16.
    pub fn bfcvtn(&mut self, dst: RegView, src: RegView) -> Result<(), AsmError> {
        self.emit(Inst::Bfcvtn.base() | (Self::ri(src) << field::RN) | Self::ri(dst))?;
        Ok(())
    }

    /// BFCVTN2 Vd.8H, Vn.4S  (vector f32 to bf16, narrow to upper half)
    /// Converts four f32 lanes in Vn.4S to bf16 and writes them to the
    /// UPPER half (lanes [7:4]) of Vd.8H. The lower half of Vd is preserved.
    /// Used to pack two groups of 4 f32 values into one 8H register in two steps
    /// (BFCVTN then BFCVTN2). Requires FEAT_BF16.
    pub fn bfcvtn2(&mut self, dst: RegView, src: RegView) -> Result<(), AsmError> {
        self.emit(Inst::Bfcvtn2.base() | (Self::ri(src) << field::RN) | Self::ri(dst))?;
        Ok(())
    }

    /// BFDOT Vd.T, Vn.T, Vm.T  (bf16 dot product accumulate into f32)
    /// For each pair of adjacent bf16 lanes in Vn and Vm, computes the
    /// dot product (a0*b0 + a1*b1) in f32 precision and accumulates into
    /// the corresponding f32 lane of Vd.
    ///   Vd.2S: Vd[0] += Vn.4H[1:0] dot Vm.4H[1:0]; Vd[1] += [3:2] dot [3:2]
    ///   Vd.4S: same but 128-bit (Q=1); caller ORs EncBit::Q.
    /// Requires FEAT_BF16.
    pub fn bfdot(&mut self, dst: RegView, a: RegView, b: RegView, q: bool) -> Result<(), AsmError> {
        self.emit(
            Inst::Bfdot.base()
                | if q { EncBit::Q.bits() } else { 0 }
                | (Self::ri(b) << field::RM)
                | (Self::ri(a) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// BFMLALB Vd.4S, Vn.8H, Vm.8H  (bf16 outer product, bottom/even lanes)
    /// Multiplies even-indexed bf16 pairs from Vn and Vm (lanes 0,2,4,6) and
    /// accumulates into f32 lanes of Vd.4S. Always 128-bit (Q=1 baked into base).
    /// Used in transformer and CNN inference for bf16 matrix operations.
    /// Requires FEAT_BF16.
    pub fn bfmlalb(&mut self, dst: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit(
            Inst::Bfmlalb.base()
                | (Self::ri(b) << field::RM)
                | (Self::ri(a) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// BFMLALT Vd.4S, Vn.8H, Vm.8H  (bf16 outer product, top/odd lanes)
    /// Like BFMLALB but uses odd-indexed lanes (1,3,5,7) from Vn and Vm.
    /// Pair BFMLALB + BFMLALT to process all 8 bf16 lane pairs from a register.
    /// Requires FEAT_BF16.
    pub fn bfmlalt(&mut self, dst: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit(
            Inst::Bfmlalt.base()
                | (Self::ri(b) << field::RM)
                | (Self::ri(a) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }

    /// BFMMLA Vd.4S, Vn.8H, Vm.8H  (2x4 bf16 matrix multiply-accumulate into f32)
    /// Interprets Vn as two rows of 4 bf16 values and Vm as four columns of 2
    /// bf16 values, computes their matrix product in f32, and accumulates into
    /// Vd.4S (a 2x2 f32 matrix). This is the highest-throughput bf16 compute
    /// instruction and maps directly onto hardware matrix units.
    /// Requires FEAT_BF16.
    pub fn bfmmla(&mut self, dst: RegView, a: RegView, b: RegView) -> Result<(), AsmError> {
        self.emit(
            Inst::Bfmmla.base()
                | (Self::ri(b) << field::RM)
                | (Self::ri(a) << field::RN)
                | Self::ri(dst),
        )?;
        Ok(())
    }
}

// =============================================================================
// Constant materialisation
// =============================================================================

impl<'a> Arm64Emitter<'a> {
    /// Load any i128 constant into any register class.
    ///
    /// GPR: MOVZ + up to three MOVK instructions (one per non-zero halfword).
    /// Float (Sn/Dn): loads the bit pattern into scratch GPR X16/W16 via
    ///   mov_const_gpr, then FMOV Xd/Wd -> Fd to transfer bits without conversion.
    /// Float (Hn/f16): same approach via W16 with ftype=3.
    /// Vector (Vn.16B): fast path for zero (MOVI 0) and uniform bytes
    ///   (MOVI Vd.16B, #imm8). General case: inline literal pool
    ///   (LDR Q literal + B skip + two .quad constants).
    pub fn mov_const(&mut self, dst: RegView, imm: i128) -> Result<(), AsmError> {
        match dst.reg.class {
            crate::cpu::regs::RegClass::GPR => {
                let (min, max) = if dst.width == 64 {
                    (i64::MIN as i128, i64::MAX as i128)
                } else {
                    (i32::MIN as i128, i32::MAX as i128)
                };

                if imm < min || imm > max {
                    return Err(AsmError::ConstantTooWide { dst, value: imm });
                }

                return self.mov_const_gpr(dst, imm as i64);
            }
            crate::cpu::regs::RegClass::Float => {
                // Transfer the bit-pattern via scratch GPR X16/W16, then FMOV.
                // We never convert; we want the exact IEEE 754 bit layout in the
                // float register, which FMOV GPR->FP guarantees.
                let scratch = match dst.width {
                    64 => {
                        let scratch = super::regs::X16;
                        self.mov_const_gpr(scratch, imm as i64)?;
                        scratch
                    }
                    32 => {
                        let scratch = super::regs::W16;
                        self.mov_const_gpr(scratch, imm as u32 as i64)?;
                        scratch
                    }
                    16 => {
                        let scratch = super::regs::W16;
                        self.mov_const_gpr(scratch, imm as u16 as i64)?;
                        scratch
                    }
                    _ => {
                        return Err(AsmError::InvalidDst {
                            dst,
                            reason: "Float reg width must be 16, 32 or 64 for mov_const",
                        });
                    }
                };
                return self.fmov_from_gpr(dst, scratch);
            }
            crate::cpu::regs::RegClass::Vector => {
                let lo = (imm as u128 & 0xFFFF_FFFF_FFFF_FFFF) as u64;
                let hi = ((imm as u128) >> 64) as u64;
                let n = Self::ri(dst);

                // Fast path 1: all-zero constant.
                if imm == 0 {
                    self.emit(Inst::Movi.base() | EncBit::Q.bits() | n)?;
                    return Ok(());
                }

                // Fast path 2: all bytes identical (uniform byte splat).
                let bytes = (imm as u128).to_le_bytes();
                if bytes.iter().all(|&b| b == bytes[0]) {
                    let imm8 = bytes[0];
                    self.movi(dst, Arrangement::D2, imm8)?;
                    return Ok(());
                }

                // General case: inline literal pool.
                //
                // Layout:
                //   [+0]  LDR Qt, [PC, #8]   -- load 128-bit literal (imm19=2: skip 8 bytes)
                //   [+4]  B +20              -- jump past the two .quad constants (5 insns)
                //   [+8]  .quad lo           -- low 64 bits of the constant
                //   [+16] .quad hi           -- high 64 bits
                //
                // 0x9C00_0000 is the LDR Q, literal encoding class:
                //   opc=0b10 [31:30], V=1 [26], bit25=1 -> 0x9C
                //   This is a distinct encoding from Inst::Vldr (unsigned-offset).
                //   There is no Inst variant for load-register-literal, so we
                //   emit the base directly with a comment explaining the bit layout.
                let ldr_q_literal_base: u32 = 0x9C00_0000; // LDR Qt, [PC, #imm19*4]
                self.emit(ldr_q_literal_base | (2u32 << field::IMM19) | n)?; // imm19=2 skips B insn
                self.emit(Inst::B.base() | 5u32)?; // B +5 instructions = +20 bytes past this word
                self.buf.push_u64(lo)?;
                self.buf.push_u64(hi)?;
                return Ok(());
            }
            crate::cpu::regs::RegClass::Special | crate::cpu::regs::RegClass::Flags => {
                return Err(AsmError::InvalidDst {
                    dst,
                    reason: "cannot mov_const into SP/PC/NZCV -- use mov_sp_to / msr",
                });
            }
            crate::cpu::regs::RegClass::ScalableVec => self.mov_const_z(dst, imm)?,
            crate::cpu::regs::RegClass::Predicate => self.mov_const_p(dst, imm)?,
        };

        Ok(())
    }

    /// Materialise a GPR constant using MOVZ + up to three MOVK instructions.
    ///
    /// The constant is split into four 16-bit halfwords. MOVZ loads the first
    /// non-zero halfword (zeroing the others); each remaining non-zero halfword
    /// is inserted with MOVK (which preserves the other halfwords).
    ///
    /// Best case: 1 instruction (constant fits in 16 bits or is 0).
    /// Worst case: 4 instructions (all four 16-bit chunks are non-zero).
    pub fn mov_const_gpr(&mut self, dst: RegView, imm: i64) -> Result<(), AsmError> {
        let mask = if dst.width == 32 {
            0xFFFF_FFFFu64
        } else {
            u64::MAX
        };
        let u = (imm as u64) & mask;

        if u == 0 {
            return self.movz(dst, 0, 0);
        }

        let halves: [(u8, u16); 4] = [
            (0, (u & 0xFFFF) as u16),
            (1, (u >> 16 & 0xFFFF) as u16),
            (2, (u >> 32 & 0xFFFF) as u16),
            (3, (u >> 48 & 0xFFFF) as u16),
        ];

        // Find the first non-zero halfword to emit with MOVZ.
        let (first_hw, first_val) = halves
            .iter()
            .find(|(_, v)| *v != 0)
            .copied()
            .unwrap_or((0, 0));

        self.movz(dst, first_val, first_hw)?;

        // Each remaining non-zero halfword is inserted with MOVK.
        for (hw, val) in halves.iter().copied() {
            if hw == first_hw || val == 0 {
                continue;
            }
            self.movk(dst, val, hw)?;
        }
        Ok(())
    }
}

// =============================================================================
// Frame helpers
// =============================================================================

impl<'a> Arm64Emitter<'a> {
    /// Standard AArch64 function prologue (AAPCS64 / Linux / macOS):
    ///
    ///   STP X29, LR, [SP, #-16]!   -- allocate 16 bytes on stack and save FP+LR
    ///   ADD X29, SP, #0             -- set frame pointer to new SP (MOV X29, SP)
    ///
    /// This establishes a standard frame record that debuggers and unwinders use
    /// to walk the call stack. X29 (frame pointer) and X30 (link register) are
    /// the only callee-saved registers that have a standardised save location.
    pub fn prologue(&mut self) -> Result<(), AsmError> {
        use super::regs::{LR, SP, X29};
        self.stp_pre(X29, LR, SP, -2)?; // imm7=-2 => byte offset=-16 (scaled by 8)
        self.mov_sp_to(X29)?;
        Ok(())
    }

    /// Standard AArch64 function epilogue:
    ///
    ///   LDP X29, LR, [SP], #16     -- restore FP+LR and release 16 bytes from stack
    ///   RET                        -- branch to address in LR (X30)
    ///
    /// The post-indexed LDP restores SP to its value on entry, then RET returns
    /// to the caller via X30 (which was restored by LDP from the stack).
    pub fn epilogue(&mut self) -> Result<(), AsmError> {
        use super::regs::{LR, SP, X29};
        self.ldp_post(X29, LR, SP, 2)?; // imm7=+2 => byte offset=+16
        self.ret()?;
        Ok(())
    }
}

// =============================================================================
// MARK: arm64.rs — new emitter methods
//        Add a new `impl` block at the end of the file, after the existing
//        `impl<'a> Arm64Emitter<'a>` blocks.
// =============================================================================

// =============================================================================
// SME — Scalable Matrix Extension
// =============================================================================

impl<'a> Arm64Emitter<'a> {
    // =========================================================================
    // MARK: Streaming mode
    // =========================================================================

    /// SMSTART SM — enter streaming SVE mode.
    /// Clobbers: PSTATE.SM, all SVE/SIMD registers become unpredictable if
    /// they were in non-streaming state.  Requires FEAT_SME.
    pub fn smstart_sm(&mut self) -> Result<(), AsmError> {
        self.emit(Inst::SmstartSm.base())?;
        Ok(())
    }

    /// SMSTART ZA — enable the ZA storage array.
    /// Must be called in streaming mode or before the first ZA access.
    pub fn smstart_za(&mut self) -> Result<(), AsmError> {
        self.emit(Inst::SmstartZa.base())?;
        Ok(())
    }

    /// SMSTART — enable both streaming SVE mode and ZA.
    pub fn smstart(&mut self) -> Result<(), AsmError> {
        self.emit(Inst::SmstartBoth.base())?;
        Ok(())
    }

    /// SMSTOP SM — leave streaming SVE mode, entering non-streaming mode.
    pub fn smstop_sm(&mut self) -> Result<(), AsmError> {
        self.emit(Inst::SmstopSm.base())?;
        Ok(())
    }

    /// SMSTOP ZA — disable the ZA storage array (contents lost).
    pub fn smstop_za(&mut self) -> Result<(), AsmError> {
        self.emit(Inst::SmstopZa.base())?;
        Ok(())
    }

    /// SMSTOP — disable both streaming SVE mode and ZA.
    pub fn smstop(&mut self) -> Result<(), AsmError> {
        self.emit(Inst::SmstopBoth.base())?;
        Ok(())
    }

    // =========================================================================
    // MARK: ZA management
    // =========================================================================

    /// ZERO { ZA } — zero the entire ZA array.
    ///
    /// Pass `0xFF` to zero all eight S-tile groups simultaneously.
    /// Individual bits select individual ZA tiles (bit 0 = ZA0.S etc.).
    pub fn zero_za(&mut self, tile_mask: u8) -> Result<(), AsmError> {
        self.emit(Inst::ZeroZa.base() | ((tile_mask as u32) << 8))?;
        Ok(())
    }

    // =========================================================================
    // MARK: Outer product helpers
    // =========================================================================

    /// Encode fields common to all SME outer-product instructions:
    ///
    /// ```text
    /// [20:16] Zm   — column Z register (Z0-Z31)
    /// [15]    acc  — 1 = accumulate (MOPA), 0 = subtract (MOPS)
    /// [12:10] Pm   — column predicate (P0-P7)
    /// [9:5]   Zn   — row Z register (Z0-Z31)
    /// [4:2]   Pn   — row predicate (P0-P7)
    /// [1:0]   za   — ZA tile index (width depends on element size)
    /// ```
    #[inline]
    fn sme_op(
        base: u32,
        zm: RegView, // col Z-reg
        pm: u8,      // col predicate 0-7
        zn: RegView, // row Z-reg
        pn: u8,      // row predicate 0-7
        za: u8,      // ZA tile index
        acc: bool,   // true = MOPA, false = MOPS
    ) -> u32 {
        base | ((Self::ri(zm) & 0x1F) << 16)
            | ((acc as u32) << 15)
            | (((pm & 0x7) as u32) << 10)
            | ((Self::ri(zn) & 0x1F) << 5)
            | (((pn & 0x7) as u32) << 2)
            | (za as u32 & 0x3)
    }

    // =========================================================================
    // MARK: FP outer product
    // =========================================================================

    /// FMOPA / FMOPS ZAd.S, Pn/M, Pm/M, Zn.S, Zm.S
    ///
    /// `za_tile`: 0-3 (four 32-bit tiles in ZA).
    /// `acc = true` emits FMOPA (+=), `acc = false` emits FMOPS (-=).
    pub fn fmopa_s(
        &mut self,
        za_tile: u8,
        pn: u8,
        pm: u8,
        zn: RegView,
        zm: RegView,
        acc: bool,
    ) -> Result<(), AsmError> {
        self.emit(Self::sme_op(
            Inst::Fmopa.base(),
            zm,
            pm,
            zn,
            pn,
            za_tile,
            acc,
        ))?;
        Ok(())
    }

    /// FMOPA / FMOPS ZAd.H, Pn/M, Pm/M, Zn.H, Zm.H  (FEAT_SME_F16F16)
    ///
    /// `za_tile`: 0-7 (eight 16-bit tiles).
    pub fn fmopa_h(
        &mut self,
        za_tile: u8,
        pn: u8,
        pm: u8,
        zn: RegView,
        zm: RegView,
        acc: bool,
    ) -> Result<(), AsmError> {
        // H-tiles use 3 bits for ZAd; reuse sme_op but mask [2:0].
        let word = Self::sme_op(Inst::FmopaH.base(), zm, pm, zn, pn, za_tile & 0x7, acc)
            // For H-tiles the extra bit sits at [2] already via the 3-bit za field.
            // Clear top bit of the 2-bit ZAd and put the overflow into [2].
            & !0b11   // clear [1:0] kept by sme_op
            | (za_tile as u32 & 0x7); // write full 3-bit tile index into [2:0]
        self.emit(word)?;
        Ok(())
    }

    // =========================================================================
    // MARK: BF16 outer product
    // =========================================================================

    /// BFMOPA / BFMOPS ZAd.S, Pn/M, Pm/M, Zn.BH, Zm.BH  (FEAT_BF16 + FEAT_SME)
    ///
    /// Accumulates bf16 outer products into the f32 ZA tile.
    /// `za_tile`: 0-3.
    pub fn bfmopa(
        &mut self,
        za_tile: u8,
        pn: u8,
        pm: u8,
        zn: RegView,
        zm: RegView,
        acc: bool,
    ) -> Result<(), AsmError> {
        self.emit(Self::sme_op(
            Inst::Bfmopa.base(),
            zm,
            pm,
            zn,
            pn,
            za_tile,
            acc,
        ))?;
        Ok(())
    }

    // =========================================================================
    // MARK: Integer outer product
    // =========================================================================

    /// SMOPA / SMOPS ZAd.S, Pn/M, Pm/M, Zn.B, Zm.B — signed i8×i8→i32.
    ///
    /// `za_tile`: 0-3.
    pub fn smopa_s(
        &mut self,
        za_tile: u8,
        pn: u8,
        pm: u8,
        zn: RegView,
        zm: RegView,
        acc: bool,
    ) -> Result<(), AsmError> {
        self.emit(Self::sme_op(
            Inst::Smopa.base(),
            zm,
            pm,
            zn,
            pn,
            za_tile,
            acc,
        ))?;
        Ok(())
    }

    /// UMOPA / UMOPS ZAd.S, Pn/M, Pm/M, Zn.B, Zm.B — unsigned u8×u8→u32.
    pub fn umopa_s(
        &mut self,
        za_tile: u8,
        pn: u8,
        pm: u8,
        zn: RegView,
        zm: RegView,
        acc: bool,
    ) -> Result<(), AsmError> {
        self.emit(Self::sme_op(
            Inst::Umopa.base(),
            zm,
            pm,
            zn,
            pn,
            za_tile,
            acc,
        ))?;
        Ok(())
    }

    /// SMOPA / SMOPS ZAd.D, Pn/M, Pm/M, Zn.H, Zm.H — signed i16×i16→i64.
    ///
    /// `za_tile`: 0-1 (two 64-bit tiles). Requires FEAT_SME_I16I64.
    pub fn smopa_d(
        &mut self,
        za_tile: u8,
        pn: u8,
        pm: u8,
        zn: RegView,
        zm: RegView,
        acc: bool,
    ) -> Result<(), AsmError> {
        // D-tiles: za_tile is 1 bit [0]; it sits in [1:0] with [1]=0.
        self.emit(Self::sme_op(
            Inst::Smopa16.base(),
            zm,
            pm,
            zn,
            pn,
            za_tile & 0x1,
            acc,
        ))?;
        Ok(())
    }

    /// UMOPA / UMOPS ZAd.D, Pn/M, Pm/M, Zn.H, Zm.H — unsigned u16×u16→u64.
    pub fn umopa_d(
        &mut self,
        za_tile: u8,
        pn: u8,
        pm: u8,
        zn: RegView,
        zm: RegView,
        acc: bool,
    ) -> Result<(), AsmError> {
        self.emit(Self::sme_op(
            Inst::Umopa16.base(),
            zm,
            pm,
            zn,
            pn,
            za_tile & 0x1,
            acc,
        ))?;
        Ok(())
    }

    // =========================================================================
    // MARK: ZA tile-slice load/store
    // =========================================================================

    /// Encode fields common to all ZA LD1/ST1 instructions:
    ///
    /// ```text
    /// [20:16] Rm   — offset register (scaled by element size by hardware)
    /// [15]    V    — 0 = horizontal slice, 1 = vertical slice
    /// [12:10] Pg   — SVE predicate P0-P7 (active lanes)
    /// [9:5]   Rn   — base address register
    /// [4]     ZAd  — high tile-index bit (for B-tiles)
    /// [3:0]   off4 — slice index within the predicate group (0-15)
    /// ```
    #[inline]
    fn za_mem_op(
        base: u32,
        rm: RegView, // offset reg (scaled by HW)
        v: bool,     // false=horizontal, true=vertical
        pg: u8,      // predicate 0-7
        rn: RegView, // base address reg
        za: u8,      // tile index (element-size-dependent bit width)
        off4: u8,    // within-group slice offset 0-15
    ) -> u32 {
        base | ((Self::ri(rm) & 0x1F) << 16)
            | ((v as u32) << 15)
            | (((pg & 0x7) as u32) << 10)
            | ((Self::ri(rn) & 0x1F) << 5)
            | (((za & 0x1) as u32) << 4)
            | ((off4 & 0xF) as u32)
    }

    /// LD1W { ZAd.H[Ws, #off4] }, Pg/Z, [Rn, Rm, LSL #2]
    ///
    /// Loads one horizontal slice of a 32-bit ZA tile from memory.
    /// `za_tile`: 0-3 (S-tile index, bit [4]).
    /// `off4`: slice index within the 128-bit predicate group (0-3 for S-tiles).
    /// `pg`: predicate register index 0-7.
    pub fn za_ld1w(
        &mut self,
        za_tile: u8,
        off4: u8,
        pg: u8,
        rn: RegView,
        rm: RegView,
        vertical: bool,
    ) -> Result<(), AsmError> {
        self.emit(Self::za_mem_op(
            Inst::ZaLd1W.base(),
            rm,
            vertical,
            pg,
            rn,
            za_tile,
            off4,
        ))?;
        Ok(())
    }

    /// ST1W { ZAd.H[Ws, #off4] }, Pg, [Rn, Rm, LSL #2]
    ///
    /// Stores one horizontal or vertical slice of a 32-bit ZA tile to memory.
    pub fn za_st1w(
        &mut self,
        za_tile: u8,
        off4: u8,
        pg: u8,
        rn: RegView,
        rm: RegView,
        vertical: bool,
    ) -> Result<(), AsmError> {
        self.emit(Self::za_mem_op(
            Inst::ZaSt1W.base(),
            rm,
            vertical,
            pg,
            rn,
            za_tile,
            off4,
        ))?;
        Ok(())
    }

    /// LD1B { ZAd.H[Ws, #off4] }, Pg/Z, [Rn, Rm]  (byte tiles, za_tile 0-15)
    pub fn za_ld1b(
        &mut self,
        za_tile: u8,
        off4: u8,
        pg: u8,
        rn: RegView,
        rm: RegView,
        vertical: bool,
    ) -> Result<(), AsmError> {
        self.emit(Self::za_mem_op(
            Inst::ZaLd1B.base(),
            rm,
            vertical,
            pg,
            rn,
            za_tile,
            off4,
        ))?;
        Ok(())
    }

    /// ST1B { ZAd.H[Ws, #off4] }, Pg, [Rn, Rm]
    pub fn za_st1b(
        &mut self,
        za_tile: u8,
        off4: u8,
        pg: u8,
        rn: RegView,
        rm: RegView,
        vertical: bool,
    ) -> Result<(), AsmError> {
        self.emit(Self::za_mem_op(
            Inst::ZaSt1B.base(),
            rm,
            vertical,
            pg,
            rn,
            za_tile,
            off4,
        ))?;
        Ok(())
    }

    /// LD1H { ZAd.H[Ws, #off4] }, Pg/Z, [Rn, Rm, LSL #1]  (za_tile 0-7)
    pub fn za_ld1h(
        &mut self,
        za_tile: u8,
        off4: u8,
        pg: u8,
        rn: RegView,
        rm: RegView,
        vertical: bool,
    ) -> Result<(), AsmError> {
        self.emit(Self::za_mem_op(
            Inst::ZaLd1H.base(),
            rm,
            vertical,
            pg,
            rn,
            za_tile,
            off4,
        ))?;
        Ok(())
    }

    /// ST1H { ZAd.H[Ws, #off4] }, Pg, [Rn, Rm, LSL #1]
    pub fn za_st1h(
        &mut self,
        za_tile: u8,
        off4: u8,
        pg: u8,
        rn: RegView,
        rm: RegView,
        vertical: bool,
    ) -> Result<(), AsmError> {
        self.emit(Self::za_mem_op(
            Inst::ZaSt1H.base(),
            rm,
            vertical,
            pg,
            rn,
            za_tile,
            off4,
        ))?;
        Ok(())
    }

    /// LD1D { ZAd.H[Ws, #off4] }, Pg/Z, [Rn, Rm, LSL #3]  (za_tile 0-1)
    pub fn za_ld1d(
        &mut self,
        za_tile: u8,
        off4: u8,
        pg: u8,
        rn: RegView,
        rm: RegView,
        vertical: bool,
    ) -> Result<(), AsmError> {
        self.emit(Self::za_mem_op(
            Inst::ZaLd1D.base(),
            rm,
            vertical,
            pg,
            rn,
            za_tile,
            off4,
        ))?;
        Ok(())
    }

    /// ST1D { ZAd.H[Ws, #off4] }, Pg, [Rn, Rm, LSL #3]
    pub fn za_st1d(
        &mut self,
        za_tile: u8,
        off4: u8,
        pg: u8,
        rn: RegView,
        rm: RegView,
        vertical: bool,
    ) -> Result<(), AsmError> {
        self.emit(Self::za_mem_op(
            Inst::ZaSt1D.base(),
            rm,
            vertical,
            pg,
            rn,
            za_tile,
            off4,
        ))?;
        Ok(())
    }

    /// LD1Q { ZAd.H[Ws, #off4] }, Pg/Z, [Rn, Rm, LSL #4]  (one 128-bit tile)
    pub fn za_ld1q(
        &mut self,
        za_tile: u8,
        off4: u8,
        pg: u8,
        rn: RegView,
        rm: RegView,
        vertical: bool,
    ) -> Result<(), AsmError> {
        self.emit(Self::za_mem_op(
            Inst::ZaLd1Q.base(),
            rm,
            vertical,
            pg,
            rn,
            za_tile,
            off4,
        ))?;
        Ok(())
    }

    /// ST1Q { ZAd.H[Ws, #off4] }, Pg, [Rn, Rm, LSL #4]
    pub fn za_st1q(
        &mut self,
        za_tile: u8,
        off4: u8,
        pg: u8,
        rn: RegView,
        rm: RegView,
        vertical: bool,
    ) -> Result<(), AsmError> {
        self.emit(Self::za_mem_op(
            Inst::ZaSt1Q.base(),
            rm,
            vertical,
            pg,
            rn,
            za_tile,
            off4,
        ))?;
        Ok(())
    }

    // -------------------------------------------------------------------------
    // MARK: SVE DUP (immediate)
    //
    // DUP Zd.<T>, #imm8{, LSL #8}
    //
    // Encoding (ARM DDI0487 Ch.7.2.64):
    //   [31:24] = 0x25
    //   [23:22] = sz   (B=00 H=01 S=10 D=11)
    //   [21:17] = 11000
    //   [16]    = sh   (0 = no shift, 1 = LSL #8)
    //   [15:8]  = imm8
    //   [4:0]   = Zd
    // -------------------------------------------------------------------------

    const DUP_IMM_BASE: u32 = 0x2530_0000; // sz=B, sh=0, imm8=0, Zd=0
    const DUP_SZ_B: u32 = 0x0000_0000;
    const DUP_SZ_H: u32 = 0x0040_0000;
    const DUP_SZ_S: u32 = 0x0080_0000;
    const DUP_SZ_D: u32 = 0x00C0_0000;
    const DUP_SH: u32 = 0x0001_0000; // LSL #8 variant

    /// DUP Zd.B, #imm8 — splat a byte value to every B-lane.
    pub(super) fn dup_imm_b(&mut self, zd: RegView, imm8: u8) -> Result<CodePtr, AsmError> {
        self.emit(Self::DUP_IMM_BASE | Self::DUP_SZ_B | ((imm8 as u32) << 8) | Self::ri(zd))
    }

    /// DUP Zd.H, #imm8{, lsl8} — splat to every H-lane.
    pub(super) fn dup_imm_h(
        &mut self,
        zd: RegView,
        imm8: u8,
        lsl8: bool,
    ) -> Result<CodePtr, AsmError> {
        self.emit(
            Self::DUP_IMM_BASE
                | Self::DUP_SZ_H
                | Self::sh(lsl8)
                | ((imm8 as u32) << 8)
                | Self::ri(zd),
        )
    }

    /// DUP Zd.S, #imm8{, lsl8} — splat to every S-lane.
    pub(super) fn dup_imm_s(
        &mut self,
        zd: RegView,
        imm8: u8,
        lsl8: bool,
    ) -> Result<CodePtr, AsmError> {
        self.emit(
            Self::DUP_IMM_BASE
                | Self::DUP_SZ_S
                | Self::sh(lsl8)
                | ((imm8 as u32) << 8)
                | Self::ri(zd),
        )
    }

    /// DUP Zd.D, #imm8{, lsl8} — splat to every D-lane.
    pub(super) fn dup_imm_d(
        &mut self,
        zd: RegView,
        imm8: u8,
        lsl8: bool,
    ) -> Result<CodePtr, AsmError> {
        self.emit(
            Self::DUP_IMM_BASE
                | Self::DUP_SZ_D
                | Self::sh(lsl8)
                | ((imm8 as u32) << 8)
                | Self::ri(zd),
        )
    }

    #[inline(always)]
    fn sh(lsl8: bool) -> u32 {
        if lsl8 { Self::DUP_SH } else { 0 }
    }

    // -------------------------------------------------------------------------
    // MARK: SVE DUP (scalar GPR)
    //
    // DUP Zd.<T>, Xn / Wn — broadcast a GPR value to every lane.
    //
    // Encoding (ARM DDI0487 §C7.2.65):
    //   [31:24] = 0x05
    //   [23:22] = sz   (B=00 H=01 S=10 D=11)
    //   [21:16] = 100000
    //   [15:10] = 000000
    //   [9:5]   = Rn
    //   [4:0]   = Zd
    // -------------------------------------------------------------------------

    const DUP_GPR_BASE: u32 = 0x0520_2000; // sz=B; Rn=0, Zd=0

    /// DUP Zd.S, Wn — broadcast 32-bit GPR to every S-lane.
    pub(super) fn dup_gpr_s(&mut self, zd: RegView, wn: RegView) -> Result<CodePtr, AsmError> {
        self.emit(Self::DUP_GPR_BASE | Self::DUP_SZ_S | Self::gpr_field(wn, 5) | Self::ri(zd))
    }

    /// DUP Zd.D, Xn — broadcast 64-bit GPR to every D-lane.
    pub(super) fn dup_gpr_d(&mut self, zd: RegView, xn: RegView) -> Result<CodePtr, AsmError> {
        self.emit(Self::DUP_GPR_BASE | Self::DUP_SZ_D | Self::gpr_field(xn, 5) | Self::ri(zd))
    }

    // -------------------------------------------------------------------------
    // MARK: PFALSE
    //
    // PFALSE Pd.B — set every predicate bit to 0.
    //
    // Encoding (ARM DDI0487 §C7.2.217):
    //   Fixed: 00100101_01100000_11100000_0000_Pd
    // -------------------------------------------------------------------------

    const PFALSE_BASE: u32 = 0x2560_E000;

    /// PFALSE Pd.B — clear all predicate bits.
    pub(super) fn pfalse(&mut self, pd: RegView) -> Result<CodePtr, AsmError> {
        self.emit(Self::PFALSE_BASE | Self::preg(pd))
    }

    // -------------------------------------------------------------------------
    // MARK: PTRUE
    //
    // PTRUE Pd.<T>, <pattern>
    //
    // Encoding (ARM DDI0487 §C7.2.231):
    //   [31:24] = 0x25
    //   [23:22] = sz
    //   [21:16] = 011000
    //   [15]    = 1          (opcode bit)
    //   [14:10] = pattern    (ALL = 0b11111 = 0x1F)
    //   [9:5]   = 00000
    //   [4:0]   = Pd
    // -------------------------------------------------------------------------

    const PTRUE_BASE: u32 = 0x2518_0000; // sz=B, pattern=0
    // bit[15]=1 and ALL pattern (0x1F << 10 = 0x7C00) combined:
    const PTRUE_ALL: u32 = 0x0000_FC00;

    /// PTRUE Pd.B, ALL — activate every predicate bit at B-granularity.
    pub(super) fn ptrue_b_all(&mut self, pd: RegView) -> Result<CodePtr, AsmError> {
        self.emit(Self::PTRUE_BASE | Self::PTRUE_ALL | Self::preg(pd))
    }

    /// PTRUE Pd.D, ALL — activate every D-lane predicate bit.
    pub(super) fn ptrue_d_all(&mut self, pd: RegView) -> Result<CodePtr, AsmError> {
        self.emit(Self::PTRUE_BASE | Self::DUP_SZ_D | Self::PTRUE_ALL | Self::preg(pd))
    }

    // -------------------------------------------------------------------------
    // MARK: LDR (predicate register)
    //
    // LDR Pd, [Rn{, #imm9, MUL VL}]
    //
    // Encoding (ARM DDI0487 §C7.2.120):
    //   [31:24] = 0x85
    //   [23:22] = 10
    //   [21:13] = imm9       (byte offset = imm9 * 2)
    //   [12:10] = 010
    //   [9:5]   = Rn
    //   [4:0]   = Pd
    // -------------------------------------------------------------------------

    const LDR_PRED_BASE: u32 = 0x8580_0800; // imm9=0, Rn=0, Pd=0

    /// LDR Pd, [Rn] — load a predicate register from address Rn.
    pub(super) fn ldr_pred(&mut self, pd: RegView, rn: RegView) -> Result<CodePtr, AsmError> {
        self.emit(Self::LDR_PRED_BASE | Self::gpr_field(rn, 5) | Self::preg(pd))
    }

    /// LDR Pd, [Rn, #imm9*2] — load with a scaled 9-bit signed offset.
    ///
    /// Byte offset = `imm9 * 2`. Valid range: -256..=255.
    pub(super) fn ldr_pred_off(
        &mut self,
        pd: RegView,
        rn: RegView,
        imm9: i16,
    ) -> Result<CodePtr, AsmError> {
        debug_assert!(
            (-256..=255).contains(&imm9),
            "ldr_pred_off: imm9 {imm9} out of range"
        );
        self.emit(
            Self::LDR_PRED_BASE
                | (((imm9 as u32) & 0x1FF) << 13)
                | Self::gpr_field(rn, 5)
                | Self::preg(pd),
        )
    }

    // -------------------------------------------------------------------------
    // MARK: STR helpers for the predicate spill sequence
    //
    // STR Xt, [Rn, #-16]!  — pre-index, allocates 16 bytes
    // STR Xt, [Rn, #imm12*8] — unsigned offset
    // -------------------------------------------------------------------------

    /// STR Xt, [Rn, #-16]! — pre-index store that allocates 16 bytes.
    ///
    /// Encoding: §C7.2.315  0xF81F_0C00 | (Rn<<5) | Rt
    pub(super) fn str_pre_m16(&mut self, rt: RegView, rn: RegView) -> Result<CodePtr, AsmError> {
        self.emit(0xF81F_0C00 | Self::gpr_field(rn, 5) | Self::gpr_field(rt, 0))
    }

    /// STR Xt, [Rn, #imm12*8] — unsigned-offset 64-bit store.
    ///
    /// Byte offset = `imm12 * 8`. Valid range: 0..=4095.
    ///
    /// Encoding: §C7.2.313  0xF900_0000 | (imm12<<10) | (Rn<<5) | Rt
    pub(super) fn str_gpr_off(
        &mut self,
        rt: RegView,
        rn: RegView,
        imm12: u16,
    ) -> Result<CodePtr, AsmError> {
        debug_assert!(imm12 <= 4095, "str_gpr_off: imm12 {imm12} out of range");
        self.emit(
            0xF900_0000 | ((imm12 as u32) << 10) | Self::gpr_field(rn, 5) | Self::gpr_field(rt, 0),
        )
    }

    // -------------------------------------------------------------------------
    // MARK: ADD SP, SP, #imm12
    //
    // Encoding (ARM DDI0487 §C7.2.4, 64-bit immediate, sh=0):
    //   [31:23] = 100100010, [22] = 0, [21:10] = imm12, [9:5] = Rn, [4:0] = Rd
    // -------------------------------------------------------------------------

    /// ADD SP, SP, #imm12 — restore the stack pointer by `imm12` bytes.
    ///
    /// Valid range: 0..=4095.
    pub(super) fn add_sp_imm(&mut self, imm12: u16) -> Result<CodePtr, AsmError> {
        debug_assert!(imm12 <= 4095, "add_sp_imm: imm12 {imm12} out of range");
        const SP: u32 = 31;
        self.emit(0x9100_0000 | ((imm12 as u32) << 10) | (SP << 5) | SP)
    }

    // -------------------------------------------------------------------------
    // MARK: Shared field helpers
    // -------------------------------------------------------------------------

    /// Encode a GPR register index at the given bit position.
    #[inline(always)]
    fn gpr_field(r: RegView, shift: u32) -> u32 {
        (r.reg.index as u32 & 0x1F) << shift
    }

    /// Encode a P-register index in bits [3:0].
    #[inline(always)]
    fn preg(pd: RegView) -> u32 {
        pd.reg.index as u32 & 0xF
    }

    // =========================================================================
    // MARK: Predicate spill sequence (arbitrary 128-bit mask)
    //
    // Materialises an arbitrary predicate mask by spilling through a 16-byte
    // stack scratch area.  7 encodings emitted total.
    //
    // Layout after str_pre_m16 (SP decremented by 16):
    //   [SP+0]  → lo  (low 64 bits of the predicate mask)
    //   [SP+8]  → hi  (high 64 bits)
    //
    // Sequence:
    //   mov_const_gpr X16, hi     ; load hi bits
    //   STR X16, [SP, #-16]!      ; allocate 16 bytes; hi lands at new [SP+0]
    //   STR X16, [SP, #8]         ; copy hi to [SP+8] (its final slot)
    //   mov_const_gpr X16, lo     ; load lo bits
    //   STR X16, [SP, #0]         ; lo to [SP+0]
    //   LDR Pd, [SP]              ; load predicate
    //   ADD SP, SP, #16           ; restore stack
    //
    // Preconditions (caller's responsibility):
    //   • SP is 16-byte aligned.
    //   • Not in streaming mode (LDR Pd uses VL, not SVL).
    // =========================================================================

    pub(super) fn pred_spill_const(
        &mut self,
        pd: RegView,
        lo: u64,
        hi: u64,
    ) -> Result<CodePtr, AsmError> {
        let x16 = super::regs::X16;
        let sp = super::regs::SP;
        self.mov_const_gpr(x16, hi as i64)?; // load hi
        self.str_pre_m16(x16, sp)?; // STR X16, [SP, #-16]! → hi at [SP]
        self.str_gpr_off(x16, sp, 1)?; // STR X16, [SP, #8]    → hi to slot 1
        self.mov_const_gpr(x16, lo as i64)?; // load lo
        self.str_gpr_off(x16, sp, 0)?; // STR X16, [SP, #0]    → lo to slot 0
        self.ldr_pred(pd, sp)?; // LDR Pd, [SP]
        self.add_sp_imm(16) // ADD SP, SP, #16
    }

    // =========================================================================
    // MARK: ScalableVec arm  (replaces `todo!()` in mov_const)
    // =========================================================================

    /// Materialise `imm` into Z register `zd`, splatting to all D-lanes.
    pub(super) fn mov_const_z(&mut self, zd: RegView, imm: i128) -> Result<CodePtr, AsmError> {
        if imm == 0 {
            return self.dup_imm_b(zd, 0);
        }
        if (-128..=127).contains(&imm) {
            return self.dup_imm_d(zd, imm as i8 as u8, false);
        }
        if imm % 256 == 0 && (-128..=127).contains(&(imm >> 8)) {
            return self.dup_imm_d(zd, (imm >> 8) as i8 as u8, true);
        }
        // General: broadcast via X16. Reject values that can't be
        // represented as a uniform 64-bit per-lane splat.
        let sign_ext = if imm < 0 { -1i128 } else { 0i128 };
        if imm >> 64 != sign_ext {
            return Err(AsmError::ConstantTooWide {
                dst: zd,
                value: imm,
            });
        }
        let x16 = super::regs::X16;
        self.mov_const_gpr(x16, imm as i64)?;
        self.dup_gpr_d(zd, x16)
    }

    // =========================================================================
    // MARK: Predicate arm  (replaces `todo!()` in mov_const)
    // =========================================================================

    /// Materialise `imm` as a predicate mask into P register `pd`.
    pub(super) fn mov_const_p(&mut self, pd: RegView, imm: i128) -> Result<CodePtr, AsmError> {
        match imm {
            0 => self.pfalse(pd),
            -1 => self.ptrue_b_all(pd),
            _ => self.pred_spill_const(pd, imm as u64, ((imm as u128) >> 64) as u64),
        }
    }
}
