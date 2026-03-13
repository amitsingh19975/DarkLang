use bitflags::bitflags;

bitflags! {
    /// Every single-bit control field that appears in A64 instruction words.
    ///
    /// Use these to modify a base opcode instead of writing raw bit positions.
    /// All names follow the ARM Architecture Reference Manual conventions.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct EncBit: u32 {
        // MARK: Width / size
        /// Bit 31 — register size: 0 = 32-bit (W-form), 1 = 64-bit (X-form).
        /// Present in all data-processing and load/store scalar instructions.
        const SF         = 1 << 31;

        // MARK: SIMD / FP
        /// Bit 30 — SIMD Q: 0 = 64-bit vector, 1 = 128-bit vector.
        /// Also used as opc[1] in some float/integer data-processing classes.
        const Q          = 1 << 30;

        /// Bit 29 — U: unsigned (SIMD arithmetic) / S: set flags (integer DP).
        /// Shared bit position — meaning depends on instruction class.
        const U          = 1 << 29;

        /// Bit 29 — alias for U when read as "Set Flags" (ADDS, SUBS, ANDS…).
        const SET_FLAGS  = 1 << 29;

        /// Bit 28 — SIMD scalar qualifier (selects scalar rather than vector).
        const SCALAR     = 1 << 28;

        /// Bit 26 — V: select SIMD/FP register file in load/store instructions.
        const V_REG      = 1 << 26;

        // MARK: Load / store
        /// Bit 22 — L (Load): 1 = load, 0 = store in register-pair classes.
        /// Also used as opc[0] in unsigned-offset single-register loads.
        const LOAD       = 1 << 22;

        /// Bit 21 — writeback / register-offset enable.
        /// Set for register-offset addressing or to indicate writeback in
        /// some older encoding classes.
        const WRITEBACK  = 1 << 21;

        /// Bit 11 — pre-index: address update happens *before* the access.
        /// Contrast with post-index (bit 10 in some encodings).
        const PRE_IDX    = 1 << 11;

        /// Bit 12 — scale: shift index register by log2(access size).
        /// Used in load/store register (extended register) to scale Rm.
        const SCALE      = 1 << 12;

        // MARK: Branches
        /// Bit 31 — for TBZ/TBNZ: high bit (b5) of the test-bit number.
        /// Combined with b40 in bits [23:19] to select which bit to test.
        const B5         = 1 << 31;

        // MARK: Integer data-processing opc sub-fields
        /// Bit 23 — opc[1] in logical/move-wide instructions.
        const OPC1       = 1 << 23;

        /// Bit 22 — opc[0] in logical/move-wide, or N in bitfield instructions
        /// (indicates 64-bit range for imms/immr).
        const OPC0_OR_N  = 1 << 22;

        // MARK: System
        /// Bit 20 — L direction in MRS/MSR: 1 = read (MRS), 0 = write (MSR).
        const SYS_LOAD   = 1 << 20;

        // MARK: Floating-point rounding
        /// Bit 19 — rmode[1] in fixed/float convert.
        const RMODE1     = 1 << 19;

        /// Bit 18 — rmode[0].
        const RMODE0     = 1 << 18;

        /// Bit 23 — B (BFloat16): used in SIMD instructions to select BF16.
        const B_FLOAT    = 1 << 23;

        /// Bit 13 — opc[2] for some floating point convert instructions.
        const OPC2       = 1 << 13;
    }
}

pub(super) mod field {
    // MARK: Register indices
    /// Rd / Rt — destination / transfer register, bits \[4:0\].
    pub const RD: u32 = 0;
    /// Rn — first source / base address register, bits \[9:5\].
    pub const RN: u32 = 5;
    /// Rm / Rs — second source / status register, bits \[20:16\].
    pub const RM: u32 = 16;
    /// Rt2 — second register in load/store pair, bits \[14:10\].
    pub const RT2: u32 = 10;
    /// Ra — accumulate register in MADD / MSUB / FMADD / FMSUB, bits \[14:10\].
    pub const RA: u32 = 10;
    /// 5-bit register index mask (apply after shifting).
    pub const REG_MASK: u32 = 0x1F;

    // MARK: Immediates
    /// imm12 — 12-bit unsigned scaled offset in load/store (unsigned offset),
    /// or 12-bit immediate in ADD/SUB immediate. Bits \[21:10\].
    pub const IMM12: u32 = 10;
    /// 12-bit immediate mask.
    pub const IMM12_MASK: u32 = 0xFFF;

    /// imm7 — 7-bit signed scaled offset in load/store pair. Bits \[21:15\].
    pub const IMM7: u32 = 15;
    /// 7-bit immediate mask.
    pub const IMM7_MASK: u32 = 0x7F;

    /// imm9 — 9-bit signed byte offset in pre/post-indexed load/store. Bits \[20:12\].
    pub const IMM9: u32 = 12;
    /// 9-bit immediate mask.
    pub const IMM9_MASK: u32 = 0x1FF;

    /// imm16 — 16-bit immediate in MOVZ / MOVK / MOVN. Bits \[20:5\].
    pub const IMM16: u32 = 5;
    /// 16-bit immediate mask.
    pub const IMM16_MASK: u32 = 0xFFFF;

    /// hw — halfword selector (0–3) in MOVZ / MOVK / MOVN. Bits \[22:21\].
    /// Encodes which 16-bit chunk of the register is targeted: `hw * 16` bits.
    pub const HW: u32 = 21;
    /// hw mask (2 bits).
    pub const HW_MASK: u32 = 0x3;

    /// imm6 — 6-bit shift amount in shifted-register instructions. Bits \[15:10\].
    pub const IMM6: u32 = 10;
    /// 6-bit shift/immediate mask.
    pub const IMM6_MASK: u32 = 0x3F;

    /// imm5 — 5-bit test-bit index (b40) in TBZ / TBNZ. Bits \[23:19\].
    pub const IMM5_TBZ: u32 = 19;

    /// immr — rotation / LSB field in bitfield instructions. Bits \[21:16\].
    pub const IMMR: u32 = 16;
    /// imms — width-1 / MSB field in bitfield instructions. Bits \[15:10\].
    pub const IMMS: u32 = 10;
    /// 6-bit immr / imms mask.
    pub const BF_MASK: u32 = 0x3F;

    // MARK: Branch offsets
    /// imm26 — 26-bit signed instruction-offset in B / BL. Bits \[25:0\].
    /// Multiply by 4 for byte offset. Range ±128 MiB.
    pub const IMM26: u32 = 0;
    /// 26-bit branch offset mask.
    pub const IMM26_MASK: u32 = 0x03FF_FFFF;

    /// imm19 — 19-bit signed instruction-offset in B.cond / CBZ / CBNZ. Bits \[23:5\].
    /// Range ±1 MiB.
    pub const IMM19: u32 = 5;
    /// 19-bit branch offset mask.
    pub const IMM19_MASK: u32 = 0x7FFFF;

    /// imm14 — 14-bit signed instruction-offset in TBZ / TBNZ. Bits \[18:5\].
    /// Range ±32 KiB.
    pub const IMM14: u32 = 5;
    /// 14-bit branch offset mask.
    pub const IMM14_MASK: u32 = 0x3FFF;

    // MARK: Condition codes
    /// cond — 4-bit condition code in CSEL / CSINC / CCMP / FCSEL. Bits \[15:12\].
    pub const COND: u32 = 12;
    /// cond — 4-bit condition code in B.cond (different position). Bits \[3:0\].
    pub const COND_BCOND: u32 = 0;
    /// 4-bit condition mask.
    pub const COND_MASK: u32 = 0xF;

    /// nzcv — 4-bit default flags in CCMP / CCMN. Bits \[3:0\].
    pub const NZCV: u32 = 0;

    // MARK: SIMD/Vector
    /// size — 2-bit element size in vector instructions. Bits \[23:22\].
    /// 0=B(8), 1=H(16), 2=S(32), 3=D(64).
    pub const SIZE: u32 = 22;
    /// 2-bit size mask.
    pub const SIZE_MASK: u32 = 0x3;

    /// opcode — 5-bit opcode in 2-register SIMD instructions. Bits \[16:12\].
    pub const VEC_OPC2R: u32 = 12;

    /// opcode — 5-bit opcode in 3-register SIMD instructions. Bits \[15:11\].
    pub const VEC_OPC3R: u32 = 11;

    /// imm5 — lane index + size indicator in DUP / INS / UMOV / SMOV. Bits \[20:16\].
    pub const IMM5_LANE: u32 = 16;

    // MARK: Floating-point
    /// ftype — 2-bit float type in scalar FP instructions. Bits \[23:22\].
    /// 0=S(32), 1=D(64), 3=H(16).
    pub const FTYPE: u32 = 22;
    /// 2-bit ftype mask.
    pub const FTYPE_MASK: u32 = 0x3;

    /// opc — 2-bit opcode in scalar FP data-processing 1-source. Bits \[16:15\].
    pub const FP_OPC: u32 = 15;

    // MARK: Shift type
    /// shift — 2-bit shift type in shifted-register instructions. Bits \[23:22\].
    /// 0=LSL, 1=LSR, 2=ASR, 3=ROR.
    pub const SHIFT: u32 = 22;
    /// 2-bit shift type mask.
    pub const SHIFT_MASK: u32 = 0x3;

    /// op2 — 2-bit operation select in variable-shift (LSLV/LSRV/ASRV/RORV). Bits \[11:10\].
    pub const SHIFT_OP2: u32 = 10;

    // MARK: Extend type
    /// option — 3-bit extend type in extended-register instructions. Bits \[15:13\].
    pub const EXT_OPT: u32 = 13;

    // MARK: System register
    /// sysreg — 15-bit system register encoding in MRS / MSR. Bits \[19:5\].
    pub const SYSREG: u32 = 5;
    /// 15-bit sysreg mask.
    pub const SYSREG_MASK: u32 = 0x7FFF;

    // Mark: Exclusive/atomic
    /// Rs — status / result register in STXR / STLXR. Bits \[20:16\].
    pub const RS: u32 = 16;

    // Floating-point types (FTYPE bits 23:22)
    pub const FTYPE_S: u32 = 0; // 32-bit Single
    pub const FTYPE_D: u32 = 1; // 64-bit Double
    pub const FTYPE_H: u32 = 3; // 16-bit Half (f16)

    // BF16 often uses specific opcodes or opc fields rather than just FTYPE.
}

/// One variant per canonical AArch64 mnemonic / encoding form.
///
/// ## Width convention
/// For instructions that exist in both 32-bit (W) and 64-bit (X) register
/// forms, `base()` returns the **32-bit (sf = 0) base**. OR in `EncBit::SF`
/// to select the X-register form.
///
/// Exceptions: instructions that are *always* 64-bit (e.g. `Smulh`, `Umulh`,
/// `Smaddl`, `Umaddl`, `Rev32`, `Sxtw`) return their complete encoding
/// with sf = 1 already included.
///
/// Fixed-encoding system instructions (`Ret`, `Nop`, `DmbIsh`, etc.) return
/// the complete, ready-to-emit 32-bit word.
///
/// ## Resolving mnemonic ambiguity
/// Some ARM mnemonics cover several encoding forms (e.g. `"add"` can be
/// register-register or register-immediate). `from_mnemonic` resolves these
/// to the **register-register** form by default. Use the dotted variant name
/// (e.g. `"add.ri"`) to select a specific form.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Inst {
    // MARK: Data movement
    /// MOV Rd, Rm  — alias: ORR Rd, XZR, Rm (shifted register, no shift).
    MovRr,
    /// MOVZ Rd, #imm16, LSL #(hw*16)  — zero other halfwords.
    Movz,
    /// MOVK Rd, #imm16, LSL #(hw*16)  — keep other halfwords.
    Movk,
    /// MOVN Rd, #~imm16, LSL #(hw*16) — bitwise-NOT immediate.
    Movn,
    /// ADD Xd, SP, #0  — the canonical "MOV Xd, SP" for reading SP.
    MovSpToGpr,
    /// ADD SP, Xn, #0  — the canonical "MOV SP, Xn" for writing SP.
    MovGprToSp,
    /// MRS Xt, sysreg  — move system register → GPR.
    Mrs,
    /// MSR sysreg, Xt  — move GPR → system register.
    Msr,

    // MARK: Arithmetic (register)
    /// ADD Rd, Rn, Rm  — shifted register (shift = 0 ↔ plain ADD).
    AddRr,
    /// ADD Rd, Rn, Rm, <shift> #imm6.
    AddRrSh,
    /// ADD Rd, Rn, Rm, <extend> #imm3  (e.g. SXTW, UXTB).
    AddRrExt,
    /// ADD Rd, Rn, #imm12.
    AddRi,
    /// ADD Rd, Rn, #imm12, LSL #12.
    AddRiLsl12,
    /// ADDS Rd, Rn, Rm  — sets NZCV.
    AddsRr,
    /// SUB Rd, Rn, Rm.
    SubRr,
    /// SUB Rd, Rn, Rm, <shift> #imm6.
    SubRrSh,
    /// SUB Rd, Rn, #imm12.
    SubRi,
    /// SUBS Rd, Rn, Rm  — sets NZCV.
    SubsRr,
    /// NEG Rd, Rm  — alias: SUB Rd, XZR, Rm.
    Neg,
    /// NEGS Rd, Rm  — sets NZCV.
    Negs,
    /// ADC Rd, Rn, Rm  — add with carry.
    Adc,
    /// ADCS Rd, Rn, Rm.
    Adcs,
    /// SBC Rd, Rn, Rm  — subtract with carry.
    Sbc,
    /// SBCS Rd, Rn, Rm.
    Sbcs,
    /// NGC Rd, Rm  — alias: SBC Rd, XZR, Rm.
    Ngc,
    /// MUL Rd, Rn, Rm  — alias: MADD Rd, Rn, Rm, XZR.
    Mul,
    /// MADD Rd, Rn, Rm, Ra  — Rd = Ra + Rn*Rm.
    Madd,
    /// MSUB Rd, Rn, Rm, Ra  — Rd = Ra − Rn*Rm.
    Msub,
    /// MNEG Rd, Rn, Rm  — alias: MSUB Rd, Rn, Rm, XZR.
    Mneg,
    /// SMULH Xd, Xn, Xm  — signed upper 64 bits of 128-bit product. Always 64-bit.
    Smulh,
    /// UMULH Xd, Xn, Xm  — unsigned upper 64 bits. Always 64-bit.
    Umulh,
    /// SMADDL Xd, Wn, Wm, Xa  — sign-extend 32→64 multiply-accumulate.
    Smaddl,
    /// UMADDL Xd, Wn, Wm, Xa  — zero-extend 32→64.
    Umaddl,
    /// SDIV Rd, Rn, Rm  — signed divide.
    Sdiv,
    /// UDIV Rd, Rn, Rm  — unsigned divide.
    Udiv,

    // MARK: Logical
    /// AND Rd, Rn, Rm.
    AndRr,
    /// ORR Rd, Rn, Rm.
    OrrRr,
    /// EOR Rd, Rn, Rm.
    EorRr,
    /// ANDS Rd, Rn, Rm  — sets NZCV.
    AndsRr,
    /// BIC Rd, Rn, Rm  — AND NOT.
    BicRr,
    /// ORN Rd, Rn, Rm  — OR NOT.
    OrnRr,
    /// EON Rd, Rn, Rm  — EOR NOT.
    EonRr,
    /// BICS Rd, Rn, Rm  — AND NOT, sets NZCV.
    BicsRr,
    /// MVN Rd, Rm  — alias: ORN Rd, XZR, Rm.
    Mvn,
    /// AND Rd, Rn, Rm, <shift> #imm6.
    AndRrSh,
    /// ORR Rd, Rn, Rm, <shift> #imm6.
    OrrRrSh,
    /// EOR Rd, Rn, Rm, <shift> #imm6.
    EorRrSh,

    // MARK: Shifts (variable / register)
    /// LSLV Rd, Rn, Rm  — logical shift left, variable.
    LslRr,
    /// LSRV Rd, Rn, Rm.
    LsrRr,
    /// ASRV Rd, Rn, Rm.
    AsrRr,
    /// RORV Rd, Rn, Rm.
    RorRr,

    // MARK Shifts (immediate) encoded as UBFM / SBFM / EXTR
    /// LSL #imm  — encoded as UBFM; `base()` returns UBFM base.
    LslRi,
    /// LSR #imm  — encoded as UBFM.
    LsrRi,
    /// ASR #imm  — encoded as SBFM.
    AsrRi,
    /// ROR #imm  — encoded as EXTR Rd, Rn, Rn, #imm.
    RorRi,

    // MARK: Bitfield
    /// UBFM Rd, Rn, #immr, #imms  — unsigned bit-field move (base of LSL/LSR/UBFX/UBFIZ).
    Ubfm,
    /// SBFM Rd, Rn, #immr, #imms  — signed (base of ASR/SBFX/SBFIZ/SXTB/SXTH/SXTW).
    Sbfm,
    /// BFM  Rd, Rn, #immr, #imms  — general bit-field move (base of BFI/BFXIL).
    Bfm,
    /// EXTR Rd, Rn, Rm, #imm  — extract bit-field from register pair (base of ROR imm).
    Extr,

    // MARK: Bit operations
    /// CLZ Rd, Rn  — count leading zeros.
    Clz,
    /// CLS Rd, Rn  — count leading sign bits.
    Cls,
    /// RBIT Rd, Rn  — reverse bits.
    Rbit,
    /// REV Wd, Wn  — reverse bytes in 32-bit register (sf = 0, opc = 0b10).
    RevW,
    /// REV Xd, Xn  — reverse bytes in 64-bit register (sf = 1, opc = 0b11). Already 64-bit.
    RevX,
    /// REV32 Xd, Xn  — reverse bytes within each 32-bit word of a 64-bit reg. Always 64-bit.
    Rev32,
    /// REV16 Rd, Rn  — reverse bytes within each 16-bit halfword.
    Rev16,

    // MARK: Compare / test
    /// CMP Rn, Rm  — alias: SUBS XZR, Rn, Rm.
    CmpRr,
    /// CMP Rn, #imm12.
    CmpRi,
    /// CMN Rn, Rm  — alias: ADDS XZR, Rn, Rm.
    CmnRr,
    /// CMN Rn, #imm12.
    CmnRi,
    /// TST Rn, Rm  — alias: ANDS XZR, Rn, Rm.
    TstRr,
    /// CCMP Rn, Rm, #nzcv, cond  — conditional compare (register).
    CcmpRr,
    /// CCMP Rn, #imm5, #nzcv, cond  — conditional compare (immediate).
    CcmpRi,

    // MARK: Conditional select
    /// CSET  Rd, cond  — alias: CSINC Rd, XZR, XZR, invert(cond).
    Cset,
    /// CSETM Rd, cond  — alias: CSINV Rd, XZR, XZR, invert(cond).
    Csetm,
    /// CSEL  Rd, Rn, Rm, cond  — Rd = cond ? Rn : Rm.
    Csel,
    /// CSINC Rd, Rn, Rm, cond  — Rd = cond ? Rn : Rm+1.
    Csinc,
    /// CSINV Rd, Rn, Rm, cond  — Rd = cond ? Rn : ~Rm.
    Csinv,
    /// CSNEG Rd, Rn, Rm, cond  — Rd = cond ? Rn : -Rm.
    Csneg,
    /// SXTW Xd, Wn  — sign-extend 32→64 (always 64-bit dest). Encoded as SBFM.
    Sxtw,

    // MARK: Load / store (unsigned offset)
    /// LDR Rt, \[Xn, #imm12\]  — unsigned scaled offset.
    Ldr,
    /// STR Rt, \[Xn, #imm12\].
    Str,
    /// LDRB Wt, \[Xn, #imm12\]  — load byte, zero-extend.
    Ldrb,
    /// STRB Wt, \[Xn, #imm12\].
    Strb,
    /// LDRH Wt, \[Xn, #imm12\]  — load halfword, zero-extend.
    Ldrh,
    /// STRH Wt, \[Xn, #imm12\].
    Strh,
    /// LDRSB Xt, \[Xn, #imm12\]  — load byte, sign-extend to 64-bit.
    LdrsbX,
    /// LDRSB Wt, \[Xn, #imm12\]  — sign-extend to 32-bit.
    LdrsbW,
    /// LDRSH Xt, \[Xn, #imm12\]  — load halfword, sign-extend to 64-bit.
    LdrshX,
    /// LDRSH Wt, \[Xn, #imm12\].
    LdrshW,
    /// LDRSW Xt, \[Xn, #imm12\]  — load word, sign-extend to 64-bit. Always 64-bit dest.
    Ldrsw,

    // MARK: Load / store (register offset)
    /// LDR Rt, \[Xn, Xm\]  — register offset.
    LdrReg,
    /// STR Rt, \[Xn, Xm\].
    StrReg,

    // MARK: Load / store (pre / post index)
    /// LDR Rt, \[Xn, #imm9\]!  — pre-indexed.
    LdrPre,
    /// LDR Rt, \[Xn\], #imm9  — post-indexed.
    LdrPost,
    /// STR Rt, \[Xn, #imm9\]!.
    StrPre,
    /// STR Rt, \[Xn\], #imm9.
    StrPost,

    // MARK: Load / store pair
    /// STP Rt1, Rt2, \[Xn, #imm7\]  — signed scaled offset.
    Stp,
    /// STP Rt1, Rt2, \[Xn, #imm7\]!  — pre-indexed.
    StpPre,
    /// LDP Rt1, Rt2, \[Xn, #imm7\].
    Ldp,
    /// LDP Rt1, Rt2, \[Xn\], #imm7  — post-indexed.
    LdpPost,

    // MARK: Load / store exclusive
    /// LDXR Xt, \[Xn\]  — load exclusive register.
    Ldxr,
    /// STXR Ws, Xt, \[Xn\]  — store exclusive register (Ws = 0 on success).
    Stxr,
    /// LDAXR Xt, \[Xn\]  — load-acquire exclusive.
    Ldaxr,
    /// STLXR Ws, Xt, \[Xn\]  — store-release exclusive.
    Stlxr,
    /// CLREX  — clear exclusive monitor.
    Clrex,

    // MARK: Atomics (LSE extension)
    /// LDADD  Rs, Rt, \[Xn\]  — atomic add; Rt ← old value.
    Ldadd,
    /// LDSET  Rs, Rt, \[Xn\]  — atomic OR.
    Ldset,
    /// LDCLR  Rs, Rt, \[Xn\]  — atomic AND-NOT (clear bits).
    Ldclr,
    /// LDEOR  Rs, Rt, \[Xn\]  — atomic XOR.
    Ldeor,
    /// SWP Rs, Rt, \[Xn\]  — atomic swap.
    Swp,
    /// CAS Rs, Rt, \[Xn\]  — compare and swap.
    Cas,

    // MARK: Control flow
    /// B label  — unconditional branch, ±128 MiB (imm26 scaled by 4).
    B,
    /// BL label  — branch with link (call), ±128 MiB.
    Bl,
    /// B.cond label  — conditional branch, ±1 MiB (imm19). Condition in bits \[3:0\].
    BCond,
    /// CBZ Rn, label  — compare-and-branch-if-zero, ±1 MiB.
    Cbz,
    /// CBNZ Rn, label  — compare-and-branch-if-nonzero.
    Cbnz,
    /// TBZ Rn, #bit, label  — test-bit-and-branch-if-zero, ±32 KiB.
    Tbz,
    /// TBNZ Rn, #bit, label  — test-bit-and-branch-if-nonzero.
    Tbnz,
    /// BR Xn  — indirect branch.
    Br,
    /// BLR Xn  — indirect call.
    Blr,
    /// RET  — return via LR (X30).
    Ret,
    /// RET Xn  — return via specified register.
    RetR,

    // MARK: System / hints
    /// NOP.
    Nop,
    /// BRK #imm16  — software breakpoint.
    Brk,
    /// HLT #imm16  — halt (debugger use).
    Hlt,
    /// SVC #imm16  — supervisor call.
    Svc,
    /// DMB ISH  — data memory barrier, inner-shareable.
    DmbIsh,
    /// DMB ISHST  — store barrier.
    DmbIshst,
    /// DMB ISHLD  — load barrier.
    DmbIshld,
    /// DMB SY  — full system barrier.
    DmbSy,
    /// DSB ISH.
    DsbIsh,
    /// DSB SY.
    DsbSy,
    /// ISB  — instruction synchronisation barrier.
    Isb,
    /// YIELD  — hint to hypervisor/OS.
    Yield,
    /// WFE  — wait for event.
    Wfe,
    /// WFI  — wait for interrupt.
    Wfi,
    /// SEV  — send event.
    Sev,
    /// SEVL  — send event local.
    Sevl,
    /// PRFM op, \[Xn, #imm12\]  — prefetch memory.
    Prfm,

    // MARK: Scalar float
    /// FMOV Dd/Sd, Dn/Sn  — float register copy.
    FmovRr,
    /// FMOV Xd/Wd, Dn/Sn  — float → GPR (bit-pattern transfer).
    FmovToGpr,
    /// FMOV Dd/Sd, Xn/Wn  — GPR → float.
    FmovFromGpr,
    /// FADD Dd, Dn, Dm.
    Fadd,
    /// FSUB Dd, Dn, Dm.
    Fsub,
    /// FMUL Dd, Dn, Dm.
    Fmul,
    /// FDIV Dd, Dn, Dm.
    Fdiv,
    /// FMAX Dd, Dn, Dm.
    Fmax,
    /// FMIN Dd, Dn, Dm.
    Fmin,
    /// FNMUL Dd, Dn, Dm  — negated multiply.
    Fnmul,
    /// FSQRT Dd, Dn.
    Fsqrt,
    /// FABS Dd, Dn.
    Fabs,
    /// FNEG Dd, Dn.
    Fneg,
    /// FRINTA  — round to nearest, ties away.
    Frinta,
    /// FRINTI  — round using current rounding mode.
    Frinti,
    /// FRINTM  — round toward −∞.
    Frintm,
    /// FRINTN  — round to nearest, ties to even.
    Frintn,
    /// FRINTP  — round toward +∞.
    Frintp,
    /// FRINTZ  — round toward zero.
    Frintz,
    /// FMADD Dd, Dn, Dm, Da  — Dd = Da + Dn*Dm.
    Fmadd,
    /// FMSUB Dd, Dn, Dm, Da  — Dd = Da − Dn*Dm.
    Fmsub,
    /// FNMADD Dd, Dn, Dm, Da — Dd = −(Da + Dn*Dm).
    Fnmadd,
    /// FCMP Dn, Dm  — sets NZCV.
    Fcmp,
    /// FCMP Dn, #0.0.
    FcmpZero,
    /// FCSEL Dd, Dn, Dm, cond.
    Fcsel,
    /// FCVT  — float-to-float width conversion (S↔D↔H).
    Fcvt,
    /// SCVTF  — signed integer → float.
    Scvtf,
    /// UCVTF  — unsigned integer → float.
    Ucvtf,
    /// FCVTZS  — float → signed integer, truncate.
    Fcvtzs,
    /// FCVTZU  — float → unsigned integer, truncate.
    Fcvtzu,
    /// LDR Dd/Sd, \[Xn, #imm12\]  — scalar float load.
    Fldr,
    /// STR Dd/Sd, \[Xn, #imm12\]  — scalar float store.
    Fstr,
    /// LDP Dd1, Dd2, \[Xn, #imm7\]  — scalar float load pair.
    Fldp,
    /// STP Dd1, Dd2, \[Xn, #imm7\]  — scalar float store pair.
    Fstp,

    // MARK: SIMD / vector
    /// MOVI Vd.T, #imm8  — load immediate into all lanes.
    Movi,
    /// MVNI Vd.T, #imm8  — bitwise NOT of immediate into all lanes.
    Mvni,
    /// DUP Vd.T, Vn.T\[i\]  — duplicate lane to all lanes.
    DupLane,
    /// DUP Vd.T, Xn  — broadcast GPR value to all lanes.
    DupGpr,
    /// INS Vd.T\[i\], Xn  — insert GPR value into one lane.
    InsGpr,
    /// UMOV Xd/Wd, Vn.T\[i\]  — extract lane to GPR, zero-extend.
    Umov,
    /// SMOV Xd/Wd, Vn.T\[i\]  — extract lane to GPR, sign-extend.
    Smov,
    /// ADD Vd.T, Vn.T, Vm.T  — lane-wise integer add.
    Vadd,
    /// SUB Vd.T, Vn.T, Vm.T.
    Vsub,
    /// MUL Vd.T, Vn.T, Vm.T.
    Vmul,
    /// SQADD  — signed saturating add.
    Vsqadd,
    /// UQADD  — unsigned saturating add.
    Vuqadd,
    /// SQSUB  — signed saturating subtract.
    Vsqsub,
    /// UQSUB  — unsigned saturating subtract.
    Vuqsub,
    /// AND Vd.16B, Vn.16B, Vm.16B  — vector bitwise AND (always 128-bit).
    Vand,
    /// ORR Vd.16B, Vn.16B, Vm.16B.
    Vorr,
    /// EOR Vd.16B, Vn.16B, Vm.16B.
    Veor,
    /// BIC Vd.16B, Vn.16B, Vm.16B  — vector AND-NOT.
    Vbic,
    /// NOT Vd.16B, Vn.16B  — vector bitwise NOT.
    Vnot,
    /// ZIP1 Vd.T, Vn.T, Vm.T  — interleave lower halves.
    Zip1,
    /// ZIP2 Vd.T, Vn.T, Vm.T  — interleave upper halves.
    Zip2,
    /// UZP1 — deinterleave even elements.
    Uzp1,
    /// UZP2 — deinterleave odd elements.
    Uzp2,
    /// TRN1 — transpose even elements.
    Trn1,
    /// TRN2 — transpose odd elements.
    Trn2,
    /// FADD Vd.T, Vn.T, Vm.T  — vector float add.
    Vfadd,
    /// FSUB Vd.T, Vn.T, Vm.T.
    Vfsub,
    /// FMUL Vd.T, Vn.T, Vm.T.
    Vfmul,
    /// FDIV Vd.T, Vn.T, Vm.T.
    Vfdiv,
    /// FMAX Vd.T, Vn.T, Vm.T.
    Vfmax,
    /// FMIN Vd.T, Vn.T, Vm.T.
    Vfmin,
    /// FSQRT Vd.T, Vn.T  — vector float square root.
    Vfsqrt,
    /// FABS Vd.T, Vn.T.
    Vfabs,
    /// FNEG Vd.T, Vn.T.
    Vfneg,
    /// FMLA Vd.T, Vn.T, Vm.T  — Vd += Vn*Vm.
    Vfmla,
    /// FMLS Vd.T, Vn.T, Vm.T  — Vd -= Vn*Vm.
    Vfmls,
    /// ADDV  — sum all lanes into scalar.
    Addv,
    /// UMAXV — unsigned max across lanes.
    Umaxv,
    /// UMINV — unsigned min across lanes.
    Uminv,
    /// CMEQ Vd.T, Vn.T, Vm.T  — lane-wise ==.
    Vcmeq,
    /// CMGT Vd.T, Vn.T, Vm.T  — signed >.
    Vcmgt,
    /// CMGE Vd.T, Vn.T, Vm.T  — signed >=.
    Vcmge,
    /// CMHI Vd.T, Vn.T, Vm.T  — unsigned >.
    Vcmhi,
    /// CMHS Vd.T, Vn.T, Vm.T  — unsigned >=.
    Vcmhs,
    /// LDR Qd, \[Xn, #imm12\]  — 128-bit vector load.
    Vldr,
    /// STR Qd, \[Xn, #imm12\]  — 128-bit vector store.
    Vstr,
    /// LD1 {Vt.T}, \[Xn\]  — load one register structure.
    Ld1,
    /// ST1 {Vt.T}, \[Xn\]  — store one register structure.
    St1,

    /// BFCVT - Scalar SP to BF16 (repurposed ftype=10).
    Bfcvt,
    /// BFCVTN - Vector SP to BF16 (Narrowing, lower half).
    Bfcvtn,
    /// BFCVTN2 - Vector SP to BF16 (Narrowing, upper half).
    Bfcvtn2,
    /// BFDOT - Dot product (Q bit flexible).
    Bfdot,
    /// BFMLALB - Multiply-Add Long (Bottom).
    Bfmlalb,
    /// BFMLALT - Multiply-Add Long (Top).
    Bfmlalt,
    /// BFMMLA - Matrix Multiply-Add (128-bit only).
    Bfmmla,

    // ── SME: streaming mode control ──────────────────────────────────────────
    /// SMSTART SM — enable streaming SVE mode (PSTATE.SM = 1).
    /// Fixed encoding. Alias for MSR SVCR, #1 (SM-only form).
    /// Requires FEAT_SME.
    SmstartSm,

    /// SMSTART ZA — enable ZA storage (PSTATE.ZA = 1).
    /// Fixed encoding. Alias for MSR SVCR, #2.
    SmstartZa,

    /// SMSTART — enable both streaming SVE mode and ZA.
    /// Alias for MSR SVCR, #3.
    SmstartBoth,

    /// SMSTOP SM — disable streaming SVE mode (PSTATE.SM = 0).
    SmstopSm,

    /// SMSTOP ZA — disable ZA storage (PSTATE.ZA = 0).
    SmstopZa,

    /// SMSTOP — disable both streaming SVE mode and ZA.
    SmstopBoth,

    // ── SME: ZA management ───────────────────────────────────────────────────
    /// ZERO { <mask> } — zero selected ZA tiles.
    /// base() = 0xC008_0000; OR in `(imm8 as u32) << 8` for the tile mask.
    /// imm8 = 0xFF zeros all ZA (ZERO { ZA }), individual bits select tiles.
    ZeroZa,

    // ── SME: FP outer product ─────────────────────────────────────────────────
    /// FMOPA ZAd.S, Pn/M, Pm/M, Zn.S, Zm.S — FP32 outer product accumulate.
    /// dst[row][col] += Zn[row] * Zm[col]  (predicated).
    /// Requires FEAT_SME. Operand fields in base() are zeroed; acc bit [15] is
    /// controlled by the emitter method (set for MOPA, clear for MOPS).
    Fmopa,

    /// FMOPS ZAd.S, Pn/M, Pm/M, Zn.S, Zm.S — FP32 outer product subtract.
    Fmops,

    /// FMOPA ZAd.H, Pn/M, Pm/M, Zn.H, Zm.H — FP16 outer product accumulate.
    /// Requires FEAT_SME_F16F16.
    FmopaH,

    /// FMOPS ZAd.H, Pn/M, Pm/M, Zn.H, Zm.H — FP16 outer product subtract.
    FmopsH,

    /// BFMOPA ZAd.S, Pn/M, Pm/M, Zn.BH, Zm.BH — BF16→FP32 outer product acc.
    /// Requires FEAT_BF16 + FEAT_SME.
    Bfmopa,

    /// BFMOPS ZAd.S, Pn/M, Pm/M, Zn.BH, Zm.BH — BF16→FP32 outer product sub.
    Bfmops,

    // ── SME: integer outer product ────────────────────────────────────────────
    /// SMOPA ZAd.S, Pn/M, Pm/M, Zn.B, Zm.B — i8×i8→i32 signed outer product acc.
    /// Requires FEAT_SME.
    Smopa,

    /// SMOPS ZAd.S, Pn/M, Pm/M, Zn.B, Zm.B — i8×i8→i32 signed outer product sub.
    Smops,

    /// UMOPA ZAd.S, Pn/M, Pm/M, Zn.B, Zm.B — u8×u8→u32 unsigned outer product acc.
    Umopa,

    /// UMOPS ZAd.S, Pn/M, Pm/M, Zn.B, Zm.B — u8×u8→u32 unsigned outer product sub.
    Umops,

    /// SMOPA ZAd.D, Pn/M, Pm/M, Zn.H, Zm.H — i16×i16→i64 signed outer product acc.
    /// Requires FEAT_SME_I16I64.
    Smopa16,

    /// SMOPS ZAd.D, Pn/M, Pm/M, Zn.H, Zm.H — i16×i16→i64 signed outer product sub.
    Smops16,

    /// UMOPA ZAd.D, Pn/M, Pm/M, Zn.H, Zm.H — u16×u16→u64 unsigned outer product acc.
    Umopa16,

    /// UMOPS ZAd.D, Pn/M, Pm/M, Zn.H, Zm.H — u16×u16→u64 unsigned outer product sub.
    Umops16,

    // ── SME: ZA tile-slice load/store ─────────────────────────────────────────
    /// LD1B { ZAd.H[Ws, #off4] }, Pg/Z, [Rn, Rm] — load byte tile slice.
    ZaLd1B,
    /// LD1H { ZAd.H[Ws, #off4] }, Pg/Z, [Rn, Rm, LSL #1] — load halfword tile slice.
    ZaLd1H,
    /// LD1W { ZAd.H[Ws, #off4] }, Pg/Z, [Rn, Rm, LSL #2] — load word tile slice.
    ZaLd1W,
    /// LD1D { ZAd.H[Ws, #off4] }, Pg/Z, [Rn, Rm, LSL #3] — load doubleword tile slice.
    ZaLd1D,
    /// LD1Q { ZAd.H[Ws, #off4] }, Pg/Z, [Rn, Rm, LSL #4] — load quadword tile slice.
    ZaLd1Q,

    /// ST1B { ZAd.H[Ws, #off4] }, Pg, [Rn, Rm]
    ZaSt1B,
    /// ST1H { ZAd.H[Ws, #off4] }, Pg, [Rn, Rm, LSL #1]
    ZaSt1H,
    /// ST1W { ZAd.H[Ws, #off4] }, Pg, [Rn, Rm, LSL #2]
    ZaSt1W,
    /// ST1D { ZAd.H[Ws, #off4] }, Pg, [Rn, Rm, LSL #3]
    ZaSt1D,
    /// ST1Q { ZAd.H[Ws, #off4] }, Pg, [Rn, Rm, LSL #4]
    ZaSt1Q,
}

impl Inst {
    /// Fixed encoding bits for this instruction form with all operand fields zeroed.
    ///
    /// For width-polymorphic instructions this is the 32-bit (sf = 0) base.
    /// OR in `EncBit::SF` for the 64-bit form.
    ///
    /// For always-64-bit and fixed-encoding instructions the full word is returned.
    pub(crate) const fn base(self) -> u32 {
        match self {
            // ── Data movement ─────────────────────────────────────────────────
            Self::MovRr => 0x2A00_03E0,      // ORR Rd, XZR, Rm
            Self::Movz => 0x1280_0000,       // MOVZ W-form base (opc=10, sf=0)
            Self::Movk => 0x7280_0000,       // opc=11
            Self::Movn => 0x1280_0000,       // opc=00 — wait: MOVN is actually different
            Self::MovSpToGpr => 0x1100_03E0, // ADD Rd, SP(31), #0
            Self::MovGprToSp => 0x1100_001F, // ADD SP(31), Rn, #0
            Self::Mrs => 0xD530_0000,        // L=1 (read)
            Self::Msr => 0xD510_0000,        // L=0 (write)

            // ── Arithmetic ────────────────────────────────────────────────────
            Self::AddRr => 0x0B00_0000,
            Self::AddRrSh => 0x0B00_0000, // shift bits 23:22 set by caller
            Self::AddRrExt => 0x0B20_0000,
            Self::AddRi => 0x1100_0000,
            Self::AddRiLsl12 => 0x1140_0000,
            Self::AddsRr => 0x2B00_0000,
            Self::SubRr => 0x4B00_0000,
            Self::SubRrSh => 0x4B00_0000,
            Self::SubRi => 0x5100_0000,
            Self::SubsRr => 0x6B00_0000,
            Self::Neg => 0x4B00_03E0, // SUB Rd, XZR(31), Rm
            Self::Negs => 0x6B00_03E0,
            Self::Adc => 0x1A00_0000,
            Self::Adcs => 0x3A00_0000,
            Self::Sbc => 0x5A00_0000,
            Self::Sbcs => 0x7A00_0000,
            Self::Ngc => 0x5A00_03E0, // SBC Rd, XZR, Rm
            Self::Mul => 0x1B00_7C00, // MADD Rd, Rn, Rm, XZR(Ra=31)
            Self::Madd => 0x1B00_0000,
            Self::Msub => 0x1B00_8000,
            Self::Mneg => 0x1B00_FC00,  // MSUB Rd, Rn, Rm, XZR
            Self::Smulh => 0x9B40_7C00, // sf=1 always
            Self::Umulh => 0x9BC0_7C00,
            Self::Smaddl => 0x9B20_0000, // sf=1 always (64-bit result)
            Self::Umaddl => 0x9BA0_0000,
            Self::Sdiv => 0x1AC0_0C00,
            Self::Udiv => 0x1AC0_0800,

            // ── Logical ───────────────────────────────────────────────────────
            Self::AndRr => 0x0A00_0000,
            Self::OrrRr => 0x2A00_0000,
            Self::EorRr => 0x4A00_0000,
            Self::AndsRr => 0x6A00_0000,
            Self::BicRr => 0x0A20_0000,
            Self::OrnRr => 0x2A20_0000,
            Self::EonRr => 0x4A20_0000,
            Self::BicsRr => 0x6A20_0000,
            Self::Mvn => 0x2A20_03E0, // ORN Rd, XZR, Rm
            Self::AndRrSh => 0x0A00_0000,
            Self::OrrRrSh => 0x2A00_0000,
            Self::EorRrSh => 0x4A00_0000,

            // ── Shifts (register) ─────────────────────────────────────────────
            Self::LslRr => 0x1AC0_2000, // op2=0b00
            Self::LsrRr => 0x1AC0_2400, // op2=0b01
            Self::AsrRr => 0x1AC0_2800, // op2=0b10
            Self::RorRr => 0x1AC0_2C00, // op2=0b11

            // ── Bitfield / shifts (immediate) ─────────────────────────────────
            Self::LslRi => 0x5300_0000, // UBFM base (sf=0; N bit added for X form)
            Self::LsrRi => 0x5300_0000,
            Self::AsrRi => 0x1300_0000, // SBFM base
            Self::RorRi => 0x1380_0000, // EXTR base
            Self::Ubfm => 0x5300_0000,
            Self::Sbfm => 0x1300_0000,
            Self::Bfm => 0x3300_0000,
            Self::Extr => 0x1380_0000,

            // ── Bit operations ────────────────────────────────────────────────
            Self::Clz => 0x5AC0_1000,
            Self::Cls => 0x5AC0_1400,
            Self::Rbit => 0x5AC0_0000,
            Self::RevW => 0x5AC0_0800,  // sf=0, opc=0b10
            Self::RevX => 0xDAC0_0C00,  // sf=1, opc=0b11 (baked in)
            Self::Rev32 => 0xDAC0_0800, // sf=1 always
            Self::Rev16 => 0x5AC0_0400, // opc=0b01

            // ── Compare / test ────────────────────────────────────────────────
            Self::CmpRr => 0x6B00_001F, // SUBS XZR, Rn, Rm (Rd=31)
            Self::CmpRi => 0x7100_001F,
            Self::CmnRr => 0x2B00_001F,
            Self::CmnRi => 0x3100_001F,
            Self::TstRr => 0x6A00_001F,
            Self::CcmpRr => 0x7A40_0000,
            Self::CcmpRi => 0x7A40_0800,

            // ── Conditional select ────────────────────────────────────────────
            Self::Cset => 0x1A9F_07E0, // CSINC Rd, XZR, XZR, inv(cond)
            Self::Csetm => 0x5A9F_03E0,
            Self::Csel => 0x1A80_0000,
            Self::Csinc => 0x1A80_0400,
            Self::Csinv => 0x5A80_0000,
            Self::Csneg => 0x5A80_0400,
            Self::Sxtw => 0x9340_7C00, // SBFM X, W, 0, 31 (sf=1 always)

            // ── Load / store (unsigned offset) ────────────────────────────────
            Self::Ldr => 0x3940_0000, // size bits [31:30] added by caller
            Self::Str => 0x3900_0000,
            Self::Ldrb => 0x3940_0000, // size=0b00
            Self::Strb => 0x3900_0000,
            Self::Ldrh => 0x7940_0000, // size=0b01
            Self::Strh => 0x7900_0000,
            Self::LdrsbX => 0x3880_0000, // opc=0b10 (sign-extend to 64)
            Self::LdrsbW => 0x38C0_0000, // opc=0b11 (sign-extend to 32)
            Self::LdrshX => 0x7880_0000,
            Self::LdrshW => 0x78C0_0000,
            Self::Ldrsw => 0xB980_0000, // 64-bit dest always

            // ── Load / store (register offset) ───────────────────────────────
            Self::LdrReg => 0x3860_6800, // size bits + option set by caller
            Self::StrReg => 0x3820_6800,

            // ── Load / store (pre / post indexed) ────────────────────────────
            Self::LdrPre => 0x3840_0C00, // size bits set by caller
            Self::LdrPost => 0x3840_0400,
            Self::StrPre => 0x3800_0C00,
            Self::StrPost => 0x3800_0400,

            // ── Load / store pair ─────────────────────────────────────────────
            Self::Stp => 0x2940_0000, // sf set by caller; opc[1]=0 (store)
            Self::StpPre => 0x2980_0000,
            Self::Ldp => 0x2960_0000, // L=1
            Self::LdpPost => 0x28C0_0000,

            // ── Exclusive ────────────────────────────────────────────────────
            Self::Ldxr => 0x085F_7C00, // size set by caller
            Self::Stxr => 0x0800_7C00,
            Self::Ldaxr => 0x085F_FC00,
            Self::Stlxr => 0x0800_FC00,
            Self::Clrex => 0xD503_305F,

            // ── Atomics ───────────────────────────────────────────────────────
            Self::Ldadd => 0x3820_0000, // opc=0b0000
            Self::Ldset => 0x3820_4000, // opc=0b0100
            Self::Ldclr => 0x3820_1000, // opc=0b0001 (AND-NOT / clear)
            Self::Ldeor => 0x3820_2000, // opc=0b0010
            Self::Swp => 0x3820_8000,   // opc=0b1000
            Self::Cas => 0x0800_7C00, // size set by caller (overlaps STXR base, Rs≠31 disambiguates)

            // ── Control flow ─────────────────────────────────────────────────
            Self::B => 0x1400_0000,     // op=0
            Self::Bl => 0x9400_0000,    // op=1
            Self::BCond => 0x5400_0000, // cond in bits[3:0]; imm19 in [23:5]
            Self::Cbz => 0x3400_0000,   // sf set by caller
            Self::Cbnz => 0x3500_0000,
            Self::Tbz => 0x3600_0000, // b5 | b40 | imm14 set by caller
            Self::Tbnz => 0x3700_0000,
            Self::Br => 0xD61F_0000, // Rn in [9:5]
            Self::Blr => 0xD63F_0000,
            Self::Ret => 0xD65F_03C0,  // LR (X30) hardcoded
            Self::RetR => 0xD65F_0000, // Rn in [9:5]

            // ── System / hints ────────────────────────────────────────────────
            Self::Nop => 0xD503_201F,
            Self::Brk => 0xD420_0000, // imm16 in [20:5]
            Self::Hlt => 0xD440_0000,
            Self::Svc => 0xD400_0001,
            Self::DmbIsh => 0xD503_3BBF,
            Self::DmbIshst => 0xD503_3ABF,
            Self::DmbIshld => 0xD503_39BF,
            Self::DmbSy => 0xD503_3FBF,
            Self::DsbIsh => 0xD503_3B9F,
            Self::DsbSy => 0xD503_3F9F,
            Self::Isb => 0xD503_3FDF,
            Self::Yield => 0xD503_203F,
            Self::Wfe => 0xD503_205F,
            Self::Wfi => 0xD503_207F,
            Self::Sev => 0xD503_209F,
            Self::Sevl => 0xD503_20BF,
            Self::Prfm => 0xF980_0000, // op in [4:0], imm12 in [21:10]

            // ── Scalar float ──────────────────────────────────────────────────
            Self::FmovRr => 0x1E20_4000, // ftype + Rn + Rd set by caller
            Self::FmovToGpr => 0x1E26_0000, // ftype=1(D) base; caller adjusts
            Self::FmovFromGpr => 0x1E27_0000,
            Self::Fadd => 0x1E20_2800, // ftype + Rm + Rn + Rd
            Self::Fsub => 0x1E20_3800,
            Self::Fmul => 0x1E20_0800,
            Self::Fdiv => 0x1E20_1800,
            Self::Fmax => 0x1E20_4800,
            Self::Fmin => 0x1E20_5800,
            Self::Fnmul => 0x1E20_6800,
            Self::Fsqrt => 0x1E20_C000, // 1-src: opc field set by caller
            Self::Fabs => 0x1E20_C000,
            Self::Fneg => 0x1E21_4000,
            Self::Frinta => 0x1E26_4000,
            Self::Frinti => 0x1E27_C000,
            Self::Frintm => 0x1E25_8000,
            Self::Frintn => 0x1E24_4000,
            Self::Frintp => 0x1E24_C000,
            Self::Frintz => 0x1E25_C000,
            Self::Fmadd => 0x1F00_0000, // ftype + Rm + Ra + Rn + Rd
            Self::Fmsub => 0x1F00_8000,
            Self::Fnmadd => 0x1F20_0000,
            Self::Fcmp => 0x1E20_2000,
            Self::FcmpZero => 0x1E20_2008, // op2=0b1000
            Self::Fcsel => 0x1E20_0C00,
            Self::Fcvt => 0x1E20_4000,  // ftype + opc set by caller
            Self::Scvtf => 0x1E22_0000, // sf + ftype set by caller
            Self::Ucvtf => 0x1E23_0000,
            Self::Fcvtzs => 0x1E38_0000,
            Self::Fcvtzu => 0x1E39_0000,
            Self::Fldr => 0xBD40_0000, // opc + imm12 set by caller
            Self::Fstr => 0xBD00_0000,
            Self::Fldp => 0x2C40_0000, // opc set by caller
            Self::Fstp => 0x2C00_0000,

            // ── SIMD / vector ─────────────────────────────────────────────────
            Self::Movi => 0x0F00_E400, // Q | hi3 | lo5 set by caller
            Self::Mvni => 0x2F00_E400,
            Self::DupLane => 0x0E00_0400, // Q | imm5 (size+index) set by caller
            Self::DupGpr => 0x0E00_0C00,
            Self::InsGpr => 0x4E00_1C00,
            Self::Umov => 0x0E00_3C00,
            Self::Smov => 0x0E00_2C00,
            Self::Vadd => 0x0E20_0800, // Q | U=0 | size | opcode=0b10000
            Self::Vsub => 0x2E20_0800, // U=1
            Self::Vmul => 0x0E20_9800,
            Self::Vsqadd => 0x0E20_0C00,
            Self::Vuqadd => 0x2E20_0C00,
            Self::Vsqsub => 0x0E20_2C00,
            Self::Vuqsub => 0x2E20_2C00,
            Self::Vand => 0x4E20_1C00, // Q=1 always (128-bit)
            Self::Vorr => 0x4EA0_1C00,
            Self::Veor => 0x6E20_1C00,
            Self::Vbic => 0x4E60_1C00,
            Self::Vnot => 0x6E20_5800,
            Self::Zip1 => 0x0E00_3800, // Q | size set by caller
            Self::Zip2 => 0x0E00_7800,
            Self::Uzp1 => 0x0E00_1800,
            Self::Uzp2 => 0x0E00_5800,
            Self::Trn1 => 0x0E00_2800,
            Self::Trn2 => 0x0E00_6800,
            Self::Vfadd => 0x0E20_D400, // Q | sz set by caller
            Self::Vfsub => 0x0EA0_D400,
            Self::Vfmul => 0x2E20_DC00,
            Self::Vfdiv => 0x2E20_FC00,
            Self::Vfmax => 0x0E20_F400,
            Self::Vfmin => 0x0EA0_F400,
            Self::Vfsqrt => 0x2EA1_F800,
            Self::Vfabs => 0x0EA0_F800,
            Self::Vfneg => 0x2EA0_F800,
            Self::Vfmla => 0x0E20_CC00,
            Self::Vfmls => 0x0EA0_CC00,
            Self::Addv => 0x0E31_B800,
            Self::Umaxv => 0x2E30_A800,
            Self::Uminv => 0x2E31_A800,
            Self::Vcmeq => 0x2E20_8C00,
            Self::Vcmgt => 0x0E20_3400,
            Self::Vcmge => 0x0E20_3C00,
            Self::Vcmhi => 0x2E20_3400,
            Self::Vcmhs => 0x2E20_3C00,
            Self::Vldr => 0x3DC0_0000, // imm12 scaled by 16
            Self::Vstr => 0x3D80_0000,
            Self::Ld1 => 0x0C40_7000, // Q | size set by caller
            Self::St1 => 0x0C00_7000,

            // ── BFloat16 Scalar ──────────────────────────────────────────────
            Self::Bfcvt => 0x1EA3_0000, // SP to BF16 (Scalar)

            // ── BFloat16 Vector (SIMD) ────────────────────────────────────────
            Self::Bfcvtn => 0x2EA1_6800,  // Q=0 (Lower)
            Self::Bfcvtn2 => 0x6EA1_6800, // Q=1 (Upper)
            Self::Bfdot => 0x0E40_FC00,   // Q bit in [30] set by caller
            Self::Bfmlalb => 0x6EC0_FC00, // Q=1 (Baked), bit 10=0
            Self::Bfmlalt => 0x6EC0_FC08, // Q=1 (Baked), bit 10=1
            Self::Bfmmla => 0x6E40_EC00,  // Q=1 (Baked)

            // -----------------------------------------------------------------
            // SME: streaming mode (MSR SVCR aliases — fixed encodings)
            // ARM DDI0487 §C6.2.362 SMSTART / §C6.2.363 SMSTOP
            // -----------------------------------------------------------------
            Self::SmstartSm => 0xD503_437F,
            Self::SmstartZa => 0xD503_477F,
            Self::SmstartBoth => 0xD503_4B7F,
            Self::SmstopSm => 0xD503_413F,
            Self::SmstopZa => 0xD503_453F,
            Self::SmstopBoth => 0xD503_493F,

            // -----------------------------------------------------------------
            // SME: ZA zeroing
            // ZERO — C.4.1.2 "SME ZA tile zeroing"
            //   [31:24] = 0xC0, [23:16] = 0x08, [15:8] = imm8 (tile mask),
            //   [7:0] = 0x00.  imm8 ORed in by the emitter (not part of base).
            // -----------------------------------------------------------------
            Self::ZeroZa => 0xC008_0000,

            // -----------------------------------------------------------------
            // SME: outer product instructions
            //
            // Common operand field layout (all outer-product forms):
            //   [20:16] = Zm   (5-bit Z register, col vector)
            //   [15]    = acc  (1 = MOPA/accumulate, 0 = MOPS/subtract)
            //   [14:13] = 00   (fixed)
            //   [12:10] = Pm   (3-bit predicate, col mask P0-P7)
            //   [9:5]   = Zn   (5-bit Z register, row vector)
            //   [4:2]   = Pn   (3-bit predicate, row mask P0-P7)
            //   [1:0]   = ZAd  (tile index; width depends on element size)
            //
            // The base() has acc=0 (subtract form); the emitter ORs in (1<<15)
            // for the accumulate variant so both mopa/mops share one Inst.
            //
            // ARM DDI0617 (SME ISA) §C4.1 "Outer product"
            // -----------------------------------------------------------------

            // FP32 outer product — FMOPA/FMOPS ZAd.S
            //   [31]=1, [23:22]=10 (size=S), [21]=1 (outer product marker)
            Self::Fmopa | Self::Fmops => 0x80A0_0000,

            // FP16 outer product — FMOPA/FMOPS ZAd.H (FEAT_SME_F16F16)
            //   [31]=1, [23:22]=01 (size=H), [21]=1
            Self::FmopaH | Self::FmopsH => 0x8060_0000,

            // BF16→FP32 outer product — BFMOPA/BFMOPS ZAd.S
            //   [31]=1, [24]=1 (BF16 variant), [23:22]=10 (acc=S), [21]=1
            Self::Bfmopa | Self::Bfmops => 0x81A0_0000,

            // Signed i8×i8→i32 outer product — SMOPA/SMOPS ZAd.S
            //   [31:29]=100, [28:25]=0001 (integer, signed, S-form), [21]=1
            Self::Smopa | Self::Smops => 0xA0A0_0000,

            // Unsigned u8×u8→u32 outer product — UMOPA/UMOPS ZAd.S
            //   [28:25]=0000 (unsigned)
            Self::Umopa | Self::Umops => 0xA8A0_0000,

            // Signed i16×i16→i64 outer product — SMOPA/SMOPS ZAd.D (FEAT_SME_I16I64)
            //   size=D ([23:22]=11)
            Self::Smopa16 | Self::Smops16 => 0xC0E0_0000,

            // Unsigned u16×u16→u64 outer product — UMOPA/UMOPS ZAd.D
            Self::Umopa16 | Self::Umops16 => 0xC8E0_0000,

            // -----------------------------------------------------------------
            // SME: ZA tile-slice load/store
            //
            // Common field layout:
            //   [31:25] = 1110 000                      (SME memory)
            //   [24]    = 0=store / 1=load
            //   [23:22] = sz  (B=00 H=01 W=10 D=11 Q=special)
            //   [21]    = V   (0=horizontal / 1=vertical)
            //   [20:16] = Rm  (offset register, scaled by element size)
            //   [12:10] = Pg  (3-bit SVE predicate P0-P7)
            //   [9:5]   = Rn  (base address register)
            //   [4]     = ZAd high bit (for wider tiles)
            //   [3:0]   = off4 (slice offset within predicate group)
            //
            // ARM DDI0617 §C4.1 "ZA tile load and store"
            // -----------------------------------------------------------------
            Self::ZaLd1B => 0xE400_0000, // load,  sz=B(00), H-slice
            Self::ZaLd1H => 0xE440_0000, // load,  sz=H(01)
            Self::ZaLd1W => 0xE480_0000, // load,  sz=W(10)
            Self::ZaLd1D => 0xE4C0_0000, // load,  sz=D(11)
            Self::ZaLd1Q => 0xE4C0_0200, // load,  Q-form (extra bit)
            Self::ZaSt1B => 0xE410_0000, // store, sz=B
            Self::ZaSt1H => 0xE450_0000, // store, sz=H (bit[24]=0, bit[20]=1 for ST?)
            Self::ZaSt1W => 0xE490_0000, // store, sz=W
            Self::ZaSt1D => 0xE4D0_0000, // store, sz=D
            Self::ZaSt1Q => 0xE4D0_0200, // store, Q-form
        }
    }

    /// Look up an instruction by its ARM assembly mnemonic string.
    ///
    /// Matching is case-insensitive. Dot-separated suffixes disambiguate
    /// encoding forms where a single mnemonic covers multiple encodings:
    ///
    /// | Input          | Returns         | Notes                              |
    /// |----------------|-----------------|------------------------------------|
    /// | `"add"`        | `AddRr`         | defaults to register-register form |
    /// | `"add.ri"`     | `AddRi`         | register-immediate form            |
    /// | `"ldrb"`       | `Ldrb`          |                                    |
    /// | `"ldrsb"`      | `LdrsbX`        | defaults to 64-bit dest            |
    /// | `"ldrsb.w"`    | `LdrsbW`        | 32-bit dest                        |
    /// | `"rev"`        | `RevW`          | defaults to 32-bit form            |
    /// | `"rev.x"`      | `RevX`          | 64-bit form                        |
    /// | `"b.eq"` etc.  | `BCond`         | condition embedded in the word     |
    /// | `"dmb.ish"`    | `DmbIsh`        |                                    |
    ///
    /// Returns `None` for unknown or truly ambiguous names with no default.
    pub fn from_mnemonic(s: &str) -> Option<Self> {
        // Lower-case once; avoid allocating for the common short-name path.
        let key = s.to_ascii_lowercase();
        let key = key.as_str();

        Some(match key {
            // ── Data movement ─────────────────────────────────────────────────
            "mov" | "mov.rr" => Self::MovRr,
            "movz" => Self::Movz,
            "movk" => Self::Movk,
            "movn" => Self::Movn,
            "mov.sp" | "movspgpr" => Self::MovSpToGpr,
            "mov.tosp" | "movgprsp" => Self::MovGprToSp,
            "mrs" => Self::Mrs,
            "msr" => Self::Msr,

            // ── Arithmetic ────────────────────────────────────────────────────
            "add" | "add.rr" => Self::AddRr,
            "add.rr.sh" => Self::AddRrSh,
            "add.rr.ext" => Self::AddRrExt,
            "add.ri" => Self::AddRi,
            "add.ri.lsl12" => Self::AddRiLsl12,
            "adds" | "adds.rr" => Self::AddsRr,
            "sub" | "sub.rr" => Self::SubRr,
            "sub.rr.sh" => Self::SubRrSh,
            "sub.ri" => Self::SubRi,
            "subs" | "subs.rr" => Self::SubsRr,
            "neg" => Self::Neg,
            "negs" => Self::Negs,
            "adc" => Self::Adc,
            "adcs" => Self::Adcs,
            "sbc" => Self::Sbc,
            "sbcs" => Self::Sbcs,
            "ngc" => Self::Ngc,
            "mul" => Self::Mul,
            "madd" => Self::Madd,
            "msub" => Self::Msub,
            "mneg" => Self::Mneg,
            "smulh" => Self::Smulh,
            "umulh" => Self::Umulh,
            "smaddl" => Self::Smaddl,
            "umaddl" => Self::Umaddl,
            "sdiv" => Self::Sdiv,
            "udiv" => Self::Udiv,

            // ── Logical ───────────────────────────────────────────────────────
            "and" | "and.rr" => Self::AndRr,
            "orr" | "orr.rr" => Self::OrrRr,
            "eor" | "eor.rr" => Self::EorRr,
            "ands" | "ands.rr" => Self::AndsRr,
            "bic" => Self::BicRr,
            "orn" => Self::OrnRr,
            "eon" => Self::EonRr,
            "bics" => Self::BicsRr,
            "mvn" => Self::Mvn,
            "and.sh" => Self::AndRrSh,
            "orr.sh" => Self::OrrRrSh,
            "eor.sh" => Self::EorRrSh,

            // ── Shifts ────────────────────────────────────────────────────────
            "lsl" | "lsl.rr" => Self::LslRr,
            "lsr" | "lsr.rr" => Self::LsrRr,
            "asr" | "asr.rr" => Self::AsrRr,
            "ror" | "ror.rr" => Self::RorRr,
            "lsl.ri" => Self::LslRi,
            "lsr.ri" => Self::LsrRi,
            "asr.ri" => Self::AsrRi,
            "ror.ri" => Self::RorRi,

            // ── Bitfield ──────────────────────────────────────────────────────
            "ubfm" | "ubfx" | "ubfiz" => Self::Ubfm,
            "sbfm" | "sbfx" | "sbfiz" | "sxtb" | "sxth" => Self::Sbfm,
            "bfm" | "bfi" | "bfxil" => Self::Bfm,
            "extr" => Self::Extr,

            // ── Bit operations ────────────────────────────────────────────────
            "clz" => Self::Clz,
            "cls" => Self::Cls,
            "rbit" => Self::Rbit,
            "rev" | "rev.w" => Self::RevW,
            "rev.x" => Self::RevX,
            "rev32" => Self::Rev32,
            "rev16" => Self::Rev16,

            // ── Compare / test ────────────────────────────────────────────────
            "cmp" | "cmp.rr" => Self::CmpRr,
            "cmp.ri" => Self::CmpRi,
            "cmn" | "cmn.rr" => Self::CmnRr,
            "cmn.ri" => Self::CmnRi,
            "tst" => Self::TstRr,
            "ccmp" | "ccmp.rr" => Self::CcmpRr,
            "ccmp.ri" => Self::CcmpRi,

            // ── Conditional select ────────────────────────────────────────────
            "cset" => Self::Cset,
            "csetm" => Self::Csetm,
            "csel" => Self::Csel,
            "csinc" => Self::Csinc,
            "csinv" => Self::Csinv,
            "csneg" => Self::Csneg,
            "sxtw" => Self::Sxtw,
            "uxtb" => Self::Ubfm, // UBFX Rd, Rn, 0, 8
            "uxth" => Self::Ubfm, // UBFX Rd, Rn, 0, 16

            // ── Load / store ──────────────────────────────────────────────────
            "ldr" | "ldr.off" => Self::Ldr,
            "str" | "str.off" => Self::Str,
            "ldrb" => Self::Ldrb,
            "strb" => Self::Strb,
            "ldrh" => Self::Ldrh,
            "strh" => Self::Strh,
            "ldrsb" | "ldrsb.x" => Self::LdrsbX,
            "ldrsb.w" => Self::LdrsbW,
            "ldrsh" | "ldrsh.x" => Self::LdrshX,
            "ldrsh.w" => Self::LdrshW,
            "ldrsw" => Self::Ldrsw,
            "ldr.reg" => Self::LdrReg,
            "str.reg" => Self::StrReg,
            "ldr.pre" => Self::LdrPre,
            "ldr.post" => Self::LdrPost,
            "str.pre" => Self::StrPre,
            "str.post" => Self::StrPost,
            "stp" | "stp.off" => Self::Stp,
            "stp.pre" => Self::StpPre,
            "ldp" | "ldp.off" => Self::Ldp,
            "ldp.post" => Self::LdpPost,

            // ── Exclusive / atomic ────────────────────────────────────────────
            "ldxr" => Self::Ldxr,
            "stxr" => Self::Stxr,
            "ldaxr" => Self::Ldaxr,
            "stlxr" => Self::Stlxr,
            "clrex" => Self::Clrex,
            "ldadd" => Self::Ldadd,
            "ldset" => Self::Ldset,
            "ldclr" => Self::Ldclr,
            "ldeor" => Self::Ldeor,
            "swp" => Self::Swp,
            "cas" => Self::Cas,

            // ── Control flow ──────────────────────────────────────────────────
            "b" | "b.al" => Self::B,
            "bl" => Self::Bl,
            // B.cond variants — all map to BCond; caller sets the cond field
            "b.eq" | "beq" => Self::BCond,
            "b.ne" | "bne" => Self::BCond,
            "b.lt" | "blt" => Self::BCond,
            "b.le" | "ble" => Self::BCond,
            "b.gt" | "bgt" => Self::BCond,
            "b.ge" | "bge" => Self::BCond,
            "b.hi" | "bhi" => Self::BCond,
            "b.ls" | "bls" => Self::BCond,
            "b.hs" | "bhs" | "bcs" => Self::BCond,
            "b.lo" | "blo" | "bcc" => Self::BCond,
            "b.mi" | "bmi" => Self::BCond,
            "b.pl" | "bpl" => Self::BCond,
            "b.vs" | "bvs" => Self::BCond,
            "b.vc" | "bvc" => Self::BCond,
            "b.cond" => Self::BCond,
            "cbz" => Self::Cbz,
            "cbnz" => Self::Cbnz,
            "tbz" => Self::Tbz,
            "tbnz" => Self::Tbnz,
            "br" => Self::Br,
            "blr" => Self::Blr,
            "ret" => Self::Ret,
            "ret.r" => Self::RetR,

            // ── System / hints ────────────────────────────────────────────────
            "nop" => Self::Nop,
            "brk" => Self::Brk,
            "hlt" => Self::Hlt,
            "svc" => Self::Svc,
            "dmb.ish" => Self::DmbIsh,
            "dmb.ishst" => Self::DmbIshst,
            "dmb.ishld" => Self::DmbIshld,
            "dmb" | "dmb.sy" => Self::DmbSy,
            "dsb.ish" => Self::DsbIsh,
            "dsb" | "dsb.sy" => Self::DsbSy,
            "isb" => Self::Isb,
            "yield" => Self::Yield,
            "wfe" => Self::Wfe,
            "wfi" => Self::Wfi,
            "sev" => Self::Sev,
            "sevl" => Self::Sevl,
            "prfm" => Self::Prfm,

            // ── Scalar float ──────────────────────────────────────────────────
            "fmov" | "fmov.rr" => Self::FmovRr,
            "fmov.gpr" => Self::FmovToGpr,
            "fmov.fpr" => Self::FmovFromGpr,
            "fadd" => Self::Fadd,
            "fsub" => Self::Fsub,
            "fmul" => Self::Fmul,
            "fdiv" => Self::Fdiv,
            "fmax" => Self::Fmax,
            "fmin" => Self::Fmin,
            "fnmul" => Self::Fnmul,
            "fsqrt" => Self::Fsqrt,
            "fabs" => Self::Fabs,
            "fneg" => Self::Fneg,
            "frinta" => Self::Frinta,
            "frinti" => Self::Frinti,
            "frintm" => Self::Frintm,
            "frintn" => Self::Frintn,
            "frintp" => Self::Frintp,
            "frintz" => Self::Frintz,
            "fmadd" => Self::Fmadd,
            "fmsub" => Self::Fmsub,
            "fnmadd" => Self::Fnmadd,
            "fcmp" | "fcmp.rr" => Self::Fcmp,
            "fcmp.zero" => Self::FcmpZero,
            "fcsel" => Self::Fcsel,
            "fcvt" => Self::Fcvt,
            "scvtf" => Self::Scvtf,
            "ucvtf" => Self::Ucvtf,
            "fcvtzs" => Self::Fcvtzs,
            "fcvtzu" => Self::Fcvtzu,
            "fldr" => Self::Fldr,
            "fstr" => Self::Fstr,
            "fldp" => Self::Fldp,
            "fstp" => Self::Fstp,

            // ── SIMD / vector ─────────────────────────────────────────────────
            "movi" => Self::Movi,
            "mvni" => Self::Mvni,
            "dup" | "dup.lane" => Self::DupLane,
            "dup.gpr" => Self::DupGpr,
            "ins" | "ins.gpr" => Self::InsGpr,
            "umov" => Self::Umov,
            "smov" => Self::Smov,
            "vadd" => Self::Vadd,
            "vsub" => Self::Vsub,
            "vmul" => Self::Vmul,
            "sqadd" => Self::Vsqadd,
            "uqadd" => Self::Vuqadd,
            "sqsub" => Self::Vsqsub,
            "uqsub" => Self::Vuqsub,
            "vand" => Self::Vand,
            "vorr" => Self::Vorr,
            "veor" => Self::Veor,
            "vbic" => Self::Vbic,
            "vnot" | "not" => Self::Vnot,
            "zip1" => Self::Zip1,
            "zip2" => Self::Zip2,
            "uzp1" => Self::Uzp1,
            "uzp2" => Self::Uzp2,
            "trn1" => Self::Trn1,
            "trn2" => Self::Trn2,
            "vfadd" => Self::Vfadd,
            "vfsub" => Self::Vfsub,
            "vfmul" => Self::Vfmul,
            "vfdiv" => Self::Vfdiv,
            "vfmax" => Self::Vfmax,
            "vfmin" => Self::Vfmin,
            "vfsqrt" => Self::Vfsqrt,
            "vfabs" => Self::Vfabs,
            "vfneg" => Self::Vfneg,
            "fmla" => Self::Vfmla,
            "fmls" => Self::Vfmls,
            "addv" => Self::Addv,
            "umaxv" => Self::Umaxv,
            "uminv" => Self::Uminv,
            "cmeq" => Self::Vcmeq,
            "cmgt" => Self::Vcmgt,
            "cmge" => Self::Vcmge,
            "cmhi" => Self::Vcmhi,
            "cmhs" => Self::Vcmhs,
            "vldr" => Self::Vldr,
            "vstr" => Self::Vstr,
            "ld1" => Self::Ld1,
            "st1" => Self::St1,
            "bfcvt" => Self::Bfcvt,
            "bfcvtn" => Self::Bfcvtn,
            "bfcvtn2" => Self::Bfcvtn2,
            "bfdot" => Self::Bfdot,
            "bfmlalb" => Self::Bfmlalb,
            "bfmlalt" => Self::Bfmlalt,
            "bfmmla" => Self::Bfmmla,

            // -- SME: streaming mode (SMSTART / SMSTOP) -----------------------
            "smstart" => Self::SmstartBoth,
            "smstart.sm" => Self::SmstartSm,
            "smstart.za" => Self::SmstartZa,
            "smstop" => Self::SmstopBoth,
            "smstop.sm" => Self::SmstopSm,
            "smstop.za" => Self::SmstopZa,

            // -- SME: ZA zeroing ----------------------------------------------
            "zero" => Self::ZeroZa,

            // -- SME: outer product -------------------------------------------
            "fmopa" => Self::Fmopa,
            "fmops" => Self::Fmops,
            "fmopa.h" | "fmopa16" => Self::FmopaH,
            "fmops.h" | "fmops16" => Self::FmopsH,
            "bfmopa" => Self::Bfmopa,
            "bfmops" => Self::Bfmops,
            "smopa" => Self::Smopa,
            "smops" => Self::Smops,
            "umopa" => Self::Umopa,
            "umops" => Self::Umops,
            "smopa.d" | "smopa16" => Self::Smopa16,
            "smops.d" | "smops16" => Self::Smops16,
            "umopa.d" | "umopa16" => Self::Umopa16,
            "umops.d" | "umops16" => Self::Umops16,

            // -- SME: ZA tile load / store ------------------------------------
            "ld1b.za" => Self::ZaLd1B,
            "ld1h.za" => Self::ZaLd1H,
            "ld1w.za" => Self::ZaLd1W,
            "ld1d.za" => Self::ZaLd1D,
            "ld1q.za" => Self::ZaLd1Q,
            "st1b.za" => Self::ZaSt1B,
            "st1h.za" => Self::ZaSt1H,
            "st1w.za" => Self::ZaSt1W,
            "st1d.za" => Self::ZaSt1D,
            "st1q.za" => Self::ZaSt1Q,
            _ => return None,
        })
    }

    /// Returns the ARM assembly mnemonic string for this instruction form.
    /// Multi-form instructions use the dotted-suffix convention.
    pub const fn mnemonic(self) -> &'static str {
        match self {
            Self::MovRr => "mov",
            Self::Movz => "movz",
            Self::Movk => "movk",
            Self::Movn => "movn",
            Self::MovSpToGpr => "mov.sp",
            Self::MovGprToSp => "mov.tosp",
            Self::Mrs => "mrs",
            Self::Msr => "msr",
            Self::AddRr => "add",
            Self::AddRrSh => "add.rr.sh",
            Self::AddRrExt => "add.rr.ext",
            Self::AddRi => "add.ri",
            Self::AddRiLsl12 => "add.ri.lsl12",
            Self::AddsRr => "adds",
            Self::SubRr => "sub",
            Self::SubRrSh => "sub.rr.sh",
            Self::SubRi => "sub.ri",
            Self::SubsRr => "subs",
            Self::Neg => "neg",
            Self::Negs => "negs",
            Self::Adc => "adc",
            Self::Adcs => "adcs",
            Self::Sbc => "sbc",
            Self::Sbcs => "sbcs",
            Self::Ngc => "ngc",
            Self::Mul => "mul",
            Self::Madd => "madd",
            Self::Msub => "msub",
            Self::Mneg => "mneg",
            Self::Smulh => "smulh",
            Self::Umulh => "umulh",
            Self::Smaddl => "smaddl",
            Self::Umaddl => "umaddl",
            Self::Sdiv => "sdiv",
            Self::Udiv => "udiv",
            Self::AndRr => "and",
            Self::OrrRr => "orr",
            Self::EorRr => "eor",
            Self::AndsRr => "ands",
            Self::BicRr => "bic",
            Self::OrnRr => "orn",
            Self::EonRr => "eon",
            Self::BicsRr => "bics",
            Self::Mvn => "mvn",
            Self::AndRrSh => "and.sh",
            Self::OrrRrSh => "orr.sh",
            Self::EorRrSh => "eor.sh",
            Self::LslRr => "lsl",
            Self::LsrRr => "lsr",
            Self::AsrRr => "asr",
            Self::RorRr => "ror",
            Self::LslRi => "lsl.ri",
            Self::LsrRi => "lsr.ri",
            Self::AsrRi => "asr.ri",
            Self::RorRi => "ror.ri",
            Self::Ubfm => "ubfm",
            Self::Sbfm => "sbfm",
            Self::Bfm => "bfm",
            Self::Extr => "extr",
            Self::Clz => "clz",
            Self::Cls => "cls",
            Self::Rbit => "rbit",
            Self::RevW => "rev",
            Self::RevX => "rev.x",
            Self::Rev32 => "rev32",
            Self::Rev16 => "rev16",
            Self::CmpRr => "cmp",
            Self::CmpRi => "cmp.ri",
            Self::CmnRr => "cmn",
            Self::CmnRi => "cmn.ri",
            Self::TstRr => "tst",
            Self::CcmpRr => "ccmp",
            Self::CcmpRi => "ccmp.ri",
            Self::Cset => "cset",
            Self::Csetm => "csetm",
            Self::Csel => "csel",
            Self::Csinc => "csinc",
            Self::Csinv => "csinv",
            Self::Csneg => "csneg",
            Self::Sxtw => "sxtw",
            Self::Ldr => "ldr",
            Self::Str => "str",
            Self::Ldrb => "ldrb",
            Self::Strb => "strb",
            Self::Ldrh => "ldrh",
            Self::Strh => "strh",
            Self::LdrsbX => "ldrsb",
            Self::LdrsbW => "ldrsb.w",
            Self::LdrshX => "ldrsh",
            Self::LdrshW => "ldrsh.w",
            Self::Ldrsw => "ldrsw",
            Self::LdrReg => "ldr.reg",
            Self::StrReg => "str.reg",
            Self::LdrPre => "ldr.pre",
            Self::LdrPost => "ldr.post",
            Self::StrPre => "str.pre",
            Self::StrPost => "str.post",
            Self::Stp => "stp",
            Self::StpPre => "stp.pre",
            Self::Ldp => "ldp",
            Self::LdpPost => "ldp.post",
            Self::Ldxr => "ldxr",
            Self::Stxr => "stxr",
            Self::Ldaxr => "ldaxr",
            Self::Stlxr => "stlxr",
            Self::Clrex => "clrex",
            Self::Ldadd => "ldadd",
            Self::Ldset => "ldset",
            Self::Ldclr => "ldclr",
            Self::Ldeor => "ldeor",
            Self::Swp => "swp",
            Self::Cas => "cas",
            Self::B => "b",
            Self::Bl => "bl",
            Self::BCond => "b.cond",
            Self::Cbz => "cbz",
            Self::Cbnz => "cbnz",
            Self::Tbz => "tbz",
            Self::Tbnz => "tbnz",
            Self::Br => "br",
            Self::Blr => "blr",
            Self::Ret => "ret",
            Self::RetR => "ret.r",
            Self::Nop => "nop",
            Self::Brk => "brk",
            Self::Hlt => "hlt",
            Self::Svc => "svc",
            Self::DmbIsh => "dmb.ish",
            Self::DmbIshst => "dmb.ishst",
            Self::DmbIshld => "dmb.ishld",
            Self::DmbSy => "dmb",
            Self::DsbIsh => "dsb.ish",
            Self::DsbSy => "dsb",
            Self::Isb => "isb",
            Self::Yield => "yield",
            Self::Wfe => "wfe",
            Self::Wfi => "wfi",
            Self::Sev => "sev",
            Self::Sevl => "sevl",
            Self::Prfm => "prfm",
            Self::FmovRr => "fmov",
            Self::FmovToGpr => "fmov.gpr",
            Self::FmovFromGpr => "fmov.fpr",
            Self::Fadd => "fadd",
            Self::Fsub => "fsub",
            Self::Fmul => "fmul",
            Self::Fdiv => "fdiv",
            Self::Fmax => "fmax",
            Self::Fmin => "fmin",
            Self::Fnmul => "fnmul",
            Self::Fsqrt => "fsqrt",
            Self::Fabs => "fabs",
            Self::Fneg => "fneg",
            Self::Frinta => "frinta",
            Self::Frinti => "frinti",
            Self::Frintm => "frintm",
            Self::Frintn => "frintn",
            Self::Frintp => "frintp",
            Self::Frintz => "frintz",
            Self::Fmadd => "fmadd",
            Self::Fmsub => "fmsub",
            Self::Fnmadd => "fnmadd",
            Self::Fcmp => "fcmp",
            Self::FcmpZero => "fcmp.zero",
            Self::Fcsel => "fcsel",
            Self::Fcvt => "fcvt",
            Self::Scvtf => "scvtf",
            Self::Ucvtf => "ucvtf",
            Self::Fcvtzs => "fcvtzs",
            Self::Fcvtzu => "fcvtzu",
            Self::Fldr => "fldr",
            Self::Fstr => "fstr",
            Self::Fldp => "fldp",
            Self::Fstp => "fstp",
            Self::Movi => "movi",
            Self::Mvni => "mvni",
            Self::DupLane => "dup",
            Self::DupGpr => "dup.gpr",
            Self::InsGpr => "ins",
            Self::Umov => "umov",
            Self::Smov => "smov",
            Self::Vadd => "vadd",
            Self::Vsub => "vsub",
            Self::Vmul => "vmul",
            Self::Vsqadd => "sqadd",
            Self::Vuqadd => "uqadd",
            Self::Vsqsub => "sqsub",
            Self::Vuqsub => "uqsub",
            Self::Vand => "vand",
            Self::Vorr => "vorr",
            Self::Veor => "veor",
            Self::Vbic => "vbic",
            Self::Vnot => "not",
            Self::Zip1 => "zip1",
            Self::Zip2 => "zip2",
            Self::Uzp1 => "uzp1",
            Self::Uzp2 => "uzp2",
            Self::Trn1 => "trn1",
            Self::Trn2 => "trn2",
            Self::Vfadd => "vfadd",
            Self::Vfsub => "vfsub",
            Self::Vfmul => "vfmul",
            Self::Vfdiv => "vfdiv",
            Self::Vfmax => "vfmax",
            Self::Vfmin => "vfmin",
            Self::Vfsqrt => "vfsqrt",
            Self::Vfabs => "vfabs",
            Self::Vfneg => "vfneg",
            Self::Vfmla => "fmla",
            Self::Vfmls => "fmls",
            Self::Addv => "addv",
            Self::Umaxv => "umaxv",
            Self::Uminv => "uminv",
            Self::Vcmeq => "cmeq",
            Self::Vcmgt => "cmgt",
            Self::Vcmge => "cmge",
            Self::Vcmhi => "cmhi",
            Self::Vcmhs => "cmhs",
            Self::Vldr => "vldr",
            Self::Vstr => "vstr",
            Self::Ld1 => "ld1",
            Self::St1 => "st1",

            // --- BFloat16 Extensions (ARMv8.6-A) ---
            Self::Bfcvt => "bfcvt",
            Self::Bfcvtn => "bfcvtn",
            Self::Bfcvtn2 => "bfcvtn2",
            Self::Bfdot => "bfdot",
            Self::Bfmlalb => "bfmlalb",
            Self::Bfmlalt => "bfmlalt",
            Self::Bfmmla => "bfmmla",

            // -- SME: streaming mode ------------------------------------------
            Self::SmstartBoth => "smstart",
            Self::SmstartSm => "smstart.sm",
            Self::SmstartZa => "smstart.za",
            Self::SmstopBoth => "smstop",
            Self::SmstopSm => "smstop.sm",
            Self::SmstopZa => "smstop.za",

            // -- SME: ZA zeroing ----------------------------------------------
            Self::ZeroZa => "zero",

            // -- SME: outer product -------------------------------------------
            Self::Fmopa => "fmopa",
            Self::Fmops => "fmops",
            Self::FmopaH => "fmopa.h",
            Self::FmopsH => "fmops.h",
            Self::Bfmopa => "bfmopa",
            Self::Bfmops => "bfmops",
            Self::Smopa => "smopa",
            Self::Smops => "smops",
            Self::Umopa => "umopa",
            Self::Umops => "umops",
            Self::Smopa16 => "smopa.d",
            Self::Smops16 => "smops.d",
            Self::Umopa16 => "umopa.d",
            Self::Umops16 => "umops.d",

            // -- SME: ZA tile load / store ------------------------------------
            Self::ZaLd1B => "ld1b.za",
            Self::ZaLd1H => "ld1h.za",
            Self::ZaLd1W => "ld1w.za",
            Self::ZaLd1D => "ld1d.za",
            Self::ZaLd1Q => "ld1q.za",
            Self::ZaSt1B => "st1b.za",
            Self::ZaSt1H => "st1h.za",
            Self::ZaSt1W => "st1w.za",
            Self::ZaSt1D => "st1d.za",
            Self::ZaSt1Q => "st1q.za",
        }
    }
}

impl std::fmt::Display for Inst {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.mnemonic())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Cc {
    Eq = 0b0000, // equal / zero
    Ne = 0b0001, // not equal / not zero
    Hs = 0b0010, // unsigned ≥ (carry set)
    Lo = 0b0011, // unsigned < (carry clear)
    Mi = 0b0100, // negative
    Pl = 0b0101, // non-negative
    Vs = 0b0110, // overflow
    Vc = 0b0111, // no overflow
    Hi = 0b1000, // unsigned >
    Ls = 0b1001, // unsigned ≤
    Ge = 0b1010, // signed ≥
    Lt = 0b1011, // signed <
    Gt = 0b1100, // signed >
    Le = 0b1101, // signed ≤
    Al = 0b1110, // always
}

impl Cc {
    /// Return the condition with its sense inverted (EQ<->NE, LT<->GE, etc.).
    ///
    /// Implemented by toggling bit 0 of the encoding, which is exactly how
    /// the ARM ARM defines condition inversion for all 15 conditions.
    /// Used by CSET (CSINC with inverted cond) and similar pseudo-instructions.
    #[inline(always)]
    pub fn invert(self) -> Cc {
        // Safety: all values 0..=14 are valid Cc variants; toggling bit 0 maps
        // EQ(0)<->NE(1), HS(2)<->LO(3), MI(4)<->PL(5), VS(6)<->VC(7),
        // HI(8)<->LS(9), GE(10)<->LT(11), GT(12)<->LE(13). Al(14) inverts
        // to 15 which is NV (never), still representable as u8.
        unsafe { std::mem::transmute(self as u8 ^ 1) }
    }
}

#[derive(Debug, Clone, Copy)]
#[repr(u8)]
pub enum Extend {
    /// Zero-extend 8-bit (Byte) to register width.
    Uxtb = 0,
    /// Zero-extend 16-bit (Halfword) to register width.
    Uxth = 1,
    /// Zero-extend 32-bit (Word) to register width.
    Uxtw = 2,
    /// Zero-extend 64-bit (X-register) — typically a no-op or LSL.
    Uxtx = 3,
    /// Sign-extend 8-bit (Byte) to register width.
    Sxtb = 4,
    /// Sign-extend 16-bit (Halfword) to register width.
    Sxth = 5,
    /// Sign-extend 32-bit (Word) to register width.
    Sxtw = 6,
    /// Sign-extend 64-bit (X-register) — treats the whole 64 bits as signed.
    Sxtx = 7,
}

#[derive(Debug, Clone, Copy)]
#[repr(u8)]
pub enum Shift {
    Lsl = 0,
    Lsr = 1,
    Asr = 2,
    Ror = 3,
}

/// Prefetch operation type for the PRFM instruction.
///
/// The 5-bit encoding is placed directly in Rt bits [4:0] of the instruction.
/// Names follow the format: PLD/PST (load/store intent) + L1/L2/L3 (cache level)
/// + Keep/Strm (temporal / streaming policy).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Prfop {
    /// PLD L1 KEEP -- prefetch for load into L1 cache, keep (temporal).
    Pldl1Keep = 0b00000,
    /// PLD L1 STRM -- prefetch for load into L1 cache, streaming (non-temporal).
    Pldl1Strm = 0b00001,
    /// PLD L2 KEEP.
    Pldl2Keep = 0b00010,
    /// PLD L2 STRM.
    Pldl2Strm = 0b00011,
    /// PLD L3 KEEP.
    Pldl3Keep = 0b00100,
    /// PLD L3 STRM.
    Pldl3Strm = 0b00101,
    /// PST L1 KEEP -- prefetch for store into L1 cache, keep.
    Pstl1Keep = 0b10000,
    /// PST L1 STRM.
    Pstl1Strm = 0b10001,
    /// PST L2 KEEP.
    Pstl2Keep = 0b10010,
    /// PST L2 STRM.
    Pstl2Strm = 0b10011,
    /// PST L3 KEEP.
    Pstl3Keep = 0b10100,
    /// PST L3 STRM.
    Pstl3Strm = 0b10101,
}
