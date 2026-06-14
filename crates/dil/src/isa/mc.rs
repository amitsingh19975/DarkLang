use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_uint};

use ahash::{AHashMap, AHashSet};

//  MARK: Shim FFI declarations

type Handle = *mut std::ffi::c_void;

unsafe extern "C" {
    fn isa_mc_open(
        triple: *const c_char,
        cpu: *const c_char,
        features: *const c_char,
        err: *mut c_char,
        err_len: c_uint,
    ) -> Handle;
    fn isa_mc_close(h: Handle);
    fn isa_mc_triple(h: Handle) -> *const c_char;
    fn isa_mc_cpu(h: Handle) -> *const c_char;
    fn isa_mc_features(h: Handle) -> *const c_char;
    fn isa_mc_first_target_operand() -> c_uint;

    fn isa_mc_num_opcodes(h: Handle) -> c_uint;
    fn isa_mc_opcode_name(h: Handle, opc: c_uint) -> *const c_char;
    fn isa_mc_opcode_mnemonic(h: Handle, opc: c_uint) -> *const c_char;
    fn isa_mc_flags(h: Handle, opc: c_uint) -> c_uint;
    fn isa_mc_tsflags(h: Handle, opc: c_uint) -> u64;
    fn isa_mc_num_defs(h: Handle, opc: c_uint) -> c_uint;
    fn isa_mc_num_operands(h: Handle, opc: c_uint) -> c_uint;

    fn isa_mc_operand_type(h: Handle, opc: c_uint, op: c_uint) -> c_uint;
    fn isa_mc_operand_regclass(h: Handle, opc: c_uint, op: c_uint) -> c_int;
    fn isa_mc_operand_constraints(h: Handle, opc: c_uint, op: c_uint) -> u64;

    fn isa_mc_num_implicit_defs(h: Handle, opc: c_uint) -> c_uint;
    fn isa_mc_implicit_def_name(h: Handle, opc: c_uint, idx: c_uint) -> *const c_char;
    fn isa_mc_num_implicit_uses(h: Handle, opc: c_uint) -> c_uint;
    fn isa_mc_implicit_use_name(h: Handle, opc: c_uint, idx: c_uint) -> *const c_char;

    fn isa_mc_num_regclasses(h: Handle) -> c_uint;
    fn isa_mc_regclass_name(h: Handle, rci: c_uint) -> *const c_char;
    fn isa_mc_regclass_num_regs(h: Handle, rci: c_uint) -> c_uint;
    fn isa_mc_regclass_reg_name(h: Handle, rci: c_uint, ri: c_uint) -> *const c_char;

    fn isa_mc_find_opcode(h: Handle, name: *const c_char) -> c_uint;
}

unsafe fn cstr(p: *const c_char) -> &'static str {
    unsafe { CStr::from_ptr(p).to_str().unwrap_or("") }
}

//  MARK: MC mirror types

/// Mirrors MCInstrDesc operand info.
#[derive(Debug, Clone)]
pub struct McOperandInfo {
    /// Raw LLVM OperandType value.  Compare against `McContext::first_target_operand`
    /// to distinguish generic (REGISTER / IMMEDIATE / PCREL / MEMORY) from
    /// target-specific values.
    pub operand_type: u32,
    /// Index into `McContext::reg_classes`, or `None` if not a register operand.
    pub reg_class: Option<u32>,
    /// Raw MCOperandInfo::Constraints (tied-to bits etc.).
    pub constraints: u64,
}

impl McOperandInfo {
    // LLVM MCOI::OperandType constants (LLVM 16+):
    //   OPERAND_UNKNOWN   = 0
    //   OPERAND_IMMEDIATE = 1
    //   OPERAND_REGISTER  = 2
    //   OPERAND_MEMORY    = 3
    //   OPERAND_PCREL     = 4
    //   OPERAND_FIRST_GENERIC / OPERAND_LAST_GENERIC = 6..8
    //   OPERAND_FIRST_TARGET  = 9
    pub const TYPE_UNKNOWN: u32 = 0;
    pub const TYPE_IMMEDIATE: u32 = 1;
    pub const TYPE_REGISTER: u32 = 2;
    pub const TYPE_MEMORY: u32 = 3;
    pub const TYPE_PCREL: u32 = 4;

    pub fn is_register(&self, _ctx: &McContext) -> bool {
        self.operand_type == Self::TYPE_REGISTER
    }
    pub fn is_immediate(&self, _ctx: &McContext) -> bool {
        self.operand_type == Self::TYPE_IMMEDIATE
    }
    pub fn is_pcrel(&self, _ctx: &McContext) -> bool {
        self.operand_type == Self::TYPE_PCREL
    }
    pub fn is_target_specific(&self, ctx: &McContext) -> bool {
        self.operand_type >= ctx.first_target_operand
    }
    /// MCOI tied-to: bit 15 set means this operand is tied to operand (bits 0-3).
    pub fn tied_to(&self) -> Option<u32> {
        if self.constraints >> 15 & 1 == 1 {
            Some((self.constraints & 0xf) as u32)
        } else {
            None
        }
    }
}

/// Instruction flags — mirrors the ISA_MC_* bits from shim.h.
#[derive(Debug, Clone, Copy, Default)]
pub struct McInstrFlags(pub u32);

impl McInstrFlags {
    pub const MAY_LOAD: u32 = 1 << 0;
    pub const MAY_STORE: u32 = 1 << 1;
    pub const IS_CALL: u32 = 1 << 2;
    pub const IS_BRANCH: u32 = 1 << 3;
    pub const IS_RETURN: u32 = 1 << 4;
    pub const IS_TERM: u32 = 1 << 5;
    pub const UNMODELED: u32 = 1 << 6;
    pub const IS_BARRIER: u32 = 1 << 7;
    /// No real encoding — pseudo/virtual instruction (e.g. `PHI`, `COPY`).
    pub const IS_PSEUDO: u32 = 1 << 8;
    /// Meta instruction — `PHI`, `KILL`, `DBG_VALUE`, `LIFETIME_*`, etc.
    pub const IS_META: u32 = 1 << 9;
    // ── Side-effect / semantic ────────────────────────────────────────────────
    /// Writes condition/flag register (`cmp`, `test`, `tst`, …).
    pub const IS_COMPARE: u32 = 1 << 10;
    /// Trap / syscall / undefined instruction.
    pub const IS_TRAP: u32 = 1 << 11;
    /// Can raise IEEE 754 FP exception (invalid, div-by-zero, …).
    pub const MAY_RAISE_FP_EXC: u32 = 1 << 12;
    /// GPU convergent — cannot be hoisted across a divergent branch.
    pub const IS_CONVERGENT: u32 = 1 << 13;
    /// Indirect branch — target computed at runtime (`jalr`, `br x1`, …).
    pub const IS_INDIRECT_BR: u32 = 1 << 14;
    /// Has optional def operand (ARM S-bit: may or may not write flags).
    pub const HAS_OPT_DEF: u32 = 1 << 15;
    /// Has delay slot (MIPS/SPARC — next instruction always executes).
    pub const HAS_DELAY_SLOT: u32 = 1 << 16;
    /// Source operands can be commuted without changing semantics.
    pub const IS_COMMUTABLE: u32 = 1 << 17;
    /// Pure immediate-to-register move, no other side effects.
    pub const IS_MOVE_IMM: u32 = 1 << 18;
    /// ARM PAC authenticated instruction.
    pub const IS_AUTHENTICATED: u32 = 1 << 19;

    pub fn may_load(self) -> bool {
        self.0 & Self::MAY_LOAD != 0
    }
    pub fn may_store(self) -> bool {
        self.0 & Self::MAY_STORE != 0
    }
    pub fn is_call(self) -> bool {
        self.0 & Self::IS_CALL != 0
    }
    pub fn is_branch(self) -> bool {
        self.0 & Self::IS_BRANCH != 0
    }
    pub fn is_return(self) -> bool {
        self.0 & Self::IS_RETURN != 0
    }
    pub fn is_term(self) -> bool {
        self.0 & Self::IS_TERM != 0
    }
    pub fn unmodeled(self) -> bool {
        self.0 & Self::UNMODELED != 0
    }
    pub fn is_barrier(self) -> bool {
        self.0 & Self::IS_BARRIER != 0
    }
    /// No real encoding — skip when building instruction tables.
    pub fn is_pseudo(self) -> bool {
        self.0 & Self::IS_PSEUDO != 0
    }
    /// Meta instruction (`PHI`, `KILL`, `DBG_VALUE`, …) — not a real machine op.
    pub fn is_meta(self) -> bool {
        self.0 & Self::IS_META != 0
    }
    /// True for any virtual/pseudo/meta instruction — filter with this.
    pub fn is_virtual(self) -> bool {
        self.is_pseudo() || self.is_meta()
    }
    /// Writes condition/flag register (`cmp`, `test`, …).
    pub fn is_compare(self) -> bool {
        self.0 & Self::IS_COMPARE != 0
    }
    /// Trap / syscall / undefined — always a side effect.
    pub fn is_trap(self) -> bool {
        self.0 & Self::IS_TRAP != 0
    }
    /// Can raise IEEE FP exception.
    pub fn may_raise_fp_exc(self) -> bool {
        self.0 & Self::MAY_RAISE_FP_EXC != 0
    }
    /// GPU convergent — cannot cross divergent branch.
    pub fn is_convergent(self) -> bool {
        self.0 & Self::IS_CONVERGENT != 0
    }
    /// Indirect branch (target computed at runtime).
    pub fn is_indirect_br(self) -> bool {
        self.0 & Self::IS_INDIRECT_BR != 0
    }
    /// Has optional def (e.g. ARM S-bit — may write flags).
    pub fn has_opt_def(self) -> bool {
        self.0 & Self::HAS_OPT_DEF != 0
    }
    /// Has delay slot (MIPS/SPARC).
    pub fn has_delay_slot(self) -> bool {
        self.0 & Self::HAS_DELAY_SLOT != 0
    }
    /// Src operands commutable.
    pub fn is_commutable(self) -> bool {
        self.0 & Self::IS_COMMUTABLE != 0
    }
    /// Pure immediate-to-register move.
    pub fn is_move_imm(self) -> bool {
        self.0 & Self::IS_MOVE_IMM != 0
    }
    /// ARM PAC authenticated.
    pub fn is_authenticated(self) -> bool {
        self.0 & Self::IS_AUTHENTICATED != 0
    }
    /// Any observable side effect beyond explicit register defs.
    pub fn has_side_effects(self) -> bool {
        self.0
            & (Self::MAY_LOAD
                | Self::MAY_STORE
                | Self::IS_CALL
                | Self::IS_TRAP
                | Self::UNMODELED
                | Self::IS_COMPARE
                | Self::MAY_RAISE_FP_EXC
                | Self::IS_CONVERGENT)
            != 0
    }

    /// Flag-only purity check — does not consider implicit defs (e.g. NZCV).
    /// Prefer `McInstrDesc::is_pure()` which also checks implicit writes.
    pub fn is_pure_flags(self) -> bool {
        self.0
            & (Self::MAY_LOAD
                | Self::MAY_STORE
                | Self::IS_CALL
                | Self::IS_TERM
                | Self::IS_BRANCH
                | Self::UNMODELED
                | Self::IS_COMPARE
                | Self::IS_TRAP
                | Self::MAY_RAISE_FP_EXC)
            == 0
    }
}

/// Mirrors MCInstrDesc.
///
/// String fields that originate from LLVM's static tables (opcode names,
/// mnemonics, register names) are `&'static str` — zero-copy, backed by
/// LLVM's `.rodata` for the lifetime of the process.
#[derive(Debug, Clone)]
pub struct McInstrDesc {
    /// LLVM internal name, e.g. `"ADDXri"`.
    pub name: &'static str,
    /// Human-readable assembly mnemonic, e.g. `"add"`. Empty for pseudo/virtual ops.
    pub mnemonic: &'static str,
    pub num_defs: u8,
    /// All explicit operands (defs first, then uses).
    pub operands: Vec<McOperandInfo>,
    pub flags: McInstrFlags,
    /// Target-specific flags from `MCInstrDesc::TSFlags`.
    /// Bit layout is architecture-defined (from the target's `InstrFormats.td`).
    pub tsflags: u64,
    /// Physical register names implicitly written by this instruction.
    pub implicit_defs: Vec<&'static str>,
    /// Physical register names implicitly read by this instruction.
    pub implicit_uses: Vec<&'static str>,
}

impl McInstrDesc {
    /// Slice of definition operands.
    pub fn defs(&self) -> &[McOperandInfo] {
        &self.operands[..self.num_defs as usize]
    }
    /// Slice of source operands (after defs).
    pub fn srcs(&self) -> &[McOperandInfo] {
        &self.operands[self.num_defs as usize..]
    }

    /// True if this instruction implicitly writes a processor flag register.
    ///
    /// Covers architectures' condition-flag registers that are NOT represented
    /// as ordinary explicit operands:
    ///
    /// | Arch        | Flag register |
    /// |-------------|---------------|
    /// | AArch64     | `NZCV`, `FPSR` |
    /// | x86-64      | `EFLAGS` |
    /// | RISC-V      | `FRM`, `FFLAGS` |
    /// | ARM (32-bit)| `CPSR` |
    ///
    /// `adds x0, x1, x2` has `NZCV` in its implicit_defs → returns `true`.
    /// `add  x0, x1, x2` does not → returns `false`.
    pub fn writes_flags(&self) -> bool {
        self.implicit_defs.iter().any(|r| {
            matches!(
                *r,
                "NZCV" | "FPSR" | "FPCR" | "EFLAGS" | "CPSR" | "SPSR" | "FRM" | "FFLAGS"
            )
        })
    }

    /// True if this instruction has no observable side effects.
    ///
    /// An instruction is pure when it:
    /// - does not read or write memory (`!may_load && !may_store`)
    /// - does not perform a call, branch, or trap
    /// - has no unmodeled side effects (`!UNMODELED`)
    /// - does not write a condition-flag register implicitly (e.g. NZCV, EFLAGS)
    /// - cannot raise an FP exception
    ///
    /// Use this when deciding whether to set `OpFlags::PURE`.
    pub fn is_pure(&self) -> bool {
        self.flags.is_pure_flags() && !self.writes_flags()
    }
}

/// Mirrors MCRegisterClass.
#[derive(Debug, Clone)]
pub struct McRegClass {
    pub name: &'static str,
    pub regs: Vec<&'static str>,
}

/// Top-level MC context — mirrors MCInstrInfo + MCRegisterInfo.
#[derive(Debug)]
pub struct McContext {
    pub triple: String,
    /// CPU name used at open, e.g. `"generic"`, `"apple-m1"`, `"cortex-a55"`.
    pub cpu: String,
    /// Raw LLVM feature string used at open, e.g. `"+neon,+sve"`.
    pub feature_str: String,
    /// Value of MCOI::OPERAND_FIRST_TARGET for this build of LLVM.
    pub first_target_operand: u32,
    /// Indexed by opcode number.
    pub instrs: Vec<McInstrDesc>,
    pub reg_classes: Vec<McRegClass>,

    /// All physical register names lowercased for O(1) case-insensitive lookup.
    ///
    /// LLVM MC stores names in uppercase (`X0`, `W0`, `SP`); assembly source
    /// conventionally uses lowercase (`x0`, `w0`, `sp`).  This set normalises
    /// both to lowercase so `is_valid_reg` accepts either form.
    pub valid_reg_set: AHashSet<String>,

    /// Per-register-class lowercase register name sets.
    ///
    /// Indexed by register-class index (same order as `reg_classes`).
    /// Used by `is_reg_in_class` for O(1) membership tests.
    pub reg_class_sets: Vec<AHashSet<String>>,

    /// Mnemonic → single representative opcode index (used for existence checks).
    pub supported_mnemonics: AHashMap<&'static str, usize>,

    /// Mnemonic → *all* opcode indices that share it.
    ///
    /// One mnemonic can map to many encoding variants (e.g. `add` → ADDXrr,
    /// ADDXri, ADDXrs, …).  Used by the CST parser to validate operand count:
    /// if no variant's explicit operand count matches what was written, it's a
    /// diagnostic.
    pub mnemonic_forms: AHashMap<&'static str, Vec<usize>>,
}

impl McContext {
    /// Load MC data from LLVM for the given target triple.
    ///
    /// # Example
    /// ```no_run
    /// # use dark_lang_dil::isa::mc::McContext;
    /// let mc = McContext::open("aarch64-unknown-linux-gnu", "generic", "").unwrap();
    /// println!("{} opcodes", mc.instrs.len());
    /// ```
    /// `triple` accepts `&str` or [`crate::isa::target::Target`] directly.
    pub fn open(triple: impl AsRef<str>, cpu: &str, features: &str) -> Result<Self, String> {
        let c_triple = CString::new(triple.as_ref()).unwrap();
        let c_cpu = CString::new(cpu).unwrap();
        let c_features = CString::new(features).unwrap();
        let mut err = vec![0i8; 512];

        let h = unsafe {
            isa_mc_open(
                c_triple.as_ptr(),
                c_cpu.as_ptr(),
                c_features.as_ptr(),
                err.as_mut_ptr() as *mut c_char,
                err.len() as c_uint,
            )
        };
        if h.is_null() {
            let msg = unsafe { CStr::from_ptr(err.as_ptr() as *const c_char) }
                .to_string_lossy()
                .into_owned();
            return Err(msg);
        }

        let ctx = unsafe { Self::load(h) };
        unsafe { isa_mc_close(h) };
        Ok(ctx)
    }

    unsafe fn load(h: Handle) -> Self {
        let triple = unsafe { cstr(isa_mc_triple(h)) }.to_owned();
        let cpu = unsafe { cstr(isa_mc_cpu(h)) }.to_owned();
        let feature_str = unsafe { cstr(isa_mc_features(h)) }.to_owned();
        let first_target_operand = unsafe { isa_mc_first_target_operand() };
        let num_opc = unsafe { isa_mc_num_opcodes(h) } as usize;

        let instrs: Vec<McInstrDesc> = (0..num_opc as c_uint)
            .filter_map(|opc| {
                let num_ops = unsafe { isa_mc_num_operands(h, opc) } as usize;
                let num_defs = unsafe { isa_mc_num_defs(h, opc) };

                let operands = (0..num_ops as c_uint)
                    .map(|i| {
                        let rc = unsafe { isa_mc_operand_regclass(h, opc, i) };
                        McOperandInfo {
                            operand_type: unsafe { isa_mc_operand_type(h, opc, i) },
                            reg_class: if rc >= 0 { Some(rc as u32) } else { None },
                            constraints: unsafe { isa_mc_operand_constraints(h, opc, i) },
                        }
                    })
                    .collect();

                let implicit_defs = (0..unsafe { isa_mc_num_implicit_defs(h, opc) })
                    .map(|i| unsafe { cstr(isa_mc_implicit_def_name(h, opc, i)) })
                    .collect();
                let implicit_uses = (0..unsafe { isa_mc_num_implicit_uses(h, opc) })
                    .map(|i| unsafe { cstr(isa_mc_implicit_use_name(h, opc, i)) })
                    .collect();

                let flags = McInstrFlags(unsafe { isa_mc_flags(h, opc) });

                if flags.is_virtual() {
                    return None;
                }

                let mnemonic = unsafe { cstr(isa_mc_opcode_mnemonic(h, opc)) }.trim_end();

                Some(McInstrDesc {
                    name: unsafe { cstr(isa_mc_opcode_name(h, opc)) },
                    mnemonic,
                    num_defs: num_defs as u8,
                    operands,
                    flags,
                    tsflags: unsafe { isa_mc_tsflags(h, opc) },
                    implicit_defs,
                    implicit_uses,
                })
            })
            .collect();

        let reg_classes: Vec<McRegClass> = (0..unsafe { isa_mc_num_regclasses(h) })
            .map(|rci| {
                let num_regs = unsafe { isa_mc_regclass_num_regs(h, rci) } as usize;
                McRegClass {
                    name: unsafe { cstr(isa_mc_regclass_name(h, rci)) },
                    regs: (0..num_regs as c_uint)
                        .map(|ri| unsafe { cstr(isa_mc_regclass_reg_name(h, rci, ri)) })
                        .collect(),
                }
            })
            .collect();

        let mut supported_mnemonics: AHashMap<&'static str, usize> = AHashMap::default();
        let mut mnemonic_forms: AHashMap<&'static str, Vec<usize>> = AHashMap::default();
        for (i, ins) in instrs.iter().enumerate() {
            if ins.mnemonic.is_empty() {
                continue;
            }
            supported_mnemonics.entry(ins.mnemonic).or_insert(i);
            mnemonic_forms.entry(ins.mnemonic).or_default().push(i);
        }

        // Lowercase every unique register name for O(1) case-insensitive lookup.
        // LLVM uses uppercase (X0, W0, SP); asm source uses lowercase (x0, w0, sp).
        let mut valid_reg_set: AHashSet<String> = reg_classes
            .iter()
            .flat_map(|rc| rc.regs.iter().map(|r| r.to_ascii_lowercase()))
            .collect();

        // AArch64: LLVM stores NEON/SVE vector regs as Q0–Q31 (128-bit) /
        // D0–D31 / S0–S31 / H0–H31 / B0–B31, but assembly syntax uses the
        // `v0`–`v31` names with arrangement suffixes (v0.2d, v0.8b, …).
        // Add these as aliases so `is_valid_reg("v0")` returns true.
        if triple.contains("aarch64") || triple.contains("arm64") {
            for i in 0u8..=31 {
                valid_reg_set.insert(format!("v{i}"));
            }
        }

        // Build per-class lowercase register sets for O(1) regclass membership checks.
        let reg_class_sets: Vec<AHashSet<String>> = reg_classes
            .iter()
            .map(|rc| rc.regs.iter().map(|r| r.to_ascii_lowercase()).collect())
            .collect();

        McContext {
            triple,
            cpu,
            feature_str,
            first_target_operand,
            instrs,
            reg_classes,
            valid_reg_set,
            reg_class_sets,
            supported_mnemonics,
            mnemonic_forms,
        }
    }

    /// Returns `true` if `name` is a valid physical register for this target.
    ///
    /// Case-insensitive: accepts both `x0` (asm convention) and `X0` (LLVM MC
    /// internal name).
    ///
    /// Strips NEON/SVE arrangement suffixes before lookup so that `v0.2d`,
    /// `v0.4s`, `v0.8b` etc. validate against the base register `v0`.
    pub fn is_valid_reg(&self, name: &str) -> bool {
        let base = name.split('.').next().unwrap_or(name);
        let lower = base.to_ascii_lowercase();
        self.valid_reg_set.contains(&lower)
    }

    /// Returns `true` if `reg` belongs to the register class at `class_idx`.
    ///
    /// Case-insensitive; strips arrangement suffixes (`.2d`, `.8b`, …) before
    /// lookup.  Returns `false` for out-of-bounds indices.
    ///
    /// AArch64 alias: `v0`–`v31` are accepted as equivalents of the LLVM MC
    /// names `q0`–`q31` (FPR128), `d0`–`d31` (FPR64), `s0`–`s31` (FPR32),
    /// `h0`–`h31` (FPR16), and `b0`–`b31` (FPR8) so that NEON vector register
    /// syntax (`v0.2d`, `v1.4s`, …) passes register-class checks.
    pub fn is_reg_in_class(&self, reg: &str, class_idx: u32) -> bool {
        let base = reg.split('.').next().unwrap_or(reg);
        let lower = base.to_ascii_lowercase();
        let set = match self.reg_class_sets.get(class_idx as usize) {
            Some(s) => s,
            None => return false,
        };
        if set.contains(&lower) {
            return true;
        }
        // v-register aliases: v0 → q0/d0/s0/h0/b0 (LLVM stores these in
        // uppercase; reg_class_sets contains lowercased versions).
        if let Some(n) = lower.strip_prefix('v') {
            if n.parse::<u8>().is_ok() {
                for prefix in ["q", "d", "s", "h", "b"] {
                    if set.contains(&format!("{prefix}{n}")) {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Returns `true` if any encoding variant of `mnemonic` has exactly
    /// `operand_count` explicit operands.
    ///
    /// `operand_count` is the number of operand tokens written in source
    /// (registers + immediates, *excluding* any implicit defs/uses).
    pub fn mnemonic_accepts_operand_count(&self, mnemonic: &str, operand_count: usize) -> bool {
        let Some(forms) = self.mnemonic_forms.get(mnemonic) else {
            return false;
        };
        forms.iter().any(|&opc| {
            let ops = &self.instrs[opc].operands;
            // Exact match, OR exactly one trailing modifier omitted: written
            // `add x0, x0, x1` (3) maps to the 4-operand `ADDXrs` with an
            // implicit `LSL #0`. Only the single last operand may be dropped, and
            // only if it's a target-specific modifier (shift/extend) — required
            // registers/immediates (or omitting two operands) are still rejected.
            ops.len() == operand_count
                || (operand_count + 1 == ops.len()
                    && ops.last().is_some_and(|o| o.is_target_specific(self)))
        })
    }

    /// Collect all distinct explicit-operand-counts across every encoding
    /// variant of `mnemonic`.  Used to build diagnostic hints.
    pub fn mnemonic_operand_counts(&self, mnemonic: &str) -> Vec<usize> {
        let Some(forms) = self.mnemonic_forms.get(mnemonic) else {
            return vec![];
        };
        let mut counts: Vec<usize> = forms
            .iter()
            .map(|&opc| self.instrs[opc].operands.len())
            .collect();
        counts.sort_unstable();
        counts.dedup();
        counts
    }

    /// Operand counts acceptable in *assembly syntax* for `mnemonic` — the same
    /// counts `mnemonic_accepts_operand_count` allows: each form's full count,
    /// plus its count minus a single trailing modifier (shift/extend). Used for
    /// diagnostics so the hint matches what the user actually writes.
    pub fn mnemonic_asm_operand_counts(&self, mnemonic: &str) -> Vec<usize> {
        let Some(forms) = self.mnemonic_forms.get(mnemonic) else {
            return vec![];
        };
        let mut counts: Vec<usize> = Vec::new();
        for &opc in forms {
            let ops = &self.instrs[opc].operands;
            counts.push(ops.len());
            if let Some(last) = ops.last() {
                if last.is_target_specific(self) && ops.len() > 0 {
                    counts.push(ops.len() - 1);
                }
            }
        }
        counts.sort_unstable();
        counts.dedup();
        counts
    }

    /// Returns the single operand type that **all** encoding forms of `mnemonic`
    /// agree on at LLVM operand index `op_idx`.
    ///
    /// Returns `None` when:
    ///   - the mnemonic is unknown,
    ///   - no form has an operand at `op_idx`,
    ///   - forms disagree (e.g. `add` has both register and immediate at index 2), or
    ///   - any form carries a target-specific type there (opaque to us).
    ///
    /// When `Some(t)` is returned the caller can be confident that writing the
    /// *wrong* kind at `op_idx` will fail lowering for every possible encoding.
    pub fn mnemonic_all_forms_op_type(&self, mnemonic: &str, op_idx: usize) -> Option<u32> {
        let forms = self.mnemonic_forms.get(mnemonic)?;
        let mut agreed: Option<u32> = None;
        let mut any = false;
        for &opc in forms {
            let Some(op) = self.instrs[opc].operands.get(op_idx) else {
                continue;
            };
            any = true;
            // Target-specific types are opaque — bail out immediately.
            if op.operand_type >= self.first_target_operand {
                return None;
            }
            match agreed {
                None => agreed = Some(op.operand_type),
                Some(t) if t == op.operand_type => {}
                _ => return None, // forms disagree
            }
        }
        if any { agreed } else { None }
    }

    /// Find opcode index by LLVM internal name (e.g. "ADDXri").
    pub fn find_opcode(&self, name: &str) -> Option<usize> {
        self.instrs.iter().position(|d| d.name == name)
    }

    /// Probe a known anchor instruction and return its operand type at `op_idx`.
    /// Used for runtime OperandType discovery without target headers.
    pub fn probe_operand_type(&self, llvm_name: &str, op_idx: usize) -> Option<u32> {
        let opc = self.find_opcode(llvm_name)?;
        self.instrs[opc]
            .operands
            .get(op_idx)
            .map(|op| op.operand_type)
    }
}
