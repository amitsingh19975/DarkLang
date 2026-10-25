"""AArch64 / arm64 — hand-authored. NO LLVM, no tblgen, no external data.

Everything is written directly in Python. Register classes are complete (they
are finite and knowable); the instruction table is where you keep adding forms.

Model recap:
  - Each `Instr` is ONE encoding form. A mnemonic with several forms (register
    vs immediate, 32- vs 64-bit) gets several `Instr`s sharing `mnemonic`; the
    Rust loader groups them into `mnemonic_forms` for validation.
  - `num_defs` = count of leading operands that are WRITTEN (defs come first,
    matching the validator's expectations).
  - Per-position register constraints = the operand's `reg_class`.
  - Flag/side-effect facts = the `flags` bitset + `implicit_defs`/`implicit_uses`
    (e.g. NZCV for adds/cmp).
"""
from __future__ import annotations

from core.optype import FIRST_TARGET_OPERAND, Arrangement, OperandType as T
from core.schema import ArchTable, Operand, RegClass, ValueClass

from .base import ArchPlugin, BuildCtx


#  MARK: Register classes ──────────────────────────────────────────────────────
# Names are the assembly forms (lowercase). Index into this list == reg_class id.
# Keep this list append-only so ids stay stable across edits.

_X = tuple(f"x{i}" for i in range(31))          # x0..x30
_W = tuple(f"w{i}" for i in range(31))          # w0..w30

_REG_CLASSES: list[RegClass] = [
    RegClass("GPR64",   _X + ("xzr",)),         # 0  x0..x30, xzr
    RegClass("GPR32",   _W + ("wzr",)),         # 1  w0..w30, wzr
    RegClass("GPR64sp", _X + ("sp",)),          # 2  x0..x30, sp  (SP-capable)
    RegClass("GPR32sp", _W + ("wsp",)),         # 3  w0..w30, wsp
    RegClass("FPR8",    tuple(f"b{i}" for i in range(32))),   # 4
    RegClass("FPR16",   tuple(f"h{i}" for i in range(32))),   # 5
    RegClass("FPR32",   tuple(f"s{i}" for i in range(32))),   # 6
    RegClass("FPR64",   tuple(f"d{i}" for i in range(32))),   # 7
    RegClass("FPR128",  tuple(f"q{i}" for i in range(32))),   # 8
    RegClass("VREG",    tuple(f"v{i}" for i in range(32))),   # 9  NEON v0..v31
    # SIMD&FP scalar of run-time-variable width (`<V><d>` forms): any of b/h/s/d/q.
    RegClass("SIMDFP",  tuple(f"{p}{i}" for p in "bhsdq" for i in range(32))),  # 10
    RegClass("ZREG",    tuple(f"z{i}" for i in range(32))),   # 11  SVE z0..z31
    RegClass("PREG",    tuple(f"p{i}" for i in range(16))),   # 12  SVE p0..p15
    RegClass("PREG_G",  tuple(f"p{i}" for i in range(8))),    # 13  governing p0..p7
    # SME ZA accumulator tile + its slices.
    RegClass("ZAREG",   ("za",) + tuple(f"za{i}" for i in range(16))),          # 14
]

# Symbolic ids for readability in the instruction table.
GPR64, GPR32, GPR64sp, GPR32sp = 0, 1, 2, 3
FPR8, FPR16, FPR32, FPR64, FPR128, VREG = 4, 5, 6, 7, 8, 9
SIMDFP, ZREG, PREG, PREG_G, ZAREG = 10, 11, 12, 13, 14


#  MARK: Value classes ─────────────────────────────────────────────────────────
# Allowed symbolic tokens for non-register operands — the value analogue of a
# register class. Attached to CONDCODE/BARRIER/etc operands so the validator can
# check `eq`/`sy`/`pow2`/... just like it checks register-class membership.
# These are architectural constants (don't vary per instruction).

_VALUE_CLASSES: list[ValueClass] = [
    ValueClass("cond", (                                        # 0  condition codes
        "eq", "ne", "cs", "hs", "cc", "lo", "mi", "pl", "vs", "vc",
        "hi", "ls", "ge", "lt", "gt", "le", "al", "nv",
    )),
    ValueClass("shiftkind", ("lsl", "lsr", "asr", "ror")),      # 1
    ValueClass("extendkind", (                                  # 2
        "uxtb", "uxth", "uxtw", "uxtx", "sxtb", "sxth", "sxtw", "sxtx",
    )),
    ValueClass("barrier", (                                     # 3
        "sy", "st", "ld", "ish", "ishst", "ishld",
        "nsh", "nshst", "nshld", "osh", "oshst", "oshld",
    )),
    ValueClass("prefetch", (                                    # 4
        "pldl1keep", "pldl1strm", "pldl2keep", "pldl2strm", "pldl3keep", "pldl3strm",
        "plil1keep", "plil1strm", "plil2keep", "plil2strm", "plil3keep", "plil3strm",
        "pstl1keep", "pstl1strm", "pstl2keep", "pstl2strm", "pstl3keep", "pstl3strm",
    )),
    ValueClass("pattern", (                                     # 5  SVE count pattern
        "pow2", "vl1", "vl2", "vl3", "vl4", "vl5", "vl6", "vl7", "vl8",
        "vl16", "vl32", "vl64", "vl128", "vl256", "mul4", "mul3", "all",
    )),
]

VC_COND, VC_SHIFT, VC_EXTEND, VC_BARRIER, VC_PREFETCH, VC_PATTERN = range(6)

# OperandType -> value-class id, applied by the XML parser to symbolic operands.
VALUE_CLASS_FOR_TYPE = {
    T.CONDCODE: VC_COND,
    T.SHIFT: VC_SHIFT,
    T.EXTEND: VC_EXTEND,
    T.BARRIER: VC_BARRIER,
    T.PREFETCH: VC_PREFETCH,
    T.PATTERN: VC_PATTERN,
}


#  MARK: Operand constructors ──────────────────────────────────────────────────

def reg(cls: int) -> Operand:
    return Operand(T.REGISTER, reg_class=cls)


def sreg(cls: int) -> Operand:
    """A shifted/extended register operand: target-specific type, still carries
    a reg_class (validates as a register, prints a precise message)."""
    return Operand(T.SHIFT, reg_class=cls)


def vec(arr: Arrangement = Arrangement.NONE) -> Operand:
    """A scalar NEON vector register (`v3.2d`). Base reg ∈ VREG; `.2d` etc. is
    an arrangement, NOT part of the register name — pass the allowed set in
    `arr` (NONE = any / defer)."""
    return Operand(T.REGISTER, reg_class=VREG, arrangement=arr)


def veclist(lo: int, hi: int, arr: Arrangement = Arrangement.NONE) -> Operand:
    """A register list `{v0.2d, v1.2d}`. `lo..hi` = allowed register count
    (ld1 multi = 1..4, ld2 = 2..2). Each element ∈ VREG."""
    return Operand(T.VECLIST, reg_class=VREG, list_len=(lo, hi), arrangement=arr)


IMM = Operand(T.IMMEDIATE)
FPIMM = Operand(T.FPIMM)
COND = Operand(T.CONDCODE)
LABEL = Operand(T.LABEL)
PCREL = Operand(T.PCREL)
BARRIER = Operand(T.BARRIER)
SYSREG = Operand(T.SYSREG)
SHIFT = Operand(T.SHIFT)        # bare shift amount modifier (no reg)
EXTEND = Operand(T.EXTEND)
PREFETCH = Operand(T.PREFETCH)


class AArch64Plugin(ArchPlugin):
    name = "aarch64"
    triple = "aarch64-unknown-linux-gnu"

    def build(self, ctx: BuildCtx) -> ArchTable:
        t = ArchTable(
            name=self.name,
            triple=self.triple,
            first_target_operand=FIRST_TARGET_OPERAND,
            reg_classes=list(_REG_CLASSES),
            value_classes=list(_VALUE_CLASSES),
        )

        # Source preference (all LLVM-free at build time):
        #   1. committed tblgen JSON  (sources/tblgen/aarch64.json.gz)
        #   2. fetched Arm A64 ISA XML (sources/aarch64-xml/)
        #   3. curated hand-written subset
        from pathlib import Path
        from .base import SOURCES

        tblgen = SOURCES / "tblgen" / "aarch64.json.gz"
        xml_dir = ctx.source_dir("aarch64-xml")

        if tblgen.exists():
            from ._llvm_json import parse_gz
            # tblgen supplies reg classes (LLVM names); value classes stay ours.
            t.instrs, t.reg_classes = parse_gz(tblgen, VALUE_CLASS_FOR_TYPE)
        elif xml_dir is not None:
            from ._arm_xml import parse_dir
            t.instrs = parse_dir(xml_dir, t.reg_class_index(), VALUE_CLASS_FOR_TYPE)
        else:
            from ._aarch64_instrs import build_instrs
            t.instrs = build_instrs()
        return t
