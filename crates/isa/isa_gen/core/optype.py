"""Operand-type ABI. Mirrors `McOperandInfo` TYPE_* consts on the Rust side.

We OWN this ABI (like flags). Two tiers:

  Generic (< FIRST_TARGET) — LLVM's own low OperandType values:
      UNKNOWN, IMMEDIATE, REGISTER, MEMORY, PCREL
  Target categories (>= FIRST_TARGET) — semantic kinds we name so the parser
      can produce PRECISE diagnostics (e.g. "expected condition code, found
      immediate") and cross-check the syntactic operand kind:
      TARGET (opaque), CONDCODE, LABEL, BARRIER, SHIFT, EXTEND, SYSREG,
      FPIMM, VECLIST, PREFETCH

Every target category is `>= FIRST_TARGET`, so the existing `operand_type >=
first_target_operand` check still identifies them all as target-specific — the
permissive validation path is unchanged. The distinct values are additive: they
let the validator tighten messages without breaking the coarse check.

Nothing is folded into UNKNOWN. UNKNOWN(0) is only produced when LLVM reports
OPERAND_UNKNOWN; the validator treats it as "accepts immediate".

Type and reg_class are stored INDEPENDENTLY: a shifted/extended-register
operand is `SHIFT`/`EXTEND` (target) *with* a reg_class.
"""
from enum import IntEnum, IntFlag


class Arrangement(IntFlag):
    """NEON vector arrangement specifiers, as a u8 bitmask. An operand may allow
    a SET of arrangements; the parser checks the written `.2d`/`.8b`/... suffix
    against it. `NONE` (0) means "unconstrained" (defer to lowering)."""

    NONE = 0
    B8 = 1 << 0     # .8b
    B16 = 1 << 1    # .16b
    H4 = 1 << 2     # .4h
    H8 = 1 << 3     # .8h
    S2 = 1 << 4     # .2s
    S4 = 1 << 5     # .4s
    D1 = 1 << 6     # .1d
    D2 = 1 << 7     # .2d


# Suffix string -> flag, for authoring convenience and parser cross-check.
ARRANGEMENT_BY_SUFFIX = {
    "8b": Arrangement.B8, "16b": Arrangement.B16,
    "4h": Arrangement.H4, "8h": Arrangement.H8,
    "2s": Arrangement.S2, "4s": Arrangement.S4,
    "1d": Arrangement.D1, "2d": Arrangement.D2,
}


def arrangements(*suffixes: str) -> Arrangement:
    """`arrangements("2d","4s")` -> combined mask."""
    m = Arrangement.NONE
    for s in suffixes:
        m |= ARRANGEMENT_BY_SUFFIX[s.lstrip(".")]
    return m


class OperandRole(IntEnum):
    """Read/write role of an operand — the arch-neutral definition of "dst".

    Makes destination-ness EXPLICIT rather than positional, so one canonical IR
    syntax works across arches whose native asm order differs (ARM/RISC-V
    dst-first, x86 AT&T dst-last) and whose dsts may be read-modify-write
    (x86 `add eax, ebx` → eax is DEF_USE). The IR always renders defs on the
    left of `=`, uses on the right, regardless of the target's asm order.
    """

    USE = 0       # read-only source
    DEF = 1       # write-only destination
    DEF_USE = 2   # read-modify-write (tied dst == a src)


class OperandType(IntEnum):
    # ── generic (< FIRST_TARGET), match LLVM MCOI low values ──────────────────
    UNKNOWN = 0
    IMMEDIATE = 1
    REGISTER = 2
    MEMORY = 3
    PCREL = 4
    # ── target-specific categories (>= FIRST_TARGET) ──────────────────────────
    TARGET = 5      # opaque / uncategorized target modifier
    CONDCODE = 6    # condition code / predicate (eq, ne, lt, ...)
    LABEL = 7       # branch / symbol label target
    BARRIER = 8     # memory-barrier option (sy, ish, nshst, ...)
    SHIFT = 9       # shift modifier (lsl/lsr/asr/ror #n)
    EXTEND = 10     # extend modifier (uxtb, sxtw, ...)
    SYSREG = 11     # system register (mrs/msr operand)
    FPIMM = 12      # floating-point immediate
    VECLIST = 13    # vector register list ({v0.2d, v1.2d})
    PREFETCH = 14   # prefetch operation (pldl1keep, ...)
    PREDICATE = 15  # SVE predicate register (p0-p15, governing/data)
    INDEX = 16      # vector element / lane index (imm-like: v0.d[1] -> 1)
    PATTERN = 17    # SVE count pattern (pow2, vl1, all, ...)
    ENUM = 18       # generic symbolic enum operand (carries a value_class:
    #                 RISC-V rounding mode, x86 rounding control, ...)


# Cutoff for target-specific operands. Rust exposes it as
# `McContext::first_target_operand`; `operand_type >= first_target_operand`
# holds for exactly TARGET and every named category above it.
FIRST_TARGET_OPERAND = int(OperandType.TARGET)


def is_target(t: OperandType) -> bool:
    return int(t) >= FIRST_TARGET_OPERAND
