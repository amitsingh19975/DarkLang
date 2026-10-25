"""AArch64 instruction table — the big list, split out to keep `aarch64.py`
(plugin + register classes + operand constructors) readable.

Not an arch module itself (leading `_` → skipped by plugin discovery); imported
by `aarch64.py`. Register classes, ids, and operand constructors are imported
from `aarch64` — this file is ONLY the encoding forms.

── PICK UP HERE: add encoding forms. One `Instr` per form. ──
"""
from __future__ import annotations

from dataclasses import replace

from core.flags import bit
from core.optype import Arrangement, arrangements
from core.schema import Instr

from .aarch64 import (
    reg, vec, veclist,
    IMM, COND, LABEL,
    GPR64, GPR32, GPR64sp, GPR32sp, VREG,
)

# ── flag shorthands ───────────────────────────────────────────────────────────
COMM = bit("IS_COMMUTABLE")
TERM = bit("IS_TERM")
BR = bit("IS_BRANCH")
CALL = bit("IS_CALL")
RET = bit("IS_RETURN")
LOAD = bit("MAY_LOAD")
STORE = bit("MAY_STORE")
CMP = bit("IS_COMPARE")
BARR = bit("IS_BARRIER")
INDBR = bit("IS_INDIRECT_BR")
FPEXC = bit("MAY_RAISE_FP_EXC")
MOVIMM = bit("IS_MOVE_IMM")

NZCV = ("nzcv",)


def build_instrs() -> list[Instr]:
    """Return the full instruction list (one Instr per encoding form)."""
    instrs: list[Instr] = [
        # ─ moves ─
        Instr("MOVr64", "mov", 1, (reg(GPR64), reg(GPR64)), MOVIMM, (), ()),
        Instr("MOVr32", "mov", 1, (reg(GPR32), reg(GPR32)), MOVIMM, (), ()),
        Instr("MOVZ64", "movz", 1, (reg(GPR64), IMM), MOVIMM, (), ()),
        Instr("MOVK64", "movk", 1, (reg(GPR64), IMM), 0, (), ()),

        # ─ arithmetic (rr and ri forms; flag-setting variants) ─
        Instr("ADDrr64", "add", 1, (reg(GPR64sp), reg(GPR64sp), reg(GPR64)), COMM, (), ()),
        Instr("ADDri64", "add", 1, (reg(GPR64sp), reg(GPR64sp), IMM), 0, (), ()),
        Instr("ADDrr32", "add", 1, (reg(GPR32sp), reg(GPR32sp), reg(GPR32)), COMM, (), ()),
        Instr("ADDSrr64", "adds", 1, (reg(GPR64), reg(GPR64), reg(GPR64)), COMM, NZCV, ()),
        Instr("ADDSri64", "adds", 1, (reg(GPR64), reg(GPR64sp), IMM), 0, NZCV, ()),
        Instr("SUBrr64", "sub", 1, (reg(GPR64sp), reg(GPR64sp), reg(GPR64)), 0, (), ()),
        Instr("SUBri64", "sub", 1, (reg(GPR64sp), reg(GPR64sp), IMM), 0, (), ()),
        Instr("SUBSrr64", "subs", 1, (reg(GPR64), reg(GPR64), reg(GPR64)), 0, NZCV, ()),

        # ─ compares (no def, write flags) ─
        Instr("CMPrr64", "cmp", 0, (reg(GPR64), reg(GPR64)), CMP, NZCV, ()),
        Instr("CMPri64", "cmp", 0, (reg(GPR64sp), IMM), CMP, NZCV, ()),

        # ─ logical ─
        Instr("ANDrr64", "and", 1, (reg(GPR64), reg(GPR64), reg(GPR64)), COMM, (), ()),
        Instr("ORRrr64", "orr", 1, (reg(GPR64), reg(GPR64), reg(GPR64)), COMM, (), ()),
        Instr("EORrr64", "eor", 1, (reg(GPR64), reg(GPR64), reg(GPR64)), COMM, (), ()),

        # ─ mul / madd ─
        Instr("MULrr64", "mul", 1, (reg(GPR64), reg(GPR64), reg(GPR64)), COMM, (), ()),
        Instr("MADD64", "madd", 1, (reg(GPR64), reg(GPR64), reg(GPR64), reg(GPR64)), 0, (), ()),

        # ─ loads / stores (base must be SP-capable GPR64sp) ─
        Instr("LDRui64", "ldr", 1, (reg(GPR64), reg(GPR64sp), IMM), LOAD, (), ()),
        Instr("STRui64", "str", 0, (reg(GPR64), reg(GPR64sp), IMM), STORE, (), ()),

        # ─ address computation ─
        Instr("ADR", "adr", 1, (reg(GPR64), LABEL), 0, (), ()),
        Instr("ADRP", "adrp", 1, (reg(GPR64), LABEL), 0, (), ()),

        # ─ branches ─
        Instr("B", "b", 0, (LABEL,), TERM | BR | BARR, (), ()),
        Instr("BCC", "b.cc", 0, (COND, LABEL), TERM | BR, (), NZCV),
        Instr("CBZ64", "cbz", 0, (reg(GPR64), LABEL), TERM | BR, (), ()),
        Instr("CBNZ64", "cbnz", 0, (reg(GPR64), LABEL), TERM | BR, (), ()),
        Instr("BL", "bl", 0, (LABEL,), CALL, (), ()),        # writes lr implicitly
        Instr("BLr", "blr", 0, (reg(GPR64),), CALL | INDBR, (), ()),
        Instr("BR", "br", 0, (reg(GPR64),), TERM | BR | INDBR | BARR, (), ()),
        Instr("RET", "ret", 0, (), TERM | RET, (), ()),
        Instr("NOP", "nop", 0, (), 0, (), ()),

        # ─ NEON: scalar arranged vector regs (v0.2d etc.) ─
        # `add v0.2d, v1.2d, v2.2d` — all three must be .2d.
        Instr("ADDv2d", "add", 1,
              (vec(Arrangement.D2), vec(Arrangement.D2), vec(Arrangement.D2)),
              COMM, (), ()),
        # `fadd v0.4s, v1.4s, v2.4s`
        Instr("FADDv4s", "fadd", 1,
              (vec(Arrangement.S4), vec(Arrangement.S4), vec(Arrangement.S4)),
              COMM | FPEXC, (), ()),

        # ─ NEON: register-list loads/stores ({v0.2d, v1.2d}) ─
        # ld1 takes 1..4 vector regs; ld2 exactly 2.
        Instr("LD1", "ld1", 1,
              (veclist(1, 4, arrangements("8b", "16b", "2d", "4s")), reg(GPR64sp)),
              LOAD, (), ()),
        Instr("LD2", "ld2", 1,
              (veclist(2, 2, arrangements("2d", "4s")), reg(GPR64sp)),
              LOAD, (), ()),
        Instr("TBL1", "tbl", 1,
              (vec(Arrangement.B16), veclist(1, 1, Arrangement.B16), vec(Arrangement.B16)),
              0, (), ()),
    ]

    # Implicit clobbers that aren't NZCV: bl/blr write the link register.
    _add_implicit_defs(instrs, {"bl", "blr"}, ("lr",))
    return instrs


def _add_implicit_defs(
    instrs: list[Instr], mnemonics: set[str], regs: tuple[str, ...]
) -> None:
    """Union `regs` into implicit_defs of every form of each mnemonic."""
    for i, ins in enumerate(instrs):
        if ins.mnemonic in mnemonics:
            merged = tuple(dict.fromkeys((*ins.implicit_defs, *regs)))
            instrs[i] = replace(ins, implicit_defs=merged)
