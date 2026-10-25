"""RISC-V (rv64) — tblgen-sourced. Thin: register classes come from the tblgen
JSON; value classes are arch constants defined here.
"""
from __future__ import annotations

from core.optype import FIRST_TARGET_OPERAND, OperandType as T
from core.schema import ArchTable, ValueClass

from .base import ArchPlugin, BuildCtx, SOURCES

# RISC-V symbolic operand enums.
_VALUE_CLASSES = [
    ValueClass("rm", ("rne", "rtz", "rdn", "rup", "rmm", "dyn")),  # 0 rounding mode
    ValueClass("fence", ("i", "o", "r", "w")),                     # 1 fence flags
]
VC_RM, VC_FENCE = 0, 1

VALUE_CLASS_FOR_TYPE: dict = {}

# Arch-specific operand classes -> (OperandType, value_class).
OP_CLASS_MAP = {
    "frmarg": (T.ENUM, VC_RM),   # rounding mode operand -> rm value class
}


class Riscv64Plugin(ArchPlugin):
    name = "riscv64"
    triple = "riscv64-unknown-elf"

    def build(self, ctx: BuildCtx) -> ArchTable:
        t = ArchTable(self.name, self.triple, FIRST_TARGET_OPERAND,
                      value_classes=list(_VALUE_CLASSES))
        tblgen = SOURCES / "tblgen" / "riscv64.json.gz"
        if tblgen.exists():
            from ._llvm_json import parse_gz
            t.instrs, t.reg_classes = parse_gz(tblgen, VALUE_CLASS_FOR_TYPE, OP_CLASS_MAP)
        return t
