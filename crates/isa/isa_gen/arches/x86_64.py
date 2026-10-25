"""x86-64 — tblgen-sourced. Thin: register classes come from the tblgen JSON;
value classes are arch constants here.

Note: LLVM x86 AsmString is AT&T (dst-last), but operands come from
Out/InOperandList (semantic), so roles/order are correct regardless of syntax.
"""
from __future__ import annotations

from core.optype import FIRST_TARGET_OPERAND, OperandType as T
from core.schema import ArchTable, ValueClass

from .base import ArchPlugin, BuildCtx, SOURCES

# x86 symbolic operand enums (condition is encoded in the mnemonic, not an
# operand, so no cond value-class here).
_VALUE_CLASSES = [
    ValueClass("segment", ("cs", "ds", "es", "fs", "gs", "ss")),  # 0
    ValueClass("roundmode", ("rn", "rd", "ru", "rz")),            # 1 SSE/AVX rounding
]
VC_SEGMENT, VC_ROUNDMODE = 0, 1

VALUE_CLASS_FOR_TYPE: dict = {}

OP_CLASS_MAP = {
    "AVX512RC": (T.ENUM, VC_ROUNDMODE),  # AVX-512 rounding control
}


class X86_64Plugin(ArchPlugin):
    name = "x86_64"
    triple = "x86_64-unknown-linux-gnu"

    def build(self, ctx: BuildCtx) -> ArchTable:
        t = ArchTable(self.name, self.triple, FIRST_TARGET_OPERAND,
                      value_classes=list(_VALUE_CLASSES))
        tblgen = SOURCES / "tblgen" / "x86_64.json.gz"
        if tblgen.exists():
            from ._llvm_json import parse_gz
            t.instrs, t.reg_classes = parse_gz(tblgen, VALUE_CLASS_FOR_TYPE, OP_CLASS_MAP)
        return t
