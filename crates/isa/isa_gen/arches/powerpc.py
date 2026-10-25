"""PowerPC — tblgen-sourced. Thin: reg classes from tblgen JSON."""
from __future__ import annotations

from core.optype import FIRST_TARGET_OPERAND
from core.schema import ArchTable

from .base import ArchPlugin, BuildCtx, SOURCES


class PowerPCPlugin(ArchPlugin):
    name = "powerpc"
    triple = "powerpc64-unknown-linux-gnu"

    def build(self, ctx: BuildCtx) -> ArchTable:
        t = ArchTable(self.name, self.triple, FIRST_TARGET_OPERAND)
        tblgen = SOURCES / "tblgen" / "powerpc.json.gz"
        if tblgen.exists():
            from ._llvm_json import parse_gz
            t.instrs, t.reg_classes = parse_gz(tblgen)
        return t
