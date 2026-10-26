"""Targets with no arch-specific value classes: thin tblgen-sourced plugins.

Register classes and instruction forms come from the distilled tblgen JSON; nothing else is
hand-written. An architecture that needs symbolic operand enums (rounding modes, barriers) gets
its own module instead, as `riscv64.py` does.
"""
from __future__ import annotations

from core.optype import FIRST_TARGET_OPERAND
from core.schema import ArchTable

from .base import ArchPlugin, BuildCtx, SOURCES

# blob key, triple. BPF and Hexagon are left out: their assembly is infix (`r1 += r2`,
# `r0 = add(r1, r2)`), which the mnemonic-first asm grammar cannot express.
_TARGETS = [
    ("sparc", "sparcv9-unknown-linux-gnu"),
    ("systemz", "s390x-unknown-linux-gnu"),
    ("avr", "avr-unknown-none"),
    ("msp430", "msp430-unknown-none"),
    ("lanai", "lanai-unknown-none"),
    ("xcore", "xcore-unknown-none"),
    ("ve", "ve-unknown-linux-gnu"),
    ("loongarch", "loongarch64-unknown-linux-gnu"),
    ("arm", "armv7-unknown-linux-gnueabihf"),
    ("ptx", "nvptx64-nvidia-cuda"),
    ("wasm", "wasm32-unknown-unknown"),
    ("amdgcn", "amdgcn-amd-amdhsa"),
]


def _plugin(key: str, triple: str) -> type:
    def build(self, ctx: BuildCtx) -> ArchTable:
        t = ArchTable(self.name, self.triple, FIRST_TARGET_OPERAND)
        tblgen = SOURCES / "tblgen" / f"{self.name}.json.gz"
        if tblgen.exists():
            from ._llvm_json import parse_gz
            t.instrs, t.reg_classes = parse_gz(tblgen)
            # a few records (NVPTX comments, line-continuation markers) have no mnemonic
            t.instrs = [i for i in t.instrs if i.mnemonic[:1].isalpha()]
        return t

    return type(f"{key.title()}Plugin", (ArchPlugin,), {"name": key, "triple": triple, "build": build})


for _key, _triple in _TARGETS:
    globals()[f"{_key.title()}Plugin"] = _plugin(_key, _triple)
