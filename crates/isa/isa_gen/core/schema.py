"""Normalized ISA schema — the contract between arch plugins and the packer.

Mirrors the Rust types (`McInstrDesc`, `McOperandInfo`, `McRegClass`,
`McContext`). Plugins produce an `ArchTable`; the core never sees LLVM.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .optype import Arrangement, OperandRole, OperandType


@dataclass(frozen=True)
class Operand:
    """One explicit operand. Stored in CANONICAL order: defs first, then uses —
    NOT the target's native asm order. `role` makes dst-ness explicit."""

    type: OperandType
    role: OperandRole = OperandRole.USE
    reg_class: int | None = None    # index into ArchTable.reg_classes (register ops)
    value_class: int | None = None  # index into ArchTable.value_classes (symbolic ops:
    #                                 the allowed token set, e.g. CONDCODE -> {eq,ne,...})
    tied_to: int | None = None      # index of the operand this is tied to (RMW)
    # IMMEDIATE operands: the range the encoding holds, packed as
    # bits(7) | scale_log2(3) << 7 | kind(2) << 10 (kind 1 unsigned, 2 signed). None = any.
    imm_range: int | None = None

    # ── vector extras (only meaningful for REGISTER / VECLIST operands) ───────
    # Number of registers in a list operand, (min, max). None = unconstrained
    # (defer to lowering). For a scalar vector reg leave as None; for `{v0}` use
    # (1, 1); for `ld1 {v0-v3}` use (1, 4).
    list_len: tuple[int, int] | None = None
    # Allowed NEON arrangements (`.2d`, `.8b`, ...). NONE = unconstrained.
    arrangement: Arrangement = Arrangement.NONE


@dataclass(frozen=True)
class Instr:
    """One real machine instruction (no pseudo/meta — filtered at build)."""

    llvm_name: str            # disambiguates encoding variants, e.g. "ADDXri"
    mnemonic: str             # assembly mnemonic, e.g. "add"
    num_defs: int
    operands: tuple[Operand, ...]
    flags: int                # bitset over core.flags.FLAGS
    implicit_defs: tuple[str, ...]  # physical reg names (LLVM casing)
    implicit_uses: tuple[str, ...]
    features: tuple[str, ...] = ()  # required CPU features/extensions
    #                                 (e.g. "sve", "neon", "sme2", "v8.2")


@dataclass(frozen=True)
class RegClass:
    name: str
    regs: tuple[str, ...]     # physical reg names, LLVM casing


@dataclass(frozen=True)
class ValueClass:
    """Allowed symbolic tokens for a non-register operand — the value analogue of
    a RegClass. e.g. name="cond", values=("eq","ne","cs",...). Empty values =
    open set (any token accepted, e.g. system registers)."""

    name: str
    values: tuple[str, ...]


@dataclass
class ArchTable:
    name: str                 # blob key / filename stem, e.g. "aarch64"
    triple: str               # e.g. "aarch64-unknown-linux-gnu"
    first_target_operand: int
    instrs: list[Instr] = field(default_factory=list)   # index == opcode
    reg_classes: list[RegClass] = field(default_factory=list)
    value_classes: list[ValueClass] = field(default_factory=list)

    def reg_class_index(self) -> dict[str, int]:
        """name -> index, for `refine()` overrides. Names are unique."""
        return {rc.name: i for i, rc in enumerate(self.reg_classes)}

    def value_class_index(self) -> dict[str, int]:
        """name -> index for value classes."""
        return {vc.name: i for i, vc in enumerate(self.value_classes)}

    def add_reg_class(self, name: str, regs: tuple[str, ...]) -> int:
        """Append a synthetic reg class (subset LLVM doesn't model); returns
        its index so an operand can point at it."""
        self.reg_classes.append(RegClass(name, regs))
        return len(self.reg_classes) - 1
