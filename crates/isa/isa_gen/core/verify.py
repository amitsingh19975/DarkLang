"""Schema validation — fail loud before packing a bad blob."""
from __future__ import annotations

from .optype import OperandRole
from .schema import ArchTable


class VerifyError(Exception):
    pass


def check(table: ArchTable) -> None:
    errs: list[str] = []

    if not table.name:
        errs.append("arch name is empty")
    if not table.triple:
        errs.append("triple is empty")
    if not table.instrs:
        errs.append("no instructions")

    n_classes = len(table.reg_classes)
    n_vclasses = len(table.value_classes)
    reg_names: set[str] = set()
    for rc in table.reg_classes:
        if not rc.name:
            errs.append("reg class with empty name")
        reg_names.update(rc.regs)

    seen_llvm: set[str] = set()
    for i, ins in enumerate(table.instrs):
        where = f"instr[{i}] {ins.llvm_name!r}"
        if not ins.mnemonic:
            errs.append(f"{where}: empty mnemonic (pseudo/meta not filtered?)")
        if ins.llvm_name in seen_llvm:
            errs.append(f"{where}: duplicate llvm_name")
        seen_llvm.add(ins.llvm_name)
        if ins.num_defs > len(ins.operands):
            errs.append(
                f"{where}: num_defs {ins.num_defs} > operands {len(ins.operands)}"
            )
        # Canonical form: the first num_defs operands are defs (DEF/DEF_USE),
        # the rest are uses. This is what lets every arch share one IR syntax.
        for j, op in enumerate(ins.operands):
            is_def = op.role in (OperandRole.DEF, OperandRole.DEF_USE)
            if j < ins.num_defs and not is_def:
                errs.append(f"{where}: operand[{j}] in def range but role={op.role.name}")
            if j >= ins.num_defs and is_def:
                errs.append(f"{where}: operand[{j}] is a use but role={op.role.name}")
        for j, op in enumerate(ins.operands):
            if op.reg_class is not None and not (0 <= op.reg_class < n_classes):
                errs.append(f"{where}: operand[{j}] reg_class {op.reg_class} OOB")
            if op.value_class is not None and not (0 <= op.value_class < n_vclasses):
                errs.append(f"{where}: operand[{j}] value_class {op.value_class} OOB")
            if op.reg_class is not None and op.value_class is not None:
                errs.append(f"{where}: operand[{j}] has both reg_class and value_class")
            if op.tied_to is not None and not (0 <= op.tied_to < len(ins.operands)):
                errs.append(f"{where}: operand[{j}] tied_to {op.tied_to} OOB")
            if op.list_len is not None:
                lo, hi = op.list_len
                if not (1 <= lo <= hi <= 255):
                    errs.append(f"{where}: operand[{j}] list_len {op.list_len} invalid")
            if int(op.arrangement) & ~0xFF:
                errs.append(f"{where}: operand[{j}] arrangement mask > u8")
        for r in (*ins.implicit_defs, *ins.implicit_uses):
            if not r:
                errs.append(f"{where}: empty implicit reg name")

    if errs:
        raise VerifyError(
            f"{table.name}: {len(errs)} schema error(s):\n  "
            + "\n  ".join(errs[:50])
            + ("\n  ..." if len(errs) > 50 else "")
        )
