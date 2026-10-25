#!/usr/bin/env python3
"""Distill a raw `llvm-tblgen -dump-json` dump (stdin) into a small JSON (stdout)
holding ONLY what `_llvm_json.py` needs. Raw AArch64 dumps are ~50-100 MB; this
+ gzip brings the committed file to a few hundred KB.

Keeps: the `!instanceof` index for the kinds we read, plus the full records for
Instructions and the operand/register/feature defs they reference. Drops
schedules, DAG-pattern-only records, pseudocode, etc.
"""
import json
import sys

KEEP_KINDS = (
    "Instruction",
    "RegisterClass",
    "RegisterOperand",
    "Register",
    "Operand",
    "AsmOperandClass",
    "SubtargetFeature",
    "Predicate",
)


def main() -> None:
    j = json.load(sys.stdin)
    inst = j.get("!instanceof", {})

    keep_defs: set[str] = set()
    for k in KEEP_KINDS:
        keep_defs.update(inst.get(k, []))

    out = {"!instanceof": {k: inst.get(k, []) for k in KEEP_KINDS}}
    for d in keep_defs:
        rec = j.get(d)
        if rec is not None:
            out[d] = rec

    json.dump(out, sys.stdout, separators=(",", ":"))


if __name__ == "__main__":
    main()
