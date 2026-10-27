#!/usr/bin/env python3
"""Khronos SPIR-V grammar (spirv.core.grammar.json) -> out/spirv.table.

SPIR-V is not an LLVM table: the assembly is result-first and LLVM's SPIR-V backend has no assembler,
so the instruction set comes from Khronos' own machine-readable grammar (SPIRV-Headers). The output
is a line-oriented text file the Rust side parses on first use:

    # spirv <major>.<minor> rev <revision>
    @enum StorageClass UniformConstant Input Uniform ...        value enum: one enumerant word
    @bits ImageOperands None Bias Lod ...                       bit enum: words, or a number
    OpIAdd 128 Arithmetic IdResultType IdResult IdRef IdRef     an instruction: name, opcode, class, operands
    OpSwitch 251 Control-Flow IdRef IdRef (LiteralInteger IdRef)*

An operand kind may end in `?` (zero or one) or `*` (any number); a parenthesised group repeats as a
unit. A kind whose enumerants take parameters of their own (Decoration, ExecutionMode, ...) is written
`^Kind`, which means "the enumerant, then any parameters": the instruction then accepts more operands.

Fetch the grammar:  curl -O https://raw.githubusercontent.com/KhronosGroup/SPIRV-Headers/main/include/spirv/unified1/spirv.core.grammar.json
Run:                python3 tools/spirv_table.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
GRAMMAR = HERE / "sources" / "spirv.core.grammar.json"
OUT = HERE / "out" / "spirv.table"


def main() -> None:
    g = json.loads(GRAMMAR.read_text())
    kinds = {k["kind"]: k for k in g["operand_kinds"]}
    lines = [f"# spirv {g['major_version']}.{g['minor_version']} rev {g['revision']}"]

    def parameterised(kind: str) -> bool:
        k = kinds.get(kind)
        return bool(k) and any(e.get("parameters") for e in k.get("enumerants", []))

    for k in g["operand_kinds"]:
        if k["category"] in ("ValueEnum", "BitEnum"):
            words = [e["enumerant"] for e in k["enumerants"]]
            tag = "@bits" if k["category"] == "BitEnum" else "@enum"
            lines.append(f"{tag} {k['kind']} " + " ".join(dict.fromkeys(words)))

    def expand(kind: str) -> str:
        k = kinds.get(kind)
        if k and k["category"] == "Composite":
            return "(" + " ".join(expand(b) for b in k["bases"]) + ")"
        return ("^" if parameterised(kind) else "") + kind

    for ins in sorted(g["instructions"], key=lambda i: (i["opcode"], i["opname"])):
        ops = []
        for o in ins.get("operands", []):
            e = expand(o["kind"])
            q = o.get("quantifier", "")
            ops.append(e + q)
        lines.append(f"{ins['opname']} {ins['opcode']} {ins.get('class', 'Miscellaneous').replace(' ', '-')} " + " ".join(ops))
    OUT.write_text("\n".join(lines) + "\n")
    print(f"{OUT.name}: {len(g['instructions'])} instructions, {sum(1 for l in lines if l[0] == '@')} enums")


if __name__ == "__main__":
    main()
