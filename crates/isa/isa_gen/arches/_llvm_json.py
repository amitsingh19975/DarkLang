"""Universal parser for distilled `llvm-tblgen -dump-json` data (gzipped).

ONE parser for every LLVM target — the JSON shape is uniform across
arm/x86/riscv/... So a new arch is: define its value-classes + wire this parser.
LLVM is a build-time-only data source; the committed `.json.gz` carries no
runtime/link dependency.

Returns (instrs, reg_classes): reg classes are built FROM the JSON (LLVM names:
GPR64/FPR128/ZPR/PPR/...). The plugin supplies value-classes and the
OperandType->value_class map.

STATUS: structurally complete; operand-class classification + feature mapping
need validation against a real distilled dump (same iterate-against-data process
the XML parser went through). Markers below call out the spots to confirm.
"""
from __future__ import annotations

import gzip
import json
import re
from dataclasses import replace
from pathlib import Path

from core.flags import any_modeled, bit
from core.optype import OperandRole, OperandType as T
from core.schema import Instr, Operand, RegClass

# ── flags: LLVM bool field -> our flag bit (mirrors InstrInfoEmitter) ──────────
_BOOL_TO_FLAG = {
    "mayLoad": "MAY_LOAD", "mayStore": "MAY_STORE", "isCall": "IS_CALL",
    "isBranch": "IS_BRANCH", "isReturn": "IS_RETURN", "isTerminator": "IS_TERM",
    "isBarrier": "IS_BARRIER", "isCompare": "IS_COMPARE", "isTrap": "IS_TRAP",
    "mayRaiseFPException": "MAY_RAISE_FP_EXC", "isConvergent": "IS_CONVERGENT",
    "isIndirectBranch": "IS_INDIRECT_BR", "hasOptionalDef": "HAS_OPT_DEF",
    "hasDelaySlot": "HAS_DELAY_SLOT", "isCommutable": "IS_COMMUTABLE",
    "isMoveImm": "IS_MOVE_IMM",
}


def parse_gz(path: Path, vc_for_type: dict | None = None,
             op_class_map: dict | None = None
             ) -> tuple[list[Instr], list[RegClass]]:
    """`vc_for_type`: {OperandType: value_class_idx} to stamp symbolic operands.
    `op_class_map`: {operand-class-def-name: (OperandType, value_class_idx|None)}
    for arch-specific operands (frmarg -> ENUM+rm, AVX512RC -> ENUM+roundmode)."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        j = json.load(f)
    inst = j.get("!instanceof", {})
    vc_for_type = vc_for_type or {}

    reg_classes, rc_index = _reg_classes(j, inst)
    cls = _OperandClassifier(j, inst, rc_index, op_class_map or {})

    instrs: list[Instr] = []
    for name in inst.get("Instruction", []):
        rec = j.get(name, {})
        if not _is_real(rec):
            continue
        operands, num_defs = _operands(rec, cls)
        # canonical roles: first num_defs are DEF; stamp value-classes (unless the
        # operand already carries one from an op_class_map override).
        stamped = []
        for i, op in enumerate(operands):
            role = OperandRole.DEF if i < num_defs else OperandRole.USE
            vc = op.value_class if op.value_class is not None else vc_for_type.get(op.type)
            stamped.append(replace(op, role=role, value_class=vc))
        operands = tuple(stamped)
        instrs.append(Instr(
            llvm_name=name,
            mnemonic=_mnemonic(rec),
            num_defs=num_defs,
            operands=operands,
            flags=_flags(rec),
            implicit_defs=_regs(rec, "Defs", j),
            implicit_uses=_regs(rec, "Uses", j),
            features=_features(rec),
        ))
    return instrs, reg_classes


# ── instruction filtering + basic fields ──────────────────────────────────────

def _truthy(rec: dict, field: str) -> bool:
    v = rec.get(field, 0)
    return bool(v) and v != "?"


def _is_real(rec: dict) -> bool:
    """Real machine instruction only — drop pseudo/meta/codegen-only and any
    record with no assembly form."""
    if _truthy(rec, "isPseudo") or _truthy(rec, "isCodeGenOnly") \
            or _truthy(rec, "isMeta") or _truthy(rec, "isAsmParserOnly"):
        return False
    return bool((rec.get("AsmString") or "").strip())


def _mnemonic(rec: dict) -> str:
    asm = (rec.get("AsmString") or "").replace("\\t", " ").replace("\t", " ")
    # x86 `{...}` groups are either `{att|intel}` alternations (keep the Intel
    # side, after `|`) or `{q}`-style size markers (drop). Some ops (CBW/CDQ)
    # have their whole mnemonic inside such an alternation.
    def pick(m: re.Match) -> str:
        inner = m.group(1)
        return inner.rsplit("|", 1)[1] if "|" in inner else ""
    asm = re.sub(r"\{([^{}]*)\}", pick, asm).strip()
    if not asm:
        return ""
    tok = asm.split()[0]
    tok = tok.split("$", 1)[0]        # drop operand placeholder: "b.$cond" -> "b."
    return tok.strip("{}. ").lower()


def _flags(rec: dict) -> int:
    f = 0
    for field, name in _BOOL_TO_FLAG.items():
        if _truthy(rec, field):
            f |= bit(name)
    if _truthy(rec, "hasSideEffects") and not any_modeled(f):
        f |= bit("UNMODELED")
    return f


def _features(rec: dict) -> tuple[str, ...]:
    """From the instruction's `Predicates` (HasSVE/HasNEON/...).
    VALIDATE: confirm predicate def-name -> feature normalization on real data."""
    out: list[str] = []
    for p in rec.get("Predicates", []):
        n = p.get("def") if isinstance(p, dict) else p
        if not n or not n.startswith("Has"):
            continue
        feat = n[3:].lower().replace("v8_", "v8.").replace("v9_", "v9.")
        if feat not in out:
            out.append(feat)
    return tuple(out)


def _regs(rec: dict, field: str, j: dict) -> tuple[str, ...]:
    out: list[str] = []
    for m in rec.get(field, []):
        n = m.get("def") if isinstance(m, dict) else m
        if n:
            out.append(_reg_name(j, n))
    return tuple(out)


def _reg_name(j: dict, reg_def: str) -> str:
    rec = j.get(reg_def, {})
    for fld in ("AsmName", "Name"):
        v = rec.get(fld)
        if isinstance(v, str) and v:
            return v
    return reg_def


# ── register classes ───────────────────────────────────────────────────────────

def _reg_classes(j: dict, inst: dict) -> tuple[list[RegClass], dict[str, int]]:
    reg_class_names = set(inst.get("RegisterClass", []))
    classes: list[RegClass] = []
    index: dict[str, int] = {}
    for name in inst.get("RegisterClass", []):
        regs = _expand_members(j, name, reg_class_names, set())
        index[name] = len(classes)
        # dedup preserving order
        classes.append(RegClass(name, tuple(dict.fromkeys(regs))))
    return classes, index


def _expand_members(j: dict, rc_name: str, reg_class_names: set, seen: set) -> list[str]:
    """Expand a RegisterClass's MemberList to asm reg names."""
    if rc_name in seen:
        return []
    seen.add(rc_name)
    ml = j.get(rc_name, {}).get("MemberList")
    return _expand_dag(j, ml, reg_class_names, seen)


def _expand_dag(j: dict, dag, reg_class_names: set, seen: set) -> list[str]:
    """Expand a MemberList dag value: `(add ...)` (union of sub-classes, regs,
    and nested dags) or `(sequence "X%u", a, b[, s])` (pattern)."""
    if not isinstance(dag, dict) or dag.get("kind") != "dag":
        return []
    op = dag.get("operator")
    op_name = op.get("def") if isinstance(op, dict) else None
    args = dag.get("args", [])

    if op_name == "sequence":
        vals = [a[0] if isinstance(a, list) else a for a in args]
        if len(vals) >= 3 and isinstance(vals[0], str):
            fmt = vals[0].replace("%u", "%d")
            start, end = int(vals[1]), int(vals[2])
            step = int(vals[3]) if len(vals) > 3 else 1
            return [_reg_name(j, fmt % i) for i in range(start, end + 1, step)]
        return []

    out: list[str] = []
    for arg in args:
        node = arg[0] if isinstance(arg, list) else arg
        if isinstance(node, dict) and node.get("kind") == "dag":
            out.extend(_expand_dag(j, node, reg_class_names, seen))  # nested
            continue
        n = node.get("def") if isinstance(node, dict) else None
        if not n:
            continue
        if n in reg_class_names:
            out.extend(_expand_members(j, n, reg_class_names, seen))
        else:
            out.append(_reg_name(j, n))
    return out


# ── operands (OutOperandList = defs, InOperandList = uses) ─────────────────────

def _dag_args(dag) -> list[str]:
    if not isinstance(dag, dict) or dag.get("kind") != "dag":
        return []
    out = []
    for arg in dag.get("args", []):
        node = arg[0] if arg else None
        out.append(node.get("def", "") if isinstance(node, dict) else "")
    return out


class _OperandClassifier:
    """Operand-class def name -> Operand. VALIDATE the immediate/target buckets
    and per-arch value-category names against a real dump."""

    def __init__(self, j: dict, inst: dict, rc_index: dict[str, int],
                 op_class_map: dict | None = None) -> None:
        self.j = j
        self.reg_classes = set(inst.get("RegisterClass", []))
        self.reg_operands = set(inst.get("RegisterOperand", []))
        self.rc_index = rc_index
        self.op_class_map = op_class_map or {}  # exact def name -> (type, vc_idx)

    def _regclass_of(self, cls: str) -> str | None:
        if cls in self.reg_classes:
            return cls
        if cls in self.reg_operands:
            rc = self.j.get(cls, {}).get("RegClass")
            if isinstance(rc, dict):
                return rc.get("def")
            if isinstance(rc, str):
                return rc
        return None

    def classify(self, cls: str) -> Operand:
        if not cls:  # empty def (complex/MISO operand, e.g. Rm_and_shift)
            return Operand(T.SHIFT)

        # arch-specific exact-name override (frmarg -> ENUM+rm, ...)
        ov = self.op_class_map.get(cls)
        if ov is not None:
            ty, vc = ov
            return Operand(ty, value_class=vc)

        low = cls.lower()
        # memory operands (x86 i64mem/f128mem/..., generic *mem)
        if low.endswith("mem") or low.endswith("mem8") or "memop" in low:
            return Operand(T.MEMORY)

        # register lists (SVE tuples ZZ*/ZZZZ*, NEON VecList*) — before reg
        # resolution, since these may also be RegisterOperands.
        n = _list_count(cls)
        if n:
            rc_name = self._regclass_of(cls)
            return Operand(T.VECLIST, reg_class=self.rc_index.get(rc_name) if rc_name else None,
                           list_len=(n, n))

        rc_name = self._regclass_of(cls)
        if rc_name is not None:
            return Operand(T.REGISTER, reg_class=self.rc_index.get(rc_name))

        # symbolic / immediate operand classes — matched by exact/prefix name.
        if cls == "ccode":
            return Operand(T.CONDCODE)
        if low.startswith("am_b") or "brtarget" in low or "bcctarget" in low \
                or low == "am_brcond":
            return Operand(T.LABEL)
        if low.startswith("adrlabel") or low.startswith("adrplabel") or "pcrel" in low:
            return Operand(T.LABEL)
        if low == "prfop":
            return Operand(T.PREFETCH)
        if "barrier" in low:
            return Operand(T.BARRIER)
        if "sysreg" in low or low.startswith("mrs") or low.startswith("msr"):
            return Operand(T.SYSREG)
        if "_and_shift" in low or low.endswith("_shift") or low.startswith("logical_shift") \
                or "shifter" in low:
            return Operand(T.SHIFT)
        if "extend" in low or "_ext" in low or "arith_extend" in low:
            return Operand(T.EXTEND)
        rec = self.j.get(cls, {})
        ot = rec.get("OperandType")
        if (isinstance(ot, str) and "IMMEDIATE" in ot) or _looks_imm(low):
            return Operand(T.IMMEDIATE)
        return Operand(T.TARGET)


def _list_count(cls: str) -> int:
    """Register-list element count from an LLVM tuple/veclist class name, else 0.
    ZZ_*=2, ZZZ_*=3, ZZZZ_*=4; VecListOne=1, ...Two=2, ...Three=3, ...Four=4."""
    if cls.startswith("ZZZZ"):
        return 4
    if cls.startswith("ZZZ"):
        return 3
    if cls.startswith("ZZ"):
        return 2
    low = cls.lower()
    if "veclist" in low:
        for word, k in (("four", 4), ("three", 3), ("two", 2), ("one", 1)):
            if word in low:
                return k
    return 0


def _looks_imm(low: str) -> bool:
    return any(t in low for t in ("imm", "simm", "uimm", "offset", "idx", "range",
                                  "index", "_fp", "fpimm", "shift_amt"))


def _operands(rec: dict, cls: _OperandClassifier) -> tuple[tuple[Operand, ...], int]:
    outs = _dag_args(rec.get("OutOperandList"))
    ins = _dag_args(rec.get("InOperandList"))
    ops = [cls.classify(c) for c in outs] + [cls.classify(c) for c in ins]
    return tuple(ops), len(outs)
