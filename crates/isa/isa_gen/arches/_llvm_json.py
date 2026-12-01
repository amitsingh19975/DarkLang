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
    requirements = _Requirements(j, _FAMILY.get(Path(path).name.split(".")[0]))

    reg_classes, rc_index = _reg_classes(j, inst)
    family = _FAMILY.get(Path(path).name.split(".")[0])
    cls = _OperandClassifier(j, inst, rc_index, op_class_map or {}, ranged=family in ("riscv", "aarch64"))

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
            features=requirements.of(rec),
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


_ASM_VAR = re.compile(r"\$\{([A-Za-z0-9_]+)(?::[^{}]*)?\}|\$([A-Za-z0-9_]+)")


def _clean_asm(rec: dict) -> str:
    asm = (rec.get("AsmString") or "").replace("\\t", " ").replace("\t", " ")
    # x86 `{...}` groups (not `${var}` operand placeholders!) are either `{att|intel}`
    # alternations (keep the Intel side, after `|`) or `{q}`-style size markers (drop).
    def pick(m: re.Match) -> str:
        inner = m.group(1)
        return inner.rsplit("|", 1)[1] if "|" in inner else ""
    return re.sub(r"(?<!\$)\{([^{}]*)\}", pick, asm).strip()


def _mnemonic(rec: dict) -> str:
    asm = _clean_asm(rec)
    if not asm:
        return ""
    tok = asm.split()[0]
    # Strip leading `${var}` / `${var:mod}` prefix placeholders (e.g. NVPTX `${usedBytes}ld...`)
    # without eating bare `$var` pseudo-records (`$target;`, `$$L_brx_$id:`).
    tok = re.sub(r"^(?:\$\{[^{}]*\})+", "", tok)
    tok = tok.split("$", 1)[0]        # drop operand placeholder: "b.$cond" -> "b."
    return tok.strip("{}. ").lower()


def _unset(rec: dict, field: str) -> bool:
    return rec.get(field) in (None, "?")


def _pattern_ops(node) -> list[str]:
    out: list[str] = []
    if isinstance(node, dict):
        op = node.get("operator")
        if isinstance(op, dict) and isinstance(op.get("def"), str):
            out.append(op["def"])
        for a in node.get("args", []):
            out.extend(_pattern_ops(a))
    elif isinstance(node, list):
        for item in node:
            out.extend(_pattern_ops(item))
    return out


def _flags(rec: dict) -> int:
    f = 0
    for field, name in _BOOL_TO_FLAG.items():
        if _truthy(rec, field):
            f |= bit(name)

    # In LLVM TableGen, `mayLoad`, `mayStore`, and `hasSideEffects` are 3-state
    # (`0`, `1`, or `?`/unset): when unset, LLVM's InstrInfoEmitter infers them
    # from `Pattern` (and sets `hasSideEffects = 1` when `Pattern` is empty).
    pat = rec.get("Pattern") or []
    pat_ops = _pattern_ops(pat) if pat else []
    pat_low = [o.lower() for o in pat_ops]

    if _unset(rec, "mayStore") and any(
        "store" in o
        or "atomic_swap" in o
        or "atomic_cmp_swap" in o
        or "atomic_load_" in o
        or o.startswith("ppcstbr")
        for o in pat_low
    ):
        f |= bit("MAY_STORE")

    if _unset(rec, "mayLoad") and any(
        ("load" in o and "preload" not in o) or "atomic_" in o
        for o in pat_low
    ):
        f |= bit("MAY_LOAD")

    has_se = _truthy(rec, "hasSideEffects")
    control_flow = bit("IS_BRANCH") | bit("IS_RETURN") | bit("IS_CALL") | bit("IS_INDIRECT_BR")
    if _unset(rec, "hasSideEffects") and not (f & control_flow):
        if not pat:
            has_se = True
        else:
            # A Pattern with a void root operator (not `set`, not a store/compare)
            # models an instruction with an observable side effect (e.g. mfence, int, trap, prefetch).
            for item in pat:
                if not isinstance(item, dict):
                    continue
                op = (item.get("operator") or {}).get("def")
                if not isinstance(op, str):
                    continue
                ol = op.lower()
                if ol == "set" or "store" in ol or "cmp" in ol or "br" in ol or ol == "null_frag":
                    continue
                has_se = True
                break

    if has_se and not any_modeled(f):
        f |= bit("UNMODELED")
    return f


# The family of LLVM processor tables (`crates/features/src/generated/cpu_tables.rs`) each blob's
# feature requirements are written in the names of.
_FAMILY = {
    "x86_64": "x86", "aarch64": "aarch64", "riscv64": "riscv", "arm": "arm", "mips": "mips",
    "powerpc": "powerpc", "systemz": "systemz", "loongarch": "loongarch", "amdgcn": "amdgcn", "ptx": "nvptx",
}
_CPU_TABLES = Path(__file__).resolve().parents[3] / "features" / "src" / "generated" / "cpu_tables.rs"


def _table_features(family: str) -> set[str]:
    """The feature names some processor of LLVM's table for `family` enables. A feature no
    processor enables (`64bit-mode`, `thumb-mode`: set by the triple, not the core) cannot be
    checked against a core, so it is not one a requirement may name."""
    text = _CPU_TABLES.read_text()
    m = re.search(
        r"pub static %s: Table = Table \{\n    features: &\[(.*?)\],\n    cpus: &\[\n(.*?)\n    \],\n\};" % family.upper(),
        text,
        re.S,
    )
    if not m:
        return set()
    names = json.loads("[" + m.group(1).rstrip().rstrip(",") + "]")
    used: set[int] = set()
    # a row is `("core", &[index, ...])`, on one line or (as rustfmt writes it) several
    for row in re.findall(r'\(\s*"[^"]*",\s*&\[([^\]]*)\]', m.group(2)):
        used.update(int(i) for i in re.findall(r"\d+", row))
    # `thumb-mode`, `micromips` style switches: a mode the code is assembled in, not a capability
    return {names[i] for i in used if not names[i].endswith("-mode")}


class _Requirements:
    """What features an instruction needs, as the names of the target's processor table.

    LLVM gates an instruction on its `Predicates`. A predicate is either an *assembler predicate*
    (`AssemblerCondDag`: `(all_of FeatureA, FeatureB)`, `(any_of ...)`), or, on x86, only a C++
    condition (`Subtarget->hasAVX2() && !Subtarget->hasAVX512()`) whose `hasAVX2` is the method
    of the feature that sets the field `HasAVX2` (or the SSE level `AVX2`). Each predicate becomes
    one clause: `avx2` (one feature), `a&b|c` (a and b, or c). An instruction needs every clause.
    A predicate that cannot be put in this form, or that names something the table does not know
    as a feature, adds no clause: the verifier then never claims an instruction is unavailable
    for a reason it cannot check.
    """

    def __init__(self, j: dict, family: str | None):
        self.j = j
        self.known = _table_features(family) if family else set()
        self.names: dict[str, str] = {}
        self.methods: dict[str, str] = {}
        for d in j.get("!instanceof", {}).get("SubtargetFeature", []):
            rec = j[d]
            name = rec.get("Name")
            if not name:
                continue
            self.names[d] = name
            field = rec.get("FieldName") or ""
            if field == "X86SSELevel" and rec.get("Value"):
                self.methods["has" + rec["Value"]] = name
            elif field[:3] == "Has" or field[:2] == "Is":
                self.methods[field[0].lower() + field[1:]] = name
        self.cache: dict[str, tuple[str, ...]] = {}

    def of(self, rec: dict) -> tuple[str, ...]:
        if not self.known:
            return ()
        out: list[str] = []
        for p in rec.get("Predicates", []):
            d = p.get("def") if isinstance(p, dict) else p
            if not d:
                continue
            if d not in self.cache:
                self.cache[d] = self.predicate(d)
            for clause in self.cache[d]:
                if clause not in out:
                    out.append(clause)
        return tuple(out)

    def predicate(self, d: str) -> tuple[str, ...]:
        rec = self.j.get(d)
        if not rec:
            return ()
        dag = rec.get("AssemblerCondDag")
        if dag:
            dnf = self.dnf(dag)
            if dnf is None or len(dnf) == 0 or len(dnf) > 8:
                return ()
            if any(not alt for alt in dnf):
                return ()  # true on its own: nothing required
            if any(name not in self.known for alt in dnf for name in alt):
                return ()
            return ("|".join("&".join(sorted(alt)) for alt in sorted(dnf, key=sorted)),)
        return self.condition(rec.get("CondString") or "")

    def condition(self, cond: str) -> tuple[str, ...]:
        """The C++ condition of an x86 style predicate: the features its positive terms ask for."""
        if "||" in cond:
            return ()
        out = []
        for term in cond.split("&&"):
            m = re.fullmatch(r"\s*Subtarget->(\w+)\(\)\s*", term)
            name = self.methods.get(m.group(1)) if m else None
            if name and name in self.known and name not in out:
                out.append(name)
        return tuple(out)

    def dnf(self, node):
        """`(all_of ...)`/`(any_of ...)` as alternatives of sets of feature names; `None` when it
        uses something else (`not`) or a name that is not a feature."""
        if isinstance(node, dict) and node.get("kind") == "dag":
            op = (node.get("operator") or {}).get("def")
            args = [a[0] if isinstance(a, list) else a for a in node.get("args", [])]
            parts = [self.dnf(a) for a in args]
            if op not in ("all_of", "any_of") or any(p is None for p in parts):
                return None
            if op == "any_of":
                return [alt for p in parts for alt in p]
            result = [frozenset()]
            for p in parts:
                result = [a | b for a in result for b in p]
            return result
        d = node.get("def") if isinstance(node, dict) else node
        if d == "FeatureAll":
            return []  # only when assembling for every feature at once: never for a real target
        name = self.names.get(d)
        return [frozenset([name])] if name else None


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

def _dag_args(dag) -> list[tuple[str, str]]:
    if not isinstance(dag, dict) or dag.get("kind") != "dag":
        return []
    out = []
    for arg in dag.get("args", []):
        node = arg[0] if arg else None
        var = arg[1] if len(arg) > 1 and isinstance(arg[1], str) else ""
        out.append((node.get("def", "") if isinstance(node, dict) else "", var))
    return out


class _OperandClassifier:
    """Operand-class def name -> Operand. VALIDATE the immediate/target buckets
    and per-arch value-category names against a real dump."""

    def __init__(self, j: dict, inst: dict, rc_index: dict[str, int],
                 op_class_map: dict | None = None, ranged: bool = False) -> None:
        self.ranged = ranged  # families whose assemblers reject out-of-range immediates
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
        # memory operands (x86 i64mem/f128mem/..., generic *mem, or printMemOperand like NVPTX ADDR)
        print_method = (self.j.get(cls, {}).get("PrintMethod") or "").lower()
        if low.endswith("mem") or low.endswith("mem8") or "memop" in low \
                or "memoperand" in print_method:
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
            return Operand(T.IMMEDIATE, imm_range=_imm_range(cls) if self.ranged else None)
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


_IMM_RANGE = re.compile(r"^(?:(u|s)imm(\d+)(?:_lo|_lui)?(?:s(\d+))?|imm0_(\d+))$")


_XLEN_SHIFTS = {"uimmlog2xlen", "uimmlog2xlennonzero"}


def _imm_range(cls: str) -> int | None:
    """The range an LLVM immediate class holds, from its name (`uimm5`, `simm12`, `simm4s2`,
    `imm0_255`); None when the name does not say."""
    if cls in _XLEN_SHIFTS:
        return 6 | 1 << 10  # the blob is the 64-bit one: shift amounts are 0..63
    m = _IMM_RANGE.match(cls)
    if not m:
        return None
    if m.group(4):
        k = int(m.group(4))
        if k & (k + 1):
            return None
        kind, bits, scale = 1, k.bit_length(), 1
    else:
        kind, bits, scale = (1 if m.group(1) == "u" else 2), int(m.group(2)), int(m.group(3) or 1)
    if not 1 <= bits <= 64 or scale & (scale - 1):
        return None
    return bits | (scale.bit_length() - 1) << 7 | kind << 10


def _looks_imm(low: str) -> bool:
    return any(t in low for t in ("imm", "simm", "uimm", "offset", "idx", "range",
                                  "index", "_fp", "fpimm", "shift_amt"))


def _mnemonic_only_vars(rec: dict) -> set[str]:
    """Operand names interpolated solely into the mnemonic token of `AsmString`
    (e.g. NVPTX `setp.${cmp:FCmp}$ftz.f32`, `${usedBytes}ld${sem:sem}...`, ARM `adc${s}${p}`,
    AArch64 `b.$cond`): these are mnemonic qualifiers, not text operands."""
    asm = _clean_asm(rec)
    if not asm:
        return set()
    parts = asm.split(None, 1)
    mnem_tok = parts[0]
    if "," in mnem_tok:
        mnem_tok, tail = mnem_tok.split(",", 1)
        rest = tail + (" " + parts[1] if len(parts) > 1 else "")
    else:
        rest = parts[1] if len(parts) > 1 else ""
    mnem_vars = {a or b for a, b in _ASM_VAR.findall(mnem_tok)}
    if not mnem_vars:
        return set()
    rest_vars = {a or b for a, b in _ASM_VAR.findall(rest)}
    return mnem_vars - rest_vars


def _operands(rec: dict, cls: _OperandClassifier) -> tuple[tuple[Operand, ...], int]:
    outs = _dag_args(rec.get("OutOperandList"))
    ins = _dag_args(rec.get("InOperandList"))
    mnem_only = _mnemonic_only_vars(rec)
    out_ops = [cls.classify(c) for c, _ in outs]
    in_ops = []
    for c, var in ins:
        op = cls.classify(c)
        # Drop TableGen encoding qualifiers that only appear inside the mnemonic token
        # (e.g. NVPTX `setp.${cmp:FCmp}$ftz.f32`, `${usedBytes}ld...`, ARM `adc${s}${p}`),
        # while keeping registers and modeled `CONDCODE` operands (like AArch64 `Bcc`).
        if var and var in mnem_only and op.type not in (T.REGISTER, T.CONDCODE):
            continue
        in_ops.append(op)
    return tuple(out_ops + in_ops), len(out_ops)
