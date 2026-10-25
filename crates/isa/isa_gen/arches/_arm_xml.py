"""Parse Arm's A64 ISA XML (Machine-Readable Spec) into `Instr`s.

Not an arch module (leading `_` → skipped by discovery); called by `aarch64.py`
when the extracted XML is present. Reuses the register-class ids defined in
`aarch64.py` (passed in as a name->index map).

Arm XML shape (per instruction file, root `<instructionsection>`):
  <docvars><docvar key="mnemonic" value="ADD"/> <docvar key="instr-class" .../></docvars>
  <classes><iclass><encoding name="ADD_64_addsub_imm">
      <docvars>...</docvars>
      <asmtemplate><text>ADD  </text><a link="sf">&lt;Xd|SP&gt;</a>, ...</asmtemplate>
  </encoding></iclass></classes>
  <explanations><explanation enclist="ADD_64_..." ><symbol link="sf">&lt;Xd|SP&gt;</symbol>
      <account encodedin="Rd"><intro><para>Is the 64-bit name of the general-purpose
      destination register or stack pointer, encoded in "Rd".</para></intro></account>
  </explanation></explanations>
  <ps_section><ps><pstext>... PSTATE.<N,Z,C,V> = nzcv; ... Mem[...] ...</pstext></ps></ps_section>

Everything Arm-specific (tag paths, prose heuristics) lives here. VALIDATE tag
paths + prose patterns against a real extract — resilient by design (per-file
try/except, sensible defaults), but the heuristics need tuning.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

from core.flags import bit
from core.optype import Arrangement, OperandRole, OperandType as T
from core.schema import Instr, Operand


def _assign_value_classes(operands: tuple[Operand, ...],
                          vc_for_type: dict) -> tuple[Operand, ...]:
    """Stamp symbolic operands (CONDCODE/BARRIER/...) with their value-class
    index — the allowed-token set the validator checks (like reg_class)."""
    if not vc_for_type:
        return operands
    out = []
    for op in operands:
        vc = vc_for_type.get(op.type)
        out.append(replace(op, value_class=vc) if vc is not None else op)
    return tuple(out)


def _assign_roles(operands: tuple[Operand, ...], num_defs: int) -> tuple[Operand, ...]:
    """Canonical rule: the first `num_defs` operands are destinations. A def
    that is also tied to a source is DEF_USE (read-modify-write)."""
    out = []
    for i, op in enumerate(operands):
        if i < num_defs:
            role = OperandRole.DEF_USE if op.tied_to is not None else OperandRole.DEF
        else:
            role = OperandRole.USE
        out.append(replace(op, role=role))
    return tuple(out)


def parse_dir(xml_dir: Path, rc: dict[str, int],
              vc_for_type: dict | None = None) -> list[Instr]:
    """Parse every instruction XML in `xml_dir`. `rc` = reg-class name->index.
    `vc_for_type` = {OperandType: value_class_index} to stamp symbolic operands."""
    vc_for_type = vc_for_type or {}
    instrs: list[Instr] = []
    seen: set[str] = set()
    for path in sorted(xml_dir.glob("*.xml")):
        if path.name in ("notice.xml", "shared_pseudocode.xml", "index.xml"):
            continue
        try:
            instrs.extend(_parse_file(path, rc, vc_for_type, seen))
        except Exception as e:  # noqa: BLE001 — never let one bad file abort
            print(f"  skip {path.name}: {e}")
    return instrs


def _parse_file(path: Path, rc: dict[str, int], vc_for_type: dict,
                seen: set[str]) -> list[Instr]:
    root = ET.parse(path).getroot()
    if root.tag != "instructionsection" or root.get("type") != "instruction":
        return []

    file_mnem = _docvar(root, "mnemonic")
    instr_class = _docvar(root, "instr-class") or ""
    cond_setting = _docvar(root, "cond-setting") or ""
    pstext = _pseudocode(root)
    flags, idefs, iuses = _semantics(instr_class, file_mnem or "", pstext, cond_setting)
    features = _features(root, instr_class)

    out: list[Instr] = []
    for enc in root.findall(".//iclass/encoding"):
        name = enc.get("name")
        if not name or name in seen:
            continue
        mnem = (_docvar(enc, "mnemonic") or file_mnem or "").lower()
        if not mnem:
            continue

        expl = _explanations_for(root, name)
        operands = _build_operands(enc, expl, rc)
        operands = _assign_value_classes(operands, vc_for_type)
        num_defs = _num_defs(mnem, instr_class, operands, flags)
        operands = _assign_roles(operands, num_defs)

        seen.add(name)
        out.append(Instr(
            llvm_name=name,
            mnemonic=mnem,
            num_defs=num_defs,
            operands=operands,
            flags=flags,
            implicit_defs=idefs,
            implicit_uses=iuses,
            features=features,
        ))
    return out


#  MARK: cpu features -----------------------------------------------------------

# instr-class -> base required feature. `general`/`system`/`branch`/`memory` are
# base A64 (no extra feature).
_CLASS_FEATURE = {
    "advsimd": "neon",
    "float": "fp",
    "fp16": "fp16",
    "sve": "sve",
    "sve2": "sve2",
    "sme": "sme",
    "mortlach": "sme",
}


def _features(root: ET.Element, instr_class: str) -> tuple[str, ...]:
    """Required CPU features: the base feature from `instr-class` plus any
    `<arch_variant>` extension tags (FEAT_SVE2p1, ARMv8.2, ...)."""
    feats: list[str] = []
    base = _CLASS_FEATURE.get(instr_class)
    if base:
        feats.append(base)
    for av in root.findall(".//arch_variant"):
        name = av.get("name") or ""
        norm = _norm_feature(name)
        if norm and norm not in feats:
            feats.append(norm)
    return tuple(feats)


def _norm_feature(name: str) -> str:
    """`FEAT_SVE2p1` -> `sve2p1`, `ARMv8.2` -> `v8.2`."""
    n = name.strip()
    if n.startswith("FEAT_"):
        return n[5:].lower()
    if n.startswith("ARMv"):
        return "v" + n[4:].lower()
    return n.lower()


#  MARK: docvars / pseudocode ---------------------------------------------------

def _docvar(node: ET.Element, key: str) -> str | None:
    for dv in node.findall(".//docvar"):
        if dv.get("key") == key:
            return dv.get("value")
    return None


def _pseudocode(root: ET.Element) -> str:
    # pstext contains nested <a> links — must use itertext(), not .text.
    return " ".join("".join(t.itertext()) for t in root.findall(".//ps_section//pstext"))


#  MARK: explanations -----------------------------------------------------------

def _explanations_for(root: ET.Element, enc_name: str) -> dict[str, str]:
    """symbol link -> description prose, for explanations covering `enc_name`."""
    out: dict[str, str] = {}
    for ex in root.findall(".//explanations/explanation"):
        if enc_name not in (ex.get("enclist") or ""):
            continue
        sym = ex.find("symbol")
        link = sym.get("link") if sym is not None else None
        if not link:
            continue
        prose = " ".join("".join(p.itertext()) for p in ex.findall(".//para"))
        out[link] = prose
    return out


#  MARK: asmtemplate parsing ----------------------------------------------------
#
# The asmtemplate is mixed text + <a> links. Not every <a> is a standalone
# operand: `<Zd>.<T>` is a register + arrangement qualifier; `<V><d>` is a width
# selector + number = one scalar SIMD&FP register. We walk atoms in order and
# fold qualifiers into the register they modify.

# Placeholder displays that are QUALIFIERS, never their own operand.
_ARR_DISPLAYS = {"<t>", "<ta>", "<tb>", "<ts>", "<tsz>", "<tsize>"}
_WIDTH_DISPLAYS = {"<v>", "<q>", "<r>", "<fp>"}  # width/size selector letters


class _Op:
    __slots__ = ("sym", "prose", "disp", "has_arr", "list_count")

    def __init__(self, sym: str, prose: str, disp: str) -> None:
        self.sym = sym
        self.prose = prose
        self.disp = disp
        self.has_arr = False
        self.list_count = 0   # >0 => VECLIST with this many members


def _atoms(at: ET.Element) -> list[tuple[str, str, str]]:
    """(separator_before, symbol_link, display) for each <a> in document order."""
    out: list[tuple[str, str, str]] = []
    sep = at.text or ""
    for child in at:
        if child.tag == "a":
            out.append((sep, child.get("link") or "", "".join(child.itertext())))
            sep = child.tail or ""
        else:
            sep += "".join(child.itertext()) + (child.tail or "")
    return out


def _reg_letter(disp: str) -> str:
    """First letter of a SHORT register display (`<Sd>`, `<Wn>`, `<Pg>`, `<V>`),
    else "". The <=3 length guard rejects word placeholders like `<shift>`,
    `<pimm>`, `<label>`, `<cond>`, `<sysreg>`."""
    inside = disp.strip().strip("<>").lower()
    if 1 <= len(inside) <= 3 and inside[0] in "vzwxqdshbp":
        return inside[0]
    return ""


def _is_register_link(prose: str, disp: str) -> bool:
    p = prose.lower()
    if "register" in p or "predicate" in p:
        return True
    return _reg_letter(disp) != ""


def _build_operands(enc: ET.Element, expl: dict[str, str],
                    rc: dict[str, int]) -> tuple[Operand, ...]:
    at = enc.find("asmtemplate")
    if at is None:
        return ()

    ops: list[_Op] = []
    carry = ""              # separator carried across skipped/folded atoms
    reglist = False         # inside `{ ... }` that is a vector register list
    optional = False        # inside `{ ... }` that is just optional syntax
    for sep0, sym, disp in _atoms(at):
        sep = carry + sep0
        carry = ""
        d = disp.strip().lower()
        prose = expl.get(sym, "")

        # arrangement qualifier `.<T>` → fold into the last register operand.
        if "." in sep and d in _ARR_DISPLAYS:
            if ops:
                ops[-1].has_arr = True
            continue
        # width selector `<V>` (no prose) → drop, but PRESERVE its separator so
        # the following number link keeps any comma/space boundary.
        if d in _WIDTH_DISPLAYS and not prose:
            carry = sep
            continue
        # predicate governing/qualifier after `/` (merge/zero) → fold.
        if "/" in sep and ops and "predicat" in ops[-1].prose.lower():
            continue

        # brace group: a vector register LIST iff its first inner link is a
        # register; otherwise `{ }` is just optional syntax (e.g. `{, <shift>}`).
        if "{" in sep:
            if _is_register_link(prose, disp):
                op = _Op(sym, prose, disp)
                op.list_count = 1
                ops.append(op)
                reglist = "}" not in sep
            else:
                optional = "}" not in sep
                ops.append(_Op(sym, prose, disp))
            continue
        if reglist:
            if "." in sep and d in _ARR_DISPLAYS:
                ops[-1].has_arr = True
            elif d not in _ARR_DISPLAYS and d not in _WIDTH_DISPLAYS:
                ops[-1].list_count += 1
                if not ops[-1].prose and prose:
                    ops[-1].prose = prose
            if "}" in sep:
                reglist = False
            continue
        if optional:
            ops.append(_Op(sym, prose, disp))
            if "}" in sep:
                optional = False
            continue

        # adjacency merge (`<V><d>`): truly empty separator, not first operand.
        if ops and sep == "":
            if not ops[-1].prose and prose:
                ops[-1].prose = prose
                ops[-1].sym = sym
            continue

        ops.append(_Op(sym, prose, disp))

    return tuple(_classify(o, rc) for o in ops)


#  MARK: operand classification -------------------------------------------------

def _cls(rc: dict[str, int], name: str) -> int | None:
    return rc.get(name)


def _classify(op: _Op, rc: dict[str, int]) -> Operand:
    """Map one parsed operand to (OperandType, reg_class[, arrangement]).
    Never returns UNKNOWN: falls through to IMMEDIATE for value selectors."""
    p = op.prose.lower()
    s = op.sym.lower()
    d = op.disp.lower()
    letter = _reg_letter(op.disp)   # "" unless a short register display
    arr = Arrangement.NONE  # arrangement values live in <T> tables; defer (NONE)

    def reg(name: str, a: Arrangement = Arrangement.NONE) -> Operand:
        return Operand(T.REGISTER, reg_class=_cls(rc, name), arrangement=a)

    # ── register-list first (count → list_len) ────────────────────────────────
    if op.list_count:
        # element register class inferred from prose; default VREG.
        cls_name = "ZREG" if "scalable" in p else "VREG"
        lo = hi = op.list_count
        return Operand(T.VECLIST, reg_class=_cls(rc, cls_name),
                       list_len=(lo, hi), arrangement=arr)

    # ── SVE predicate ─────────────────────────────────────────────────────────
    if "predicate" in p or letter == "p":
        governing = "governing" in p
        return Operand(T.PREDICATE, reg_class=_cls(rc, "PREG_G" if governing else "PREG"))

    # ── SVE scalable vector (Z) ───────────────────────────────────────────────
    if "scalable vector" in p or letter == "z":
        return reg("ZREG", arr if op.has_arr else Arrangement.NONE)

    # ── SME ZA tile ───────────────────────────────────────────────────────────
    if "za" in s and ("tile" in p or "accumulator" in p or s.startswith("sa_za")):
        return reg("ZAREG")

    # ── general-purpose (width + SP) ──────────────────────────────────────────
    if "general-purpose" in p or "stack pointer" in p or letter in ("w", "x"):
        sp = "stack pointer" in p
        if "32-bit" in p or letter == "w":
            return reg("GPR32sp" if sp else "GPR32")
        return reg("GPR64sp" if sp else "GPR64")

    # ── SIMD&FP: vector (has arrangement) vs scalar (by width) ────────────────
    if "simd&fp" in p or "simd and fp" in p or letter in ("v", "q", "d", "s", "h", "b"):
        if op.has_arr or (letter == "v" and "number" not in p):
            return reg("VREG", arr)
        for w, name in (("128", "FPR128"), ("64", "FPR64"), ("32", "FPR32"),
                        ("16", "FPR16"), ("8", "FPR8")):
            if f"{w}-bit" in p:
                return reg(name)
        return reg("SIMDFP")     # run-time-variable width (<V><d>)

    # ── value operands (prose may be empty → symbol/display fallback) ─────────
    # Match by display: prose "conditionally branched" would false-match here.
    if d == "<cond>" or "standard condition" in p:
        return Operand(T.CONDCODE)
    if "element index" in p or "lane" in p or "index" in s or "index" in p:
        return Operand(T.INDEX)
    if "pattern" in p or "pattern" in s:
        return Operand(T.PATTERN)
    if "prefetch" in p or "prfop" in s:
        return Operand(T.PREFETCH)
    if "system register" in p or "sysreg" in s:
        return Operand(T.SYSREG)
    if "barrier" in p or "barrier" in s:
        return Operand(T.BARRIER)
    if "label" in p or "pc-relative" in p or ("offset" in p and "register" not in p
                                              and "immediate" not in p):
        return Operand(T.LABEL)
    if "extend" in p or s.endswith("_mod") or "extend" in s:
        return Operand(T.EXTEND)
    if ("shift" in p and "amount" in p) or "shift" in s:
        return Operand(T.SHIFT)
    if "floating-point" in p and "immediate" in p:
        return Operand(T.FPIMM)
    if "immediate" in p or "constant" in p or s.endswith("_imm") or "imm" in s \
            or "const" in s or d.startswith("#"):
        return Operand(T.IMMEDIATE)
    # unclassified register prose → register with no class constraint.
    if "register" in p:
        return Operand(T.REGISTER)
    # anything left is a value/option selector → immediate (never UNKNOWN).
    return Operand(T.IMMEDIATE)


#  MARK: flags / side effects ---------------------------------------------------

def _semantics(instr_class: str, mnem: str, ps: str, cond_setting: str = ""
               ) -> tuple[int, tuple[str, ...], tuple[str, ...]]:
    f = 0
    idefs: list[str] = []
    iuses: list[str] = []
    m = mnem.lower()

    # condition flags (NZCV). Two signals: the `cond-setting` docvar (clean) and
    # a PSTATE assignment in the pseudocode (fallback).
    sets_flags = cond_setting in ("s", "yes-s", "sets") or bool(
        re.search(r"PSTATE\.(<N,Z,C,V>|N|Z|C|V)\s*=", ps)
    )
    if sets_flags:
        idefs.append("nzcv")
        if m in ("cmp", "cmn", "tst", "ccmp", "ccmn"):
            f |= bit("IS_COMPARE")

    # memory. Mnemonic prefix is the reliable AArch64 signal (ld*/st*). The
    # pseudocode `Mem[]` direction is ambiguous once text is concatenated, so it
    # is NOT used. NOTE: atomics that both load+store but don't start ld/st
    # (cas/swp) and RMW (ldadd/ldset — load-prefixed but also store) are not
    # fully captured here; refine if the lowering needs them.
    if m.startswith("st"):
        f |= bit("MAY_STORE")
    if m.startswith("ld"):
        f |= bit("MAY_LOAD")

    # control flow
    is_branch = instr_class == "branch" or "BranchTo(" in ps
    if is_branch:
        f |= bit("IS_TERM") | bit("IS_BRANCH")
        if "BranchType_CALL" in ps or m in ("bl", "blr"):
            f |= bit("IS_CALL")
            f &= ~(bit("IS_TERM"))  # calls return; not a terminator
            idefs.append("lr")
        if "BranchType_RET" in ps or m == "ret":
            f |= bit("IS_RETURN")
            iuses.append("lr")
        if m in ("br", "blr", "ret") or "X[n," in ps and "BranchTo" in ps:
            f |= bit("IS_INDIRECT_BR")

    # traps
    if m in ("brk", "hlt", "udf", "smc", "hvc") or "AArch64.Undefined" in ps:
        f |= bit("IS_TRAP") | bit("IS_TERM")

    if m in ("mov", "movz", "movn", "movk"):
        f |= bit("IS_MOVE_IMM")

    return f, tuple(dict.fromkeys(idefs)), tuple(dict.fromkeys(iuses))


def _num_defs(mnem: str, instr_class: str, operands: tuple[Operand, ...], flags: int) -> int:
    """Heuristic: leading operands that are written.

    - stores / compares / branches with no reg destination -> 0
    - otherwise the first operand is the destination -> 1
    NOTE: multi-def forms (LDP/LDXP -> 2) are not detected; refine if needed.
    """
    m = mnem.lower()
    # Control-flow ops don't write an explicit GPR destination (call→lr is an
    # implicit def, not an operand). Covers b/ret/cbz/br/blr.
    if flags & (bit("IS_BRANCH") | bit("IS_RETURN") | bit("IS_TERM")):
        return 0
    if flags & bit("MAY_STORE"):
        return 0
    if m in ("cmp", "cmn", "tst", "ccmp", "ccmn"):
        return 0
    if not operands:
        return 0
    # first operand must be a register to count as a def
    return 1 if operands[0].type == T.REGISTER else 0
