"""ArchTable -> binary blob.

FORMAT (all integers little-endian; version this on any layout change)
======================================================================

Header (fixed 64 bytes):
  0   u32   magic        = b"DISA"  (0x41534944 le)
  4   u16   version      = FORMAT_VERSION
  6   u16   arch_id      = stable per-arch id (see ARCH_IDS)
  8   u32   first_target_operand
  12  u32   num_instrs
  16  u32   num_reg_classes
  20  u32   triple_str_id            (StrId into string pool)
  24  u32   num_strings
  --- section table: (offset, len) byte pairs, relative to blob start ---
  28  u32   str_pool_off   32  u32   str_pool_len
  36  u32   str_off_off    40  u32   str_off_len   (u32 offsets, num_strings+1)
  44  u32   instr_off      48  u32   instr_len
  52  u32   operand_off    56  u32   operand_len
  60  u32   ipool_off      -- (len derived) --      [see note]

Because 64 bytes is tight, remaining section offsets live right after the
header as an extension table (u32 pairs), in this order:
  regid_pool, regclass, blob-total-len.

Sections
--------
string_pool   : concatenated UTF-8 bytes
string_offs   : [u32; num_strings + 1]
instrs (SoA, one fixed-stride record per opcode, INSTR_STRIDE bytes):
    u32 mnemonic_str_id
    u32 llvm_name_str_id
    u32 flags
    u8  num_defs
    u8  _pad
    u16 operands_len
    u32 operands_off        (element index into operand pool)
    u16 idefs_len
    u16 iuses_len
    u32 idefs_off           (element index into regid pool)
    u32 iuses_off           (element index into regid pool)
operand_pool  : [{u8 type, u8 role, u8 arrangement, i8 tied_to,
                  i16 reg_class, u8 list_min, u8 list_max}] (8B)
                role = OperandRole (0=use, 1=def, 2=def_use)
                arrangement = NEON arrangement bitmask (0 = unconstrained)
                tied_to = operand index this is tied to, or -1
                list_min/max = VECLIST register count range (0,0 = unconstrained)
regid_pool    : [u16 reg_str_id-less RegId]  -- actually [u16] RegId values;
                RegId -> name resolved via regclass section / regname table
regname_table : [u32 str_id] indexed by RegId
regclass      : per class -> { u32 name_str_id, u16 regs_len, u16 _pad,
                               u32 regs_off (index into regid pool) }
"""
from __future__ import annotations

import struct

from .intern import RegIdPool, StringPool
from .schema import ArchTable

MAGIC = 0x41534944  # b"DISA" little-endian
FORMAT_VERSION = 1

ARCH_IDS: dict[str, int] = {
    "aarch64": 1,
    "x86_64": 2,
    "riscv64": 3,
    "arm": 4,
    "amdgpu": 5,
    "wasm": 6,
    "powerpc": 7,
    "mips": 8,
}

INSTR_STRIDE = 40  # bytes per instr record (see format doc)
OPERAND_STRIDE = 8


def _align(buf: bytearray, n: int = 8) -> None:
    while len(buf) % n:
        buf.append(0)


def pack(table: ArchTable) -> bytes:
    sp = StringPool()
    rp = RegIdPool(table)

    triple_id = sp.id(table.triple)

    # --- flatten variable-length operand + implicit-reg pools -----------------
    operand_pool = bytearray()   # OPERAND_STRIDE each
    operand_count = 0
    regid_pool: list[int] = []   # RegId (u16) values, appended

    featpool: list[int] = []   # str_ids of required-feature tokens
    instr_records = bytearray()
    for ins in table.instrs:
        op_off = operand_count
        for op in ins.operands:
            # One class-id slot: reg_class for register ops, value_class for
            # symbolic ops (mutually exclusive by type; Rust dispatches on type).
            if op.reg_class is not None:
                cid = op.reg_class
            elif op.value_class is not None:
                cid = op.value_class
            elif op.imm_range is not None:
                cid = op.imm_range
            else:
                cid = -1
            tied = -1 if op.tied_to is None else op.tied_to
            lmin, lmax = op.list_len if op.list_len is not None else (0, 0)
            # type, role, arrangement, tied_to(i8), class_id(i16), lmin, lmax = 8B
            operand_pool += struct.pack(
                "<BBBbhBB", int(op.type), int(op.role), int(op.arrangement) & 0xFF,
                tied, cid, lmin, lmax,
            )
            operand_count += 1

        idefs_off = len(regid_pool)
        for r in ins.implicit_defs:
            regid_pool.append(rp.id(r))
        iuses_off = len(regid_pool)
        for r in ins.implicit_uses:
            regid_pool.append(rp.id(r))

        feat_off = len(featpool)
        for f in ins.features:
            featpool.append(sp.id(f))

        instr_records += struct.pack(
            "<IIIBBHIHHIIHHI",
            sp.id(ins.mnemonic),
            sp.id(ins.llvm_name),
            ins.flags,
            ins.num_defs,
            0,                       # _pad
            len(ins.operands),
            op_off,
            len(ins.implicit_defs),
            len(ins.implicit_uses),
            idefs_off,
            iuses_off,
            len(ins.features),       # feat_len (u16)
            0,                       # _pad (u16)
            feat_off,                # feat_off into featpool (u32)
        )
    assert len(instr_records) == INSTR_STRIDE * len(table.instrs)

    # --- regname table: RegId -> str_id ---------------------------------------
    regname_table = bytearray()
    for name in rp.names:
        regname_table += struct.pack("<I", sp.id(name))

    # --- regclass section -----------------------------------------------------
    regclass_section = bytearray()
    for rc in table.reg_classes:
        regs_off = len(regid_pool)
        for r in rc.regs:
            regid_pool.append(rp.id(r))
        regclass_section += struct.pack(
            "<IHHI", sp.id(rc.name), len(rc.regs), 0, regs_off
        )

    # regid pool -> bytes (built last: regclasses append to it)
    regid_bytes = struct.pack(f"<{len(regid_pool)}H", *regid_pool)

    # --- value-class section --------------------------------------------------
    # Per class: {name_str_id(u32), count(u16), _pad(u16), values_off(u32)} into
    # a value pool of u32 str_ids (the allowed tokens, e.g. eq/ne/cs/...).
    valpool: list[int] = []
    valueclass_section = bytearray()
    for vc in table.value_classes:
        vals_off = len(valpool)
        for v in vc.values:
            valpool.append(sp.id(v))
        valueclass_section += struct.pack(
            "<IHHI", sp.id(vc.name), len(vc.values), 0, vals_off
        )
    valpool_bytes = struct.pack(f"<{len(valpool)}I", *valpool)
    featpool_bytes = struct.pack(f"<{len(featpool)}I", *featpool)

    str_blob, str_offs = sp.sections()
    str_offs_bytes = struct.pack(f"<{len(str_offs)}I", *str_offs)

    # --- assemble: header + ext table, then sections (8-aligned) --------------
    out = bytearray()
    # reserve 64B header
    out += b"\x00" * 64
    # extension offset table (16 u32): regid, regclass, regname, valueclass,
    # valpool, total_len, then spares.
    ext = bytearray(struct.pack("<16I", *([0] * 16)))
    ext_off = len(out)
    out += ext

    def emit(section: bytes) -> tuple[int, int]:
        _align(out)
        off = len(out)
        out.extend(section)
        return off, len(section)

    str_pool_off, str_pool_len = emit(str_blob)
    str_off_off, str_off_len = emit(str_offs_bytes)
    instr_off, instr_len = emit(instr_records)
    operand_off, operand_len = emit(bytes(operand_pool))
    regid_off, regid_len = emit(regid_bytes)
    regname_off, regname_len = emit(bytes(regname_table))
    regclass_off, regclass_len = emit(bytes(regclass_section))
    valueclass_off, valueclass_len = emit(bytes(valueclass_section))
    valpool_off, valpool_len = emit(valpool_bytes)
    featpool_off, featpool_len = emit(featpool_bytes)
    total_len = len(out)

    arch_id = ARCH_IDS.get(table.name, 0)

    # Header is 60 bytes: 28-byte fixed part + FOUR (offset,len) section pairs
    # that fit safely below the 64-byte boundary. regname/regid/regclass/
    # valueclass/valpool offsets live in the ext table (below), never here.
    struct.pack_into(
        "<IHHIIIII" + "II" * 4,
        out,
        0,
        MAGIC,
        FORMAT_VERSION,
        arch_id,
        table.first_target_operand,
        len(table.instrs),
        len(table.reg_classes),
        triple_id,
        len(sp),
        # section table (offset, len) pairs
        str_pool_off, str_pool_len,   # @28
        str_off_off, str_off_len,     # @36
        instr_off, instr_len,         # @44
        operand_off, operand_len,     # @52  (ends @60)
    )

    struct.pack_into(
        "<16I",
        out,
        ext_off,
        regid_off, regid_len,
        regclass_off, regclass_len,
        regname_off, regname_len,
        valueclass_off, valueclass_len,
        valpool_off, valpool_len,     # ext[8],[9]
        featpool_off, featpool_len,   # ext[10],[11]
        total_len, 0,                 # ext[12],[13]
        0, 0,                         # spares
    )
    return bytes(out)
