# isa_gen — ISA blob generator

Replaces the runtime LLVM-MC dependency. Produces a compact binary blob per
architecture that the Rust side loads via `include_bytes!` + `McContext::from_blob`.

- **No LLVM anywhere.** Instruction tables are hand-authored in pure Python.
  No `llvm-tblgen`, no external toolchain, no generated JSON.
- **No compile-time blowup.** The blob is opaque bytes to `rustc`; it never
  parses generated Rust tables.
- **One shared ABI.** Flag bits (`core/flags.py`) and operand types
  (`core/optype.py`) are the single source of truth; `--emit-rust` regenerates
  the matching Rust consts so the two sides can't drift.

## Pipeline

Two source kinds, both LLVM-free:
- **aarch64** — parsed from Arm's official A64 ISA XML (fetched on demand). Falls
  back to a hand-written subset if the XML isn't present.
- **other arches** — hand-authored Python `ArchTable`.

```
[aarch64]  python pack.py --fetch aarch64   →  sources/aarch64-xml/  (gitignored)
                                                     │
arches/<arch>.py / _arm_xml.py  ──  python pack.py  ─┤
                                                     │
   out/<arch>.isa.blob   (committed)   +   ../src/isa/isa_gen.rs
        │
   Rust: include_bytes!("../../isa_gen/out/aarch64.isa.blob")
         McContext::from_blob(BLOB)
```

The Arm XML tarball (~56 MB, 4000+ files) is NOT committed — refetch with
`--fetch`. The generated blob IS committed.

## Layout

```
isa_gen/
  pack.py            CLI entry
  core/
    schema.py        ArchTable / Instr / Operand / RegClass  (mirrors Rust)
    flags.py         canonical flag ABI (bits 8,9 reserved; no pseudo/meta)
    optype.py        OperandType enum + first_target_operand cutoff
    intern.py        StringPool / RegIdPool
    blob.py          ArchTable -> bytes  (format spec in blob.py header)
    verify.py        schema validation (loud fail)
    driver.py        discover plugins, build+refine, verify, pack, write
    emit_rust.py     regenerate isa_gen.rs (flags + operand types)
  arches/
    base.py          ArchPlugin ABC + BuildCtx
    aarch64.py       AArch64 — hand-written register classes + instructions
  out/               committed .isa.blob outputs
```

## CLI

```
python pack.py                    # build all arches -> out/
python pack.py --only aarch64     # one arch
python pack.py --emit-rust        # regen ../src/isa/isa_gen.rs
python pack.py --verify           # CI: committed blobs match a fresh build
```

## Authoring an arch

Subclass `ArchPlugin`, construct the `ArchTable` in `build()`, drop the file in
`arches/`. The driver discovers it automatically (subclass scan — no registry).

- One `Instr` per **encoding form**. A mnemonic with several forms (register vs
  immediate, 32- vs 64-bit) gets several `Instr`s sharing `mnemonic`; the Rust
  loader groups them into `mnemonic_forms` for operand-count / type validation.
- `num_defs` = leading operands that are written (defs first).
- Per-position register constraint = the operand's `reg_class` index.
- Side effects = `flags` bitset + `implicit_defs` / `implicit_uses` (e.g.
  `nzcv` for `adds`/`cmp`, `lr` for `bl`).
- Operand semantics for precise errors: `T.REGISTER / IMMEDIATE / CONDCODE /
  LABEL / BARRIER / SHIFT / EXTEND / SYSREG / FPIMM / VECLIST / PREFETCH`.

Optional `refine(table)` runs after `build()` for post-hoc constraints
(e.g. `table.add_reg_class(...)`, or rewriting an operand's `reg_class`).

See `arches/aarch64.py` — register classes are complete; the instruction table
is marked `# ── PICK UP HERE ──` where you keep adding forms.
