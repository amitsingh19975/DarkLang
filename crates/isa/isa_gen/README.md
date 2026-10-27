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

## Architectures

| Source | Architectures |
|---|---|
| Arm's A64 XML | `aarch64` |
| hand-authored | `x86_64`, `riscv64`, `mips`, `powerpc` (tblgen-backed, see `arches/*.py`) |
| LLVM TableGen (`arches/llvm_targets.py`) | `arm`, `sparc`, `systemz`, `avr`, `msp430`, `lanai`, `xcore`, `ve`, `loongarch`, `wasm`, `ptx` (NVPTX), `amdgcn` (AMDGPU) |

`llvm_targets.py` makes a thin plugin per entry of its list: register classes and instruction forms come
from the distilled TableGen JSON (`sources/tblgen/<arch>.json.gz`), with no arch-specific code. A target
that needs symbolic operand enums (rounding modes, barriers) gets a module of its own, as `riscv64.py`.

**SPIR-V** is not a TableGen blob: LLVM's tables lack the result-first instructions and its backend has no
assembler. `tools/spirv_table.py` turns Khronos' `sources/spirv.core.grammar.json` (SPIRV-Headers) into
`out/spirv.table`, which the asm dialect reads on first use (`dialects/asm/spirv.rs`).

Left out: **BPF and Hexagon**, whose assembly is infix (`r1 += r2`, `r0 = add(r1, r2)`), which the
mnemonic-first asm grammar cannot express (every instruction came out with an empty mnemonic). 

### Regenerating the JSON

`tools/gen_tblgen.sh` needs an LLVM *source* checkout (the `.td` files), not an install:

```sh
git clone --depth 1 --branch llvmorg-22.1.8 --filter=blob:none --sparse https://github.com/llvm/llvm-project
git -C llvm-project sparse-checkout set llvm/lib/Target llvm/include
LLVM_SRC=$PWD/llvm-project tools/gen_tblgen.sh
python3 pack.py            # JSON -> out/*.isa.blob.zz
python3 pack.py --verify   # CI: the committed blobs match a fresh build
```

`sources/tblgen/amdgcn.json.gz` is about 24 MB and is **not committed** (see `.gitignore`); only its
blob in `out/` is. Regenerate it with the script when the AMDGPU table needs to change.

## Required features

Each instruction records what it needs, in the feature names of `crates/features/src/generated/cpu_tables.rs`
(LLVM's processor tables): one clause per predicate of the instruction, `avx2`, `sme|sve`, or
`a&b|c`. They are read from the TableGen predicates (`AssemblerCondDag`, or on x86 the
`Subtarget->hasX()` condition mapped to its feature), and a predicate that cannot be put in this form
or names something no processor enables (`64bit-mode`, `thumb-mode`: set by the triple) adds no
clause, so the verifier never rejects an instruction for a reason it cannot check. After
regenerating `cpu_tables.rs`, run `python3 pack.py` to rewrite the blobs.

## Immediate ranges

An IMMEDIATE operand whose LLVM class name says its width (`uimm5`, `simm12_lo`, `simm4s2`, `imm0_255`)
stores it in the operand's `class_id` slot: `bits | scale_log2 << 7 | kind << 10` (kind 1 unsigned,
2 signed). Only RISC-V and AArch64 are ranged: x86 and PowerPC assemblers take more than the encoding
holds, so a range from the name would flag valid code. `Operand::imm_range` reads it back.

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
