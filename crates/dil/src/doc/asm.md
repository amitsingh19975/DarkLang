# Inline assembly

`asm.block` embeds machine instructions in IR with an **explicit register interface**. The companion
fixture is `examples/dil/asm_reference.dil`, which uses every feature below; keep the two in step.
`crates/cli/src/asm.dil` has one verified block for each architecture.

```text
%sum = asm.block aarch64
         ins(x0 = %a, x1 = %b)          register = SSA value on entry
         outs(x0 : i64)                 result i is read from this register on exit, typed
         clobbers(x9, memory)           added to what is inferred from the body
         volatile
       {
         adds x0, x0, x1
       }
```

## The block

```text
asm.block <arch> [ins(...)] [outs(...)] [clobbers [exact](...)] [volatile] [pure] [readonly]
                 [attributes {...}] { body }
```

Every clause is optional and they may come in any order. The number of results of the op is the number
of `outs` entries, in order.

### `ins` and `outs`

| Clause | Entry | Meaning |
|---|---|---|
| `ins` | `x0 = %v` | physical register: the value is placed there before the body |
| `ins` | `gp64 $a = %v` | virtual register of class `gp64`: the allocator picks one; the body calls it `$a` |
| `outs` | `x0 : i64` | result read from the physical register after the body |
| `outs` | `gp64 $r : i64` | result read from virtual register `$r` |

Physical and virtual registers mix in one block. The class word comes from the arch table
(`gp32 gp64 fp16 fp32 fp64 fp128` on aarch64, `gp8..gp64 xmm ymm zmm` on x86_64, a type word such as
`f32` or `pred` on PTX). A register that is both an input and an output is written in both clauses.

### Clobbers

Clobbers are **inferred** from the body and, optionally, adjusted:

| Spelling | Result |
|---|---|
| (no clause) | inferred only |
| `clobbers(x9, memory)` | inferred set plus these |
| `clobbers exact(x9, nzcv)` | exactly this list; inference is off |
| `clobbers exact()` | asserts nothing is clobbered |

Inference rule (a verifier/analysis, not the parser):

```text
inferred = registers the body writes, minus those listed in outs
         + the implicit registers an instruction writes (nzcv, eflags, ...)
         + memory, when any instruction may store
```

An `ins` register the body writes but does not return counts as clobbered (its input value is
destroyed). Virtual registers never clobber. The data comes from the ISA blob: each instruction
form knows its destination operands, implicit defs and may-load/may-store flags.

A `.inst` word is opaque: a body containing one cannot be fully inferred, so list the effects with
`clobbers(...)` or use `clobbers exact(...)`. Pseudo registers such as `memory` and `flags` are plain
words in the list.

### Modifiers

`volatile` (never removed or reordered), `pure` (no side effects, removable), `readonly` (reads memory
only). With none of them the block is conservative: it may read and write memory and is not removed.

### Attributes

`attributes {key = value}` is an ordinary attribute dictionary on the op.

## The body

```text
body        ::= '{' stmt* '}'
stmt        ::= label | directive | raw-inst | instruction | ';'
label       ::= (name | integer | '.' name) ':'
directive   ::= '.' name operand ((',' | whitespace) operand)*
raw-inst    ::= '.inst' integer (',' integer)*
instruction ::= ['@' ['!'] register] prefix* mnemonic [operand (',' operand)*]
```

**Statements end at a newline or `;`.** This is the only place line breaks matter. A mnemonic with no
operands followed by a new line stands alone (`ret`, `rdtsc`, `nop`). Two instructions on one line
need `;`; without it the second is reported as a missing separator (or, if it is a single word, read
as an operand: `b label` is an instruction with a label).

The grammar is the same for every ISA: **destination first, operands separated by commas, memory in
brackets**. That is how x86 (Intel), AArch64, RISC-V and PTX already write it. There is no AT&T mode.

### Operands

| Operand | Spellings | CST node |
|---|---|---|
| register | `x0` `w1` `v0.4s` `v0.s[1]` `rax` `zmm0` `a0` `$a` `%r1` | `RegName` |
| immediate | `#8` `8` `#0xff` `#-8` `#1.5` `-3` | `Literal` |
| symbolic immediate | `eq` `ne` `ish` `sy` | `AsmSymImm` |
| shift / extend | `lsl #2` `lsl 2` `sxtw` `uxtw #1` | `AsmShift` |
| memory | `[x1]` `[x1, #8]` `[x1, x2, lsl 3]` `[x1, #8]!` `[rbx + rcx*4 + 8]` `8(a1)` | `AsmMemAddr` |
| register list | `{v0.4s, v1.4s}` `{v0.16b - v3.16b}` `{%f1, %f2}` | `AsmRegList` |
| label / symbol | `done` `.Lloop` `1b` `1f` `func` `@sym` | `Name` / `SymboldRef` |
| decorator | `{k1}` `{z}` `{rn-sae}` behind an operand | `AsmDecorator` |

- `#` before an immediate is optional.
- A float immediate such as `#1.5` is glued tokens `1` `.` `5` that the CST keeps in one `Literal`.
- `1b` / `1f` are references to the nearest numeric label backward / forward.

### Memory

Inside the brackets the components are an expression of `+ - *` over registers and integers, **or**
comma separated components (ARM). A shift keyword (`lsl`, `sxtw`) is its own component:

```text
[x1]    [x1, #8]    [x1, x2]    [x1, x2, lsl 3]        aarch64
[rdi]   [rdi + 8]   [rdi + rcx*8 - 16]                 x86_64
8(a1)   -16(sp)                                        riscv64, mips, powerpc: offset(base)
[$addr + 16]                                           ptx
```

`!` after the bracket is pre-indexed writeback (`AsmPreIndex`). A post-indexed access (`[x1], #8`) is
two operands as written; the arch table says what the second one means.

**The access size is an IR type after the bracket**, needed only where no register fixes the width:

```text
mov rax, [rdi] : i64
mov [rdi] : i32, 1
movaps xmm0, [rsi] : vector<4xf32>
```

There are no `qword`/`dword` keywords: one spelling, taken from the IR.

### Mnemonics, prefixes, predicates

A mnemonic is an identifier with glued suffixes kept as written: `b.eq`, `add.s32`,
`ld.global.v4.f32`. Prefixes come from the arch table (`lock rep repe repz repne repnz xacquire
xrelease bnd notrack` on x86_64). A predicate guards an instruction: `@%p1 mov.f32 ...` runs when
`%p1` holds, `@!%p1 ...` when it does not.

### Labels and directives

Labels are local to the block: `start:`, `.Ldone:`, `1:`. A label may share a line with an
instruction (`1: ldaxr w1, [x0]`). Directives start with `.` (`.align 4`, `.reg .pred %p1`, `.byte
0x0f, 0x05`); their operands may be separated by commas or whitespace.

### `.inst`: raw encoded words

```text
asm.block aarch64 clobbers exact(memory) volatile { .inst 0xd503437f }
asm.block aarch64 { .inst 0xd503437f, 0xd503427f }
```

Inserts the words as they are, as C, C++ and Rust asm blocks do. Only integer literals are accepted
(an error otherwise); the arch's word size is the verifier's check. x86 has no `.inst`: its encoded
bytes are `.byte`.

## Architectures

| Name | Source of the table |
|---|---|
| `aarch64` `x86_64` `riscv64` `mips` `powerpc` `arm` `sparc` `systemz` `avr` `msp430` `lanai` `xcore` `ve` `loongarch` `wasm` | the ISA blobs in `crates/isa/isa_gen/out` |
| `ptx` `amdgcn` | the ISA blobs too. PTX registers are declared by the program, so any `%name` is one; AMDGPU registers are `v0` `s7` `vcc` `v[0:3]` |

Which target an architecture belongs to: `arm` is AArch32 (and big-endian ARM), `aarch64` also covers
`aarch64_be` and `arm64_32`, `sparc` covers SPARC32 and SPARC64, `wasm` both WebAssembly widths (a stack machine: `local.get 0`, `i32.add`), `loongarch` both widths, `mips` and
`powerpc` both widths.

`spirv` is checked against the Khronos grammar instead of an LLVM table (see below).

BPF and Hexagon have no table: their assembly is infix (`r1 += r2`, `r0 = add(r1, r2)`), which the
mnemonic-first grammar cannot express. An architecture a plugin registers without a
table is verified by structure alone: bindings (registers exist, classes exist, none bound twice, virtual
registers declared before use), clobbers, and the registers written in the body. Operand counts and
register classes need a table.

A table answers: what kind of word is `v0` / `eq` / `lsl` / `done` (register, symbolic immediate,
shift, or a name), whether a word is an instruction prefix, and whether a word is a register class.
It never parses. Blobs are loaded on first use, once per process.

An unknown architecture is one error (`E095`) with a suggestion; the body is still parsed with a table
that knows no names, so the rest of the tree is complete.

### Adding an architecture

```rust,ignore
struct Toy;
impl AsmArch for Toy {
    fn name(&self) -> &str { "toy" }
    fn classify(&self, word: &str) -> AsmWord { /* Register | SymImm | Shift | Name */ }
    fn is_prefix(&self, word: &str) -> bool { false }
    fn parse_operand(&self, p: &mut Parser) -> Option<CompletedMarker> { None } // exotic syntax
}
ctx.extension::<AsmArchs>().register(Arc::new(Toy));          // or register_lazy
```

## Verification

The dialect verifier (`verify-dialects`, the last pass of the standard pipeline: see
[`verify`](crate::doc::verify)) checks every `asm.block` against its architecture's table:

- the architecture exists and is the module's target; a block for another one is reported with how
  to guard it (a `target` function attribute or a `target.if`);
- `ins`/`outs`: physical registers exist, none is bound twice as an input, a virtual register has a
  class that exists, and no name is declared twice;
- `clobbers`: registers, or `memory` and the flag registers;
- each instruction: its prefixes belong to the architecture, its mnemonic is in the table (the
  nearest one is suggested if not), every register named exists (a virtual one was declared), and
  the operands fit some form of the mnemonic (the count always; register classes where the table's
  form is shaped like the text);
- the instruction exists on the target's core: LLVM's table says which features an instruction
  needs (`fma` for `vfmadd231ps`, `lse` for `ldadd`, `dotprod` for `sdot`), and the module's target
  says which it has (the core it names, `:cpu,+feature`, or the host's CPU for `native`). When no
  encoding of the mnemonic is available the finding names what is missing and how to fix it: guard
  the block with `target.if {feature = "..."} { ... }`, or compile for a core that has it. A feature nothing
  is known about for the target is taken as present, so an instruction is never called
  unavailable for a reason that cannot be checked, and device code (`ptx`, `amdgcn`) is not
  judged against the module's target, which is not its own;
- a block for `ptx` or `amdgcn` may name its chip with a `cpu` attribute, and its instructions are
  judged against that chip's features (an unknown chip is an error);
- a bound value fits its register: an `i64` cannot be bound to a 32-bit register (`w0`, `eax`, a `gp32`
  class). A width the table does not know is not checked;
- an immediate fits the encoding, where LLVM's operand class says how many bits it has
  (`addi a0, a0, 2048` on RISC-V holds `-2048` to `2047`; `lui` holds `0` to `1048575`). This is
  generated for RISC-V and AArch64; x86 immediates are not ranged, because the assembler picks the
  encoding. The displacement of a memory operand (`lw a0, 2048(a1)`) is checked the same way, a
  RISC-V shift amount holds `0` to `63`, and an AArch64 `lsl`/`lsr`/`asr`/`ror` amount must be less
  than the width of the register it shifts;
- labels are not defined twice.

A finding only the table makes (an unknown mnemonic, an operand count) is a warning unless the run
is strict, because the tables list encodings and not the aliases an assembler also takes. Every
finding says how to write it right. Not checked: immediates on architectures other than RISC-V
and AArch64, and memory operands with a scaled, shifted or symbolic term.

Tables are generated from LLVM's TableGen data (`crates/isa/isa_gen`), so they are as complete as
LLVM's instruction definitions; two architectures need a note. PTX registers are declared by the
program (`.reg .f32 %f<10>`), so any `%name` is accepted. AMDGPU registers are `v0`, `s7`, `a3`,
`ttmp3`, ranges (`v[0:3]`) and the named ones (`vcc`, `exec`, `m0`).

`RegionKind::Asm` bodies have no terminators, no dominance, no forward uses, no block arguments, and
their labels and symbols are local. No SSA value appears in the body: values enter only through `ins`.

An example for every architecture, each in a function that keeps it to its own target, is
`crates/cli/src/asm.dil`.

### SPIR-V

LLVM has no SPIR-V assembler, so `spirv` reads the Khronos grammar (`spirv.core.grammar.json`, 878
instructions, via `isa_gen/tools/spirv_table.py`). An instruction is written result-first, as the SPIR-V
assembler does, or in the operand order of the grammar (type, result, operands); operands are separated by
spaces or commas, and the printer keeps the form it was written in:

```text
%sum = OpIAdd %int %x %y            result first
OpIAdd %int, %sum, %x, %y           the grammar's order
%p = OpTypePointer Function %int    an enumerant is a bare word
OpDecorate %sum Location 0          after an enumerant with parameters the rest is not checked
```

Checked: the opcode (a warning if unknown, since extensions add opcodes), the operand count, the kind of
each operand (an id, an integer, a string, a value of the enum), that an instruction without a result
is not given one, and that an id is defined before its use (an id nothing defines is an error; a forward
use is a warning, as only some instructions allow it) and that every result is defined. Not checked: types, capabilities and extensions,
the module layout, and extended instruction sets (`OpExtInst`).

## Interpreter, VM, JIT

An asm block is native code, and the VM cannot interpret it. It runs it anyway by compiling the block, and only the block, to a small native
function when the interpreter first reaches it (`vm::asm`): no pass runs, the assembly goes straight to LLVM as one inline-asm call (about 0.8 ms a
block in a release build), and the function is kept for the next time. It is a boxed entry with a slot for each result, so what can go in and out is
every integer up to 128 bits, every float (`f16`, `bf16`, `f32`, `f64`, x87 `f80`, `f128`, `ppc_f128`, the last three as the integer of their bits),
pointers and fixed vectors of those, not only what the C ABI has.

A value that is not a register cannot be bound: a memref, a struct or an array is an error (`E198`) that says what to do instead (`memref.extract_aligned_pointer_as_index` for its
address, `struct.extract` for a field).

Whoever builds the VM installs the compiler that does this (`Vm::set_asm_compiler`; `dark_lang_mlir::asm_jit::AsmJit` is one, and `AsmJit::lazy()` makes
its JIT only when the first block runs; `dark-dbg` installs it). Without one, running a block is an error that says so.

A block can only run on its own architecture, and the error says so. To check one for another architecture, `AsmJit::assemble(spec, triple)` assembles it to
an object for that target with LLVM's own assembler (an unknown instruction, a bad operand or a label that is not local is an error). The ignored test
`blocks_run_under_qemu_in_docker` goes further: it links such objects with a small C program in an Alpine container per architecture (amd64, riscv64,
arm64) and runs them, labels and a loop included.

The JIT, when it compiles a whole function, makes the block `llvm.inline_asm` in place (below), so tiering a function that has a block costs no
extra. The VM's own code keeps blocks as they are: the interpreter never lowers them.

## CST nodes

`AsmBindingList`, `AsmBinding`, `ClobberList`, `AsmBody`, `AsmInst`, `AsmRawInst`, `AsmPrefix`,
`AsmPredicate`, `AsmLabel`, `AsmDirective`, `RegName`, `AsmMemAddr`, `AsmPreIndex`, `AsmRegList`,
`AsmShift`, `AsmSymImm`, `AsmDecorator`.

## LLVM inline assembly (`asm-to-llvm`)

The JIT is MLIR to LLVM, which assembles inline asm itself, so nothing here encodes instructions. `asm-to-llvm` turns an `asm.block`
into `llvm.inline_asm` with `asm_string`, `constraints`, `has_side_effects` and, for x86, `asm_dialect = "intel"` (the dialect
parses Intel syntax and LLVM takes it as is: no AT&T conversion). A fixed register is the constraint `{x0}` (`={x0}` for an output) and is
named in the text; a virtual register (`$a`) is a register LLVM picks (`r`, `w`, `f`, `x` by class) and the text says `${n}`, outputs
numbered first, one that is bound in both `ins` and `outs` tied. A memory operand's `: i64` is the size keyword on x86
(`qword ptr [rbx + 8]`). A label the block defines gets `${:uid}` appended so the block can be inlined twice. `clobbers` are written
as they are (`cc`, `nzcv`, `eflags` become the target's flags register), and what the body writes is added to them (unless the block says
`clobbers exact(...)`): the first `num_defs` operands of each instruction (from the table, narrowed to the forms that take the written
registers, without the write-back forms unless the text writes back), a write-back or post-indexed base register, the implicit
definitions (flags, `rdx:rax`), `memory` for a store, a call (with the link register), a raw `.inst` word, a directive or an instruction
the table does not know. A register that is an output is not a clobber, `w3` clobbers `x3`, the zero registers and the stack pointer
are never clobbers, and writing a virtual register that is only an input is reported (E188), since LLVM assumes inputs survive. A block with several outputs gets the one struct `llvm.inline_asm` returns (`!llvm.struct<(i64, i64)>`, from the `llvm` dialect in `dialects/llvm`) taken apart by `llvm.extractvalue`; an output that shares no register with an input is early-clobber (`=&r`), since the body writes it while it may still read the inputs. `spirv` and `wasm` are reported (E187). Device assembly (`ptx`, `amdgcn`) in a host function is reported too (E191, "this is device assembly and the code is for the host"): it belongs in the body of a gpu kernel, which is compiled for the device; handed to the host's backend it would name registers the host does not have, and LLVM exits the process on that. The pass is not in `LOWER`: it is the MLIR path's pass (`dark-lang-mlir`, `frontend::FOR_MLIR`), where `llvm.inline_asm` is printed in MLIR's own syntax and
run by LLVM's ORCv2 JIT (see `crates/mlir`).

## The lowering for the JIT (`lower-to-mlir`)

The VM gets the IR lowered (`lowers_to`, `lowering_patterns`). The JIT takes it as it is and hands it to MLIR, which has most of the dialects. What
it does not have is converted through hooks of `IrDialect` that the dialect owns; no pass names a dialect:

* `mlir_ops`: the ops of the dialect that MLIR has (`arith`, `cf`, `func`, `scf`, `math`, `vector`, `memref`, `tensor`, `affine`, `ub`, `builtin`, `llvm` list theirs; `memref` leaves out its three that are ours, `field`, `descriptor` and `from_descriptor`). An op not listed has to be lowered before the module is built;
* `mlir_lowers_to`: where an op of the dialect that MLIR does not have is lowered first, in order of preference (default: the VM's `lowers_to`); a dialect says otherwise when a target suits MLIR better;
* `lower_to_mlir`: rewrites the dialect's ops into ops MLIR has, before any type changes (`struct` and `asm` have one);
* `mlir_type`: how a type is written (the IR's address type is `!llvm.ptr`, a struct `!llvm.struct<(…)>`); the types nested in functions, memrefs and
  vectors follow, in values, block arguments and attributes;
* `mlir_op_attrs`: edits the attributes MLIR gets on one of the dialect's ops, in the terms of `ir::mlir::MlirAttr` (an integer of a type, a string, an array, `array<i32: …>`, an affine map, an attribute of the IR as it is). It runs when the module is built; `arith` turns a predicate into its integer, `cf` and `memref` give the segment sizes of their variadic operand groups, `affine` the maps of a loop, `vector` the static position, `llvm` the alignment, positions and element types, and `func` the hints for the LLVM function. Each is tested in `dil`, without MLIR.

`lower-to-mlir` runs the hooks of every dialect, and **what has no MLIR form is lowered the normal way** (`lowers_to`, only for those ops) and goes through the
hooks again, until nothing is left or nothing changes, and each op that goes this way gets a warning (E190: MLIR may have optimized the original better): `memref.field` has no form of its own, its normal lowering is an address computed from the layout's byte offset (`llvm.getelementptr`), and that has
one. The attributes each dialect asks for (`mlir_op_attrs`) are asked once in the pass, so a dialect that cannot make them is a diagnostic at the op (E189). What has neither form is reported (E161): `layout`/`target`/`type` ops that did not fold. The `llvm` memory ops, the atomics and `llvm.mlir.global` are MLIR's own ops and cross as they are.

The details of the converted dialects: the `llvm` ops (`load`, `store`, `getelementptr`, `alloca`, `mlir.zero`, `ptrtoint`, `inttoptr`, `atomicrmw`, `cmpxchg`, `mlir.global`, `mlir.addressof`) are MLIR's own and cross as they are, with their `alignment` and `elem_type` attributes;
an `index` used as a `getelementptr` index or an `alloca` count is cast to an integer of the address width first, as MLIR's GEP may not take an `index`, and a `getelementptr` of an aggregate with several indices is written as the byte offset the IR's layout gives, so that the JIT and the VM agree. `struct.make/extract/insert/unpack` are `llvm.mlir.undef`,
`insertvalue` and `extractvalue`, a `reorder` struct listing its fields in layout order so LLVM's layout is the one the IR's is. The dumper writes for MLIR with
`DumpOptions::mlir`: an affine map is `affine_map<…>` and the affine accesses are in the generic form. `strip-ownership` and `lower-packed` run first
(`dark-lang-mlir`'s `frontend::FOR_MLIR`).

## Modes, purity and attributes for MLIR

`export-facts` and `strip-ownership` run before `lower-to-mlir` (`frontend::FOR_MLIR`), and the `func` dialect's `mlir_attrs` hook hands the result to MLIR:
a `!llvm.ptr` parameter keeps its hints as dialect attributes (`llvm.noalias`, `llvm.readonly`, `llvm.nocapture`, `llvm.writeonly`: `own` is `noalias`, `borrow` is
`readonly nocapture`, `mut` is `noalias nocapture`, `out` is `noalias writeonly nocapture`); a **memref** parameter is expanded by MLIR into its descriptor and MLIR drops
the parameter's attributes, so the hints are recorded as `dark.pointer_hints` (the index of the aligned pointer in the expanded argument list) and `dark-lang-mlir`
puts them on the LLVM function when it translates the module; a `pure` function (`memory = "none"` or `"read"`) becomes `dark.memory`, which LLVM writes `memory(none)`
or `memory(argmem: read)`. The module carries `llvm.target_triple` (and the width of `index` when it is not 64 bits). The alignment of an access is the `alignment` attribute of `llvm.load`/`llvm.store`.
Attributes are interned, so ops with equal attributes share a dictionary: every conversion builds a new value for the op and does not change the shared one (tested).
Known gap: the purity check counts a `llvm.load` as an effect, so a `pure` function cannot read through a `!llvm.ptr` parameter (a `memref` it can).

## The module is built, not printed (`dark-lang-mlir::build`)

No MLIR text is written or read. The IR becomes an MLIR module with MLIR's builder API (`melior`): each op is an `OperationBuilder` with its name, operands (and the
arguments of its successors), result types, attributes, regions and successors; blocks of a region are created before the ops that branch to them; values are tracked by
their MLIR handles. Types and attributes are made by their constructors: integer, float, index, function, `memref`, tensor, complex, vector (scalable too), the `llvm` pointer and
struct types; typed integers, floats, strings, symbols, arrays, dictionaries, dense elements (from the packed bytes), and affine maps and integer sets, built expression by
expression. The passes are added through the pass manager's API (`canonicalize`, `lower-affine`, `scf-to-cf`, `convert-to-llvm`, `reconcile-unrealized-casts`). A test checks that
the bridge's sources contain no call that parses MLIR text.

The IR names the attributes of MLIR's ops as MLIR does, so most pass straight through; where MLIR wants otherwise the dialect that owns the op says so (`mlir_op_attrs`: the integer of a
`cmpi`/`cmpf` predicate, `operandSegmentSizes`, the maps of an `affine.for`, `static_position`, the `llvm` ops' `alignment`, `position`, `rawConstantIndices` and `elem_type`) and the bridge
converts what it is told; it names no op (a test checks). The module carries `llvm.target_triple`. What cannot be built is an error that names the op, and MLIR verifies
the module when it is built.

**Hints are applied to the LLVM function**, not through MLIR. MLIR drops the attributes of a memref parameter when it expands the descriptor and has no constructor for
`memory(...)`, so the `func` dialect's hook records `dark.pointer_hints` (the position of the pointer in LLVM's argument list and its `llvm.noalias`, `llvm.readonly`, ... ) and
`dark.memory` (`0` none, `1` reads its arguments), and `orc::translate` puts them on the function after MLIR has translated the module (`noalias`, `readonly`, `writeonly`,
`captures(none)`, `memory(...)`). x86 blocks are wrapped in `.intel_syntax noprefix` / `.att_syntax prefix`, since `asm_dialect` is an enum attribute with no constructor.

Limits, each reported: a target whose pointer width is not 64 bits (the width of `index` is a data-layout attribute with no constructor), `f80`/`f128`, a memref with a layout or
a memory space, a tensor with an encoding, sparse and resource attributes, and no source locations yet.

## One IR, two lowerings (no clone)

The JIT's MLIR module is built from the IR **as it is**: each dialect's pure `mlir_convert` hook describes the ops, types are converted on the fly, and the IR is not changed. Ops with no MLIR form (`check-mlir` lists them) are lowered on a scratch copy of that one function (`fallback_copy` + `mlir-fallback`). Only afterwards is the same IR lowered in place for the VM (`LOWER`). The shared prefix (`export-facts, strip-ownership, lower-packed`) is idempotent, so running it before the build and again in `LOWER` is safe. `frontend::compile_both` does both steps.

## Shared runtime context

`dark_lang_common::runtime::Runtime` is the one context the VM and the JIT share. It is thread-safe without a global lock:

- data (`add_data`, `add_dense`, `add_zeroed`) lives in its own aligned heap block, so its address never changes; read-only data is written before its name is published;
- a function is declared once (`declare_function`) and called through its **entry cell**, an atomic word. The VM sets it (`set_entry`); the JIT swaps it to native code with `patch_entry(id, expected, native)` (compare-and-swap, so a racing patch is never undone). `note_call` is the counter the tiering heuristic reads;
- `exports()` lists data by name and each entry cell as `name$entry`. `OrcJit::publish(&runtime)` defines those as absolute ORC symbols (once each), so compiled code refers to the same bytes and cells and nothing is copied.

Wired:

- `llvm.mlir.global` (and `memref.global`, which lowers to it on the scratch copy) is built as MLIR's `llvm.mlir.global external @name`; its bytes (`initial_value`, zero-padded to `bytes`) go to the runtime when the module is built with `build::build_with(ctx, compiled, Some(&runtime))`. `constant` globals are read-only data, the others writable memory shared with the host. `llvm.mlir.addressof` takes the address of the symbol.
- A body-less `func.func private @f(...) attributes {runtime}` is a function the runtime holds. A `func.call @f` to it loads the entry cell `f$entry` (acquire) and calls through it, so a patch from the tiering thread is taken by the next call. Arguments are scalars and pointers only (a memref is an error).
- Order: build with the runtime, `OrcJit::publish(&runtime)`, then `add_module`.

## Tiering

`dark_lang_mlir::tier::Tiering` decides when a function leaves the VM. `Tiering::start(runtime, source, Policy { threshold, level })` (the JIT is always native: no target triple is passed, the program is compiled for the machine it runs on) declares the program's functions in the shared runtime; the VM gives each an entry (`set_entry`) and reports every call with `called(id)`, which counts it and returns the entry to run. The call that reaches the threshold hands the function to the `dark-jit` thread, which builds the program's MLIR module once (from its own IR, so the VM's is never shared), publishes the runtime, adds the module to ORC, looks the function up and patches its entry cell with a compare-and-swap. Calls in flight finish on the old entry. A function with the attribute `"force-jit"` is handed over at start. A failure keeps the function in the VM and is recorded (`outcome`); it is not retried. Not done: the VM itself does not call `called` yet, no cooldown or deopt (a native function stays native), and the thread compiles the whole module on the first request.

## External functions

A declaration with a `lib` attribute is patched to a native address when its source is added to the VM (`Vm::add_source`):

```text
func.func private @strlen(!llvm.ptr) -> i64 attributes {lib = "c", cc = "c"}                       // dlopen + dlsym
func.func private @snprintf(!llvm.ptr, i64, !llvm.ptr) -> i32 attributes {lib = "c", cc = "c", variadic}
func.func private @add3(i64) -> i64 attributes {lib = "build/libt.a", cc = "c"}              // static archive, linked by ORC
```

`lib` is a library name (`c`, `m`, `libfoo`), a file or path, or `process`; `symbol = "..."` names the symbol when it differs. Calls use libffi with the declared signature (integers up to 64 bits, `f32`, `f64`, `!llvm.ptr`). A `.a`/`.o` file goes to the VM's `ObjectLoader` (`Vm::set_object_loader`); `dark_lang_mlir::orc::ArchiveLoader` is one over ORC's JIT linker, which loads only the members a symbol needs and resolves their own undefined symbols against the process and the loaded code.

Native code and archives share one JIT: give `ArchiveLoader` and `Tiering::start_with(runtime, Some(jit), ...)` the same `Arc<OrcJit>`, and a function compiled by the tiering thread calls an archive's functions directly. Only the archive and the process's own symbols resolve in JIT code; a dylib other than the process (`lib = "foo", cc = "c"`) is VM-only, and `symbol = ...` renames apply to the VM's call only. Static initializers (`__attribute__((constructor))`, C++ globals) of an archive run when it is loaded, if the JIT was made with `OrcJit::with_platform()`: a small C++ shim (`crates/mlir/shim/lljit.cpp`, built by `build.rs` with the `cc` crate) makes an LLJIT with ORC's platform and calls `LLJIT::initialize`, which LLVM's C API lacks. The platform needs the ORC runtime archive of the LLVM install (`liborc_rt*.a` under `lib/clang/<v>/lib/<os>/`; `DARK_ORC_RT` overrides). A plain `OrcJit::new()` has no platform and runs no initializers.

## Numbers in the VM

A `Value` carries no type; the op reads it by its type and writes the result normalised to its type (`crate::vm::num`). Integers of up to 64 bits are the low `bits` of an `i64` (the bits above are ignored on reading, zero on writing), so `i32` addition wraps at 32 bits and `ult`/`slt` read the same bits unsigned/signed. Wider integers (`i128`, `i256`, ...) are the two's complement pattern as a `rug::Integer` (`Value::Wide`). A constant that does not fit its type is an error. Floats of up to 64 bits are an `f64` rounded to the type after every op (`f32`, `f16`, `bf16` correct for `+ - * /` because `f64` has more than twice their precision); `f80` and `f128` are `rug::Float`s of 64 and 113 bits (`Value::BigFloat`), whose exponent range is MPFR's, so their overflow and subnormals are not emulated. `ppc_fp128` is not interpreted. Native calls take integers up to 64 bits, `f32`, `f64` and pointers; a wide value cannot be passed to C yet. Interpreted ops: the integer arithmetic/bitwise/shift/min/max ops, `cmpi`, `select`, `extsi`/`extui`/`trunci`/`index_cast(ui)`, `bitcast` (f32/f64 with same-width integers), and the float arithmetic, `negf`, `cmpf`, `extf`/`truncf`, `sitofp`/`uitofp`/`fptosi`/`fptoui`. Vectors and tensors are not.

## The boxed entry and calling conventions

For now the VM and the JIT share one calling convention at their boundary, the **boxed entry**: a C function `void f$boxed(RawValue *args, RawValue *ret)` (`dil::vm::boxed`), with one 16-byte slot per parameter and one for the result (integers up to 64 bits zero extended in the low word, `i128` in both, floats as their IEEE bits, pointers as addresses; the types are known to both sides from the signature). Whatever tier a function is in, its entry cell holds such a function:

- **interpreted:** a libffi closure the VM makes (`Vm::make_stub`) that interprets the function, so native code can call it through the cell;
- **compiled:** the `f$boxed` wrapper the JIT adds next to every function with a scalar/pointer signature (`dark_lang_mlir::boxed`), which unpacks the slots, calls `f` (whose own convention is MLIR's, not shared) and packs the result;
- **external:** a closure that makes the C call.

So VM to native, native to VM, and native to native through a cell are all the same call. A call to a `{runtime}` declaration from JIT code allocates the slots, loads the cell and calls it (`func/mlir.rs`). The tiering thread patches a cell to `f$boxed`. An error inside a VM function that native code called cannot be returned through the slot: the VM entry keeps it (the first one wins), writes a zero result, and the `Vm::call` that native code returns to reports it (a thread-local, cleared before each native call).

Slots by type: integers up to 64 bits in `lo` (zero above their width); 65 to 128 bits in `lo`/`hi`; wider than 128 bits as a pointer in `lo` to its bytes as memory holds them, in the machine's byte order (on a little endian machine its 64-bit words, least significant first; an argument's buffer belongs to the caller; for a result the caller puts the address of room for the words in the result slot first); `f16`/`bf16`/`f32`/`f64` as IEEE bits in `lo`; `f80` (x87: mantissa in `lo`, sign and exponent in `hi`) and `f128` (binary128 across both).  `ppcf128` is the high double in `lo` and the low one in `hi`. A vector is the address of its lanes laid out as in memory (`vm::memory`, the C rules): the VM's `Kind::Vector`, with any element that has a size (integers up to 128 bits, floats of every width), any rank (the lanes are flat), the caller providing room for a result. In the JIT wrapper the lanes are loaded as one flat vector of the integer type memory has them in (an `i3` lane is a byte, an `i1` too, an `index` a 64 bit integer) and turned back, `vector.shape_cast` making a flat vector of a higher rank. Scalable vectors have no fixed size to pass.

External functions (`lib = ...`) carry `cc` is required: `c` (the platform's C convention), `dark` (our own convention: `swiftcc` at external boundaries, `fastcc` for internal helpers — see below; the VM has one convention, and an external `dark` function is treated as `c`), or a libffi convention of the target (`sysv`, `unix64`, `win64`, `gnuw64` on x86-64; `sysv`/`aapcs64` on aarch64; `cdecl`, `stdcall`, `fastcall`, `thiscall`, `pascal`, `register` on x86; `sysv`, `vfp` on arm). One the target lacks is an error listing what it has. Integers wider than 64 bits and `f16`, `bf16`, `f80`, `f128` travel in the boxed entry but have no libffi type, so they cannot cross a `cc` boundary. Integer results from C are kept as their low bits (zero above), like every VM integer.

## The `dark` convention

The convention is the **callee's**: a function our own code compiles uses `dark`, a C function uses `c`. `dark` splits external stability from internal freedom (Rust's middle ground + Odin's `swiftself`):

- **External / public / address-taken functions use LLVM's `swiftcc`** on every target that supports it (`x86_64` Linux/macOS/Windows, `aarch64` Linux/macOS/Windows, `arm`, `riscv32`/`riscv64`, `ppc64`, `s390x`, `wasm32`/`wasm64`), falling back cleanly to `ccc` on targets without `swiftcc`. `swiftcc` provides a dedicated callee-saved `swiftself` register (`r13` on x86-64, `x20` on AArch64 — never touching Apple/Windows' reserved `x18`) and **4 integer + 4 FP/SIMD return registers** (`rax/rdx/rcx/r8` and `xmm0..xmm3` on x86-64 including Windows x64; `x0..x3` and `v0..v3` on AArch64), so 24-byte `String`/`Array`/`Vec3` and 32-byte `String(ArenaRef)`/`Vec4` return directly in registers with zero stack traffic.
- **Internal / private functions (not exported, address not taken) let LLVM decide (`fastcc`)**: no external ABI contract is required, so `use_dark_convention` lowers them to `fastcc` (omitting `swiftself` so LLVM's `DeadArgElim` can strip unused context parameters, and `ArgumentPromotion`/SROA/TCO/IPRA optimize freely).
- **Context parameter (`swiftself`)**: DIL IR supports `%ctx: !llvm.ptr {swiftself}` so a context pointer can travel in the `swiftself` register (`r13` on x86-64, `x20` on AArch64) under `swiftcc` at external boundaries, falling back to an ordinary trailing `ptr` on targets without `swiftcc` and stripping `swiftself` on internal `fastcc` functions so LLVM's `DeadArgElim` can remove unused parameters automatically. `@extern("C")`, `@gpu`, and `@contextless` functions omit it. *(Exact frontend `Context` surface is still being finalized.)*
- **Values by mode (integers & structs)**:
  - **Scalars & small structs ≤ 16 B** (≤ 2 words: `str`, `Slice`, `Dyn`, `Option(i64)`) when `in`/`move` and not `Pinned`: split into 1–2 scalar registers (even on Windows x64, avoiding Win64's 8-byte C spill rule).
  - **Medium structs 17–32 B** (`String`, `Array`, `String(ArenaRef)`): passed as 1 pointer (`readonly noalias` for `in`, indirect caller-slot `noalias` for `move`, never starving Windows x64's 4 arg registers); **returned directly in 3–4 registers** under `swiftcc`.
  - **Large structs > 32 B** (e.g., 40-byte `String(Dyn(Allocator))`), `inout`, and `Pinned` types: passed by 1 `noalias` pointer; returned via hidden `sret` pointer (NRVO). A projection (`-> in T`, `-> inout T`) returns a pointer.
- **SIMD vectors & small matrices (bypass byte-size cutoffs)**:
  - **SIMD vectors** (`Simd(T, N)`, fixed and scalable SVE/RVV): always passed and returned directly in vector registers (`xmm`/`ymm`/`zmm`, `v`/`z`, RVV `v`). On public x86-64 `swiftcc` boundaries, wide vectors > 128 bits may split into 128-bit chunks for `-mcpu`-independent ABI stability, while internal `fastcc` keeps full `ymm`/`zmm` registers.
  - **Homogeneous Vector Aggregates (HVAs ≤ 4 FP/SIMD elements)** (`Vec3`, `Vec4`, `Mat2`, `Mat3`, `Mat4(f32)`): passed and returned directly in up to 4 vector registers (`xmm0..xmm7` / `v0..v7` args, `xmm0..xmm3` / `v0..v3` returns), so `mat4Mul(a, b) -> Mat4` runs 100% in SIMD registers with zero memory traffic. Larger matrices (`Mat4(f64)`, tensors) use `ptr` / `sret` / `memref`.
  - **ARM SME `ZA` tiles**: orthogonal function attributes (`aarch64_new_za`, `aarch64_in_za`, `aarch64_out_za`, `aarch64_inout_za`, `aarch64_preserves_za`, `aarch64_pstate_sm_enabled` / `aarch64_pstate_sm_body`) compose directly on top of `swiftcc` / `fastcc` / `ccc`. Normal callers receive SME results via `sret` / `memref` (`aarch64_new_za`); SME-to-SME micro-kernels keep tiles live in `ZA` via `aarch64_out_za` / `aarch64_inout_za` / `aarch64_in_za`.
- **A tuple is a struct** (`tuple<A, B>` is `struct<0: A, 1: B>`): the same rules, and a multi-value return is one tuple. Zero-size values (`()`, a tuple of them, ZST `HeapAllocator`) have no slot. `(A,)` is not `A`.
- **No unwinding**: every function is `nounwind`, a panic ends the program, and a fallible function returns a `Result`.
- **At the edges**: `cc = "c"` is the platform's C ABI (scalars and pointers direct, a struct by value through libffi in the VM; native code does not make that call yet); the VM and native code meet at the boxed entry, which stays C. Nothing that is not a scalar or a pointer crosses a boxed entry, a callback or an exported function.

The JIT does this now (`use_dark_convention` in `crates/mlir/src/orc.rs`, after MLIR's translation, which drops `llvm.cconv`): public/exported or address-taken defined functions and indirect calls get `swiftcc` (with `ccc` fallback on unsupported targets) plus `swiftself` on marked context parameters and matching direct call sites; private non-address-taken functions get `fastcc` so LLVM optimizes them freely; `$boxed` entries and C declarations stay `ccc`. For scalars on x86-64 and AArch64 `swiftcc` uses the same leading argument/return registers as C. A host that calls a public `f` as `extern "C"` is right only for scalars and pointers without `swiftself`: anything else goes through `f$boxed`.

## Memory, structs and vectors in the VM

After the VM lowering a `memref` is a `struct<alloc, aligned, offset, size.., stride..>` and its loads and stores are `llvm` memory ops, so the VM runs memref (and affine/scf, once lowered) programs on real memory:

- `Value::Struct` holds the fields in declared order (`struct.make`/`extract`/`insert`/`unpack`); `Value::Vector` holds the lanes. A memref argument from the host is a `Value::Struct` descriptor over an address (`Vm::add_buffer` gives one).
- `llvm.load`, `llvm.store`, `llvm.getelementptr` (the element type and the indices give the byte offset), `llvm.alloca`, `llvm.ptrtoint`, `llvm.inttoptr` and `llvm.mlir.zero` read, write and step by the IR type's layout (`vm::memory`, the same C rules native code uses). `llvm.mlir.global` data is put in the runtime when the source is added (`IrDialect::vm_define`), where `llvm.mlir.addressof` and the JIT find it. `llvm.atomicrmw` and `llvm.cmpxchg` are interpreted too (below).
- `llvm.alloca` is a bump allocation in the thread's `dark_lang_adt::sync_bump::SyncBump`: a function takes a checkpoint when it starts and restores it when it returns (however it returns), so a whole stack of calls is freed by one cursor move and the chunks are reused.
- Elementwise `arith` ops on vectors run the scalar op on every lane (with the lane's own type, so `i8` lanes wrap at 8 bits); `dense<..>` vector constants, `vector.splat`/`broadcast` (a scalar), `extract`/`insert` (one position), `extractelement`/`insertelement` and `fma` are interpreted. Other `vector` ops and multi-dimensional positions are not.

## Tiering

The tiering thread compiles the function it was asked for and the functions it calls that are not compiled yet, as one module (`build::build_functions`); the functions compiled before are only declared there and resolve to the earlier modules in the same JIT. `Tiering::deoptimize(id)` puts a function back in the VM (its entry goes back to the VM's own, `Runtime::revert`), and each time it is given up the next try waits for twice as many calls. External functions the VM resolved (`dlsym`, `symbol=` renames, libraries other than the process) are defined in the JIT too (`ObjectLoader::define`), so native code calls them.

A function with a memref parameter has a boxed entry too: the slot points at the descriptor's words (`alloc`, `aligned`, `offset`, sizes, strides; the VM's lowered struct is the same bytes). The JIT wrapper loads MLIR's descriptor struct from it and casts it to the memref (`builtin.unrealized_conversion_cast`; the conversion casts it back and the pair cancels). A memref result works the same way (the caller provides room for the descriptor and puts its address in the result slot). A call through an entry cell (`{runtime}` declaration) takes a memref argument too: the generated code takes the memref apart (`memref.extract_strided_metadata`, `extract_aligned_pointer_as_index`) into the descriptor words in a buffer, and rebuilds MLIR's descriptor struct (`!llvm.array` is a type of the IR's `llvm` dialect for this) from the words of a memref result.

### Floats LLVM cannot compute with (`f80`, `ppcf128`, `f128`)

MLIR's C API cannot make `f80`/`f128` (the shim, `crates/mlir/shim/lljit.cpp`, does: `mlir::Float80Type::get`, `Float128Type::get`) or the attributes of the `vector` dialect (combining kinds and iterator types, by name), and has no `ppcf128` at all. So the JIT computes with these floats by helpers, `dark_lang_dil::vm::emu`:

- An emulated float is carried as an `i128` of its bits (`f80` off x86 and `ppcf128` everywhere; `f128` stays an `fp128` and is bitcast around the calls). The type conversion is in `MlirTypes` (`carried_as_integer`).
- `arith` and `math` ops that need them (every float op for the carried kinds, and for `f128` the `math` ops, `remf`, `maximumf`/`minimumf`/`maxnumf`/`minnumf`, constants, conversions) are calls of `__dark_<f80|ppc|f128>_<op>`: all `math` functions, `add`/`sub`/`mul`/`div`/`rem`/`neg`, the four min/max, `cmp` by `cmpf` predicate, `fma`, `fpowi`, the four tests (`isnan` ...), conversions from and to `f64`, `i64`/`u64`, integers of any width (through a buffer of words) and between the three kinds. Each computes with MPFR at 64, 106 or 113 bits, so every result is correctly rounded. `vector.reduction`, `fma`, `outerproduct` and `contract` on vectors of them are unrolled over the lanes (the shapes are static), and `vector.print` calls a printer per lane.
- A module declares the helpers it uses (`MlirEmit::helpers`), `OrcJit::add_builtins` defines all of them, and the binary128 routines of the compiler runtime (`__addtf3`, ... in `softfloat.rs`, a binary128 travelling in a `wide::u8x16`, the vector register the C ABI uses for `__float128`) when the runtime archive lacks them (Apple's arm64 does). On x86 `f80` is the hardware's.

### Vectors and `math`

Every op of `vector` and of `math` is interpreted, and compiled: `reduction`, `shuffle`, `swizzle` (dynamic per-lane table lookup, zeroing out-of-range lanes), `shape_cast`, `transpose` (any permutation), `broadcast` (a scalar, or a vector whose dimensions line up with the last ones, a dimension of 1 stretched), `fma` (fused at the precision of the type), scalable vectors (the VM and native code both run at the machine's `vscale`: `memory::vscale()` reads it, 4 on an Apple M4 whose scalable vectors are SME's streaming mode, where the JIT marks each function that has a scalable vector `aarch64_pstate_sm_body` so it switches mode itself; `DARK_VSCALE` overrides it), `extract`/`insert` at constant positions of any number of leading dimensions, `bitcast` (through memory, by layout), `load`/`store` on a memref descriptor, `create_mask`, `outerproduct`, `print`. One-dimensional vectors of `i8`, `i16`, `i32`, `i64`, `f32`, `f64` that fill a 128, 256 or 512 bit register are held as native SIMD registers (`wide`, `vm/simd.rs`): elementwise `arith` and `reduction` on them are single vector operations, and every other vector keeps boxed lanes; the two are the same value (equal when their lanes are, readable through `Value::lanes`). The atomics `llvm.atomicrmw` and `llvm.cmpxchg` are compare-and-swap loops on 1, 2, 4 and 8 byte values. `transfer_read`/`transfer_write` lay the vector on the last dimensions of a memref descriptor (identity map; lanes past the edge read as the padding and are not written), and `contract` runs any indexing maps (arbitrary affine expressions of the iteration dimensions, so convolutions too: `acc[c] = combine(acc[c], a[a] * b[b])` over the iteration space, `combine` being `add` or the `kind` attribute's: `mul`, `and`, `or`, `xor`, `minsi`, `maxsi`, `minui`, `maxui` and the float min/max). A transfer's `permutation_map` may transpose the dimensions or broadcast one (a constant 0). The extent of a dimension of a `contract` comes from an operand result that is that dimension alone. `math` runs every op elementwise on scalars and vectors of any rank, floats at the precision of their type with MPFR (correctly rounded) and integers (`ctlz`, `cttz`, `ctpop`, `bswap`, `absi`, `ipowi`) on their patterns of any width. `vector.print` shows integers as signed numbers of their width, floats as their own type, and one nesting level a dimension, as the runtime does; native code prints through the runner utilities (`printI64`, `printF32`, ..., defined by the JIT).

For the JIT the vector dialect goes through MLIR's own lowerings (`vector-to-scf` for transfers, `vector-to-llvm` for the rest: masks, shapes, transposes, products). What MLIR does not take is converted first (`vector/mlir.rs`): `splat` is `broadcast`; `extractelement`/`insertelement` are `extract`/`insert` with a dynamic position; `swizzle` lowers to native byte-table intrinsics (`tbl1`, `vtbl2`, `pshufb`, `i8x16.swizzle`, `vrgather.vv`, `vperm`, `vshuf.b`) or a pure-SSA `log2(N)` vectorized binary mux tree on all other targets and widths; the permutation, mask, combining kind, iterator types, transfer segment sizes and `in_bounds` are the attributes MLIR wants; a `contract` whose indexing maps are not projected permutations (a convolution's `d0 + d1`) is unrolled over its static iteration space.

## The interpreter's stack

IR-to-IR calls do not recurse in Rust. `Vm::run` keeps a stack of activations over one register file (`Vec<Value>`): `func.call` returns `Flow::Call`, the loop pushes an activation, `func.return` pops it and puts the value in the call op's result. Depth is limited by `Vm::set_max_depth` (default `MAX_DEPTH` = 1,000,000; `calls nested deeper than N` is an error, never a crash). Only native code or host functions that call back into the VM nest on the thread's stack (limit 200).

A function is precompiled once (`vm::code::FuncCode`, cached in `Callable::Ir`): each op has its dialect and name cached, each value a slot, each block an index. Plain scalar integer ops (constants, `addi/subi/muli/andi/ori/xori`, `cmpi`, `cf.br`, `cf.cond_br`, `func.return`) are `Fast` instructions that skip the dialect. Allocas of an activation are released with its checkpoint, innermost first.

Release timings (1M-iteration loop / fib(25) / 5,000-deep recursion): 1.36 s / 348 ms / stack overflow before; 92 ms / 35 ms / 1.4 ms after (a 100,000-element f64 fill+sum: 19 ms). `func.call` is a `Fast` op too: the callee is looked up once per call site.

## On-stack replacement (OSR)
Tiering replaces the entry of a function, which only helps the *next* call: a function called once that loops a million times would stay in the interpreter. So the interpreter counts, per activation, how often each block is entered by a backward branch (a loop header). At the threshold (`Tiering::set_osr_threshold`, default `OSR_THRESHOLD` = 2000) and again every 256 entries while there is nothing yet, it asks the `OsrHook` (`Tiering::osr_hook()`, installed with `Vm::set_osr_hook`) for native code that **continues the function from that header**. `vm::osr::plan` says what such code needs: the blocks reachable from the header, and as parameters the header's block arguments followed by every value those blocks use and do not define (in the order the function defines them, the same on both sides). `build::build_osr` makes a function `f$osrN` with those parameters (an entry block that branches to the header; the loop's blocks as they are; the other functions declared, called through their entry cells) and its boxed entry; the JIT thread compiles it in the background. The loop goes on in the VM meanwhile; at the first header entry after the code is ready the interpreter calls it with the current values (the allocas and the data are where they were: native code uses the same memory) and returns what it returns, an error included. Nested loops work (the inner header gets hot first and the native code goes on through the outer loop too). A function with ops that have regions, or a loop that uses a value nothing defines, is not continued (`osr_outcome` says why; the loop stays in the VM). Nothing moves to native code while a debugger is attached. `dark FILE --run F` uses it by default (`--no-jit` to interpret only): a 3-million-iteration loop called once takes 53 ms instead of 2.8 s (debug build; LLVM turns a sum loop into a formula, so release numbers are even lower).

## What the JIT thread compiles first
Requests (a function that reached its call threshold, a loop that reached the OSR threshold, a function marked `force-jit`) go to the JIT thread, which keeps the ones it has not started in a queue and always takes the **hottest** next: the most calls, counted when its turn comes (a function that kept running while it waited has moved up), or the most trips round a loop; the older request among equals. So a program that is hot everywhere gets native code for what pays most first. A function the JIT cannot compile stays in the VM for good; one that is given up (`Tiering::deoptimize`) is tried again after twice as many calls each time. There is no automatic deoptimization: the JIT makes no speculative assumptions (types are explicit and nothing is inlined on a guess), so native code never has to be thrown away because an assumption failed; the first such trigger will come with the first speculation.

## The programs' heap, and the report of what is not freed
The VM has a heap of its own that every program (and the JIT) uses: `malloc(size)`, `free(ptr)`, `realloc(ptr, size)`, `calloc`, `aligned_alloc` and `posix_memalign`, C functions backed by mimalloc (`vm::heap`). They are what `memref.alloc`/`dealloc`/`realloc` lower to in the VM (`func.call @malloc` / `@free`), so a program declares `func.func private @malloc(index) -> ptr` and `@free(ptr)` (no `lib` attribute; one that says `lib = "c"` is bound to the VM's too). For the interpreter they are external functions; for the JIT they are symbols of the runtime (`Runtime::export`) that ORC resolves ahead of the process's libc, so native code allocates through the same functions, and MLIR's own `memref` lowering, which calls `malloc`/`free`, gets them without anything else.

Each live block is kept in a map ordered by address (start, size, where it was allocated, thread), which answers "is this pointer inside a block I made?":
- a block still live when the last handle of the `Vm` is dropped is a **leak**; the report (printed to stderr unless `Vm::set_leak_report(false)`, or read with `Vm::leak_report()`) groups the blocks allocated at the same place and shows each place with the stack trace renderer: the functions with the source line and the values the op reads (`@make`, `@leaky`), or for native code the frames the frame-pointer walk finds, named from the functions the JIT made and the loader's symbols;
- `free` of an address that is not the start of a live block is **recorded and ignored** (nothing is freed or passed on): already freed (the last 65,536 freed addresses are remembered), inside a block, or not from this heap. A pointer that the system's allocator confirms is one of its own live blocks (on macOS, `malloc_size`: a C library's `strdup`, `getline`..., freed by the program with `free`) is passed on to libc's `free` and counted in `Stats::foreign_frees`: that is not an error (what a C library allocates is not tracked, so it is never reported as a leak either). Where that cannot be asked safely (other platforms) it is recorded as unknown and ignored, and so is a pointer nobody knows. `realloc` of such an address likewise;
- `Vm::stats`-like counters are always kept (`Heap::stats`: allocations, frees, live blocks and bytes, peak); `Heap::set_sites(false)` stops the recording of where blocks were allocated (the stack capture costs about a microsecond per allocation).

**Giving a block to the host.** A result marked `own` (`attributes {res_attrs = [{own}]}`, the ownership dialect's way of saying the caller frees it) is handed over by `Vm::call_owned(name, args)`, which returns the value and an `Owned`: for a pointer result an `OwnedBlock`, which the host reads (`as_slice`), copies out (`into_vec`) or keeps; for a memref result an `OwnedMemref`: the buffer (the descriptor's `alloc` block) with the descriptor's offset, sizes, strides and the element size, and `to_bytes()` that copies the elements out in row-major order whatever the strides. The block is taken out of the VM's accounts (not a leak) and frees the memory when dropped. `Vm::adopt(address)` does the same for any live block by address. A result that is not `own` stays the VM's: a pointer into memory the VM still owns. Errors have stack traces the same way (`Vm::call_traced`, `VmError::render`).

**What the report does not see.** An optimizing LLVM deletes a `malloc` whose block is only stored to or freed (a dead allocation), as it does in any compiled program: those allocations never happen, so they are neither counted nor leaks (`-O0`, `Policy { level: 0 }`, keeps every one, which is what the tests of the tracker use). Blocks the program lets escape (returned, passed to a function, stored in memory that is read) are real and are tracked. A report describes the allocations that happened, in the VM and in native code alike, from any number of threads (the map is behind one lock, a native stack is captured by walking frame pointers inside the thread's own stack: about 100 ns).

**Checking accesses.** `Vm::set_check_memory(true)` (`--check-memory` of `dark --run`) makes every `llvm.load`/`llvm.store` (and so `memref`'s) look at the heap before it touches memory, and the first wrong one stops the run with a backtrace:
- an access past the end of a block or before its start, when it lands within 16 bytes of a block ("8 bytes after the end of the 16-byte block"), and one inside a block that was freed (with where it was allocated and where freed);
- a read of bytes nobody wrote: each block keeps a bitmap of written bytes (`calloc` and `memcpy`/`memmove` destinations count as written, `realloc` keeps what was written and the new tail is not, and a block handed to a C function is taken as written there, since the VM cannot see what C does with it).
- addresses that are not the heap's (the stack, static data, a C library's blocks) are not judged.

The checks are only on while the flag is set (the fast load/store paths step aside for the dialect's own, which check), so a run without it costs one relaxed atomic load per access. **Native code** is checked too: with `Policy { check: true, .. }` (`--check-memory` of `dark --run`) the JIT's front end runs the `check-accesses` pass, which puts a question before the accesses it cannot show are right. **A refused access stops the code, at the access**: the report (the message, and a stack trace that points at the access in the source the program was written in: the front end's file and line when it has one, else the IR text; no machine frames, `Vm::call_traced`) is the error of the call that started the native code (the JIT installs a `NativeGuard`, `setjmp` and `longjmp` in its C++ shim, and the VM calls native code through it), so a host gets `Err(report)` and goes on; the block the stopped code could not free stays. Where there is no guard (code on a thread that native code made) the report goes to stderr and the process exits with status 1. `cargo run -p dark-lang-mlir --example native_check` is a host that does this, and `examples/dil/native_check.dil` has the programs (`dark examples/dil/native_check.dil --run fill --arg 6 --jit-eager --check-memory`). A counted loop (one body block, the test at its head the only way out, `base[i]` for the counter) asks once before the loop about all the bytes of its trips (`hoist_loop_check`; a hot loop continued natively uses `check-accesses-in-place`, which does not hoist). A `memref.alloc` of a shape the function knows, all of whose accesses the shape contains, is not asked about at all. The native check keeps a per-thread cache of the last two blocks it answered for (no lock on a hit). The checks are calls that do not return when they fail, so the code never has to go on after a wrong access, nothing is rewritten to make it harmless, and asking twice is asking once. (The interpreter's checks are errors of the call, as before.)

* A `!llvm.ptr` load or store asks `__internal_dark_check(address, bytes, write, site)` (`site` is the number the runtime knows the place of the access by): the block must be live and the bytes written (before a call of a C function, or of a function of the program with a block the code owns, `__internal_dark_escape` says the block may have been written there).
* A `memref` access holds each index to its dimension with a **comparison in the code** (`index <u size`) that branches to a block ending in `llvm.unreachable`, which calls `__internal_dark_index` to say which index and ends the program; for a plain layout it also asks `__internal_dark_check` of the element's address (`memref.extract_aligned_pointer_as_index` plus the linear index), so a freed buffer is found and the bytes written count.
* A block of a size the function knows and still has, at an offset not known to be inside, is compared with its size in the same way (the call that says by how much, `__internal_dark_bounds`, is on the failing path only).
* A hot loop goes native with its checks: the continuation is made from a copy of the VM's (lowered) module that `check-accesses` has been run on, and the values it takes are named by the `OsrEntry`. A `memref` index is tested against its shape by `check-indices`, which the VM runs before lowering when memory checking is on (set it before adding the source; `add_source` declares `__internal_dark_index` for it, a module from `add_module` must declare it itself or its indices go untested), so the interpreter and the native loop both refuse an index outside the shape. A refused access in the loop is a trace of the function's frame at the access, with no jump between the interpreter and the loop.

**Questions the code answers itself.** An access that the function shows is right gets no call at all, as with the bounds checks the JVM drops: a constant place, or one a loop counts up to a constant bound, in a block of constant size (`malloc` or `llvm.alloca`) that the function made, keeps to itself (it is only offset, loaded and stored, or given to a call, which counts as a place where it may end) and has not freed on any path to the access; and an index a `memref`'s static shape contains. What is known of an index: constants and sums and products of them, a loop's counter that starts at constants, steps up by constants and is below a constant bound where it is used, the width of the integer it was made from (an `i8` is below 256), a remainder or a mask by a constant, and `{range = [lo, hi]}` on the op that made it (the program's word). The comparisons that are left are ordinary integer comparisons followed by a branch to code that cannot be reached when they hold, which LLVM folds when it can show them true (a loop bound, a `min`, a `select`, an `assume`): the checks cost nothing where LLVM proves the access. A question asked twice for the same address with no call between (a call may free the block) is asked once, and a read is covered by an earlier write but not the other way round. These are only in the JIT's code: the VM has its own check. The calls are not marked pure for LLVM: that would let it hoist a check above the branch that guards the access and end the program for an access that never happens. What the code knows is also told to LLVM: `{range = [lo, hi]}` on an op becomes `llvm.intr.assume (lo <= x <= hi)` after it (the pass `assume-ranges`, on in every JIT build: the attribute is a promise, undefined behaviour if it is false).

**Debug and release.** `dark --run` keeps the account by default (`--accounting full`: leak report with stacks, bad frees, the hand-over of blocks to the host) and `--release` does not (`--accounting off`: the program goes straight to the allocator, and a bug such as a double free is the program's own). `--accounting counters` only counts, and `--check-memory` brings `full` back.
