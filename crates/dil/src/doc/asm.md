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
  to guard it (a `target` function attribute or an `scf.if` on `target.is`);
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
  the block with `target.is {feature = "..."}`, or compile for a core that has it. A feature nothing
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

An asm block is native code. An interpreter or VM cannot run it, so keep it under a target guard that
selects an IR fallback; a verifier rule should warn on an unguarded block in a module meant to be
interpreted. The JIT can print the explicit bindings as LLVM inline-asm constraints (`x0` becomes
`{x0}`) and the body as text, or encode with the ISA blob directly.

## CST nodes

`AsmBindingList`, `AsmBinding`, `ClobberList`, `AsmBody`, `AsmInst`, `AsmRawInst`, `AsmPrefix`,
`AsmPredicate`, `AsmLabel`, `AsmDirective`, `RegName`, `AsmMemAddr`, `AsmPreIndex`, `AsmRegList`,
`AsmShift`, `AsmSymImm`, `AsmDecorator`.
