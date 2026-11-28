# Differences from MLIR, planned work, limits

## Differences, already implemented

| Area | MLIR | DIL |
|---|---|---|
| Integer types | `i32`, `si32`, `ui32` | `iN` of any width, signless only; signedness belongs to ops (there are no `siN` or `uiN`) |
| Successor operand types | repeated: `^bb1(%x : i32)` | optional: `^bb1(%x)` |
| Attribute dictionary vs region | needs an `attributes` keyword | decided by contents; `#{...}` always a dictionary |
| Alias namespaces | `#a`, `!a` | the same; no symbol aliases; duplicates are an error with a note |
| Parser errors | stops at the first | lossless tree, recovery per statement, one diagnostic per mistake |
| `array<i32: 1, 2>` | exists | does not: use a list or `dense` |
| Properties vs attributes | two mechanisms | one (planned: declared fields, dotted keys discardable) |
| Inline asm | GCC constraint strings, `$0` operands | named, typed `ins/outs`, parsed body, inferred clobbers |
| Target-dependent code | `#if`-style conditional compilation outside the IR | `target.if` chains and a `target` function attribute, resolved by the standard pipeline |
| Dialect attributes | `#d.n<...>`, builtin `affine_map<>` | `#d.n<...>` uniformly (`#affine.map<...>`) |

## Built since

- **Declarative op descriptions** (`parser::declarative`): one spec and format string drive an op's
  parser, converter and printer (see [`declarative`](crate::doc::declarative)).
- **Symbols**: tables, `@a::@b` lookup, `E063`/`E064` with "first defined here".
- **Generic functions and types**: parameters written where they are used, as in MLIR (`!gen.t<0: number>`, `#gen.v<1>`; no header), checked once where they are written; a body works on them with `gen` ops (`gen.add`, lowered per instance), bounds are `gen.trait`s, plus `type.def`, `where`, and specialization in both DIL and MLIR (see [`generics`](crate::doc::generics)).
- **Locations** are aliasable (`#loc`), and each diagnostic marks the whole construct.
- **A standard check pipeline** (`verify-structure, verify-types, simplify, verify-dialects`): the types are checked before anything reads them, and code for another target is removed before the dialects check it (see
  [`verify`](crate::doc::verify)). Types are written, never inferred; `--verify-each` checks them after every pass.
- **Target selection**: `target.if {arch = "aarch64", os = "linux"} { ... } else { ... }` and
  `func.func @f() #{target = {...}}`, which erases the function on other targets.
- **Inline asm verification** against ISA tables generated from LLVM for 17 architectures, and SPIR-V against the Khronos grammar, written result-first
  (`%r = OpIAdd %t %a %b`) or in the grammar's order (see [`asm`](crate::doc::asm)).
- Dialects for `arith`, `func`, `cf`, `scf`, `memref`, `tensor`, `affine`, `type`, `llvm`, `gpu`, `asm`, and more (see
  [`stdlib`](crate::doc::stdlib)).
- **VM and two-tier JIT**: core interpreter, compact 16-byte bytecode engine, heap/bounds checking, and an MLIR/LLVM ORC JIT with OSR, argument speculation, cross-module inlining, and deoptimization (see [`vm`](crate::doc::vm) and [`jit`](crate::doc::jit)).
- **Asm clobber inference** from the ISA tables (`asm_to_llvm`).

## Planned

- **Type inference** is not planned for the IR: types are explicit (a front end that wants inference does it before emitting dil).
- **Comments as trivia** in the CST, for a formatter.
- **`index`** stays abstract; an index-to-`iN` lowering runs after the `target` queries are folded
  (the queries themselves are built: see [`verify`](crate::doc::verify)).
- **One op-data mechanism**: declared, typed fields; a dotted key (`llvm.hint`) is discardable.
  Replaces `<{...}>` plus `{...}`.
- **Specialization** is built (`specialize`, see [`verify`](crate::doc::verify)). `erase-generics` drops the generic functions nothing reaches. Still to come: instances shared across modules. (Structural and dialect verification are
  built: see [`verify`](crate::doc::verify).)
- **Overlap of `tensor`/`memref`/`vector`**: handled with the ownership dialect if needed.

## Limits

| What | Limit | Why |
|---|---|---|
| ids (`NodeId`, `TokenIndex`, `TypeId`, ...) | `i32`: about 2.1 billion per arena, `-1` is invalid | `IndexType = i32` |
| bytes in one source file | 4 GiB (`u32` token offsets, line starts, `Span`) | `u32` offsets |
| nesting of regions, types, attribute values, expressions | 128 | `Parser::nested` |
| diagnostics per file | 100 (then one notice) | `MAX_ERRORS` |
| integer type width | `u32::MAX` (the CST accepts any digits) | `Type::Integer(u32)` |

**Overflow is checked, but fatal.** Stores convert positions with `index::checked_index`, which panics
with "module too large: N entries exceed the 2147483647 entry limit" instead of wrapping into a negative
(invalid) id. A recoverable diagnostic needs fallible store APIs and is not done.

### Long-lived processes

Pools (types, attributes, blobs, strings, numbers) are append-only: ids are never reclaimed. A host
that keeps one `Context` across many compilations (language server, JIT, daemon) should:

- use one `Context` per compilation where it can;
- call `Context::check_capacity()` between compilations. It returns `ContextFull` (naming the pool)
  once a pool passes three quarters of the id space, and the host starts a fresh `Context`;
- watch `Context::usage()` and `SharedValueStores::usage()` for the counts.

Integer literals that fit an `i64` are deduplicated, so repeated constants do not consume ids.

### Modules larger than the limits

The 4 GiB figure applies to *source bytes*; ids run out at 2.1 billion entries, which at tens of
bytes each is tens of gigabytes of nodes, so memory is the practical ceiling before ids are. The plan,
in order:

1. **Fail loudly.** Done for ids (`checked_index`, panics). Still to do: `u32` source-offset checks and a recoverable diagnostic.
2. **Keep big data out of the graph.** Large constants are `dense_resource<"blob">` entries in a
   resource store with 64-bit offsets (mmap), not nodes. An attribute holds a small id.
3. **Shard by unit.** Types and attributes are uniqued, so their pools stay small however big the
   module is. Operations, values and blocks belong to a unit (a function, a file, a symbol-table
   op) with its own arenas and local 32-bit ids; a cross-unit reference is a symbol id, or a
   `(unit, local)` pair of two `u32`s when an op must be named. Passes already anchor on ops, so they
   work unit by unit.
4. **Load units lazily** from disk (serialised per function), so a module far larger than memory is
   processed one unit at a time, and in parallel.
5. **Wide ids everywhere** (a generic `IndexType`) is the last resort: it grows every operand and
   every table, and spreads generics through the code.

Source files above 4 GiB are not supported; split them (a module may span many files, each with its
own offsets).
