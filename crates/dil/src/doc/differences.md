# Differences from MLIR, planned work, limits

## Differences, already implemented

| Area | MLIR | DIL |
|---|---|---|
| Integer types | `i32`, `si32`, `ui32` | `iN` of any width, signless only; signedness belongs to ops |
| Successor operand types | repeated: `^bb1(%x : i32)` | optional: `^bb1(%x)` |
| Attribute dictionary vs region | needs an `attributes` keyword | decided by contents; `#{...}` always a dictionary |
| Alias namespaces | `#a`, `!a` | the same; no symbol aliases; duplicates are an error with a note |
| Parser errors | stops at the first | lossless tree, recovery per statement, one diagnostic per mistake |
| `array<i32: 1, 2>` | exists | does not: use a list or `dense` |
| Properties vs attributes | two mechanisms | one (planned: declared fields, dotted keys discardable) |
| Inline asm | GCC constraint strings, `$0` operands | named, typed `ins/outs`, parsed body, inferred clobbers |
| Dialect attributes | `#d.n<...>`, builtin `affine_map<>` | `#d.n<...>` uniformly (`#affine.map<...>`) |

## Planned

- **Declarative assembly format**: one description driving the parser, printer and arity checks,
  interpreted at runtime (plugins cannot use codegen). After the hand-written helpers settle.
- **Type inference** from usage: untyped `dense<...>`, literals, successor operands.
- **Comments as trivia** in the CST, for a formatter.
- **Optional locations** in the IR, aliasable and reusable (`#loc`).
- **`index`** stays abstract; a `target` dialect acts as a preprocessor: `target.*` query ops are folded
  against the target triple, constant `scf.if` conditions pick a branch, and the untaken branch
  (including cross-architecture asm) disappears. An index-to-`iN` lowering runs afterwards.
- **One op-data mechanism**: declared, typed fields; a dotted key (`llvm.hint`) is discardable.
  Replaces `<{...}>` plus `{...}`.
- **Symbol resolution** to ids with "first defined here" notes, and **structured verification passes**.
- **Overlap of `tensor`/`memref`/`vector`**: handled with the ownership dialect if needed.
- **Interpreter and a JIT/VM**. The IR stays friendly to them; asm blocks are native only and need a
  `target` guard.

## Limits

| What | Limit | Why |
|---|---|---|
| ids (`NodeId`, `TokenIndex`, `TypeId`, ...) | `i32`: about 2.1 billion per arena, `-1` is invalid | `IndexType = i32` |
| bytes in one source file | 4 GiB (`u32` token offsets, line starts, `Span`) | `u32` offsets |
| nesting of regions, types, attribute values, expressions | 128 | `Parser::nested` |
| diagnostics per file | 100 (then one notice) | `MAX_ERRORS` |
| integer type width | `u32::MAX` (the CST accepts any digits) | `Type::Integer(u32)` |

**Overflow is not checked today.** `ConcurrentPool::intern` converts its position with `as i32`, which
wraps past 2^31 and produces an invalid or negative id silently. Checked conversions that fail with a
"module too large" diagnostic are the first fix.

### Modules larger than the limits

The 4 GiB figure applies to *source bytes*; ids run out at 2.1 billion entries, which at tens of
bytes each is tens of gigabytes of nodes, so memory is the practical ceiling before ids are. The plan,
in order:

1. **Fail loudly.** Checked index conversion and offset checks, with a diagnostic naming the limit.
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
