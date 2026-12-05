# DIL language reference

DIL is a compiler IR with **MLIR's syntax and data model, and MLIR's shortcomings fixed**.
Anything not listed in [`differences`](self::differences) is spelled exactly as in MLIR.
The one deliberate exception: **a dialect parses its own bodies** (the contents of
`<...>` on its attributes and types, its custom op syntax, its expressions).

This module is the reference for every part of the language. Start here, then read the chapter
for the part you need:

| Chapter | What it covers |
|---|---|
| [`lexical`](self::lexical) | tokens, literals, comments, how numbers and words are split |
| [`aliases`](self::aliases) | `#name = attribute`, `!name = type`, lookup order |
| [`attributes`](self::attributes) | every attribute value, typed literals, builtin attributes |
| [`types`](self::types) | scalar, shaped, function and dialect types |
| [`operations`](self::operations) | generic and custom ops, regions, blocks, successors, locations |
| [`panics`](self::panics) | panic strategy (`abort`), asserts, stack reporting |
| [`affine`](self::affine) | `#affine.map<...>` and `#affine.set<...>`, the store, simplification |
| [`asm`](self::asm) | inline assembly blocks for every ISA |
| [`gpu`](self::gpu) | `gpu.launch`, shared memory, subgroup/block reductions, offload backends |
| [`converter`](self::converter) | CST to IR conversion, symbols, custom-syntax `IrConverter` hook |
| [`builder`](self::builder) | procedural Rust builder (`dil::builder`) |
| [`verify`](self::verify) | verification, ownership, purity, simplification, and lowering passes |
| [`declarative`](self::declarative) | declarative op specs driving parser, converter, and printer |
| [`stdlib`](self::stdlib) | built-in dialects (`arith`, `func`, `cf`, `scf`, `memref`, `tensor`, `dyn`, `rewrite`, `llvm`, ...) |
| [`dialects`](self::dialects) | how to write a dialect: hooks and the parser helper catalog |
| [`recovery`](self::recovery) | error recovery rules, limits, how loops stay safe |
| [`grammar`](self::grammar) | the whole language in one grammar |
| [`testing`](self::testing) | the test harness and suites |
| [`differences`](self::differences) | how DIL differs from MLIR, planned work, size limits |
| [`vm`](self::vm) | the core interpreter and 16-byte bytecode engine |
| [`jit`](self::jit) | two-tier MLIR/ORC JIT, OSR, speculation, deoptimization, inlining |
| [`performance`](self::performance) | `perf` and `ir_vs_mlir` benchmark harnesses |

## Pipeline

```text
source text
  -> lexer          TokenizedBuffer        (lexer/)
  -> CST parser     events -> Cst          (parser/cst)      lossless, always complete
  -> converter      CST -> IR              (parser/convert)  types and symbols resolved as it goes
  -> passes         STANDARD / VM_CHECKS   (parser/passes, parser/verify)
                    structure, types, ownership, purity, target, generics, simplify + e-graph, gvn
  -> lowering       LOWER / VM_LOWER / FOR_MLIR
  -> execution      VM bytecode engine     (crates/dil/src/vm)
                    tiered MLIR/ORC JIT    (crates/mlir)
```

The CST keeps every token (comments excluded) and marks errors with `Error` nodes, so a file with
mistakes still produces a full tree. Tools (formatter, IDE) can use it without the IR.
Nothing in the CST depends on a `Context` except which dialect owns a name.

## Layout

```text
crates/adt/src/        shared arenas, bitsets, dom_tree, maps (ahash + DashMap), lock-free structures
crates/common/src/     shared runtime, value stores, lexer primitives
crates/dil/src/
  lexer/               fast byte-matched lexer + parallel chunking
  parser/cst/          grammar, op, asm, expr, recovery, diag, dialect hooks, builder
  parser/convert/      CST -> IR converter and parallel converter
  parser/dialects/     builtin, arith, func, cf, scf, memref, tensor, affine, dyn, rewrite, llvm, asm, gpu, ...
  parser/ir/           IR arenas, types, attrs, symbols, dumper, .dilm binary format
  parser/passes/       verify, ownership, simplify (+ e-graph), gvn, lowerings
  vm/                  core interpreter, compact bytecode VM, heap checker, OSR, deopt, GPU
  testing/             harness + suites (see `testing`)
  doc/                 this reference
crates/mlir/src/       MLIR builder, lowering, two-tier ORC JIT, tiering worker, benchmarks
examples/dil/          runnable examples: alias, attributes, ops, asm, vtable, jump_table, ...
```

## Things that are true everywhere

- **No terminators, no newline rule.** An operation ends where its parser stops; the next token
  starts the next statement. `;` is accepted and ignored between statements. The only place
  line breaks matter is an asm body (see [`asm`](self::asm)).
- **Comments** are `//` to the end of the line.
- **Names are resolved late.** The CST records spellings; whether `i7` is a type, `%x` is defined
  or `@f` exists is for the converter and verifier.
- **Errors never stop the parser.** One mistake reports one diagnostic and parsing resumes at the
  next statement (see [`recovery`](self::recovery)).

## Running

```text
cargo run -p dark-lang-cli -- file.dil              parse, check, print diagnostics, exit code 1 on error
cargo run -p dark-lang-cli -- file.dil --dump-cst   print the syntax tree
cargo run -p dark-lang-cli -- file.dil --dump-ir    print the lowered IR
cargo run -p dark-lang-cli -- file.dil --run        execute on the VM / tiered JIT
cargo test -p dark-lang-dil --lib                   DIL unit tests (~2,080 tests)
cargo test -p dark-lang-mlir --lib                  MLIR & JIT tests (~200 tests)
```

## Status

| Part | State |
|---|---|
| lexer, CST grammar, aliases, attributes, types | done |
| generic and custom ops, declarative op specs, regions, blocks, locations | done |
| CST -> IR converter, procedural builder, `.dilm` binary format | done |
| verification (structure, types, dialects, ownership, purity, asm ISA tables) | done |
| optimization passes (simplify + integer/float e-graphs, GVN, SROA, affine, bufferize) | done |
| VM core interpreter + compact bytecode engine + memory/leak checking | done |
| two-tier MLIR/LLVM ORC JIT (OSR, speculation, inlining, deopt) | done |
