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
| [`affine`](self::affine) | `#affine.map<...>` and `#affine.set<...>`, the store, simplification |
| [`asm`](self::asm) | inline assembly blocks for every ISA |
| [`dialects`](self::dialects) | how to write a dialect: hooks and the parser helper catalog |
| [`recovery`](self::recovery) | error recovery rules, limits, how loops stay safe |
| [`grammar`](self::grammar) | the whole language in one grammar |
| [`testing`](self::testing) | the test harness and suites |
| [`differences`](self::differences) | how DIL differs from MLIR, planned work, size limits |

## Pipeline

```text
source text
  -> lexer          TokenizedBuffer        (lexer/)
  -> CST parser     events -> Cst          (parser/cst)      lossless, always complete
  -> converter      CST -> IR              (parser/convert)   types and symbols resolved as it goes
  -> passes         verify-structure, verify-types, mem2reg, simplify (target.if + constant folding),
                    verify-dialects          (parser/passes, parser/verify)
  -> specialization, lowering              planned
  -> interpreter / VM / JIT                planned
```

The CST keeps every token (comments excluded) and marks errors with `Error` nodes, so a file with
mistakes still produces a full tree. Tools (formatter, IDE) can use it without the IR.
Nothing in the CST depends on a `Context` except which dialect owns a name.

## Layout

```text
crates/dil/src/
  lexer/               tokens
  parser/cst/          grammar, op, asm, expr, recovery, diag, dialect (the hooks), builder
  parser/dialects/     builtin, affine, asm (+ their arch tables)
  parser/ir/           the IR data model (operands, types, attrs, dumper)
  testing/             harness + suites (see `testing`)
  doc/                 this reference
examples/dil/          runnable examples: alias, attributes, ops, asm, asm_reference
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
cargo run -p dark-lang-cli -- file.dil              parse, print diagnostics, exit code 1 on error
cargo run -p dark-lang-cli -- file.dil --dump-cst   print the tree
cargo test -p dark-lang-dil --lib                   the whole suite (~400 tests, ~15 s)
```

## Status

| Part | State |
|---|---|
| lexer, CST grammar, aliases, attributes, types | done |
| generic and custom ops, regions, blocks, locations | done (custom ops need dialect parsers) |
| `module`, `loc`, `unit`, `dense`, shaped types (builtin dialect) | done |
| affine store, CST parser, CST -> store elaboration | done; not wired to a converter |
| `asm.block`, instruction grammar, ISA-blob arch tables, `.inst` | parser done; verifier not built |
| CST -> IR converter, verifier, passes | not built |
| declarative assembly format | planned |
| interpreter, VM, JIT | planned |
