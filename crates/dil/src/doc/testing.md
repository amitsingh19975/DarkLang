# Testing

`crates/dil/src/testing/` holds the harness and every suite for the parser.

```text
cargo test -p dark-lang-dil --lib                 ~2,080 tests
cargo test -p dark-lang-dil --lib testing::asm::  one parser suite
cargo test -p dark-lang-dil --lib vm::            VM & bytecode interpreter suite
cargo test -p dark-lang-mlir --lib                MLIR lowering & JIT suite (~200 tests)
```

(Run the test binary with a deadline when changing the parser: a quadratic blowup looks like a hang.)

## The harness (`testing/mod.rs`)

```rust,ignore
let p = parse("#a = [1, 2];");        // lex + parse in a fresh context with the test dialect
p.is_clean();                          // no diagnostics
p.has_error;  p.error_count();  p.diagnostics;          // what was reported
p.count(NodeKind::AttrList);           // nodes of a kind
p.nodes(kind);  p.child_kinds(node);   // the nodes, their node children
p.text(node);                          // a node's tokens, space separated
p.shape();  p.shape_of(node);          // "(Module (AttrAlias # (Name a) = ...))"
parse_ok(src);                         // parse and assert clean
assert_shape(src, "(...)");            // parse clean and compare the tree
assert_lossless(&p);                   // every token appears once, in order
```

`shape()` prints the tree as an s-expression with tokens as their text, which makes expected trees
readable and exact.

## Suites

| File | Covers |
|---|---|
| `grammar.rs` | valid input: names, literals, dictionaries, lists, references, types, shaped types, function types, symbols, builtin attributes, dialect syntax, nesting limits |
| `ops.rs` | generic and custom ops, regions and blocks, values, locations, unknown ops, the brace rule, successor types, errors, termination |
| `asm.rs` | `asm.block` clauses, every instruction form per ISA, labels, directives, `.inst`, arch tables, plugin arches |
| `affine.rs` | the store (interning, simplification, errors, printing, evaluation, a property test) and the affine CST parser and elaboration |
| `expr.rs` | the Pratt driver through a toy grammar |
| `recovery.rs` | one-mistake-one-diagnostic, resync, duplicate aliases, syntax help, the prefix/deletion/insertion fuzz |
| `builder_api.rs` | the procedural builder (`dil::builder`): each dialect's output equals the parser's, mistakes and their call sites, type definitions, wide integers, locations |
| `builder.rs` | event log -> tree, without the parser |
| `dialect.rs` | the `test` dialect used by the suites |

## The fuzz

`recovery.rs` keeps a corpus of valid programs covering every rule. For each, the suite parses every
prefix, every single-character deletion and every insertion of a stray punctuation character and
asserts that the root is a `Module` and the tree is lossless. Add a program that exercises a new
rule to `CORPUS`; the fuzz has found real lexer bugs (a panic on `0x`, wrong error-token length).

## Adding tests

- A new syntax: add valid cases to its suite with `assert_shape` or counts, error cases that assert
  *one* diagnostic and an intact next statement, a few truncated inputs to the termination test, and
  a corpus entry.
- A dialect: register it in `parse()` under `#[cfg(test)]` like `TestDialect`, or build a context by
  hand.
- Remember the lexer repairs unbalanced brackets (`E038`), so a test for a missing closer may see
  the lexer's diagnostic.
