# DIL Syntax Examples

Small parser fixtures for exercising the new DIL frontend by hand.

Run a valid file with:

```sh
cargo run -p dark-lang-cli -- examples/dil/00_alias_scopes.dil
```

Dump only the CST with:

```sh
cargo run -p dark-lang-cli -- examples/dil/00_alias_scopes.dil --dump-cst
```

Files named `9x_*.dil` are intentionally invalid and are meant for diagnostic
testing.

`05_numeric_constants.dil` demonstrates MLIR-style numeric constants, including
signless integer boundaries and hexadecimal floating-point representation bits.
`91_invalid_numeric_constants.dil` contains the corresponding range and
literal-kind errors.

The Rust examples for the procedural builder are in `crates/dil/examples/`
(`builder_basics`, `builder_types`, `builder_lowlevel`); each prints the IR it builds:

```sh
cargo run -p dark-lang-dil --example builder_basics
```

`crates/cli/src/test_0.dil` and `crates/cli/src/asm.dil` are the files for the check pipeline: target
selection (`target.if`), constant folding, generics (`type.if`) and one verified inline-asm block per
architecture. Run them with `--check` (add `--verify-each` to check the types after every pass) and a
`--target` (see the header comment of each file).
