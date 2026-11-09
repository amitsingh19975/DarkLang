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

`heap_report.dil` shows the VM's heap and what it reports: a leak with its call stack, a double free, a free of an address nobody allocated, `memref.alloc`/`dealloc` (freed by hand, and freed by the ownership pass), a buffer leaked on purpose with `memref.leak`, a result handed to the host, and an error with a stack trace:

```sh
cargo run -p dark-lang-cli -- examples/dil/heap_report.dil --run main --no-jit
cargo run -p dark-lang-cli -- examples/dil/heap_report.dil --run boom --arg 5 --no-jit
cargo run -p dark-lang-dil --example heap          # the same from Rust: Vm::call_owned, call_traced, leak_report
cargo run -p dark-lang-cli -- examples/dil/heap_report.dil --run main --no-jit --accounting ops   # the same report, from `dbg.mem.track`/`untrack` ops the pass puts next to the allocations
cargo run --release -p dark-lang-dil --example heap_bench   # what the accounting levels cost
```

`memory_check.dil` is for `--check-memory`: every load and store is checked against the heap's blocks, and an out-of-bounds access, a use after free or a read of bytes never written stops the run with a stack trace (also `--fail-on-leaks` for a nonzero exit, `--no-leak-report`):

```sh
cargo run -p dark-lang-cli -- examples/dil/memory_check.dil --run overflow --check-memory
cargo run -p dark-lang-cli -- examples/dil/memory_check.dil --run fine --check-memory
```
