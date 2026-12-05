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
selection (`target.if`), constant folding, generics (`gen` ops) and one verified inline-asm block per
architecture. Run them with `--check` (add `--verify-each` to check the types after every pass) and a
`--target` (see the header comment of each file).

`generics.dil` is a reference for generic functions and the `gen` dialect (`crates/dil/src/doc/generics.md`): bounds as `gen.trait`
lists, `gen` ops on a parameter, comparisons, constants and casts, a generic function calling another with its own parameter, a value
parameter, and concrete calls that specialization answers. `90_generic_bounds.dil` shows the errors (`E241` to `E243`), each where the body
is written:

```sh
cargo run -p dark-lang-cli -- examples/dil/90_generic_bounds.dil --check
```

`heap_report.dil` shows the VM's heap and what it reports: a leak with its call stack, a double free, a free of an address nobody allocated, `memref.alloc`/`dealloc` (freed by hand, and freed by the ownership pass), a buffer leaked on purpose with `memref.leak`, a result handed to the host, and an error with a stack trace:

```sh
cargo run -p dark-lang-cli -- examples/dil/heap_report.dil --run main --no-jit
cargo run -p dark-lang-cli -- examples/dil/heap_report.dil --run boom --arg 5 --no-jit
cargo run -p dark-lang-dil --example heap          # the same from Rust: Vm::call_owned, call_traced, leak_report
cargo run --release -p dark-lang-dil --example heap_bench   # what the accounting levels cost
```

`native_check.dil` is `--check-memory` for the JIT's code (`--jit-eager` compiles everything first, so the first call is native): the first access that is wrong stops the code and the call returns the report with the native stack, and the Rust host that does the same is `cargo run -p dark-lang-mlir --example native_check`:

```sh
cargo run -p dark-lang-cli -- examples/dil/native_check.dil --run fill --arg 6 --jit-eager --check-memory
cargo run -p dark-lang-cli -- examples/dil/native_check.dil --run cell --arg 9 --jit-eager --check-memory
cargo run -p dark-lang-mlir --example native_check
```

`memory_check.dil` is for `--check-memory`: every load and store is checked against the heap's blocks, and an out-of-bounds access, a use after free or a read of bytes never written stops the run with a stack trace (also `--fail-on-leaks` for a nonzero exit, `--no-leak-report`):

```sh
cargo run -p dark-lang-cli -- examples/dil/memory_check.dil --run overflow --check-memory
cargo run -p dark-lang-cli -- examples/dil/memory_check.dil --run fine --check-memory
```

`parallel.dil` has the parallel loops: `scf.forall` and `scf.parallel` (with and without a reduction, in one and two dimensions). In the VM the iterations run on several threads, in no defined order (a reduction still gives the same value on every run, a float sum too; native code does not promise that):

```sh
cargo run -p dark-lang-cli -- examples/dil/parallel.dil --run sum --arg 1000000 --no-jit
cargo run -p dark-lang-cli -- examples/dil/parallel.dil --run corner --arg 50 --no-jit
```

`vtable.dil` is virtual dispatch with tables of function pointers (`llvm.mlir.global` with `relocs`): three classes, each a constant table of the addresses of its functions, one of them in a nested module. It runs in the VM, in the VM with the JIT, and compared (`--diff`):

```sh
cargo run -p dark-lang-cli -- examples/dil/vtable.dil --run main --arg 3 --arg 4 --no-jit    # the VM
cargo run -p dark-lang-cli -- examples/dil/vtable.dil --run main --arg 3 --arg 4              # the VM, the JIT takes what is hot
cargo run -p dark-lang-cli -- examples/dil/vtable.dil --run main --arg 3 --arg 4 --diff       # both, every value compared
```

`dyn.dil` is structured trait dynamic dispatch using the `dyn` dialect (`dyn.call`, `dyn.slot_word`) and `private constant` vtables tagged with `vtable_trait`: a two-implementor trait whose vtables compact from 32 bytes to 16 bytes with unused methods removed (and can also be speculatively devirtualized into guarded direct calls + branchless `arith.select`), and a single-implementor trait devirtualized completely by whole-program RTA:

```sh
cargo run -p dark-lang-cli -- examples/dil/dyn.dil --run main --arg 3 --arg 4 --no-jit
cargo run -p dark-lang-cli -- examples/dil/dyn.dil --run main --arg 3 --arg 4 --diff
cargo run -p dark-lang-cli -- examples/dil/dyn.dil --pipeline "devirtualize, compact-vtables, dedup-vtables, symbol-dce" --dump-ir
cargo run -p dark-lang-cli -- examples/dil/dyn.dil --pipeline "devirtualize, compact-vtables, dedup-vtables, speculate-devirt, inline, simplify-cfg, simplify, symbol-dce" --dump-ir
```

`rewrite.dil` demonstrates the `rewrite` dialect (`rewrite.fact`, `rewrite.rule`) and `cost` annotations driven by the Stage 1 high-level e-graph pass (`hl-egraph`): bidirectional commutation + involution (`rev(map(rev(xs), f))` -> `map(xs, f)`), `Sorted` lattice propagation upgrading `contains` -> `binary_search` while removing a redundant `sort`, multi-pattern `sin` + `cos` -> shared `sincos` DAG fusion, and `Range.lo >= 0` elision of `my_abs`:

```sh
cargo run -p dark-lang-cli -- examples/dil/rewrite.dil --pipeline "hl-egraph" --dump-ir
cargo run -p dark-lang-cli -- examples/dil/rewrite.dil --run main --arg 10 --arg 3 --no-jit
cargo run -p dark-lang-cli -- examples/dil/rewrite.dil --run main --arg 10 --arg 3 --diff
```

`phase4_memory_opt.dil` demonstrates Result Location Semantics (`rls`: NRVO + multi-hop SRET forwarding), Perceus in-place heap cell reuse with unchanged-field store elision (`cell-reuse`), and Partial Escape Analysis (`pea`: scalar-replacing the hot path while sinking `memref.alloc` onto the cold escaping branch):

```sh
cargo run -p dark-lang-cli -- examples/dil/phase4_memory_opt.dil --pipeline "pea, cell-reuse, rls" --dump-ir
cargo run -p dark-lang-cli -- examples/dil/phase4_memory_opt.dil --run main --arg 30 --arg 12 --arg 0 --diff
cargo run -p dark-lang-cli -- examples/dil/phase4_memory_opt.dil --run main --arg 30 --arg 12 --arg 1 --diff
```

`phase5_spec_simd_soa.dil` demonstrates Phase 5 optimizations end-to-end: speculative `Contiguous` stride-1 guards feeding facts into Stage 1 `rewrite` (`hl-egraph`), branchless sentinel-masked niche-aware SIMD (`niche-simd`) over `Option(NonZero(u32))`, automatic AoS->SoA layout transposition with cold-field elimination (`aos-to-soa`), and rank-N `Shaped` producer-consumer fusion + temporary buffer elimination + CPU SIMD scheduling (`shaped-schedule`):

```sh
cargo run -p dark-lang-cli -- examples/dil/phase5_spec_simd_soa.dil --pipeline "speculate-guards, hl-egraph, aos-to-soa, niche-simd, shaped-schedule" --dump-ir
cargo run -p dark-lang-cli -- examples/dil/phase5_spec_simd_soa.dil --run main --arg 20 --arg 1 --diff
cargo run -p dark-lang-cli -- examples/dil/phase5_spec_simd_soa.dil --run main --arg 20 --arg 2 --diff
```

`imports/` is a program of two files: `main.dil` calls the library `shapes.dil` through `--import` (as source or as a `.dilm` file written by `--emit-dilm`); see `imports/README.md`.

`jump_table.dil` is the dispatch loop of a small interpreter: a constant program of opcodes and a constant table of function pointers. Same three commands (`--run run --arg 3`, with `--no-jit`, plain and `--diff`); the JIT is told what the tables hold, so LLVM turns the loop into a few instructions of arithmetic.

