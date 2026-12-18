# Loans

What the borrow checker accepts and refuses. The model is in `crates/dil/src/doc/loans.md`; parts of it (borrowed
struct fields, allocator regions, flows through `inout` parameters) are designed and not built.

| File | Shows |
|---|---|
| `views.dk` | views of a fixed array: a loan ends at the last read, rebinding a view, loops and branches |
| `containers.dk` | views of a `Vec` across `push` |

Each file runs as it is, and has the refused programs commented out.

```sh
cargo run --bin dark -- examples/loans/views.dk --run main
cargo run --bin dark -- examples/loans/containers.dk --run main
```

The same rules are fuzzed by `crates/frontend/tests/fuzz_loans.rs`.
