# Rust Interop Examples (`use @rust(...)`)

Imports `.rs` source files, inline Rust `code = "..."` snippets, or Cargo `cdylib` crates (`Cargo.toml`) directly via `rustc` / `cargo` and automatic C11 header generation.

## `rust_demo.dk` + `math_kit.rs`

```sh
# ORC JIT
cargo run --bin dark -- examples/rust_interop/rust_demo.dk --run main

# Standalone AOT binary
cargo run --bin dark -- examples/rust_interop/rust_demo.dk -o /tmp/rust_demo && /tmp/rust_demo
```

Expected result: `120` (`55` from `fib(10)` + `55` from `sum_squares(5)` + `10` from `vec2_dot`).
