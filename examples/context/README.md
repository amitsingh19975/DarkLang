# Context

What `context` holds is followed while compiling. The model is in `crates/dil/src/doc/regions.md`, section 7.0.

| File | Shows |
|---|---|
| `threads.dk` | which `context.allocator` a thread may be started with (E366), and `assumeShareable` |
| `user_data.dk` | `context.user`: `find`, `require` (E368), and what a thread may search for |

Each file runs as it is, and has the refused programs commented out.

```sh
cargo run --bin dark -- --lib-dir crates/frontend/src/stdlib examples/context/threads.dk --run main
```

A release build also uses what is known: it calls a context allocator directly, and reads a user value from its link
instead of searching the chain, when the same function assigned it.

See `examples/loans/context.dk` for the loans an arena in the context holds.
