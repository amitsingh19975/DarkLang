# `examples/c_library` — Native C Library & `pkg.dk` Showcase

Demonstrates building and linking native C libraries in both a reusable package (`pkg.dk`) and a root workspace (`build.dk`), with zero manual header paths for `use @c(...)`:

- **`cvec/pkg.dk`**: compiles `vendor/*.c` with `p.cLibrary(...)`, passes `-DCVEC_SCALE=10`, and exposes `vendor/` headers to `use @c("cvec.h")` inside `cvec/src/lib.dk`.
- **`app/build.dk`**: compiles a local workspace C helper (`native/helper.c`) via `w.cLibrary(...)` and depends on `cvec` (omitting `permissions` enables all capabilities by default; pass `permissions = []` to deny all).
- **`app/main.dk`**: calls both C libraries and includes `#[test]` coverage.

## Commands to Try

```sh
# Build and run (compiles C sources into app/build/c/lib*.a and links automatically)
dark run ./examples/c_library/app

# Run tests backed by both compiled C libraries
dark test ./examples/c_library/app

# Release build (compiles C sources with -O2)
dark run ./examples/c_library/app --release
```
