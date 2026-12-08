# C Interop Examples (`use @c(...)`)

These examples import real C headers directly through Dark's built-in Clang AST importer — no manual FFI bindings required.

## 1. SQLite 3 (`sqlite_demo.dk`)

Imports the system `sqlite3.h` header (`libsqlite3`), strips `sqlite3_` / `SQLITE_` prefixes, maps C pointers to nullable `Option(Ptr(T))`, creates an in-memory table, inserts rows, and queries `SUM(score)`.

```sh
cargo run --bin dark -- examples/c_interop/sqlite_demo.dk --run main
```

Expected result: `420`.

## 2. zlib Compression (`zlib_demo.dk`)

Imports the system `zlib.h` header (`libz`), compresses a Dark string, decompresses it back, and checks round-trip CRC32 integrity.

```sh
cargo run --bin dark -- examples/c_interop/zlib_demo.dk --run main
```

Expected result: compressed byte count (smaller than the 88-byte input).

## 3. Custom C Library (`custom_lib/`)

Compiles `vec2.c` into a shared library and calls it from `main.dk` using `@repr(c)` structs by pointer, prefix stripping, selective `safe = [...]`, `static inline` C helpers, and `#define` macros.

```sh
# macOS
clang -shared -O2 -fPIC examples/c_interop/custom_lib/vec2.c -o examples/c_interop/custom_lib/libvec2.dylib
cargo run --bin dark -- examples/c_interop/custom_lib/main.dk --run main
```

Expected result: `77`.
