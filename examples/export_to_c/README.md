# Reverse Interop: Exporting Dark to C / C++ / Swift / Python

Uses `dark --emit-dylib <path.dylib> --emit-header <path.h>` to compile `@export(..., cc = .c)` Dark functions and `@repr(c)` structs into a native shared library and standard C11/C++ header.

## Build & Run

```sh
cargo run --bin dark -- examples/export_to_c/darkmath.dk \
    --emit-dylib /tmp/libdarkmath.dylib \
    --emit-header /tmp/darkmath.h

cc -O2 examples/export_to_c/main.c -I/tmp /tmp/libdarkmath.dylib -o /tmp/c_calls_dark
/tmp/c_calls_dark
```

Expected output:
```text
[C calling Dark] dark_add(20, 22) = 42
[C calling Dark] dark_fib(10) = 55
[C calling Dark] dark_vec2_len_sq({3, 4}) = 25.0
```
Expected exit code: `122`.
