# Python 3 Interop Examples (`use @python(...)`)

Embeds CPython 3 (`libpython3`) directly via cached `.bc` bitcode bridges with automatic `Py_DECREF` `@drop`, zero-copy CPython buffer protocol (`PyBuffer` -> `Slice`), Python `ast`-extracted typed function wrappers, and Python exception → Dark `Result(T, str)`.

## `python_demo.dk` + `stats_helper.py`

Calls typed functions in `stats_helper.py` and stdlib `math`, reads a Python `bytearray` zero-copy as a Dark `Slice(u8)`, and renders a visual SVG sine-wave chart to `/tmp/dark_python_wave.svg`.

```sh
# ORC JIT
cargo run --bin dark -- examples/python_interop/python_demo.dk --run main

# Standalone AOT binary
cargo run --bin dark -- examples/python_interop/python_demo.dk -o /tmp/py_demo && /tmp/py_demo
```

Expected result: `100` (`42` + `16` + `24` + `18`), plus `/tmp/dark_python_wave.svg`.
