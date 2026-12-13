# `examples/build` — Extensive `build.dk` Showcase

Demonstrates Dark's typed build system (`std.build`) with custom LLVM, linker, Dark compiler flags, preludes, manual module/file mounting, multiple executables, and custom `Dyn(Plugin)` subcommands.

## Commands to Try

Run from the repo root (or `cd examples/build` and omit the path):

```sh
# Build and run the default executable (`app`) in debug mode
dark run ./examples/build

# Run in release mode (enables ThinLTO, native CPU, loop/SLP vectorization, strip, gc-sections)
dark run ./examples/build --release

# Pass a compile-time define read by `w.option("feature")` in build.dk
dark run ./examples/build -D feature=turbo

# Run the secondary executable (`tool`)
dark run ./examples/build tool

# Run the custom `dark info` plugin registered in build.dk
dark info ./examples/build --verbose

# Typecheck and run tests
dark check ./examples/build
dark test ./examples/build
```
