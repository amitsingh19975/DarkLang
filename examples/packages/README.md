# `examples/packages` — Multi-Package `pkg.dk` Showcase

Demonstrates a 3-package workspace (`app -> renderer -> core_math`) using `pkg.dk`:

- **`core_math/pkg.dk`**: leaf library using `p.addDir("src")` and generating `core_math.config` in memory via `p.addSource(...)` based on `b.info().mode`.
- **`renderer/pkg.dk`**: middle library declaring a transitive dependency (`p.dependency("core_math", .path("../core_math"))`), exporting a package prelude (`p.addPrelude("prelude")`), and switching between native/software backends using root-granted `b.info().permissions.native`.
- **`app/build.dk`**: root workspace granting `.native` to `renderer` by default, or restricting it with `permissions = []` when `-D software=true` is passed.

## Commands to Try

```sh
# Run with `.native` granted (uses native-gpu backend)
dark run ./examples/packages/app

# Run without `.native` granted (renderer automatically falls back to software-fallback)
dark run ./examples/packages/app -D software=true

# Run in release mode (core_math.config generates SIMD_WIDTH = 8)
dark run ./examples/packages/app --release

# Run tests across all packages
dark test ./examples/packages/app
```
