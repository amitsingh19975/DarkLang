# Packages, Dependencies, & Native C/C++ Libraries (`pkg.dk`)

Dark packages are regular folders of `.dk` files with an optional `pkg.dk` setup script. Every dependency is mounted under its declared package name (`use <name>...`) and resolved into a strict DAG with deterministic lockfile pinning for git dependencies and capability-based permissions controlled by the root `build.dk`.

---

## Declaring Dependencies in `build.dk`

Add local path or git dependencies using `w.dependency(name, source, permissions = ...)`:

```dark
b :: use std.build

build :: fn(w: inout b.Workspace) {
    w.package(path = "src", entry = "main.dk")

    // Local path dependency (always rebuilt on change; never pinned in dark.lock)
    _ = w.dependency("core_math", .path("../core_math"))

    // Git dependency (fetched into ~/.dark/cache and pinned in dark.lock)
    _ = w.dependency("json", .git(.{
        url = "https://github.com/example/dark-json.git",
        tag = .some("v1.2.0"),       // or `branch = .some("main")`, or `commit = .some("...")`
    }))

    // SemVer registry dependency (resolved from w.setRegistry(...) or DARK_REGISTRY, pinned in dark.lock)
    w.setRegistry("https://packages.dark-lang.org") // or a local directory path
    _ = w.dependency("http", .version("^1.2"))

    // Restrict capabilities explicitly
    _ = w.dependency("untrusted", .path("../untrusted"), permissions = [])
    _ = w.dependency("cvec", .path("../cvec"), permissions = [.native])

    // Pass typed options to a package's `pkg.dk` `Options` struct
    _ = w.dependency("mylib", .path("../mylib"), options = [
        b.opt("core", true),
        b.opt("tag", "fast"),
    ])
    // Or pass any concrete struct value via `dependencyWith`:
    // _ = w.dependencyWith("mylib", .path("../mylib"), MyOpts, .{ core = true })

    // Configure `std/pkg.dk` itself (e.g. core-only without allocator/OS I/O):
    // w.configureStd([b.opt("core", true)])

    b.default(&w)
}
```

### Package Options (`Options :: struct` in `pkg.dk`)

A library can expose typed build-time options by declaring an `Options` struct with default values and taking `opts: Options` as the second parameter of `setup`:

```dark
b :: use std.build

Options :: struct {
    core:  bool = false,
    tag:   str  = "default",
    level: i64  = 1,
}

setup :: fn(p: inout b.Package, opts: Options) {
    p.define("MYLIB_TAG", opts.tag)
    if opts.core {
        p.addDir("core", name = "core")
        return
    }
    p.addDir(".")
}
```

- Supported option field types: `bool`, `str`, `i64`, `i32`, `usize`.
- Omitted options automatically receive their field defaults from `Options`.
- Unknown option names or mismatched value types fail the build with a clear error listing valid options.
- `std/pkg.dk` uses this same mechanism (`Options :: struct { core: bool = false }`), configurable via `w.configureStd([b.opt("core", true)])`.

### SemVer Registry Index & `std.semver`

- **Constraint syntax**: supports `MAJOR.MINOR.PATCH[-pre]`, caret (`^1.2`, `^0.2.3`), tilde (`~1.2`), comparators (`=`, `>=`, `<=`, `>`, `<`), wildcards (`*`), and comma-separated ranges (`>=1.0, <2.0`).
- **Diamond resolution**: when multiple packages depend on the same registry package with different constraints (e.g. `^1.2` and `>=1.0, <1.5`), Dark resolves the highest version satisfying all constraints and pins it in `dark.lock` (refreshed via `dark update`), or reports an incompatibility error if no version matches all constraints.
- **Index format**: `<registry>/index/<name>.index` lists one release per line:
  ```text
  1.0.0 git https://.../json.git tag=v1.0.0
  1.2.0 path pkgs/json-1.2.0
  1.4.2 git https://.../json.git commit=<sha>
  ```
- **Standard library**: `std.semver` (`Version`, `VersionReq`) exposes the same SemVer 2.0 parsing, precedence comparison, and constraint matching to any Dark program or `build.dk` script.

### Dependency Resolution Rules

- **Root overrides**: If a transitive dependency and the root `build.dk` both declare the same package name, the root `build.dk` wins.
- **Diamond conflicts**: If two packages declare the same dependency name pointing to different sources without a root override, the build fails with a conflict diagnostic.
- **Cycle detection**: Circular dependency graphs (`a -> b -> a`) are rejected with the full cycle path.
- **Git cache & lockfile (`dark.lock`)**:
  - Git repos are cloned into `~/.dark/cache` (overridable via `DARK_CACHE_DIR`).
  - On first fetch, the resolved commit SHA and content hash are pinned in `dark.lock`. Subsequent builds stay pinned even if upstream branches advance.
  - Run `dark update` to re-fetch git dependencies and refresh `dark.lock`.
  - Local path dependencies inside a git dependency cannot escape outside that git repository.

---

## Capability Permissions

Permissions are granted exclusively by the root `build.dk` (libraries cannot escalate their own privileges):

| Call in root `build.dk` | Granted permissions |
|---|---|
| `w.dependency("foo", source)` *(omitted)* | **All permissions enabled** (`.all`) |
| `w.dependency("foo", source, permissions = [])` | **No permissions** (fully sandboxed) |
| `w.dependency("foo", source, permissions = [.native])` | **Only `.native`** (can compile/link C libs & `pkg-config`, cannot pass raw `flags`) |
| `w.dependency("foo", source, permissions = [.native, .rawFlags])` | **`.native` + `.rawFlags`** |

Available `Permission` variants:
- `.fsRead(glob)` — read files matching a glob relative to the package root
- `.fsWrite(glob)` — write files matching a glob relative to the package root
- `.net(host)` — network access to a host pattern
- `.process(cmd)` — spawn an external tool/process
- `.native` — compile C/C++ libraries (`p.cLibrary`), link native libraries (`p.link*`), or resolve `pkg-config` (`p.linkPkgConfig`)
- `.rawFlags` — pass raw compiler flags in `CLibConfig.flags`
- `.all` — grant all capabilities (default when `permissions` is omitted)

Inside a library's `pkg.dk`, the granted capabilities are readable at compile time via `b.info().permissions` (`fsRead`, `fsWrite`, `net`, `process`, `native`, `rawFlags`) so a library can adapt cleanly (e.g. falling back to pure Dark when `.native` is withheld).

---

## Writing a Library `pkg.dk`

A library with plain `.dk` files in `.` or `src/` needs **no `pkg.dk` at all**. Add `pkg.dk` with `setup :: fn(p: inout b.Package)` when a package needs custom source layout, generated modules, transitive dependencies, package preludes, defines, or native C/C++ libraries:

```dark
b :: use std.build

setup :: fn(p: inout b.Package) {
    // 1. Register syntax-form files parsed FIRST and blocking before other files
    // 1. Register syntax files (parsed first and blocking before other files)
    //    Pass `prelude = true` to auto-import its syntax forms globally (no `use.syntax` needed).
    p.addSyntax("src/syntax.dk", prelude = true)

    // 2. Export a build plugin (ignored when root build.dk sets `trusted = false`)
    p.addPlugin("plugin.dk")

    // 3. Mount directories, individual files, or in-memory generated Dark code
    p.addDir("src")
    p.addFile("extra/helpers.dk", module = "helpers")

    simdWidth := if b.info().mode == .release { 8 } else { 4 }
    p.addSource("config", f"SIMD_WIDTH :: {simdWidth}\n")

    // 2. Declare transitive dependencies
    p.dependency("core_math", .path("../core_math"))

    // 3. Export a package prelude (auto-imported into dependents unless removed in build.dk)
    p.addPrelude("prelude")

    // 4. Export compile-time defines
    p.define("RENDERER_API", "1")

    // 5. Adapt to root-granted permissions via b.info().permissions
    if b.info().permissions.native {
        p.define("RENDERER_BACKEND", "native")
        p.link("z")
    } else {
        p.define("RENDERER_BACKEND", "software")
    }
}
```

`pkg.dk` runs in an isolated VM exposing only the restricted `Package` API and validates that all file/directory paths stay inside the package directory (no `..` traversal or absolute paths).

### Package Plugins & `trusted` Gating

A package can export CLI build plugins by calling `p.addPlugin("plugin.dk")` inside `pkg.dk`, where `plugin.dk` exports `plugin` implementing `std.build.Plugin` (`command`, `about`, `run`). Commands from trusted dependencies appear automatically in `dark --help` and run via `dark <command>`.

In the root `build.dk`, pass `trusted = false` on `w.dependency(...)` or `w.dependencyWith(...)` to sandbox an untrusted dependency:

```dark
_ = w.dependency("untrusted", .path("../untrusted"), trusted = false)
```

When `trusted = false`:
- All `p.addPlugin(...)` plugins from that package are **disabled**.
- All `p.addSyntax(..., prelude = true)` global syntax preludes from that package are **downgraded to `prelude = false`** (callers can still opt in explicitly with `use.syntax untrusted.<mod>`).
- `permissions` defaults to `[]` (all host capabilities denied unless granular permissions are explicitly passed).

### Standard Library as a Package

`std` itself includes [std/pkg.dk](file:///Users/amitsingh/Desktop/code/rust/dark-lang/crates/frontend/src/stdlib/std/pkg.dk) declaring its directory and automatic preludes (`std.core.prelude`, `std.prelude`), matching the same package model used by external libraries.

---

## Native C/C++/ObjC/Swift Libraries (`cLibrary`, `swiftLibrary`, & `linkPkgConfig`)

Both `Workspace` and `Package` can compile and link native C, C++, Objective-C/ObjC++, and Swift code directly — no external CMake or Makefile required.

### `cLibrary(cfg: CLibConfig)`

```dark
b :: use std.build

setup :: fn(p: inout b.Package) {
    p.cLibrary(.{
        name = "cvec",
        sources = ["vendor/*.c"],        // Supports `.c`, `.cpp`, `.m`, `.mm` with `*` and `**` globs
        include = ["vendor"],            // Auto-registered for `use @c(...)` / `use @cpp(...)` / `use @objc(...)`
        defines = ["CVEC_SCALE=10"],     // Passed as -DCVEC_SCALE=10
        flags = [],                      // Extra compiler flags (requires `.rawFlags` in pkg.dk)
        cpp = false,                     // true compiles with `c++` and links libc++/libstdc++
        std = .some("c17"),              // Optional `-std=...` override (e.g. `"c++20"`)
        frameworks = [],                 // Apple frameworks to link (e.g. `["Foundation", "Metal"]`)
    })
}
```

What the toolchain does automatically:
1. Compiles each source with `cc` (or `c++` when `cpp = true` or for `.mm` files; respects `CC` / `CXX` env vars; automatically passes `-fobjc-arc` for `.m` / `.mm` files) into cached `build/c/<name>/*.o` (or `build/c/<target>/<name>/*.o` when cross-compiling, passing `-target <triple>` and `--sysroot=<dir>` automatically), skipping objects whose source, header mtimes, and flags hash are unchanged.
2. Archives objects into `build/c/lib<name>.a` (or `build/c/<target>/lib<name>.a`) via `ar rcs` (if `sources` is empty, acts as a header-only library and only registers `include` dirs).
3. Registers every `include` directory with the Clang importer so Dark code can import headers by bare name with zero paths:
   ```dark
   c :: use @c("cvec.h")
   ```
4. Links the static archive and any `frameworks` into executables and `dark test` binaries automatically (selecting `c++` for Apple targets and `stdc++` for non-Apple targets when `cpp = true` or `.mm` sources are present).

### `swiftLibrary(cfg: SwiftLibConfig)`

```dark
w.swiftLibrary(.{
    name = "MySwiftKit",
    sources = ["swift/*.swift"],
    frameworks = ["Foundation"],
    flags = [],                          // Extra swiftc flags (requires `.rawFlags` in pkg.dk)
})
```

Compiles `.swift` sources via `swiftc -emit-library -static` into cached `build/swift[/<target>]/<name>/lib<name>.a` alongside `<name>-Swift.h`, registers the generated header directory with the Clang importer, and links the archive + frameworks automatically.

### `linkPkgConfig(name: str)`

```dark
w.linkPkgConfig("sqlite3")   // or p.linkPkgConfig("sqlite3") in pkg.dk (requires `.native`)
```

Invokes `pkg-config --cflags --libs <name>` (setting `PKG_CONFIG_SYSROOT_DIR` and `PKG_CONFIG_LIBDIR` when `--sysroot` / `w.setSysroot` is configured), registering `-I` directories for `use @c(...)` and forwarding `-l`, `-L`, `-framework`, `-Wl,...`, and `-pthread` flags to the linker.

---

## Examples

- [examples/packages](file:///Users/amitsingh/Desktop/code/rust/dark-lang/examples/packages/README.md) — 3-package DAG (`app -> renderer -> core_math`) with `p.addSource`, `p.addPrelude`, and `b.info().permissions`.
- [examples/c_library](file:///Users/amitsingh/Desktop/code/rust/dark-lang/examples/c_library/README.md) — Both `w.cLibrary` (workspace) and `p.cLibrary` (package) wired into `use @c(...)` with `dark run` and `dark test`.
