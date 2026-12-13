# Build System (`build.dk` & `std.build`)

Dark's build system is written in Dark itself. Projects do not need a separate manifest language (no TOML/YAML/JSON): a project's build is an optional `build.dk` file that imports `std.build`, runs in-process on the DIL VM, and drives the compiler directly over an in-process bidirectional event channel.

---

## Zero-Config Default Builds

If a folder contains `main.dk` (or `src/main.dk`) and no `build.dk`, Dark runs the toolchain's built-in default build automatically:

```sh
dark build               # Compile the default executable
dark run                 # Build and run (`dark run -- arg1 arg2` forwards args)
dark run path/to/file.dk # Build and run a specific entry file directly
dark check               # Typecheck without emitting binaries
dark test                # Compile and run #[test] suites
dark doc                 # Generate HTML/Markdown/JSON docs (--check, --test)
dark update              # Refresh git dependencies and update dark.lock
dark --help              # Show built-in + custom build.dk plugin commands
```

---

## Writing a `build.dk`

A minimal `build.dk` declares a single `build :: fn(w: inout b.Workspace)` function; the driver wires `start`, `finish`, and `main` automatically:

```dark
b :: use std.build

build :: fn(w: inout b.Workspace) {
    w.package(path = "src", entry = "main.dk")
    w.define("APP_VERSION", "1.0.0")

    w.plugin(b.plugin.build)
    w.plugin(b.plugin.run)
    w.plugin(b.plugin.check)
    w.plugin(b.plugin.test)
    w.plugin(b.plugin.doc)
}
```

Or compose the standard defaults in one call and customize on top:

```dark
b :: use std.build

build :: fn(w: inout b.Workspace) {
    b.default(&w)
    w.define("APP_VERSION", "1.0.0")
}
```

You can also opt out of parts of `b.default`:

```dark
b.default(&w, except = [.test, .doc])
```

If a `build.dk` declares its own `main :: fn(args: []str) -> i32`, the driver runs it as the complete build program.

---

## Workspace & Package Configuration

`Workspace` embeds `PackageSpec` (`using pkg: PackageSpec`), so package-level methods are available directly on `w`:

### Packages, Sources, and Artifacts

```dark
// Set root package directory and default entry file
w.package(path = "src", entry = "main.dk")

// Manually mount an individual .dk file, a priority syntax-form file, or a directory as a module
w.addFile("generated/version.dk", module = "version")
w.addSyntax("syntax.dk", prelude = true) // Parsed first and blocking; prelude = true auto-imports globally
w.addModule("extra_utils", name = "utils")

// Register multiple artifacts
_ = w.addExecutable(name = "app", entry = "main.dk")
_ = w.addExecutable(name = "tool", entry = "tool.dk")
_ = w.addStaticLibrary(name = "mylib", entry = "lib.dk")
_ = w.addSharedLibrary(name = "mylib", entry = "lib.dk")
```

### Compile-Time Defines & CLI Options

```dark
// Set compile-time defines readable via `std.core.compiler.define(T, name)`
w.define("APP_NAME", "demo")
w.defineInt("MAX_ITEMS", 1024)
w.defineBool("ENABLE_TRACE", true)

// Read `-D key=value` passed on the CLI
if w.option("feature") is .some(v) {
    w.define("FEATURE", v)
}
```

### Standard Library & Preludes

By default, `std` is loaded via `std/pkg.dk` (which registers `core/syntax.dk`, `std.core.prelude`, and `std.prelude`). You can configure `std/pkg.dk` options, customize preludes, or opt out:

```dark
w.configureStd([b.opt("core", true)]) // Mount only std.core via std/pkg.dk Options
w.removeStd()                         // Bare build with no std package (--lib none)

w.addPrelude("my_prelude")            // Auto-import a project prelude in every file
w.removePrelude("std.prelude")        // Remove a specific automatic prelude
w.clearPreludes()                     // Remove all automatic preludes
```

### Compiler, LLVM, and Linker Options

All backend and linker settings are strongly typed structs in `std.core.compiler` (re-exported by `std.build`):

```dark
w.setMode(.release)                // .debug | .release | .profile
w.setOpt(.speed)                   // .none | .size | .speed
w.setSafety(.off)                  // .auto | .on | .off
w.setFastMath(.{ reassoc = true, contract = true })

w.setLlvm(.{
    cpu = .some("native"),
    lto = .thin,                   // .none | .thin | .full
    vectorizeLoops = .some(true),
    vectorizeSlp = .some(true),
    debugInfo = .lineTables,       // .none | .lineTables | .full
    emitLlvmIr = .some("build/app.ll"),
    emitAsm = .some("build/app.s"),
    emitObj = .some("build/app.o"),
})

w.setLinker(.{
    linker = .lld,                 // .system | .lld | .mold | .gold
    strip = true,
    gcSections = true,
    staticLink = false,
    linkLibc = true,               // Auto-linked by default; opt out via w.removeLibc()
    sysroot = .some("/path/to/sysroot"), // Forwarded to cc/c++, linker, and pkg-config
})

// Cross-compilation target & sysroot helpers
w.setTarget(.{ arch = .x86_64, os = .linux, env = .musl })
w.setSysroot("/opt/sysroots/x86_64-linux-musl") // or CLI `--sysroot <dir>`

// Native linking helpers
w.link("z")                        // -lz
w.linkFramework("Metal")           // -framework Metal (macOS)
w.addLibraryPath("vendor/lib")     // -Lvendor/lib
w.linkArg("-Wl,-rpath,@executable_path")
w.removeLibc()                     // Freestanding / bare-metal (-nodefaultlibs)
```

---

## Composable Plugins (`Dyn(Plugin)`)

Built-in commands (`build`, `run`, `check`, `test`, `doc`) and user-defined commands all implement the structural `Plugin` trait and are stored in `Workspace` as `Dyn(Plugin)`. Any struct implementing one or more hooks satisfies `Plugin` automatically:

```dark
b :: use std.build
cli :: use std.cli
io :: use std.io

InfoFlags :: struct {
    verbose: bool = false,
}

InfoPlugin :: struct {}

extend InfoPlugin {
    command :: fn(in self) -> Option(str) = .some("info")
    about   :: fn(in self) -> str         = "Print workspace summary"

    run :: fn(in self, w: inout b.Workspace, ctx: b.CommandContext) -> i32 {
        flags := cli.parse(InfoFlags, ctx.args)
        io.println(f"project: {w.folder} (verbose={flags.verbose})")
        return 0
    }
}

build :: fn(w: inout b.Workspace) {
    b.default(&w)
    w.plugin(InfoPlugin.{})
}
```

Custom plugins automatically appear in `dark --help` with their `command()` and `about()` descriptions.

### Compiler Event Hooks & Bidirectional Intercepts

Plugins can subscribe to compiler pipeline events (`EventKind`) via `events()` and handle them in `onEvent(job, ev) -> Change`. Override `mutatesAst` to `true` if a plugin injects, replaces, or removes declarations (read-only plugins default to `mutatesAst = false` so they can be scheduled in parallel):

```dark
InjectPlugin :: struct {}

extend InjectPlugin {
    mutatesAst :: fn(in self) -> bool = true
    events     :: fn(in self) -> []b.EventKind = [.declared]

    onEvent :: fn(in self, job: b.Job, ev: b.Event) -> b.Change {
        match ev {
            .declared((kind, name)) => {
                if kind == .function && name == "main" {
                    return .add("GENERATED_TAG :: \"from-plugin\"")
                }
            }
            _ => {}
        }
        return .keep
    }
}
```

`Change` replies support `.keep`, `.add(code)`, `.replace(code)`, and `.remove`.

---

## Build Caching

Dark caches builds automatically inside `build/` across two layers:

1. **Level 1 — Artifact & Test Binary Cache (`build/.cache/`)**: fingerprints the compiler binary, `JobConfig`, `std`, project `.dk` sources, resolved dependencies, compiled C archives, and `pkg-config` flags. Unchanged `dark build`, `dark run`, and `dark test` invocations skip compilation and linking completely.
2. **Level 2 — `build.dk` Runner DIL Cache (`build/.runner/build.dil`)**: caches the lowered DIL of `build.dk` so unchanged invocations load directly into the DIL VM without re-compiling `build.dk` + `std`.

To bypass both caches (for benchmarking or debugging):

```sh
dark run --no-cache
DARK_NO_CACHE=1 dark test
```

All cache files live under `build/`, so `rm -rf build` performs a complete clean.

---

## Examples

- [examples/build](file:///Users/amitsingh/Desktop/code/rust/dark-lang/examples/build/README.md) — Custom LLVM, linker, Dark flags, preludes, multiple executables, and custom `Dyn(Plugin)` subcommands.
- [examples/packages](file:///Users/amitsingh/Desktop/code/rust/dark-lang/examples/packages/README.md) — Multi-package workspace (`app -> renderer -> core_math`) with `pkg.dk`.
- [examples/c_library](file:///Users/amitsingh/Desktop/code/rust/dark-lang/examples/c_library/README.md) — Native C libraries (`w.cLibrary` and `p.cLibrary`) wired into `use @c(...)`.
