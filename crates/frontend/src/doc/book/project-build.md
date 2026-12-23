# build.dk: the build script

A project is built by a program written in Dark. `build.dk`, at the root of the project, describes what to build, and `dark build`, `dark run`, `dark test` and the other project commands run it.

## The smallest one

`dark new myapp` creates this layout.

```text
myapp/
    build.dk
    src/
        main.dk
```

A script declares `build`. It names the sources and registers the commands the project supports, each as a plugin.

```dark
b :: use std.build

build :: fn(w: inout b.Workspace) {
    w.package(path = "src", entry = "main.dk")

    w.plugin(b.plugin.build)
    w.plugin(b.plugin.run)
    w.plugin(b.plugin.check)
    w.plugin(b.plugin.test)
    w.plugin(b.plugin.doc)
    w.plugin(b.plugin.fmt)
    w.plugin(b.plugin.debug)
}
```

A command exists only if its plugin is registered. Without a `build.dk`, a default one with all of these is used.

## Options and defines

`w.option` reads `-D name=value` from the command line. `w.define` passes a value to the program.

```dark
b :: use std.build

build :: fn(w: inout b.Workspace) {
    w.package(path = "src", entry = "main.dk")
    w.define("GREETING", w.option("greeting") ?? "hello")

    w.plugin(b.plugin.run)
}
```

The program reads it at compile time.

```dark
use std.io.{ println }
compiler :: use std.core.compiler

main :: fn() {
    greeting := compiler.define(str, "GREETING") ?? "nothing defined"
    println(f"{greeting}")
}
```

```output
nothing defined
```

```bash
dark run -D greeting=hi
```

## Debug and release

`w.isRelease()` is true with `--release`, so a script can choose optimization and safety checks per mode.

```dark
b :: use std.build

build :: fn(w: inout b.Workspace) {
    w.package(path = "src", entry = "main.dk")

    if w.isRelease() {
        w.setOpt(.speed)
        w.setSafety(.auto)
    } else {
        w.setOpt(.none)
        w.setSafety(.on)
    }

    w.plugin(b.plugin.build)
    w.plugin(b.plugin.run)
}
```

## Several programs

```dark
b :: use std.build

build :: fn(w: inout b.Workspace) {
    _ = w.addExecutable(.{ name = "app", entry = "main.dk", rootDir = .some("src") })
    _ = w.addExecutable(.{ name = "tool", entry = "tool.dk", rootDir = .some("src") })
    w.defaultRun("app")

    w.plugin(b.plugin.build)
    w.plugin(b.plugin.run)
}
```

`dark run` runs the default and `dark run tool` the other.

## Extra sources

- `w.addModule("shared")` adds every file of a folder as modules.
- `w.addFile("extra/version.dk", module = "version")` adds one file under a name.
- `w.addPrelude("shared.prelude")` imports a module into every file.
- `w.link("m")` links a native library.

## Your own commands

A plugin is a type that satisfies `b.Plugin`: it names a command, describes it, and runs it. After `w.plugin(...)`, `dark <name>` runs it.

```dark
b :: use std.build
use std.io.{ println }

Hello :: struct {}

extend Hello: b.Plugin {
    command :: fn(in self) -> Option(str) = .some("hello")
    about :: fn(in self) -> str = "Say hello"
    run :: fn(in self, w: inout b.Workspace, ctx: b.CommandContext) -> i32 {
        println(f"hello from {w.folder}")
        return 0
    }
}

build :: fn(w: inout b.Workspace) {
    w.package(path = "src", entry = "main.dk")
    w.plugin(Hello.{})
}
```

The repository's `examples/build` also sets LLVM and linker options.

## Listening to the compiler

`build.dk` can be told about each declaration as it is compiled, and change it: see [compiler messages](project-interceptors.html).
