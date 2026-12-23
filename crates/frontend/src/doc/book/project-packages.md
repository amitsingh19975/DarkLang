# pkg.dk: library packages

A library has a `pkg.dk` instead of a `build.dk`. `dark new mathlib --lib` creates one.

## A library

```text
mathlib/
    pkg.dk
    src/
        lib.dk
```

`pkg.dk` declares `setup`, which says what the package is made of.

```dark
b :: use std.build

setup :: fn(p: inout b.Package) {
    p.addDir("src")
}
```

```text
// src/lib.dk
square :: fn(x: i64) -> i64 = x * x
```

## Using it

The application names the dependency in its `build.dk`.

```dark
b :: use std.build

build :: fn(w: inout b.Workspace) {
    w.package(path = "src", entry = "main.dk")
    _ = w.dependency("mathlib", .path("../mathlib"))

    w.plugin(b.plugin.run)
}
```

Then its modules are imported under the dependency's name.

```text
// src/main.dk
use std.io.{ println }
use mathlib.{ square }

main :: fn() {
    println(f"{square(7)}")
}
```

```bash
dark run
```

`dark add mathlib --path ../mathlib` writes the dependency line for you. `--git URL` (with `--tag`, `--branch` or `--commit`) fetches it from a repository.

## Libraries that depend on libraries

A `pkg.dk` declares its own dependencies with `p.dependency`, and can generate source in memory with `p.addSource`.

```dark
b :: use std.build

setup :: fn(p: inout b.Package) {
    p.dependency("core_math", .path("../core_math"))
    p.addDir("src")

    if b.info().mode == .release {
        p.addSource("config", "PROFILE :: \"release\"\n")
    } else {
        p.addSource("config", "PROFILE :: \"debug\"\n")
    }
}
```

## Native code needs permission

A package may not link native code or compile C on its own. The application's `build.dk` grants it.

```text
_ = w.dependency("renderer", .path("../renderer"), permissions = [.native])
```

The package can ask what it was granted with `b.info().permissions.native`, and offer a pure Dark fallback.

## Shipping C sources

```dark
b :: use std.build

setup :: fn(p: inout b.Package) {
    p.cLibrary(.{
        name = "cvec",
        sources = ["vendor/*.c"],
        include = ["vendor"],
        defines = ["CVEC_SCALE=10"],
    })
}
```
