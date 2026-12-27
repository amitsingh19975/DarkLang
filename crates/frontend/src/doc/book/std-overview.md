# A tour of the standard library

The [API reference](index.html) lists every symbol. This page shows where to look.

## Files

```dark
use std.io.{ println }
fs :: use std.fs

main :: fn() {
    _ = fs.write("note.txt", "hello from Dark")
    match fs.readToString("note.txt") {
        .ok(text) => println(f"{text}"),
        .err(_) => println("could not read it"),
    }
}
```

```output
hello from Dark
```

## Environment

```dark
use std.io.{ println }
env :: use std.env

main :: fn() {
    value := env.varOr("DARK_GUIDE_UNSET", "not set")
    println(f"{value}")
}
```

```output
not set
```

## Command line

A struct describes the options and `cli.parse` reads them. `--help` is made from the doc comments.

```dark
use std.io.{ println }
cli :: use std.cli

Flags :: struct {
    /// Who to greet.
    name: str = "world",
}

main :: fn(args: Slice(str)) -> i32 {
    flags := cli.parse(Flags, args) ?? { |e| return cli.report(e) }
    println(f"hello {flags.name}")
    return 0
}
```

```output
hello world
```

## JSON

```dark
use std.io.{ println }
json :: use std.json

Point :: struct { x: i32, y: i32 }

main :: fn() {
    p := Point.{ x = 10, y = 20 }
    text := json.stringify(p)
    println(f"{text}")
}
```

```output
{"x":10,"y":20}
```

## Everything else

- `std.core.bigint`: freestanding, comptime-capable multi-limb integer kernels (Karatsuba, Toom-3, Schönhage–Strassen FFT/NTT, Möller–Granlund & Burnikel–Ziegler division).
- `std.io`: printing, readers and writers.
- `std.collections`: `Vec`, `Dict`, `Set`, `Deque`, `BinaryHeap`.
- `std.thread`, `std.sync`, `std.async`: concurrency.
- `std.net`, `std.http`: networking.
- `std.process`: running programs.
- `std.time`, `std.rand`, `std.uuid`, `std.semver`, `std.hash`, `std.crypto`.
- `std.arena`, `std.allocator`, `std.box`: memory.
- `std.ui`, `std.gfx`, `std.window`: user interfaces and graphics.
- `std.gpu`, `std.tensor`: GPU and tensor computing.
- `std.build`, `std.testing`: the build program and tests.

## Every module

| Module | For |
|---|---|
| `std.fs`, `std.path`, `std.fs_watch` | files, paths, watching for changes |
| `std.process`, `std.env` | child processes, environment variables |
| `std.cli`, `std.term` | command line options, terminal styling |
| `std.json`, `std.semver`, `std.uuid` | data formats |
| `std.net`, `std.http` | TCP, UDP and HTTP |
| `std.db` | SQLite and stored preferences |
| `std.core.bigint` | freestanding multi-limb integer arithmetic, see [Numbers](book-integers.html) |
| `std.crypto`, `std.hash`, `std.rand` | cryptography, hashing, random numbers |
| `std.time`, `std.logger` | clocks and logging |
| `std.thread`, `std.sync`, `std.async`, `std.coro` | see [Threads](book-concurrency.html) and [Async](book-async.html) |
| `std.arena`, `std.allocator`, `std.box` | memory, see [The context](book-context.html) |
| `std.tensor`, `std.gpu` | tensors and the [GPU](book-gpu.html) |
| `std.ui`, `std.gfx`, `std.window` | user interfaces and 2D graphics |
| `std.any` | values whose type is known only while running |
| `std.build`, `std.pkg` | build scripts and packages |
| `std.testing` | the test reporter, see [Testing](book-testing.html) |
