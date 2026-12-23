# Getting started

Dark is a compiled, statically typed language. Values are owned, memory is freed for you without a garbage collector, and errors are ordinary values.

## Your first program

Create a file named `hello.dk`.

```dark
use std.io.{ println }

main :: fn() {
    println("Hello from Dark!")
}
```

```output
Hello from Dark!
```

Run it on the built-in VM:

```bash
dark hello.dk --run main
```

Or compile it to a native executable:

```bash
dark hello.dk -o hello
```

## Start a project

```bash
dark new myapp
```

A project has a `build.dk` and its sources in `src/`. Inside its folder, these commands work:

- `dark build` compiles the project.
- `dark run` builds and runs it.
- `dark check` type-checks without producing a binary.
- `dark test` runs the `#[test]` functions.
- `dark fmt` formats the sources.
- `dark doc` builds the API documentation and opens it.

## Declarations

Everything is declared with the same shape: `name :: what it is`.

```dark
use std.io.{ println }

LIMIT :: 3

Point :: struct { x: i64, y: i64 }

double :: fn(n: i64) -> i64 = n * 2

main :: fn() {
    p := Point.{ x = double(LIMIT), y = 1 }
    println(f"{p.x}, {p.y}")
}
```

```output
6, 1
```
