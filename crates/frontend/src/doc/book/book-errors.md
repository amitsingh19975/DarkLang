# Error handling

A function that can fail says so in its result type, `Result(T, E)`. There are no exceptions and no unwinding.

`Result` is an ordinary enum with `.ok(T)` and `.err(E)`. The compiler also accepts the short form `T ! E` for it.

## Returning and matching

```dark
use std.io.{ println }

MathError :: enum { divByZero, tooBig(i64) }

divide :: fn(a: i64, b: i64) -> Result(i64, MathError) {
    if b == 0 { return .err(.divByZero) }
    if a > 1000 { return .err(.tooBig(a)) }
    return .ok(a / b)
}

main :: fn() {
    match divide(5000, 2) {
        .ok(q) => println(f"{q}"),
        .err(.tooBig(n)) => println(f"{n} is too big"),
        .err(_) => println("failed"),
    }
}
```

```output
5000 is too big
```

## Passing errors up with ?

`?` gives the success value, or returns the error from the current function. On an `Option` it returns `.none`.

```dark
use std.io.{ println }

MathError :: enum { divByZero }

divide :: fn(a: i64, b: i64) -> Result(i64, MathError) {
    if b == 0 { return .err(.divByZero) }
    return .ok(a / b)
}

average :: fn(total: i64, count: i64) -> Result(i64, MathError) {
    mean := divide(total, count)?
    return .ok(mean)
}

next :: fn(x: Option(i64)) -> Option(i64) {
    v := x?
    return .some(v + 1)
}

main :: fn() {
    println(f"{average(10, 0) ?? -1}")
    println(f"{next(.some(1)) ?? 0}")
}
```

```output
-1
2
```

## Fallbacks with ??

`a ?? b` gives the success value of `a`, otherwise `b`. The right side may be a value, `return`, `break`, or a block. In a block, `|e|` names the error, and `$err` is its short name anywhere on the right.

```dark
use std.io.{ println }

E :: enum { bad, worse }

check :: fn(x: i64) -> Result(i64, E) {
    if x < 0 { return .err(.bad) }
    return .ok(x)
}

run :: fn() {
    a := check(-1) ?? 7
    b := check(-1) ?? { |e| 8 }
    c := check(-1) ?? { println(f"failed: {$err}")
        9 }
    println(f"{a} {b} {c}")
    d := check(-1) ?? return
    println("not reached")
}

main :: fn() { run() }
```

```output
failed: bad
7 8 9
```

## Changing the error

```dark
use std.io.{ println }

E :: enum { bad }

f :: fn() -> Result(i64, E) = .err(.bad)

main :: fn() {
    match f().mapErr({ |e| 5 }) {
        .ok(_) => println("ok"),
        .err(code) => println(f"{code}"),
    }
}
```

```output
5
```

## Converting errors

When the caller's error type differs, `?` converts through the `From` trait.

```dark
use std.io.{ println }
use std.core.convert.{ From }

ReadError :: enum { missing }
AppError :: enum { read, other }

extend AppError: From(ReadError) {
    from :: fn(e: ReadError) -> Self = .read
}

read :: fn() -> Result(i64, ReadError) = .err(.missing)

load :: fn() -> Result(i64, AppError) {
    v := read()?
    return .ok(v)
}

main :: fn() {
    match load() {
        .ok(v) => println(f"{v}"),
        .err(.read) => println("could not read"),
        .err(_) => println("other"),
    }
}
```

```output
could not read
```

## Error types

A type describes a failure by conforming to `Error`, which asks for `writeError`. Printing a value of it then writes that text. `source` may be written too, to chain causes, and `value.asDyn(Error)` erases the type for code that only reports.

```dark
use std.io.{ println }
use std.core.error.{ Error }
use std.core.fmt.{ Writer }
use std.core.dyn.{ Dyn }

E :: enum { bad }

extend E: Error {
    writeError :: fn(self, w: inout Dyn(Writer)) { w.write("broken".asBytes()) }
}

main :: fn() {
    e: E = .bad
    println(f"{e}")
}
```

```output
broken
```

## Panics

A panic is for a bug, not for an expected failure. It prints where it happened and ends the program.

```dark panic
use std.core.assert.{ assert }

main :: fn() {
    total := 2 + 2
    assert(total == 5)
}
```

```output
panic: assertion failed (`total == 5`) [lhs = 4, rhs = 5]
   ├─[main.dk:5:12]
   │
 5 |     assert(total == 5)
   ┆            ╰ 1 ╯^^^^~
   ┆                     2
   │
   ├─1  lhs = 4
   │
   ╰─2  rhs = 5
```
