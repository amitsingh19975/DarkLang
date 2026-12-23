# Running code at compile time

The language has one compile-time machine: ordinary functions run while compiling. There is no separate macro language.

## `#run`

`#run` runs the expression after it, or a whole block, during compilation. The result is built into the program.

```dark
use std.io.{ println }

fib :: fn(n: i64) -> i64 {
    a := 0i64
    b := 1i64
    for _ in 0..n {
        next := a + b
        a = b
        b = next
    }
    return a
}

answer :: #run fib(20)

total :: #run {
    t := 0i64
    for i in 0i64..10i64 { t += i }
    return t
}

main :: fn() {
    println(f"{answer} {total}")
}
```

```output
6765 45
```

`#run` takes the whole expression to its right: `#run a + b` runs both. Write `(#run a) + b` to run only `a`.

## Checks while compiling

Put `#run` in front of `assert` and a false condition is a compile error.

```dark
use std.io.{ println }
use std.core.assert.{ assert }

Header :: struct { a: u32, b: u32 }

#run assert(Header.Info.size == 8, "header must be 8 bytes")

main :: fn() { println("ok") }
```

```output
ok
```
