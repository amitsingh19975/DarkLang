# Optionals and coroutines

## Option

`Option(T)` (also written `?T`) is either `.some(value)` or `.none`.

```dark
use std.io.{ println }

half :: fn(n: i64) -> Option(i64) {
    if n % 2 != 0 { return .none }
    return .some(n / 2)
}

main :: fn() {
    println(f"{half(10) ?? 0}")
    doubled := half(10).map({ $0 * 2 })
    println(f"{doubled=}")
    if half(3) is .none { println("3 is odd") }
}
```

```output
5
doubled = .some(10)
3 is odd
```

## Coroutines

A function returning `Coroutine(T)` produces values one at a time with `yield`.

```dark
use std.io.{ println }
use std.coro.Coroutine

squares :: fn(n: i64) -> Coroutine(i64) {
    i := 0i64
    while i < n {
        yield i * i
        i += 1
    }
}

main :: fn() {
    for v in squares(4) { println(f"{v}") }
}
```

```output
0
1
4
9
```
