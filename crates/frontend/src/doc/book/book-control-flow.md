# Conditions, ranges and jumps

## if and else

Braces are required, parentheses are not, and the condition is a `bool`. There is no truthiness: `if n` is an error, write `n != 0`.

```dark
use std.io.{ println }

main :: fn() {
    n := 7
    if n < 0 {
        println("negative")
    } else if n == 0 {
        println("zero")
    } else {
        println("positive")
    }
}
```

```output
positive
```

## if is an expression

Its value is the value of the chosen block, whose value is its last expression. As a value it needs an `else`, and both branches give one type. A branch that leaves with `return`, `break` or `panic` does not count.

```dark
use std.io.{ println }

main :: fn() {
    n := 7
    kind := if n % 2 == 0 { "even" } else { "odd" }
    println(kind)
}
```

```output
odd
```

Where an `Option(T)` is expected, a missing `else` means `.none`, and a plain `T` is wrapped in `.some`.

```dark
use std.io.{ println }

half :: fn(n: i64) -> Option(i64) {
    return if n % 2 == 0 { n / 2 }
}

main :: fn() {
    println(f"{half(8) ?? -1} {half(7) ?? -1}")
}
```

```output
4 -1
```

## Testing a pattern with is

`x is pattern` tests a value and binds names, and `!is` is its negation. A bound name exists exactly where the test is known to be true.

```dark
use std.io.{ println }

Shape :: enum { circle(i64), rect(i64, i64), point }

area :: fn(s: Shape) -> i64 {
    if s !is .rect(w, h) { return 0 }
    return w * h             // bound after the guard
}

main :: fn() {
    s := Shape.circle(3)
    if s is .circle(r) && r > 2 { println(f"big circle {r}") }
    println(f"{area(Shape.rect(2, 5))} {area(Shape.point)}")
    n := 5
    if n is 1..=9 { println("one digit") }
}
```

```output
big circle 3
10 0
one digit
```

- `x is .some(v)` binds `v` inside the block and on the right of `&&`.
- `x !is .some(v)` binds `v` in the `else` block, on the right of `||`, and, if the block leaves, in the rest of the function.

## Choosing at compile time

`#if` picks a branch while compiling. Only the chosen branch is checked. See [Compile time](comptime-if.html).

## Ranges

A range is a value. There are six forms.

| Written | Type | Meaning |
|---|---|---|
| `a..b` | `Range` | `a` up to, not including, `b` |
| `a..=b` | `RangeInclusive` | `a` up to and including `b` |
| `a..` | `RangeFrom` | `a` onwards |
| `..b` | `RangeTo` | up to `b` |
| `..=b` | `RangeToInclusive` | up to and including `b` |
| `..` | `RangeFull` | everything |

`0..n+1` is `0..(n+1)`. Ranges drive loops, slices (`xs[1..4]`) and patterns (`x is 1..=9`). A method binds tighter than `..`, so write `(0..10).rev()`.

```dark
use std.io.{ print, println }

main :: fn() {
    xs := [10i64, 20, 30, 40, 50]
    mid := xs[1..4]
    tail := xs[3..]
    println(f"{mid} {tail}")
    for i in (0..10).step(3) { print(f"{i} ") }
    println("")
}
```

```output
[20, 30, 40] [40, 50]
0 3 6 9
```

## Labelled blocks

A block named with `name@` can be left early with a value.

```dark
use std.io.{ println }

main :: fn() {
    xs := [1i64, 3, 5, 8, 9]
    found := search@ {
        for x in xs {
            if x % 2 == 0 { break@search x }
        }
        -1
    }
    println(f"{found}")
}
```

```output
8
```

## return, break and continue

`return` leaves the innermost function or closure. `break` leaves a loop and `continue` starts its next round. All three have type `never`, so they fit where a value is expected:

```dark
use std.io.{ println }

first :: fn(x: Option(i64)) -> i64 {
    v := x ?? return -1
    return v * 2
}

main :: fn() { println(f"{first(.some(4))} {first(.none)}") }
```

```output
8 -1
```

## defer

A deferred statement or block runs when its scope is left, however it is left, in reverse order of declaration. `return`, `break` and `continue` may not leave a `defer`.

```dark
use std.io.{ println }

main :: fn() {
    defer println("first deferred, last to run")
    defer println("second deferred")
    for i in 0..2 {
        defer println(f"end of round {i}")
        println(f"round {i}")
    }
}
```

```output
round 0
end of round 0
round 1
end of round 1
second deferred
first deferred, last to run
```

A `defer` in a loop body runs at the end of each round. See also [Ownership](book-ownership.html) for how `defer` mixes with automatic drops.
