# Functions

## Defining functions

A block body gives its result with `return`. A one-line function uses `=`.

```dark
use std.io.{ println }

add :: fn(a: i64, b: i64) -> i64 = a + b

sumOfSquares :: fn(a: i64, b: i64) -> i64 {
    x := a * a
    y := b * b
    return add(x, y)
}

main :: fn() {
    println(f"{sumOfSquares(3, 4)}")
}
```

```output
25
```

## Parameters are read-only

A parameter is a read-only view of what the caller passes. Its [mode](book-ownership.html) says when a function may change or take it.

## Named and default arguments

```dark
use std.io.{ println }

greet :: fn(name: str, punctuation: str = "!") {
    println(f"hello {name}{punctuation}")
}

main :: fn() {
    greet("Ada")
    greet("Ada", punctuation = "?")
}
```

```output
hello Ada!
hello Ada?
```

Named arguments may come in any order. Positional arguments then fill the parameters that are still free, left to right. Names are part of a function's contract: renaming a parameter breaks its callers.

```dark
use std.io.{ println }

box :: fn(width: i64, height: i64 = 1, fill: char = '#') { println(f"{width}x{height} {fill}") }

main :: fn() {
    box(2)
    box(2, fill = '.')
    box(fill = '*', height = 3, width = 4)
}
```

```output
2x1 #
2x1 .
4x3 *
```

## Overloading on the result

Overloads with the same parameters may differ only in what they return. The type expected where the call is read picks one. `expr.(T)` states that type in place.

```dark
use std.io.{ println }

zero :: fn() -> i64 = 0
zero :: fn() -> str = "none"

main :: fn() {
    n: i64 = zero()
    println(f"{n} {zero().(str)}")
}
```

```output
0 none
```

## Universal call syntax

`x.f(y)` can call `f(x, y)`, so plain functions chain like methods.

```dark
use std.io.{ println }

double :: fn(n: i64) -> i64 = n * 2
plus :: fn(n: i64, m: i64) -> i64 = n + m

main :: fn() {
    println(f"{5.double().plus(1)}")
}
```

```output
11
```

## Partial application

`_` leaves an argument open and gives back a function. `..` leaves open every argument not given. The arguments that are given are evaluated once, where the partial is written.

```dark
use std.io.{ println }

add :: fn(a: i64, b: i64) -> i64 = a + b

main :: fn() {
    inc := add(_, 1)
    println(f"{inc(4)}")
}
```

```output
5
```

```dark
use std.io.{ println }

clamp :: fn(x: i64, lo: i64, hi: i64) -> i64 = if x < lo { lo } else if x > hi { hi } else { x }

main :: fn() {
    atLeastZero := clamp(lo = 0, ..)
    byte := clamp(_, 0, 255)
    twice: fn(i64) -> i64 = _ * 2
    println(f"{atLeastZero(-5, 10)} {byte(300)} {twice(21)}")
}
```

```output
0 255 42
```

Holes compose: `f(g(_))` is the function that applies `g` and then `f`. There is no currying: `add(1)` with an argument missing is an error.

## Any number of arguments

A `...` parameter arrives as a slice.

```dark
use std.io.{ println }

sum :: fn(...xs: i64) -> i64 {
    total: i64 = 0
    for x in xs { total += x }
    return total
}

main :: fn() {
    println(f"{sum(1, 2, 3)} {sum()}")
}
```

```output
6 0
```

There are four spellings, and at most one variadic parameter in a function.

| Parameter | Inside the function | Count |
|---|---|---|
| `...xs: T` | a slice `Slice(T)` | any, decided at run time |
| `...[3] xs: T` | a fixed array | exactly 3 |
| `...[$N] xs: T` | a fixed array; `N` is known while compiling | any, one instance per count |
| `...[_] xs: T` | the same, without naming the count | any |

`...expr` spreads a fixed array into the arguments of a call. A slice can be forwarded to a `...xs: T` parameter. Parameters after the variadic one must be given by name.

```dark
use std.io.{ println }

count :: fn(...[$N] xs: i64) -> usize = N
add3 :: fn(a: i64, b: i64, c: i64) -> i64 = a + b + c
scaled :: fn(factor: i64, ...xs: i64, bias: i64 = 0) -> i64 {
    total := bias
    for x in xs { total += x * factor }
    return total
}

main :: fn() {
    nums := [1i64, 2, 3]
    println(f"{count(1, 2, 3, 4)} {add3(...nums)}")
    println(f"{scaled(2, ...nums)} {scaled(2, 3, 4, bias = 5)}")
}
```

```output
4 6
12 19
```

## Recursion and tail calls

A function may call itself. `@tailcall` asks that a call in tail position reuse the frame, so deep recursion does not overflow the stack.

```dark
use std.io.{ println }

sumTo :: fn(n: i64, total: i64) -> i64 {
    if n == 0 { return total }
    return @tailcall sumTo(n - 1, total + n)
}

main :: fn() { println(f"{sumTo(100_000, 0)}") }
```

```output
5000050000
```

## Compile-time facts about a function

`@pure` promises that the result depends only on the arguments, and `@noexit` that the function never ends the process. See [Attributes](book-attributes.html). `pre` and `post` state what a caller owes and what the function owes back; see [Testing](book-testing.html).
