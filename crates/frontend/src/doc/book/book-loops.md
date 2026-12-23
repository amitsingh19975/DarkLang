# Loops

## The forms

| Form | Meaning |
|---|---|
| `for x in xs { }` | everything that iterates |
| `for (k, v) in map { }` | the binder is a pattern |
| `for i in 0..n, j in 0..m { }` | every pair; `j` changes fastest |
| `while c { }` | while a condition holds |
| `while it.next() is .some(x) { }` | while a pattern matches |
| `for { }` | until a `break` |
| `#for a in args { }` | unrolled at compile time |
| `for.parallel i in 0..n { }` | iterations in any order, maybe at once |

There is no C-style `for` and no `do while`. To walk two sequences in step, or one with its index, loop over the index: walking a tuple such as `(xs, ys)` is designed but not built.

## Walking a sequence

```dark
use std.io.{ print, println }

main :: fn() {
    total := 0
    for i in 0..5 { total += i }       // 0 to 4
    for i in 0..=5 { total += i }      // 0 to 5
    println(f"{total}")

    names := ["ann", "bo"]
    ages := [30i64, 25]
    for i in 0usize..2 { println(f"{i}: {names[i]} is {ages[i]}") }
    for i in 0..3, j in i..3 { print(f"{i}{j} ") }
    println("")
}
```

```output
25
0: ann is 30
1: bo is 25
00 01 02 11 12 22
```

## Changing and consuming elements

`for x in xs` gives a read-only view of each element. `for inout x in xs` changes it in place, and `for move x in xs` consumes the collection. While a loop borrows a collection, the collection cannot be changed.

```dark
use std.io.{ println }

main :: fn() {
    xs := [1i64, 2, 3]
    for inout x in xs { x *= 10 }
    println(f"{xs}")
}
```

```output
[10, 20, 30]
```

## while

```dark
use std.io.{ println }

main :: fn() {
    n := 1
    while n < 100 { n *= 3 }

    k := 0
    for {
        k += 1
        if k == 4 { break }
    }
    println(f"{n} {k}")
}
```

```output
243 4
```

## A loop gives a value

`break v` gives the loop a value. A bare `for { }` has the type of its `break` values. A `for` with a header, or a `while`, may run out, so its value is an `Option`.

```dark
use std.io.{ println }

main :: fn() {
    found := for i in 1..100 {
        if i * i > 50 { break i }
    }
    println(f"{found ?? 0}")
}
```

```output
8
```

## Labels

`name@{`, written where a loop's body opens, names the loop, so that a nested one can leave it with `break@name` or `continue@name`. A plain block can be named the same way, and `break@name value` gives the block's value. Without a name, the keyword is the label: `break@for`, `break@while`.

```dark
use std.io.{ println }

main :: fn() {
    found: i64 = 0
    for i in 0i64..5i64 outer@{
        for j in 0i64..5i64 {
            if i * j == 6 {
                found = i * 10 + j
                break@outer
            }
        }
    }
    println(f"{found}")
}
```

```output
23
```

```dark
use std.io.{ println }

main :: fn() {
    first := search@{
        for i in 0..10 {
            if i * i > 20 { break@search i }
        }
        -1
    }
    println(f"{first}")
}
```

```output
5
```

## Your own iterables

`for x in xs` calls `xs.iter()` and then `next()` until it gives `.none`. A type with those is iterable. See [Iterators](book-iterators.html).

## Parallel loops

`for.parallel` says the iterations may run in any order and at the same time. The compiler refuses a write that could race, and `for.reduce` combines per-worker copies.

```dark
use std.io.{ println }

main :: fn() {
    xs := [1i64, 2, 3, 4, 5, 6, 7, 8]
    total: i64 = 0
    for.parallel i in 0usize..8 {
        for.reduce total += xs[i]
    }
    println(f"{total}")
}
```

```output
36
```

The order of a floating point reduction is not fixed. Inside `gpu.run { }`, the same loop runs on the GPU (see [GPU](book-gpu.html)).

## Tuning a loop

A loop header may end with `with` and options. Nothing in it changes what the loop means.

```dark
use std.io.{ println }

main :: fn() {
    total: i64 = 0
    for i in 0i64..8 with .{ unroll = .some(4) } { total += i }
    println(f"{total}")
}
```

```output
28
```

`for` and `while` take `unroll` and `vectorize`. `for.parallel` also takes `grain` (fewest iterations per task), `schedule` (`.adaptive`, `.static`, `.dynamic`), `workers` and `deterministic`.

## Unrolling at compile time

`#for` makes one copy of the body per element of a tuple, a pack or a compile-time array, each checked with its own type.

```dark
use std.io.{ println }

main :: fn() {
    #for v in (1, "two", 'c') {
        println(f"item: {v}")
    }
}
```

```output
item: 1
item: two
item: c
```
