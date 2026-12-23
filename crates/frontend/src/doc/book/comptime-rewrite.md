# Rewrite laws

A rewrite law tells the compiler that one expression may be replaced by another. You state what is true about your functions; the optimizer uses it to do less work, without the callers changing.

```dark
use std.io.{ println }

rev :: fn(x: i64) -> i64 = 0 - x

laws :: rewrite(x: i64) {
    rev(rev(x)) => x
}

main :: fn() {
    n: i64 = 5
    println(f"{rev(rev(n))}")
}
```

```output
5
```

In a release build the two calls are gone. The names in the parentheses are the law's variables: each matches any expression of its type.

**A law is trusted, not checked.** If the two sides are not equal, a release build gives different results from a debug one.

## When a law applies

Laws are used by release builds (`--release`). A debug build runs the code as written.

The compiler does not replace eagerly. It keeps the left side, adds the right side as an equal way to compute it, applies every other law to both, and then picks the **cheapest**. So a law whose right side costs more does nothing, and two sides of the same cost may stay as they are.

`@cost` states what a function costs. Without it the compiler estimates from the body.

| Argument | Values |
|---|---|
| `alloc` | the number of allocations |
| `work` | `.const`, `.logN`, `.linear`, `.nLogN`, `.quad` |
| `cycles` | an estimate for constant work |

This program makes the difference visible by breaking the rule above: `fast` is not equal to `slow`. It prints `6` in a debug build and `105` with `--release`.

```dark
use std.io.{ println }

@cost(work = .linear)
slow :: fn(x: i64) -> i64 = x + 1
@cost(work = .const)
fast :: fn(x: i64) -> i64 = x + 100

rewrite(x: i64) { slow(x) => fast(x) }

main :: fn() {
    n: i64 = 5
    println(f"{slow(n)}")
}
```

```output
6
```

## Writing laws

A law set can be named, unnamed, or a single clause:

```dark ignore
laws :: rewrite(x: i64) { rev(rev(x)) => x }
rewrite(x: i64) { rev(rev(x)) => x }
rewrite(x: i64) => rev(rev(x)) => x
```

| Arrow | Meaning |
|---|---|
| `lhs => rhs` | the left side may become the right side |
| `lhs <=> rhs` | either may become the other |

Calls may be written as `f(x)` or as methods, `x.f()`.

```dark ignore
rewrite(xs: Slice($T), f: fn(T) -> T) {
    xs.map(f).rev() <=> xs.rev().map(f)
}
```

A law can be generic, with `$T` and a `where` clause, or sit inside an `extend` block to hold for that type:

```dark ignore
rewrite(x: $T) where Integer(T) { double(x) => x + x }
```

## Conditions

A clause may apply only when something is known. The condition is written after the right side, or before the arrow:

```dark ignore
abs(x) => x if Range(x).lo >= 0
abs(x) if Range(x).lo >= 0 => x
```

| Condition | True when |
|---|---|
| `Pure(f)` | calling it has no effect beyond its result |
| `Const(x)` | the value is known while compiling |
| `Unique(x)` | nothing else uses the value, so its memory may be reused |
| `Range(x).lo`, `Range(x).hi` | the lowest and highest the value can be |

## Your own facts

`@fact` declares a property of your own. It has no body and is never called: laws say where it holds, and other laws ask for it.

```dark ignore
@fact Sorted :: fn(xs: Slice(i32)) -> bool

rewrite(xs: Slice(i32), k: i32) {
    Sorted(sorted(xs)) => true                        // sorting gives a sorted result
    Sorted(keepPositive(xs)) => Sorted(xs)            // filtering keeps the order
    sorted(xs) => xs if Sorted(xs)                    // so do not sort twice
    contains(xs, k) => binarySearch(xs, k) if Sorted(xs)
}
```

A fact moves with the value, through as many steps as the laws describe. `join` says how two answers about one value combine: `.or` (the default), `.and`, `.agree` or `.intersect`.

## Joining two computations

Several patterns matched together can share work. Here a sine and a cosine of the same angle become one call:

```dark ignore
@cost(cycles = 14)
sin :: fn(x: f64) -> f64 { ... }
@cost(cycles = 14)
cos :: fn(x: f64) -> f64 { ... }
@cost(cycles = 18)
sinCos :: fn(x: f64) -> (f64, f64) { ... }

rewrite(x: f64) {
    a := sin(x), b := cos(x) => {
        p := sinCos(x)
        a => p.0
        b => p.1
    }
}
```

## Fusing functions

On the right side, `_` composes functions, so two passes over data become one:

```dark ignore
xs.map(f).map(g) => xs.map(g(f(_)))
```

## Laws in the standard library

These are in use without your writing anything:

| Set | Where | Example |
|---|---|---|
| `iterLaws` | `std.core.iter` | `xs.rev().count()` becomes `xs.count()` |
| `algoLaws` | `std.core.algo` | `contains` on data known sorted becomes a binary search |
| buffer reuse | `std.collections.vec`, `deque` | `map` over a vector used once writes into the same memory |

```dark ignore
algoLaws :: rewrite(xs: Slice($T), needle: T) {
    Sorted(assumeSorted(xs)) => true
    contains(xs, needle) => containsSorted(xs, needle) if Sorted(xs)
    find(xs, needle) => findSorted(xs, needle) if Sorted(xs)
}
```

So wrapping data you know is sorted is enough:

```dark ignore
found := contains(assumeSorted(xs), 27)     // a binary search in a release build
```

## Checking that a law fired

A law that names a function, variable or fact that does not exist is refused:

```dark error(E259)
slow :: fn(x: i64) -> i64 = x

rewrite(x: i64) { slow(x) => nothing(x) }

main :: fn() {}
```

A method written after a `.` is not checked, and nothing reports a law that simply never matches. Test it: make sure the program gives the same answer in both builds, and compare the optimized code (`--release -o app --emit-llvm app.ll`), or time it.
