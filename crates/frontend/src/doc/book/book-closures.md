# Closures and function types

A closure is a function written where it is used. It may capture variables of the function around it.

## Writing closures

Parameters go between pipes, or are named `$0`, `$1`. A closure after the parentheses of a call is its last argument. `fn(x) = ...` is an anonymous function.

```dark
use std.io.{ println }

apply :: fn(x: i64, f: fn(i64) -> i64) -> i64 = f(x)

main :: fn() {
    offset: i64 = 10
    println(f"{apply(1, { |n| n + offset })}")
    println(f"{apply(2, { $0 * 3 })}")
    println(f"{apply(3) { $0 - 1 }}")
    println(f"{apply(4, fn(x) = x * x)}")
}
```

```output
11
6
2
16
```

## Four function types

| Type | What it is | Size | Captures | Copy |
|---|---|---|---|---|
| `fn(A) -> R` | code and environment pointers | 16 bytes | anything | no |
| `fn.thin(A) -> R` | a bare code pointer | 8 bytes | nothing | yes |
| `some fn(A) -> R` | the closure's own unnamed type | its captures | anything | if its captures are |
| `fn.once() -> R` | a callable that is called once | | anything | no |

```dark
use std.io.{ println }

main :: fn() {
    println(f"{(fn(i64) -> i64).Info.size} {(fn.thin(i64) -> i64).Info.size}")
}
```

```output
16 8
```

A function type also says which arguments it takes over. `fn(move String)` is given the value and frees it; `fn(String)` only borrows it. The two are different types.

```dark
use std.io.{ println }

store :: fn(s: move String) { println(f"stored {s}") }

apply :: fn(f: fn(move String)) {
    s := String.new()
    s.pushStr("key")
    f(move s)
}

main :: fn() {
    apply(store)
    apply(fn(s) { println(f"got {s}") })
}
```

```output
stored key
got key
```

### fn: the ordinary function value

`fn(A) -> R` holds any closure or function behind one uniform type, so it can be stored in a struct or a list. A call is indirect. It owns its environment, so it is moved, not copied.

```dark
use std.io.{ println }

Button :: struct { onPress: fn(i64) -> i64 }

main :: fn() {
    step: i64 = 5
    b := Button.{ onPress = move { $0 + step } }
    println(f"{(b.onPress)(1)}")
}
```

```output
6
```

### fn.thin: a plain function pointer

No environment and no allocation. Functions and closures that capture nothing coerce to it. It is what C callbacks and tables of functions want.

```dark
use std.io.{ println }

double :: fn(x: i64) -> i64 = x * 2

run :: fn(f: fn.thin(i64) -> i64) -> i64 = f(10)

main :: fn() {
    println(f"{run(double)} {run({ $0 + 1 })}")
}
```

```output
20 11
```

A capture is refused:

```dark error
run :: fn(f: fn.thin(i64) -> i64) -> i64 = f(10)

main :: fn() {
    k: i64 = 2
    x := run({ $0 + k })
}
```

```output
error[E328]: thin function pointer `fn.thin` cannot capture `k`
   ├─[main.dk:5:17]
   │
 5 | x := run({ $0 + k })
   ┆                 ▲
   ┆                 │
   │                 │╭─ Found ─────────────────────╮
   │                 ╰┤ capture is not allowed here │
   │                  ╰─────────────────────────────╯
   │
   │
   │ ╭─ Help ─────────────────────────────────────────────────────────╮
   ╰─┤ remove the capture or use a fat `fn(...)` closure type instead │
     ╰────────────────────────────────────────────────────────────────╯
```

### some fn: no indirection

`some fn(A) -> R` is one particular closure type, known while compiling. Its captures sit inline, the call is direct and can be inlined, and nothing is allocated. Use it for a parameter or result when you do not need to store different closures in one place.

```dark
use std.io.{ println }

makeAdder :: fn(k: i64) -> some fn(i64) -> i64 = move { $0 + k }

apply :: fn(f: some fn(i64) -> i64) -> i64 = f(1)

main :: fn() {
    add3 := makeAdder(3)
    n: i64 = 100
    println(f"{add3(1)} {apply({ $0 + n })}")
}
```

```output
4 101
```

### fn.once

A `fn.once` value may consume what it captured, so it is taken with `move` and called once.

```dark
use std.io.{ println }

run :: fn(f: move fn.once() -> i64) -> i64 = f()

main :: fn() {
    println(f"{run(move { 4 })}")
}
```

```output
4
```

## How a closure captures

By default each variable is captured in the weakest mode its uses need: read, change, or move. A closure that changes a capture must be passed as `inout`.

```dark
use std.io.{ println }

twice :: fn(f: inout fn()) {
    f()
    f()
}

main :: fn() {
    calls: i64 = 0
    twice(fn() { calls += 1 })
    println(f"{calls}")
}
```

```output
2
```

### move closures

`move { }` takes its captures by value. That lets the closure leave the function, or run on another thread.

```dark
use std.io.{ println }
thread :: use std.thread

main :: fn() {
    n: i64 = 6
    handle := thread.spawn(move { n * 7i64 })
    println(f"{handle.join()}")
}
```

```output
42
```

### Capture lists

A list in brackets says exactly what is captured and how. Anything not listed is an error.

| Written | Captures |
|---|---|
| `[]` | nothing |
| `[in k]` | `k`, read only |
| `[&s]` or `[inout s]` | `s`, to change it |
| `[move v]` | `v`, by value |
| `[n = k + 1]` | a new value made now |
| `[.., move v]` | `v` by value, everything else as usual |

```dark
use std.io.{ println }

main :: fn() {
    k: i64 = 2
    total: i64 = 0
    later := { [n = k + 1] |x: i64| x + n }
    add := { [&total] |x: i64| total += x }
    k = 100
    add(3)
    add(4)
    println(f"{later(1)} {total}")
}
```

```output
4 7
```

```dark error
main :: fn() {
    k: i64 = 2
    f := { [] |x: i64| x + k }
}
```

```output
error[E328]: closure cannot capture `k` because it is not listed in `[...]`
   ├─[main.dk:3:24]
   │
 3 | f := { [] |x: i64| x + k }
   ┆                        ▲
   ┆                        │
   │                        │╭─ Found ─────────────────────╮
   │                        ╰┤ capture is not allowed here │
   │                         ╰─────────────────────────────╯
   │
   │
   │ ╭─ Help ──────────────────────────────────────────────────╮
   ╰─┤ add `k` (or `..`) to the closure's `[...]` capture list │
     ╰─────────────────────────────────────────────────────────╯
```

## Escaping

A closure that borrows a local cannot outlive it. The error says what to do.

```dark error
counter :: fn() -> fn() -> i64 {
    k: i64 = 1
    return { k += 1
        return k }
}

main :: fn() {
    next := counter()
}
```

```output
error[E330]: closure capturing `k` by `inout` cannot escape its defining scope
   ├─[main.dk:3:8]
   │
 3 | return { k += 1
   ┆        ╍ ~
   ┆        1 2
   │
   ├─1  closure cannot escape this scope
   │
   ├─2  `k` is mutably borrowed here
   │
   │ ╭─ Help ────────────────────────────────────────────────────────────────╮
   ╰─┤ capture `k` by `move` or compute a snapshot value `[n = ...]` instead │
     ╰───────────────────────────────────────────────────────────────────────╯
```

## Other ways to get a function

```dark
use std.io.{ println }

Adder :: struct { k: i64 }
extend Adder { add :: fn(self, x: i64) -> i64 = self.k + x }

sub :: fn(a: i64, b: i64) -> i64 = a - b
run :: fn(f: fn(i64) -> i64) -> i64 = f(5)

main :: fn() {
    a := Adder.{ k = 10 }
    println(f"{run(a.add(..))}")
    println(f"{run(sub(_, 1))} {run(sub(100, _))}")
    println(f"{run(_ * 3)}")
}
```

```output
15
4 95
15
```

`a.add(..)` is a bound method, `sub(_, 1)` a partial call, and `_ * 3` a section.

## Contextless function types

`@contextless fn(A) -> R` is a function called without the [context](book-attributes.html). C callbacks use it.
