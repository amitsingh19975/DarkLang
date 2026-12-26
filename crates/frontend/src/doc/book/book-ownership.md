# Ownership and modes

Dark has values, not references, and no lifetimes to write. A parameter says how it is passed, and the call marks the argument wherever that changes its meaning.

## The four modes

| Mode | In the signature | At the call | The function may |
|---|---|---|---|
| `in` (default) | `x: T` | `f(x)` | read |
| `inout` | `x: inout T` | `f(&x)` or `f(inout x)` | change it, exclusively |
| `out` | `x: out T` | `f(&x)` or `f(out x)` | fill it in |
| `move` | `x: move T` | `f(move x)` | take ownership |

```dark
use std.io.{ println }

total :: fn(xs: Vec(i64)) -> i64 {
    sum := 0i64
    for x in xs { sum += x }
    return sum
}

addOne :: fn(xs: inout Vec(i64)) { xs.push(1) }

consume :: fn(xs: move Vec(i64)) -> usize = xs.len()

fill :: fn(n: out i64) { n = 42 }

main :: fn() {
    numbers := Vec(i64).new()
    addOne(&numbers)
    addOne(&numbers)
    println(f"{total(numbers)}")
    println(f"{consume(move numbers)}")

    answer: i64
    fill(&answer)
    println(f"{answer}")
}
```

```output
2
2
42
```

## Methods

`self` takes its mode before its name: `fn(self)` reads, `fn(inout self)` changes, `fn(move self)` consumes. The receiver is never marked at the call.

```dark
use std.io.{ println }

Counter :: struct { n: i64 }

extend Counter {
    bump :: fn(inout self) { self.n += 1 }
    value :: fn(self) -> i64 = self.n
    finish :: fn(move self) -> i64 = self.n * 10
}

main :: fn() {
    c := Counter.{ n = 0 }
    c.bump()
    println(f"{c.value()} {c.finish()}")
}
```

```output
1 10
```

## Exclusive access

An `inout` argument cannot be passed a second time in the same call.

```dark error
two :: fn(a: inout i64, b: inout i64) {}

main :: fn() {
    x: i64 = 1
    two(&x, &x)
}
```

```output
error[E166]: `x` is passed twice to `two`, including as an exclusive
             (`inout`/`out`) argument
   ├─[main.dk:5:1]
   │
 5 | two(&x, &x)
   ┆ ▲^^^^^^^^^^
   ┆ │
   │ │╭─ Note ───────────────────╮
   │ ╰┤ `x` is passed here first │
   │  ╰──────────────────────────╯
   │
   │
   │ ╭─ Help ──────────────────────────────────────────────────────────────────╮
   ╰─┤ an `inout` or `out` parameter requires exclusive access during the call │
     │ pass it once, or pass a copy as the other argument                      │
     ╰─────────────────────────────────────────────────────────────────────────╯
```

## Use after move

A moved value is gone, and the compiler says where it went.

```dark error
consume :: fn(v: move Vec(i64)) {}

main :: fn() {
    v := Vec(i64).new()
    consume(move v)
    v.push(1)
}
```

```output
error[E324]: use of moved value `v`
   ├─[main.dk:6:1]
   │
 6 | v.push(1)
   ┆ ^ invalid parameter/argument mode here
   ┆
 5 | consume(move v)
   ┆         ~~~~ `v` was moved here
   ┆
   │
   │ ╭─ Help ───────────────────────────────────────────────────────────────╮
   ╰─┤ reassign `v` before using it again, or call `.clone()` before moving │
     ╰──────────────────────────────────────────────────────────────────────╯
```

Moved on one path is moved: the check does not assume which way an `if` goes. A value handed on through `if`, `match` or `??` is moved only if what gets the result takes it, so passing it to a parameter that borrows leaves it where it was.

```dark
use std.io.{ println }

greet :: fn(name: String) { println(f"hello {name}") }

main :: fn() {
    name := String.new()
    name.pushStr("ann")
    nickname: Option(String) = .none
    greet(nickname ?? name)
    println(f"{name}")
}
```

```output
hello ann
ann
```

```dark error
keep :: fn(v: move String) {}

main :: fn() {
    name := String.new()
    nickname: Option(String) = .none
    keep(nickname ?? name)
    n := name.len()
}
```

```output
error[E324]: use of moved value `name`
   ├─[main.dk:7:6]
   │
 7 | n := name.len()
   ┆      ^^^^ invalid parameter/argument mode here
   ┆
 6 | keep(nickname ?? name)
   ┆      ~~~~~~~~ `name` was moved here
   ┆
   │
   │ ╭─ Help ──────────────────────────────────────────────────────────────────╮
   ╰─┤ reassign `name` before using it again, or call `.clone()` before moving │
     ╰─────────────────────────────────────────────────────────────────────────╯
```

## Copy and move types

A struct or enum is copied on assignment when all its parts are, unless it says `: ~Copy` or has a `@drop` method. Types that own memory, such as `Vec` and `String`, are moved, and `clone()` makes an explicit second one. `: Copy` asserts that a type is copyable, and `: ~Move` pins a type whose address matters.

```dark
use std.io.{ println }

Point :: struct { x: i64 }

main :: fn() {
    a := Point.{ x = 1 }
    b := a
    b.x = 2
    println(f"{a.x} {b.x}")

    xs: Vec(i64) = [1]
    ys := xs.clone()
    ys.push(2)
    println(f"{xs.len()} {ys.len()}")
}
```

```output
1 2
1 2
```

```dark error
main :: fn() {
    xs: Vec(i64) = [1]
    ys := xs
    n := xs.len()
}
```

```output
error[E324]: use of moved value `xs`
   ├─[main.dk:4:6]
   │
 4 | n := xs.len()
   ┆      ╍╍ invalid parameter/argument mode here
   ┆
 3 | ys := xs
   ┆ ~~ `xs` was moved here
   ┆
   │
   │ ╭─ Help ────────────────────────────────────────────────────────────────╮
   ╰─┤ reassign `xs` before using it again, or call `.clone()` before moving │
     ╰───────────────────────────────────────────────────────────────────────╯
```

## Returning a part of a value

A function whose result is `-> in T` or `-> inout T` lends out a place inside its argument. It is valid while the source is not changed.

```dark
use std.io.{ println }

Pair :: struct { a: i64, b: i64 }

extend Pair {
    first :: fn(inout self) -> inout i64 = self.a
}

main :: fn() {
    p := Pair.{ a = 1, b = 2 }
    p.first() += 10
    println(f"{p.a}")
}
```

```output
11
```

`&x` is a marker on an argument and never a value: there is no `y := &x`. For a raw address, see [Unsafe](book-unsafe.html).

## Memory is freed for you

A value is dropped after its last use. There is no garbage collector. `dark file.dk --run main --fail-on-leaks` checks that nothing was left behind. A type can run code when it dies, see [Attributes](book-attributes.html).
