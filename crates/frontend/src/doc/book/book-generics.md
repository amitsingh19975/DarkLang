# Generics

A generic function or type is written once and compiled separately for each set of types and values it is used with. There are no run-time type parameters.

## Type parameters

`$T` introduces a type parameter at its first use. Later uses are written `T`.

```dark
use std.io.{ println }

second :: fn(a: $T, b: T) -> T = b

main :: fn() {
    println(f"{second(1, 2)} {second("a", "b")}")
}
```

```output
2 b
```

A type can also be an ordinary parameter of type `type`, passed explicitly.

```dark
use std.io.{ println }

sizeOfType :: fn(T: type) -> usize = T.Info.size

main :: fn() {
    println(f"{sizeOfType(i32)} {sizeOfType(i64)}")
}
```

```output
4 8
```

## some T: a parameter you do not name

`a: some Trait` is a generic parameter without a name. Each `some` in a signature is its own type. Refer to it with `a.Type`.

```dark
use std.io.{ println }

twice :: fn(x: some Integer) -> x.Type = x + x

pairUp :: fn(a: some Integer, b: a.Type) -> a.Type = a * b

main :: fn() {
    println(f"{twice(21i64)} {pairUp(6i32, 7)}")
}
```

```output
42 42
```

A bare trait (`a: Integer`) is not a parameter type: write `some`.

## where clauses

`where` states, after the result type, what the arguments must satisfy. It is evaluated while compiling. A call that fails it is rejected.

```dark
use std.io.{ println }

largest :: fn(a: $T, b: T) -> T where PartialOrd(T) {
    return if a > b { a } else { b }
}

main :: fn() {
    println(f"{largest(3, 9)}")
}
```

```output
9
```

The condition is an ordinary boolean expression. Join several with `&&`, and combine them with `||` and `!`. It may use type properties, such as `T.Info.size`, and value parameters.

```dark
use std.io.{ println }

small :: fn(a: $T) -> T where Integer(T) && T.Info.size <= 4 { return a }

repeat :: fn($N: usize) -> usize where N > 0 && N < 100 { return N * 2 }

main :: fn() {
    println(f"{small(3i32)} {repeat(5)}")
}
```

```output
3 10
```

```dark error
small :: fn(a: $T) -> T where T.Info.size <= 4 { return a }

main :: fn() {
    x := small(1i64)
}
```

```output
error[E276]: no `small` takes i64
   ├─[main.dk:4:6]
   │
 4 | x := small(1i64)
   ┆      ▲╍╍╍╍╍╍╍╍╍╍
   ┆      │
   │      │╭─ Found ─────────────────────────────────╮
   │      ╰┤ no matching overload of `small` for i64 │
   │       ╰─────────────────────────────────────────╯
   │
   │
   │ ╭─ Help ───────────────────────────────────────────────────────────────╮
   │ │ none of these fits (their parameters, bounds and `where` are tried): │
   ╰─┤     small :: fn(a: $T) -> T                                          │
     │         rejected: `T.Info.size <= 4` is false: `T.Info.size` is 8    │
     ╰──────────────────────────────────────────────────────────────────────╯
```

For a condition with a message of its own, write a predicate trait: see [Traits](book-traits.html).

## Choices

`x == a | b` holds when `x` is any of them, for types, literals, variants and constants. `name: A | B` in a parameter list is a choice too, of types, literals and variants.

```dark
use std.io.{ println }

kind :: fn(x: str | char) {
    #if x.Type == str {
        println(f"text {x}")
    } else {
        println(f"char {x}")
    }
}

main :: fn() {
    kind("hi")
    kind('h')
}
```

```output
text hi
char h
```

A parameter's choice may mix all three. A value of a listed type goes in as usual, while a literal or a variant of the choice must be written at the call. The function is made once for each, so `#if` tells them apart: `x.Type == i32` for a type, `x == .wrap` for a variant or a literal.

```dark
use std.io.{ println }

show :: fn(x: i32 | .wrap | "all") {
    #if x.Type == i32 { println(f"number {x}") }
    else #if x == .wrap { println("wrap") }
    else #if x == "all" { println(f"text {x}") }
}

main :: fn() {
    n: i32 = 7
    show(n)
    show(3)
    show(.wrap)
    show("all")
}
```

```output
number 7
number 3
wrap
text all
```

A variant has no value of its own at run time: it can be compared in `#if`, not printed or stored. This is not a type that can be written anywhere else.

## Overloads by condition

Several functions of one name may differ in their `where`. The most precise one that applies is chosen.

```dark
use std.io.{ println }

name :: fn(x: $T) -> str where T == i64 = "an i64"
name :: fn(x: $T) -> str = "something else"

main :: fn() {
    println(f"{name(1i64)}, {name('c')}")
}
```

```output
an i64, something else
```

## Overloads inside a generic function

A generic function that calls an overloaded one picks the overload for each type it is used with.

```dark
use std.io.{ println }

Boxed :: struct($T: type) { value: T }

describe :: fn(x: Boxed($T)) -> str = "a box"
describe :: fn(x: $T) -> str = "a value"

show :: fn(x: $T) { println(describe(x)) }

main :: fn() {
    show(1)
    show(Boxed(i64).{ value = 1 })
}
```

```output
a value
a box
```

## Generic types

A struct or enum takes parameters in parentheses, and they may carry a condition.

```dark
use std.io.{ println }

Pair :: struct($T: type) { first: T, second: T }
Counted :: struct($T: type where Integer(T)) { n: T }

Maybe :: enum($T: type) { nothing, just(T) }

main :: fn() {
    p := Pair(i64).{ first = 1, second = 2 }
    c := Counted(u8).{ n = 3 }
    m: Maybe(i64) = .just(4)
    println(f"{p.first + p.second} {c.n}")
    match m {
        .just(v) => println(f"{v}"),
        .nothing => println("nothing"),
    }
}
```

```output
3 3
4
```

## Value parameters

A parameter written `$N` is a value known while compiling. It can size a type.

```dark
use std.io.{ println }

Buffer :: struct($T: type, $N: usize) { items: FixedArray(T, N) }

main :: fn() {
    b := Buffer(i64, 3).{ items = [1, 2, 3] }
    println(f"{b.items[2]} of {b.items.len()}")
}
```

```output
3 of 3
```

## Defaults

A type parameter may have a default. The bare name then means the default instance.

```dark
use std.io.{ println }

Box :: struct($T: type = i64) { v: T }

main :: fn() {
    a := Box.{ v = 1 }
    b := Box(u8).{ v = 2 }
    println(f"{a.v} {b.v}")
}
```

```output
1 2
```

## $$: constant if it can be

`$$n` accepts either. When the argument is known while compiling, the function is specialised for it; otherwise it is an ordinary run-time parameter.

```dark
use std.io.{ println }

scale :: fn($$n: i64) -> i64 = n * 10

main :: fn() {
    k: i64 = 0
    for i in 0i64..3 { k += scale(i) }
    println(f"{scale(4)} {k}")
}
```

```output
40 30
```

## Extending a generic type

```dark
use std.io.{ println }

Pair :: struct($T: type) { first: T, second: T }

extend Pair($T) {
    swapped :: fn(self) -> Pair(T) = .{ first = self.second, second = self.first }
}

extend Pair($T) where Integer(T) {
    sum :: fn(self) -> T = self.first + self.second
}

main :: fn() {
    p := Pair(i64).{ first = 1, second = 2 }
    q := p.swapped()
    println(f"{q.first} {p.sum()}")
}
```

```output
2 3
```

## Extending every type that fits

`extend $T where ...` adds functions to every type that satisfies a condition.

```dark
use std.io.{ println }

extend $T where Integer(T) {
    squared :: fn(self) -> T = self * self
}

main :: fn() {
    println(f"{7i64.squared()} {3u8.squared()}")
}
```

```output
49 9
```
