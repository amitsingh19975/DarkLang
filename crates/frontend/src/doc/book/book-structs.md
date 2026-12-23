# Structs and methods

## Structs

```dark
use std.io.{ println }

Rect :: struct {
    width: f64,
    height: f64 = 1.0,
}

main :: fn() {
    a := Rect.{ width = 3.0, height = 2.0 }
    b := Rect.{ width = 5.0 }          // height takes its default
    c := Rect.{ height = 4.0, ..a }    // the other fields come from a
    println(f"{a=}")
    println(f"{b.height} {c.width}")
}
```

```output
a = Rect { width: 3.0, height: 2.0 }
1 3
```

## Making a value

A literal names its fields: `Rect.{ width = 1.0 }`, or `.{ width = 1.0 }` where the type is already known. A field without a default must be given. A variable with the same name as a field needs writing only once.

```dark
use std.io.{ println }

Point :: struct { x: i64, y: i64 }

origin :: fn() -> Point = .{ x = 0, y = 0 }

main :: fn() {
    x := 3
    p := Point.{ x = x.to(i64), y = 4 }
    println(f"{p} {origin()}")
}
```

```output
Point { x: 3, y: 4 } Point { x: 0, y: 0 }
```

## Copying and moving

A struct or enum has the `Copy` trait by default, as long as everything in it does: using it again gives an independent value. Writing `: Copy` asks the compiler to check that.

```dark
use std.io.{ println }

Size :: struct: Copy { w: i64, h: i64 }

main :: fn() {
    a := Size.{ w = 1, h = 2 }
    b := a
    b.w = 10
    println(f"{a.w} {b.w}")
}
```

```output
1 10
```

A type that owns something, such as one holding a `Vec` or having a `@drop` function, **moves** instead, and so does one that opts out with `: ~Copy`. Among the standard types, a `FixedArray` of `Copy` elements is `Copy`, and a `Vec` is not. The old name cannot be used afterwards.

```dark error
use std.io.{ println }

Ticket :: struct: ~Copy { number: i64 }

main :: fn() {
    a := Ticket.{ number = 1 }
    b := a
    println(f"{a.number}")
}
```

```output
error[E324]: use of moved value `a`
   ├─[main.dk:8:12]
   │
 8 | println(f"{a.number}")
   ┆            ^ invalid parameter/argument mode here
   ┆
 7 | b := a
   ┆ ~ `a` was moved here
   ┆
   │
   │ ╭─ Help ───────────────────────────────────────────────────────────────╮
   ╰─┤ reassign `a` before using it again, or call `.clone()` before moving │
     ╰──────────────────────────────────────────────────────────────────────╯
```

`clone()` makes an explicit copy of a type that offers it. See [Ownership](book-ownership.html).

## Changing fields

```dark
use std.io.{ println }

Point :: struct { x: i64, y: i64 }
Line :: struct { from: Point, to: Point }

main :: fn() {
    l := Line.{ from = .{ x = 0, y = 0 }, to = .{ x = 1, y = 1 } }
    l.to.x += 5
    println(f"{l.to.x}")
}
```

```output
6
```

## Methods

`extend` adds functions to a type. `self` reads, `inout self` changes, and a function without `self` is called on the type.

```dark
use std.io.{ println }

Counter :: struct { value: i64 }

extend Counter {
    zero :: fn() -> Counter = Counter.{ value = 0 }
    get :: fn(self) -> i64 = self.value
    bump :: fn(inout self) { self.value += 1 }
}

main :: fn() {
    c := Counter.zero()
    c.bump()
    c.bump()
    println(f"{c.get()}")
}
```

```output
2
```

`extend` may be written as often as you like, in any module that can see the type. `Self` names the type inside it.

```dark
use std.io.{ println }

V :: struct { x: i64, y: i64 }

extend V {
    splat :: fn(n: i64) -> Self = Self.{ x = n, y = n }
    dot :: fn(self, o: Self) -> i64 = self.x * o.x + self.y * o.y
}

main :: fn() {
    a := V.splat(2)
    println(f"{a.dot(a)} {V.dot(a, a)}")
}
```

```output
8 8
```

## Using another struct's fields

`using name: T` in a struct makes the fields of `name` visible on the outer value.

```dark
use std.io.{ println }

Header :: struct { id: i64 }
Packet :: struct { using head: Header, len: i64 }

main :: fn() {
    p := Packet.{ head = .{ id = 7 }, len = 3 }
    println(f"{p.id} {p.head.id} {p.len}")
}
```

```output
7 7 3
```

## Generic structs

A struct may take types and values. See [Generics](book-generics.html).

```dark
use std.io.{ println }

Pair :: struct($T: type) { first: T, second: T }

extend Pair($T) {
    swapped :: fn(self) -> Pair(T) where Copy(T) = .{ first = self.second, second = self.first }
}

main :: fn() {
    p := Pair(i64).{ first = 1, second = 2 }
    q := p.swapped()
    println(f"{q.first} {q.second}")
}
```

```output
2 1
```

## Layout

By default a struct is laid out as C lays it out: in the order written, with padding. `@repr(reorder)` sorts fields to remove padding, `@repr(packed)` packs them into one integer, `@repr(c)` promises C's layout, `@repr(transparent)` makes a one-field struct the same as its field, and `@align(N)` raises the alignment. [Types and layout](book-types.html) has a measured example.

## Cleaning up

A `@drop` function runs when the value goes away. It takes `move self`.

```dark
use std.io.{ println }

Guard :: struct { name: str }

extend Guard {
    @drop
    close :: fn(move self) { println(f"closing {self.name}") }
}

main :: fn() {
    g := Guard.{ name = "the file" }
    println(f"using {g.name}")
}
```

```output
using the file
closing the file
```

## Named tuples

For a couple of related results, a tuple needs no declaration.

```dark
use std.io.{ println }

divide :: fn(a: i64, b: i64) -> (quot: i64, rem: i64) {
    return (quot = a / b, rem = a % b)
}

main :: fn() {
    r := divide(17, 5)
    println(f"{r.quot} remainder {r.rem}")
}
```

```output
3 remainder 2
```
