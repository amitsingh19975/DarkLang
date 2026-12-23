# Types, tuples and layout

## The primitive types

| Type | Meaning |
|---|---|
| `i1`..`i65535`, `u1`..`u65535` | signed and unsigned integers of any width |
| `isize`, `usize` | integers as wide as a pointer |
| `f16`, `bf16`, `f32`, `f64`, `f128` | floating point |
| `bool` | `true` or `false` |
| `char` | a Unicode scalar |
| `str` | a view of UTF-8 text |
| `()` | the unit type: nothing |
| `never` | the type of an expression that never finishes, such as `return` or `panic` |

## Tuples

A tuple groups values without declaring a type. Elements are read by position, or taken apart with a [pattern](book-patterns.html).

```dark
use std.io.{ println }

divide :: fn(a: i64, b: i64) -> (i64, i64) = (a / b, a % b)

main :: fn() {
    pair := divide(17, 5)
    println(f"{pair.0} {pair.1}")
    match divide(9, 2) {
        (q, r) => println(f"{q} {r}"),
    }
}
```

```output
3 2
4 1
```

## Named tuples

A tuple whose elements all have names is a struct with no declaration. It is a good way to return several named results.

```dark
use std.io.{ println }

divide :: fn(a: i64, b: i64) -> (quot: i64, rem: i64) = (quot = a / b, rem = a % b)

main :: fn() {
    d := divide(17, 5)
    println(f"{d.quot} r {d.rem} {d.0}")
}
```

```output
3 r 2 3
```

The names are part of the type: `(x: i32, y: i32)` is not `(a: i32, b: i32)`. An unnamed tuple converts to a named one with the same element types. A single element needs a name to make a tuple: `(x = 1)` is a tuple, `(x)` is only `x`.

## The unit type

`()` is both the type "nothing" and its one value. A function with no `->` returns it.

## Choosing one of several types

A parameter may list the types it takes. The function is compiled once for each type the calls use.

```dark
use std.io.{ println }

show :: fn(v: str | char) {
    #if v.Type == str { println(f"text {v}") }
    else { println(f"char {v}") }
}

main :: fn() {
    show("hello")
    show('h')
}
```

```output
text hello
char h
```

This is not a union type: `str | char` cannot be written for a variable or a field. For a value that is one of several cases, use an [enum](book-enums.html).

## Saying a type in an expression

`value.(T)` checks an expression against a type where no declaration gives one, and fixes what a literal becomes.

```dark
use std.io.{ println }

main :: fn() {
    small := 3.(u8)
    println(f"{small.Type}")
}
```

```output
u8
```

## The type of a value

`x.Type` is the type of `x`, usable wherever a type is. `T.Info` describes a type at compile time or run time (see [Reflection](comptime-reflection.html)).

```dark
use std.io.{ println }

main :: fn() {
    x: i32 = 7
    y: x.Type = 8
    println(f"{y} {x.Type}")
}
```

```output
8 i32
```

## Layout

A struct is laid out like C: fields in the order written. Layout changes only when asked.

| Attribute | Layout |
|---|---|
| (none) or `@repr(c)` | declaration order |
| `@repr(reorder)` | fields sorted by alignment to shrink padding |
| `@repr(packed)` | the fields' bits packed into one integer |
| `@repr(reorder, packed)` | packed, sorted by bit width |
| `@repr(transparent)` | exactly the layout of the single field |
| `@align(N)` | at least this alignment, also on one field. Presets: `.cacheline`, `.page`, `.simd`, `.pointer` |

```dark
use std.io.{ println }
use std.core.mem.{ sizeOf }

Loose :: struct { a: u8, b: u64, c: u8 }
@repr(reorder) Tight :: struct { a: u8, b: u64, c: u8 }
@repr(packed) Flags :: struct { a: u1, b: u3, c: u4 }

main :: fn() {
    println(f"{sizeOf(Loose)} {sizeOf(Tight)} {sizeOf(Flags)}")
}
```

```output
24 16 1
```

An empty struct, `()` and a one-variant enum take no room.
