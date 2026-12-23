# Enums

## Enums

A value of an enum is exactly one of its variants, and a variant can carry data.

```dark
use std.io.{ println }

Shape :: enum {
    circle(f64),
    rect(f64, f64),
    empty,
}

area :: fn(s: Shape) -> f64 {
    return match s {
        .circle(r) => 3.14159 * r * r,
        .rect(w, h) => w * h,
        .empty => 0.0,
    }
}

main :: fn() {
    println(f"{area(.circle(1.0)):.3}")
    println(f"{area(.rect(2.0, 3.0))}")
}
```

```output
3.142
6
```

## Payloads

A variant has no payload, or a tuple payload of one or more types. Named fields in a payload (`resize { width: i64 }`) are designed but not built: use a struct as the payload.

```dark
use std.io.{ println }

Event :: enum {
    quit,
    key(char),
    click(i64, i64),
    resize(Size),
}

Size :: struct { width: i64, height: i64 }

describe :: fn(e: Event) -> str {
    return match e {
        .quit => "quit",
        .key(_) => "key",
        .click(x, y) => if x == y { "diagonal click" } else { "click" },
        .resize(.{ width }) => if width > 100 { "wide" } else { "narrow" },
    }
}

main :: fn() {
    println(describe(.quit))
    println(describe(.click(2, 2)))
    println(describe(.resize(.{ width = 200, height = 1 })))
}
```

```output
quit
diagonal click
wide
```

`.name` takes the enum from the type expected there. Every `match` must cover every variant: see [Pattern matching](book-patterns.html).

## Numbers for variants

In an enum with no payloads, `name = value` chooses the number. A variant without one is the previous value plus one. `enum: T` picks the tag type.

```dark
use std.io.{ println }

Errno :: enum: i32 { ok = 0, perm = 1, noent, intr = 4 }

main :: fn() {
    println(f"{Errno.noent.tag()} {Errno.intr.raw()}")
    match Errno.from(4) {
        .some(e) => println(f"{e.name()}"),
        .none    => println("unknown"),
    }
    println(f"{Errno.from(9) is .none}")
}
```

```output
2 4
intr
true
```

## Backed by text or characters

```dark
use std.io.{ println }

Planet :: enum: str { mercury = "Mercury", venus }
Key :: enum: char { quit = 'q', help = '?' }

main :: fn() {
    println(f"{Planet.mercury.raw()} {Planet.venus.raw()}")
    println(f"{Key.help.raw()} {Planet.from("Mercury") is .some(_)}")
}
```

```output
Mercury venus
? true
```

## Asking about an enum

```dark
use std.io.{ println }

Color :: enum { red, green, blue }

main :: fn() {
    println(f"{Color.count()} {Color.green.tag()} {Color.blue.name()}")
    for c in Color.all() { println(f"{c}") }
}
```

```output
3 1 blue
red
green
blue
```

## Open enums

A C library may return a value the header does not list. `@repr(open)` says so: every value of the tag type is valid, and a `match` needs `_`.

```dark
use std.io.{ println }

@repr(open)
Signal :: enum: i32 { hup = 1, int = 2, kill = 9 }

main :: fn() {
    s := Signal.from(15) ?? Signal.hup
    match s {
        .hup => println("hup"),
        _ => println(f"signal {s.tag()}"),
    }
}
```

```output
hup
```

## Flags

The design has a `#[flags]` attribute that turns a list of names into a set of bits. It is not built yet. Use constants and the bit operators:

```dark
use std.io.{ println }

READ :: 1u8
WRITE :: 2u8
EXEC :: 4u8

main :: fn() {
    p: u8 = READ | WRITE
    println(f"{p & WRITE != 0} {p & EXEC != 0}")
}
```

```output
true false
```

## Option and Result

`Option(T)` is `.some(T)` or `.none`, and `Result(T, E)` is `.ok(T)` or `.err(E)`. Both are ordinary enums. See [Errors](book-errors.html).

## Testing one pattern with is

`x is .some(h)` tests one variant and binds its payload, as [Conditions](book-control-flow.html) describes.
