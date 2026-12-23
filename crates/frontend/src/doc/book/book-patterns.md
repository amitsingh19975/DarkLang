# Pattern matching

## match

`match` picks the first arm whose pattern fits. It is an expression, so every arm gives the same type, and it must cover every possible value. Arms are separated by commas, which are optional after a `}` or a line end.

```dark
use std.io.{ println }

Shape :: enum { circle(i64), rect(i64, i64), point }

describe :: fn(s: Shape) -> str {
    return match s {
        .circle(r) if r > 10 => "big circle",
        .circle(_)           => "circle",
        .rect(w, h)          => if w == h { "square" } else { "rectangle" },
        .point               => "point",
    }
}

main :: fn() {
    println(describe(.circle(20)))
    println(describe(.rect(3, 3)))
    println(describe(.point))
}
```

```output
big circle
square
point
```

## The patterns

| Pattern | Matches |
|---|---|
| `_` | anything, binds nothing |
| `name` | anything, and binds it |
| `42`, `"GET"`, `'a'` | that value |
| `1..=9`, `10..`, `..0` | a range |
| `.some(p)`, `Shape.rect(a, b)` | a variant |
| `Point.{ x = p, y }`, `.{ x = 0 }` | a struct; fields left out are ignored |
| `(a, b)`, `(x = a)` | a tuple |
| `a \| b` | either; both bind the same names |
| `pattern as name` | the pattern, and names the whole match |

## A bare name always binds

A name in a pattern is a new binding, never a comparison with a constant. Compare in a guard, `pattern if condition`.

```dark
use std.io.{ println }

MAX :: 10

size :: fn(n: i64) -> str {
    return match n {
        x if x == MAX => "limit",
        x if x > MAX  => "over",
        _             => "under",
    }
}

main :: fn() { println(f"{size(10)} {size(11)} {size(3)}") }
```

```output
limit over under
```

## Guards

A guard adds any condition to an arm. When it is false, the next arm is tried. The spec also describes predicate patterns (`_ > 3`) and view patterns (`f(_) is p`). These are not built yet, so use a guard.

```dark
use std.io.{ println }

kind :: fn(tok: str) -> str {
    return match tok {
        "+" | "-"                      => "operator",
        t if t.stripPrefix("cmd:") is .some(_) => "command",
        _                              => "other",
    }
}

main :: fn() { println(f"{kind("+")} {kind("cmd:go")} {kind("x")}") }
```

```output
operator command other
```

## Structs, tuples and nesting

```dark
use std.io.{ println }

Point :: struct { x: i64, y: i64 }

where_ :: fn(p: Point) -> str {
    return match p {
        .{ x = 0, y = 0 } => "origin",
        .{ x = 0 }        => "on the y axis",
        .{ y = 0 }        => "on the x axis",
        _                 => "elsewhere",
    }
}

main :: fn() {
    println(where_(.{ x = 0, y = 0 }))
    println(where_(.{ x = 0, y = 3 }))
    pair := (1i64, 2i64)
    match pair {
        (a, b) if a < b => println("rising"),
        _               => println("not rising"),
    }
}
```

```output
origin
on the y axis
rising
```

## What a pattern binds

Matching a variable binds read-only views of its parts, and `match move x` moves the parts out. Array and slice patterns (`[first, .., last]`) and binding through which you can write (`match inout x`) are designed but not built.

## Declaring with else

`.pattern := value else { ... }` binds for the rest of the block. The `else` block must leave.

```dark
use std.io.{ println }

double :: fn(x: Option(i64)) -> i64 {
    .some(v) := x else { return 0 }
    return v * 2
}

main :: fn() { println(f"{double(.some(4))} {double(.none)}") }
```

```output
8 0
```

## Exhaustiveness

A missing case is an error that names it. An arm that can never match is a warning. A guard never counts towards covering a value, so a `match` with guards needs a last arm without one.

```dark error
Light :: enum { red, amber, green }

wait :: fn(l: Light) -> i64 {
    return match l {
        .red   => 30,
        .green => 0,
    }
}
```

```output
error[E284]: the match leaves out `.amber`
   ├─[main.dk:4:8]
   │
 4 | return match l {
   ┆        ▲╍╍╍╍
   ┆        │
   │        │╭─ Found ─────────────────────────╮
   │        ╰┤ missing match case(s): `.amber` │
   │         ╰─────────────────────────────────╯
   │
   │
   │ ╭─ Help ────────────────────────────────────╮
   ╰─┤ add an arm for each, or `_` for the rest: │
     │     .amber => …,                          │
     ╰───────────────────────────────────────────╯
```

## Compile-time matching

`#match` chooses at compile time, on a compile-time value or a type. Only the chosen arm is checked, so arms may have different types.

```dark
use std.io.{ println }

kindOf :: fn($T: type) -> str {
    return #match T {
        u8 => "byte",
        f32 => "float",
        _ => "other",
    }
}

main :: fn() { println(f"{kindOf(u8)} {kindOf(f32)} {kindOf(str)}") }
```

```output
byte float other
```
