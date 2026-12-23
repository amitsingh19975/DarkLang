# Operators

## Overloading

An operator is a function declared with `fn.op`.

```dark
use std.io.{ println }

Vector :: struct { x: i64, y: i64 }

+ :: fn.op(a: Vector, b: Vector) -> Vector = Vector.{ x = a.x + b.x, y = a.y + b.y }

main :: fn() {
    v := Vector.{ x = 1, y = 2 } + Vector.{ x = 3, y = 4 }
    println(f"{v=}")
}
```

```output
v = Vector { x: 4, y: 6 }
```

## The built-in operators

| Group (tightest first) | Operators |
|---|---|
| prefix and postfix | `-` `!` `~` `?` |
| shift | `<<` `>>` `<<%` |
| multiplication | `*` `/` `%` `*%` `*\|` `&` |
| addition | `+` `-` `+%` `-%` `+\|` `-\|` `\|` `^` |
| range | `..` `..=` |
| comparison (does not chain) | `==` `!=` `<` `<=` `>` `>=` `is` `!is` |
| and | `&&` |
| or | `\|\|` `??` |
| assignment | `=` `+=` `-=` `*=` and so on |

Bit operators bind as in Swift, not C: `a & b == c` means `(a & b) == c`.

## Spacing decides the kind

A binary operator has space on both sides, or neither. A prefix operator touches its operand and has space before it: `a - b`, `a-b`, `-b`. `a < b < c` is an error, because comparisons do not chain.

## Short circuit

`&&`, `||` and `??` evaluate their right side only when it is needed.

```dark
use std.io.{ println }

expensive :: fn() -> bool {
    println("evaluated")
    return true
}

main :: fn() {
    a := false && expensive()
    b := true || expensive()
    println(f"{a} {b}")
}
```

```output
false true
```

## Unary operators and compound assignment

`fn.op.prefix` declares a prefix operator and `fn.op.postfix` a postfix one. `a += b` means `a = a + b` unless `+=` is overloaded itself.

```dark
use std.io.{ println }

Vec2 :: struct { x: i64, y: i64 }

+ :: fn.op(a: Vec2, b: Vec2) -> Vec2 = Vec2.{ x = a.x + b.x, y = a.y + b.y }
- :: fn.op.prefix(a: Vec2) -> Vec2 = Vec2.{ x = -a.x, y = -a.y }

main :: fn() {
    v := Vec2.{ x = 1, y = 2 }
    v += Vec2.{ x = 10, y = 10 }
    w := -v
    println(f"{v.x},{v.y} {w.x},{w.y}")
}
```

```output
11,12 -11,-12
```

## Indexing your own type

`[]` is overloaded with `fn.op.subscript`: the receiver first, then one parameter for each index.

```dark
use std.io.{ println }

Grid :: struct { cells: FixedArray(i64, 6), width: usize }

[] :: fn.op.subscript(g: Grid, x: usize, y: usize) -> i64 = g.cells[y * g.width + x]

main :: fn() {
    g := Grid.{ cells = [1, 2, 3, 4, 5, 6], width = 3 }
    println(f"{g[2, 1]}")
}
```

```output
6
```

## New operators

`@operator` declares a new token with a fixity: `.infix` with a precedence group, `.prefix` or `.postfix`. The functions it stands for are written with `fn.op`, `fn.op.prefix` or `fn.op.postfix`.

```dark
use std.io.{ println }

<+> :: @operator(.infix, group = .addition)
<+> :: fn.op(a: i64, b: i64) -> i64 = a * 10 + b

~~> :: @operator(.postfix)
~~> :: fn.op.postfix(a: i64) -> i64 = a * 2

main :: fn() {
    a: i64 = 1
    println(f"{a <+> 2 <+> 3} {a <+> 2 * 3} {a~~>}")
}
```

```output
123 16 2
```

The groups, tightest first, are `.shift`, `.multiplication`, `.addition`, `.range`, `.coalescing`, `.comparison`, `.logicalAnd`, `.logicalOr` and `.assignment`.

- An operator is in force from its declaration to the end of the block that wrote it.
- A token has one declaration for each fixity. A standard operator cannot be moved to another group.
- From another module, `use.syntax .module` brings the declaration and `use .module.{ <+> }` brings the functions.
- Declare the operator's functions at the top of a file: functions inside a body are not overloaded.

## Operators as values

The design lets a lone operator be passed as a function (`fold(xs, 0, +)`). This is not built yet. Use a section or a closure instead: `{ $0 + $1 }`.

```dark
use std.io.{ println }

fold :: fn(xs: Slice(i64), start: i64, f: fn(i64, i64) -> i64) -> i64 {
    total := start
    for x in xs { total = f(total, x) }
    return total
}

main :: fn() {
    xs := [1i64, 2, 3, 4]
    println(f"{fold(xs, 0, { $0 + $1 })} {fold(xs, 1, { $0 * $1 })}")
}
```

```output
10 24
```
