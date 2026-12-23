# Extending the language

A library can add statement forms, literal suffixes, block builders, rewrite laws and, when nothing else will do, IR.

## Syntax forms

`fn.syntax` declares a new form: the words and pieces it is made of, and what it means. It is declared in one module and switched on where it is used with `use.syntax`.

```text
// forms.dk
unless :: fn.syntax(unless, c: .expr, body: .block) -> stmt {
    n := builtin.node.not(c)
    builtin.node.if(n, body)
}

// main.dk
use.syntax .forms

main :: fn() {
    unless false { println("ran") }
}
```

A form must start with a literal word or symbol. Its pieces are captured by kind: `.expr`, `.block`, `.type`, `.iden`, `.literal`, and lists with `.many` and `.opt`. See also [user-declared operators](book-operators.html).

## Literal suffixes

`fn.suffix` gives a meaning to a number written with a suffix.

```dark
use std.io.{ println }

ms :: fn.suffix(n: i64) -> i64 = n * 1000

main :: fn() {
    println(f"{5ms}")
}
```

```output
5000
```

## Literal prefixes

`fn.prefix` gives a meaning to a word written directly before a string.

```dark
use std.io.{ println }

count :: fn.prefix(text: str) -> i64 = text.len().to(i64) * 10

main :: fn() {
    println(f"{count"/tmp"}")
}
```

```output
40
```

## Families of type names

`fn.ident` makes one declaration stand for a family of names with a number in them. The library defines `i1` to `i65535` this way.

```dark
use std.io.{ println }

Byte :: fn.ident("w", $n: usize) -> type where n == 8 = u8

main :: fn() {
    x: w8 = 3
    println(f"{x}")
}
```

```output
3
```

## Key paths

`\Type.field` names a place in a type without a value. It can index a value of that type, and written where a function is wanted it reads the field.

```dark
use std.io.{ println }
use std.core.keypath.{ KeyPath }

Point :: struct { x: i64, y: i64 }

sum :: fn(points: Slice(Point), field: KeyPath(Point, i64)) -> i64 {
    total := 0i64
    for p in points { total += p[field] }
    return total
}

read :: fn(f: fn(Point) -> i64) -> i64 = f(.{ x = 7, y = 8 })

main :: fn() {
    points: FixedArray(Point, 2) = [.{ x = 1, y = 2 }, .{ x = 3, y = 4 }]
    println(f"{sum(points[..], \Point.y)} {read(\.x)}")
}
```

```output
6 7
```

## Where a call came from

A parameter that defaults to `#loc` receives the caller's place in the source. Its `file()`, `line()` and `col()` are known while compiling.

```dark
use std.io.{ println }
use std.core.loc.{ Loc }

note :: fn(text: str, at: Loc = #loc) {
    println(f"{at.line()}: {text}")
}

main :: fn() {
    note("here")
}
```

```output
9: here
```

## Rewrite laws

`rewrite` states equalities the compiler may use to speed a program up. They have [a chapter of their own](comptime-rewrite.html).

## Block builders

A type that conforms to `FromBlock` reads a `{ ... }` block while compiling and builds a value from its statements. The UI library uses this to lay out views. See `examples/tui` and `examples/ui` in the repository.

## Inline IR

A whole function may be written as `fn.ir`. `#ir` writes the compiler's intermediate form directly, with values bound by name. It is how the library implements its lowest operations.

```dark
use std.io.{ println }

add :: fn(a: i64, b: i64) -> i64 = #ir(%x = a, %y = b) -> i64 {
    %r = arith.addi %x, %y : i64
    scf.yield %r : i64
}

main :: fn() {
    println(f"{add(1, 2)}")
}
```

```output
3
```
