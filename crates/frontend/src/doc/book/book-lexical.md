# Comments, names and literals

## Comments

`//` starts a comment that runs to the end of the line. `///` documents the declaration below it, and `//!` documents the whole file.

## Names

- Types are written `PascalCase`: `Point`, `HttpError`. The one library exception is the string view `str`.
- Functions, fields, methods, variants and attributes are `camelCase`: `parseInt`, `.wouldBlock`.
- `$` may appear inside a name but never starts one: `$T` is a generic parameter.
- A name in backticks is a raw identifier. It lets a keyword or a reserved member be used as a name.

```dark
use std.io.{ println }

Token :: struct { `match`: i64, `type`: i64 }

main :: fn() {
    t := Token.{ `match` = 1, `type` = 2 }
    println(f"{t.`match` + t.`type`}")
}
```

```output
3
```

## Where a statement ends

There is no required `;`. A line end finishes a statement unless the statement cannot be complete yet:

- Inside `( )` and `[ ]`, line ends mean nothing.
- After a binary operator, `,`, `=`, `(` or `:`, the next line continues.
- A line that starts with an infix operator (with a space after it) or a `.` continues the line above.
- A prefix operator such as `-b` or `!ok` starts a new statement.
- `;` puts two statements on one line.

```dark
use std.io.{ println }

main :: fn() {
    total: i64 = 1
        + 2
        + 3
    a: i64 = 4; b: i64 = 5
    println(f"{total} {a + b}")
}
```

```output
6 9
```

`return`, `break` and `continue` take a value only from their own line. A bare `return` followed by a line with code on it returns first, so that code is never reached.

There is no unary `+`, and there is no `++` or `--`. Write `x += 1`.

## Literals

```dark
use std.io.{ println }

main :: fn() {
    decimal: i64 = 1_000_000
    hex: i64 = 0xFF
    octal: i64 = 0o17
    binary: i64 = 0b1010
    real: f64 = 2.5
    exponent: f64 = 1.0e3
    letter := 'x'
    byte := b'A'
    println(f"{decimal} {hex} {octal} {binary}")
    println(f"{real} {exponent}")
    println(f"{letter} {byte}")
}
```

```output
1000000 255 15 10
2.5 1000
x 65
```

- A `_` may separate digits.
- An exponent needs a point: `1.0e3`. Written `1e3`, it reads as the number `1` with the suffix `e3`.
- A number followed by a name is a method call: `4.add(1)`.
- `'x'` is a `char`, or a `u8` where an ASCII character is expected. `b'x'` is always a `u8`, and `b'\xFF'` writes any byte.

## Escapes

The escapes are `\n`, `\t`, `\r`, `\0`, `\"`, `\'`, `\\`, `\xNN` (a byte) and `\u{N}` (a Unicode scalar).

```dark
use std.io.{ println }

main :: fn() {
    println("tab:\there")
    println("quote: \"q\" and \u{1F600}")
}
```

```output
tab:	here
quote: "q" and 😀
```
