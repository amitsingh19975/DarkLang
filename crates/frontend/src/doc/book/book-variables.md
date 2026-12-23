# Declarations, variables and constants

## One shape for every declaration

Everything is declared as `name` followed by what it is.

| Written | Meaning |
|---|---|
| `name :: value` | a constant, known while compiling |
| `name: Type : value` | a constant with its type written |
| `name := expr` | a variable, type inferred |
| `name: Type = expr` | a variable with its type written |
| `_ = expr` | run `expr` and drop its value |

## Variables

```dark
use std.io.{ println }

main :: fn() {
    count := 0
    ratio: f32 = 0.5
    count = count + 1
    count += 2
    println(f"{count} {ratio}")
}
```

```output
3 0.5
```

A variable can be assigned again. Its type never changes.

## Constants

A constant is computed while compiling, so it can use other constants and call functions.

```dark
use std.io.{ println }

WIDTH :: 80
HEIGHT :: 24
AREA :: WIDTH * HEIGHT
LIMIT: u8 : 200

square :: fn(n: i64) -> i64 = n * n
NINE :: square(3)

main :: fn() {
    println(f"{AREA} {LIMIT} {NINE}")
}
```

```output
1920 200 9
```

Declarations at the top of a file can be used by the functions below them.

## Scope and blocks

A block `{ }` is a scope. A name declared inside it ends with the block, and a block can give a value: its last expression.

```dark
use std.io.{ println }

main :: fn() {
    area := {
        w: i64 = 3
        h: i64 = 4
        w * h
    }
    println(f"{area}")
}
```

```output
12
```

A `;` written after the last expression drops the value, and the block is then `()`.

## Visibility

Declarations are public by default. `@private` limits a name to its package, and `@private(file)` to its file.

```dark
use std.io.{ println }

@private(file) secret :: 42

main :: fn() { println(f"{secret}") }
```

```output
42
```

## Attributes

An attribute, `@name` or `@name(args)`, is written before a declaration. Its arguments may call functions at compile time. `@private` limits who can name something, `@inline` is a hint, and `@repr` chooses a layout. [Attributes](book-attributes.html) lists them all.

`#[x(...)]` puts a tag on a declaration or a member. Tags are checked and can be read while compiling, see [Code as a value](comptime-code.html).

## Overloads

A function may be declared again with a different signature. The call picks one by its arguments. Redeclaring anything else is an error.

```dark
use std.io.{ println }

describe :: fn(n: i64) -> str = "a number"
describe :: fn(s: str) -> str = "text"

main :: fn() {
    println(describe(1))
    println(describe("one"))
}
```

```output
a number
text
```

## Type mismatches

Types are never guessed around a mistake.

```dark error
main :: fn() {
    count: i64 = "three"
}
```

```output
error[E270]: expected i64, found str
   ├─[main.dk:2:14]
   │
 2 | count: i64 = "three"
   ┆        ═══   ╍╍╍╍╍╍╍
   ┆        1     2
   │
   ├─1  expected i64 because of this type annotation
   │
   ╰─2  expected i64, found str
```
