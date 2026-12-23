# Text and formatting

## Strings

A plain `"..."` is literal: braces mean nothing in it. A raw string `#"..."#` also ignores backslashes.

```dark
use std.io.{ println }

main :: fn() {
    println("braces {stay}")
    println(#"C:\temp\new "quoted""#)
}
```

```output
braces {stay}
C:\temp\new "quoted"
```

## Interpolation

`f"..."` puts values into text. After the value, `=` also writes the expression, and `:` starts a format.

```dark
use std.io.{ println }

main :: fn() {
    name := "Dark"
    pi := 3.14159
    n: i64 = 42
    println(f"hello {name}")
    println(f"[{pi:.2}]")
    println(f"[{n:>6}]")
    println(f"[{n:06}]")
    println(f"[{n:x}]")
    println(f"{n=}")
    println(f"{{literal braces}}")
}
```

```output
hello Dark
[3.14]
[    42]
[000042]
[2a]
n = 42
{literal braces}
```

## Displaying your own types

`{value=}` works for any struct or enum. To choose how a value reads, give it `Display`, which `{value}` and `{value=}` then both use.

```dark
use std.io.{ println }
use std.core.fmt.{ Display, Writer, Format }
use std.core.dyn.{ Dyn }

Point :: struct { x: i64, y: i64 }

extend Point: Display {
    show :: fn(self, w: inout Dyn(Writer), f: Format) {
        w.print(f"({self.x}, {self.y})")
    }
}

main :: fn() {
    p := Point.{ x = 1, y = 2 }
    println(f"{p}")
    println(f"{p=}")
}
```

```output
(1, 2)
p = (1, 2)
```

## Building a String

```dark
use std.io.{ println }

main :: fn() {
    s := String.new()
    s.pushStr("dark")
    s.push('!')
    println(f"{s} has {s.len()} bytes")
}
```

```output
dark! has 5 bytes
```
