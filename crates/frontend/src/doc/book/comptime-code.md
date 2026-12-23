# Code as a value

A piece of program can be held in a compile-time value of type `Code` and put back into the program.

## `#code` and `#insert`

`#code { ... }` quotes code without running it. `#insert(value)` puts code (or a constant) into a quote, or into the program where it is written. A function that takes a `Code` parameter and returns `Code` is expanded where it is called; the result of any other function that returns `Code` is put in place with `#insert`.

```dark
use std.io.{ println }
use std.core.syntax.{ Code }

unless :: fn(condition: Code, body: Code) -> Code {
    return #code {
        if !(#insert(condition)) { #insert(body) }
    }
}

main :: fn() {
    ready := false
    unless(ready, { println("not ready yet") })
}
```

```output
not ready yet
```

A `Code` parameter receives its argument unevaluated. That is why `unless` can skip the body.

## Inspecting and reusing an argument

The quoted argument can be inserted more than once, and each insertion evaluates it again.

```dark
use std.io.{ println }
use std.core.syntax.{ Code }

traced :: fn(expression: Code) -> Code {
    return #code {
        println("evaluating")
        println(f"got {#insert(expression)}")
    }
}

main :: fn() {
    x := 4
    traced(x + 1)
}
```

```output
evaluating
got 5
```

## Hygiene

A name declared inside a quote is fresh: it cannot collide with yours.

```dark
use std.io.{ println }
use std.core.syntax.{ Code }

twice :: fn(value: Code) -> Code {
    return #code {
        tmp := #insert(value)
        tmp + tmp
    }
}

main :: fn() {
    tmp := 100i64
    doubled := twice(tmp + 1)
    println(f"{tmp} {doubled}")
}
```

```output
100 202
```

`assert` in the standard library is written this way, which is how it can show both sides of a failed comparison.

Code can also be taken apart and rebuilt piece by piece: see [token streams](comptime-tokens.html).

## Tags

`tag(...)` declares an attribute, and `#[name(...)]` puts it on a declaration. The compiler checks the arguments against the declaration.

```dark
use std.io.{ println }
use std.core.meta.{ tag }

route :: tag(str)

#[route("/home")]
home :: fn() -> i64 = 1

main :: fn() { println(f"{home()}") }
```

```output
1
```
