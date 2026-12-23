# Compile-time decisions

## `#if`

`#if` chooses a branch while compiling. Only the chosen branch is type-checked, so a branch may use what only exists for some targets or types.

```dark
use std.io.{ println }
use std.core.compiler.{ info }

main :: fn() {
    #if info().safetyChecks {
        println("safety checks are on")
    } else {
        println("safety checks are off")
    }
}
```

```output
safety checks are on
```

## Deciding by type

```dark
use std.io.{ println }

kind :: fn($T: type) -> str {
    #if Integer(T) {
        return "integer"
    } else #if Floating(T) {
        return "float"
    } else {
        return "other"
    }
}

main :: fn() {
    println(f"{kind(i32)} {kind(f64)} {kind(str)}")
}
```

```output
integer float other
```

## `#for`

`#for` unrolls a loop while compiling, one copy of the body per element, each checked with its own type.

```dark
use std.io.{ println }

times :: fn($N: usize, x: i64) -> i64 {
    total: i64 = 0
    #for _ in 0..N { total += x }
    return total
}

main :: fn() {
    #for item in (1, true, "three") { println(f"{item}") }
    println(f"{times(3, 5)}")
}
```

```output
1
true
three
15
```

Inside `#for`, `#break` and `#continue` stop or skip while unrolling.
