# Contracts

A function states what it needs and what it gives back. With safety checks on, each clause is checked while the program runs.

## pre and post

`pre` is what the caller owes, checked on entry. `post` is what the function owes, with `result` naming the returned value. Clauses follow the result type and any `where`.

```dark
use std.io.{ println }

half :: fn(n: i64) -> i64 pre n > 0 = n / 2

absolute :: fn(n: i64) -> i64
post result >= 0
{
    if n < 0 { return -n }
    return n
}

main :: fn() {
    println(f"{half(8)} {absolute(-3)}")
}
```

```output
4 3
```

```dark panic
half :: fn(n: i64) -> i64 pre n > 0 = n / 2

main :: fn() {
    x: i64 = -4
    y := half(x)
}
```

```output
panic: assertion failed (`pre n > 0`)
   ├─[main.dk:1:27]
   │
 1 | half :: fn(n: i64) -> i64 pre n > 0 = n / 2
   ┆                           ▲^^^^^^^^
   ┆                           │
   │                           │╭─ Note ──────────────────────────╮
   │                           ╰┤ condition `pre n > 0` was false │
   │                            ╰─────────────────────────────────╯
   │
```

## Invariants

`@invariant` on a struct names a condition every value of it keeps.

```dark panic
@invariant(self.level >= 0)
Tank :: struct { level: i64 }

main :: fn() {
    x: i64 = -1
    t := Tank.{ level = x }
}
```

```output
panic: struct invariant violated: self.level >= 0
   ├─[main.dk:6:10]
   │
 6 |     t := Tank.{ level = x }
   ┆          ^^^^^^^^^^^^^^^^^^
   │
```
