# Parallel loops

`for.parallel` runs its iterations in any order and at the same time. It promises that no iteration reads what another writes, and the compiler checks it.

```dark
use std.io.{ println }

main :: fn() {
    v: Vec(i64) = [1, 2, 3, 4]
    for.parallel inout x in v { x *= 2 }

    out: Vec(i64) = [0, 0, 0]
    for.parallel i in 0usize..3 { out[i] = i.to(i64) * 2 }
    println(f"{v[3]} {out[2]}")
}
```

```output
8 4
```

## Reductions

A variable of the function around the loop can only be combined with `for.reduce`.

```dark
use std.io.{ println }

main :: fn() {
    total: i64 = 0
    for.parallel i in 0i64..100 { for.reduce total += i }
    println(f"{total}")
}
```

```output
4950
```

```dark error
main :: fn() {
    total: i64 = 0
    for.parallel i in 0i64..100 { total += i }
}
```

```output
error[E196]: every iteration of this parallel loop writes the same place with
             memref.store
   ├─[main.dk:3:31]
   │
 3 | for.parallel i in 0i64..100 { total += i }
   ┆                               ^^^^^^^^^^
   │
   │
   │ ╭─ Help ───────────────────────────────────────────────────────────────╮
   │ │ the iterations run at the same time, so the writes race              │
   │ │ index the address by an induction variable of the loop, combine the  │
   ╰─┤ values with scf.reduce or write with an atomic (llvm.atomicrmw); a   │
     │ store that is fine as it is (the same value from every iteration) is │
     │ marked {unchecked}                                                   │
     ╰──────────────────────────────────────────────────────────────────────╯
```

## Tuning

`with` takes options that do not change the meaning, such as how many iterations a thread takes at a time.

```dark
use std.io.{ println }

main :: fn() {
    total: i64 = 0
    for.parallel i in 0i64..100 with .{ grain = .some(8) } { for.reduce total += i }
    println(f"{total}")
}
```

```output
4950
```
