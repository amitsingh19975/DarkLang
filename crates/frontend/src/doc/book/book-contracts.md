# Contracts

A function states what it needs and what it gives back. Each clause is checked while the program runs, in release builds too.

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

## old, forall and exists

`old(e)` in a `post` is what `e` was on entry. `forall` and `exists` from `std.core.assert` say something of every, or some, number of a range.

```dark
use std.io.{ println }
use std.core.assert.{ forall }

bump :: fn(n: inout i64)
post n == old(n) + 1
{
    n += 1
}

squares :: fn(n: i64) -> i64
pre forall(0..n) { |i| i * i < 100 }
= n

main :: fn() {
    x: i64 = 4
    bump(&x)
    println(f"{x} {squares(x)}")
}
```

```output
5 5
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

## Proving a function

`@verified` proves a function's checks and its `post` while compiling, instead of waiting for a run to reach them. It needs the
Z3 solver: `z3` on the path, or `DARK_Z3`.

```dark
use std.io.{ println }

@verified
clampIndex :: fn(i: usize, n: usize) -> usize
pre n > 0
post result < n
= if i < n { i } else { n - 1 }

main :: fn() {
    println(f"{clampIndex(7, 3)}")
}
```

```output
2
```

Write `n` in place of `n - 1` and the build fails with `E379` and the values that break it. Overflow, division by zero, shifts,
conversions and `assert` are proved the same way, in release builds too. So far only straight-line code and branches over
integers and `bool` are understood.

A check that was proved is deleted, in debug builds too: overflow and bounds checks, `assert`s and `post`s cost nothing in a
verified function. Three things stay. Its `pre` is still checked, as callers may have proved nothing. So are its leading
asserts, described below. And where a build leaves leading asserts out, every other check of that function stays.

### Leading asserts

An `assert` before any other statement, whose condition uses only integer and `bool` parameters, literals and operators,
counts as a `pre`: the body is proved with it, and a verified caller has to prove it.

```dark ignore
@verified
f :: fn(a: u32, b: u32) -> u32 {
    assert(a < b)
    return b - a
}
```

Unlike a `pre`, it is still an `assert`: a release build without safety checks leaves it out. A `#[test]` function is never
proved; its asserts are checked as it runs.

### Calls

A caller sees a function's contract and nothing of its body. It has to prove the `pre`, and knows of the result only what
the `post` says, whether or not the function is itself `@verified`: a `post` is checked as the program runs. Without one the
result can be anything.

```dark
use std.io.{ println }

half :: fn(n: u32) -> u32
post result <= n
= n / 2

@verified
rest :: fn(a: u32) -> u32 = a - half(a)

main :: fn() {
    println(f"{rest(9)}")
}
```

```output
5
```

`@inline` is how a function lets its callers see the body. A call that takes or gives anything but integers and `bool`s,
and a recursive one, are refused for now.

Only functions the program reaches are proved. `w.setVerifyUnused(true)` in `workspace.dk`, or `--verify-unused`, proves the
rest; `w.setVerify(.all)` tries every function, and `.off` none.

The solver's answers are kept in `~/.dark/cache/proofs` for every project, so only a changed question is asked again.

## Your own assert macros

Mark a macro `@semantics(check(safety))`, and `std.core.compiler.isStripped()` inside it says whether this build takes such a check
out. Skip the costly part then, and still write the bare `assert`, so a `@verified` function
proves it:

```dark
use std.core.compiler.{ isStripped }
use std.core.syntax.{ Code }

@semantics(check(safety))
below :: fn(x: Code, limit: Code) -> Code {
    #if isStripped() {
        return #code { assert(#insert(x) < #insert(limit)) }
    }
    return #code { assert(#insert(x) < #insert(limit), "over the limit") }
}

main :: fn() {
    below(1, 2)
}
```
