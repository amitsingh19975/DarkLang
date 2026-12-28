# Contracts

A function states what it needs and what it gives back. Each clause is checked while the program runs, in release builds too (unless `contracts` is off), and a
function that has one is also proved while compiling.

## pre and post

`pre` is what the caller owes, checked on entry. `post` is what the function owes, with `result` naming the returned value. Clauses follow the result type and any `where`.

```dark
use std.io.{ println }

half :: fn(n: i64) -> i64 pre n > 0 = n / 2

absolute :: fn(n: i64) -> i64
pre n > -1000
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
pre n < 100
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

A function that states a contract, with `pre`, `post`, `invariant`, `decreases` or `increases`, is proved while compiling: its checks
and its `post`, instead of waiting for a run to reach them. One with nothing else to say can ask with `pre true`. The solver is part
of the compiler: there is nothing else to install.

```dark
use std.io.{ println }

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
conversions, bounds and `assert` are proved the same way, in release builds too. It computes with integers, `bool`s, structs,
arrays and the lengths of slices; floats, strings and enums can be passed on, not looked into.

A check that was proved is deleted, in debug builds too: overflow and bounds checks, `assert`s and `post`s cost nothing in a
proved function. Three things stay. Its `pre` is still checked, as callers may have proved nothing. So are its leading
asserts, described below. And where a build leaves leading asserts out, every other check of that function stays.

### Leading asserts

An `assert` before any other statement, whose condition uses only integer and `bool` parameters, literals and operators,
counts as a `pre`: the body is proved with it, and a proved caller has to prove it.

```dark ignore
f :: fn(a: u32, b: u32) -> u32 {
    assert(a < b)
    return b - a
}
```

Unlike a `pre`, it is still an `assert`: a release build without safety checks leaves it out. A `#[test]` function is never
proved; its asserts are checked as it runs.

### Paths that end

A proved function need not prove anything of a path that never returns: a `panic`, `exit`, `abort`, a call of any function
whose type is `never`, or a loop with no way out. Reaching one is not an error.

```dark
use std.io.{ println }

small :: fn(n: u32) -> u32
pre n < 10
= n

f :: fn(n: u32) -> u32
pre true
{
    if n >= 10 { panic("too big") }
    return small(n)
}

main :: fn() {
    println(f"{f(3)}")
}
```

```output
3
```

An `assert` and `unreachable()` are different: some builds leave them out, and then the program runs on. So neither ends a
path, and each has to be proved, in every build.

### Calls

A caller sees a function's contract and nothing of its body. It has to prove the `pre`, and knows of the result only what
the `post` says, whether or not the callee is itself proved: a `post` is checked as the program runs. Without one the
result can be anything.

```dark
use std.io.{ println }

half :: fn(n: u32) -> u32
post result <= n
= n / 2

rest :: fn(a: u32) -> u32 = a - half(a)

main :: fn() {
    println(f"{rest(9)}")
}
```

```output
5
```

`@inline` is how a function lets its callers see the body. A variable passed as `inout` can be anything after the call, but for
what the `post` says of it:

```dark
use std.io.{ println }

bump :: fn(inout n: u32)
pre n < 100
post n == old(n) + 1
{
    n = n + 1
}

twice :: fn(a: u32) -> u32
pre a < 50
post result == a + 2
{
    x := a
    bump(&x)
    bump(&x)
    return x
}

main :: fn() {
    println(f"{twice(1)}")
}
```

```output
3
```

A declaration with no body, such as an `@import` one, has clauses nothing checks. Its `pre` is the caller's to prove and its
`post` is taken on trust. `--verify-report` prints what the proofs rely on without proving.

### Structs, arrays and slices

The fields of a struct are followed, and every index and subslice is proved to be in bounds:

```dark
use std.io.{ println }

Box :: struct { width: u32, height: u32 }

widen :: fn(inout b: Box)
post b.height == old(b.height)
{
    b.width = 10
}

last :: fn(xs: []u32) -> u32
pre true
{
    if xs.len() == 0 { return 0 }
    return xs[xs.len() - 1]
}

main :: fn() {
    b := Box.{ width = 1, height = 2 }
    widen(&b)
    a: [3]u32 = [4, 5, 6]
    println(f"{b.width} {b.height} {last(a[..])}")
}
```

```output
10 2 6
```

What a slice holds is not followed: an element read back can be anything, even one just written. The same goes for an array
element at an index computed as the program runs, and writing one forgets the whole array. A loop, or a call that is lent a
variable to write, forgets all of that variable.

### Loops and recursion

A proof does not run a loop. It takes an arbitrary time round, knowing only what the header says, so a loop that is to leave
something behind says it with `invariant`, which has to hold on the way in and again after each time round:

```dark
use std.io.{ println }

count :: fn(n: u32) -> u32
pre n < 100
post result == n
{
    s: u32 = 0
    for k in 0..n
    invariant s == k
    {
        s += 1
    }
    return s
}

clearBits :: fn(n: u32) -> u32
post result == 0
{
    x := n
    while x > 0 {
        x /= 2
    }
    return x
}

main :: fn() {
    println(f"{count(9)} {clearBits(9)}")
}
```

```output
9 0
```

A loop also has to end. `clearBits` says nothing, as its condition does: `x > 0` with `x` written in the loop means `x` comes down.
In `while i < n` the proof reads that `i` goes up, and that it stays within `n`. Where the condition does not say, write
`decreases e` or `increases e` after the header, or after the signature of a recursive function:

```dark
use std.io.{ println }

sumDown :: fn(n: u32) -> u32
pre n <= 100
post result <= n * 100
decreases n
{
    if n == 0 { return 0 }
    return sumDown(n - 1) + 100
}

firstFrom :: fn(n: u32) -> u32
pre n <= 100
{
    i: u32 = 0
    for
    increases i to n
    {
        if i == n { break }
        i += 1
    }
    return i
}

main :: fn() {
    println(f"{sumDown(3)} {firstFrom(4)}")
}
```

```output
300 4
```

The measure is an unsigned integer. `to n` adds that it never passes `n`. An `invariant`, and the `to`, are checks as a `pre`
is: a function that is not proved checks them as it runs.

### Asserts nothing has to prove

Outside proved functions an `assert` is simply checked as it runs. `--unproven warn`, or `w.setUnproven(.warn)` in
`workspace.dk`, also says which of the program's own asserts the compiler could not show to always hold; `error` fails the
build. It looks at the program as it is built, so an assert that the build leaves out is not reported.

Only functions the program reaches are proved. `w.setVerifyUnused(true)` in `workspace.dk`, or `--verify-unused`, proves the
rest; `w.setVerify(.all)` tries every function, and `.off` none.

### Turning the run-time checks off

`w.setContracts(.off)` in `workspace.dk`, or `--contracts off`, builds without the checks of `pre`, `post`, `invariant` and
`decreases`: their conditions never run, and nothing is assumed from them. It is its own setting: `--safety off` leaves
contracts checked, and `--verify` still proves them. A contract that nothing proves is then checked by nothing.

The solver's answers are kept in `~/.dark/cache/proofs` for every project, so only a changed question is asked again.

## Your own assert macros

Mark a macro `@semantics(check(safety))`, and `std.core.compiler.isStripped()` inside it says whether this build takes such a check
out. Skip the costly part then, and still write the bare `assert`, so a proved function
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
