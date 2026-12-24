# Numbers

## Integer types

`iX` is a signed integer and `uX` an unsigned one, for any width `X` from 1 to 65535. The common widths are only the familiar cases of this rule. `isize` and `usize` are as wide as a pointer.

```dark
use std.io.{ println }

main :: fn() {
    flag: u1 = 1
    nibble: u4 = 15
    offset: i3 = -4
    big: i128 = 170141183460469231731687303715884105727
    huge: u4096 = 1
    println(f"{flag} {nibble} {offset}")
    println(f"{big}")
    println(f"{huge}")
}
```

```output
1 15 -4
170141183460469231731687303715884105727
1
```

## Literals

A literal takes the type its context asks for, and must fit in it. With nothing to go on it is an `i32`. A suffix names the type at the literal: `200u8`, `0i64`, `b'a'` for a byte.

```dark error
main :: fn() {
    small: u3 = 8
}
```

```output
error[E273]: 8 doesn't fit in u3
   ├─[main.dk:2:13]
   │
 2 | small: u3 = 8
   ┆             ▲
   ┆             │
   │             │╭─ Found ──────────────────────────╮
   │             ╰┤ literal 8 is out of range for u3 │
   │              ╰──────────────────────────────────╯
   │
   │
   │ ╭─ Help ────────────╮
   ╰─┤ `u3` holds 0 to 7 │
     ╰───────────────────╯
```

## Overflow

`+`, `-` and `*` are checked in every build. An overflow stops the program.

```dark panic
add :: fn(a: u8, b: u8) -> u8 = a + b

main :: fn() {
    total := add(200, 100)
}
```

```output
panic: integer overflow: 200 + 100 wraps to 44
      ├─[core/int.dk:1840:21]
      │
 1840 | ...          cf.assert %ok, f"in...
      ┆              ^^^^^^^^^
      │
```

When wrapping or clamping is what you want, say so: `+%` wraps and `+|` saturates.

```dark
use std.io.{ println }

main :: fn() {
    a: u8 = 200
    println(f"{a +% 100u8}")
    println(f"{a +| 100u8}")
}
```

```output
44
255
```

## Conversions

Nothing converts on its own. `to` converts, and its second argument says what happens to a value that does not fit.

```dark
use std.io.{ println }

main :: fn() {
    big: i64 = 300
    println(f"{big.to(u8, .wrap)}")    // keeps the low bits
    println(f"{big.to(u8, .clamp)}")   // stops at the limit
    println(f"{big.to(u8, .try) ?? 0}") // a Result: here it fails
    println(f"{200u8.to(i64)}")        // always fits, so no argument
}
```

```output
44
255
0
200
```

## Restricted integers

`T within lo..=hi` is an integer that only holds values of a range.

```dark
use std.io.{ println }

main :: fn() {
    percent: u8 within 0..=100 = 50
    println(f"{percent}")
}
```

```output
50
```

## Division and shifts

`/` rounds toward zero and `%` takes the sign of the left side. Division by zero, and `MIN / -1`, stop the program. A shift amount must be smaller than the width; `<<%` masks it instead. `>>` keeps the sign of a signed integer and fills an unsigned one with zeros.

```dark
use std.io.{ println }

main :: fn() {
    a: i32 = -7
    println(f"{a / 2} {a % 2}")
    println(f"{-8i8 >> 1i8} {248u8 >> 1u8}")
}
```

```output
-3 -1
-4 124
```

## Floating point

`f32` and `f64` follow IEEE 754. A float is never mixed with an integer without a conversion. Comparisons with NaN are false, so a `match` on a float always needs `_`.

```dark
use std.io.{ println }

main :: fn() {
    third: f64 = 1.0 / 3.0
    half: f32 = 1.0 / 2.0
    n: i64 = 3
    println(f"{third:.4} {half}")
    println(f"{n.to(f64) * 1.5}")
}
```

```output
0.3333 0.5
4.5
```

## Lane-wise comparisons

On vectors, `.==`, `.<` and the rest compare lane by lane, while `==` asks whether every lane is equal (see [Vectors](book-simd.html)).

## Your own suffixes

A function declared with `fn.suffix` can be written after a number.

```dark
use std.io.{ println }

km :: fn.suffix(n: i64) -> i64 = n * 1000

main :: fn() {
    println(f"{5km} metres")
}
```

```output
5000 metres
```
