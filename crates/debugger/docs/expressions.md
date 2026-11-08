# The debugger's expression language

A small C-like language for the console (`crates/debugger/src/expr.rs`). The same evaluator is used everywhere an expression is accepted:

| where | example | meaning |
|---|---|---|
| `print`, `output`, `p/x` | `print %i * 2 + 1` | evaluate once and show it (`print` also records it in the history) |
| `display[/F]` | `display %acc` | evaluate at every stop and show it in the watch pane |
| `watch` | `watch %acc` | stop when the value changes |
| `break … if` | `break body if %i == 100` | stop only when the condition is nonzero |
| `set var` / `set` | `set var %n = %n + 1` | the right side |
| `x/NFU` | `x/8xb %buf` | the address |

Expressions are evaluated in the **selected frame** (`frame N`, `up`, `down`, a click in the call stack). For `watch` and `break … if` they are evaluated in the frame/function being run when the check happens.

## Values

There are two kinds of values: **integers** (64 bits, wrapping) and **floats** (`f64`). Everything else the program holds (integers wider than 64 bits, `f80`/`f128`, vectors, structs, memrefs) can be *seen* in the values pane and with `info locals`, but cannot be used in an expression (it is an error: "expected an integer…").

Mixing an integer and a float makes the operation a float operation. `f32` values are shown and used as their exact `f64` value.

## Operands

| form | meaning |
|---|---|
| `123`, `0x7f`, `0xFFFF_FFFF` is **not** allowed (no `_`) | integer literal (decimal or hex; up to 64 bits) |
| `1.5`, `2e3` | float literal (anything with `.` or `e`) |
| `%name` | the IR value called `name` in the selected frame (`%i`, `%acc`, `%x.1`; letters, digits, `_`, `.`, `#`). Block arguments and op results alike. Values without a name (`%_`) cannot be named |
| `$` | the last value of the print history |
| `$N` | history entry N (`$1` is the first `print`) |
| `( expr )` | grouping |

A bare word such as `x` is an error ("values are written %name"); words are only used as type names in casts.

## Operators

From the loosest binding to the tightest; all binary operators are left associative.

| precedence | operators | notes |
|---|---|---|
| 1 | `\|\|` | logical or → 0 or 1 |
| 2 | `&&` | logical and → 0 or 1 |
| 3 | `\|` | integers only |
| 4 | `^` | integers only |
| 5 | `&` | integers only |
| 6 | `==` `!=` | → 0 or 1 |
| 7 | `<` `<=` `>` `>=` | signed; → 0 or 1 |
| 8 | `<<` `>>` | integers only; arithmetic shift right; the count wraps modulo 64 |
| 9 | `+` `-` | integers wrap on overflow |
| 10 | `*` `/` `%` | integer `/` and `%` by zero are errors; `%` is integers only |
| unary | `-x` `!x` `~x` | negate, logical not (→ 0 or 1), bitwise not (integers) |
| unary | `(T)x` | cast, see below |
| unary | `*x` `*(T*)x` | read memory, see below |

`%` is both the sigil of a name and the remainder operator: after a value (a number, a name, `$`, or `)`) it is the operator, otherwise it starts a name. So `%a % 4` and `%a%4` are remainders, `%a + %b` reads two names.

There is no assignment inside expressions (use `set`), no `?:`, no function calls and no string literals.

## Casts

`(T)x` converts a number to a scalar type, wrapping or truncating the way C does: `(u8)300` is 44, `(i8)200` is -56, `(i32)3.9` is 3, `(f32)%x` rounds to single precision. Types:

`i8 i16 i32 i64`, `u8 u16 u32 u64`, `f32 f64`, and the C-style aliases `char short int long uchar ushort uint ulong float double index ptr`.

`u64` values are shown as the signed 64-bit pattern (there is no unsigned 64-bit value; use `print/u` to see it unsigned).

## Memory

`*x` reads 8 bytes at address `x` as an `i64`. `*(T*)x` reads a `T` (`*(u8*)%p`, `*(f64*)%buf`, `*(i32*)(%base + 16)`). The type applies to the cast directly in front of the `*`; there is no pointer arithmetic scaling (`%p + 4` is 4 *bytes*), no `&`, no `->`.

Reads never crash the debugger: the kernel checks the address (`cannot access memory at 0x8`). Only readable memory can be written (`set`), and whether it is writable is up to the program (a write to read-only data would still fault — as it would in the program).

Where an expression names a *place* (`set` and the `x` command) the same syntax is the target: `set *(u8*)%buf = 255`, `set *(f32*)%p = 1.5`.

## Examples

```
(dbg) print %n * 2 + 1                      $1 = 11
(dbg) print/x %mask & 0xff                  $2 = 0x7f
(dbg) print $1 + $2                         $3 = 138
(dbg) print %i % 3 == 0 && %i > 10          $4 = 1
(dbg) print *(i32*)%table + 1               $5 = 8
(dbg) print (u8)(%x >> 8)                   $6 = 4
(dbg) print %total / 3.0                    $7 = 3.3333333333333335
(dbg) break body if %i == 999
(dbg) watch *(i64*)%counter                 (memory only: checked in every thread)
(dbg) watch %acc > 100                      (stops when the value of the condition changes)
(dbg) display/x %flags
(dbg) set var %i = %i + 1
(dbg) x/16xb %buf
```

## Formats (`print/F`, `display/F`, `x/NFU`)

`x` hex, `d` decimal (default), `u` unsigned, `o` octal, `t` binary, `c` character, `f` reinterpret the bits as a float. Integers of 65536 or more are shown in decimal and hex.

## Watch semantics

`watch EXPR` re-evaluates `EXPR` before every op and stops, before the next op, when the result differs from the previous one (it reports old and new). If the expression names values (`%x`) the watch belongs to that frame: it is only checked in that function at that call depth, and it is deleted when the frame returns. An expression that reads only memory is checked in every function and thread. An evaluation error (a bad address, a name that is not defined yet) is skipped, not a stop. This is a software watch: it costs one evaluation per op while it exists.

## Errors

Messages are short and name the problem: ``unexpected `)` ``, `the expression ends too early`, ``no value named `%x` in this frame``, `division by zero`, `no such value in the history`, ``unknown type `foo` ``, `cannot access memory at 0x…`, `operands must be numbers`, ``unknown word `x` (values are written %name)``. A condition of `break … if` that cannot be evaluated stops the program (so the mistake is noticed) and the stop reason says why (`the condition failed: …`).
