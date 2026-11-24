# Attributes

An attribute value is one of the forms below. They nest freely (a list of dictionaries of types).

| Form | Example | CST node |
|---|---|---|
| integer / float / string / char / bool | `42`, `2.5`, `"s"`, `'c'`, `true` | `Literal` |
| typed literal | `42 : i32`, `2.5 : f32`, `"s" : !my.str` | `Literal`, `:`, a type |
| dictionary | `{key = value, flag, "k k" = 1}` | `AttrDict` |
| list | `[1, "a", [2]]` | `AttrList` |
| type | `i32`, `tensor<4xf32>`, `!d.t`, `(i32) -> i32` | a type node |
| symbol reference | `@f`, `@outer::@inner`, `@"quoted name"` | `SymboldRef` |
| alias reference | `#config` | `AttrRef` |
| dialect attribute | `#affine.map<(d0) -> (d0)>`, `#my.attr<1, 2>` | `AttrValue` + the dialect's nodes |
| builtin attribute | `unit`, `dense<[1, 2]> : tensor<2xi32>`, `loc(...)` | `AttrValue` |

## Typed literals

A literal may carry its type: `1 : i32`, `2.5 : f64`, `true : i1`. An untyped integer is `i64`
and an untyped float `f64` by default (the converter decides; the CST only records the spelling).
Syntax that owns the `:` itself (an op's own type signature) uses
`Parser::attr_value_untyped`, which never consumes a type suffix.

## Dictionaries

```text
{a = 1, b = [2, 3], flag, "any key" = true, llvm.noinline}
```

Keys are names, strings or literals (dotted names allowed). A key without `=` is a unit attribute.
A trailing comma is allowed. A dictionary written `#{ ... }` is always a dictionary; see the brace rule
in [`operations`](crate::doc::operations).

## Symbols

`@name`, `@"any text"`, and nested references repeat the `@`: `@outer::@inner::@leaf`.
Each segment is a `Name` child.

## Dialect attributes

`#dialect.name<...>`. If the dialect registered a parser for `dialect.name`, it parses the body.
Otherwise the body is a generic comma separated list of attribute values. Written with `#`, so
`affine.map<...>` without it is a *type* named `affine`, followed by junk.

## Builtin attributes

Claimed by the builtin dialect when the identifier is first in attribute position:

| Spelling | Meaning |
|---|---|
| `unit` | the unit attribute |
| `dense<values> : type` | elements; the type is optional (the converter infers it) |
| `dense_resource<"blob"> : type` | elements stored out of line |
| `sparse<indices, values> : type` | sparse elements |
| `dense<["a", "b"]> : tensor<2x!x.y>` | string elements |
| `array<i32: 1, 2>` | dense array of integers or floats |
| `distinct[0]<attr>` | equal only to itself |
| `opaque<"dialect", "text">` | an attribute of an unregistered dialect |
| `loc(...)` | a location as an attribute (`#loc0 = loc("f.dil":1:2)`) |

Anything else that is a bare identifier in attribute position is a **type** (`{ty = i32}`).

## Ranges

A value that is only some of the integers of its width is told to the optimizer, and checked by the VM, in two ways. Both are promises: a value outside the range is undefined behaviour.

```text
%i = arith.addi %x, %y {range = [0, 7]} : index          an op's result is in 0 <= result <= 7 (signed, no wrapping)
%v = arith.assume_range %x {lo = 1, hi = -1} : i32       the same integer, promised to be in lo ..= hi
```

`arith.assume_range` is for a value with no op of its own to carry the attribute (a parameter, a loaded value, a value whose type says it is restricted). `lo` and `hi` are bit patterns in
unsigned order, both included; when `lo > hi` the range wraps (`lo` up to the largest value, then the smallest up to `hi`), so `{lo = 1, hi = -1}` is every `i32` but 0, and
`{lo = -5, hi = 5}` is the patterns from 2^32 - 5 on to 5. The result is the operand. The op is not pure, so nothing moves it above the test that makes it true.

- **LLVM** (`assume-ranges`, in the JIT's pipeline): `llvm.intr.assume` of the tests the range is made of, which are the shapes LLVM reads a range from (checked with `opt`: each folds a
  comparison against the range): `x u>= lo` and `x u<= hi` for a range that does not wrap (a bound that is the end of the width is left out), `x != e` when one value is left out, and one
  `or` of the two bounds for a range that wraps. The whole width is no test at all. The op is then its operand.
- **VM** (`check-ranges`, in `VM_LOWER`): the same tests, then `cf.assert` with the message `the value: 0 is outside the range 1 to 4294967295 (it wraps) the program promised`, so a
  violation stops the program where it is made. A module that has already been lowered for the VM has these checks and no assumes.
- **A function's parameters and results** carry a range the same way: `func.func @f(%x: i32 {lo = 1, hi = 100}) -> i32 attributes {res_attrs = [{lo = 0, hi = 120}]}`. The tests are made at the
  entry (on the parameter) and before each `func.return` (on the result), by `assume-ranges` and `check-ranges`; and LLVM is given the `range` of the argument and of the result
  (`range(i32 1, 101) %0`, `range(i32 0, 121) i32 @f(...)`: `upper` is not included, and `range(i32 1, 0)` is every value but 0), which is what lets it use the range of a result at a call it
  does not inline. Integers of up to 64 bits; a range of the whole width is no attribute (LLVM takes neither an empty nor a full range). The message names the argument or the result:
  `argument 0: 0 is outside the range 1 to 100 the program promised`.
- A type or an `IntSpec` does not carry a range in the IR: a front end that has restricted integer types writes `arith.assume_range` where a value is made, and `{lo, hi}` on the parameters and results of its functions.

## Inference

The CST accepts a missing type everywhere it is optional. The converter fills it in from usage:
`dense<[1, 2, 3]>` becomes `tensor<3xi64>`, `dense<[1 : i32, 2 : i32]>` becomes `tensor<2xi32>`, and
the shape comes from list nesting. Mixed element types and ragged lists are errors.

## There is no `array<...>` attribute

MLIR's `array<i32: 1, 2>` only avoids building a tensor type. Use a list (`[1, 2]`, or typed
`[1 : i32, 2 : i32]`) or `dense<[1, 2]> : tensor<2xi32>`.
