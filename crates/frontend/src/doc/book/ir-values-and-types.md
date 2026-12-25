# Values and types

Every value has a type, written where the operation needs it. Nothing is inferred.

## Numbers

| Type | Meaning |
|---|---|
| `i1`, `i8`, `i32`, `i64`, `iN` | integers of any width; signed or not is a matter of the operation |
| `f16`, `f32`, `f64`, `bf16` | floating point |
| `index` | an integer the size of an address, for sizes and subscripts |

Because an integer type has no sign, the operation says it: `arith.divsi` and `arith.divui`, or the predicate
of a comparison (`slt` is signed, `ult` unsigned).

## Floating point and select

```dil
func.func @clamped(%a: f64, %b: f64) -> f64 {
  %sum = arith.addf %a, %b : f64
  %limit = arith.constant 10.0 : f64
  %over = arith.cmpf ogt, %sum, %limit : f64
  %r = arith.select %over, %limit, %sum : f64
  func.return %r : f64
}

func.func @main() -> f64 {
  %a = arith.constant 3.5 : f64
  %b = arith.constant 20.0 : f64
  %r = func.call @clamped(%a, %b) : (f64, f64) -> f64
  func.return %r : f64
}
```

```output
10.0
```

## Vectors

A `vector<4xi32>` holds four lanes, and arithmetic works on all of them at once.

```dil
func.func @main() -> i32 {
  %a = arith.constant dense<[1, 2, 3, 4]> : vector<4xi32>
  %b = arith.addi %a, %a : vector<4xi32>
  %s = vector.reduction <add>, %b : vector<4xi32> into i32
  func.return %s : i32
}
```

```output
20
```

## Generic functions

`!gen.t<0: integer>` is the first type parameter, bounded by `integer`. The body uses `gen` operations, and the
compiler makes a copy of the function for each type it is called with.

```dil
!T = !gen.t<0: integer>

func.func @double(%a: !T) -> !T {
  %r = gen.add %a, %a : !T
  func.return %r : !T
}

func.func @main() -> i32 {
  %x = arith.constant 21 : i32
  %y = func.call @double(%x) : (i32) -> i32
  func.return %y : i32
}
```

```output
42
```

The [generics reference](irref-generics.html) has the whole model.

## Aliases

`!name = type` and `#name = attribute` give a long type or attribute a short name, as `!T` does above. See the
[aliases reference](irref-aliases.html).
