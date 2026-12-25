# Control flow

There are two levels. `cf` jumps between **blocks**, and `scf` keeps the loop structure so passes can see it.

## Blocks and branches

A block starts with a label, `^done`, and takes arguments. A branch passes them, which is how a value chosen by a
branch arrives: there are no phi nodes.

```dil
func.func @max(%a: i32, %b: i32) -> i32 {
  %bigger = arith.cmpi sgt, %a, %b : i32
  cf.cond_br %bigger, ^done(%a : i32), ^done(%b : i32)
^done(%r: i32):
  func.return %r : i32
}

func.func @main() -> i32 {
  %a = arith.constant 3 : i32
  %b = arith.constant 9 : i32
  %r = func.call @max(%a, %b) : (i32, i32) -> i32
  func.return %r : i32
}
```

```output
9
```

## Loops

`scf.for` counts from a lower to an upper bound. `iter_args` are the values carried from one turn to the next,
and `scf.yield` gives the next turn's.

```dil
func.func @main() -> i64 {
  %from = arith.constant 0 : index
  %to = arith.constant 10 : index
  %step = arith.constant 1 : index
  %zero = arith.constant 0 : i64
  %total = scf.for %i = %from to %to step %step iter_args(%acc = %zero) -> (i64) {
    %v = arith.index_cast %i : index to i64
    %next = arith.addi %acc, %v : i64
    scf.yield %next : i64
  }
  func.return %total : i64
}
```

```output
45
```

## Stopping the program

`cf.assert` stops it when a condition is false, and `cf.panic` stops it always. The report shows the operation and
the values it read.

```dil panic
func.func @main() -> i32 {
  %a = arith.constant 2 : i32
  %m = arith.constant 5 : i32
  %ok = arith.cmpi sge, %a, %m : i32
  cf.assert %ok, "too small"
  func.return %a : i32
}
```

```output
panic: too small
```
