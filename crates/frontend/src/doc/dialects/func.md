```dil setup
func.func private @twice(i64) -> i64
func.func @example()
```

## func.func
Defines a function, or with `private` and no body declares one that is defined elsewhere.

```dil
func.func @add(%a: i64, %b: i64) -> i64 {
  %s = arith.addi %a, %b : i64
  func.return %s : i64
}
```

## func.return
Leaves the function, handing its results to the caller. It ends a block.

```dil
func.func @identity(%x: i64) -> i64 {
  func.return %x : i64
}
```

## func.call
Calls a function by its name.

```dil
%two = arith.constant 2 : i64
%r = func.call @twice(%two) : (i64) -> i64
```

## func.constant
Makes a function into a value, so it can be stored or passed on.

```dil
%f = func.constant @twice : (i64) -> i64
```

## func.call_indirect
Calls a function held in a value.

```dil
%f = func.constant @twice : (i64) -> i64
%two = arith.constant 2 : i64
%r = func.call_indirect %f(%two) : (i64) -> i64
```
