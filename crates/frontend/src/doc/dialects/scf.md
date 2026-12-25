```dil setup
func.func @example(%c: i1, %a: i64, %b: i64, %lb: index, %ub: index, %step: index, %flag: index, %m: memref<8xi64>)
```

## scf.for
A counted loop from the lower bound up to (not including) the upper bound. Values carried from one iteration to the next are listed in `iter_args`; the loop's results are their last values.

```dil
%sum = scf.for %i = %lb to %ub step %step iter_args(%acc = %a) -> (i64) {
  %next = arith.addi %acc, %b : i64
  scf.yield %next : i64
}
```

## scf.yield
Ends the body of a structured operation and hands values to it: to the next iteration, or to the results.

```dil
%r = scf.execute_region -> i64 {
  scf.yield %a : i64
}
```

## scf.while
A general loop. The first region decides whether to go on (`scf.condition`), the second is the body and yields the values for the next round.

```dil
%r = scf.while (%x = %a) : (i64) -> i64 {
  %more = arith.cmpi slt, %x, %b : i64
  scf.condition(%more) %x : i64
} do {
^bb0(%y: i64):
  %one = arith.constant 1 : i64
  %next = arith.addi %y, %one : i64
  scf.yield %next : i64
}
```

## scf.condition
Ends the first region of `scf.while`: when true, the values go on to the body; when false, they are the loop's results.

```dil
%r = scf.while (%x = %a) : (i64) -> i64 {
  %more = arith.cmpi slt, %x, %b : i64
  scf.condition(%more) %x : i64
} do {
^bb0(%y: i64):
  scf.yield %b : i64
}
```

## scf.parallel
A loop whose iterations may run in any order or at the same time.

```dil
scf.parallel (%i) = (%lb) to (%ub) step (%step) {
}
```

## scf.reduce
Ends the body of `scf.parallel` and says how the values of the iterations are combined into the results.

```dil
%total = scf.parallel (%i) = (%lb) to (%ub) step (%step) init (%a) -> i64 {
  scf.reduce(%b : i64) {
  ^bb0(%x: i64, %y: i64):
    %s = arith.addi %x, %y : i64
    scf.reduce.return %s : i64
  }
}
```

## scf.reduce.return
Gives the combination of the two values of one reduction region.

```dil
%total = scf.parallel (%i) = (%lb) to (%ub) step (%step) init (%a) -> i64 {
  scf.reduce(%b : i64) {
  ^bb0(%x: i64, %y: i64):
    %s = arith.muli %x, %y : i64
    scf.reduce.return %s : i64
  }
}
```

## scf.forall
A parallel loop written as a number of threads per dimension.

```dil
scf.forall (%i) in (%ub) {
}
```

## scf.forall.in_parallel
Ends the body of an `scf.forall` that builds tensors: says where each thread's part goes.

```dil
%t = tensor.empty() : tensor<8xf32>
%r = scf.forall (%i) in (%ub) shared_outs(%o = %t) -> (tensor<8xf32>) {
  %zero = arith.constant 0.0 : f32
  %one = tensor.from_elements %zero : tensor<1xf32>
  scf.forall.in_parallel {
    tensor.parallel_insert_slice %one into %o[%i][1][1] : tensor<1xf32> into tensor<8xf32>
  }
}
```

## scf.execute_region
Runs a region once, so that blocks and branches can be used where a single operation is expected.

```dil
%r = scf.execute_region -> i64 {
  cf.cond_br %c, ^yes, ^no
^yes:
  scf.yield %a : i64
^no:
  scf.yield %b : i64
}
```

## scf.index_switch
Runs the region of the case that equals an `index`, or the default one, and returns what it yields.

```dil
%r = scf.index_switch %flag -> i64
case 0 {
  scf.yield %a : i64
}
default {
  scf.yield %b : i64
}
```
