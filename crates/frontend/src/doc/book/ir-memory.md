# Memory

A `memref<2x3xi32>` is a block of memory with a shape and an element type. `?` is a size known only at run time,
as in `memref<?xf32>`.

## Stack and heap

`memref.alloca` lives as long as the function. `memref.alloc` lives until `memref.dealloc`.

```dil
func.func @main() -> i32 {
  %grid = memref.alloca() : memref<2x3xi32>
  %row = arith.constant 1 : index
  %column = arith.constant 2 : index
  %v = arith.constant 9 : i32
  memref.store %v, %grid[%row, %column] : memref<2x3xi32>
  %x = memref.load %grid[%row, %column] : memref<2x3xi32>
  func.return %x : i32
}
```

```output
9
```

## Ownership is checked

A heap block has one owner. Using it after it was freed is refused before anything runs.

```dil error(E163)
func.func @main() -> i32 {
  %buf = memref.alloc() : memref<4xi32>
  memref.dealloc %buf : memref<4xi32>
  %i = arith.constant 0 : index
  %v = memref.load %buf[%i] : memref<4xi32>
  func.return %v : i32
}
```

Parameters can say what a function does with a block: `own`, `borrow`, `mut` or `out`. The
[`memref` operations](op-memref.html) lists everything that works on memory.
