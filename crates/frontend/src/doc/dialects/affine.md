```dil setup
func.func @example(%m: memref<?xf32>, %i: index, %j: index, %k: index, %n: index, %c: i1, %v: vector<4xf32>)
```

## affine.for
A loop with affine bounds. Values carried between iterations are listed in `iter_args`.

```dil
affine.for %x = 0 to %n {
}
```

## affine.if
Runs a region when the indices are inside a set.

```dil
affine.if #affine.set<(d0) : (d0 >= 0)>(%i) {
}
```

## affine.parallel
Loops whose iterations may run at the same time.

```dil
affine.parallel (%x) = (0) to (16) {
}
```

## affine.load
Reads an element at affine subscripts.

```dil
%x = affine.load %m[%i + 1] : memref<?xf32>
```

## affine.store
Writes an element at affine subscripts.

```dil
%x = affine.load %m[%i] : memref<?xf32>
affine.store %x, %m[%i + 1] : memref<?xf32>
```

## affine.apply
Computes an affine map.

```dil
%r = affine.apply #affine.map<(d0) -> (d0 * 4 + 1)>(%i)
```

## affine.min
The smallest result of an affine map, often the end of a tile.

```dil
%lo = affine.min #affine.map<(d0) -> (d0, 128)>(%i)
```

## affine.max
The largest result of an affine map.

```dil
%hi = affine.max #affine.map<(d0) -> (d0, 0)>(%i)
```

## affine.linearize_index
Turns a position in several dimensions into one number.

```dil
%flat = affine.linearize_index [%i, %j] by (3, 4)
```

## affine.delinearize_index
The opposite: one number into a position in several dimensions.

```dil
%a, %b = affine.delinearize_index %k into (3, 4)
```

## affine.yield
Hands values out of the body of `affine.for`, `affine.if` or `affine.parallel`.

```dil
%r = affine.for %x = 0 to 10 iter_args(%acc = %i) -> (index) {
  affine.yield %acc : index
}
```

## affine.vector_load
Reads several consecutive elements at an affine position into a vector.

```dil
%r = affine.vector_load %m, #affine.map<(d0) -> (d0 * 4)>(%i) : memref<?xf32>, vector<4xf32>
```

## affine.vector_store
Writes a vector at an affine position.

```dil
affine.vector_store %v, %m, #affine.map<(d0) -> (d0 * 4)>(%i) : memref<?xf32>, vector<4xf32>
```

## affine.prefetch
A hint that an element will be needed soon.

```dil
affine.prefetch %m[%i], read, locality<3>, data : memref<?xf32>
```

## affine.dma_start
Starts a background copy between two buffers.

## affine.dma_wait
Waits for a background copy to finish.
