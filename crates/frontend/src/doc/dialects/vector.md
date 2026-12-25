```dil setup
func.func @example(%table: vector<16xi8>, %picks: vector<16xi8>, %a: vector<4xf32>, %b: vector<4xf32>, %c: vector<4xf32>, %mat: vector<2x3xf32>, %ints: vector<4xi32>, %v: f32, %i: index, %m: memref<?xf32>)
```

## vector.splat
A vector with every lane equal to one value.

```dil
%r = vector.splat %v : vector<4xf32>
```

## vector.broadcast
Repeats a value or a smaller vector to fill a larger one.

```dil
%r = vector.broadcast %v : f32 to vector<4xf32>
```

## vector.extract
Takes one element, or one row, out of a vector.

```dil
%x = vector.extract %a[1] : f32 from vector<4xf32>
```

## vector.insert
A copy of the vector with one element replaced.

```dil
%r = vector.insert %v, %a [1] : f32 into vector<4xf32>
```

## vector.extractelement
Takes the lane at a position that is only known at run time.

```dil
%x = vector.extractelement %a[%i] : vector<4xf32>
```

## vector.insertelement
Replaces the lane at a position that is only known at run time.

```dil
%r = vector.insertelement %v, %a[%i] : vector<4xf32>
```

## vector.load
Reads consecutive elements of a buffer into a vector.

```dil
%r = vector.load %m[%i] : memref<?xf32>, vector<4xf32>
```

## vector.store
Writes a vector into consecutive elements of a buffer.

```dil
vector.store %a, %m[%i] : memref<?xf32>, vector<4xf32>
```

## vector.transfer_read
A load that may run past the end of the buffer: the lanes outside get the padding value.

```dil
%r = vector.transfer_read %m[%i], %v : memref<?xf32>, vector<4xf32>
```

## vector.transfer_write
The matching store: lanes outside the buffer are not written.

```dil
vector.transfer_write %a, %m[%i] : vector<4xf32>, memref<?xf32>
```

## vector.reduction
Combines all lanes into one value: `add`, `mul`, a minimum, a maximum and so on.

```dil
%sum = vector.reduction <add>, %a : vector<4xf32> into f32
```

## vector.fma
Fused multiply and add, lane by lane: `a * b + c` with one rounding.

```dil
%r = vector.fma %a, %b, %c : vector<4xf32>
```

## vector.shuffle
Picks lanes, in any order, from two vectors.

```dil
%r = vector.shuffle %a, %b [0, 4, 3, 7] : vector<4xf32>, vector<4xf32>
```

## vector.swizzle
Picks lanes by positions that are computed at run time.

```dil
%r = vector.swizzle %table, %picks : vector<16xi8>
```

## vector.outerproduct
Every element of one vector times every element of another, giving a matrix.

```dil
%r = vector.outerproduct %a, %b : vector<4xf32>, vector<4xf32>
```

## vector.contract
The general matrix-style product: the indexing maps say which dimensions multiply and which add up.

## vector.transpose
Reorders the dimensions.

```dil
%r = vector.transpose %mat, [1, 0] : vector<2x3xf32> to vector<3x2xf32>
```

## vector.shape_cast
The same elements in another shape.

```dil
%flat = vector.shape_cast %mat : vector<2x3xf32> to vector<6xf32>
```

## vector.bitcast
The same bits read as another element type.

```dil
%f = vector.bitcast %ints : vector<4xi32> to vector<4xf32>
```

## vector.print
Prints the value, for debugging.

```dil
vector.print %a : vector<4xf32>
```
