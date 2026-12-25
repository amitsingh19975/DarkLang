```dil setup
func.func @example(%t: tensor<4xf32>, %u: tensor<4xf32>, %mat: tensor<4x4xf32>, %cube: tensor<2x3x4xf32>, %ints: tensor<4xi32>, %i: index, %n: index, %v: f32, %c: i1)
```

## tensor.empty
A new tensor of the given shape whose elements are not set yet.

```dil
%e = tensor.empty() : tensor<2x2xf32>
```

## tensor.from_elements
A tensor made of the listed values.

```dil
%pair = tensor.from_elements %v, %v : tensor<2xf32>
```

## tensor.splat
A tensor with every element equal to one value.

```dil
%all = tensor.splat %v : tensor<4xf32>
```

## tensor.generate
A tensor whose elements are computed from their indices.

```dil
%g = tensor.generate %n {
^bb0(%k: index):
  tensor.yield %v : f32
} : tensor<?xf32>
```

## tensor.yield
Gives the element at the end of the body of `tensor.generate` or `tensor.pad`.

```dil
%g = tensor.generate %n {
^bb0(%k: index):
  tensor.yield %v : f32
} : tensor<?xf32>
```

## tensor.extract
Reads one element.

```dil
%x = tensor.extract %t[%i] : tensor<4xf32>
```

## tensor.insert
A copy of the tensor with one element replaced.

```dil
%r = tensor.insert %v into %t[%i] : tensor<4xf32>
```

## tensor.extract_slice
A part of a tensor, given by an offset, a size and a stride per dimension.

```dil
%half = tensor.extract_slice %t[0][2][1] : tensor<4xf32> to tensor<2xf32>
```

## tensor.insert_slice
A copy of the tensor with a part replaced by another tensor.

```dil
%half = tensor.extract_slice %t[0][2][1] : tensor<4xf32> to tensor<2xf32>
%r = tensor.insert_slice %half into %u[2][2][1] : tensor<2xf32> into tensor<4xf32>
```

## tensor.parallel_insert_slice
The slice one thread of an `scf.forall` writes into the loop's output.

```dil
%r = scf.forall (%k) in (%n) shared_outs(%o = %t) -> (tensor<4xf32>) {
  %one = tensor.from_elements %v : tensor<1xf32>
  scf.forall.in_parallel {
    tensor.parallel_insert_slice %one into %o[%k][1][1] : tensor<1xf32> into tensor<4xf32>
  }
}
```

## tensor.concat
Joins tensors end to end along one dimension.

```dil
%both = tensor.concat dim(0) %t, %u : (tensor<4xf32>, tensor<4xf32>) -> tensor<8xf32>
```

## tensor.pad
A larger tensor: the original with new elements around it.

```dil
%p = tensor.pad %t low[1] high[2] {
^bb0(%k: index):
  tensor.yield %v : f32
} : tensor<4xf32> to tensor<7xf32>
```

## tensor.dim
The size of one dimension.

```dil
%size = tensor.dim %t, %i : tensor<4xf32>
```

## tensor.rank
The number of dimensions.

```dil
%r = tensor.rank %mat : tensor<4x4xf32>
```

## tensor.cast
The same tensor with more, or less, of its shape in the type.

```dil
%any = tensor.cast %t : tensor<4xf32> to tensor<?xf32>
```

## tensor.bitcast
The same bits read as another element type of the same width.

```dil
%f = tensor.bitcast %ints : tensor<4xi32> to tensor<4xf32>
```

## tensor.collapse_shape
Joins neighbouring dimensions into one.

```dil
%flat = tensor.collapse_shape %cube [[0, 1], [2]] : tensor<2x3x4xf32> into tensor<6x4xf32>
```

## tensor.expand_shape
Splits a dimension into several; the sizes of the result are listed.

```dil
%wide = tensor.expand_shape %mat [[0], [1, 2]] [4, 2, 2] : tensor<4x4xf32> into tensor<4x2x2xf32>
```

## tensor.reshape
The same elements in the shape held in another tensor.

```dil
%shape = tensor.from_elements %n, %n : tensor<2xindex>
%h = tensor.reshape %mat(%shape) : (tensor<4x4xf32>, tensor<2xindex>) -> tensor<?x?xf32>
```

## tensor.gather
Collects the elements at the positions listed in a tensor of indices.

```dil
%idx = tensor.from_elements %i, %n : tensor<2x1xindex>
%r = tensor.gather %mat[%idx] gather_dims([0]) : (tensor<4x4xf32>, tensor<2x1xindex>) -> tensor<2x4xf32>
```

## tensor.scatter
The opposite of `gather`: puts elements at the listed positions.

```dil
%idx = tensor.from_elements %i : tensor<1x1xindex>
%one = tensor.from_elements %v : tensor<1xf32>
%r = tensor.scatter %one into %t[%idx] scatter_dims([0]) : (tensor<1xf32>, tensor<4xf32>, tensor<1x1xindex>) -> tensor<4xf32>
```

## tensor.pack
Cuts a tensor into tiles and lays each tile out on its own, the layout matrix kernels want.

## tensor.unpack
The opposite of `pack`: tiles back into the plain layout.
