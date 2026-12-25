```dil setup
memref.global @table {constant} : memref<2xf32> = dense<[1.0, 2.0]> : tensor<2xf32>
func.func @example(%m: memref<8xf32>, %mm: memref<4x8xf32>, %cube: memref<2x3x4xf32>, %bytes: memref<64xi8>, %i: index, %j: index, %n: index, %v: f32, %p: !llvm.ptr, %s: memref<struct<a: i32, b: f64>>)
```

## memref.alloc
Takes a new buffer from the heap. Each `?` in the type is given its size as an operand. The buffer is freed by `memref.dealloc`.

```dil
%fixed = memref.alloc() : memref<4x4xf32>
%sized = memref.alloc(%n) : memref<?xf32>
memref.dealloc %fixed : memref<4x4xf32>
memref.dealloc %sized : memref<?xf32>
```

## memref.alloca
Takes a buffer from the stack. It lives until the function returns.

```dil
%slot = memref.alloca() : memref<i32>
```

## memref.dealloc
Frees a buffer that was taken with `memref.alloc`.

```dil
%b = memref.alloc() : memref<4xf32>
memref.dealloc %b : memref<4xf32>
```

## memref.realloc
Grows or shrinks a buffer, keeping its elements. The old buffer is consumed: only the result may be used afterwards.

```dil
%old = memref.alloc(%n) : memref<?xf32>
%new = memref.realloc %old(%i) : memref<?xf32> to memref<?xf32>
memref.dealloc %new : memref<?xf32>
```

## memref.load
Reads one element. There is one `index` per dimension.

```dil
%x = memref.load %mm[%i, %j] : memref<4x8xf32>
```

## memref.store
Writes one element.

```dil
memref.store %v, %mm[%i, %j] : memref<4x8xf32>
```

## memref.copy
Copies every element of one buffer into another of the same shape.

```dil
%d = memref.alloc() : memref<8xf32>
memref.copy %m, %d : memref<8xf32> to memref<8xf32>
memref.dealloc %d : memref<8xf32>
```

## memref.dim
The size of one dimension.

```dil
%zero = arith.constant 0 : index
%size = memref.dim %mm, %zero : memref<4x8xf32>
```

## memref.rank
The number of dimensions.

```dil
%r = memref.rank %mm : memref<4x8xf32>
```

## memref.cast
The same buffer seen with more, or less, of its shape in the type.

```dil
%any = memref.cast %m : memref<8xf32> to memref<?xf32>
```

## memref.subview
A view of part of a buffer: an offset, a size and a stride per dimension. Writing to the view writes to the buffer.

```dil
%part = memref.subview %mm[0, 0][2, 4][1, 2] : memref<4x8xf32> to memref<2x4xf32, strided<[8, 2]>>
```

## memref.view
Reads a run of bytes as a buffer of another element type and shape.

```dil
%floats = memref.view %bytes[%i][%n] : memref<64xi8> to memref<?xf32>
```

## memref.transpose
A view with the dimensions in another order. No data moves.

```dil
%t = memref.transpose %mm [1, 0] : memref<4x8xf32> to memref<8x4xf32, strided<[1, 8]>>
```

## memref.collapse_shape
A view that joins neighbouring dimensions into one.

```dil
%flat = memref.collapse_shape %cube [[0, 1], [2]] : memref<2x3x4xf32> into memref<6x4xf32>
```

## memref.expand_shape
A view that splits a dimension into several; the sizes of the result are listed.

```dil
%wide = memref.expand_shape %mm [[0, 1], [2]] [2, 2, 8] : memref<4x8xf32> into memref<2x2x8xf32>
```

## memref.reshape
A view with the shape that is held in another buffer at run time.

```dil
%shape = memref.alloca() : memref<1xindex>
%r = memref.reshape %m(%shape) : (memref<8xf32>, memref<1xindex>) -> memref<?xf32>
```

## memref.reinterpret_cast
A view with any offset, sizes and strides you give. Nothing checks that they stay inside the buffer.

```dil
%k = memref.reinterpret_cast %m to offset: [0], sizes: [2, 4], strides: [4, 1] : memref<8xf32> to memref<2x4xf32>
```

## memref.field
A view of one field of a struct held in memory. Loads and stores through it change the field in place.

```dil
%a = memref.field %s, a : memref<struct<a: i32, b: f64>> to memref<i32>
```

## memref.atomic_rmw
Reads an element, combines it with a value and writes it back as one indivisible step. The result is the value that was there.

```dil
%before = memref.atomic_rmw addf %v, %m[%i] : (f32, memref<8xf32>) -> f32
```

## memref.generic_atomic_rmw
The same, with the combination written as code.

```dil
%before = memref.generic_atomic_rmw %m[%i] : memref<8xf32> {
^bb0(%old: f32):
  %new = arith.addf %old, %v : f32
  memref.atomic_yield %new : f32
}
```

## memref.atomic_yield
Gives the new element at the end of a `memref.generic_atomic_rmw`.

```dil
%before = memref.generic_atomic_rmw %m[%i] : memref<8xf32> {
^bb0(%old: f32):
  memref.atomic_yield %old : f32
}
```

## memref.global
Defines a buffer that exists for the whole program. `constant` means it is never written.

```dil
memref.global @primes {constant} : memref<3xi32> = dense<[2, 3, 5]> : tensor<3xi32>
```

## memref.get_global
The buffer of a `memref.global`.

```dil
%t = memref.get_global @table : memref<2xf32>
```

## memref.leak
Gives up freeing an owned buffer: it lives until the program ends.

```dil
%b = memref.alloc() : memref<4xf32>
memref.leak %b : memref<4xf32>
```

## memref.from_ptr
Wraps a raw pointer and a length as a one-dimensional buffer.

```dil
%buf = memref.from_ptr %p, %n : memref<?xi64>
```

## memref.as_ptr
The address of a buffer's first element, as a raw pointer.

```dil
%raw = memref.as_ptr %m : memref<8xf32>
```

## memref.assume_alignment
Promises that the buffer starts at a multiple of that many bytes.

```dil
%al = memref.assume_alignment %m, 16 : memref<8xf32>
```

## memref.prefetch
A hint that an element will be read or written soon, so the processor can fetch it early.

```dil
memref.prefetch %m[%i], read, locality<3>, data : memref<8xf32>
```

## memref.extract_aligned_pointer_as_index
The address of a buffer's data, as an `index`.

```dil
%address = memref.extract_aligned_pointer_as_index %m : memref<8xf32>
```

## memref.extract_strided_metadata
Takes a view apart into its underlying buffer, offset, sizes and strides.

```dil
%base, %offset, %size, %stride = memref.extract_strided_metadata %m : memref<8xf32>
```

## memref.dma_start
Starts copying elements between two buffers in the background; the tag says when it is done.

```dil
%src = memref.alloca() : memref<64xf32>
%dst = memref.alloca() : memref<64xf32>
%tag = memref.alloca() : memref<1xi32>
memref.dma_start %src[%i], %dst[%j], %n, %tag[%i] : memref<64xf32>, memref<64xf32>, memref<1xi32>
```

## memref.dma_wait
Waits for the copy that carries the tag.

```dil
%tag = memref.alloca() : memref<1xi32>
memref.dma_wait %tag[%i], %n : memref<1xi32>
```
