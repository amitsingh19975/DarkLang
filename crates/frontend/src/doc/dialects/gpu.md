```dil setup
func.func @example(%bytes: index, %p: !llvm.ptr, %q: !llvm.ptr, %v: f32, %w: index, %gx: index, %gy: index, %gz: index, %bx: index, %by: index, %bz: index)
```

## gpu.launch
Runs its body once for each thread of each block: a kernel.

```dil
gpu.launch blocks(%gx, %gy, %gz) threads(%bx, %by, %bz) {
  %t = gpu.thread_id {dim = "x"}
}
```

## gpu.terminator
Ends the body of a `gpu.launch`; added for you.

```dil
gpu.launch blocks(%gx, %gy, %gz) threads(%bx, %by, %bz) {
  gpu.terminator
}
```

## gpu.thread_id
The place of the thread in its block, along x, y or z.

```dil
gpu.launch blocks(%gx, %gy, %gz) threads(%bx, %by, %bz) {
  %t = gpu.thread_id {dim = "x"}
}
```

## gpu.block_id
The place of the block in the grid.

```dil
gpu.launch blocks(%gx, %gy, %gz) threads(%bx, %by, %bz) {
  %b = gpu.block_id {dim = "y"}
}
```

## gpu.block_dim
The size of a block.

```dil
gpu.launch blocks(%gx, %gy, %gz) threads(%bx, %by, %bz) {
  %n = gpu.block_dim {dim = "x"}
}
```

## gpu.grid_dim
The size of the grid.

```dil
gpu.launch blocks(%gx, %gy, %gz) threads(%bx, %by, %bz) {
  %g = gpu.grid_dim {dim = "z"}
}
```

## gpu.global_id
`block_id * block_dim + thread_id`.

```dil
gpu.launch blocks(%gx, %gy, %gz) threads(%bx, %by, %bz) {
  %i = gpu.global_id {dim = "x"}
}
```

## gpu.shared
Memory shared by the threads of a block, zeroed.

```dil
gpu.launch blocks(%gx, %gy, %gz) threads(%bx, %by, %bz) {
  %s = gpu.shared %bytes
}
```

## gpu.barrier
Every thread of the block waits here until all have arrived.

```dil
gpu.launch blocks(%gx, %gy, %gz) threads(%bx, %by, %bz) {
  gpu.barrier
}
```

## gpu.all_reduce
Combines the value of every thread of the block.

```dil
gpu.launch blocks(%gx, %gy, %gz) threads(%bx, %by, %bz) {
  %s = gpu.all_reduce %v {op = "add"} : f32
}
```

## gpu.subgroup_reduce
The same over groups of threads of the given width.

```dil
gpu.launch blocks(%gx, %gy, %gz) threads(%bx, %by, %bz) {
  %s = gpu.subgroup_reduce %v, %w {op = "add"} : f32
}
```

## gpu.shuffle
Reads the value held by another thread.

```dil
gpu.launch blocks(%gx, %gy, %gz) threads(%bx, %by, %bz) {
  %s = gpu.shuffle %v, %w, %w {mode = "xor"} : f32
}
```

## gpu.mma
Matrix multiply-accumulate on tiles, `C += A * B`, done by the threads of the block.

```dil
gpu.launch blocks(%gx, %gy, %gz) threads(%bx, %by, %bz) {
  gpu.mma %p, %q, %p {m = 16, n = 16, k = 16}
}
```

## gpu.alloc
Memory on the device, outside a launch.

```dil
%d = gpu.alloc %bytes
```

## gpu.dealloc
Frees device memory.

```dil
%d = gpu.alloc %bytes
gpu.dealloc %d
```

## gpu.memcpy
Copies between host and device memory.

```dil
gpu.memcpy %p, %q, %bytes
```

## gpu.wait
Waits until the launched work is done.

```dil
gpu.wait
```

## gpu.create_stream
A queue the launches put on it run in order.

## gpu.destroy_stream
Destroys a stream.

## gpu.wait_on
Waits for one stream.

## gpu.is_ready
Has the stream finished?

## gpu.device_count
How many GPUs there are.

## gpu.device_name
The name of a GPU.

## gpu.device_prop
A property of a GPU.
