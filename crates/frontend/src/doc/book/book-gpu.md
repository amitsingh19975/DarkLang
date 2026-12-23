# GPU

The same language runs on the GPU: Metal, CUDA, HIP and WebGPU, with a CPU fallback. There are two ways in.

## gpu.run: ordinary loops

Loops inside `gpu.run` are offloaded. The functions they call are ordinary ones.

```dark
use std.io.{ println }
gpu :: use std.gpu

main :: fn() {
    v: Vec(f32) = [1.0, 2.0]
    gpu.run {
        for inout x in v { x = x * 2.0 }
    }
    println(f"{v[1]}")
}
```

```output
4
```

## Kernels

`fn.gpu` declares a kernel, which may ask for its thread and block, use shared memory and wait at barriers. `gpu.launch` starts `blocks` groups of `threads` each.

```dark
use std.io.{ println }
gpu :: use std.gpu

saxpy :: fn.gpu(a: f32, x: in Slice(f32), y: inout Slice(f32)) {
    i := gpu.globalId(.x)
    if i < y.len() { y[i] = a * x[i] + y[i] }
}

main :: fn() {
    x: Vec(f32) = [1.0, 2.0]
    y: Vec(f32) = [10.0, 20.0]
    n := y.len()
    ys := y[..]
    gpu.launch(blocks = 1, threads = n) { saxpy(2.0, x[..], &ys) }
    println(f"{y[1]}")
}
```

```output
24
```

A `fn.gpu` cannot be called from ordinary code.

```dark error
gpu :: use std.gpu

kernel :: fn.gpu() { i := gpu.globalId(.x) }

main :: fn() { kernel() }
```

```output
error[E362]: kernel is a fn.gpu function and can only be called inside a GPU
             context
   ├─[main.dk:5:16]
   │
 5 | main :: fn() { kernel() }
   ┆                ^^^^^^
   │
   │
   │ ╭─ Help ─────────────────────────────────────────────────────────╮
   ╰─┤ call it inside a fn.gpu function or a gpu.launch { ... } block │
     ╰────────────────────────────────────────────────────────────────╯
```

## Devices and memory

`gpu.deviceCount()`, `gpu.defaultDevice()` and `device.info()` describe the hardware. `gpu.Buf(T)` is memory on the device, filled with `upload` and read back with `download`. `gpu.launchAsync` returns a token to wait on.
