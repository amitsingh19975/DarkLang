# GPU Programming in Dark (`std.gpu`)

Dark's GPU programming model is built around **seamless CPU ↔ GPU execution**: normal functions, slices, `for` loops, `for.parallel`, and multi-dimensional `Shaped + Index` tensors run identically on CPU and automatically offload to GPU inside `gpu.run { ... }`. Explicit kernel launches (`gpu.launch`, `gpu.launchAsync`) and GPU-only helpers (`fn.gpu`) are available when you want direct control over threads, shared memory, warp/subgroup collectives, or tensor cores.

---

## 1. Two-Tier Model: Portable `fn` vs `fn.gpu`

| Function kind | Where it can be called | What it can use |
|---|---|---|
| `fn` | CPU **or** GPU (`gpu.launch`, `gpu.run`, `fn.gpu`) | Portable Dark code (arithmetic, loops, slices, `Shaped + Index` types) |
| `fn.gpu` | **Only** inside `gpu.launch`, `gpu.launchAsync`, or another `fn.gpu` | All portable code **plus** GPU intrinsics (`gpu.globalId`, `gpu.threadId`, `gpu.shared`, `gpu.barrier`, `gpu.allReduce`, `gpu.subgroupReduce`, `gpu.shuffle`, `gpu.mma`) |

Calling a `fn.gpu` function from ordinary CPU code is a compile-time error (`E362`).

```dark
gpu :: use std.gpu

// Portable helper: runs on CPU or GPU.
relu :: fn(x: f32) -> f32 = if x > 0.0 { x } else { 0.0 }

// GPU-only helper: may use thread IDs, shared memory, and collectives.
saxpyLane :: fn.gpu(a: f32, x: []f32, y: inout []f32, n: usize) {
    i := gpu.globalId(.x)
    if i < n {
        y[i] = relu(a * x[i] + y[i])
    }
}
```

---

## 2. Seamless Affine Offload (`gpu.run`)

`gpu.run { ... }` marks a region for GPU scheduling without requiring a separate GPU rewrite of your algorithms:

- **Device-agnostic `for` and `for.parallel`**: write procedural helpers once; call them directly on CPU or inside `gpu.run { ... }` for GPU execution.
- **Cross-function loop fusion**: chained procedural calls on the same domain (e.g., `scale(&xs, 3.0); addBias(&xs, 1.0)`) inline into the `gpu.run` closure and fuse into a **single** `gpu.launch`.
- **1D, 2D, and 3D loop offload**: nested `affine.for` / unit-step `scf.for` loops automatically map to 1D, 2D (`x, y`), or 3D (`x, y, z`) GPU launch grids with automatic `buffers(...)` host↔device transfer metadata and safe empty-shape (zero-trip) guards.
- **Scalar reductions**: 1D accumulation loops (`total = total + xs[i]`, product, min, max) offload via `gpu.all_reduce`.

```dark
gpu :: use std.gpu

scale :: fn(xs: inout []f32, k: f32) {
    for i in 0usize..xs.len() {
        xs[i] = xs[i] * k
    }
}

addBias :: fn(xs: inout []f32, b: f32) {
    for i in 0usize..xs.len() {
        xs[i] = xs[i] + b
    }
}

main :: fn() {
    data: [4]f32 = [1.0, 2.0, 3.0, 4.0]
    s := data.asSlice()

    // Runs on CPU:
    scale(&s, 3.0)
    addBias(&s, 1.0)

    // Same functions, automatically fused into one GPU kernel:
    gpu.run {
        scale(&s, 3.0)
        addBias(&s, 1.0)
    }
}
```

### Multi-Dimensional Tensors (`Tensor`, `TensorView`, and `Shaped + Index`)

Dark provides built-in N-D tensors backed by DIL `memref<...xT>` (`std.tensor.Tensor` — owning via `context.allocator` — and `std.core.tensor.TensorView` — non-owning `memref.view`), with comma type sugar (`[2, 3]f32`, `[?, 4]f32`, `[?, ?, ?]f32`, where `?` = `DYN` = `-1`) and dynamic-only constructors (`zeros`, `filled`, `fromSlice`).

Because `Tensor`, `TensorView`, and any user type implementing `Shaped + Index` lower `IndexedIterator` loops (`for v in t`, `for inout v in t`, `for c in t.indices()`) to affine loop nests, 2D and 3D tensors of **any static or dynamic shape** (including non-cube shapes like `[3, 1, 5]`, singletons `[1, 1, 1]`, and empty tensors `[0, 3, 4]`) offload directly to 2D / 3D `gpu.launch` grids:

```dark
gpu :: use std.gpu
use std.core.iter.{ Shaped }

main :: fn() {
    // Static 3D tensor `[2, 2, 3]f32` (0 dynamic dim args):
    t1: [2, 2, 3]f32 = ([2, 2, 3]f32).filled(1.0)
    gpu.run {
        for inout v in t1 {
            v = v * 2.0 + 1.0
        }
    }

    // Fully dynamic 3D tensor `[?, ?, ?]f32` (3 dynamic dim args):
    t2: [?, ?, ?]f32 = ([?, ?, ?]f32).filled(2.0, 3, 1, 5)
    gpu.run {
        for [i, j, k] in t2.indices() {
            t2[i, j, k] = t2[i, j, k] * 3.0
        }
    }

    // Zero-copy slicing (`RangeIndex`), 1D views from Array/Slice/Vec, and TensorView linalg:
    topA := mA[0usize..64usize]        // TensorView(f32, [-1, 64])
    topC := mC[0usize..64usize]        // TensorView(f32, [-1, 64])
    topA.matmulSet(mB.asView(), &topC) // GPU-accelerated Metal 4 MPP on sliced sub-matrices
    row0 := mA.sliceAt(0usize)         // 1D TensorView(f32, [64])
    v1d := vec.asTensorView()          // 1D TensorView(f32, [-1]) from Vec / FixedArray / Slice
    d := row0.dot(v1d)
}
```

---

## 3. Explicit Kernels (`gpu.launch`) & Collectives

Use `gpu.launch` when you need explicit block/thread geometry, shared memory, barriers, or warp/subgroup primitives:

```dark
gpu :: use std.gpu

reverseBlock :: fn(xs: inout []i32) {
    n := xs.len()
    gpu.launch(blocks = 1, threads = n) {
        tid := gpu.threadId(.x)
        smem := gpu.shared(i32, 256)
        smem[tid] = xs[tid]
        gpu.barrier()
        xs[tid] = smem[n - 1 - tid]
    }
}
```

Available `fn.gpu` intrinsics in `std.gpu`:

- **Thread coordinates**: `gpu.threadId(dim)`, `gpu.blockId(dim)`, `gpu.blockDim(dim)`, `gpu.gridDim(dim)`, `gpu.globalId(dim)` (`dim: gpu.Dim` = `.x | .y | .z`).
- **Shared memory & sync**: `gpu.shared($T, count)`, `gpu.barrier()`.
- **Reductions & shuffles**:
  - `gpu.allReduce(val, op)` — block-wide reduction (`gpu.ReduceOp`: `.add`, `.mul`, `.min`, `.max`, `.bitAnd`, `.bitOr`, `.bitXor`).
  - `gpu.subgroupReduce(val, width, op)` — subgroup/warp reduction.
  - `gpu.shuffle(val, offset, width, mode)` — lane-to-lane exchange (`gpu.ShuffleMode`: `.idx`, `.up`, `.down`, `.xor`).
- **Matrix multiply-accumulate**: `gpu.mma(a, b, c, m, n, k, useTensorCores = false)`.

---

## 4. Device Memory, Streams, and `std.async` Integration

### `gpu.Buf($T)` and Sub-Views

`gpu.Buf($T)` manages a typed device buffer (backed by `Option(Ptr(T))` with automatic RAII `Drop` deallocation) and supports zero-copy sub-views via `slice(start, count)`:

```dark
dev := gpu.defaultDevice()
buf := dev.upload(hostSlice)      // allocate + copy host -> device
sub := buf.slice(2, 4)            // non-owning sub-view [2..6]
out := dev.download(&buf)         // copy device -> host Vec(T)
```

### Async Launches (`gpu.launchAsync`, `gpu.Stream`, `gpu.Token`)

`gpu.launchAsync` submits a kernel on a `gpu.Stream` and returns a `gpu.Token`:

- `tok.isReady()` — non-blocking completion query.
- `gpu.waitOn(tok)` / `gpu.waitAll(toks)` — waits for completion. When called **inside `std.async.run { ... }`**, `waitOn` cooperatively yields (`async.yieldNow()`) while `!tok.isReady()` so other coroutines/tasks make progress concurrently; outside an async runtime, it waits synchronously.

```dark
async :: use std.async
gpu :: use std.gpu

async.run {
    s1 := gpu.Stream.new()
    s2 := gpu.Stream.new()
    t1 := gpu.launchAsync(blocks = 1, threads = 4, stream = s1) { ... }
    t2 := gpu.launchAsync(blocks = 1, threads = 4, stream = s2) { ... }
    toks: [2]gpu.Token = [t1, t2]
    gpu.waitAll(toks.asSlice())
}
```

---

## 5. Device Discovery & Backends

Query available GPUs and their capabilities at runtime without hardcoding a backend:

```dark
gpu :: use std.gpu

if gpu.available() {
    for i in 0usize..gpu.deviceCount() {
        dev := gpu.device(i).unwrap()
        info := dev.info()
        // info.name, info.backend (.metal/.cuda/.hip/.webgpu/.cpu),
        // info.kind (.integrated/.discrete/.virtual/.cpu),
        // info.memoryBytes, info.computeUnits, info.maxThreadsPerBlock,
        // info.subgroupSize, info.sharedMemoryBytes,
        // info.hasF16, info.hasF64, info.hasTensorCores, info.unifiedMemory
    }
}
```

Backends are selected automatically at launch time (Metal on macOS, CUDA/HIP via native PTX/AMDGCN drivers, WebGPU via `wgpu`, with transparent CPU fallback). For DIL-level GPU dialect and backend lowering details, see [`crates/dil/src/doc/gpu.md`](../crates/dil/src/doc/gpu.md).

---

## 6. Runnable Examples

All examples live under [`examples/gpu/`](../examples/gpu/) and can be run directly with `dark`:

- [`examples/gpu/device_info.dk`](../examples/gpu/device_info.dk) — device discovery and capability inspection.
- [`examples/gpu/saxpy_and_shared.dk`](../examples/gpu/saxpy_and_shared.dk) — `fn.gpu`, `gpu.launch`, shared memory, `gpu.barrier`, `allReduce`, `subgroupReduce`, `shuffle`.
- [`examples/gpu/affine_and_3d_tensor.dk`](../examples/gpu/affine_and_3d_tensor.dk) — `gpu.run` loop fusion, 3D nested loops, `Shaped + Index` (`IndexedIterator`) tensors across shapes, and `gpu.all_reduce` scalar reductions.
- [`examples/gpu/tensor_nd.dk`](../examples/gpu/tensor_nd.dk) — built-in `Tensor` (`[2, 3]f32`, `[?, 4]i32`, `[?, ?, ?]f32`), `TensorView` (`memref.view`), dynamic-only constructors, and `gpu.run` offload.
- [`examples/gpu/slicing_and_views.dk`](../examples/gpu/slicing_and_views.dk) — range slicing (`..`, `..=`) on `FixedArray`, `Slice`, `Vec`, `Tensor`, and `TensorView`, 1D `asTensorView()`, `sliceAt`/`reshape2d`/`flatten`/`asDynView`/`toTensor`, and `TensorView` linear algebra (`matmulSet`, `matvecInto`, `dot`).
- [`examples/gpu/async_streams.dk`](../examples/gpu/async_streams.dk) — multi-stream `gpu.launchAsync` with `gpu.Token`, `gpu.waitAll`, and `std.async.run`.

---

## AOT Compilation & Native GPU Dispatch

Standalone native executables compiled with `dark <file.dk> -o <exe>` run GPU code natively without requiring LLVM to emit Apple AIR:

1. **Compile-time kernel lowering (`gpu-to-runtime`)**:
   - Runs right after `shaped-schedule` so both explicit `gpu.launch` blocks and auto-offloaded `gpu.run` loops are lowered to calls against `std.gpu.rt` (`@compiler(Gpu.rt.*)`).
   - Embeds compiled GPU shader payloads as read-only globals inside each launch's `KernelArtifact`:
     - **Apple Metal**: Metal Shading Language (`@__dark_gpu_msl_*`), or precompiled binary `.metallib` (`@__dark_gpu_metallib_*`, `mslIsBinary = true`) when `DARK_GPU_METALLIB=1` is set on macOS with Xcode's `xcrun metal` / `xcrun metallib`.
     - **NVIDIA / AMD / WebGPU**: PTX (`@__dark_gpu_ptx_*`), AMDGCN (`@__dark_gpu_gcn_*`), and WGSL (`@__dark_gpu_wgsl_*`) emitted at AOT time (PTX enabled automatically on non-macOS hosts, or controlled via `DARK_GPU_AOT_TARGETS=ptx|gcn|wgsl|all`).
   - Outlines a host CPU fallback function (`@__dark_gpu_cpu_k*`) so binaries still execute cleanly when no hardware GPU is available.
2. **Runtime dispatch (`std.gpu.rt`)**:
   - **macOS (Apple Metal)**: links `Metal.framework` and `libobjc` via `@library("framework:Metal")` and `@library("objc")` and dispatches via `Ptr.cast(@contextless fn.thin(...))`.
     - Lazily caches `MTLDevice`, default `MTLCommandQueue`, and a 64-entry `artifact.id -> MTLComputePipelineState` table.
     - Allocates `gpu.Buf` (`gpu.alloc`) with 16 KB page alignment on Apple Silicon so Metal binds it zero-copy via `newBufferWithBytesNoCopy` (skipping both copy-in and copy-out).
     - Maps `gpu.createStream()` / `gpu.destroyStream()` to real `MTLCommandQueue`s and `gpu.launchAsync` / `gpu.isReady` / `gpu.waitOn` to non-blocking `MTLCommandBuffer` tokens.
   - **Linux / Windows (NVIDIA CUDA & AMD ROCm HIP)**: loads `libcuda.so.1` / `nvcuda.dll` (falling back to `libamdhip64.so` / `amdhip64.dll` for AMD GPUs, then CPU fallback if no GPU driver is present), caches the device context and a 64-entry `artifact.id -> function` table, dispatches embedded `@__dark_gpu_ptx_*` / `@__dark_gpu_gcn_*` kernels via `cuLaunchKernel` / `hipModuleLaunchKernel`, and supports `gpu.deviceCount` / `gpu.devices` / `gpu.createStream` / `gpu.destroyStream`.

### Querying GPU Scalar Support (`#if gpu.supports(T)`)

Use `gpu.supports(T)` (shorthand for `gpu.target().supports(T)`), `gpu.Backend.supports(T)`, or runtime `dev.info().supports(T)` to write portable kernels across backends without triggering `E363` (`GpuUnsupportedType`):

```dark
gpu :: use std.gpu

accumulate :: fn.gpu(xs: inout []f32) {
    i := gpu.globalId(.x)
    if i < xs.len() {
        #if gpu.supports(f64) {
            xs[i] = (xs[i].to(f64) * 3.0).to(f32)
        } else {
            xs[i] = xs[i] * 3.0
        }
    }
}
```

