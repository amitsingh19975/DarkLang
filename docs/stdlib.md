# Standard Library & Modern Language Guide

Overview of Dark's systems, concurrency, zero-color async, networking, data, and metaprogramming features. All modules compile cleanly across macOS, Linux, Windows, 32-bit targets, and `wasm32-unknown-wasi`, and run identically in the DIL VM (`--no-jit`), ORC JIT (`--jit-eager`), and AOT native (`-O3`).

---

## Language Features

### Typed Constants (`name: Type : value`)

Constants may carry an explicit type annotation that checks and folds the compile-time value against `Type`:

```dark
CODE: i32 : 45
OK: Status : Status.{ code = 200u16 }
```

### Alignment Attributes (`@align`)

Structs and fields support explicit power-of-two alignments as well as target-aware presets:

```dark
@align(.cacheline)
PaddedCounter :: struct { value: Atomic(usize) }

@align(.page)
PageBuf :: struct { data: [4096]u8 }

@align(64)
AlignedVec :: struct { lanes: [16]f32 }
```

### Compile-Time Block Builders (`FromBlock`) & Trailing Blocks

Any type implementing `std.core.literal.FromBlock` rewrites `{ ... }` blocks at compile time into hygienic Dark code (`Code.statements()`, `Code.form()`). Combined with Swift-style trailing-block binding for functions with named/default parameters, this enables declarative DSLs:

```dark
VStack(spacing = 1) {
    Panel(title = "Services", accent = .green) {
        ForEach(services) { |svc|
            Badge(svc.status, svc.name, svc.color)
        }
    }
    if showAlerts {
        Divider(title = "Recent Events", color = .magenta)
    }
}
```

See the full working TUI dashboard in [`examples/tui`](../examples/tui/README.md).

### Placeholder Currying, Function Composition (`f(g(_))`) & Omitted Type Arguments

- **Partial application & curried placeholder expressions**: `_` and `..` create closures directly at call sites and expressions (`add(_, 1)`, `clamp(lo = 0, ..)`, `xs.map(_ * 2 + 1)`).
- **Function composition via nested placeholder lifting**: when an outer call receives a curried placeholder expression and does not accept a closure at that parameter, the hole(s) lift to compose at the outer call (`f(g(_))`, `sq(inc(dbl(_)))`, `add(dbl(_), inc(_))`, `xs.map(f(g(_)))`, `xs.map(inc(_ * 3))`). Higher-order calls like `xs.map(g(_))` keep the inner closure as an argument.
- **Named & multi-trailing closures**: trailing closures may be named with `<param> = { ... }` and chained with commas (`xs.sort by = { |a, b| a > b }`, `combine(10, 20) first = { |x| x + 1 }, second = { |y| y * 2 }`).
- **Return-inferred `$T: type` omission**: compile-time type parameters that appear in the return type can be omitted when the expected return type fixes `T` (`x: i32 = unsafe { zeroed() }`, `v: Vec(i32) = xs.map(_ * 2).collect()`).

### `Send`, `Sync`, and Recursive `Vec(Self)`

- `Send` and `Sync` are structural auto-traits checked across structs, enums, slices, views (views are `Sync` and `!Send` with borrow exclusivity), and capturing closures (`fn(...)` and `some fn(...)`).
- Recursive tree/DOM/AST structs and enums containing `[]Self` or `Vec(Self)` lower natively (cyclic `memref<?xSelf>` descriptors erase their element type to `i8` in DIL while scaling indexing/slicing by `elem_ir`).

---

## Stackless Coroutines & Zero-Color Async

### `std.coro` (`yield` and `-> Coroutine(Y)`)

```dark
fib :: fn(n: usize) -> Coroutine(u64) {
    a: u64 = 0
    b: u64 = 1
    i: usize = 0
    while i < n {
        yield a
        next := a + b
        a = b
        b = next
        i += 1
    }
}
```

`Coroutine(Y)` is `~Move` and implements `Iterator`, composing directly with `for` loops and `IterRef` adapters (`map`, `filter`, `enumerate`, `take`, `sum`, `collect`).

### `std.async`

Zero-color async runtime: normal functions suspend automatically when called inside an async executor and run directly on the OS thread outside it.

- **Executors**: `async.run`, `async.runMulti`, `async.runShards` (thread-per-core sharded executors), using typed `@threadLocal` per-thread runtime/worker slots (`@inline(.never)` TLS barriers) so `std.context.Context` stays thread-safe across `std.thread.spawn` and task migration.
- **Tasks & Timers**: `async.scope`, `async.detach`, `async.yieldNow`, `async.sleep`, `async.timeout`, `async.all`, `async.tryAll`, `async.race`, `async.tryMap`.
- **Hybrid Lock-Free Offload**: `async.spawnBlocking`, reusable `async.Pool` (`Send + Sync`, backed by a shared lock-free `MpmcQueue` injector, per-worker Chase-Lev `WorkStealDeque`s with deadlock-free nested help-draining, and wait-free `MpscQueue` remote wakeups), copyable `Send + Sync` `async.PoolHandle` (`pool.handle()`), and `async.currentPool()` for external OS threads and FFI callbacks.
- **Fair Scheduling**: periodic reactor/timer/remote polling, cooperative op budget (`consumeBudget`), and bounded LIFO handoff slots.
- **OS Reactors**: `kqueue` (macOS/BSD), `epoll`/`poll` (Linux), `WSAPoll` (Windows), and `poll_oneoff` (WASI Preview 1).

---

## Concurrency & Synchronization

- **`std.thread`**: `spawn`, `JoinHandle`, `sleep`, `yieldNow`, `current`, `availableParallelism`.
- **`std.sync`**: `Atomic` (8/16/32/64/128-bit integers, `bool`, `Ptr(T)`, and nullable `Option(Ptr(T))` / `?*T`), `Mutex`, `RwLock`, `Condvar`, `OnceLock`, `Barrier`, `Latch`, `Semaphore`, `SignalTree` & RAII `SignalPermit` (`SignalWord`: native 128-bit atomic word when `hasAtomic128()` is true, with 64-bit lock-free fallback) — backed by a unified address-keyed park/wake layer that suspends coroutines inside `std.async` and uses OS futex outside it.
- **Lock-free containers (`std.sync`)**: `SpscQueue`, `MpmcQueue`, `MpscQueue`, `WorkStealDeque` (`Steal`), and `LockFreeStack` (`StackWord`: 128-bit DWCAS with 64-bit tagged-index fallback) — with consistent compile-time tuning (`$Cap` for zero-alloc inline vs. heap storage, `$Padded` for cache-line isolation vs. compact footprint) and `Copy` batch transfers.
- **`std.sync.channel`**: bounded and unbounded multi-producer / multi-consumer channels (`Sender`, `Receiver`, `channel`, `bounded`) with cooperative async integration.

---

## Core Algorithms, Iterators & Rewrite Fusion

- **`std.core.algo`**: Comprehensive C++/Rust-inspired algorithm suite integrated with `IndexedIterator`, `MutableIndexed`, and `Contiguous` (`Slice`, `FixedArray`, `Vec`, `Deque`), unified via named-parameter overloads (`find`, `count`, `sort`, `stableSort`, `nthElement`, `partialSort`, `binarySearch`, `lowerBound`, `upperBound`, `equalRange`, `partition`, `rotate`, `dedup`, `remove`, `replace`, `merge`, `setUnion`/`setIntersection`/`setDifference`, `makeHeap`/`pushHeap`/`popHeap`, `nextPermutation`, `inclusiveScan`, `exclusiveScan`, `innerProduct`, etc.) with `@fact Sorted` + `algoLaws` automatic linear-to-binary-search upgrades.
- **`std.core.iter`**: `FromIterator` and generic `.collect()` (with return-type inference), `compose(g, f)`, `MutableIndexed`/`Contiguous` traits, `iterLaws` algebraic rewrites, and reverse unsigned step ranges (`for i in 0..n:-1`).
- **Zero-allocation `Unique` buffer-donation fusion**: `Vec` and `Deque` provide `intoIter()` plus `mapInPlace`, `filterInPlace`, `filterMapInPlace`, `mapFilterInPlace`, and `takeInPlace`. When `xs` is uniquely owned (`Unique(xs)`), `hl-egraph` automatically rewrites `Vec(T).fromIter(xs.intoIter().map(f).map(g))` → `xs.mapInPlace(g(f(_)))` (and `.filter`/`.take` pipelines) into single-pass, zero-allocation in-place loops.

---

## Systems, Networking & Data

- **`std.fs`**: File and directory I/O (`readToString`, `write`, `File`, `Metadata`, `readDir`, `createDirAll`, `removeFile`, etc.) with cooperative async budgeting.
- **`std.process`**: `Command`, `Child`, pipes, non-blocking `wait` (`WNOHANG` + `spawnBlocking`), and concurrent `waitWithOutput`.
- **`std.env`**: `var`, `args`, `currentDir`, `tempDir`, `vars` across POSIX, Windows, and WASI.
- **`std.rand`**: `OsRng`, `SplitMix64`, `Xoshiro256PlusPlus`, Lemire unbiased range sampling, and Fisher-Yates shuffle.
- **`std.net`**: `Ipv4Addr`, `Ipv6Addr`, `IpAddr`, `SocketAddr`, `TcpListener`, `TcpStream`, `UdpSocket` (zero-color async-ready).
- **`std.http`**: Freestanding zero-color HTTP/1.1 client and server (`Request`, `Response`, `Status`, `Headers`, `Server`, `Client`) with keep-alive and chunked transfer encoding.
- **`std.tensor` & `std.core.tensor`**: Native N-D `memref`-backed [`Tensor`](../crates/frontend/src/stdlib/std/tensor.dk) (owning via `context.allocator`, RAII `@drop`) and [`TensorView`](../crates/frontend/src/stdlib/std/core/tensor.dk) (zero-copy `memref.view`), with `[2, 3]f32` / `[?, 4]i32` / `[?, ?, ?]f32` type sugar (`?` = `DYN` = `-1`), dynamic-only constructors (`zeros`, `filled`, `fromSlice`), `RangeIndex` slicing (`x[a..b]`, `x[a..=b]`) across `Slice`/`FixedArray`/`Vec`/`Tensor`/`TensorView`, 1D `asTensorView()` from `Slice`/`FixedArray`/`Vec`, `sliceAt`/`reshape2d`/`reshape3d`/`flatten`/`asDynView`/`toTensor`, GPU-accelerated `linalg` methods (`matmulSet`, `matmulInto`, `matvecInto`, `batchMatmulInto`, `dot`) on both `Tensor` and `TensorView`, and `Shaped + Index` iteration & GPU offload.
- **`std.json`**: Freestanding SIMD-accelerated (`NativeSimd(u8)`) JSON library:
  - `json.validate(input)` — zero-allocation SIMD RFC 8259 validator (~1.36 GB/s at `-O3`).
  - `json.Document.parse(input)` — flat SIMD Tape DOM with O(1) subtree skip pointers and zero-copy strings (~1.12 GB/s at `-O3`).
  - `json.parse(input)` / `Value.toJson()` / `Value.toJsonPretty()` — mutable DOM with SIMD bulk-copy string escaping.
  - `json.stringify(x)` / `json.stringifyAny(AnyView.of(x))` / `json.writeAny` — zero-boilerplate reflection serialization for arbitrary structs, slices, fixed arrays, tuples, and primitives.

---

## GPU Programming (`std.gpu`)

Seamless CPU ↔ GPU execution with zero extra syntax for portable code, plus explicit kernel control when needed — see [`docs/gpu.md`](gpu.md) and [`examples/gpu/`](../examples/gpu/).

- **`fn.gpu`**: GPU-only function flavour with compile-time context checking (`E362`).
- **`gpu.run { ... }`**: Seamless affine offload for normal `for` loops, `for.parallel`, `Shaped + Index` (`IndexedIterator`) 2D/3D tensors across arbitrary shapes, cross-function loop fusion, and scalar reductions via `gpu.all_reduce`.
- **`gpu.launch` / `gpu.launchAsync`**: Explicit grid/block launches with `gpu.shared`, `gpu.barrier`, `gpu.allReduce`, `gpu.subgroupReduce`, `gpu.shuffle`, and `gpu.mma`.
- **Memory, Streams & `std.async`**: Typed `gpu.Buf($T)` with `slice`, `gpu.Stream`, and `gpu.Token` (`isReady`, `waitOn`, `waitAll`) that cooperatively yield inside `std.async.run`.
- **Device Discovery**: `gpu.available()`, `gpu.deviceCount()`, `gpu.defaultDevice()`, `dev.info()` across Metal, CUDA, HIP, WebGPU, and CPU fallback.
