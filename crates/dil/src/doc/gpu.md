# GPU kernels

`gpu.launch` runs its body once for each thread of a grid of blocks. Which device runs it is decided when the
kernel is launched, not when the module is compiled. This document is the design; the first part is built.

```text
gpu.launch blocks(%gx, %gy, %gz) threads(%bx, %by, %bz) {
  %i = gpu.global_id {dim = "x"}
  target.if {gpu = "nvidia"} {
    asm.block ptx ins(f32 $a = %x) outs(f32 $r) { … }
  } else {
    …                                                   the portable body
  }
}
```

## Built: the dialect and the CPU

| op | meaning |
|---|---|
| `gpu.launch [device("nvidia")] blocks(x,y,z) threads(x,y,z) [buffers(%a[%bytes_a], …)] { … }` | the body runs for every thread of every block; sizes are `index`; `buffers` lists the `!llvm.ptr`s the kernel uses with their sizes in bytes, for a device with memory of its own |
| `gpu.thread_id`, `gpu.block_id`, `gpu.block_dim`, `gpu.grid_dim`, `gpu.global_id` `{dim = "x"\|"y"\|"z"}` | where the thread is; `index`, pure |
| `%p = gpu.shared %bytes` | room the threads of a block share: a `!llvm.ptr`, zeroed, the same address for each thread of the block, a different piece for each block and each `gpu.shared` op; gone when the block ends |
| `%r = gpu.all_reduce %v {op = "add"} : T` | every thread of the block gets the combination of the `%v` of all (`add`, `mul`, `min`, `max`, `and`, `or`, `xor`), combined in thread order; a barrier (every thread must reach it) |
| `%r = gpu.shuffle %v, %offset, %width {mode = "xor"} : T` | the `%v` of another thread, threads taken in groups of `%width` (`idx`, `up`, `down`, `xor`); a thread whose source is outside its group keeps its own; a barrier. On a GPU the width is a constant power of two (up to 32 on NVIDIA/AMD, and no wider than the device's subgroups on WebGPU), the value 32 bits, and `idx` offsets below the width |
| `%p = gpu.alloc %bytes`, `gpu.dealloc %p`, `gpu.memcpy %dst, %src, %bytes`, `gpu.wait` | outside a launch: zeroed memory for `buffers` (the host's heap, so the leak report and `--check-memory` see it), its free, a copy, and the end of the launches (each launch is synchronous: `gpu.wait` has nothing to wait for) |
| `%r = gpu.subgroup_reduce %v, %width {op = "add"} : T` | `all_reduce` over groups of `%width` threads (a constant power of two): each thread gets the combination of its group's values, combined as a tree of pairs (`i` with `i xor 1`, then `xor 2`, …; the lower thread's value first) so a float sum is the same on every thread and device; a barrier |
| `gpu.mma %a, %b, %c {m, n, k}` | the threads of the block do `C += A·B` on row-major `f32` tiles in memory (`%a` `m×k`, `%b` `k×n`, `%c` `m×n`; global or shared), each term fused in order of `k`; a barrier before and after. The threads' own loops by default. `{units = "tensor"}` asks for a chip's matrix units: NVIDIA's (`sm_80`+, a 16×8×8 tile, a block of one warp: `mma.sync.m16n8k8` with tf32 inputs, so a *reduced-precision* product, not the fused-`f32` one), AMD's (CDNA chips: gfx908, gfx90a, gfx94x; `v_mfma_f32_16x16x4f32` on tiles of multiples of 16×16×4, at most 64 steps, a block of one 64-lane wave; full `f32`), and Metal's (`simdgroup_float8x8`, any tile of multiples of 8 by a block of one simdgroup); the CPU ignores it; WebGPU uses cooperative matrices (`wgpu_cooperative_matrix`, an experimental wgpu feature: Metal's simdgroup matrices, Vulkan's cooperative matrices) for an 8×8×8 tile by a block of one 32-thread subgroup: the tiles are copied through workgroup memory, so global and shared memory both work. (It assumes subgroups of 32 lanes, as Apple's and NVIDIA's are; wgpu does not report the real size.) Verified on Metal; where it cannot be had (other vendor, older chip, other shape) the native compile is an error, and the launch goes on to the next device |
| `%t = gpu.launch … -> i64 { … }`, `gpu.wait_on %t, …`, `%r = gpu.is_ready %t : i1` | an asynchronous launch gives a token; `gpu.is_ready` polls whether `%t` has completed without blocking (used by `std.gpu.waitOn` to cooperatively yield inside `std.async`), and `gpu.wait_on` waits for completion |
| `%n = gpu.device_count : index`, `%v = gpu.device_prop %idx, %prop : i64`, `%len = gpu.device_name %idx, %buf, %cap : index` | runtime device discovery and capability queries (backend, kind, memory, compute units, max threads/block, subgroup size, shared memory, f16/f64/tensor-core/unified-memory flags, and UTF-8 device name) across installed `vm::gpu::Device` backends |
| `%s = gpu.create_stream : i64`, `gpu.destroy_stream %s : i64`, `gpu.launch … stream(%s)` | a stream to put launches on; launches are in order whatever it is (see Status) |
| `gpu.barrier` | every thread of the block reaches it before any goes on |
| `gpu.terminator` | ends the body (conversion adds it) |

Blocks share nothing but memory and run in no order. The threads of a block run together, so a barrier can wait
for all of them. On the CPU (`vm/gpu.rs`) blocks run on rayon's threads; threads of a block run one after the
other unless the body has a `gpu.barrier`, and then they are OS threads and the blocks run one at a time. A
thread that fails wakes the others waiting at the barrier; a thread that returns leaves the group.

### Built: choosing the device

`target-eval` leaves `target.if` inside a launch body (`passes::target_eval::inside_launch`). The VM meets it
while the kernel runs and answers it against the device the launch chose (`vm::gpu::choose`): the first arm that
holds is run as a region of its own (what it defines is not visible outside it; it works through memory). The
device is the launch's `target` attribute (a triple, or `native`) or the `DIL_GPU` variable, else the first
present device; an explicit target no device is gives an error that lists the ones there are. The only device
today is the CPU (the host's target), so a `gpu = "nvidia"` arm never holds yet. `--gpu <triple>` on the tool sets it (`DIL_GPU`). Not built: a chip-aware probe of real devices. The verifier (`E199`, `E200`) checks the `dim`, `op` and `mode` attributes.

### Built: WebGPU (`crates/webgpu`)

`dark_lang_webgpu::install(&vm)` adds a device (`vm::gpu::Device`) that asks `wgpu` for an adapter the first time a kernel is
launched (software adapters are not taken: the CPU path beats them). Its target is `air64-apple-macosx` on Metal and
`spirv64-unknown-vulkan1.3` otherwise (DX12 shares the second for now); a launch can name either, and the tool installs the device for
every run. The body becomes WGSL (`webgpu::wgsl`): `i32`, `index` (as `u32`), `f32`, `i1`; `arith`, float `math`, `gpu.*`
(`gpu.shared` is `var<workgroup>`, its size a constant, `gpu.barrier` is `workgroupBarrier()`), `llvm.getelementptr`/`llvm.load`/`llvm.store` of 4-byte values,
and `target.if` (answered against the device); `cf.br` / `cf.cond_br` too, so loops and branches (`scf` lowers to them): more than one block becomes a `loop` over a `switch` on the block to run, every value a `var`, block arguments assigned before each jump. A `gpu.barrier` in such a body fails WGSL's uniformity check, so that kernel is not taken (it runs on the CPU). Each `buffers` entry the body uses is a storage buffer of
`u32` words, copied in before and back after (only the ones the body stores to come back); scalars the function made before
the launch come in a `params` buffer. Pipelines are cached by their WGSL. What the device cannot say (an `i64`, a loop, a size past the
device's limits, a shader that fails validation) is `Ok(false)`: the launch goes on to the next device and finally the CPU, unless a target was
named. Division by zero, shifts past the width and float edge cases follow WGSL, not the VM (no trap).

### Built: native text (`crates/gpu-native`)

`dark_lang_gpu_native::compile(&kernel, &target)` writes LLVM IR from the body and has LLVM's NVPTX or AMDGPU backend emit PTX or AMD GCN
assembly (`Compiled { arch, args, llvm, assembly }`; `args` says which kernel parameter is which `buffers` entry or captured scalar, for the
launch). The device is the one the body's `asm.block` names (`ptx`, `amdgcn`; two device architectures, or one that disagrees with the
target, is an error), else the target's. The chip is the target's cpu (`sm_90`, `gfx942`; defaults `sm_70`, `gfx90a`). Supported: integers
to 64 bits, `index` (`i64`), `f16`/`bf16`/`f32`/`f64`, `arith`, float `math` (LLVM intrinsics), `cf` blocks (block arguments are phis),
`llvm.getelementptr`/`load`/`store`, `gpu.*` (ids are the hardware registers; sizes are the launch's constants; `gpu.shared` is an `addrspace(3)`
global; `gpu.barrier` is `bar.sync` / `s_barrier`), `target.if` (answered for the device) and `asm.block` as inline assembly with the
constraints the host path gives (PTX classes `b32/u32/s32` → `r`, 64 → `l`, 16 → `h`, `f32` → `f`, `f64` → `d`; AMD `vgpr*` → `v`,
`sgpr*` → `s`). Calls, `llvm.alloca` and anything else are errors. Tested as text with a recording device (no hardware needed). Atomics are `atomicrmw` and `cmpxchg` (`addi`, `andi`, `ori`, `assign`, `maxs/u`, `mins/u`, `addf`, `maximumf`, `minimumf`). `gpu.shuffle` is `shfl.sync` (NVIDIA) and `ds.bpermute` (AMD). `gpu.subgroup_reduce` is the butterfly of `shfl.sync`/`ds.bpermute`. `gpu.mma` is loops of blocks of its own (the label a phi names for the edge out of a block is resolved after all blocks are written). `gpu.mma {units = "tensor"}` is `mma.sync` (see above; not run on a tensor core). The module is verified before the backend runs, so invalid IR is an error, not a crash. `gpu.all_reduce` is shared memory, a barrier and an unrolled combine (up to 64 threads). `Compiled::written` says which buffers the body stores to (a store through a pointer of unknown origin counts as all). Not built: a native `!llvm.ptr` for 128-bit values, optimization levels.

### Built, not run: the drivers (`gpu_native::driver`)

`driver::install(&vm)` adds `Cuda` and `Hip`, each `dlopen`ing its library (`libcuda`, `libamdhip64`) the first time a kernel is launched. A machine
without the driver has no such device, and the launch moves on. **CUDA**: `cuInit`, device 0's compute capability gives the target
(`nvptx64-nvidia-cuda:sm_XY`), the PTX is loaded with `cuModuleLoadData` (the driver assembles it; modules are cached by kernel), buffers go to
`cuMemAlloc`ed memory and back, `cuLaunchKernel`, `cuCtxSynchronize`. **HIP**: the same calls under HIP's names; the chip comes from
`DARK_AMD_ARCH` (default `gfx90a`: HIP's way to ask is a struct that changes with the version), and the AMD object file is linked to a code
object with `ld.lld` (on `PATH` or `DARK_LLD`). A kernel the backend cannot compile, one for the other vendor, or an argument type the launch has
no bytes for (`f16`, odd integer widths) is not taken. **None of this has run: this Mac has neither GPU.** It follows the documented APIs, builds,
and is checked to find no device; the first real run on hardware will likely need fixes.

### Built: Metal itself (`crates/gpu-metal`)

LLVM has no backend for Apple's GPUs (AIR is undocumented), so this device writes **Metal Shading Language** and lets the Metal compiler make the library
(`newLibraryWithSource`: what `xcrun metal` writes as a `.metallib`, made in memory, one pipeline for each distinct kernel). Its target is
`air64-apple-macosx`, the same as the WebGPU device's on a Mac: the tool installs it first, so a kernel it takes never reaches WebGPU, and one it does not
take (`Ok(false)`) goes on to WebGPU and then the CPU; `DARK_GPU_DEBUG=1` says why a device passed. What it takes that WGSL cannot say: 64-bit integers, `f16` and
`bf16` natively, a barrier inside a loop, the real 32-lane simdgroup for `gpu.shuffle` and `gpu.subgroup_reduce`, all-reduce over any block size, and
`gpu.mma {units = "tensor"}` as `simdgroup_float8x8` tiles for any tile of multiples of 8 by a block of one simdgroup (verified on this Mac). Control flow
is the same switch machine as WGSL. Pointers are `device` or `threadgroup` byte pointers with the space known where they are made (so a pointer cannot be a
block argument); buffers are `device uchar*` arguments copied in and (only the written ones) out; scalars come in one `constant` buffer. No `f64` (Metal has
none), no inline assembly, 32-bit atomics only (no float atomics).

### Built: `legalize-gpu-vectors`

Vectors in a kernel are cut to the width a device has by a pass (`passes/legalize_gpu_vectors.rs`, registered by name; `LegalizeGpuVectorsPass { max_lanes }`,
4 by default: WGSL's `vec4`). Inside each `gpu.launch` a vector of more lanes than that stands for a list of pieces (`max_lanes` lanes each, the last with
what is left), and what reads or makes it is rewritten piece by piece: lane-wise `arith.*` / `math.*` / `vector.fma` / `vector.splat`, `vector.extractelement`
and `insertelement` at a constant position, `vector.reduction` (the pieces' reductions combined in order with the `arith` op of the kind: a float sum is summed
piece by piece, not lane by lane), `llvm.load` and `llvm.store` (a load or store of each piece, the address moved on by the lanes before it), and block
arguments (a vector carried around a loop is carried in pieces). Anything else on a wide vector, or a wide vector made outside the kernel, is `E201`, found
before anything is changed. Vectors of no more than `max_lanes`, and everything outside a launch, are left alone. The pass is not in a default pipeline: each device
emitter runs it itself, on a copy of the module (`vm::gpu::legalize_vectors`), for the lanes its device has, and emits the copy.

### Built: vectors on the devices

The three emitters take vector types. **Metal**: `float4`, `half4`, `int4`, … of 2 to 4 lanes (wider ones are cut to 4; no `i64` or `bf16` vectors); lane-wise
ops are the C operators, a compare gives `bool4` and `select` picks lane by lane, loads and stores go through the `packed_` types (no alignment beyond a lane's,
so a vector may be anywhere in a buffer). **WGSL**: `vec2` to `vec4` of `i32`, `u32`, `f32`, `bool` (cut to 4); a vector is loaded and stored lane by lane from the `u32`
words (so lanes are 4 bytes). **Native**: LLVM's `<n x elem>` of any lane count up to 16 (wider ones are cut to 16), loaded and stored with the alignment of a lane
(a `!llvm.ptr` is a byte address: the backend therefore loads lane by lane unless something promises more). All three: `vector.splat`/`broadcast` of a scalar, `fma`,
`extractelement`, `insertelement`, `reduction` (the lanes taken out and combined in order), and lane-wise `arith` and `math`. Also on all three: dense vector constants (a wide one is cut with its data by the legalizer), `vector.shuffle` of vectors of one length (not for wide ones), `shape_cast` that changes nothing,
`bitcast`, and `create_mask`. `{alignment = N}` on an `llvm.load` or `llvm.store` promises the address is aligned: native then loads a vector whole (`ld.global.v4`, `dwordx4`), and Metal as a `float4` instead of a `packed_float4`.

## Devices

Three ways to run a launch, tried in this order:

1. **native**: NVIDIA (PTX, through the CUDA driver) or AMD (GCN code object, through HIP);
2. **webgpu**: `wgpu` (Metal, Vulkan, DX12), the kernel written as WGSL;
3. **cpu**: the VM, as built.

A device is *present* when its driver loads and it reports a device. Probing happens once per VM, lazily, the
first time a kernel is launched; nothing is loaded by a program without kernels.

### Choosing

`target.if` inside a launch body is **not** evaluated by `target-eval` (that pass answers against the module's
target, the host, and a `gpu = "nvidia"` arm could never hold there). It stays until launch. Then, for each
candidate device in the order above:

1. the device is present;
2. the `target.if` chains of the body are answered against the **device's target** (its triple and chip): `arch` is `nvptx64`, `amdgcn`, `spirv64`,
   `air64` or the host's for the CPU; `gpu`, `cpu` (`sm_90`, `gfx942`), `compute_capability`, `gpu_feature` read the chip. In a chain the first arm that holds is taken, as everywhere else; the others are erased;
3. what is left compiles for the device (every op has a form there, see below).

The first candidate for which all three hold runs the kernel. The result is cached by (kernel, device), so a
launch in a loop chooses once.

Consequences that fall out of the rules rather than being special cases:

* a `ptx` arm holds only on an NVIDIA device, so a kernel with device assembly runs natively or not at all; it
  has no CPU form, and the launch fails with a diagnostic that names the arm and the devices it looked at when
  none holds;
* a body with no `target.if` runs on the first present device that can compile it;
* a kernel the WebGPU emitter cannot express (`i64`, `f64`, a raw pointer, a call) is skipped by WebGPU and
  falls to the CPU.

### Choosing explicitly: a target triple

A device is a target, named by a triple like any other (`nvptx64-nvidia-cuda:sm_90`, `amdgcn-amd-amdhsa:gfx942`,
`spirv64-unknown-vulkan1.3`, `air64-apple-macosx`; the part after `:` is the chip, as in `dark-lang-features`).
There is no separate device vocabulary: the same triple answers the `target.if` queries and says where to run.

* **Present devices are targets.** Probing a driver gives each device's triple and chip (`sm_90` from the
  compute capability, `gfx942` from the agent, the adapter's backend and vendor for WebGPU).
* **The route comes from the triple's architecture:** `nvptx*` and `amdgcn` are native (PTX, GCN code object);
  `spirv*` and `air*` are WebGPU (the Vulkan and Metal backends of `wgpu`); the host's own triple is the CPU.
* **Explicit:** a `target` attribute on the launch, `gpu.launch … attributes {target = "nvptx64-nvidia-cuda:sm_90"}`,
  names the target. Only a present device that matches runs it (a triple without a chip matches any chip), and
  there is no fallback: if none is present, no arm holds on it, or the kernel does not compile for it, the launch
  fails. For a whole run the same triple comes from `--gpu <triple>` on the tool or `DIL_GPU`; the attribute
  overrides them. The host triple (`--gpu aarch64-apple-macosx`) is how a test runs the CPU reference.
* **Automatic** (no triple anywhere): the candidates in the order above.

In automatic mode a matching arm that does not compile is not final: the next device is tried. (An error would
hide a working portable path behind a device that cannot take the arm.) Explicit mode never moves on.

## Compiling for a device

The body is **outlined** into a `gpu.module` with a kernel function: the values the body uses from outside
become kernel arguments (scalars by value, buffers as device buffers). Nothing in a kernel may call the host:
`func.call` of a function without a device form, an `!llvm.ptr` into host memory, `cf.panic` are errors for a device, and
the CPU takes them as it does now.

**Native.** The kernel lowers to the `llvm` dialect, with `asm.block` as `llvm.inline_asm` (as the JIT does
for the host), and LLVM's NVPTX or AMDGPU backend (the local LLVM has both) writes PTX or a code object. All
device assembly in one kernel must be of one architecture. Launch is `cuLaunchKernel` / `hipModuleLaunchKernel`
through `dlopen`ed `libcuda` / `libamdhip64`.

**WebGPU.** The body becomes a WGSL compute shader: `workgroup_size` from the block sizes (they must be
constants), ids from the builtins, `gpu.barrier` is `workgroupBarrier()`, shared memory `var<workgroup>`.
WGSL has 32-bit integers and floats (`f16` by extension), no 64-bit scalars, no pointers into storage, so a
body that needs them is not expressible and is skipped.

**CPU.** As built. A device-only arm cannot run here.

## Memory

A kernel's buffers are `memref`s the launch captures. Native and WebGPU kernels need them on the device:

* a captured buffer is copied to the device before the launch and the ones the kernel writes are copied back
  after it (the launch is synchronous: the call returns when the kernel has finished);
* which are written is found from the body (`memref.store`, `llvm.store`, `memref.copy` into them); a buffer
  with the `{mut}` or `{out}` ownership mode says so itself;
* zero-copy and asynchronous launches (`gpu.wait`, streams) come later, with `gpu.alloc`.

On the CPU a buffer is the host's memory and nothing is copied.

## Status

Everything in this document is built, except what is listed here as not done. **Run on this machine (an Apple GPU): the CPU path, WebGPU and Metal.** **Checked as
text or against a fake driver, never on the hardware: NVIDIA (PTX, `mma.sync`), AMD (GCN, MFMA) and the CUDA and HIP drivers.** Expect fixes on the first
real run there.

**Not done, and why**

* **Real asynchrony.** A launch finishes before it returns; tokens (`-> i64`) and streams (`gpu.create_stream`, `stream(%s)`) name an order that is already
  kept. Running a kernel after the caller has gone on would let it outlive the caller's stack memory (`llvm.alloca` buffers), and the GPU devices copy buffers
  on every launch, so there is nothing to overlap.
* **`f64`.** Metal and WGSL have no double; native kernels have it.
* **Inline assembly on Metal and WebGPU.** Neither has any (AIR is undocumented; WGSL has none). Device assembly is `asm.block ptx` and `asm.block amdgcn`.
* **Apple's matrix units beyond `simdgroup_float8x8`** and NVIDIA's/AMD's in other shapes or types than the ones above (`gpu.mma` is loops everywhere else).
* **`memref` in kernels.** A kernel reads and writes `!llvm.ptr`s the launch lists in `buffers(…)`; a front end that has a `memref` gets its address with `memref.extract_aligned_pointer_as_index`.
* **Vectors of more than one dimension**, and the ops that need them (`vector.transpose`, `outerproduct`, `contract`); scalable vectors; `vector.transfer_*`.
* **DX12** has no triple of its own in the `features` crate: its adapters report the Vulkan one.
* **`gpu.shuffle` over a group wider than 32 lanes** on NVIDIA/AMD, and `gpu.all_reduce` over more than 64 threads on NVIDIA/AMD/WebGPU (it is unrolled; Metal's is a loop).
* **A check of what a device body may hold before launch.** A kernel a device cannot take is found when it is launched (`Ok(false)`, and `DARK_GPU_DEBUG=1` says why).

## Build order

1. **built:** the `target` attribute (a triple) and device selection with the CPU as the only device; `target.if` kept in launch
   bodies and answered at launch.
2. **built:** `gpu.shared`, so barriers have something to protect (a `!llvm.ptr`; on WebGPU it becomes `var<workgroup>`, which needs a size known at compile time).
3. **built (kernels without a loop or branch):** WebGPU: WGSL emitter, `wgpu` device, buffer copies. Loops and branches done (the switch machine). Atomics: a buffer something updates atomically is `array<atomic<u32>>` and every access to it is atomic (`addi`, `andi`, `ori`, `assign`, `maxu`, `minu`, and compare-and-swap, which WGSL only has as a weak one: it may fail when the values are equal; no float or signed min/max). `gpu.shuffle` uses `subgroupShuffle` (naga takes it without `enable subgroups`; wgpu reports only a conservative narrowest subgroup of 4, so a wider group needs `limit_bucket` information the adapter often lacks). `f16` (`enable f16`, the device needs `SHADER_F16`): pointers are byte offsets, a 16-bit load unpacks half a word, and a 16-bit store clears and sets its half with atomics (the buffer becomes atomic), because the other half belongs to another thread. `gpu.subgroup_reduce` is butterfly `subgroupShuffleXor`; `gpu.mma` is two loops in the shader between `workgroupBarrier()`s. `bf16` is held as the `f32` of the same value and rounded to nearest-even after each operation (`brain_round`); 8- and 16-bit integers are held as a `u32` of their bits and wrapped after each operation (signed compares, divides and shifts sign-extend first); their loads are `extractBits` of a word and their stores clear and set the bits with atomics (the buffer is atomic), like `f16`. Conversions: `extsi`/`extui`/`trunci`, `extf`/`truncf` between `bf16` and `f32`, `index_cast`, `sitofp`/`uitofp` and `fptosi`/`fptoui` of these types.
4. **built:** native text: LLVM IR from the body, PTX / AMDGCN text (asserted on instructions, not byte-for-byte: the backend's output changes with its version). Needs no hardware.
5. **built, untested on hardware:** native launch: CUDA / HIP through the driver.

### `device(…)`

`gpu.launch device("nvidia")` says which kind of device runs the kernel: a vendor (`nvidia`, `amd`, `apple`, `khronos`), `cpu` (the VM's own threads, no GPU), or `any`. Without the word it is `any`: the first device
that takes the kernel, the CPU last. A launch for a vendor never falls back to the CPU (`no nvidia device is present`). Its body is a context for that vendor: the instructions of `nvvm` may stand in it, and a
function with `target = {gpu = "nvidia"}` may be called from it (`verify-target-ops`); in a launch for `any` they need a `target.if {gpu = "nvidia"}` of their own.
