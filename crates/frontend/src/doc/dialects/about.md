# acc
OpenACC: directives that say which loops and data of a program run on an accelerator, mirrored from MLIR's `acc`.

# affine
Loops, conditions and memory accesses whose bounds and subscripts are affine expressions of loop variables and sizes (`d0 * 4 + s0`). Because the arithmetic is that restricted, a compiler can tell exactly which elements an access touches, and tile, fuse or parallelize loops.

# amdgpu
Operations of AMD GPUs that have no portable equivalent, mirrored from MLIR's `amdgpu`.

# arith
Integer and floating point arithmetic, comparisons and conversions, on scalars and element by element on vectors and tensors. These are the basic operations every program uses.

# arm_neon
Arm Neon vector instructions, mirrored from MLIR.

# arm_sme
Arm Scalable Matrix Extension: matrix tile operations on Arm processors that have it.

# arm_sve
Arm Scalable Vector Extension: vector instructions whose width is only known at run time.

# array
Building, reading and updating fixed-size array values, `array<4xi32>`. The index is a constant; for a run-time index keep the data in a `memref`.

# asm
Inline assembly. The registers each value goes into and comes out of are written on the operation, so the compiler knows what the block reads, writes and destroys.

# async
Asynchronous tokens and values, and the operations that create and wait for them, mirrored from MLIR's `async`.

# bufferization
The boundary between immutable tensors and mutable memory: turning one into the other while lowering.

# builtin
What the IR itself needs: the `module` that holds a program, and a placeholder cast used while converting between dialects.

# cf
Unstructured control flow: jumps and branches between blocks, and the checks that stop a program. Values go to a block as arguments, where other compilers use phi nodes.

# complex
Arithmetic on complex numbers, `complex<f64>`, stored as the real part followed by the imaginary part.

# contract
The `pre` and `post` clauses of functions, kept apart from ordinary asserts so a verifier can tell what a caller owes from what a function promises.

# coro
Suspension points of coroutines and generators. A pass turns a function that uses them into a state machine, so they work on every backend.

# dyn
Calls through trait objects (dynamic dispatch). They keep which trait and which method is meant, so passes can turn them into direct calls.

# emitc
Operations that map onto C and C++ source, for generating C code, mirrored from MLIR's `emitc`.

# func
Functions, calls and returns. A function is a symbol (`@name`) that can be called directly or passed around as a value.

# gen
What a generic function does with a value of a type parameter. A `gen` operation says what to do, not how: specialization replaces it with the operation of the concrete type.

# gpu
The model of a GPU kernel: a grid of blocks of threads, the memory they share and the points where they wait for each other. It runs on a GPU when there is one and on the CPU otherwise.

# index
Arithmetic on `index`, the machine-sized integer of sizes and subscripts, mirrored from MLIR. Each operation behaves as the `arith` one on `index`.

# irdl
Defines dialects as IR, mirrored from MLIR's `irdl`.

# linalg
Linear algebra on whole buffers: fill, copy, matrix multiplication, convolution and pooling, mirrored from MLIR's `linalg`. They are lowered to loops.

# llvm
The part of LLVM IR the compiler produces for native code: pointers, aggregates, inline assembly and intrinsics. Code written by hand rarely needs it.

# math
Mathematical functions (square root, trigonometry, logarithms, bit counting) on scalars, vectors and tensors.

# memref
Memory buffers. A `memref` is a shaped view of memory: allocate it, load and store its elements, and make further views of the same memory without copying.

# mpi
Message passing between processes, mirrored from MLIR's `mpi`.

# nvgpu
Higher-level operations of NVIDIA GPUs, mirrored from MLIR's `nvgpu`.

# nvvm
NVIDIA's intrinsics as operations, mirrored from MLIR's `nvvm`.

# omp
OpenMP directives: parallel regions, worksharing loops and tasks, mirrored from MLIR's `omp`.

# pdl
A language for describing rewrite patterns as IR, mirrored from MLIR's `pdl`.

# pdl_interp
The low-level matcher that `pdl` patterns are compiled into.

# quant
Conversions between floating point and quantized integer representations.

# rewrite
Algebraic rewrite rules and facts written in the module itself, which the e-graph optimizer applies. They produce no code.

# rocdl
AMD's intrinsics as operations, mirrored from MLIR's `rocdl`.

# scf
Structured control flow: loops, conditionals and parallel regions written as operations with bodies. A body hands values out with `scf.yield`.

# shape
Computations on the shapes of tensors, mirrored from MLIR's `shape`.

# shard
How tensors are split across a grid of devices, and the communication that needs.

# smt
Formulas for SMT solvers, mirrored from MLIR's `smt`.

# sparse_tensor
Tensors stored by their non-zero elements, and iteration over them.

# spirv
SPIR-V, the intermediate language of Vulkan and OpenCL, as operations.

# struct
Building, reading and updating struct values, `struct<x: f32, y: f32>`.

# target
Code that exists only for some targets. The choice is made when the module is compiled, never at run time, so code for another target disappears before anything checks it.

# tensor
Immutable shaped values. An operation never changes a tensor: it returns a new one.

# tosa
The Tensor Operator Set Architecture: a fixed set of machine-learning operators, mirrored from MLIR's `tosa`.

# transform
Operations that describe how to transform other IR (a compiler schedule written as IR), mirrored from MLIR.

# type
Named types with parameters: `type.def @pair = tuple<!gen.t<0>, !gen.t<0>>`, used as `@pair<i32>`.

# ub
Values with no defined value.

# vcix
The SiFive Vector Coprocessor Interface for RISC-V.

# vector
Fixed-size vectors of scalars, the values that become SIMD registers: build them, move elements, load, store and reduce.

# wasmssa
WebAssembly instructions in SSA form.

# x86
x86 vector instructions with no portable equivalent, mirrored from MLIR's `x86`.

# xegpu
Intel Xe GPU operations on tiles and subgroups.

# xevm
Intel Xe intrinsics as operations.

# layout
Questions about how a type is laid out in memory and about the target's caches. Each is answered at compile time and becomes a constant.
