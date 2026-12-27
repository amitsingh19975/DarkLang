# The VM

The VM runs a module without compiling it to machine code: it is the fast start. `Vm::add_source` (text) and `Vm::add_built` (a module made with
the builder (see its page)) run the checks (`VM_CHECKS`: structure, types, ownership, purity, target and generics), lower the module (`VM_LOWER`) and
make each function callable by name. The calls of the allocator, the memory checks and the functions of the host need no declaration: the VM exports
them to the checks (`Module::externs`), so `func.call @malloc` resolves in a module that does not declare it.

```text
let vm = Vm::new();
vm.add_built(&built)?;
vm.call("main", &[Value::Int(3)])?;
```

## Two interpreters

* **The first** (`vm::run_core`) holds every value as a `Value` and asks the op's dialect to run each op that is not a plain scalar one. It runs
  everything, under a debugger too, and gives every error a stack.
* **The bytecode engine** (`vm::bc`) runs the functions that qualify: registers are plain 64 bit words, ops are a flat array of compact 16-byte instructions with pooled edge/move/call tables, peephole-fused branches (including predicate-specialized `Cmp*JmpIf*` ops), indexed memory ops, power-of-two divisions, and a single flat value stack. In release builds (`#[cfg(not(debug_assertions))]`), unchecked runs use a two-tier fast path:
  1. On Unix (`aarch64`, `x86_64`, `riscv64`), qualifying scalar, flattened-aggregate, `i128`, & 128-bit SIMD functions lazily compile in ~2–5 µs via the architecture-independent baseline template JIT (`vm::bc::jit`) backed by the `dark-lang-jit-asm` crate (`MacroAsm` with 64-bit/narrow integer ops, `i128` add/sub/bitwise/eq/casts, `sext64`, shifts, general `sdiv`/`udiv`/`srem`/`urem`, `load8`/`load16`/`load32`/`load64`, `store8`/`store16`/`store32`/`store64`, aggregate `LoadAgg`/`StoreAgg`/`Copy`, IEEE 754 `f64`/`f32` ops, `fcmp64`, `itof64`/`ftoi64`/`fround`, native FP register pinning `d8..d23`, direct self-recursive, cross-function, and O(1)-stack tail-call native jumps (`call_self`/`call_native`/`tail_call_native`) including calls with `alloca`, flattened struct parameters, and flattened struct returns, direct `extern "C"` heap runtime calls (`malloc`/`calloc`/`realloc`/`aligned_alloc`/`posix_memalign`/`free`/`memcpy`), zero-boxing host calls (`call_c` via `Vm::add_fast_host_function` / `FastHostFn`), and a `call_c` trampoline for boxed `Callable::Host` functions, 128-bit NEON/SSE/RVV SIMD ops for `I32x4`/`I64x2`/`F32x4`/`F64x2`, leaf register pinning across `alloca`, zero-alloc stack/TLS register files, `ExecMem`, and per-thread `safe_stack_depth` guards so deep recursion safely gives up). Compiled code that gives up (a failed check or conversion, a failed host call, a recursion deeper than the machine stack takes) does not run anything again: each of its frames writes its registers back, notes the instruction it stopped at, and the interpreter goes on from there, which reports the error or carries on. A host function that failed is not called a second time, and only a function that cannot give up is called as a tail call, so no frame is missing.
  2. Other functions (and other platforms) lazily lower `Bc::ops` into 16-byte **direct-threaded** instructions with peephole superinstructions (`vm::bc::direct_threaded`, 1-load `ldr x5, [x0, #16]! ; br x5` dispatch), with inline `Callable::FastHost` and `Callable::Host` dispatch.
  3. Runs with memory checking, OSR, or deopt active use the indirect-threaded checked table (`vm::bc::threaded`); debug builds keep the `match` loop where LLVM disables TCO.

A function qualifies when it holds only numbers (integers of any width, floats, addresses, and vectors as values of their dialect's) and
structs and arrays of numbers (a memref descriptor is one), takes nothing from the stack of allocas, and every function it calls qualifies (functions
that call each other too). Less common ops and dialect fallbacks (non-power-of-two variable divisions, `f80`, vector ops) go through
`Op::Extra` / `ExtraOp::Slow`, so the hot dispatch loop stays small while preserving the first interpreter's exact semantics and error stacks.

The engine is used when a call starts, except under a debugger. It does what the first one does at the same places: calls are counted for the JIT
(a callee with native code is called as native code), block entries are counted (the JIT reads them to find blocks that never ran), a hot loop is
offered to the OSR hook, memory is checked when checking is on, and an error carries the same stack.

`Vm::set_bytecode(false)` (or `DARK_VM_BYTECODE=0`) turns it off; `Vm::runs_on_bytecode(name)` says where a function runs. The test
`random_programs_agree_on_both_interpreters` runs random programs on both and compares.

## Layout of the words

| value | words |
|---|---|
| integer up to 64 bits, address, float up to 64 bits | one |
| integer of 65 to 128 bits | two (low, high) |
| struct, array | one word for each number in it, grouped by its shape |
| integer over 128 bits, `f80`, `f128`, vector | a `Value` in the frame's boxed registers |

## Calls in a forked process

`Vm::fork_call(name, limit)` (Unix) runs a function that takes nothing in a fork of the process. The child starts from the VM as it is and shares
its memory until it writes to it, so a write to a global, a crash or an endless loop stays in the child. `ForkedCall::wait` says how it ended:
it returned or failed (with the message), was killed by a signal, or ran past its limit.

Fork from a process kept to one thread (`vm::fork::stay_single_threaded`, before the thread pool is first used). The child has only the calling
thread, so a lock another thread held stays held, and Apple's libraries refuse to run in the child of a process that had more than one.

`dark test` on the standard library does this: it starts `dark` again as a test worker, which compiles the tests, loads them once and forks for
each one. A test is stopped after 120 s, a `#[test(slow = true)]` one after 600 s. Without `fork` (Windows) the worker runs the tests itself, and
another worker carries on after a test that crashed or was stopped; tests of one worker see each other's globals.
