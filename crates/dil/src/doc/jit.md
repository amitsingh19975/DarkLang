# The JIT

The JIT (crate `dark-lang-mlir`) turns the functions of a program that the VM finds hot into machine code, through MLIR and LLVM's ORC. A program starts
on the VM; `Tiering` watches it.

```text
let tiering = Arc::new(Tiering::start(runtime, &built, Policy { threshold: 20, level: 2, check: false })?);
tiering.attach(&vm);          // calls, arguments, hot loops, rare blocks
```

## What the VM tells the JIT

* **Calls.** After `threshold` calls a function is handed to the JIT thread; its entry cell is patched to the native code when it is ready.
* **Loops (OSR).** A loop header entered `OSR_THRESHOLD` times asks for native code that *continues the function from that header*, with the values the
  loop needs. A loop inside another that cannot be entered from its middle marks the function hot, and the next enclosing loop goes native at its next
  trip. Constants are made again at the entry, so the code sees the numbers.
* **Rare blocks.** A function whose first calls never entered some blocks is built without them; entering one gives the call back to the VM.
* **Arguments.** A parameter that was the same in the first calls is built as a constant next to the code as written, with a guard (a *bet*); a bet that
  stops holding is made again, then given up.
* **Inlining.** Small functions compiled earlier get a private copy (`f$inl`) in the module of a caller, for LLVM to inline.

## Two levels

A function is first compiled at the quick tier (skipping MLIR canonicalization and LLVM's middle-end optimization pipeline, using `CodeGenOptLevel::Less` code generation so compilation finishes in a few ms while keeping loop variables in registers). When the JIT worker has no urgent requests, it upgrades queued modules and speculated functions in the background at the policy's optimization level (`f$full` / `f$g$full`) with the same inlines and patches their runtime entry cells.

Loop continuations (OSR) prepare their optimized IR copy once and share it between quick and full tiers. Quick-tier OSR code inserts atomic upgrade polls at both the primary loop header and any outermost secondary loop headers reachable from it, so even multi-loop functions transition mid-execution into full-tier native code if the first loop finishes before O2 completes. `wait_idle` waits for queued background upgrades as well. Only functions containing inline assembly blocks are compiled once.

## Cost of a module

A full-tier module takes 5 to 15 ms: MLIR lowering (about 2 ms, skipping passes for dialects not present in the module) and LLVM optimization/code generation. `TieredCompiler` keeps two persistent `TargetMachine`s with separate locks (one for quick-tier `"dark.quick"` modules and one for full-tier modules) so CPU feature setup is paid once and quick and full code generation can overlap. The MLIR context loads only the dialects the bridge needs, and shared tiering state uses lock-free bitsets and sharded concurrent maps from `dark-lang-adt`.
