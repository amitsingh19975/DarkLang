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

A function is first made at the quickest level (a few ms), so native code starts early. When the JIT thread has nothing else to do it makes the
functions of that module again at the policy's level, together and with the same inlines, as functions of their own (`f$full`), and gives each entry
to the new code. A loop continuation is made quickly too, then again at the full level for the entries that come after. `wait_idle` waits for this
work as well. Functions with assembly blocks and functions with a bet are made once.

## Cost of a module

A module takes 5 to 10 ms: MLIR lowering (about 2 ms, skipping the passes of dialects the module does not hold) and LLVM code generation (the rest; one
target machine serves every module, so code generation is one at a time). The context loads only the dialects the bridge needs.
