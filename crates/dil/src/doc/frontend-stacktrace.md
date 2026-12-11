# Stack traces in the standard library

Status: **draft** (2026-12-11). Step 1 of section 7 is built; the rest is design. "Decided" is settled; "proposed" may still change.

This is the language side: capturing a stack in a program and naming its frames. Drawing one in a terminal is the
diagnostics renderer's job (`crates/diagnostics/docs/stacktrace.md`).

## 1. Summary

| Question | Answer | Status |
|---|---|---|
| Cost when unused | none: no per-call bookkeeping, no table in the binary | decided |
| Storage | a fixed-size value, one word per frame, no allocation | decided |
| Panic traces | on in debug builds, behind a flag in release | decided |
| Naming frames | a table built at compile time, shared with `Loc` | proposed |
| Values in frames | not captured | proposed |
| Traces on errors | never automatic: an error type stores one if its author wants it | proposed |
| `?` error return traces | designed separately (`frontend-syntax.md` section 42) | proposed |

## 2. API (proposed)

```dark
trace := StackTrace.capture()           // starts at the line it is written on
trace := StackTrace.capture(skip = 1)   // starts at the caller: for logging helpers
println(f"{trace}")

for frame in trace.frames() {
    frame.function()                    // str
    frame.location()                    // Option(Loc): file, line, column
    frame.isInlined()                   // bool
}
```

## 3. The captured value

```dark
StackTrace :: struct($N: usize = 32) {
    frames: FixedArray(usize, N),   // one word per frame
    len: u32,
    truncated: bool,                // the stack was deeper than N
}
```

- 264 bytes at the default size, with no allocator.
- Native code stores return addresses. The VM stores its function and instruction numbers with the top bit set, which
  no user-space address uses, so a stack that mixes both fits one array.
- An error type that holds one makes every `Result` carrying it that much larger: use `Box(StackTrace)` or a small
  `StackTrace(8)` there.
- A trace means nothing in another run, since addresses move. Logging one to decode later needs offsets from the start
  of the code and a build ID.

## 4. Capture

- **Native:** follow the frame pointers, storing each return address, until the chain ends or the array is full. The
  JIT and ahead-of-time builds already keep frame pointers in every function that calls another.
- **VM:** copy the function and instruction numbers of its call stack.
- `capture` is never inlined, so `skip` counts from a fixed place.

A trace is incomplete in these cases, which are documented and not paid for:

| Case | What it holds |
|---|---|
| Tail call | not the replaced caller |
| C code built without frame pointers | may end there |
| WebAssembly, GPU | nothing: the stack cannot be read |
| Other threads | nothing: the current thread only |

## 5. The lookup table (proposed)

Emitted only when `capture` is reachable, or for panic traces (section 6). The compiler reads the line data of the
object file LLVM made and links a compact table next to it, so the code is optimized exactly as without it.

| Part | One entry holds | Use |
|---|---|---|
| `starts` | a code offset (4 bytes), sorted | binary search for an address |
| `scopeOf` | a scope number (4 bytes), parallel to `starts` | what code is at that offset |
| `scopes` | location, function, parent scope | the parents give back inlined frames |
| `locations` | file, line, column | shared with `Loc` |
| `strings` | file and function names, each once | |

- Read-only and offsets only: nothing is fixed up at start, and its pages load only when a trace is printed.
- Lookup: subtract the start of the code, step back one byte (a return address is just after the call), search, then
  follow the parents.

| Mode | Table |
|---|---|
| Ahead of time | linked into the binary |
| JIT | made in memory for each compiled module, dropped with it |
| VM | none: it knows each instruction's line |

Size is not measured yet.

## 6. Panics

A panic uses the same capture and table.

| Build | Trace on panic |
|---|---|
| Debug | yes |
| Release | with a flag (`--backtrace`, name open) |
| Release, program calls `capture` | yes: the table is already there |

## 7. Build order (proposed)

1. **Runtime `Loc`** (built). A `Loc` is a 4-byte index. `line`/`col` read one static table and `file` another, each
   emitted only when the module reads it. This is the `locations` part of section 5, useful on its own.
2. `StackTrace` in the VM.
3. Ahead-of-time builds: the table and the native walk.
4. The JIT, and stacks that mix interpreted and native frames.

## 8. Also to fix

A debug binary built ahead of time prints `dark panic:` with no message when an `assert` fails; the VM shows the whole
message. It is a bug on its own, and step 3 needs it fixed.
