# Panics, format strings and capture tables

A program can end its call with a message that points at the source it came from. Three pieces make that up: a **format string** for the message, a
**capture table** that names the parts of the source the message is about, and the ops **`cf.panic`** and **`cf.assert`** that use both. The memory checks
use the same capture tables for their own reports.

## Format strings

```text
f"index {%i} is out of bounds for size {%n:u} ({index:src})"
```

Interpolation is opt-in with Python-style `f"..."` (and raw `f#"..."#`): a plain `"..."` string never interpolates, so `{` and `}` are plain
literal characters. An `f"..."` string with placeholders is lexed into tokens: `FormatBegin`, then `FormatText` and placeholders, then
`FormatEnd`. A placeholder is `{`, ordinary tokens, `}`. Nothing else in a placeholder is special, so `%i` is a real use of a value, and an
editor sees it as one. A format string is on one line. Inside `f"..."`, literal braces follow Rust's rule (`{{` and `}}`; a lone `}` is `E326`),
and `\"`, `\\`, `\n`, `\t`, `\r`, `\0`, `\'`, `\xNN`, `\u{N}` are the escapes; an `f"..."` with no placeholder resolves to a plain literal. The
printer writes a template with placeholders as `f"..."` (escaping literal `{` and `}` as `{{` and `}}`), and one without placeholders as `"..."`.

| Placeholder | Writes |
|---|---|
| `{%x}` | the value, by its type: an `iN` as signed decimal (sign extended from its width), `index` signed, `i1` as `true` or `false`, a float of any width (`f16`, `bf16`, `f32`, `f64`, `f80`, `f128`) as the shortest text that reads back as the same number at that width (`1.0`, `0.1`), a pointer in hex; a **struct** as `{x: 3, y: 1.5}` and a **vector** as `[1, 2, 3]` (the first 16 lanes, then `… N more`), each part written by the same rules |
| `{%x:u}` | an integer as unsigned decimal |
| `{%x:x}` `{%x:b}` `{%x:o}` | an integer (or, for `x`, a pointer) in hex, binary, octal, with `0x` `0b` `0o` |
| `{%x:e}` | a float in scientific notation |

A spec on a struct or a vector applies to each part, so every part must fit it (`{%s:x}` on a struct with a float field is an error).
| `{(%p, %n):str}` | a string: a pointer and a length (read from memory; with memory checking on, only from a live block; at most 1 KiB) |
| `{part:src}` | the source text under the part of the capture table called `part` |

An unknown spec, a value of a type a message cannot write (a `memref`, a tensor, `ppc_fp128`, a vector of more than one dimension), a name that is not in the table
and a `{` that is never closed are errors when the IR is checked (`E194`). Formatting itself never fails: what it cannot write it writes as `{?}`.

There is one formatter, [`Template`](crate::parser::ir::template::Template), used by the VM, by native code and by the messages of the memory checks, so the same
text comes out of each. A front end builds templates in memory (`Template::new().text("index ").value(Spec::Default)…`) and never has to print one.
Anything richer than these (a `Debug` of a struct, a language's own format syntax) is the front end's: it computes the text in the block that fails, and
passes it as a `str`.

## Messages for a language's own types

The IR formats the types it owns (integers, floats, `i1`, pointers, strings given as a pointer and a length) and nothing else: a language's `Point`, enum, `Option`
or generic is not something it can know. The front end formats those itself, in the block that fails, and passes the result as a string:

```text
^fail:
  %text, %len = func.call @point_to_text(%p) : (!Point) -> (!llvm.ptr, index)     // the language's own code, run only here
  cf.panic f"bad point {(%text, %len):str}" ~site
```

This costs nothing on the path that does not fail, needs no support from the IR, and keeps every language free to print its types its own way. If a need
for the runtime itself to print arbitrary values appears (the debugger's `print`, leak reports that name a type), the way to go is runtime type information
the front end emits as static data, in the style of Jai's `Type_Info` and `Any`; it is not built.

## Capture tables

```text
~write = [ whole = loc("game.dk":42:3 to 42:25),
           array = loc("game.dk":42:3 to 42:8),
           index = loc("game.dk":42:9 to 42:16) ]

memref.store %v, %m[%i] : memref<4xi32> ~write
```

A table is a name for the parts of one source expression, defined once at the top of the module (before or after its uses). `loc("f":l:c to l:c)` is a stretch
of a text file (1 based, the end exclusive); a front end uses `loc(source(…))` or the builder's `loc_tokens` for its own tokens. An op takes a table with a
trailing `~name`, before its `loc(…)`. The table travels in the op's location, so the ops a pass makes from it carry it too. `whole` is the primary place of
a report; the other names are the parts that labels and `{part:src}` refer to. An unknown table is `E082`, a repeated one `E080`, a repeated part `E193`.

## `cf.panic` and `cf.assert`

```text
cf.panic "this state cannot be reached"
cf.assert %ok, f"index {%i} is out of bounds for size {%n:u}"
    label array f"has {%n} elements" label index f"this index is {%i}" ~write
```

`cf.panic` ends the call and never returns. `cf.assert %ok, …` does the same when `%ok` is false. The values the format strings name are operands of the op, in
the order they are written (the message's, then each label's). `label part "text"` marks the part of the source called `part` with the text; the op must be
tagged with a table that has it.

The call comes back as `Err` with a report: the message, then the source with the marked parts, drawn by the diagnostics renderer as a compile error is, then the
stack (the frame points at the front end's source, not the IR, when the op has a place there). The same report comes from the interpreter and from native code.
In native code the values go to the runtime as words and the templates and places stay in a table, so a panic costs one cold block; `cf.assert` becomes a
branch on `%ok` to that block (`lower-asserts`), which LLVM folds when it can show the assert holds. Nothing is unwound: what the stopped code allocated stays
allocated, as for any refused access of checked code.

An attribute dictionary may follow. `{debugCheck}` and `{safetyCheck}` mark a check that was emitted only to be proved (`verify-contracts`) in a build that
leaves it out: `strip-checks` removes it after the proofs, and the `overflowFlags` of an arithmetic op tagged `debugCheck` with it.

## What a panic leaves, and what the command line does

Nothing is unwound, so what the stopped call allocated and still has is left allocated. The memory report does not call those blocks the program's leaks: it says
once that N blocks were left because a call stopped (and why), `Report::is_clean` ignores them, and `Report::stopped()` counts them. A leak of a call that went
well is reported as before.

`dark FILE --run F` exits with status **101** when the function panicked (or ended in any error of the program), as a Rust program does, and 1 when the job could not
run (no such file or function, a program that does not check). The report goes to stderr. `--panic short` writes it as Rust does:

```text
thread 'main' panicked at examples/dil/panic.dk:2:3:
index 9 is out of bounds for size 4 (row + 1)
```

`--panic full` (the default) is the report with the source it marks, then the stack. A line says how many bytes the call left allocated.

## Panic strategy

A panic **ends the call and nothing runs on the way out**: no destructor, no drop, no deferred block. This is `panic = "abort"` for the call (the host gets
`Err` and goes on; only the call is stopped, not the process). It is the only strategy there is, and a function can say so with `attributes {panic = "abort"}`;
any other value is `E195`, so a later `unwind` can be opt-in per function without changing a program that exists today.

Why not unwind: with destructors at the last use, what needs cleaning at a call is the set of owners still owned there, which differs at every call, so unwinding
would need a cleanup table for each call site (the ownership pass computes the set), and the JIT would spill owners before calls so that the runtime could find
them. What a panic leaves allocated is reported once and apart from the program's own leaks (see above). For long-lived hosts and test runners (`dark test`,
doctests) that reuse a `Vm` across calls, `Vm::checkpoint` and `Vm::reclaim(before)` (or `Vm::allocation_count` + `Vm::reclaim_since`) free every live tracked
`@resource(...)` OS/C handle (in LIFO order) and heap allocation made during a panicked/aborted call without needing stack unwinding. Unclosed `@resource`
handles are also reported via `Vm::live_resources` / `Vm::resource_report` (and on `Vm` drop when leak reporting is enabled).

A language with `defer` has two ways to get cleanup that do not need unwinding:

* **On normal exits** the front end copies the deferred code to every exit of the scope (each `return`, `break`, the end): ordinary blocks.
* **On a panic**, nothing runs: a language that wants cleanup on a panic is not served by a cleanup block at the end of the function, because reaching it
  from a panic is unwinding. A runtime *defer stack* (`cf.defer` pushes a call and the values it captures, `cf.run_defer` pops and runs, `cf.drop_defer`
  pops; a stopped call runs the records pushed since it began, last first; a verifier keeps pushes and pops balanced) was built and removed again, as no
  front end needed it: it is the way to add one.

## The memory checks

An access tagged with a table that is refused (an index out of bounds, a use after free, a read of bytes never written) is reported with the same marks: the
index with its value and the array with its size, or `this index` / `this array` for the other checks. A front end gets them by naming its parts `array`,
`index`, `pointer` or `value` and tagging the accesses.

## From a front end

```rust,ignore
let whole = b.loc_range("game.dk", 42, 3, 42, 25);
let captures = b.capture_table("write42", &[("whole", whole), ("array", array), ("index", index)]);
let here = b.loc_tagged(Some(whole), captures);
b.with_loc(here, |b| {
    let message = Template::new().text("index ").value(Spec::Default).text(" is out of bounds");
    b.assert(ok, &message, &[i], &[("index", &Template::new().text("this index is ").value(Spec::Default), &[i])]);
});
```
