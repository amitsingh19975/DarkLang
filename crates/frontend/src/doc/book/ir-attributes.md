# Attributes with a meaning

An attribute is a `key = value` pair on an operation, written in `{...}`; a key on its own is a flag. A function's
go after `attributes`, or in `#{...}`. Any name is allowed and kept, but the compiler acts only on the ones it
knows. These are the ones written by hand or worth recognising in its output.

```dil
func.func private @twice(%x: i64) -> i64 attributes {inline, pure} {
  %r = arith.addi %x, %x : i64
  func.return %r : i64
}

func.func @main() -> i64 {
  %a = arith.constant 21 : i64
  %r = func.call @twice(%a) : (i64) -> i64
  func.return %r : i64
}
```

```output
42
```

## Inlining

| Attribute | On | Meaning |
|---|---|---|
| `inline`, `alwaysinline` | function | always inlined; the cost model is not asked |
| `noinline` | function | never inlined |
| `inlinehint` | function | inlined more readily (a higher cost threshold) |
| `hot` | function | gets the bonus calls inside loops get |
| `cold` | function | rarely run: kept out of the way |
| `optsize`, `minsize` | function | inline less into this function, to keep it small |

A generic function and a declaration are never inlined, and neither is a function that calls itself.

## What a function promises

| Attribute | Meaning |
|---|---|
| `pure` | no effects, and the same result for the same input: calls may be merged, moved or run at compile time |
| `readonly` | does not write memory the caller can see |
| `memory = "none"` or `"read"` | touches no memory, or only reads its arguments (worked out by the compiler) |
| `noexit` | never ends the host process; `pure` implies it |
| `nounwind` | never traps or unwinds |
| `noreturn` | never returns to its caller |
| `willreturn` | always comes back |
| `nofree` | frees no memory |

These are promises: the optimizer relies on them.

## Visibility, linking and calls

| Attribute | On | Meaning |
|---|---|---|
| `private` (before the name) | symbol | used only in this module, so it can be removed or changed |
| `lib = "m"` | declaration | the library the function comes from |
| `cc = "c"` | function or call | the calling convention |
| `symbol = "sqrt"` | declaration | the name in the library, when it differs |
| `variadic` | declaration | takes more arguments than listed, as `printf` does |
| `runtime` | declaration | provided by the language's runtime |
| `contextless` | function or call | no hidden `context` argument |
| `passthrough = [...]` | function | attributes handed to LLVM as they are |
| `target = {...}` | function | the function exists only for targets that match; see the `target` dialect |

## Parameters and results

```dil
func.func @clamp(%x: i32 {lo = 0, hi = 100}) -> i32 {
  func.return %x : i32
}
```

| Attribute | Meaning |
|---|---|
| `lo`, `hi` | the value is in this range. Checked at run time in the VM; LLVM is told to assume it |
| `own` | the callee takes the buffer and must free it or hand it on |
| `borrow` | the callee only reads it |
| `mut` | the callee may change it, and nobody else uses it meanwhile |
| `out` | the callee writes it without reading it first |
| `noalias`, `nocapture`, `nonnull`, `noundef` | as in LLVM |
| `dereferenceable = N` | points at `N` bytes that may be read |
| `align = N` | points at a multiple of `N` bytes |

`own`, `borrow`, `mut` and `out` are checked by the ownership verifier.

## On single operations

| Attribute | On | Meaning |
|---|---|---|
| `volatile` | load, store, asm | the access must happen exactly as written |
| `nontemporal` | load, store | the data will not be used again soon |
| `alignment = N` | memory access | the address is a multiple of `N` |
| `overflowFlags = ["nsw"]` or `["nuw"]` | integer arithmetic | signed or unsigned overflow never happens |
| `fastmath` | floating point | allows rewrites that change rounding |
| `unchecked` | any | the ownership verifier trusts the operands |
| `debugCheck`, `safetyCheck` | assert | a check that `strip-checks` may remove (`safetyCheck` only when asked) |
| `dark.unroll = N`, `dark.vectorize = N`, `dark.deterministic` | loop | how to compile the loop |

The exact rules for how values are written are in the [reference](irref-attributes.html).
