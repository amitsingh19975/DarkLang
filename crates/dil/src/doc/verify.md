# Checking and the standard pipeline

`dark file.dil --check` runs the standard pipeline over the converted IR (`parser::passes`):

```text
verify-structure   what holds of any IR
simplify           target queries become constants, constants fold, `scf.if` on a constant
                   is replaced by the branch it takes, functions for other targets are removed
verify-dialects    every dialect checks its own ops, on what is left
```

`simplify` is three passes run as one walk: `target-eval` (`target.is` queries, `target.if` chains, and a function whose
`target` attribute does not hold), `fold-constants` (arithmetic on constants) and `scf-if-dce` (an
`scf.if` on a constant). Each stays available by name, and `--pipeline 'verify-structure, target-eval,
fold-constants, scf-if-dce, verify-dialects'` gives the same result with three walks: running them
together saves two walks of the module and lets the stages overlap, since a rewrite of one kind queues
the ops another can then act on.

`--target aarch64-apple-darwin` says which target the IR is compiled for (default: this machine);
`--pipeline "verify-structure, func(...)"` runs other passes, written as text.

## Why this order

The structure is checked first because everything after it reads the IR assuming it holds. The
dialects are checked **last**, after the target is settled and the branches that cannot be taken
are gone. A check that depends on the target (assembly against the architecture it is for) then
never sees a branch meant for another one, and **every** dialect gets that, not only `asm`: a
mistake in code that is removed for this target is not held against the module, and code that
survives is checked against the target it will run on.

## `verify-structure`

Per region of kind `SsaCfg` or `Callable` (a `Graph` region needs no order or terminators, an `Asm`
body holds no SSA values):

- every block ends in exactly one terminator, and none sits in the middle;
- a branch goes to a block of its region and passes what that block takes, in count and type;
- every operand is defined and visible where it is used (its definition dominates the use);
- an op that is isolated from above uses nothing defined outside it.

And once for the module: a symbol defined twice, a reference that resolves to nothing (with a
nearest-name suggestion), a `type.def` still applied after it was erased.

## The `target` function attribute

```text
func.func @add(%a: i64, %b: i64) -> i64 #{target = {arch = "x86_64", os = "linux"}} { ... }
```

`#{...}` is short for `attributes {...}`. `target-eval` answers the dictionary like a `target.is`
query (all properties must hold) and erases the function when it does not, before anything checks
its body. A function removed this way cannot be called from one that stays: the dialect verifier
says so. Guard such a call with `scf.if` on `target.is`, or give the caller the same attribute.

## `target.is`

```text
%on_arm = target.is {arch = "aarch64"}
%arm_linux = target.is {arch = "aarch64", os = "linux"}
scf.if %on_arm { asm.block aarch64 ... { ... } } else { ... }
```

`target.if` is the shorthand for the same thing, with `else if` and `else`:

```text
target.if {arch = "aarch64"} { asm.block aarch64 ... { ... } }
else if {arch = "x86_64"} { asm.block x86_64 ... { ... } }
else { ... }
```

The first query that holds decides; its body takes the place of the `target.if` and the other
bodies are erased. A body yields no values and does not end the block; for that, use `scf.if`.

Each attribute is a property of the target and the value it must have; with several, all must
hold. The queries are the `features` crate's predicates, answered for the whole target (triple, core
and features), not the machine the compiler runs on:

| Property | Values | Holds when |
|---|---|---|
| `arch`, `family` | `aarch64`, `x86_64`, ... / `x86`, `arm`, `riscv`, `air`, ... | the architecture is that one / of that family |
| `os`, `env` | `linux`, `macos`, `windows`, ... / `gnu`, `musl`, `msvc`, ... | the system / environment is that one |
| `pointer_width`, `endian` | `32`, `64` / `little`, `big` | a pointer has that many bits / the byte order |
| `cpu` | `apple-m4`, `znver4`, `sm_90`, `gfx942`, `apple9`, ... | the target names that core or chip |
| `feature` | `avx2`, `sse4.2`, `avx512bw`, `neon`, `sve`, `fp16`, ... | the core, its vector extension or `:cpu,+feature` has it |
| `abi` | `sysv`, `microsoft`, `aapcs`, `eabi` | calls follow that ABI |
| `gpu` | `any`, `nvidia`, `amd`, `apple`, `khronos` | the target is a GPU (of that vendor) |
| `gpu_feature` | `tensor_cores`, `bf16`, `tf32`, `fp8`, `cluster`, `mfma`, `wmma`, `wave32`, `simdgroup_matrix`, `ray_tracing`, ... | the chip the target names can do that |
| `compute_capability` | `">=8.0"`, `"<9"`, `"8.6"` | the NVIDIA chip's capability compares so |

A value may be a list, any of which may hold (`arch = ["aarch64", "x86_64"]`), and a string starting
with `!` asks the opposite (`os = "!windows"`). The target is `--target triple[:cpu[,+feature][,-feature]]`
(`x86_64-unknown-linux-gnu:znver4,+vaes`, `nvptx64-nvidia-cuda:sm_90`, `air64-apple-macosx14.0:apple9`);
without `--target` it is this machine, with its CPU features probed. The features of a core come from LLVM's own processor tables (generated, see the `features` crate), so
any core LLVM knows answers, and for an AMD chip any feature LLVM lists is a `gpu_feature`. A GPU chip is the core name:
NVIDIA `sm_XY`, AMD `gfxNNN`, Apple Metal family `appleN`. A target that names no chip has no
`gpu_feature`: nothing is known about the device. A query
that cannot be answered (an unknown property, a value that is not one of its values) is left for
`verify-dialects`, which says what the properties and values are.

## Folding

`fold-constants` folds `arith` integer ops whose operands are all constants, comparisons
(`cmpi`) and `select` on a constant. Integers of a fixed width and booleans: arithmetic wraps; a
division by zero, a shift by the width or more and `INT_MIN / -1` are left alone; `index` and
floats are not folded. Each of the passes also erases the pure ops it leaves unused.

`scf-if-dce` moves the ops of the branch taken to where the `scf.if` was, makes its yielded values
the results, and erases the rest, with everything in it.

## `verify-dialects`

Asks every dialect present to check its ops. A dialect takes part by implementing
`DialectVerify` and returning itself from `IrDialect::as_verifier`; the checks it already has for
conversion (`IrConverter::check`) run too, so IR built some other way gets them. Every finding says
how to write it right. A finding that only a dialect's tables make (an instruction an ISA table
lacks) is a warning unless the run is strict, because tables list encodings and not the aliases
an assembler also takes.

For `asm` this is the architecture's registers, mnemonics, operand counts and the `ins`/`outs`
bindings (see [`asm`](crate::doc::asm)); a block whose architecture is not the target's is
reported with how to guard it. `func` checks the `target` attribute of its functions and that
no call names a function that was removed for the target.

## Putting it together

```text
cargo run -- --check ./crates/cli/src/asm.dil                        # the standard pipeline, host target
cargo run -- --check --dump-ir --target riscv64-unknown-linux-gnu ./crates/cli/src/asm.dil
cargo run -- --pipeline 'verify-structure, target-eval' --print-ir-after-change file.dil
```

`--check` prints the IR with `--dump-ir` only when it finds no error. The other CLI flags:
`--timing`, `--stats`, `--trace-file`, `--print-ir-before/after`, `--keep-going`.
