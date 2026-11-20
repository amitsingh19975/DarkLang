# Leftovers: what is missing, not done, limited

State: master after the "merge sparse_tensor leftovers" commit (2026-11-16). dil 1960 tests, mlir 158, workspace green, no warnings.
Everything below is known and deliberate; nothing here is a silent miscompile unless it says so.

## Rules that stay in force

- Target-dependent dialects (x86, arm_neon/sve/sme, nvvm, nvgpu, rocdl, amdgpu, xegpu, xevm, vcix) are NOT emulated: they need a target context (`target.if`, function `target` attr, `gpu.launch device("…")`), else E203.
- No `api` (vulkan/opencl) key.
- `ml_program` is not added (in active development upstream).
- Never add Claude attribution to commits.
- Generated tables: `tables/data.rs` comes from `crates/dil/tools/gen_mlir_dialects.py`. One row is hand-edited (`spirv.SpecConstantOperation` → `operands*`); regenerating overwrites it.

## Known bugs, not fixed

- Debugger test `a_worker_of_a_loop_stepped_over_is_stopped_and_can_be_stepped` deadlocked once under parallel runs, passed on rerun (flake).
- Nested modules run now: the `flatten-symbols` pass (first of `LOWER`, `VM_LOWER` and `FOR_MLIR`) gives their symbols the name of their path (`lib::inc`) and rewrites the references in attributes. A dialect that keeps a symbol reference outside an attribute (`IrDialect::as_symbol_refs`) is not followed. `@a` inside a module looks only in that module (no outer lookup), as the resolver defines it.
- `memref` atomic `mulf`/`muli` now lower to a cmpxchg loop; any other kind LLVM lacks has no lowering.
- Struct (multi-index) GEPs are "unknown" to the bounds-check and ownership passes (not followed).
- The out-of-range field check that `ptr.field` had (`UnknownField`) is gone; a bad field position is not reported at conversion.
- `memref.extract_aligned_pointer_as_index` is the aligned pointer only (as MLIR), no offset.

## Design caveats

- A global (`llvm.mlir.global`, `memref.global`) is shared runtime data between the VM and native runs; a parity program that changes one leaves it changed for the second run (the `emitc.global` program is compile-only for that reason).
- Single-process meaning: omp/acc/mpi/shard/async/emitc ops that only make sense with a device or several processes get the one-thread meaning; each module header says which.
- `lastprivate` for omp is an extension (not in the docs).
- `omp.interchange` / `reverse` / `stripe`: not on the fetched docs page; given OpenMP 6.0 meanings and invented text forms; `stripe` is the agent's reading, unchecked against the spec. `unroll_*` are no-ops.
- acc: `gang`/`worker`/`vector` parse and change nothing. A `private` omp variable is a fresh copy now (no alias).
- spirv: a shift by the width or more is defined (0, or the sign) instead of trapping (a choice the spec allows). `Kill` lowers to `cf.panic`.
- wasmssa: shift amounts are taken modulo the width. Block labels (`> ^next`) are stored as a `target` attribute, not a real successor.
- sparse_tensor: a tensor is carried as the dense tensor with one extra dimension of size 2 (value, stored-mark). Every sparse op rebuilds storage from it: O(dense size) per call. `print` prints one scalar per line, not MLIR's layout.
- smt: `Int` unbounded is searched at 8 then 20 bits; no model and the Boolean abstraction not unsat → `unknown`.
- Enum attributes: bare words and strings both parse for tosa; other dialects may still need strings.

## Not done, by dialect

### llvm
- invoke/landingpad/resume/va_arg, indirect calls, alias/ifunc, masked/vp/matrix/coro/constrained intrinsics, frexp/modf/sincos, with.overflow/sat intrinsics.
- Docs prose rewritten by agents after the ptr→llvm sweep may still read awkwardly in places.

### linalg
- Tensor `linalg.generic` with no sparse operand is handled through the generic bufferize path only; check before relying on it.
- Docs: `linalg.index`, the remaining named ops not listed in the docs page fetched.

### tosa
- `cast_to_block_scaled`, `reshape_block_scaled` (deprecated) not lowered.
- Micro-float variants (`f8E4M3FN`, `f8E8M0FNU`) checked in the VM only (the JIT rejects those types).
- Zero points in the new block-scaled ops apply only to integer `matmul_t`; average pools are float-only.
- `tosa.custom` reports E240.

### omp / acc
- Not touched: `omp.alloc_shared_mem`, `groupprivate`, `affinity_entry`, `declare_simd`, `atomic.compare`, `acc.map_info`.
- `omp.cancel` of `parallel`/`sections`/`taskgroup` nested inside a worksharing loop, or a taskgroup cancel inside a task, is not found (E161).
- `omp.declare_reduction`: scalar element types only; `alloc`/`byref` regions not run; `reduction_accumulate_array` is a no-op.
- `omp.fuse` of loops with different trip counts: the fused loop cannot be transformed again.
- `acc.gpu_shared_memory` with `#gpu.address_space<workgroup>` not lowered (the rewriter forbids a value changing type).
- A declaration region with nested regions or several blocks is not copied; a debug build may hit the "decide before you mutate" assertion instead of the E161 report.

### spirv
- `#spirv.null` constants, pointer-valued global initializers, `EXT.SpecConstantCompositeReplicate`.
- Storage classes Input/Output/Uniform/StorageBuffer/Workgroup/PushConstant stay E203 (device-bound, by rule).
- Spec constants are patchable only by writing runtime data (no specialization API).
- The docs' `si32` switch selector is not supported (cf.switch rejects signed types; use `i32`).
- A multi-module program: a top-level `spirv.module` is unwrapped by the `flatten-modules` pass; names must stay unique across modules.

### wasmssa
- The docs define no load/store/`memory.size`/`memory.grow`/`table.*` ops: `memory`, `table`, `import_mem`, `import_table` parse and lower to nothing.
- Imports are host-provided only (runtime data for globals, declared host functions for funcs), not linked to other modules' exports.

### sparse_tensor
- Not run: `new`, `out` (file/pointer I/O), `coiterate`, multi-level `iterate` (and `iterate`'s custom assembly with `at(...)`/`iter_args`), `structured[n, m]` storage at run time.
- `unary`/`binary`/`reduce`/`select` only inside `linalg.generic` on sparse operands, results assumed to feed `linalg.yield` or a reduce.
- `assemble` needs a static result shape; `reinterpret_map` with a dynamic result shape that is not the level view.
- Dense `arith.constant` tensors are rewritten for bufferize in `bufferize.rs`; `tensor.from_elements` has no 256 limit now.

### smt
- No LIA procedure: unbounded-Int problems needing real arithmetic reasoning stay `unknown`.
- A solver inside a branch/loop, or SMT ops outside a solver: not lowered (E161).

### shape / shard / mpi / emitc / async
- shape: `function_library` / `shape.func` dropped (no meaning when running); a false witness is a value and `assuming` still runs its region.
- mpi: blocking `recv` with no earlier send, `wait` before its send, messages crossing blocks: not lowered (the only process is the one waiting).
- emitc: pointer arithmetic, `address_of` an array element, `member`, `member_of_ptr`, `member_call_opaque`, `class`, `field`, `get_field`, opaque types (need C's memory model).
- async: a value stored on one path and read on another, an error set in one block and tested in another, custom syntax of the coro ops; `runtime.store` forwarding assumes a use in another block runs after the store (wrong guess = dominance error, not a miscompile).

### JIT
- Calls between top-level functions of a dialect that lowers to something else link natively now; any new dialect with its own symbols needs `tier.rs` `reachable` to see them (it follows the `callee` attribute).
- A global is defined once in the shared runtime; programs that write one must put it back.

### Units: absorbing a module (`ir/absorb.rs`)
- `Module::absorb_module(ctx, other, alias)` makes `other` a nested `module @alias` of this module. Both must be lexed with the context's value store (`Context::value_store`): `vm::parse_module`, the cli, the mlir frontend, the builder (`Builder::with_context`) and the test helpers all do.
- Absorbed: ops, regions, blocks, values, locations, assembly operand lists (copied, rebased, spans dropped) and `add_func` functions. Refused only for an op payload that is neither an asm operand list nor a function (`AbsorbError::Payload(op name)`); the llvm and affine type/attribute payloads index context-wide stores and need no hook.
- A refused absorb changes nothing: every way to fail (value store, payload, duplicate alias, locations held by a shard) is checked before the module is touched.
- Spans are dropped from absorbed ops, values and attributes; each op that had one gets a `Loc::Source` of the other buffer (the context's `SourceRegistry`), so messages still show the other file; errors point at the line, not at a token.
- A source that calls into a module made apart converts on its own: the unresolved name is reported later, by `verify-structure`, once the modules are one.
- `Program::unit(ctx, module)` runs a unit natively (`Tiering::start` takes it); `Vm::add_module` takes ownership, so the VM and the JIT each get a clone.
- `flatten-symbols` (and the `.dilm` roots) follow the symbols a dialect keeps outside attributes through `SymbolRefs::collect` / `SymbolRefs::rewrite` (assembly: `bl @lib::@f`).
- The cli links several files: `dark FILE --import ALIAS=PATH` (a `.dilm` file, only what the program reaches, or a `.dil` source; `dilm::import_module` does it) and `--emit-dilm PATH`; the checks, the dumps and `--run` (the VM, the tiered JIT, `--debug`, `--diff`, `--native`) use them: the debugger tool makes the unit and hands the run its text (`Job::imports`).
- Not done, on purpose: lazy absorb by reachability for modules made from text (their conversion is already paid; the `.dilm` link has it); a cache of specialized instances across programs by content hash (inside one unit the instances are already one per binding; a persistent cache is a build system's job).

### `.dilm` files (`ir/dilm/`, `crates/mlir/src/dilm.rs`)
- Container: `dilm::write` / `write_with(…, Payload::Mlir, lowered)` / `write_with_artifacts`; `DilmFile::open` reads the index only; `Module::link_dilm(ctx, file, alias, Roots)` and `link_dilm_with(…, Bodies::{All, GenericsOnly, None})` read the reachable items into a nested `module @alias` in the importer's own ids and store. Content hash per item (`Module::item_hash`): ignores value names, block labels, the root's name, attribute order and positions. Digest at the end; `FORMAT_VERSION` must match exactly (the compiler string is informational).
- Items are our own binary encoding. Every function with a body also stores its **interface** (a declaration with the attributes the checks need); an MLIR item always links as its declaration, so a program checked by the IR front end needs no stub; generic and `inline` items keep their body (`GenericsOnly`). `LinkReport.declarations` lists them.
- Per-op source locations with the true end of a run of tokens (`TokenSource::range`, over lines); cross-item `type.def` and generic-owner references (`Item::needs`, loaded first; recursive and mutually recursive type defs work); dialect versions (`IrDialect::version`, and `compatible_from`: the oldest version whose files are read as they are, so a version that only adds needs no upgrader), `CURRENT_EDITION = "0"` (an unknown edition is refused), and an upgrader registry (`ctx.extension::<UpgraderRegistry>().register(dialect, from_version, fn(&mut OpRecord))`: rename op, rename/drop/set attributes, drop/swap/move operands), applied while decoding; a newer dialect is refused, an older one with no upgrader for a step it breaks is refused (`MissingUpgrader`).
- MLIR payload (`crates/mlir/src/dilm.rs`): per item. Functions are written as MLIR bytecode before the `llvm` lowering; generic functions stay IR; `llvm.mlir.global` and `memref.global` are items with a data record (`DLDT`) registered once in the shared runtime under `alias::name`. Every symbol of an item, the `f$boxed` entries too, is renamed `alias::name`, so two libraries with a function of one name sit side by side. `Imports::{new, add, add_with_objects, load_for, attach}` read lazily by reachability, thread safe and idempotent, through the `OrcJit` link hook (so tiering needs nothing). `write_with_objects(context, ctx, module, aliases, level)` keeps the host's machine code in the file as `object` artifacts, one per alias the file may be imported as (key: triple, cpu, features, opt level, alias, item hash); a mismatch falls back to bytecode; `OrcJit::{pipelines_run, objects_added}` count. An object does not go stale when a callee changes: items are separate modules joined by name, so nothing of a callee is inside the object of its caller.
- A program that calls an MLIR function and a generic function of one file works end to end: declarations + generic body linked in IR (`link_dilm_with(…, GenericsOnly)`), specialized by the importer, MLIR items loaded by the JIT.
- Limits: upgraders do not see results, successors, regions, or types and attributes that hold dialect data; a cycle of needs between items is refused (nothing produces one); `Bodies::None` means as few bodies as possible (generic functions only, `inline` ones are declared too; `GenericsOnly` keeps `inline` bodies); the object path was only run on an Apple Silicon host.
- Tables of addresses (vtables): `llvm.mlir.global` takes `relocs = [{offset = 0 : i64, symbol = @f, addend = 0 : i64}]`; the VM writes the C pointers of the functions and the addresses of other globals when the source is added (`IrDialect::vm_relocate`), `OrcJit::{relocate, write_relocations}` do it for a program on the JIT alone, and the data record of an MLIR `.dilm` carries them (`Imports` writes them once the functions are in). A function value read back from memory is `llvm.load … : !llvm.ptr` and `builtin.unrealized_conversion_cast … to (A) -> B`, then `func.call_indirect`. See `examples/dil/vtable.dil`. A relocation may name a function or a global that a source added later defines (the symbol is declared, `func.func private @f(i64) -> i64`; the address is written when that source is added: `Runtime::defer_relocation`, `Vm::pending_relocations`). Devirtualization: a constant global that something of the module uses is told to LLVM in every JIT module as an `available_externally` global, which LLVM reads and does not emit, so the address stays the runtime's (one copy, one address for the VM and the JIT). A constant that holds no address is told as its bytes (up to 1 MiB, whatever its type: a union, a packed struct, any float). One that holds addresses (a table of functions, an object with a method pointer) is told as an initializer built from its type and bytes: integers up to 128 bits, `index`, `f16`/`bf16`/`f32`/`f64`/`f128`, arrays (a long run of integers is one constant), structs in C layout, reordered ones (in the order they are laid out) and packed ones (the integer they are), and pointers: the address of a function or a global of the module (`relocs`, with an addend), a number, or null. The layout LLVM gives the type is checked against ours, field by field, and where they differ the global is declared as before. A load at a known index is then the function or the number, a call through it is direct and inlined, and a dispatch loop over a constant program and table becomes arithmetic (`examples/dil/jump_table.dil`; tests in `crates/mlir/src/dilm_tests.rs`). Limits: a constant that holds an address and is a union, or holds a float with no LLVM type (`f80`, the 8-bit floats, `tf32`), an integer wider than 128 bits, a vector, a complex number, or takes more than 16384 ops to build, is declared as before; the function a table names inside JIT code is the JIT's own function and the one the VM writes is its C stub, so an entry compared by address with a `func.constant` taken in the other tier differs: making them one would send every call through the stub and give up what this is for.
- Not done, on purpose: **no VM bytecode artifact** (the bytecode holds `Arc<Unit>`, `OpId`s and per-run atomics, lowering is whole-module (`flatten-symbols` renames), and re-lowering is not the cost a serialized `Bc` would save); objects for IR items (the VM does not run objects).

### arith algebra (`dialects/arith/algebra.rs`)

Built: a row per integer op (commutative, associative, identity, absorbing, zeroed-by, `x op x`), used by `gvn` and `fold-constants` for identities, and
by `simplify` / `fold-constants` for "constant to the right", folding the constants of a chain `(x op c1) op c2`, and `x - c` as `x + -c`. A test checks
every row for every number of 1 to 5 bits.

Not done (on purpose, the next step is an e-graph):
- A chain that is not adjacent: `((x + a) + y) + b` is not `(x + y) + (a + b)`. That needs the flat n-ary form (`add{x, y, a, b}`) that an e-graph with AC nodes would hold.
- Floats have no row (`(a + b) + c` is not `a + (b + c)`); a fast-math flag could give them one. `index` is not reassociated (its width is the target's, so two constants are not folded).
- Distributivity (`x * (a + b)`), involutions as a property (`not (not x)` only works through the xor chain), and vectors / tensors of integers.
- The shifts and `x / 1` have a right identity only; `0 << x` is not folded.

### egraph (`passes/egraph/`, part of `simplify`, also registered as `egraph`)

Built: an e-graph for the integer code of a block, **every integer width in one graph** (1 to 128 bits): each class has a width, and the nodes are flat associative-commutative ops over sorted multisets, `Neg`,
the shifts and the divisions by constants (`Shift` in `graph.rs`), changes of width (`Cast`: zero extension, sign extension, truncation), comparisons (`Cmp`), selects (`Select`), constants, leaves.
It runs inside `simplify` (the patterns, `hoist-common`, the e-graph, the patterns again if either changed something); `simplify-patterns` is `simplify` without them, `DARK_EGRAPH=0` leaves them out of
every pipeline, `DARK_EGRAPH_TRACE=1` prints a line for each graph. A graph replaces its ops when the plan is cheaper, or as cheap and with fewer ops (a minimum for a compare and a select).

Rules (`rules.rs`): the rows of `arith/algebra.rs` (identity, absorbing, idempotent, `x ^ x`); flattening a nested op into its parent (a budget of operands, a window of a long chain, the widest form of each class);
distributing a product over a sum where that folds a constant (`3 * (x + 5)`) or meets a term (`a*(b + c) - a*b`); factoring a common factor out of a sum; `x * 2^k` as a shift, `x + x` as a product; unsigned
`x / 2^k` as a shift and `x % 2^k` as a mask (a constant divisor that is not zero cannot trap, so it is a member); **changes of width**: constants, a chain of them as one, a truncation of an extension as the number or one
change, a truncation of a sum, product, mask, or, xor, negation, left shift or select as the same in the narrow width (arithmetic that is widened and narrowed again is done narrow); **comparisons**: of constants, of a
number with itself, decided by what is known of the bits of both, the other way round, of what was widened as the comparison in the width it was; **selects**: on a constant, of one value twice, of bits as logic, of a
bit as a number, and of a comparison of what it picks between as a minimum or a maximum. Known bits for each class (the bits that may be one, the bits that are one, an upper bound, the zeros at the low end of a
sum or a product; through casts, masks, ors, shifts, negation, a signed shift, a remainder by a power of two) decide `x & c`, `x | c`, `min(x, c)`, `max(x, c)`, `x >> k`, `x / d`, `x % d`, and comparisons. The values of other
blocks are read with what they are made of (a worklist, depth 3, at most 48 ops): the class of such a value is the value and its definition. The staged rounds (the cheap rules to the end, then the ones that grow the
graph, then the cheap ones again) mean a fold is never starved by growth, so rewrites need no priority.

**Signed division and remainder are not rewritten**: expanding `x / 2^k` into shifts and an add was tried and made the collatz loop 40% slower in the JIT (LLVM lowers a signed divide by a constant itself and knows the idioms
that use it, `x % 2 == 1`; the interpreter pays for each op). They are folded and bounded only. A rewrite that LLVM does as well or better is not one to make; `perf --compare` against `DARK_EGRAPH=0` is the check.

Extraction (`extract.rs`): a cost for each class from the cheapest node, by Dijkstra's algorithm in Knuth's form (a node costed once, when the last class it reads has a cost; tables are arrays over the class ids),
a plan of steps (`Const`, `Leaf`, `Bin`, `Cast`, `Cmp`, `Select`, each with its width) that emits only when the whole graph gets cheaper, and one refinement: the plan made again with the classes the first one makes
taken as free to read, the cheaper kept. A local search over the form of each class of the plan was built and measured (0.1% cheaper, on 2 of 300 expressions, for 5 times the extraction time) and removed.

Costs (`cost.rs`): what an op costs is a `CostModel`. In order: `DARK_COSTS=add,shift,multiply,min_max,divide[,cast,compare,select]` (the row `cargo run --release -p dark-lang-dil --example measure_costs` measures for the
machine it runs on, with chains that cannot be folded); **LLVM's own cost tables** for the target and core (`crates/mlir/src/costs.rs`, `shim/costs.cpp`: `TargetTransformInfo` latency costs, installed by
`run_pipeline` through `set_provider`; it answers for every target LLVM knows, GPUs included; a table that says the same for every op says nothing and is skipped); then the rows here for the named cores and the
architecture families (approximate cycles from the vendors' published tables). LLVM's numbers are its own relative costs (a multiply 1 on aarch64 and 6 on x86, a divide 4), coarser than cycles, and the ones it
optimizes by.

`hoist.rs` (`hoist-common`): an op that every successor of a branch computes the same way is computed in the block that branches (pure, no memory, no regions, only successors with no other way in).

No recursion anywhere (an explicit stack or worklist for the flattening, the walk of the definitions, the plan), and almost nothing from the heap: the operands of a node, the terms the rules make, the lists of a class and
the extraction tables are in the arena of the pass (`PassCx::scratch()`), about 150 allocations for a graph of 1600 nodes (it was 12 000).

Tests: every plan equals the input on random numbers at 1, 4, 8, 32, 64 and 128 bits, and (`wide_tests.rs`) on every value at small widths across casts, comparisons and selects; the VM gives the same answers before and after
on random functions and on each hand-written case; `EGraph::check` holds after every rebuild and saturation.

Measured (release; `cargo test --release -p dark-lang-dil --lib egraph -- --include-ignored --nocapture --test-threads=1` prints all the tables):

| Program | ops: written / patterns / +e-graph | cost | time of `simplify`: patterns / +e-graph |
|---|---|---|---|
| 200 random expressions, depth 4 | | 1873 / 1532 / 1365 | 0.15 ms for each of them with the e-graph |
| stencil, 25 points | 175 / 164 / 90 | 275 / 264 / 92 | 0.05 ms / 4.9 ms |
| stencil, 400 points | 2800 / 2639 / 476 | 4400 / 4239 / 478 | 0.5 ms / 6.8 ms |
| polynomial, degree 24, term by term | 324 / 324 / 314 | 924 / 924 / 894 | 0.06 ms / 1.6 ms |
| blend, 256 pixels | 2049 / 2046 / 2046 | 3073 / 3070 / 3070 | 0.3 ms / 0.9 ms |
| hash finalizer, 16 lanes x 8 rounds | 799 / 799 / 799 | 1311 / 1311 / 1311 | 0.15 ms / 0.3 ms |
| the 15 programs of `examples/dil` | little to find | | 0.18 ms / 0.46 ms in all |

The `perf` workloads (VM, JIT, tiered, cold start, compile time) are within noise with and without it, with LLVM's costs installed (three runs, `DARK_EGRAPH=0` against the default).

Assessed and not added (each would be a change that cannot make the output faster, or has nothing to act on):
- Floats, in part: a float op may carry `{fastmath = "reassoc,nsz"}` (flags `reassoc nnan ninf nsz arcp contract afn`, or `fast`, `none`; `arith/fastmath.rs`). MLIR gets it as `#arith.fastmath<...>`
  (so LLVM reassociates), a bad name is E189 at compile, the VM ignores it. The rewrites use it: `(x + c1) + c2` and `(x * c1) * c2` fold their constants when both ops say `reassoc`
  (`arith-reassociate-float`); a constant moves to the right of `addf`/`mulf` always (exact). Also: `x - x` is 0 under `nnan,ninf`, `x * 0` is 0 under `nnan,ninf,nsz`, `x / c` is `x * (1/c)` under `arcp`.
  `contract`: `a*b + c` is one `math.fma` when both ops say it and the product has no other reader. `reassoc` also takes a constant out of the middle of a chain (`(x + c1) + y` is `(x + y) + c1`) so it folds
  with the next one. `afn`: `powf x, 0.5` is `sqrt`, `-0.5` is `rsqrt`, `2.0` is `x * x`, and `1 / sqrt x` is `rsqrt` (math ops carry the flags to MLIR too). Also `x + x` is `x * 2` (exact, no flag), and under `reassoc` multiples of one value are one multiple (`2x + x` is `3x`) and a common factor comes out of a sum (`x*y + x*z` is `x*(y + z)`).
  `arith/floatpoly.rs` is the float normal form: a tree of `addf`/`subf`/`negf`/`mulf` that all say `reassoc` is read as a sum of terms (coefficient times a product of values), like terms and constants
  combine, a common factor is taken out, and it replaces the tree when it has fewer ops (a cancelling term is dropped only under `nnan,ninf,nsz`). It is a normal form, not an e-graph: no search over
  equal forms. Beyond it, `egraph/float.rs` (`float-egraph`, run by `simplify` after the integer graph) is the float e-graph: the `reassoc` ops of one block and type (`addf`, `subf`, `negf`, `mulf`) are
  sums and products of any number of values; the rules keep every form (a sum in a sum, constants folded in the type, a repeated value as a product, a common factor out of two terms, a constant into a
  sum) with a node limit of 40 per op; the cheapest form of each root is taken, shared ops written once, and it replaces the ops only when it makes fewer. A zero (`x - x`) is made only under
  `nnan,ninf,nsz`; a block whose ops do not all carry the same flags is left alone. Over 300 random sums it makes 973 ops (patterns alone) into 939, fewer on 29 and more on none, and the VM gives the same
  answers before and after (`float_tests.rs`). Values of other blocks that a reassoc op of the same flags made are read into the graph (depth 3, at most 48 ops), so a value computed above is known as the sum it is; under `contract` a product and
  the rest of a sum are also a fused `math.fma` node. Not done: a value shared by roots in two blocks is still written in each block (the graph is one block).
- Partial hoisting (an op that some successors compute, not all): on a path that computed it the cost is the same, on one that did not it is one op more. It can only shrink code, never time. LLVM's SimplifyCFG
  speculates cheap ops with thresholds it tunes; a second heuristic here would only fight it.
- Signed division and remainder by constants as shifts: built and measured earlier, the collatz loop was 40% slower in the JIT (LLVM lowers them itself and knows the idioms around them). Not added.
- Optimal sharing: NP-hard; a local search was measured at 0.1% for 5 times the extraction time. Not added.
- Known bits follow a signed remainder by a positive constant and a left or signed right shift by a variable amount (checked on every value at 6 bits); they do not follow a signed division of a number that may be negative.
- The plan is made again once with what it makes taken as free; choosing forms so that the most ops are shared is NP-hard, a local search on it was measured to buy nothing, and this does not claim to solve it.
- LLVM's costs are its relative costs, not cycles; where they are flat (a multiply costs the same as an add on aarch64) the graph does not prefer a shift to a multiply there.

### Other pending items from earlier sessions
- Identify the "linalgo" crate the user mentioned for linear algebra in the VM (none added).
- `future-work.md` memory: ret_ty, elaborator trait, use-def chains, type uniquing, cfg dialect, #const call, VerifyAsmTarget (E077).
- Value-store span-defer interning (lexer perf), not done.
