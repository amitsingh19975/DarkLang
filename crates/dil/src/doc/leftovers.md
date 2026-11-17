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

Built: an e-graph for the integer arithmetic of a block (one graph per block and integer type, 1 to 128 bits): flat associative-commutative nodes
over sorted multisets, `Neg`, shifts, constants, leaves. Rules: the rows of `arith/algebra.rs` (identity, absorbing, idempotent, `x ^ x`), flattening,
distributing a product over a sum, factoring a common factor out of a sum, `x * 2^k` as a shift, `x + x` as a product. Extraction by a cost model
(product 3, max/min 2, the rest 1), a plan that emits only when the whole graph gets cheaper. Tests: every plan equals the input on random numbers at
1, 4, 8, 32, 64 and 128 bits; the VM gives the same answers before and after on 80 random functions.

Measured (200 random i32 expressions, depth 4, release): cost as written 1873, after `simplify` 1532, after `egraph` + `simplify` 1386; cheaper than `simplify`
on 67, equal on 133, dearer on 0; about 0.9 ms per graph. The first version took 15 s for the 200 (4000 nodes, 10 rounds), then 306 ms with tuned limits, now 173 ms
with a better result. What made it fast, in order of effect:
- **One form per operand when flattening and distributing** (`flattest`): a class holds several equal forms, and using every one makes the rewrites of a node the
  product of the forms of its operands; one is enough because they are the same value. This turned the rewrites of a round from thousands into hundreds.
- **Staged rules**: folding, identities, flattening and strength run until they find nothing new, and only then distributing and factoring, then the first ones again.
- **Version stamps**: a class carries the round it last changed in, a node the round it was made in; a round looks only at classes that changed or read one that did.
  (This one is worth little: 10% on its own, the rewrites that remain are new ones.)
- **Bounds on what is found**: no more rewrites than fit in the graph, and at most 64 from one node.
- **A node limit proportional to the input** (32 times, at least 400, at most 20000) and 8 rounds. 64 times and 16 rounds finds 1% more for 5 times the time.
`measure_scaling` shows the time per input node flat (60 to 78 us) from 64 to 512 leaves: linear in the input, and bounded by the node limit above that.
`cargo test --release -p dark-lang-dil --lib egraph -- --include-ignored --nocapture` prints the tables.

Not done:
- In `simplify` since 2026-11-17 (the patterns, then the e-graph, then the patterns again if it changed anything). Checked against the kept `perf` numbers: every workload within noise. A real program as a compile-time benchmark would tell more than random trees.
- `rebuild` still walks the whole graph each round (a tenth of the time); parent lists would make it touch only what a merge changed.
- A block with more than a few hundred ops in one graph reaches the node limit before the rules finish, so its far parts get less than its near parts.
- One block at a time; a value of another block is a leaf. Division and remainder (they may trap), comparisons, `select`, casts and floats are leaves.
- The cost of a class is a tree cost (a shared operand is counted for each user); sharing is only found when two roots need the same class.
- The cost model is a guess (cycles of a typical core), not a target's table.
- No analysis of ranges or known bits; `x & 255` of a value known to be below 256 is not seen.

### Other pending items from earlier sessions
- Identify the "linalgo" crate the user mentioned for linear algebra in the VM (none added).
- `future-work.md` memory: ret_ty, elaborator trait, use-def chains, type uniquing, cfg dialect, #const call, VerifyAsmTarget (E077).
- Value-store span-defer interning (lexer perf), not done.
