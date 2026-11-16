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

- The VM returns only the first value of a multi-result `func.return`; `Fast::Call` keeps one result.
- Returning the result of a call that was given an owned tensor hits E169 in the ownership pass (plain tensors too).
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
- `Module::absorb_module(ctx, other, alias)` makes `other` a nested `module @alias` of this module. Both must be lexed with the context's value store (`Context::value_store`; `vm::parse_module` does it); the cli, the mlir frontend and the builder still make their own store, so a module of theirs is refused (`AbsorbError::OtherValueStore`).
- Refused: modules with assembly operands (`asm.*`), with ops that hold a dialect payload (`Op::payload`), and with functions made by `Module::add_func`.
- Spans are dropped from absorbed ops, values and attributes; each op that had one gets a `Loc::Source` of the other buffer (the context's `SourceRegistry`), so messages still show the other file. Errors inside the absorbed text point at the line, not at a token.
- A source that calls into a module made apart converts on its own: the unresolved name is reported later, by `verify-structure`, once the modules are one.
- The JIT (`Tiering::start`) still takes source text, so a unit made by absorbing runs in the VM; running one natively needs the tiering to start from a `Module`.

### `.dilm` files (`ir/dilm/`)
- Written: `dilm::write(ctx, module)` (our IR) and `write_with(…, Payload::Mlir, lowered)`; read: `DilmFile::open` (index only), `Module::link_dilm(ctx, file, alias, Roots::Referenced | All)` reads only the items the module reaches (by `@alias::@name` and by the references of the items read). Each item has a content hash (`Module::item_hash`) that ignores value names, block labels, the root's name, attribute order and positions.
- MLIR payload (`crates/mlir/src/dilm.rs`): `dilm::write(context, ctx, module)` compiles the module through the MLIR path, builds each non-generic function alone and writes MLIR bytecode (before the lowering to `llvm`); generic functions and non-functions stay IR in the same file (the payload is per item). `dilm::read`/`add_to_jit` parse the items reached from the roots, rename their symbols to `alias::name` and add them to an `OrcJit`. Linking an MLIR item into a `Module` is refused (`WrongPayload`), so a program that imports an MLIR file is compiled by the MLIR path and the program names what it uses through a stub (`module @lib { func.func private @f(i64) -> i64 }`).
- Not in the MLIR codec yet: static data (`llvm.mlir.global`) and `memref.global` of an item are declared, not carried; a generic function an MLIR program calls has to be linked as IR and specialized by the importer, which needs the IR path in the same program; the JIT does not read a file lazily (the roots are named by the caller); the function of an item is lowered with the importer's `jit::lower` pipeline.
- The items are our own binary encoding, not text; refused at write time: ops or types that hold data of their dialect (`payload`), assembly regions, a value or `type.def` or generic parameter used from outside the item, a top-level op that defines no symbol.
- A file is read only by a compiler with the same `FORMAT_VERSION` (the compiler string is recorded, not checked); there are no upgraders, no edition checks, no dialect versions yet; the dialect names are checked against the registry.
- Always the body: no declaration-only import, no pre-built VM bytecode or native code in the file.
- Source positions: an item carries one range (file, line, col), every op of it gets that location; a diagnostic names the range, and shows the line only when the file can be read from disk.

### Other pending items from earlier sessions
- Identify the "linalgo" crate the user mentioned for linear algebra in the VM (none added).
- `future-work.md` memory: ret_ty, elaborator trait, use-def chains, type uniquing, cfg dialect, #const call, VerifyAsmTarget (E077).
- Value-store span-defer interning (lexer perf), not done.
