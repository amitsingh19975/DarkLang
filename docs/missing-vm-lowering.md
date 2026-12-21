# Missing VM Lowering & Runtime Gaps

Tracking checklist from the full compiler (`crates/frontend`) and DIL VM (`crates/dil`) audit.
Items are organized by area so they can be implemented and checked off one by one.

After completing any item, add coverage to the two-tier differential fuzzer:
- Frontend 3-way differential (Runtime Bytecode == Runtime Tree == Comptime VM): `crates/frontend/tests/fuzz_vm.rs`
- DIL VM CFG differential (Bytecode == Tree): `crates/dil/src/vm/tests.rs`

```bash
# Quick check
cargo test -p dark-lang-dil --lib vm::tests::fuzz_dil_vm_cfg_and_memory_differential
cargo test -p dark-lang-frontend --test fuzz_vm

# Deep stress pass
FUZZ_COUNT=500 FUZZ_SEED=42 cargo test -p dark-lang-dil --lib vm::tests::fuzz_dil_vm_long -- --ignored --nocapture
FUZZ_COUNT=200 FUZZ_SEED=42 cargo test -p dark-lang-frontend --test fuzz_vm -- --ignored --nocapture
```

---

## 1. Frontend Language Constructs (Unlowered / Partially Lowered)

### High-Impact Core Language
- [x] **Error/option propagation `??` (`e ?? fallback`, `e ?? |err| { ... }`, `e ?? return ...`)** and **half-open / stepped ranges (`a..`, `..b`, `..`, `a..b:step`)** (`crates/frontend/src/desugar/pattern.rs`, `crates/frontend/src/stdlib/std/core/range.dk`)
- [x] **Character literals `'a'` (`NodeKind::Char`) & 4-byte Unicode scalar `char` (`core/char.dk`)** (`u32 within 0..=0x10FFFF` transparent struct with 4-byte `Option(char)` niche, ASCII-to-`u8` fitting, char methods, `#match`/runtime char & range patterns)
- [x] **Runtime interpolated strings `f"..."`** (implemented via `desugar_runtime_interp`, `Text`, and `FromInterpolation` in `desugar/expr.rs`, `std/core/fmt.dk`, and `std/string.dk`)
- [x] **Compile-time forms `#match` and `#for` (`BuiltinForm::CtMatch` / `CtFor`)** (implemented in `check/code.rs`, `comptime/code.rs`, `desugar/mod.rs`)
- [x] **Standalone `fn.ir` functions** (`FuncBuilder::define_from_ir`, `lower/mod.rs`, `comptime/fold.rs` — supports plain, generic `$T: type`, and comptime VM)
- [x] **`using` promoted struct fields & `.Type` reads** (`desugar/expr.rs`, `desugar/mod.rs`, `desugar/pattern.rs`, `comptime/fold.rs`)
- [x] **`for.parallel`, `for.reduce`, and loop `with opts`** (`scf.parallel` + `scf.reduce`, thread-private body allocas, `LoopOptions` / `ParallelOptions`, `dark.unroll` / `dark.vectorize` / `dark.deterministic` / `dark.device` attrs)
- [x] **Automatic last-use `@drop`, recursive drop glue, `@drop(.explicit)` linear types, move-aware `defer`, and structural `Copy`/`Move` marker traits** (`desugar/drops.rs`, `lower/typeinfo.rs`, `check/modes.rs`, `core/marker.dk`, `std/box.dk`)

### Patterns & Control Flow Edge Cases
- [x] **Mutable `inout x` pattern bindings** (`match p { Pair.{ x = inout a, .. } => { a += 1 } }`, `crates/frontend/src/desugar/pattern.rs`)
- [x] **Binding or-patterns (`a(x) | b(x)`)** (`crates/frontend/src/desugar/pattern.rs`)
- [x] **Refutable `for` loop patterns** (`for .some(x) in items { ... }` in both iterator and counted/indexed loops, `crates/frontend/src/desugar/control.rs`)
- [x] **Float pattern literals & float range patterns** (`match x { -2.5 => ..., 0.0..=1.0 => ... }`, `crates/frontend/src/desugar/pattern.rs`, `crates/frontend/src/lower/expr.rs`)
- [x] **Constant range/value patterns** (`0..LOW`, `LOW..=HIGH`, `(CONST)`, `crates/frontend/src/check/pattern.rs`, `crates/frontend/src/desugar/pattern.rs`)
- [x] **Non-positive / descending counted loop steps** (`for i in 10..0:-2`, `for i in 5..=1:-1`, `crates/frontend/src/lower/expr.rs`, `crates/frontend/src/lower/control.rs`)

### Calls, Expressions, Macros & ABI Edge Cases
- [x] **Spreading `Tuple` values (`...tup`, `...(a, b)`) into non-variadic and variadic calls** (`crates/frontend/src/check/overload.rs`, `crates/frontend/src/desugar/expr.rs`)
- [x] **Spreading dynamic `Slice` values into mixed variadic calls (`f(1, ...s1, 2, ...s2)`)** (`Kind::VariadicSliceConcat` in `check/overload.rs`, `desugar/expr.rs`, `lower/expr.rs`)
- [x] **Default arguments in indirect partial calls** (unreachable: `Type::Fn` function values carry no parameter defaults; `BoundSlot::Default` is only emitted for direct named callees in `check/closure.rs`)
- [x] **Runtime `KeyPath` into `@repr(packed)` structs** (intentionally rejected by `check_keypath_not_packed` in `check/keypath.rs:678` because `KeyPath` represents a byte offset, while `@repr(packed)` fields live at bit offsets; compile-time `$kp` and direct `x[\Packed.f]` are supported)
- [x] **`f128` in constant slices, `assert`, and `Dyn` ABI** (`crates/frontend/src/lower/constant.rs`, `crates/frontend/src/lower/expr.rs`, `crates/frontend/src/lower/dyn_.rs`)
- [x] **`#run` inside `#code`** (`get_or_create_comptime` in `units/entity.rs` + `check/mod.rs:2411`, `desugar/expr.rs:713`) *(runtime `#code` is intentionally unsupported — `#code` is compile-time only)*
- [x] **Custom `fn.syntax` (`Builds::Itself`)**, `NodeKind::Capture` (`e#name`), `NodeKind::Directive`, `NodeKind::Attributed`, and `#known(p)` (`check/code.rs`, `check/call.rs`, `check/mod.rs`, `comptime/fold.rs`, `desugar/expr.rs`, `desugar/mod.rs`, `syntax/parse/mod.rs`; `#loc` lowered via static location tables in `desugar/expr.rs:622`)

---

## 2. Missing Runtime `@compiler(...)` Bindings

These currently fail lowering with `"a function with no body (a compiler binding or fn.ir)"` (`crates/frontend/src/lower/mod.rs:1249`):

### Formatting, I/O & Diagnostics
- [x] **`Fmt.{int, float, quoted, stringWrite}` & `Interp.writeTo`** (implemented in pure Dark in `std/core/fmt.dk` & `std/string.dk` via `Text` / `Display` / `Debug`)
- [x] **`Fmt.typeName`** (implemented in pure Dark via `self.Info.name.show(inout w, f)` in `std/core/fmt.dk:1626`, plus `extend type` receiver desugaring fix in `desugar/expr.rs`)
- [x] **Stdout/Stderr I/O** (`std.io.{ stdoutWriter, stderrWriter, fdWriter }` in `crates/frontend/src/stdlib/std/io.dk`)
- [x] **Runtime `Loc.{of, file, line, col}`** (implemented via static location tables in `crates/frontend/src/lower/loc.rs`)

### Reflection, Dyn & KeyPath
- [x] **Runtime `Type.info` & `VTable.info`** (flat hot/cold `TypeInfo` schema, `TypeFlags`, static rodata `intern_type_info` in `lower/typeinfo.rs`, and scalar/flag `TypeInfoField` fast-path in `lower/expr.rs:1595-1693`)
- [x] **`Witness.dropFn`** (`crates/frontend/src/stdlib/std/core/dyn.dk:62`, wired through `Kind::DropFn` + `lower_drop_fn` in `lower/typeinfo.rs`)
- [x] **`KeyPath.info` and `FieldPath.info`** (`std/core/keypath.dk`, `lower/typeinfo.rs::build_keypath_member_ct`, `comptime/fold.rs`, `desugar/expr.rs`, `lower/expr.rs`)
- [x] **`Type.fn_params`, `Type.fn_result`** (`std/core/reflection.dk`, `session.rs`, `comptime/fold.rs`)
- [x] **`Member.ident`, `Variant.ident`, `Param.ident`** (`CtValue::Ident` in `comptime/value.rs`, `comptime/host.rs`, `comptime/expansion.rs`, `check/record.rs`, `desugar/mod.rs`)

### Procedural Traits, Syntax, Meta & Build
- [x] **`Requires.*`** procedural trait bindings (compile-time-only opaque trait builder handled declaratively by `traits::builder` in `crates/frontend/src/types/traits.rs`)
- [x] **`{Ident, ShapeId, Builder, Token, Code}.{show, debug}`** (implemented in pure Dark in `crates/frontend/src/stdlib/std/core/syntax.dk` + `@compiler(Ident.text)` in `session.rs` / `comptime/host.rs`)
- [x] **Remaining `Meta.*` bindings** (`Meta.report`, `Meta.declOf`, `Meta.Decl.*`, `Meta.MemberDecl.*`, `Meta.Signature.{paramsType, paramNames}`, `Meta.{decl, value, type, info, members, sig, size, align, body, locals, facts}`, `Meta.Body.*`, `Meta.Facts.{has, why}`, `Meta.CallNode.args`, `Meta.MemberNode.nameSpan`, `Meta.All.items`, `Meta.Ir.text`, and all pure-Dark `.show` methods wired; obsolete `.debug` methods removed)
- [x] **Remaining `Build.*` bindings** (`Build.Job.*`, `Build.Command.*`, `Build.Package.*`, `Build.Args.*`, `Build.Result.*`, `Build.Artifact.*`, `Build.projectRoot`, `Build.fail`, and `Build.Runnable.show` wired across `header.rs`, `comptime/host.rs`, and pure Dark `std/core/compiler.dk`)

---

## 3. Comptime DIL VM Gaps (`crates/frontend/src/comptime/`)

- [x] **Automatic DIL VM execution across all compile-time positions** (top-level & local `::`, `[N]T`, `[D0, D1]T`, generic const args, `within` bounds, enum discriminants, `@static`, `#if`, `#match`, `#for`, `#insert`, call-site `$` const args — no `#run` wrapper needed)
- [x] **Zero-run-param generic functions, extension static methods, and `@compiler(...)` bindings by entity ID** (`crates/frontend/src/comptime/fold.rs`, `crates/frontend/src/comptime/host.rs`)
- [x] **Cycle-safe iterative type walks & VM marshaling** (`is_vm_runtime_type`, `write_type_record`, `Reader::read`, `Writer::write` all use iterative `Vec`/`SmallVec` worklists with zero-alloc/zero-clone leaf fast paths)
- [x] **Allow `variadic` (`...xs: T`, `...[N] xs: T`, spreads, trailing named args) in `try_run_on_vm`** (`crates/frontend/src/comptime/fold.rs`)
- [x] **Allow `ParamKind::Pack` (`...xs: T`, `...[N] xs: T`, `...[$N] xs: T`, `...[_] xs: T`) in `try_run_on_vm` and `call_loaded_fn`** (`crates/frontend/src/comptime/fold.rs`, `crates/frontend/src/comptime/run.rs`)
- [x] **Allow `inout`/`out` params in direct top-level `try_run_on_vm` calls** (`crates/frontend/src/comptime/fold.rs`, `crates/frontend/src/comptime/run.rs`)
- [x] **Expand `is_vm_runtime_type`** (`crates/frontend/src/comptime/fold.rs`):
  - [x] Recursive pointer types (cycle-detecting iterative worklist, no depth cutoff)
  - [x] `Type::Never`
  - [x] `Type::SomeFn` (`closure_captures` by-val check in `crates/frontend/src/comptime/fold.rs`)
  - [x] Scalable SIMD types (backed by DIL VM `memory::vscale()`, `vector/vm.rs`, and `vm/lane.rs`)
  - [x] Structs with deferred `..Schema` splices (`self.s.resolve_record_fields_cached` in `crates/frontend/src/comptime/fold.rs`)
- [x] **Expand `Writer::write` & `Reader::read` marshaling** (`crates/frontend/src/comptime/run.rs`):
  - [x] `CtPtr::Arena` in `Writer::write` (`write_arena` with relocation patching in `crates/frontend/src/comptime/run.rs`)
  - [x] `CtValue::Function(EntityId)` for `Type::Fn` in `Writer::write` (both thin pointers and synthesized VM closure wrappers in `crates/frontend/src/comptime/run.rs` + `fold.rs`)
  - [x] Wide integers > 128 bits in `Reader::read` & `Writer::write` (`CtValue::WideInt(Arc<IntValue>)` in `comptime/value.rs`, `comptime/run.rs`, `lower/constant.rs`, `dil/src/builder/attr.rs`)
  - [x] `Type::SomeFn` in `Reader`/`Writer` & constant lowering (`CtValue::SomeFn` in `comptime/value.rs`, `comptime/run.rs`, `lower/constant.rs`)
  - [x] `write_value_into_arena` support for `MemRef`, `Fn`, `Type`, and `Union` (`crates/frontend/src/comptime/run.rs`)

---

## 4. DIL VM & Dialect Gaps (`crates/dil`)

### Core Ops & Value Types
- [x] **`arith.bitcast` for `f16`/`bf16` <-> `i16` and `f128` <-> `i128`** (`crates/dil/src/parser/dialects/arith/vm.rs:532-565`)
- [x] **`ub.poison` for multi-dimensional vectors and `complex<T>`** (`crates/dil/src/vm/num.rs`)
- [x] **`complex` dialect support for `complex<f80>` and `complex<f128>`** (`crates/dil/src/parser/dialects/complex/mod.rs`)
- [x] **`llvm.atomicrmw` remaining ops (`nand`, `uinc_wrap`, `udec_wrap`, `usub_cond`, `usub_sat`)** (`crates/dil/src/parser/dialects/llvm/vm.rs`)
- [x] **`vector.mask` for `vector.transfer_read` and `vector.transfer_write`** (`crates/dil/src/parser/dialects/vector/extra.rs`, `vector/vm.rs`)
- [x] **`arith.assume_range` direct `vm_exec`** (`crates/dil/src/parser/dialects/arith/vm.rs`)
- [x] **`VerifyLoweredPass` vs `vm_exec` mismatch**: added direct `vm_exec` for all 6 `layout.*` ops in `crates/dil/src/parser/dialects/aggregate/vm.rs` and on-demand `AsmJit` execution for `llvm.inline_asm` in `crates/dil/src/vm/asm.rs` + `crates/dil/src/parser/dialects/llvm/vm.rs`

### Partial Dialects (Optional / As-Needed)
- [ ] **`llvm` dialect** (103/357 ops lack lowering & `vm_exec`: EH `invoke`/`landingpad`, coroutines, GC, `va_arg`, `inline_asm`, `indirectbr`)
- [ ] **Partially lowered table dialects**:
  - `acc` (67/68), `tosa` (100/103), `shape` (37/40), `sparse_tensor` (34/37), `emitc` (52/58), `omp` (62/75), `spirv` (202/424)
- *(Hardware/meta dialects intentionally skipped for VM execution: `amdgpu`, `arm_neon/sme/sve`, `nvgpu`, `nvvm`, `rocdl`, `x86`, `xegpu`, `xevm`, `irdl`, `pdl*`, `transform`, `vcix`)*

---

## Recently Completed & Fixed

### Commits `cce8259b`–current
- [x] Return-inferred `$T: type` omission (`zeroed()`, `xs.collect()`), nested placeholder function composition (`f(g(_))`, `xs.map(f(g(_)))`), and `g(f(_))` RHS composition in `rewrite` rules (`std.core.iter.compose`, replacing `map2InPlace` in `Vec`/`Deque`)
- [x] Suffixed literal patterns (`32u8`, `-10i8 ..= -1i8`, `-1.5f32`) in pattern checking and desugaring, plus pluggable `PpmRenderer` + Mandelbrot mode in `examples/ui`
- [x] Completed Section 1: `e#name` captures (`NodeKind::Capture`), `#known(p)` on `$$` bake params, `NodeKind::Attributed`, `NodeKind::Directive`, and end-to-end custom `fn.syntax` verification
- [x] Completed Sections 2, 3 & Core 4: remaining `Meta.*` and `Build.*` bindings (and removed obsolete `.debug` methods), top-level `inout`/`out` & scalable SIMD in comptime VM (`try_run_on_vm` / `is_vm_runtime_type`), and direct `vm_exec` for all 6 `layout.*` ops + on-demand `AsmJit` execution for `llvm.inline_asm`

### Commits `a47d4ecb`–`e92ee9f3`
- [x] Runtime `Type.info` & `VTable.info` with flat hot/cold `TypeInfo` schema, `TypeFlags`, and static rodata `intern_type_info` (`crates/frontend/src/lower/typeinfo.rs`)
- [x] Automatic last-use `@drop`, recursive drop glue (with `DropGlueKind::Enum` early return fix), method-only `@drop(.explicit)` linear checking, move-aware `defer`, and `std.box.Box(T)` (`crates/frontend/src/desugar/drops.rs`, `crates/frontend/src/check/modes.rs`, `crates/frontend/src/lower/typeinfo.rs`)
- [x] Structural `Copy`/`Move` (`: ~Copy`, `: ~Move`) and basic marker traits (`Sized`, `NeedsDrop`, `Pod`, `Zst`, `Clone`, `ZeroValid`, `NoPadding`, `AllBitPatternsValid`) (`crates/frontend/src/stdlib/core/marker.dk`, `crates/frontend/src/types/header.rs`, `crates/frontend/src/types/layout.rs`)
- [x] Mode-polymorphic traits (`Deref`/`Index`/`View`/`Iterable`), `Ptr.of`, `builtin.unreachable`, `core.mem` safe cast/bulk/SIMD ops, `core.error`, and AOT CLI compilation
- [x] Fixed infinite fixed-point oscillation in DIL ownership `Flow::set_loans`/`set_leaves` (`5f7246cf`), LLVM hint UB & full-slot drop guard (`50792878`), and compiler performance audit across `BufferizePass`, `TypeTable` caches, `drops.rs`, `modes.rs`, and `typeinfo.rs` (`e92ee9f3`)

### Commit `2f6335d`
- [x] Bytecode `local_alias` miscompilation when `Fast::Shift`/`Fast::Div` falls back to `ExtraOp::Slow` (`crates/dil/src/vm/bc/build.rs`)
- [x] Bytecode `ExtraOp::IToF` double rounding for `bf16`/`f16` (`crates/dil/src/vm/bc/exec.rs`)
- [x] Bytecode top-level `words_of` entry for `Value::Vector` / `Value::Simd` (`crates/dil/src/vm/bc/mod.rs`)
- [x] Comptime DIL VM void function execution (`crates/frontend/src/comptime/fold.rs`)
- [x] Comptime `F128` marshaling from `CtValue::Float`/`Int` (`crates/frontend/src/comptime/run.rs`)
- [x] Infinite recursion / stack overflow on `return` inside `defer` (`crates/frontend/src/desugar/mod.rs`)
- [x] Lexer panic on nested mismatched brackets (`crates/common/src/lexer/engine.rs`)
- [x] Frontend panics on malformed `fn(...)` params (`crates/frontend/src/comptime/fold.rs`) and malformed struct literals (`crates/frontend/src/check/record.rs`)
- [x] Multi-backend `dark-lang-jit-asm` crate (`aarch64`, `x86_64`, `riscv64`) with scalar (`i64`, narrow `BinN`/`CmpN`/`Cast`, `sext64`, `f64`/`f32`, IEEE `fcmp64`) + 128-bit SIMD ops (`I32x4`, `I64x2`, `F32x4`, `F64x2` on NEON, SSE, RVV), leaf register pinning across `alloca`, zero-alloc stack/TLS register files, and direct-threaded/superinstruction/baseline-JIT bytecode VM tiers (`crates/jit-asm`, `crates/dil/src/vm/bc/`)
- [x] Comptime `fn.op` / `fn.op.prefix` dispatch through cached VM bodies (`try_eval_fn_op`, inline `$T` binders in `try_run_on_vm`), typed `K::Block`/`If`/`Match` VM routing in `fold_expected_raw`, removed hardcoded `fold_float_arith`, replaced the 26-name `is_bootstrap_type_fn` list with a structural `core` bootstrap check, and replaced raw operator string matches with interned `Common` `IdentifierId`s (`crates/frontend/src/ids.rs`, `crates/frontend/src/comptime/fold.rs`)
