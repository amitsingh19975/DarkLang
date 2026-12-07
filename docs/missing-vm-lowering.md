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
- [ ] **Postfix `?` (error/option propagation)** and **half-open `a..` ranges** (`crates/frontend/src/desugar/expr.rs:2261`, `crates/frontend/src/check/data.rs:692`)
- [ ] **`e else |err| { ... }` (`NodeKind::Else`)** error/option fallback expression (`crates/frontend/src/desugar/expr.rs:475`)
- [x] **Character literals `'a'` (`NodeKind::Char`) & 4-byte Unicode scalar `char` (`core/char.dk`)** (`u32 within 0..=0x10FFFF` transparent struct with 4-byte `Option(char)` niche, ASCII-to-`u8` fitting, char methods, `#match`/runtime char & range patterns)
- [ ] **Runtime interpolated strings `f"..."`** (currently comptime VM only; runtime fails at `crates/frontend/src/lower/expr.rs:456`)
- [x] **Compile-time forms `#match` and `#for` (`BuiltinForm::CtMatch` / `CtFor`)** (implemented in `check/code.rs`, `comptime/code.rs`, `desugar/mod.rs`)
- [x] **Standalone `fn.ir` functions** (`FuncBuilder::define_from_ir`, `lower/mod.rs`, `comptime/fold.rs` — supports plain, generic `$T: type`, and comptime VM)
- [x] **`using` promoted struct fields & `.Type` reads** (`desugar/expr.rs`, `desugar/mod.rs`, `desugar/pattern.rs`, `comptime/fold.rs`)
- [x] **`for.parallel`, `for.reduce`, and loop `with opts`** (`scf.parallel` + `scf.reduce`, thread-private body allocas, `LoopOptions` / `ParallelOptions`, `dark.unroll` / `dark.vectorize` / `dark.deterministic` / `dark.device` attrs)

### Patterns & Control Flow Edge Cases
- [ ] **Mutable `inout x` pattern bindings** (`crates/frontend/src/desugar/pattern.rs:21`)
- [ ] **Binding or-patterns (`a(x) | b(x)`)** (`crates/frontend/src/desugar/pattern.rs:86`)
- [ ] **Refutable `for` loop patterns** (`crates/frontend/src/desugar/control.rs:227`, `:460`)
- [ ] **Float and constant pattern literals** (`crates/frontend/src/desugar/pattern.rs:151`, `:162`; char & range patterns now supported)
- [ ] **Non-positive counted loop steps** (e.g. descending/negative step ranges at `crates/frontend/src/lower/control.rs:373`)

### Calls, Expressions, Macros & ABI Edge Cases
- [ ] **Spreading non-fixed-size values (`Slice` / `Tuple`) into calls** (`crates/frontend/src/desugar/expr.rs:1363`, `:1700`)
- [ ] **Default arguments in indirect partial calls** (`crates/frontend/src/desugar/expr.rs:1165`)
- [ ] **Runtime `KeyPath` into `@repr(packed)` structs** (`crates/frontend/src/lower/expr.rs:3144`)
- [ ] **`f128` in constant slices, `assert`, and `Dyn` ABI** (`crates/frontend/src/lower/constant.rs:397`, `crates/frontend/src/lower/expr.rs:1524`, `crates/frontend/src/lower/dyn_.rs:28`)
- [ ] **Runtime `#code` quotes & `#run` inside `#code`** (`crates/frontend/src/lower/expr.rs:386`, `crates/frontend/src/desugar/expr.rs:261`)
- [ ] **Custom `fn.syntax` (`Builds::Itself`)**, `NodeKind::Capture` (`e#name`), `NodeKind::Directive`, `NodeKind::Attributed`, and `#known` (`K::HashName` only lowers `#loc` to dummy `0` at `crates/frontend/src/desugar/expr.rs:175`)

---

## 2. Missing Runtime `@compiler(...)` Bindings

These currently fail lowering with `"a function with no body (a compiler binding or fn.ir)"` (`crates/frontend/src/lower/mod.rs:1162`):

### Formatting, I/O & Diagnostics
- [ ] **`Fmt.{int, float, quoted, typeName, stringWrite}`** (`crates/frontend/src/stdlib/core/fmt.dk`)
- [ ] **`Interp.writeTo`** (`crates/frontend/src/stdlib/std/string.dk`)
- [ ] **`Runtime.stdoutWrite`** (`crates/frontend/src/stdlib/std/io.dk`)
- [ ] **Runtime `Loc.{of, file, line, col}`** (wired on comptime VM host; missing runtime lowering)

### Reflection, Dyn & KeyPath
- [ ] **`Witness.dropFn`** (`crates/frontend/src/stdlib/core/dyn.dk:56`)
- [ ] **`KeyPath.info` and `FieldPath.info`** (`crates/frontend/src/stdlib/core/keypath.dk:50`, `:89`)
- [ ] **`Type.info`, `Member.ident`, `Variant.ident`, `Param.ident`, `Type.fn_params`, `Type.fn_result`** (`crates/frontend/src/stdlib/core/reflection.dk:532-592`)

### Procedural Traits, Syntax, Meta & Build
- [ ] **`Requires.*`** procedural trait bindings (`crates/frontend/src/stdlib/core/trait.dk:26-49`)
- [ ] **`{Ident, ShapeId, Builder, Token, Code}.{show, debug}`** (`crates/frontend/src/stdlib/core/syntax.dk`)
- [ ] **Remaining `Meta.*` bindings** (~70 bindings in `crates/frontend/src/stdlib/core/meta.dk`; only `Meta.report` wired)
- [ ] **Remaining `Build.*` bindings** (~35 bindings in `crates/frontend/src/stdlib/core/compiler.dk`)

---

## 3. Comptime DIL VM Gaps (`crates/frontend/src/comptime/`)

- [ ] **Allow `inout`/`out` params, `variadic`, and `ParamKind::Pack` in `try_run_on_vm`** (`crates/frontend/src/comptime/fold.rs:2686-2739`; `Flavour::Ir` now enabled)
- [ ] **Allow zero-run-param generic `$T: type` functions on VM where beneficial** (`crates/frontend/src/comptime/fold.rs:2693`)
- [ ] **Expand `is_vm_runtime_type`** (`crates/frontend/src/comptime/fold.rs:2849-2954`):
  - [ ] Recursive pointer types (currently cut off at depth >= 12)
  - [ ] `Type::Never`
  - [ ] `Type::SomeFn`
  - [ ] Scalable SIMD types (if VM adds scalable vector support)
  - [ ] Structs with deferred `..Schema` splices
- [ ] **Expand `Writer::write` & `Reader::read` marshaling** (`crates/frontend/src/comptime/run.rs:1647-1760`):
  - [ ] `CtPtr::Arena` in `Writer::write` (currently only `CtPtr::Null`)
  - [ ] `CtValue::Function(EntityId)` for `Type::Fn` in `Writer::write`
  - [ ] Wide integers > 128 bits in `Reader::read` (`crates/frontend/src/comptime/run.rs:544`)
  - [ ] `Type::SomeFn` in `Reader`/`Writer`
  - [ ] `write_value_into_arena` support for `MemRef`, `Fn`, `SomeFn`, `Type`, and `Union`

---

## 4. DIL VM & Dialect Gaps (`crates/dil`)

### Core Ops & Value Types
- [ ] **`arith.bitcast` for `f16`/`bf16` <-> `i16` and `f128` <-> `i128`** (`crates/dil/src/parser/dialects/arith/vm.rs:529-542`)
- [ ] **`ub.poison` for multi-dimensional vectors and `complex<T>`** (`crates/dil/src/vm/num.rs:279-290`)
- [ ] **`complex` dialect support for `complex<f80>` and `complex<f128>`** (`crates/dil/src/parser/dialects/complex/mod.rs:346-350`)
- [ ] **`llvm.atomicrmw` / `llvm.cmpxchg` remaining ops & widths**: `nand`, `uinc_wrap`, `udec_wrap`, `usub_cond`, `usub_sat`, and non-1/2/4/8-byte / unaligned cases (`crates/dil/src/parser/dialects/llvm/vm.rs:234-303`)
- [ ] **`vector.mask` beyond `reduction` / `multi_reduction`** (`crates/dil/src/parser/dialects/vector/extra.rs:1433`)
- [ ] **`VerifyLoweredPass` vs `vm_exec` mismatch**: `llvm.inline_asm` (`passes/lower.rs:237`), `layout.*` (`:253`), and `arith.assume_range` (`:190` relies on `check-ranges`) pass verification without direct `vm_exec`

### Partial Dialects (Optional / As-Needed)
- [ ] **`llvm` dialect** (103/357 ops lack lowering & `vm_exec`: EH `invoke`/`landingpad`, coroutines, GC, `va_arg`, `inline_asm`, `indirectbr`)
- [ ] **Partially lowered table dialects**:
  - `acc` (67/68), `tosa` (100/103), `shape` (37/40), `sparse_tensor` (34/37), `emitc` (52/58), `omp` (62/75), `spirv` (202/424)
- *(Hardware/meta dialects intentionally skipped for VM execution: `amdgpu`, `arm_neon/sme/sve`, `nvgpu`, `nvvm`, `rocdl`, `x86`, `xegpu`, `xevm`, `irdl`, `pdl*`, `transform`, `vcix`)*

---

## Already Fixed (Commit `2f6335d`)

- [x] Bytecode `local_alias` miscompilation when `Fast::Shift`/`Fast::Div` falls back to `ExtraOp::Slow` (`crates/dil/src/vm/bc/build.rs`)
- [x] Bytecode `ExtraOp::IToF` double rounding for `bf16`/`f16` (`crates/dil/src/vm/bc/exec.rs`)
- [x] Bytecode top-level `words_of` entry for `Value::Vector` / `Value::Simd` (`crates/dil/src/vm/bc/mod.rs`)
- [x] Comptime DIL VM void function execution (`crates/frontend/src/comptime/fold.rs`)
- [x] Comptime `F128` marshaling from `CtValue::Float`/`Int` (`crates/frontend/src/comptime/run.rs`)
- [x] Infinite recursion / stack overflow on `return` inside `defer` (`crates/frontend/src/desugar/mod.rs`)
- [x] Lexer panic on nested mismatched brackets (`crates/common/src/lexer/engine.rs`)
- [x] Frontend panics on malformed `fn(...)` params (`crates/frontend/src/comptime/fold.rs`) and malformed struct literals (`crates/frontend/src/check/record.rs`)
