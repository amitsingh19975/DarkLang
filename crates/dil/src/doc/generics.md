# Generics (rewrite: design, not built)

Status: **stage 1 built** (2026-11-28): positional parameters and the `gen` dialect with its meaning table and bound checks. Stages 2 to 5
are proposed. This replaces the current generics (`Type::Generic` tied to its owner op, `type.def` applications, `type.if`, the `specialize`
pass that clones `@f$i32`, universal parameters checked at each instance); the old parts stay until their stage replaces them.

## Goals

1. A generic function is checked **once**, where it is written. A call that breaks a bound is an error at the call; an instance never fails.
2. A generic body is **optimized once**, generically, in DIL and in MLIR; an instance only redoes what its types change.
3. The same model in **both IRs**: the VM specializes in DIL, native code (JIT, binaries) specializes in MLIR after MLIR's own passes.
4. Instances with the same layout and operations are **one function**.

## The model

### Type parameters are positions, not ops (built)

```text
func.func @sum<T: numeric>(%xs: memref<?xT>) -> T
```

A type parameter is `Type::Generic(GenericVar { index })`, the `index`th parameter of the **nearest enclosing generic header**, written by
its name as before (`T`; the name is only for printing). It names no op, so cloning, inlining and moving a body need no remapping:
instantiating is replacing position `i` by the `i`th argument. A value parameter (`N: index`) is a position too, used where a constant goes.

- **Which header**: `Module::enclosing_generic(ctx, op)` is the op itself or the nearest op around it with a `generics` attribute. The
  lookups take it explicitly (`declared_constraint`, `declared_sites`, `generic_param_name`); the printer tracks the generic symbol it is
  writing, the converter answers from the header in scope, and the builder keeps the `type.def`s being built.
- **Unification**: a callee's `T` and a caller's own `T` are the same type now, so `unify` binds a parameter even when the types are equal
  (to the caller's parameter); only a pattern with no parameter in it is done when it equals what it is matched against.
- `.dilm` writes a parameter as its position alone.

`type.def @pair<T> = tuple<!T, !T>` is a type function: `@pair<i32>` is reduced to `tuple<i32, i32>` when it is written. Only a recursive
definition stays applied (`@list<!T>`), as now.

### Operations on a parameter: the `gen` dialect (built: `parser/dialects/generic`)

A body applies `gen` ops to a parameter, which say what is done, not how:

```text
%z = gen.zero : T
%s = gen.add %a, %b : T                  // arith.addi or arith.addf, chosen per instance
%c = gen.lt %a, %b : T                   // cmpi slt or cmpf olt, by T's kind; also eq, ne, le, gt, ge
%w = gen.cast %a : T to f64              // extsi, trunci, sitofp, fptosi, extf, truncf
%r = gen.call @Shape::area(%s) : (T) -> f64      // later: a trait function, the satisfying type's own, per instance
```

The ops: `add sub mul div rem neg and or xor shl shr eq ne lt le gt ge zero one cast`. A comparison is an op of its own (no predicate
attribute), so all of them are declarative. The table is `meaning(op, kind)` and `cast_meaning(ctx, from, to)`; an integer is signed for
the comparisons, division, remainder and right shift (an unsigned one is open).

- Each `gen` op has a **meaning per kind** (integer, float, a type with a trait implementation), held in one table. Specializing replaces it
  by the concrete op: `gen.add : i32` is `arith.addi`, `: f32` is `arith.addf`, `: @point` is a call to its `+`.
- The `gen` ops are pure and carry their algebra (`add` commutes and associates for integers, not for floats unless fast-math), so the
  generic optimizer folds, reassociates where allowed, and CSEs them without knowing `T`.
- **There is no `type.if`.** A choice by type is a trait function (`gen.call`), whose implementations differ per type. A choice that is truly
  local is `gen.select_kind {integer = ^a, float = ^b}`, resolved at specialization; it exists for the stdlib's leaves and is rare. Both
  wait for `trait.impl` (open); `type.if` keeps working until then.

### Bounds: traits as sets of required `gen` operations (built)

```text
gen.trait @numeric = [add, sub, mul, eq, ord, zero, one]          // the operations a type must give a meaning to
func.func @sum<T: numeric>(...)
```

A bound is a list of what the type must provide. The body may use exactly that: using `gen.div` on a `T: numeric` is an error **at the op,
where the function is written** (`E241`, in `verify-types`). `integer` gives every operation, `float` and `number` all but the bit ones,
`type` none; a `type.trait` gives what all its kinds have; an unbounded `<T>` gives everything until universal parameters are removed. On a
concrete type a `gen` op needs a meaning (`E243`); an unknown name in a `gen.trait` is `E242`. A `gen.trait` is registered when it is
converted, and one that came from a `.dilm` is found in the module. Trait functions in a bound (`fn @area : (Self) -> f64`) come with
`trait.impl`. There are no universal parameters (`<T>` that accepts anything until an instance fails): a parameter with
no bound can only be moved, copied and passed on. A call whose types don't satisfy the bound is an error at the call, naming what is missing.

## Specialization

### Key: the layout class, not the type

An instance is keyed by what its code depends on: for each parameter, its **layout class** (size, alignment, register class) and the
implementations the body's `gen` ops select. `Range(u8, 1, 9)` and `Range(u8, 1, 10)` share the `u8` instance; `i32` and `u32` share one
when the body only adds and compares for equality; two `T`s whose instances are the same IR share one function, named by the hash of the key
(`@sum$7f3a…`, with the readable types in a debug attribute).

### Incremental: only what `T` touches

The generic body has been optimized. Specializing substitutes the parameters, rewrites the `gen` ops to concrete ops, and then runs only the
**cheap concrete passes** (constant folding of what became constant, peepholes on the new ops, the target checks) on the ops that changed,
by the event log the pass framework already keeps. A full optimizing round is not repeated per instance.

### In DIL (for the VM)

`specialize` (rewritten): calls with concrete types get instances, as above; generic functions nothing reaches are dropped
(`erase-generics`). The VM's pipeline (`VM_CHECKS`) keeps running it, so the VM only ever runs concrete code.

### In MLIR (for the JIT and binaries)

A C++ dialect in `crates/mlir/shim`, defined with ODS and built by `build.rs` through TableGen:

- `!gen.param<i>` (implements `MemRefElementTypeInterface`, so `memref<?x!gen.param<0>>` is valid), the `gen` ops above, and
  `gen.func`-level generic headers as an attribute on `func.func`.
- DIL's generic functions are converted to it instead of being specialized first; MLIR's own passes (canonicalize, CSE, inline, the affine
  loop passes) then run once on the generic body.
- `gen-specialize`, a C++ pass, makes the instances (same key, same rewrite table) before `convert-to-llvm`. The LLVM dialect and LLVM never
  see a parameter.
- A `.dilm` keeps a generic function as DIL (for the VM and for programs that specialize in DIL) **and** as MLIR `gen` bytecode (for native
  code, already optimized generically).

## What changes, by stage

1. **Model and syntax** (built): positional parameters, the `gen` dialect and its table, `gen.trait`, bounds checked at the op; the parser,
   converter, printer and `.dilm` codec. The builder makes `gen` ops with its generic `op` call; typed helpers come with stage 2. The old
   forms keep working until stage 5.
2. **DIL specialization**: layout-class keys, hash names, incremental concrete passes; VM parity tests (every generic test run on the VM and,
   through the old path, natively).
3. **MLIR dialect**: the C++ `gen` dialect, TableGen in `build.rs`, conversion from DIL `gen`, round-trip and verifier tests.
4. **MLIR specialization and native code**: `gen-specialize`, the JIT pipeline, `.dilm` MLIR payloads for generic items; tests that the VM and
   native code agree on every generic test.
5. **Removal**: `Type::Generic(owner, index)`, `type.if`, the old `specialize`, universal parameters, E154/E155 as they are; the docs
   (`types.md`, `verify.md`, `differences.md`, `leftovers.md`) and the tests move to the new forms.

Each stage is its own commit and leaves every existing test passing.

## Open

- The header's spelling: `<T: numeric>` as now, or another.
- Unsigned integers in the meaning table (`gen.lt` is `slt` on the IR's signless integers).
- The full list of `gen` ops and of builtin traits (`numeric`, `integer`, `float`, `ordered`, `bits`).
- How a user type gives a `gen` op a meaning (`trait.impl @point : numeric { add = @point_add, ... }`).
- Value parameters beyond `index` (a `bool`, an enum) and their use in `gen.select_kind`.
