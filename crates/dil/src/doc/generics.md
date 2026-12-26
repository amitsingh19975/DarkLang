# Generics (rewrite)

Status: **stages 1 to 5 built** (2026-11-28): positional parameters, the `gen` dialect with its meaning table and bound checks,
specialization in DIL that lowers `gen` ops per instance, the MLIR `gen` dialect that a generic DIL function is built into,
`gen-specialize` in MLIR, run by the JIT, and the old forms removed (`type.if`, universal parameters, concrete ops on a parameter,
the instantiation checks), and the header replaced by parameters written where they are used (`!gen.t<0: number>`, `#gen.v<1>`).
The native path specializes in MLIR: DIL makes instances only of the generic functions MLIR cannot hold generically (see "The native
path" below). A `.dilm` keeps a generic function as DIL and, when MLIR can hold it, as MLIR `gen` bytecode too.

## Goals

1. A generic function is checked **once**, where it is written. A call that breaks a bound is an error at the call; an instance never fails.
2. A generic body is **optimized once**, generically, in DIL and in MLIR; an instance only redoes what its types change.
3. The same model in **both IRs**: the VM specializes in DIL, native code (JIT, binaries) specializes in MLIR after MLIR's own passes.
4. Instances with the same layout and operations are **one function**.

## The model

### Parameters are written where they are used (built)

```text
!T = !gen.t<0: numeric>                              the type parameter at position 0, bounded by `numeric`
func.func @sum(%xs: memref<?x!T>) -> !T              no header: the signature's parameters are the function's
func.func @lanes(%v: vector<#gen.v<1>x!T>) -> !T     `#gen.v<1>`: the value parameter at position 1, an `index`
type.def @pair = tuple<!gen.t<0>, !gen.t<0>>        `!gen.t<0>` is bounded by `type`
```

As in MLIR, a parameter is a type of its own, written where it is used: `!gen.t<i: trait>` is a type parameter (`!gen.t<i>` is bounded by
`type`), `#gen.v<i>` a value parameter (an `index`; `#gen.v<i: i32>` for another integer), as a dimension (`tensor<#gen.v<1>x4x!T>`) or as an
argument of an application (`@matrix<!T, #gen.v<1>>`). There is no header: a function's parameters are the ones its signature uses (a
`type.def`'s, the ones its body uses), and the converter records them in the `generics` attribute, which is what makes the op generic. A
position nothing uses is a type parameter bounded by `type`; explicit arguments (`@f<i32, f32>`) give every position, in order.

- **The bound is on every use.** `Type::Generic(GenericVar { index, bound })`: the position and its bound (a trait, or the type of a value),
  so a use stands alone, the printer writes it back as it was written, and a check reads the bound from the parameter itself. Every use
  of a position carries the same bound (`E246` otherwise); an alias names it once (`!T = !gen.t<0: number>`). A malformed one is `E245`.
- **Positions, not ops.** A parameter names no op, so cloning, inlining and moving a body need no remapping: instantiating is replacing
  position `i` by the `i`th argument (bindings are by position). `Module::enclosing_generic(ctx, op)` is the op itself or the nearest op
  around it with a `generics` attribute.
- **Unification**: a callee's `!gen.t<0>` and a caller's own are the same type, so `unify` binds a parameter even when the types are equal
  (to the caller's parameter); only a pattern with no parameter in it is done when it equals what it is matched against.
- `.dilm` writes a parameter as its position and its bound (format 7).

`type.def @pair = tuple<!gen.t<0>, !gen.t<0>>` is a type function: `@pair<i32>` is reduced to `tuple<i32, i32>` when it is written. Only a
recursive definition stays applied (`@list<!gen.t<0>>`).

### Operations on a parameter: the `gen` dialect (built: `parser/dialects/generic`)

A body applies `gen` ops to a parameter, which say what is done, not how:

```text
%z = gen.zero : !T
%s = gen.add %a, %b : !T                 // arith.addi or arith.addf, chosen per instance
%c = gen.lt %a, %b : !T                  // cmpi slt or cmpf olt, by the kind of !T; also eq, ne, le, gt, ge
%w = gen.cast %a : !T to f64             // extsi, trunci, sitofp, fptosi, extf, truncf
%u = gen.cast %a {unsigned} : !T to i64  // the integer side unsigned: extui, uitofp, fptoui
%r = gen.call @Shape::area(%s) : (!T) -> f64     // later: a trait function, the satisfying type's own, per instance
```

The ops: `add sub mul div rem neg and or xor shl shr eq ne lt le gt ge zero one cast sizeof alignof`. A comparison is an op of its own (no predicate
attribute), so all of them are declarative. The table is `meaning(op, kind)` / `meaning_with_sign(op, kind, unsigned)` and `cast_meaning(ctx, from, to, unsigned)`; an integer is signed by default for
the comparisons, division, remainder and right shift, and `{unsigned}` selects the unsigned integer ops (`divui`, `remui`, `shrui`, `ult`, `ule`, `ugt`, `uge`) in both DIL and MLIR (`gen-specialize`). A cast says it itself: `gen.cast {unsigned}` takes its
integer side as unsigned (`cast_meaning(ctx, from, to, unsigned)`, which the MLIR specializer asks too). `gen.sizeof : !T` and `gen.alignof : !T` return `index` and lower to `arith.constant` via DIL's `layout_of`/`layout_for` rules in both DIL and MLIR.

#### Dropping a value: `gen.drop` (built)

A body shared by every type cannot know whether a `T` has a drop function, has nothing to drop, or may not be dropped at all. It says only
that it is done with the value, and the call that makes the instance says what that takes:

```text
func.func @eat(%x: !gen.t<0>) {
  gen.drop %x : !gen.t<0>                                 // also `gen.drop %x, %context : !gen.t<0>`
  func.return
}
func.call @eat(%a) {drops = [@drop_noisy]} : (!noisy) -> ()   // one entry per type parameter
```

| `drops` entry | the instance's `gen.drop` |
| --- | --- |
| a symbol | calls it with the operands (the value, then the context) |
| `unit`, or no `drops` | is erased |
| `"explicit"` | is refused (`E388` in `verify-dialects`; `gen-specialize` fails): the value has to be consumed by hand |

- Specialization writes the entry into the op (`fn`) and hands `drops` on to the generic calls inside the body, so it reaches any depth.
  Instances are keyed by `drops` as well as by types: two types of one layout with different drop functions do not share.
- `thread-context` gives a `gen.drop` in a function that has a context that context as an operand, so the drop function reads the caller's.
- `gen.drop` is not pure: no pass removes it as unused. Every bound allows it. A generic call that says `drops` is not inlined.
- The front end places it with its ordinary drop placement, wherever it would drop a `T` of its own, and never for a `T` bounded by `Copy`.

- **Frontend specialization hooks (`SpecializeHook`)**: frontends can register a `SpecializeHook` on DIL's `Context` (`generic::register_specialize_hook`) to observe or customize per-instance lowering (`on_specialize`), override `gen` op meanings (`meaning`), or opt specific generic functions into DIL-side specialization (`keep_for_mlir`).
- **Typed DIL builder (`GenOps`)**: `crates/dil/src/builder/dialects/generic.rs` provides typed builder methods (`gen_add`, …, `gen_sizeof`, `gen_alignof`) in `builder::prelude`.

- Each `gen` op has a **meaning per kind** (integer, float, a type with a trait implementation), held in one table. Specializing replaces it
  by the concrete op: `gen.add : i32` is `arith.addi`, `: f32` is `arith.addf`, `: @point` is a call to its `+`.
- The `gen` ops are pure and carry their algebra (`add` commutes and associates for integers, not for floats unless fast-math), so the
  generic optimizer folds, reassociates where allowed, and CSEs them without knowing `T`.
- **There is no `type.if`.** A choice by type is a trait function (`gen.call`), whose implementations differ per type. A choice that is truly
  local is `gen.select_kind {integer = ^a, float = ^b}`, resolved at specialization; it exists for the stdlib's leaves and is rare. Both
  wait for `trait.impl` (open); until then a body has no choice by type.

### Bounds: traits as sets of required `gen` operations (built)

```text
gen.trait @numeric = [add, sub, mul, eq, ord, zero, one]          // the operations a type must give a meaning to
func.func @sum(%a: !gen.t<0: numeric>, ...)
```

A bound is a list of what the type must provide. The body may use exactly that: using `gen.and` on a `!gen.t<0: numeric>` is an error **at
the op, where the function is written** (`E241`, in `verify-types`). `integer` gives every operation, `float` and `number` all but the bit
ones, `type` none; a `type.trait` gives what all its kinds have; `!gen.t<0>` is bounded by `type`. A concrete op on a parameter
(`arith.addi` on `!gen.t<0: integer>`) is `E244`, which names the `gen` op to use. On a concrete type a `gen` op needs a meaning (`E243`); an unknown name in a
`gen.trait` is `E242`. A `gen.trait` is registered when it is
converted, and one that came from a `.dilm` is found in the module. Trait functions in a bound (`fn @area : (Self) -> f64`) come with
`trait.impl`. There are no universal parameters (that accept anything until an instance fails): a parameter bounded by
`type` can only be moved, copied and passed on. A call whose types don't satisfy the bound is an error at the call, naming what is missing.

## Specialization

### Sharing: by what the code is (built)

An instance is made per callee and types, its `gen` ops are lowered (`generic::lower`), and only then is its content compared with the
instances made before it (`fingerprint`): two sets of types whose code comes out the same share one function. Types with one layout are one
IR type already (the front end's `Range(u8, 1, 9)` is `i8` here), so they share an instance without a key of their own. Instances keep
readable names (`@poly$f64`); the hash names of the draft would only make them harder to read.

### Re-optimizing an instance

The generic body was simplified before `specialize` (folding, CSE and dead code work on `gen` ops, which are pure). `simplify-instances` then
runs on the instances only: the pattern driver seeds just the ops some pattern or fold can act on, and returns at once when there are none.
The e-graph and hoisting still look at a whole instance, because lowering is what makes the integer arithmetic they work on. Seeding them
with only the blocks lowering touched is the next step, once a measurement shows instances costing time.

### In DIL (for the VM) (built)

`specialize` makes an instance for each call with concrete types and lowers its `gen` ops by the meaning table: `arith` ops, `cmpi`/`cmpf`
with their predicate, `arith.constant` for `zero` and `one` (splatted with `vector.splat` for a vector), `subi` from zero for an integer
`neg`, and the casts by kind and width. The VM's pipeline (`VM_CHECKS`) runs it, so the VM only ever runs concrete code: the `gen` tests
run one generic body on the VM for `i32`, `i64`, `f32`, `f64` and a vector. The lowering pipelines (`LOWER`, `VM_LOWER`) start by dropping
the generic functions nothing reaches (`erase-generics`: a template is not lowered) and by rewriting a `gen` op written on a concrete type
(`gen.mul %a, %a : i64`) to the op it means (`lower-gen`).

### In MLIR (for the JIT and binaries)

A C++ dialect in `crates/mlir/shim`, defined with ODS and built by `build.rs` through TableGen:

- `!gen.param<i>` (implements `MemRefElementTypeInterface`, so `memref<?x!gen.param<0>>` is valid) and the `gen` ops above. DIL's
  `!gen.t<i: bound>` is built as `!gen.param<i>`: MLIR has no bounds, which DIL has already checked.
- DIL's generic functions are converted to it instead of being specialized first; MLIR's own passes (canonicalize, CSE, inline, the affine
  loop passes) then run once on the generic body.
- `gen-specialize`, a C++ pass, makes the instances (same key, same rewrite table) before `convert-to-llvm`. The LLVM dialect and LLVM never
  see a parameter.
- `gen-specialize` also rewrites a `gen` op written on a concrete type in a function that is not generic, as `lower-gen` does in DIL.
- **Value parameters** (built): MLIR's sizes are numbers or `?`, so a `#gen.v<i>` dimension of a tensor or memref is built as `?`, and the
  function carries `gen.dims`, four numbers per such dimension of its signature: 0 for an input or 1 for a result, its position, the
  dimension, the parameter (`func.func @first(%m: memref<?x!gen.param<0>>) attributes {gen.dims = array<i64: 0, 0, 0, 1>, ...}`). A call
  binds the parameter to the size its own type has there (a dynamic one stays `?`), the type parameters are matched against the signature
  with those sizes, and the instance is named after both (`@first$i64$4`, as DIL names it). Its signature has the sizes; its body, written
  for `?`, gets each argument through a `memref.cast`/`tensor.cast` at the entry and gives each result through one before its return, and
  canonicalization folds the casts into what uses them. A generic function is no entry, so the bridge makes no `$boxed` wrapper for one.
- **A vector's size** (built): MLIR's vector has only numbers for sizes, so a value parameter there is a placeholder number,
  `PLACEHOLDER + i` (2^20 + i, `gen_dialect::PLACEHOLDER`; no real vector is that long), in a real `vector` type: every vector op takes it,
  and a scalable size beside it keeps its flag (`vector<[4]x1048577x…>`). A call binds the parameter to the size its vector has, and the
  instance has `vector<4xi64>` there.
- **DIL's rules, asked** (built): what an instance's layout is depends on its types, and concrete code takes the form DIL gives it, so
  `gen-specialize` asks DIL instead of having rules of its own. `gen_dialect::specialize` passes a callback (`Rules`): the shim asks a
  question about concrete MLIR types (a struct's field order, a packed struct's bit offsets, what a `gen` op or `gen.cast` is), and
  Rust maps the types to DIL's and answers with DIL's own code (`physical_order_for`, `bit_offsets_for`, `meaning`, `cast_meaning`; the `*_for` functions take the target's layout `Rules` instead of a module). The shim only
  emits ops.
- **Structs, tuples, arrays and packed structs** (built): one with a parameter in it is `!gen.struct<[fields in declared order], layout>`
  (its layout flags: 0 C's order, 1 `reorder`, 2 `packed`, 3 both) or `!gen.array<length, elem>` (a length `-1 - i` is parameter `i`); the `struct` dialect writes
  its ops as `gen.undef`, `gen.insertvalue` and `gen.extractvalue` by the place a field is *declared* at. `gen-specialize` gives it DIL's form:
  an `!llvm.struct` in DIL's order for the instance's types (a `reorder` struct the most aligned field first; an `index` field held as an `i64`) with the `llvm` ops at the places that gives, or a packed struct's
  integer with its fields' bits put and taken as `lower-packed` does. A struct cannot be bound from the laid-out struct a caller passes, so
  each `gen.call` says what DIL bound its type parameters to (`gen.types = [i64, unit, …]`), and `gen-specialize` takes that. A type
  parameter can be a packed struct's field when its bound allows only integers and floats (`packable`).
  `lower-packed` leaves a packed struct with a parameter alone. The IR has no union (see `types.md`).
- **Deferred ops** (built): an op MLIR does not take on a parameter's type as it is (`llvm.load` of one, say, or an op that makes a memref of a
  parameter's size from its attributes) is built as `gen.op` (`deferred = "llvm.load"`, the operands, results, attributes and regions);
  `gen-specialize` builds the real op once the types are concrete, so MLIR checks it then. DIL's `defer_for_mlir` decides which, for both the
  bridge and `kept_for_mlir`.
- **An allocation of a parameter's size** (built): `memref.alloca() : memref<#gen.v<1>x!T>` is built with its size as an operand,
  `gen.value 1 : index` (the memref dialect's `mlir_convert`), and `gen-specialize` makes that the number the call gives, or, when the call's
  size is `?`, `memref.dim` of the argument the parameter came from. DIL's `specialize` does the same for the VM (`size_allocations`).
  `kept_for_mlir` keeps such a function when each parameter so used is sure to be known: it is a vector's size, or an input's dimension.
- An instance is `linkonce_odr`: a program's module and an imported item's may each make `@lib::add$i64`, and the linker keeps one.
- **`.dilm`** (built): a library written with MLIR items (`crates/mlir/src/dilm.rs`) is compiled with the generic functions MLIR
  holds kept (`frontend::compile_library`: `erase-generics-for-library`). A generic function stays an IR item (for the VM and for programs that specialize in
  DIL) and, when `kept_for_mlir` holds it, also gets a `gen` artifact (`GEN_ARTIFACT`): the function built alone as MLIR, canonicalized and
  CSE'd, so it is optimized once, where the library is written. Its IR item has an interface (its declaration) like any function. A program
  that imports with `Bodies::None` gets such a function as a generic declaration, no IR body; `dilm::link_generics` (or
  `Imports::link_generics`) then puts the stored body into the program's MLIR module before `gen-specialize`, with the generic functions
  that body calls, in turn. An MLIR item that calls a generic function of its file gets it the same way when it is read.

### The native path (built)

`frontend::compile` runs `OPTIMIZE`, then `SPECIALIZE_FOR_MLIR` (`specialize-for-mlir, simplify-instances, ownership-instances,
verify-dialects`), then `FOR_MLIR`. `specialize-for-mlir` makes instances only of the generic functions MLIR cannot hold generically
(`specialize::kept_for_mlir`), and leaves the calls of the rest as they are, built as `gen.call`s for `gen-specialize`. MLIR keeps a function
generic when:

- every type is one MLIR can write (`mlir_type`): a type parameter as a value or an element; a value parameter as a dimension, a vector's
  size (a placeholder) or an array's length; a struct, tuple, array or packed struct with a parameter in it (not as the element of a
  vector, tensor or memref: MLIR's shaped types take no `gen` type there);
- every op is one MLIR takes as it is, or one deferred until it is specialized (`defer_for_mlir`) that does not branch;
- a value of a tensor or memref type with a value parameter as a size that an op makes has that size in an instance: an allocation's is
  known (a vector's or an array's, or an input's), a deferred op's is a number (a vector's or an array's);
- every generic function it calls is kept too, so a kept body never calls one DIL specialized.

`compile_both` builds the MLIR module from that IR and then lowers the same IR for the VM, specializing what was left to MLIR first
(`specialize, simplify-instances` before `LOWER`). Tests (`gen_dialect.rs`): a program with every kind (a memref's, a vector's and an array's size,
an allocation, a `reorder` struct, a vector op on a parameter-sized vector) leaves them all to MLIR, MLIR's instances get
the sizes and layouts their calls give, and run natively it gives the VM's answers; a scalable size beside a parameter is checked as MLIR.

## What changes, by stage

1. **Model and syntax** (built): positional parameters, the `gen` dialect and its table, `gen.trait`, bounds checked at the op; the parser,
   converter, printer and `.dilm` codec. The builder makes `gen` ops with its generic `op` call; typed helpers come with stage 2. The old
   forms kept working until stage 5.
2. **DIL specialization** (built): `gen` ops lowered per instance before instances are compared, vector constants, VM tests. Seeding the
   e-graph with only what lowering changed waits for a measurement; a tensor's `zero` and `one` are not lowered yet.
3. **MLIR dialect** (built): `crates/mlir/shim/gen/Gen.td` (ODS: `!gen.param<i>` with the memref and vector element interfaces, the
   `gen` ops) and `gen.cpp`; `build.rs` runs `mlir-tblgen` from the same LLVM and compiles it into the shim, which links the one static MLIR
   `mlir-sys` links. `jit::context` loads it; `gen_dialect.rs` makes and reads `!gen.param<i>`. The builder turns a DIL parameter into
   `!gen.param<i>`, and the DIL `gen` ops cross by name (`mlir_ops`). Tests: parse, verify and print back; the verifier refuses operands of
   two parameters; a generic DIL function builds into verified generic MLIR. The MLIR `gen.lt` writes its result type
   (`: !gen.param<0> -> i1`), since MLIR's format can't infer it.
4. **MLIR specialization and native code** (built): `shim/gen/specialize.cpp` is `gen-specialize`. A call of a generic function is built as
   `gen.call` (the `func` dialect's `mlir_name` hook: MLIR's `func.call` checks its types against the callee's parameters); the pass binds the
   callee's `!gen.param<i>` by matching its signature against the call, clones it once per set of types (`AttrTypeReplacer` replaces the
   parameters everywhere, the function type and block arguments too), rewrites its `gen` ops to `arith` with MLIR's typed builders (the
   same table as DIL's), specializes the calls inside in turn, makes each `gen.call` a `func.call` of its instance (`@poly$f64`), and drops
   the generic functions. `jit::lower_with` runs it first. Tests: one instance per set of types and no `gen` left; an uncalled generic
   function is dropped; and the same generic program specialized in MLIR and run natively gives the VM's answers (DIL-specialized) for
   `i32`, `i64`, `f32` and `f64`.
5. **Removal** (built): `type.if`/`type.yield` and their checks (`E157`–`E159`), universal parameters, concrete ops on a parameter
   (`E244`, replacing `E154`), the per-instance checks (`E155`, `E156`), and `specialize`'s `type.if` splicing. Then the header itself:
   `<T: number, N: index>` is gone, and a parameter is written where it is used (`!gen.t<0: number>`, `#gen.v<1>`), its bound on every
   use (`E245` for a malformed one, `E246` for two bounds of one position). The tests, examples and docs use these forms.
   Then the native path was switched to MLIR specialization (`specialize-for-mlir`, see "The native path"), and `LOWER`/`VM_LOWER`
   drop unreached generic functions and lower concrete `gen` ops (`lower-gen`) first. Then value parameters in MLIR (`?` and `gen.dims`).
   Then MLIR `gen` payloads in a `.dilm` (`gen` artifacts, `link_generics`), value parameters as a vector's size and as the size of an
   allocation (`gen.value`), then structs, tuples and arrays (`!gen.struct`/`!gen.array`, bound by `gen.types`), any vector op and scalable
   sizes beside a parameter (placeholder sizes). Then `gen-specialize` asks DIL's rules through a callback instead of copying them (field
   order, packed structs, the meaning table), packed structs take a numeric parameter, and any op MLIR refuses on a parameter waits as
   `gen.op`. Then unions left the IR (a front end writes the storage) and a struct's layout became words the front end writes (none is
   C's). What stays specialized in DIL: a `gen` struct or array as the
   element of a vector, tensor or memref, a deferred op that branches, an op other than an allocation that makes a memref whose parameter
   size is not sure to be a number, and a caller of such a function. A library (`compile_library`) keeps only the generic functions MLIR holds
   (`erase-generics-for-library`); the rest are written as IR.

Each stage is its own commit and leaves every existing test passing.

## Open

- The full list of `gen` ops and of builtin traits (`numeric`, `integer`, `float`, `ordered`, `bits`).
- How a user type gives a `gen` op a meaning (`trait.impl @point : numeric { add = @point_add, ... }`).
- Value parameters beyond `index` (a `bool`, an enum) and their use in `gen.select_kind`.
