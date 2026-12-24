# The first dialects: `arith` and `func`

Both have a parser, a converter and a printer, so `dump(convert(src))` is written in the same
custom syntax it was read from (and parses back to the same IR).

## `func`

```text
func.func @add(%a: i32, %b: i32) -> i32 {        a definition
  %r = arith.addi %a, %b : i32
  func.return %r : i32
}
func.func private @ext(i32, f32) -> (i32, f32)    a declaration: types only, no body
%r = func.call @add(%x, %y) : (i32, i32) -> i32
```

- `func.func` **defines the symbol** `@name` (`SYMBOL`), is **isolated from above** (it cannot use
  values of the enclosing region: `E054`) and keeps its type in the `function_type` attribute, its
  name in `sym_name`, and `private`/`nested` in `sym_visibility`. Parameters are the entry block's
  arguments. `attributes {…}` adds more.
- `func.call` stores the callee as the `callee` attribute, so symbol resolution checks it (`E063`,
  with a suggestion), forward references and recursion work, and `@lib::@helper` reaches into
  modules. The call's own signature is checked against its operands and results (`E052`, `E051`,
  `E085`).
- `func.return` is a terminator. Its operands are checked against the enclosing function's results
  (`E058` count, `E051` and `E057` types).

## Generic functions

```text
!T = !gen.t<0: integer>                             the type parameter at position 0, named once by an alias
func.func @double(%a: !T) -> !T {                   no header: the signature's parameters are the function's
  %r = gen.add %a, %a : !T                           a gen op: arith.addi once !T is i32, legal because the bound is integer
  func.return %r : !T
}
func.func @fill(%a: tensor<#gen.v<1>x!gen.t<0>>) -> tensor<#gen.v<1>x!gen.t<0>> { … }

%x = func.call @double<i32>(%a) : (i32) -> i32       explicit arguments
%y = func.call @double(%b) : (i64) -> i64            or inferred from the types at the call
```

- **Parameters.** Written where they are used, as in MLIR: `!gen.t<i: trait>` is the type parameter at
  position `i` (`!gen.t<i>` is bounded by `type`), `#gen.v<i>` a *value* parameter (an `index`;
  `#gen.v<i: i32>` for another integer). Every use carries the bound (`E246` if two differ), so an alias
  names it once. Traits: `type` (a bound that promises nothing), `integer`, `float`, `number` (integer or
  float), and the ones `gen.trait` defines. Value parameters are dimensions: `tensor<#gen.v<1>x!T>`,
  `tensor<#gen.v<1>x4x!T>`. A function's parameters are the ones its signature uses.
- **Checked once.** A body works on a parameter with `gen` ops, and the bound is all it may use (as in
  Rust): `!gen.t<0: integer>` gives `gen.and`, `!gen.t<0: float>` does not (`E241`). A concrete op on a
  parameter is `E244`.
  The declarations live in the op's `generics` attribute and types mention them as `Type::Generic`
  (a position, printed by name). See [`generics`](crate::doc::generics) and
  [`verify`](crate::doc::verify).
- **Calls.** After symbols are resolved, every `func.call` is checked against its callee (the
  dialect's `finish` hook): argument and result counts (`E065`), types (`E066`), the number of
  generic arguments (`E102`), a type outside its constraint (`E103`), a parameter nothing
  determines (`E060`). Inference unifies the callee's signature with the call's types (`unify`):
  `T` must be one type everywhere, `N` comes from the shape. A caller's own parameter satisfies a
  constraint it implies (`U: integer` satisfies `number`).
- **Instances.** The `specialize` pass copies a generic function for each set of types a call gives it
  (`mix$i32`), applying the bindings with `types::subst` and lowering its `gen` ops; see
  [`verify`](crate::doc::verify).

## `llvm` memory

The address type is `!llvm.ptr` and the memory ops are those of MLIR's `llvm` dialect, in MLIR's syntax (the `llvm` dialect is the one place the IR has a pointer):

```text
%z = llvm.mlir.zero : !llvm.ptr                  a null address
%i = llvm.ptrtoint %p : !llvm.ptr to i64         %p = llvm.inttoptr %i : i64 to !llvm.ptr
%v = llvm.load %p : !llvm.ptr -> i32             llvm.store %v, %p : i32, !llvm.ptr
%q = llvm.getelementptr %p[%n] : (!llvm.ptr, index) -> !llvm.ptr, i32      %n values of i32 further on
%f = llvm.getelementptr %p[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(i8, i32)>    the address of field 1
%s = llvm.alloca %n x i32 : (index) -> !llvm.ptr                              stack memory, freed when the function returns
%a = memref.extract_aligned_pointer_as_index %m : memref<4xi32>               a buffer's first address, as an index
%p = llvm.inttoptr %a : index to !llvm.ptr
%q = memref.as_ptr %m : memref<?xi64>                                          direct aligned base `!llvm.ptr` of a buffer
%v = memref.from_ptr %q, %n : memref<?xi64>                                    wrap a `!llvm.ptr` and `index` length as a contiguous 1D `memref`
```

An address says where, not what, so the type an op reads, writes or steps over is written on the op: `llvm.load` and `llvm.store` take it from the value, `llvm.getelementptr`
and `llvm.alloca` name an element type (`elem_type`). `llvm.getelementptr` moves by `%n` values of that type; its indices may be `index` (they are cast to an integer of the
address width when the op goes to MLIR). Arithmetic and comparisons on an address go through `llvm.ptrtoint`. `{alignment = N}` on a load, a store or an atomic says the address is a multiple of `N` bytes.
`llvm.atomicrmw` and `llvm.cmpxchg` are the atomics (`llvm.atomicrmw add %p, %v seq_cst : !llvm.ptr, i32`), and `llvm.mlir.global` with `llvm.mlir.addressof` is static data (see `asm`). `E162` is a
type an address cannot lead to (a function type).

`llvm.alloca` is what `memref.alloca` lowers to, but a program may write it. Heap memory is made, resized, and freed by `memref` (`alloc`, `realloc`, `dealloc`), and a buffer's aligned base address comes from `memref.as_ptr` (directly as `!llvm.ptr`) or `memref.extract_aligned_pointer_as_index` (as `index`); a byte buffer is `memref<?xi8>`. `memref.from_ptr %ptr, %len : memref<?xT>` bridges a raw `!llvm.ptr` and element count back into a contiguous 1D `memref<?xT>` view (treated as a non-owning `Alias` by the ownership pass, lowered to a 5-word descriptor for the VM and to an `!llvm.struct` + `builtin.unrealized_conversion_cast` for MLIR). The `lower` pass does the
lowering of a `memref` to `!llvm.ptr` plus index arithmetic (see `verify.md`; `alloc`, `realloc`, `dealloc` and `copy` call
the program's `@malloc`, `@realloc`, `@free` and `@memcpy`).

## Values that carry their type

There is no `any` type or dialect. A value with its type kept beside it is something a front end
builds from `struct`, `!llvm.ptr` and `memref` (a type identity and either the value or a `!llvm.ptr` to
it), as Rust builds `dyn Any`, and the IR does not choose where the payload lives or how a type is
identified, as LLVM and MLIR do not.

Allocation is the same: `memref.alloc` takes no allocator and the op is policy-free. Lowering turns an
allocation into a call to a pair of symbols (`@malloc` and `@free` by default, renamed by a lowering
option), the way MLIR's lowering picks `malloc` and `free`. A front end that wants arenas or a context
allocator emits ordinary `func.call`s and passes the allocator as a normal parameter; the IR has no
allocator concept.

## `ub`

```text
%p = ub.poison : i32        a value of that type that nothing says anything about
```

A load of memory nothing was stored to reads one (`mem2reg` makes it where the slot was). Anything
computed from it may be anything. The op is pure, and not a constant: two of them are not known to be
equal.

## `arith`

```text
%c = arith.constant 42 : i32       %d = arith.constant 1.5 : f32       %e = arith.constant true
%g = arith.constant dense<[1, 2]> : tensor<2xi32>
%r = arith.addi %a, %b : i32       (addi subi muli divsi divui remsi remui ceildivsi floordivsi
                                    andi ori xori shli shrsi shrui maxsi maxui minsi minui)
%r = arith.addf %x, %y : f32       (addf subf mulf divf remf maximumf minimumf maxnumf minnumf; negf)
%c = arith.cmpi slt, %a, %b : i32  (eq ne slt sle sgt sge ult ule ugt uge)   -> i1
%c = arith.cmpf olt, %x, %y : f32  (oeq ogt oge olt ole one ord ueq ugt uge ult ule une uno)
%s = arith.select %c, %a, %b : i32
%w = arith.extsi %a : i32 to i64   (extsi extui trunci extf truncf sitofp uitofp fptosi fptoui
                                    index_cast index_castui bitcast)
```

- Operands may be scalars or `vector`/`tensor` of them; a comparison of shaped values is a shaped
  `i1`, and `select` takes an `i1` (or shaped `i1`) condition.
- Integer ops reject floats and the reverse (`E051`), casts check kinds and widths (`E059`), a
  constant must fit its type (`E089`) and needs one (`E060`), an unknown predicate lists the valid
  ones (`E101`). Every op accepts `{attrs}` before its type.
- The dialect says what each op is through `op_flags`: constants are `PURE | IS_CONST`, `addi`
  `mulf` and friends are also `COMMUTATIVE`, divisions and remainders may trap, so they are not
  pure.

## Writing the next dialect

Copy the shape: `mod.rs` (the `IrDialect`: name, match rules, `op_flags`, hooks), `cst_parser.rs`
(`IrCstParser`), `convert.rs` (`IrConverter`), `dump.rs` (`IrDialect::dump`, returning `None` for an
op that lacks the shape its syntax needs so it prints generically). The test dialect
(`testing/dialect.rs`) shows the smallest version of all three.

## `cf`

```text
cf.br ^bb1(%x : i32)
cf.cond_br %c, ^then(%a : i32), ^else
cf.switch %flag : i32, [default: ^other, 0: ^zero, 7: ^seven(%a : i32)]
```

Terminators. The values passed to a block must match its arguments (`E068` count, `E069` types);
omitted types are taken from the target block, so a branch may use a value defined later.

## `contract`

```text
contract.requires %ok, "what was wrong"
contract.ensures %ok, f"got {%n}"
```

A function's `pre` and `post` clauses, apart from the asserts it writes itself, so a verifier can tell what a caller owes
(`requires`, at the top of the function) from what the function owes (`ensures`, before each return). Each is written,
printed, verified and run as `cf.assert` is: `%ok` is an `i1`, the message may be a format string with labels, the VM
traps on false, and `lower-asserts` makes it the branch to a `cf.panic` that MLIR is given. Passes that look for an
assert take all three (`dialects::cf::is_assert`), so an optimizer may remove one it can prove. A check is made in
every build until a verifier has proved it; none exists yet.

## `scf`

```text
%s = scf.for %i = %lb to %ub step %st iter_args(%acc = %init) -> (f32) { scf.yield %next : f32 }
scf.for %i = %lb to %ub step %st : i32 { … }
%w = scf.while (%a = %x) : (i32) -> i32 { scf.condition(%go) %a : i32 } do { ^bb0(%b: i32): scf.yield %b : i32 }
```

A region without results may omit `scf.yield`; conversion adds it. What is yielded must match what
the op produces (`E087`, `E088`); results need an `else` (`E104`).

## `memref`, `tensor`

```text
%m = memref.alloc(%n) : memref<?x4xf32>      memref.dealloc %m : memref<?x4xf32>
%v = memref.load %m[%i, %j] : memref<?x4xf32>  memref.store %v, %m[%i, %j] : memref<?x4xf32>
%d = memref.dim %m, %c0 : memref<?x4xf32>    memref.cast / memref.copy : S to D
%m = memref.from_ptr %p, %n : memref<?xi64>  %p = memref.as_ptr %m : memref<?xi64>
%r = memref.realloc %m(%n) {unchecked} : memref<?xi64> to memref<?xi64>
%t = tensor.empty(%n) : tensor<?xf32>        tensor.extract / insert / splat / from_elements / dim / cast
```

One index per dimension (`E052`), indices are `index` (`E051`), an allocation is given one size per
`?`, a cast may only forget or fix dimensions (`E059`).

## `vector`

```text
%v = vector.from_elements %a, %b : vector<2xf32>    vector.splat / broadcast / extract / insert / shuffle / swizzle / bitcast
%s = vector.extract_strided_slice %v {offsets = [1], sizes = [2], strides = [1]} : vector<4xf32> to vector<2xf32>
vector.insert_strided_slice, interleave, deinterleave, step, vscale, flat_transpose, matrix_multiply
vector.reduction <add>, %v : vector<4xf32> into f32     multi_reduction, scan, outerproduct, contract
vector.load / store / maskedload / maskedstore / expandload / compressstore / gather / scatter, transfer_read / write
vector.mask %m { op } : vector<4xi1> -> T            create_mask, constant_mask
```

Same ops as MLIR, verified by `E202`. Not done: `warp_execute_on_lane_0`, scalable extract/insert.

## `struct`

```text
%p = struct.make %a, %b : struct<x: f32, y: f32>          one operand per field, in the order written
%x = struct.extract %p, x : struct<x: f32, y: f32>
%q = struct.insert %v into %p, x : struct<x: f32, y: f32>
%a, %b = struct.unpack %p : struct<x: f32, y: f32>
```

The field is a bare name kept in the `field` attribute. A wrong operand count is `E052`, a wrong
operand or aggregate kind `E051`, and a field the type does not have `E071`, marked on the field.
The ops take the fields in the order written whatever the layout (`reorder` and `packed` only move
where they are in memory).

A sum type needs no op of its own, and the IR has no union: a front end writes an enum as a `struct`
of a tag and the payloads' storage (an integer or `array<N x iA>`, a field stored into a slot of it
and loaded back), or, for a generic one, a field per payload; a `type.def` over type parameters
makes it generic.

```text
type.def @Option = struct<tag: i1, some: !gen.t<0>>
type.def @Result = struct<tag: i1, ok: !gen.t<0>, err: !gen.t<1>>

!T = !gen.t<0>
%o = struct.make %t, %x : @Option<!T>                 construct: the tag and the payload
%tag = struct.extract %o, tag : @Option<!T>           match: branch on the tag, then read that variant
cf.cond_br %tag, ^yes, ^no
^yes:
  %v = struct.extract %o, some : @Option<!T>
```

Reading a variant the tag does not name is not checked: that is the front end's job, as it is for
a MIR enum (a discriminant and a downcast). Generic functions over these types are specialized like
any others (`some$i32`).

## `affine`

`#affine.map<(d0)[s0] -> (d0 + s0)>` and `#affine.set<…>` attributes are elaborated into the affine
store (names are numbered by position, equal maps are one attribute, errors are `E105`), and the
dialect has `affine.apply #map(%dims)[%symbols]` and `affine.for %i = 0 to 10 step 2 { … }`
(bounds are integer literals or `index` values, the step a literal).

## `type`

```text
type.def @pair = tuple<!gen.t<0>, !gen.t<0>>             @pair<i32> in a type is tuple<i32, i32>
type.def @list = tuple<!gen.t<0>, @list<!gen.t<0>>>     recursive: stays nominal
type.trait @numeric = integer, float          a trait: the union of others
```

Definitions may be used before they are written, also inside `module`s (`@lib::@pair<i32>`). A
trait is a set of kinds of type: `!gen.t<0: numeric>` accepts integers and floats, and a parameter
bounded by `integer` may be used where `numeric` is required. A definition's parameters are the ones
its body uses.

## Naming types: `where`

```text
func.func @f(%a: M) -> M where M = tensor<4x!gen.t<0>> { … }
```

Names for types, in scope in the signature and the body of that function only.

## `dyn`

Structured dynamic dispatch over constant trait vtables (`dialects/dyn_`):

```text
%sz = dyn.slot_word %vt, "Writer"[0] : index
%r  = dyn.call %data, %vt, "Writer"[2](%buf, %len) : (!llvm.ptr, index) -> i64
dyn.call %data, %vt, "Writer"[2](%slice_ptr) : (!llvm.ptr) -> ()
```

- `dyn.slot_word %vt, "Trait"[slot] : index` (`PURE`) reads a pointer-sized word (`size`, `align`, or a required trait field's byte offset) at logical word index `slot` from vtable pointer `%vt : !llvm.ptr`.
- `dyn.call %data, %vt, "Trait"[slot](%args...) : (T...) -> R` (`CALL`) loads the function pointer at word index `slot` of `%vt : !llvm.ptr` and calls it with `(%data, %args...)`, returning `R`. The type after `:` lists the extra argument types after `%data` and `%vt`.
- Constant trait vtable globals are ordinary `llvm.mlir.global private constant` definitions tagged with `vtable_trait = "Trait"` and `relocs = [{offset = ..., symbol = @thunk, addend = 0 : i64}]`.
- **Execution and lowering:** The VM interprets both ops directly (`vm_exec`), `lower` / `lower-dyn` lowers them to `llvm.getelementptr` + `llvm.load` + (`arith.index_cast` or `builtin.unrealized_conversion_cast` + `func.call_indirect`), and MLIR receives the same sequence directly through `mlir_convert` (with zero fallback copy).
- **Optimizations:**
  - `devirtualize` folds known-vtable `dyn.slot_word` ops into `arith.constant` and `dyn.call` ops into direct `func.call`s (via local SSA/alloca/wrapper tracing and, for closed-world traits with a single live vtable, whole-program RTA; `devirtualize-local` runs local SSA resolution only for library builds).
  - `compact-vtables` shrinks closed-world vtables to only the slots accessed across the module and drops unused method relocations so `symbol-dce` eliminates dead thunks, concrete methods, and unreferenced private vtables.
  - `dedup-vtables` performs identical-code folding on `private` vtable target functions and merges byte-for-byte identical closed-world vtables of the same trait (which can collapse a multi-implementor trait down to one vtable for a subsequent `devirtualize` pass).
  - `speculate-devirt` (`speculate-devirt-3` for up to 3 targets, and `speculate-devirt-loops` for hot loops only) rewrites closed-world traits with 2..=`max_targets` live vtables into:
    - **Hot-loop versioning** when a structured loop (`scf.for`, `affine.for`, `scf.while`) dispatches on a loop-invariant `%vt` — hoisting the vtable check outside the loop and cloning specialized direct-call loops so `inline` can inline the virtual callees flat inside each hot loop body with zero per-iteration branches.
    - Branchless `arith.select` / `arith.constant` for `dyn.slot_word`, and guarded direct-call diamonds (`cf.cond_br`, or `scf.execute_region` inside single-block loops for loop-variant `%vt`) for `dyn.call`.
  - `licm` hoists loop-invariant `dyn.slot_word` reads (already `PURE`) as well as loop-invariant `dyn.call` vtable slot lookups (`llvm.getelementptr` + `llvm.load` + `builtin.unrealized_conversion_cast`) out of `scf.for` / `affine.for` loops, deduplicating identical `(vtable, slot, fn_type)` lookups per loop and replacing the in-loop `dyn.call` with `func.call_indirect`.
  - `dead-fields` removes never-extracted fields and empty-struct tag fields from non-escaping compiler-laid-out (`reorder`, non-`packed`) structs across SSA values, CFG edges, `scf.*`, and `private` function signatures while pinning C-layout, packed, public/extern/address-taken ABI, nested, and pointer/memory-touched structs.
  - `elim-empty-structs` removes zero-field tag structs (`struct<>`, `struct<reorder>`, etc.) from `private` non-address-taken function parameters/results and their `func.call`s, CFG block arguments, `scf.for` `iter_args`, `scf.execute_region` results, `arith.select`, and unused `struct.make`/`ub.poison` ops (materializing a local `struct.make` on demand only if a remaining ABI boundary needs one).

## `rewrite`

High-level algebraic rewrite rules and e-class lattice facts (`dialects/rewrite.rs`), consumed by the Stage 1 e-graph pass (`hl-egraph`):

```text
"rewrite.fact"() {name = "Sorted", join = "or"} : () -> ()
"rewrite.rule"() {fact = "Sorted", lhs = "(@sort ?xs)", value = "true"} : () -> ()
"rewrite.rule"() {name = "sort_idem", lhs = "(@sort ?xs)", rhs = "?xs", guard = "(Sorted ?xs)"} : () -> ()
"rewrite.rule"() {name = "rev_map", lhs = "(@rev (@map ?xs ?f))", rhs = "(@map (@rev ?xs) ?f)", dir = "<->"} : () -> ()
"rewrite.rule"() {
  name = "sincos_join",
  lhs = ["(@sin ?x)", "(@cos ?x)"],
  rhs = ["(struct.extract (@sincos ?x) 0)", "(struct.extract (@sincos ?x) 1)"]
} : () -> ()
```

- `"rewrite.fact"() {name = "...", join = "or" | "and" | "agree" | "intersect"} : () -> ()` declares a lattice fact propagated over e-classes during `hl-egraph` saturation (`or` = boolean OR, `and` = boolean AND, `agree` = flat equality, `intersect` = integer interval intersection).
- `"rewrite.rule"() { ... } : () -> ()` comes in three forms:
  - **Fact propagation**: `{fact = "Name", lhs = "(...)", value = "true" | "false" | "(Name ?v)"}` attaches or copies a lattice fact whenever `lhs` matches.
  - **Single-pattern algebraic rewrite**: `{name = "...", lhs = "(...)", rhs = "(...)", dir = "->" | "<->", guard = "(...)"}` applies directed (`->`) or bidirectional (`<->`) equality saturation subject to an optional `guard`.
  - **Multi-pattern join**: `{name = "...", lhs = ["(...)", ...], rhs = ["(...)", ...], guard = "..."}` matches multiple co-occurring patterns sharing pattern variables (e.g. `sin(x)` + `cos(x)`) and rewrites them jointly into a shared DAG (`sincos(x)` + `struct.extract`).
- **Built-in guard facts:** `Pure`, `Unique` (enforces strict linearity: at most 1 reference in the extracted DAG and 0 external SSA uses), `Const`, and `Range.lo` / `Range.hi` (seeded from `lo`/`hi`/`range` parameter & return attributes, constants, and identity wrappers).
- **Cost model (`cost` on `func.func`, optional — auto-inferred only when omitted):** Functions may carry `attributes {cost = {alloc = 0, work = "logN", cycles = 18}}` (`work` in `const < logN < linear < nLogN < quad`). When `cost` is present on a function, it is used as-is with zero body analysis (avoiding compile-time cost). Only rewrite-referenced functions lacking `cost` (and their unannotated transitive callees) have `(alloc, work, cycles)` inferred from their IR bodies (heap allocation ops/allocators for `alloc`, loop nesting & halving-loop detection for `work`, and weighted op/callee latency for `cycles`). `hl-egraph` extracts the globally minimum DAG under lexicographic `(allocs, work, cycles)` cost with shared-node refinement.
- **Execution and MLIR lowering:** Both `rewrite.rule` and `rewrite.fact` are top-level compile-time metadata (`OpFlags::empty()`, so `simplify` DCE preserves them across rounds). The VM ignores them at runtime, `RewriteDialect::mlir_convert` erases them cleanly (`emit.replace_with(&[])`), and `func/mlir.rs` strips `cost` attributes before MLIR translation. `hl-egraph` runs in `OPT`, `OPT_SPECULATE`, and `FOR_MLIR` (O(1) no-op when no `rewrite.rule` is present).

## `coro`

Stackless coroutine lowering dialect (`coro.suspend`, `coro.yield`, `coro.resume`, `coro.done`, `coro.destroy`) powering Dark's `yield` generators (`-> Coroutine(Y)`) and zero-color `std.async` tasks:

- **Cached suspension metadata (`SuspendKind`)**: each `func.func` records `SuspendKind` (`Never`, `Direct`, `Transitive`) in `FuncFlags` and binary `.dilm` modules so downstream passes skip non-suspending functions in O(1) without rescanning bodies.
- **`CoroSplitPass`**: splits suspending functions at `coro.suspend`/`coro.yield` points into a state-machine dispatch function (`resume`) and a compact spill frame holding only values live across suspension points, with a fast sync-stack path for non-suspending callees and slab-pooled task frames for `std.async`.
- **Universal execution**: lowered before MLIR/LLVM and VM execution, so coroutines and `std.async` execute identically in the DIL VM (`--no-jit`), ORC JIT (`--jit-eager`), and AOT native/WASM binaries.

## `asm`

`asm.block` converts to an op whose inputs are operands and outputs results, with a region of kind
`Asm` holding `asm.inst`, `asm.label`, `asm.directive` and `asm.raw` ops; operand lists live in
`Module::asm_operands`. Dumping reproduces the source (the whole `asm_reference.dil` example
round-trips).

## `llvm`

MLIR's `llvm` dialect, which the front end of the JIT builds (`dialects/llvm`) and a program may also write. The table of its ops (`tables::LLVM_TABLE`) says which exist and how many operands
and results they take. The memory ops (`load`, `store`, `getelementptr`, `alloca`, `ptrtoint`, `inttoptr`, `mlir.zero`, `atomicrmw`, `cmpxchg`, `mlir.global`, `mlir.addressof`) are
described above and are run by the VM on real memory by the layout of the type (`llvm/memory.rs`, `llvm/vm.rs`). `llvm.func` is read as a `func.func`. `llvm.inline_asm`,
`llvm.mlir.undef`, `llvm.insertvalue` and `llvm.extractvalue` are what `asm.block` and `struct` become for MLIR; the types are `!llvm.ptr`, `!llvm.struct<(…)>` (the struct with the fields
`0`, `1`, … in order) and `!llvm.array<N x T>`. The ops that mean something to the VM are lowered by `llvm/lower.rs`: arithmetic, comparisons, conversions, `select` and constants to
`arith`, vector element ops to `vector`, `br`, `cond_br` and `return` to `cf` and `func`, `call` to `func.call`, and the intrinsics that are math (`llvm.intr.sqrt`, `fma`, `ctlz`, `smax`, …),
`memcpy`, `memset`, the integer vector reductions, `assume` and `lifetime`. The JIT takes all of them as they are. Not lowered for the VM: `switch`, `invoke`, `landingpad`, `resume`, `indirectbr`,
`va_arg`, `blockaddress`, aliases, metadata, calls through a pointer, and the intrinsics that name an instruction or a debug record.

## Dialects from MLIR that are tables

`amdgpu arm_neon arm_sme arm_sve async bufferization emitc irdl linalg mpi nvgpu nvvm acc omp pdl_interp pdl quant rocdl smt spirv shape shard
sparse_tensor tosa transform vcix wasmssa x86 xegpu xevm` (`parser/dialects/tables`, made by `tools/gen_mlir_dialects.py` from the pages of
mlir.llvm.org; run it again to follow MLIR). They are written in the generic form, which MLIR takes as it is. The dialect knows which ops exist, that an
op has no more operands or results than its definition names, and which ops are pure or end a block; the ops cross to MLIR unchanged. An op of one of them that is not listed below has no
meaning here: it is known and checked, and the VM refuses it (`E161`). `ml_program` is not included (it is in active development). What runs of each (the header of its file in
`tables` has the details, and its `*_tests.rs` the programs):

* `linalg` on memrefs, as loop nests of `scf.for` over the iteration space (`linalg/lower.rs`): `fill`, `copy`, `broadcast`, `transpose`, `elementwise` (unary, binary and `select` kinds), the matrix products
  (`matmul`, `matvec`, `vecmat`, `dot`, the `batch_*` ones, `batch_reduce_matmul`, `mmt4d`, `batch_mmt4d`, `quantized_matmul`, `quantized_batch_matmul`), `contract` and `scaled_contract`
  (by `indexing_maps`), every convolution (`conv_1d` to `conv_3d` in all layouts, grouped, `depthwise_*`, and the `_q` ones with zero points) and pooling, `softmax`, and the region ops `generic`, `map`
  and `reduce`. `linalg.pack` and `unpack` on tensors are `tensor.pack` and `tensor.unpack`. Not run: `fill_rng_2d`, the `winograd_*` transforms, `pack` and `unpack` on buffers, and any other op on tensors.
* `tosa` on tensors, as `tensor.generate` whose body reads the elements each output comes from (a dimension of size 1 is broadcast): the elementwise ops, comparisons, `clamp`, `cast`, `select`, `matmul`, `reduce_*`,
  `transpose`, `const`, and in `tosa_more` `conv2d`, `conv3d`, `depthwise_conv2d`, `transpose_conv2d`, the pools, `resize`, `rescale`, `table`, `scatter`, `fft2d`, `rfft2d`, `clz`, `reshape`, `concat`,
  the shape ops (a shape is a `tensor<Nxindex>`), the variables (a `memref.global`) and `cond_if` and `while_loop` (as `scf.index_switch` and `scf.while`). Zero points and shifts are taken as 0 where
  TOSA lets them be absent, and the rounding follows TOSA's pseudocode. Known, not lowered: the block-scaled ops, `matmul_t`, `row_gather`, the `*_adaptive` pools, `custom`.
  It runs before `bufferize`.
* `shape`: `!shape.size` is `index`, `!shape.shape` a `tensor<?xindex>` and `!shape.witness` an `i1`, so a shape is data, lowered to `tensor`, `arith` and `scf` before `bufferize`. The ops that take shapes apart
  (`broadcast`, `concat`, `split_at`, `is_broadcastable`, `shape_eq`, `cstr_eq`, `cstr_broadcastable`, `min`, `max`, `num_elements`) work on shapes whose length is known when they are lowered and, by `shape_dynamic`, on
  shapes whose length is not (loops over `tensor.dim`). A witness is a value; `assuming` runs its region where it stands. `function_library` is dropped.
* `async` in sequence: `execute` runs where it stands, a token is `true`, `!async.value<T>` is `T`, and `await`, `await_all`, the groups, `async.func` and `async.call` follow. The coroutine ops (`async.coro.*`, `runtime.resume`,
  `await_and_resume`, `create`, `store`, `set_error`) run in the schedule that never leaves the frame: a `coro.suspend` branches to its resume block, `runtime.store` gives a created value its contents, `set_error` makes a later
  `is_error` of the token `true`. They are read in the generic form.
* `bufferization`: `alloc_tensor`, `clone`, `dealloc_tensor`, `materialize_in_destination`, `dealloc` (with its conditions and `retain`), `to_tensor`, `to_buffer`.
* `quant`: a quantized type is its storage integer (`!quant.uniform<i8:f32, 0.5:10>` is an `i8`; per layer, per axis and sub-channel forms), `qcast` is `clamp(round(x / scale) + zero_point)`, `dcast` is
  `(q - zero_point) * scale`, `scast` is nothing.
* `emitc` as the C it describes: expressions as `arith`, a variable as a `memref` of no dimensions (`!emitc.lvalue<T>`; `!emitc.ptr<T>` is the same buffer), arrays as `memref`, `if`, `for`, `do … while`, `switch`, `func`,
  `call`, `call_opaque` of the C math functions, `literal`, `global` and `get_global`, `pre_`/`post_` `increment` and `decrement`, `address_of` and `dereference` of a variable. Not run: pointer arithmetic, `member`, `class`, `field`,
  `get_field`, `member_call_opaque` and the opaque types, which need the memory model of C.
* `mpi` with one process (rank 0 of 1): collectives are copies, `send` and `recv` pair up by tag in one block (a nonblocking receive may come before its send), `comm_split` gives the one-rank communicator.
* `shard` on one device: every collective gives its input back, `process_linear_index` is 0, `process_multi_index` zeros, `grid_shape` ones, `neighbors_linear_indices` -1, `shard_shape` the whole shape.
* `omp` and `acc` in sequence on one thread (`sequential.rs`): a region op runs once where it stands, a loop (`omp.loop_nest`, `acc.loop`) is nested `scf.for`s, barriers and the like do nothing, atomics are loads and stores, and the clauses
  that hand a variable to the body (`reduction`, `private`, `map_entries`, `copyin`, …) give the variable itself, so a `private` variable is not a fresh copy.
* `smt` with a decision procedure (`smt_solver.rs`: bit-blasting to a CDCL SAT solver): an `smt.solver` with straight-line contents is decided when the program is lowered and becomes the concrete ops of the region the
  answer chooses at each `smt.check`. Booleans, bit-vectors of any width, uninterpreted functions, arrays, quantifiers over small domains and `Int` are decided; what is not is answered `unknown`.
* `sparse_tensor`: the encoding (`#sparse_tensor.encoding<{ map = …, … }>`) and its storage (positions, coordinates and values per level; `dense`, `compressed`, `loose_compressed`, `singleton`, `structured[n, m]`),
  and the ops that expose it (`assemble`, `disassemble`, `positions`, `coordinates`, `values`, `number_of_entries`, `lvl`, `convert`, `reinterpret_map`, `foreach`) when the contents are known where the program is lowered. A sparse
  tensor is otherwise carried as the dense tensor of its shape. Known, not run: `new`, `out`, `print`, `push_back`, `sort`, `expand`, `compress`, the iteration-space ops, `slice.*` and `storage_specifier.*`.
* `spirv`: the expression ops (arithmetic, bit, comparison, conversion, `Select`, `Constant`, `GL` and `CL` math) as `arith` and `math`, the composite ops (`CompositeConstruct`, `CompositeExtract`, `Dot`, matrices) as `struct`, `array`
  and `vector`, and the structure (`spirv.module`, `spirv.func`, function-storage `Variable`, `Load`, `Store`, `AccessChain`, `mlir.selection` and `mlir.loop`) as `func`, `llvm` memory ops and `cf`. Not run: `GlobalVariable`, `Switch`,
  storage classes other than `Function`, images, groups, cooperative matrices, atomics and the vendor extensions.
* `wasmssa`: the numeric instructions as `arith` and `math` (in `wasmssa.add %a %b : i32` syntax too), locals as buffers of one element, globals as `memref.global`, and `block`, `loop`, `if`, `branch_if` and `return` as `cf`. Not run:
  imports, `table`, and the memory instructions (`wasmssa.memory` is only declared).

Target dependent dialects (`x86`, `arm_neon`, `arm_sve`, `arm_sme`, `vcix`, `nvvm`, `nvgpu`, `rocdl`, `amdgpu`, `xegpu`, `xevm`) are not emulated: their ops run on the target they are for. `verify-target-ops` (`E203`)
wants such an op in a *context* for that target: the taken arm of a `target.if {gpu = "nvidia"}`, a function with `attributes {target = {gpu = "nvidia"}}`, or the body of a
`gpu.launch device("nvidia")`; with no context it is allowed only when the module's target is what the dialect is for. A call of a function that has a `target` follows the same rule (the
caller's context has to be at least as specific). They are written in the generic form (`"x86.avx.rsqrt"(%a) : …`) and cross to MLIR as they are.
