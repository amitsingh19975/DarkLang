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
func.func @double<T: integer>(%a: T) -> T {         T is in scope for the signature and the body
  %r = arith.addi %a, %a : T                         legal because T: integer
  func.return %r : T
}
func.func @fill<T: type, N: index>(%a: tensor<NxT>) -> tensor<NxT> { … }

%x = func.call @double<i32>(%a) : (i32) -> i32       explicit arguments
%y = func.call @double(%b) : (i64) -> i64            or inferred from the types at the call
```

- **Parameters.** `<T>` declares a *universal* type parameter, `<T: trait>` a *bounded* one,
  `<N: index>` (a type as the constraint) a *constant* one. Traits: `type` (a bound that promises
  nothing), `integer`, `float`, `number` (integer or float). Constant parameters are dimensions: `tensor<NxT>`, `vector<4xT>`,
  `tensor<Nx4xT>`. A parameter is visible only in its function; two functions may use one name.
- **Bounded: checked once.** The body is checked against the bound, not against each instance (as
  in Rust): `T: integer` makes `arith.addi` legal on `T`, `T: float` does not (`E154`). The
  declarations live in the op's `generics` attribute and types mention them as `Type::Generic`
  (printed by name).
- **Universal: checked at each use.** `<T>` accepts any use of `T` where the function is written (as
  in a C++ template) and is checked where it is instantiated, with `T` replaced by the call's type
  (`E155`). One `T` still has to be consistent: `arith.addi` and `arith.addf` on the same `T` is
  rejected where it is written (`E156`). See [`verify`](crate::doc::verify) for both, and `type.if`
  to choose a body by type.
- **Calls.** After symbols are resolved, every `func.call` is checked against its callee (the
  dialect's `finish` hook): argument and result counts (`E065`), types (`E066`), the number of
  generic arguments (`E102`), a type outside its constraint (`E103`), a parameter nothing
  determines (`E060`). Inference unifies the callee's signature with the call's types (`unify`):
  `T` must be one type everywhere, `N` comes from the shape. A caller's own parameter satisfies a
  constraint it implies (`U: integer` satisfies `number`).
- **Instances.** The `specialize` pass copies a generic function for each set of types a call gives it
  (`mix$i32`), applying the bindings with `types::subst` and resolving `type.if`; see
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
```

An address says where, not what, so the type an op reads, writes or steps over is written on the op: `llvm.load` and `llvm.store` take it from the value, `llvm.getelementptr`
and `llvm.alloca` name an element type (`elem_type`). `llvm.getelementptr` moves by `%n` values of that type; its indices may be `index` (they are cast to an integer of the
address width when the op goes to MLIR). Arithmetic and comparisons on an address go through `llvm.ptrtoint`. `{alignment = N}` on a load, a store or an atomic says the address is a multiple of `N` bytes.
`llvm.atomicrmw` and `llvm.cmpxchg` are the atomics (`llvm.atomicrmw add %p, %v seq_cst : !llvm.ptr, i32`), and `llvm.mlir.global` with `llvm.mlir.addressof` is static data (see `asm`). `E162` is a
type an address cannot lead to (a function type).

`llvm.alloca` is what `memref.alloca` lowers to, but a program may write it. Heap memory is made and freed by `memref` (`alloc`, `dealloc`), and an
address of a buffer comes from `memref.extract_aligned_pointer_as_index`; a byte count is a `memref<?xi8>`. There is no way back from an address to a `memref` (MLIR has none either). The `lower` pass does the
lowering of a `memref` to `!llvm.ptr` plus index arithmetic (see `verify.md`; `alloc`, `dealloc` and `copy` call
the program's `@malloc`, `@free` and `@memcpy`).

## Values that carry their type

There is no `any` type or dialect. A value with its type kept beside it is something a front end
builds from `struct`, `union`, `!llvm.ptr` and `memref` (a type identity and either the value or a `!llvm.ptr` to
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
%t = tensor.empty(%n) : tensor<?xf32>        tensor.extract / insert / splat / from_elements / dim / cast
```

One index per dimension (`E052`), indices are `index` (`E051`), an allocation is given one size per
`?`, a cast may only forget or fix dimensions (`E059`).

## `vector`

```text
%v = vector.from_elements %a, %b : vector<2xf32>    vector.splat / broadcast / extract / insert / shuffle / bitcast
%s = vector.extract_strided_slice %v {offsets = [1], sizes = [2], strides = [1]} : vector<4xf32> to vector<2xf32>
vector.insert_strided_slice, interleave, deinterleave, step, vscale, flat_transpose, matrix_multiply
vector.reduction <add>, %v : vector<4xf32> into f32     multi_reduction, scan, outerproduct, contract
vector.load / store / maskedload / maskedstore / expandload / compressstore / gather / scatter, transfer_read / write
vector.mask %m { op } : vector<4xi1> -> T            create_mask, constant_mask
```

Same ops as MLIR, verified by `E202`. Not done: `warp_execute_on_lane_0`, scalable extract/insert.

## `struct` and `union`

```text
%p = struct.make %a, %b : struct<x: f32, y: f32>          one operand per field, in order
%x = struct.extract %p, x : struct<x: f32, y: f32>
%q = struct.insert %v into %p, x : struct<x: f32, y: f32>
%u = union.make %v, f : union<i: i32, f: f32>
%i = union.extract %u, i : union<i: i32, f: f32>          reads the storage as that field
```

The field is a bare name kept in the `field` attribute. A wrong operand count is `E052`, a wrong
operand or aggregate kind `E051`, and a field the type does not have `E071`, marked on the field.

A sum type needs no op of its own: it is a `struct` of a tag and a `union` of the payloads, and a
`type.def` over type parameters makes it generic.

```text
type.def @Option<T: type> = struct<tag: i1, payload: union<some: T>>
type.def @Result<T: type, E: type> = struct<tag: i1, payload: union<ok: T, err: E>>

%p = union.make %x, some : union<some: T>             construct: the payload, then the tag
%o = struct.make %t, %p : @Option<T>
%tag = struct.extract %o, tag : @Option<T>            match: branch on the tag, then read that variant
cf.cond_br %tag, ^yes, ^no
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
type.def @pair<T: type> = tuple<T, T>        @pair<i32> in a type is tuple<i32, i32>
type.def @list<T: type> = tuple<T, @list<T>>   recursive: stays nominal
type.trait @numeric = integer, float          a trait: the union of others
```

Definitions may be used before they are written, also inside `module`s (`@lib::@pair<i32>`). A
trait is a set of kinds of type: `T: numeric` accepts integers and floats, and a parameter declared
`integer` may be used where `numeric` is required.

```text
%r = type.if {T = "integer"} -> (T) {        choose a body by the type T gets
  %s = arith.addi %a, %b : T
  type.yield %s : T
} else if {T = "float"} {
  %t = arith.addf %a, %b : T
  type.yield %t : T
} else {
  type.yield %a : T
}
```

`type.if` picks the first arm whose query (`T = "integer"`, `"!float"`, `i32`) holds for the
function's parameters, as `target.if` does for targets. Inside an arm `T` is what the query says, and
every arm yields the same types; with results an `else` is required. The ops are `type.if` and
`type.yield`; `E157`–`E159` report a bad query or a missing `else` (see [`verify`](crate::doc::verify)).

## Naming types: `where`

```text
func.func @f<T: type>(%a: M) -> M where M = tensor<4xT> { … }
```

Names for types, in scope in the signature and the body of that function only.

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
