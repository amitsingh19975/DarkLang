# Checking and the standard pipeline

`dark file.dil --check` runs the standard pipeline over the converted IR (`parser::passes`):

```text
 first pipeline   (optimize, without specializing)
verify-structure   what holds of any IR
verify-types       every value has a type; ops and returns against their descriptions
simplify           target selection and constant folding, on what needs no instance

 second pipeline  (specialize, then the first round again)
specialize         a generic function called with real types gets an instance (`mix$i32`)
simplify-instances the optimizing round again, on just the instances, where the types are known
verify-dialects    every dialect checks its own ops, on what is left
```

The two are `optimize_pipeline()` and `specialize_pipeline()`; `standard_pipeline()` is one after the
other, and `--no-specialize` with `--check` runs the first alone (plus the dialect checks). The first
pipeline does once what every instance would share, the ops a type parameter does not touch, and makes
the copies smaller and likelier to be identical (which `specialize` then merges); the second, which visits only the functions `specialize` made (the rest has not changed since the first),
does what only the real types make possible, such as folding arithmetic whose type was `T`. Optimizing is
the part that grows (`cse` and `dce` go in the round both pipelines share).

## Lowering

A lowering turns the ops of one dialect into ops of simpler ones. What a dialect lowers into may be
lowered in turn (`affine` into `scf`, `scf` into `cf`), so the `lower` pass goes on until nothing
is left to lower: each round it collects the rewrites of every dialect the module still has that can
be lowered, applies them once, and looks again.

Lowering is for what runs the IR itself: the VM and a debug build, where the compile has to be fast. A backend that
optimizes (MLIR, Cranelift) takes the IR the standard pipeline leaves, as it is: it has its own lowering and does
value numbering, loop motion and inlining better, so none of that is done here for it. `--check --lower` runs the
lowering pipeline after the standard one, with only cheap clean-up:

```text
lower-control, lower-packed, simplify-cfg, promote-allocs, split-slots, mem2reg, devirtualize, compact-vtables, lower, convert-memref-types, sroa, strip-ownership, simplify, simplify-cfg, symbol-dce, verify-structure, verify-types, verify-lowered
```

Structs stay values in the lowered IR (MLIR takes them by value; a backend with none, such as Cranelift, runs
`flatten-aggregates` itself: it passes every struct that crosses a function boundary or a block edge field by field, a
struct in a struct recursively, and reads and writes a struct in memory a field at a time at the offsets `ir::layout`
gives). A packed struct has no form in any backend, so `lower-packed` (first after `lower-control`) makes it the integer of
its fields' bits. The IR has no union: a front end writes one as its storage and its fields through memory (see `types.md`).
`split-slots` turns a struct slot used only a field at a time into a one element slot for each field, which `mem2reg` keeps
in registers: no memory at all. How a struct is laid out is the front end's choice, per type (none for C's, `reorder`,
`packed`, `[reorder, packed]`: see `types.md`). `vector` and `math` ops are final: the VM runs them itself and the JIT backends have
them (`lower-math` is for a target without the functions). `verify-lowered` ends the pipeline: every op in a function must
be of a dialect a backend takes (`arith`, `cf`, `func`, `llvm`, `ub`, `math`, `vector`, `builtin`, `struct`, `layout`,
plus the descriptor bridges), else `E161` names it, which is how a missing lowering shows up (generic functions are
templates and are not looked at).

Optimizing is left to the backend (MLIR). The optimizing passes (`affine-loop-*`, `purity`, `licm`, `inline`, `gvn`) stay registered by name
for a pipeline written with `--pipeline`, but no standard pipeline runs them.

A dialect takes part by naming what it lowers to (`IrDialect::lowers_to`, the preferred first; none
means its ops are what a backend takes) and giving the rewrites (`lowering_patterns(to, patterns)`).
`scf` lowers to `cf`: `scf.for` and `scf.while` become blocks and branches, and the values a loop
carries are block arguments. `affine` lowers to `scf`: an `affine.apply` becomes index arithmetic (`mod`, `floordiv` and `ceildiv` are
`remsi` taken twice, `floordivsi` and `ceildivsi`), and an `affine.for` is renamed in place to an `scf.for`
with its bounds as constants or the operands it had; one `lower` takes an affine loop to blocks. The pass fails with `E161` for each op that is left when a round changes
nothing (a `scf.yield` outside a loop has nothing to lower it), and when it has gone on for more rounds
than a chain of dialects is long (two dialects that lower into each other never end).

`memref` lowers the way MLIR's does: to a descriptor, `struct<alloc: !llvm.ptr, aligned: !llvm.ptr, offset: index,
size0.., stride0..>` (it depends on the rank only, so `memref.cast` changes nothing). The ops that
read or make a memref work on the fields: `memref.load` and `store` become `struct.extract`s of the
aligned address and the strides (a static stride is a constant), then an `llvm.getelementptr` and an `llvm.load` /
`llvm.store` of the element; `alloc` is `func.call @malloc(bytes) : (index) -> !llvm.ptr` and a `struct.make`; `alloca`
is an `llvm.alloca` and a `struct.make`; `dealloc` calls `@free` with the `alloc` field; `copy` calls
`@memcpy`; `dim` is a constant or the size field; `memref.extract_aligned_pointer_as_index` and
`memref.as_ptr` read the `aligned` field of the descriptor (`as_ptr` returns `!llvm.ptr` directly
and converts to `extract_aligned_pointer_as_index` + `inttoptr` for MLIR); `memref.from_ptr %p, %n`
constructs a contiguous 1D descriptor (classified as a non-owning `Alias` by the ownership pass,
and converted via `llvm.insertvalue` + `builtin.unrealized_conversion_cast` for MLIR); `memref.realloc`
and `memref.dealloc` accept `{unchecked}` to bypass ownership checks (stripped before MLIR, where
dynamic `memref.realloc` is expanded by `memref-expand-realloc`). The program declares `@malloc`, `@free` and `@memcpy` (`func.func private`):
which allocator backs a memref is its choice, not the IR's. `builtin.unrealized_conversion_cast`
(MLIR's) joins the old and new sides while the ops are
rewritten; `convert-memref-types` then retypes every `memref` value, argument, signature and type
attribute to its descriptor and removes them, so no `memref` type is left. `sroa` follows: a struct
that is only taken apart is its fields (`extract` of `make` / `insert`, and a struct block argument
whose every use is an `extract` becomes one argument per field), so the descriptor of a local buffer
is never built. A layout (`memref<4x8xf32, strided<[16, 1], offset: 2>>`, `?` for what is known at run time) is read
by `load` / `store` as `aligned + offset + Σ index · stride`; `memref.subview %m[offsets][sizes][strides]`
(an entry is a value or an integer) is a new descriptor over the same buffer; an unranked
`memref<*xf32>` is `struct<rank: index, descriptor: !llvm.ptr>`, and `memref.cast` to or from one keeps the
ranked descriptor in the frame (`llvm.alloca`, `llvm.store`) or reads it back (`llvm.load`); `memref.dim`
with an index known only at run time is a chain of `arith.select`s over the sizes. A buffer made
(`alloc`, `alloca`) or copied has the identity layout; an element of unknown size is reported with
`E161`.

`inline` (before `mem2reg`) replaces a call by the body of the function it names. A function marked
`attributes {alwaysinline}` or `attributes {inline}` is always inlined (LLVM's `alwaysinline`: no heuristic is asked) and one marked
`noinline` never is. For any other the cost model is LLVM's: each op costs 5 (constants, an
unconditional branch, a return and the `memref` descriptor casts are free), a call 25 and 5 for each
argument; the callee is inlined when that cost, less the bonuses, is under the threshold, which is 225
(325 for a callee marked `inlinehint`, 50 or 5 when the function the call is in is `optsize` or
`minsize`). The bonuses are 15000 for a `private` function called from one place (it is dead once
inlined) and 10 for each constant argument. A generic function and a declaration are never inlined. Calls inside structured loops (`scf.for`, `affine.for`, `scf.while`, `scf.execute_region`) receive a hot-loop bonus (+150 when not `optsize`/`minsize`) and inline flat (single-block callees) or via `scf.execute_region` (multi-block callees). In a CFG block, the block of the call is split; the callee's blocks are copied between the halves; each `func.return` branches to the second half, which takes the results as block arguments. A function that calls an
inlinable one is inlined into after that one, so a function that calls itself, or two that call each
other, are never inlined. A descriptor passed to an inlined function is never passed, so `sroa`
removes it.

`lower-control` is `lower` without `memref` and `dyn`: `mem2reg` must see stack slots before they are pointers, and `devirtualize` / `compact-vtables` must see `dyn.call` and `dyn.slot_word` before `lower` / `lower-dyn` expands them into raw `llvm.getelementptr` + `llvm.load` + `func.call_indirect`.

`devirtualize` folds `dyn.call` into direct `func.call` and `dyn.slot_word` into `arith.constant` whenever the vtable pointer resolves locally (through `llvm.mlir.addressof`, `struct.make`/`extract`/`insert`, local `alloca`s, CFG block arguments, and single-block wrapper functions) or via whole-program single-implementor RTA for closed-world traits whose vtables are `private`/`internal` and do not escape through raw pointer ops or `extern` calls (`devirtualize-local` omits RTA for open-world libraries). `compact-vtables` computes the live slot set per closed-world trait, compacts every vtable of that trait densely to `0..K`, updates surviving `dyn.*` slot indices, and drops unused relocations so `symbol-dce` removes dead private globals, thunks, and concrete methods. `dedup-vtables` folds structurally identical `private` vtable target functions and merges identical closed-world vtables of the same trait so a follow-up `devirtualize` can eliminate dispatch entirely when all live vtables collapse to one. `speculate-devirt-loops` (and full-program `speculate-devirt` / `speculate-devirt-3`) turns small closed-world traits (2..=N live implementors) in hot loops into versioned direct-call loops (hoisting loop-invariant vtable guards outside `scf.for`/`affine.for`/`scf.while`) or guarded direct-call diamonds (`cf.cond_br`, or `scf.execute_region` inside single-block loops) plus branchless `arith.select`/`arith.constant` for `dyn.slot_word`, letting `inline` inline virtual callees directly inside hot loops. `licm` hoists and deduplicates loop-invariant `dyn.call` vtable slot lookups out of `scf.for`/`affine.for` loops alongside `PURE` `dyn.slot_word` reads. `dead-fields` eliminates never-extracted fields and empty-struct tag fields from non-escaping `reorder` (non-`packed`) structs across SSA values and `private` function signatures while conservatively pinning C-layout, packed, public/extern/address-taken ABI, nested, and memory/layout/cast-touched structs; `elim-empty-structs` then removes zero-field tag structs (`struct<>`, `struct<reorder>`) from `private` function parameters/results, calls, CFG block arguments, `scf.for`/`scf.execute_region`, `arith.select`, and unused `struct.make`/`ub.poison` ops. `devirtualize`, `compact-vtables`, `dedup-vtables`, `speculate-devirt-loops`, `dead-fields`, and `elim-empty-structs` run in `OPT` and the JIT (`FOR_MLIR`) pipeline (`OPT` also runs `inline` and `licm`; library builds use `devirtualize-local`, `dead-fields`, and `elim-empty-structs`).

`mem2reg` comes after the control lowering because it only sees accesses that are in one CFG region: a slot
loaded and stored inside an `scf.for` body is in a nested region, and stays in memory until the loop
is blocks and branches. It turns a one-element stack slot (`memref.alloca` of one element) that is only
loaded and stored into SSA values: a block argument where paths meet, a `ub.poison` where no store
reaches a load. A slot that is passed on, or whose address is stored, stays.

The rewrites are built with the `Rewriter` and run by `apply_patterns_once` (`parser::rewrite`), once,
with no folding or cleanup: `create_block`, `add_block_arg`, `inline_region_after` (move a region's
blocks into the parent region), `split_block`, `create_at_end`, and `OpSpec::successor` for branches.
An `scf.for` compares its counter signed (`slt`).

## `verify-ownership`

Part of the first pipeline (`--check` runs it, right after `verify-types`); a module with no
`memref.alloc`, `memref.alloca` or mode is skipped after one look at the arena. The leak check is
opt-in: `--pipeline "verify-structure, verify-types, verify-ownership"`.
Ownership is attributes, no new types or ops. A parameter has a mode in its attribute dictionary,
a result in `attributes {res_attrs = [{own}]}`:

| mode | meaning |
|---|---|
| `{own}` | taken (parameter) or given (result): the callee frees it, or the caller does |
| `{borrow}` | read only, for the call |
| `{mut}` | read and write, for the call; the only way to reach the value meanwhile |
| `{out}` | starts uninitialized; written on every path before the function returns |

`memref.alloc` is always owned; `memref.dealloc` frees only an owned value. A `memref.alloca` belongs
to its frame: it can be lent (`{borrow}`, `{mut}`, `{out}`) and is freed when the function returns, but
returning it, storing it, passing it to an `{own}` parameter (also through a cast or a branch) is
`E173`, and freeing it is `E164`. A value is consumed by
`dealloc`, an `{own}` parameter, a return into an `{own}` result, a branch that passes it on, a store
of it, and `memref.cast` (the result is the same object, so it is owned in turn). Errors: `E163` use
after move, `E164` consuming a borrow, `E165` writing through a borrow, `E166` one value passed twice
to a call with an exclusive parameter, `E167`/`E168` an `{out}` not written / read first, `E169` a leak (what `insert-drops` has not already dropped)
(`verify-ownership` only), `E170` a join of owned and not owned, `E171` a bad mode, `E172` freeing
what is not owned. `strip-ownership` (in `LOWER`) replaces each mode by the hints a backend can use, on the parameter (or result) in `arg_attrs` / `res_attrs`: `own` is `noalias`; `borrow` is `readonly` and `nocapture`; `mut` is `noalias` and `nocapture`; `out` is `noalias`, `writeonly` and `nocapture`. They refer to the memory the buffer points at (for a memref, the pointers in its descriptor). The modes were checked by `verify-ownership`, so the hints can be relied on. Callees are found by name over
the whole module; a call to a function that is not defined is unchecked. `copy` is a property of a
type (the traits), not a mode; a clone is a function taking a `{borrow}` and giving an `{own}`.

`simplify-cfg` tidies the blocks the lowering and `inline` leave: a `cf.cond_br` on a constant (or with
one target both ways) becomes a `cf.br`; a block no branch leads to is erased; a block of one
`cf.br` and no arguments is skipped by what branches to it; a block entered by one `cf.br` only is
merged into the block that ends in it. The entry block never goes. `simplify` also folds identities
(`x + 0`, `x * 1`, `x << 0`, `x * 0`, `x & 0`, for any integer wider than one bit and for `index`).

`promote-allocs` puts a `memref.alloc` on the stack (`memref.alloca`, moved to the start of the function,
its `dealloc`s erased) when its shape is static, it is at most 1 KiB (8 KiB for a function's buffers
together), and it cannot escape: it is only loaded, stored into, measured, copied, viewed (`cast`,
`subview`) and freed, or passed to a call whose parameter is `{borrow}`, `{mut}` or `{out}` (a
declaration's modes are trusted). Returning it, storing it, branching with it, or passing it to an
`{own}` or an unmoded parameter keeps it on the heap. `mem2reg` then often removes the slot.

`symbol-dce` (last in `LOWER`) removes a `private` function with a body that nothing kept reaches: the
roots are the functions that are not private and anything referred to outside every function, and
a function is kept when a kept one names it (a call, or any symbol reference in an attribute). A
declaration is never removed. After `inline` it takes away the callees that were inlined everywhere.

The memory part of `gvn` works on `memref.load` and `memref.store`: a load of a place
stored to or loaded from on every path into its block (a dataflow over the function) is that value, and a store overwritten
within its block before anything may read it is erased. What a store
may change is decided by the ownership: the same buffer at indices that differ by a constant, two
buffers one of which is exclusive (`{own}`, `{mut}`, `{out}`), or a local allocation that has not
escaped, do not alias. A call ends what is known about the buffers it may reach; a `{borrow}`
parameter, an exclusive parameter not given to it, and a non-escaping local allocation survive it.

`licm` (first in `LOWER`, while loops are still `scf.for` / `affine.for`) moves out of a loop what it
does again and again unchanged, innermost loop first: a pure op whose operands are defined outside; an
op that may trap (a division) only when the loop certainly runs (constant bounds, lower below upper);
a `memref.load` of a place nothing in the loop may write (the same alias rules as `gvn`); and a
`memref.alloc` in the body, sized from outside, freed in the body and never leaving its turn (not
yielded, stored out or given as `{own}`): it is made once before the loop and freed once after it.

`attributes {pure}` on a function promises it writes nothing but its own local buffers, calls only pure
functions, does nothing else with an effect, and ends; it may read what it is given. `verify-purity`
(`E174`) checks the body, a declaration is trusted. Then: `purity` marks a call to it that is given no
memref or pointer as a pure op (so `simplify`, `licm` and the rest move, share and drop it) and erases
a call whose result is unused; `licm` moves a pure call that reads buffers out of a loop that writes
none of them; `gvn` makes two equal pure calls with no write between one, and a pure call no
longer ends what is known about memory (it only reads what it is given).

`gvn` is the one value-numbering pass (it replaced `cse` and `mem-opt`). In rounds, until nothing changes, it:
moves the constants of blocks other than the entry to the top of the entry; makes two pure ops that are equal (name,
operands, attributes, result types; either order for a commutative op; a comparison and its swap, `slt a, b` and
`sgt b, a`; calls `purity` has marked) one when the earlier dominates the later; replaces an op the dialect says is an
identity (`IrDialect::identity`, answering with an operand or an integer: `arith` knows `x + 0`, `x * 1`, `x - x`,
`x ^ x`, `x * 0`, `x < x`, `select` of a constant, for integers) by it; removes a block argument every branch fills
with one value, and merges two filled alike; on the only edge into a block, takes what a branch condition says (the
condition is true there, and `a == b` makes the two one value, the constant if one is); and does the memory part above,
which includes load PRE: a load that opens a block and is known at the end of all but one predecessor is made on
that one, and the block takes the value as an argument (round a loop this lifts the load before it, or carries a stored
value round the back edge). `inline` gives the values of the body it copies new names, so that a function never names
two values alike.

`memref.field %s, a : memref<struct<a: i32, b: f64>> to memref<i32>` is a view of one field of a struct
that lives in memory (a rank-0 `memref<struct<…>>`): a memref of the field over the same
memory, so loads and stores through it change the field in place. It lowers to the aligned address
moved on by the field's byte offset, from `ir::layout` (C rules: fields in order, each at a multiple
of its alignment, the whole padded to the largest alignment; with `reorder`, the most aligned placed
first). The same layout gives the size of a buffer of a struct or a tuple. For ownership a view has
the rights of its whole (read only for a `{borrow}`, writable for the rest) but is never owned: it
cannot be freed or given away, and a view of a stack slot cannot leave the frame. Two memrefs are
the same memory unless their views go through different fields of a struct: `E166` compares those
paths, so the views of `.a` and `.b` can be lent together while `.a` twice, or a field with its whole,
cannot.

The aggregate ops are `struct.make` / `extract` / `insert` and `struct.unpack` (every field at once, as results). A tuple is not a separate
kind: `tuple<i32, f32>` is the struct whose fields are named `0` and `1` (a field may be named by its
position), so the struct ops do for it, the layout queries `layout.size_of`, `layout.align_of` and
`layout.offset_of` (an `index`, folded to a constant by `simplify` once the type is concrete), and the
address ops `memref.field` (a memref view of a field) and `llvm.getelementptr` with the aggregate type and the indices `[0, n]` (the address of field `n`, the
pointer moved on by the layout's byte offset). `simplify` forwards a field or element of what was just
made, through `make` and `unpack`.

The verifier does not drop anything; it checks that every owned value is, on every path, freed
(`memref.dealloc`), moved on (an `{own}` parameter or result, a store, a branch) or leaked on purpose; a
path that ends without one is `E169` (the check is part of `verify-ownership`, always on). The pass
`insert-drops` runs just before it and writes the drops the front end left out, at the last use of the
owner and of its views, for a `memref` (`memref.dealloc`) and for a type with a function marked
`attributes {drop}` (`func.func private @close(!res.fd {own}) attributes {drop}`). It leaves structs
and memory that holds owners to the front end, so those still report `E169`; so does a type whose
drop function is marked `attributes {drop = "manual"}`. A drop that is
already written consumes the owner, so the pass adds nothing to it.
`memref.leak %b : T` gives up the lifetime of an owned buffer: it consumes `%b` (so a use, a free or a
second leak after it is `E163`; only an owner can leak, so a borrow is `E164` and a stack slot `E173`),
nothing frees it, and the views taken from it stay valid since their parent never dies. With a
result, `%s = memref.leak %b : T`, the result is a view that is never freed: it can be read, written,
stored and returned, and not freed or given to an `{own}` parameter (`E164`). It lowers to nothing.
Which function is a type's destructor, when a value dies, and the order of fields are the front
end's: it inserts the calls, and this check proves it placed them correctly.

A struct that holds a `memref` or a `!llvm.ptr` is not a way around the checks: the checker keeps one
kind per buffer in it. The rule is that an op moves what it consumes and borrows what it reads.
`struct.make` / `struct.insert` move an owned operand in (a view stays the view it was);
`{borrow = ["a"]}` or `{mut = ["b"]}` on the op lends an owned operand instead, and it stays owned (the
fields are listed by name). `struct.extract` lends the field read only for as long as the struct lives;
`{mut}` lends it exclusively, `{own}` moves it out (`E164` if the field is a view). `struct.unpack` moves
every field out and consumes the struct; `{borrow}` or `{mut}` on it lends the fields as views instead
and leaves the struct as it was. A struct with a field moved out is partly moved: that field,
or the struct as a whole, is `E163` afterwards, the other fields are still there. A struct that still
owns a buffer on some path is `E169`; replacing an owned field with `struct.insert` is `E175` unless it
was taken out first. A mode on a struct parameter or result applies to every buffer in it (`E171` on a
struct with none). A struct holding a `memref.alloca` slot cannot be returned or given away (`E173`). Buffers held in
memory are tracked too (below).

A view, or a struct field that holds one, is a **loan** of the memory it was taken from, and it lasts
as long as its holder is used (by last use, not by scope): the result of `memref.field`, a buffer
stored in a struct with `{borrow}` / `{mut}`, a view stored in a struct, a field read out with
`struct.extract`. While a loan is held, any use of the same memory has to allow it. A loan that is
exclusive (`{mut}`, or any field view of an owned memref) allows nothing else; one that is read only
allows only reads; different fields of a struct do not overlap. Freeing, writing,
moving, lending mutably or reading the owner (or another view) against a held loan is `E176`, with
the place the loan began and the later use that keeps it alive. A struct holding a loan is a holder
in turn, so `struct.make %a, %x {borrow = ["v"]}` while `%a` holds an exclusive loan of `%x` is
`E176`, in either order. A cast and `memref.leak` keep the memory alive and are not uses against a
loan. A view that a function returns outlives it, so it can only be a view of memory the caller lent (a
`{borrow}` or `{mut}` parameter); returning a view, or a struct holding one, of a buffer this function
owns (`memref.alloc`, an `{own}` parameter) or of a stack slot is `E177`. A call whose result is
`{borrow}` or `{mut}` returns a view of what it was lent, so the result holds a loan of every argument
passed to a parameter that is not `{own}` or `{out}` (an exclusive one only from a `{mut}` parameter, for
a `{mut}` result), until its last use. A `memref.subview` window is a loan of the part it names: in each dimension
the elements `offset + k*stride` for `k < size`, when those are integers in the op. Two windows of one
buffer conflict only if they can share an element: they are apart when, in some dimension, their ranges
do not meet, or both step by the same stride (above 1) from offsets that differ modulo the stride
(`[0][4][2]` and `[1][4][2]`). A window onto a window is composed into one onto the buffer. An offset that
is a constant, or a value plus a constant (`%i` and `%i + 2` through `arith.addi`), is compared with
others that start from the same value; an offset or size known only at run time, from different values,
may be anywhere, so it conflicts with everything of that buffer. A negative stride counts the elements
it visits the same way.
Also applies to `E166` (two windows passed to one call). A result written
`{mut, from = [0]}` says which parameters its view is of: the call holds loans of those arguments only,
and a function that returns a view of another parameter is `E178`. Without `from` the result is held
against every lendable argument. A view that is only read (loaded from, copied from, given to a `{borrow}`
parameter) holds a read only loan, so two views of one field that are only read do not conflict; one
that is written, kept or passed anywhere else holds it exclusively. `strip-ownership` also removes the
`own` / `borrow` / `mut` markers from `struct.make`, `struct.extract` and the like. A struct parameter or result can give its fields modes of their own
(`{own = ["a"], borrow = ["b"]}`): the call moves the owned fields out of the caller's struct and lends
the others, and the function that returns one moves its owned fields out. A name in a call is looked up
from where the call is made, so a nested module can have a `take` of its own.

Structured
control flow is followed too (`scf.for`, `scf.while`, `affine.for`, `target.if`): a body is analysed from the state
before it, and a loop body again from the state its last pass left, so an outer buffer a body frees or
moves is already moved on the second pass (`E163`); what a body allocates must be freed, yielded or
moved before its end (`E169`). A value a loop is given as an `iter_arg` (or an `scf.while` init) is handed
to the loop: its body argument owns it, `scf.yield` / `scf.condition` pass it on, and the loop's result owns
what the last pass yielded. A `target.if` runs one of its bodies (none, without an `else`). Loans are live
through all of a loop's body when a holder is used in it. A region of several blocks (branches inside a body) is followed along all its paths, and a loan that goes
into a loop through an `iter_arg`, or comes out through its result, is held by the carrier for as long as the
carrier lives.

Memory that holds buffers: in memory this function allocates, a rank 0 slot of a buffer (`memref<memref<…>>`),
a field of a `memref<struct<…>>` taken with `memref.field`, or a whole struct of buffers is either full
(owns a buffer) or empty. `memref.store %b, %slot[]` moves an owned buffer in; storing over a slot that may
be full loses that buffer (`E175`). `memref.load %slot[]` lends the buffer read only (a loan of the slot,
like any view), `{mut}` lends it exclusively, `{own}` moves it out and leaves the slot empty; loading from a
slot that is empty on every path to the load is `E179`. Freeing the memory while a slot may be full, or
returning with a `memref.alloca` slot full (it goes with the frame), is `E180`; `memref.leak` of the memory
gives up what it owns. Memory that is given away, or passed to a `{mut}`, `{own}` or `{out}` parameter, may
be filled or emptied by the callee, so its slots are not followed after that. A slot that is empty on
only some of the paths to a load is reported too (`E179` says "may hold no buffer"). The elements of an
array of buffers are slots of their own for every index known at the access: storing an element twice, loading
one nothing was stored in and freeing the array with one in it are the same errors. An index only known at
run time may be any element, so such a store leaves the array possibly holding a buffer: it has to be taken
apart by a function that takes it `{own}`, which is the way to drop an array of buffers. Memory that
this function did not allocate (a parameter, a call result) has its contents followed only as views: a load
is a view of the slot, `{own}` or `{mut}` out of memory that is only lent is `E164` / `E165`, and what is
in it when the function starts is the caller's.
A view stored in memory is a loan the memory holds for as long as it lives, and what is loaded from that
slot holds it too. Storing a view of something this function owns in memory that outlives the function (a
parameter) is `E181`; a container that holds one cannot be returned (`E177`). An element access of a buffer
is checked against the windows held of it: an index the window does not visit does not conflict, one it
visits or one only known at run time does.

Regions say how a function's views relate to its arguments, the way a lifetime does. A parameter
named `{mut, region = "a"}` is the memory `a`; another parameter or a result marked `holds = ["a"]` has views of
it. In the callee those views are views of that parameter (so changing it while they are used is `E176`);
a result that holds `a` is a view of the argument passed for `a`, and the function can return nothing else
(`E178`); a call whose argument holds views of other memory than what it passes as `a` is `E183`. The callee
is allowed to use the memory and its views together, since it knows which is which, so a caller does not
get `E166` for passing both; but if it may change the region (`{mut}`, `{own}`) the views are not what they
were after the call, and using the argument again is a conflict.

Checked against a reference: `testing/oracle.rs` is an interpreter that runs a program and watches its
memory by the rules above (heap, moves, views that live to their last use), without any of the checker's
analysis. `testing/ownership_fuzz.rs` writes programs (mostly correct, with some chaos and with statements
deleted, repeated or swapped), runs both, and holds the checker to it: if an execution does something the
rules forbid, the checker must reject the program, and a program the generator wrote correctly and the
interpreter finds correct must be accepted. 240,000 programs have agreed. It found, and the tests now pin:
a buffer put into one struct twice with a way to change it (`E182`), a call that reads a buffer beside an
exclusive view of it, and a buffer taken out of a slot while a borrow of it is used after. A quick run is
part of the tests; `FUZZ_COUNT=60000 FUZZ_SEED=1 cargo test -p dark-lang-dil --lib fuzz_long -- --ignored
--nocapture` runs more. The fuzz writes buffers, structs of them, slots, calls, regions, branches and
loops (carried and `while`), windows, array elements, per-field modes, `{alias}` and `{unchecked}` (a
violation after an unchecked op ran is counted as excused, not as a miss). It found, and the tests pin: a
view of a view whose parent is used while the child lives, a store at a run-time index over a possibly full
array (`E175`), a move into a loop, `yield`, `condition` or `return` while a view is live, and an owning
load from a slot that holds a view. A view stays alive for an access only through the cells of what is used later (a window inside it does not keep the rest
alive). One kind of program the check rejects and no single run gets wrong: two windows that overlap, each used on a different
way of a branch, since a loan is held from where it is made to its last use on any path. Windows are compared by the cells they visit, so `[0::2]` and the
element at `1` do not conflict.

A parameter's `holds` can name regions for the whole value (`holds = ["a"]`) or for each field of a struct
(`holds = {a = ["x"], b = ["y"]}`), and on memory that holds views (a slot, an array) it says what is stored
in it is of those regions. In the callee the views are loans of those parameters: the struct's fields each
of theirs, what is loaded from the memory of its. At a call each field, and what has been stored in the memory
by that point, has to be of what is passed for its regions (`E183`); what the callee stores into such memory
has to be of them too. A result can do the same per field, and the function can return in each field only
what it names (`E178`). Freeing memory does not read what it holds, so a free does not keep the views stored
in it alive.

Where the program knows better, it says so. A parameter marked `{alias}` may be the same memory as another
argument: the callee can read and write it, and not free it or give it away (`E164`); nothing is promised
of it, so a caller can pass one buffer to two `{alias}` parameters, or to an `{alias}` and a `{mut}` one,
without `E166`, and a view of it is held against nothing. An op marked `{unchecked}` is trusted
(`memref.dealloc %b {unchecked}`, `func.call @f(%b) {unchecked}`, and the same on `memref.load`,
`memref.store`, `memref.copy`): what it moves is moved, and its operands are not checked, held against a
loan or reported. Both are visible in the IR, so a review can find them.

Cost: the check is linear in the ops. Straight code and any region whose branches only go forward is one
pass; a loop body is run again only until its state stops changing (a read-only body settles in one pass),
and the loans held across a loop are worked out from what its body uses, so loops nested to any depth cost
what their bodies do. Loans held at once are looked up by the memory and the place they touch (a field, or
a span of elements), and values that hold the same loans are looked at together, so thousands of live
views or windows of one buffer cost a few milliseconds. A typical file spends about a tenth of its check
time here.

What the check does not decide, and what it does about each: two run-time values the code does not
relate (`%i` and `%j`) may be equal, so windows and elements at them are taken to overlap (a front end that
knows better writes `%j = %i + 4`, which is compared by the difference); a callee given memory to change
or take may do anything to its slots, so they are not followed after the call; a call to a function with no
modes is taken to read what it is given; and memory reached through a bare `!llvm.ptr` has no known origin, so a
`!llvm.ptr` is checked as a value (moved, freed, leaked) and not through what it points at.

The check runs on generic code and then again on the instances that `specialize` made
(`verify-ownership-instances`): a type parameter may be a buffer, so a generic body can only be followed as far as
its modes show, and the instance knows what the types hold. `{own}` and the other modes are allowed on a type
parameter and on a struct of one.

Two passes say what the check did, for the person who wonders why: `explain-ownership` prints, for each
function, each value's kind, where that began, the buffers a struct holds and the loans it holds;
`audit-ownership` lists every `{alias}` parameter, `{unchecked}` op and `memref.leak`, with a count. Run them
with `--pipeline "verify-structure, verify-types, explain-ownership"`.

## Reports, and how a front end shows them

An analysis that finds something the user caused does not write the message. It makes a `Report`
(`parser::report`): a `Kind` with its arguments as values (`UseAfterMove { value, moved_by }`, with
`moved_by` an `Action` such as `GiveToParam { callee, param }`), the place it is at, and the other
places that explain it, each with a `Role` (`Origin`, `Moved`, `FirstUse`...). `PassDiagnostics::report`
shows it:

1. A front end that set a `DiagnosticMapper` (`ctx.extension::<MapperSlot>().set(..)`) is asked. It
   returns a `Mapped`: its own code and message, the text of the primary label, labels, notes and
   help, in its own words, naming values as its source does (`MapCx::value_name`).
2. Otherwise `render_default` words the report in the IR's terms.

Where a report points is the location of the op: a front end gives its ops `Loc::Source { source,
first, last }`, tokens of a buffer it registered (`ctx.extension::<SourceRegistry>().add(buffer)`; any
`TokenizedBuffer` is a `TokenSource`), and a value `Value::loc`, the tokens of its name. The span is
then rendered from the front end's buffer, not from IR text. Rewrites give the ops they make the
location of the op they replace (`Editor::set_loc`, set by the driver for each pattern), and `inline`
gives each copied op `callsite(its own at the call's)`, so a message also says "inlined from here".
Locations without such a source (a parsed `.dil` file) fall back to the IR text as before.

A use is shown at the variable when the front end said where it is written
(`Builder::set_operand_loc`, `Op::operand_locs`), else at the whole op. A function is named in a
message by its `Loc::Name` if it has one (what the source calls it), else `@name`. A front end that
does not want to write Rust gives a `TemplateMapper` a `Template` per kind (`UseAfterMove`) or per
catalog code (`E244`): message, code, primary label, labels by role (`origin`, `moved`, ...), notes and
help, with `{value}`, `{callee}`, `{param}`, `{action}`, `{mode}`, `{given}` filled in. For a catalog diagnostic the placeholders are the names of the arguments it was made with (`ConcreteOpOnParam(op, param, instead)` gives `{op}`, `{param}` and `{instead}`; `Diag::args`). `TemplateMapper::parse` reads the same table from text (`[UseAfterMove]`, `message = ...`, `label.moved = ...`, `help = ...`), so a front end keeps its messages in a file. Locations of a
front end's tokens print as `loc(source(file, first, last))` and read back.

What is the user's and what is the IR's: the catalog entry says (`class: User` on the entry puts `Diag::class` at `User`; an entry without it is an invariant). Ownership reports and the generic errors (`E241`–`E244`) are user errors. The verify passes and `E161`
are invariants of the IR: they stay in IR terms (the op as IR text), and a front end should treat them
as an internal error. A front end's code (`E0382`) is registered on first use.

## Passes on shards

A pass that looks at one function at a time can run on several threads. `Pass::shard_factory`
says so (and gives a copy of the pass for each shard): `simplify`, `mem2reg` and `lower` do. When the
pass manager meets a run of such passes at the start of a pipeline over the module, and the module is
big (`PassManager::shard_min_ops`, 50,000 ops) and splits, it cuts the module into shards
(`Module::split_shards`: modules of their own over whole segments of the arenas, nothing copied),
runs the whole run of passes on every shard at the same time, and joins the shards. A module splits
when it was converted in parallel (its groups start on segment boundaries); a small or sequentially
converted module is one group, and the passes run on it as usual. A hook that reads the whole module
around each pass (`--print-ir-after`, `--verify-each`) keeps the passes on the whole module, and
so does `--threads 1`. In a shard the spans and locations are read-only, and the functions are all
that is there, so the pass must not look up symbols or touch other functions. The names a pass
generates (`%r12`) come from ids, which differ between a shard and the whole.

`simplify` is two passes run as one walk: `target-eval` (`target.if` chains, and a function whose
`target` attribute does not hold) and `fold-constants` (arithmetic on constants). Each stays
available by name, and `--pipeline 'verify-structure, verify-types, target-eval, fold-constants, verify-dialects'`
gives the same result with two walks: running them together saves a walk of the module and lets the
stages overlap, since a rewrite of one kind queues the ops another can then act on.

`--target aarch64-apple-darwin` says which target the IR is compiled for (default: this machine);
`--pipeline "verify-structure, func(...)"` runs other passes, written as text.

## Why this order

The structure is checked first because everything after it reads the IR assuming it holds. The
dialects are checked **last**, after the target is settled and the branches that cannot be taken
are gone. A check that depends on the target (assembly against the architecture it is for) then
never sees a branch meant for another one, and **every** dialect gets that, not only `asm`: a
mistake in code that is removed for this target is not held against the module, and code that
survives is checked against the target it will run on.

## Types are written

Nothing in dil infers a type: a result type is written where the value is defined (`: i32` on an
`arith.addi`, `-> (i32)` on a call), and a front end that wants inference does it before it emits
dil. The converter only fills in what the text order cannot say, such as the type of a value used
before the block that defines it, from the block's own arguments. So what `verify-types` checks is
the whole truth about the types of a module, and every pass after it may rely on it.

## `verify-types`

On every op, in parallel for a big module:

- every value it defines (results, block arguments) has a type (`E122` otherwise; a front end that
  forgot one is told which value);
- an op that a dialect describes with an `OpSpec` has the number of operands and results the
  description gives, each operand entry has one type that its constraint accepts (`IntLike`,
  `FloatLike`, ...), and each result has the type the description derives (`Same`, `BoolLike`,
  `Element`, ...);
- the ops no description covers are checked by their dialect (`IrDialect::as_type_verifier`):
  `arith.cmpi`/`cmpf`/`select`, and a `func.return` against the types its function declares.

A type parameter (`T: integer`) satisfies what its constraint says; its constraint was checked when
the generic function was converted. These checks also run on IR that was built some other way, which
the converter never saw: `--verify-each` adds `verify-types` after every pass in a pipeline, so a
pass that breaks a type is the one named in the report.

## `specialize`

```text
%p = func.call @mix(%x, %x) : (i32, i32) -> i32          becomes   func.call @"mix$i32"(%x, %x)
```

A call of a generic function whose parameters all get real types is answered by an **instance**: a
copy of the function with the parameters replaced, named `mix$i32`, with no parameters of its own. Its
`gen` ops are lowered to the concrete ops their meaning gives for those types (`gen.add` on `i32` is
`arith.addi`; see [`generics`](crate::doc::generics)). So what the instance holds is plain code, and the passes after it (`simplify`, the dialect
checks) treat it like any other function.

- **One instance per set of types.** Instances are found by function and types, so a hundred calls with
  `i32` make one copy, and a recursive instance calls itself.
- **Identical instances are one function.** After a copy is made, what it holds is fingerprinted
  (ops, attributes, types, and what each op reads as a position, not by name) once its `gen` ops are lowered; a copy that comes out
  the same as an existing instance (a parameter the body does not use) is dropped and its calls use
  the existing one.
- **In turn.** Calls inside an instance are specialized too.
- **What is left alone.** The generic function stays (other modules may use it; a program compiled
  whole can drop the ones nothing reaches with `erase-generics`, or `--erase-generics` with `--check`,
  which keeps a generic function that a function which stays refers to, directly or through another); a call made from
  another generic function that is not itself instantiated names parameters, not types, and waits.
  Nothing happens, and the module is not opened for editing, when there is no generic function.

## Generic parameters and bounds

```text
func.func @id(%a: !gen.t<0>) -> !gen.t<0> { ... }         no bound: `type`, only moved and passed on
!T = !gen.t<0: number>
func.func @add(%a: !T, %b: !T) -> !T {
  %s = gen.add %a, %b : !T                                  a `gen` op, allowed by the bound
  ...
```

A body applies **`gen` ops** to a parameter, never a concrete op: `arith.addi` on `!T` is `E244`, which
names the `gen` op to write instead. A parameter carries its bound on every use (`E246` when two uses of
one position differ, `E245` for one that is not a parameter), and is **checked once**, where the function
is written: a `gen` op its bound does not give is `E241` (`!gen.t<0: float>` gives no `gen.and`;
`!gen.t<0>` is bounded by `type`, which gives nothing, so it can only be moved, copied and passed on). On a concrete
type a `gen` op needs a meaning (`E243`), and a `gen.trait` naming an unknown operation is `E242`. A call
only has to satisfy the bound (`E103`), so an instance never fails. There is no choice by type in a body
(the old `type.if` is gone); see [`generics`](crate::doc::generics).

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

`#{...}` is short for `attributes {...}`. `target-eval` answers the dictionary like a `target.if`
query (all properties must hold) and erases the function when it does not, before anything checks
its body. A function removed this way cannot be called from one that stays: the dialect verifier
says so. Guard such a call with a `target.if`, or give the caller the same attribute.

## `target.if`

```text
target.if {arch = "aarch64"} { asm.block aarch64 ... { ... } }
else if {arch = "x86_64"} { asm.block x86_64 ... { ... } }
else { ... }
```

The first query that holds decides; its body takes the place of the `target.if` and the other
bodies are erased, with everything in them. `else if` and `else` are optional, and arms nest. A body
yields no values and does not end the block: there is no branch on a target at run time, so no value
that differs between targets.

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

## Memory, Copy-Elision & Partial Escape Passes (`rls`, `cell-reuse`, `pea`)

- **`rls`** (Result Location Semantics): elides intra-function temporary aggregate `llvm.alloca` + `llvm.load` + `llvm.store` copies into destination slots, and rewrites non-exported, non-address-taken internal helper functions returning large aggregates (`> 16` bytes) to a hidden trailing SRET destination `!llvm.ptr` with NRVO and multi-hop call forwarding.
- **`cell-reuse`** (Perceus heap cell reuse): reuses freed same-size `memref.alloc` or `malloc`/`dark_alloc` cells in place when a `dealloc`/`free` is followed by a matching allocation on the same path, and elides redundant writes (and now-dead loads) of fields whose SSA values did not change.
- **`pea`** (Partial Escape Analysis): virtualizes fixed-size `memref.alloc` and constant-size `malloc`/`dark_alloc` objects into SSA registers along non-escaping hot branches while sinking allocation + field materialization strictly onto cold escaping branch(es).

## Speculative Guards, Niche SIMD, AoS->SoA & `Shaped` Autoscheduling (`speculate-guards`, `niche-simd`, `aos-to-soa`, `shaped-schedule`)

- **`speculate-guards`**: emits a single preheader runtime guard (`scf.execute_region` + `cf.cond_br`) for dynamic invariants — unit stride (`stride == 1`) in strided loops, loop-invariant hot-variant branches inside `scf.for`, and `Contiguous` / `NoAlias` guards for gated `rewrite.rule` calls — specializing the fast path and keeping the generic fallback. When `hl-egraph` runs next (and when the MLIR tiering JIT builds `f$spec` with profiled `strides`, `noalias_pairs`, or `hot_tags`), proven runtime facts (`Contiguous`, `NoAlias`, `ExactLen`, `HotVariant`) are seeded directly into Stage 1 `rewrite` saturation and LLVM `llvm.noalias` attributes.
- **`niche-simd`**: vectorizes unit-step `scf.for` loops over niche-encoded optional/enum arrays and slices (`Option(NonZero(u32/i32/i64))`, `Option(bool)`, `Option(Ptr(T))`, etc.) into branchless sentinel-masked SIMD (`vector.load`/`llvm.load` -> `arith.cmpi ne %vec, %sentinel` -> vectorized ops -> `arith.select` -> `vector.reduction` / `vector.store`) plus a scalar tail loop.
- **`aos-to-soa`**: transposes non-escaping local `memref.alloc`/`memref.alloca` and stack `llvm.alloca` arrays of `struct<reorder, ...>` (never `@repr(c)` or `packed`) into parallel per-field contiguous SoA arrays, dropping write-only cold fields to eliminate wasted cache traffic and unlock contiguous SIMD loads.
- **`shaped-schedule`**: fuses producer-consumer `affine.for` nests (`affine-loop-fusion`), promotes fused temporary buffers to registers (`affine-scalrep`) and deletes dead intermediate `memref.alloc`s, then selects a cost-driven schedule: 1D CPU SIMD vectorization (`vector.load`/`vector.store`), 2D+ CPU loop interchange + cache tiling (`step 32`), or `gpu.launch` kernel dispatch on GPU targets / `schedule = "gpu"` functions.

## Scalable Vector Lowering (`lower-scalable-vectors`, `flatten-scalable-aggregates`)

- **`lower-scalable-vectors`**: runs early in `OPT`, `OPT_SPECULATE`, `FOR_MLIR`, and `FOR_MLIR_LIBRARY`. On fixed-SIMD targets (ARM64 NEON, x86-64 SSE2/AVX2/AVX-512, Wasm SIMD128, scalar targets), it specializes every `vector<[N]xT>` to `vector<(N * k)xT>` and rewrites `vector.vscale` / `llvm.intr.vscale` to constant `k` (`1` for 128-bit, `2` for 256-bit AVX2, `4` for 512-bit AVX-512) before downstream optimization passes run. On targets with native scalable SIMD (ARM SVE/SVE2, RISC-V RVV, or native hosts with `vscale() > 1`), scalable vectors are preserved verbatim.
- **`flatten-scalable-aggregates`**: selective mode of `flatten-aggregates` that dissolves only structs containing scalable vectors (such as `Option(Simd(T))`, `(Simd(T), Simd(T))`, or register-only local structs) into leaf SSA values across calls, returns, and block arguments so LLVM never sees a heterogeneous struct containing `<vscale x N x T>`.

## Putting it together

```text
cargo run -- --check ./crates/cli/src/asm.dil                        # the standard pipeline, host target
cargo run -- --check --dump-ir --target riscv64-unknown-linux-gnu ./crates/cli/src/asm.dil
cargo run -- --pipeline 'verify-structure, target-eval' --print-ir-after-change file.dil
```

`--check` prints the IR with `--dump-ir` only when it finds no error. The other CLI flags:
`--timing`, `--stats`, `--trace-file`, `--print-ir-before/after`, `--keep-going`.
