# Ownership: design

What `verify-ownership` is for, what it borrows from other systems, the model it checks, what a
signature promises, and how the check itself is checked. `verify.md` is the reference for the rules as
built; this is why they are these rules, and the plan.

## Principles

1. **The IR is explicit.** No hidden allocation, copy, reference count or destructor call. A move, a
   lend, a drop and a leak are each visible in the text.
2. **The front end owns policy; the IR proves it.** The front end decides when a value dies and
   writes the drops it cares about (a struct's destructor, an order that matters). `insert-drops` adds the
   rest, at the last use, and the IR verifies that every owner was freed, moved or leaked on purpose, and
   that no view outlived or got in the way of what it views. The verifier itself inserts and removes nothing.
3. **Few concepts, written down where a reader looks.** Ownership is attributes on parameters, results
   and a handful of ops. It adds no type to the type system and no inference to the checker.
4. **Local to a function, contracts at the edges.** A body is checked against its own signature. A call is
   checked against the callee's signature. Nothing looks inside a callee.
5. **Sound before precise.** When the check cannot tell, it rejects, and the program says what it knows
   (`region`, `holds`, `{alias}`, `{unchecked}`). The escape hatches are attributes, so they can be found.
6. **Checked against a second implementation.** A reference interpreter runs programs and the two are
   compared on generated programs. A rule that is not covered by that comparison is a rule to distrust.

## What it takes from others

| From | Taken | Left |
|---|---|---|
| Rust | aliasing xor mutability; a borrow lasts to its last use; regions named in signatures; partial moves | the solver for region variables; lifetimes in the type system |
| Mojo | the vocabulary (`read` / `mut` / `var` / `out`); a result's relation to its arguments (`ref [origin]`); per-field tracking | origins as type parameters; destroy-at-last-use inserted by the compiler |
| Swift OSSA | a verifier over an explicit ownership IR; the front end emits the destroys; "complete the lifetime" as a check | explicit begin/end borrow scopes (inferred from last use here, which the fuzz validates) |
| MLIR bufferization | the problem: when is a `memref` freed | runtime ownership flags; the pass that inserts frees |

**Why origins are not in types.** A memref type has one attribute slot, used by the layout, and a type's
attributes are part of its identity: `memref<?xi32>` and an origin-tagged `memref<?xi32>` would be
different types and every call would need a cast. The relation is a property of a *position in a
signature* (this parameter, that field, what is stored in this memory), not of the value, so it is written
there.

## Model

* A **buffer** is allocated once and has one **owner** value at a time. A **view** is a value that
  refers to a buffer without owning it.
* A **place** is a root (an allocation or a parameter) and a path into it: fields, an element, a window.
* A **loan** is what a view or a struct field holds on a place: shared or exclusive, from the op that made
  it to the last use of whatever holds it (the value, or anything made from it, or anything it was put in).
* An **access** is a read, a write, a move or a free of a place. It is allowed unless a loan that is still
  held forbids it: an exclusive loan forbids every access by someone else; a shared loan forbids every
  access that is not a read.
* A **region** is a name for the memory a parameter is. Other positions say which regions they hold views
  of.

## What a signature says

```text
func.func @f(%x: memref<?xi32> {mut, region = "a"},          x is the memory called a; f may change it
             %s: !S {borrow, holds = ["a"]},                    the views in s are views of a
             %t: !T {own = ["p"], borrow = ["q"], holds = {"q": ["a"]}},   per field
             %c: memref<memref<?xi32>> {mut, holds = ["a"]})    views stored in c are views of a
        -> !R attributes {res_attrs = [{borrow, holds = {"v": ["a"]}}]}   field v of the result is a view of a
```

| Position says | Callee may assume | Caller must show |
|---|---|---|
| `{own}` | it owns the value: free, move or return it | the value is an owner, and is not used again |
| `{borrow}` / `{mut}` | read only / exclusive for the call | nothing else reaches it for the call |
| `{out}` | it is uninitialized, and the callee writes it | a slot, not read before |
| `{alias}` | nothing | nothing; the callee reads and writes and may not free |
| `region = "a"` | this parameter is the memory a | (names it) |
| `holds = ["a"]` / `{"f": ["a"]}` | the views (in the field `f`) are views of a | the argument's loans are on what is passed for a |
| result `holds` | the result is a view of the argument for a | the function returns nothing else |

A view that is held for a region must be of the argument passed for it; a callee that may change a
region (`{mut}`, `{own}`) leaves the views of it as they were not.

## Rules (compact)

* **Use.** A value that was moved or freed cannot be used. A struct with a field taken out cannot be
  used whole.
* **Move.** `own` parameter, `{own}` result, `memref.store` of an owner, `struct.make` of an owner,
  `struct.extract {own}`, `memref.load {own}`, a loop's carried value, a branch's argument. The source is
  gone and the destination owns it. A move is an exclusive access.
* **Lend.** `{borrow}` / `{mut}` argument, `struct.make {borrow|mut}`, `struct.extract`, `memref.load`,
  `memref.field`, `memref.subview`. Makes a loan; the owner stays the owner.
* **Free / drop.** Only an owner is freed. Freeing is an exclusive access. Memory that holds an owner is
  freed only when the slot is empty.
* **Return.** A returned view is of a region the function was given (`holds`), never of what it owns.
  A returned owner is `{own}`.
* **End.** On every path, every owner was freed, moved or leaked.
* **Store.** A view stored in memory makes the memory hold the loan; storing a view of what the function
  owns into memory it does not own is an error.
* **Call.** Arguments are looked at together: one buffer reached twice with a way to change it among them
  is an error, unless a region says one holds views of the other.

## Generics

A generic body has values whose type is a parameter; whether one holds a buffer is not known until it is
specialized. Ownership is therefore checked on the **instances**, after `specialize`, as well as on the
non-generic code before it. A generic body's own check covers the values whose type is concrete.

## How it is checked

* Unit tests for each rule and each error (`ownership.rs`).
* A **reference interpreter** (`testing/oracle.rs`) that runs a program and watches memory by the rules,
  without the checker's analysis, and a **generator** (`testing/ownership_fuzz.rs`) that writes and
  mutates programs. The properties: if an execution does something forbidden, the checker rejects; if the
  generator wrote the program correctly and the interpreter finds it correct, the checker accepts.
* The **coverage matrix** says which features the comparison reaches. A feature not in it is a feature
  with unit tests only, and is listed as such in `verify.md`.

## Tooling

* `explain-ownership`: for each function, each value's kind, its loans, the state of each slot, and why
  (where each started). For the person who wonders why a program was rejected.
* `audit-ownership`: every `{alias}`, `{unchecked}` and `memref.leak`, with where it is, so a review can
  find the places where the program says it knows better.

## Plan

1. **Relations reach inside containers.** *Done.* `holds` takes a list or a map from field to regions; memory
   that holds views (a slot, an array) can say what they are of; a result's fields can each name regions.
   The callee sees them as loans; the caller checks them. The interpreter and the generator know them.
2. **Generics checked after specialization.** *Done.* `verify-ownership-instances`, and modes on type
   parameters.
3. **Tooling.** *Done.* `explain-ownership`, `audit-ownership`.
4. **Wider comparison.** *Done.* The generator and the interpreter learned windows, array elements,
   per-field modes, `iter_args`, `while`, `{alias}` and `{unchecked}`; each bug found is pinned as a test.
5. **Maintainability.** *Done.* `ownership/` is split by concern: modes and signatures, places and paths,
   the state and slots, loans, regions, reports.

## Other types

* **Tensors** are values with no identity: nothing to own. Ownership begins at bufferization (`bufferize`,
  before `ownership` in the standard pipelines): a tensor parameter becomes a `{borrow}` memref, a tensor
  result an `{own}` one, `tensor.empty` / `from_elements` / `splat` an allocation, and `tensor.insert` a store
  in place when the buffer is one this function made and nothing else uses, a copy and a store otherwise. The
  buffers are not freed there: `ownership` drops them at their last use. A slice is copied out into a buffer of
  its own, copied in through a view of the destination, and `concat` copies each operand into its place.
  `generate` and `pad` become a `scf.forall` whose body is their region (a store replaces the `tensor.yield`), a
  `forall` with `shared_outs` writes the buffers of its tensors (the slices are copies into views), and a loop's
  carried tensor is written in place when the loop starts from a buffer made here and each round hands one on.
  `gather`, `scatter`, `bitcast`, `pack`, `unpack`, a slice that drops dimensions and a parallel loop that reduces
  tensors have no buffer form yet (`E184`).
* **Custom types** made of `struct`, `union`, `memref` and `!llvm.ptr` are tracked field by field (leaves).
* **Resources** (`!res.name`: a file, a socket, a device buffer) are opaque handles with no `memref` inside.
  A type spelled `!res.…` is ownable: it is made by a call with an `{own}` result, lent with `{borrow}` /
  `{mut}`, and released by any function that takes it as `{own}` (the front end names the destructor, as
  for a buffer). The same use-after-move, leak and struct-leaf rules apply. The resource is a type name,
  not a registration, so there is no state outside the module to keep consistent.

## Dropping

The standard pipelines run the fused pass `ownership` (`insert-drops` and `verify-ownership` from one
dataflow: when every drop is already written it is only the check, otherwise the drops go in and the
result is checked again). `insert-drops` alone and `verify-ownership` alone remain, for tests and tools.
It drops only what is surely owned and never what a path moved; a drop already written consumes the
owner and is left as it is.

* **Where.** After the last use of the owner and of everything made from it (views, structs they are in,
  memory they are stored in). Where a path leaves that range along an edge, on the edge (a block of its
  own when the branch has two ways). At the same place the value made last is dropped first.
* **Regions.** An owner whose last use is an op of which one region runs (`scf.execute_region`, `scf.index_switch`) is
  dropped inside each region, where it is still owned: after its last use there, or where the region begins if
  the region does not touch it.
* **How.** `memref.dealloc` for a `memref`; for any other type the function marked `attributes {drop}`
  that takes it as `{own}` and returns nothing (`func.func private @close(!res.fd {own}) attributes {drop}`).
  One such function per type (`E171` otherwise), and it must be in the same module as its caller. A type
  with none is not dropped, and a missing drop is `E169`. `attributes {drop = "manual"}` names the drop
  function of a type but turns the automatic drop off for exactly that type (`memref<?xi32>` or `!res.fd`):
  the front end writes every drop, and a missing one is `E169`.
* **Checked by** the fuzz: clean programs with their frees removed get them back, are accepted, and the
  interpreter finds nothing wrong (12,616 of 12,616).

## Not doing

* Ownership in types or inferred regions (see above): they bring a solver and casts for little gain here.
* Explicit borrow scopes (Swift): more IR for the front end to emit, and the fuzz already holds the
  inferred form.
* Runtime ownership flags (MLIR bufferization): the IR is static; what cannot be proven is rejected.
* Drops of structs, unions and memory that holds owners: a struct has no identity, so no destructor can
  attach to it, and unpacking it would skip the front end's. The front end writes those; the verifier
  reports (`E169`) the ones it forgets.
* Run-time drop flags for a drop that cannot be placed on one path (MLIR's ownership indicator). A drop is
  put on the path that needs it (its own block on an edge). A flag would need a trusted op the verifier
  cannot prove; it is built only for a case the fuzz shows needs it.
