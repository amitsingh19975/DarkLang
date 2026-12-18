# Loans: one model for views, projections and allocator regions

Status: design, agreed. The build order and what is done are at the end; update it as steps land.

## 1. The problem

A borrow today lasts one call, or lives in a `Slice`, an `Option(in T)` or a projection. A user struct can't hold one, so
`IterRef { ptr: Ptr(T) }` exists, and users with the same need reach for raw `Ptr` and `unsafe`. A result may borrow from one
source only. An arena that dies before the containers made in it is not reported.

## 2. The model

- A **loan** is a shared or exclusive borrow of a place, made at a program point.
- An **origin** is the set of loans a value holds. It is never written in a function body.
- A loan is live while anything whose origin holds it may still be used (found by control flow, in the IR).
- A conflicting access to a place with a live loan is an error (E176).

Views, projections, closures that borrow, coroutines that hold a borrow across a yield and arena-backed containers are all the
same thing: values with a non-empty origin.

There are no lifetime names and no reference types.

## 3. Surface

| write | meaning |
|---|---|
| `src: in C`, `src: inout C` (a field) | the field borrows; the struct is a view type |
| `@borrows(a, b)` | what the result borrows from; only where it can't be inferred |
| `@borrows(.static)` | immortal data |
| `@loans(keep)` | the call mutates the place and old loans of it stay valid |
| `@loans(end)` | the call ends every loan of the place |
| `@loans(end, since = m)` | the call ends the loans of the place made after `m` |
| nothing | `inout`/`move` ends the loans of what the body touches (inferred) |

`@borrows` replaces the `from(...)` clause.

### View types

```text
Iter :: struct($T: type) { src: in Slice(T), pos: usize }

extend Vec($T) {
    iter :: fn(self) -> Iter(T) = .{ src = self.asSlice(), pos = 0 }
}
```

A struct, enum, tuple or container that holds a view is a view. A view may be a local, an argument, a result or part of another
view. It may not be stored where it can outlive what it borrows: a global, owned heap data that outlives the source, another
thread, or across a suspension outside a structured scope.

### Inference

A function with a body needs no annotation. The IR pass computes which parameters' loans (the hidden context among them) reach
the result and the `inout` parameters, and callers use that summary. A result may borrow from several parameters.

`@borrows` is needed only where there is no body to read: `@extern` and `@compiler` declarations, trait method requirements,
`fn` types, and a recursion the fixpoint can't settle. Absent there, a result borrows from `self`, else from every borrowed
parameter. Written on a function with a body, it is a limit: borrowing more than it names is an error.

### Passing arguments

- A named value whose last use is an argument to a `move` parameter is moved; `move x` may still be written. A later use is an
  error that names the call.
- An `in` parameter never takes ownership, whatever the caller does with the value next.
- `&x` stays the marker for `inout` and `out`.

### Subtyping and flows

There are no lifetime names, so subtyping is a rule about origins (sets of loans): a value may be used where a value with a
larger origin is expected. `.static` is the empty set, so a literal or constant array fits everywhere; the compiler gives it
that origin where it is made, with no annotation.

- Through a shared (`in`) path an origin may grow (covariant): the holder just takes on more loans.
- Through an exclusive (`inout`, `out`) path what the callee stores flows back to the caller (invariant). A summary
  records, per `inout` parameter, which other parameters flow into it, and the call adds their loans to the argument.
- A flow into a place that outlives the source is an error.

The summary is read from the body, not guessed from the signature: assuming every view parameter is kept would reject
`writer.write(s)`, which only copies.

**Known holes (flows are not built).** Both compile today and read freed memory:

```text
put :: fn(h: inout Holder, s: str) { h.v = s }

leak :: fn(h: inout Holder) {
    owned := String.from("short-lived text")
    put(h, owned.view())          // must be an error: h outlives owned
}

main :: fn() {
    h := Holder.{ v = "static" }
    owned := String.from("short-lived text")
    put(&h, owned.view())
    owned.push('x')               // must be E176: h still borrows owned
    println(h.v)
}
```

## 4. Allocators and regions

The context is a hidden `in` parameter, so what is allocated through `context.allocator` has the allocator's origin.

- The default heap allocator's origin is `.static`: nothing is restricted.
- `context.allocator = &arena` is a loan of `arena`. What is allocated while it is in force holds that loan, and can't leave the
  arena's scope.
- Pushing a value with an origin into a container gives the container that origin too.
- A value crosses threads only if its origin is within `.static`.
- A copy made with another allocator (`s.clone(alloc = heap)`) takes that allocator's origin.

Allocators say what their operations do to loans, in the language:

```text
TempAllocator :: struct { buf: Slice(u8), top: usize }
Mark :: struct: ~Copy { top: usize }

extend TempAllocator {
    @loans(keep)
    @borrows(self)
    alloc :: fn(inout self, size: usize, align: usize) -> Ptr(u8)

    @loans(keep)
    mark :: fn(inout self) -> Mark

    @loans(end, since = m)
    release :: fn(inout self, m: move Mark)

    @loans(end)
    reset :: fn(inout self)
}
```

```text
m := context.temp.mark()
defer context.temp.release(m)
s := "{x}{y}"                 // made after m: using it after the release is an error
```

The attributes are written on the trait methods too, so a call through `Dyn(Allocator)` keeps their meaning.

### Where it is written today

`std/allocator.dk` writes `@loans(keep)` on `Allocator.alloc` (the trait method, so a call through `Dyn(Allocator)` has it),
on the `Dyn(Allocator)` and blanket `extend $A where Allocator(A)` helpers that allocate (`alloc`, `new`, `create`,
`allocSlice`), and on `HeapAllocator.alloc`. `resize` and `free` have none: they take the block by `move`, which ends its
loans.

**Built: `@loans(keep)`.** The front end reads it (`FnHeader.loans`) and writes `loans = "keep"` on the `func.func`. The
ownership pass reads it into `Sig.keeps_loans`, and a `func.call` to such a callee treats an `inout` argument as a shared
access instead of a write: it still conflicts with an exclusive loan, not with shared ones. Tests: DIL
`a_call_that_keeps_loans_may_change_what_a_view_borrows`, and `examples/loans/views.dk` (`keptLoan`, run by
`the_loan_examples_run`). **Not built:** `@loans(end)` and `@loans(end, since = m)` (the parser reads only `keep`), and the
`TempAllocator` / `Arena` annotations, which wait on the owned-allocation decision in build order step 5.

### Traits state it once

An attribute on a trait method (`@loans(..)`, `@semantics(..)`, `@contract(..)`, `@pre(..)`, `@post(..)`) is the method's meaning
for everyone who sees only the trait:

- **An implementation inherits it.** `function()` (the header of a method of `extend T: Trait`) fills each group it leaves unwritten from
  the requirement of the same name (`header::inherit_facts`, `trait_method_facts`). A group the implementation writes itself wins. The
  trait's parameter names are read from its own declaration, so only the positions carry over (`since = saved`, `no_resize(a)`).
  So `Allocator.alloc` is `@loans(keep)` once, and `HeapAllocator`, `Arena` and `FixedBufferArena` have it; `TempAllocator.rewind` is
  `@loans(end, since = saved)` and `reset` is `@loans(end)` for every temp allocator.
- **A call through `Dyn(Trait)` has it.** The `dyn.call` op carries the trait method's `loans`, `loans_since`, `semantics`, `effects`,
  `no_resize` and `may_overlap` attributes and `recv` (the mode of `self`), and the ownership pass lends the receiver (operand 0) by them.
  What the Dyn value stands for is not known, so the access is to the Dyn value's own place.
- A generic `T: Trait` is checked at the instance, where the call is direct to the implementation, which inherits.

Test `an_implementation_inherits_the_attributes_of_its_trait_method`, `a_call_through_dyn_has_the_attributes_of_the_trait_method`.

### The allocator handle carries the loan (built, prototype)

A container stores the allocator it was made with (it must, to free through it), so the loan belongs on the **handle**, not on each
allocation:

- `Dyn(Tr)` is a borrowed handle: `x.asDyn(Tr)` holds a loan of `x` (`fromDyn` is `@borrows(data)`). `Box(Dyn(Tr))` owns its object and holds
  none (`is_view_type` skips a `Dyn` argument of an owning container). A `Dyn` handle is a view in the ownership pass
  (`is_dyn_handle`: `struct<data: ptr, vtable: ptr>`), so it carries its loan through slots, struct fields and calls.
- A container with a `Dyn(Allocator)` field is a view, so a container made under a region holds the region's loan, and one made with the
  heap handle (a global) holds none.
- `Region`-like traits state `@loans(end, since = m)` on `rewind` once; every implementation inherits it. `rewind` then ends only the loans made
  after the mark, found as the first op a slot holds the loan (or the op that made a value).

Tests: `a_dyn_handle_holds_a_loan_of_the_object_it_was_made_from`, `a_container_with_a_dyn_allocator_field_cannot_outlive_a_rewind_of_it`
(made after the mark and used after the rewind is E176; made before the mark, or only a plain value comes out, is fine), and
`examples/loans/region.dk` (the same with a view-typed handle).

`since` works through `dyn.call` too: a call through a handle is an access to the object the handle is a view of (found from the handle's
loans), with the mark read from the argument the trait method names. Test `a_rewind_through_a_dyn_handle_ends_only_what_was_made_after_its_mark`.

**The context (built).** `context.allocator = arena.asDyn(Allocator)` is a store of a `Dyn` handle (which holds a loan of `arena`) through a
pointer into a forked context. A function that assigns the context keeps a pointer to its own copy in a slot and reads that slot before
each call, so the pass works out what pointers may point at (`ownership/pointers.rs`, flow insensitive, keeps every candidate):

- a pointer loaded from a slot may point at whatever was stored in that slot;
- a call of a function that hands back its parameter (`currentContext`) returns what that argument points at (`returns_param`);
- a store of a `Dyn` handle through such a pointer is a store into each memory it may point at (`stored_views`).

A call whose result stores an allocator (a `Dyn` somewhere in its type: `Vec`, `String`, `Box`) and whose callee takes the context
(`thread-context` marks the function `context_param`) takes the loans of the handles stored through that context **before the call** in the
function (`context_loans`). The origin is value-level: a `Vec` made under the heap handle holds none of an arena's, and one made before the
assignment is not the arena's. Tests: `crates/frontend/tests/context_loans.rs`.

**Through a closure (built).** `tempScope`'s shape, `res := body(); rewind(saved); return res`, is checked: a call through a function value is
passed the context, so its result takes the loans of the handles stored through it before the call (`context_loans` for `func.call_indirect`).
A `Dyn` handle read out of the context (`context.tempAllocator`) borrows the place it was read from, so the read for `context.allocator =
context.tempAllocator` and the one for `rewind` meet: the container made inside holds that loan, `rewind(saved)` (`@loans(end, since = saved)`
through the handle) ends it, and `return res` is refused (E181 for what it returns, E176 where it is used after). A plain value comes out.
Tests: `crates/cli/tests/context_loans.rs` (they run `dark`: the checks see the program as lowered, which a library harness does not reproduce).
Details that matter: `dynData` / `dynVTable` are `@borrows(self)` (an upcast builds a handle from them); a pointer put in an aggregate brings its
loans; a slot load uses the last store in its block; a `dyn.call`'s own receiver operands are not another party; and a method is an access to
the object behind its handle only when it ends loans (`@loans(end..)`), so `alloc` / `resize` through a handle are the handle's own business.

**Release builds are checked too.** `--release` runs `rls, verify-structure, verify-types, ownership, specialize, ownership-instances` on the
module as lowered, before the optimizer inlines anything (the same checks a debug run does at load), so the closure case is refused there as
well. Test `a_container_made_inside_a_scope_cannot_come_out_of_it`.

**A callee that sets the context itself.** A container made under `context.allocator = arena.asDyn(..)` inside a function, and returned
(`Vec(i64)` holds the allocator handle), holds the loan of the `arena` parameter. A result that holds an allocator and a loan of a lent
parameter must say so: with nothing declared it is E178 ("none declared"), with `@borrows(arena)` the caller holds `arena` while the result
is used. Only results whose type holds an allocator are checked this way (a slice result with no declared sources stays unchecked). Test
`a_container_made_under_a_context_set_in_a_callee_carries_the_loan_out`.

**Loops.** The scan is in program order, and a use above the access in the loop body counts (the next round reaches it): reads before or after
the write, a write on one path only, a view made again after the write and a view made and dropped inside the body are all right. Test
`a_loan_is_held_across_the_back_edge_of_a_loop`.

**Error labels.** "borrow occurs here" points at the op that made the first value holding the loan (`arena.asDyn(Allocator)`, not the function
header: ops the compiler makes for the whole function carry the function's place and are skipped), "borrow later used here" at the next op that
reads the holder or the slot it was stored in.

**Still open:** `Arena.rewind/reset` with `since` needs allocations that borrow (`Allocator.alloc` returns an owned `move []u8`), and
`@invariant` is not yet lowered through `assume`. `x = f(x)`: a store's own stored value is not held across it.

### The program is checked as lowered

`dark --run` used to run `rls` (a returned struct is written straight into its slot) and `symbol-dce` *before* the VM load, and the ownership
check saw that module: a struct returned from a call carried no loan any more, so `h := mk(a); a[0] = 9; h.s[0]` was accepted. The CLI now
runs `verify-structure, verify-types, verify-target-ops, bufferize, ownership` first, on the IR as lowered. (The check at load still runs
on the rewritten module and is not weaker than before.)

### `keep` and `since`

- `@loans(keep)` is a claim the compiler does not check: the mutation never moves or frees what an existing loan points at.
  Writing it is the explicit choice. An author who wants callers gated adds `@unsafe`. A wrong `keep` is a use after free.
- `end` and `end, since` only restrict, so they need no trust.
- A mark remembers the place it was made from: releasing it on another allocator is an error.
- "Made after `m`" means **may** have been made after it. It is a forward dataflow: at the call that makes `m` the set is empty,
  every new loan of the place joins it, sets are unioned where control flow meets (loop back edges too), and `release(m)` ends
  the set.

## 5. IR

- An origin is the region set of `holds`. A result may name several regions.
- A function summary records, per parameter, what reaches the results and outputs, and which fields an `inout` parameter's
  body mutates.
- `@borrows` is `holds` on a result. `@loans` is an attribute on the function (copied to the `func.call` when the callee is not
  known) that `passes/ownership/loans.rs` reads.
- Loans are tracked per field path (`self.buf` apart from `self.count`). This is internal; the source never names it.

## 6. Build order

1. Multi-region results and function summaries. **Partly done.** The IR already took several regions; the front end now
   gives a result with no `self` and no `@borrows` every borrowed parameter. Inferring a narrower set from the body is
   **not started**.
2. Flow summaries (section 3, "Subtyping and flows"): a soundness fix, to be done next. **Not started.**
   `@loans(keep)` is **done** (front end to IR attribute to the loans pass). `@loans(end)`, `end, since = m` and per-field
   mutation summaries: **not started.**
3. Borrowed fields in the front end; `IterRef` removed. **Not started.** (`@borrows` has replaced `from`: **done**.)
4. Escape checks: owned data, globals, threads. **Not started.**
5. Context and allocator origins; `std/context.dk` and `std/allocator.dk` updated. **Not started.** Blocked on a
   decision: `Allocator.alloc` returns an owned `move []u8`, and an owned value can't carry a loan today, so `reset` and
   `rewind` have nothing to conflict with. The library already has `TempAllocator` with `mark`/`rewind`/`reset`
   (`context.tempAllocator`), which are the names to use in place of section 4's `release` and `context.temp`.

## 7. Open questions

- A local container of views: allowed from the start, or later?
- Exported functions: keep the summary inferred, or ask for `@borrows` there?
- Where does `context.temp` reset by default: only explicitly, or also per task?
- Arena values that cross a C boundary: unchecked, as raw pointers are?

## 8. `@contract` and `@semantics`

**Built:** `@contract(may_overlap(a, b))`, `@semantics(invalidates_views | writes_elements | pure_read)` and `@loans(end)`
(front end `FnHeader.{may_overlap, semantics, loans}` -> IR attributes `may_overlap = "i,j"`, `semantics`, `loans` -> `Sig`).

| written | effect today |
|---|---|
| `@contract(may_overlap(a, b))` | the call may pass one buffer as `a` and `b` (no E166); only on an `@unsafe` function (else E263). `mem.memmove` uses it. Test `a_call_whose_contract_allows_overlap_may_pass_one_buffer_twice`, example `examples/loans/overlap.dk` |
| `@semantics(writes_elements)` | same as `@loans(keep)` for loans |
| `@semantics(invalidates_views)` | recorded; a write already ends loans, so no change. On `Vec.clear/truncate/insert/remove/swapRemove/resize/append/shrinkToFit/retain/reserve/push/pop` |
| `@semantics(pure_read)` | recorded only: no pass reads it yet |
| `@loans(end)` | recorded only: it is what a write already does |

**Built since (checks and effects):** `@semantics(...)` takes several arguments (`@semantics(check(in_bounds), writes(dst), reads(src))`; `@pre` / `@post` are their own attributes);
the kinds join into the IR attribute `semantics = "check,allocates"`.

| written | effect today |
|---|---|
| `@semantics(check)` / `check(in_bounds \| non_empty \| no_overflow \| non_null)` | `gvn` removes a call to a check function when an identical one (same callee, same values) dominates it. With a memory argument, only inside one block and until something may write memory. A lone check is kept (it is not `pure`). The kind is kept as `check_kind` and a wrong one is E263 |
| `cf.assert` | an assert whose condition a dominating assert already made is removed by `gvn` (the first would have fired). This is the one the stdlib's inline checks use |
| `@semantics(pure)` / `pure_read` | a declared-`pure` function: calls are shared, hoisted and dropped when unused; `verify-purity` holds the body to it |
| `writes(a, ..)`, `frees(a)`, `reads(b, ..)` | the IR attribute `effects = "r:..;w:..;f:.."` (parameter positions). `mem_opt` then lets what is known of any other buffer survive a call to it, and a call that only reads kills nothing. The summary says the function touches no other memory: an unchecked claim. A name that is not a parameter is E263 |
| `@loans(end, since = m)` | parameter `m` is a mark: the call ends only the loans made after it (`loans = "end"`, `loans_since = "k"`). A loan counts as made after the mark when the op that made it (the `alloc` call that returned the view) can run after an op that made the mark; the mark is traced through loads and slots to its calls, and when it cannot be traced the call ends every loan. Tests `a_release_ends_only_the_loans_made_after_its_mark`, `examples/loans/arena.dk` |
| `invalidates_views` | on a call that conflicts with a live borrow the error reads "cannot call `push` on `a` because it may reallocate, and `a` is borrowed" |
| `@pre(cond)`, `@post(cond)` | their own attributes, not part of `@semantics`: what the caller owes and what the function owes. `cond` is a predicate (`nonNegative`, `positive`, `nonZero`) or comparisons of a parameter (`result` in `@post`) with a constant joined by `&&` (`n > 0 && n <= 100`, `result >= 0`, `k != 0`). Written as `{lo, hi}` in `arg_attrs` / `res_attrs` by `semantics-facts` (first pass of `LOWER`, `OPT`, `VM_LOWER`), with the type's own ends and signedness filled in by the front end: `vrp` knows the parameter inside the body and the result at every call, the VM traps when a promise is broken (`argument 0` / `the result` in the message), the JIT gets LLVM's `range`. Trusted by the optimizer, checked only where range checks run (the VM). Anything else (`a < b`, `||`, a call) is refused: use `assume(..)` in the body |
| `assume(cond)` (a macro in `std.core.assert`) | for a block: any expression, `assume(i < n && n % 8 == 0)`. With safety checks it is an `assert`; without, `llvm.intr.assume` (undefined behaviour if false), `a && b` split into two facts so `vrp` can use each. Test `assume_is_an_assert_with_safety_checks_and_a_fact_without` |
| `no_unwind`, `no_alloc` | `verify-effects` (E364, E365) holds the body to it: no `cf.assert` / `cf.panic` / division / indirect call (resp. `memref.alloc` / `realloc` / indirect call), and only calls to functions that cannot (resp. do not allocate). A function with no body (`@extern`) is taken to unwind and to allocate unless tagged; `allocates` says the second outright, and a tag on it is trusted by callers |
| `@contract(no_resize(a)) unsafe { ... }` | the same promise for one block and one local: a write to `a` from inside the block is a shared access, so views of `a` survive it. The attribute goes before `unsafe { }` (the `Unsafe` node is `(Attrs, Block)`; the checker skips the attributes). The front end lists the blocks of a function as the IR attribute `no_resize_in = "a:source:first:last;.."` and the ownership pass matches an access by the local's name and the op's source tokens. Test `a_block_that_promises_no_resize_keeps_the_views_of_that_local`, `examples/loans/views.dk` (`blockKept`) |
| `@contract(no_resize(a))` | on an `@unsafe` function: it never moves or frees the storage of parameter `a`, so a view of that argument survives the call. It is `@loans(keep)` for one parameter. Test `a_call_that_does_not_resize_an_argument_keeps_the_views_of_it` |

Tests: `gvn` (`an_identical_check_...`, `a_check_that_reads_memory_...`, `an_assert_of_a_condition_...`, `a_pure_read_function_...`),
`mem_opt` (`a_call_that_declares_what_it_writes_leaves_the_rest_known`), and `crates/frontend/tests/semantics.rs`
(optimized IR has 2 calls tagged, 3 untagged; the attributes reach the IR; bad tags are refused; the `invalidates_views`
message).

**Not built, and why:**

- `since` and `keep` take effect for the stdlib's allocators only once what they hand out carries a loan: `Allocator.alloc` returns an owned
  `move []u8`, and an owned value holds none, so `Arena.rewind` / `reset` have nothing to end. The attributes are on the traits and
  inherited; the open decision is whether an allocation borrows from its allocator (build order, step 5). `examples/loans/arena.dk` is
  the working shape for an allocator that returns views.
- `@pre` / `@post` with a relation between values (`i < n`), `||`, or `nonEmpty(s)` / `nonNull(p)`: the range machinery holds a
  range per value, not a relation; `@pre` is not checked at call sites by `vrp` (it only seeds the body).
- `@semantics(writes_elements)` on stdlib methods: allowing a write under a live read-only view also needs the optimizer to stop caching loads through views.
- A `check` that reads memory, merged across blocks.
- `@invariant` is not yet lowered through `assume` (it emits `llvm.intr.assume` itself); the two should become one path.

Below is the design these were built from.

### Design

Two attributes beyond `@borrows` / `@loans`. They are separate on purpose.

**`@contract(...)`: a promise the compiler cannot check.** An escape hatch, allowed only inside `unsafe` or on a function
declaration that is itself `@unsafe`. Each kind names the check it turns off and the assumption the optimizer drops; there
is no free-form form.

| kind | meaning | first use |
|---|---|---|
| `may_overlap(a, b)` | the two borrows may alias; the body handles it | `mem.memmove(dst, src)`, then `Slice.copyWithin` built on it |
| `no_resize(a)` | on a block: its writes never move or free `a` | writing `a[0]` while a read-only view of `a` is live |

A wrong contract is a use after free or a miscompile, as with a wrong `@loans(keep)`. A contract does not leak: it
weakens checking inside the marked function or block, never in its callers. Where a contract can be checked at run time
(`in_bounds`), a debug build traps on a wrong one.

**`@semantics(...)`: a fact about a function that existing rules then use.** It relaxes nothing by itself. For library
code, mainly where there is no body to read.

| tag | meaning | checker / optimizer use |
|---|---|---|
| `invalidates_views` | may move or free the receiver's storage (`push`, `reserve`, `clear`) | a live view of the receiver is an error, worded "`push` may reallocate `a`" |
| `writes_elements` | changes values, never layout (`set`, `swap`, `fill`) | allowed under a live read-only view only with the `no_resize` rule above |
| `pure_read` | reads only | never conflicts with a read-only view; calls may be merged and hoisted |

Where the body is visible the compiler computes the same fact and a mismatch with the tag is an error, so a tag is a
checked claim. A tag with no body (`@extern`, trait requirement) is trusted, like `@borrows`. Both attributes are meant
for the stdlib first.

Why `writeUnderView` (write `a[0]`, then read an earlier `a.asSlice()`) is refused today: a read-only view promises
its memory does not change, and the optimizer may rely on it; the same rule also has to cover `Vec.push`, which can free
what the view points at. The rule cannot tell the two writes apart without `@semantics` / `no_resize`.

### More `@semantics` kinds: checks and effects (design, not built)

The first three tags (`invalidates_views`, `writes_elements`, `pure_read`) are about views. The same attribute also carries
facts the optimizer uses to drop work, and facts about what a function does, so later passes can reason without reading
the body.

**Check kinds: a function or expression is (or implies) a check.** The compiler may delete a later check that a dominating
one already made. Only the fact is declared; the deletion is the existing redundancy pass using it.

| tag | meaning | what it removes |
|---|---|---|
| `check(in_bounds, index, len)` | traps unless `index < len` | a later bounds check of the same index against the same or a smaller length, when nothing between could change either |
| `check(non_empty, x)` | traps if `x` is empty | `x[0]`, `first()`, `last()` checks on the same `x` |
| `check(no_overflow, op)` | traps on overflow | repeated overflow traps of the same op on the same operands |
| `check(non_null, p)` | traps on null | later null checks of the same pointer |
| `assumes(cond)` | the caller must already guarantee `cond` | the callee's own `assert(cond)` when the caller proved it (a checked precondition) |
| `ensures(cond)` | `cond` holds on return | a check of `cond` in the caller right after the call |

A fact is killed when anything it depends on may change: a write to the length or index, a call tagged
`invalidates_views` on the same place, or a call the compiler cannot see through. Facts never cross a `@contract` or an
`unsafe` block that is allowed to break them.

**Effect kinds: what a function does to memory.** A summary of effects, so a caller does not have to assume the worst.

| tag | meaning | use |
|---|---|---|
| `reads(p)` / `writes(p)` | touches only these places | calls stop being barriers for loads and stores of other places |
| `allocates` | may allocate through `context.allocator` | such a call is not allowed where allocation is forbidden (a signal handler, a `@noalloc` function) |
| `frees(p)` | frees `p` | a later use of `p` is an error; pairs with `move` |
| `no_unwind` | never traps or unwinds | no cleanup path is needed around the call |
| `pure` | no effects and the same result for the same input | a call may be merged, hoisted or evaluated at compile time |

### Rules for every tag

- A tag on a function with a visible body is **checked**: the compiler computes the fact from the body and a mismatch is an
  error. A tag on a declaration with no body (`@extern`, trait requirement) is trusted, like `@borrows`.
- A tag only ever adds information the optimizer or checker may use. It never makes a program that was refused legal; that is
  `@contract`'s job, and it needs `unsafe`.
- Tags are written by the stdlib first. User code may write them once the checked form is reliable.

### Later: inferring them (not now)

Once the tags exist and the checked form is trusted, the compiler computes them for functions with a body, so the
stdlib stops writing most of them. The pass is an effect summary per function, found bottom-up with a fixpoint for
recursion, that records:

- **allocates**: reaches `alloc` / `new`, or calls something that allocates;
- **updates the underlying data**: writes through `inout self` or through a pointer it holds (`writes_elements`);
- **invalidates views**: frees or reallocates the receiver's storage, or calls something that does (`invalidates_views`).

The summary replaces the blanket rule "any write to `a` ends the loans of `a`" with "a call ends loans only if its summary
says it may invalidate them". That is what lets `v.swap(0, 1)` run under a live read-only view while `v.push(x)` is refused.
It needs the summaries first and a decision on unknown callees (`fn` values, `Dyn` calls): those stay conservative unless the
trait method carries the tag, which is why tags go on trait methods too. Not started; nothing here should be built before
the checked tags above.
