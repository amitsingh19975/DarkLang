# Regions: one model for stack scopes and allocator lifetimes

**Status: design, agreed in discussion (2026-12-19). Built: devirtualization (section 6) and the context tree (section 7.0); the rest is not.**
Open questions are at the end. Related: `loans.md` (the loan checker this
reuses), `ownership-design.md`, `frontend-arch.md` (the front end places drops).

## 1. The idea

A stack scope and an allocator scope are the same thing seen from two sides: a *region* of memory whose end invalidates what lives in it.

| | stack scope | allocator scope |
|---|---|---|
| what it holds | local variables | blocks the allocator handed out |
| where it ends | implicit, at the block's end (or the value's last use, section 4) | explicit (`end`), or at the handle's drop |
| runs beside the stack | no | yes, in parallel |

Merged: every scope is a region, a value lives in one region, a view or loan points into a region, and **a holder must not outlive the region it
points into**. Ending a region ends every loan rooted in it. The loan checker already enforces exactly this for `arena.reset()` and for views of
locals (E176, E181); regions name it and make the allocator side first class.

## 2. The pieces

- **`Allocator` stays the trait it is** (`alloc`, `resize`, `free`, owned `move []u8` blocks, `@loans(keep)` on `alloc`). No second trait is
  added for allocation. Whether child regions need a supertrait (`Region: Allocator`) or one more method on `Allocator` is open (section 8).
- **The heap is the root region.** `start` creates it before `main` and ends it after. In a release build that end is ignored. In a debug
  build it prints an allocation report of what was not freed. Loans rooted in a program-lifetime region are dropped by the checker (they can
  never conflict), so heap containers cost nothing to check.
- **Child regions.** `s := parent.child()` returns an owned handle that is itself an `Allocator`. `child` is `@borrows(self)` with an
  *exclusive* borrow of the parent. So the parent cannot end while a child is alive, and two children of one region cannot be alive at once:
  ends are last-in first-out, which is what a bump arena needs (a child of an arena is a mark; ending it rewinds to the mark). Both are the
  ordinary E176 rule, with no new machinery. A child of the heap is a bump arena that takes blocks from the heap and gives them back at its end.
- **`context.temp: Dyn(Allocator)`** sits beside `context.allocator`. Scratch work allocates from `temp`, a result that must outlive it from
  `allocator`; no `parent` link is needed. `TempAllocator`, `ArenaMark`, `tempScope`, `Arena.mark/rewind/reset` and
  `@loans(end, since = ..)` are removed (no compatibility code). The closure form (`temp { ... }`: take a child, set `context.temp`, run,
  restore) is a library function over the handle. `start` makes one `temp` child per thread.
- **The handle is the owner.** Setting `context.temp = s` holds `s` for its block (a holder), so `s` ends after the restore.

## 3. Ending a region drops what is in it

Ending (dropping) an allocator first drops its elements, then releases its memory.

Elements are dropped by their owners, and the loan rule orders it: a container made under an allocator holds that allocator (it carries the
`Dyn(Allocator)` handle, and the checker gives it the loan), and a value is dropped at its last use (section 4), so every owner of something
allocated in the region has been dropped before the handle can end. The allocator's own end then has nothing left to drop and only releases
memory: `free` on an arena is empty, and devirtualization plus inlining remove the call.

The part this does *not* cover is a block allocated and never given an owner (a raw `alloc` result that is not freed). That is a leak in the
heap, and in an arena it is reclaimed when the arena ends. See section 8 for the alternative of recording objects so the allocator drops them
itself.

## 4. Drops

- The **front end** places drops (the IR has no drop pass; it was removed on purpose). A type's `@drop` says when.
- **Default: last use.** The value is dropped right after its last use on each path; a use of anything holding a loan on it counts as a use.
  Several values dropped at one point go in reverse declaration order. A value declared outside a loop and used in it drops after the loop; one
  declared inside drops at its last use of the round. If only one branch uses it, the other drops it at the merge edge. This removes the false
  borrow errors a drop at the closing brace causes (a value with a `Drop` impl that holds a borrow keeps the borrow live to the end of the scope).
- **`@drop(scope)`** opts a type out: it is dropped at the end of its scope. For values held for their drop and not their use: lock guards
  (`Mutex` first), timers, spans.
- **Linear types** already exist and are never dropped implicitly. A region handle is affine: it drops automatically, and `end(s)` (taking
  `own self`) is an early, explicit drop. Ending it twice is the existing use-after-move error.
- Conditional move (moved on one branch only) needs a drop flag, generated by the compiler. A partial move out of a `@drop` type is refused at first.
- A debug option that drops at scope end can be used to compare, and must not change what a program does for memory-only types.

## 5. What the loan checker needs

- `child` and `alloc` are the `@borrows(self)` the checker already understands; `end`/`drop` is a consuming access that conflicts with live loans.
- Loans on program-lifetime roots (the heap region) are dropped.
- A result that holds an allocator and a loan of a lent parameter must say so (`@borrows(p)`), else E178 (already built; test
  `a_container_made_under_a_context_set_in_a_callee_carries_the_loan_out`).
- `Allocator.alloc` returns an owned block. For `Arena.rewind/reset` with `since` to be checked, blocks must carry a loan of their allocator;
  child regions replace `since` (a child ends exactly what was allocated in it), which removes that open item.

## 6. Devirtualization (built)

`context.allocator = arena.asDyn(Allocator)` stores the handle into the block's context object, which every call is passed. Because a call never
changes the context it is given, `forward-context` forwards that store to later loads across calls, and `devirtualize` then calls the arena
directly. A `Vec`'s own stored allocator is a struct field and is not forwarded.

## 7. Threads and async

**`temp` belongs to the current sequential flow.** A thread keeps the caller's `context.tempAllocator`; the default one is a stateless handle to
the calling thread's own arena. Inside a task or coroutine `temp` is the task's own region (not built), so scratch is owned by whatever can
suspend and LIFO ends hold.

**The context is copied on change**, so a new thread needs no fork step: it is given the context by value, keeps the allocators, and assigns
its own `asyncRuntime`. An unscoped thread starts with no user data (the links are on its caller's stack); a scoped one keeps the chain.

**Async (not built).** A coroutine moved between threads needs its frame `Send`; a live loan on a thread-affine root across a suspend point is
an error; dropping a pending task must drop what is live at its suspend point (a destroy path per suspend point).

### 7.0 The context tree (the model; replaces every per-field rule)

**Status: built.** One compile-time analysis (`passes/context_tree.rs`) over the lowered, unoptimized module. No run-time check of the
allocators and no flags in vtables.

- **Nodes** are context versions: the one a function is called with, and each copy an assignment (`fork`) makes (and, once built, a `child()` region). A node
  holds facts for its handles (`allocator`, `tempAllocator`): *not shareable* (the type is not `Send + Sync`), *local* (the object is in some
  function's frame), *unknown* (the type cannot be told). Each keeps the op that gave it, for the diagnostic.
- **Facts only flow down.** A callee cannot change its caller's context, so a function's incoming node is the union over its callers, and no
  function is monomorphized or duplicated. `Dyn` parameters assigned to a context take the union of the arguments passed.
- **Where types come from.** A handle is followed to the `struct.make` that paired its data with a vtable; the vtable global says
  `thread = "send,sync"` (front end metadata, compile time only). The object is *local* when its data is a stack slot; a zero-sized one (the
  heap) and a global are not.
- **At a thread boundary** (`@semantics(spawns_thread)`), each handle the thread's code reads must be shareable and known; unless the thread is
  joined in its scope (`joins_thread`), it must not be local either. **Unknown is an error.**
- **Indirect and `Dyn` calls** pass their context to every function they can reach: by trait and slot for `Dyn`, by signature for function values.
- **Escape hatch.** `unsafe { h.assumeShareable() }` promises that this handle may be used from another thread and outlives it. For a handle
  out of data, an opaque function, or a context a C callback was given: reassign the context field with it before spawning.

### 7.1 User data (`context.user`)

A node also holds the chain: the types its links may have, and the types on every path to it. `UserData` is made by `empty` and `with` only
(its fields are private), and each `find` names its type, so both are known.

- A scoped thread that searches for a type that is not `Send + Sync`, started with a chain that may hold one, is refused (E366), transitively
  through the scoped threads it starts. No tag or check is left in the program.
- `context.user.require(T)` is a compile error (E368) unless every path to the call added a `T`. `find` stays optional.
- A chain that cannot be followed: `unsafe { chain.assumeShareable() }`.

`logger.write` and `panicHandler` are bare `fn` pointers: they carry no state, so there is nothing to hand over.

### 7.2 What the knowledge also does

`forward-context` forwards a handle assigned to the context to later loads, so `devirtualize` calls the allocator directly; and a
`find` whose link was made in the same function reads that link's value, with no walk along the chain.

### 7.3 Across units

A unit that imports a body analyzes it with its own code, as one module. For a declaration without a body, `context-summary` (run when a
`.dilm` is written) leaves on the function what its callers must give: `context_needs = "0>0!,1>1"` reads "the caller's allocator reaches a
thread's allocator and must outlive it; its scratch allocator reaches a thread's". Parameters that are handles are numbered after the two
context handles.

**Not covered across units:** what a body-less function searches `context.user` for, or requires of it (type identities are local to a unit).

## 8. Decisions

- Panics abort for now. Unwinding (drops on the cleanup path) comes later.
- Unknown thread safety is a compile error, with the `assumeShareable` escape. There are no run-time `Send`/`Sync` checks, vtable flags or
  thread tags.
- The context tree lives in the DIL analysis, computed once per module.
- Next: (1) the suspend rule; (2) stdlib: `Region`/`child`, `context.temp`, removal of `TempAllocator`; (3) the coroutine destroy path.

## 9. Open

1. Where `child` lives: a method on `Allocator`, or a `Region: Allocator` supertrait.
2. **Objects owned by the region** (the allocator drops them itself, newest first, from a list kept in its own memory; a type with no drop
   gets no record): only needed for something allocated and never given an owner. Not part of the plan unless needed.
3. A value stored inside arena memory that owns a non-memory resource (a `File` in an arena-made struct) is dropped by its owner only.
4. Single-threaded `spawnLocal`: wanted, or only `spawn`.
5. How `context` reaches a coroutine: stored in the frame at creation, or passed on every resume.
