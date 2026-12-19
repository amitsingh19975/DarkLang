# Regions: one model for stack scopes and allocator lifetimes

**Status: design, agreed in discussion (2026-12-19), nothing built.** Open questions are at the end. Related: `loans.md` (the loan checker this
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

## 6. Devirtualization (audit, 2026-12-19; not fixed)

With the default heap allocator, `--release` leaves no `dyn.call` in a `Vec` program. With `context.allocator = arena.asDyn(Allocator)` the
calls stay: the handle is stored into the context object (an `alloca` passed to every call) and loaded back through a pointer slot, which
`mem2reg`/`sroa` cannot forward, and the whole-program single-implementor rule does not fire because `Allocator` has several implementors.
Idea: a context is restored when its scope ends, so a call never changes it by the time it returns. Loads of the context's fields can be
forwarded across calls (the `thread-context` pass marks the object). To do after this change.

## 7. Threads and async

**`temp` belongs to the current sequential flow, not to the OS thread.** On a plain thread `start`/`spawn` makes `temp` an owned child of the
heap, held by that thread. Inside a task or coroutine `temp` is the task's own region, created lazily at spawn and kept in the coroutine
frame. So scratch memory is always owned by whatever can suspend, and LIFO ends hold because one task is sequential. (Otherwise task A opens
a child of the thread's arena and suspends, task B opens and suspends, A resumes and ends its child: A's rewind frees B's live memory.)

**Context fork.** The context is copied on change (as in Odin). A new thread or task gets a *snapshot*, which the parent's later assignments
do not reach:
- `allocator` is inherited if its type is `Send` and `Sync` (checked, below); with `safetyCheck` off it is copied as it is (the user's choice).
- `tempAllocator` is kept too, under the same check; the default one is per thread by itself.

**Two separate checks, both needed.**
1. *Lifetime (static, loans).* The snapshot holds a view of the parent's allocator, so for an unscoped `spawn` every loan it carries must be
   on a program-lifetime root (the heap). `context.allocator = arena.asDyn(..)` then `spawn(..)` is a compile error even for a locked arena:
   the thread may outlive the arena. A scoped spawn (`thread.scope { |s| s.spawn(..) }`, joined before the scope ends) may hold loans on
   regions that outlive the scope. Needs an attribute on `spawn` ("captured loans on program-lifetime roots only") and the checker already
   follows the hidden context argument.
2. *Thread safety (`Send`/`Sync`).* Whether a value may move to, or be used from, another thread. Static for a concrete type; `Dyn(Allocator)`
   erases the type, so the information has to come from the vtable.

**`Send`/`Sync` stay separate marker traits; `Allocator` does not inherit them.** Inheriting would make a plain bump arena not an
`Allocator` (it would need a lock or an unsafe mark), and would make every `Dyn(Allocator)` `Send + Sync` by construction, so the fork check
could never fail. Each allocator type opts in (`extend T: Send {}`, `extend T: Sync {}`); structs derive them from their fields as the
stdlib `marker.dk` says. A user who marks a type has taken the responsibility. An API that needs a thread-safe allocator can say so in its
signature (`Dyn(Allocator + Sync)`, if the front end supports a combined bound; to check).

**Flags in `Dyn` (built).** The vtable header is four words: size (0), align (1), type info (2), `flags` (3: `VTABLE_HEADER_WORDS = 4`,
`frontend/src/types/traits.rs`, which also has `VTABLE_SLOT_*` and `VTABLE_FLAG_SEND = 1` / `VTABLE_FLAG_SYNC = 2`). `intern_vtable`
(`lower/dyn_.rs`, `vtable_thread_flags`) writes the bits from `satisfies_trait(Send / Sync)` on the concrete type; a type whose answer cannot
be found is not claimed thread-safe. The stdlib reads it with `VTable.flags()` (`@compiler`, `std/core/dyn.dk`) and the safe accessors
`Dyn.isSend()` / `Dyn.isSync()`; the bit constants are `VTABLE_FLAG_SEND` / `VTABLE_FLAG_SYNC` there too. It is read through `dyn.slot_word`
like slot 2, so `compact-vtables` keeps the word only where something reads it, and with the check off nothing does. A packed flags struct
was not used: it would need a `transmute` from a one-byte struct to the `usize` word (or padding that breaks 32-bit targets). Packing the bits
into the align word was rejected: every reader of `align` would mask, and `compact-vtables` prunes header words one at a time. Test:
`crates/cli/tests/dyn_flags.rs`. **Not built yet:** the context fork that reads the bits and asserts under `safetyCheck` (it needs the
`spawn` plumbing in the stdlib), and the optional owner-thread assert in debug builds.

**Where the check runs, and how it goes away.** Only where something crosses a thread: `thread.spawn`/`spawnWith`/`Scope.spawn` (built:
`forkedContext` in `std/thread.dk`, panics under `info().safetyChecks`, also gives the thread its own `tempAllocator` and clears
`asyncRuntime`), and the entry that hands a task to a multi-threaded executor (not built; a single-threaded executor needs none). The check
is `allocator.isSend() && isSync()`, a read of one vtable word, so when the compiler knows the vtable the handle holds, `devirt` folds it to a
constant: `true` removes it, `false` is a compile-time error at the spawn. That needs the handle to be visible to forwarding (section 6: a
context is restored at scope end, so calls do not change it). A handle whose type is erased (a `Dyn` parameter) keeps the runtime check.

**A thread that uses neither allocator asks nothing of them (built).** `passes/thread_checks.rs` looks at the thread code a
`spawns_thread` function starts: whether anything reads `context.allocator` / `tempAllocator`. An indirect or `Dyn` call that is given the
context counts as using both; `@semantics(no_allocator)` (on `cleanupThreadLocals`) is a library's promise that it uses neither. The answer
feeds E366, and `drop-unused-thread-checks` removes the `pre` of an unused handle (the assert, or the assume without safety checks) in the
pipelines of the VM, the optimizer and native code. In practice a thread of plain computation qualifies; a formatted `println` does not.

**What the context borrows lives to the end of its block**, a `return` included (`desugar/drops.rs`, `context_pinned`).

**Async.**
- A coroutine moved between threads needs its frame `Send`, by the same rule. A `spawnLocal` on a single-threaded executor skips it.
- A coroutine frame is allocated from `context.allocator` and holds that `Dyn`, so a future cannot outlive a local arena it was made under
  (the loan rule, no new machinery).
- A live loan on a thread-affine root across a suspend point is an error (the task could resume elsewhere, or after other tasks used the
  scratch): the loan checker has liveness, so this is a root class plus a rule at `coro.suspend`.
- *Cancellation* is a normal path (panics abort, cancellation does not). Dropping a pending task must drop what is live at its current
  suspend point and end its regions in loan order, so each suspend point needs a destroy path listing its live values. The front end places
  drops, so it has to emit that per suspend. To check what the `coro` lowering gives today.
- Last-use drops across a yield work: a value's drop follows its last use in the resumed segment, and values live across a yield sit in the frame.

### 7.1 The general rule: a boundary requirement, carried back to where values are made

**Status: agreed, stage 1 built. It replaces field-by-field rules for the context.** The context is an implicit argument that skips the
checks explicit arguments get (`Send(f.Type)`, loans), and its types are erased (`Dyn`, `AnyView`, function values). So:

1. `spawn` declares it once: what crosses must be `Send`, and loans it carries must be on program-lifetime roots. Captures and context alike.
2. The compiler finds what crosses: the context fields the thread's code reads, itself and through its callees. A field never read is not
   passed and needs no check (a thread that never reads `user` gets an empty chain).
3. Each function gets a summary ("my `context.allocator` must be shareable", "my parameter `a` must be"), carried up the call graph.
4. It is checked where the concrete value is created: `context.allocator = arena.asDyn(Allocator)` followed by a call that needs it shareable
   is a compile error. A `Dyn` parameter passes the requirement to the caller; user data is checked at `AnyView.of(x)`; a logger or panic
   handler closure is checked on its captures; channels, executors and globals declare the same requirement.

The vtable is a constant global holding the `flags` word, so the analysis reads `Send`/`Sync` in the IR. The context is already a real hidden
parameter (`thread-context`), and the loan checker follows what its fields point to (`ownership/pointers.rs`).

Limits: a function value or `Dyn` trait call has an unknown callee (its type or trait declares the need, or the run-time check in
`forkedContext` stays as the fallback); summaries must be saved with precompiled modules; an error must show the path from the assignment to
the `spawn`. Rejected: making functions generic over the context's concrete types (same checks, duplicated code, breaks at function pointers).

**Stage 1 (built).** A boundary function says `@semantics(spawns_thread)` (`spawn`, `spawnWith`, `Scope.spawn`). The ownership pass
(`passes/ownership/boundary.rs`) follows the dominating stores to the context object and its allocator handle, reads the `flags` word of the
handle's vtable, and reports E366 with the assignment labelled. A handle whose type is not known (a `Dyn` parameter) is left to the run-time
check in `thread.dk`. No separate fork: the context is copied by value into the thread's packet, and the thread assigns its own
`tempAllocator` and clears `asyncRuntime` (assignments make new contexts). Test: `crates/cli/tests/dyn_flags.rs`.

**`pre` clauses (built).** `pre cond` before a function's body, after `where`, any number of them: what the caller owes, any `bool`
expression over the parameters and what is in scope (`pre r.hi <= limit`, `pre context.allocator.isThreadSafe()`). With safety checks it is an
`assert` on entry, without them `llvm.intr.assume` (undefined behaviour when false, as `assume`). The body's `Block` starts at the first
clause and holds each as a `Pre` statement (`syntax/parse/expr.rs`, `clause_block`), so scoping, checking and formatting are the body's own.
`Dyn.isThreadSafe()` is `isSend() && isSync()`; `spawn`, `spawnWith` and `Scope.spawn` use the clause. A body written `= expr` takes them
too (`pre c = e`). An `fn.ir` body and a trait requirement with no body do not yet. A failed check points at the clause; the backtrace
names the caller. Test: `crates/cli/tests/pre_clause.rs`.

**`post` clauses (built).** `post cond`, with `result` naming what is returned (declared by the clause, in scope only there), checked at
every exit: each `return`, the early return of `?`, the final expression and the end of a unit function (`lower_return`/`lower_posts` in
`lower/expr.rs`; `Body.posts`). A parameter moved into the function cannot be named (E367). Test: `crates/cli/tests/pre_clause.rs`.

Clauses are mode-checked like any expression: what a `pre` moves is gone for the body, and `post` cannot move `result`.

**User data across threads (built).** A new thread inherits `context.user`. Each link records the thread that added it
(`std/context.dk`), and `find(T)` on another thread stops under safety checks unless `T` is `Send + Sync`, which is known at compile time,
so a thread-safe `T` costs nothing. It does not cover lifetime: an unscoped thread may still hold links into its parent's stack.

**A panic on a spawned thread ends the program** (exit 1), in the interpreter as in native code (`c_entry` in `vm/mod.rs`; before, the error
was recorded for a VM call that the thread did not have, and lost).

**`AnyView` casts of a known type fold away** in release builds (`AnyView.of(n).get(i64)` is `n`); nothing to add.

**Declarations with no body** (trait requirements, `@compiler`, extern) take clauses that are ranges, which carry over by parameter
position; anything else there is an error. The clauses are a sixth child of the `Fn` node, after its `None` body. The `@pre` / `@post`
attributes are gone. An unscoped thread (`spawn`, `spawnWith`) starts with no user data, since the links are on its caller's stack; a scoped
one keeps the chain.
The thread keeps the caller's `context.tempAllocator`, so a program can hand threads its own; `spawn` requires it to be `Send + Sync`
like `allocator` (a clause, and E366 for each field). The default one is a stateless handle to the calling thread's own arena, so
inheriting it gives the thread its own scratch.

**Stage 2 (built).** Each function has a summary (`Needs` in `boundary.rs`): whether the allocator of the context it is called with must be
shareable, and which `Dyn` parameters it assigns to the context must be. It is carried up through direct calls (recursion included) and
checked where the vtable is known. A later copy of the context keeps the allocator it was copied with. Summaries are computed per module
and not saved, so a call into a precompiled module, an indirect call and a `Dyn` trait call are left to the run-time check.

Stages: (1) a context set and then used by a boundary call in the same function; (2) function summaries for context fields and parameters;
(3) which fields a thread reads, then user data and the handlers.

## 8. Decisions

- Panics abort for now. Unwinding (drops on the cleanup path) comes later.
- Escaping closures that hold a view into a region follow the same loan rule as `tempScope` does today.
- Stdlib and front-end edits are made by the user, or by me when they ask. The IR side is done first.
- Build order: (1) root classes in the loan checker (program-lifetime, thread-affine, local) and the `spawn` attribute; (2) vtable
  `flags` word (built) and the fork assert; (3) the suspend rule; (4) stdlib: `Region`/`child`, `context.temp`, removal of `TempAllocator`; (5) the
  coroutine destroy path; (6) devirtualization of `context.allocator` (section 6).

## 9. Open

1. Where `child` lives: a method on `Allocator`, or a `Region: Allocator` supertrait.
2. Whether `Dyn(A + B)` exists in the front end, and whether `Send`/`Sync` can be queried for a concrete type at vtable-building time.
3. Whether the spawn-boundary assert stays in release builds (one flag test per spawn).
4. **Objects owned by the region** (the allocator drops them itself, newest first, from a list kept in its own memory; a type with no drop
   gets no record): only needed for something allocated and never given an owner. Not part of the plan unless needed.
5. A value stored inside arena memory that owns a non-memory resource (a `File` in an arena-made struct) is dropped by its owner only.
6. Single-threaded `spawnLocal`: wanted, or only `spawn`.
7. How `context` reaches a coroutine: stored in the frame at creation, or passed on every resume.
