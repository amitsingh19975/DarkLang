# The place tree: one structure for loans and regions

**Status (2026-12-20): design; a model of it runs in `passes/place_tree.rs` (tests only, straight-line programs).** It replaces the split between the loan checker (`loans.md`) and the region tree
(`regions.md`, section 7). The implementation is an experiment: it may be written fresh and the old code deleted.

## 1. The tree

Everything that can be borrowed is a **place**, and places form one tree. A stack scope and an allocator scope are both nodes of it.

```text
program
└─ thread
   └─ stack scope (a region)
      ├─ local v
      │   └─ field v.buf ── elements
      └─ allocator region
          ├─ cursor            the right to allocate the next block
          └─ memory            the blocks handed out
              └─ child region
                  ├─ cursor
                  └─ memory
```

`context` is not a node. It is a hidden parameter, and `context.allocator` / `context.tempAllocator` name nodes. An assignment to
`context` changes which node a name stands for, not the tree.

## 2. One rule

> A write to a place needs that no one else holds a loan of it, of a place above it, or of a place below it. Reads can share.

Holding an allocator handle is holding a block of it, so it sits under the region's memory. A loan lasts to its holder's last use. Ending a scope or a region is a write to its node. A task or a thread holds loans of what it was
handed until it is joined; a detached one holds them for ever.

## 3. What each operation touches

| Operation | memory | cursor |
|---|---|---|
| hold a container or a block | shared loan | none |
| read, write an element in place | read, write of the block | none |
| allocate (grow, `push`, `new`) | none | write |
| open a child region | none | write, held until the child ends |
| `reset` | write | write |
| the region ending | write | write |
| free on a stacked allocator | the block only | none |

A cursor that is thread-safe (the heap, a `Sync` allocator) is **shared**: allocating reads it. Only a stacked allocator (scratch,
arena, fixed buffer) has children, and it assumes its memory is contiguous.

## 4. One summary per function

For each parameter and each captured variable, `context` among them: which places the function **reads**, **writes**, **keeps** another
argument in, and which places its **result borrows**. Taking, ending, growing and storing are writes to the places of section 3.

- It is worked out from the body and applied at every call, closure, function value and `Dyn` call the tree can list.
- It is stored with compiled units (`.dilm`, `.dilb`), so it is computed once. It replaces `context_needs`, `context_requires`,
  `context_searches` and `context_thread_searches`.
- `@semantics` only describes bodies that cannot be seen. A body that is neither seen nor described writes everything it is given.
- `unsafe` promises override an unknown, as `assumeShareable` does today.

## 5. What is checked, and when

Checking starts at the roots (`main`, exports, thread entries, address-taken functions) and follows calls. **A function nothing reaches
is not checked.** So each function is seen with the context it really gets, and a bug in unused code is reported once something uses it.
For a library every public function is a root with an unknown context, which is where its stored summary is needed.

## 6. What stays outside

- **`Send` / `Sync`** are facts about a type. They decide whether a place may be handed to a thread, and whether a cursor is shared.
- **The types in `context.user`** (`find`, `require`) are not about memory: a small set per context version.
- **Lifetime of static things:** globals and zero-sized values are roots that never end.

## 7. Cases the design must answer

Each is a test. "Today" is what the compiler does now.

| # | Case | Must be | Why, in the tree | Today |
|---|---|---|---|---|
| 1 | read after `arena.reset()` | refused | write to memory that is loaned | refused |
| 2 | read after `context.tempAllocator.reset()` | refused | same | refused |
| 3 | return a `Vec` made in a local arena | refused | the arena's end writes its memory | refused |
| 4 | keep it in an outer variable | refused | same | refused |
| 5 | push it into an outer or `inout` container | refused | same | refused for containers marked `stores_arguments` |
| 6 | a raw block of a local arena returned | refused | same | **accepted** |
| 7 | a raw block of a child region returned | refused | same | refused |
| 8 | two open child regions of one allocator | refused | both write the cursor | refused |
| 9 | `reset` of a parent with an open child | refused | the child holds the cursor | refused |
| 10 | an older scratch `Vec` grown in a child, directly, in a helper, nested | refused | the child holds the cursor | refused |
| 11 | the same growth by a closure built earlier and passed as a value | refused | same | **accepted** (from reading the code, untested) |
| 12 | the same growth by a user container with no mark | refused | inferred: it allocates | **accepted** (from reading the code, untested) |
| 13 | read or write an element of that older `Vec` in the child | accepted | no cursor touched | accepted |
| 14 | a task resets an allocator it did not make | refused | the task only holds a loan of it | refused |
| 15 | the owner resets while a task holds it | refused | loaned until joined | refused |
| 16 | a `reset` after `await` or `join` | accepted | the loan ended at the join | **refused** (no join edges) |
| 17 | a task or thread returns scratch memory | refused | its region ends at its exit | refused |
| 18 | a helper, closure or function value returns scratch memory, used after `reset` | refused | the result borrows the caller's memory | refused |
| 19 | a thread given an arena that is not `Send` and `Sync` | refused | type fact, section 6 | refused |
| 20 | a thread given an allocator in a local, not joined in scope | refused | the loan outlives the local | refused for stack memory only |
| 21 | a stale mark | cannot be written | there are no marks | cannot be written |

## 8. How to build it

1. A small checker over the tree and the rule, standalone, run on the cases of section 7. The compiler is not touched until those hold.
2. Infer the summary; compare its answers with today's on the test programs.
3. Move the loan rules and the region rules onto it.
4. Delete the passes and words it replaces: the context and region facts, the scratch summaries, `takes_from`, the closure matching of
   `tempScope`, `memory_of`, and `invalidates_views`, `stores_arguments`, `opens_region`, `rewinds_scratch` where inference covers them.

Error codes stay, chosen from which write failed, so messages remain specific.

## 9. What the model showed

- The one rule gives the cases for reset, escape, child regions, tasks, threads and unreached functions, with summaries inferred
  through helpers and recursion. No function is marked.
- A task or thread must hold the handle it is given, not only what it takes from it: without that the starter could reset under it.
- A task resetting an allocator **nobody else holds** is accepted. That is looser than "owner only" (case 14), and safe by the rule.
- Not modeled: branches and loops, function values, `Dyn` handles, `Send`, and a task's blocks across its suspensions.

**On real IR** (`explain-places`, `passes/place_infer.rs`, a program using the standard containers): `take` is inferred from the bodies
for every container method that grows (`push`, `insert`, `pushBack`, `pushFront`, `reserve`), with one kind of leaf, `takes_from_self`: a trait method shaped as an
allocator's (`inout self` to a `move` block of bytes) has it without saying so, and one of another shape writes it. `pop`, `clear` and `truncate` are marked `invalidates_views` but take nothing: they write the container, which is a
different access. Keeping an argument (`stores_arguments`) is not inferred: a container writes through a raw pointer. Only values that can point are followed, and
only local slots remember what is stored.

**The allocators of the context** are places of their own, `context.allocator` and `context.tempAllocator`, beside the
parameters. What a function hands back is followed, so a container made from the context and grown is seen. Holding an
allocator is not being it: taking follows what a value holds (an arena grows from its backing), ending and dividing do not
(resetting my arena resets only it). On the region tree's own reset cases, reset and divide agree with what it finds. No rule
reads the context places yet.

**Why the reset rules (E369) still search for themselves.** A summary has two kinds of place: parameters and the context.
An allocator that is a global, a local, or read from memory that is neither has no place, so resetting it leaves nothing in
the summary; and where there is a place, the summary does not say which allocator stands there. E369 needs that: whether what
is reset is the task's own, or what a running task was handed. Moving it first needs summaries that name allocators (globals,
those made here, unknown), which is the merge of the two analyses, not a swap. E370 (scratch results) and E366 (thread
safety) ask what the summary does not record at all.

**In use:** the child-region rule (E371) asks the inferred summary what each call takes from, ends or divides, so a container of your
own that grows is seen without a mark, as is a raw block taken straight from the parent.

## 10. Not proven

- That two places per region carry through `Dyn` handles and the context. The bugs found so far were in that plumbing.
- That summaries converge for recursion and calls through function values at an acceptable cost.
- What it newly refuses in code that compiles today.

## 11. Related work

From memory, not reread. Region calculus (Tofte and Talpin) has nested regions, regions passed implicitly and inferred effects, but no
loans, exclusivity or invalidation. Rust has loans, one writer or many readers and `Send` / `Sync`, but written lifetimes and no allocator
in scope. Cyclone had regions with a safe C, with annotations. The split of an allocator into cursor and memory is this design's own.

## 12. Proposal: summaries that name places (for review, nothing built)

Today a summary says `end(context.tempAllocator)` or `take(0)`. This proposes that it can name every allocator, so that the
region rules can read it instead of searching.

### 12.1 The names

| Name | Is | In a caller it becomes |
|---|---|---|
| `param(i)` and a path into it | what argument `i` is or holds: its fields, a closure's captures, at any depth | what the caller passed there |
| `context.allocator`, `context.temp` | what the context holds on entry | what the caller's context holds at the call |
| `global(g)` | an allocator in a global | the same |
| `made(s)` | one made at site `s` of this function | nothing, unless it is handed back or stored outside; then `made(call)` |
| `unknown` | read from memory that is none of the above | the same |

**How far a path goes.** By-value fields, captures and reference parameters are followed: a struct cannot hold itself by
value, so those paths end. A handle is the end of a path. Anything else behind a pointer is `unknown`. In the IR a raw pointer
looks like a reference, so the rule is applied where the caller resolves a path: it knows only what it put there, and a path
also stops after two loads through a pointer. A callee's `made` collapses to the call site, so recursion ends.

### 12.2 What a summary records

| Entry | Meaning | Read by |
|---|---|---|
| `take(p)` | allocates from `p` | E371 (today) |
| `end(p)` | resets `p` or ends its region | E369 |
| `divide(p)` | opens a child of `p` | E369, E371 |
| `gives(p)` | **new:** what is handed back lies in `p`'s memory | E370, scratch results |

`take` and `gives` follow what a value holds; `end` and `divide` follow only what it is (section 9).

E366 (thread safety) needs no new entry: it needs the names of what a thread is handed, and `Send` / `Sync` stays a type fact.

### 12.3 The reset rules on top of it

- **Inside a task or thread:** every `end(p)` and `divide(p)` of its entry must be on a place that is its own: `made` inside it, or
  `context.temp` in a thread whose spawn leaves the default, which gives each its own.
- **After a spawn:** no `end(p)` may run on a place the running task was handed, until it is joined.
- **`unknown`** is taken to be any handed place, as `ELSEWHERE` is today.

| Program | Entry of the task | Verdict |
|---|---|---|
| `spawn { context.temp.reset() }` | `end(context.temp)`, the default | accepted |
| `context.temp = arena; spawn { context.temp.reset() }` | `end(context.temp)`, holding the starter's arena | refused |
| `spawn { mine := Arena.new(); mine.reset() }` | nothing | accepted |
| `spawn { shared.reset() }`, `shared` global | `end(global(shared))` | refused |
| `spawn { h.arena.reset() }`, `h` read from memory | `end(unknown)` | refused |

The first row holds for a thread, which panics if it cannot start and so always has its own scratch memory. A task is different:
`launch` runs its body at once, on the starter's scratch memory, when there is no runtime or no memory for the task, so the same
reset in a task is refused. "Own" has to be said per kind of region.

### 12.4 Order of work, each with its gate

1. Put the names in the summary and print them. No rule reads them. **Gate:** at every reset in the region tests, the named place
   agrees with what the region tree resolves.
2. E369 reads the summary; delete its search (`invalidations_from`, `ended`). **Gate:** the region tests pass unchanged, and the
   standard library and examples gain no refusal.
3. Add `gives`; scratch results read it; delete `find_scratch_results`. **Gate:** the same.
4. Only then the loan rules.

Stop after step 1 if the names disagree in ways that need the region tree's facts to resolve: the two would then be one
analysis written twice.

**Step 1 is built** (`passes/place_names.rs`, printed by `explain-places`, read by no rule). On reset cases through real front-end
IR the names agree with the region tree: a thread's or task's default scratch memory is `context.temp`, and an arena of its own,
held directly or in a field, is `made`. Not compared: resets after a spawn, and `global` / `unknown` names outside the unit
tests.

### 12.5 Decided

1. ~~Is one field deep enough for captures?~~ Decided: no depth limit on fields, stop at indirection (12.1).
2. A reset of `unknown`: refused, as today; allowed inside `unsafe`.
3. A task resets only one it made (case 14), not merely one nobody else holds.
4. Join edges (case 16) are separate work, after step 2.
