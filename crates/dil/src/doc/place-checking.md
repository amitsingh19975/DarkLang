# Place checking: one analysis for moves, borrows and drops in the front end

Status: **step 1 of section 8 is built, step 2 and step 3 in part; the rest is a proposal.** It says why ownership is redone as one analysis, what that analysis reads, and
the order to build it in.

## 1. Problem

Who owns a value is decided in several places, each with its own idea of what a use does:

| Where | Decides |
|---|---|
| `check/modes.rs` (syntax tree) | borrowed parameters, views and what ends them, linear values, `out` |
| `desugar/{pattern,expr,mod}.rs` | per construct, where a value is moved (`MarkMoved`: 25 uses in 7 files) |
| `desugar/temporaries.rs` | who owns a value nothing named |
| `desugar/drops.rs` | where drops and drop flags go |
| `desugar/moves.rs` + `check/moved.rs` | use after move |

So `match`, `is`, `let ... else`, `??`, closures and globals each answer the ownership question again, and a case one of
them forgets is a memory error. These were all reproduced with `--check-memory` on the last commit:

- Matching (or testing with `is`) a local twice: the first binding takes the payload and frees it, the second reads it.
- `if o is .some(v) { sink(o); v.len() }`: the value is moved while a binding still refers to it.
- A closure that borrows a value, or a function that reads a global, matching it: the payload is freed, and its owner frees
  it again.
- A closure that moves a captured value and is called twice.
- A `move self` method called through a borrowed `Dyn`.

### Why the IR check does not catch them

`verify-ownership` runs on the lowered program, but Dark values reach it as raw `llvm.alloca` slots read with `llvm.load`,
with run-time `i1` drop flags. Nothing is marked `{own}` (the program that fails for `is` above has none; its parameters
are only `{mut}` or `{borrow}`). The IR verifier has nothing to check them with.

## 2. Where to check

| | A. In the front end, on core | B. In the IR, with `verify-ownership` |
|---|---|---|
| errors at `--check` | yes | only once lowered |
| generic bodies | checked where written | on instances only |
| what has to change | one analysis, core gains places | lowering of every owning value, and drop flags (which `ownership-design.md` rules out) |
| diagnostics | source terms directly | mapped back from the IR |

**Proposed: A.** The IR keeps what it can see (allocator regions and their loans, `loans.md`, `place-tree.md`). The model
below is the same as the place tree's (a place is a root and a path, a write needs no other loan), so moving the check into
the IR later, once lowering marks ownership, does not change the rules.

This differs from the earlier wish to check ownership on the `gen` dialect (`generic-checking.md`). That is B, and stays
blocked while the front end expands generics itself.

## 3. Places and uses

```text
place   := root path*
root    := local | parameter | global | captured value
path    := .field | .element | [index] | payload(variant, i) | .*
use     := copy place | move place | borrow place | borrow_mut place | write place
```

Every operand in core that reads an existing value is one of these uses. A value nothing names (a call result) is given a
local when it is lowered, so "temporary" is not a separate idea and `temporaries.rs` goes.

Whether a use of a place is a copy or a move follows from the type. Whether it is a move or a borrow follows from what
reads it: the callee's mode, a store, a return, a binding.

## 4. What each construct becomes

| Source | Core |
|---|---|
| `match`, `is`, `let ... else` | a tag test of the subject's place; each binding **borrows** `subject.payload(..)` |
| a binding the body consumes | the binding **moves** `subject.payload(..)` |
| a match on a value nothing names | the match owns it, and bindings move out of it |
| `a ?? b` | `if a holds a value { a.payload } else { b }`: each arm forwards a place; what takes the result uses it |
| `if` / `match` giving a value | the same forwarding, per arm |
| closure capture | a borrow or a move of the place, by what the body does with it |
| method call | the receiver is used by the mode of `self` |
| `Dyn` call | the same, with the receiver behind a borrow |

Binding modes and capture modes are one inference: collect what is done with the name, and the strongest use decides
(read < write < move). The core of a construct no longer mentions ownership beyond these uses.

## 5. The analysis

Core is a tree. The analysis reads a flat control-flow graph built from it, whose entries are uses, initialisations and
scope ends, each pointing back at its core node. Lowering keeps reading the tree.

Three passes over the graph:

1. **Initialised places** (forward). For each place: initialised, moved, or either. Gives use after move, partial moves,
   definite initialisation of `out`, and linear values that reach a scope end unconsumed.
2. **Loans** (liveness backward, then forward). A borrow is live while anything that holds it may be used. A move or a
   write of a place that overlaps a live loan is an error.
3. **Drops.** From pass 1: at the last use, drop what is initialised; where it is "either", use a flag. This replaces
   `drops.rs` and keeps its rules (last use, reverse creation order, `defer`).

Two places overlap when one path is a prefix of the other. Fields and payloads of one variant are distinct; two indices
are assumed to overlap.

### The rules

1. A place is used only while initialised.
2. A move needs ownership. A borrowed parameter, a global, a captured value, a place behind `.*` or a `Dyn` borrow cannot
   be moved from.
3. A move or a write needs no live loan of the place, of what holds it or of what it holds. A mutable borrow also needs no
   live shared one.
4. A borrow does not outlive what it borrows.
5. At a scope end every owned place is moved or dropped.

Each failure in section 1 is one of these: rule 2 (globals, captures, `Dyn`), rule 3 (moving under a binding), and
"a binding borrows" from section 4 (matching twice).

### Calls

A call's effect is its signature: the mode of each parameter, and what the result borrows from (`@borrows`, or the summary
of `loans.md`). In a generic body a call may be left to the instance. The checker then records the modes it can know: a
bound's requirement fixes them. Where candidates disagree, the argument counts as moved.

### Closures and `once`

A closure whose body moves a capture is callable once. That is a property of its type, so a second call is an ordinary use
after move. (Today the body moves the capture and the second call frees it again.)

## 6. Generics

The graph is built from the generic body, so it is checked where it is written. A value of an open type is owned unless a
bound makes it `Copy`, as in Rust. Instances are not checked again.

This refuses code accepted today. With that rule the standard library has four errors (`sync/channel.dk`, where a value
moved under a flag is read on the next turn, and `core/range.dk`); they need a change of source. The first kind is a
limit any path-insensitive check has, and already applies to concrete types today.

## 7. What stays where it is

- `check/modes.rs`: mode markers at call sites, mutability, `unsafe`, `Send`. Its move, view and borrow tracking goes.
- The IR: allocator regions, scratch memory, `E178`, loans a summary carries across functions.
- `lower/`: reads core as now; a use says whether it takes an address or a value, and drops arrive as core nodes.

## 8. Order of work

Each step ends with the full test suite, and with the probe programs that found the failures above added as tests that run
under `--check-memory`.

1. **Places in core.** **Built** (`desugar/place.rs`): which place a node names (`Body::place_of`), and what an
   expression does with each operand (`operands`). Both are read from core rather than stored in it, so `lower/` does not
   change; step 2 adds the nodes it needs. The move and temporaries passes read them; `drops.rs` keeps its own walk, which
   step 5 replaces. Paths are fields, elements and payloads: `[index]` and `.*` come with step 4. No change of behaviour:
   the lowered IR of the probe programs and examples is the same as before.
2. **Constructs.** Patterns, `??`, value-giving `if` and `match`, and captures emit the forms of section 4. Their
   ownership special cases go. *Gate: the probe programs run without a memory error.* **In part:** patterns borrow until
   a binding is consumed, `??` is an `if`, a global is never moved from, and a named closure that moves a capture is
   called once and given only to a `fn.once` parameter (`check/modes.rs`; one stored or returned is not followed). Not
   built: captures have no inference of their own, and the special cases remain.
3. **Initialised places.** Pass 1 replaces `moves.rs` and the move states of `modes.rs`.
   Built: use after move; a value declared without one (reads of it, and an `out` parameter on every return), for
   values of every type, with `dyn` calls and elements of fixed arrays; and linear values (left unconsumed at a scope
   end, return, `break` or `continue`, overwritten, consumed on one branch only or only in a loop that may not run),
   with `defer`, in plain functions and in instances of generic ones. A part of a generic body that is not typed until
   an instance is made is taken to consume the values its source names. `out` slices and the move states the view,
   closure and `defer` rules read are still in `modes.rs` (they go with step 4), and a discarded linear value is seen
   from the syntax alone there. Function types keep no `out`/`inout`, so a value of one cannot be given an unset place;
   a closure's `out` parameters are not checked.
4. **Loans.** Pass 2 replaces the view and closure-borrow tracking of `modes.rs`. **Built:** the lowered pass records
   what each local holds a view of, field by field: from a call (by the header's `@borrows` rules), a call through a
   function value (any argument) or a `dyn` call (the receiver), a struct, tuple, variant, array, `if` or block value,
   another view, a view pushed into a container, a pattern's name (a part of the value it was matched from) and a closure
   (what it captured by reference, which follows it when it is copied or moved on). Moving an overlapping part makes the
   holder unreadable; so does assigning it or passing it `inout`, except for a closure, which reads the variable itself
   and sees the change. `modes.rs` tracks no views. Not built: a closure stored in a field or returned is not followed
   beyond what the other rules of `modes.rs` refuse.
5. **Drops.** Pass 3 replaces `drops.rs` and `temporaries.rs`. *Gate: no leak and no double free in the test programs, the
   examples and the standard library's tests.*
   Done in pieces that each leave the lowered IR of the examples and test programs unchanged, names and order of
   functions aside:
   1. **Built:** the drop pass reads a node's operands from `desugar/place.rs`, as the move and temporaries passes do.
   2. **Built:** one walk of what a value may view (`desugar/borrow.rs`), which the loan and drop passes answer in their
      own way: to the drop pass any call's result may view any argument, whatever `@borrows` says. The drop pass still
      spreads this between locals itself (`build_deps`), which goes with the graph.
   3. The flat graph of section 5, with the drop pass's liveness on it.
   4. A value nothing names gets its local when it is lowered, and `temporaries.rs` goes.

Steps 1 and 2 already fix the memory errors. Steps 3 to 5 are where the old code is deleted; stopping in between leaves two
checkers, so they are one piece of work.

## 9. Open questions

- Section 6: take the Rust rule for open types and change the four places, or leave open types to instances?
- `a ?? b` on a named `a`: taking the result takes `a`. Is giving a view, when the result is only read, enough, with no
  way to say `move a ?? b`?
- A fallback that is a new value next to a borrowed one needs a flag for who frees it. Worth it, or an error as now?
- Globals: never moved from (rule 2). Is `mem.take(G)` enough for the code that wants to?

## 10. Interim fixes in the tree

Made while probing, uncommitted, and superseded by the steps above except for the first two, which stay as rules:

- `move self` through `Dyn` is refused, and the vtable layout records a `move` receiver.
- A `move` parameter of a closure literal is owned by its body.
- The move analysis keeps the two outcomes of a condition apart.
- Pattern bindings of a named value are views that take it only if consumed, registered as views with the old checker
  (replaced by section 4).
- A copy of a global or a capture is not owned by a `match`; what a call gives, `@unsafe` included, is.
- A value of an open type does not count as moved yet (section 6; undecided).
