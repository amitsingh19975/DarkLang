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

Every operand in core that reads an existing value is one of these uses. A value nothing names (a call result) that is
only borrowed is given a local right after lowering (`temporaries.rs`), so it is dropped like any other.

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

**Built** (`desugar/flow.rs`; the algorithm is described below): the graph, and passes 1 and 2 on it (`desugar/moves.rs`), which run together as one forward
transfer over the events of a block. An edge stands for every branch, loop, `break`, `continue` and `return`, so a pass
has no control flow of its own: it says what an event does to its state, and how two states join. Blocks are numbered in
the order the source runs and only a loop's back edge goes down, so the blocks are swept in order until what reaches each
loop header stops growing, then once more to report.

Three passes over the graph:

1. **Initialised places** (forward). For each place: initialised, moved, or either. Gives use after move, partial moves,
   definite initialisation of `out`, and linear values that reach a scope end unconsumed.
2. **Loans** (liveness backward, then forward). A borrow is live while anything that holds it may be used. A move or a
   write of a place that overlaps a live loan is an error.
3. **Drops.** From pass 1: at the last use, drop what is initialised; where it is "either", use a flag. Built as a
   walk of the tree (`drops.rs`, step 5). Its rules: last use, reverse creation order, `defer`.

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

### The algorithm as built

#### The graph (`desugar/flow.rs`)

The builder walks the core tree once, in the order it runs, and emits *events* into *blocks*. It knows nothing of moves
or drops. A block is a list of events with no branch between them, plus its predecessors. Block 0 is the entry; any other
block without a predecessor is never reached.

| Construct | Blocks |
|---|---|
| `if c { a } else { b }` | `c` ends in a *holds* and a *fails* block; `a` and `b` each run from one; a join block follows, with a `Sides` event |
| `&&`, `\|\|`, `!` in a condition | edges of their own, so only the side taken moves what it moves |
| `value is .variant` | each side starts with a `Refine` event |
| `while`, `for` | a header, then the turn; the end of the turn and each `continue` go back to the header. After it: the header (unless endless), the end of the turn and each `break` |
| `Scope` | the block after it is reached by falling through and by each `break` |
| `return` | `Return`, a `Leave` for every local in scope, `LeaveParams`, then an unreached block |
| `panic`, `unreachable` | an unreached block |

The builder also says statically what a walk would otherwise have to track: which locals a `break` or a block end leaves
(`Leave`, `Forget`), and what each turn of a loop declares (`Turn`).

#### Moves and loans (`desugar/moves.rs`)

The state at a point is a list of entries, or nothing where the point is not reached. An entry is about one *target* (a
local or a parameter) and a *path* into it (fields and payloads), and says one of:

- it was **moved**, or never given a value, and where;
- it **borrows**: it holds a view of an owner, or of a part of it (`moves only`: a closure's capture, which a change to
  the variable does not end);
- its view **dangles** or is **stale**: the owner was since moved or changed.

Each entry also has `maybe`: it holds on some paths only.

**Transfer.** Each event changes the state:

| Event | Effect |
|---|---|
| read | error if a moved or unset entry of the target overlaps the path read |
| move | add an entry for the place, unless its type is `Copy`; everything that views it now dangles |
| `let` | the local starts clean, then borrows whatever its value may view (`desugar/borrow.rs`) |
| assignment, `out` argument | drop the entries inside the place written; views of the place go stale; the holder borrows what the value views |
| call | each `inout` place is changed; a container given `inout` keeps the views passed with it |

Two paths *overlap* when one is a prefix of the other. A read of only the variant (`is`) is an error only if the value
itself, or what holds it, was moved.

A loan needs no liveness pass of its own here: moving or changing an owner only marks the holder, and the error is raised
if the holder is read afterwards. A view that is never used again is never reported.

**Join.** Where paths meet, the state is the union of the entries of the predecessors. Entries are the same if they agree
on target, path, and whether they borrow (for a borrow also on the owner and the part). An entry that one side lacks, or
has as `maybe`, is `maybe` in the result.

**Fixed point.** Only a loop's back edge goes from a later block to an earlier one, so one sweep in block order settles a
body without loops. With loops:

    report = off
    repeat
        for each block in order:
            state = join of the predecessors' out-states (the entry state for block 0)
            apply its events to state
            out[block] = state
    until the number of entries reaching each loop header is what it was in the last sweep
    report = on
    sweep once more

It ends because entries are drawn from a finite set (the targets and places of the body) and a header only gains them.
Errors are raised in the last sweep only, once for each target and place read.

**Linear values** are checked with the same state: at each `Leave` every linear part must be consumed (moved on all
paths), at `Sides` both arms must agree, at a write the old value must be gone, and `Skippable` rejects a value that only
a loop's turn consumes where the loop may not run.

#### Drop placement (`desugar/drops.rs`, not yet on the graph)

A backward pass over the core tree, with a bit set of the targets that are live. A node that gets drops is rewritten in
place (it becomes a block around what it was), so its parent needs no change.

1. **Borrow dependencies.** For each local, the targets its value views, spread along `let`, assignment and calls until
   nothing changes. A use of the local is a use of them too.
2. **Statements**, last to first: `dying = uses - live after - moved`; drop `dying` after the statement, then add the
   uses to the live set.
3. **Branches**: a value live into one arm only is dropped at the start of the other (adding an `else` if needed). One
   whose last use is the condition is dropped once the condition is in a temporary.
4. **Loops**: what the loop uses from outside stays live for every turn and is dropped after it. `break` and `continue`
   take the live set of where they go.
5. Values that die at one point are dropped in reverse order of creation.

Before it, `desugar/temporaries.rs` gives a local to every new value that is only borrowed where it is made, so that the
pass above frees it like any other.

#### What a called function keeps

Which function keeps what it is handed is read from its body, so a signature says nothing about it. The ownership check of
the DIL works out, for every function and over all calls to a fixed point (`passes/place_infer.rs`), where its parameters
go: into memory another parameter lends, into its result, or into a global. Generic functions are specialized by then, and
a call through a function value with known targets is a call of them. At each call:

- what the callee keeps in an `inout` or `out` parameter, and what it hands back in its result, holds the borrows of the
  argument: `add({ owner.len() }, &all)` and `h = wrap({ owner.len() })` keep `owner` borrowed while `all` or `h` is used
  (`E176`);
- what the callee keeps in a global must borrow no local (`E389`): `keep({ owner.len() })` where `keep` stores its
  parameter in a global is refused, as is storing there a closure a call handed back. A `move { .. }` closure and a
  `.clone()` have values of their own, and go anywhere.

A call through a function value or a trait object reaches every function it can. A foreign function has no body to
read, and is taken to keep nothing.

The standard library's own globals (its runtime's state, marked `runtime` on the global) are not counted: what it puts
there it takes out again before what it borrows is gone.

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
   and sees the change. `modes.rs` tracks no views. A call that is given a container `inout` and is moved a closure keeps what
   the closure borrows (`xs.push({ s.len() })`), as it does the views it is given when the container holds views. A closure
   that leaves its function is refused (`E330`), also when it captures by value a view of a local. A closure or a view
   handed to a function that keeps it is followed by the ownership check of the lowered code (below).

5. **Drops.** The drop placer. *Gate: no leak and no double free in the test programs, the
   examples and the standard library's tests.*
   Done in pieces that each leave the lowered IR of the examples and test programs unchanged, names and order of
   functions aside:
   1. **Built:** the drop pass reads a node's operands from `desugar/place.rs`, as the move and temporaries passes do.
   2. **Built:** one walk of what a value may view (`desugar/borrow.rs`), which the loan and drop passes answer in their
      own way: to the drop pass any call's result may view any argument, whatever `@borrows` says. The drop pass still
      spreads this between locals itself (`build_deps`), which goes with the graph.
   3. **Built:** the flat graph of section 5, with the move and loan pass on it. Drop placement stays a walk of the tree:
      it rewrites the tree as it goes, and on the graph it would need a way back from each edge to where in the tree a
      drop goes, which is not simpler.
   4. Kept: `temporaries.rs`. Binding an unnamed value while it is lowered would spread one exhaustive walk over every
      lowering site, and whether a moved value is read again is only known once the whole body is there.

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
