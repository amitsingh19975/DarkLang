# Contracts: the surface syntax (design, not built)

How a program says what it guarantees. The writer states it; showing that it holds is the compiler's job. What the verifier does with a
contract is in [verification.md](verification.md), and the solver is in [prover.md](prover.md). What works today is `pre`, `post`,
`invariant`, `decreases` and `@invariant`; the syntax here replaces them, and there is one way to write each thing.

## 1. Goals

- **Readable by someone who has never used a prover.** Everyday words, ordinary expressions, plain failure messages.
- **Optional.** Code with no contract compiles as it does now.
- **The compiler proves.** The writer adds help only where it says it cannot.
- **In the end as powerful as Lean** (section 9).

## 2. The `contract` block

```text
finalPrice :: fn(price: u32, percent: u32) -> u32
contract {
    needs    percent <= 100
    needs    price <= 1_000_000
    promises result <= price
    hint     price * percent <= price * 100
    example {
        assert(finalPrice(200, 10) == 180)
    }
}
{
    return price - price * percent / 100
}
```

It stands between the signature and the body, since a caller has to read it.

| Line | Meaning | Who sees it |
|---|---|---|
| `needs c` | the caller makes `c` true | callers, docs, hover |
| `promises c` | `c` is true when the function returns | callers, docs, hover |
| `changes nothing but p, ..` | what it writes stays within the places named (section 5) | callers, docs, hover |
| `invalidates f` | a fact that no longer holds after the call (section 4) | callers, docs, hover |
| `keeps f` | a fact that still holds after the call, though it writes | callers, docs, hover |
| `hint c` | a step toward a promise: proved, then used by the lines after it | the function only |
| `example { .. }` | code that runs as a test (section 6) | tests, docs |

Lines are read in order, and each may rely on the ones above. In `promises`, `result` is the value returned and `old(x)` the value `x`
had on entry. `a then b` is "if `a`, then `b`". A function with no body (a trait method, an imported function) may have a block with
`needs`, `promises`, `changes`, `invalidates` and `keeps`.

## 3. Loops and types

A fact about a loop stays at the loop, and a fact about a type stays in the type:

```text
for i in 0..xs.len()
    so far forall(0..i) { |j| xs[j] != target }
{ .. }

Lot :: struct {
    used: u32,
    size: u32,
    always used <= size
}
```

`decreases e` is unchanged.

## 4. Naming a contract

A **condition** is true or false and may stand wherever one is expected (`needs`, `promises`, `hint`, `always`, `so far`):

```text
sorted :: contract(xs: []i32) =
    forall(1..xs.len()) { |i| xs[i - 1] <= xs[i] }
```

A **bundle** holds lines that several functions share, and may only be a line of its own in a `contract` block:

```text
sorting :: contract(before: []i32, after: []i32) {
    promises sorted(after)
    promises sameItems(before, after)
}

quickSort :: fn(xs: inout []i32)
contract { sorting(old(xs), xs) }
{ .. }
```

Both take what they speak of as parameters; neither guesses what `result` or `old` refer to. With one line there is a short form
without braces:

```text
find :: fn(xs: []i32, target: i32) -> Option(usize)
contract needs sorted(xs)
{ .. }
```

`where` keeps its meaning (compile-time limits on types). `contract` is about values.

The library ships the common ones: `sorted`, `sameItems` (the same elements in any order), `unique` and `inRange`.

### Named facts

A named condition that has been established is remembered by its name and arguments, as `sorted(xs)`. Where it is needed again it is
matched, and nothing is looked at element by element:

```text
quickSort(&xs)        // establishes sorted(xs)
find(xs, 7)           // needs sorted(xs): known
xs.push(1)            // xs is written: sorted(xs) is dropped
find(xs, 7)           // error: I can't show sorted(xs) after `push`
```

- **Where facts come from:** a `promises` that was proved or is checked at run time, a `needs` of the function being checked, and a test
  the code makes. A fact taken on trust never removes a check ([prover.md](prover.md)).
- **A write drops them.** Any write that may reach what a fact speaks of drops it, through any reference, global, raw pointer or thread.
  Ownership says who can write; `@unsafe` code and raw pointers drop whatever they might reach. Nothing has to be declared for this, and
  a missing declaration never keeps a fact alive.
- **`invalidates f`** says a call ends a fact that no write shows, as for something outside the program's memory: `close` ends
  `isOpen(file)`, `commit` ends `inTransaction(db)`. It also lets a failure name the call that ended the fact. Saying it for a written
  value is harmless, since forgetting is always safe.
- **`keeps f`** says a call that writes leaves a fact true, as `keeps sorted(xs)` on an insert in order. It is proved like a promise.
- **One fact may give another:** a slice of a sorted list is sorted, and so is the list after an element is removed. Each such rule is
  stated once and proved.
- **Branches and loops.** Facts follow the control-flow graph, not each path through it: where branches join, only what holds on all of
  them stays. A loop keeps what its `so far` lines say.
- **When matching fails** the condition is opened to its definition and given to the solver.

```text
insertSorted :: fn(xs: inout Vec(i32), x: i32)
contract {
    needs sorted(xs.asSlice())
    keeps sorted(xs.asSlice())
}
{ .. }

close :: fn(file: inout File)
contract {
    needs       isOpen(file)
    invalidates isOpen(file)
}
{ .. }
```

A fact with no definition in the program, such as `isOpen`, is declared as a name only and is only ever established by a `promises` of
trusted code, so it can guide errors but never remove a check.

## 5. What stays unchanged

What a call may write is unknown afterwards, except what `promises` says of it. `changes nothing but xs.count` keeps every other part of
what the function was lent as it was, so it need not be promised part by part.

### `assert` in the body

An `assert` is a run-time check, so it need not be proved. It is removed only when it is proved always true. Otherwise it stays and warns,
and what follows relies on it, since the program stops there when it is false.

| The `assert` | Safety checks | Kept | Relied on afterwards |
|---|---|---|---|
| proved always true | any | no | yes |
| not proved | on | yes | yes |
| not proved | stripped | no | no: a promise that needs it is not proved |

The warning says which it is: **it can be false**, with the values that break it, or **I couldn't decide**, asking for a `hint` or a
`needs`. A `promises` then means: true whenever the function returns. That the function never aborts holds only where nothing warned, and
whoever needs that can make the warnings errors.

Built (2026-12-29): the verifier warns (`E390`) and keeps such an `assert`, as does `assume` where safety checks are on, since it is an
`assert` there. `--unproven error` makes the ones `check-elim` cannot show either an error. The leading asserts of a body are as before:
they count as its `pre` ([verification.md](verification.md)).

## 6. Examples

An `example` block holds ordinary statements. It runs with the examples in doc comments (`--doctest`, `dark test`), is shown by
`dark doc`, and is no part of the compiled program. The standard library states its own this way. An example that does not meet `needs`
is an error.

## 7. Quantifiers

`forall` and `exists` from `std.core.assert`, over a range or over the elements of a slice
([verification.md](verification.md), section 4). They are ordinary functions, so they also run as code.

## 8. Tools

- **Tests from a contract.** `dark test` makes inputs that meet `needs`, runs the function and checks `promises` and `changes`. It works
  for contracts the solver cannot prove.
- **What was proved.** A report says, for each line, whether it was proved, is only checked at run time (`contracts = check`), or is
  trusted (`assume`, `@trusted`).
- **Plain failures.** "I can't show `result <= price`. It breaks when `price = 10`, `percent = 101`."
- **The missing line.** A failure may suggest one (`needs percent <= 100`), only when adding it makes the proof go through.
- **Checking the solver.** Its proofs are replayed by a small separate checker ([prover.md](prover.md), M4).

## 9. As powerful as Lean

The goal is that what can be proved in Lean can be proved here. The automatic solver alone cannot do that: it decides facts about
fixed-width integers and expands quantifiers over small ranges. What is missing, in the order it would be built:

| Step | Adds |
|---|---|
| 1 | proof-only functions, called for what they promise (`fact`, `use`); induction by recursion with `decreases` |
| 2 | unbounded `int` and `nat` in contracts |
| 3 | `forall` and `exists` over every value of a type |
| 4 | induction over recursive data types |
| 5 | contracts that speak of functions (higher-order statements) |
| 6 | proofs written by hand, step by step, for what the solver cannot find, in the same plain words |
| 7 | a small kernel that checks every proof, so that neither the solver nor the translation into it has to be trusted |

Steps 6 and 7 are what make it a proof assistant, and each needs its own design. Everyday contracts should never require them.

## 10. Open

| Question | Now |
|---|---|
| whether other checks that stay at run time (overflow, bounds) get the same rule | they must be proved |
| `fact` / `use` for a proof that is reused | proposed, not confirmed |
| the words `so far`, `always`, `then` | proposed, not confirmed |
| how hand-written proofs read (step 6) | not designed |
| how a fact with no definition is declared (`isOpen`) | not designed |
| how a rule from one fact to another is written | not designed |
| reusing a function's proof while it and what it relies on are unchanged | wanted, not designed |
| `contract` beside the attribute `@contract(may_overlap(..))` | one word for both, or rename the attribute |
