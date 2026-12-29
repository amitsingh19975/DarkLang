# Verification (design; phases 0 to 2 built, phase 3 started)

The compiler proves that a function with a contract meets its contract and cannot fail a run-time check. If it cannot prove it, the program does not
compile. The model is Floyd-Hoare logic with weakest preconditions, one function at a time, discharged by an SMT solver (as in Dafny, Verus and
SPARK). It is not a proof assistant: there are no tactics and no proof terms.

## 1. The guarantee

For a proved function (section 3) called with arguments that satisfy its `pre`, in a program whose trusted parts (section 7) keep their contracts:

- no run-time check in it fails (`assert`, overflow, division, shift, bounds, conversion, range), and it reaches no `unreachable`. It may end in a `panic` or anything else of type `never`;
- every `post` holds when it returns, and every `invariant` holds where section 6 says it does;
- it has no undefined behaviour from an assumption the compiler made;
- it returns, unless it is marked as one that may not (section 5, "Termination").

Not covered: running out of memory or stack, timing, deadlock, floating-point properties, bugs in the compiler or solver, and hardware.
"Proven" never means "correct": it means the code meets the contract as written.

## 2. What exists today

| Piece | State |
|---|---|
| `pre`, `post` on functions | built: a run-time check unless the build has `contracts = .off` (`contract.requires` / `contract.ensures`); `old(x)` in `post` |
| `forall`, `exists` | built as loops in `std.core.assert`, run like any call |
| ranges in a bodiless declaration's clauses | built: trusted; the VM checks them, native code does not |
| `@invariant` on structs | built: checked at construction and after writes, assumed on reads (section 6) |
| `within`, `NonZero` | built: checked conversions; `newUnchecked` is unsafe |
| `assert`, `assume`, `unreachable` | built (`std.core.assert`) |
| run-time checks | `cf.assert` with a message and source places |
| a decision procedure | `smt_solver.rs`, bit-blasting to SAT |

`@invariant` was unsound until phase 0: it was checked only at construction, so `s.val = 50` broke `@invariant(self.val <= 10)` and the next
read still told the compiler `val <= 10`. Section 6 says what holds now.

## 3. Syntax

This section is the syntax built today. The design that replaces it (a `contract` block) is [contracts.md](contracts.md).

### Turning it on

```text
clampIndex :: fn(i: usize, n: usize) -> usize
pre n > 0
post result < n
= if i < n { i } else { n - 1 }
```

A function that states a contract (`pre`, `post`, `invariant`, `decreases` or `increases`) is proved; `pre true` asks for one with
nothing else to say. A `#[test]` function never is. Proofs
run on every build, debug and release. The solver's answers are remembered for every project in `~/.dark/cache/proofs`
(`$DARK_CACHE_DIR/proofs`), so only a changed query asks the solver again; `--no-cache` proves afresh. The build program
(`workspace.dk`, `std.build`) says what is proved:

- `verify`: `contracts` (default) proves the functions with a contract; `all` every function of the program, for finding what would not
  prove; `off` nothing, no check is removed, and the build says the proofs were skipped. `--verify <v>` on `dark build`.
- `verifyUnused` (default off): only what the program reaches is proved, so that a function nothing calls costs no build time and is
  dropped as dead code. On, those are proved too (`--verify-unused`). A generic function is proved per instance, so one that is
  never instantiated is not. A library with no `@export` reaches nothing: turn it on.

`dark file.dk`, without a build program, proves the functions with a contract that are reached.

### Clauses

| Form | Where | Meaning |
|---|---|---|
| `pre c` | after the signature (as now) | the caller owes `c` |
| `post c` | after the signature (as now) | the function owes `c`; `result` is the returned value |
| `invariant c` | between a loop's header and its `{` | true on entry and after every iteration |
| `decreases e` | after a signature or a loop header | a measure that gets smaller |
| `increases e [to n]` | the same places | a measure that gets larger; with `to n`, never past `n` |
| `@invariant(c)` | on a struct (as now) | true of every value of the type (section 6) |
| `old(x)` | in `post` and `invariant` | the value `x` had on entry |
| `forall(range) { \|i\| c }`, `exists(..)` | in any clause | quantifiers, erased at run time |
| `assert(c)` | statement | proved, or kept with a warning; known afterwards either way while safety checks keep it ([contracts.md](contracts.md), "`assert` in the body") |
| `assume(c)` | statement | **trusted**: known without proof, and reported |
| `@trusted` | on a function | its contract is taken as given, its body is not checked, and it is reported |

`invariant`, `decreases`, `increases`, `to` and `old` are words only in these places, as `pre` is. Built for loops of one range
(`for k in a..b`), `while` and `for { }`; of the example below, `xs` and `forall` in an `invariant` are phase 3.

```text
find :: fn(xs: Slice(i64), x: i64) -> Option(usize)
post result is .some(i) && i < xs.len() && xs[i] == x
  || result is .none && forall(0..xs.len()) { |j| xs[j] != x }
{
    i: usize = 0
    while i < xs.len()
    invariant i <= xs.len()
    invariant forall(0..i) { |j| xs[j] != x }
    decreases xs.len() - i
    {
        if xs[i] == x { return .some(i) }
        i += 1
    }
    return .none
}
```

The binding `i` of `is` inside a `post` needs the `is` scoping rules to carry through `&&`; if they do not, this is written with a helper.

## 4. Contract expressions

A clause is an ordinary `bool` expression with these limits, checked by the compiler:

- **Pure.** It calls only functions the effect facts call pure, and it writes nothing.
- **Cannot fail.** Every check inside a clause is an obligation: `xs[i] == x` must prove `i < xs.len()`, `a + b <= n` must prove `a + b` does
  not overflow. Clauses are checked in order and each may use the ones before it (`pre i < xs.len()` then `pre xs[i] > 0`); `&&` and `||`
  short-circuit the same way.
- **Terminates.** A function called from a clause has a `decreases` or is loop-free and not recursive.
- A call to a function in a clause is understood through its `post`, or through its body if it is `@open` (phase 4).
- `post` may not name a `move` parameter (as now). A plain or `in` parameter has one value. An `inout` parameter named in `post` is its final
  value, and `old(x)` its entry value. An `out` parameter has no `old`.

Arithmetic in a clause means the same as in code (machine widths, and it must not overflow). Unbounded integers in clauses (`x.toMath()`) are
left for later.

### Quantifiers over elements (proposed, not built)

`forall` and `exists` take an integer range today. A second form takes a `Slice(T)` and gives the closure each element, for a
condition that does not depend on where an element is:

```text
forall(xs) { |x| x >= 0 }        // forall(0..xs.len()) { |i| xs[i] >= 0 }
exists(xs) { |x| x == target }   // exists(0..xs.len()) { |i| xs[i] == target }
```

- It means exactly the range form on the right: `forall` of an empty slice is true, `exists` is false, and both stop at the first
  element that decides them.
- Like the range form it is an ordinary function in `std.core.assert`, so it also runs as code.
- The element is read, not moved or copied out: the closure takes it `in`.
- A condition that relates positions, such as sortedness, keeps the range form.
- Proving it needs what the range form over a slice needs (phase 3).

## 5. Semantics

### State

A value is a solver term. Ownership is what makes this enough: safe code cannot change a value through another name while someone holds it, so
a write through `inout` is a new value for that one place, and there is no heap to model and no separation logic. This holds only for what
`verify-ownership` and the front end's access checks guarantee.

| Dark | Solver |
|---|---|
| `iN`, `uN`, `usize` | bit-vector of its width (`usize` of the target's) |
| `bool` | Bool |
| `struct`, tuple, `enum` | its parts; an enum is a tag and the parts of each variant |
| `Slice(T)`, array | a length and an array from index to `T` |
| float, raw pointer load, atomic load, extern result | an arbitrary value of the type |

An arbitrary value is sound: nothing can be proved about it that is not true of every value.

### Verification conditions

Walking a function's body, the verifier keeps a path condition and proves each obligation `O` under it: it asks whether
`facts && path && !O` is satisfiable. Only **unsat** is a proof. `sat` gives a counterexample. `unknown` or a limit is a failure.

| Construct | Effect |
|---|---|
| entry | assume each `pre`, parameter ranges and type invariants |
| a check | prove it, then assume it |
| branch, `match` | each arm under its condition; values joined at the end |
| call | prove the callee's `pre`; give every place it may write an arbitrary value; assume its `post` |
| loop | prove `invariant` on entry; give what the body writes an arbitrary value; assume `invariant` and the condition; check the body; prove `invariant` again. After the loop: `invariant` and the exit condition, or what held at a `break` |
| return, `?` | prove each `post`, after drops have run |

A caller sees only the callee's contract, never its body, with or without a `post`; `@inline` is how a function lets callers
see the body (decided 2026-12-25). So a library function that can panic needs a `pre`: `Slice.index` asserts
`i < self.len()` inside its body today, and needs `pre i < self.len()` for a proved caller to discharge it.

### Termination

Every loop and every recursive cycle in proved code moves one way through the values of an unsigned integer: `decreases e`, or
`increases e`. An integer has finitely many values, so either ends without a bound. `to n` is not for termination: it says `e <= n`,
checked in the header of a loop (an `invariant`) or at each recursive call. Every function of a cycle is proved and measures the
same way. Tuples compared in order are not built. A `for` over a range needs nothing. A function or loop that is meant to run
forever is a loop with no way out (`for { }` with no `break` or `return`): it needs no measure, and nothing comes after it. A
function called from a clause may not be one, since a function that never returns can be given any `post`.

**Inferred from the condition** (built). A loop that says neither has its condition read, when it compares a variable the loop
writes with something it does not: in `while i < n`, the measure is that `i` goes up each time round, and `i <= n` is tried as an
`invariant`. `>`, `!=` and the turned-round forms are read too. The invariant is assumed only if it holds on entry and is found to
hold again at the end of the body; otherwise the function is proved again without it, so `while i < n { i += 2 }` proves and only
loses what `i <= n` would have told the code after it. A range `for` has its counter's lower and upper limit this way. Nothing
inferred is a run-time check.

### Generics, traits, closures

- A generic function is proved **per instance** at first. Proving it once from its bounds comes later.
- A trait method's contract belongs to the trait. An implementation may require less and promise more, never the other way; the compiler
  proves `trait.pre => impl.pre` and `impl.post => trait.post`.
- A call through a function value, `dyn` or a closure is rejected in proved code unless the callee is known after specialization. Contracts
  on function types come later.

### Concurrency

Proved code may not share mutable state with another thread. Values read from `Atomic`, `Mutex` or a channel are arbitrary. Spawning is
rejected at first.

## 6. Type invariants

`@invariant` states a fact about every value that code outside the type's own package can see. **Built** (phase 0).

- It is asserted where a value is constructed.
- A field it names is written only inside the package that declares the type, as `@private` reaches. A write from another package is `E375`.
- A function that writes such a field assumes nothing about that type.
- After a write the value may be broken, so two fields can change one after the other. The invariant is asserted before the value is used
  whole (passed, stored, returned, dropped) and, for a parameter the caller keeps, at every return. A value that is only read and then dies is
  never asserted.
- A write through a projection, a pointer, a global or a key path is asserted at once.
- Elsewhere it is assumed on reads.
- A term over the `.len()` of a view of zero-sized elements is neither asserted nor assumed: such a view holds no storage, and `Vec` counts
  more of them than its buffer is long.
- With safety checks off nothing is asserted, so **no invariant is assumed**: construction is unchecked too.

Once there is a verifier, "asserted" becomes "proved" in proved code, and an invariant may be assumed with safety checks off where every
writer is proved.

Not covered, and so trusted: writes through raw pointers (`@unsafe`), and structs held in an array that a key path reaches by index. Writes
through a key path or a `#insert`ed member name are asserted but not refused from another package.

## 7. Trust

Each of these is taken without proof. The build lists them (`--verify-report`), with places, so the size of the trusted base can be seen:

`assume`, `@trusted`, `@unsafe` blocks and functions, `extern`, `@compiler` declarations, `fn.ir` bodies and raw `#ir`, `@contract(...)`,
`@semantics(...)`, clauses on bodiless declarations, `newUnchecked`, and every function not proved that a proved one calls.

Proved code may call a function that has no contract. Its result and everything it may write are arbitrary values, and it is
listed as trusted not to panic.

The `post` of a function that is not proved is assumed by its proved callers (decided 2026-12-25): it is checked unless contracts are off, so a wrong
one stops the program before the result is used. The function is still listed as trusted not to panic. A declaration with no
body is different, as native code does not check its clauses: its `post` is taken on trust and reported.

In verified code, `@unsafe` needs `@trusted` around it: the verifier does not reason about raw pointers. An unsafe precondition that can be
written as a `pre` should be.

### Sources of assumption today

What the compiler takes as true without proof, and whether code with no `unsafe` can make it false. Probed 2026-12-24.

| source | safe code can make it false? |
|---|---|
| `@invariant` | no (section 6) |
| `builtin.integer.assume`, `newUnchecked` | no: both need `unsafe` |
| `.to(T)` where `T` is a `within` range (`NonZero` too) | no: checked in every build, `--safety off` included |
| a global passed by reference to a function that also uses it by name | no: `verify-ownership` refuses the call (`E378`), following calls, function values and trait objects, unless the bytes are provably apart (then no `noalias`) |
| `pre`, `post` | no: checked, unless the build asks for `contracts = .off`, which assumes nothing from them |
| `assume` | yes, by design: with safety checks off a false one is undefined behaviour |
| `unreachable` | yes, by design: the same |
| raw `#ir` with an assuming op | no: needs `unsafe` (`E294`), and an `fn.ir` holding one is `@unsafe` (`E377`) |
| `@semantics(pure)` | no: `verify-purity` refuses a body with an effect. The VM run does not check it |
| `@ensures`, `@semantics(check(...))` | no false result found |
| slice and reference parameters (`nonnull`, `align`, `noalias`), enum discriminants | rest on the ownership and type checks; only the global case above was found |

### The rule for assumptions

**Every assumption in a proved function is an obligation**, unless it is in the list above. That covers ranges, invariants and anything
added later. The verifier runs before any pass that uses an assumption.

### Calls from code that is not proved

A proved function's `pre` is a promise from its caller. A caller that is not proved has proved nothing, so that call keeps a run-time check of
`pre`, whatever the build's safety checks are, unless its contracts are off. A proved caller has proved it and skips the check. Today every call is checked, inside the
callee; skipping it needs two entries to the function, or the check placed at each call that is not proved.

### Paths that end

A path that cannot come back has nothing after it to prove: a `panic`, `exit`, `abort`, any call of type `never` (its
`llvm.unreachable` is marked `after_never`), and a loop with no way out. An `assert` is never one, whatever its condition, as a
build may leave it out and run on; `unreachable()` (`@compiler(unreachable)`) is a claim for the same reason, and is proved
never reached.

### Contradictions

`pre n > 0` with `pre n < 0` proves anything. The verifier checks that each function's `pre`s can all hold, and that each path to an `assume`
is still satisfiable after it; if not, it is an error.

## 8. Where it runs

`contracts` (`check`, the default, or `off`; `workspace.dk`) says whether clauses are checked as the program runs, apart from
`verify`, which says what is proved, and from the safety checks. Off, `pre` and `post` conditions are lowered behind a
constant tagged `contractCheck`, which `strip-checks` turns to `false` after the proofs, and each loop's `loopChecks` region
goes whole; `simplify-cfg` leaves such a guard standing until then. No range is taken from a clause either. A contract that
is not proved is then checked by nothing: a false one is not found.

1. Built: the front end lowers `pre` to `contract.requires` at the top of the function and `post` to `contract.ensures` before each return,
   each with its condition as an `i1` operand, computed by the ordinary ops before it. A loop's `invariant`s are
   `contract.requires` in an `scf.execute_region` marked `loopChecks`, first in the loop's header, so they are checks at run time
   too; `decreases` and `increases` are a marked `arith.cmpi` there, and `f$measure(params)` for a function. A proved
   function's loops are all lowered to jumps, so that each has a header.
2. Built for calls within a build, of integers and `bool`s: a function with a contract has it lowered again as functions of its
   own, `f$pre(params)` (the clauses, then the leading asserts) and `f$post(params, result)`, which `f` names (`contract_pre`,
   `contract_post`). At a call the verifier runs `f$pre`, proving every check in it, takes an arbitrary result, then runs
   `f$post` taking its `contract.ensures` as given and nothing else in it. Both are erased afterwards. A call that leads back to
   the function being proved has to bring its measure closer to the end, as a `post` says nothing of a call that never returns.
   An `inout` argument is anything after the call, but for what the `post` says of it, with `old` read from before. A declaration
   with no body has no functions to run: its `pre` ranges are proved and its `post` ranges assumed (`declared_pre`,
   `declared_post`). The modules of a `.dk` build are one IR module, so calls across them are no different. Not built: contracts
   in a `.dilm` for callers in another unit.
3. The `verify-contracts` pass runs on the lowered IR **with all checks on**, whatever the build's safety setting, after specialization and
   before optimization.
4. A lowering pass then turns the contract ops into asserts, assumes or nothing, as the build asks. A check is removed only if it was proved.
   Built: in a function it proved, `verify-contracts` inlines what it followed (operators and `@inline` functions) and deletes
   every `cf.assert`, `contract.ensures` and callee `contract.requires`. It keeps the function's own `pre` and its leading
   asserts, and leaves alone a function whose leading asserts the build strips. Claims such as `nsw` were proved too, so they
   lose their `debugCheck` tag and survive `strip-checks`.
5. Leading asserts count as a `pre`. The front end brackets them with `arith.constant` marks (`liftBegin`, `liftEnd`, and
   `liftUnchecked` where the build strips them). Inside the bracket the verifier assumes each assert that is not itself an
   overflow check; in a followed callee it proves them. `#[test]` functions are not proved at all.

The verifier proves the IR, so a front-end bug that lowers a program wrongly or leaves out a check is not caught.

### Solver

- Queries are SMT-LIB over bit-vectors, arrays and, later, quantifiers.
- The solver is the compiler's own, the one of the `smt` dialect (`smt_solver.rs`): no external tool is needed to build a
  program. The verifier asks it in SMT-LIB text, which `verify_contracts/smtlib.rs` reads. Its design, shared with the
  optimizer, is [prover.md](prover.md). Z3 is left as a check on it in the compiler's tests.
- It knows bit-vectors and Bools. Arrays and quantifiers, which later phases need, expand over small domains only, and multiply
  and divide on wide numbers are slow to bit-blast.
- Builds must be reproducible: a resource limit (not a wall-clock timeout; built), and a cache of answers. An entry holds
  which solver answered (a hash of its source) and the whole query, and answers only the very same one. `unknown` is kept
  too: the limit counts the solver's work, so asking again would only take as long and say the same. Functions are proved on
  all cores (built).

### Diagnostics

A failed obligation is reported at its source with the capture table the check already has, the clause it came from, and, for `sat`, a
counterexample in source names (`i = 4, xs.len() = 4`). "False" and "could not decide" are different errors. A construct the verifier does not
support is an error that names it; it is never skipped. Codes are assigned when built.

### What phase 1 proves (built)

`verify-contracts` runs on the lowered IR, before any optimization. A function is refused (`E380`) for any op outside: integer
and `bool` arithmetic, comparisons, casts, branches, loops, local variables, `inout` parameters, calls, the overflow intrinsics,
`cf.assert`, the contract clauses, and the data ops below. So enums, floats and strings cannot be computed with yet, only passed on.

**Data.** A struct or an array of at most 64 elements is its parts. A variable (a local, or what an `inout` or borrowed
parameter refers to) is the scalars and slice descriptors at its byte offsets. A slice is its length:

| Followed | Any value |
|---|---|
| struct fields, nested, read and written | what a slice holds: an element read back is not what was written |
| array elements at a constant index | an array element at an index computed at run time (writing one forgets the whole array) |
| a slice's length, `xs.len()`, subslices; every index and range is proved in bounds | a local array once it has been sliced |

A loop or a call forgets the variables it can write, the whole of each: what an inlined helper writes is read from its body, and a
callee known by its contract may write whatever it is lent but does not only borrow. An address is never kept in a variable or a
struct (`E380`). A proof
that fails is `E379` with a counterexample in parameter names, `pre`s that cannot all hold are `E381`, a solver that cannot be
used is `E382`. A measure that is no unsigned integer is `E384`.

`--verify-report` prints the functions a proof relies on without proving them: not to panic, and for a declaration with no body
its `post`. It does not yet list the other rows of the table in section 7.

A release build leaves overflow checks and asserts out. They are written into the IR all the same, tagged `debugCheck` or
`safetyCheck`, so the verifier always sees them, and `strip-checks` removes them after the proofs: a `cf.assert` with the
`nsw`/`nuw` claims that went with it, and an `assert` by turning its tagged guard to `false`, so its condition never runs.

## 9. Phases

Each phase ships only when what it does not support is rejected.

| Phase | Adds | Done when |
|---|---|---|
| 0. Close trust holes | section 6 for `@invariant`; a list of every place an assumption is made | built: the invariant part, the list (section 7) and the two holes it listed |
| 1. Straight-line proofs | `--verify`, `pre`/`post`, integers and `bool`, branches, checks; no loops | `clampIndex` proves; with `n - 1` changed to `n` it fails with a counterexample |
| 2. Calls and loops | contracts across calls and units, `invariant`, `decreases`, recursion | built but for contracts in a `.dilm`: a binary search on two indices proves overflow-free and terminating |
| 3. Data | structs, enums, `Slice`, `old`, `forall`, `exists`, type invariants as facts | `find` above proves. Built: structs, short arrays, slice lengths and bounds |
| 4. Abstraction | trait contracts, generic proofs from bounds, `@open` and proof-only functions, check removal | a small collection verifies against its contract |
| 5. Own solver | our solver in place of Z3 | it proves every accepted query of the recorded corpus, within the resource limit, and never says unsat where Z3 finds a model |
| Later | floats, concurrency, raw pointers, export of hard goals to Lean | not planned |

Front-end work (parsing, clause lowering, `@invariant` rules, `pre` in the standard library) is separate from the verifier pass and the solver
interface in `crates/dil`.

### Testing the verifier

- Every accepted test function is also run in the VM on random and edge inputs that satisfy `pre`, with all checks on. A panic is a soundness bug.
- Every accepted proof has a rejected twin with one broken line.
- Each source of assumption in section 7 has a test that tries to abuse it.

## 10. Decisions (2026-12-23)

| Question | Decision |
|---|---|
| Who may write the fields of an `@invariant`? | only the declaring package (section 6) |
| What is assumed about such a type with safety checks off? | the invariant, only if every writer is proved or keeps the check; with no verifier yet that is nothing (section 6) |
| May proved code call functions with no contract? | yes: results and writes are arbitrary, and the call is reported as trusted (section 7) |
| What does a caller know about a proved function? | its contract only; `@inline` opts into the body (2026-12-25) |
| Is the `post` of a function that is not proved assumed? | yes, it is checked at run time (unless contracts are off); a bodiless declaration's is trusted and reported (2026-12-25) |
| Overflow inside a clause | a proof error; clauses use machine arithmetic (section 4) |
| When do proofs run? | every build, cached (section 3) |
| How do users get the solver? | it is part of the compiler (2026-12-25); Z3 only checks it in the tests |
