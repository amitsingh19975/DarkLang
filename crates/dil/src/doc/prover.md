# The prover (design; O1 and M0 to M3 built)

One engine inside the compiler answers one question: **is this condition true every time control gets here?** `verify-contracts` asks it
to accept or refuse a program ([verification.md](verification.md)); the optimizer asks it to delete run-time checks. No external tool is
needed to build a program: not Z3, not Lean.

## 1. Goals and non-goals

- A user installs the compiler and nothing else.
- A fact is found once and used twice: it proves a contract and removes a check.
- Ordinary programs, with nothing to prove, get faster.
- Every integer width the language has (`iN`) is proved, not only the machine's.
- A wrong "proved" is treated as a miscompilation: it can delete a check that guards memory.

Not goals: hand-written proofs, tactics, or a language for stating arbitrary mathematics. A condition the engine cannot decide stays a
run-time check, or in a proved function is an error the user answers with an `invariant`, a lemma or a narrower type.

## 2. What exists

| Piece | State |
|---|---|
| `verify-contracts` | walks the lowered IR and writes SMT-LIB text: bit-vectors and Bools only, no arrays or quantifiers yet |
| `smt` dialect solver (`dialects/tables/smt_solver.rs`, `smt_sat.rs`) | hash-consed terms, bit-blasting, a CDCL SAT solver with budgets and models; asked by the verifier and used to fold `smt.solver` ops |
| `simplify`, `const-fold`, `egraph` (experimental) | rewrites; no facts that depend on the path taken |
| `strip-checks`, the verifier's check removal | delete checks by build setting, or after a whole function is proved |

`licm` also drops some bounds checks of counted loops, but no build runs it. `check-elim` (step O1, section 7) is the first pass to
keep ranges and path conditions.

## 3. The question and its answers

```
prove(goal, facts) -> Proved | Refuted(values) | Unknown
```

`goal` and `facts` are terms over bit-vectors and Bools (later arrays and quantifiers). `facts` are what holds where the question is asked.

| Answer | Meaning | Verifier | Optimizer |
|---|---|---|---|
| `Proved` | true for all values allowed by `facts` | the obligation is met | the check may go |
| `Refuted` | values satisfying `facts` make `goal` false | error with the values | the check stays |
| `Unknown` | not decided within the budget, or unsupported | error | the check stays |

Only `Proved` changes what a program does. A layer that cannot prove something says `Unknown`; only an exact procedure says `Refuted`.

## 4. Layers

A goal goes down the layers until one decides it. Each is cheaper than the next.

| Layer | Method | Decides | Used by |
|---|---|---|---|
| 0. Rewrites | constant folding, algebraic simplification of terms | `x == x`, `x & 0 == 0` | both |
| 1. Facts | per value: interval (signed and unsigned), known bits, equalities; narrowed by the branch taken | `i < 4`, `x / 2 <= x`, most overflow checks | both, every build |
| 2. Differences | a graph of `x - y <= c` between values and lengths | `i < xs.len()` in a loop, `i + 1 <= n` | verifier; optimizer in release builds |
| 3. Bits | bit-blasting and SAT (`smt_solver.rs`) | any bit-vector goal within the budget, with a counterexample | verifier |
| 4. Data | arrays, and quantifiers instantiated at the indices the goal mentions | "the output is sorted" | verifier, phase 3 and later |

Layers 1 and 2 live in `parser/analysis`, over SSA values and block arguments, so a pass can ask about a value without building a query.
Layers 3 and 4 work on terms. The verifier builds them in a `Store` directly; the SMT-LIB text stays as the key of the proof cache and for
the test oracle (section 7).

### Use by the optimizer

A new pass, `check-elim`, visits each check in dominance order and asks layers 1 and 2 (and 0). It never bit-blasts: compile time of
ordinary code must not depend on a search. `--stats` counts checks seen and removed.

## 5. Soundness rules

1. **Facts come from what runs.** A branch condition on its own side; a check that stays, or that was itself proved, after it; a value's
   definition; a parameter's type.
2. **A stripped check gives nothing.** In a build that leaves a check out, its condition is not a fact, even though the IR still holds it
   for the verifier.
3. **No circles.** Check B is removed because of facts from before it, in dominance order. A fact from a removed check is one those earlier
   facts already imply.
4. **Trusted is not proved.** An unchecked `post` of a declaration with no body, `assume`, `nsw`/`nuw` claims nobody proved and raw `#ir`
   give the optimizer nothing. The verifier may rely on them and reports it, as now.
5. **Machine arithmetic.** Layers 1 and 2 treat `+`, `-`, `*` as wrapping. A relation such as `a + 1 > a` is used only once no overflow is
   shown. This holds at any width; multiply and divide on very wide values stay slow to bit-blast, as their clauses grow with the
   square of the width.
6. **Memory.** A fact about a loaded value ends at a write or call that may reach it. Ownership modes say which may (as in
   `verify_contracts/memory.rs`). Nothing is known about memory another thread can write, or behind a raw pointer.
7. **Loops.** A fact at a loop header holds on entry and after every way round. Ranges are iterated to a fixed point, widening to the type's
   limits, before any of them is used.
8. **Determinism.** Budgets count steps and conflicts, never time. The same program gives the same answers on every machine.

## 6. Trusting the engine

- **Trap mode.** A flag keeps every check the engine would delete and turns its failure into a distinct panic, "the prover was wrong here".
  The whole test suite and the stdlib run this way.
- **Twins.** Every accepted test has a rejected twin with one broken line, as for the verifier today.
- **Oracle.** While the engine is young, tests ask Z3 the same questions; a disagreement fails the test. Z3 is a developer's test
  dependency only: the compiler never runs it.
- **Fuzzing.** Random small terms at small widths, checked by trying every input.
- **Proof logs.** For layer 3, the SAT solver writes each learned clause and a small separate checker replays them (LRUP). A cached proof
  stores that it was checked. This does not cover the translation from terms to clauses, which the fuzzer and the oracle cover.

## 7. Moving off Z3

Gaps the solver had before M2, seen in its code:

| Gap | Why it matters |
|---|---|
| returns a verdict, no model | every `E379` shows a counterexample |
| no overflow predicates (`bvsaddo`, `bvumulo`, ...) | every checked operation asks one; add them as terms or widen by one bit (double for `mul`) |
| one fixed conflict budget | the verifier needs its own, and a clear "gave up" |
| starts again for each question | a function asks many questions over one growing script |
| bit-blasts everything | 64-bit multiply and divide are costly: needs word-level rewrites and only the facts connected to the goal |
| quantifiers expand small domains only | layer 4 |
| constants wider than 128 bits are `unknown` (held as `u128`) | terms need constants of any width; bit-blasting already takes any width |

Its speed against Z3 has not been measured.

| Step | Work | Done when |
|---|---|---|
| M0. Corpus | record every query of the verify tests and the stdlib with Z3's answer | the corpus replays |
| M1. Shadow | a backend interface in the verifier; ours answers beside Z3 | answers and times are reported per query |
| M2. Gaps | models, overflow predicates, budgets, slicing to connected facts, word-level rewrites | no disagreement; every corpus goal Z3 proves, ours proves within budget |
| M3. Default | ours answers; Z3 only in tests | the compiler runs with no `z3` installed; `DARK_Z3` is gone from it |
| M4. Proof logs | the clause log and its checker | every accepted proof from layer 3 is checked |

The optimizer's track is separate and can start at once, as it never used Z3:

| Step | Work | Done when |
|---|---|---|
| O1. Ranges | layer 1 and `check-elim`, with trap mode | the suite passes in trap mode; checks removed and run time are measured |
| O2. Differences | layer 2 | the bounds check in `for i in 0..xs.len() { xs[i] }` goes without a contract |
| O3. Shared | the verifier asks layers 1 and 2 before the solver | the share of goals they decide is measured |

### O1 as built

`check-elim` (`passes/check_elim.rs`, ranges in `analysis/ranges.rs`) is **off by default**: `--check-elim` turns it on,
`--check-elim=trap` or `DARK_CHECK_ELIM=trap` is trap mode. The front end only records the request on the module
(`Module::check_elim`). The backend pipelines hold the pass (`check-elim-asked`) after `ownership`, because it inlines the
`@inline` library helpers that hold the checks, and ownership is checked on the code as written. `strip-checks` has run by
then, so a check a build leaves out is no fact.

It differs from the design above:

- A loop is walked once, with all it writes arbitrary at its header: nothing is iterated or widened. So a lower bound that only
  induction shows (`i >= start` of a `while`) is not known.
- Relations between values (`i < n`) are followed as chains, up to 8 steps: a little of layer 2.
- A slice length has no upper limit, so adding up over a slice keeps its overflow check.

Measured on 2026-12-25, a test build of the compiler (not a release one), one machine:

- The whole suite passes in trap mode and no claimed check failed.
- A hot `while` loop over a slice: 2.41 s to 1.32 s in a default build, no change with `--release` (1.77 s), where LLVM removes
  the same checks itself.
- Compile time of 300 small functions: 25.1 s to 12.8 s. Of two very long functions: 6.0 s to 6.9 s.

Not done: a `workspace.dk` setting, and deciding whether it is on by default. The passes after it run on the inlined code;
running it after them would avoid that, but it would have to understand the lowered form.

### The solver behind `check-elim`

A check the ranges leave is asked of the solver (`passes/check_elim/terms.rs`): can the code be reached and the check fail? Only
"no" deletes the check, so every way of giving up is safe, and nothing is reported for a check that stays.

- A term is what a value number computes; anything else (a load, a call, a loop's value) is a free variable. Ranges are not put
  into terms, as they can hold on one path only.
- What a path is reached by is a term too: branch conditions, joins as `ite`, loop bounds.
- One solver session per function (`Session` in `smt_solver.rs`): a term is encoded once and each question is asked by
  assumption, so what was learnt for one serves the next.
- Before the search, 16 concrete inputs are tried (`smt_eval.rs`). One that reaches the check and fails it answers "can fail"
  without a search. It settled half the questions of an 800-check function.
- Multiplying or dividing more than 16 bits is left out of questions, and a search gives up after 500 conflicts or 120,000
  clauses looked at.
- Functions are walked in parallel. One very long function is still walked by one thread.

Measured on 2026-12-25 on one machine of 36 GB:

| program | checks | removed | of those by the solver |
|---|---|---|---|
| a CLI test program | 133 | 33 | 4 |
| `examples/gpu/linalg_gpu.dk` | 1188 | 528 | 8 |
| `examples/gpu/bench_kernels.dk` | 634 | 245 | 5 |
| `examples/cli/forge.dk` | 423 | 146 | 3 |
| `examples/gpu/tensor_nd.dk` | 535 | 53 | 5 |

- The number of panic calls in the native `--release` output of nine programs did not change with the solver: LLVM removes the
  same simple checks. The gain is for the VM and for what LLVM cannot see.
- One function with 800 checks is the worst case found: 10 s without the solver, 13 to 14 s with it.

Generated programs (many small functions, one kind of body repeated: a test of scale, not of real code), a release compiler
running them on the VM:

| lines | without | with `--check-elim` |
|---|---|---|
| 9,646 | 0.8 s | 0.7 s |
| 48,206 | 2.1 s | 3.3 s |
| 96,406 | 3.9 s | 6.4 s |
| 241,006 | 9.9 s, 2 GB | 17 s, 3 GB |
| 506,106 | 22 s, 4 GB | 37 s, 5 GB |
| 1,000,156 | 47 s, 7 GB | 81 s, 10 GB |

A million lines did not finish with the pass at first: the system killed it near 19 GB. The pass was not holding the memory: the
VM kept, for each function, a table of its blocks as long as from its lowest block id to its highest, and inlined blocks get the
last ids of the module. Ids that lie far apart are now looked up (`SlotMap` in `vm/code.rs`), as values' already were.

### M0 as built

`passes/verify_contracts/corpus.smt2` holds 352 queries of the `verify` tests with Z3 4.16.0's answers (251 `unsat`, 100 `sat`,
1 `unknown`), and `corpus.rs` replays it. `DARK_QUERY_LOG=<folder>` records a new one. The stdlib has no function with a contract
to prove yet, so none come from it.

The queries are bit-vectors of 8 to 64 bits and Bools, with no arrays or quantifiers. Beyond the plain operations they use the
overflow predicates (`bvusubo`, `bvuaddo`, `bvsaddo`, `bvumulo`, `bvsmulo`, `bvsdivo`), which our solver lacks (M2).

### M1 as built

`verify_contracts/smtlib.rs` reads the SMT-LIB the verifier writes into the solver's terms, writing the overflow predicates out on
wider numbers, and `corpus.rs` sets our answers beside Z3's. Test code only: the verifier itself still asks Z3 alone, so the backend
interface of the table comes with M3.

Measured on 2026-12-25, a release build, one machine:

| | Z3 4.16.0 (over a pipe) | ours |
|---|---|---|
| Same answer | | all 351 queries Z3 decided, none contradicted |
| Median query | 0.74 ms | 0.06 ms (faster on about nine in ten) |
| All 351 together | 1.0 s | 5.8 s |
| The one Z3 gives up on | 6.3 s | 98.7 s, also gives up |

Eleven queries over 10 ms make up nearly all of ours; the
worst takes 3.1 s (Z3: 0.12 s). The one neither decides is a square that is never 3 modulo 7, on 32 bits. So M2 is about the hard
tail: word-level rewrites of multiply and remainder, and a budget that bounds the time of giving up (300,000 conflicts is far too
many on a large formula). Models are still missing.

### M2 as built

On the corpus our solver now decides every query Z3 does, none differently, and every model it gives satisfies the query (Z3 is
asked). Same machine and build as M1:

| | Z3 4.16.0 | ours at M1 | ours now |
|---|---|---|---|
| The 351 queries Z3 decides | 1.0 s | 5.8 s | 0.9 s |
| The one neither decides | 6.1 s | 98.7 s | 1.7 s |

What did it, all in the `smt` dialect's solver, so `smt.solver` ops gain too:

- A gate asked for twice is one gate, so a sum and the overflow check of that sum share their adder.
- A quotient or remainder by a power of two only moves bits (the slow queries were halvings), and a product makes rows for the
  operand with fewer known bits.
- Learnt clauses are dropped from time to time, the ones spanning most decision levels first.
- A search gives up after 100,000,000 clauses looked at, besides its 300,000 conflicts.
- `Store::solve` returns the values of the terms asked for.

Left of the row above: overflow predicates are still written out by the reader and are not terms, and facts not connected to the
goal are not cut away (the corpus has none worth it). The verifier still asks Z3 and nothing else.

### M3 as built

The verifier asks our solver and nothing else: no `z3` is needed, and `DARK_Z3` means nothing to the compiler. Z3 is left in the
tests (`corpus.rs`), where installed. A cached proof is keyed by a hash of the solver's source, so a fixed solver forgets what
the broken one said. Terms are encoded parts first, so a long chain of them does not run a thread out of stack.

This makes the solver part of what is trusted: a wrong `unsat` accepts a wrong program and deletes its checks. What stands
against it is the corpus, the small-width tests and the twins of the `verify` tests; proof logs (M4) are not built.

### O3 as built

Before any circuit, `verify_contracts/facts.rs` asks the ranges and relations of `check-elim` (layers 0 and 1) whether the facts
refute the goal. It only ever answers `unsat`. It decides 131 of the corpus's 352 queries (37%); the rest go to the solver. It adds
two rules of its own: what a join of two branches is reached by, `(x and c) or (x and not c)`, is `x`; and a number that fits a
width is itself after being cut to it and widened again, which is how an overflow is asked about.

The divider circuit is also told what every division obeys (`r <= a`, and for a divisor that is not zero `q <= a` and `r < b`).
On 64 bits a search does not find these: without them `a / b <= a` ran out of budget, where Z3 proves it.

**Order: O1, then M0 to M3.** O1 helps every program now and builds the facts that make layer 3's questions smaller.

### Fuzzing

`verify_contracts/fuzz.rs` makes queries from a seed, random ones and filled-in laws of arithmetic, and compares our answer with
Z3's. The test run asks 400 small ones; `DARK_FUZZ=<count>` asks many at widths up to 128.

The first 3000 found 2 wrong answers and 182 gaps (Z3 decided, ours gave up):

- **Wrong:** the facts layer (O3) kept a term it does not reason about (`=>`, a sign extension, more than 128 bits) as a value of
  no width, which the ranges read as the number 0. A false goal could be "proved". A value of no width is now known to be nothing.
- **Polynomials** (`smt_poly.rs`): two sides are compared as polynomials modulo `2^width` before any circuit, which decides
  commutativity, associativity, distributivity and the identity of quotient and remainder.
- **Told to the circuits:** a product that cannot wrap is no smaller than a factor; dividing by more than 1 shrinks a number that
  is not 0; quotients are ordered as their dividends and against their divisors; `(a / b) * b` is `a - a % b`; `(a * b) / b` is
  `a` where the product does not wrap.

The same seeds then gave 22 gaps and no wrong answer, before the last two identities.

## 8. Open questions

| Question | Proposal |
|---|---|
| Bundle Z3 until M3 ([verification.md](verification.md) decided to)? | no: the goal is to drop it, so do not build the packaging |
| May `check-elim` delete checks in debug builds? | yes, a proved check cannot fail; trap mode is for testing the engine |
| May trusted facts ever delete a check? | no (rule 4) |
| Run layer 2 on code nothing proves? | release builds only, if O2 shows its compile time is small |
| A goal the engine cannot decide in proved code | an error, as now; an explicit run-time-check escape can be discussed once M3 shows how often it happens |
