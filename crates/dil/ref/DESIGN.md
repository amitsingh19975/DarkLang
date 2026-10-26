# Passes, analyses, instrumentation

Scaffolds for the pass framework of the current IR (`Module`, `Context`, `OpId`), parked here like
`interp/`. They type-check against today's tree (the whole scaffold was copied into `src/`, built,
and removed again), every body that is yours to write is a `todo!()` with a note on what it needs.

## Where each file goes

| Here | Copy to | Also |
|---|---|---|
| `parser/pass/` | `crates/dil/src/parser/pass/` | `pub mod pass;` in `parser/mod.rs` |
| `parser/analysis/` | `crates/dil/src/parser/analysis/` | `pub mod analysis;` in `parser/mod.rs` |
| `instrument/` | `crates/dil/src/instrument/` | delete `src/instrument.rs` (the facade in `phases.rs` replaces it; `lib.rs` is unchanged) |

Tests go in `src/testing/pass.rs`, `src/testing/analysis.rs`, `src/testing/instrument.rs`
(register them in `testing/mod.rs`).

## Shape

```text
PassManager ─ Pipeline(target) ─ Step::Pass | Step::Nested(Pipeline)
     │             run(cx: PassCx, target: OpId)
     │                         │ analysis::<A>(op)        │ edit() -> Editor
     │                         ▼                          ▼
     │                  AnalysisManager  ◄── MutationLog (events, cursor) ◄── Editor
     └─ InstrumentManager ◄── events from the front end, pipelines, passes, analyses
```

## Decisions, and why

**Passes do not choose targets.** The pipeline does (`Module`, `Function`, `Named`, `Flagged`,
`Any`), so `dce` runs over functions in one pipeline and over a module in another. This is MLIR's
split and the old pass framework's.

**`Effect::{ReadOnly, Mutates}` is declared by the pass.** The IR arenas are one `Module`: two
threads cannot edit it, and `Module::fork`/`absorb_all` build *new* fragments, they do not edit
existing ops. So parallelism is limited to what is safe and still the largest part: verifiers and
checks, which are most of the pass time in a compiler, run per isolated target (`func.func`,
`ISOLATED_FROM_ABOVE`) on rayon. Each thread gets a `fork()` of the pass and a diagnostics buffer;
buffers flush in target order, so output is the same on one thread or sixteen. Mutating passes run
one target at a time. If a mutating pass is ever worth parallelising, the way is to give each
isolated function its own fragment (like the parallel converter) and absorb the results, not to
loosen `&mut Module`.

**Edits go through `Editor`, which writes the `MutationLog`.** The log is ordered events
(`ChangeSet` flags + the op whose subtree changed), not a cumulative set. The analysis manager keeps
a cursor and invalidates by the delta since it last looked, so a pass that updates the dominator
tree after splitting a block and installs it with `replace_analysis` is not undone by a later
unrelated edit. `PassCx::analysis` syncs first, so an analysis never describes IR the pass has
already changed. A pass that cannot use `Editor` says what it kept with `Pass::preserved()`.

**Analyses declare `INVALIDATED_BY: ChangeSet`.** Six domains (`STRUCTURE`, `CFG`, `SSA`, `TYPES`,
`SYMBOLS`, `EFFECTS`). An edit anywhere under op X marks X and its ancestors affected, so
subtree-scoped invalidation never keeps a stale result. Keys are `(OpId, TypeId)`; a manager lives
for one run of one module (arena ids mean nothing elsewhere). Dependency cycles between analyses
panic with their names: it is a bug in the analyses, not in the user's IR.

**Pay-per-use.** No timestamps, no event structs, no `Arc` clones when no instrumentation is
attached (`InstrumentManager::is_empty`); no affected-scope walk until an analysis is asked for.
This is the same rule the converter and lexer follow, and the measured reason the old session was
fast.

**One instrumentation interface for front end and passes.** Hooks implement `Instrumentation`
(`&self`, `Sync`) and override what they need. Built in: `TimingHook` (wall and cpu per row),
`StatisticsHook` (`cx.stat("folded", 1)`), `IrPrintHook` (`--print-ir-before/after[-all|-change]`),
`VerifyEachHook` (the verifier after every changing pass, names the pass that broke the IR),
`ChromeTraceHook` (one lane per worker thread: how you see that a parallel pass was parallel).
Today's `Instrument` (`--trace`) stays as a facade over the manager so `lex` and `parse_module`
need no change.

## Not in the scaffold (on purpose)

- **Pattern rewriting** (`rewrite/`: `RewritePattern`, greedy driver). Built on `Editor`; its own
  design. `Editor` has the primitive edits it will call.
- **`PassRegistry` and `Pipeline::parse`** (`--pass-pipeline="func(cse,dce)"`). Add when the CLI
  wants to name passes; `Pipeline::describe` is the text form it will read.
- **Verifier as a pass.** `VerifyPass` (dominance, SSA, branch args, labels) is the first client of
  `DominanceInfo`/`UseDefInfo`; the `check` hooks (`IrConverter::check`, `CheckCx`) are what it
  runs per dialect.

## Suggested order

1. `changes.rs` (`MutationLog`, `Editor` primitives) and `pass.rs`/`pipeline.rs`/`target.rs`: no
   logic to speak of.
2. `manager.rs` sequential path only: collect targets, run steps, skip erased targets, stop on
   failure. Test with a pass that counts ops.
3. `analysis/manager.rs` + `UseDefInfo`; then `PassCx::analysis`/`sync` and invalidation tests
   (replace survives an unrelated edit; an edit above an affected op drops it).
4. `diagnostics.rs` (span, else generated-IR snippet).
5. `instrument/manager.rs` + `TimingHook`, wire the CLI's `--trace` through the facade.
6. `DominanceInfo` over `adt::dom_tree`; `VerifyPass` on top; `VerifyEachHook`.
7. The parallel read-only path in `run_pipeline` (fork, buffers, ordered flush); then
   `ChromeTraceHook` to check it.

## Tests to write

- Pipeline order and nesting; a target erased by an earlier step is skipped; a failing pass stops
  the rest (and `keep_going` does not).
- Analysis computed once for repeated queries; recomputed after an invalidating edit; kept after an
  unrelated one; `replace_analysis` survives a later unrelated edit; a cycle panics with both names.
- Same diagnostics, same order, with 1 and 8 threads.
- With no hooks, `InstrumentManager::phase` is `body()` (check by counting allocations or by a
  hook-less run being within noise of the old path).
- `IrPrintHook` output for a pass that changes nothing and one that does.
