# Dark DIL Ownership System — Lean 4 Formalization & Soundness Proof

Kernel-verified Lean 4 (`v4.36.0`) formalization and mathematical soundness proof of Dark's DIL ownership verifier (`verify-ownership`), automatic drop inserter (`insert-drops`), and backend hint lowering (`strip-ownership`), proved against the dynamic reference semantics (`crates/dil/src/testing/oracle.rs`).

**Zero external dependencies, zero `sorry`s, zero custom axioms.**

## Module Map

| Lean Module | Rust Counterpart (`crates/dil/src/`) | Contents & Key Theorems |
|---|---|---|
| `DarkOwnership/Basic.lean` | `parser/passes/ownership/modes.rs` | `Mode`, `Kind`, `AccessKind`, `LoanKind`, `LoanKind.forbids`, `Sig` |
| `DarkOwnership/Place.lean` | `parser/passes/ownership/places.rs` | Symbolic offsets `Off`, strided windows `Dim`, `Segment`, `Path`, `Place`; **`dimDisjoint_sound`**, **`windowsDisjoint_sound`**, **`dimHas_sound`**, **`windowHas_sound`**, **`segOverlap_sound`**, **`pathsOverlap_sound`**, **`placesOverlap_sound`** |
| `DarkOwnership/IR.lean` | `doc/ownership-design.md` | Core ownership IR (`alloc`, `alloca`, `moveVal`, `lend`, `endLoan`, `read`, `write`, `initOut`, `storeOwn`, `loadOwn`, `dealloc`, `leak`, `branch`) |
| `DarkOwnership/Semantics.lean` | `testing/oracle.rs` | Concrete heap & loan semantics (`DynState`, `DynNoConflict`, `SafeInstr`, `Step`, `Steps`, `SafeReturn`) |
| `DarkOwnership/Checker.lean` | `parser/passes/ownership/{state,loans,checks}.rs` | `StaticState`, `StaticState.join`, `staticNoConflict`, `CheckInstr`, `BranchCompat`, `CheckProg`, `CheckReturn` |
| `DarkOwnership/Soundness.lean` | End-to-end soundness | Simulation invariant `Consistent`, **`staticNoConflict_sound`**, **`consistent_join_left`**, **`consistent_join_right`**, **`step_soundness`**, **`prog_soundness`**, **`return_soundness`**, **`func_soundness`** |
| `DarkOwnership/Drops.lean` | `parser/passes/ownership/drops.rs` | **`join_maybe_moved_not_surelyOwned`**, **`insert_drop_sound`**, plus verified strided-window & end-to-end program examples (`evenOddSplitProg_sound`) |
| `DarkOwnership/Calls.lean` | `parser/passes/ownership/env.rs` (`call_regions`, `AliasInCall`) | **`call_safety`**, **`callee_entry_contracts`**, **`simpleCall_soundness`** (pairwise argument non-aliasing `E166`/`noalias`, `region`/`holds` contracts `E183`, interprocedural entry consistency, post-call preservation) |
| `DarkOwnership/Aggregates.lean` | `parser/passes/ownership/{env,leaves}.rs` (`struct.*`) | **`distinct_field_extracts_disjoint`**, **`structMake_sound`**, **`structExtractOwn_sound`**, **`structInsert_sound`**, **`structUnpack_sound`**, **`structEscape_sound`** (per-field partial moves `E163`, `settle`, overwrite protection `E175`, aggregate non-aliasing `E182`, local/stack escape `E173`/`E177`) |
| `DarkOwnership/Loops.lean` | `parser/passes/ownership/env.rs` (`run_cfg`, `region_op`) | **`consistent_mono`**, **`join_le_left`**, **`join_le_right`**, **`loop_soundness`**, **`loop_iteration_safe`**, **`cfg_soundness`**, **`cfg_return_soundness`** (arbitrary loop iteration counts `n : Nat`, general CFG traces with back-edges) |
| `DarkOwnership/ArraySlots.lean` | `parser/passes/ownership/env.rs` (`materialize`, `store_effects`, `load_effects`) | **`arrStoreConst_sound`**, **`arrStoreDyn_sound`**, **`arrLoadConst_sound`**, **`arrLoadDyn_sound`**, **`arrDealloc_sound`**, **`viewOutlives_sound`** (array slots, `[*]` summary, dynamic double-free protection, `E175`/`E179`/`E180`/`E181`) |
| `DarkOwnership/LivenessDrops.lean` | `parser/passes/ownership/{loans,drops}.rs` | **`liveAfter_of_future_use`**, **`no_use_after_last_use`**, **`liveLoansAt_catches_future_use`**, **`liveAfter_backward_continuous`**, **`edgeSplit_drop_sound`** (backward last-use loan inference & CFG edge-splitting drop insertion) |
| `DarkOwnership/BackendHints.lean` | `parser/passes/ownership/strip.rs` → `crates/mlir/src/orc.rs` | **`noalias_hint_sound`**, **`readonly_step_sound`**, **`writeonly_hint_sound`**, **`nocapture_hint_sound`** (exact necessary & sufficient preconditions for LLVM `noalias`, `readonly`, `writeonly`, `captures(none)`) |

## Build & Verify

```bash
cd proofs/ownership
lake build
```

To audit all theorem axioms directly via the Lean kernel:

```bash
cd proofs/ownership
lake env lean --stdin <<'EOF'
import DarkOwnership
#print axioms DarkOwnership.placesOverlap_sound
#print axioms DarkOwnership.step_soundness
#print axioms DarkOwnership.prog_soundness
#print axioms DarkOwnership.return_soundness
#print axioms DarkOwnership.func_soundness
#print axioms DarkOwnership.insert_drop_sound
EOF
```
