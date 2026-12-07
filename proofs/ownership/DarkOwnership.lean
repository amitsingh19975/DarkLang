import DarkOwnership.Basic
import DarkOwnership.Place
import DarkOwnership.IR
import DarkOwnership.Semantics
import DarkOwnership.Checker
import DarkOwnership.Soundness
import DarkOwnership.Drops
import DarkOwnership.Calls
import DarkOwnership.Aggregates
import DarkOwnership.Loops
import DarkOwnership.ArraySlots
import DarkOwnership.LivenessDrops
import DarkOwnership.BackendHints

/-!
# Dark DIL Ownership System — Formal Soundness Proof in Lean 4

Root barrel module exporting all definitions and kernel-verified soundness theorems:
- `DarkOwnership.Basic` — Modes, kinds, access kinds, loan kinds, signatures
- `DarkOwnership.Place` — Symbolic offsets, strided windows, paths, places, `placesOverlap_sound`
- `DarkOwnership.IR` — Core ownership IR instructions
- `DarkOwnership.Semantics` — Dynamic reference operational semantics (`oracle.rs`)
- `DarkOwnership.Checker` — Static ownership verifier (`verify-ownership`) & dataflow lattice join
- `DarkOwnership.Soundness` — `staticNoConflict_sound`, `consistent_join_left`, `consistent_join_right`,
  `step_soundness`, `prog_soundness`, `return_soundness`, `func_soundness`
- `DarkOwnership.Drops` — `join_maybe_moved_not_surelyOwned`, `insert_drop_sound`, and verified examples
-/
