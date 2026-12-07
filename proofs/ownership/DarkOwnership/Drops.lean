import DarkOwnership.Soundness

/-!
# Dark DIL Ownership System — Automatic Drop Insertion (`insert-drops`) & Verified Examples

1. Formalizes `crates/dil/src/parser/passes/ownership/drops.rs`:
   - `surelyOwned σ v`: `v` is live AND definitely not moved (`σ.kinds v = some .owned ∧ σ.live v = true ∧ σ.moved v = false`).
   - `join_maybe_moved_not_surelyOwned`: proves why `insert-drops` rejects conditional moves
     (preventing double-free on partially-moved branches).
   - `insert_drop_sound`: proves inserting `Instr.dealloc v` for any `canInsertDrop σ v`
     passes static checking, executes with zero UB, preserves `Consistent`, frees `v`'s dynamic
     buffer, and clears `σ'.live v = false` without disturbing other live owners.
2. Machine-checked concrete examples exercising strided windows (even/odd parity, adjacent slices,
   negative strides) and a full end-to-end verified `alloc → disjoint mutable borrows → write → endLoan → dealloc → return` program.
-/

namespace DarkOwnership

/-! ### `insert-drops` Soundness (`drops.rs`) -/

/-- The `drops.rs` surely-owned predicate: `v` is a live `.owned` handle that has not been moved
along any reaching control-flow path. -/
def surelyOwned (σ : StaticState) (v : ValId) : Prop :=
  σ.kinds v = some .owned ∧ σ.live v = true ∧ σ.moved v = false

/-- Complete precondition under which `insert-drops` may legally insert `memref.dealloc v`. -/
def canInsertDrop (σ : StaticState) (v : ValId) : Prop :=
  surelyOwned σ v ∧
  σ.slotFull (σ.rootOf v) = false ∧
  staticNoConflict σ.activeLoans v ⟨σ.rootOf v, σ.pathOf v⟩ .free = true

/-- Static state resulting from inserting `Instr.dealloc v`. -/
def afterDrop (σ : StaticState) (v : ValId) : StaticState :=
  { σ with
    moved := setFn σ.moved v true
    live  := setFn σ.live v false }

/-- **Theorem (Conditional-Move Protection)**:
If `v` was moved on either branch before a control-flow join (`s₁.moved v = true ∨ s₂.moved v = true`),
then `surelyOwned (s₁.join s₂) v` is **false**, so `insert-drops` will never emit an unsafe
unconditional `dealloc` that could double-free `v`. -/
theorem join_maybe_moved_not_surelyOwned {s₁ s₂ : StaticState} {v : ValId}
    (hm : s₁.moved v = true ∨ s₂.moved v = true) :
    ¬ surelyOwned (s₁.join s₂) v := by
  intro ⟨_, _, hnm⟩
  simp only [StaticState.join] at hnm
  cases h1 : (s₁.kinds v).isSome <;> cases h2 : (s₂.kinds v).isSome <;> simp [h1, h2] at hnm
  rcases hm with hm1 | hm2
  · rw [hm1] at hnm; simp at hnm
  · rw [hm2] at hnm; simp at hnm

/-- **Theorem (`insert-drops` Soundness)**:
Whenever `canInsertDrop σ v` holds and `Consistent σ δ`:
1. `CheckInstr σ (.dealloc v) (afterDrop σ v)` holds (the inserted drop passes `verify-ownership`).
2. `SafeInstr ρ δ (.dealloc v)` holds for every runtime base valuation `ρ` (never double-frees,
   never frees stack/non-owned/non-empty-slot memory, never conflicts with live borrows).
3. There exists a dynamic post-state `δ'` with `Step δ (.dealloc v) δ'` such that:
   - `Consistent (afterDrop σ v) δ'`,
   - `v`'s dynamic buffer `b` transitions to `status = .freed`,
   - `v` is removed from the live set (`(afterDrop σ v).live v = false`),
   - every other value `w ≠ v` keeps its exact `live` status. -/
theorem insert_drop_sound {σ δ v} (hdrop : canInsertDrop σ v) (hcons : Consistent σ δ) :
    CheckInstr σ (.dealloc v) (afterDrop σ v) ∧
    (∀ ρ, SafeInstr ρ δ (.dealloc v)) ∧
    (∃ δ' b db,
      Step δ (.dealloc v) δ' ∧
      Consistent (afterDrop σ v) δ' ∧
      δ.heap b = some db ∧
      δ'.heap b = some { db with status := .freed } ∧
      (afterDrop σ v).live v = false ∧
      (∀ w, w ≠ v → (afterDrop σ v).live w = σ.live w)) := by
  rcases hdrop with ⟨⟨hk, _, hnm⟩, hempty, hnc⟩
  have hchk : CheckInstr σ (.dealloc v) (afterDrop σ v) :=
    CheckInstr.dealloc hk hnm hempty hnc
  rcases step_soundness hchk hcons with ⟨hsafe, ⟨δ', hstep⟩, hpres⟩
  refine ⟨hchk, hsafe, ?_⟩
  cases hstep with
  | @dealloc _ b path reg db henv hdb =>
    refine ⟨_, b, db, Step.dealloc henv hdb, hpres _ (Step.dealloc henv hdb), hdb, by simp,
      by simp [afterDrop], fun w hw => by simp [afterDrop, hw]⟩

/-! ### Initial State & Concrete Verified Examples -/

/-- Empty initial static verifier state (for a 0-argument function). -/
def emptyStatic : StaticState where
  kinds          := fun _ => none
  rootOf         := fun v => v
  pathOf         := fun _ => []
  regionOf       := fun _ => none
  isLocal        := fun _ => false
  moved          := fun _ => false
  live           := fun _ => false
  uninit         := fun _ => false
  slotFull       := fun _ => false
  slotMaybeEmpty := fun _ => true
  activeLoans    := []

/-- Empty initial dynamic machine state. -/
def emptyDyn : DynState where
  heap        := fun _ => none
  env         := fun _ => none
  nextBuf     := 0
  activeLoans := []

/-- The empty initial static and dynamic states are consistent. -/
theorem empty_consistent : Consistent emptyStatic emptyDyn := by
  refine ⟨fun _ => none, ?_⟩
  constructor <;> simp [emptyStatic, emptyDyn]

/-- Example 1: Even vs odd strided windows on the same symbolic base `b0` are disjoint for all `ρ`. -/
def evenWindow (b0 : BaseId) : Segment :=
  .window [{ offset := some ⟨some b0, 0⟩, size := some 10, stride := some 2 }]

def oddWindow (b0 : BaseId) : Segment :=
  .window [{ offset := some ⟨some b0, 1⟩, size := some 10, stride := some 2 }]

theorem even_odd_windows_disjoint (b0 : BaseId) :
    placesOverlap ⟨0, [evenWindow b0]⟩ ⟨0, [oddWindow b0]⟩ = false := by
  unfold placesOverlap pathsOverlap segOverlap windowsDisjoint dimDisjoint dimBounds
    evenWindow oddWindow
  simp

theorem even_odd_concrete_disjoint (b0 : BaseId) (ρ : BaseId → Int) (loc : ConcreteLoc) :
    ¬ (Place.covers ρ ⟨0, [evenWindow b0]⟩ loc ∧ Place.covers ρ ⟨0, [oddWindow b0]⟩ loc) :=
  placesOverlap_sound (even_odd_windows_disjoint b0) ρ loc

/-- Example 2: Adjacent symbolic slices `[b0 + 0 .. b0 + 4)` vs `[b0 + 4 .. b0 + 8)` are disjoint. -/
def leftHalf (b0 : BaseId) : Segment :=
  .window [{ offset := some ⟨some b0, 0⟩, size := some 4, stride := some 1 }]

def rightHalf (b0 : BaseId) : Segment :=
  .window [{ offset := some ⟨some b0, 4⟩, size := some 4, stride := some 1 }]

theorem adjacent_slices_disjoint (b0 : BaseId) :
    placesOverlap ⟨0, [leftHalf b0]⟩ ⟨0, [rightHalf b0]⟩ = false := by
  unfold placesOverlap pathsOverlap segOverlap windowsDisjoint dimDisjoint dimBounds
    leftHalf rightHalf
  simp [Int.min_def, Int.max_def]

/-- Example 3: Negative-stride window `[b0 + 3, b0 + 2, b0 + 1, b0 + 0]` is disjoint from
`[b0 + 4, b0 + 5, b0 + 6, b0 + 7]`. -/
def reverseLeft (b0 : BaseId) : Segment :=
  .window [{ offset := some ⟨some b0, 3⟩, size := some 4, stride := some (-1) }]

theorem reverse_stride_disjoint (b0 : BaseId) :
    placesOverlap ⟨0, [reverseLeft b0]⟩ ⟨0, [rightHalf b0]⟩ = false := by
  unfold placesOverlap pathsOverlap segOverlap windowsDisjoint dimDisjoint dimBounds
    reverseLeft rightHalf
  simp [Int.min_def, Int.max_def]

/-- Example 4 (End-to-End Verified DIL Program):
Allocates buffer `%0`, simultaneously borrows disjoint even (`%1`) and odd (`%2`) mutable strided
windows of `%0`, mutates BOTH windows concurrently, ends both loans, drops `%0`, and returns `[]`.
Kernel-verified completely memory-safe (`SafeExec` + `SafeReturn`) via `func_soundness`. -/
def evenOddSplitProg (b0 : BaseId) : List Instr :=
  [ .alloc 0
  , .lend 1 0 [evenWindow b0] .exclusive
  , .lend 2 0 [oddWindow b0] .exclusive
  , .write 1 []
  , .write 2 []
  , .endLoan 1
  , .endLoan 2
  , .dealloc 0 ]

theorem evenOddSplitProg_sound (b0 : BaseId) :
    (∀ ρ, SafeExec ρ emptyDyn (evenOddSplitProg b0)) ∧
    (∀ δf, Steps emptyDyn (evenOddSplitProg b0) δf → SafeReturn ⟨[], []⟩ [] δf) := by
  have hodd_even : placesOverlap ⟨0, [oddWindow b0]⟩ ⟨0, [evenWindow b0]⟩ = false := by
    unfold placesOverlap pathsOverlap segOverlap windowsDisjoint dimDisjoint dimBounds
      evenWindow oddWindow
    simp
  let σ1 : StaticState :=
    { kinds := updateMap emptyStatic.kinds 0 (some .owned)
      rootOf := setFn emptyStatic.rootOf 0 0
      pathOf := setFn emptyStatic.pathOf 0 []
      regionOf := setFn emptyStatic.regionOf 0 none
      isLocal := setFn emptyStatic.isLocal 0 true
      moved := setFn emptyStatic.moved 0 false
      live := setFn emptyStatic.live 0 true
      uninit := setFn emptyStatic.uninit 0 false
      slotFull := setFn emptyStatic.slotFull 0 false
      slotMaybeEmpty := setFn emptyStatic.slotMaybeEmpty 0 true
      activeLoans := emptyStatic.activeLoans }
  let σ2 : StaticState :=
    { σ1 with
      kinds := updateMap σ1.kinds 1 (some .exclusive)
      rootOf := setFn σ1.rootOf 1 (σ1.rootOf 0)
      pathOf := setFn σ1.pathOf 1 (σ1.pathOf 0 ++ [evenWindow b0])
      regionOf := setFn σ1.regionOf 1 (σ1.regionOf 0)
      isLocal := setFn σ1.isLocal 1 (σ1.isLocal 0)
      moved := setFn σ1.moved 1 false
      live := setFn σ1.live 1 false
      activeLoans := { holder := 1, root := σ1.rootOf 0, path := σ1.pathOf 0 ++ [evenWindow b0], kind := .exclusive } :: σ1.activeLoans }
  let σ3 : StaticState :=
    { σ2 with
      kinds := updateMap σ2.kinds 2 (some .exclusive)
      rootOf := setFn σ2.rootOf 2 (σ2.rootOf 0)
      pathOf := setFn σ2.pathOf 2 (σ2.pathOf 0 ++ [oddWindow b0])
      regionOf := setFn σ2.regionOf 2 (σ2.regionOf 0)
      isLocal := setFn σ2.isLocal 2 (σ2.isLocal 0)
      moved := setFn σ2.moved 2 false
      live := setFn σ2.live 2 false
      activeLoans := { holder := 2, root := σ2.rootOf 0, path := σ2.pathOf 0 ++ [oddWindow b0], kind := .exclusive } :: σ2.activeLoans }
  let σ4 : StaticState :=
    { σ3 with
      moved := setFn σ3.moved 1 true
      activeLoans := σ3.activeLoans.filter (fun l => l.holder != 1) }
  let σ5 : StaticState :=
    { σ4 with
      moved := setFn σ4.moved 2 true
      activeLoans := σ4.activeLoans.filter (fun l => l.holder != 2) }
  let σ6 : StaticState := afterDrop σ5 0
  have h1 : CheckInstr emptyStatic (.alloc 0) σ1 := CheckInstr.alloc rfl
  have h2 : CheckInstr σ1 (.lend 1 0 [evenWindow b0] .exclusive) σ2 :=
    CheckInstr.lend (k := .owned)
      (by simp [σ1, emptyStatic, updateMap])
      (by simp [σ1, updateMap])
      (by simp [σ1, setFn])
      (by simp [σ1, setFn])
      (fun _ => rfl)
      (by simp [σ1, emptyStatic, staticNoConflict])
  have h3 : CheckInstr σ2 (.lend 2 0 [oddWindow b0] .exclusive) σ3 :=
    CheckInstr.lend (k := .owned)
      (by simp [σ2, σ1, emptyStatic, updateMap])
      (by simp [σ2, σ1, updateMap])
      (by simp [σ2, σ1, setFn])
      (by simp [σ2, σ1, setFn])
      (fun _ => rfl)
      (by simp [σ2, σ1, emptyStatic, staticNoConflict, setFn, even_odd_windows_disjoint])
  have h4 : CheckInstr σ3 (.write 1 []) σ3 :=
    CheckInstr.write (k := .exclusive)
      (by simp [σ3, σ2, updateMap])
      (by simp [σ3, σ2, setFn])
      rfl
      (by simp [σ3, σ2, σ1, emptyStatic, staticNoConflict, setFn, hodd_even])
  have h5 : CheckInstr σ3 (.write 2 []) σ3 :=
    CheckInstr.write (k := .exclusive)
      (by simp [σ3, updateMap])
      (by simp [σ3, setFn])
      rfl
      (by simp [σ3, σ2, σ1, emptyStatic, staticNoConflict, setFn, even_odd_windows_disjoint])
  have h6 : CheckInstr σ3 (.endLoan 1) σ4 :=
    CheckInstr.endLoan (k := .exclusive) (by simp [σ3, σ2, updateMap]) (Or.inr rfl)
  have h7 : CheckInstr σ4 (.endLoan 2) σ5 :=
    CheckInstr.endLoan (k := .exclusive) (by simp [σ4, σ3, updateMap]) (Or.inr rfl)
  have h8 : CheckInstr σ5 (.dealloc 0) σ6 :=
    CheckInstr.dealloc
      (by simp [σ5, σ4, σ3, σ2, σ1, updateMap])
      (by simp [σ5, σ4, σ3, σ2, σ1, setFn])
      (by simp [σ5, σ4, σ3, σ2, σ1, setFn])
      (by simp [σ5, σ4, σ3, σ2, σ1, emptyStatic, staticNoConflict])
  have hprog : CheckProg emptyStatic (evenOddSplitProg b0) σ6 :=
    CheckProg.cons h1 <|
    CheckProg.cons h2 <|
    CheckProg.cons h3 <|
    CheckProg.cons h4 <|
    CheckProg.cons h5 <|
    CheckProg.cons h6 <|
    CheckProg.cons h7 <|
    CheckProg.cons h8 <|
    CheckProg.nil
  have hret : CheckReturn ⟨[], []⟩ [] σ6 := by
    constructor
    · intro v hv
      simp only [σ6, afterDrop, σ5, σ4, σ3, σ2, σ1, emptyStatic, updateMap] at hv
      split at hv
      · simp at hv
      · split at hv
        · simp at hv
        · split at hv <;> simp at hv
    · intro v hv
      simp only [σ6, afterDrop, σ5, σ4, σ3, σ2, σ1, emptyStatic, setFn] at hv
      split at hv
      · simp at hv
      · split at hv
        · simp at hv
        · split at hv <;> simp at hv
    · intro k _ hk2; simp at hk2
  exact func_soundness empty_consistent hprog hret

end DarkOwnership
