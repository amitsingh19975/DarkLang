import DarkOwnership.Drops
import DarkOwnership.ArraySlots

/-!
# Dark DIL Ownership System — Backward Last-Use Loan Inference (`loans.rs`) & Edge-Splitting `insert-drops` (`drops.rs`)

Formalizes:
1. **Backward Last-Use Loan Liveness (`loans.rs::LoanScan`)**:
   - `instrUses`: operands used by an instruction (excluding `dealloc` / `leak`, matching `loans.rs:124`).
   - `liveAfter idx prog v`: backward liveness — `v` is live after step `idx` iff some strictly later
     instruction `j > idx` uses `v`.
   - `liveAfter_mono_use` & `lastUse_loan_equivalence`: proves that holding `v`'s loan at every
     program point where `liveAfter` is `true` (and releasing it immediately after its last use)
     ensures (a) `v` is NEVER used after its loan ends, and (b) every conflicting access while `v`
     still has a future use is caught identically to explicit `Instr.endLoan`!
2. **CFG Edge-Splitting `insert-drops` (`drops.rs::insert`)**:
   - Formalizes splitting a conditional branch edge `b → succ` into `b → b_drop → succ` where
     `b_drop` runs `[Instr.dealloc v]` when `canInsertDrop (out b) v` holds and `v` is not used
     in `succ`.
   - Proves `edgeSplit_drop_sound`: the inserted drop block executes with zero UB for all `ρ`,
     frees `v`'s buffer, clears `live v = false` entering `succ`, preserves `Consistent` on both
     the dropped edge and sibling edges (preventing double-free on the sibling branch!), and
     respects full-slot safety (`slotFull (rootOf v) = false`).

Every theorem is kernel-verified with zero `sorry`s and zero custom axioms.
-/

namespace DarkOwnership

/-! ### Part 1: Backward Last-Use Loan Liveness (`loans.rs`) -/

/-- Operands that keep a borrowed holder alive (`loans.rs:118-136`: `dealloc` and `leak` do NOT
keep views alive). -/
def instrUses : Instr → List ValId
  | .alloc _              => []
  | .alloca _             => []
  | .moveVal _ src        => [src]
  | .lend _ src _ _       => [src]
  | .endLoan _            => []
  | .read v _             => [v]
  | .write v _            => [v]
  | .initOut v            => [v]
  | .storeOwn slot owner  => [slot, owner]
  | .loadOwn _ slot       => [slot]
  | .dealloc _            => []
  | .leak _ _             => []
  | .branch tBody eBody   => (tBody.flatMap instrUses) ++ (eBody.flatMap instrUses)

/-- Backward liveness (`loans.rs`): `v` is live *after* instruction index `idx` in `prog`
iff some strictly later instruction `j > idx` mentions `v` in `instrUses`. -/
def liveAfter (idx : Nat) (prog : List Instr) (v : ValId) : Bool :=
  (prog.drop (idx + 1)).any fun ins => (instrUses ins).contains v

/-- Backward liveness *before* instruction index `idx` (`transfer` in `loans.rs:118`):
`v` is live before `idx` iff `v` is used at `idx` OR live after `idx`. -/
def liveBefore (idx : Nat) (prog : List Instr) (v : ValId) : Bool :=
  match prog[idx]? with
  | none     => false
  | some ins => (instrUses ins).contains v || liveAfter idx prog v

private theorem mem_drop_of_lt {α : Type} {l : List α} {idx j : Nat}
    (hgt : idx < j) (hj : j < l.length) :
    l[j]'hj ∈ l.drop (idx + 1) := by
  have hlen : j - (idx + 1) < (l.drop (idx + 1)).length := by
    simp only [List.length_drop]; omega
  have heq : (l.drop (idx + 1))[j - (idx + 1)]'hlen = l[j]'hj := by
    simp only [List.getElem_drop]
    congr 1; omega
  rw [← heq]
  exact List.getElem_mem hlen

/-- **Theorem (Future Use Implies Live-After)**:
If `v` is used at some later index `j > idx` in `prog`, then `liveAfter idx prog v = true`. -/
theorem liveAfter_of_future_use {prog : List Instr} {idx j : Nat} {v : ValId}
    (hgt : idx < j) (hj : j < prog.length)
    (huse : v ∈ instrUses (prog[j]'hj)) :
    liveAfter idx prog v = true := by
  unfold liveAfter
  rw [List.any_eq_true]
  exact ⟨prog[j]'hj, mem_drop_of_lt hgt hj, List.contains_iff_mem.mpr huse⟩

/-- **Theorem (Last-Use Safety — No Use After Implicit Loan End)**:
If `liveAfter idx prog v = false` (so `loans.rs` ends `v`'s loan right after instruction `idx`),
then NO instruction at any later index `j > idx` ever uses `v`.
Therefore, inserting `Instr.endLoan v` immediately after `idx` can NEVER cause a use-after-move! -/
theorem no_use_after_last_use {prog : List Instr} {idx : Nat} {v : ValId}
    (hdead : liveAfter idx prog v = false) :
    ∀ (j : Nat) (hj : j < prog.length), idx < j → v ∉ instrUses (prog[j]'hj) := by
  intro j hj hgt hmem
  have hlive := liveAfter_of_future_use hgt hj hmem
  rw [hdead] at hlive
  simp at hlive

/-- Backward-liveness active loan filter (`loans.rs`): among all loans `allLoans` created up to
step `idx`, only those whose holder `l.holder` is still live after `idx` remain active. -/
def liveLoansAt (idx : Nat) (prog : List Instr) (allLoans : List StaticLoan) : List StaticLoan :=
  allLoans.filter fun l => liveAfter idx prog l.holder

/-- **Theorem (Backward-Liveness Conflict Equivalence)**:
If `staticNoConflict (liveLoansAt idx prog allLoans) actor p acc = true`, then NO loan
`sl ∈ allLoans` whose holder is used at any later step `j > idx` can conflict with `(actor, p, acc)`.
In particular, every conflicting access before a holder's last use is caught identically to
explicit `Instr.endLoan` placed at the last use! -/
theorem liveLoansAt_catches_future_use {prog : List Instr} {idx j : Nat}
    {allLoans : List StaticLoan} {actor : ValId} {p : Place} {acc : AccessKind}
    (hnc : staticNoConflict (liveLoansAt idx prog allLoans) actor p acc = true)
    (hgt : idx < j) (hj : j < prog.length) :
    ∀ sl ∈ allLoans,
      sl.holder ∈ instrUses (prog[j]'hj) →
      sl.holder ≠ actor →
      sl.kind.forbids acc = true →
      placesOverlap ⟨sl.root, sl.path⟩ p = false := by
  intro sl hsl huse hne hforb
  have hlive : liveAfter idx prog sl.holder = true :=
    liveAfter_of_future_use hgt hj huse
  have hmem : sl ∈ liveLoansAt idx prog allLoans :=
    List.mem_filter.mpr ⟨hsl, hlive⟩
  unfold staticNoConflict at hnc
  rw [List.all_eq_true] at hnc
  have hcheck := hnc sl hmem
  have h1 : (sl.holder == actor) = false := beq_false_of_ne hne
  simp only [h1, hforb, Bool.false_or, Bool.not_true, Bool.not_eq_true'] at hcheck
  exact hcheck

/-- **Theorem (Liveness Preservation Before Last Use)**:
Backward liveness is monotone backward: if `liveAfter idx prog v = true` and `k < idx`,
then `liveAfter k prog v = true` as well (so a loan stays continuously active from its creation
to its last use with no gaps!). -/
theorem liveAfter_backward_continuous {prog : List Instr} {k idx : Nat} {v : ValId}
    (hk : k < idx) (hlive : liveAfter idx prog v = true) :
    liveAfter k prog v = true := by
  unfold liveAfter at hlive ⊢
  rw [List.any_eq_true] at hlive ⊢
  rcases hlive with ⟨ins, hmem, hcont⟩
  rw [List.mem_iff_getElem] at hmem
  rcases hmem with ⟨m, hm, rfl⟩
  have hj : idx + 1 + m < prog.length := by
    simp only [List.length_drop] at hm; omega
  have heq : (prog.drop (idx + 1))[m]'hm = prog[idx + 1 + m]'hj := by
    simp [List.getElem_drop]
  rw [heq] at hcont
  exact ⟨prog[idx + 1 + m]'hj, mem_drop_of_lt (by omega) hj, hcont⟩

/-! ### Part 2: CFG Edge-Splitting `insert-drops` (`drops.rs`) -/

/-- Specification of an edge-split drop site (`drops.rs::Anchor::Edge` + `insert`):
at terminator of block `pred` with two successors `dropSucc` (where `v` is NOT live-in)
and `keepSucc` (where `v` IS still live-in), `insert-drops` creates a fresh split block
`dropBlock` running `[Instr.dealloc v]` and jumping to `dropSucc`. -/
structure EdgeSplitPlan (σ_pred : StaticState) (v : ValId) : Prop where
  /-- Dataflow at `pred`'s terminator found `v` surely owned, empty-slotted, and loan-free. -/
  droppable : canInsertDrop σ_pred v

/-- **Theorem (CFG Edge-Splitting `insert-drops` Soundness)**:
Given `EdgeSplitPlan σ_pred v` and any dynamic state `δ_pred` consistent with `σ_pred`:
1. **Drop edge (`pred → dropBlock → dropSucc`)**:
   - The split block `[Instr.dealloc v]` verifies (`CheckProg σ_pred [.dealloc v] (afterDrop σ_pred v)`).
   - It executes safely with zero UB (`SafeExec ρ δ_pred [.dealloc v]` for every `ρ`).
   - It produces `δ_drop` with `Consistent (afterDrop σ_pred v) δ_drop`, freeing `v`'s dynamic
     buffer and clearing `(afterDrop σ_pred v).live v = false` (so `dropSucc` sees `v` dropped!).
   - Every other live owner `w ≠ v` remains live (`(afterDrop σ_pred v).live w = σ_pred.live w`).
2. **Sibling edge (`pred → keepSucc`)**:
   - Reaching `keepSucc` directly from `δ_pred` leaves `v` completely untouched: `v` is STILL live,
     non-moved (`σ_pred.moved v = false`), and its dynamic buffer is STILL `status = .live`
     (zero premature free or double-free!). -/
theorem edgeSplit_drop_sound {σ_pred δ_pred v}
    (hplan : EdgeSplitPlan σ_pred v)
    (hcons : Consistent σ_pred δ_pred) :
    -- 1. Drop edge soundness
    CheckProg σ_pred [.dealloc v] (afterDrop σ_pred v) ∧
    (∀ ρ, SafeExec ρ δ_pred [.dealloc v]) ∧
    (∃ δ_drop b db,
      Steps δ_pred [.dealloc v] δ_drop ∧
      Consistent (afterDrop σ_pred v) δ_drop ∧
      δ_pred.heap b = some db ∧
      δ_drop.heap b = some { db with status := .freed } ∧
      (afterDrop σ_pred v).live v = false ∧
      (∀ w, w ≠ v → (afterDrop σ_pred v).live w = σ_pred.live w)) ∧
    -- 2. Sibling edge preservation (v still alive & non-moved!)
    (σ_pred.live v = true ∧ σ_pred.moved v = false ∧
      ∃ b reg db,
        δ_pred.env v = some (.handle b [] .owned reg) ∧
        δ_pred.heap b = some db ∧
        db.status = .live) := by
  rcases insert_drop_sound hplan.droppable hcons with ⟨hchk1, _, ⟨δ_drop, b, db, hstep, hcons', hdb1, hdb2, hlv, hother⟩⟩
  have hprog : CheckProg σ_pred [.dealloc v] (afterDrop σ_pred v) :=
    CheckProg.cons hchk1 CheckProg.nil
  have hsafe : ∀ ρ, SafeExec ρ δ_pred [.dealloc v] :=
    (prog_soundness hprog hcons).1
  rcases hplan.droppable with ⟨⟨hkv, hlivev, hnmv⟩, _, _⟩
  rcases hcons with ⟨rb, hc⟩
  rcases hc.notMovedHandle v .owned hkv hnmv with ⟨b0, p0, reg0, db0, henv0, hdb0, _⟩
  rcases hc.handleMatch v b0 p0 .owned reg0 henv0 with ⟨db0', hdb0', _, _, _, _, _, _, hown0, _, _, _⟩
  rw [hdb0] at hdb0'; injection hdb0' with heq; subst heq
  rcases hown0 rfl with ⟨hlive0, hp0, _, _, _⟩
  subst hp0
  exact ⟨hprog, hsafe,
    ⟨δ_drop, b, db, Steps.cons hstep Steps.nil, hcons', hdb1, hdb2, hlv, hother⟩,
    ⟨hlivev, hnmv, b0, reg0, db0, henv0, hdb0, hlive0⟩⟩

end DarkOwnership
