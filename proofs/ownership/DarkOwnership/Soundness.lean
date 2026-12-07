import DarkOwnership.Checker

/-!
# Dark DIL Ownership System — Main Soundness Proof

Proves that every program accepted by Dark's static ownership verifier (`CheckProg` + `CheckReturn`)
executes with **complete memory safety** under the dynamic operational semantics (`Step`/`Steps`):
- No use-after-move (`E163`)
- No use-after-free or double-free (`E163`, `E164`)
- No freeing non-owned, stack (`alloca`), or non-empty-slot buffers (`E164`, `E172`, `E180`)
- No writing through read-only borrows (`E165`)
- No aliasing-XOR-mutability conflicts at any concrete address under any symbolic base valuation `ρ` (`E166`)
- No reading uninitialized `{out}` buffers or returning uninitialized `{out}` parameters (`E167`)
- No overwriting full owned slots or loading from empty slots (`E167`, `E169`)
- No leaked owned buffers at function return (`E169`)
- No escaping views into local heap/stack buffers or undeclared caller regions (`E173`, `E178`)

Every theorem is kernel-verified with zero `sorry`s and zero custom axioms.
-/

namespace DarkOwnership

/-! ### Map update lemmas -/

@[simp] theorem updateMap_self {α β : Type} [DecidableEq α] (m : α → Option β) (k : α) (v : Option β) :
    updateMap m k v k = v := by
  simp [updateMap]

@[simp] theorem updateMap_ne {α β : Type} [DecidableEq α] (m : α → Option β) {k x : α}
    (v : Option β) (h : x ≠ k) : updateMap m k v x = m x := by
  simp [updateMap, h]

@[simp] theorem setFn_self {α : Type} (f : ValId → α) (k : ValId) (v : α) :
    setFn f k v k = v := by
  simp [setFn]

@[simp] theorem setFn_ne {α : Type} (f : ValId → α) {k x : ValId} (v : α) (h : x ≠ k) :
    setFn f k v x = f x := by
  simp [setFn, h]

/-! ### Simulation Invariant (`Consistent`) -/

/-- Simulation relation between a static verifier state `σ` and a dynamic machine state `δ`,
witnessed by an injective map `rootBuf` from static place roots to dynamic buffer IDs. -/
structure ConsistentWith (rootBuf : ValId → Option BufId) (σ : StaticState) (δ : DynState) : Prop where
  /-- Every allocated buffer ID in `δ.heap` is strictly below `δ.nextBuf`. -/
  heapBound : ∀ b db, δ.heap b = some db → b < δ.nextBuf
  /-- Every buffer ID referenced by `rootBuf` is strictly below `δ.nextBuf`. -/
  rootBufBound : ∀ r b, rootBuf r = some b → b < δ.nextBuf
  /-- Distinct static roots never alias the same dynamic buffer. -/
  rootBufInj : ∀ r₁ r₂ b, rootBuf r₁ = some b → rootBuf r₂ = some b → r₁ = r₂
  /-- Fresh SSA names (`σ.kinds v = none`) are unbound dynamically and unmapped in `rootBuf`. -/
  freshEnv : ∀ v, σ.kinds v = none → δ.env v = none
  freshRoot : ∀ v, σ.kinds v = none → rootBuf v = none
  /-- Every statically defined, non-moved SSA value is a live handle in `δ.env`. -/
  notMovedHandle : ∀ v k, σ.kinds v = some k → σ.moved v = false →
    ∃ b path reg db,
      δ.env v = some (.handle b path k reg) ∧
      δ.heap b = some db ∧
      db.status ≠ .freed
  /-- Every handle in `δ.env` faithfully agrees with static metadata, `rootBuf`, and dataflow bits. -/
  handleMatch : ∀ v b path k reg,
    δ.env v = some (.handle b path k reg) →
    ∃ db,
      δ.heap b = some db ∧
      db.status ≠ .freed ∧
      σ.kinds v = some k ∧
      rootBuf (σ.rootOf v) = some b ∧
      σ.pathOf v = path ∧
      σ.regionOf v = reg ∧
      (db.origin.isLocal = true → db.status ≠ .leaked → σ.isLocal v = true) ∧
      (k = .owned → db.status = .live ∧ path = [] ∧ db.origin ≠ .stackLocal ∧
                    db.initialized = true ∧ σ.live v = true) ∧
      (db.initialized = false → σ.uninit (σ.rootOf v) = true) ∧
      (db.slot ≠ .empty → σ.slotFull (σ.rootOf v) = true) ∧
      (db.slot = .empty → σ.slotMaybeEmpty (σ.rootOf v) = true)
  /-- Every uninitialized `{out}` buffer has a static `.out` handle whose root has `uninit = true`. -/
  outUninitTracked : ∀ b db,
    δ.heap b = some db → db.origin = .callerOut → db.initialized = false →
    ∃ w, σ.kinds w = some .out ∧ rootBuf (σ.rootOf w) = some b ∧ σ.uninit (σ.rootOf w) = true
  /-- Every active dynamic loan is conservatively over-approximated by an active static loan. -/
  loansTracked : ∀ dl ∈ δ.activeLoans,
    ∃ sl ∈ σ.activeLoans,
      sl.holder = dl.holder ∧
      rootBuf sl.root = some dl.buf ∧
      sl.path = dl.path ∧
      sl.kind = dl.kind
  /-- Every active dynamic loan's holder has static kind `.borrowed` or `.exclusive` (never `.owned`). -/
  loanHolderKind : ∀ dl ∈ δ.activeLoans,
    σ.kinds dl.holder = some (match dl.kind with | .shared => .borrowed | .exclusive => .exclusive)
  /-- Ownership uniqueness: at most one live `.owned` handle in `δ.env` points to any buffer `b`. -/
  uniqueOwner : ∀ v₁ v₂ b p₁ p₂ r₁ r₂,
    δ.env v₁ = some (.handle b p₁ .owned r₁) →
    δ.env v₂ = some (.handle b p₂ .owned r₂) →
    v₁ = v₂
  /-- Borrow protection: any other handle `w ≠ v` aliasing an `.owned` handle's buffer `b`
      is backed by an active loan in `δ.activeLoans`. -/
  nonOwnerProtected : ∀ v w b pv pw kw rv rw,
    δ.env v = some (.handle b pv .owned rv) →
    δ.env w = some (.handle b pw kw rw) →
    w ≠ v →
    ∃ dl ∈ δ.activeLoans, dl.holder = w ∧ dl.buf = b ∧ dl.path = pw
  /-- Owned-slot discipline: any buffer `bo` stored inside a non-freed buffer's slot is live,
      non-stack, initialized, empty-slotted, unreferenced by any live handle or `rootBuf`,
      and stored in at most one slot. -/
  slotOwnedBuf : ∀ bs dbs bo,
    δ.heap bs = some dbs → dbs.status ≠ .freed → dbs.slot = .full bo →
    ∃ dbo,
      δ.heap bo = some dbo ∧
      dbo.status = .live ∧
      dbo.origin ≠ .stackLocal ∧
      dbo.initialized = true ∧
      dbo.slot = .empty ∧
      (∀ v p k r, δ.env v = some (.handle bo p k r) → False) ∧
      (∀ r, rootBuf r = some bo → False) ∧
      (∀ bs' dbs', δ.heap bs' = some dbs' → dbs'.status ≠ .freed → dbs'.slot = .full bo → bs' = bs)

/-- Existential simulation invariant: `σ` soundly abstracts `δ`. -/
def Consistent (σ : StaticState) (δ : DynState) : Prop :=
  ∃ rootBuf, ConsistentWith rootBuf σ δ

/-! ### Core Aliasing & Loan Soundness Lemmas -/

/-- **Theorem (`staticNoConflict` Soundness)**:
If `staticNoConflict` succeeds on `(actor, ⟨r, path⟩, acc)` and `rootBuf r = some b`,
then `DynNoConflict ρ` holds for **every** runtime base valuation `ρ : BaseId → Int`. -/
theorem staticNoConflict_sound {rootBuf σ δ} (hc : ConsistentWith rootBuf σ δ)
    {actor r : ValId} {b : BufId} {path : Path} {acc : AccessKind}
    (hrb : rootBuf r = some b)
    (hnc : staticNoConflict σ.activeLoans actor ⟨r, path⟩ acc = true) :
    ∀ ρ, DynNoConflict ρ δ.activeLoans actor b path acc := by
  intro ρ dl hdl hne hbuf hforb cp ⟨hcov1, hcov2⟩
  rcases hc.loansTracked dl hdl with ⟨sl, hsl, hholder, hslrb, hslpath, hslkind⟩
  unfold staticNoConflict at hnc
  rw [List.all_eq_true] at hnc
  have hcheck := hnc sl hsl
  have h1 : (sl.holder == actor) = false := beq_false_of_ne (by rw [hholder]; exact hne)
  have h2 : sl.kind.forbids acc = true := by rw [hslkind]; exact hforb
  simp only [h1, h2, Bool.false_or, Bool.not_true, Bool.not_eq_true'] at hcheck
  have hreq : sl.root = r := hc.rootBufInj sl.root r b (by rw [hslrb, hbuf]) hrb
  have hdisj := placesOverlap_sound hcheck ρ ⟨r, cp⟩
  apply hdisj
  constructor
  · exact ⟨hreq, by rw [hslpath]; exact hcov1⟩
  · exact ⟨rfl, hcov2⟩

/-- No active loan can exist on a buffer owned by `v` once `staticNoConflict` succeeds for `.move` or `.free`. -/
private theorem no_active_loan_on_owned {rootBuf σ δ} (hc : ConsistentWith rootBuf σ δ)
    {v : ValId} {b : BufId} {reg : Option RegionName} {acc : AccessKind}
    (henv : δ.env v = some (.handle b [] .owned reg))
    (hacc : acc = .move ∨ acc = .free)
    (hnc : staticNoConflict σ.activeLoans v ⟨σ.rootOf v, σ.pathOf v⟩ acc = true) :
    ∀ dl ∈ δ.activeLoans, dl.buf ≠ b := by
  intro dl hdl hbuf
  rcases hc.handleMatch v b [] .owned reg henv with
    ⟨_, _, _, hkv, hrbv, hpathv, _, _, _, _, _, _⟩
  have hholder_ne : dl.holder ≠ v := by
    intro heq
    have hdk := hc.loanHolderKind dl hdl
    rw [heq, hkv] at hdk
    cases hkind : dl.kind <;> rw [hkind] at hdk <;> simp at hdk
  rcases hc.loansTracked dl hdl with ⟨sl, hsl, hholder, hslrb, _, hslkind⟩
  unfold staticNoConflict at hnc
  rw [List.all_eq_true] at hnc
  have hcheck := hnc sl hsl
  have h1 : (sl.holder == v) = false := beq_false_of_ne (by rw [hholder]; exact hholder_ne)
  have h2 : sl.kind.forbids acc = true := by
    rw [hslkind]
    rcases hacc with rfl | rfl <;> cases dl.kind <;> rfl
  have hreq : sl.root = σ.rootOf v := hc.rootBufInj sl.root (σ.rootOf v) b (by rw [hslrb, hbuf]) hrbv
  have hov : placesOverlap ⟨sl.root, sl.path⟩ ⟨σ.rootOf v, σ.pathOf v⟩ = true := by
    unfold placesOverlap
    rw [hreq, hpathv]
    cases sl.path <;> simp [pathsOverlap]
  simp [h1, h2, hov] at hcheck

/-- No other handle `w ≠ v` in `δ.env` can point to `b` when `v` owns `b` and `staticNoConflict`
succeeds for `.move` or `.free`. -/
private theorem no_other_handle_on_owned {rootBuf σ δ} (hc : ConsistentWith rootBuf σ δ)
    {v : ValId} {b : BufId} {reg : Option RegionName} {acc : AccessKind}
    (henv : δ.env v = some (.handle b [] .owned reg))
    (hacc : acc = .move ∨ acc = .free)
    (hnc : staticNoConflict σ.activeLoans v ⟨σ.rootOf v, σ.pathOf v⟩ acc = true) :
    ∀ w pw kw rw, δ.env w = some (.handle b pw kw rw) → w = v := by
  intro w pw kw rw hw
  by_cases hne : w = v
  · exact hne
  · rcases hc.nonOwnerProtected v w b [] pw kw reg rw henv hw hne with ⟨dl, hdl, _, hbuf, _⟩
    exact False.elim (no_active_loan_on_owned hc henv hacc hnc dl hdl hbuf)

/-! ### Lattice Join Soundness (`StaticState.join`) -/

/-- **Theorem (Left Join Soundness)**:
If `δ` is consistent with the `then`-branch static state `s₁`, it remains consistent with
`s₁.join s₂` whenever `BranchCompat s₁ s₂` holds. -/
theorem consistent_join_left {rootBuf s₁ s₂ δ}
    (hc : ConsistentWith rootBuf s₁ δ) :
    ConsistentWith rootBuf (s₁.join s₂) δ where
  heapBound := hc.heapBound
  rootBufBound := hc.rootBufBound
  rootBufInj := hc.rootBufInj
  freshEnv := by
    intro v h
    simp only [StaticState.join] at h
    cases h1 : s₁.kinds v with
    | none => exact hc.freshEnv v h1
    | some k => simp [h1] at h
  freshRoot := by
    intro v h
    simp only [StaticState.join] at h
    cases h1 : s₁.kinds v with
    | none => exact hc.freshRoot v h1
    | some k => simp [h1] at h
  notMovedHandle := by
    intro v k hk hnm
    simp only [StaticState.join] at hk hnm
    cases h1 : s₁.kinds v with
    | none => simp [h1] at hnm
    | some k1 =>
      cases h2 : s₂.kinds v with
      | none => simp [h1, h2] at hnm
      | some k2 =>
        simp only [h1, h2, Option.isSome_some, Bool.and_self, ↓reduceIte, Bool.or_eq_false_iff] at hnm
        simp only [h1] at hk
        injection hk with hk_eq
        subst hk_eq
        exact hc.notMovedHandle v k1 h1 hnm.1
  handleMatch := by
    intro v b path k reg henv
    rcases hc.handleMatch v b path k reg henv with
      ⟨db, hdb, halive, hk1, hrb, hp, hreg, hloc, hown, huninit, hfull, hempty⟩
    refine ⟨db, hdb, halive, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · simp [StaticState.join, hk1]
    · simp [StaticState.join, hk1, hrb]
    · simp [StaticState.join, hk1, hp]
    · simp [StaticState.join, hk1, hreg]
    · intro hl hnl; simp [StaticState.join, hloc hl hnl]
    · intro hko
      rcases hown hko with ⟨hlive, hpe, hns, hinit, hlv⟩
      exact ⟨hlive, hpe, hns, hinit, by simp [StaticState.join, hlv]⟩
    · intro hu; simp [StaticState.join, hk1, huninit hu]
    · intro hf; simp [StaticState.join, hk1, hfull hf]
    · intro he; simp [StaticState.join, hk1, hempty he]
  outUninitTracked := by
    intro b db hdb horig hinit
    rcases hc.outUninitTracked b db hdb horig hinit with ⟨w, hkw, hrbw, huw⟩
    exact ⟨w, by simp [StaticState.join, hkw], by simp [StaticState.join, hkw, hrbw],
      by simp [StaticState.join, hkw, huw]⟩
  loansTracked := by
    intro dl hdl
    rcases hc.loansTracked dl hdl with ⟨sl, hsl, h1, h2, h3, h4⟩
    exact ⟨sl, List.mem_append_left _ hsl, h1, h2, h3, h4⟩
  loanHolderKind := by
    intro dl hdl
    have hk := hc.loanHolderKind dl hdl
    simp [StaticState.join, hk]
  uniqueOwner := hc.uniqueOwner
  nonOwnerProtected := hc.nonOwnerProtected
  slotOwnedBuf := hc.slotOwnedBuf

/-- **Theorem (Right Join Soundness)**:
If `δ` is consistent with the `else`-branch static state `s₂`, it remains consistent with
`s₁.join s₂` whenever `BranchCompat s₁ s₂` holds. -/
theorem consistent_join_right {rootBuf s₁ s₂ δ}
    (hc : ConsistentWith rootBuf s₂ δ) (hcompat : BranchCompat s₁ s₂) :
    ConsistentWith rootBuf (s₁.join s₂) δ where
  heapBound := hc.heapBound
  rootBufBound := hc.rootBufBound
  rootBufInj := hc.rootBufInj
  freshEnv := by
    intro v h
    simp only [StaticState.join] at h
    cases h1 : s₁.kinds v with
    | some k => simp [h1] at h
    | none =>
      simp only [h1, Option.none_or] at h
      exact hc.freshEnv v h
  freshRoot := by
    intro v h
    simp only [StaticState.join] at h
    cases h1 : s₁.kinds v with
    | some k => simp [h1] at h
    | none =>
      simp only [h1, Option.none_or] at h
      exact hc.freshRoot v h
  notMovedHandle := by
    intro v k hk hnm
    simp only [StaticState.join] at hk hnm
    cases h1 : s₁.kinds v with
    | none => simp [h1] at hnm
    | some k1 =>
      cases h2 : s₂.kinds v with
      | none => simp [h1, h2] at hnm
      | some k2 =>
        simp only [h1, h2, Option.isSome_some, Bool.and_self, ↓reduceIte, Bool.or_eq_false_iff] at hnm
        have ⟨heqk, _, _, _⟩ := hcompat v (by simp [h1]) (by simp [h2])
        simp only [h1] at hk
        have : some k1 = some k2 := by rw [← h1, heqk, h2]
        rw [this] at hk
        injection hk with hk_eq
        subst hk_eq
        exact hc.notMovedHandle v k2 h2 hnm.2
  handleMatch := by
    intro v b path k reg henv
    rcases hc.handleMatch v b path k reg henv with
      ⟨db, hdb, halive, hk2, hrb, hp, hreg, hloc, hown, huninit, hfull, hempty⟩
    have hmeta :
        (s₁.join s₂).kinds v = some k ∧
        (s₁.join s₂).rootOf v = s₂.rootOf v ∧
        (s₁.join s₂).pathOf v = s₂.pathOf v ∧
        (s₁.join s₂).regionOf v = s₂.regionOf v := by
      cases h1 : s₁.kinds v with
      | none => simp [StaticState.join, h1, hk2]
      | some k1 =>
        have ⟨heqk, heqr, heqp, heqreg⟩ := hcompat v (by simp [h1]) (by simp [hk2])
        have hk12 : some k1 = some k := by rw [← h1, heqk, hk2]
        simp [StaticState.join, h1, hk12, heqr, heqp, heqreg]
    rcases hmeta with ⟨hjk, hjr, hjp, hjreg⟩
    refine ⟨db, hdb, halive, hjk, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · rw [hjr]; exact hrb
    · rw [hjp]; exact hp
    · rw [hjreg]; exact hreg
    · intro hl hnl; simp [StaticState.join, hloc hl hnl]
    · intro hko
      rcases hown hko with ⟨hlive, hpe, hns, hinit, hlv⟩
      exact ⟨hlive, hpe, hns, hinit, by simp [StaticState.join, hlv]⟩
    · intro hu; rw [hjr]; simp [StaticState.join, huninit hu]
    · intro hf; rw [hjr]; simp [StaticState.join, hfull hf]
    · intro he; rw [hjr]; simp [StaticState.join, hempty he]
  outUninitTracked := by
    intro b db hdb horig hinit
    rcases hc.outUninitTracked b db hdb horig hinit with ⟨w, hkw, hrbw, huw⟩
    have hmeta : (s₁.join s₂).kinds w = some .out ∧ (s₁.join s₂).rootOf w = s₂.rootOf w := by
      cases h1 : s₁.kinds w with
      | none => simp [StaticState.join, h1, hkw]
      | some k1 =>
        have ⟨heqk, heqr, _, _⟩ := hcompat w (by simp [h1]) (by simp [hkw])
        have hk12 : some k1 = some .out := by rw [← h1, heqk, hkw]
        simp [StaticState.join, h1, hk12, heqr]
    exact ⟨w, hmeta.1, by rw [hmeta.2]; exact hrbw, by rw [hmeta.2]; simp [StaticState.join, huw]⟩
  loansTracked := by
    intro dl hdl
    rcases hc.loansTracked dl hdl with ⟨sl, hsl, h1, h2, h3, h4⟩
    exact ⟨sl, List.mem_append_right _ hsl, h1, h2, h3, h4⟩
  loanHolderKind := by
    intro dl hdl
    have hk2 := hc.loanHolderKind dl hdl
    cases h1 : s₁.kinds dl.holder with
    | none => simp [StaticState.join, h1, hk2]
    | some k1 =>
      have ⟨heqk, _, _, _⟩ := hcompat dl.holder (by simp [h1]) (by simp [hk2])
      have hk12 : some k1 = some (match dl.kind with | .shared => .borrowed | .exclusive => .exclusive) := by
        rw [← h1, heqk, hk2]
      simp [StaticState.join, h1, hk12]
  uniqueOwner := hc.uniqueOwner
  nonOwnerProtected := hc.nonOwnerProtected
  slotOwnedBuf := hc.slotOwnedBuf

/-! ### Single-Step Soundness (Progress + Safety + Preservation) -/

/-- **Theorem (Single-Instruction Safety, Progress, and Preservation)**:
If `CheckInstr σ i σ'` and `Consistent σ δ`, then:
1. **Safety**: For every symbolic base valuation `ρ : BaseId → Int`, `SafeInstr ρ δ i` holds (no UB).
2. **Progress**: There exists `δ'` such that `Step δ i δ'`.
3. **Preservation**: For every `δ'` with `Step δ i δ'`, `Consistent σ' δ'` holds. -/
theorem step_soundness {σ σ' i δ} (hchk : CheckInstr σ i σ') (hcons : Consistent σ δ) :
    (∀ ρ, SafeInstr ρ δ i) ∧
    (∃ δ', Step δ i δ') ∧
    (∀ δ', Step δ i δ' → Consistent σ' δ') := by
  rcases hcons with ⟨rootBuf, hc⟩
  cases hchk with
  | @alloc dst hfresh =>
    refine ⟨fun _ => trivial, ⟨_, Step.alloc⟩, ?_⟩
    intro δ' hstep
    cases hstep
    refine ⟨updateMap rootBuf dst (some δ.nextBuf), ?_⟩
    have hfresh_rb : rootBuf dst = none := hc.freshRoot dst hfresh
    constructor <;> (try dsimp only)
    · intro b db hdb
      by_cases hb : b = δ.nextBuf
      · subst hb; exact Nat.lt_succ_self _
      · rw [updateMap_ne _ _ hb] at hdb
        exact Nat.lt_trans (hc.heapBound b db hdb) (Nat.lt_succ_self _)
    · intro r b hrb
      by_cases hr : r = dst
      · rw [hr, updateMap_self] at hrb; injection hrb with h; subst h; exact Nat.lt_succ_self _
      · rw [updateMap_ne _ _ hr] at hrb
        exact Nat.lt_trans (hc.rootBufBound r b hrb) (Nat.lt_succ_self _)
    · intro r₁ r₂ b h1 h2
      by_cases hr1 : r₁ = dst <;> by_cases hr2 : r₂ = dst
      · rw [hr1, hr2]
      · rw [hr1, updateMap_self] at h1; injection h1 with hb; subst hb
        rw [updateMap_ne _ _ hr2] at h2
        exact absurd (hc.rootBufBound r₂ δ.nextBuf h2) (Nat.lt_irrefl _)
      · rw [hr2, updateMap_self] at h2; injection h2 with hb; subst hb
        rw [updateMap_ne _ _ hr1] at h1
        exact absurd (hc.rootBufBound r₁ δ.nextBuf h1) (Nat.lt_irrefl _)
      · rw [updateMap_ne _ _ hr1] at h1
        rw [updateMap_ne _ _ hr2] at h2
        exact hc.rootBufInj r₁ r₂ b h1 h2
    · intro v hv
      by_cases hvd : v = dst
      · rw [hvd, updateMap_self] at hv; simp at hv
      · rw [updateMap_ne _ _ hvd] at hv ⊢; exact hc.freshEnv v hv
    · intro v hv
      by_cases hvd : v = dst
      · rw [hvd, updateMap_self] at hv; simp at hv
      · rw [updateMap_ne _ _ hvd] at hv ⊢; exact hc.freshRoot v hv
    · intro v k hkv hnm
      by_cases hvd : v = dst
      · subst hvd
        rw [updateMap_self] at hkv; injection hkv with hk; subst hk
        exact ⟨δ.nextBuf, [], none,
          { status := .live, origin := .heapLocal, initialized := true, slot := .empty },
          by simp, by simp, by decide⟩
      · rw [updateMap_ne _ _ hvd] at hkv
        rw [setFn_ne _ _ hvd] at hnm
        rcases hc.notMovedHandle v k hkv hnm with ⟨b, p, reg, db, henv, hdb, halive⟩
        have hbne : b ≠ δ.nextBuf := Nat.ne_of_lt (hc.heapBound b db hdb)
        exact ⟨b, p, reg, db, by simp [hvd, henv], by simp [hbne, hdb], halive⟩
    · intro v b path k reg henv
      by_cases hvd : v = dst
      · subst hvd
        rw [updateMap_self] at henv
        injection henv with h; injection h with hb hp hk hreg
        subst hb hp hk hreg
        refine ⟨{ status := .live, origin := .heapLocal, initialized := true, slot := .empty },
          by simp, by decide, by simp, by simp, by simp, by simp,
          by intro _ _; simp,
          by intro _; exact ⟨rfl, rfl, by decide, rfl, by simp⟩,
          by intro h; simp at h,
          by intro h; simp at h,
          by intro _; simp⟩
      · rw [updateMap_ne _ _ hvd] at henv
        rcases hc.handleMatch v b path k reg henv with
          ⟨db, hdb, halive, hkv, hrbv, hpv, hregv, hloc, hown, huninit, hfull, hempty⟩
        have hbne : b ≠ δ.nextBuf := Nat.ne_of_lt (hc.heapBound b db hdb)
        have hrne : σ.rootOf v ≠ dst := by
          intro heq; rw [heq, hfresh_rb] at hrbv; simp at hrbv
        refine ⟨db, by simp [hbne, hdb], halive, by simp [hvd, hkv],
          by simp [hvd, hrne, hrbv], by simp [hvd, hpv], by simp [hvd, hregv],
          by intro hl hnl; simp [hvd, hloc hl hnl],
          by intro hko
             rcases hown hko with ⟨hl, hp, hns, hi, hlv⟩
             exact ⟨hl, hp, hns, hi, by simp [hvd, hlv]⟩,
          by intro hu; simp [hvd, hrne, huninit hu],
          by intro hf; simp [hvd, hrne, hfull hf],
          by intro he; simp [hvd, hrne, hempty he]⟩
    · intro b db hdb horig hinit
      by_cases hb : b = δ.nextBuf
      · subst hb; rw [updateMap_self] at hdb; injection hdb with h; rw [← h] at horig; simp at horig
      · rw [updateMap_ne _ _ hb] at hdb
        rcases hc.outUninitTracked b db hdb horig hinit with ⟨w, hkw, hrbw, huw⟩
        have hwd : w ≠ dst := by intro heq; rw [heq, hfresh] at hkw; simp at hkw
        have hrne : σ.rootOf w ≠ dst := by intro heq; rw [heq, hfresh_rb] at hrbw; simp at hrbw
        exact ⟨w, by simp [hwd, hkw], by simp [hwd, hrne, hrbw], by simp [hwd, hrne, huw]⟩
    · intro dl hdl
      rcases hc.loansTracked dl hdl with ⟨sl, hsl, h1, h2, h3, h4⟩
      have hrne : sl.root ≠ dst := by intro heq; rw [heq, hfresh_rb] at h2; simp at h2
      exact ⟨sl, hsl, h1, by simp [hrne, h2], h3, h4⟩
    · intro dl hdl
      have hk := hc.loanHolderKind dl hdl
      have hne : dl.holder ≠ dst := by intro heq; rw [heq, hfresh] at hk; simp at hk
      simp [hne, hk]
    · intro v₁ v₂ b p₁ p₂ r₁ r₂ h1 h2
      by_cases hv1 : v₁ = dst <;> by_cases hv2 : v₂ = dst
      · rw [hv1, hv2]
      · rw [hv1, updateMap_self] at h1; injection h1 with h; injection h with hb; subst hb
        rw [updateMap_ne _ _ hv2] at h2
        rcases hc.handleMatch v₂ δ.nextBuf p₂ .owned r₂ h2 with ⟨db, hdb, _⟩
        exact absurd (hc.heapBound δ.nextBuf db hdb) (Nat.lt_irrefl _)
      · rw [hv2, updateMap_self] at h2; injection h2 with h; injection h with hb; subst hb
        rw [updateMap_ne _ _ hv1] at h1
        rcases hc.handleMatch v₁ δ.nextBuf p₁ .owned r₁ h1 with ⟨db, hdb, _⟩
        exact absurd (hc.heapBound δ.nextBuf db hdb) (Nat.lt_irrefl _)
      · rw [updateMap_ne _ _ hv1] at h1; rw [updateMap_ne _ _ hv2] at h2
        exact hc.uniqueOwner v₁ v₂ b p₁ p₂ r₁ r₂ h1 h2
    · intro v w b pv pw kw rv rw hv hw hne
      by_cases hvd : v = dst
      · subst hvd
        rw [updateMap_self] at hv; injection hv with h; injection h with hb; subst hb
        rw [updateMap_ne _ _ hne] at hw
        rcases hc.handleMatch w δ.nextBuf pw kw rw hw with ⟨db, hdb, _⟩
        exact absurd (hc.heapBound δ.nextBuf db hdb) (Nat.lt_irrefl _)
      · rw [updateMap_ne _ _ hvd] at hv
        by_cases hwd : w = dst
        · subst hwd
          rw [updateMap_self] at hw; injection hw with h; injection h with hb; subst hb
          rcases hc.handleMatch v δ.nextBuf pv .owned rv hv with ⟨db, hdb, _⟩
          exact absurd (hc.heapBound δ.nextBuf db hdb) (Nat.lt_irrefl _)
        · rw [updateMap_ne _ _ hwd] at hw
          exact hc.nonOwnerProtected v w b pv pw kw rv rw hv hw hne
    · intro bs dbs bo hdb halive hslot
      by_cases hbs : bs = δ.nextBuf
      · subst hbs; rw [updateMap_self] at hdb; injection hdb with h; rw [← h] at hslot; simp at hslot
      · rw [updateMap_ne _ _ hbs] at hdb
        rcases hc.slotOwnedBuf bs dbs bo hdb halive hslot with
          ⟨dbo, hdbo, hlive, hns, hinit, hempty, hnoenv, hnorb, huniq⟩
        have hbone : bo ≠ δ.nextBuf := Nat.ne_of_lt (hc.heapBound bo dbo hdbo)
        refine ⟨dbo, by simp [hbone, hdbo], hlive, hns, hinit, hempty, ?_, ?_, ?_⟩
        · intro v p k r hv
          by_cases hvd : v = dst
          · rw [hvd, updateMap_self] at hv; injection hv with h; injection h with hb; exact hbone hb.symm
          · rw [updateMap_ne _ _ hvd] at hv; exact hnoenv v p k r hv
        · intro r hr
          by_cases hrd : r = dst
          · rw [hrd, updateMap_self] at hr; injection hr with hb; exact hbone hb.symm
          · rw [updateMap_ne _ _ hrd] at hr; exact hnorb r hr
        · intro bs' dbs' hdb' halive' hslot'
          by_cases hbs' : bs' = δ.nextBuf
          · subst hbs'; rw [updateMap_self] at hdb'; injection hdb' with h; rw [← h] at hslot'; simp at hslot'
          · rw [updateMap_ne _ _ hbs'] at hdb'; exact huniq bs' dbs' hdb' halive' hslot'

  | @alloca dst hfresh =>
    refine ⟨fun _ => trivial, ⟨_, Step.alloca⟩, ?_⟩
    intro δ' hstep
    cases hstep
    refine ⟨updateMap rootBuf dst (some δ.nextBuf), ?_⟩
    have hfresh_rb : rootBuf dst = none := hc.freshRoot dst hfresh
    constructor <;> (try dsimp only)
    · intro b db hdb
      by_cases hb : b = δ.nextBuf
      · subst hb; exact Nat.lt_succ_self _
      · rw [updateMap_ne _ _ hb] at hdb
        exact Nat.lt_trans (hc.heapBound b db hdb) (Nat.lt_succ_self _)
    · intro r b hrb
      by_cases hr : r = dst
      · rw [hr, updateMap_self] at hrb; injection hrb with h; subst h; exact Nat.lt_succ_self _
      · rw [updateMap_ne _ _ hr] at hrb
        exact Nat.lt_trans (hc.rootBufBound r b hrb) (Nat.lt_succ_self _)
    · intro r₁ r₂ b h1 h2
      by_cases hr1 : r₁ = dst <;> by_cases hr2 : r₂ = dst
      · rw [hr1, hr2]
      · rw [hr1, updateMap_self] at h1; injection h1 with hb; subst hb
        rw [updateMap_ne _ _ hr2] at h2
        exact absurd (hc.rootBufBound r₂ δ.nextBuf h2) (Nat.lt_irrefl _)
      · rw [hr2, updateMap_self] at h2; injection h2 with hb; subst hb
        rw [updateMap_ne _ _ hr1] at h1
        exact absurd (hc.rootBufBound r₁ δ.nextBuf h1) (Nat.lt_irrefl _)
      · rw [updateMap_ne _ _ hr1] at h1; rw [updateMap_ne _ _ hr2] at h2
        exact hc.rootBufInj r₁ r₂ b h1 h2
    · intro v hv
      by_cases hvd : v = dst
      · rw [hvd, updateMap_self] at hv; simp at hv
      · rw [updateMap_ne _ _ hvd] at hv ⊢; exact hc.freshEnv v hv
    · intro v hv
      by_cases hvd : v = dst
      · rw [hvd, updateMap_self] at hv; simp at hv
      · rw [updateMap_ne _ _ hvd] at hv ⊢; exact hc.freshRoot v hv
    · intro v k hkv hnm
      by_cases hvd : v = dst
      · subst hvd
        rw [updateMap_self] at hkv; injection hkv with hk; subst hk
        exact ⟨δ.nextBuf, [], none,
          { status := .live, origin := .stackLocal, initialized := true, slot := .empty },
          by simp, by simp, by decide⟩
      · rw [updateMap_ne _ _ hvd] at hkv; rw [setFn_ne _ _ hvd] at hnm
        rcases hc.notMovedHandle v k hkv hnm with ⟨b, p, reg, db, henv, hdb, halive⟩
        have hbne : b ≠ δ.nextBuf := Nat.ne_of_lt (hc.heapBound b db hdb)
        exact ⟨b, p, reg, db, by simp [hvd, henv], by simp [hbne, hdb], halive⟩
    · intro v b path k reg henv
      by_cases hvd : v = dst
      · subst hvd
        rw [updateMap_self] at henv
        injection henv with h; injection h with hb hp hk hreg
        subst hb hp hk hreg
        refine ⟨{ status := .live, origin := .stackLocal, initialized := true, slot := .empty },
          by simp, by decide, by simp, by simp, by simp, by simp,
          by intro _ _; simp,
          by intro h; simp at h,
          by intro h; simp at h,
          by intro h; simp at h,
          by intro _; simp⟩
      · rw [updateMap_ne _ _ hvd] at henv
        rcases hc.handleMatch v b path k reg henv with
          ⟨db, hdb, halive, hkv, hrbv, hpv, hregv, hloc, hown, huninit, hfull, hempty⟩
        have hbne : b ≠ δ.nextBuf := Nat.ne_of_lt (hc.heapBound b db hdb)
        have hrne : σ.rootOf v ≠ dst := by
          intro heq; rw [heq, hfresh_rb] at hrbv; simp at hrbv
        refine ⟨db, by simp [hbne, hdb], halive, by simp [hvd, hkv],
          by simp [hvd, hrne, hrbv], by simp [hvd, hpv], by simp [hvd, hregv],
          by intro hl hnl; simp [hvd, hloc hl hnl],
          by intro hko
             rcases hown hko with ⟨hl, hp, hns, hi, hlv⟩
             exact ⟨hl, hp, hns, hi, by simp [hvd, hlv]⟩,
          by intro hu; simp [hvd, hrne, huninit hu],
          by intro hf; simp [hvd, hrne, hfull hf],
          by intro he; simp [hvd, hrne, hempty he]⟩
    · intro b db hdb horig hinit
      by_cases hb : b = δ.nextBuf
      · subst hb; rw [updateMap_self] at hdb; injection hdb with h; rw [← h] at horig; simp at horig
      · rw [updateMap_ne _ _ hb] at hdb
        rcases hc.outUninitTracked b db hdb horig hinit with ⟨w, hkw, hrbw, huw⟩
        have hwd : w ≠ dst := by intro heq; rw [heq, hfresh] at hkw; simp at hkw
        have hrne : σ.rootOf w ≠ dst := by intro heq; rw [heq, hfresh_rb] at hrbw; simp at hrbw
        exact ⟨w, by simp [hwd, hkw], by simp [hwd, hrne, hrbw], by simp [hwd, hrne, huw]⟩
    · intro dl hdl
      rcases hc.loansTracked dl hdl with ⟨sl, hsl, h1, h2, h3, h4⟩
      have hrne : sl.root ≠ dst := by intro heq; rw [heq, hfresh_rb] at h2; simp at h2
      exact ⟨sl, hsl, h1, by simp [hrne, h2], h3, h4⟩
    · intro dl hdl
      have hk := hc.loanHolderKind dl hdl
      have hne : dl.holder ≠ dst := by intro heq; rw [heq, hfresh] at hk; simp at hk
      simp [hne, hk]
    · intro v₁ v₂ b p₁ p₂ r₁ r₂ h1 h2
      have hv1 : v₁ ≠ dst := by intro heq; rw [heq, updateMap_self] at h1; simp at h1
      have hv2 : v₂ ≠ dst := by intro heq; rw [heq, updateMap_self] at h2; simp at h2
      rw [updateMap_ne _ _ hv1] at h1; rw [updateMap_ne _ _ hv2] at h2
      exact hc.uniqueOwner v₁ v₂ b p₁ p₂ r₁ r₂ h1 h2
    · intro v w b pv pw kw rv rw hv hw hne
      have hvd : v ≠ dst := by intro heq; rw [heq, updateMap_self] at hv; simp at hv
      rw [updateMap_ne _ _ hvd] at hv
      by_cases hwd : w = dst
      · subst hwd; rw [updateMap_self] at hw; injection hw with h; injection h with hb; subst hb
        rcases hc.handleMatch v δ.nextBuf pv .owned rv hv with ⟨db, hdb, _⟩
        exact absurd (hc.heapBound δ.nextBuf db hdb) (Nat.lt_irrefl _)
      · rw [updateMap_ne _ _ hwd] at hw
        exact hc.nonOwnerProtected v w b pv pw kw rv rw hv hw hne
    · intro bs dbs bo hdb halive hslot
      by_cases hbs : bs = δ.nextBuf
      · subst hbs; rw [updateMap_self] at hdb; injection hdb with h; rw [← h] at hslot; simp at hslot
      · rw [updateMap_ne _ _ hbs] at hdb
        rcases hc.slotOwnedBuf bs dbs bo hdb halive hslot with
          ⟨dbo, hdbo, hlive, hns, hinit, hempty, hnoenv, hnorb, huniq⟩
        have hbone : bo ≠ δ.nextBuf := Nat.ne_of_lt (hc.heapBound bo dbo hdbo)
        refine ⟨dbo, by simp [hbone, hdbo], hlive, hns, hinit, hempty, ?_, ?_, ?_⟩
        · intro v p k r hv
          by_cases hvd : v = dst
          · rw [hvd, updateMap_self] at hv; injection hv with h; injection h with hb; exact hbone hb.symm
          · rw [updateMap_ne _ _ hvd] at hv; exact hnoenv v p k r hv
        · intro r hr
          by_cases hrd : r = dst
          · rw [hrd, updateMap_self] at hr; injection hr with hb; exact hbone hb.symm
          · rw [updateMap_ne _ _ hrd] at hr; exact hnorb r hr
        · intro bs' dbs' hdb' halive' hslot'
          by_cases hbs' : bs' = δ.nextBuf
          · subst hbs'; rw [updateMap_self] at hdb'; injection hdb' with h; rw [← h] at hslot'; simp at hslot'
          · rw [updateMap_ne _ _ hbs'] at hdb'; exact huniq bs' dbs' hdb' halive' hslot'

  | @moveVal dst src hfresh hksrc hnm hnc =>
    rcases hc.notMovedHandle src .owned hksrc hnm with ⟨b, path, reg, db, henv, hdb, _⟩
    rcases hc.handleMatch src b path .owned reg henv with
      ⟨db', hdb', halive, _, hrbs, hps, hregs, hlocs, howns, huninits, hfulls, hemptys⟩
    rw [hdb] at hdb'; injection hdb' with h; subst h
    rcases howns rfl with ⟨hlive, hpath_nil, hns, hinit, _⟩
    subst hpath_nil
    have hdst_ne_src : dst ≠ src := by intro heq; rw [heq, hksrc] at hfresh; simp at hfresh
    have hno_other := no_other_handle_on_owned hc henv (Or.inl rfl) hnc
    refine ⟨?_, ⟨_, Step.moveVal henv⟩, ?_⟩
    · intro ρ
      refine ⟨b, [], reg, db, henv, hdb, hlive, ?_⟩
      rw [← hps]
      exact staticNoConflict_sound hc hrbs hnc ρ
    · intro δ' hstep
      cases hstep with
      | moveVal henv' =>
        rw [henv] at henv'; injection henv' with h; injection h with hb hp _ hreg; subst hb hp hreg
        refine ⟨rootBuf, ?_⟩
        constructor <;> (try dsimp only)
        · exact hc.heapBound
        · exact hc.rootBufBound
        · exact hc.rootBufInj
        · intro v hv
          by_cases hvd : v = dst
          · rw [hvd, updateMap_self] at hv; simp at hv
          · rw [updateMap_ne _ _ hvd] at hv
            have hvs : v ≠ src := by intro heq; rw [heq, hksrc] at hv; simp at hv
            simp [hvd, hvs, hc.freshEnv v hv]
        · intro v hv
          by_cases hvd : v = dst
          · rw [hvd, updateMap_self] at hv; simp at hv
          · rw [updateMap_ne _ _ hvd] at hv; exact hc.freshRoot v hv
        · intro v k hkv hnmv
          by_cases hvd : v = dst
          · subst hvd
            rw [updateMap_self] at hkv; injection hkv with hk; subst hk
            exact ⟨b, [], reg, db, by simp, hdb, halive⟩
          · rw [updateMap_ne _ _ hvd] at hkv
            rw [setFn_ne _ _ hvd] at hnmv
            by_cases hvs : v = src
            · subst hvs; simp at hnmv
            · rw [setFn_ne _ _ hvs] at hnmv
              rcases hc.notMovedHandle v k hkv hnmv with ⟨bv, pv, regv, dbv, hv, hdbv, halivev⟩
              exact ⟨bv, pv, regv, dbv, by simp [hvd, hvs, hv], hdbv, halivev⟩
        · intro v bv pv kv regv hv
          by_cases hvd : v = dst
          · subst hvd
            rw [updateMap_self] at hv
            injection hv with h; injection h with hbv hpv hkv hregv; subst hbv hpv hkv hregv
            refine ⟨db, hdb, halive, by simp, by simp [hrbs], by simp [hps], by simp [hregs],
              by intro hl hnl; simp [hlocs hl hnl],
              by intro _; exact ⟨hlive, rfl, hns, hinit, by simp⟩,
              by intro hu; simp [huninits hu],
              by intro hf; simp [hfulls hf],
              by intro he; simp [hemptys he]⟩
          · rw [updateMap_ne _ _ hvd] at hv
            by_cases hvs : v = src
            · subst hvs; simp at hv
            · rw [updateMap_ne _ _ hvs] at hv
              rcases hc.handleMatch v bv pv kv regv hv with
                ⟨dbv, hdbv, halivev, hkv, hrbv, hpv, hregv, hlocv, hownv, huninitv, hfullv, hemptyv⟩
              refine ⟨dbv, hdbv, halivev, by simp [hvd, hkv], by simp [hvd, hrbv],
                by simp [hvd, hpv], by simp [hvd, hregv],
                by intro hl hnl; simp [hvd, hlocv hl hnl],
                by intro hko
                   rcases hownv hko with ⟨hl, hp, hnsv, hi, hlv⟩
                   exact ⟨hl, hp, hnsv, hi, by simp [hvd, hvs, hlv]⟩,
                by intro hu; simp [hvd, huninitv hu],
                by intro hf; simp [hvd, hfullv hf],
                by intro he; simp [hvd, hemptyv he]⟩
        · intro b' db' hdb' horig hinit'
          rcases hc.outUninitTracked b' db' hdb' horig hinit' with ⟨w, hkw, hrbw, huw⟩
          have hwd : w ≠ dst := by intro heq; rw [heq, hfresh] at hkw; simp at hkw
          exact ⟨w, by simp [hwd, hkw], by simp [hwd, hrbw], by simp [hwd, huw]⟩
        · exact hc.loansTracked
        · intro dl hdl
          have hk := hc.loanHolderKind dl hdl
          have hne : dl.holder ≠ dst := by intro heq; rw [heq, hfresh] at hk; simp at hk
          simp [hne, hk]
        · intro v₁ v₂ b' p₁ p₂ r₁ r₂ h1 h2
          by_cases hv1 : v₁ = dst <;> by_cases hv2 : v₂ = dst
          · rw [hv1, hv2]
          · rw [hv1, updateMap_self] at h1; injection h1 with h; injection h with hb'; subst hb'
            rw [updateMap_ne _ _ hv2] at h2
            by_cases h2s : v₂ = src
            · subst h2s; simp at h2
            · rw [updateMap_ne _ _ h2s] at h2
              exact absurd (hno_other v₂ p₂ .owned r₂ h2) h2s
          · rw [hv2, updateMap_self] at h2; injection h2 with h; injection h with hb'; subst hb'
            rw [updateMap_ne _ _ hv1] at h1
            by_cases h1s : v₁ = src
            · subst h1s; simp at h1
            · rw [updateMap_ne _ _ h1s] at h1
              exact absurd (hno_other v₁ p₁ .owned r₁ h1) h1s
          · rw [updateMap_ne _ _ hv1] at h1; rw [updateMap_ne _ _ hv2] at h2
            by_cases h1s : v₁ = src
            · subst h1s; simp at h1
            · by_cases h2s : v₂ = src
              · subst h2s; simp at h2
              · rw [updateMap_ne _ _ h1s] at h1; rw [updateMap_ne _ _ h2s] at h2
                exact hc.uniqueOwner v₁ v₂ b' p₁ p₂ r₁ r₂ h1 h2
        · intro v w b' pv pw kw rv rw hv hw hne
          by_cases hvd : v = dst
          · subst hvd
            rw [updateMap_self] at hv; injection hv with h; injection h with hb'; subst hb'
            rw [updateMap_ne _ _ hne] at hw
            by_cases hws : w = src
            · subst hws; simp at hw
            · rw [updateMap_ne _ _ hws] at hw
              exact absurd (hno_other w pw kw rw hw) hws
          · rw [updateMap_ne _ _ hvd] at hv
            by_cases hvs : v = src
            · subst hvs; simp at hv
            · rw [updateMap_ne _ _ hvs] at hv
              by_cases hwd : w = dst
              · subst hwd
                rw [updateMap_self] at hw; injection hw with h; injection h with hb'; subst hb'
                exact absurd (hno_other v pv .owned rv hv) hvs
              · rw [updateMap_ne _ _ hwd] at hw
                by_cases hws : w = src
                · subst hws; simp at hw
                · rw [updateMap_ne _ _ hws] at hw
                  exact hc.nonOwnerProtected v w b' pv pw kw rv rw hv hw hne
        · intro bs dbs bo hdb' halive' hslot'
          rcases hc.slotOwnedBuf bs dbs bo hdb' halive' hslot' with
            ⟨dbo, hdbo, hliveo, hnso, hinito, hemptyo, hnoenv, hnorb, huniq⟩
          refine ⟨dbo, hdbo, hliveo, hnso, hinito, hemptyo, ?_, hnorb, huniq⟩
          intro v p k r hv
          by_cases hvd : v = dst
          · rw [hvd, updateMap_self] at hv; injection hv with h; injection h with hb; subst hb
            exact hnoenv src [] .owned reg henv
          · rw [updateMap_ne _ _ hvd] at hv
            by_cases hvs : v = src
            · subst hvs; simp at hv
            · rw [updateMap_ne _ _ hvs] at hv; exact hnoenv v p k r hv

  | @lend dst src subpath lk k hfresh hksrc hnm hinit hwrite hnc =>
    rcases hc.notMovedHandle src k hksrc hnm with ⟨b, path, reg, db, henv, hdb, halive⟩
    rcases hc.handleMatch src b path k reg henv with
      ⟨db', hdb', _, _, hrbs, hps, hregs, hlocs, _, huninits, hfulls, hemptys⟩
    rw [hdb] at hdb'; injection hdb' with h; subst h
    have hdb_init : db.initialized = true := by
      cases hi : db.initialized
      · have := huninits hi; rw [hinit] at this; simp at this
      · rfl
    have hdst_ne_src : dst ≠ src := by intro heq; rw [heq, hksrc] at hfresh; simp at hfresh
    refine ⟨?_, ⟨_, Step.lend henv⟩, ?_⟩
    · intro ρ
      refine ⟨b, path, k, reg, db, henv, hdb, halive, hdb_init, hwrite, ?_⟩
      rw [← hps]
      exact staticNoConflict_sound hc hrbs hnc ρ
    · intro δ' hstep
      cases hstep with
      | lend henv' =>
        rw [henv] at henv'; injection henv' with h; injection h with hb hp hk hreg
        subst hb hp hk hreg
        refine ⟨rootBuf, ?_⟩
        constructor <;> (try dsimp only)
        · exact hc.heapBound
        · exact hc.rootBufBound
        · exact hc.rootBufInj
        · intro v hv
          by_cases hvd : v = dst
          · rw [hvd, updateMap_self] at hv; simp at hv
          · rw [updateMap_ne _ _ hvd] at hv ⊢; exact hc.freshEnv v hv
        · intro v hv
          by_cases hvd : v = dst
          · rw [hvd, updateMap_self] at hv; simp at hv
          · rw [updateMap_ne _ _ hvd] at hv; exact hc.freshRoot v hv
        · intro v kv hkv hnmv
          by_cases hvd : v = dst
          · subst hvd
            rw [updateMap_self] at hkv; injection hkv with hkeq; subst hkeq
            exact ⟨b, path ++ subpath, reg, db, by cases lk <;> simp, hdb, halive⟩
          · rw [updateMap_ne _ _ hvd] at hkv; rw [setFn_ne _ _ hvd] at hnmv
            rcases hc.notMovedHandle v kv hkv hnmv with ⟨bv, pv, regv, dbv, hv, hdbv, halivev⟩
            exact ⟨bv, pv, regv, dbv, by simp [hvd, hv], hdbv, halivev⟩
        · intro v bv pv kv regv hv
          by_cases hvd : v = dst
          · subst hvd
            rw [updateMap_self] at hv
            injection hv with h; injection h with hbv hpv hkv hregv; subst hbv hpv hkv hregv
            refine ⟨db, hdb, halive, by cases lk <;> simp, by simp [hrbs], by simp [hps], by simp [hregs],
              by intro hl hnl; simp [hlocs hl hnl],
              by intro hko; cases lk <;> simp at hko,
              by intro hu; simp [huninits hu],
              by intro hf; simp [hfulls hf],
              by intro he; simp [hemptys he]⟩
          · rw [updateMap_ne _ _ hvd] at hv
            rcases hc.handleMatch v bv pv kv regv hv with
              ⟨dbv, hdbv, halivev, hkv, hrbv, hpv, hregv, hlocv, hownv, huninitv, hfullv, hemptyv⟩
            refine ⟨dbv, hdbv, halivev, by simp [hvd, hkv], by simp [hvd, hrbv],
              by simp [hvd, hpv], by simp [hvd, hregv],
              by intro hl hnl; simp [hvd, hlocv hl hnl],
              by intro hko
                 rcases hownv hko with ⟨hl, hp, hnsv, hi, hlv⟩
                 exact ⟨hl, hp, hnsv, hi, by simp [hvd, hlv]⟩,
              by intro hu; simp [hvd, huninitv hu],
              by intro hf; simp [hvd, hfullv hf],
              by intro he; simp [hvd, hemptyv he]⟩
        · intro b' db' hdb' horig hinit'
          rcases hc.outUninitTracked b' db' hdb' horig hinit' with ⟨w, hkw, hrbw, huw⟩
          have hwd : w ≠ dst := by intro heq; rw [heq, hfresh] at hkw; simp at hkw
          exact ⟨w, by simp [hwd, hkw], by simp [hwd, hrbw], by simp [hwd, huw]⟩
        · intro dl hdl
          simp only [List.mem_cons] at hdl
          rcases hdl with rfl | hdl'
          · exact ⟨_, List.mem_cons_self, rfl, hrbs, by simp [hps], rfl⟩
          · rcases hc.loansTracked dl hdl' with ⟨sl, hsl, h1, h2, h3, h4⟩
            exact ⟨sl, List.mem_cons_of_mem _ hsl, h1, h2, h3, h4⟩
        · intro dl hdl
          simp only [List.mem_cons] at hdl
          rcases hdl with rfl | hdl'
          · cases lk <;> simp
          · have hk := hc.loanHolderKind dl hdl'
            have hne : dl.holder ≠ dst := by intro heq; rw [heq, hfresh] at hk; simp at hk
            simp [hne, hk]
        · intro v₁ v₂ b' p₁ p₂ r₁ r₂ h1 h2
          have hv1 : v₁ ≠ dst := by
            intro heq; rw [heq, updateMap_self] at h1; cases lk <;> simp at h1
          have hv2 : v₂ ≠ dst := by
            intro heq; rw [heq, updateMap_self] at h2; cases lk <;> simp at h2
          rw [updateMap_ne _ _ hv1] at h1; rw [updateMap_ne _ _ hv2] at h2
          exact hc.uniqueOwner v₁ v₂ b' p₁ p₂ r₁ r₂ h1 h2
        · intro v w b' pv pw kw rv rw hv hw hne
          have hvd : v ≠ dst := by
            intro heq; rw [heq, updateMap_self] at hv; cases lk <;> simp at hv
          rw [updateMap_ne _ _ hvd] at hv
          by_cases hwd : w = dst
          · subst hwd
            rw [updateMap_self] at hw
            injection hw with h; injection h with hb' hp' hk' hreg'
            subst hb' hp'
            exact ⟨_, List.mem_cons_self, rfl, rfl, rfl⟩
          · rw [updateMap_ne _ _ hwd] at hw
            rcases hc.nonOwnerProtected v w b' pv pw kw rv rw hv hw hne with ⟨dl, hdl, h1, h2, h3⟩
            exact ⟨dl, List.mem_cons_of_mem _ hdl, h1, h2, h3⟩
        · intro bs dbs bo hdb' halive' hslot'
          rcases hc.slotOwnedBuf bs dbs bo hdb' halive' hslot' with
            ⟨dbo, hdbo, hliveo, hnso, hinito, hemptyo, hnoenv, hnorb, huniq⟩
          refine ⟨dbo, hdbo, hliveo, hnso, hinito, hemptyo, ?_, hnorb, huniq⟩
          intro v p kv r hv
          by_cases hvd : v = dst
          · rw [hvd, updateMap_self] at hv; injection hv with h; injection h with hb; subst hb
            exact hnoenv src path k reg henv
          · rw [updateMap_ne _ _ hvd] at hv; exact hnoenv v p kv r hv

  | @endLoan view k hkview hkborrow =>
    refine ⟨fun _ => trivial, ⟨_, Step.endLoan⟩, ?_⟩
    intro δ' hstep
    cases hstep
    refine ⟨rootBuf, ?_⟩
    constructor <;> (try dsimp only)
    · exact hc.heapBound
    · exact hc.rootBufBound
    · exact hc.rootBufInj
    · intro v hv
      have hne : v ≠ view := by intro heq; rw [heq, hkview] at hv; simp at hv
      rw [updateMap_ne _ _ hne]; exact hc.freshEnv v hv
    · exact hc.freshRoot
    · intro v kv hkv hnm
      by_cases hvv : v = view
      · subst hvv; simp at hnm
      · rw [setFn_ne _ _ hvv] at hnm
        rcases hc.notMovedHandle v kv hkv hnm with ⟨b, p, reg, db, henv, hdb, halive⟩
        exact ⟨b, p, reg, db, by simp [hvv, henv], hdb, halive⟩
    · intro v b p kv reg hv
      by_cases hvv : v = view
      · subst hvv; simp at hv
      · rw [updateMap_ne _ _ hvv] at hv
        exact hc.handleMatch v b p kv reg hv
    · exact hc.outUninitTracked
    · intro dl hdl
      rw [List.mem_filter] at hdl
      rcases hdl with ⟨hdl_in, hne_b⟩
      rcases hc.loansTracked dl hdl_in with ⟨sl, hsl, h1, h2, h3, h4⟩
      exact ⟨sl, List.mem_filter.mpr ⟨hsl, by rw [h1]; exact hne_b⟩, h1, h2, h3, h4⟩
    · intro dl hdl
      rw [List.mem_filter] at hdl
      exact hc.loanHolderKind dl hdl.1
    · intro v₁ v₂ b p₁ p₂ r₁ r₂ h1 h2
      have hv1 : v₁ ≠ view := by intro heq; rw [heq, updateMap_self] at h1; simp at h1
      have hv2 : v₂ ≠ view := by intro heq; rw [heq, updateMap_self] at h2; simp at h2
      rw [updateMap_ne _ _ hv1] at h1; rw [updateMap_ne _ _ hv2] at h2
      exact hc.uniqueOwner v₁ v₂ b p₁ p₂ r₁ r₂ h1 h2
    · intro v w b pv pw kw rv rw hv hw hne
      have hvv : v ≠ view := by intro heq; rw [heq, updateMap_self] at hv; simp at hv
      have hwv : w ≠ view := by intro heq; rw [heq, updateMap_self] at hw; simp at hw
      rw [updateMap_ne _ _ hvv] at hv; rw [updateMap_ne _ _ hwv] at hw
      rcases hc.nonOwnerProtected v w b pv pw kw rv rw hv hw hne with ⟨dl, hdl, h1, h2, h3⟩
      refine ⟨dl, List.mem_filter.mpr ⟨hdl, ?_⟩, h1, h2, h3⟩
      rw [h1]; exact bne_iff_ne.mpr hwv
    · intro bs dbs bo hdb halive hslot
      rcases hc.slotOwnedBuf bs dbs bo hdb halive hslot with
        ⟨dbo, hdbo, hlive, hns, hinit, hempty, hnoenv, hnorb, huniq⟩
      refine ⟨dbo, hdbo, hlive, hns, hinit, hempty, ?_, hnorb, huniq⟩
      intro v p kv r hv
      by_cases hvv : v = view
      · subst hvv; simp at hv
      · rw [updateMap_ne _ _ hvv] at hv; exact hnoenv v p kv r hv

  | @read v subpath k hkv hnm hinit hnc =>
    rcases hc.notMovedHandle v k hkv hnm with ⟨b, path, reg, db, henv, hdb, halive⟩
    rcases hc.handleMatch v b path k reg henv with
      ⟨db', hdb', _, _, hrbv, hpv, _, _, _, huninitv, _, _⟩
    rw [hdb] at hdb'; injection hdb' with h; subst h
    have hdb_init : db.initialized = true := by
      cases hi : db.initialized
      · have := huninitv hi; rw [hinit] at this; simp at this
      · rfl
    refine ⟨?_, ⟨_, Step.read⟩, ?_⟩
    · intro ρ
      refine ⟨b, path, k, reg, db, henv, hdb, halive, hdb_init, ?_⟩
      rw [← hpv]
      exact staticNoConflict_sound hc hrbv hnc ρ
    · intro δ' hstep; cases hstep; exact ⟨rootBuf, hc⟩

  | @write v subpath k hkv hnm hwrite hnc =>
    rcases hc.notMovedHandle v k hkv hnm with ⟨b, path, reg, db, henv, hdb, halive⟩
    rcases hc.handleMatch v b path k reg henv with
      ⟨db', hdb', _, _, hrbv, hpv, _, _, _, _, _, _⟩
    rw [hdb] at hdb'; injection hdb' with h; subst h
    refine ⟨?_, ⟨_, Step.write⟩, ?_⟩
    · intro ρ
      refine ⟨b, path, k, reg, db, henv, hdb, halive, hwrite, ?_⟩
      rw [← hpv]
      exact staticNoConflict_sound hc hrbv hnc ρ
    · intro δ' hstep; cases hstep; exact ⟨rootBuf, hc⟩

  | @initOut v hkv hnm hnc =>
    rcases hc.notMovedHandle v .out hkv hnm with ⟨b, path, reg, db, henv, hdb, halive⟩
    rcases hc.handleMatch v b path .out reg henv with
      ⟨db', hdb', _, _, hrbv, hpv, _, _, _, _, _, _⟩
    rw [hdb] at hdb'; injection hdb' with h; subst h
    refine ⟨?_, ⟨_, Step.initOut henv hdb⟩, ?_⟩
    · intro ρ
      refine ⟨b, path, reg, db, henv, hdb, halive, ?_⟩
      rw [← hpv]
      exact staticNoConflict_sound hc hrbv hnc ρ
    · intro δ' hstep
      cases hstep with
      | initOut henv' hdb' =>
        rw [henv] at henv'; injection henv' with h; injection h with hb hp _ hreg; subst hb hp hreg
        rw [hdb] at hdb'; injection hdb' with h; subst h
        refine ⟨rootBuf, ?_⟩
        constructor <;> (try dsimp only)
        · intro b' db' hdb'
          by_cases hb : b' = b
          · rw [hb]; exact hc.heapBound b db hdb
          · rw [updateMap_ne _ _ hb] at hdb'; exact hc.heapBound b' db' hdb'
        · exact hc.rootBufBound
        · exact hc.rootBufInj
        · exact hc.freshEnv
        · exact hc.freshRoot
        · intro w kw hkw hnmw
          rcases hc.notMovedHandle w kw hkw hnmw with ⟨bw, pw, regw, dbw, hw, hdbw, halivew⟩
          by_cases hbw : bw = b
          · subst bw
            rw [hdb] at hdbw; injection hdbw with h; subst h
            exact ⟨b, pw, regw, { db with initialized := true }, hw, by simp, halive⟩
          · exact ⟨bw, pw, regw, dbw, hw, by simp [hbw, hdbw], halivew⟩
        · intro w bw pw kw regw hw
          rcases hc.handleMatch w bw pw kw regw hw with
            ⟨dbw, hdbw, halivew, hkw, hrbw, hpw, hregw, hlocw, hownw, huninitw, hfullw, hemptyw⟩
          by_cases hbw : bw = b
          · subst bw
            rw [hdb] at hdbw; injection hdbw with h; subst h
            refine ⟨{ db with initialized := true }, by simp, halive, hkw, hrbw, hpw, hregw, hlocw,
              by intro hko; rcases hownw hko with ⟨h1, h2, h3, _, h5⟩; exact ⟨h1, h2, h3, rfl, h5⟩,
              by intro h; simp at h, hfullw, hemptyw⟩
          · have hrne : σ.rootOf w ≠ σ.rootOf v := by
              intro heq; rw [heq, hrbv] at hrbw; injection hrbw with h; exact hbw h.symm
            refine ⟨dbw, by simp [hbw, hdbw], halivew, hkw, hrbw, hpw, hregw, hlocw, hownw,
              by intro hu; simp [hrne, huninitw hu], hfullw, hemptyw⟩
        · intro b' db' hdb' horig hinit'
          by_cases hb : b' = b
          · subst b'; rw [updateMap_self] at hdb'; injection hdb' with h; rw [← h] at hinit'; simp at hinit'
          · rw [updateMap_ne _ _ hb] at hdb'
            rcases hc.outUninitTracked b' db' hdb' horig hinit' with ⟨w, hkw, hrbw, huw⟩
            have hrne : σ.rootOf w ≠ σ.rootOf v := by
              intro heq; rw [heq, hrbv] at hrbw; injection hrbw with h; exact hb h.symm
            exact ⟨w, hkw, hrbw, by simp [hrne, huw]⟩
        · exact hc.loansTracked
        · exact hc.loanHolderKind
        · exact hc.uniqueOwner
        · exact hc.nonOwnerProtected
        · intro bs dbs bo hdb' halive' hslot'
          have hget : ∃ dbs0, δ.heap bs = some dbs0 ∧ dbs0.status ≠ .freed ∧ dbs0.slot = .full bo := by
            by_cases hbs : bs = b
            · subst bs; rw [updateMap_self] at hdb'; injection hdb' with h; rw [← h] at halive' hslot'
              exact ⟨db, hdb, halive', hslot'⟩
            · rw [updateMap_ne _ _ hbs] at hdb'; exact ⟨dbs, hdb', halive', hslot'⟩
          rcases hget with ⟨dbs0, hdbs0, halive0, hslot0⟩
          rcases hc.slotOwnedBuf bs dbs0 bo hdbs0 halive0 hslot0 with
            ⟨dbo, hdbo, hliveo, hnso, hinito, hemptyo, hnoenv, hnorb, huniq⟩
          have hbone : bo ≠ b := by intro heq; subst heq; exact hnoenv v path .out reg henv
          refine ⟨dbo, by simp [hbone, hdbo], hliveo, hnso, hinito, hemptyo, hnoenv, hnorb, ?_⟩
          intro bs' dbs' hdb'' halive'' hslot''
          by_cases hbs' : bs' = b
          · subst bs'; rw [updateMap_self] at hdb''; injection hdb'' with h; rw [← h] at halive'' hslot''
            exact huniq b db hdb halive'' hslot''
          · rw [updateMap_ne _ _ hbs'] at hdb''; exact huniq bs' dbs' hdb'' halive'' hslot''

  | @storeOwn slot owner ks hkslot hkown hnms hnmo hwrite hrootne hslotempty hownempty hncslot hncown =>
    rcases hc.notMovedHandle slot ks hkslot hnms with ⟨bs, ps, regs, dbs, henvs, hdbs, halives⟩
    rcases hc.handleMatch slot bs ps ks regs henvs with
      ⟨dbs', hdbs', _, _, hrbs, hps, _, _, _, _, hfulls, _⟩
    rw [hdbs] at hdbs'; injection hdbs' with h; subst h
    rcases hc.notMovedHandle owner .owned hkown hnmo with ⟨bo, po, rego, dbo, henvo, hdbo, haliveo⟩
    rcases hc.handleMatch owner bo po .owned rego henvo with
      ⟨dbo', hdbo', _, _, hrbo, hpo, _, _, howno, _, hfullo, _⟩
    rw [hdbo] at hdbo'; injection hdbo' with h; subst h
    rcases howno rfl with ⟨hliveo, hpo_nil, hnso, hinito, _⟩
    subst hpo_nil
    have hbs_ne_bo : bs ≠ bo := by
      intro heq; subst heq
      exact hrootne (hc.rootBufInj (σ.rootOf slot) (σ.rootOf owner) bs hrbs hrbo)
    have hdbs_empty : dbs.slot = .empty := by
      cases hs : dbs.slot
      · rfl
      · have := hfulls (by simp [hs]); rw [hslotempty] at this; simp at this
    have hdbo_empty : dbo.slot = .empty := by
      cases hs : dbo.slot
      · rfl
      · have := hfullo (by simp [hs]); rw [hownempty] at this; simp at this
    have hno_loan_bo := no_active_loan_on_owned hc henvo (Or.inl rfl) hncown
    have hno_other_bo := no_other_handle_on_owned hc henvo (Or.inl rfl) hncown
    refine ⟨?_, ⟨_, Step.storeOwn henvs henvo hdbs⟩, ?_⟩
    · intro ρ
      refine ⟨bs, ps, ks, regs, dbs, bo, [], rego, dbo, henvs, henvo, hbs_ne_bo,
        hdbs, halives, hwrite, hdbs_empty, hdbo, hliveo, ?_, ?_⟩
      · rw [← hps]; exact staticNoConflict_sound hc hrbs hncslot ρ
      · rw [← hpo]; exact staticNoConflict_sound hc hrbo hncown ρ
    · intro δ' hstep
      cases hstep with
      | storeOwn henvs' henvo' hdbs' =>
        rw [henvs] at henvs'; injection henvs' with h; injection h with hbs1 hps1 hks1 hregs1
        subst hbs1 hps1 hks1 hregs1
        rw [henvo] at henvo'; injection henvo' with h; injection h with hbo1 hpo1 _ hrego1
        subst hbo1 hpo1 hrego1
        rw [hdbs] at hdbs'; injection hdbs' with h; subst h
        refine ⟨updateMap rootBuf (σ.rootOf owner) none, ?_⟩
        constructor <;> (try dsimp only)
        · intro b' db' hdb'
          by_cases hb : b' = bs
          · rw [hb]; exact hc.heapBound bs dbs hdbs
          · rw [updateMap_ne _ _ hb] at hdb'; exact hc.heapBound b' db' hdb'
        · intro r b' hrb'
          by_cases hr : r = σ.rootOf owner
          · rw [hr, updateMap_self] at hrb'; simp at hrb'
          · rw [updateMap_ne _ _ hr] at hrb'; exact hc.rootBufBound r b' hrb'
        · intro r₁ r₂ b' h1 h2
          have hr1 : r₁ ≠ σ.rootOf owner := by intro heq; rw [heq, updateMap_self] at h1; simp at h1
          have hr2 : r₂ ≠ σ.rootOf owner := by intro heq; rw [heq, updateMap_self] at h2; simp at h2
          rw [updateMap_ne _ _ hr1] at h1; rw [updateMap_ne _ _ hr2] at h2
          exact hc.rootBufInj r₁ r₂ b' h1 h2
        · intro v hv
          have hvo : v ≠ owner := by intro heq; rw [heq, hkown] at hv; simp at hv
          rw [updateMap_ne _ _ hvo]; exact hc.freshEnv v hv
        · intro v hv
          by_cases hvr : v = σ.rootOf owner
          · rw [hvr, updateMap_self]
          · rw [updateMap_ne _ _ hvr]; exact hc.freshRoot v hv
        · intro v kv hkv hnmv
          by_cases hvo : v = owner
          · subst hvo; simp at hnmv
          · rw [setFn_ne _ _ hvo] at hnmv
            rcases hc.notMovedHandle v kv hkv hnmv with ⟨bv, pv, regv, dbv, hv, hdbv, halivev⟩
            by_cases hbv : bv = bs
            · subst bv
              rw [hdbs] at hdbv; injection hdbv with h; subst h
              exact ⟨bs, pv, regv, { dbs with slot := .full bo }, by simp [hvo, hv], by simp, halives⟩
            · exact ⟨bv, pv, regv, dbv, by simp [hvo, hv], by simp [hbv, hdbv], halivev⟩
        · intro v bv pv kv regv hv
          by_cases hvo : v = owner
          · subst hvo; simp at hv
          · rw [updateMap_ne _ _ hvo] at hv
            rcases hc.handleMatch v bv pv kv regv hv with
              ⟨dbv, hdbv, halivev, hkv, hrbv, hpv, hregv, hlocv, hownv, huninitv, hfullv, hemptyv⟩
            have hbv_ne_bo : bv ≠ bo := by
              intro heq; subst heq; exact hvo (hno_other_bo v pv kv regv hv)
            have hrv_ne_ro : σ.rootOf v ≠ σ.rootOf owner := by
              intro heq; rw [heq, hrbo] at hrbv; injection hrbv with h; exact hbv_ne_bo h.symm
            by_cases hbv : bv = bs
            · subst bv
              rw [hdbs] at hdbv; injection hdbv with h; subst h
              have hrveq : σ.rootOf v = σ.rootOf slot := hc.rootBufInj (σ.rootOf v) (σ.rootOf slot) bs hrbv hrbs
              refine ⟨{ dbs with slot := .full bo }, by simp, halives, hkv, by simp [hrv_ne_ro, hrbv], hpv, hregv, hlocv,
                by intro hko
                   rcases hownv hko with ⟨hl, hp, hnsv, hi, hlv⟩
                   exact ⟨hl, hp, hnsv, hi, by simp [hvo, hlv]⟩,
                huninitv,
                by intro _; rw [hrveq]; simp,
                by intro h; simp at h⟩
            · have hrv_ne_rs : σ.rootOf v ≠ σ.rootOf slot := by
                intro heq; rw [heq, hrbs] at hrbv; injection hrbv with h; exact hbv h.symm
              refine ⟨dbv, by simp [hbv, hdbv], halivev, hkv, by simp [hrv_ne_ro, hrbv], hpv, hregv, hlocv,
                by intro hko
                   rcases hownv hko with ⟨hl, hp, hnsv, hi, hlv⟩
                   exact ⟨hl, hp, hnsv, hi, by simp [hvo, hlv]⟩,
                huninitv,
                by intro hf; simp [hrv_ne_rs, hfullv hf],
                by intro he; simp [hrv_ne_rs, hemptyv he]⟩
        · intro b' db' hdb' horig hinit'
          have hdb_orig : ∃ db0, δ.heap b' = some db0 ∧ db0.origin = .callerOut ∧ db0.initialized = false := by
            by_cases hb : b' = bs
            · subst hb; rw [updateMap_self] at hdb'; injection hdb' with h; rw [← h] at horig hinit'
              exact ⟨dbs, hdbs, horig, hinit'⟩
            · rw [updateMap_ne _ _ hb] at hdb'; exact ⟨db', hdb', horig, hinit'⟩
          rcases hdb_orig with ⟨db0, hdb0, horig0, hinit0⟩
          rcases hc.outUninitTracked b' db0 hdb0 horig0 hinit0 with ⟨w, hkw, hrbw, huw⟩
          have hrw_ne_ro : σ.rootOf w ≠ σ.rootOf owner := by
            intro heq; rw [heq, hrbo] at hrbw; injection hrbw with h; subst h
            rw [hdbo] at hdb0; injection hdb0 with h2; rw [← h2] at hinit0; rw [hinito] at hinit0; simp at hinit0
          exact ⟨w, hkw, by simp [hrw_ne_ro, hrbw], huw⟩
        · intro dl hdl
          rcases hc.loansTracked dl hdl with ⟨sl, hsl, h1, h2, h3, h4⟩
          have hrne : sl.root ≠ σ.rootOf owner := by
            intro heq; rw [heq, hrbo] at h2; injection h2 with h
            exact hno_loan_bo dl hdl h.symm
          exact ⟨sl, hsl, h1, by simp [hrne, h2], h3, h4⟩
        · exact hc.loanHolderKind
        · intro v₁ v₂ b' p₁ p₂ r₁ r₂ h1 h2
          have hv1 : v₁ ≠ owner := by intro heq; rw [heq, updateMap_self] at h1; simp at h1
          have hv2 : v₂ ≠ owner := by intro heq; rw [heq, updateMap_self] at h2; simp at h2
          rw [updateMap_ne _ _ hv1] at h1; rw [updateMap_ne _ _ hv2] at h2
          exact hc.uniqueOwner v₁ v₂ b' p₁ p₂ r₁ r₂ h1 h2
        · intro v w b' pv pw kw rv rw hv hw hne
          have hvo : v ≠ owner := by intro heq; rw [heq, updateMap_self] at hv; simp at hv
          have hwo : w ≠ owner := by intro heq; rw [heq, updateMap_self] at hw; simp at hw
          rw [updateMap_ne _ _ hvo] at hv; rw [updateMap_ne _ _ hwo] at hw
          exact hc.nonOwnerProtected v w b' pv pw kw rv rw hv hw hne
        · intro bs' dbs' bo' hdb' halive' hslot'
          by_cases hbs' : bs' = bs
          · subst bs'
            rw [updateMap_self] at hdb'; injection hdb' with h; rw [← h] at hslot'
            injection hslot' with hbo'; subst hbo'
            refine ⟨dbo, by simp [hbs_ne_bo.symm, hdbo], hliveo, hnso, hinito, hdbo_empty, ?_, ?_, ?_⟩
            · intro v p k r hv
              by_cases hvo : v = owner
              · subst hvo; simp at hv
              · rw [updateMap_ne _ _ hvo] at hv; exact hvo (hno_other_bo v p k r hv)
            · intro r hr
              by_cases hro : r = σ.rootOf owner
              · rw [hro, updateMap_self] at hr; simp at hr
              · rw [updateMap_ne _ _ hro] at hr
                exact hro (hc.rootBufInj r (σ.rootOf owner) bo hr hrbo)
            · intro bs'' dbs'' hdb'' halive'' hslot''
              by_cases hbs'' : bs'' = bs
              · exact hbs''
              · rw [updateMap_ne _ _ hbs''] at hdb''
                rcases hc.slotOwnedBuf bs'' dbs'' bo hdb'' halive'' hslot'' with ⟨_, _, _, _, _, _, hnoenv, _, _⟩
                exact False.elim (hnoenv owner [] .owned rego henvo)
          · rw [updateMap_ne _ _ hbs'] at hdb'
            rcases hc.slotOwnedBuf bs' dbs' bo' hdb' halive' hslot' with
              ⟨dbo', hdbo', hlive', hns', hinit', hempty', hnoenv', hnorb', huniq'⟩
            have hbo'_ne_bs : bo' ≠ bs := by intro heq; subst heq; exact hnoenv' slot ps ks regs henvs
            have hbo'_ne_bo : bo' ≠ bo := by intro heq; subst heq; exact hnoenv' owner [] .owned rego henvo
            refine ⟨dbo', by simp [hbo'_ne_bs, hdbo'], hlive', hns', hinit', hempty', ?_, ?_, ?_⟩
            · intro v p k r hv
              by_cases hvo : v = owner
              · subst hvo; simp at hv
              · rw [updateMap_ne _ _ hvo] at hv; exact hnoenv' v p k r hv
            · intro r hr
              by_cases hro : r = σ.rootOf owner
              · rw [hro, updateMap_self] at hr; simp at hr
              · rw [updateMap_ne _ _ hro] at hr; exact hnorb' r hr
            · intro bs'' dbs'' hdb'' halive'' hslot''
              by_cases hbs'' : bs'' = bs
              · subst hbs''; rw [updateMap_self] at hdb''; injection hdb'' with h; rw [← h] at hslot''
                injection hslot'' with heq; exact absurd heq.symm hbo'_ne_bo
              · rw [updateMap_ne _ _ hbs''] at hdb''; exact huniq' bs'' dbs'' hdb'' halive'' hslot''

  | @loadOwn dst slot ks hfresh hkslot hnms hwrite hnotempty hncslot =>
    rcases hc.notMovedHandle slot ks hkslot hnms with ⟨bs, ps, regs, dbs, henvs, hdbs, halives⟩
    rcases hc.handleMatch slot bs ps ks regs henvs with
      ⟨dbs', hdbs', _, _, hrbs, hps, _, _, _, _, _, hemptys⟩
    rw [hdbs] at hdbs'; injection hdbs' with h; subst h
    have hslot_full : ∃ bo, dbs.slot = .full bo := by
      cases hs : dbs.slot with
      | empty => have := hemptys hs; rw [hnotempty] at this; simp at this
      | full bo => exact ⟨bo, rfl⟩
    rcases hslot_full with ⟨bo, hslot_eq⟩
    rcases hc.slotOwnedBuf bs dbs bo hdbs halives hslot_eq with
      ⟨dbo, hdbo, hliveo, hnso, hinito, hemptyo, hnoenv_bo, hnorb_bo, huniq_bo⟩
    have hdst_ne_rs : dst ≠ σ.rootOf slot := by
      intro heq; have := hc.freshRoot dst hfresh; rw [heq] at this; rw [this] at hrbs; simp at hrbs
    have hbo_ne_bs : bo ≠ bs := by intro heq; subst heq; exact hnoenv_bo slot ps ks regs henvs
    have hfresh_rb : rootBuf dst = none := hc.freshRoot dst hfresh
    refine ⟨?_, ⟨_, Step.loadOwn henvs hdbs hslot_eq⟩, ?_⟩
    · intro ρ
      refine ⟨bs, ps, ks, regs, dbs, bo, dbo, henvs, hdbs, halives, hwrite, hslot_eq, hdbo, hliveo, ?_⟩
      rw [← hps]; exact staticNoConflict_sound hc hrbs hncslot ρ
    · intro δ' hstep
      cases hstep with
      | loadOwn henvs' hdbs' hslot' =>
        rw [henvs] at henvs'; injection henvs' with h; injection h with hbs1 hps1 hks1 hregs1
        subst hbs1 hps1 hks1 hregs1
        rw [hdbs] at hdbs'; injection hdbs' with h; subst h
        rw [hslot_eq] at hslot'; injection hslot' with hbo1; subst hbo1
        refine ⟨updateMap rootBuf dst (some bo), ?_⟩
        constructor <;> (try dsimp only)
        · intro b' db' hdb'
          by_cases hb : b' = bs
          · rw [hb]; exact hc.heapBound bs dbs hdbs
          · rw [updateMap_ne _ _ hb] at hdb'; exact hc.heapBound b' db' hdb'
        · intro r b' hrb'
          by_cases hr : r = dst
          · rw [hr, updateMap_self] at hrb'; injection hrb' with h; subst h; exact hc.heapBound bo dbo hdbo
          · rw [updateMap_ne _ _ hr] at hrb'; exact hc.rootBufBound r b' hrb'
        · intro r₁ r₂ b' h1 h2
          by_cases hr1 : r₁ = dst <;> by_cases hr2 : r₂ = dst
          · rw [hr1, hr2]
          · rw [hr1, updateMap_self] at h1; injection h1 with hb; subst hb
            rw [updateMap_ne _ _ hr2] at h2; exact False.elim (hnorb_bo r₂ h2)
          · rw [hr2, updateMap_self] at h2; injection h2 with hb; subst hb
            rw [updateMap_ne _ _ hr1] at h1; exact False.elim (hnorb_bo r₁ h1)
          · rw [updateMap_ne _ _ hr1] at h1; rw [updateMap_ne _ _ hr2] at h2
            exact hc.rootBufInj r₁ r₂ b' h1 h2
        · intro v hv
          by_cases hvd : v = dst
          · rw [hvd, updateMap_self] at hv; simp at hv
          · rw [updateMap_ne _ _ hvd] at hv ⊢; exact hc.freshEnv v hv
        · intro v hv
          by_cases hvd : v = dst
          · rw [hvd, updateMap_self] at hv; simp at hv
          · rw [updateMap_ne _ _ hvd] at hv ⊢; exact hc.freshRoot v hv
        · intro v kv hkv hnmv
          by_cases hvd : v = dst
          · subst hvd
            rw [updateMap_self] at hkv; injection hkv with hk; subst hk
            exact ⟨bo, [], none, dbo, by simp, by simp [hbo_ne_bs, hdbo], by simp [hliveo]⟩
          · rw [updateMap_ne _ _ hvd] at hkv; rw [setFn_ne _ _ hvd] at hnmv
            rcases hc.notMovedHandle v kv hkv hnmv with ⟨bv, pv, regv, dbv, hv, hdbv, halivev⟩
            by_cases hbv : bv = bs
            · subst bv; rw [hdbs] at hdbv; injection hdbv with h; subst h
              exact ⟨bs, pv, regv, { dbs with slot := .empty }, by simp [hvd, hv], by simp, halives⟩
            · exact ⟨bv, pv, regv, dbv, by simp [hvd, hv], by simp [hbv, hdbv], halivev⟩
        · intro v bv pv kv regv hv
          by_cases hvd : v = dst
          · subst hvd
            rw [updateMap_self] at hv
            injection hv with h; injection h with hbv hpv hkv hregv; subst hbv hpv hkv hregv
            refine ⟨dbo, by simp [hbo_ne_bs, hdbo], by simp [hliveo], by simp, by simp, by simp, by simp,
              by intro _ _; simp,
              by intro _; exact ⟨hliveo, rfl, hnso, hinito, by simp⟩,
              by intro hu; rw [hinito] at hu; simp at hu,
              by intro hf; rw [hemptyo] at hf; simp at hf,
              by intro _; simp⟩
          · rw [updateMap_ne _ _ hvd] at hv
            rcases hc.handleMatch v bv pv kv regv hv with
              ⟨dbv, hdbv, halivev, hkv, hrbv, hpv, hregv, hlocv, hownv, huninitv, hfullv, hemptyv⟩
            have hrv_ne_dst : σ.rootOf v ≠ dst := by
              intro heq; rw [heq, hfresh_rb] at hrbv; simp at hrbv
            by_cases hbv : bv = bs
            · subst bv; rw [hdbs] at hdbv; injection hdbv with h; subst h
              have hrveq : σ.rootOf v = σ.rootOf slot := hc.rootBufInj (σ.rootOf v) (σ.rootOf slot) bs hrbv hrbs
              refine ⟨{ dbs with slot := .empty }, by simp, halives, by simp [hvd, hkv], by simp [hvd, hrv_ne_dst, hrbv],
                by simp [hvd, hpv], by simp [hvd, hregv],
                by intro hl hnl; simp [hvd, hlocv hl hnl],
                by intro hko
                   rcases hownv hko with ⟨hl, hp, hnsv, hi, hlv⟩
                   exact ⟨hl, hp, hnsv, hi, by simp [hvd, hlv]⟩,
                by intro hu; simp [hvd, hrv_ne_dst, huninitv hu],
                by intro hf; simp at hf,
                by intro _; rw [setFn_ne _ _ hvd, hrveq, setFn_ne _ _ hdst_ne_rs.symm, setFn_self]⟩
            · have hrv_ne_rs : σ.rootOf v ≠ σ.rootOf slot := by
                intro heq; rw [heq, hrbs] at hrbv; injection hrbv with h; exact hbv h.symm
              refine ⟨dbv, by simp [hbv, hdbv], halivev, by simp [hvd, hkv], by simp [hvd, hrv_ne_dst, hrbv],
                by simp [hvd, hpv], by simp [hvd, hregv],
                by intro hl hnl; simp [hvd, hlocv hl hnl],
                by intro hko
                   rcases hownv hko with ⟨hl, hp, hnsv, hi, hlv⟩
                   exact ⟨hl, hp, hnsv, hi, by simp [hvd, hlv]⟩,
                by intro hu; simp [hvd, hrv_ne_dst, huninitv hu],
                by intro hf; simp [hvd, hrv_ne_dst, hrv_ne_rs, hfullv hf],
                by intro he; simp [hvd, hrv_ne_dst, hrv_ne_rs, hemptyv he]⟩
        · intro b' db' hdb' horig hinit'
          have hdb_orig : ∃ db0, δ.heap b' = some db0 ∧ db0.origin = .callerOut ∧ db0.initialized = false := by
            by_cases hb : b' = bs
            · subst hb; rw [updateMap_self] at hdb'; injection hdb' with h; rw [← h] at horig hinit'
              exact ⟨dbs, hdbs, horig, hinit'⟩
            · rw [updateMap_ne _ _ hb] at hdb'; exact ⟨db', hdb', horig, hinit'⟩
          rcases hdb_orig with ⟨db0, hdb0, horig0, hinit0⟩
          rcases hc.outUninitTracked b' db0 hdb0 horig0 hinit0 with ⟨w, hkw, hrbw, huw⟩
          have hwd : w ≠ dst := by intro heq; rw [heq, hfresh] at hkw; simp at hkw
          have hrw : σ.rootOf w ≠ dst := by intro heq; rw [heq, hfresh_rb] at hrbw; simp at hrbw
          exact ⟨w, by simp [hwd, hkw], by simp [hwd, hrw, hrbw], by simp [hwd, hrw, huw]⟩
        · intro dl hdl
          rcases hc.loansTracked dl hdl with ⟨sl, hsl, h1, h2, h3, h4⟩
          have hrne : sl.root ≠ dst := by intro heq; rw [heq, hfresh_rb] at h2; simp at h2
          exact ⟨sl, hsl, h1, by simp [hrne, h2], h3, h4⟩
        · intro dl hdl
          have hk := hc.loanHolderKind dl hdl
          have hne : dl.holder ≠ dst := by intro heq; rw [heq, hfresh] at hk; simp at hk
          simp [hne, hk]
        · intro v₁ v₂ b' p₁ p₂ r₁ r₂ h1 h2
          by_cases hv1 : v₁ = dst <;> by_cases hv2 : v₂ = dst
          · rw [hv1, hv2]
          · rw [hv1, updateMap_self] at h1; injection h1 with h; injection h with hb'; subst hb'
            rw [updateMap_ne _ _ hv2] at h2; exact False.elim (hnoenv_bo v₂ p₂ .owned r₂ h2)
          · rw [hv2, updateMap_self] at h2; injection h2 with h; injection h with hb'; subst hb'
            rw [updateMap_ne _ _ hv1] at h1; exact False.elim (hnoenv_bo v₁ p₁ .owned r₁ h1)
          · rw [updateMap_ne _ _ hv1] at h1; rw [updateMap_ne _ _ hv2] at h2
            exact hc.uniqueOwner v₁ v₂ b' p₁ p₂ r₁ r₂ h1 h2
        · intro v w b' pv pw kw rv rw hv hw hne
          by_cases hvd : v = dst
          · subst hvd; rw [updateMap_self] at hv; injection hv with h; injection h with hb'; subst hb'
            rw [updateMap_ne _ _ hne] at hw; exact False.elim (hnoenv_bo w pw kw rw hw)
          · rw [updateMap_ne _ _ hvd] at hv
            by_cases hwd : w = dst
            · subst hwd; rw [updateMap_self] at hw; injection hw with h; injection h with hb'; subst hb'
              exact False.elim (hnoenv_bo v pv .owned rv hv)
            · rw [updateMap_ne _ _ hwd] at hw
              exact hc.nonOwnerProtected v w b' pv pw kw rv rw hv hw hne
        · intro bs' dbs' bo' hdb' halive' hslot'
          by_cases hbs' : bs' = bs
          · subst hbs'; rw [updateMap_self] at hdb'; injection hdb' with h; rw [← h] at hslot'; simp at hslot'
          · rw [updateMap_ne _ _ hbs'] at hdb'
            rcases hc.slotOwnedBuf bs' dbs' bo' hdb' halive' hslot' with
              ⟨dbo', hdbo', hlive', hns', hinit', hempty', hnoenv', hnorb', huniq'⟩
            have hbo'_ne_bs : bo' ≠ bs := by intro heq; subst heq; exact hnoenv' slot ps ks regs henvs
            have hbo'_ne_bo : bo' ≠ bo := by
              intro heq; subst heq; exact hbs' (huniq_bo bs' dbs' hdb' halive' hslot')
            refine ⟨dbo', by simp [hbo'_ne_bs, hdbo'], hlive', hns', hinit', hempty', ?_, ?_, ?_⟩
            · intro v p k r hv
              by_cases hvd : v = dst
              · rw [hvd, updateMap_self] at hv; injection hv with h; injection h with hb; exact hbo'_ne_bo hb.symm
              · rw [updateMap_ne _ _ hvd] at hv; exact hnoenv' v p k r hv
            · intro r hr
              by_cases hrd : r = dst
              · rw [hrd, updateMap_self] at hr; injection hr with hb; exact hbo'_ne_bo hb.symm
              · rw [updateMap_ne _ _ hrd] at hr; exact hnorb' r hr
            · intro bs'' dbs'' hdb'' halive'' hslot''
              by_cases hbs'' : bs'' = bs
              · subst hbs''; rw [updateMap_self] at hdb''; injection hdb'' with h; rw [← h] at hslot''; simp at hslot''
              · rw [updateMap_ne _ _ hbs''] at hdb''; exact huniq' bs'' dbs'' hdb'' halive'' hslot''

  | @dealloc v hkv hnm hempty hnc =>
    rcases hc.notMovedHandle v .owned hkv hnm with ⟨b, path, reg, db, henv, hdb, _⟩
    rcases hc.handleMatch v b path .owned reg henv with
      ⟨db', hdb', _, _, hrbv, hpv, _, _, hownv, _, hfullv, _⟩
    rw [hdb] at hdb'; injection hdb' with h; subst h
    rcases hownv rfl with ⟨hlive, hpath_nil, hns, hinit, _⟩
    subst hpath_nil
    have hdb_empty : db.slot = .empty := by
      cases hs : db.slot
      · rfl
      · have := hfullv (by simp [hs]); rw [hempty] at this; simp at this
    have hno_other := no_other_handle_on_owned hc henv (Or.inr rfl) hnc
    refine ⟨?_, ⟨_, Step.dealloc henv hdb⟩, ?_⟩
    · intro ρ
      refine ⟨b, [], reg, db, henv, hdb, hlive, hns, hdb_empty, ?_⟩
      rw [← hpv]; exact staticNoConflict_sound hc hrbv hnc ρ
    · intro δ' hstep
      cases hstep with
      | dealloc henv' hdb' =>
        rw [henv] at henv'; injection henv' with h; injection h with hb hp _ hreg; subst hb hp hreg
        rw [hdb] at hdb'; injection hdb' with h; subst h
        refine ⟨rootBuf, ?_⟩
        constructor <;> (try dsimp only)
        · intro b' db' hdb'
          by_cases hb : b' = b
          · rw [hb]; exact hc.heapBound b db hdb
          · rw [updateMap_ne _ _ hb] at hdb'; exact hc.heapBound b' db' hdb'
        · exact hc.rootBufBound
        · exact hc.rootBufInj
        · intro w hw
          have hne : w ≠ v := by intro heq; rw [heq, hkv] at hw; simp at hw
          rw [updateMap_ne _ _ hne]; exact hc.freshEnv w hw
        · exact hc.freshRoot
        · intro w kw hkw hnmw
          by_cases hwv : w = v
          · subst hwv; simp at hnmw
          · rw [setFn_ne _ _ hwv] at hnmw
            rcases hc.notMovedHandle w kw hkw hnmw with ⟨bw, pw, regw, dbw, hw, hdbw, halivew⟩
            have hbw : bw ≠ b := by intro heq; subst heq; exact hwv (hno_other w pw kw regw hw)
            exact ⟨bw, pw, regw, dbw, by simp [hwv, hw], by simp [hbw, hdbw], halivew⟩
        · intro w bw pw kw regw hw
          by_cases hwv : w = v
          · subst hwv; simp at hw
          · rw [updateMap_ne _ _ hwv] at hw
            have hbw : bw ≠ b := by intro heq; subst heq; exact hwv (hno_other w pw kw regw hw)
            rcases hc.handleMatch w bw pw kw regw hw with
              ⟨dbw, hdbw, halivew, hkw, hrbw, hpw, hregw, hlocw, hownw, huninitw, hfullw, hemptyw⟩
            refine ⟨dbw, by simp [hbw, hdbw], halivew, hkw, hrbw, hpw, hregw, hlocw,
              by intro hko
                 rcases hownw hko with ⟨hl, hp, hnsw, hi, hlv⟩
                 exact ⟨hl, hp, hnsw, hi, by simp [hwv, hlv]⟩,
              huninitw, hfullw, hemptyw⟩
        · intro b' db' hdb' horig hinit'
          by_cases hb : b' = b
          · subst hb; rw [updateMap_self] at hdb'; injection hdb' with h; rw [← h] at hinit'; rw [hinit] at hinit'; simp at hinit'
          · rw [updateMap_ne _ _ hb] at hdb'; exact hc.outUninitTracked b' db' hdb' horig hinit'
        · exact hc.loansTracked
        · exact hc.loanHolderKind
        · intro v₁ v₂ b' p₁ p₂ r₁ r₂ h1 h2
          have hv1 : v₁ ≠ v := by intro heq; rw [heq, updateMap_self] at h1; simp at h1
          have hv2 : v₂ ≠ v := by intro heq; rw [heq, updateMap_self] at h2; simp at h2
          rw [updateMap_ne _ _ hv1] at h1; rw [updateMap_ne _ _ hv2] at h2
          exact hc.uniqueOwner v₁ v₂ b' p₁ p₂ r₁ r₂ h1 h2
        · intro v₁ w b' pv pw kw rv rw hv1 hw hne
          have h1v : v₁ ≠ v := by intro heq; rw [heq, updateMap_self] at hv1; simp at hv1
          have hwv : w ≠ v := by intro heq; rw [heq, updateMap_self] at hw; simp at hw
          rw [updateMap_ne _ _ h1v] at hv1; rw [updateMap_ne _ _ hwv] at hw
          exact hc.nonOwnerProtected v₁ w b' pv pw kw rv rw hv1 hw hne
        · intro bs dbs bo hdb' halive' hslot'
          by_cases hbs : bs = b
          · subst hbs; rw [updateMap_self] at hdb'; injection hdb' with h; rw [← h] at halive'; simp at halive'
          · rw [updateMap_ne _ _ hbs] at hdb'
            rcases hc.slotOwnedBuf bs dbs bo hdb' halive' hslot' with
              ⟨dbo, hdbo, hliveo, hnso, hinito, hemptyo, hnoenv, hnorb, huniq⟩
            have hbo : bo ≠ b := by intro heq; subst heq; exact hnoenv v [] .owned reg henv
            refine ⟨dbo, by simp [hbo, hdbo], hliveo, hnso, hinito, hemptyo, ?_, hnorb, ?_⟩
            · intro w p k r hw
              by_cases hwv : w = v
              · subst hwv; simp at hw
              · rw [updateMap_ne _ _ hwv] at hw; exact hnoenv w p k r hw
            · intro bs' dbs' hdb'' halive'' hslot''
              by_cases hbs' : bs' = b
              · subst hbs'; rw [updateMap_self] at hdb''; injection hdb'' with h; rw [← h] at halive''; simp at halive''
              · rw [updateMap_ne _ _ hbs'] at hdb''; exact huniq bs' dbs' hdb'' halive'' hslot''

  | @leak dst src hfresh hksrc hnm hempty hnc =>
    rcases hc.notMovedHandle src .owned hksrc hnm with ⟨b, path, reg, db, henv, hdb, _⟩
    rcases hc.handleMatch src b path .owned reg henv with
      ⟨db', hdb', _, _, hrbs, hps, _, _, howns, huninits, hfulls, hemptys⟩
    rw [hdb] at hdb'; injection hdb' with h; subst h
    rcases howns rfl with ⟨hlive, hpath_nil, hns, hinit, _⟩
    subst hpath_nil
    have hdb_empty : db.slot = .empty := by
      cases hs : db.slot
      · rfl
      · have := hfulls (by simp [hs]); rw [hempty] at this; simp at this
    have hno_other := no_other_handle_on_owned hc henv (Or.inl rfl) hnc
    refine ⟨?_, ⟨_, Step.leak henv hdb⟩, ?_⟩
    · intro ρ
      refine ⟨b, [], reg, db, henv, hdb, hlive, hns, hdb_empty, ?_⟩
      rw [← hps]; exact staticNoConflict_sound hc hrbs hnc ρ
    · intro δ' hstep
      cases hstep with
      | leak henv' hdb' =>
        rw [henv] at henv'; injection henv' with h; injection h with hb hp _ hreg; subst hb hp hreg
        rw [hdb] at hdb'; injection hdb' with h; subst h
        refine ⟨rootBuf, ?_⟩
        constructor <;> (try dsimp only)
        · intro b' db' hdb'
          by_cases hb : b' = b
          · rw [hb]; exact hc.heapBound b db hdb
          · rw [updateMap_ne _ _ hb] at hdb'; exact hc.heapBound b' db' hdb'
        · exact hc.rootBufBound
        · exact hc.rootBufInj
        · intro v hv
          by_cases hvd : v = dst
          · rw [hvd, updateMap_self] at hv; simp at hv
          · rw [updateMap_ne _ _ hvd] at hv
            have hvs : v ≠ src := by intro heq; rw [heq, hksrc] at hv; simp at hv
            simp [hvd, hvs, hc.freshEnv v hv]
        · intro v hv
          by_cases hvd : v = dst
          · rw [hvd, updateMap_self] at hv; simp at hv
          · rw [updateMap_ne _ _ hvd] at hv; exact hc.freshRoot v hv
        · intro v k hkv hnmv
          by_cases hvd : v = dst
          · subst hvd
            rw [updateMap_self] at hkv; injection hkv with hk; subst hk
            exact ⟨b, [], none, { db with status := .leaked }, by simp, by simp, by simp⟩
          · rw [updateMap_ne _ _ hvd] at hkv; rw [setFn_ne _ _ hvd] at hnmv
            by_cases hvs : v = src
            · subst hvs; simp at hnmv
            · rw [setFn_ne _ _ hvs] at hnmv
              rcases hc.notMovedHandle v k hkv hnmv with ⟨bv, pv, regv, dbv, hv, hdbv, halivev⟩
              have hbv : bv ≠ b := by intro heq; subst heq; exact hvs (hno_other v pv k regv hv)
              exact ⟨bv, pv, regv, dbv, by simp [hvd, hvs, hv], by simp [hbv, hdbv], halivev⟩
        · intro v bv pv kv regv hv
          by_cases hvd : v = dst
          · subst hvd
            rw [updateMap_self] at hv
            injection hv with h; injection h with hbv hpv hkv hregv; subst hbv hpv hkv hregv
            refine ⟨{ db with status := .leaked }, by simp, by simp, by simp, by simp [hrbs], by simp [hps], by simp,
              by intro _ hnl; exact False.elim (hnl rfl),
              by intro h; simp at h,
              by intro hu; simp at hu; rw [hinit] at hu; simp at hu,
              by intro hf; simp at hf; rw [hdb_empty] at hf; exact False.elim (hf rfl),
              by intro he; simp [hemptys he]⟩
          · rw [updateMap_ne _ _ hvd] at hv
            by_cases hvs : v = src
            · subst hvs; simp at hv
            · rw [updateMap_ne _ _ hvs] at hv
              have hbv : bv ≠ b := by intro heq; subst heq; exact hvs (hno_other v pv kv regv hv)
              rcases hc.handleMatch v bv pv kv regv hv with
                ⟨dbv, hdbv, halivev, hkv, hrbv, hpv, hregv, hlocv, hownv, huninitv, hfullv, hemptyv⟩
              refine ⟨dbv, by simp [hbv, hdbv], halivev, by simp [hvd, hkv], by simp [hvd, hrbv],
                by simp [hvd, hpv], by simp [hvd, hregv],
                by intro hl hnl; simp [hvd, hlocv hl hnl],
                by intro hko
                   rcases hownv hko with ⟨hl, hp, hnsv, hi, hlv⟩
                   exact ⟨hl, hp, hnsv, hi, by simp [hvd, hvs, hlv]⟩,
                by intro hu; simp [hvd, huninitv hu],
                by intro hf; simp [hvd, hfullv hf],
                by intro he; simp [hvd, hemptyv he]⟩
        · intro b' db' hdb' horig hinit'
          by_cases hb : b' = b
          · subst hb; rw [updateMap_self] at hdb'; injection hdb' with h; rw [← h] at hinit'; rw [hinit] at hinit'; simp at hinit'
          · rw [updateMap_ne _ _ hb] at hdb'
            rcases hc.outUninitTracked b' db' hdb' horig hinit' with ⟨w, hkw, hrbw, huw⟩
            have hwd : w ≠ dst := by intro heq; rw [heq, hfresh] at hkw; simp at hkw
            exact ⟨w, by simp [hwd, hkw], by simp [hwd, hrbw], by simp [hwd, huw]⟩
        · exact hc.loansTracked
        · intro dl hdl
          have hk := hc.loanHolderKind dl hdl
          have hne : dl.holder ≠ dst := by intro heq; rw [heq, hfresh] at hk; simp at hk
          simp [hne, hk]
        · intro v₁ v₂ b' p₁ p₂ r₁ r₂ h1 h2
          have hv1 : v₁ ≠ dst := by intro heq; rw [heq, updateMap_self] at h1; simp at h1
          have hv2 : v₂ ≠ dst := by intro heq; rw [heq, updateMap_self] at h2; simp at h2
          rw [updateMap_ne _ _ hv1] at h1; rw [updateMap_ne _ _ hv2] at h2
          have h1s : v₁ ≠ src := by intro heq; rw [heq, updateMap_self] at h1; simp at h1
          have h2s : v₂ ≠ src := by intro heq; rw [heq, updateMap_self] at h2; simp at h2
          rw [updateMap_ne _ _ h1s] at h1; rw [updateMap_ne _ _ h2s] at h2
          exact hc.uniqueOwner v₁ v₂ b' p₁ p₂ r₁ r₂ h1 h2
        · intro v w b' pv pw kw rv rw hv hw hne
          have hvd : v ≠ dst := by intro heq; rw [heq, updateMap_self] at hv; simp at hv
          rw [updateMap_ne _ _ hvd] at hv
          have hvs : v ≠ src := by intro heq; rw [heq, updateMap_self] at hv; simp at hv
          rw [updateMap_ne _ _ hvs] at hv
          by_cases hwd : w = dst
          · subst hwd; rw [updateMap_self] at hw; injection hw with h; injection h with hb'; subst hb'
            exact absurd (hno_other v pv .owned rv hv) hvs
          · rw [updateMap_ne _ _ hwd] at hw
            have hws : w ≠ src := by intro heq; rw [heq, updateMap_self] at hw; simp at hw
            rw [updateMap_ne _ _ hws] at hw
            exact hc.nonOwnerProtected v w b' pv pw kw rv rw hv hw hne
        · intro bs dbs bo hdb' halive' hslot'
          by_cases hbs : bs = b
          · subst hbs; rw [updateMap_self] at hdb'; injection hdb' with h; rw [← h] at hslot'
            rw [hdb_empty] at hslot'; simp at hslot'
          · rw [updateMap_ne _ _ hbs] at hdb'
            rcases hc.slotOwnedBuf bs dbs bo hdb' halive' hslot' with
              ⟨dbo, hdbo, hliveo, hnso, hinito, hemptyo, hnoenv, hnorb, huniq⟩
            have hbo : bo ≠ b := by intro heq; subst heq; exact hnoenv src [] .owned reg henv
            refine ⟨dbo, by simp [hbo, hdbo], hliveo, hnso, hinito, hemptyo, ?_, hnorb, ?_⟩
            · intro v p k r hv
              by_cases hvd : v = dst
              · rw [hvd, updateMap_self] at hv; injection hv with h; injection h with hb; exact hbo hb.symm
              · rw [updateMap_ne _ _ hvd] at hv
                by_cases hvs : v = src
                · subst hvs; simp at hv
                · rw [updateMap_ne _ _ hvs] at hv; exact hnoenv v p k r hv
            · intro bs' dbs' hdb'' halive'' hslot''
              by_cases hbs' : bs' = b
              · subst hbs'; rw [updateMap_self] at hdb''; injection hdb'' with h; rw [← h] at hslot''
                rw [hdb_empty] at hslot''; simp at hslot''
              · rw [updateMap_ne _ _ hbs'] at hdb''; exact huniq bs' dbs' hdb'' halive'' hslot''

/-! ### Multi-Step Program Soundness & Return Soundness -/

/-- All-paths dynamic safety predicate: every instruction executed along any dynamic control-flow
path of `prog` starting from `δ` satisfies `SafeInstr ρ` at the concrete state in which it executes. -/
inductive SafeExec (ρ : BaseId → Int) : DynState → List Instr → Prop where
  | nil {δ} : SafeExec ρ δ []
  | cons {δ i rest} :
      SafeInstr ρ δ i →
      (∃ δ', Step δ i δ') →
      (∀ δ', Step δ i δ' → SafeExec ρ δ' rest) →
      SafeExec ρ δ (i :: rest)
  | branch {δ tBody eBody rest} :
      SafeExec ρ δ tBody →
      SafeExec ρ δ eBody →
      (∀ δ', Steps δ tBody δ' → SafeExec ρ δ' rest) →
      (∀ δ', Steps δ eBody δ' → SafeExec ρ δ' rest) →
      SafeExec ρ δ (.branch tBody eBody :: rest)

/-- **Theorem (Multi-Step Program Soundness — Safety + Preservation)**:
For any verified program `CheckProg σ₁ prog σ₂` and any dynamic state `δ₁` consistent with `σ₁`:
1. Every instruction on **every** dynamic branch path executes without any memory-safety UB
   under **every** runtime symbolic base valuation `ρ : BaseId → Int` (`SafeExec ρ δ₁ prog`).
2. Every completed execution `Steps δ₁ prog δ₂` ends in a state `Consistent σ₂ δ₂`. -/
theorem prog_soundness {σ₁ σ₂ prog} (hchk : CheckProg σ₁ prog σ₂) :
    ∀ {δ₁}, Consistent σ₁ δ₁ →
      (∀ ρ, SafeExec ρ δ₁ prog) ∧ (∀ δ₂, Steps δ₁ prog δ₂ → Consistent σ₂ δ₂) := by
  induction hchk with
  | nil =>
    intro δ₁ hc
    refine ⟨fun _ => SafeExec.nil, ?_⟩
    intro δ₂ hsteps
    cases hsteps
    exact hc
  | cons hstep_chk hrest_chk ih_rest =>
    intro δ₁ hc
    rcases step_soundness hstep_chk hc with ⟨hsafe, hprog, hpres⟩
    refine ⟨?_, ?_⟩
    · intro ρ
      exact SafeExec.cons (hsafe ρ) hprog (fun δ' hs => (ih_rest (hpres δ' hs)).1 ρ)
    · intro δ₂ hsteps
      cases hsteps with
      | cons hs hrest => exact (ih_rest (hpres _ hs)).2 δ₂ hrest
      | branchThen _ _ => cases hstep_chk
      | branchElse _ _ => cases hstep_chk
  | @branch _ σT σE _ _ _ _ ht_chk he_chk hcompat hrest_chk iht ihe ih_rest =>
    intro δ₁ hc
    have ht := iht hc
    have he := ihe hc
    have hjoinT : ∀ δ', Steps δ₁ _ δ' → Consistent (σT.join σE) δ' := fun δ' hst => by
      rcases ht.2 δ' hst with ⟨rb, hrb⟩
      exact ⟨rb, consistent_join_left hrb⟩
    have hjoinE : ∀ δ', Steps δ₁ _ δ' → Consistent (σT.join σE) δ' := fun δ' hse => by
      rcases he.2 δ' hse with ⟨rb, hrb⟩
      exact ⟨rb, consistent_join_right hrb hcompat⟩
    refine ⟨?_, ?_⟩
    · intro ρ
      exact SafeExec.branch (ht.1 ρ) (he.1 ρ)
        (fun δ' hst => (ih_rest (hjoinT δ' hst)).1 ρ)
        (fun δ' hse => (ih_rest (hjoinE δ' hse)).1 ρ)
    · intro δ₂ hsteps
      cases hsteps with
      | cons hs _ => cases hs
      | branchThen hst hrest => exact (ih_rest (hjoinT _ hst)).2 δ₂ hrest
      | branchElse hse hrest => exact (ih_rest (hjoinE _ hse)).2 δ₂ hrest

/-- **Theorem (Function Return Soundness — `E167`, `E169`, `E173`, `E178`)**:
If `Consistent σ δ` and `CheckReturn sig retVals σ`, then `SafeReturn sig retVals δ` holds:
1. Every `{out}` parameter buffer has been initialized (`E167`).
2. Every live `.owned` handle is returned (no leaked heap owners, `E169`).
3. Every returned view points to a non-freed, non-local (or explicitly leaked) buffer whose
   caller region satisfies `holds` (`E173`, `E178`). -/
theorem return_soundness {sig retVals σ δ}
    (hcons : Consistent σ δ) (hret : CheckReturn sig retVals σ) :
    SafeReturn sig retVals δ := by
  rcases hcons with ⟨rootBuf, hc⟩
  constructor
  · -- 1. All `{out}` buffers initialized
    intro b db hdb horig
    cases hi : db.initialized with
    | true => rfl
    | false =>
      rcases hc.outUninitTracked b db hdb horig hi with ⟨w, hkw, _, huw⟩
      have hready := hret.outsReady w hkw
      rw [huw] at hready
      simp at hready
  · -- 2. No live owned leaks
    intro v b path reg db henv hdb _
    rcases hc.handleMatch v b path .owned reg henv with
      ⟨_, _, _, _, _, _, _, _, hown, _, _, _⟩
    exact hret.noLiveLeaks v (hown rfl).2.2.2.2
  · -- 3. No escaping local views & valid `holds` regions
    intro k hk1 hk2 rv spec hmode
    rcases hret.validViews k hk1 hk2 hmode with ⟨⟨kind, hkind⟩, hnm, hnotloc, hholds⟩
    rcases hc.notMovedHandle (retVals[k]'hk1) kind hkind hnm with ⟨b, path, reg, db, henv, hdb, halive⟩
    rcases hc.handleMatch (retVals[k]'hk1) b path kind reg henv with
      ⟨db', hdb', _, _, _, _, hreg, hloc, _, _, _, _⟩
    rw [hdb] at hdb'; injection hdb' with h; subst h
    refine ⟨b, path, kind, reg, db, henv, hdb, halive, ?_, ?_⟩
    · cases hlo : db.origin.isLocal with
      | false => exact Or.inl rfl
      | true =>
        cases hst : db.status with
        | leaked => exact Or.inr rfl
        | live =>
          have := hloc hlo (by simp [hst])
          rw [hnotloc] at this; simp at this
        | freed => exact False.elim (halive hst)
    · intro hne
      rcases hholds hne with ⟨r, hr, hmem⟩
      exact ⟨r, by rw [← hreg]; exact hr, hmem⟩

/-- **Main Theorem (End-to-End Function Ownership Soundness)**:
Any function body verified by `CheckProg σ₀ body σf` and `CheckReturn sig retVals σf`,
when started in any dynamic state `δ₀` consistent with `σ₀`:
1. Executes **without any memory-safety UB** along every branch and under every symbolic
   base valuation `ρ : BaseId → Int` (`SafeExec ρ δ₀ body`).
2. Satisfies **all end-of-function return invariants** (`SafeReturn sig retVals δf`) at
   every dynamic exit state `δf`. -/
theorem func_soundness {sig retVals σ₀ σf body δ₀}
    (hcons₀ : Consistent σ₀ δ₀)
    (hprog : CheckProg σ₀ body σf)
    (hret : CheckReturn sig retVals σf) :
    (∀ ρ, SafeExec ρ δ₀ body) ∧
    (∀ δf, Steps δ₀ body δf → SafeReturn sig retVals δf) := by
  rcases prog_soundness hprog hcons₀ with ⟨hsafe, hpres⟩
  exact ⟨hsafe, fun δf hsteps => return_soundness (hpres δf hsteps) hret⟩

end DarkOwnership
