import DarkOwnership.Loops

/-!
# Dark DIL Ownership System — Array Slots (`memref<N x memref<...>>`) & Stored Views

Formalizes `crates/dil/src/parser/passes/ownership/env.rs` (`materialize`, `store_effects`,
`load_effects`, `viewed`, `holding`, `ViewOutlives` `E181`) for arrays of buffer slots:
- Concrete element state `ArrElem`: `.empty`, `.owned b`, or `.view b origin`.
- Abstract slot domain `ArrSlotState`: per-index (`some k`) + summary (`none`, representing `[*]`)
  bits for `full` (`slots`), `maybeEmpty` (`maybe_empty`), and `viewed` (`viewed`).
- **Soundness Theorems** (explicitly pinning the exact preconditions that prevent both
  dynamic-index double-free/empty-load and dynamic-then-constant overwrite leaks!):
  1. `arrSlotJoin_left` / `arrSlotJoin_right`: lattice join soundness.
  2. `arrStoreConst_sound`: storing at constant index `k` (requiring BOTH `full (some k) = false`
     AND `full none = false`) guarantees `arr k ≠ .owned _` (no `E175` overwrite leak) and
     preserves `ArrSlotConsistent`.
  3. `arrStoreDyn_sound`: storing at dynamic index `i` (requiring `∀ x, full x = false`)
     guarantees `arr i ≠ .owned _` and updates `full none` (for owners) OR `viewed none` (for views).
  4. `arrLoadConst_sound`: loading at constant index `k` guarantees `arr k ≠ .empty` (`E179`),
     and for `{own}` guarantees `arr k = .owned b` (never takes a view `E164`), empties `arr k`,
     and preserves `ArrSlotConsistent`.
  5. `arrLoadDyn_sound`: loading at dynamic index `i` guarantees `arr i ≠ .empty` (when neither
     `maybeEmpty (some i)` nor `maybeEmpty none` can be true, i.e., `∀ x, maybeEmpty x = false`)
     and for `{own}` requires `∀ x, viewed x = false` AND marks `maybeEmpty none = true` so a
     subsequent dynamic `load {own}` cannot double-take or load empty memory!
  6. `arrDealloc_sound`: freeing the array (`∀ x, full x = false`) guarantees ZERO owned buffers
     remain at any index (`E180`).
  7. `viewOutlives_sound`: storing a view into non-local memory (`local = false`) with
     `isLocal = false` guarantees no local heap/stack view escapes (`E181`).

Every theorem is kernel-verified with zero `sorry`s and zero custom axioms.
-/

namespace DarkOwnership

/-! ### Concrete & Abstract Array Slot Domains -/

/-- Runtime content of one element of an array of buffer slots (`oracle.rs::Alloc.slots`). -/
inductive ArrElem where
  | empty
  | owned (buf : BufId)
  | view  (buf : BufId) (origin : BufOrigin) (status : BufStatus)
  deriving DecidableEq, Repr

/-- Abstract key for an array slot: `some k` for constant index `[k]`, `none` for summary `[*]`. -/
abbrev SlotKey := Option Nat

/-- Abstract array-slot state (`state.rs`: `slots`, `maybe_empty`, `viewed`). -/
structure ArrSlotState where
  full       : SlotKey → Bool
  maybeEmpty : SlotKey → Bool
  viewed     : SlotKey → Bool

/-- Initial abstract state for a freshly allocated array: every element starts empty (`[*]`). -/
def ArrSlotState.init : ArrSlotState where
  full       := fun _ => false
  maybeEmpty := fun k => k.isNone
  viewed     := fun _ => false

/-- Conservative lattice join on `ArrSlotState` (`state.rs::State::join`). -/
def ArrSlotState.join (a b : ArrSlotState) : ArrSlotState where
  full       := fun k => a.full k || b.full k
  maybeEmpty := fun k => a.maybeEmpty k || b.maybeEmpty k
  viewed     := fun k => a.viewed k || b.viewed k

/-- Functional update on `SlotKey → Bool`. -/
def setKey (f : SlotKey → Bool) (k : SlotKey) (v : Bool) : SlotKey → Bool :=
  fun x => if x = k then v else f x

@[simp] theorem setKey_self (f : SlotKey → Bool) (k : SlotKey) (v : Bool) :
    setKey f k v k = v := by simp [setKey]

@[simp] theorem setKey_ne (f : SlotKey → Bool) {k x : SlotKey} (v : Bool) (h : x ≠ k) :
    setKey f k v x = f x := by simp [setKey, h]

/-- Abstract consistency between `ArrSlotState` and a concrete array `arr : Nat → ArrElem`:
for every runtime index `i`:
- if `arr i = .owned _`, then `full (some i)` OR summary `full none` is `true`;
- if `arr i = .empty`, then `maybeEmpty (some i)` OR summary `maybeEmpty none` is `true`;
- if `arr i = .view _ _ _`, then `viewed (some i)` OR summary `viewed none` is `true`. -/
structure ArrSlotConsistent (st : ArrSlotState) (arr : Nat → ArrElem) : Prop where
  fullTracked : ∀ i b, arr i = .owned b → st.full (some i) = true ∨ st.full none = true
  emptyTracked : ∀ i, arr i = .empty → st.maybeEmpty (some i) = true ∨ st.maybeEmpty none = true
  viewTracked : ∀ i b o s, arr i = .view b o s → st.viewed (some i) = true ∨ st.viewed none = true

/-- Freshly allocated all-empty array satisfies `ArrSlotConsistent ArrSlotState.init`. -/
theorem arrSlotInit_consistent : ArrSlotConsistent ArrSlotState.init (fun _ => .empty) where
  fullTracked _ _ h := by simp at h
  emptyTracked _ _ := Or.inr rfl
  viewTracked _ _ _ _ h := by simp at h

/-! ### Lattice Join Soundness -/

theorem arrSlotJoin_left {a b arr} (h : ArrSlotConsistent a arr) :
    ArrSlotConsistent (a.join b) arr where
  fullTracked i buf hi := by
    rcases h.fullTracked i buf hi with h1 | h2
    · exact Or.inl (by simp [ArrSlotState.join, h1])
    · exact Or.inr (by simp [ArrSlotState.join, h2])
  emptyTracked i hi := by
    rcases h.emptyTracked i hi with h1 | h2
    · exact Or.inl (by simp [ArrSlotState.join, h1])
    · exact Or.inr (by simp [ArrSlotState.join, h2])
  viewTracked i buf o s hi := by
    rcases h.viewTracked i buf o s hi with h1 | h2
    · exact Or.inl (by simp [ArrSlotState.join, h1])
    · exact Or.inr (by simp [ArrSlotState.join, h2])

theorem arrSlotJoin_right {a b : ArrSlotState} {arr} (h : ArrSlotConsistent b arr) :
    ArrSlotConsistent (a.join b) arr where
  fullTracked i buf hi := by
    rcases h.fullTracked i buf hi with h1 | h2
    · exact Or.inl (by simp [ArrSlotState.join, h1])
    · exact Or.inr (by simp [ArrSlotState.join, h2])
  emptyTracked i hi := by
    rcases h.emptyTracked i hi with h1 | h2
    · exact Or.inl (by simp [ArrSlotState.join, h1])
    · exact Or.inr (by simp [ArrSlotState.join, h2])
  viewTracked i buf o s hi := by
    rcases h.viewTracked i buf o s hi with h1 | h2
    · exact Or.inl (by simp [ArrSlotState.join, h1])
    · exact Or.inr (by simp [ArrSlotState.join, h2])

/-! ### Array Store & Load Soundness (`E175`, `E179`, `E164`, `E180`) -/

/-- Helper: concrete array element update. -/
def setElem (arr : Nat → ArrElem) (i : Nat) (e : ArrElem) : Nat → ArrElem :=
  fun j => if j = i then e else arr j

def ArrElem.isOwned : ArrElem → Bool
  | .owned _ => true
  | _        => false

def ArrElem.isView : ArrElem → Bool
  | .view _ _ _ => true
  | _           => false

/-- **Theorem (Constant-Index Array Store Soundness — `E175`)**:
Storing an owner (`isOwned = true`) or a view (`isOwned = false`) at constant index `k`:
requiring **BOTH** `st.full (some k) = false` AND `st.full none = false` (catching dynamic-then-constant
overwrites even when `[k]` was already materialized!) guarantees:
1. `arr k` does NOT currently own a buffer (`∀ b, arr k ≠ .owned b`, zero `E175` overwrite leak).
2. The updated abstract state preserves `ArrSlotConsistent`! -/
theorem arrStoreConst_sound {st arr} (hc : ArrSlotConsistent st arr)
    (k : Nat) (e : ArrElem)
    (hnotfull_k : st.full (some k) = false)
    (hnotfull_star : st.full none = false)
    (he_nonempty : e ≠ .empty) :
    (∀ b, arr k ≠ .owned b) ∧
    ArrSlotConsistent
      { full := setKey st.full (some k) e.isOwned
        maybeEmpty := setKey st.maybeEmpty (some k) false
        viewed := setKey st.viewed (some k) e.isView }
      (setElem arr k e) := by
  refine ⟨?_, ?_⟩
  · intro b hk
    rcases hc.fullTracked k b hk with h1 | h2
    · rw [hnotfull_k] at h1; simp at h1
    · rw [hnotfull_star] at h2; simp at h2
  · constructor
    · intro i b hi
      by_cases hik : i = k
      · subst hik
        simp only [setElem, ↓reduceIte] at hi
        exact Or.inl (by simp [setKey, hi, ArrElem.isOwned])
      · simp only [setElem, hik, ↓reduceIte] at hi
        rcases hc.fullTracked i b hi with h1 | h2
        · exact Or.inl (by simp [setKey, hik, h1])
        · exact Or.inr (by simp [setKey, h2])
    · intro i hi
      by_cases hik : i = k
      · subst hik; simp only [setElem, ↓reduceIte] at hi; exact absurd hi he_nonempty
      · simp only [setElem, hik, ↓reduceIte] at hi
        rcases hc.emptyTracked i hi with h1 | h2
        · exact Or.inl (by simp [setKey, hik, h1])
        · exact Or.inr (by simp [setKey, h2])
    · intro i b o s hi
      by_cases hik : i = k
      · subst hik; simp only [setElem, ↓reduceIte] at hi
        exact Or.inl (by simp [setKey, hi, ArrElem.isView])
      · simp only [setElem, hik, ↓reduceIte] at hi
        rcases hc.viewTracked i b o s hi with h1 | h2
        · exact Or.inl (by simp [setKey, hik, h1])
        · exact Or.inr (by simp [setKey, h2])

/-- **Theorem (Dynamic-Index Array Store Soundness — `E175` + `viewed` Tracking)**:
Storing at a runtime index `i` requires `∀ x, st.full x = false` (no element may currently own
a buffer). It guarantees:
1. `arr i` does NOT own a buffer (`∀ b, arr i ≠ .owned b`).
2. Setting `full none := true` (for an owner) OR **`viewed none := true` (for a view)**
   preserves `ArrSlotConsistent` (leaving `maybeEmpty` unchanged since other indices stay empty). -/
theorem arrStoreDyn_sound {st arr} (hc : ArrSlotConsistent st arr)
    (i : Nat) (e : ArrElem)
    (hnone_full : ∀ x, st.full x = false)
    (he_nonempty : e ≠ .empty) :
    (∀ b, arr i ≠ .owned b) ∧
    ArrSlotConsistent
      { full := if e.isOwned then setKey st.full none true else st.full
        maybeEmpty := st.maybeEmpty
        viewed := if e.isView then setKey st.viewed none true else st.viewed }
      (setElem arr i e) := by
  refine ⟨?_, ?_⟩
  · intro b hi
    rcases hc.fullTracked i b hi with h1 | h2
    · rw [hnone_full (some i)] at h1; simp at h1
    · rw [hnone_full none] at h2; simp at h2
  · constructor
    · intro j b hj
      by_cases hji : j = i
      · subst hji; simp only [setElem, ↓reduceIte] at hj
        exact Or.inr (by simp [hj, ArrElem.isOwned, setKey])
      · simp only [setElem, hji, ↓reduceIte] at hj
        rcases hc.fullTracked j b hj with h1 | h2
        · rw [hnone_full (some j)] at h1; simp at h1
        · rw [hnone_full none] at h2; simp at h2
    · intro j hj
      by_cases hji : j = i
      · subst hji; simp only [setElem, ↓reduceIte] at hj; exact absurd hj he_nonempty
      · simp only [setElem, hji, ↓reduceIte] at hj
        exact hc.emptyTracked j hj
    · intro j b o s hj
      by_cases hji : j = i
      · subst hji; simp only [setElem, ↓reduceIte] at hj
        exact Or.inr (by simp [hj, ArrElem.isView, setKey])
      · simp only [setElem, hji, ↓reduceIte] at hj
        rcases hc.viewTracked j b o s hj with h1 | h2
        · cases e.isView <;> exact Or.inl (by simp [setKey, h1])
        · cases e.isView
          · exact Or.inr (by simp [h2])
          · exact Or.inr (by simp [setKey])

/-- **Theorem (Constant-Index Array Load Soundness — `E179`, `E164`)**:
Loading at constant index `k`:
- Requires `st.maybeEmpty (some k) = false ∧ st.maybeEmpty none = false` (guaranteed non-empty!).
- If `takeOwn = true` (`memref.load {own}`), also requires `st.viewed (some k) = false ∧ st.viewed none = false`,
  guaranteeing `∃ b, arr k = .owned b`, and updating `full (some k) := false`, `maybeEmpty (some k) := true`,
  `viewed (some k) := false` preserves `ArrSlotConsistent`! -/
theorem arrLoadConst_sound {st arr} (hc : ArrSlotConsistent st arr)
    (k : Nat)
    (hnotempty_k : st.maybeEmpty (some k) = false)
    (hnotempty_star : st.maybeEmpty none = false) :
    arr k ≠ .empty ∧
    (st.viewed (some k) = false →
     st.viewed none = false →
     (∃ b, arr k = .owned b) ∧
     ArrSlotConsistent
       { full := setKey st.full (some k) false
         maybeEmpty := setKey st.maybeEmpty (some k) true
         viewed := setKey st.viewed (some k) false }
       (setElem arr k .empty)) := by
  have hne : arr k ≠ .empty := by
    intro he
    rcases hc.emptyTracked k he with h1 | h2
    · rw [hnotempty_k] at h1; simp at h1
    · rw [hnotempty_star] at h2; simp at h2
  refine ⟨hne, ?_⟩
  intro hnv_k hnv_star
  have hown : ∃ b, arr k = .owned b := by
    cases hk : arr k with
    | empty => exact absurd hk hne
    | owned b => exact ⟨b, rfl⟩
    | view b o s =>
      rcases hc.viewTracked k b o s hk with h1 | h2
      · rw [hnv_k] at h1; simp at h1
      · rw [hnv_star] at h2; simp at h2
  refine ⟨hown, ?_⟩
  constructor
  · intro i b hi
    by_cases hik : i = k
    · subst hik; simp [setElem] at hi
    · simp only [setElem, hik, ↓reduceIte] at hi
      rcases hc.fullTracked i b hi with h1 | h2
      · exact Or.inl (by simp [setKey, hik, h1])
      · exact Or.inr (by simp [setKey, h2])
  · intro i hi
    by_cases hik : i = k
    · subst hik; exact Or.inl (by simp [setKey])
    · simp only [setElem, hik, ↓reduceIte] at hi
      rcases hc.emptyTracked i hi with h1 | h2
      · exact Or.inl (by simp [setKey, hik, h1])
      · exact Or.inr (by simp [setKey, h2])
  · intro i b o s hi
    by_cases hik : i = k
    · subst hik; simp [setElem] at hi
    · simp only [setElem, hik, ↓reduceIte] at hi
      rcases hc.viewTracked i b o s hi with h1 | h2
      · exact Or.inl (by simp [setKey, hik, h1])
      · exact Or.inr (by simp [setKey, h2])

/-- **Theorem (Dynamic-Index Array Load Soundness — Eliminating Dynamic Double-Free!)**:
Loading at an unknown runtime index `i`:
1. Requires `∀ x, st.maybeEmpty x = false` (no element may be empty!) → guarantees `arr i ≠ .empty`.
2. For `memref.load %arr[%i] {own}`, also requires `∀ x, st.viewed x = false` → guarantees
   `∃ b, arr i = .owned b`, AND sets `maybeEmpty none := true` (marking the array as maybe-empty
   at `[*]`, so a second `load %arr[%j] {own}` CANNOT double-take or load empty memory!). -/
theorem arrLoadDyn_sound {st arr} (hc : ArrSlotConsistent st arr)
    (i : Nat)
    (hnone_empty : ∀ x, st.maybeEmpty x = false) :
    arr i ≠ .empty ∧
    ((∀ x, st.viewed x = false) →
     (∃ b, arr i = .owned b) ∧
     ArrSlotConsistent
       { full := st.full
         maybeEmpty := setKey st.maybeEmpty none true
         viewed := st.viewed }
       (setElem arr i .empty)) := by
  have hne : arr i ≠ .empty := by
    intro he
    rcases hc.emptyTracked i he with h1 | h2
    · rw [hnone_empty (some i)] at h1; simp at h1
    · rw [hnone_empty none] at h2; simp at h2
  refine ⟨hne, ?_⟩
  intro hnone_view
  have hown : ∃ b, arr i = .owned b := by
    cases hi : arr i with
    | empty => exact absurd hi hne
    | owned b => exact ⟨b, rfl⟩
    | view b o s =>
      rcases hc.viewTracked i b o s hi with h1 | h2
      · rw [hnone_view (some i)] at h1; simp at h1
      · rw [hnone_view none] at h2; simp at h2
  refine ⟨hown, ?_⟩
  constructor
  · intro j b hj
    by_cases hji : j = i
    · subst hji; simp [setElem] at hj
    · simp only [setElem, hji, ↓reduceIte] at hj
      exact hc.fullTracked j b hj
  · intro j hj
    exact Or.inr (by simp)
  · intro j b o s hj
    by_cases hji : j = i
    · subst hji; simp [setElem] at hj
    · simp only [setElem, hji, ↓reduceIte] at hj
      exact hc.viewTracked j b o s hj

/-- **Theorem (Array Dealloc Soundness — `E180`)**:
If `∀ x, st.full x = false`, then NO element at any index `i` holds an owned buffer,
so freeing the array cannot leak any stored owner! -/
theorem arrDealloc_sound {st arr} (hc : ArrSlotConsistent st arr)
    (hnone_full : ∀ x, st.full x = false) :
    ∀ i b, arr i ≠ .owned b := by
  intro i b hi
  rcases hc.fullTracked i b hi with h1 | h2
  · rw [hnone_full (some i)] at h1; simp at h1
  · rw [hnone_full none] at h2; simp at h2

/-- **Theorem (`ViewOutlives` Soundness — `E181`)**:
Storing a handle `v` into non-local (caller-outliving) memory when `σ.isLocal v = false`
guarantees that `v`'s dynamic buffer is NOT a non-leaked local heap/stack buffer! -/
theorem viewOutlives_sound {rootBuf σ δ v b path k reg db}
    (hc : ConsistentWith rootBuf σ δ)
    (henv : δ.env v = some (.handle b path k reg))
    (hdb : δ.heap b = some db)
    (hnotloc : σ.isLocal v = false) :
    db.origin.isLocal = false ∨ db.status = .leaked := by
  rcases hc.handleMatch v b path k reg henv with ⟨db', hdb', _, _, _, _, _, hloc, _, _, _, _⟩
  rw [hdb] at hdb'; injection hdb' with h; subst h
  cases hlo : db.origin.isLocal with
  | false => exact Or.inl rfl
  | true =>
    cases hst : db.status with
    | leaked => exact Or.inr rfl
    | _ =>
      have := hloc hlo (by simp [hst])
      rw [hnotloc] at this; simp at this

end DarkOwnership
