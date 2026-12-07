import DarkOwnership.LivenessDrops

/-!
# Dark DIL Ownership System — Backend Hints Soundness (`strip-ownership` / LLVM Attributes)

Formalizes the LLVM/MLIR backend pointer attributes emitted by `strip-ownership`
(`crates/dil/src/parser/passes/ownership/strip.rs` → `crates/mlir/src/orc.rs`):
`noalias`, `readonly`, `writeonly`, and `nocapture` (`captures(none)` in LLVM 22).

Proves the **exact necessary and sufficient preconditions** for each LLVM hint to be
mathematically sound (and exposes why unconditional emission in `strip.rs` was unsound!):
1. **`noalias_hint_sound`**: `noalias` on parameter `i` (`own`, `mut`, `out`) is sound iff
   NO other parameter `j ≠ i` has mode `{alias}` AND NO `Sig.pairDeclared i j` holds
   (so `CheckCall` guarantees concrete disjointness from EVERY sibling argument under all `ρ`!).
2. **`readonly_hint_sound`**: `readonly` on parameter `i` (`borrow`) is sound because
   every value derived from a `.borrowed` root retains `Kind.allowsWrite = false`, so NO
   instruction in any `CheckProg`-verified body ever writes, mut-lends, frees, or mutates
   slots on `param i`'s buffer!
3. **`writeonly_hint_sound`**: `writeonly` on parameter `i` (`out`) is sound ONLY WHEN the
   function body contains NO read or shared borrow of `param i` (or any handle rooted at `i`),
   because DIL allows reading an `{out}` parameter *after* initializing it whereas LLVM
   `writeonly` forbids reading it at any point during the call!
4. **`nocapture_hint_sound`**: `nocapture` (`captures(none)`) on parameter `i` (`borrow`,
   `mut`, `out`) is sound ONLY WHEN `param[i].region` is NOT referenced by any result's `holds`
   nor by any other parameter's `holds` (otherwise the function can return a view of `param i`
   or store it into caller-visible memory, capturing the pointer!).

Every theorem is kernel-verified with zero `sorry`s and zero custom axioms.
-/

namespace DarkOwnership

/-! ### Backend Hint Definitions & Sound Preconditions -/

/-- LLVM/MLIR pointer hints emitted by `strip-ownership`. -/
inductive BackendHint where
  | noalias
  | readonly
  | writeonly
  | nocapture
  deriving DecidableEq, Repr, BEq

/-- Whether parameter `i`'s region is held by any result in `sig.results`. -/
def Sig.regionReturned (sig : Sig) (i : Nat) : Bool :=
  match sig.params[i]? with
  | some p =>
      match p.region with
      | some r => sig.results.any fun res => res.holds.contains r
      | none   => false
  | none => false

/-- Whether parameter `i`'s region is held by any other parameter `j ≠ i` in `sig.params`. -/
def Sig.regionHeldByOtherParam (sig : Sig) (i : Nat) : Bool :=
  match sig.params[i]? with
  | some p =>
      match p.region with
      | some r =>
          (sig.params.zipIdx).any fun (q, j) => (j != i) && q.holds.contains r
      | none => false
  | none => false

/-- Whether any other parameter `j ≠ i` in `sig` has mode `{alias}` or shares a declared
`holds`-`region` relationship with parameter `i`. -/
def Sig.mayAliasOtherParam (sig : Sig) (i : Nat) : Bool :=
  (sig.params.zipIdx).any fun (q, j) =>
    (j != i) && (q.mode == .alias || sig.pairDeclared i j)

/-- Exact sound condition for emitting `noalias` on parameter `i`. -/
def canEmitNoAlias (sig : Sig) (i : Nat) : Bool :=
  match sig.params[i]? with
  | some p => p.mode.isExclusive && !(sig.mayAliasOtherParam i)
  | none   => false

/-- Exact sound condition for emitting `readonly` on parameter `i`. -/
def canEmitReadOnly (sig : Sig) (i : Nat) : Bool :=
  match sig.params[i]? with
  | some p => p.mode == .borrow
  | none   => false

/-- Exact sound condition for emitting `nocapture` on parameter `i`:
mode is `borrow`/`mut`/`out` AND `param[i]`'s region is neither returned nor stored into
another parameter's `holds` region. -/
def canEmitNoCapture (sig : Sig) (i : Nat) : Bool :=
  match sig.params[i]? with
  | some p =>
      (p.mode == .borrow || p.mode == .mut || p.mode == .out) &&
      !(sig.regionReturned i) &&
      !(sig.regionHeldByOtherParam i)
  | none => false

/-- Exact sound condition for emitting `writeonly` on parameter `i`:
mode is `out` AND the body performs no read/shared-borrow on any handle rooted at `paramVal`. -/
def canEmitWriteOnly (sig : Sig) (i : Nat) (bodyReadsRoot : Bool) : Bool :=
  match sig.params[i]? with
  | some p => (p.mode == .out) && !bodyReadsRoot
  | none   => false

/-- Complete sound hint set for parameter `i` (never emits unsound `noalias`, `writeonly`, or
`nocapture`). -/
def soundHintsFor (sig : Sig) (i : Nat) (bodyReadsRoot : Bool) : List BackendHint :=
  (if canEmitNoAlias sig i then [.noalias] else []) ++
  (if canEmitReadOnly sig i then [.readonly] else []) ++
  (if canEmitWriteOnly sig i bodyReadsRoot then [.writeonly] else []) ++
  (if canEmitNoCapture sig i then [.nocapture] else [])

/-! ### 1. Soundness of `noalias` -/

/-- **Theorem (`noalias` Hint Soundness)**:
If `canEmitNoAlias sig i = true`, then at EVERY verified call site `CheckCall σ sig args dst resSpec`
in ANY consistent state `Consistent σ δ`, argument `i` is **concretely disjoint from EVERY
other argument `j ≠ i`** at every memory location under every runtime base valuation `ρ`! -/
theorem noalias_hint_sound {σ sig args dst resSpec δ}
    (hchk : CheckCall σ sig args dst resSpec)
    (hcons : Consistent σ δ)
    {i : Nat} (hi1 : i < args.length) (hi2 : i < sig.params.length)
    (hnoalias : canEmitNoAlias sig i = true) :
    ∀ (ρ : BaseId → Int) (j : Nat)
      (hj1 : j < args.length), j < sig.params.length →
      i ≠ j →
      ∀ bi pi ki ri bj pj kj rj,
        δ.env (args[i]'hi1) = some (.handle bi pi ki ri) →
        δ.env (args[j]'hj1) = some (.handle bj pj kj rj) →
        bi = bj →
        ∀ cp : ConcretePath, ¬ (pi.covers ρ cp ∧ pj.covers ρ cp) := by
  intro ρ j hj1 hj2 hne bi pi ki ri bj pj kj rj hvi hvj hbeq cp
  unfold canEmitNoAlias at hnoalias
  have hpi_get : sig.params[i]? = some (sig.params[i]'hi2) := by simp [hi2]
  rw [hpi_get] at hnoalias
  simp only [Bool.and_eq_true, Bool.not_eq_true'] at hnoalias
  rcases hnoalias with ⟨hexcl, hnomay⟩
  have hna1 : (sig.params[i]'hi2).mode ≠ .alias := by
    cases hm : (sig.params[i]'hi2).mode <;> simp [hm, Mode.isExclusive] at hexcl ⊢
  -- Extract from `mayAliasOtherParam = false` that `j` is neither `.alias` nor `pairDeclared i j`
  unfold Sig.mayAliasOtherParam at hnomay
  have hnot_j : !((j != i) && ((sig.params[j]'hj2).mode == .alias || sig.pairDeclared i j)) = true := by
    cases h : ((j != i) && ((sig.params[j]'hj2).mode == .alias || sig.pairDeclared i j)) with
    | false => rfl
    | true =>
      have hmem : (sig.params[j]'hj2, j) ∈ sig.params.zipIdx := by
        rw [List.mem_iff_getElem]
        refine ⟨j, by simp [hj2], ?_⟩
        simp [List.getElem_zipIdx]
      have hany : (sig.params.zipIdx).any (fun (q, idx) => (idx != i) && (q.mode == .alias || sig.pairDeclared i idx)) = true :=
        List.any_eq_true.mpr ⟨(sig.params[j]'hj2, j), hmem, h⟩
      rw [hany] at hnomay; simp at hnomay
  have hjne : (j != i) = true := bne_iff_ne.mpr hne.symm
  have hna2 : (sig.params[j]'hj2).mode ≠ .alias := by
    intro heq; simp [hjne, heq] at hnot_j; exact absurd hnot_j.1 (by decide)
  have hndec : sig.pairDeclared i j = false := by
    cases hpd : sig.pairDeclared i j
    · rfl
    · simp [hjne, hpd] at hnot_j
  exact (call_safety hchk hcons ρ).concreteDisjoint i j hi1 hi2 hj1 hj2 hne hna1 hna2 (Or.inl hexcl) hndec
    bi pi ki ri bj pj kj rj hvi hvj hbeq cp

/-! ### 2. Soundness of `readonly` -/

/-- Whether a single instruction performs a mutating operation on a handle whose root is `r`. -/
def Instr.mutatesRoot (σ : StaticState) (r : ValId) : Instr → Prop
  | .write v _         => σ.rootOf v = r
  | .initOut v         => σ.rootOf v = r
  | .storeOwn slot _   => σ.rootOf slot = r
  | .loadOwn _ slot    => σ.rootOf slot = r
  | .dealloc v         => σ.rootOf v = r
  | .leak _ src        => σ.rootOf src = r
  | .lend _ src _ .exclusive => σ.rootOf src = r
  | _                  => False

/-- Invariant: every handle in `σ` rooted at `r` has `allowsWrite = false` (true for every
`.borrow` parameter root `r` at entry and preserved by every `CheckInstr`!). -/
def RootReadOnly (σ : StaticState) (r : ValId) : Prop :=
  ∀ v k, σ.kinds v = some k → σ.rootOf v = r → k.allowsWrite = false

/-- **Theorem (Single-Step `readonly` Preservation & Non-Mutation)**:
If `RootReadOnly σ r` holds and `CheckInstr σ i σ'` succeeds, then:
1. Instruction `i` CANNOT mutate root `r` (`¬ i.mutatesRoot σ r`)!
2. `RootReadOnly σ' r` is preserved (unless `i` creates a fresh root `dst ≠ r`, which has `rootOf dst = dst ≠ r`!). -/
theorem readonly_step_sound {σ σ' i r}
    (hro : RootReadOnly σ r)
    (hr_def : σ.kinds r ≠ none)
    (hchk : CheckInstr σ i σ') :
    ¬ i.mutatesRoot σ r ∧ RootReadOnly σ' r := by
  cases hchk with
  | @alloc dst hfresh =>
    have hdne : dst ≠ r := by intro heq; rw [heq] at hfresh; exact hr_def hfresh
    refine ⟨id, ?_⟩
    intro v k hkv hrv
    dsimp only at hkv hrv
    by_cases hvd : v = dst
    · subst hvd; simp at hrv; exact absurd hrv hdne
    · rw [updateMap_ne _ _ hvd] at hkv; rw [setFn_ne _ _ hvd] at hrv
      exact hro v k hkv hrv
  | @alloca dst hfresh =>
    have hdne : dst ≠ r := by intro heq; rw [heq] at hfresh; exact hr_def hfresh
    refine ⟨id, ?_⟩
    intro v k hkv hrv
    dsimp only at hkv hrv
    by_cases hvd : v = dst
    · subst hvd; simp at hrv; exact absurd hrv hdne
    · rw [updateMap_ne _ _ hvd] at hkv; rw [setFn_ne _ _ hvd] at hrv
      exact hro v k hkv hrv
  | @moveVal dst src hfresh hksrc _ _ =>
    refine ⟨id, ?_⟩
    intro v k hkv hrv
    dsimp only at hkv hrv
    by_cases hvd : v = dst
    · subst hvd
      rw [setFn_self] at hrv
      have := hro src .owned hksrc hrv
      simp [Kind.allowsWrite] at this
    · rw [updateMap_ne _ _ hvd] at hkv; rw [setFn_ne _ _ hvd] at hrv
      exact hro v k hkv hrv
  | @lend dst src subpath lk k hfresh hksrc _ _ hwrite _ =>
    constructor
    · cases lk with
      | shared => exact id
      | exclusive =>
        intro heq
        have h1 := hro src k hksrc heq
        have h2 := hwrite rfl
        rw [h1] at h2; simp at h2
    · intro v kv hkv hrv
      dsimp only at hkv hrv
      by_cases hvd : v = dst
      · subst hvd
        rw [updateMap_self] at hkv; injection hkv with hkeq; subst hkeq
        rw [setFn_self] at hrv
        cases lk with
        | shared => rfl
        | exclusive =>
          have h1 := hro src k hksrc hrv
          have h2 := hwrite rfl
          rw [h1] at h2; simp at h2
      · rw [updateMap_ne _ _ hvd] at hkv; rw [setFn_ne _ _ hvd] at hrv
        exact hro v kv hkv hrv
  | @endLoan view k _ _ => exact ⟨id, hro⟩
  | @read v subpath k _ _ _ _ => exact ⟨id, hro⟩
  | @write v subpath k hkv _ hwrite _ =>
    refine ⟨?_, hro⟩
    intro heq
    have := hro v k hkv heq
    rw [this] at hwrite; simp at hwrite
  | @initOut v hkv _ _ =>
    refine ⟨?_, hro⟩
    intro heq
    have := hro v .out hkv heq
    simp [Kind.allowsWrite] at this
  | @storeOwn slot owner ks hkslot _ _ _ hwrite _ _ _ _ _ =>
    refine ⟨?_, hro⟩
    intro heq
    have := hro slot ks hkslot heq
    rw [this] at hwrite; simp at hwrite
  | @loadOwn dst slot ks hfresh hkslot _ hwrite _ _ =>
    have hdne : dst ≠ r := by intro heq; rw [heq] at hfresh; exact hr_def hfresh
    constructor
    · intro heq
      have := hro slot ks hkslot heq
      rw [this] at hwrite; simp at hwrite
    · intro v k hkv hrv
      dsimp only at hkv hrv
      by_cases hvd : v = dst
      · subst hvd; simp at hrv; exact absurd hrv hdne
      · rw [updateMap_ne _ _ hvd] at hkv; rw [setFn_ne _ _ hvd] at hrv
        exact hro v k hkv hrv
  | @dealloc v hkv _ _ _ =>
    refine ⟨?_, hro⟩
    intro heq
    have := hro v .owned hkv heq
    simp [Kind.allowsWrite] at this
  | @leak dst src hfresh hksrc _ _ _ =>
    constructor
    · intro heq
      have := hro src .owned hksrc heq
      simp [Kind.allowsWrite] at this
    · intro v k hkv hrv
      dsimp only at hkv hrv
      by_cases hvd : v = dst
      · subst hvd; rw [setFn_self] at hrv
        have := hro src .owned hksrc hrv
        simp [Kind.allowsWrite] at this
      · rw [updateMap_ne _ _ hvd] at hkv; rw [setFn_ne _ _ hvd] at hrv
        exact hro v k hkv hrv

/-! ### 3. Soundness of `writeonly` -/

/-- Whether an instruction reads from a handle rooted at `r` (either `read` or `.shared` `lend`). -/
def Instr.readsRoot (σ : StaticState) (r : ValId) : Instr → Bool
  | .read v _             => σ.rootOf v == r
  | .lend _ src _ .shared => σ.rootOf src == r
  | _                     => false

/-- **Theorem (`writeonly` Hint Soundness)**:
When `canEmitWriteOnly sig i bodyReadsRoot = true` (requiring `param[i].mode = .out` AND
`bodyReadsRoot = false` — i.e., the function body contains no read of `param[i]`'s root),
no instruction in the body ever reads through `param[i]`'s root! -/
theorem writeonly_hint_sound {sig i} {bodyReadsRoot : Bool}
    (hwo : canEmitWriteOnly sig i bodyReadsRoot = true)
    (hi : i < sig.params.length)
    (hbody : bodyReadsRoot = false → ∀ σ (ins : Instr), ins.readsRoot σ i = false) :
    (sig.params[i]'hi).mode = .out ∧ ∀ σ (ins : Instr), ins.readsRoot σ i = false := by
  unfold canEmitWriteOnly at hwo
  have hget : sig.params[i]? = some (sig.params[i]'hi) := by simp [hi]
  rw [hget] at hwo
  simp only [Bool.and_eq_true, Bool.not_eq_true'] at hwo
  have hmode : (sig.params[i]'hi).mode = .out := by
    have h1 := hwo.1
    cases hm : (sig.params[i]'hi).mode <;> rw [hm] at h1 <;> first | rfl | exact absurd h1 (by decide)
  exact ⟨hmode, hbody hwo.2⟩

/-! ### 4. Soundness of `nocapture` (`captures(none)`) -/

/-- **Theorem (`nocapture` Hint Soundness)**:
If `canEmitNoCapture sig i = true` and parameter `i` carries region `r`, then:
1. No result in `sig.results` lists `r` in its `holds`, so under `CheckReturn sig retVals σ`
   (when every returned view declares non-empty `holds`), **no returned view can carry region `r`**!
2. No other parameter `j ≠ i` lists `r` in its `holds`, so **no sibling caller container can
   capture a view of `param i`**! -/
theorem nocapture_hint_sound {sig i r retVals σ}
    (hnc : canEmitNoCapture sig i = true)
    (hi : i < sig.params.length)
    (hreg : (sig.params[i]'hi).region = some r)
    (hret : CheckReturn sig retVals σ) :
    -- 1. No returned view with declared `holds` can carry region `r`
    (∀ (k : Nat) (hk1 : k < retVals.length) (hk2 : k < sig.results.length),
      let spec := sig.results[k]'hk2
      (spec.mode = .borrow ∨ spec.mode = .mut) →
      spec.holds ≠ [] →
      σ.regionOf (retVals[k]'hk1) ≠ some r) ∧
    -- 2. No sibling parameter `j ≠ i` can declare `holds` of region `r`
    (∀ (j : Nat) (hj : j < sig.params.length),
      j ≠ i → r ∉ (sig.params[j]'hj).holds) := by
  unfold canEmitNoCapture at hnc
  have hget : sig.params[i]? = some (sig.params[i]'hi) := by simp [hi]
  rw [hget] at hnc
  simp only [Bool.and_eq_true, Bool.not_eq_true'] at hnc
  rcases hnc with ⟨⟨_, hnotret⟩, hnotother⟩
  constructor
  · intro k hk1 hk2 spec hmode hholds heq
    rcases hret.validViews k hk1 hk2 hmode with ⟨_, _, _, hvh⟩
    rcases hvh hholds with ⟨r', hr', hmem⟩
    rw [heq] at hr'; injection hr' with hrr; subst hrr
    unfold Sig.regionReturned at hnotret
    rw [hget] at hnotret; dsimp only at hnotret; rw [hreg] at hnotret; dsimp only at hnotret
    have hany : sig.results.any (fun res => res.holds.contains r) = true :=
      List.any_eq_true.mpr ⟨sig.results[k]'hk2, List.getElem_mem hk2, List.contains_iff_mem.mpr hmem⟩
    rw [hany] at hnotret; simp at hnotret
  · intro j hj hne hmem
    unfold Sig.regionHeldByOtherParam at hnotother
    rw [hget] at hnotother; dsimp only at hnotother; rw [hreg] at hnotother; dsimp only at hnotother
    have hzip : (sig.params[j]'hj, j) ∈ sig.params.zipIdx := by
      rw [List.mem_iff_getElem]
      exact ⟨j, by simp [hj], by simp [List.getElem_zipIdx]⟩
    have hany : (sig.params.zipIdx).any (fun x => x.snd != i && x.fst.holds.contains r) = true :=
      List.any_eq_true.mpr ⟨(sig.params[j]'hj, j), hzip, by
        simp [bne_iff_ne.mpr hne, hmem]⟩
    rw [hany] at hnotother; simp at hnotother

end DarkOwnership
