import DarkOwnership.Calls

/-!
# Dark DIL Ownership System — Aggregates (Structs), Partial Moves & Field Disjointness

Formalizes `struct.make`, `struct.extract`, `struct.insert`, and `struct.unpack`
(`crates/dil/src/parser/passes/ownership/{env,leaves,checks}.rs`):
- Per-field ownership (`FieldEntry` / `DynField`), partial-move tracking (`taken`),
  and exact `settle` (`live = false` once every `.owned` field has been extracted).
- **Aggregate Non-Aliasing (`E182`)**: two distinct fields `f₁ ≠ f₂` of a struct may
  never overlap in concrete memory if either field's resulting kind allows writes
  (`.owned`, `.exclusive`, `.stack`, `.out`) — regardless of whether an explicit
  `{mut}` attribute was written on `struct.make` / `struct.insert`.
- **Overwrite Protection (`E175`)**: `struct.insert` cannot overwrite an untaken `.owned` field.
- **No Use-After-Partial-Move (`E163`)**: reading/extracting a taken field or unpacking/using
  a partially-moved struct whole is rejected.
- **No Stack Escape (`E173`)**: a struct carrying a `.stackLocal` field cannot escape the frame.

Every theorem is kernel-verified with zero `sorry`s and zero custom axioms.
-/

namespace DarkOwnership

/-! ### Static & Dynamic Struct Representations -/

/-- Static ownership metadata for one field leaf inside a struct (`leaves.rs`). -/
structure FieldEntry where
  kind    : Kind
  place   : Place
  region  : Option RegionName
  isLocal : Bool
  isStack : Bool
  deriving DecidableEq, Repr

/-- Static state of a struct SSA value (`env.rs`: `leaves`, `taken`, `moved`, `live`). -/
structure StaticStruct where
  fieldNames : List FieldName
  fields     : FieldName → Option FieldEntry
  taken      : FieldName → Bool
  moved      : Bool
  live       : Bool

/-- Dynamic state of one field leaf inside a runtime struct value (`oracle.rs::V::Struct`). -/
structure DynField where
  buf   : BufId
  path  : Path
  kind  : Kind
  reg   : Option RegionName
  taken : Bool
  deriving DecidableEq, Repr

/-- Dynamic state of a runtime struct value. -/
structure DynStruct where
  fields : FieldName → Option DynField
  moved  : Bool

/-- Functional update on `FieldName → α` maps. -/
def setField {α : Type} (f : FieldName → α) (k : FieldName) (v : α) : FieldName → α :=
  fun x => if x = k then v else f x

@[simp] theorem setField_self {α : Type} (f : FieldName → α) (k : FieldName) (v : α) :
    setField f k v k = v := by
  simp [setField]

@[simp] theorem setField_ne {α : Type} (f : FieldName → α) {k x : FieldName} (v : α) (h : x ≠ k) :
    setField f k v x = f x := by
  simp [setField, h]

/-- Whether a struct still has at least one untaken `.owned` field (`env.rs::settle`). -/
def StaticStruct.hasUntakenOwned (st : StaticStruct) : Bool :=
  st.fieldNames.any fun f =>
    match st.fields f with
    | some fe => fe.kind == .owned && !(st.taken f)
    | none    => false

/-- Whether a struct has ANY taken field (`env.rs::first_taken`). -/
def StaticStruct.hasAnyTaken (st : StaticStruct) : Bool :=
  st.fieldNames.any fun f => st.taken f

/-- Whether a struct carries any untaken local (heap or stack) field (`E173` / `E177`). -/
def StaticStruct.hasUntakenLocal (st : StaticStruct) : Bool :=
  st.fieldNames.any fun f =>
    match st.fields f with
    | some fe => fe.isLocal && !(st.taken f)
    | none    => false

/-- Static non-aliasing check for a list of struct fields (`E182`):
for any two distinct fields `f₁ ≠ f₂` that are present and not taken, if EITHER field's
kind allows writes (`allowsWrite = true`, covering `.owned`, `.exclusive`, `.stack`, `.out`),
their static places must be disjoint (`placesOverlap = false`). -/
def StructFieldsDisjoint (st : StaticStruct) : Prop :=
  ∀ f₁ f₂ fe₁ fe₂,
    f₁ ≠ f₂ →
    st.fields f₁ = some fe₁ →
    st.fields f₂ = some fe₂ →
    st.taken f₁ = false →
    st.taken f₂ = false →
    (fe₁.kind.allowsWrite = true ∨ fe₂.kind.allowsWrite = true) →
    placesOverlap fe₁.place fe₂.place = false

/-! ### Struct Simulation Invariant (`StructConsistent`) -/

/-- Simulation invariant between a static `StaticStruct` and dynamic `DynStruct` against a
backing heap/root map `(rootBuf, δ)`. -/
structure StructConsistent (rootBuf : ValId → Option BufId) (δ : DynState)
    (st : StaticStruct) (ds : DynStruct) : Prop where
  /-- Every defined field name appears in `st.fieldNames`. -/
  fieldsComplete : ∀ f fe, st.fields f = some fe → f ∈ st.fieldNames
  /-- Static `moved = false` guarantees the dynamic struct has not been consumed. -/
  notMoved : st.moved = false → ds.moved = false
  /-- Static field disjointness (`E182` invariant). -/
  fieldsDisjoint : StructFieldsDisjoint st
  /-- Every statically present, untaken field matches its dynamic leaf and points to a live buffer. -/
  fieldMatch : ∀ f fe,
    st.fields f = some fe →
    st.taken f = false →
    ∃ df db,
      ds.fields f = some df ∧
      df.taken = false ∧
      df.kind = fe.kind ∧
      df.path = fe.place.path ∧
      df.reg = fe.region ∧
      rootBuf fe.place.root = some df.buf ∧
      δ.heap df.buf = some db ∧
      db.status ≠ .freed ∧
      (fe.kind = .owned → db.status = .live ∧ db.origin ≠ .stackLocal) ∧
      (fe.kind = .stack → fe.isStack = true) ∧
      (db.origin.isLocal = true → db.status ≠ .leaked → fe.isLocal = true)
  /-- Reverse tracking: every dynamically untaken field is statically present and untaken. -/
  dynUntakenTracked : ∀ f df,
    ds.fields f = some df →
    df.taken = false →
    ∃ fe, st.fields f = some fe ∧ st.taken f = false
  /-- Exact `settle` invariant: if the struct is not moved and has any untaken `.owned` field,
      then `st.live = true`. -/
  liveSettle : st.moved = false →
    (∀ f fe, st.fields f = some fe → fe.kind = .owned → st.taken f = false → st.live = true)

/-! ### Key Structural Safety Theorems -/

/-- **Theorem (Distinct-Field Mutable Extract Disjointness — `E182` Payoff)**:
In any `StructConsistent` struct (with injective `rootBuf`), extracting two distinct untaken
fields `f₁ ≠ f₂` where at least one is mutable (`allowsWrite = true`) yields handles that are
**strictly disjoint at every concrete memory location under every runtime valuation `ρ`**.
This is the exact property broken when `struct.make %m, %m` fails to check `Kind::Exclusive`! -/
theorem distinct_field_extracts_disjoint {rootBuf σ δ st ds}
    (hc : ConsistentWith rootBuf σ δ)
    (hs : StructConsistent rootBuf δ st ds)
    {f₁ f₂ : FieldName} {fe₁ fe₂ : FieldEntry} {df₁ df₂ : DynField}
    (hne : f₁ ≠ f₂)
    (hf1 : st.fields f₁ = some fe₁) (hf2 : st.fields f₂ = some fe₂)
    (ht1 : st.taken f₁ = false) (ht2 : st.taken f₂ = false)
    (hmut : fe₁.kind.allowsWrite = true ∨ fe₂.kind.allowsWrite = true)
    (hdf1 : ds.fields f₁ = some df₁) (hdf2 : ds.fields f₂ = some df₂) :
    ∀ ρ, df₁.buf = df₂.buf → ∀ cp : ConcretePath, ¬ (df₁.path.covers ρ cp ∧ df₂.path.covers ρ cp) := by
  intro ρ hbeq cp ⟨hc1, hc2⟩
  rcases hs.fieldMatch f₁ fe₁ hf1 ht1 with ⟨df1', _, h1, _, _, hp1, _, hrb1, _, _, _, _, _⟩
  rcases hs.fieldMatch f₂ fe₂ hf2 ht2 with ⟨df2', _, h2, _, _, hp2, _, hrb2, _, _, _, _, _⟩
  rw [hdf1] at h1; injection h1 with eq1; subst eq1
  rw [hdf2] at h2; injection h2 with eq2; subst eq2
  have hov := hs.fieldsDisjoint f₁ f₂ fe₁ fe₂ hne hf1 hf2 ht1 ht2 hmut
  have hreq : fe₁.place.root = fe₂.place.root :=
    hc.rootBufInj fe₁.place.root fe₂.place.root df₁.buf hrb1 (by rw [hbeq]; exact hrb2)
  have hdisj := placesOverlap_sound hov ρ ⟨fe₁.place.root, cp⟩
  apply hdisj
  constructor
  · exact ⟨rfl, by rw [← hp1]; exact hc1⟩
  · exact ⟨hreq.symm, by rw [← hp2]; exact hc2⟩

/-! ### `struct.make` Construction Soundness -/

/-- Resulting leaf kind when placing a handle of kind `k` into a struct field with optional mode
(`leaves.rs::lent_as`). -/
def fieldKindOf (k : Kind) : Option Mode → Kind
  | some .borrow => .borrowed
  | some .mut    => .exclusive
  | some .own    => k
  | some .out    => .exclusive
  | some .alias  => .alias
  | none         => k

/-- Static check for `struct.make` building a struct from a list of `(fieldName, valId, mode?)` specs. -/
structure CheckStructMake (σ : StaticState)
    (specs : List (FieldName × ValId × Option Mode)) : Prop where
  /-- Field names are distinct (`Nodup`). -/
  distinctNames : (specs.map Prod.fst).Nodup
  /-- Every field operand is statically defined, non-moved, and mode-compatible. -/
  validOperands : ∀ f v m, (f, v, m) ∈ specs →
    ∃ k,
      σ.kinds v = some k ∧
      σ.moved v = false ∧
      (m = some .own → k = .owned) ∧
      (m = some .mut → k.allowsWrite = true) ∧
      (m = some .borrow ∨ m = some .mut → σ.uninit (σ.rootOf v) = false) ∧
      (k = .owned → m = none ∨ m = some .own → σ.slotFull (σ.rootOf v) = false)
  /-- **Aggregate Non-Aliasing (`E182`)**: for any two distinct fields `(f₁, v₁, m₁)` and
      `(f₂, v₂, m₂)`, if EITHER resulting field kind allows writes (`(fieldKindOf kᵢ mᵢ).allowsWrite = true`),
      then their static places must be disjoint (`placesOverlap = false`)! -/
  pairwiseNoAlias : ∀ f₁ v₁ m₁ k₁ f₂ v₂ m₂ k₂,
    (f₁, v₁, m₁) ∈ specs →
    (f₂, v₂, m₂) ∈ specs →
    f₁ ≠ f₂ →
    σ.kinds v₁ = some k₁ →
    σ.kinds v₂ = some k₂ →
    ((fieldKindOf k₁ m₁).allowsWrite = true ∨ (fieldKindOf k₂ m₂).allowsWrite = true) →
    placesOverlap ⟨σ.rootOf v₁, σ.pathOf v₁⟩ ⟨σ.rootOf v₂, σ.pathOf v₂⟩ = false

/-- Build the resulting `StaticStruct` from `specs`. -/
def buildStaticStruct (σ : StaticState)
    (specs : List (FieldName × ValId × Option Mode)) : StaticStruct :=
  let lookup (f : FieldName) : Option FieldEntry :=
    match specs.find? (fun e => e.1 == f) with
    | none => none
    | some (_, v, m) =>
        match σ.kinds v with
        | none => none
        | some k =>
            some {
              kind    := fieldKindOf k m
              place   := ⟨σ.rootOf v, σ.pathOf v⟩
              region  := σ.regionOf v
              isLocal := σ.isLocal v
              isStack := k == .stack
            }
  let base : StaticStruct := {
    fieldNames := specs.map Prod.fst
    fields     := lookup
    taken      := fun _ => false
    moved      := false
    live       := false
  }
  { base with live := base.hasUntakenOwned }

/-- Build the resulting `DynStruct` from `specs` and `δ`. -/
def buildDynStruct (δ : DynState)
    (specs : List (FieldName × ValId × Option Mode)) : DynStruct :=
  { moved := false
    fields := fun f =>
      match specs.find? (fun e => e.1 == f) with
      | none => none
      | some (_, v, m) =>
          match δ.env v with
          | some (.handle b path k reg) =>
              some { buf := b, path := path, kind := fieldKindOf k m, reg := reg, taken := false }
          | _ => none }

private theorem find?_some_mem {α : Type} {p : α → Bool} {l : List α} {x : α}
    (h : l.find? p = some x) : x ∈ l ∧ p x = true := by
  induction l with
  | nil => simp at h
  | cons a as ih =>
    simp only [List.find?] at h
    cases hpa : p a with
    | true =>
      rw [hpa] at h; injection h with hax; subst hax
      exact ⟨List.mem_cons_self, hpa⟩
    | false =>
      rw [hpa] at h
      rcases ih h with ⟨hmem, hpx⟩
      exact ⟨List.mem_cons_of_mem _ hmem, hpx⟩

/-- **Theorem (`struct.make` Soundness)**:
If `CheckStructMake σ specs` passes in a consistent state `ConsistentWith rootBuf σ δ`,
then `buildStaticStruct σ specs` and `buildDynStruct δ specs` satisfy `StructConsistent`
— guaranteeing `noAliasedMutFields` (`E182`), `fieldMatch`, `liveSettle`, and stack tracking! -/
theorem structMake_sound {rootBuf σ δ specs}
    (hc : ConsistentWith rootBuf σ δ)
    (hchk : CheckStructMake σ specs) :
    StructConsistent rootBuf δ (buildStaticStruct σ specs) (buildDynStruct δ specs) := by
  constructor
  · -- fieldsComplete
    intro f fe hf
    simp only [buildStaticStruct] at hf
    cases hfind : specs.find? (fun e => e.1 == f) with
    | none => rw [hfind] at hf; simp at hf
    | some e =>
      rcases find?_some_mem hfind with ⟨hmem, heq⟩
      have hfeq : e.1 = f := eq_of_beq heq
      rw [← hfeq]
      exact List.mem_map_of_mem hmem
  · -- notMoved
    intro _; rfl
  · -- fieldsDisjoint (`E182`)
    intro f₁ f₂ fe₁ fe₂ hne hf1 hf2 _ _ hmut
    simp only [buildStaticStruct] at hf1 hf2
    cases hfind1 : specs.find? (fun e => e.1 == f₁) with
    | none => rw [hfind1] at hf1; simp at hf1
    | some e1 =>
      cases hfind2 : specs.find? (fun e => e.1 == f₂) with
      | none => rw [hfind2] at hf2; simp at hf2
      | some e2 =>
        rw [hfind1] at hf1; rw [hfind2] at hf2
        rcases find?_some_mem hfind1 with ⟨hmem1, heq1⟩
        rcases find?_some_mem hfind2 with ⟨hmem2, heq2⟩
        rcases e1 with ⟨ef1, v1, m1⟩
        rcases e2 with ⟨ef2, v2, m2⟩
        have hf1eq : ef1 = f₁ := eq_of_beq heq1
        have hf2eq : ef2 = f₂ := eq_of_beq heq2
        subst hf1eq hf2eq
        cases hk1 : σ.kinds v1 with
        | none => simp [hk1] at hf1
        | some k1 =>
          cases hk2 : σ.kinds v2 with
          | none => simp [hk2] at hf2
          | some k2 =>
            simp only [hk1] at hf1; injection hf1 with hfe1; subst hfe1
            simp only [hk2] at hf2; injection hf2 with hfe2; subst hfe2
            exact hchk.pairwiseNoAlias ef1 v1 m1 k1 ef2 v2 m2 k2 hmem1 hmem2 hne hk1 hk2 hmut
  · -- fieldMatch
    intro f fe hf _
    simp only [buildStaticStruct] at hf
    cases hfind : specs.find? (fun e => e.1 == f) with
    | none => rw [hfind] at hf; simp at hf
    | some e =>
      rw [hfind] at hf
      rcases find?_some_mem hfind with ⟨hmem, heq⟩
      rcases e with ⟨ef, v, m⟩
      have hfeq : ef = f := eq_of_beq heq
      subst hfeq
      rcases hchk.validOperands ef v m hmem with ⟨k, hkv, hnm, _, _, _, _⟩
      simp only [hkv] at hf; injection hf with hfe; subst hfe
      rcases hc.notMovedHandle v k hkv hnm with ⟨b, path, reg, db, henv, hdb, halive⟩
      rcases hc.handleMatch v b path k reg henv with
        ⟨db', hdb', _, _, hrb, hp, hreg, hloc, hown, _, _, _⟩
      rw [hdb] at hdb'; injection hdb' with h; subst h
      refine ⟨{ buf := b, path := path, kind := fieldKindOf k m, reg := reg, taken := false }, db,
        by simp [buildDynStruct, hfind, henv], rfl, rfl, hp.symm, hreg.symm, hrb, hdb, halive, ?_, ?_, ?_⟩
      · intro hko
        have hkeq : k = .owned := by
          cases m with
          | none => exact hko
          | some mm => cases mm <;> simp [fieldKindOf] at hko; exact hko
        rcases hown hkeq with ⟨hlive, _, hns, _, _⟩
        exact ⟨hlive, hns⟩
      · intro hst
        cases m with
        | none => simp [fieldKindOf] at hst; rw [hst]; rfl
        | some mm =>
          cases mm <;> simp [fieldKindOf] at hst
          rw [hst]; rfl
      · exact hloc
  · -- dynUntakenTracked
    intro f df hdf _
    simp only [buildDynStruct] at hdf
    cases hfind : specs.find? (fun e => e.1 == f) with
    | none => rw [hfind] at hdf; simp at hdf
    | some e =>
      rw [hfind] at hdf
      rcases find?_some_mem hfind with ⟨hmem, heq⟩
      rcases e with ⟨ef, v, m⟩
      have hfeq : ef = f := eq_of_beq heq
      subst hfeq
      rcases hchk.validOperands ef v m hmem with ⟨k, hkv, _, _, _, _, _⟩
      let fe : FieldEntry :=
        { kind := fieldKindOf k m
          place := ⟨σ.rootOf v, σ.pathOf v⟩
          region := σ.regionOf v
          isLocal := σ.isLocal v
          isStack := k == .stack }
      refine ⟨fe, ?_, rfl⟩
      simp [buildStaticStruct, hfind, hkv, fe]
  · -- liveSettle
    intro _ f fe hf hko _
    simp only [buildStaticStruct, StaticStruct.hasUntakenOwned, List.any_eq_true]
    have hmem : f ∈ specs.map Prod.fst := by
      simp only [buildStaticStruct] at hf
      cases hfind : specs.find? (fun e => e.1 == f) with
      | none => rw [hfind] at hf; simp at hf
      | some e =>
        rcases find?_some_mem hfind with ⟨hm, heq⟩
        rw [← eq_of_beq heq]
        exact List.mem_map_of_mem hm
    refine ⟨f, hmem, ?_⟩
    simp only [buildStaticStruct] at hf ⊢
    rw [hf]
    dsimp only
    rw [hko]
    rfl

/-! ### `struct.extract` (Borrow / Mut / Own + `settle`) Soundness -/

/-- Static post-state after `struct.extract %s, f {own}` (`env.rs::extract_effects` + `settle`). -/
def afterExtractOwn (st : StaticStruct) (f : FieldName) : StaticStruct :=
  let st1 := { st with taken := setField st.taken f true }
  { st1 with live := st1.hasUntakenOwned }

/-- Dynamic post-state after `struct.extract %s, f {own}`. -/
def dynAfterExtractOwn (ds : DynStruct) (f : FieldName) : DynStruct :=
  { ds with
    fields := fun x =>
      if x = f then
        match ds.fields f with
        | some df => some { df with taken := true }
        | none    => none
      else ds.fields x }

/-- **Theorem (`struct.extract {own}` + `settle` Soundness — `E163`, `E169`)**:
If `st` is `StructConsistent` with `ds`, `st.moved = false`, `st.fields f = some fe`,
`fe.kind = .owned`, and `st.taken f = false`, then:
1. The dynamic field `f` is present, untaken (`df.taken = false` — zero use-after-partial-move),
   owned, and points to a live non-stack buffer.
2. `afterExtractOwn st f` and `dynAfterExtractOwn ds f` preserve `StructConsistent`
   (including exact `settle`: `live = false` only when ZERO untaken `.owned` fields remain!). -/
theorem structExtractOwn_sound {rootBuf δ st ds f fe}
    (hs : StructConsistent rootBuf δ st ds)
    (hnm : st.moved = false)
    (hf : st.fields f = some fe)
    (hko : fe.kind = .owned)
    (ht : st.taken f = false) :
    (∃ df db,
      ds.fields f = some df ∧ df.taken = false ∧ df.kind = .owned ∧
      δ.heap df.buf = some db ∧ db.status = .live ∧ db.origin ≠ .stackLocal) ∧
    StructConsistent rootBuf δ (afterExtractOwn st f) (dynAfterExtractOwn ds f) := by
  rcases hs.fieldMatch f fe hf ht with ⟨df, db, hdf, hdft, hdk, _, _, _, hdb, _, hown, _, _⟩
  rcases hown hko with ⟨hlive, hns⟩
  refine ⟨⟨df, db, hdf, hdft, by rw [hdk, hko], hdb, hlive, hns⟩, ?_⟩
  constructor
  · exact hs.fieldsComplete
  · intro _; exact hs.notMoved hnm
  · -- fieldsDisjoint
    intro f₁ f₂ fe₁ fe₂ hne hf1 hf2 ht1 ht2 hmut
    simp only [afterExtractOwn] at ht1 ht2
    have h1ne : f₁ ≠ f := by intro heq; subst heq; simp at ht1
    have h2ne : f₂ ≠ f := by intro heq; subst heq; simp at ht2
    rw [setField_ne _ _ h1ne] at ht1
    rw [setField_ne _ _ h2ne] at ht2
    exact hs.fieldsDisjoint f₁ f₂ fe₁ fe₂ hne hf1 hf2 ht1 ht2 hmut
  · -- fieldMatch
    intro g feg hfg htg
    simp only [afterExtractOwn] at htg
    have hne : g ≠ f := by intro heq; subst heq; simp at htg
    rw [setField_ne _ _ hne] at htg
    rcases hs.fieldMatch g feg hfg htg with ⟨dfg, dbg, hdfg, hdftg, h1, h2, h3, h4, h5, h6, h7, h8, h9⟩
    exact ⟨dfg, dbg, by simp [dynAfterExtractOwn, hne, hdfg], hdftg, h1, h2, h3, h4, h5, h6, h7, h8, h9⟩
  · -- dynUntakenTracked
    intro g dfg hdfg hdftg
    by_cases hgf : g = f
    · subst hgf
      simp only [dynAfterExtractOwn, ↓reduceIte] at hdfg
      cases hdsf : ds.fields g with
      | none => rw [hdsf] at hdfg; simp at hdfg
      | some d =>
        rw [hdsf] at hdfg; injection hdfg with eq; rw [← eq] at hdftg; simp at hdftg
    · simp only [dynAfterExtractOwn, hgf, ↓reduceIte] at hdfg
      rcases hs.dynUntakenTracked g dfg hdfg hdftg with ⟨feg, hfg, htg⟩
      exact ⟨feg, hfg, by simp [afterExtractOwn, hgf, htg]⟩
  · -- liveSettle
    intro _ g feg hfg hkog htg
    simp only [afterExtractOwn, StaticStruct.hasUntakenOwned, List.any_eq_true]
    refine ⟨g, hs.fieldsComplete g feg hfg, ?_⟩
    simp only [afterExtractOwn] at hfg htg
    rw [hfg, htg]
    dsimp only
    rw [hkog]
    rfl

/-! ### `struct.insert` (Overwrite Protection `E175` + Partial-Move Preservation) Soundness -/

/-- Static check for `struct.insert %val into %s, f` (`env.rs::insert_effects` + `E175` + `E182`). -/
structure CheckStructInsert (σ : StaticState) (st : StaticStruct)
    (val : ValId) (f : FieldName) (m : Option Mode) : Prop where
  /-- Struct is not moved and `f` is a field of `st`. -/
  notMoved : st.moved = false
  hasField : f ∈ st.fieldNames
  /-- **Overwrite Protection (`E175`)**: if field `f` previously held an `.owned` buffer,
      it MUST already have been taken out (`st.taken f = true`), otherwise inserting leaks it! -/
  noOverwriteOwned : ∀ oldFe, st.fields f = some oldFe → oldFe.kind = .owned → st.taken f = true
  /-- Inserted operand `val` is defined, non-moved, and mode-compatible. -/
  valValid : ∃ k,
    σ.kinds val = some k ∧
    σ.moved val = false ∧
    (m = some .own → k = .owned) ∧
    (m = some .mut → k.allowsWrite = true) ∧
    (m = some .borrow ∨ m = some .mut → σ.uninit (σ.rootOf val) = false) ∧
    (k = .owned → m = none ∨ m = some .own → σ.slotFull (σ.rootOf val) = false)
  /-- **Aggregate Non-Aliasing (`E182`)**: the inserted field cannot alias any OTHER untaken
      field `g ≠ f` of `st` when either field allows writes! -/
  noAliasOther : ∀ k g feg,
    σ.kinds val = some k →
    g ≠ f →
    st.fields g = some feg →
    st.taken g = false →
    ((fieldKindOf k m).allowsWrite = true ∨ feg.kind.allowsWrite = true) →
    placesOverlap ⟨σ.rootOf val, σ.pathOf val⟩ feg.place = false

/-- Static post-state of the rebuilt struct returned by `struct.insert %val into %s, f`.
Preserves `taken` bits of all other fields `g ≠ f` and marks `f` present & untaken (`env.rs:1560`). -/
def afterStructInsert (σ : StaticState) (st : StaticStruct)
    (val : ValId) (f : FieldName) (m : Option Mode) (k : Kind) : StaticStruct :=
  let newFe : FieldEntry := {
    kind    := fieldKindOf k m
    place   := ⟨σ.rootOf val, σ.pathOf val⟩
    region  := σ.regionOf val
    isLocal := σ.isLocal val
    isStack := k == .stack
  }
  let base : StaticStruct := {
    fieldNames := st.fieldNames
    fields     := setField st.fields f (some newFe)
    taken      := setField st.taken f false
    moved      := false
    live       := false
  }
  { base with live := base.hasUntakenOwned }

/-- Dynamic post-state of the rebuilt struct returned by `struct.insert`. -/
def dynAfterStructInsert (ds : DynStruct) (f : FieldName) (newDf : DynField) : DynStruct :=
  { moved := false
    fields := setField ds.fields f (some newDf) }

/-- **Theorem (`struct.insert` Soundness — `E175` + `E182` + Partial-Move Preservation)**:
If `CheckStructInsert σ st val f m` passes on a consistent struct `StructConsistent rootBuf δ st ds`,
then:
1. **No leaked owned field (`E175`)**: any previous `.owned` buffer in field `f` was already moved out (`df.taken = true`).
2. The rebuilt struct preserves `StructConsistent` — including `fieldsDisjoint` (`E182`),
   `liveSettle`, and all other fields' `taken` status! -/
theorem structInsert_sound {rootBuf σ δ st ds val f m k}
    (hc : ConsistentWith rootBuf σ δ)
    (hs : StructConsistent rootBuf δ st ds)
    (hchk : CheckStructInsert σ st val f m)
    (hkv : σ.kinds val = some k) :
    (∀ oldDf, ds.fields f = some oldDf → oldDf.kind = .owned → oldDf.taken = true) ∧
    (∃ newDf,
      StructConsistent rootBuf δ
        (afterStructInsert σ st val f m k)
        (dynAfterStructInsert ds f newDf)) := by
  rcases hchk.valValid with ⟨k', hk', hnmv, _, _, _, _⟩
  rw [hkv] at hk'; injection hk' with hkeq; subst hkeq
  rcases hc.notMovedHandle val k hkv hnmv with ⟨b, path, reg, db, henv, hdb, halive⟩
  rcases hc.handleMatch val b path k reg henv with
    ⟨db', hdb', _, _, hrb, hp, hreg, hloc, hown, _, _, _⟩
  rw [hdb] at hdb'; injection hdb' with h; subst h
  refine ⟨?_, ?_⟩
  · -- 1. No overwritten untaken `.owned` field (`E175`)
    intro oldDf hold hko
    cases ht : oldDf.taken with
    | true => rfl
    | false =>
      rcases hs.dynUntakenTracked f oldDf hold ht with ⟨oldFe, hfe, hst_f⟩
      rcases hs.fieldMatch f oldFe hfe hst_f with ⟨oldDf', _, h1, _, hdk, _, _, _, _, _, _, _, _⟩
      rw [hold] at h1; injection h1 with heq; subst heq
      have hfe_own : oldFe.kind = .owned := by rw [← hdk]; exact hko
      have := hchk.noOverwriteOwned oldFe hfe hfe_own
      rw [hst_f] at this; simp at this
  · -- 2. Rebuilt struct preserves `StructConsistent`
    let newDf : DynField := { buf := b, path := path, kind := fieldKindOf k m, reg := reg, taken := false }
    refine ⟨newDf, ?_⟩
    constructor
    · -- fieldsComplete
      intro g feg hfg
      simp only [afterStructInsert] at hfg ⊢
      by_cases hgf : g = f
      · rw [hgf]; exact hchk.hasField
      · rw [setField_ne _ _ hgf] at hfg; exact hs.fieldsComplete g feg hfg
    · -- notMoved
      intro _; rfl
    · -- fieldsDisjoint (`E182`)
      intro f₁ f₂ fe₁ fe₂ hne hf1 hf2 ht1 ht2 hmut
      simp only [afterStructInsert] at hf1 hf2 ht1 ht2
      by_cases h1 : f₁ = f
      · subst h1
        have h2 : f₂ ≠ f₁ := hne.symm
        rw [setField_self] at hf1; injection hf1 with eq1; subst eq1
        rw [setField_ne _ _ h2] at hf2 ht2
        exact hchk.noAliasOther k f₂ fe₂ hkv h2 hf2 ht2 hmut
      · by_cases h2 : f₂ = f
        · subst h2
          rw [setField_self] at hf2; injection hf2 with eq2; subst eq2
          rw [setField_ne _ _ h1] at hf1 ht1
          have hdisj := hchk.noAliasOther k f₁ fe₁ hkv h1 hf1 ht1 (Or.symm hmut)
          rw [placesOverlap_symm]
          exact hdisj
        · rw [setField_ne _ _ h1] at hf1 ht1
          rw [setField_ne _ _ h2] at hf2 ht2
          exact hs.fieldsDisjoint f₁ f₂ fe₁ fe₂ hne hf1 hf2 ht1 ht2 hmut
    · -- fieldMatch
      intro g feg hfg htg
      simp only [afterStructInsert] at hfg htg
      by_cases hgf : g = f
      · subst hgf
        rw [setField_self] at hfg; injection hfg with eq; subst eq
        refine ⟨newDf, db, by simp [dynAfterStructInsert], rfl, rfl, hp.symm, hreg.symm,
          hrb, hdb, halive, ?_, ?_, hloc⟩
        · intro hko
          have hkeq : k = .owned := by
            cases m with
            | none => exact hko
            | some mm => cases mm <;> simp [fieldKindOf] at hko; exact hko
          rcases hown hkeq with ⟨hlive, _, hns, _, _⟩
          exact ⟨hlive, hns⟩
        · intro hst
          cases m with
          | none => simp [fieldKindOf] at hst; rw [hst]; rfl
          | some mm =>
            cases mm <;> simp [fieldKindOf] at hst
            rw [hst]; rfl
      · rw [setField_ne _ _ hgf] at hfg htg
        rcases hs.fieldMatch g feg hfg htg with ⟨dfg, dbg, hdfg, hdftg, h1, h2, h3, h4, h5, h6, h7, h8, h9⟩
        exact ⟨dfg, dbg, by simp [dynAfterStructInsert, hgf, hdfg], hdftg, h1, h2, h3, h4, h5, h6, h7, h8, h9⟩
    · -- dynUntakenTracked
      intro g dfg hdfg hdftg
      simp only [dynAfterStructInsert] at hdfg
      by_cases hgf : g = f
      · subst hgf
        let fe : FieldEntry :=
          { kind := fieldKindOf k m
            place := ⟨σ.rootOf val, σ.pathOf val⟩
            region := σ.regionOf val
            isLocal := σ.isLocal val
            isStack := k == .stack }
        exact ⟨fe, by simp [afterStructInsert, fe], by simp [afterStructInsert]⟩
      · rw [setField_ne _ _ hgf] at hdfg
        rcases hs.dynUntakenTracked g dfg hdfg hdftg with ⟨feg, hfg, htg⟩
        exact ⟨feg, by simp [afterStructInsert, hgf, hfg], by simp [afterStructInsert, hgf, htg]⟩
    · -- liveSettle
      intro _ g feg hfg hkog htg
      simp only [afterStructInsert, StaticStruct.hasUntakenOwned, List.any_eq_true]
      have hmem : g ∈ st.fieldNames := by
        simp only [afterStructInsert] at hfg
        by_cases hgf : g = f
        · rw [hgf]; exact hchk.hasField
        · rw [setField_ne _ _ hgf] at hfg; exact hs.fieldsComplete g feg hfg
      refine ⟨g, hmem, ?_⟩
      simp only [afterStructInsert] at hfg htg
      rw [hfg, htg]
      dsimp only
      rw [hkog]
      rfl

/-! ### `struct.unpack` & Struct Return Soundness (`E163`, `E169`, `E173`) -/

/-- **Theorem (`struct.unpack` Whole-Struct Safety — `E163`)**:
If `st.moved = false` and `st.hasAnyTaken = false`, then every field `f` of `st` is guaranteed
present and untaken dynamically (`df.taken = false`) with a live non-freed buffer. -/
theorem structUnpack_sound {rootBuf δ st ds}
    (hs : StructConsistent rootBuf δ st ds)
    (hnm : st.moved = false)
    (hnoTaken : st.hasAnyTaken = false) :
    ds.moved = false ∧
    ∀ f fe, st.fields f = some fe →
      ∃ df db, ds.fields f = some df ∧ df.taken = false ∧ δ.heap df.buf = some db ∧ db.status ≠ .freed := by
  refine ⟨hs.notMoved hnm, ?_⟩
  intro f fe hf
  have hmem := hs.fieldsComplete f fe hf
  have htf : st.taken f = false := by
    unfold StaticStruct.hasAnyTaken at hnoTaken
    cases ht : st.taken f with
    | false => rfl
    | true =>
      have : st.fieldNames.any (fun x => st.taken x) = true :=
        List.any_eq_true.mpr ⟨f, hmem, ht⟩
      rw [this] at hnoTaken; simp at hnoTaken
  rcases hs.fieldMatch f fe hf htf with ⟨df, db, hdf, hdft, _, _, _, _, hdb, halive, _, _, _⟩
  exact ⟨df, db, hdf, hdft, hdb, halive⟩

/-- **Theorem (Struct Escape / Local & Stack-Slot Protection — `E173`, `E177`, `E169`)**:
If a struct `st` passes escape checks (`st.hasUntakenLocal = false`), then NO untaken field of
`ds` points to ANY local (heap or stack) non-leaked buffer (directly OR via a borrow/subview!).
And if `st.live = false` (all owned fields taken out via `settle`), then NO untaken `.owned`
field remains inside `ds`. -/
theorem structEscape_sound {rootBuf δ st ds}
    (hs : StructConsistent rootBuf δ st ds)
    (hnm : st.moved = false) :
    (st.hasUntakenLocal = false →
      ∀ f df db, ds.fields f = some df → df.taken = false → δ.heap df.buf = some db →
        db.origin.isLocal = false ∨ db.status = .leaked) ∧
    (st.live = false →
      ∀ f df, ds.fields f = some df → df.taken = false → df.kind ≠ .owned) := by
  constructor
  · intro hnoloc f df db hdf hdft hdb
    rcases hs.dynUntakenTracked f df hdf hdft with ⟨fe, hfe, htf⟩
    rcases hs.fieldMatch f fe hfe htf with ⟨df', db', h1, _, _, _, _, _, hdb', _, _, _, hloc⟩
    rw [hdf] at h1; injection h1 with eq1; subst eq1
    rw [hdb] at hdb'; injection hdb' with eq2; subst eq2
    cases hlo : db.origin.isLocal with
    | false => exact Or.inl rfl
    | true =>
      cases hst : db.status with
      | leaked => exact Or.inr rfl
      | _ =>
        have his := hloc hlo (by simp [hst])
        unfold StaticStruct.hasUntakenLocal at hnoloc
        have hmem := hs.fieldsComplete f fe hfe
        have : st.fieldNames.any (fun x => match st.fields x with | some e => e.isLocal && !st.taken x | none => false) = true :=
          List.any_eq_true.mpr ⟨f, hmem, by simp [hfe, his, htf]⟩
        rw [this] at hnoloc; simp at hnoloc
  · intro hnlive f df hdf hdft hko
    rcases hs.dynUntakenTracked f df hdf hdft with ⟨fe, hfe, htf⟩
    rcases hs.fieldMatch f fe hfe htf with ⟨df', _, h1, _, hdk, _, _, _, _, _, _, _, _⟩
    rw [hdf] at h1; injection h1 with eq1; subst eq1
    have hfe_own : fe.kind = .owned := by rw [← hdk]; exact hko
    have := hs.liveSettle hnm f fe hfe hfe_own htf
    rw [hnlive] at this; simp at this

end DarkOwnership
