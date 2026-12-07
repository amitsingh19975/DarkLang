import DarkOwnership.Basic

/-!
# Dark DIL Ownership System — Places, Paths, Strided Windows, and Overlap Soundness

Formalizes `crates/dil/src/parser/passes/ownership/places.rs` and proves that Dark's
static disjointness checks (`dimDisjoint`, `windowHas`, `pathsOverlap`, `placesOverlap`)
are mathematically sound over all integer offsets, positive or negative strides, and
arbitrary runtime valuations `ρ : BaseId → Int` of symbolic bases.
-/

namespace DarkOwnership

/-- Symbolic offset `base + k` (`places.rs::Off`). `base = none` means constant `k`. -/
structure Off where
  base : Option BaseId := none
  k    : Int
  deriving DecidableEq, Repr, BEq

/-- Evaluates a symbolic offset under a runtime valuation `ρ` for symbolic bases. -/
def Off.eval (ρ : BaseId → Int) (o : Off) : Int :=
  match o.base with
  | none   => o.k
  | some b => ρ b + o.k

/-- One dimension of a `memref.subview` window (`places.rs::Dim`). -/
structure Dim where
  offset : Option Off := none
  size   : Option Int := none
  stride : Option Int := none
  deriving DecidableEq, Repr, BEq

/-- Concrete semantics: integer coordinate `i` lies in dimension `d` under valuation `ρ`.
Unknown (`none`) or degenerate (`stride = 0`, `size < 0`) dimensions conservatively cover all `Int`. -/
def Dim.mem (ρ : BaseId → Int) (d : Dim) (i : Int) : Prop :=
  match d.offset, d.size, d.stride with
  | some o, some s, some t =>
      if t == 0 || s < 0 then True
      else ∃ j : Int, 0 ≤ j ∧ j < s ∧ i = o.eval ρ + j * t
  | _, _, _ => True

/-- Bounding interval `[lo, hi]` of a non-empty strided range `o + j * t` for `0 ≤ j < s`. -/
def dimBounds (ok s t : Int) : Int × Int :=
  let endPos := ok + (s - 1) * t
  (min ok endPos, max ok endPos)

/-- Exact Lean translation of `places.rs::windows_disjoint` for a single dimension:
returns `true` only when two windows share the same symbolic base, have valid size/stride,
and either their bounding intervals do not meet OR they have equal stride magnitude `> 1`
with distinct residue classes `(xo.k - yo.k) % |xt| ≠ 0` (e.g. even vs odd elements). -/
def dimDisjoint (x y : Dim) : Bool :=
  match x.offset, y.offset, x.size, y.size, x.stride, y.stride with
  | some xo, some yo, some xs, some ys, some xt, some yt =>
      if xo.base != yo.base || xs < 1 || ys < 1 || xt == 0 || yt == 0 then
        false
      else
        let (xl, xh) := dimBounds xo.k xs xt
        let (yl, yh) := dimBounds yo.k ys yt
        let absX := xt.natAbs
        let absY := yt.natAbs
        decide (xh < yl) || decide (yh < xl) ||
          (decide (absX = absY) && decide (absX > 1) && decide ((xo.k - yo.k) % (absX : Int) ≠ 0))
  | _, _, _, _, _, _ => false

private theorem mul_in_bounds (k : Int) {j s t : Int} (hj0 : 0 ≤ j) (hjs : j < s) :
    min k (k + (s - 1) * t) ≤ k + j * t ∧ k + j * t ≤ max k (k + (s - 1) * t) := by
  by_cases ht : 0 ≤ t
  · have h1 : 0 ≤ j * t := Int.mul_nonneg hj0 ht
    have h2 : j * t ≤ (s - 1) * t := Int.mul_le_mul_of_nonneg_right (by omega) ht
    have h3 : 0 ≤ (s - 1) * t := Int.mul_nonneg (by omega) ht
    constructor
    · rw [Int.min_eq_left (by omega)]; omega
    · rw [Int.max_eq_right (by omega)]; omega
  · have ht' : t ≤ 0 := by omega
    have h1 : j * t ≤ 0 := Int.mul_nonpos_of_nonneg_of_nonpos hj0 ht'
    have h2 : (s - 1) * t ≤ j * t := Int.mul_le_mul_of_nonpos_right (by omega) ht'
    have h3 : (s - 1) * t ≤ 0 := Int.mul_nonpos_of_nonneg_of_nonpos (by omega) ht'
    constructor
    · rw [Int.min_eq_right (by omega)]; omega
    · rw [Int.max_eq_left (by omega)]; omega

private theorem natAbs_dvd_self (t : Int) : ((t.natAbs : Int) ∣ t) := by
  cases Int.natAbs_eq t with
  | inl h => exact ⟨1, by omega⟩
  | inr h => exact ⟨-1, by omega⟩

private theorem emod_zero_of_dvd {a m : Int} (hd : m ∣ a) : a % m = 0 := by
  rcases hd with ⟨q, rfl⟩
  exact Int.mul_emod_right m q

/-- **Theorem (Single-Dimension Window Disjointness Soundness)**:
If `dimDisjoint x y = true`, then under EVERY runtime valuation `ρ` of symbolic bases,
no integer coordinate `i` belongs to both `x` and `y`. -/
theorem dimDisjoint_sound {x y : Dim} (h : dimDisjoint x y = true) :
    ∀ (ρ : BaseId → Int) (i : Int), ¬ (x.mem ρ i ∧ y.mem ρ i) := by
  intro ρ i ⟨hx, hy⟩
  unfold dimDisjoint at h
  cases hxo : x.offset with
  | none => simp [hxo] at h
  | some xo =>
  cases hyo : y.offset with
  | none => simp [hxo, hyo] at h
  | some yo =>
  cases hxs : x.size with
  | none => simp [hxo, hyo, hxs] at h
  | some xs =>
  cases hys : y.size with
  | none => simp [hxo, hyo, hxs, hys] at h
  | some ys =>
  cases hxt : x.stride with
  | none => simp [hxo, hyo, hxs, hys, hxt] at h
  | some xt =>
  cases hyt : y.stride with
  | none => simp [hxo, hyo, hxs, hys, hxt, hyt] at h
  | some yt =>
    simp only [hxo, hyo, hxs, hys, hxt, hyt] at h
    by_cases hguard : (xo.base != yo.base || xs < 1 || ys < 1 || xt == 0 || yt == 0) = true
    · simp [hguard] at h
    · simp only [Bool.not_eq_true] at hguard
      simp only [hguard, Bool.false_eq_true, ↓reduceIte] at h
      have hbase : xo.base = yo.base := by
        cases hb : (xo.base != yo.base) <;> simp_all
      have hxs1 : 1 ≤ xs := by
        cases hlt : decide (xs < 1)
        · have := of_decide_eq_false hlt; omega
        · simp_all
      have hys1 : 1 ≤ ys := by
        cases hlt : decide (ys < 1)
        · have := of_decide_eq_false hlt; omega
        · simp_all
      have hxt0 : xt ≠ 0 := by
        intro hz; subst hz; simp_all
      have hyt0 : yt ≠ 0 := by
        intro hz; subst hz; simp_all
      -- Extract witnesses `jx`, `jy` from `x.mem` and `y.mem`
      unfold Dim.mem at hx hy
      simp only [hxo, hxs, hxt, hyo, hys, hyt] at hx hy
      have hgx : (xt == 0 || xs < 0) = false := by
        have h1 : (xt == 0) = false := beq_false_of_ne hxt0
        have h2 : decide (xs < 0) = false := decide_eq_false (by omega)
        simp [h1, h2]
      have hgy : (yt == 0 || ys < 0) = false := by
        have h1 : (yt == 0) = false := beq_false_of_ne hyt0
        have h2 : decide (ys < 0) = false := decide_eq_false (by omega)
        simp [h1, h2]
      simp only [hgx, Bool.false_eq_true, ↓reduceIte] at hx
      simp only [hgy, Bool.false_eq_true, ↓reduceIte] at hy
      rcases hx with ⟨jx, hjx0, hjxs, hix⟩
      rcases hy with ⟨jy, hjy0, hjys, hiy⟩
      -- Same symbolic base implies `xo.eval ρ - yo.eval ρ = xo.k - yo.k`
      have hbaseDiff : xo.eval ρ - yo.eval ρ = xo.k - yo.k := by
        unfold Off.eval
        rw [hbase]
        cases yo.base <;> simp <;> omega
      have hrel : xo.k + jx * xt = yo.k + jy * yt := by omega
      -- Bounding interval facts for `xo.k + jx * xt` and `yo.k + jy * yt`
      have ⟨hbx_lo, hbx_hi⟩ := mul_in_bounds xo.k hjx0 hjxs (t := xt)
      have ⟨hby_lo, hby_hi⟩ := mul_in_bounds yo.k hjy0 hjys (t := yt)
      -- Split the three disjuncts of `h`
      simp only [Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq, dimBounds] at h
      rcases h with (h_xy | h_yx) | ⟨⟨habs, _⟩, hmod⟩
      · -- Case 1: xh < yl
        have : min yo.k (yo.k + (ys - 1) * yt) ≤ max xo.k (xo.k + (xs - 1) * xt) :=
          Int.le_trans hby_lo (hrel ▸ hbx_hi)
        exact Int.lt_irrefl _ (Int.lt_of_lt_of_le (of_decide_eq_true h_xy) this)
      · -- Case 2: yh < xl
        have : min xo.k (xo.k + (xs - 1) * xt) ≤ max yo.k (yo.k + (ys - 1) * yt) :=
          Int.le_trans hbx_lo (hrel.symm ▸ hby_hi)
        exact Int.lt_irrefl _ (Int.lt_of_lt_of_le (of_decide_eq_true h_yx) this)
      · -- Case 3: |xt| = |yt| and (xo.k - yo.k) % |xt| ≠ 0
        have hd_x : ((xt.natAbs : Int) ∣ xt) := natAbs_dvd_self xt
        have hd_y : ((xt.natAbs : Int) ∣ yt) := by rw [habs]; exact natAbs_dvd_self yt
        have hd_jx : ((xt.natAbs : Int) ∣ jx * xt) := Int.dvd_mul_of_dvd_right hd_x
        have hd_jy : ((xt.natAbs : Int) ∣ jy * yt) := Int.dvd_mul_of_dvd_right hd_y
        have hd_diff : ((xt.natAbs : Int) ∣ (xo.k - yo.k)) := by
          have heq : xo.k - yo.k = jy * yt - jx * xt := by omega
          rw [heq]
          exact Int.dvd_sub hd_jy hd_jx
        exact hmod (emod_zero_of_dvd hd_diff)

/-- Multi-dimensional window membership (`places.rs`). -/
def windowMem (ρ : BaseId → Int) (dims : List Dim) (idx : List Int) : Prop :=
  dims.length = idx.length ∧
    ∀ k, (hk1 : k < dims.length) → (hk2 : k < idx.length) → (dims[k]'hk1).mem ρ (idx[k]'hk2)

/-- Multi-dimensional window disjointness (`places.rs::windows_disjoint`). -/
def windowsDisjoint : List Dim → List Dim → Bool
  | [], _ => false
  | _, [] => false
  | x :: xs, y :: ys => dimDisjoint x y || windowsDisjoint xs ys

/-- **Theorem (Multi-Dimensional Window Disjointness Soundness)**:
If `windowsDisjoint a b = true`, then no index vector `idx` lies in both windows `a` and `b`. -/
theorem windowsDisjoint_sound :
    ∀ {a b : List Dim}, windowsDisjoint a b = true →
      ∀ (ρ : BaseId → Int) (idx : List Int), ¬ (windowMem ρ a idx ∧ windowMem ρ b idx)
  | [], _, h => by simp [windowsDisjoint] at h
  | _ :: _, [], h => by simp [windowsDisjoint] at h
  | x :: xs, y :: ys, h => by
      intro ρ idx ⟨⟨hlenA, hmemA⟩, ⟨hlenB, hmemB⟩⟩
      cases idx with
      | nil => simp at hlenA
      | cons i is =>
        simp only [windowsDisjoint, Bool.or_eq_true] at h
        rcases h with hxy | hrest
        · have hx : x.mem ρ i := hmemA 0 (by simp) (by simp)
          have hy : y.mem ρ i := hmemB 0 (by simp) (by simp)
          exact dimDisjoint_sound hxy ρ i ⟨hx, hy⟩
        · have hA' : windowMem ρ xs is := by
            refine ⟨by simp at hlenA; omega, ?_⟩
            intro k hk1 hk2
            exact hmemA (k + 1) (by simp; omega) (by simp; omega)
          have hB' : windowMem ρ ys is := by
            refine ⟨by simp at hlenB; omega, ?_⟩
            intro k hk1 hk2
            exact hmemB (k + 1) (by simp; omega) (by simp; omega)
          exact windowsDisjoint_sound hrest ρ is ⟨hA', hB'⟩

/-- Single-dimension element-in-window check (`places.rs::window_has` for one dim). -/
def dimHas (d : Dim) (i : Int) : Bool :=
  match d.offset, d.size, d.stride with
  | some o, some s, some t =>
      if o.base.isSome || t == 0 || s < 0 then true
      else
        let rel := i - o.k
        decide (rel % t = 0) && decide (0 ≤ rel / t) && decide (rel / t < s)
  | _, _, _ => true

/-- **Theorem (`dimHas` Soundness)**: If `dimHas d i = false`, then `i` cannot lie in `d`. -/
theorem dimHas_sound {d : Dim} {i : Int} (h : dimHas d i = false) :
    ∀ ρ, ¬ d.mem ρ i := by
  intro ρ hmem
  unfold dimHas at h
  unfold Dim.mem at hmem
  cases ho : d.offset with
  | none => simp [ho] at h
  | some o =>
  cases hs : d.size with
  | none => simp [ho, hs] at h
  | some s =>
  cases ht : d.stride with
  | none => simp [ho, hs, ht] at h
  | some t =>
    simp only [ho, hs, ht] at h hmem
    by_cases hg : (o.base.isSome || t == 0 || s < 0) = true
    · simp [hg] at h
    · simp only [Bool.not_eq_true] at hg
      simp only [hg, Bool.false_eq_true, ↓reduceIte] at h
      have hbaseNone : o.base = none := by
        cases hb : o.base <;> simp_all
      have ht0 : t ≠ 0 := by intro hz; subst hz; simp_all
      have hs0 : ¬ (s < 0) := by
        intro hlt
        have : decide (s < 0) = true := decide_eq_true hlt
        simp_all
      have hg2 : (t == 0 || s < 0) = false := by
        have h1 : (t == 0) = false := beq_false_of_ne ht0
        have h2 : decide (s < 0) = false := decide_eq_false hs0
        simp [h1, h2]
      simp only [hg2, Bool.false_eq_true, ↓reduceIte] at hmem
      rcases hmem with ⟨j, hj0, hjs, hi⟩
      have heval : o.eval ρ = o.k := by simp [Off.eval, hbaseNone]
      rw [heval] at hi
      have hrel : i - o.k = j * t := by omega
      have hmod : (i - o.k) % t = 0 := by rw [hrel]; exact Int.mul_emod_left j t
      have hdiv : (i - o.k) / t = j := by rw [hrel]; exact Int.mul_ediv_cancel j ht0
      simp only [hmod, hdiv, decide_true, Bool.true_and] at h
      have h1 : decide (0 ≤ j) = true := decide_eq_true hj0
      have h2 : decide (j < s) = true := decide_eq_true hjs
      simp [h1, h2] at h

/-- Multi-dimensional element-in-window check (`places.rs::window_has`). -/
def windowHas (dims : List Dim) (idx : List Int) : Bool :=
  if dims.length != idx.length then true
  else (dims.zip idx).all fun (d, i) => dimHas d i

private theorem all_zip_false_imp {dims : List Dim} {idx : List Int}
    (hlen : dims.length = idx.length)
    (h : ((dims.zip idx).all fun (d, i) => dimHas d i) = false) :
    ∃ k, ∃ (hk1 : k < dims.length) (hk2 : k < idx.length),
      dimHas (dims[k]'hk1) (idx[k]'hk2) = false := by
  induction dims generalizing idx with
  | nil =>
      cases idx with
      | nil => simp at h
      | cons _ _ => simp at hlen
  | cons d ds ih =>
      cases idx with
      | nil => simp at hlen
      | cons i is =>
        simp only [List.zip_cons_cons, List.all_cons, Bool.and_eq_false_iff] at h
        rcases h with hd | hrest
        · exact ⟨0, by simp, by simp, hd⟩
        · have hlen' : ds.length = is.length := by simp at hlen; omega
          rcases ih hlen' hrest with ⟨k, hk1, hk2, hfalse⟩
          exact ⟨k + 1, by simp; omega, by simp; omega, hfalse⟩

/-- **Theorem (`windowHas` Soundness)**: If `windowHas dims idx = false`, then `idx` is not in `dims`. -/
theorem windowHas_sound {dims : List Dim} {idx : List Int} (h : windowHas dims idx = false) :
    ∀ ρ, ¬ windowMem ρ dims idx := by
  intro ρ ⟨hlen, hmem⟩
  unfold windowHas at h
  have hneq : (dims.length != idx.length) = false := by simp [hlen]
  simp only [hneq, Bool.false_eq_true, ↓reduceIte] at h
  rcases all_zip_false_imp hlen h with ⟨k, hk1, hk2, hfalse⟩
  exact dimHas_sound hfalse ρ (hmem k hk1 hk2)

/-- A static path segment from a root buffer (`places.rs`). -/
inductive Segment where
  | field     (name : FieldName)
  | index     (coords : List Int)
  | symIndex  (base : BaseId) (k : Int)
  | wildIndex
  | window    (dims : List Dim)
  deriving DecidableEq, Repr

/-- A concrete memory navigation step (either a struct field or concrete integer coordinates). -/
inductive ConcreteSeg where
  | field (name : FieldName)
  | index (coords : List Int)
  deriving DecidableEq, Repr

/-- Concrete semantics of a static `Segment`: which `ConcreteSeg`s it covers under `ρ`. -/
def Segment.covers (ρ : BaseId → Int) : Segment → ConcreteSeg → Prop
  | .field f,       .field f'   => f = f'
  | .index cs,      .index cs'  => cs = cs'
  | .symIndex b k,  .index cs'  => cs' = [ρ b + k]
  | .wildIndex,     .index _    => True
  | .window dims,   .index cs'  => windowMem ρ dims cs'
  | _,              _           => False

/-- Static overlap check for two segments at the same depth (`places.rs::paths_overlap`). -/
def segOverlap : Segment → Segment → Bool
  | .field f₁,        .field f₂        => f₁ == f₂
  | .index c₁,        .index c₂        => c₁ == c₂
  | .symIndex b₁ k₁,  .symIndex b₂ k₂  => if b₁ == b₂ then k₁ == k₂ else true
  | .window d₁,       .window d₂       => !windowsDisjoint d₁ d₂
  | .window d,        .index cs        => windowHas d cs
  | .index cs,        .window d        => windowHas d cs
  | .wildIndex,       .index _         => true
  | .index _,         .wildIndex       => true
  | .wildIndex,       .symIndex _ _    => true
  | .symIndex _ _,    .wildIndex       => true
  | .wildIndex,       .window _        => true
  | .window _,        .wildIndex       => true
  | .wildIndex,       .wildIndex       => true
  | .symIndex _ _,    .index _         => true
  | .index _,         .symIndex _ _    => true
  | .symIndex _ _,    .window _        => true
  | .window _,        .symIndex _ _    => true
  | .field _,         _                => false
  | _,                .field _         => false

/-- **Theorem (`segOverlap` Soundness)**:
If `segOverlap s₁ s₂ = false`, then `s₁` and `s₂` cover disjoint sets of concrete steps under all `ρ`. -/
theorem segOverlap_sound {s₁ s₂ : Segment} (h : segOverlap s₁ s₂ = false) :
    ∀ ρ c, ¬ (s₁.covers ρ c ∧ s₂.covers ρ c) := by
  intro ρ c ⟨h1, h2⟩
  cases s₁ <;> cases s₂ <;> cases c <;> simp_all [segOverlap, Segment.covers]
  · exact windowHas_sound h ρ h2
  · exact windowHas_sound h ρ h1
  · exact windowsDisjoint_sound h ρ _ ⟨h1, h2⟩

/-- A path of segments from a root allocation (`places.rs::Path`). -/
abbrev Path := List Segment

/-- A concrete path from a root allocation to a leaf cell. -/
abbrev ConcretePath := List ConcreteSeg

/-- A static `Path` covers a `ConcretePath` when it matches a prefix of it (viewing a parent
covers every descendant leaf inside it). -/
def Path.covers (ρ : BaseId → Int) : Path → ConcretePath → Prop
  | [],      _       => True
  | _ :: _,  []      => False
  | s :: ss, c :: cs => s.covers ρ c ∧ Path.covers ρ ss cs

/-- Static path overlap check (`places.rs::paths_overlap`):
two paths overlap iff every zipped pair of segments overlaps. -/
def pathsOverlap : Path → Path → Bool
  | [],      _       => true
  | _,       []      => true
  | x :: xs, y :: ys => segOverlap x y && pathsOverlap xs ys

/-- **Theorem (`pathsOverlap` Soundness)**:
If `pathsOverlap pa pb = false`, then NO concrete memory address is covered by both `pa` and `pb`
under any runtime valuation `ρ : BaseId → Int`. -/
theorem pathsOverlap_sound :
    ∀ {pa pb : Path}, pathsOverlap pa pb = false →
      ∀ (ρ : BaseId → Int) (addr : ConcretePath), ¬ (pa.covers ρ addr ∧ pb.covers ρ addr)
  | [], _, h => by simp [pathsOverlap] at h
  | _ :: _, [], h => by simp [pathsOverlap] at h
  | x :: xs, y :: ys, h => by
      intro ρ addr ⟨ha, hb⟩
      cases addr with
      | nil => exact ha
      | cons c cs =>
        simp only [pathsOverlap, Bool.and_eq_false_iff] at h
        rcases h with hxy | hrest
        · exact segOverlap_sound hxy ρ c ⟨ha.1, hb.1⟩
        · exact pathsOverlap_sound hrest ρ cs ⟨ha.2, hb.2⟩

/-- A place is a root SSA value together with a path into it (`ownership-design.md`). -/
structure Place where
  root : ValId
  path : Path
  deriving DecidableEq, Repr

/-- Static overlap check between two places (`places.rs::places_overlap`). -/
def placesOverlap (a b : Place) : Bool :=
  a.root == b.root && pathsOverlap a.path b.path

/-- Concrete address in the heap: `(root, concretePath)`. -/
structure ConcreteLoc where
  root : ValId
  path : ConcretePath
  deriving DecidableEq, Repr

/-- A static `Place` covers a concrete location `(r, cp)`. -/
def Place.covers (ρ : BaseId → Int) (p : Place) (loc : ConcreteLoc) : Prop :=
  p.root = loc.root ∧ p.path.covers ρ loc.path

/-- **Theorem (`placesOverlap` Soundness)**:
If `placesOverlap a b = false`, then `a` and `b` denote strictly disjoint sets of concrete memory
locations under every runtime base valuation `ρ`. -/
theorem placesOverlap_sound {a b : Place} (h : placesOverlap a b = false) :
    ∀ (ρ : BaseId → Int) (loc : ConcreteLoc), ¬ (a.covers ρ loc ∧ b.covers ρ loc) := by
  intro ρ loc ⟨⟨hra, hpa⟩, ⟨hrb, hpb⟩⟩
  unfold placesOverlap at h
  have hr : (a.root == b.root) = true := by simp [hra, hrb]
  simp only [hr, Bool.true_and] at h
  exact pathsOverlap_sound h ρ loc.path ⟨hpa, hpb⟩

private theorem emod_neg_zero_iff (a m : Int) : (-a) % m = 0 ↔ a % m = 0 := by
  constructor <;> intro h
  · have hd : m ∣ (-a) := Int.dvd_of_emod_eq_zero h
    have hd2 : m ∣ a := by
      rcases hd with ⟨q, hq⟩
      exact ⟨-q, by rw [Int.mul_neg, ← hq, Int.neg_neg]⟩
    exact emod_zero_of_dvd hd2
  · have hd : m ∣ a := Int.dvd_of_emod_eq_zero h
    have hd2 : m ∣ (-a) := by
      rcases hd with ⟨q, hq⟩
      exact ⟨-q, by rw [Int.mul_neg, ← hq]⟩
    exact emod_zero_of_dvd hd2

private theorem beq_symm {α : Type} [DecidableEq α] [BEq α] [LawfulBEq α] (a b : α) :
    (a == b) = (b == a) := by
  by_cases h : a = b
  · rw [h]
  · rw [beq_false_of_ne h, beq_false_of_ne (Ne.symm h)]

theorem dimDisjoint_symm (x y : Dim) : dimDisjoint x y = dimDisjoint y x := by
  unfold dimDisjoint
  cases x.offset with
  | none => cases y.offset <;> rfl
  | some xo =>
  cases y.offset with
  | none => rfl
  | some yo =>
  cases x.size with
  | none => cases y.size <;> rfl
  | some xs =>
  cases y.size with
  | none => rfl
  | some ys =>
  cases x.stride with
  | none => cases y.stride <;> rfl
  | some xt =>
  cases y.stride with
  | none => rfl
  | some yt =>
    have hbase : (xo.base != yo.base) = (yo.base != xo.base) := by
      simp only [bne, beq_symm xo.base yo.base]
    have hguard :
        (xo.base != yo.base || decide (xs < 1) || decide (ys < 1) || xt == 0 || yt == 0) =
        (yo.base != xo.base || decide (ys < 1) || decide (xs < 1) || yt == 0 || xt == 0) := by
      rw [hbase]
      cases (yo.base != xo.base) <;> cases decide (xs < 1) <;> cases decide (ys < 1) <;>
        cases (xt == 0) <;> cases (yt == 0) <;> rfl
    simp only [hguard]
    split
    · rfl
    · have hmod :
          (decide (xt.natAbs = yt.natAbs) && decide (xt.natAbs > 1) && decide ((xo.k - yo.k) % ↑xt.natAbs ≠ 0)) =
          (decide (yt.natAbs = xt.natAbs) && decide (yt.natAbs > 1) && decide ((yo.k - xo.k) % ↑yt.natAbs ≠ 0)) := by
        by_cases heq : xt.natAbs = yt.natAbs
        · rw [heq]
          have hsub : yo.k - xo.k = -(xo.k - yo.k) := by omega
          rw [hsub]
          by_cases hgt : yt.natAbs > 1
          · by_cases hz : (xo.k - yo.k) % ↑yt.natAbs = 0
            · have hz2 := (emod_neg_zero_iff (xo.k - yo.k) ↑yt.natAbs).mpr hz
              simp [hgt, hz, hz2]
            · have hz2 : (-(xo.k - yo.k)) % ↑yt.natAbs ≠ 0 :=
                fun h => hz ((emod_neg_zero_iff (xo.k - yo.k) ↑yt.natAbs).mp h)
              simp [hgt, hz, hz2]
          · simp [hgt]
        · have heq' : yt.natAbs ≠ xt.natAbs := Ne.symm heq
          simp [heq, heq']
      rw [hmod]
      cases decide ((dimBounds xo.k xs xt).2 < (dimBounds yo.k ys yt).1) <;>
        cases decide ((dimBounds yo.k ys yt).2 < (dimBounds xo.k xs xt).1) <;> rfl

theorem windowsDisjoint_symm : ∀ a b : List Dim, windowsDisjoint a b = windowsDisjoint b a
  | [], [] => rfl
  | [], _ :: _ => rfl
  | _ :: _, [] => rfl
  | x :: xs, y :: ys => by
      simp only [windowsDisjoint, dimDisjoint_symm x y, windowsDisjoint_symm xs ys]

theorem segOverlap_symm (s₁ s₂ : Segment) : segOverlap s₁ s₂ = segOverlap s₂ s₁ := by
  cases s₁ with
  | field a =>
    cases s₂ with
    | field b => simp only [segOverlap, beq_symm a b]
    | _ => rfl
  | index a =>
    cases s₂ with
    | index b => simp only [segOverlap, beq_symm a b]
    | _ => rfl
  | symIndex b₁ k₁ =>
    cases s₂ with
    | symIndex b₂ k₂ => simp only [segOverlap, beq_symm b₁ b₂, beq_symm k₁ k₂]
    | _ => rfl
  | wildIndex => cases s₂ <;> rfl
  | window a =>
    cases s₂ with
    | window b => simp only [segOverlap, windowsDisjoint_symm]
    | _ => rfl

theorem pathsOverlap_symm : ∀ a b : Path, pathsOverlap a b = pathsOverlap b a
  | [], [] => rfl
  | [], _ :: _ => rfl
  | _ :: _, [] => rfl
  | x :: xs, y :: ys => by
      simp only [pathsOverlap, segOverlap_symm x y, pathsOverlap_symm xs ys]

theorem placesOverlap_symm (a b : Place) : placesOverlap a b = placesOverlap b a := by
  unfold placesOverlap
  rw [pathsOverlap_symm a.path b.path, beq_symm a.root b.root]

end DarkOwnership
