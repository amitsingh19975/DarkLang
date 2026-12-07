import DarkOwnership.Semantics

/-!
# Dark DIL Ownership System — Static Verifier (`verify-ownership`)

Faithful Lean 4 model of `crates/dil/src/parser/passes/ownership/{state,loans,checks,modes}.rs`:
- `StaticState` tracks `moved`, `live`, `uninit`, `slotFull`, `slotMaybeEmpty`,
  value `kinds`, place roots/paths, caller regions, and currently active loans.
- `StaticState.join` implements the exact conservative dataflow lattice join from `state.rs:53`.
- `staticNoConflict` implements `loans.rs`'s aliasing-XOR-mutability check via `placesOverlap`.
- `CheckInstr`, `CheckProg`, and `CheckReturn` capture the verifier's static judgment.
-/

namespace DarkOwnership

/-- Static active loan tracked by `LoanScan` (`loans.rs`). -/
structure StaticLoan where
  holder : ValId
  root   : ValId
  path   : Path
  kind   : LoanKind
  deriving DecidableEq, Repr

/-- Static dataflow state (`state.rs::State` + `Flow`). -/
structure StaticState where
  kinds          : ValId → Option Kind
  rootOf         : ValId → ValId
  pathOf         : ValId → Path
  regionOf       : ValId → Option RegionName
  isLocal        : ValId → Bool
  moved          : ValId → Bool
  live           : ValId → Bool
  uninit         : ValId → Bool
  slotFull       : ValId → Bool
  slotMaybeEmpty : ValId → Bool
  activeLoans    : List StaticLoan

/-- Exact dataflow join (`state.rs::State::join`): conservative union on every may-set.
Assumes static SSA metadata (`kinds`, `rootOf`, `pathOf`, `regionOf`, `isLocal`) agrees on
values defined before the branch (SSA dominance). -/
def StaticState.join (s₁ s₂ : StaticState) : StaticState where
  kinds          := fun v => (s₁.kinds v).or (s₂.kinds v)
  rootOf         := fun v => if (s₁.kinds v).isSome then s₁.rootOf v else s₂.rootOf v
  pathOf         := fun v => if (s₁.kinds v).isSome then s₁.pathOf v else s₂.pathOf v
  regionOf       := fun v => if (s₁.kinds v).isSome then s₁.regionOf v else s₂.regionOf v
  isLocal        := fun v => s₁.isLocal v || s₂.isLocal v
  moved          := fun v => if (s₁.kinds v).isSome && (s₂.kinds v).isSome then s₁.moved v || s₂.moved v else true
  live           := fun v => s₁.live v || s₂.live v
  uninit         := fun v => s₁.uninit v || s₂.uninit v
  slotFull       := fun v => s₁.slotFull v || s₂.slotFull v
  slotMaybeEmpty := fun v => s₁.slotMaybeEmpty v || s₂.slotMaybeEmpty v
  activeLoans    := s₁.activeLoans ++ s₂.activeLoans

/-- Static aliasing-XOR-mutability check (`loans.rs`):
no active loan held by another value that forbids `acc` overlaps the accessed `Place`. -/
def staticNoConflict (loans : List StaticLoan) (actor : ValId) (p : Place) (acc : AccessKind) : Bool :=
  loans.all fun l =>
    (l.holder == actor) || !(l.kind.forbids acc) || !(placesOverlap ⟨l.root, l.path⟩ p)

/-- Helper: functional update on total `ValId → α` maps. -/
def setFn {α : Type} (f : ValId → α) (k : ValId) (v : α) : ValId → α :=
  fun x => if x = k then v else f x

/-- Static verifier judgment for a single instruction (`checks.rs` + `loans.rs`). -/
inductive CheckInstr : StaticState → Instr → StaticState → Prop where
  | alloc {σ dst} :
      σ.kinds dst = none →
      CheckInstr σ (.alloc dst)
        { kinds          := updateMap σ.kinds dst (some .owned)
          rootOf         := setFn σ.rootOf dst dst
          pathOf         := setFn σ.pathOf dst []
          regionOf       := setFn σ.regionOf dst none
          isLocal        := setFn σ.isLocal dst true
          moved          := setFn σ.moved dst false
          live           := setFn σ.live dst true
          uninit         := setFn σ.uninit dst false
          slotFull       := setFn σ.slotFull dst false
          slotMaybeEmpty := setFn σ.slotMaybeEmpty dst true
          activeLoans    := σ.activeLoans }
  | alloca {σ dst} :
      σ.kinds dst = none →
      CheckInstr σ (.alloca dst)
        { kinds          := updateMap σ.kinds dst (some .stack)
          rootOf         := setFn σ.rootOf dst dst
          pathOf         := setFn σ.pathOf dst []
          regionOf       := setFn σ.regionOf dst none
          isLocal        := setFn σ.isLocal dst true
          moved          := setFn σ.moved dst false
          live           := setFn σ.live dst false
          uninit         := setFn σ.uninit dst false
          slotFull       := setFn σ.slotFull dst false
          slotMaybeEmpty := setFn σ.slotMaybeEmpty dst true
          activeLoans    := σ.activeLoans }
  | moveVal {σ dst src} :
      σ.kinds dst = none →
      σ.kinds src = some .owned →
      σ.moved src = false →
      staticNoConflict σ.activeLoans src ⟨σ.rootOf src, σ.pathOf src⟩ .move = true →
      CheckInstr σ (.moveVal dst src)
        { σ with
          kinds          := updateMap σ.kinds dst (some .owned)
          rootOf         := setFn σ.rootOf dst (σ.rootOf src)
          pathOf         := setFn σ.pathOf dst (σ.pathOf src)
          regionOf       := setFn σ.regionOf dst (σ.regionOf src)
          isLocal        := setFn σ.isLocal dst (σ.isLocal src)
          moved          := setFn (setFn σ.moved src true) dst false
          live           := setFn (setFn σ.live src false) dst true }
  | lend {σ dst src subpath lk k} :
      σ.kinds dst = none →
      σ.kinds src = some k →
      σ.moved src = false →
      σ.uninit (σ.rootOf src) = false →
      (lk = .exclusive → k.allowsWrite = true) →
      staticNoConflict σ.activeLoans src ⟨σ.rootOf src, σ.pathOf src ++ subpath⟩
        (match lk with | .shared => .read | .exclusive => .write) = true →
      CheckInstr σ (.lend dst src subpath lk)
        { σ with
          kinds          := updateMap σ.kinds dst
                              (some (match lk with | .shared => .borrowed | .exclusive => .exclusive))
          rootOf         := setFn σ.rootOf dst (σ.rootOf src)
          pathOf         := setFn σ.pathOf dst (σ.pathOf src ++ subpath)
          regionOf       := setFn σ.regionOf dst (σ.regionOf src)
          isLocal        := setFn σ.isLocal dst (σ.isLocal src)
          moved          := setFn σ.moved dst false
          live           := setFn σ.live dst false
          activeLoans    :=
            { holder := dst, root := σ.rootOf src, path := σ.pathOf src ++ subpath, kind := lk }
              :: σ.activeLoans }
  | endLoan {σ view k} :
      σ.kinds view = some k →
      (k = .borrowed ∨ k = .exclusive) →
      CheckInstr σ (.endLoan view)
        { σ with
          moved       := setFn σ.moved view true
          activeLoans := σ.activeLoans.filter (fun l => l.holder != view) }
  | read {σ v subpath k} :
      σ.kinds v = some k →
      σ.moved v = false →
      σ.uninit (σ.rootOf v) = false →
      staticNoConflict σ.activeLoans v ⟨σ.rootOf v, σ.pathOf v ++ subpath⟩ .read = true →
      CheckInstr σ (.read v subpath) σ
  | write {σ v subpath k} :
      σ.kinds v = some k →
      σ.moved v = false →
      k.allowsWrite = true →
      staticNoConflict σ.activeLoans v ⟨σ.rootOf v, σ.pathOf v ++ subpath⟩ .write = true →
      CheckInstr σ (.write v subpath) σ
  | initOut {σ v} :
      σ.kinds v = some .out →
      σ.moved v = false →
      staticNoConflict σ.activeLoans v ⟨σ.rootOf v, σ.pathOf v⟩ .write = true →
      CheckInstr σ (.initOut v)
        { σ with uninit := setFn σ.uninit (σ.rootOf v) false }
  | storeOwn {σ slot owner ks} :
      σ.kinds slot = some ks →
      σ.kinds owner = some .owned →
      σ.moved slot = false →
      σ.moved owner = false →
      ks.allowsWrite = true →
      σ.rootOf slot ≠ σ.rootOf owner →
      σ.slotFull (σ.rootOf slot) = false →
      σ.slotFull (σ.rootOf owner) = false →
      staticNoConflict σ.activeLoans slot ⟨σ.rootOf slot, σ.pathOf slot⟩ .write = true →
      staticNoConflict σ.activeLoans owner ⟨σ.rootOf owner, σ.pathOf owner⟩ .move = true →
      CheckInstr σ (.storeOwn slot owner)
        { σ with
          moved          := setFn σ.moved owner true
          live           := setFn σ.live owner false
          slotFull       := setFn σ.slotFull (σ.rootOf slot) true
          slotMaybeEmpty := setFn σ.slotMaybeEmpty (σ.rootOf slot) false }
  | loadOwn {σ dst slot ks} :
      σ.kinds dst = none →
      σ.kinds slot = some ks →
      σ.moved slot = false →
      ks.allowsWrite = true →
      σ.slotMaybeEmpty (σ.rootOf slot) = false →
      staticNoConflict σ.activeLoans slot ⟨σ.rootOf slot, σ.pathOf slot⟩ .write = true →
      CheckInstr σ (.loadOwn dst slot)
        { kinds          := updateMap σ.kinds dst (some .owned)
          rootOf         := setFn σ.rootOf dst dst
          pathOf         := setFn σ.pathOf dst []
          regionOf       := setFn σ.regionOf dst none
          isLocal        := setFn σ.isLocal dst true
          moved          := setFn σ.moved dst false
          live           := setFn σ.live dst true
          uninit         := setFn σ.uninit dst false
          slotFull       := setFn (setFn σ.slotFull (σ.rootOf slot) false) dst false
          slotMaybeEmpty := setFn (setFn σ.slotMaybeEmpty (σ.rootOf slot) true) dst true
          activeLoans    := σ.activeLoans }
  | dealloc {σ v} :
      σ.kinds v = some .owned →
      σ.moved v = false →
      σ.slotFull (σ.rootOf v) = false →
      staticNoConflict σ.activeLoans v ⟨σ.rootOf v, σ.pathOf v⟩ .free = true →
      CheckInstr σ (.dealloc v)
        { σ with
          moved := setFn σ.moved v true
          live  := setFn σ.live v false }
  | leak {σ dst src} :
      σ.kinds dst = none →
      σ.kinds src = some .owned →
      σ.moved src = false →
      σ.slotFull (σ.rootOf src) = false →
      staticNoConflict σ.activeLoans src ⟨σ.rootOf src, σ.pathOf src⟩ .move = true →
      CheckInstr σ (.leak dst src)
        { σ with
          kinds          := updateMap σ.kinds dst (some .leaked)
          rootOf         := setFn σ.rootOf dst (σ.rootOf src)
          pathOf         := setFn σ.pathOf dst (σ.pathOf src)
          regionOf       := setFn σ.regionOf dst none
          isLocal        := setFn σ.isLocal dst false
          moved          := setFn (setFn σ.moved src true) dst false
          live           := setFn (setFn σ.live src false) dst false }

/-- SSA dominance compatibility between two branch-exit static states before `join`:
any SSA value defined in both branches agrees on immutable SSA metadata (`kinds`, `rootOf`,
`pathOf`, `regionOf`). -/
def BranchCompat (s₁ s₂ : StaticState) : Prop :=
  ∀ v, (s₁.kinds v).isSome → (s₂.kinds v).isSome →
    s₁.kinds v = s₂.kinds v ∧
    s₁.rootOf v = s₂.rootOf v ∧
    s₁.pathOf v = s₂.pathOf v ∧
    s₁.regionOf v = s₂.regionOf v

/-- Static verifier judgment over a sequence of instructions (with structured `branch` join). -/
inductive CheckProg : StaticState → List Instr → StaticState → Prop where
  | nil {σ} : CheckProg σ [] σ
  | cons {σ₁ σ₂ σ₃ i rest} :
      CheckInstr σ₁ i σ₂ → CheckProg σ₂ rest σ₃ → CheckProg σ₁ (i :: rest) σ₃
  | branch {σ₁ σT σE σ₃ tBody eBody rest} :
      CheckProg σ₁ tBody σT →
      CheckProg σ₁ eBody σE →
      BranchCompat σT σE →
      CheckProg (σT.join σE) rest σ₃ →
      CheckProg σ₁ (.branch tBody eBody :: rest) σ₃

/-- Static end-of-function return check (`checks.rs`):
1. Every `{out}` parameter has `uninit = false` (`E167`).
2. Every still-live owner (`σ.live v = true`) is returned (`v ∈ retVals`) (`E169`).
3. Every returned view (`borrow` / `mut`) is not moved, not local (`isLocal = false`), and
   its `regionOf` belongs to `spec.holds` when `spec.holds` is non-empty (`E173` / `E178`). -/
structure CheckReturn (sig : Sig) (retVals : List ValId) (σ : StaticState) : Prop where
  outsReady :
    ∀ v, σ.kinds v = some .out → σ.uninit (σ.rootOf v) = false
  noLiveLeaks :
    ∀ v, σ.live v = true → v ∈ retVals
  validViews :
    ∀ k (hk1 : k < retVals.length) (hk2 : k < sig.results.length),
      let rv := retVals[k]'hk1
      let spec := sig.results[k]'hk2
      (spec.mode = .borrow ∨ spec.mode = .mut) →
      (∃ kind, σ.kinds rv = some kind) ∧
      σ.moved rv = false ∧
      σ.isLocal rv = false ∧
      (spec.holds ≠ [] → ∃ r, σ.regionOf rv = some r ∧ r ∈ spec.holds)

end DarkOwnership
