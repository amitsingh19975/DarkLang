import DarkOwnership.IR

/-!
# Dark DIL Ownership System — Dynamic Reference Operational Semantics

Faithful Lean 4 model of the dynamic reference interpreter (`crates/dil/src/testing/oracle.rs`).
Every memory safety property (`NoUseAfterMove`, `NoUseAfterFree`, `NoDoubleFree`,
`NoFreeNonOwner`, `NoWriteThroughBorrow`, `NoAliasingConflict`, `NoUninitRead`,
`NoFreeNonEmptySlot`, `NoOverwriteOwnedSlot`, `NoEmptySlotLoad`, `NoLeak`,
`NoEscapingLocalView`) is expressed directly as a predicate over concrete heap states.
-/

namespace DarkOwnership

/-- Dynamic lifecycle status of an allocated buffer (`oracle.rs::Alloc`). -/
inductive BufStatus where
  | live
  | freed
  | leaked
  deriving DecidableEq, Repr, BEq

/-- Provenance of a buffer: local heap/stack vs caller-provided parameter. -/
inductive BufOrigin where
  | heapLocal
  | stackLocal
  | callerOwned
  | callerBorrow (region : Option RegionName)
  | callerMut    (region : Option RegionName)
  | callerOut
  | callerAlias
  deriving DecidableEq, Repr, BEq

/-- Whether a buffer originated inside the current function frame (heap or stack). -/
def BufOrigin.isLocal : BufOrigin → Bool
  | .heapLocal | .stackLocal => true
  | _ => false

/-- Optional caller region associated with a buffer origin. -/
def BufOrigin.region? : BufOrigin → Option RegionName
  | .callerBorrow r => r
  | .callerMut r    => r
  | _               => none

/-- What a memory slot currently holds (`oracle.rs::Alloc.slots`). -/
inductive SlotContent where
  | empty
  | full (ownedBuf : BufId)
  deriving DecidableEq, Repr, BEq

/-- Concrete buffer metadata tracked by the oracle. -/
structure DynBuf where
  status      : BufStatus
  origin      : BufOrigin
  initialized : Bool
  slot        : SlotContent
  deriving DecidableEq, Repr

/-- Concrete active dynamic loan (`oracle.rs::View`). -/
structure DynLoan where
  holder : ValId
  buf    : BufId
  path   : Path
  kind   : LoanKind
  deriving DecidableEq, Repr

/-- Dynamic SSA value binding (`oracle.rs::V`). -/
inductive DynVal where
  | moved
  | handle
      (buf   : BufId)
      (path  : Path)
      (kind  : Kind)
      (reg   : Option RegionName)
  deriving DecidableEq, Repr

/-- Concrete dynamic machine state. -/
structure DynState where
  heap        : BufId → Option DynBuf
  env         : ValId → Option DynVal
  nextBuf     : BufId
  activeLoans : List DynLoan

/-- Functional map update helper. -/
def updateMap {α β : Type} [DecidableEq α] (m : α → Option β) (k : α) (v : Option β) : α → Option β :=
  fun x => if x = k then v else m x

/-- Dynamic aliasing-XOR-mutability check at concrete memory locations:
no active loan `l` held by a *different* handle on the same buffer `b` that forbids `acc`
covers any concrete address `cp` also covered by `path` under valuation `ρ`. -/
def DynNoConflict (ρ : BaseId → Int) (loans : List DynLoan) (actor : ValId)
    (b : BufId) (path : Path) (acc : AccessKind) : Prop :=
  ∀ l ∈ loans,
    l.holder ≠ actor →
    l.buf = b →
    l.kind.forbids acc = true →
    ∀ cp : ConcretePath, ¬ (l.path.covers ρ cp ∧ path.covers ρ cp)

/-- Concrete safety precondition (`SafeInstr`) for executing `instr` in `δ` without ANY UB:
- No use-after-move (`E163`)
- No use-after-free (`E163`)
- No double-free or freeing non-owned / stack / leaked / alias buffers (`E164`, `E172`)
- No write through a read-only borrow (`E165`)
- No aliasing conflict with any active loan at any concrete address (`E166`)
- No reading uninitialized `{out}` memory (`E167`)
- No freeing a non-empty slot (`E180`)
- No overwriting a full owned slot (`E169`)
- No loading an owned buffer from an empty slot (`E167`) -/
def SafeInstr (ρ : BaseId → Int) (δ : DynState) : Instr → Prop
  | .alloc _  => True
  | .alloca _ => True
  | .endLoan _ => True
  | .moveVal _ src =>
      ∃ b path reg db,
        δ.env src = some (.handle b path .owned reg) ∧
        δ.heap b = some db ∧
        db.status = .live ∧
        DynNoConflict ρ δ.activeLoans src b path .move
  | .lend _ src subpath lk =>
      ∃ b path k reg db,
        δ.env src = some (.handle b path k reg) ∧
        δ.heap b = some db ∧
        db.status ≠ .freed ∧
        db.initialized = true ∧
        (lk = .exclusive → k.allowsWrite = true) ∧
        DynNoConflict ρ δ.activeLoans src b (path ++ subpath)
          (match lk with | .shared => .read | .exclusive => .write)
  | .read v subpath =>
      ∃ b path k reg db,
        δ.env v = some (.handle b path k reg) ∧
        δ.heap b = some db ∧
        db.status ≠ .freed ∧
        db.initialized = true ∧
        DynNoConflict ρ δ.activeLoans v b (path ++ subpath) .read
  | .write v subpath =>
      ∃ b path k reg db,
        δ.env v = some (.handle b path k reg) ∧
        δ.heap b = some db ∧
        db.status ≠ .freed ∧
        k.allowsWrite = true ∧
        DynNoConflict ρ δ.activeLoans v b (path ++ subpath) .write
  | .initOut v =>
      ∃ b path reg db,
        δ.env v = some (.handle b path .out reg) ∧
        δ.heap b = some db ∧
        db.status ≠ .freed ∧
        DynNoConflict ρ δ.activeLoans v b path .write
  | .storeOwn slot owner =>
      ∃ bs ps ks regs dbs bo po rego dbo,
        δ.env slot = some (.handle bs ps ks regs) ∧
        δ.env owner = some (.handle bo po .owned rego) ∧
        bs ≠ bo ∧
        δ.heap bs = some dbs ∧ dbs.status ≠ .freed ∧ ks.allowsWrite = true ∧ dbs.slot = .empty ∧
        δ.heap bo = some dbo ∧ dbo.status = .live ∧
        DynNoConflict ρ δ.activeLoans slot bs ps .write ∧
        DynNoConflict ρ δ.activeLoans owner bo po .move
  | .loadOwn _ slot =>
      ∃ bs ps ks regs dbs bo dbo,
        δ.env slot = some (.handle bs ps ks regs) ∧
        δ.heap bs = some dbs ∧ dbs.status ≠ .freed ∧ ks.allowsWrite = true ∧
        dbs.slot = .full bo ∧
        δ.heap bo = some dbo ∧ dbo.status = .live ∧
        DynNoConflict ρ δ.activeLoans slot bs ps .write
  | .dealloc v =>
      ∃ b path reg db,
        δ.env v = some (.handle b path .owned reg) ∧
        δ.heap b = some db ∧
        db.status = .live ∧
        db.origin ≠ .stackLocal ∧
        db.slot = .empty ∧
        DynNoConflict ρ δ.activeLoans v b path .free
  | .leak _ src =>
      ∃ b path reg db,
        δ.env src = some (.handle b path .owned reg) ∧
        δ.heap b = some db ∧
        db.status = .live ∧
        db.origin ≠ .stackLocal ∧
        db.slot = .empty ∧
        DynNoConflict ρ δ.activeLoans src b path .move
  | .branch _ _ => True

/-- Small-step dynamic operational semantics for single instructions and structured branches. -/
inductive Step : DynState → Instr → DynState → Prop where
  | alloc {δ dst} :
      Step δ (.alloc dst)
        { heap := updateMap δ.heap δ.nextBuf
            (some { status := .live, origin := .heapLocal, initialized := true, slot := .empty })
          env  := updateMap δ.env dst (some (.handle δ.nextBuf [] .owned none))
          nextBuf := δ.nextBuf + 1
          activeLoans := δ.activeLoans }
  | alloca {δ dst} :
      Step δ (.alloca dst)
        { heap := updateMap δ.heap δ.nextBuf
            (some { status := .live, origin := .stackLocal, initialized := true, slot := .empty })
          env  := updateMap δ.env dst (some (.handle δ.nextBuf [] .stack none))
          nextBuf := δ.nextBuf + 1
          activeLoans := δ.activeLoans }
  | moveVal {δ dst src b path reg} :
      δ.env src = some (.handle b path .owned reg) →
      Step δ (.moveVal dst src)
        { heap := δ.heap
          env  := updateMap (updateMap δ.env src (some .moved)) dst (some (.handle b path .owned reg))
          nextBuf := δ.nextBuf
          activeLoans := δ.activeLoans }
  | lend {δ dst src subpath lk b path k reg} :
      δ.env src = some (.handle b path k reg) →
      Step δ (.lend dst src subpath lk)
        { heap := δ.heap
          env  := updateMap δ.env dst
            (some (.handle b (path ++ subpath)
              (match lk with | .shared => .borrowed | .exclusive => .exclusive) reg))
          nextBuf := δ.nextBuf
          activeLoans :=
            { holder := dst, buf := b, path := path ++ subpath, kind := lk } :: δ.activeLoans }
  | endLoan {δ view} :
      Step δ (.endLoan view)
        { heap := δ.heap
          env  := updateMap δ.env view (some .moved)
          nextBuf := δ.nextBuf
          activeLoans := δ.activeLoans.filter (fun l => l.holder != view) }
  | read {δ v subpath} :
      Step δ (.read v subpath) δ
  | write {δ v subpath} :
      Step δ (.write v subpath) δ
  | initOut {δ v b path reg db} :
      δ.env v = some (.handle b path .out reg) →
      δ.heap b = some db →
      Step δ (.initOut v)
        { heap := updateMap δ.heap b (some { db with initialized := true })
          env  := δ.env
          nextBuf := δ.nextBuf
          activeLoans := δ.activeLoans }
  | storeOwn {δ slot owner bs ps ks regs dbs bo po rego} :
      δ.env slot = some (.handle bs ps ks regs) →
      δ.env owner = some (.handle bo po .owned rego) →
      δ.heap bs = some dbs →
      Step δ (.storeOwn slot owner)
        { heap := updateMap δ.heap bs (some { dbs with slot := .full bo })
          env  := updateMap δ.env owner (some .moved)
          nextBuf := δ.nextBuf
          activeLoans := δ.activeLoans }
  | loadOwn {δ dst slot bs ps ks regs dbs bo} :
      δ.env slot = some (.handle bs ps ks regs) →
      δ.heap bs = some dbs →
      dbs.slot = .full bo →
      Step δ (.loadOwn dst slot)
        { heap := updateMap δ.heap bs (some { dbs with slot := .empty })
          env  := updateMap δ.env dst (some (.handle bo [] .owned none))
          nextBuf := δ.nextBuf
          activeLoans := δ.activeLoans }
  | dealloc {δ v b path reg db} :
      δ.env v = some (.handle b path .owned reg) →
      δ.heap b = some db →
      Step δ (.dealloc v)
        { heap := updateMap δ.heap b (some { db with status := .freed })
          env  := updateMap δ.env v (some .moved)
          nextBuf := δ.nextBuf
          activeLoans := δ.activeLoans }
  | leak {δ dst src b path reg db} :
      δ.env src = some (.handle b path .owned reg) →
      δ.heap b = some db →
      Step δ (.leak dst src)
        { heap := updateMap δ.heap b (some { db with status := .leaked })
          env  := updateMap (updateMap δ.env src (some .moved)) dst (some (.handle b path .leaked none))
          nextBuf := δ.nextBuf
          activeLoans := δ.activeLoans }

/-- Multi-step execution of a program (list of instructions, including nested `branch`es). -/
inductive Steps : DynState → List Instr → DynState → Prop where
  | nil {δ} : Steps δ [] δ
  | cons {δ₁ δ₂ δ₃ i rest} :
      Step δ₁ i δ₂ → Steps δ₂ rest δ₃ → Steps δ₁ (i :: rest) δ₃
  | branchThen {δ₁ δ₂ δ₃ tBody eBody rest} :
      Steps δ₁ tBody δ₂ → Steps δ₂ rest δ₃ → Steps δ₁ (.branch tBody eBody :: rest) δ₃
  | branchElse {δ₁ δ₂ δ₃ tBody eBody rest} :
      Steps δ₁ eBody δ₂ → Steps δ₂ rest δ₃ → Steps δ₁ (.branch tBody eBody :: rest) δ₃

/-- End-of-function return safety (`E167`, `E169`, `E173`, `E178`):
1. Every `{out}` parameter buffer is initialized (`E167`).
2. Every locally allocated heap buffer that is still `live` was either moved into a returned
   `{own}` value or stored inside a live slot (no leaked local heap owners, `E169`).
3. Every returned view (`borrow` / `mut`) points to a non-local buffer whose caller region
   is permitted by the result's `holds` specification (`E173` / `E178`). -/
structure SafeReturn (sig : Sig) (retVals : List ValId) (δ : DynState) : Prop where
  outsInitialized :
    ∀ b db, δ.heap b = some db → db.origin = .callerOut → db.initialized = true
  noLocalLeaks :
    ∀ v b path reg db,
      δ.env v = some (.handle b path .owned reg) →
      δ.heap b = some db →
      db.status = .live →
      v ∈ retVals
  noEscapingViews :
    ∀ k (hk1 : k < retVals.length) (hk2 : k < sig.results.length),
      let rv := retVals[k]'hk1
      let spec := sig.results[k]'hk2
      (spec.mode = .borrow ∨ spec.mode = .mut) →
      ∃ b path kind reg db,
        δ.env rv = some (.handle b path kind reg) ∧
        δ.heap b = some db ∧
        db.status ≠ .freed ∧
        (db.origin.isLocal = false ∨ db.status = .leaked) ∧
        (spec.holds ≠ [] → ∃ r, reg = some r ∧ r ∈ spec.holds)

end DarkOwnership
