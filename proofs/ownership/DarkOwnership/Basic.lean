/-!
# Dark DIL Ownership System — Core Definitions

Faithful Lean 4 formalization of the DIL IR ownership model specified in
`crates/dil/src/doc/ownership-design.md` and implemented in
`crates/dil/src/parser/passes/ownership/{modes,state,loans}.rs`.
-/

namespace DarkOwnership

/-- SSA value identifier (`ValueId` in DIL). -/
abbrev ValId := Nat

/-- Dynamic allocation identifier (`alloc` index in `oracle.rs`). -/
abbrev BufId := Nat

/-- Symbolic base identifier for runtime-offset subviews (`Off.base` in `places.rs`). -/
abbrev BaseId := Nat

/-- Struct field identifier. -/
abbrev FieldName := String

/-- Named signature region (`region = "a"`, `holds = ["a"]`). -/
abbrev RegionName := String

/-- Parameter / result ownership modes (`modes.rs::Mode`). -/
inductive Mode where
  | own
  | borrow
  | mut
  | out
  | alias
  deriving DecidableEq, Repr, BEq

/-- Value ownership kind (`modes.rs::Kind`). -/
inductive Kind where
  | owned
  | borrowed
  | exclusive
  | out
  | stack
  | alias
  | leaked
  deriving DecidableEq, Repr, BEq

/-- Maps a signature `Mode` to the value `Kind` seen inside the callee (`modes.rs::Kind::of`). -/
def Kind.ofMode : Mode → Kind
  | .own    => .owned
  | .borrow => .borrowed
  | .mut    => .exclusive
  | .out    => .out
  | .alias  => .alias

/-- Whether a value kind permits mutating writes through it. -/
def Kind.allowsWrite : Kind → Bool
  | .owned | .exclusive | .out | .stack | .alias | .leaked => true
  | .borrowed => false

/-- Whether a value kind represents an owner that can be moved or freed. -/
def Kind.isOwner : Kind → Bool
  | .owned => true
  | _ => false

/-- Access operations checked against active loans (`ownership-design.md` Model). -/
inductive AccessKind where
  | read
  | write
  | move
  | free
  deriving DecidableEq, Repr, BEq

/-- Shared vs exclusive loan (`loans.rs`). -/
inductive LoanKind where
  | shared
  | exclusive
  deriving DecidableEq, Repr, BEq

/-- Aliasing XOR Mutability rule:
- An `exclusive` loan forbids every access by another handle.
- A `shared` loan forbids every access that is not a `read`. -/
def LoanKind.forbids : LoanKind → AccessKind → Bool
  | .exclusive, _     => true
  | .shared,    .read => false
  | .shared,    _     => true

theorem LoanKind.exclusive_forbids_all (a : AccessKind) :
    LoanKind.exclusive.forbids a = true := rfl

theorem LoanKind.shared_allows_read :
    LoanKind.shared.forbids .read = false := rfl

theorem LoanKind.shared_forbids_write :
    LoanKind.shared.forbids .write = true := rfl

theorem LoanKind.shared_forbids_move :
    LoanKind.shared.forbids .move = true := rfl

theorem LoanKind.shared_forbids_free :
    LoanKind.shared.forbids .free = true := rfl

/-- Parameter contract in a function signature (`modes.rs::Sig`). -/
structure ParamSpec where
  mode   : Mode
  region : Option RegionName := none
  holds  : List RegionName   := []
  deriving DecidableEq, Repr

/-- Result contract in a function signature (`modes.rs::Sig`). -/
structure ResSpec where
  mode  : Mode
  holds : List RegionName := []
  deriving DecidableEq, Repr

/-- Function ownership signature (`modes.rs::Sig`). -/
structure Sig where
  params  : List ParamSpec
  results : List ResSpec
  deriving DecidableEq, Repr

/-- Returns the parameter indices whose declared `region` is in `names`. -/
def Sig.regionParams (sig : Sig) (names : List RegionName) : List Nat :=
  (sig.params.zipIdx).filterMap fun (p, i) =>
    match p.region with
    | some r => if r ∈ names then some i else none
    | none => none

end DarkOwnership
