import DarkOwnership.Place

/-!
# Dark DIL Ownership System — Core Ownership IR

Models the ownership-relevant operations of DIL (`ownership-design.md` Rules):
allocation (`alloc`, `alloca`), ownership moves, borrowing/lending at a path
(`field`, `subview`, `index`), reads/writes, `{out}` initialization, memory-slot
owner transfers (`storeOwn`, `loadOwn`), deallocation (`dealloc`), explicit
leaking (`leak`), signature-checked calls, and structured control-flow branching.
-/

namespace DarkOwnership

/-- Core DIL ownership instructions. -/
inductive Instr where
  /-- `dst = memref.alloc` : allocates a fresh heap-owned buffer. -/
  | alloc (dst : ValId)
  /-- `dst = memref.alloca` : allocates a stack-frame buffer (cannot be freed or escape). -/
  | alloca (dst : ValId)
  /-- Transfers ownership from `src` to `dst`; `src` becomes moved. -/
  | moveVal (dst src : ValId)
  /-- Lends `src` at `subpath` with loan kind `lk` (`shared` or `exclusive`) into `dst`. -/
  | lend (dst src : ValId) (subpath : Path) (lk : LoanKind)
  /-- Marks the last use of view `view`, retiring any active loans held by `view`. -/
  | endLoan (view : ValId)
  /-- Reads memory through `v` at `subpath`. -/
  | read (v : ValId) (subpath : Path)
  /-- Writes memory through `v` at `subpath`. -/
  | write (v : ValId) (subpath : Path)
  /-- Initializes an `{out}` parameter `v`. -/
  | initOut (v : ValId)
  /-- `memref.store` of an owned buffer `owner` into an empty memory slot `slot`. -/
  | storeOwn (slot owner : ValId)
  /-- `memref.load {own}` moving an owned buffer out of full slot `slot` into `dst`. -/
  | loadOwn (dst slot : ValId)
  /-- `memref.dealloc v` : frees heap owner `v` (slot must be empty, no active loans). -/
  | dealloc (v : ValId)
  /-- `memref.leak v` : intentionally leaks heap owner `src`, yielding a `leaked` view `dst`. -/
  | leak (dst src : ValId)
  /-- Structured control-flow branch (models `cf.cond_br` / `scf.if` with join at merge). -/
  | branch (thenBody elseBody : List Instr)
  deriving Repr

/-- A DIL function with its ownership signature, parameter SSA ids, body, and returned values. -/
structure Func where
  sig      : Sig
  paramIds : List ValId
  body     : List Instr
  retVals  : List ValId
  deriving Repr

end DarkOwnership
