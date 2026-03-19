use std::ops::Deref;

use ahash::AHashMap;
use dark_lang_adt::dom_tree::{Cfg, NodeIndex};
use dark_lang_common::{
    analysis::{
        alias::{AliasInfo, AliasNodes, NodeOrigin, Origin},
        liveness::{BlockDefs, LiveDefs, LivenessInfo, LivenessOp},
    },
    cpu::regs::{RegClass, RegView},
    define_index,
    index::Index,
    value_store::ValueStore,
};
use smallvec::SmallVec;

use crate::{
    r#extern::ExternId,
    ids::{DataId, FunctionId, StaticId, TypeId},
    module::Module,
    ops::{CallingConv, MatAxis, MatOp, MatSign, StreamingFlags, TrapCode},
};

use super::{func_id::FuncId, value::ConstVal};

define_index!(HirId {});

define_index!(BlockId {
    const BB_ENTRY = 0;
});

impl NodeIndex for BlockId {
    fn entry() -> Self {
        Self::BB_ENTRY
    }

    fn index(self) -> usize {
        self.value() as usize
    }

    fn from_index(i: usize) -> Self {
        Self::new(i as i32)
    }
}

impl NodeIndex for HirId {
    fn entry() -> Self {
        Self::INVALID
    }

    fn index(self) -> usize {
        self.value() as usize
    }

    fn from_index(i: usize) -> Self {
        Self::new(i as i32)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VReg {
    /// Unique identity within a `HirFunc`. Assigned sequentially.
    /// %0 is a special register
    pub index: u32,
    /// When `Some`, the allocator must assign exactly this physical register.
    /// The `RegView` here carries the concrete physical index; its class and
    /// width must match `self.view`.
    pub fixed: Option<RegView>,
}

impl VReg {
    pub fn free(index: u32) -> Self {
        Self { index, fixed: None }
    }

    pub fn locked(index: u32, phys: RegView) -> Self {
        Self {
            index,
            fixed: Some(phys),
        }
    }

    pub fn is_fixed(self) -> bool {
        self.fixed.is_some()
    }
}

impl std::fmt::Display for VReg {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.fixed {
            Some(phys) => write!(
                f,
                "v{}!{:?}[{}]",
                self.index, phys.reg.class, phys.reg.index
            ),
            None => write!(f, "v{}", self.index),
        }
    }
}

// =============================================================================
// MARK: AllocHint — set by escape analysis
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllocHint {
    /// Not yet analysed. Both heap and stack allocs start here.
    Unknown,
    /// Escape analysis proved the pointer does not escape — lower to FrameSlot.
    Stack,
    /// Pointer escapes or escape analysis was inconclusive — lower to rt_alloc.
    Heap,
    HeapZeroed,

    // inputs[0] = old_ptr (consumed), inputs[1] = size, inputs[2] = align
    Realloc,
}

// =============================================================================
// MARK: Binary operations
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinOp {
    // Integer arithmetic
    Add,
    Sub,
    Mul,
    SDiv,
    UDiv,
    SRem,
    URem,
    // Bitwise
    And,
    Or,
    Xor,
    Shl,
    LShr,
    AShr,
    Rol,
    Ror,
    // Integer min/max
    SMin,
    SMax,
    UMin,
    UMax,
    // Saturating
    SAddSat,
    UAddSat,
    SSubSat,
    USubSat,
    // Float arithmetic
    FAdd,
    FSub,
    FMul,
    FDiv,
    FRem,
    FMin,
    FMax,
    FCopySign,
}

// =============================================================================
// MARK: Unary operations
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    // Integer
    Neg,
    Not,
    Clz,
    Ctz,
    Popcnt,
    Bswap,
    Absi,
    // Float
    FNeg,
    FAbs,
    FSqrt,
    FFloor,
    FCeil,
    FTrunc,
    FRound,
    // Float predicates — produce bool
    FIsNan,
    FIsInf,
    FIsFinite,
}

// =============================================================================
// MARK: Overflow operations — produce (value, bool_overflow) pairs
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverflowOp {
    SAddOv,
    UAddOv,
    SSubOv,
    USubOv,
    SMulOv,
    UMulOv,
}

// =============================================================================
// MARK: Comparison operations
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CmpOp {
    // Integer
    Eq,
    Ne,
    Slt,
    Sle,
    Sgt,
    Sge,
    Ult,
    Ule,
    Ugt,
    Uge,
    // Float ordered
    FOeq,
    FOne,
    FOlt,
    FOle,
    FOgt,
    FOge,
    // Float unordered
    FUeq,
    FUne,
    FUlt,
    FUle,
    FUgt,
    FUge,
}

// =============================================================================
// MARK: Type conversion operations
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CastOp {
    Zext,
    Sext,
    TruncInt,
    SiToFp,
    UiToFp,
    FpToSi,
    FpToUi,
    FpExt,
    FpTrunc,
    Bitcast,
    PtrToInt,
    IntToPtr,
}

// =============================================================================
// MARK: Call targets
// =============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CallTarget {
    /// Direct call to a known function in this module.
    Direct(FuncId),
    /// Indirect call through a function pointer value.
    Indirect(HirId),
    /// Call to a foreign symbol via FFI.
    Ffi { sym: ExternId, cc: CallingConv },
}

// =============================================================================
// MARK: Memory ordering (mirrors ops::MemOrder)
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemOrder {
    Relaxed,
    Acquire,
    Release,
    AcqRel,
    SeqCst,
}

// =============================================================================
// MARK: Atomic operations
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AtomicOp {
    Load { ord: MemOrder },
    Store { ord: MemOrder },
    Add { ord: MemOrder },
    Sub { ord: MemOrder },
    And { ord: MemOrder },
    Or { ord: MemOrder },
    Xor { ord: MemOrder },
    Swap { ord: MemOrder },
    Cas { succ: MemOrder, fail: MemOrder },
}

// =============================================================================
// MARK: HirOp — the instruction opcode
// =============================================================================

#[derive(Debug, Clone, PartialEq)]
pub enum HirOp {
    /// Function parameter N. No inputs. Lives in the entry block.
    /// The register allocator assigns this to the ABI incoming location
    /// (argument register or stack slot) for parameter index N.
    Param(u32),

    /// A literal constant. No inputs.
    Const(ConstVal),

    /// Function address constant. No inputs.
    FuncAddr(FuncId),

    /// Extern symbol address. No inputs.
    ExternAddr(ExternId),

    /// Pointer into the module read-only data segment. No inputs.
    ///
    /// The pointer is valid for the lifetime of the module and never null.
    /// Code-gen resolves `DataId` to a PC-relative or GOT-indirect address.
    /// Always typed `opaque_ptr`; callers `Load` through it to get a typed value.
    DataAddr(DataId),

    /// Pointer to a named static variable in the module. No inputs.
    ///
    /// Statics live in writable memory (unlike data-segment constants) but
    /// are resolved at link time just the same. Always typed `opaque_ptr`.
    StaticAddr(StaticId),

    // == Arithmetic
    /// inputs: [lhs, rhs]
    BinOp(BinOp),

    /// inputs: [src]
    UnaryOp(UnaryOp),

    /// inputs: [a, b, c]   result = a * b + c
    Fma,

    /// inputs: [lhs, rhs]
    /// Produces two output HirIds: (result, overflow_flag).
    /// The pair is recorded in `HirNode::aux` as `NodeAux::OverflowPair(result, flag)`.
    OverflowOp(OverflowOp),

    /// inputs: [lhs, rhs, carry_in]
    /// Produces two outputs: (sum, carry_out) via `NodeAux::OverflowPair`.
    UAddCarry,

    /// inputs: [lhs, rhs, borrow_in]
    /// Produces two outputs: (diff, borrow_out) via `NodeAux::OverflowPair`.
    USubBorrow,

    // == Comparisons
    /// inputs: [lhs, rhs]   result: bool
    Cmp(CmpOp),

    // == Type conversions
    /// inputs: [src]
    /// `ty` on the node is the destination type; source type lives in the src node.
    Cast(CastOp),

    /// inputs: []   result: bool
    IsNull,

    // == SSA bookkeeping
    /// One input per predecessor block.
    /// inputs: [pred0_val, pred1_val, ...]  — parallel to `HirNode::phi_preds`.
    Phi,

    // == Memory
    /// inputs: [size_bytes, align_bytes]
    ///
    /// Both heap and stack allocs start as `AllocHint::Unknown`.
    /// Escape analysis sets `hint` to `Stack` or `Heap`.
    Alloc {
        hint: AllocHint,
    },

    /// inputs: [ptr]
    Free,

    /// inputs: [ptr]
    Load,

    /// inputs: [ptr, value]   no result
    Store,

    /// inputs: [base, offset_elements]
    /// `ty` is the *element* type; result is a pointer.
    GetElemPtr,

    /// inputs: [dst_ptr, src_ptr, len_bytes]   no result
    MemCopy,

    /// inputs: [dst_ptr, src_ptr, len_bytes]   no result (may overlap)
    MemMove,

    /// inputs: [ptr, byte_val, len_bytes]   no result
    MemSet,

    /// inputs: [ptr, len_bytes]   no result
    MemZero,

    /// inputs: [ptr, region_size, offset, access_size]   no result; traps on OOB
    BoundsCheck,

    // == Atomics
    /// inputs depend on AtomicOp variant:
    ///   Load:  [ptr]
    ///   Store: [ptr, val]
    ///   RMW:   [ptr, val]
    ///   Cas:   [ptr, expected, desired]  → produces (old, ok) pair via NodeAux
    Atomic(AtomicOp),

    /// inputs: []   no result
    Fence(MemOrder),

    // == Calls
    /// inputs: [arg0, arg1, ...]
    Call {
        target: CallTarget,
        tail: bool,
    },

    // == Stack allocation
    /// Fixed-size stack slot known at compile time.
    /// Does not go through escape analysis; always lowers to FrameSlot.
    /// inputs: []
    AllocStack {
        size: u32,
        align: u32,
    },

    // == Vector / SIMD
    /// inputs: [vec]   lane is in `NodeAux::LaneIndex`
    ExtractLane,

    /// inputs: [vec, scalar]   lane is in `NodeAux::LaneIndex`
    InsertLane,

    /// inputs: [scalar]
    Splat,

    /// inputs: [src, index_vec]
    Shuffle,

    /// inputs: [cond, a, b]
    Select,

    /// Horizontal reductions — inputs: [vec]
    ReduceAdd,
    ReduceMul,
    ReduceAnd,
    ReduceOr,
    ReduceXor,
    ReduceMin,
    ReduceMax,
    /// inputs: [vec]   result: bool
    AllTrue,
    AnyTrue,

    // == SME / matrix
    /// Allocate a matrix tile.
    ///
    /// inputs: [rows, cols]
    ///
    /// `za_resident` is set by the HIR translator when the enclosing function
    /// has entered streaming mode via `StreamingFence { Sm, enable: true }`.
    /// When true the tile is a hardware ZA tile index; when false it is a
    /// heap allocation that lowers identically to the interpreter path.
    MatTileAlloc {
        elem_ty: TypeId,
        za_resident: bool,
    },

    /// inputs: [tile]   no result
    MatTileFree,

    /// inputs: [tile]   no result — zeroes all elements
    MatTileZero,

    /// inputs: [tile, ptr, stride_bytes]   no result
    MatTileLoad,

    /// inputs: [tile, ptr, stride_bytes]   no result
    MatTileStore,

    /// inputs: [tile, slice_idx]
    /// `axis` and `dst_ty` in `NodeAux::SliceAccess`.
    MatGetSlice,

    /// inputs: [tile, slice_idx, val]   no result
    /// `axis` and `val_ty` in `NodeAux::SliceAccess`.
    MatSetSlice,

    /// Outer product accumulate / subtract.
    ///
    /// inputs: [tile, col_vec, row_vec]   no result
    ///
    /// After `sme_fuse` this may represent a fused multi-step K-loop;
    /// it lowers directly to FMOPA / SMOPA / BFMOPA etc.
    ZaOuterProduct {
        acc_ty: TypeId,
        src_ty: TypeId,
        op: MatOp,
        signed: MatSign,
    },

    /// Hard scheduling fence — no instruction may be moved across this.
    /// Lowers to SMSTART / SMSTOP.
    /// inputs: []   no result
    StreamingFence {
        flags: StreamingFlags,
        enable: bool,
    },

    // == Guards / traps
    /// inputs: [cond]   no result; traps if cond is false
    Guard {
        msg: &'static str,
    },

    /// inputs: [ptr]   no result; traps if ptr is null
    GuardNonNull,
    // == Inline assembly
    // TODO: add after basic impl

    // == Control flow (terminators)
    Jump {
        target: BlockId,
    },
    Branch {
        t: BlockId,
        f: BlockId,
    }, // inputs: [cond]
    Switch {
        default: BlockId,
        arms: Box<[(u64, BlockId)]>,
    }, // inputs: [idx]
    Ret, // inputs: [] or [val]
    Trap {
        code: TrapCode,
    },
}

impl HirOp {
    /// True if this op is a block terminator. Every block's last node must be
    /// a terminator; no non-terminator may appear after one.
    pub fn is_terminator(&self) -> bool {
        matches!(
            self,
            Self::Jump { .. }
                | Self::Branch { .. }
                | Self::Switch { .. }
                | Self::Ret
                | Self::Trap { .. }
        )
    }

    /// True if this op produces no value (Store, MemCopy, MatTileStore, etc.).
    /// Nodes with `is_void` do not appear as inputs to other nodes.
    pub fn is_void(&self) -> bool {
        matches!(
            self,
            Self::Store
                | Self::MemCopy
                | Self::MemMove
                | Self::MemSet
                | Self::MemZero
                | Self::BoundsCheck
                | Self::Free
                | Self::MatTileFree
                | Self::MatTileZero
                | Self::MatTileStore
                | Self::MatSetSlice
                | Self::ZaOuterProduct { .. }
                | Self::StreamingFence { .. }
                | Self::Guard { .. }
                | Self::GuardNonNull
                | Self::Fence(..)
                | Self::Jump { .. }
                | Self::Branch { .. }
                | Self::Switch { .. }
                | Self::Ret
                | Self::Trap { .. }
        )
    }

    /// Number of successor blocks for terminators; 0 for non-terminators.
    pub fn successor_count(&self) -> usize {
        match self {
            Self::Jump { .. } => 1,
            Self::Branch { .. } => 2,
            Self::Switch { arms, .. } => 1 + arms.len(),
            Self::Ret | Self::Trap { .. } => 0,
            _ => 0,
        }
    }
}

impl Default for HirOp {
    fn default() -> Self {
        Self::Const(ConstVal::Undef)
    }
}

// ── Instruction attributes ────────────────────────────────────────────────────

bitflags::bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct InstrAttrs: u32 {
        /// No side effects and result depends only on inputs.
        const PURE          = 1 << 0;
        /// Cannot cause a runtime trap (safe to speculate).
        const NO_TRAP       = 1 << 1;
        /// Loop-invariant: result is the same on every iteration.
        /// Set by LICMPass, consumed by the hoisting phase.
        const LOOP_INV      = 1 << 2;
        /// Marked for CSE by GVNPass — canonical representative exists.
        const CSE_CANON     = 1 << 3;
        /// Load from read-only memory (AliasInfo confirmed).
        const READONLY_LOAD = 1 << 4;
        /// Instruction is dead — scheduled for removal by DCE.
        const DEAD          = 1 << 5;

        // ── fast-math flags (float instructions only) ─────────────────────────

        /// Allow reassociation: (a + b) + c  →  a + (b + c).
        /// Required by ReassociatePass for float ops.
        const REASSOC       = 1 << 6;

        /// Allow reciprocal: x / y  →  x * (1/y).
        const ARCP          = 1 << 7;

        /// Assume no NaNs in operands or result.
        const NO_NANS       = 1 << 8;

        /// Assume no Infs in operands or result.
        const NO_INFS       = 1 << 9;

        /// Assume no signed zeros: -0.0 treated as 0.0.
        const NO_SIGNED_ZEROS = 1 << 10;

        /// Allow algebraic transformations that may change rounding.
        const CONTRACT      = 1 << 11;

        /// Allow approximations (e.g. fast rsqrt instead of 1/sqrt).
        const APPROX_FUNC   = 1 << 12;

        /// All fast-math flags combined — equivalent to clang's `-ffast-math`.
        const FAST_MATH     = Self::REASSOC.bits()
                            | Self::ARCP.bits()
                            | Self::NO_NANS.bits()
                            | Self::NO_INFS.bits()
                            | Self::NO_SIGNED_ZEROS.bits()
                            | Self::CONTRACT.bits()
                            | Self::APPROX_FUNC.bits();

        /// The pointer result of this instruction does not alias any other
        /// pointer reachable at this point.  Safe to assume NoAlias in
        /// AliasInfo without interprocedural proof.
        ///
        /// Set by:
        ///   - Translator — on Param nodes when the source language guarantees
        ///     non-aliasing (e.g. Rust &mut, C restrict, noalias annotation).
        ///   - EscapeAnalysis — never needed; local allocs are already tracked
        ///     by origin.
        ///
        /// Read by:
        ///   - AliasInfo::node_origin — promotes Param origin to NoAliasParam
        ///     so pair_no_alias can prove distinct params don't alias.
        const NO_ALIAS = 1 << 13;
    }
}

// ── Function attributes ───────────────────────────────────────────────────────

bitflags::bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct FuncAttrs: u32 {
        /// No reads or writes to memory through pointer args or globals.
        /// Two calls with identical scalar args always return the same value.
        /// Safe for GVN CSE and as an allocator tag.
        const PURE              = 1 << 0;
        /// May read through pointer args or globals but never writes.
        /// Safe to hoist out of loops (LICM).
        /// Implies result may differ if pointed-to memory changes between calls.
        const READONLY          = 1 << 2;
        /// Is a pure allocator — returns a fresh pointer (EscapeAnalysis).
        const PURE_ALLOCATOR    = 1 << 2;
        /// Marked as inline candidate by the inliner.
        const INLINE            = 1 << 3;
        /// Never inline — e.g. cold error paths.
        const NO_INLINE         = 1 << 4;
        /// Uses streaming SVE mode (SME functions).
        const STREAMING         = 1 << 5;
        /// Coroutine — has CoroYield instructions.
        const COROUTINE         = 1 << 6;
    }
}

// =============================================================================
// MARK: NodeAux — side-channel data that doesn't fit cleanly in HirOp
// =============================================================================

/// Extra data attached to specific node kinds.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum NodeAux {
    /// Nothing extra needed.
    #[default]
    None,

    /// OverflowOp / UAddCarry / USubBorrow / Atomic(Cas) produce two values.
    /// `result` is the primary value (this node's HirId).
    /// `secondary` is the overflow/carry/ok flag (a synthetic HirId allocated
    /// immediately after `result` in the arena).
    Pair { secondary: HirId },

    /// ExtractLane / InsertLane.
    LaneIndex(u8),

    /// MatGetSlice / MatSetSlice.
    SliceAccess { axis: MatAxis, ty: TypeId },

    /// Phi predecessors — parallel to the node's `inputs` slice.
    PhiPreds(Box<[BlockId]>),

    /// Asm with more than one output.
    /// Index 0 is the node's own HirId; indices 1.. are additional synthetic
    /// HirIds allocated immediately after the primary node in the arena.
    AsmOutputs(Box<[HirId]>),
}

// =============================================================================
// MARK: HirNode — one node in the graph
// =============================================================================

#[derive(Debug, Clone, Default)]
pub struct HirNode {
    /// The operation this node performs.
    pub op: HirOp,

    /// The type of the value produced by this node.
    pub ty: TypeId,

    /// The virtual register that holds this node's result after HIR→LIR
    /// lowering. `None` for void nodes and before vreg assignment.
    /// The vreg's class and width encode where the value lives
    /// (GPR, Float, ScalableVec, Predicate, ZaTile).
    pub vreg: Option<VReg>,

    /// Operand edges: indices into `HirFunc::nodes`.
    /// Owned inline for the common case (≤ 4 inputs).
    pub inputs: SmallVec<[HirId; 4]>,

    /// Side-channel payload; most nodes use `NodeAux::None`.
    pub aux: NodeAux,

    /// stores instruction attributes
    pub attrs: InstrAttrs,
}

impl HirNode {
    pub fn new(op: HirOp, ty: TypeId) -> Self {
        Self {
            op,
            ty,
            vreg: None,
            inputs: smallvec::SmallVec::new(),
            aux: NodeAux::None,
            attrs: InstrAttrs::empty(),
        }
    }

    pub fn with_inputs(
        op: HirOp,
        ty: TypeId,
        inputs: impl Into<smallvec::SmallVec<[HirId; 4]>>,
    ) -> Self {
        Self {
            op,
            ty,
            vreg: None,
            inputs: inputs.into(),
            aux: NodeAux::None,
            attrs: InstrAttrs::empty(),
        }
    }

    pub fn with_inputs_static<const N: usize>(op: HirOp, ty: TypeId, inputs: [HirId; N]) -> Self {
        Self::with_inputs(op, ty, inputs.as_slice())
    }
}

// =============================================================================
// MARK: HirBlock
// =============================================================================

#[derive(Debug, Clone)]
pub struct HirBlock {
    /// Ordered list of instructions.
    /// φ nodes always come first (before any non-phi instruction).
    /// The last entry must satisfy `HirOp::is_terminator()`.
    pub insts: Vec<HirId>,

    /// Predecessor block indices. Kept in sync with φ node inputs.
    pub preds: Vec<BlockId>,

    /// Successor block indices — derived from the terminator.
    pub succs: Vec<BlockId>,

    /// Optional debug label (e.g. "loop.header", "then.body").
    pub label: Option<Box<str>>,
}

impl HirBlock {
    pub fn new() -> Self {
        Self {
            insts: Vec::new(),
            preds: Vec::new(),
            succs: Vec::new(),
            label: None,
        }
    }

    pub fn with_label(label: impl Into<Box<str>>) -> Self {
        Self {
            label: Some(label.into()),
            ..Self::new()
        }
    }

    /// The terminator node, if the block is complete.
    pub fn terminator(&self) -> Option<HirId> {
        self.insts.last().copied()
    }

    pub fn block_label(&self) -> &str {
        self.label.as_deref().unwrap_or("")
    }

    pub fn is_empty(&self) -> bool {
        self.insts.is_empty() && self.succs.is_empty() && self.preds.is_empty()
    }
}

impl Default for HirBlock {
    fn default() -> Self {
        Self::new()
    }
}

// =============================================================================
// MARK: HirFunc — one function's HIR graph
// =============================================================================

#[derive(Debug, Clone)]
pub struct HirFunc {
    pub name: Option<String>,

    /// Flat node arena. Indexed by `HirId::0`.
    nodes: ValueStore<HirNode, HirId>,

    /// Block list. `BlockId(0)` is always the entry block.
    blocks: ValueStore<HirBlock, BlockId>,

    /// HirIds of the function parameters (in order).
    /// Parameters are `Const`-like nodes with no inputs, typed by the function
    /// signature; they live in the entry block before any real instruction.
    pub params: Vec<HirId>,

    /// Source function this HIR was built from (for diagnostics).
    pub func_id: FuncId,

    /// Monotonically increasing counter for vreg index assignment.
    vreg_counter: u32,

    /// Physical registers that are pinned by user-locked vregs.
    /// The allocator checks this set before assigning a free vreg to a
    /// physical: if the physical appears here it must verify the locking vreg
    /// is not live at the same point before using it for something else.
    ///
    /// Key: `(RegClass, phys_index)`. Value: the locking vreg index.
    pub fixed_regs: AHashMap<(RegClass, u8), u32>,

    /// function attributes
    pub attrs: FuncAttrs,
}

impl Default for HirFunc {
    fn default() -> Self {
        Self::new()
    }
}

impl HirFunc {
    // ── Construction ─────────────────────────────────────────────────────────

    pub fn new() -> Self {
        Self::new_with_id(FuncId::INVALID)
    }

    pub fn new_with_id(id: FuncId) -> Self {
        Self::new_helper(None, id)
    }

    pub fn new_with_name(name: impl Into<String>, func_id: FuncId) -> Self {
        Self::new_helper(Some(name.into()), func_id)
    }

    fn new_helper(name: Option<String>, func_id: FuncId) -> Self {
        let entry = HirBlock::with_label("entry");
        let mut blocks = ValueStore::new();
        blocks.add(entry);
        Self {
            name,
            nodes: ValueStore::new(),
            blocks,
            params: Vec::new(),
            func_id,
            vreg_counter: 0,
            fixed_regs: Default::default(),
            attrs: FuncAttrs::empty(),
        }
    }

    pub(crate) fn set_id(&mut self, id: FuncId) {
        if self.func_id.is_valid() {
            debug_assert_eq!(self.func_id, id, "Function id cannot be reassigned.");
            return;
        }

        self.func_id = id;
    }

    pub fn node(&self, id: HirId) -> &HirNode {
        self.nodes.get(&id)
    }

    pub fn node_mut(&mut self, id: HirId) -> &mut HirNode {
        self.nodes.get_mut(&id)
    }

    pub fn block(&self, id: BlockId) -> &HirBlock {
        self.blocks.get(&id)
    }

    pub fn block_mut(&mut self, id: BlockId) -> &mut HirBlock {
        self.blocks.get_mut(&id)
    }

    pub fn block_of(&self, id: HirId) -> Option<BlockId> {
        self.blocks
            .as_slice()
            .iter()
            .enumerate()
            .find(|(_, b)| b.insts.contains(&id))
            .map(|(i, _)| BlockId::new(i as i32))
    }

    pub fn get_block_by_label(&self, label: &str) -> Option<BlockId> {
        self.blocks
            .as_slice()
            .iter()
            .enumerate()
            .find(|(_, b)| b.label.iter().map(|l| &**l).next() == Some(label))
            .map(|(i, _)| BlockId::new(i as i32))
    }

    pub fn block_label(&self, id: BlockId) -> &str {
        self.block(id).block_label()
    }

    pub fn all_used_nodes(&self) -> impl Iterator<Item = (HirId, &HirNode)> {
        self.blocks()
            .flat_map(|(_, b)| b.insts.iter().map(|&id| (id, self.node(id))))
    }

    /// Iterator over every node that has `id` as a direct input.
    pub fn users_of(&self, id: HirId) -> impl Iterator<Item = HirId> + '_ {
        self.all_used_nodes()
            .filter(move |(_, n)| n.inputs.contains(&id))
            .map(|(nid, _)| nid)
    }

    /// Number of nodes that use `id` as a direct input.
    pub fn use_count(&self, id: HirId) -> usize {
        self.users_of(id).count()
    }

    // ── VReg allocation ───────────────────────────────────────────────────────

    /// Allocate a fresh free vreg.
    pub fn alloc_vreg(&mut self) -> VReg {
        let idx = self.vreg_counter;
        self.vreg_counter += 1;
        VReg::free(idx)
    }

    /// Allocate a **locked** vreg pinned to `phys`.
    ///
    /// Panics if another vreg has already locked the same physical in this function.
    pub fn alloc_vreg_fixed(&mut self, phys: RegView) -> VReg {
        let key = (phys.reg.class, phys.reg.index);
        let idx = self.vreg_counter;
        self.vreg_counter += 1;

        if let Some(&existing) = self.fixed_regs.get(&key) {
            panic!(
                "alloc_vreg_fixed: {:?}[{}] already locked by vreg v{}; \
                 cannot lock again for v{}",
                phys.reg.class, phys.reg.index, existing, idx,
            );
        }

        self.fixed_regs.insert(key, idx);
        VReg::locked(idx, phys)
    }

    /// Allocate a free vreg and assign it to a node's result slot.
    pub fn assign_vreg(&mut self, id: HirId) -> VReg {
        let vr = self.alloc_vreg();
        self.node_mut(id).vreg = Some(vr);
        vr
    }

    /// Allocate a locked vreg and assign it to a node's result slot.
    pub fn assign_vreg_fixed(&mut self, id: HirId, phys: RegView) -> VReg {
        let vr = self.alloc_vreg_fixed(phys);
        self.node_mut(id).vreg = Some(vr);
        vr
    }

    /// Look up which vreg (if any) has locked a given physical register.
    pub fn locked_by(&self, phys: RegView) -> Option<u32> {
        self.fixed_regs
            .get(&(phys.reg.class, phys.reg.index))
            .copied()
    }

    /// True if `phys` is pinned by any vreg in this function.
    pub fn is_locked(&self, phys: RegView) -> bool {
        self.fixed_regs
            .contains_key(&(phys.reg.class, phys.reg.index))
    }

    // ── Node allocation ───────────────────────────────────────────────────────

    /// Push a node into the arena and return its `HirId`.
    pub fn push_node(&mut self, node: HirNode) -> HirId {
        self.nodes.add(node)
    }

    /// Allocate a pair of adjacent HirIds for ops that produce two values
    /// (OverflowOp, UAddCarry, USubBorrow, Atomic(Cas)).
    ///
    /// Returns `(primary, secondary)`. Inserts both placeholder nodes; the
    /// caller fills in `self[primary].aux = NodeAux::Pair { secondary }` and
    /// stores `secondary` for the second use site.
    pub fn push_pair(&mut self, primary: HirNode, secondary: HirNode) -> (HirId, HirId) {
        let p = self.push_node(primary);
        let s = self.push_node(secondary);
        self.node_mut(p).aux = NodeAux::Pair { secondary: s };
        (p, s)
    }

    // ── Block allocation ──────────────────────────────────────────────────────

    pub fn push_block(&mut self) -> BlockId {
        self.blocks.add(HirBlock::new())
    }

    pub fn push_block_labelled(&mut self, label: impl Into<Box<str>>) -> BlockId {
        self.blocks.add(HirBlock::with_label(label))
    }

    // ── Instruction placement ─────────────────────────────────────────────────

    /// Append `id` (already in the arena) to `block`'s instruction list.
    ///
    /// Panics in debug mode if:
    /// - `block` already has a terminator
    /// - `id` is a terminator but is not the last instruction
    pub fn append_to(&mut self, block: BlockId, id: HirId) {
        debug_assert!(
            self.block(block)
                .insts
                .last()
                .map_or(true, |&last| !self.node(last).op.is_terminator()),
            "appending instruction after terminator in block {block:?}"
        );
        self.block_mut(block).insts.push(id);

        // If this is a terminator, update successor/predecessor edges.
        if self.node(id).op.is_terminator() {
            let succs = self.compute_succs(id);
            self.block_mut(block).succs = succs.clone();
            for s in succs {
                self.block_mut(s).preds.push(block);
            }
        }
    }

    /// Build a node, push it into the arena, append it to `block`, and return its id.
    pub fn emit(&mut self, block: BlockId, node: HirNode) -> HirId {
        let arg = if let HirOp::Param(idx) = node.op {
            Some(idx)
        } else {
            None
        };

        let id = self.push_node(node);
        if let Some(idx) = arg {
            assert!(
                (idx as usize) <= self.params.len(),
                "{} <= {}",
                idx,
                self.params.len()
            );
            self.params.push(id);
        }
        self.append_to(block, id);
        id
    }

    /// Build and emit a `Const` node.
    pub fn const_val(&mut self, block: BlockId, ty: TypeId, val: ConstVal) -> HirId {
        self.emit(block, HirNode::new(HirOp::Const(val), ty))
    }

    /// Build and emit a `Phi` node with no inputs yet.
    /// Inputs are added later via `add_phi_input`.
    pub fn phi(&mut self, block: BlockId, ty: TypeId) -> HirId {
        let mut node = HirNode::new(HirOp::Phi, ty);
        node.aux = NodeAux::PhiPreds(Box::new([]));
        let id = self.push_node(node);
        // φ nodes must be inserted before non-φ instructions.
        let b = self.block(block);
        let first_non_phi = b
            .insts
            .iter()
            .position(|&n| !matches!(self.node(n).op, HirOp::Phi))
            .unwrap_or(b.insts.len());
        self.block_mut(block).insts.insert(first_non_phi, id);
        id
    }

    /// Add one `(predecessor_block, value)` input to an existing φ node.
    pub fn add_phi_input(&mut self, phi: HirId, pred: BlockId, val: HirId) {
        debug_assert!(
            matches!(self.node(phi).op, HirOp::Phi),
            "{phi} is not a Phi node"
        );
        let node = &mut self.node_mut(phi);
        node.inputs.push(val);
        if let NodeAux::PhiPreds(preds) = &mut node.aux {
            let mut v = preds.to_vec();
            v.push(pred);
            *preds = v.into_boxed_slice();
        }
    }

    // ── Accessors ─────────────────────────────────────────────────────────────

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }
    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    /// Iterate all `(HirId, &HirNode)` pairs in arena order.
    pub fn nodes(&self) -> impl Iterator<Item = (HirId, &HirNode)> {
        self.nodes
            .as_slice()
            .iter()
            .enumerate()
            .map(|(i, n)| (HirId::new(i as i32), n))
    }

    pub fn nodes_mut(&mut self) -> impl Iterator<Item = (HirId, &mut HirNode)> {
        self.nodes
            .as_mut_slice()
            .iter_mut()
            .enumerate()
            .map(|(i, n)| (HirId::new(i as i32), n))
    }

    /// Iterate all `(BlockId, &HirBlock)` pairs.
    pub fn blocks(&self) -> impl Iterator<Item = (BlockId, &HirBlock)> {
        self.blocks
            .as_slice()
            .iter()
            .enumerate()
            .filter(|(_, b)| !b.is_empty())
            .map(|(i, b)| (BlockId::new(i as i32), b))
    }

    /// Iterate all `(BlockId, &HirBlock)` pairs.
    pub fn blocks_mut(&mut self) -> impl Iterator<Item = (BlockId, &mut HirBlock)> {
        self.blocks
            .as_mut_slice()
            .iter_mut()
            .enumerate()
            .filter(|(_, b)| !b.is_empty())
            .map(|(i, b)| (BlockId::new(i as i32), b))
    }

    /// Compute the successor blocks of a terminator node `id`.
    pub fn compute_succs(&self, id: HirId) -> Vec<BlockId> {
        match &self.node(id).op {
            HirOp::Jump { target } => vec![*target],
            HirOp::Branch { t, f } => vec![*t, *f],
            HirOp::Switch { default, arms } => {
                let mut s = vec![*default];
                s.extend(arms.iter().map(|(_, b)| *b));
                s
            }
            HirOp::Ret | HirOp::Trap { .. } => vec![],
            op => panic!("compute_succs called on non-terminator {op:?}"),
        }
    }

    /// Return blocks in reverse post-order (entry first, dominated blocks before
    /// dominators' successors). Used by regalloc and most optimisation passes.
    pub fn rpo(&self) -> Vec<BlockId> {
        let n = self.blocks.len();
        let mut visited = vec![false; n];
        let mut post = Vec::with_capacity(n);
        self.dfs_post(BlockId::BB_ENTRY, &mut visited, &mut post);
        post.reverse();
        post
    }

    fn dfs_post(&self, b: BlockId, visited: &mut Vec<bool>, post: &mut Vec<BlockId>) {
        if visited[b.value() as usize] {
            return;
        }
        visited[b.value() as usize] = true;

        if self.block(b).is_empty() {
            return;
        }

        for &s in &self.block(b).succs {
            self.dfs_post(s, visited, post);
        }
        post.push(b);
    }

    pub fn replace_uses(&mut self, old: HirId, new: HirId) {
        for bid in 0..self.blocks.len() as i32 {
            let bid = BlockId::new(bid);
            let ilen = self.blocks.get(&bid).insts.len();
            for i in 0..ilen {
                let id = self.blocks.get(&bid).insts[i];
                for inp in self.node_mut(id).inputs.as_mut_slice() {
                    if *inp == old {
                        *inp = new;
                    }
                }
            }
        }
    }

    pub fn neuter(&mut self, nid: HirId) {
        self.node_mut(nid).op = HirOp::Const(ConstVal::Undef);
        self.node_mut(nid).inputs.clear();
    }

    pub fn insert_before_terminator(&mut self, block: BlockId, node: HirId) {
        let insts = &self.block(block).insts;
        let insert_pos = insts
            .last()
            .filter(|&&last| self.node(last).op.is_terminator())
            .map(|_| insts.len() - 1)
            .unwrap_or(insts.len());
        self.block_mut(block).insts.insert(insert_pos, node);
    }

    pub fn insert_before_node(&mut self, before: HirId, block: BlockId, new_node: HirId) {
        let insts = &mut self.block_mut(block).insts;
        let pos = insts
            .iter()
            .position(|&id| id == before)
            .expect("insert_before_node: `before` not found in block");
        insts.insert(pos, new_node);
    }

    pub fn insert_after_node(&mut self, after: HirId, block: BlockId, new_node: HirId) {
        let insts = &mut self.block_mut(block).insts;
        let pos = insts
            .iter()
            .position(|&id| id == after)
            .expect("insert_after_node: `after` not found in block");
        insts.insert(pos + 1, new_node);
    }

    pub fn remove_block(&mut self, id: BlockId) {
        let block = self.block_mut(id);
        block.insts.clear();
        block.succs.clear();
        block.preds.clear();
    }

    pub fn phi_preds_mut(&mut self, id: HirId) -> Option<&mut Box<[BlockId]>> {
        let node = self.nodes.try_get_mut(&id)?;
        if let NodeAux::PhiPreds(pred) = &mut node.aux {
            return Some(pred);
        }

        None
    }

    pub fn phi_preds_of(&self, id: HirId) -> Option<&Box<[BlockId]>> {
        let node = self.nodes.try_get(&id)?;
        if let NodeAux::PhiPreds(pred) = &node.aux {
            return Some(pred);
        }

        None
    }
}

impl HirFunc {
    pub fn set_node_attr(&mut self, id: HirId, attr: InstrAttrs) {
        self.node_mut(id).attrs.insert(attr);
    }
    pub fn clear_node_attr(&mut self, id: HirId, attr: InstrAttrs) {
        self.node_mut(id).attrs.remove(attr);
    }
    pub fn has_node_attr(&self, id: HirId, attr: InstrAttrs) -> bool {
        self.node(id).attrs.contains(attr)
    }
}

// Index sugar: `func[id]` instead of `func.node(id)`
impl std::ops::Index<HirId> for HirFunc {
    type Output = HirNode;
    fn index(&self, id: HirId) -> &HirNode {
        self.node(id)
    }
}
impl std::ops::IndexMut<HirId> for HirFunc {
    fn index_mut(&mut self, id: HirId) -> &mut HirNode {
        self.node_mut(id)
    }
}
impl std::ops::Index<BlockId> for HirFunc {
    type Output = HirBlock;
    fn index(&self, id: BlockId) -> &HirBlock {
        self.block(id)
    }
}
impl std::ops::IndexMut<BlockId> for HirFunc {
    fn index_mut(&mut self, id: BlockId) -> &mut HirBlock {
        self.block_mut(id)
    }
}

impl Cfg for HirFunc {
    type Node = BlockId;

    fn node_count(&self) -> usize {
        self.block_count()
    }

    fn preds(&self, b: Self::Node) -> &[Self::Node] {
        self.block(b).preds.as_slice()
    }

    fn succs(&self, b: Self::Node) -> &[Self::Node] {
        self.block(b).succs.as_slice()
    }

    fn rpo(&self) -> Vec<Self::Node> {
        self.rpo()
    }
}

impl LiveDefs for HirFunc {
    type Block = BlockId;
    type Value = HirId;

    fn block_defs(
        &self,
        block: Self::Block,
    ) -> dark_lang_common::analysis::liveness::BlockDefs<Self::Block, Self::Value> {
        let block = self.block(block);
        let mut bd = BlockDefs::default();

        for &nid in &block.insts {
            let node = self.node(nid);

            if let HirOp::Phi = node.op {
                // φ result is defined at the top of this block.
                bd.defs.insert(nid);

                // Each φ operand is consumed on the edge from its predecessor.
                if let NodeAux::PhiPreds(preds) = &node.aux {
                    for (&val, &pred) in node.inputs.iter().zip(preds.iter()) {
                        bd.phi_uses.entry(pred).or_default().insert(val);
                    }
                }

                continue;
            }

            // Upward-exposed uses: inputs not yet defined in this block.
            for &inp in &node.inputs {
                if !bd.defs.contains(&inp) {
                    bd.upward_uses.insert(inp);
                }
            }

            // Non-void result is defined here.
            if !node.op.is_void() {
                bd.defs.insert(nid);
            }
        }

        bd
    }
}

// =============================================================================
// MARK: HirModule — all functions' HIR
// =============================================================================

#[derive(Debug)]
pub struct HirModule<'a> {
    /// One entry per function in the source module, in the same order.
    pub funcs: Vec<HirFunc>,

    // type info
    pub module: &'a Module,

    pub func_mapping: AHashMap<FunctionId, FuncId>,
}

impl<'a> HirModule<'a> {
    pub fn new(module: &'a Module) -> Self {
        Self {
            funcs: Vec::new(),
            module,
            func_mapping: AHashMap::new(),
        }
    }
    pub fn add_func(&mut self, mut f: HirFunc) -> FuncId {
        let id = FuncId::new(self.funcs.len() as i32);
        f.set_id(id);
        self.funcs.push(f);
        id
    }

    pub fn func_info(&self, id: FuncId) -> &HirFunc {
        debug_assert!(
            (id.value() as usize) < self.funcs.len(),
            "{} < {}",
            id.value(),
            self.funcs.len()
        );
        &self.funcs[id.value() as usize]
    }

    pub fn func_info_mut(&mut self, id: FuncId) -> &mut HirFunc {
        debug_assert!(
            (id.value() as usize) < self.funcs.len(),
            "{} < {}",
            id.value(),
            self.funcs.len()
        );
        &mut self.funcs[id.value() as usize]
    }
}

/// Convenience type alias for the HIR layer.
#[derive(Debug)]
pub struct HirLiveness(pub LivenessInfo<BlockId, HirId>);

impl LivenessOp for HirLiveness {
    type Func = HirFunc;
    type BlockId = BlockId;
    type ValueId = HirId;

    fn is_live_across_call(
        &self,
        func: &Self::Func,
        block: Self::BlockId,
        val: Self::ValueId,
    ) -> bool {
        let Some(live_in) = self.live_in.get(&block) else {
            return false;
        };

        let mut currently_live = live_in.contains(&val);

        for &nid in &func.block(block).insts {
            let node = func.node(nid);
            if matches!(node.op, HirOp::Call { .. }) && currently_live {
                return true;
            }
            if nid == val {
                currently_live = true;
            }
        }

        false
    }

    fn live_range(
        &self,
        func: &Self::Func,
        val: Self::ValueId,
    ) -> Vec<(Self::BlockId, usize, usize)> {
        let mut ranges = Vec::new();

        for (bid, block) in func.blocks() {
            let lin = self.is_live_in(bid, val);
            let lout = self.is_live_out(bid, val);

            if !lin && !lout {
                let def = block.insts.iter().position(|&n| n == val);
                let last_use = block
                    .insts
                    .iter()
                    .rposition(|&n| func.node(n).inputs.contains(&val));

                if let (Some(d), Some(u)) = (def, last_use) {
                    if u > d {
                        ranges.push((bid, d, u));
                    }
                }

                continue;
            }

            let first = if lin {
                0
            } else {
                block.insts.iter().position(|&n| n == val).unwrap_or(0)
            };

            let last = if lout {
                block.insts.len().saturating_sub(1)
            } else {
                block
                    .insts
                    .iter()
                    .rposition(|&n| func.node(n).inputs.contains(&val))
                    .unwrap_or(first)
            };

            ranges.push((bid, first, last));
        }

        ranges
    }
}

impl Deref for HirLiveness {
    type Target = LivenessInfo<BlockId, HirId>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl AliasNodes for HirFunc {
    type Node = HirId;
    type Key = i32;

    fn node_count(&self) -> usize {
        self.node_count()
    }

    fn nodes_in_rpo(&self) -> Vec<HirId> {
        self.rpo()
            .into_iter()
            .flat_map(|bid| self.block(bid).insts.iter())
            .copied()
            .collect()
    }

    fn node_origin(&self, nid: HirId) -> NodeOrigin<HirId, i32> {
        let node = self.node(nid);

        if node.op.is_void() {
            return NodeOrigin::NotPtr;
        }

        // Only track pointer-typed nodes.
        // Replace with a proper is_ptr() check against your type table.
        // For now we track all non-void nodes and let pair_no_alias be conservative.

        match &node.op {
            HirOp::Alloc { hint } => {
                match hint {
                    AllocHint::Stack => NodeOrigin::Fixed(Origin::AllocStack(nid.index() as u32)),
                    AllocHint::Heap | AllocHint::HeapZeroed => {
                        NodeOrigin::Fixed(Origin::AllocHeap(nid.index() as u32))
                    }
                    AllocHint::Realloc =>
                    // Result may be the same address as inputs[0] or a new one —
                    // we can't know at compile time, so treat as Unknown.
                    {
                        NodeOrigin::Unknown
                    }
                    AllocHint::Unknown => NodeOrigin::Fixed(Origin::AllocHeap(nid.index() as u32)),
                }
            }

            HirOp::AllocStack { .. } => NodeOrigin::Fixed(Origin::AllocStack(nid.index() as u32)),

            HirOp::StaticAddr(id) => NodeOrigin::Fixed(Origin::Static(id.value())),

            HirOp::DataAddr(id) => NodeOrigin::Fixed(Origin::Data(id.value())),

            HirOp::FuncAddr(_) | HirOp::ExternAddr(_) => NodeOrigin::Fixed(Origin::FuncAddr),

            HirOp::Param(n) => {
                if node.attrs.contains(InstrAttrs::NO_ALIAS) {
                    NodeOrigin::Fixed(Origin::NoAliasParam(*n))
                } else {
                    NodeOrigin::Fixed(Origin::Param(*n))
                }
            }

            // GEP and compatible casts: inherit base pointer origin.
            HirOp::GetElemPtr => {
                let base = node.inputs.get(0).copied();
                match base {
                    Some(b) => NodeOrigin::Derived(smallvec::smallvec![b]),
                    None => NodeOrigin::Unknown,
                }
            }

            HirOp::Cast(op) => match op {
                CastOp::Bitcast | CastOp::IntToPtr | CastOp::PtrToInt => {
                    let src = node.inputs.get(0).copied();
                    match src {
                        Some(s) => NodeOrigin::Derived(smallvec::smallvec![s]),
                        None => NodeOrigin::Unknown,
                    }
                }
                _ => NodeOrigin::NotPtr,
            },

            // Select: union of true/false branch origins.
            // inputs = [cond, a, b]
            HirOp::Select => {
                let inputs: SmallVec<[HirId; 2]> = node.inputs.iter().skip(1).copied().collect();
                NodeOrigin::Derived(inputs)
            }

            // φ-node: fixpoint in pass 2.
            HirOp::Phi => {
                let inputs: SmallVec<[HirId; 4]> = node.inputs.iter().copied().collect();
                NodeOrigin::Phi(inputs)
            }

            // Load / call results: unknown origin.
            HirOp::Load | HirOp::Call { .. } => NodeOrigin::Unknown,

            // Everything else: not a pointer producer we can track.
            _ => NodeOrigin::NotPtr,
        }
    }
}

/// Convenience alias for the HIR layer.
pub type HirAliasInfo = AliasInfo<HirId, i32>;

impl HirFunc {
    pub fn compute_alias(&self) -> HirAliasInfo {
        AliasInfo::compute(self)
    }
}

#[cfg(test)]
mod tests {
    use dark_lang_adt::dom_tree::DomTree;

    use super::*;

    fn jump(func: &mut HirFunc, from: BlockId, to: BlockId) {
        func.emit(from, HirNode::new(HirOp::Jump { target: to }, TypeId::VOID));
    }
    fn branch(func: &mut HirFunc, from: BlockId, t: BlockId, f: BlockId) {
        func.emit(from, HirNode::new(HirOp::Branch { t, f }, TypeId::VOID));
    }
    fn ret(func: &mut HirFunc, b: BlockId) {
        func.emit(b, HirNode::new(HirOp::Ret, TypeId::VOID));
    }

    //              entry
    //                |
    //               bb1
    //              /   \
    //          bb2      bb3
    //              \   /
    //               \ /
    //               bb4
    //                |
    //               ret
    fn make_diamond() -> HirFunc {
        let mut f = HirFunc::new();
        let bb1 = f.push_block_labelled("bb1");
        let bb2 = f.push_block_labelled("bb2");
        let bb3 = f.push_block_labelled("bb3");
        let bb4 = f.push_block_labelled("bb4");
        jump(&mut f, BlockId::BB_ENTRY, bb1);
        branch(&mut f, bb1, bb2, bb3);
        jump(&mut f, bb2, bb4);
        jump(&mut f, bb3, bb4);
        ret(&mut f, bb4);
        f
    }

    #[test]
    fn diamond_idoms() {
        let func = make_diamond();
        let dt = DomTree::compute(&func);
        let rpo = func.rpo();
        let (bb1, bb2, bb3, bb4) = (rpo[1], rpo[2], rpo[3], rpo[4]);

        assert_eq!(dt.idom(BlockId::BB_ENTRY), None);
        assert_eq!(dt.idom(bb1), Some(BlockId::BB_ENTRY));
        assert_eq!(dt.idom(bb2), Some(bb1));
        assert_eq!(dt.idom(bb3), Some(bb1));
        assert_eq!(dt.idom(bb4), Some(bb1));
    }

    #[test]
    fn diamond_dominates() {
        let func = make_diamond();
        let dt = DomTree::compute(&func);
        let rpo = func.rpo();
        let (bb1, bb2, bb4) = (rpo[1], rpo[2], rpo[4]);

        assert!(dt.dominates(BlockId::BB_ENTRY, bb4));
        assert!(dt.dominates(bb1, bb2));
        assert!(!dt.dominates(bb2, bb4));
    }

    #[test]
    fn diamond_frontier() {
        let func = make_diamond();
        let dt = DomTree::compute(&func);
        let rpo = func.rpo();
        let (bb2, bb3, bb4) = (rpo[2], rpo[3], rpo[4]);

        assert!(dt.frontier(bb2).contains(&bb4));
        assert!(dt.frontier(bb3).contains(&bb4));
        assert!(dt.frontier(BlockId::BB_ENTRY).is_empty());
    }

    #[test]
    fn lca_diamond() {
        let func = make_diamond();
        let dt = DomTree::compute(&func);
        let rpo = func.rpo();
        let (bb1, bb2, bb3) = (rpo[1], rpo[2], rpo[3]);

        assert_eq!(dt.lca(bb2, bb3), bb1);
        assert_eq!(dt.lca(bb1, bb3), bb1);
    }

    #[test]
    fn loop_back_edge() {
        let mut func = HirFunc::new();
        let header = func.push_block_labelled("header");
        let body = func.push_block_labelled("body");
        let exit = func.push_block_labelled("exit");
        jump(&mut func, BlockId::BB_ENTRY, header);
        branch(&mut func, header, body, exit);
        jump(&mut func, body, header); // back-edge
        ret(&mut func, exit);

        let dt = DomTree::compute(&func);
        assert_eq!(dt.back_edges().len(), 1);
        assert_eq!(dt.back_edges()[0].from(), body);
        assert_eq!(dt.back_edges()[0].to(), header);
    }

    #[test]
    fn incremental_back_edge_no_idom_change() {
        let mut func = HirFunc::new();
        let a = func.push_block_labelled("A");
        let b = func.push_block_labelled("B");
        let exit = func.push_block_labelled("exit");
        jump(&mut func, BlockId::BB_ENTRY, a);
        jump(&mut func, a, b);
        branch(&mut func, b, a, exit);
        ret(&mut func, exit);

        let mut dt = DomTree::compute(&func);
        dt.edge_inserted(&func, b, a);

        // idom(a) = entry, idom(b) = a — back-edge doesn't change these.
        assert_eq!(dt.idom(a), Some(BlockId::BB_ENTRY));
        assert_eq!(dt.idom(b), Some(a));
        assert!(dt.back_edges().iter().any(|e| e.from() == b && e.to() == a));
    }

    #[test]
    fn incremental_new_block_gets_idom() {
        let mut func = HirFunc::new();
        let a = func.push_block_labelled("A");
        jump(&mut func, BlockId::BB_ENTRY, a);
        ret(&mut func, a);

        let mut dt = DomTree::compute(&func);

        let b = func.push_block_labelled("B");
        dt.node_added(b);
        dt.edge_inserted(&func, a, b);

        assert_eq!(dt.idom(b), Some(a));
    }
}
