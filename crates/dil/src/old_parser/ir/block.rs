use dark_lang_common::value_store::{IdentifierId, StringLiteralId};

use super::{
    ids::{AttrId, BlockId, FuncId, OpId, RegionId, TypeId, ValueId},
    loc::{IrLoc, TokenSpanIndex},
    operand::IrOperand,
    types::{IrTypeParam, IrTypeSig},
};
use crate::old_parser::op::OpFlags;

/// A single operation in the arena. Uniform — module, function, global, and
/// leaf ops are all `Op`. Children (regions) and the parent block are stored as
/// arena ids, not owned inline.
#[derive(Debug)]
pub struct Op {
    pub op_name: StringLiteralId,
    pub dialect: Option<&'static str>,
    pub operands: Vec<IrOperand>,
    /// Source span of each operand (parallel to `operands`).
    pub operand_spans: Vec<TokenSpanIndex>,
    pub results: Vec<ValueId>,
    /// Child regions — arena ids into `Module::regions`.
    pub regions: Vec<RegionId>,
    pub attrs: AttrId,
    pub type_sig: Option<IrTypeSig>,
    pub loc: Option<IrLoc>,
    /// First source token of the op-name.
    pub src_token: TokenSpanIndex,
    pub op_name_token: TokenSpanIndex,
    /// Owning block (`BlockId::INVALID` for the root module op).
    pub parent: BlockId,
    /// Intrusive sibling links within `parent`'s op list (`INVALID` at the
    /// ends). Order lives here, not in a `Vec` — O(1) splice/erase for the
    /// rewriter. Walk via `IrModule::block_ops`.
    pub prev: OpId,
    pub next: OpId,
    /// Op-kind detail — typed metadata for func-like ops.
    pub detail: OpDetail,
    /// Symbol name for `IS_SYMBOL` ops (`@name`), read uniformly by the symbol
    /// resolution pass. `IdentifierId::INVALID` for non-symbol ops.
    pub sym_name: IdentifierId,
    pub is_const: bool,
    /// Structural / semantic flags (terminator, isolated-from-above, …).
    pub flags: OpFlags,
}

impl Op {
    /// A bare op with only its name set — fill remaining fields after.
    pub fn new(op_name: StringLiteralId) -> Self {
        Self {
            op_name,
            dialect: None,
            operands: Vec::new(),
            operand_spans: Vec::new(),
            results: Vec::new(),
            regions: Vec::new(),
            attrs: AttrId::INVALID,
            type_sig: None,
            loc: None,
            src_token: TokenSpanIndex::INVALID,
            op_name_token: TokenSpanIndex::INVALID,
            parent: BlockId::INVALID,
            prev: OpId::INVALID,
            next: OpId::INVALID,
            detail: OpDetail::None,
            sym_name: IdentifierId::INVALID,
            is_const: false,
            flags: OpFlags::empty(),
        }
    }

    /// True if the op has an effect that forbids erasing it even with no live
    /// results (store/call/trap/flag-write/FP-exc/control-flow). Used by DCE.
    pub fn has_side_effects(&self) -> bool {
        self.flags.intersects(OpFlags::SIDE_EFFECTING)
    }
}

/// Typed, dense detail for ops that carry more than the generic shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OpDetail {
    #[default]
    None,
    /// Func-like op (`func.def`, `func.extern`, `<module_body>`): index into
    /// `Module::funcs`.
    Func(FuncId),
    /// `vm.*` op: its integer opcode, for `strcmp`-free interpreter / encoder /
    /// lowering dispatch. The op-name string is kept only for round-tripping.
    Vm(crate::old_parser::ops::vm::VmOp),
}

/// Determines how a region's blocks relate to each other.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RegionKind {
    /// Standard SSA CFG — values must dominate uses. Default.
    #[default]
    SsaCfg,
    /// Graph region — no dominance requirement.
    Graph,
    /// Callable region — first-class function body.
    Callable,
    /// Inline-assembly body (`asm.block`): physical-register machine
    /// instructions, NOT SSA. No dominance; verify skips SSA checks here.
    Asm,
}

#[derive(Debug)]
pub struct Region {
    /// Blocks belonging to this region, in order — arena ids.
    pub blocks: Vec<BlockId>,
    pub kind: RegionKind,
    /// Owning op (`OpId::INVALID` only transiently during construction).
    pub parent: OpId,
    /// For `Callable` regions: the closure / coroutine parameter list.
    pub params: Vec<IrParam>,
    /// For `Callable` regions: the declared return types (`-> !Ret`). Combined
    /// with `params` this is the region's function signature — the basis for the
    /// closure value's `!fn(...)` type.
    pub ret: Vec<TypeId>,
}

#[derive(Debug)]
pub struct Block {
    pub label: IdentifierId,
    /// Source span of the `^label` definition.
    pub label_token: TokenSpanIndex,
    pub args: Vec<ValueId>,
    /// Head/tail of the intrusive op list (`INVALID` when empty). Ops thread
    /// through `Op::prev`/`Op::next`; iterate via `IrModule::block_ops`.
    pub first: OpId,
    pub last: OpId,
    /// Predecessor block ids — region-local indices into the owning region.
    pub preds: Vec<BlockId>,
    pub attrs: AttrId,
    /// Owning region.
    pub parent: RegionId,
}

#[derive(Debug, Clone)]
pub struct IrParam {
    pub value: ValueId,
    pub ty: TypeId,
    pub name: IdentifierId,
    pub is_const: bool,
    /// Source span of the `%name`.
    pub name_token: TokenSpanIndex,
    /// Source span of the type annotation.
    pub ty_token: TokenSpanIndex,
}

#[derive(Debug, Clone)]
pub struct IrAggregateField {
    pub name: IdentifierId,
    pub ty: TypeId,
    pub attrs: AttrId,
    pub name_token: TokenSpanIndex,
    pub ty_token: TokenSpanIndex,
}

/// Which nominal aggregate a `*.def` declares. All share storage
/// (`IrAggregateDef`), identity (`IrType::Aggregate(AggregateId)`), recursion handling,
/// and the LHS-param machinery — only layout semantics differ.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AggregateKind {
    /// `struct.def` — product; all fields coexist, layout = Σ sizes.
    Struct,
    /// `union.def` — untagged union; fields overlap, layout = max size,
    /// access is unchecked (no discriminant).
    Union,
}

#[derive(Debug, Clone)]
pub struct IrAggregateDef {
    pub name: IdentifierId,
    /// Struct (product) vs untagged union (overlap).
    pub kind: AggregateKind,
    pub type_params: Vec<IrTypeParam>,
    pub fields: Vec<IrAggregateField>,
    pub attrs: AttrId,
    pub name_token: TokenSpanIndex,
}
