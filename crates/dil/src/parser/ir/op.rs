use dark_lang_common::{
    index::Index,
    value_store::{IdentifierId, StringLiteralId},
};
use smallvec::SmallVec;

use super::{
    dialect::reg::DialectId,
    flags::OpFlags,
    ids::{AttrId, BlockId, FuncId, OpId, RegionId, TypeId, ValueId},
    loc::{LocId, TokenSpanIndex},
    operands::Operand,
    types::TypeSig,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Op {
    pub name: StringLiteralId,
    pub name_span: TokenSpanIndex,

    // which dialect this op belongs to. if it's invalid then either builtin or unresolved.
    pub dialect: DialectId,
    pub operands: Vec<Operand>,
    pub results: Vec<(ValueId, TokenSpanIndex)>,
    pub regions: Vec<RegionId>,
    pub attrs: AttrId,
    pub ty_sig: Option<TypeSig>,
    /// (input_spans, output_spans) they are tied to the lengths of inputs and outputs
    pub ty_sig_span: (Vec<TokenSpanIndex>, Vec<TokenSpanIndex>),
    pub loc: LocId,
    pub parent: BlockId,

    /// Intrusive sibling links within paren's op list.
    /// Order lives here not in `Vec` for O(1) splices or erase for
    /// ther rewriter.
    pub prev: OpId,
    pub next: OpId,

    pub detail: OpDetail,

    pub flags: OpFlags,
}

impl Op {
    pub fn new(name: StringLiteralId) -> Self {
        Self {
            name,
            name_span: TokenSpanIndex::INVALID,
            dialect: DialectId::INVALID,
            operands: Default::default(),
            results: Default::default(),
            regions: Default::default(),
            attrs: AttrId::INVALID,
            ty_sig: None,
            ty_sig_span: (vec![], vec![]),
            loc: LocId::INVALID,
            parent: BlockId::INVALID,
            prev: OpId::INVALID,
            next: OpId::INVALID,
            detail: OpDetail::None,
            flags: OpFlags::empty(),
        }
    }

    pub fn has_side_effects(&self) -> bool {
        self.flags.has_side_effects()
    }
}

/// Typed, dense detail for ops that requires or caries more than generic shape
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OpDetail {
    #[default]
    None,
    Module(IdentifierId),
    Func(FuncId),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RegionKind {
    /// Standard SSA CFG: values must dominate uses. Default.
    #[default]
    SsaCfg,
    /// Graph region: no dominance requirement.
    Graph,
    /// Callable region: first-class function body.
    Callable,
    /// The body of an `asm.block`: physical-register machine instructions, not SSA.
    ///
    /// Policy (carried over from the old verifier, to be ported with the passes): no
    /// terminators required, no dominance, no forward uses, no block arguments, labels and
    /// symbols local to the body, and no SSA values: they enter only through `ins(...)`.
    Asm,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Region {
    /// Blocks contained inside this region in order.
    pub blocks: SmallVec<[BlockId; 2]>,
    pub kind: RegionKind,
    pub parent: OpId,
    pub params: Vec<Param>,
    pub ret: SmallVec<[TypeId; 1]>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Block {
    pub label: IdentifierId,
    pub label_span: TokenSpanIndex,
    pub args: SmallVec<[ValueId; 1]>,

    /// Head/tail of the intrusive op list
    pub head: OpId,
    pub tail: OpId,

    /// The blocks from which can reach to this blocks.
    pub preds: Vec<BlockId>,
    pub attrs: AttrId,
    pub parent: RegionId,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Param {
    pub value: ValueId,
    pub value_span: TokenSpanIndex,
    pub ty: TypeId,
    pub ty_span: TokenSpanIndex,
    pub attrs: AttrId,
}
