use dark_lang_common::{
    index::Index,
    value_store::{IdentifierId, StringLiteralId},
};
use smallvec::SmallVec;
use thin_vec::ThinVec;

use super::{
    dialect::{ids::DialectPayload, op_id::DialectOpId, reg::DialectId},
    flags::OpFlags,
    ids::{AttrId, BlockId, OpId, RegionId, TypeId, ValueId},
    loc::{LocId, TokenSpanIndex},
};

/// An operation. Operand and result types live on the values, so the generic form's
/// `: (A, B) -> C` is derived, not stored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Op {
    pub name: StringLiteralId,
    /// Packed `(dialect_id: u16, op_id: u16)` for O(1) builtin op dispatch (`DialectOpId::CUSTOM` for unknown/custom ops).
    pub op_id: DialectOpId,
    pub name_span: TokenSpanIndex,

    /// The owning dialect; invalid when builtin or unresolved.
    pub dialect: DialectId,
    // thin vectors: a pointer each, and nothing allocated while empty. Most ops have one or two of
    // these and the module has hundreds of thousands of ops.
    pub operands: ThinVec<Use>,
    pub results: ThinVec<(ValueId, TokenSpanIndex)>,
    /// Branch targets, for terminators.
    pub successors: ThinVec<Successor>,
    pub regions: ThinVec<RegionId>,
    /// One dictionary: declared fields and discardable (dotted-key) attributes.
    pub attrs: AttrId,
    pub loc: LocId,
    /// Where each operand is written, for the operands a front end said it for (empty when it
    /// said none): a message about a use points at the variable, not at the whole op.
    pub operand_locs: ThinVec<LocId>,
    pub parent: BlockId,

    /// The symbol this op defines (`func.func @f`, `module @m`); invalid when it defines none.
    pub sym_name: IdentifierId,

    /// Data owned by the dialect that parsed the op's custom syntax. `INVALID` when none.
    pub payload: DialectPayload,

    /// Intrusive sibling links within paren's op list.
    /// Order lives here not in `Vec` for O(1) splices or erase for
    /// ther rewriter.
    pub prev: OpId,
    pub next: OpId,

    pub flags: OpFlags,
}

/// A use of an SSA value by an op, with the source position of the use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Use {
    pub value: ValueId,
    pub span: TokenSpanIndex,
}

/// A branch target: the block and the values passed as its arguments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Successor {
    pub block: BlockId,
    pub args: Vec<Use>,
    pub span: TokenSpanIndex,
}

impl Op {
    pub fn new(name: StringLiteralId) -> Self {
        Self {
            name,
            op_id: DialectOpId::CUSTOM,
            name_span: TokenSpanIndex::INVALID,
            dialect: DialectId::INVALID,
            operands: Default::default(),
            results: Default::default(),
            successors: Default::default(),
            regions: Default::default(),
            attrs: AttrId::INVALID,
            loc: LocId::INVALID,
            operand_locs: ThinVec::new(),
            parent: BlockId::INVALID,
            sym_name: IdentifierId::INVALID,
            payload: DialectPayload::INVALID,
            prev: OpId::INVALID,
            next: OpId::INVALID,
            flags: OpFlags::empty(),
        }
    }

    pub fn has_side_effects(&self) -> bool {
        self.flags.has_side_effects()
    }

    pub fn defines_symbol(&self) -> bool {
        self.sym_name.is_valid()
    }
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
    /// Where the result types of the function whose body this is were written (`-> i64`).
    pub ret_span: TokenSpanIndex,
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
