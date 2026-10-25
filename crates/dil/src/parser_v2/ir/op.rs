use dark_lang_common::value_store::{IdentifierId, StringLiteralId};

use crate::parser::{dialect_reg::DialectId, op_flags::OpFlags};

use super::{
    ids::{AttrId, BlockId, FuncId, OpId, RegionId, TypeId, ValueId},
    loc::{Loc, TokenSpanIndex},
    operand::Operand,
    types::TypeSig,
};

/// A single operation in the arena. Uniform - module, function, global, and
/// leaf ops are all `Op`. Children (regions) and the parent block are stored as
/// arena ids, not owned inline.
#[derive(Debug)]
pub struct Op {
    pub op_name: StringLiteralId,
    pub dialect: DialectId,
    pub operands: Vec<Operand>,

    /// Source span of each operand (parallel to `operands`).
    pub operand_spans: Vec<TokenSpanIndex>,
    pub results: Vec<ValueId>,

    /// Child regions - arena ids into `Module::regions`.
    pub regions: Vec<RegionId>,
    pub attrs: AttrId,
    pub type_sig: Option<TypeSig>,
    /// Source span of the operation's trailing type signature/annotation.
    pub type_sig_token: TokenSpanIndex,
    /// Source spans of individual output types in the parsed annotation.
    pub output_type_tokens: Vec<TokenSpanIndex>,
    pub loc: Option<Loc>,

    /// First source token of the op-name.
    pub src_token: TokenSpanIndex,
    pub op_name_token: TokenSpanIndex,

    /// Owning block (`BlockId::INVALID` for the root module op).
    pub parent: BlockId,

    /// Intrusive sibling links within `parent`'s op list (`INVALID` at the
    /// ends). Order lives here, not in a `Vec` - O(1) splice/erase for the
    /// rewriter. Walk via `Module::block_ops`.
    pub prev: OpId,
    pub next: OpId,

    /// Op-kind detail - typed metadata for func-like ops.
    pub detail: OpDetail,

    /// Symbol name for `IS_SYMBOL` ops (`@name`), read uniformly by the symbol
    /// resolution pass. `IdentifierId::INVALID` for non-symbol ops.
    pub sym_name: IdentifierId,

    /// Structural / semantic flags (terminator, isolated-from-above, …).
    pub flags: OpFlags,
}

impl Op {
    pub fn new(op_name: StringLiteralId) -> Self {
        Self {
            op_name,
            dialect: DialectId::INVALID,
            operands: Vec::new(),
            operand_spans: Vec::new(),
            results: Vec::new(),
            regions: Vec::new(),
            attrs: AttrId::INVALID,
            type_sig: None,
            type_sig_token: TokenSpanIndex::INVALID,
            output_type_tokens: Vec::new(),
            loc: None,
            src_token: TokenSpanIndex::INVALID,
            op_name_token: TokenSpanIndex::INVALID,
            parent: BlockId::INVALID,
            prev: OpId::INVALID,
            next: OpId::INVALID,
            detail: OpDetail::None,
            sym_name: IdentifierId::INVALID,
            flags: OpFlags::empty(),
        }
    }

    pub fn has_side_effects(&self) -> bool {
        self.flags.has_side_effects()
    }
}

/// Typed, dense detail for ops that carry more than the generic shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OpDetail {
    #[default]
    None,

    /// Func-like op (`func.def`, `<module_body>`): index into
    /// `Module::funcs`.
    Func(FuncId),
    // Reserved for the integer opcode of a future `vm.*` operation.
    // Vm(crate::old_parser::ops::vm::VmOp),
}

/// Determines how a region's blocks relate to each other.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RegionKind {
    /// Standard SSA CFG - values must dominate uses. Default.
    #[default]
    SsaCfg,
    /// Graph region - no dominance requirement.
    Graph,
    /// Callable region - first-class function body.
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
    pub params: Vec<Param>,
    /// For `Callable` regions: the declared return types (`-> !Ret`). Combined
    /// with `params` this is the region's function signature - the basis for the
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
    /// through `Op::prev`/`Op::next`; iterate via `Module::block_ops`.
    pub first: OpId,
    pub last: OpId,
    /// Predecessor block ids - region-local indices into the owning region.
    pub preds: Vec<BlockId>,
    pub attrs: AttrId,
    /// Owning region.
    pub parent: RegionId,
}

#[derive(Debug, Clone)]
pub struct Param {
    pub value: ValueId,
    pub ty: TypeId,
    pub name: IdentifierId,
    /// Per-parameter attributes (`%a: !i32 #{ noalias }`); `AttrId::INVALID` if
    /// none.
    pub attrs: AttrId,
    /// Source span of the `%name`.
    pub name_token: TokenSpanIndex,
    /// Source span of the type annotation.
    pub ty_token: TokenSpanIndex,
}
