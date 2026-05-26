use dark_lang_common::{lexer::token_buffer::TokenIndex, value_store::{IdentifierId, StringLiteralId}};

use super::{
    ids::{AttrId, BlockId, OpId, TypeId, ValueId},
    loc::IrLoc,
    operand::IrOperand,
    types::{IrTypeParam, IrTypeSig},
};

#[derive(Debug)]
pub struct IrBlock {
    pub label: IdentifierId,
    /// Source token of the `^label` definition (the `^` sigil token).
    /// `TokenIndex::INVALID` for synthetic blocks (e.g. `<entry>`).
    pub label_token: TokenIndex,
    pub args: Vec<ValueId>,
    pub ops: Vec<OpId>,
    /// Predecessor block IDs — region-local indices into the owning `IrRegion::blocks`.
    pub preds: Vec<BlockId>,
    pub attrs: AttrId,
}

#[derive(Debug)]
pub struct IrOp {
    pub block: BlockId,
    pub results: Vec<ValueId>,
    pub op_name: StringLiteralId,
    pub dialect: Option<&'static str>,
    pub operands: Vec<IrOperand>,
    /// Source token of each operand (parallel to `operands`).
    /// `TokenIndex::INVALID` for operands without known source position.
    pub operand_spans: Vec<TokenIndex>,
    pub attrs: AttrId,
    pub type_sig: Option<IrTypeSig>,
    pub regions: Vec<IrRegion>,
    pub loc: Option<IrLoc>,
    /// First source token of the op-name — used by validation passes for diagnostics.
    /// `TokenIndex::INVALID` for synthetic ops with no source position.
    pub src_token: TokenIndex,
    pub is_const: bool,
}

/// Determines how a region's blocks relate to each other.
///
/// | Kind    | Dominance | Multiple blocks | Used by              |
/// |---------|-----------|-----------------|----------------------|
/// | SSACFG  | required  | yes             | func bodies, loops   |
/// | Graph   | none      | yes             | modules, dataflow    |
/// | Callable| required  | yes             | closures, coroutines |
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RegionKind {
    /// Standard SSA CFG — values must dominate uses. Default.
    #[default]
    SsaCfg,
    /// Graph region — no dominance requirement; ops may reference
    /// values defined anywhere within the region. Used for dataflow,
    /// module-level ops, and hardware design dialects.
    Graph,
    /// Callable region — a first-class function body that can be
    /// passed as a value. Implies SSA dominance.
    Callable,
}

#[derive(Debug)]
pub struct IrRegion {
    /// Blocks belonging to this region, in order.  `BlockId` values are
    /// region-local indices into this `Vec` — they do NOT index any flat
    /// function-level block store.
    pub blocks: Vec<IrBlock>,
    pub kind: RegionKind,
    /// For `Callable` regions: the closure / coroutine parameter list.
    /// Empty for `SsaCfg` and `Graph` regions.
    pub params: Vec<IrParam>,
}

#[derive(Debug)]
pub struct IrParam {
    pub value: ValueId,
    pub ty: TypeId,
    pub name: IdentifierId,
    pub is_const: bool,
    /// Source token of the `%name` sigil (the `%` token).
    /// `TokenIndex::INVALID` when the parameter has no source position.
    pub name_token: TokenIndex,
    /// Source token of the type annotation (first token of the type node).
    /// `TokenIndex::INVALID` when no type is written.
    pub ty_token: TokenIndex,
}

#[derive(Debug)]
pub struct IrStructField {
    pub name: IdentifierId,
    pub ty: TypeId,
    pub attrs: AttrId,
    /// Source token of the field name identifier.
    pub name_token: TokenIndex,
    /// Source token of the field type annotation (first token of the type node).
    /// `TokenIndex::INVALID` when no type is written.
    pub ty_token: TokenIndex,
}

#[derive(Debug)]
pub struct IrStructDef {
    pub name: IdentifierId,
    pub type_params: Vec<IrTypeParam>,
    pub fields: Vec<IrStructField>,
    pub attrs: AttrId,
    /// Source token of the struct name (`@name` — the `@` sigil token).
    /// `TokenIndex::INVALID` for anonymous structs.
    pub name_token: TokenIndex,
}
