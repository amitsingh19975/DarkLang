use dark_lang_common::{lexer::token_buffer::TokenIndex, value_store::IdentifierId};

use super::{
    block::{IrOp, IrParam, IrRegion, RegionKind},
    ids::{AttrId, TypeId},
    types::IrTypeParam,
    value::IrValue,
};

/// Symbol visibility on `func.def`, `func.extern`, and `global`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Visibility {
    #[default]
    Public,
    Private,
    Nested,
}

bitflags::bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
    pub struct FuncFlags: u32 {
        const EXTERN     = 1 << 0;
        const GENERIC    = 1 << 1;
        const INLINE     = 1 << 2;
        const NORETURN   = 1 << 3;
        const CONST_EVAL = 1 << 4;  // #const func.def — all calls must be CT
    }
}

#[derive(Debug)]
pub struct IrFunction {
    pub name: IdentifierId,
    pub type_params: Vec<IrTypeParam>,
    pub params: Vec<IrParam>,
    pub ret_ty: Vec<TypeId>,
    pub flags: FuncFlags,
    pub visibility: Visibility,
    pub attrs: AttrId,
    /// First source token of the function definition keyword (`func.def`, `func.extern`, …).
    /// `TokenIndex::INVALID` for synthetic functions (e.g. `<module_body>`).
    pub src_token: TokenIndex,
    /// Source token of the `@name` sigil (the `@` token).
    /// `TokenIndex::INVALID` for unnamed or synthetic functions.
    pub name_token: TokenIndex,
    /// Source token of each return type, parallel to `ret_ty`.
    /// Each entry is the first token of the corresponding type node.
    pub ret_type_tokens: Vec<TokenIndex>,

    /// Top-level function body region.  Each nested callable (e.g. `func.closure`)
    /// owns its blocks inside `IrOp::regions` — there is no shared flat block store.
    /// Forward declarations have an empty `body.blocks`.
    pub body: IrRegion,

    /// All values (SSA defs) in this function — indexed by `ValueId`.
    pub values: Vec<IrValue>,
    /// All ops in this function (all regions, all nesting levels) — indexed by `OpId`.
    pub ops: Vec<IrOp>,
}

impl IrFunction {
    pub fn new_empty(name: IdentifierId, attrs: AttrId) -> Self {
        Self {
            name,
            type_params: Vec::new(),
            params: Vec::new(),
            ret_ty: Vec::new(),
            flags: FuncFlags::empty(),
            visibility: Visibility::default(),
            attrs,
            src_token: TokenIndex::INVALID,
            name_token: TokenIndex::INVALID,
            ret_type_tokens: Vec::new(),
            body: IrRegion { blocks: Vec::new(), kind: RegionKind::SsaCfg, params: Vec::new() },
            values: Vec::new(),
            ops: Vec::new(),
        }
    }
}
