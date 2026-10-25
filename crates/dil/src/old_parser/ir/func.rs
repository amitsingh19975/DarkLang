use dark_lang_common::value_store::IdentifierId;

use super::{
    block::IrParam,
    ids::{AttrId, OpId, RegionId, TypeId},
    loc::TokenSpanIndex,
    types::IrTypeParam,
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
        const VARIADIC   = 1 << 5;  // trailing `...` — accepts ≥ params.len() args
    }
}

/// Typed detail for a func-like op (`func.def`, `func.extern`, the
/// `<module_body>` sentinel). Stored densely in `Module::funcs`; the owning op
/// references it via `OpDetail::Func(FuncId)`.
#[derive(Debug)]
pub struct FuncInfo {
    pub name: IdentifierId,
    pub type_params: Vec<IrTypeParam>,
    pub params: Vec<IrParam>,
    pub ret_ty: Vec<TypeId>,
    /// Source span of each return type, parallel to `ret_ty`.
    pub ret_type_tokens: Vec<TokenSpanIndex>,
    pub flags: FuncFlags,
    pub visibility: Visibility,
    pub attrs: AttrId,
    pub src_token: TokenSpanIndex,
    pub name_token: TokenSpanIndex,
    /// The function body region (`RegionId::INVALID` for forward declarations).
    pub body: RegionId,
    /// Back-reference to the defining op.
    pub op: OpId,
    /// Once a `#const` body is lowered to flat register bytecode, the SSA `body`
    /// region is freed and replaced by the `VmFunction` stored at this index in
    /// `Context::vm_funcs` — the dumper then prints the disassembly instead of the
    /// IR ops. `None` while still in SSA form.
    pub vm: Option<crate::old_parser::ir::ids::VmFunctionIndex>,
}

impl FuncInfo {
    pub fn new_empty(name: IdentifierId, attrs: AttrId) -> Self {
        Self {
            name,
            type_params: Vec::new(),
            params: Vec::new(),
            ret_ty: Vec::new(),
            ret_type_tokens: Vec::new(),
            flags: FuncFlags::empty(),
            visibility: Visibility::default(),
            attrs,
            src_token: TokenSpanIndex::INVALID,
            name_token: TokenSpanIndex::INVALID,
            body: RegionId::INVALID,
            op: OpId::INVALID,
            vm: None,
        }
    }
}
