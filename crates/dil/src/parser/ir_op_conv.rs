use dark_lang_common::{lexer::token_buffer::TokenIndex, value_store::StringLiteralId};
use dark_lang_diagnostics::emitter::Emitter;

use super::{
    cst::{Cst, IrNodeIndex},
    ir::{attr::IrAttrValue, context::Context, ids::TypeId, module::IrModule},
    op::IrDialect,
};

pub trait IrDialectConverter: IrDialect {
    fn convert_module_item(
        &self,
        _node: IrNodeIndex,
        _cst: &Cst,
        _ctx: &Context,
        _module: &mut IrModule,
        _emitter: &Emitter<'_, TokenIndex>,
    ) -> bool {
        false
    }

    fn convert_operand(
        &self,
        kind: StringLiteralId,
        first_token: i32,
        last_token: i32,
        ctx: &Context,
        module: &mut IrModule,
    ) -> u64;

    fn convert_alias_rhs(
        &self,
        kind: StringLiteralId,
        first_token: i32,
        last_token: i32,
        ctx: &Context,
        module: &mut IrModule,
    ) -> u64;

    fn convert_attr_value(
        &self,
        _node: IrNodeIndex,
        _cst: &Cst,
        _ctx: &Context,
        _module: &mut IrModule,
    ) -> Option<IrAttrValue> {
        None
    }

    fn convert_type(
        &self,
        _node: IrNodeIndex,
        _cst: &Cst,
        _ctx: &Context,
        _module: &mut IrModule,
    ) -> Option<TypeId> {
        None
    }
}
