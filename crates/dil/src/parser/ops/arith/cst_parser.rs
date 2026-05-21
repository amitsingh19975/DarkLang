use dark_lang_diagnostics::span::Span;

use crate::parser::op::IrCstParser;

use super::ArithDialect;

impl IrCstParser for ArithDialect {
    fn parse_op(
        &self,
        p: &mut crate::parser::state::Parser,
        name: &str,
        _name_span: Span,
        e: &dark_lang_diagnostics::emitter::Emitter<
            '_,
            dark_lang_common::lexer::token_buffer::TokenIndex,
        >,
    ) -> bool {
        p.parse_generic_op(name, e);
        true
    }
}
