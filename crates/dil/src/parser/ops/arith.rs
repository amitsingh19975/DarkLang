use dark_lang_diagnostics::span::Span;

use crate::{
    parser::op::{IrDialect, MatchRule, OpFlags},
    register_dialect,
};

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ArithDialect;

impl IrDialect for ArithDialect {
    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("arith.")]
    }

    fn flags(&self, _name: &str) -> crate::parser::op::OpFlags {
        OpFlags::PURE
    }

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

    fn name(&self) -> &'static str {
        "arith"
    }
}

register_dialect!(ArithDialect);
