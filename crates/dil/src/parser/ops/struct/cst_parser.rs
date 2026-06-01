use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::emitter::Emitter;

use crate::parser::{
    op::{IrCstParser, ParseContext},
    state::Parser,
};

use super::StructDialect;

impl IrCstParser for StructDialect {
    fn parse(&self, p: &mut Parser, ctx: ParseContext, e: &Emitter<'_, TokenIndex>) -> bool {
        match ctx {
            ParseContext::BlockOp => {
                let name = p.op_name().to_owned();
                p.parse_generic_op(&name, e);
                true
            }
            // `!Name(...) = struct.def { ... }` — drive the shared aggregate
            // body parse (kind resolved via `aggregate_kind`).
            ParseContext::TypeAlias => {
                p.parse_aggregate_def();
                true
            }
            _ => false,
        }
    }
}
