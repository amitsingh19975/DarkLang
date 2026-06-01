use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::emitter::Emitter;

use crate::{
    lexer::tokens::IrTokenKind,
    parser::{
        cst::NodeKind,
        op::{IrCstParser, ParseContext},
        state::{Parser, State},
    },
};

use super::MemrefDialect;

impl IrCstParser for MemrefDialect {
    fn parse(&self, p: &mut Parser, ctx: ParseContext, e: &Emitter<'_, TokenIndex>) -> bool {
        match ctx {
            ParseContext::BlockOp => {
                let name = p.op_name().to_owned();
                p.parse_generic_op(&name, e);
                true
            }
            // `!mem.ref<elem_type, dim, ...>` — parser sits at "mem" on entry.
            ParseContext::TypeInner => self.parse_mem_ref_type(p, e),
            _ => false,
        }
    }
}

impl MemrefDialect {
    /// Parse `!memref<elem_type, dim, ...>` in a type position.
    ///
    /// Parser is positioned at the "memref" identifier token on entry.
    fn parse_mem_ref_type(&self, p: &mut Parser, e: &Emitter<'_, TokenIndex>) -> bool {
        // Consume "memref"
        p.advance();

        p.set_kind(NodeKind::MemrefType);

        if !p.expect(IrTokenKind::LParen, e) {
            p.mark_error();
            p.close_and_add_child();
            return false;
        }

        // Element type + dim list handled by existing state machine continuations.
        p.push_then(State::Type, State::MemrefTypeDims);
        true
    }
}
