use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::emitter::Emitter;

use crate::{
    lexer::tokens::IrTokenKind,
    parser::{
        op::{IrCstParser, IrDialect, ParseContext},
        state::Parser,
    },
};

use super::{CfgDialect, CfgOp};

impl IrCstParser for CfgDialect {
    fn parse(&self, p: &mut Parser, ctx: ParseContext, e: &Emitter<'_, TokenIndex>) -> bool {
        match ctx {
            ParseContext::BlockOp | ParseContext::ModuleOp => self.parse_block_op(p, e),
            _ => false,
        }
    }
}

impl CfgDialect {
    fn parse_block_op(&self, p: &mut Parser, e: &Emitter<'_, TokenIndex>) -> bool {
        let name = p.op_name().to_owned();
        let name_span = p.op_span();
        let Some(op) = CfgOp::parse(&name) else {
            p.emit_unknown_op(&name, name_span, self.name(), self.valid_ops(), e);
            return false;
        };

        match op {
            // cfg.if %cond : !bool { ^then: ... } { ^else: ... }
            //
            // Operand: %cond  (must be #const)
            // Type sig: : !bool  (condition type)
            // Two regions: taken branch, not-taken branch.
            CfgOp::If => {
                if !p.eat_value_id(e) {
                    return false;
                }
                // `: !bool` type sig
                self.parse_tail(p, true, false, e);
                // First region — taken branch
                self.parse_tail(p, false, true, e);
                // Second region — not-taken branch (optional: else may be absent)
                if p.at(IrTokenKind::LBrace) {
                    self.parse_tail(p, false, true, e);
                }
            }

            // cfg.select %cond, %a, %b : !bool, !T
            //
            // Three operands + type sig.
            CfgOp::Select => {
                if !p.eat_value_id(e) { return false; }
                if !p.expect(IrTokenKind::Comma, e) { return false; }
                if !p.eat_value_id(e) { return false; }
                if !p.expect(IrTokenKind::Comma, e) { return false; }
                if !p.eat_value_id(e) { return false; }
                self.parse_tail(p, true, false, e);
            }

            // cfg.yield [%val : !T]
            //
            // Optional operand + type sig. Zero-operand form for branches
            // that produce no value.
            CfgOp::Yield => {
                if p.at(IrTokenKind::Percentage) {
                    p.eat_value_id(e);
                    self.parse_tail(p, true, false, e);
                } else {
                    self.parse_tail(p, false, false, e);
                }
            }
        }

        true
    }
}
