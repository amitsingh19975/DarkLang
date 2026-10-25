use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::emitter::Emitter;

use crate::{
    lexer::tokens::IrTokenKind,
    old_parser::{
        cst::NodeKind,
        op::{IrCstParser, IrDialect, ParseContext},
        state::{Parser, State},
    },
};

use super::{FuncDialect, FuncOp};

impl IrCstParser for FuncDialect {
    fn parse(&self, p: &mut Parser, ctx: ParseContext, e: &Emitter<'_, TokenIndex>) -> bool {
        match ctx {
            // func.def @name(...) -> !T { ^entry: ... }
            // Tokens "func", ".", "def" already consumed by handle_module.
            ParseContext::ModuleItem => {
                let name = p.op_name().to_owned();
                p.open_node(NodeKind::FuncDef);
                p.set_node_dialect(&name, self.name(), self.flags(&name));
                if !p.eat_func_name(e) {
                    p.error_and_recover(State::RecoverToModule);
                    return false;
                }
                // ParamList/ParamListNext push FuncDefAfterParams when done
                p.push(State::ParamList);
                true
            }

            ParseContext::Op => {
                let name = p.op_name().to_owned();
                match FuncOp::parse(&name) {
                    // func.call accepts every arg form (no ambiguity: callee is
                    // `@global`, args are `%ssa`, sig follows `:`):
                    //   func.call @callee(%a, %b) : (!i32, !i32) -> !i32   parens
                    //   func.call @callee, %a, %b : (!i32, !i32) -> !i32   comma
                    //   func.call @callee %a, %b  : (!i32, !i32) -> !i32   bare
                    //   func.call @callee : () -> !i32                     no args
                    Some(FuncOp::Call) => {
                        p.eat_global_ref(e); // @callee
                        if p.at(IrTokenKind::LParen) {
                            p.advance(); // (
                            while !p.at(IrTokenKind::RParen) && !p.at_eof() {
                                p.eat_value_id(e);
                                if !p.eat(IrTokenKind::Comma) {
                                    break;
                                }
                            }
                            p.expect(IrTokenKind::RParen, e);
                        } else {
                            // Bare / comma form: optional leading comma, then a
                            // space- or comma-separated `%value` list.
                            p.eat(IrTokenKind::Comma); // optional leading `,`
                            while p.at(IrTokenKind::Percentage) {
                                p.eat_value_id(e);
                                if !p.eat(IrTokenKind::Comma) {
                                    break;
                                }
                            }
                        }
                        self.parse_tail(p, true, false, e);
                    }

                    // func.ref @callee : !fn<!i32, !i32>
                    Some(FuncOp::Ref) => {
                        p.eat_global_ref(e); // @callee
                        self.parse_tail(p, true, false, e);
                    }

                    // func.closure (%x: !i32, %y: !i32) -> !i32 { ^entry: ... }
                    Some(FuncOp::Closure) => {
                        p.push(State::ClosureParamList);
                    }

                    // func.graph { ^node1: ... ^node2: ... }
                    // No special params — generic op parser handles the region.
                    Some(FuncOp::Graph) => {
                        p.parse_generic_op(&name, e);
                    }

                    // func.call_indirect %f, %arg, ... : (!fn<...>, ...) -> !ret
                    // Generic operand parser handles comma-separated %values.
                    Some(FuncOp::CallIndirect) | _ => {
                        p.parse_generic_op(&name, e);
                    }
                }
                true
            }

            _ => false,
        }
    }
}
