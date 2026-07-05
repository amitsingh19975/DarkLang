use std::sync::Arc;

use cst::Cst;
use dark_lang_common::lexer::token_buffer::TokenDiagnosticConverter;
use dark_lang_diagnostics::{consumer::Consumer, emitter::Emitter};
use ir::{context::Context, module::IrModule};
use ir_converter::IrConverter;
use state::Parser;

use crate::lexer::lex::TokenizedBuffer;

pub mod cst;
pub mod ir;
pub mod ir_converter;
pub mod ir_op_conv;
pub mod op;
pub mod ops;
pub mod pass;
pub mod passes;
pub mod rewrite;
pub mod state;
pub mod utils;

pub struct ParseResult {
    pub cst: Cst,
    pub module: Option<IrModule>,
    pub buf: Option<TokenizedBuffer>,
}

pub fn parse(
    context: Arc<Context>,
    buf: TokenizedBuffer,
    consumer: Arc<dyn Consumer>,
) -> ParseResult {
    let (cst, reg, has_error) = {
        let converter = TokenDiagnosticConverter::new(&buf);
        let emitter = Emitter::new(&consumer, &converter);
        Parser::new(context.clone(), &buf).parse(&emitter)
    };

    if has_error {
        return ParseResult {
            cst,
            module: None,
            buf: Some(buf),
        };
    }

    let converter = IrConverter::convert(context, &cst, reg, buf, &consumer);

    ParseResult {
        cst,
        module: Some(converter),
        buf: None,
    }
}
