use std::sync::Arc;

use cst::Cst;
use dark_lang_common::lexer::token_buffer::TokenDiagnosticConverter;
use dark_lang_diagnostics::{consumer::Consumer, emitter::Emitter};
use state::Parser;

use crate::lexer::lex::TokenizedBuffer;

pub mod cst;
pub mod ir;
pub mod op;
pub mod op_registry;
pub mod ops;
pub mod state;
pub mod utils;

pub fn parse<'a>(buf: &'a TokenizedBuffer<'a>, consumer: Arc<dyn Consumer>) -> Cst {
    let converter = TokenDiagnosticConverter::new(buf);
    let emitter = Emitter::new(&consumer, &converter);
    Parser::new(buf).parse(&emitter)
}
