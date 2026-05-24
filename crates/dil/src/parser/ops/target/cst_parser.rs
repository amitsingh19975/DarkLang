use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::emitter::Emitter;

use crate::parser::{
    op::{IrCstParser, IrDialect, ParseContext},
    state::Parser,
};

use super::{TargetDialect, TargetOp};

impl IrCstParser for TargetDialect {
    fn parse(&self, p: &mut Parser, ctx: ParseContext, e: &Emitter<'_, TokenIndex>) -> bool {
        match ctx {
            ParseContext::BlockOp | ParseContext::ModuleOp => self.parse_block_op(p, e),
            _ => false,
        }
    }
}

impl TargetDialect {
    fn parse_block_op(&self, p: &mut Parser, e: &Emitter<'_, TokenIndex>) -> bool {
        let name = p.op_name().to_owned();
        let name_span = p.op_span();
        let Some(op) = TargetOp::parse(&name) else {
            p.emit_unknown_op(&name, name_span, self.name(), self.valid_ops(), e);
            return false;
        };

        match op {
            // No-argument ops — just an optional attr dict and loc annotation.
            //   target.pointer_width
            //   target.word_size
            //   target.endianness
            //   target.arch
            //   target.os
            //   target.vendor
            //   target.cache_line_size
            //   target.num_cores
            TargetOp::PointerWidth
            | TargetOp::WordSize
            | TargetOp::Endianness
            | TargetOp::Arch
            | TargetOp::Os
            | TargetOp::Vendor
            | TargetOp::CacheLineSize
            | TargetOp::NumCores => {
                self.parse_tail(p, false, false, e);
            }

            // Attr-only op — feature name lives in the attr dict.
            //   target.has_feature #{feature: "avx2"}
            TargetOp::HasFeature => {
                self.parse_tail(p, false, false, e);
            }
        }

        true
    }
}
