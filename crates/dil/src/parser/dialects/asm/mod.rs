//! The `asm` dialect: `asm.block`, inline assembly with an explicit register interface.
//!
//! ```text
//! %sum = asm.block aarch64
//!          ins(x0 = %a, x1 = %b)          // register = SSA value on entry
//!          outs(x0 : i64)                 // result comes from the register on exit
//!          clobbers(x9, memory)           // unioned with what the body is detected to write
//!          volatile
//!        {
//!          adds x0, x0, x1
//!        }
//! ```
//!
//! `clobbers(...)` adds to the inferred set; `clobbers exact(...)` replaces it. Registers may
//! also be left to the allocator: `ins(gp64 $a = %a)` names a virtual register `$a` of class
//! `gp64`, which the body then uses.
//!
//! The body grammar is arch neutral and lives in the core (`cst::asm`); this dialect supplies
//! the architectures (from the ISA blobs in `dark-lang-isa`) and the op around the body.

use crate::parser::{
    cst::{asm::AsmArchs, dialect::IrCstParser},
    ir::{
        context::Context,
        dialect::{dialect::IrDialect, match_rule::MatchRule},
    },
};

pub mod arch;
mod cst_parser;

#[derive(Debug, Default)]
pub struct AsmDialect;

impl IrDialect for AsmDialect {
    fn name(&self) -> &'static str {
        "asm"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("asm.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        &["asm.block"]
    }

    fn init_store(&self, ctx: &Context) {
        arch::register_builtin(&ctx.extension::<AsmArchs>());
    }

    fn as_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }
}
