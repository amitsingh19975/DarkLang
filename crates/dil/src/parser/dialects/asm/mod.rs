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
mod convert;
mod cst_parser;
mod dump;
mod lsp;
pub mod spirv;
mod structure;
mod verify;

#[derive(Debug, Default)]
pub struct AsmDialect;

impl IrDialect for AsmDialect {
    /// An `asm.block` is `llvm.inline_asm` (the JIT's LLVM assembles it; see `passes::asm_to_llvm`).
    fn mlir_convert(
        &self,
        ctx: &Context,
        module: &crate::parser::ir::module::Module,
        op: crate::parser::ir::ids::OpId,
        emit: &mut crate::parser::ir::mlir::MlirEmit,
    ) -> Result<bool, String> {
        if module.get_string(module.op(op).name) != "asm.block" {
            return Ok(false);
        }
        crate::parser::passes::asm_to_llvm::convert(ctx, module, op, emit)
    }

    /// The interpreter compiles the block to a function and calls it (see `vm::asm`).
    fn vm_exec(
        &self,
        frame: &mut crate::vm::VmFrame<'_>,
        op: crate::parser::ir::ids::OpId,
    ) -> Result<Option<crate::vm::Flow>, String> {
        if frame.op_name() != "asm.block" {
            return Ok(None);
        }
        let args = frame.operands(op)?;
        let results = frame.vm.run_asm(frame.ctx, frame.module, op, &args)?;
        for (i, value) in results.into_iter().enumerate() {
            frame.set(op, i, value)?;
        }
        Ok(Some(crate::vm::Flow::Next))
    }

    fn name(&self) -> &'static str {
        "asm"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("asm.")]
    }

    fn valid_ops(&self) -> &'static [&'static str] {
        &[
            "asm.block",
            "asm.inst",
            "asm.label",
            "asm.directive",
            "asm.raw",
        ]
    }

    fn init_store(&self, ctx: &Context) {
        arch::register_builtin(&ctx.extension::<AsmArchs>());
    }

    fn as_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    fn as_converter(&self) -> Option<&dyn crate::parser::convert::dialect::IrConverter> {
        Some(self)
    }

    fn as_symbol_refs(&self) -> Option<&dyn crate::parser::ir::symbols::SymbolRefs> {
        Some(self)
    }

    fn as_verifier(&self) -> Option<&dyn crate::parser::verify::DialectVerify> {
        Some(self)
    }

    fn as_lsp(&self) -> Option<&dyn crate::parser::ir::dialect::lsp::DialectLsp> {
        Some(self)
    }

    fn op_flags(&self, name: &str) -> crate::parser::ir::flags::OpFlags {
        use crate::parser::ir::flags::OpFlags;
        match name {
            // the body may do anything; the interface is explicit
            "asm.block" => OpFlags::MAY_LOAD | OpFlags::MAY_STORE,
            _ => OpFlags::empty(),
        }
    }

    fn dump(
        &self,
        writer: &mut crate::parser::ir::dumper::Writer<'_>,
        ctx: &Context,
        module: &crate::parser::ir::module::Module,
        item: crate::parser::ir::dumper::DumpItem<'_>,
    ) -> Option<std::fmt::Result> {
        dump::dump(writer, ctx, module, item)
    }
}

/// The symbols an instruction or directive names: `bl @callee`, `.quad @table`. They are looked up
/// from the asm body like any reference (its labels are local, but `@names` are not). A bare label
/// (`done`, `1b`) and a symbol inside a memory operand (`[rip + counter]`) are the body's own
/// names and are not reported.
impl crate::parser::ir::symbols::SymbolRefs for AsmDialect {
    fn collect(
        &self,
        module: &crate::parser::ir::module::Module,
        _ctx: &Context,
        op: crate::parser::ir::ids::OpId,
        sink: &mut dyn crate::parser::ir::symbols::RefSink,
    ) {
        use crate::parser::ir::{loc::TokenSpanIndex, operands::AsmOperand};
        let payload = module.op(op).payload;
        if !payload.is_valid() {
            return;
        }
        let name = module.get_string(module.op(op).name);
        if !matches!(name, "asm.inst" | "asm.directive") {
            return;
        }
        let (id, _) = payload.to_u32s();
        let Some(operands) = module.asm_operands.get(id as usize) else {
            return;
        };
        for operand in operands.iter() {
            if let AsmOperand::SymbolRef(path) = operand {
                let ids: smallvec::SmallVec<[_; 2]> = path.iter().map(|(id, _)| *id).collect();
                let at = path
                    .first()
                    .map_or(TokenSpanIndex::INVALID, |(_, span)| *span);
                sink.path(&ids, at);
            }
        }
    }

    fn rewrite(
        &self,
        module: &mut crate::parser::ir::module::Module,
        _ctx: &Context,
        op: crate::parser::ir::ids::OpId,
        rename: &mut dyn FnMut(&[dark_lang_common::value_store::IdentifierId]) -> Option<dark_lang_common::value_store::IdentifierId>,
    ) {
        use crate::parser::ir::{loc::TokenSpanIndex, operands::AsmOperand};
        let payload = module.op(op).payload;
        if !payload.is_valid() || !matches!(module.get_string(module.op(op).name), "asm.inst" | "asm.directive") {
            return;
        }
        let (id, _) = payload.to_u32s();
        let Some(operands) = module.asm_operands.get_mut(id as usize) else {
            return;
        };
        for operand in operands.iter_mut() {
            if let AsmOperand::SymbolRef(path) = operand {
                let ids: smallvec::SmallVec<[_; 2]> = path.iter().map(|(id, _)| *id).collect();
                if let Some(new) = rename(&ids) {
                    *path = smallvec::smallvec![(new, TokenSpanIndex::INVALID)];
                }
            }
        }
    }
}
