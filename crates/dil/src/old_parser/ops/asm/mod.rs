//! The `asm` dialect — arch-agnostic inline-assembly blocks.
//!
//! `asm.block` wraps a body of target machine instructions as one opaque op with
//! a register interface, so the surrounding SSA IR + register allocator treat it
//! as a black box with known effects:
//!
//! ```text
//! %out = asm.block(%a, %b) #{
//!     arch     = "aarch64",
//!     in       = [x0, x1],     // SSA operand i is bound to this reg on entry
//!     out      = [x0],         // result j comes from this reg on exit
//!     clobbers = [x9, nzcv]    // user-declared; UNIONed with detected clobbers
//! } {
//!     add x0, x0, x1           // bare mnemonic — arch known from the block
//! } : (!i64, !i64) -> !i64
//! ```
//!
//! The body region is [`RegionKind::Asm`] — physical-register machine code, not
//! SSA, so verify skips dominance there. Bare mnemonics inside dispatch to the
//! `arch` dialect via `ParseContext::AsmBody(arch)`; ops are stored canonical
//! (`arm64.add`) and displayed bare (`add`). A later pass encodes the body to
//! bytes and computes the clobber set (LLVM-MC implicit defs/uses ∪ the `clobbers`
//! attr) for the register allocator.

use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::emitter::Emitter;
use dark_lang_diagnostics::errors::diganostic_error::{
    AsmBindingArity, AsmBlockArgs, InvalidRegisterName,
};
use dark_lang_features::cpu::CpuArch;

use crate::old_parser::ir::{
    attr::{IrAttrKey, IrAttrValue},
    block::Op,
    context::Context,
    ids::OpId,
    module::IrModule,
    operand::IrOperand,
};
use crate::old_parser::op::{IrCstParser, IrDialect, MatchRule, OpFlags, ParseContext};
use crate::old_parser::ops::arm64;
use crate::old_parser::state::Parser;

/// Physical registers an `asm.block`'s body writes — the set the register
/// allocator must keep free across the block. For each `arm64.*` body op:
///   * its first `max_defs` register operands (explicit destinations), plus
///   * its implicit-def registers (e.g. `NZCV` for `adds`, `LR` for `bl`).
///
/// Detected clobbers (from the body) UNIONed with the user-declared `clobbers`
/// attr. `arm64.inst` (raw word, opaque) is conservatively skipped for now — its
/// effects aren't decodable without the operands.
pub fn block_clobbers(module: &IrModule, ctx: &Context, asm_block: OpId) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    fn push(out: &mut Vec<String>, r: String) {
        if !out.contains(&r) {
            out.push(r);
        }
    }

    // Detected: explicit destinations + implicit defs of each body op.
    let region_ids: Vec<_> = module.op(asm_block).regions.clone();
    for rid in region_ids {
        let block_ids: Vec<_> = module.region(rid).blocks.clone();
        for bid in block_ids {
            let ops: Vec<OpId> = module.block_ops(bid).collect();
            for oid in ops {
                let op = module.op(oid);
                let name = module.get_string(op.op_name);
                // Body ops are bare mnemonics (`adds`); tolerate a leading
                // `arm64.` for programmatically-created ops.
                let suffix = name.strip_prefix("arm64.").unwrap_or(name);
                let defs = arm64::max_defs(suffix);
                for operand in op.operands.iter().take(defs) {
                    if let IrOperand::PhysReg(reg) = operand {
                        push(&mut out, module.get_ident(*reg).to_string());
                    }
                }
                for r in arm64::implicit_clobbers(suffix) {
                    push(&mut out, r.to_string());
                }
            }
        }
    }

    // User-declared: `#{ clobbers = [x9, nzcv] }` — a list of register idents.
    let attrs = module.op(asm_block).attrs;
    let key = module.intern_ident("clobbers");
    if let Some(dict) = ctx.get_attr(attrs) {
        for (k, v) in dict.iter() {
            if let IrAttrKey::Ident(id, _) = k {
                if *id == key {
                    // A single value (`clobbers = x9`) is a one-element list.
                    let items: &[IrAttrValue] = match v {
                        IrAttrValue::List(items, _) => items,
                        single => std::slice::from_ref(single),
                    };
                    for item in items {
                        if let IrAttrValue::Id(name, _) = item {
                            push(&mut out, module.get_ident(*name).to_string());
                        }
                    }
                }
            }
        }
    }

    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AsmOp {
    /// `asm.block(operands) #{arch, in, out, clobbers} { <instrs> }` — an inline
    /// machine-code region with an explicit register interface.
    Block,
}

impl AsmOp {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        match s {
            "asm.block" => Some(Self::Block),
            _ => None,
        }
    }

    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Block => "asm.block",
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct AsmDialect;

impl IrDialect for AsmDialect {
    fn name(&self) -> &'static str {
        "asm"
    }

    fn match_rules(&self) -> &'static [MatchRule] {
        &[MatchRule::Prefix("asm.")]
    }

    fn flags(&self, name: &str) -> OpFlags {
        match AsmOp::parse(name) {
            // The body is an opaque region; conservatively side-effecting (may
            // load/store/clobber) so DCE never removes it and scheduling treats
            // it as a barrier.
            Some(AsmOp::Block) => {
                OpFlags::HAS_REGION
                    | OpFlags::HAS_ASM_REGION
                    | OpFlags::MAY_LOAD
                    | OpFlags::MAY_STORE
            }
            None => OpFlags::empty(),
        }
    }

    fn get_cst_parser(&self) -> Option<&dyn IrCstParser> {
        Some(self)
    }

    /// Validate the register names in `in` / `out` / `clobbers` against the
    /// block's `arch`. Emits E050 (with a marker on the bad register) for any
    /// name that isn't a valid register of that arch.
    ///
    /// (Memory operands `[Rn, #x]` and other GCC-style constraints are not yet
    /// validated — only plain register names; those forms are passed through.)
    fn verify_op(
        &self,
        op: &Op,
        module: &IrModule,
        ctx: &Context,
        emitter: &Emitter<'_, TokenIndex>,
        errors: &mut usize,
    ) {
        let Some(dict) = ctx.get_attr(op.attrs) else {
            return;
        };

        // Arch (`arch = "aarch64"`); only arm64 has register validation today.
        let arch_key = module.intern_ident("arch");
        let arch_str = dict.iter().find_map(|(k, v)| match (k, v) {
            (IrAttrKey::Ident(id, _), IrAttrValue::Str(sid, _)) if *id == arch_key => {
                Some(module.get_string(*sid))
            }
            _ => None,
        });
        let Some(arch_str) = arch_str else {
            return;
        };
        if CpuArch::from_str(arch_str) != Some(CpuArch::AArch64) {
            return;
        }
        let mc = arm64::mc();

        let check = |val: &IrAttrValue, errors: &mut usize| {
            // Accept both a list (`[x0, x1]`) and a single value (`x0`).
            let items: &[IrAttrValue] = match val {
                IrAttrValue::List(items, _) => items,
                single => std::slice::from_ref(single),
            };
            for item in items {
                if let IrAttrValue::Id(name, span) = item {
                    let reg = module.get_ident(*name);
                    // GCC inline-asm special clobbers — not registers.
                    //   `memory` → memory barrier; `cc` → condition flags.
                    if reg.eq_ignore_ascii_case("memory") || reg.eq_ignore_ascii_case("cc") {
                        continue;
                    }
                    if !mc.is_valid_reg(reg) {
                        *errors += 1;
                        let s = module.get_token_span(*span);
                        emitter
                            .error(s.start_index(), InvalidRegisterName::message(reg, arch_str))
                            .code(InvalidRegisterName::CODE)
                            .set_primary_marker_len(reg.chars().count())
                            .emit()
                            .ok();
                    }
                }
            }
        };

        for key_name in ["in", "out", "clobbers"] {
            let key = module.intern_ident(key_name);
            for (k, v) in dict.iter() {
                if let IrAttrKey::Ident(id, _) = k {
                    if *id == key {
                        check(v, errors);
                    }
                }
            }
        }

        // Arity: `in` must match the op's SSA operands; `out` must match its
        // results. Each `in`/`out` register binds one operand/result.
        let list_len_span = |key_name: &str| -> Option<(usize, _)> {
            let key = module.intern_ident(key_name);
            dict.iter().find_map(|(k, v)| match (k, v) {
                (IrAttrKey::Ident(id, _), IrAttrValue::List(items, span)) if *id == key => {
                    Some((items.len(), *span))
                }
                // A single value (e.g. `out = x0`) is a one-element binding.
                (IrAttrKey::Ident(id, _), IrAttrValue::Id(_, span)) if *id == key => {
                    Some((1, *span))
                }
                _ => None,
            })
        };

        let operand_count = op
            .operands
            .iter()
            .filter(|o| matches!(o, IrOperand::Ssa(_)))
            .count();
        if let Some((listed, span)) = list_len_span("in") {
            if listed != operand_count {
                *errors += 1;
                let s = module.get_token_span(span);
                emitter
                    .error(
                        s.start_index(),
                        AsmBindingArity::message("in", listed, operand_count, "operand(s)"),
                    )
                    .code(AsmBindingArity::CODE)
                    .emit()
                    .ok();
            }
        }
        if let Some((listed, span)) = list_len_span("out") {
            if listed != op.results.len() {
                *errors += 1;
                let s = module.get_token_span(span);
                emitter
                    .error(
                        s.start_index(),
                        AsmBindingArity::message("out", listed, op.results.len(), "result(s)"),
                    )
                    .code(AsmBindingArity::CODE)
                    .emit()
                    .ok();
            }
        }

        // Asm body blocks are physical-register machine code — they have no SSA
        // inputs, so block arguments (`^body(%x: !i64):`) are meaningless. Values
        // enter only through the `in` register interface.
        for rid in op.regions.iter() {
            for bid in module.region(*rid).blocks.iter() {
                let block = module.block(*bid);
                if !block.args.is_empty() {
                    *errors += 1;
                    let label = module.get_ident(block.label).to_string();
                    let s = module.get_token_span(block.label_token);
                    emitter
                        .error(s.start_index(), AsmBlockArgs::message(&label))
                        .code(AsmBlockArgs::CODE)
                        .emit()
                        .ok();
                }
            }
        }
    }
}

impl IrCstParser for AsmDialect {
    fn parse(&self, p: &mut Parser, ctx: ParseContext, e: &Emitter<'_, TokenIndex>) -> bool {
        // Generic op form handles `asm.block(ops) #{attrs} { region }`. The body
        // region becomes `RegionKind::Asm` (via HAS_ASM_REGION). Body mnemonics
        // are written `arm64.*` for now; bare-mnemonic dispatch lands with the
        // `AsmBody` context threading.
        match ctx {
            ParseContext::Op => {
                let name = p.op_name().to_owned();
                p.parse_generic_op(&name, e);
                true
            }
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::compile;

    #[test]
    fn detects_dest_clobber() {
        let r = compile(
            r#"
            func.def @f(%a : !i64, %b : !i64) -> !i64 {
            ^entry:
                %r = asm.block %a, %b #{ arch = "aarch64" } : (!i64, !i64) -> !i64 {
                    ^body:
                        arm64.add x0, x0, x1 : !i64
                }
                ctrl.ret %r : !i64
            }
            "#,
        )
        .expect("parse ok");
        let blk = r
            .module
            .ops
            .iter()
            .find(|(_, o)| r.module.get_string(o.op_name) == "asm.block")
            .map(|(id, _)| id)
            .expect("asm.block present");
        let clobbers = block_clobbers(&r.module, &r.ctx, blk);
        assert!(clobbers.contains(&"x0".to_string()), "got {clobbers:?}");
    }

    #[test]
    fn bare_mnemonics_in_body() {
        // Body written with BARE mnemonics (`adds`, no `arm64.` prefix); the
        // AsmBody dialect scope dispatches them to arm64, stored bare.
        let r = compile(
            r#"
            func.def @f(%a : !i64, %b : !i64) -> !i64 {
            ^entry:
                %r = asm.block %a, %b #{ arch = "aarch64" } : (!i64, !i64) -> !i64 {
                    ^body:
                        adds x0, x0, x1
                        eor x9, x9, x9
                }
                ctrl.ret %r : !i64
            }
            "#,
        )
        .expect("parse ok");
        // Body ops are stored BARE (`adds`/`eor`) with dialect `arm64`.
        let has = |n: &str| {
            r.module
                .ops
                .iter()
                .any(|(_, o)| r.module.get_string(o.op_name) == n)
        };
        assert!(has("adds"), "bare `adds` stored bare");
        assert!(has("eor"), "bare `eor` stored bare");

        let blk = r
            .module
            .ops
            .iter()
            .find(|(_, o)| r.module.get_string(o.op_name) == "asm.block")
            .map(|(id, _)| id)
            .unwrap();
        let cl = block_clobbers(&r.module, &r.ctx, blk);
        // x0 + NZCV (adds) + x9 (eor).
        assert!(cl.contains(&"x0".to_string()), "got {cl:?}");
        assert!(cl.contains(&"x9".to_string()), "got {cl:?}");
        assert!(cl.contains(&"NZCV".to_string()), "got {cl:?}");
    }
}
