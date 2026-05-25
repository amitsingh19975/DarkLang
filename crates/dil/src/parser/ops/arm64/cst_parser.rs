use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::{Color, Style, annotated_string::AnnotatedString, emitter::Emitter};

use crate::{
    lexer::tokens::IrTokenKind,
    parser::{
        cst::NodeKind,
        op::{IrCstParser, IrDialect, ParseContext},
        state::Parser,
    },
};

use dark_lang_diagnostics::errors::diganostic_error::{
    ExpectedToken, InvalidRegisterName, OperandTypeMismatch, UnexpectedOperandCount,
};

use crate::isa::mc::McOperandInfo;

use super::{Arm64Dialect, Arm64Op, mc};

//  MARK: Operand kind

/// What kind of value was written at an arch-op operand position.
///
/// Tracked during parsing so `validate_operand_types` can cross-check against
/// the backend operand descriptors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArchOpKind {
    /// Physical register (`x0`, `w1`, `sp`, …).
    Reg,
    /// Literal immediate (`42`, `-3`, `#1`, …).
    Imm,
    /// SSA value (`%val`) — deferred to passes; skip type check.
    Ssa,
    /// Memory address (`[Rn]`, `[Rn, #imm]`, …) — structurally validated separately.
    Mem,
}

//  MARK: IrCstParser impl

impl IrCstParser for Arm64Dialect {
    fn parse(&self, p: &mut Parser, ctx: ParseContext, e: &Emitter<'_, TokenIndex>) -> bool {
        match ctx {
            ParseContext::BlockOp | ParseContext::ModuleOp => self.parse_block_op(p, e),
            _ => false,
        }
    }
}

//  MARK: Top-level dispatch

impl Arm64Dialect {
    fn parse_block_op(&self, p: &mut Parser, e: &Emitter<'_, TokenIndex>) -> bool {
        let name = p.op_name().to_owned();
        let name_span = p.op_span();

        let Some(op) = Arm64Op::parse(&name, mc()) else {
            p.emit_unknown_op(&name, name_span, self.name(), self.valid_ops(), e);
            return false;
        };

        match op {
            // arm64.from_ir x0 = %a : !type
            Arm64Op::FromIr => {
                if !self.parse_phys_reg(p, e) {
                    return false;
                }
                if !p.expect(IrTokenKind::Eq, e) {
                    return false;
                }
                if !p.eat_value_id(e) {
                    return false;
                }
                self.parse_tail(p, true, false, e);
            }

            // arm64.to_ir x0 : !type
            Arm64Op::ToIr => {
                if !self.parse_phys_reg(p, e) {
                    return false;
                }
                self.parse_tail(p, true, false, e);
            }

            // arm64.<mnemonic>  op0 [, op1 ...]  [: !type]
            Arm64Op::Arch => {
                let mnemonic = name.strip_prefix("arm64.").unwrap_or(&name).to_owned();

                // Zero-operand (e.g. `arm64.ret`).
                if !self.at_arch_operand(p) {
                    self.validate_operand_count(&mnemonic, 0, p, e);
                    self.parse_tail(p, true, false, e);
                    return true;
                }

                let mut llvm_count = 0usize;
                // (source_pos, llvm_start_index, kind) — one entry per parsed operand.
                let mut op_kinds: Vec<(TokenIndex, usize, ArchOpKind)> = Vec::new();

                let pos = p.pos();
                let (ok, n, kind) = self.parse_arch_operand(p, e);
                if !ok {
                    return false;
                }
                op_kinds.push((pos, llvm_count, kind));
                llvm_count += n;

                while p.at(IrTokenKind::Comma) {
                    p.expect(IrTokenKind::Comma, e);
                    let pos = p.pos();
                    let (ok, n, kind) = self.parse_arch_operand(p, e);
                    if !ok {
                        return false;
                    }
                    op_kinds.push((pos, llvm_count, kind));
                    llvm_count += n;
                }

                self.validate_operand_count(&mnemonic, llvm_count, p, e);
                self.validate_operand_types(&mnemonic, &op_kinds, p, e);
                self.parse_tail(p, true, false, e);
            }
        }

        true
    }
}

//  MARK: Helpers

impl Arm64Dialect {
    /// True if the current token starts an arch operand.
    ///
    /// Accepts: register identifier, `#`, `[` (memory addr), `%` (SSA value),
    /// or a raw literal (integer, float, or unary minus).
    fn at_arch_operand(&self, p: &Parser) -> bool {
        matches!(
            p.peek(),
            IrTokenKind::Identifier
                | IrTokenKind::Hash
                | IrTokenKind::LBracket
                | IrTokenKind::Percentage
                | IrTokenKind::IntLiteral
                | IrTokenKind::FloatLiteral
                | IrTokenKind::Minus
        )
    }

    /// Parse a single arch-op operand.
    ///
    /// Returns `(success, operand_count, kind)`.  Memory address operands
    /// decompose into 2+ logical operands (base + offset) so the arity check
    /// matches the backend's operand layout.  `kind` is used by
    /// `validate_operand_types` to cross-check against backend descriptors.
    fn parse_arch_operand(
        &self,
        p: &mut Parser,
        e: &Emitter<'_, TokenIndex>,
    ) -> (bool, usize, ArchOpKind) {
        match p.peek() {
            IrTokenKind::LBracket => {
                let n = self.parse_mem_addr(p, e);
                (n > 0, n, ArchOpKind::Mem)
            }
            IrTokenKind::Hash => {
                // ARM assembly `#` prefix — eat and ignore, then parse literal.
                p.eat(IrTokenKind::Hash);
                if !p.eat_literal(e) {
                    return (false, 0, ArchOpKind::Imm);
                }
                (true, 1, ArchOpKind::Imm)
            }
            IrTokenKind::IntLiteral | IrTokenKind::FloatLiteral | IrTokenKind::Minus => {
                // Raw literal (no `#` prefix) — preferred IR form.
                if !p.eat_literal(e) {
                    return (false, 0, ArchOpKind::Imm);
                }
                (true, 1, ArchOpKind::Imm)
            }
            IrTokenKind::Percentage => {
                // SSA value — passes validate; skip operand-type check.
                let pos = p.pos();
                if !p.eat_value_id(e) {
                    let got = p.peek_text().to_string();
                    p.mark_error();
                    e.error(
                        pos,
                        ExpectedToken::message("an SSA identifier after `%`", &got),
                    )
                    .code(ExpectedToken::CODE)
                    .emit()
                    .ok();
                    return (false, 0, ArchOpKind::Ssa);
                }
                (true, 1, ArchOpKind::Ssa)
            }
            _ => {
                // Non-identifier tokens (string literals, brackets, …) can never
                // be a register, immediate, or SSA value — emit a clear message
                // before `eat_reg_name` fires its narrower "expected a register
                // name" error.
                if !p.at(IrTokenKind::Identifier) {
                    let got = p.peek_text().to_string();
                    e.error(
                        p.pos(),
                        ExpectedToken::message(
                            "a register, immediate, or SSA value (`%name`)",
                            &got,
                        ),
                    )
                    .code(ExpectedToken::CODE)
                    .emit()
                    .ok();
                    p.mark_error();
                    return (false, 0, ArchOpKind::Reg);
                }
                if !self.parse_phys_reg(p, e) {
                    return (false, 0, ArchOpKind::Reg);
                }
                (true, 1, ArchOpKind::Reg)
            }
        }
    }

    /// Parse a memory address operand:
    ///
    /// ```text
    /// [Rn]                   → base only
    /// [Rn, #imm]             → immediate offset
    /// [Rn, Rm]               → register offset
    /// [Rn, Rm, LSL #n]       → shifted register offset
    /// [Rn + %val]            → SSA value offset (IR form)
    /// [Rn, #imm]!            → pre-index writeback
    /// ```
    ///
    /// Returns the number of logical operands consumed (0 on error):
    ///   - `[Rn]`              → 2  (base + implicit 0)
    ///   - `[Rn, #imm]`        → 2  (base + imm)
    ///   - `[Rn, Rm]`          → 2  (base + reg)
    ///   - `[Rn, Rm, LSL #n]`  → 3  (base + reg + shift)
    ///   - `[Rn + %val]`       → 2  (base + SSA offset)
    fn parse_mem_addr(&self, p: &mut Parser, e: &Emitter<'_, TokenIndex>) -> usize {
        p.open_node(NodeKind::AsmMemAddr);

        // `[`
        if !p.expect(IrTokenKind::LBracket, e) {
            p.mark_error();
            p.close_and_add_child();
            return 0;
        }

        // Base register.
        if !self.parse_phys_reg(p, e) {
            p.mark_error();
            p.close_and_add_child();
            return 0;
        }

        let mut llvm_count = 2usize; // base + offset slot (even if offset = 0)

        // Optional offset: `, #imm` | `, Rm` | `+ #imm` | `+ Rm` | `+ %val`
        let has_offset = p.at(IrTokenKind::Comma) || p.at(IrTokenKind::Plus);

        if has_offset {
            p.advance(); // eat `,` or `+`

            if p.at(IrTokenKind::Hash) {
                // Optional `#` prefix (ARM assembly convention) — eat and ignore.
                p.advance();
                if !p.eat_literal(e) {
                    p.mark_error();
                    p.close_and_add_child();
                    return 0;
                }
            } else if matches!(
                p.peek(),
                IrTokenKind::IntLiteral | IrTokenKind::FloatLiteral | IrTokenKind::Minus
            ) {
                // Raw literal (positive or negative) — preferred IR form.
                if !p.eat_literal(e) {
                    p.mark_error();
                    p.close_and_add_child();
                    return 0;
                }
            } else if p.at(IrTokenKind::Percentage) {
                // SSA value offset — IR form: `[x0 + %val]`.
                let pos = p.pos();
                if !p.eat_value_id(e) {
                    let got = p.peek_text().to_string();
                    p.mark_error();
                    e.error(
                        pos,
                        ExpectedToken::message(
                            "an SSA identifier after `%` in memory address",
                            &got,
                        ),
                    )
                    .code(ExpectedToken::CODE)
                    .emit()
                    .ok();
                    p.close_and_add_child();
                    return 0;
                }
            } else if p.at(IrTokenKind::Identifier) {
                // Register offset — optionally followed by a shift/extend modifier.
                if !self.parse_phys_reg(p, e) {
                    p.mark_error();
                    p.close_and_add_child();
                    return 0;
                }

                // Optional shift/extend: `, LSL #n` | `, SXTW #n` | …
                let has_shift = p.at(IrTokenKind::Comma)
                    && p.peek_kind_at(1) == IrTokenKind::Identifier
                    && Self::is_shift_keyword(&p.peek_text_at(1));
                if has_shift {
                    p.advance(); // eat `,`
                    p.open_node(NodeKind::AsmShift); // node starts at the keyword token
                    p.advance(); // eat shift keyword (Identifier)
                    if p.at(IrTokenKind::Hash) {
                        p.advance(); // eat optional `#`
                    }
                    let shift_pos = p.pos();
                    if !p.eat_literal(e) {
                        let got = p.peek_text().to_string();
                        p.mark_error();
                        e.error(
                            shift_pos,
                            ExpectedToken::message("a shift amount (integer literal)", &got),
                        )
                        .code(ExpectedToken::CODE)
                        .begin_annotation()
                        .help(
                            None,
                            AnnotatedString::builder()
                                .plain("shift amount must be an integer literal, e.g. ")
                                .styled(
                                    "LSL 3",
                                    Style::new().with_fg(Some(Color::Cyan)).with_italic(true),
                                )
                                .build(),
                        )
                        .end_annotation()
                        .emit()
                        .ok();
                        p.close_and_add_child(); // AsmShift
                        p.close_and_add_child(); // AsmMemAddr
                        return 0;
                    }
                    p.close_and_add_child(); // AsmShift
                    llvm_count += 1; // base + reg + shift = 3 operands
                }
            } else {
                let got = p.peek_text().to_string();
                p.mark_error();
                e.error(
                    p.pos(),
                    ExpectedToken::message(
                        "`#imm`, register, or `%ssa` offset in memory address",
                        &got,
                    ),
                )
                .code(ExpectedToken::CODE)
                .emit()
                .ok();
                p.close_and_add_child();
                return 0;
            }
        }

        // `]`
        if !p.expect(IrTokenKind::RBracket, e) {
            p.mark_error();
            p.close_and_add_child();
            return 0;
        }

        // Optional `!` — pre-index writeback.
        if p.at(IrTokenKind::Bang) {
            p.open_node(NodeKind::AsmPreIndex);
            p.advance(); // eat `!`
            p.close_and_add_child();
        }

        p.close_and_add_child(); // AsmMemAddr
        llvm_count
    }

    /// Validate that each parsed operand's kind (register / immediate) is
    /// compatible with the backend operand descriptors for `mnemonic`.
    ///
    /// Only fires when **all** known encoding forms agree on a single operand
    /// type at a position — if forms disagree (e.g. `add` accepts both register
    /// and immediate at index 2) or carry target-specific types, the position is
    /// skipped.  SSA values and memory addresses are always skipped (deferred to
    /// passes or structurally validated elsewhere).
    ///
    /// Returns `false` and emits an error for each type mismatch found.
    fn validate_operand_types(
        &self,
        mnemonic: &str,
        operands: &[(TokenIndex, usize, ArchOpKind)],
        p: &mut Parser,
        e: &Emitter<'_, TokenIndex>,
    ) {
        for &(pos, llvm_idx, kind) in operands {
            let written_type = match kind {
                ArchOpKind::Reg => McOperandInfo::TYPE_REGISTER,
                ArchOpKind::Imm => McOperandInfo::TYPE_IMMEDIATE,
                // SSA values and memory addresses skip type validation.
                ArchOpKind::Ssa | ArchOpKind::Mem => continue,
            };

            // Skip if forms disagree or the type is opaque.
            let Some(required) = mc().mnemonic_all_forms_op_type(mnemonic, llvm_idx) else {
                continue;
            };

            if written_type == required {
                continue;
            }

            let expected = if required == McOperandInfo::TYPE_REGISTER {
                "register"
            } else if required == McOperandInfo::TYPE_IMMEDIATE {
                "immediate"
            } else {
                continue; // unknown required type — skip
            };
            let got = if kind == ArchOpKind::Reg {
                "a register"
            } else {
                "an immediate"
            };

            p.mark_error();
            e.error(
                pos,
                OperandTypeMismatch::message(llvm_idx, &format!("arm64.{mnemonic}"), expected, got),
            )
            .code(OperandTypeMismatch::CODE)
            .begin_annotation()
            .help(
                None,
                format!("all known encodings of `{mnemonic}` require {expected} at this position"),
            )
            .end_annotation()
            .emit()
            .ok();
        }
    }

    /// True if `name` (case-insensitive) is an AArch64 shift/extend modifier.
    fn is_shift_keyword(name: &str) -> bool {
        matches!(
            name.to_ascii_lowercase().as_str(),
            "lsl"
                | "lsr"
                | "asr"
                | "ror"
                | "uxtb"
                | "uxth"
                | "uxtw"
                | "uxtx"
                | "sxtb"
                | "sxth"
                | "sxtw"
                | "sxtx"
        )
    }

    /// Parse and validate a physical register name token.
    fn parse_phys_reg(&self, p: &mut Parser, e: &Emitter<'_, TokenIndex>) -> bool {
        let reg_pos = p.pos();
        let reg_name = p.peek_text().to_string();

        if !p.eat_reg_name(e) {
            return false;
        }

        if !mc().is_valid_reg(&reg_name) {
            p.mark_error();
            e.error(reg_pos, InvalidRegisterName::message(&reg_name, "AArch64"))
                .code(InvalidRegisterName::CODE)
                .begin_annotation()
                .help(
                    None,
                    AnnotatedString::builder()
                        .plain("valid registers include ")
                        .styled(
                            "x0–x30, w0–w30, sp, lr, xzr, wzr, v0–v31, …",
                            Style::new().with_fg(Some(Color::Cyan)).with_italic(true),
                        )
                        .build(),
                )
                .end_annotation()
                .emit()
                .ok();
            return false;
        }

        true
    }

    /// Emit a diagnostic when operand count matches no known encoding
    /// variant for `mnemonic`.  Non-fatal — a later lowering pass may resolve.
    fn validate_operand_count(
        &self,
        mnemonic: &str,
        llvm_count: usize,
        p: &mut Parser,
        e: &Emitter<'_, TokenIndex>,
    ) {
        if mc().mnemonic_accepts_operand_count(mnemonic, llvm_count) {
            return;
        }

        let valid_counts = mc().mnemonic_operand_counts(mnemonic);
        if valid_counts.is_empty() {
            return;
        }

        let counts_str = valid_counts
            .iter()
            .map(|n| n.to_string())
            .collect::<Vec<_>>()
            .join(", ");

        // Soft warning — arity mismatches are common because backend operand
        // counts differ from assembly syntax (pseudo-ops, implicit operands,
        // memory address decomposition).  Do NOT call mark_error(): the
        // instruction may still lower correctly via a later target-specific pass.
        e.warn(
            p.pos(),
            UnexpectedOperandCount::message(&format!("arm64.{mnemonic}"), &counts_str, llvm_count),
        )
        .code(UnexpectedOperandCount::CODE)
        .begin_annotation()
        .help(
            None,
            "memory address `[Rn, #x]` counts as 2 operands (base + offset)",
        )
        .end_annotation()
        .emit()
        .ok();
    }
}
