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
    /// Register list (`{v0.2d, v1.2d, …}`) — type/class check deferred to lowering.
    RegList,
    /// Symbolic immediate — condition code (`eq`, `ne`, …) or barrier option
    /// (`ish`, `sy`, …).  Validated structurally; skip register-class check.
    CondCode,
    /// Global function reference (`@func`) — branch/call target; skip type check.
    GlobalRef,
    /// Block label reference (`^label`) — branch target; skip type check.
    Label,
}

//  MARK: IrCstParser impl

impl IrCstParser for Arm64Dialect {
    fn parse(&self, p: &mut Parser, ctx: ParseContext, e: &Emitter<'_, TokenIndex>) -> bool {
        match ctx {
            // `AsmBody` body op-names are canonicalized to `arm64.*` by the
            // parser, so they parse exactly like a normal `Op` — same validation.
            ParseContext::Op | ParseContext::AsmBody(_) => self.parse_block_op(p, e),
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
            // arm64.inst 0xNNNNNNNN  |  arm64.inst %val
            // Raw 32-bit encoded instruction word.  Accepts a compile-time
            // integer literal (hex or decimal) or an SSA value for cases where
            // the encoding is computed at IR level.
            Arm64Op::Inst => {
                if p.at(IrTokenKind::Percentage) {
                    // SSA value operand — resolved by a later lowering pass.
                    if !p.eat_value_id(e) {
                        return false;
                    }
                } else {
                    // Optional `#` prefix — eat and ignore (some assembler styles).
                    p.eat(IrTokenKind::Hash);
                    if !self.parse_inst_encoding(p, e) {
                        return false;
                    }
                }
                self.parse_tail(p, false, false, e);
            }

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

                // Diagnostics point at the op (mnemonic), not the cursor.
                let op_at = p.op_name_token();

                // Zero-operand (e.g. `arm64.ret`).
                if !self.at_arch_operand(p) {
                    self.validate_operand_count(&mnemonic, 0, op_at, e);
                    self.parse_tail(p, true, false, e);
                    return true;
                }

                let mut llvm_count = 0usize;
                // (source_pos, llvm_start_index, kind, reg_name)
                // reg_name is Some for Reg operands, None otherwise.
                let mut op_kinds: Vec<(TokenIndex, usize, ArchOpKind, Option<String>)> = Vec::new();

                let pos = p.pos();
                let (ok, n, kind, reg) = self.parse_arch_operand(p, e);
                if !ok {
                    return false;
                }
                op_kinds.push((pos, llvm_count, kind, reg));
                llvm_count += n;

                while p.at(IrTokenKind::Comma) {
                    p.expect(IrTokenKind::Comma, e);
                    let pos = p.pos();
                    let (ok, n, kind, reg) = self.parse_arch_operand(p, e);
                    if !ok {
                        return false;
                    }
                    op_kinds.push((pos, llvm_count, kind, reg));
                    llvm_count += n;
                }

                self.validate_operand_count(&mnemonic, llvm_count, op_at, e);
                self.validate_operand_forms(&mnemonic, &op_kinds, llvm_count, p, e);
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
                | IrTokenKind::LBrace
                | IrTokenKind::LBracket
                | IrTokenKind::Percentage
                | IrTokenKind::IntLiteral
                | IrTokenKind::FloatLiteral
                | IrTokenKind::Minus
                | IrTokenKind::At
                | IrTokenKind::Caret
        )
    }

    /// Parse a single arch-op operand.
    ///
    /// Returns `(success, operand_count, kind, reg_name)`.
    ///
    /// - Memory address operands decompose into 2+ logical operands (base +
    ///   offset) so the arity check matches the backend's operand layout.
    /// - `kind` and `reg_name` are used by `validate_operand_forms` to
    ///   cross-check against backend encoding descriptors.
    /// - `reg_name` is `Some(lowercase_base_name)` for `Reg` operands and
    ///   `None` for all other kinds.
    fn parse_arch_operand(
        &self,
        p: &mut Parser,
        e: &Emitter<'_, TokenIndex>,
    ) -> (bool, usize, ArchOpKind, Option<String>) {
        match p.peek() {
            IrTokenKind::LBrace => {
                let (ok, _n) = self.parse_reg_list(p, e);
                // The entire register list is a single VecList operand in LLVM MC.
                (ok, 1, ArchOpKind::RegList, None)
            }
            IrTokenKind::LBracket => {
                let n = self.parse_mem_addr(p, e);
                (n > 0, n, ArchOpKind::Mem, None)
            }
            IrTokenKind::Hash => {
                // ARM assembly `#` prefix — eat and ignore, then parse literal.
                p.eat(IrTokenKind::Hash);
                if !p.eat_literal(e) {
                    return (false, 0, ArchOpKind::Imm, None);
                }
                (true, 1, ArchOpKind::Imm, None)
            }
            IrTokenKind::IntLiteral | IrTokenKind::FloatLiteral | IrTokenKind::Minus => {
                // Raw literal (no `#` prefix) — preferred IR form.
                if !p.eat_literal(e) {
                    return (false, 0, ArchOpKind::Imm, None);
                }
                (true, 1, ArchOpKind::Imm, None)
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
                    return (false, 0, ArchOpKind::Ssa, None);
                }
                (true, 1, ArchOpKind::Ssa, None)
            }
            IrTokenKind::At => {
                // Global function reference — e.g. `bl @func`.
                // Skip type/class validation; the branch target is resolved later.
                let ok = p.eat_global_ref(e);
                (ok, 1, ArchOpKind::GlobalRef, None)
            }
            IrTokenKind::Caret => {
                // Block-label branch target — e.g. `cbz x0, ^done`.
                // Emit a bare BlockLabel node (no args) — skip type validation.
                p.open_node(NodeKind::BlockRef);
                let ok = p.eat_block_label(e);
                p.close_and_add_child();
                (ok, 1, ArchOpKind::Label, None)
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
                            "a register, immediate, SSA value (`%name`), global (`@name`), or label (`^label`)",
                            &got,
                        ),
                    )
                    .code(ExpectedToken::CODE)
                    .emit()
                    .ok();
                    p.mark_error();
                    return (false, 0, ArchOpKind::Reg, None);
                }
                // Check for symbolic immediates (condition codes, barrier options)
                // before attempting register parsing — these identifiers are not
                // valid register names and would produce a misleading E050 error.
                let text = p.peek_text().to_ascii_lowercase();
                if Self::is_cond_code(&text) || Self::is_barrier_option(&text) {
                    p.open_node(NodeKind::AsmSymImm);
                    p.advance(); // eat the identifier token
                    p.close_and_add_child();
                    return (true, 1, ArchOpKind::CondCode, None);
                }
                // Capture the base register name (strip arrangement suffix like `.2d`)
                // before eat_reg_name advances past the dot and suffix tokens.
                let reg_name = text;
                if !self.parse_phys_reg(p, e) {
                    return (false, 0, ArchOpKind::Reg, None);
                }
                (true, 1, ArchOpKind::Reg, Some(reg_name))
            }
        }
    }

    /// Parse a register list operand: `{v0.2d, v1.2d, v2.2d}`.
    ///
    /// Emits an `AsmRegList` CST node with one `RegName` child per register.
    /// Returns `(success, register_count)`.  In LLVM MC each register in the
    /// list is a separate explicit operand, so the count must reflect how many
    /// registers were parsed rather than treating the whole list as one operand.
    fn parse_reg_list(&self, p: &mut Parser, e: &Emitter<'_, TokenIndex>) -> (bool, usize) {
        p.open_node(NodeKind::AsmRegList);

        if !p.expect(IrTokenKind::LBrace, e) {
            p.mark_error();
            p.close_and_add_child();
            return (false, 0);
        }

        // Must have at least one register.
        if !self.parse_phys_reg(p, e) {
            p.mark_error();
            p.close_and_add_child();
            return (false, 0);
        }
        let mut count = 1usize;

        while p.at(IrTokenKind::Comma) {
            p.advance(); // eat `,`
            if !self.parse_phys_reg(p, e) {
                p.mark_error();
                p.close_and_add_child();
                return (false, 0);
            }
            count += 1;
        }

        if !p.expect(IrTokenKind::RBrace, e) {
            p.mark_error();
            p.close_and_add_child();
            return (false, 0);
        }

        p.close_and_add_child();
        (true, count)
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

        let mut llvm_count = 1usize; // base register only; incremented when an explicit offset is present

        // Optional offset: `, #imm` | `, Rm` | `+ #imm` | `+ Rm` | `+ %val`
        let has_offset = p.at(IrTokenKind::Comma) || p.at(IrTokenKind::Plus);

        if has_offset {
            p.advance(); // eat `,` or `+`
            llvm_count += 1; // explicit offset operand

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
    /// Validate operand kinds and register classes against backend encoding
    /// descriptors for `mnemonic`.
    ///
    /// Filters to forms whose explicit-operand count matches `llvm_count`, then
    /// for each parsed operand checks:
    ///
    /// - **Immediates**: at least one count-matching form must accept an
    ///   immediate at that operand index.
    /// - **Registers**: at least one count-matching form must (a) expect a
    ///   register at that index, and (b) include the named register in its
    ///   register class.
    ///
    /// SSA values and memory-address operands are skipped (validated
    /// structurally elsewhere or deferred to lowering passes).
    ///
    /// When no count-matching form exists the operand-count check has already
    /// fired a diagnostic, so this function returns early without double-
    /// reporting.
    /// Validate operand kinds and register classes against backend encoding
    /// descriptors for `mnemonic`.
    ///
    /// Considers **all** encoding forms of the mnemonic (regardless of operand
    /// count).  This is intentional: LLVM MC's explicit-operand counts routinely
    /// differ from assembly syntax counts (e.g. scalar `add` has 4 MC operands
    /// but 3 assembly operands because the shift amount is explicit in the
    /// encoding).  Count mismatches are already handled by
    /// `validate_operand_count`; here we only care whether the operand *kind*
    /// and *register class* are consistent with at least one encoding.
    ///
    /// For each parsed operand:
    /// - **Immediates**: at least one form must accept an immediate (or a
    ///   target-specific operand) at that LLVM operand index.
    /// - **Registers**: at least one form must (a) accept a register at that
    ///   index, and (b) include the named register in its register class.
    ///
    /// SSA values and memory-address operands are skipped.
    fn validate_operand_forms(
        &self,
        mnemonic: &str,
        op_kinds: &[(TokenIndex, usize, ArchOpKind, Option<String>)],
        _llvm_count: usize,
        p: &mut Parser,
        e: &Emitter<'_, TokenIndex>,
    ) {
        let ctx = mc();
        let Some(all_forms) = ctx.mnemonic_forms.get(mnemonic) else {
            return;
        };

        for (pos, llvm_idx, kind, reg_name_opt) in op_kinds {
            let (pos, llvm_idx) = (*pos, *llvm_idx);
            match kind {
                // SSA, memory, register lists, symbolic immediates, global refs,
                // and block labels skip operand-type validation — they are either
                // structurally validated elsewhere or resolved by later passes.
                ArchOpKind::Ssa
                | ArchOpKind::Mem
                | ArchOpKind::RegList
                | ArchOpKind::CondCode
                | ArchOpKind::GlobalRef
                | ArchOpKind::Label => continue,

                ArchOpKind::Imm => {
                    // At least one form (any count) must accept an immediate at
                    // this operand index.  Forms that don't have an operand at
                    // this index are simply skipped (they belong to a shorter
                    // encoding variant).
                    let any_accepts = all_forms.iter().any(|&opc| {
                        ctx.instrs[opc]
                            .operands
                            .get(llvm_idx)
                            .map(|op| {
                                op.operand_type == McOperandInfo::TYPE_IMMEDIATE
                                    || op.operand_type == McOperandInfo::TYPE_UNKNOWN
                                    || op.operand_type >= ctx.first_target_operand
                            })
                            .unwrap_or(false)
                    });
                    if !any_accepts {
                        p.mark_error();
                        e.error(
                            pos,
                            OperandTypeMismatch::message(
                                llvm_idx,
                                &format!("arm64.{mnemonic}"),
                                "register",
                                "an immediate",
                            ),
                        )
                        .code(OperandTypeMismatch::CODE)
                        .begin_annotation()
                        .help(
                            None,
                            format!(
                                "no encoding of `{mnemonic}` accepts an immediate at operand {llvm_idx}"
                            ),
                        )
                        .end_annotation()
                        .emit()
                        .ok();
                    }
                }

                ArchOpKind::Reg => {
                    let reg_name = match reg_name_opt {
                        Some(r) => r.as_str(),
                        None => continue,
                    };

                    // Forms (any count) that have a register operand at this index.
                    // Include target-specific operands that carry a reg_class —
                    // LLVM MC uses target-specific types for shifted-register and
                    // extended-register operands (e.g. ADDWrs op[2] = type 15,
                    // class GPR32) which are semantically register operands.
                    let reg_forms: Vec<usize> = all_forms
                        .iter()
                        .copied()
                        .filter(|&opc| {
                            ctx.instrs[opc]
                                .operands
                                .get(llvm_idx)
                                .map(|op| {
                                    op.operand_type == McOperandInfo::TYPE_REGISTER
                                        || (op.operand_type >= ctx.first_target_operand
                                            && op.reg_class.is_some())
                                })
                                .unwrap_or(false)
                        })
                        .collect();

                    // If no form has a register at this index at all, skip —
                    // the position is likely an implicit or shift operand whose
                    // type is target-specific; defer to lowering.
                    if reg_forms.is_empty() {
                        continue;
                    }

                    // At least one reg_form must have a compatible register class
                    // (or no class constraint) at this position.
                    let class_ok = reg_forms.iter().any(|&opc| {
                        let op = &ctx.instrs[opc].operands[llvm_idx];
                        match op.reg_class {
                            None => true,
                            Some(rc) => ctx.is_reg_in_class(reg_name, rc),
                        }
                    });

                    if !class_ok {
                        let mut class_names: Vec<&str> = reg_forms
                            .iter()
                            .filter_map(|&opc| {
                                ctx.instrs[opc].operands[llvm_idx]
                                    .reg_class
                                    .map(|rc| ctx.reg_classes[rc as usize].name)
                            })
                            .collect();
                        class_names.sort_unstable();
                        class_names.dedup();
                        let expected = if class_names.is_empty() {
                            "a register".to_string()
                        } else {
                            format!("register in {}", class_names.join("/"))
                        };

                        let class_examples: Vec<String> = class_names
                            .iter()
                            .map(|&n| Self::regclass_example(n))
                            .collect();

                        p.mark_error();
                        e.error(
                            pos,
                            OperandTypeMismatch::message(
                                llvm_idx,
                                &format!("arm64.{mnemonic}"),
                                &expected,
                                &format!("`{reg_name}`"),
                            ),
                        )
                        .code(OperandTypeMismatch::CODE)
                        .begin_annotation()
                        .help(
                            None,
                            format!(
                                "`{reg_name}` is not valid here; supported registers: {}",
                                class_examples.join(", ")
                            ),
                        )
                        .end_annotation()
                        .emit()
                        .ok();
                    }
                }
            }
        }
    }

    /// Map an LLVM register-class name to a human-readable example string.
    ///
    /// Used in diagnostics so users see `v0–v31` rather than `FPR128`.
    fn regclass_example(class: &str) -> String {
        let friendly = match class {
            "GPR64" | "GPR64common" => "x0–x30, xzr",
            "GPR64sp" | "GPR64noip" => "x0–x30, sp",
            "GPR32" | "GPR32common" => "w0–w30, wzr",
            "GPR32sp" | "GPR32sponly" => "w0–w30, wsp",
            "FPR128" | "FPR128_lo" => "v0–v31",
            "FPR64" | "FPR64_lo" => "d0–d31",
            "FPR32" => "s0–s31",
            "FPR16" | "FPR16_lo" => "h0–h31",
            "FPR8" => "b0–b31",
            "ZPR" | "ZPR_3b" | "ZPR_4b" | "ZPRMul2_and_ZPR4" => "z0–z31",
            "PPR" | "PPR_3b" => "p0–p15",
            "PPR3bAny" => "p0–p7",
            "MatrixIndexGPR32_8_11" => "w8–w11",
            "MatrixIndexGPR32_12_15" => "w12–w15",
            _ => return format!("{class} register"),
        };
        format!("{friendly} ({class})")
    }

    /// True if `name` (already lowercased) is an AArch64 condition code.
    ///
    /// These appear as the last operand of `csel`, `csinc`, `b.cond`, `ccmp`,
    /// `ccmn`, etc.  They are symbolic immediates in LLVM MC (integer 0–15).
    fn is_cond_code(name: &str) -> bool {
        matches!(
            name,
            "eq" | "ne"
                | "cs"
                | "hs"
                | "cc"
                | "lo"
                | "mi"
                | "pl"
                | "vs"
                | "vc"
                | "hi"
                | "ls"
                | "ge"
                | "lt"
                | "gt"
                | "le"
                | "al"
                | "nv"
        )
    }

    /// True if `name` (already lowercased) is an AArch64 barrier option.
    ///
    /// Used by `dmb`, `dsb`, `isb`.  These are symbolic immediates in LLVM MC.
    fn is_barrier_option(name: &str) -> bool {
        matches!(
            name,
            "sy" | "st"
                | "ld"
                | "ish"
                | "ishst"
                | "ishld"
                | "nsh"
                | "nshst"
                | "nshld"
                | "osh"
                | "oshst"
                | "oshld"
                | "oshnshst"
        )
    }

    /// Parse an `arm64.inst` encoding immediate.
    ///
    /// Accepts any numeric literal — integer (hex or decimal), negative
    /// (2's complement), or float (bit-reinterpreted as `f32`).
    /// Range validation is deferred to the IR validation pass.
    fn parse_inst_encoding(
        &self,
        p: &mut Parser,
        e: &Emitter<'_, TokenIndex>,
    ) -> bool {
        p.eat_literal(e)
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
        at: TokenIndex,
        e: &Emitter<'_, TokenIndex>,
    ) {
        if mc().mnemonic_accepts_operand_count(mnemonic, llvm_count) {
            return;
        }

        // Counts as written in assembly (shift/extend modifiers optional), so the
        // hint matches the user's syntax — not the raw MCInstrDesc counts.
        let valid_counts = mc().mnemonic_asm_operand_counts(mnemonic);
        if valid_counts.is_empty() {
            return;
        }

        let counts_str = valid_counts
            .iter()
            .map(|n| n.to_string())
            .collect::<Vec<_>>()
            .join(", ");

        // Soft warning — a later target-specific pass may still resolve it.
        e.warn(
            at,
            UnexpectedOperandCount::message(mnemonic, &counts_str, llvm_count),
        )
        .code(UnexpectedOperandCount::CODE)
        .begin_annotation()
        .help(
            None,
            "a required register or immediate operand is missing (trailing shift/extend modifiers may be omitted)",
        )
        .end_annotation()
        .emit()
        .ok();
    }
}
