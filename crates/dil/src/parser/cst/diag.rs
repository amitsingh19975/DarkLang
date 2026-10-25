use dark_lang_common::{
    index::Index,
    lexer::token_buffer::{TokenIndex, TokenKind},
};
use dark_lang_diagnostics::{
    annotated_string::AnnotatedString,
    basic::DiagnosticBuilder,
    errors::{
        IntoDiag,
        diganostic_error::{DuplicateAlias, ExpectedToken, FirstAlias, UnknownAsmArch, UnknownOp},
    },
    span::Span,
};

use crate::{
    lexer::tokens::IrTokenKind,
    parser::utils::{ListKind, closest_match, humanize_list_truncated},
};

use super::parser::Parser;

/// After this many diagnostics in one file the rest are dropped (with one notice). Broken
/// input can otherwise produce a diagnostic per token, each rendering its source line.
pub const MAX_ERRORS: u32 = 100;

impl Parser<'_, '_, '_> {
    /// Decide whether a diagnostic at `at` is shown, and record that there was an error.
    /// Dropped while recovering from an earlier one (until a token is consumed normally) and
    /// once [`MAX_ERRORS`] were shown.
    pub(super) fn admit_error(&mut self, at: TokenIndex) -> bool {
        self.had_error = true;
        if self.panic_mode || self.error_count >= MAX_ERRORS {
            return false;
        }
        self.panic_mode = true;
        self.error_count += 1;
        if self.error_count == MAX_ERRORS {
            // shown after the last real one, so the cut-off is explained where it happens
            let notice = AnnotatedString::builder()
                .plain("too many errors; further errors in this file are not shown")
                .build();
            self.emitter.error(at, notice).emit().ok();
        }
        true
    }

    /// Single funnel for every parse diagnostic: attaches syntax help, and drops reports
    /// until a token is consumed normally (one mistake prints one error, not a cascade). The error flag is set either way.
    pub(super) fn report<F>(&mut self, at: TokenIndex, diag: impl IntoDiag, enrich: F)
    where
        F: for<'d> FnOnce(DiagnosticBuilder<'d, TokenIndex>) -> DiagnosticBuilder<'d, TokenIndex>,
    {
        if !self.admit_error(at) {
            return;
        }

        // the end-of-file token has no source span to draw: point at the last real token
        let at = if at.value() > 0 && self.buf.get_kind(at).is_file_end() {
            TokenIndex::new(at.value() - 1)
        } else {
            at
        };

        let mut builder = self.emitter.error(at, diag);
        if let Some(help) = self.active_syntax_help() {
            builder = builder.help(help);
        }
        enrich(builder).emit().ok();
    }

    pub(super) fn emit_at(&mut self, at: TokenIndex, diag: impl IntoDiag) {
        self.report(at, diag, |b| b);
    }

    fn active_syntax_help(&self) -> Option<AnnotatedString> {
        self.syntax_help.last().map(|build| build())
    }

    pub fn err_expected(&mut self, expected: &str) {
        let found = self.cur_text().into_owned();
        self.emit_at(self.pos, ExpectedToken::diag(expected, &found));
    }

    pub fn expect_with<F>(&mut self, k: IrTokenKind, enrich: F) -> bool
    where
        F: for<'d> FnOnce(DiagnosticBuilder<'d, TokenIndex>) -> DiagnosticBuilder<'d, TokenIndex>,
    {
        if self.eat(k) {
            return true;
        }
        let found = self.cur_text().into_owned();
        let label = Self::token_label(k);
        self.report(self.pos, ExpectedToken::diag(&label, &found), enrich);
        false
    }

    pub fn expect_kw_with<F>(&mut self, kw: &str, enrich: F) -> bool
    where
        F: for<'d> FnOnce(DiagnosticBuilder<'d, TokenIndex>) -> DiagnosticBuilder<'d, TokenIndex>,
    {
        if self.at(IrTokenKind::Identifier) && self.cur_text() == kw {
            self.bump_any();
            return true;
        }
        let found = self.cur_text().into_owned();
        let expected = format!("`{kw}`");
        self.report(self.pos, ExpectedToken::diag(&expected, &found), enrich);
        false
    }

    /// `name` was already defined at token `first`.
    pub fn err_duplicate_alias(
        &mut self,
        kind: &str,
        name: &str,
        at: TokenIndex,
        first: TokenIndex,
    ) {
        // the form is fine, only the name clashes: skip the enclosing rule's syntax help
        let help = std::mem::take(&mut self.syntax_help);
        self.report(at, DuplicateAlias::diag(name, kind), |b| {
            b.group(|g| g.note_at_loc(first, FirstAlias::diag(name).message))
        });
        self.syntax_help = help;
    }

    /// `asm.block <name>` names no registered architecture; offers the closest known one.
    pub fn err_unknown_asm_arch(&mut self, at: TokenIndex, name: &str, known: &[String]) {
        let refs: Vec<&str> = known.iter().map(String::as_str).collect();
        self.report(at, UnknownAsmArch::diag(name), |b| {
            let help = match closest_match(name, &refs, 3) {
                Some((suggested, _)) => AnnotatedString::builder()
                    .plain("did you mean ")
                    .expected(format!("`{suggested}`"))
                    .plain("?")
                    .build(),
                None => AnnotatedString::builder()
                    .plain("known architectures: ")
                    .expected(humanize_list_truncated(
                        refs.iter().map(|s| format!("`{s}`")),
                        ListKind::Conjunction,
                        8,
                        4,
                        2,
                    ))
                    .build(),
            };
            b.help(help)
        });
    }

    pub fn err_expected_one_of(&mut self, expected: &[&str]) {
        let list =
            humanize_list_truncated(expected.iter().copied(), ListKind::Disjunction, 6, 3, 2);
        let found = self.cur_text().into_owned();
        self.emit_at(self.pos, ExpectedToken::diag(&list, &found));
    }

    pub fn emit_unknown_op(
        &mut self,
        name: &str,
        name_tok: TokenIndex,
        dialect: &str,
        valid: &[&str],
    ) {
        if !self.admit_error(name_tok) {
            return;
        }

        let message = AnnotatedString::builder()
            .plain("unknown ")
            .code(dialect)
            .plain(" op ")
            .found(name)
            .build();

        let mut b = self
            .emitter
            .error(name_tok, message)
            .code(UnknownOp::CODE) // registry checks E046 exists
            .set_primary_marker_len(name.len());

        match closest_match(name, valid, 3) {
            Some((suggested, dist)) => {
                let confidence = match dist {
                    1 => "1 character off",
                    2 => "2 characters off",
                    _ => "similar name",
                };
                let hint = AnnotatedString::builder()
                    .plain("did you mean ")
                    .expected(format!("`{suggested}`"))
                    .plain("? (")
                    .emphasis(confidence)
                    .plain(")")
                    .build();
                b = b.help_relative(Span::new(0, name.len()), hint);
            }

            None if !valid.is_empty() => {
                let (prefixed, direct): (Vec<&str>, Vec<&str>) = valid
                    .iter()
                    .copied()
                    .partition(|op| op.matches('.').count() > 1);

                let mut help = AnnotatedString::builder()
                    .plain("valid ")
                    .code(dialect)
                    .plain(" ops:");
                if !direct.is_empty() {
                    help = help
                        .plain("\n  ")
                        .emphasis("base: ")
                        .expected(humanize_list_truncated(
                            direct.iter().map(|s| format!("`{s}`")),
                            ListKind::Disjunction,
                            6,
                            3,
                            2,
                        ));
                }
                // group sub-namespaced: `arith.fastmath.*` → key "fastmath"
                let mut groups: std::collections::BTreeMap<&str, Vec<&str>> = Default::default();
                for op in &prefixed {
                    let sub = op
                        .strip_prefix(&format!("{dialect}."))
                        .and_then(|s| s.split('.').next())
                        .unwrap_or("other");
                    groups.entry(sub).or_default().push(op);
                }
                for (sub, ops) in &groups {
                    help = help
                        .plain("\n  ")
                        .emphasis(format!("{dialect}.{sub}.*: "))
                        .expected(humanize_list_truncated(
                            ops.iter().map(|s| format!("`{s}`")),
                            ListKind::Disjunction,
                            6,
                            3,
                            2,
                        ));
                }
                b = b.help(help.build());
            }
            None => {}
        }

        // TODO: enable or improve this annotaion when we can have custom dialect or plugin
        //       system.
        // b = b.note(
        //     AnnotatedString::builder()
        //         .plain("if ")
        //         .identifier(name)
        //         .plain(" is from a custom dialect, declare it with ")
        //         .code(format!("dialect @{dialect} {{ … }}"))
        //         .plain(" at the top of the file.")
        //         .build(),
        // );

        b.emit().ok();
    }
}
