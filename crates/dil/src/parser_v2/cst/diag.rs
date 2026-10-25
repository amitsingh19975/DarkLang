use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::{
    annotated_string::AnnotatedString,
    basic::DiagnosticBuilder,
    errors::{
        IntoDiag,
        diganostic_error::{ExpectedToken, OperandTypeMismatch, UnexpectedToken, UnknownOp},
    },
    span::Span,
};

use crate::{
    lexer::tokens::IrTokenKind,
    parser::utils::{ListKind, closest_match, humanize_list_truncated},
};

use super::parser::Parser;

impl Parser<'_, '_, '_> {
    pub(super) fn emit_at(&mut self, at: TokenIndex, diag: impl IntoDiag) {
        self.has_error = true;
        let help = self.active_syntax_help();
        let mut builder = self.emitter.error(at, diag);
        if let Some(help) = help {
            builder = builder.help(help);
        }
        builder.emit().ok();
    }

    /// `expected X, found <cur>` — E044. **Single-span** case: the "expected"
    /// thing has no location (it isn't in the source), so this is just the
    /// primary marker + the E044 message (whose `expected(..)`/`found(..)` TEXT
    /// roles style the words). For a *two-span* mismatch, use the LABEL roles
    /// (`err_type_mismatch` below).
    pub fn err_expected(&mut self, expected: &str) {
        let found = self.cur_text().into_owned();
        self.emit_at(self.pos, ExpectedToken::diag(expected, &found));
    }

    /// Like `expect`, but the caller ENRICHES the `expected …, found …` (E044)
    /// diagnostic via a closure before it's emitted — add a help, note, label,
    /// fix, whatever. One hook instead of an `expect_syntax`/`expect_note`/… zoo.
    ///
    /// ```ignore
    /// p.expect_with(T::Comma, |d| d.help("syntax: `%r = arith.add %a, %b : !T`"));
    /// ```
    pub fn expect_with<F>(&mut self, k: IrTokenKind, enrich: F) -> bool
    where
        F: for<'d> FnOnce(DiagnosticBuilder<'d, TokenIndex>) -> DiagnosticBuilder<'d, TokenIndex>,
    {
        if self.eat(k) {
            return true;
        }
        self.has_error = true;
        let found = self.cur_text().into_owned();
        let label = Self::token_label(k);
        let builder = self
            .emitter
            .error(self.pos, ExpectedToken::diag(&label, &found));
        enrich(builder).emit().ok();
        false
    }

    /// Like `expect_kw`, but the caller enriches the diagnostic via a closure
    /// (e.g. an op-`syntax:` help), same as [`expect_with`].
    pub fn expect_kw_with<F>(&mut self, kw: &str, enrich: F) -> bool
    where
        F: for<'d> FnOnce(DiagnosticBuilder<'d, TokenIndex>) -> DiagnosticBuilder<'d, TokenIndex>,
    {
        if self.at(IrTokenKind::Identifier) && self.cur_text() == kw {
            self.bump_any();
            return true;
        }
        self.has_error = true;
        let found = self.cur_text().into_owned();
        let expected = format!("`{kw}`");
        let builder = self
            .emitter
            .error(self.pos, ExpectedToken::diag(&expected, &found));
        enrich(builder).emit().ok();
        false
    }

    /// **Two real spans** → underline both with `LabelRole` glyphs: `═` on the
    /// expected side, `╍` on the found side. This is what `expected_at_loc` /
    /// `found_at_loc` are for — distinct from the message TEXT roles. (Operand
    /// type checks run in a later verify pass, but the emitter + label API are
    /// identical; shown here as the canonical two-span pattern.)
    ///
    /// ```text
    /// error[E051]: operand 1 of `arith.addi` has the wrong type
    ///  4 │   %r = arith.addi %a, %b : !i32
    ///    │                   ══        expected !i32
    ///    │                       ╍╍    found !f32
    /// ```
    pub fn err_type_mismatch(
        &mut self,
        at: TokenIndex,
        idx: usize,
        op: &str,
        expected_ty: &str,
        expected_tok: TokenIndex,
        found_ty: &str,
        found_tok: TokenIndex,
    ) {
        self.has_error = true;

        self.emitter
            .error(
                at,
                OperandTypeMismatch::diag(idx, op, expected_ty, found_ty),
            )
            .expected_at_loc(
                expected_tok,
                AnnotatedString::builder()
                    .plain("expected ")
                    .code(expected_ty)
                    .build(),
            )
            .found_at_loc(
                found_tok,
                AnnotatedString::builder()
                    .plain("found ")
                    .code(found_ty)
                    .build(),
            )
            .emit()
            .ok();
    }

    pub fn err_unexpected(&mut self) {
        let tok = self.cur_text().into_owned();
        self.emit_at(self.pos, UnexpectedToken::diag(&tok));
    }

    /// `expected one of a, b or c` — humanized follow-set.
    pub fn err_expected_one_of(&mut self, expected: &[&str]) {
        let list =
            humanize_list_truncated(expected.iter().copied(), ListKind::Disjunction, 6, 3, 2);
        let found = self.cur_text().into_owned();
        self.emit_at(self.pos, ExpectedToken::diag(&list, &found));
    }

    /// The rich one. `name_tok` = first token of the op name; `name` = joined
    /// `dialect.op`; `dialect` = short prefix ("arith"); `valid` = all op names in
    /// that dialect (empty when the *dialect itself* is unknown).
    pub fn emit_unknown_op(
        &mut self,
        name: &str,
        name_tok: TokenIndex,
        dialect: &str,
        valid: &[&str],
    ) {
        self.has_error = true;

        // "unknown `arith` op `arith.addd`" — dialect as code, bad name as found.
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
            // close spelling → single confident suggestion, underlining the name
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
            // no close match, but we know the dialect's ops → list them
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
            None => {} // unknown dialect / no candidates — the note below carries it
        }

        // always: how to declare a custom dialect
        b = b.note(
            AnnotatedString::builder()
                .plain("if ")
                .identifier(name)
                .plain(" is from a custom dialect, declare it with ")
                .code(format!("dialect @{dialect} {{ … }}"))
                .plain(" at the top of the file.")
                .build(),
        );

        b.emit().ok();
    }
}
