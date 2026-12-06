//! Emitting checker diagnostics in source order, once per location.

use std::sync::Mutex;

use dark_lang_common::lexer::token_buffer::{
    SourceBufferDiagnosticConverter, TokenDiagnosticConverter, TokenIndex,
};
use dark_lang_diagnostics::basic::{Diagnostic, DiagnosticBuilder, DiagnosticBuilderContext};
use dark_lang_diagnostics::consumer::Consumer;
use dark_lang_diagnostics::converter::LocationConverter;
use dark_lang_diagnostics::emitter::Emitter;
use dark_lang_diagnostics::errors::diganostic_error::{
    AmbiguousOverload, BadArgMode, BadArguments, BadPositionalParam, BreakValues,
    ClosureCaptureNotAllowed, ClosureEscape, ClosureModeViolation, ClosureNeedsTypes,
    ContinueBlock, IndexOutOfBounds, InterpIntoStr, IsBindingHere, RunReadsLocal,
    AmbiguousResult, CtIfUnknown, IsMatchesAll, NeedsUnsafe, NotAPrefix, NotASuffix, NotAPointer, NotIndexable, OutsideLoop, UnknownLabel, LiteralDoesntFit, MemberNeedsType,
    MissingField, NoDefaultType, NoOverload, NoSuchField, NoVariant, NotAValue, NotAssignable,
    NotCallable, NotCheckedYet, NotExhaustive, NotIterable, PatternMismatch, PayloadCount,
    PinnedMove, PrivateField, ValueTypeMismatch,
};
use dark_lang_diagnostics::span::Span;

use super::Problem;
use crate::comptime::expansion::ExpansionConverter;
use crate::ids::FileId;
use crate::report::{did_you_mean, fold_report};
use crate::session::Session;
use crate::source::Sources;
use crate::syntax::{NodeId, Tokens, Tree};

/// What a frontend checker diagnostic points at (analogous to DIL's `PassLoc`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CheckLoc {
    /// A CST node in the current file: automatically underlines its full single-line token span.
    Node(NodeId),
    /// A single token in the current file.
    Token(TokenIndex),
    /// An inclusive token range on one line in the current file.
    Tokens(TokenIndex, TokenIndex),
    /// A CST node in any file of the session (for cross-file declaration labels).
    InFile { file: FileId, node: NodeId },
}

impl From<NodeId> for CheckLoc {
    fn from(n: NodeId) -> Self {
        Self::Node(n)
    }
}

impl From<TokenIndex> for CheckLoc {
    fn from(tok: TokenIndex) -> Self {
        Self::Token(tok)
    }
}

/// Converts [`CheckLoc`] into source spans and lines for `dark_lang_diagnostics::emitter::Emitter`.
pub struct CheckLocConverter<'a> {
    sources: &'a Sources,
    tokens: &'a Tokens,
    tree: &'a Tree,
}

impl<'a> CheckLocConverter<'a> {
    pub fn new(sources: &'a Sources, tokens: &'a Tokens, tree: &'a Tree) -> Self {
        Self { sources, tokens, tree }
    }

    fn convert_range(
        tokens: &Tokens,
        first: TokenIndex,
        last: TokenIndex,
        ctx: &mut dyn DiagnosticBuilderContext,
    ) -> Option<Span> {
        let offset = tokens.get_token_offset(first) as usize;
        let ptr = tokens.source.as_bytes().get(offset..)?.as_ptr();
        let len = crate::report::single_line_len(tokens, first, last);
        SourceBufferDiagnosticConverter::new(tokens).convert((ptr, len), ctx)
    }

    fn convert_node(
        tokens: &Tokens,
        tree: &Tree,
        n: NodeId,
        ctx: &mut dyn DiagnosticBuilderContext,
    ) -> Option<Span> {
        let span = tree.span(n);
        if span.is_valid() {
            Self::convert_range(tokens, span.start_index(), span.end_index(), ctx)
        } else {
            tree.token(n).and_then(|tok| TokenDiagnosticConverter::new(tokens).convert(tok, ctx))
        }
    }
}

impl LocationConverter for CheckLocConverter<'_> {
    type LocT = CheckLoc;

    fn convert(&self, loc: CheckLoc, ctx: &mut dyn DiagnosticBuilderContext) -> Option<Span> {
        match loc {
            CheckLoc::Node(n) => Self::convert_node(self.tokens, self.tree, n, ctx),
            CheckLoc::Token(tok) => TokenDiagnosticConverter::new(self.tokens).convert(tok, ctx),
            CheckLoc::Tokens(first, last) => Self::convert_range(self.tokens, first, last, ctx),
            CheckLoc::InFile { file, node } => {
                Self::convert_node(self.sources.lexed(file), self.sources.tree(file), node, ctx)
            }
        }
    }
}

/// Captures diagnostics emitted via `Emitter<'_, CheckLoc>` during a `Checker` pass so quote
/// expansion wrapping, mode-check gating, and per-location generic deduplication keep working.
#[derive(Default)]
pub(super) struct CaptureConsumer(Mutex<Vec<Diagnostic>>);

impl CaptureConsumer {
    pub(super) fn take(&self) -> Vec<Diagnostic> {
        std::mem::take(&mut *self.0.lock().expect("capture consumer lock"))
    }
}

impl Consumer for CaptureConsumer {
    fn consume(&self, d: Diagnostic) -> std::io::Result<()> {
        self.0.lock().expect("capture consumer lock").push(d);
        Ok(())
    }
}

/// Reports what the checker found in `file`, in source order, each place once.
pub fn report_checked(s: &mut Session, file: FileId, problems: Vec<(TokenIndex, Problem)>) {
    if problems.is_empty() {
        return;
    }
    let tokens_arc = s.sources.lexed_arc(file).clone();
    let caller_name = s.sources.get(file).text.id().to_owned();
    let tokens = &*tokens_arc;
    for (at, p) in problems {
        if let Problem::Custom(diag) = p {
            crate::comptime::diag::emit_user_diag(s, file, at, &diag);
            continue;
        }
        if !s.reported.insert((file, at)) {
            continue;
        }
        if let Problem::InExpansion { inner, macro_name, rendered, err_range } = p {
            let caller_line = tokens.get_line_number_from_token_index(at) + 1;
            let caller_col = tokens.get_column_number(at);
            let exp_loc = s.expansions.append(
                &macro_name,
                file,
                &caller_name,
                caller_line,
                caller_col,
                &rendered,
            );
            let err_start = exp_loc.byte_start + err_range.0;
            let err_end = exp_loc.byte_start + err_range.1;
            let (err_line, err_col) = s.expansions.line_col(err_start);
            let exp_path = s.expansions.path().to_owned();
            // 1. Primary error at the user's call site, noting the exact expansion-file position.
            {
                let converter = TokenDiagnosticConverter::new(tokens);
                let emitter = Emitter::with_registry(&s.consumer, &converter, s.codes.clone());
                checked_report(&emitter, tokens, at, *inner)
                    .note(format!("in expansion of `{macro_name}` at {exp_path}:{err_line}:{err_col}"))
                    .emit()
                    .expect("emits");
            }
            // 2. Follow-up note pointing directly into the single expansion file with the expanded snippet.
            {
                let exp_conv = ExpansionConverter::new(&s.expansions);
                let exp_emitter = Emitter::with_registry(&s.consumer, &exp_conv, s.codes.clone());
                exp_emitter
                    .note(
                        (err_start, err_end),
                        format!("expanded code from `{macro_name}` ({caller_name}:{caller_line}:{caller_col})"),
                    )
                    .emit()
                    .expect("emits");
            }
            continue;
        }
        let converter = TokenDiagnosticConverter::new(tokens);
        let emitter = Emitter::with_registry(&s.consumer, &converter, s.codes.clone());
        checked_report(&emitter, tokens, at, p).emit().expect("emits");
    }
}

/// A checker's problem as a report, with its help and fix-it.
fn checked_report<'e>(
    emitter: &'e Emitter<'e, TokenIndex>,
    tokens: &Tokens,
    at: TokenIndex,
    p: Problem,
) -> DiagnosticBuilder<'e, TokenIndex> {
    match p {
        Problem::Diagnostic(diag) => DiagnosticBuilder::from_diagnostic(emitter, *diag),
        Problem::Help(inner, help) => checked_report(emitter, tokens, at, *inner).help(help),
        Problem::Fixed(inner, fix) => checked_report(emitter, tokens, at, *inner).fix(fix),
        Problem::Note(inner, note_at, note) => {
            checked_report(emitter, tokens, at, *inner).note_at_loc(note_at, note)
        }
        Problem::PlainNote(inner, note) => checked_report(emitter, tokens, at, *inner).note(note),
        Problem::ExpectedAt(inner, exp_at, len, msg) => {
            let b = checked_report(emitter, tokens, at, *inner).expected_at_loc(exp_at, msg);
            if len > 0 { b.set_label_marker_len(len) } else { b }
        }
        Problem::MarkerLen(inner, len) => {
            let b = checked_report(emitter, tokens, at, *inner);
            if len > 0 { b.set_primary_marker_len(len) } else { b }
        }
        Problem::InExpansion { inner, .. } => checked_report(emitter, tokens, at, *inner),
        Problem::Mismatch { expected, found } => emitter.error(at, ValueTypeMismatch::diag(&expected, &found)),
        Problem::NotCallable(name) => emitter.error(at, NotCallable::diag(&name)),
        Problem::NotCheckedYet(what) => emitter.error(at, NotCheckedYet::diag(&what)),
        Problem::DoesntFit { value, ty } => emitter.error(at, LiteralDoesntFit::diag(&value, &ty)),
        Problem::IndexOutOfBounds { index, len } => {
            emitter.error(at, IndexOutOfBounds::diag(&index.to_string(), len))
        }
        Problem::NoDefault(path) => emitter.error(at, NoDefaultType::diag(path)),
        Problem::NotAValue(name) => emitter.error(at, NotAValue::diag(&name)),
        Problem::Arguments(what) => emitter.error(at, BadArguments::diag(&what)),
        Problem::Fold(p) => fold_report(emitter, tokens, at, &p),
        Problem::Custom(d) => emitter.error(at, d.message.as_ref()),
        Problem::NoOverload { what, args } => emitter.error(at, NoOverload::diag(&what, &args)),
        Problem::NeedsType(what) => emitter.error(at, MemberNeedsType::diag(&what)),
        Problem::ClosureNeedsTypes => emitter.error(at, ClosureNeedsTypes::diag()),
        Problem::NotIterable(ty) => emitter.error(at, NotIterable::diag(&ty)),
        Problem::NotExhaustive(missing) => emitter.error(at, NotExhaustive::diag(&missing)),
        Problem::PatternMismatch(ty) => emitter.error(at, PatternMismatch::diag(&ty)),
        Problem::PayloadCount { variant, expected, found } => {
            emitter.error(at, PayloadCount::diag(&variant, expected, found))
        }
        Problem::MissingField { name, ty } => emitter.error(at, MissingField::diag(&name, &ty)),
        Problem::NoField { name, ty, suggestion } => {
            did_you_mean(emitter.error(at, NoSuchField::diag(&name, &ty)), tokens, at, suggestion.as_deref())
        }
        Problem::NotAssignable(what) => emitter.error(at, NotAssignable::diag(&what)),
        Problem::NoVariant { name, ty, suggestion } => {
            did_you_mean(emitter.error(at, NoVariant::diag(&name, &ty)), tokens, at, suggestion.as_deref())
        }
        Problem::Ambiguous(what) => emitter.error(at, AmbiguousOverload::diag(&what)),
        Problem::OutsideLoop(what) => emitter.error(at, OutsideLoop::diag(what)),
        Problem::UnknownLabel { name, suggestion } => {
            did_you_mean(emitter.error(at, UnknownLabel::diag(&name)), tokens, at, suggestion.as_deref())
        }
        Problem::ContinueBlock(name) => emitter.error(at, ContinueBlock::diag(&name)),
        Problem::BreakValues => emitter.error(at, BreakValues::diag()),
        Problem::IsBindingHere { name, where_ } => emitter.error(at, IsBindingHere::diag(&name, where_)),
        Problem::RunReadsLocal(name) => emitter.error(at, RunReadsLocal::diag(&name)),
        Problem::NeedsUnsafe(what) => emitter.error(at, NeedsUnsafe::diag(what)),
        Problem::NotAPointer(ty) => emitter.error(at, NotAPointer::diag(&ty)),
        Problem::NotIndexable(ty) => emitter.error(at, NotIndexable::diag(&ty)),
        Problem::InterpIntoStr => emitter.error(at, InterpIntoStr::diag()),
        Problem::IsMatchesAll(name) => emitter.error(at, IsMatchesAll::diag(&name)),
        Problem::CtIfUnknown => emitter.error(at, CtIfUnknown::diag()),
        Problem::NotASuffix(name) => emitter.error(at, NotASuffix::diag(&name)),
        Problem::NotAPrefix(name) => emitter.error(at, NotAPrefix::diag(&name)),
        Problem::AmbiguousResult(what, results) => emitter.error(at, AmbiguousResult::diag(&what, &results)),
        Problem::PinnedMove(ty) => emitter.error(at, PinnedMove::diag(&ty)),
        Problem::BadArgMode(detail) => emitter.error(at, BadArgMode::diag(&detail)),
        Problem::BadPositionalParam(detail) => emitter.error(at, BadPositionalParam::diag(&detail)),
        Problem::ClosureCaptureNotAllowed(detail) => emitter.error(at, ClosureCaptureNotAllowed::diag(&detail)),
        Problem::ClosureModeViolation(detail) => emitter.error(at, ClosureModeViolation::diag(&detail)),
        Problem::ClosureEscape(detail) => emitter.error(at, ClosureEscape::diag(&detail)),
        Problem::PrivateField(detail) => emitter.error(at, PrivateField::diag(&detail)),
    }
}
