//! Emitting checker diagnostics in source order, once per location.

use dark_lang_common::lexer::token_buffer::{TokenDiagnosticConverter, TokenIndex};
use dark_lang_diagnostics::basic::DiagnosticBuilder;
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

use super::Problem;
use crate::comptime::expansion::ExpansionConverter;
use crate::ids::FileId;
use crate::report::{did_you_mean, fold_report};
use crate::session::Session;
use crate::syntax::Tokens;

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
                checked_report(&emitter, tokens, at, &inner)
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
        checked_report(&emitter, tokens, at, &p).emit().expect("emits");
    }
}

/// A checker's problem as a report, with its help and fix-it.
fn checked_report<'e>(
    emitter: &'e Emitter<'e, TokenIndex>,
    tokens: &Tokens,
    at: TokenIndex,
    p: &Problem,
) -> DiagnosticBuilder<'e, TokenIndex> {
    match p {
        Problem::Help(inner, help) => checked_report(emitter, tokens, at, inner).help(help.clone()),
        Problem::Fixed(inner, fix) => checked_report(emitter, tokens, at, inner).fix(fix.clone()),
        Problem::Note(inner, note_at, note) => {
            checked_report(emitter, tokens, at, inner).note_at_loc(*note_at, note.clone())
        }
        Problem::PlainNote(inner, note) => checked_report(emitter, tokens, at, inner).note(note.clone()),
        Problem::ExpectedAt(inner, exp_at, len, msg) => {
            let b = checked_report(emitter, tokens, at, inner).expected_at_loc(*exp_at, msg.clone());
            if *len > 0 { b.set_label_marker_len(*len) } else { b }
        }
        Problem::FoundAt(inner, found_at, len, msg) => {
            let b = checked_report(emitter, tokens, at, inner).found_at_loc(*found_at, msg.clone());
            if *len > 0 { b.set_label_marker_len(*len) } else { b }
        }
        Problem::MarkerLen(inner, len) => {
            let b = checked_report(emitter, tokens, at, inner);
            if *len > 0 { b.set_primary_marker_len(*len) } else { b }
        }
        Problem::InExpansion { inner, .. } => checked_report(emitter, tokens, at, inner),
        Problem::Mismatch { expected, found } => emitter.error(at, ValueTypeMismatch::diag(expected, found)),
        Problem::NotCallable(name) => emitter.error(at, NotCallable::diag(name)),
        Problem::NotCheckedYet(what) => emitter.error(at, NotCheckedYet::diag(what)),
        Problem::DoesntFit { value, ty } => emitter.error(at, LiteralDoesntFit::diag(value, ty)),
        Problem::IndexOutOfBounds { index, len } => {
            emitter.error(at, IndexOutOfBounds::diag(&index.to_string(), *len))
        }
        Problem::NoDefault(path) => emitter.error(at, NoDefaultType::diag(path)),
        Problem::NotAValue(name) => emitter.error(at, NotAValue::diag(name)),
        Problem::Arguments(what) => emitter.error(at, BadArguments::diag(what)),
        Problem::Fold(p) => fold_report(emitter, tokens, at, p),
        Problem::Custom(d) => emitter.error(at, d.message.as_ref()),
        Problem::NoOverload { what, args } => emitter.error(at, NoOverload::diag(what, args)),
        Problem::NeedsType(what) => emitter.error(at, MemberNeedsType::diag(what)),
        Problem::ClosureNeedsTypes => emitter.error(at, ClosureNeedsTypes::diag()),
        Problem::NotIterable(ty) => emitter.error(at, NotIterable::diag(ty)),
        Problem::NotExhaustive(missing) => emitter.error(at, NotExhaustive::diag(missing)),
        Problem::PatternMismatch(ty) => emitter.error(at, PatternMismatch::diag(ty)),
        Problem::PayloadCount { variant, expected, found } => {
            emitter.error(at, PayloadCount::diag(variant, *expected, *found))
        }
        Problem::MissingField { name, ty } => emitter.error(at, MissingField::diag(name, ty)),
        Problem::NoField { name, ty, suggestion } => {
            did_you_mean(emitter.error(at, NoSuchField::diag(name, ty)), tokens, at, suggestion.as_deref())
        }
        Problem::NotAssignable(what) => emitter.error(at, NotAssignable::diag(what)),
        Problem::NoVariant { name, ty, suggestion } => {
            did_you_mean(emitter.error(at, NoVariant::diag(name, ty)), tokens, at, suggestion.as_deref())
        }
        Problem::Ambiguous(what) => emitter.error(at, AmbiguousOverload::diag(what)),
        Problem::OutsideLoop(what) => emitter.error(at, OutsideLoop::diag(what)),
        Problem::UnknownLabel { name, suggestion } => {
            did_you_mean(emitter.error(at, UnknownLabel::diag(name)), tokens, at, suggestion.as_deref())
        }
        Problem::ContinueBlock(name) => emitter.error(at, ContinueBlock::diag(name)),
        Problem::BreakValues => emitter.error(at, BreakValues::diag()),
        Problem::IsBindingHere { name, where_ } => emitter.error(at, IsBindingHere::diag(name, where_)),
        Problem::RunReadsLocal(name) => emitter.error(at, RunReadsLocal::diag(name)),
        Problem::NeedsUnsafe(what) => emitter.error(at, NeedsUnsafe::diag(what)),
        Problem::NotAPointer(ty) => emitter.error(at, NotAPointer::diag(ty)),
        Problem::NotIndexable(ty) => emitter.error(at, NotIndexable::diag(ty)),
        Problem::InterpIntoStr => emitter.error(at, InterpIntoStr::diag()),
        Problem::IsMatchesAll(name) => emitter.error(at, IsMatchesAll::diag(name)),
        Problem::CtIfUnknown => emitter.error(at, CtIfUnknown::diag()),
        Problem::NotASuffix(name) => emitter.error(at, NotASuffix::diag(name)),
        Problem::NotAPrefix(name) => emitter.error(at, NotAPrefix::diag(name)),
        Problem::AmbiguousResult(what, results) => emitter.error(at, AmbiguousResult::diag(what, results)),
        Problem::PinnedMove(ty) => emitter.error(at, PinnedMove::diag(ty)),
        Problem::BadArgMode(detail) => emitter.error(at, BadArgMode::diag(detail)),
        Problem::BadPositionalParam(detail) => emitter.error(at, BadPositionalParam::diag(detail)),
        Problem::ClosureCaptureNotAllowed(detail) => emitter.error(at, ClosureCaptureNotAllowed::diag(detail)),
        Problem::ClosureModeViolation(detail) => emitter.error(at, ClosureModeViolation::diag(detail)),
        Problem::ClosureEscape(detail) => emitter.error(at, ClosureEscape::diag(detail)),
        Problem::PrivateField(detail) => emitter.error(at, PrivateField::diag(detail)),
    }
}
