//! What reports share: fix-its built from tokens, so a suggestion can be applied, not only read.

use dark_lang_common::index::Index;
use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_diagnostics::basic::{DiagnosticBuilder, Fix};
use dark_lang_diagnostics::span::Span;

use crate::syntax::{Tok, Tokens};

/// The bytes of the token `at`.
pub fn token_span(tokens: &Tokens, at: TokenIndex) -> Span {
    let start = tokens.get_token_offset(at) as usize;
    Span::new(start, start + tokens.get_token_text(at).len())
}

/// A fix that writes `text` in place of the token `at`.
pub fn replace(tokens: &Tokens, at: TokenIndex, text: &str, why: String) -> Fix {
    Fix::replace(token_span(tokens, at), text.to_owned(), Some(why))
}

/// A fix that writes `text` before the token `at`.
pub fn insert_before(tokens: &Tokens, at: TokenIndex, text: &str, why: String) -> Fix {
    Fix::insert(tokens.get_token_offset(at), text.to_owned(), Some(why))
}

/// A misspelled name at `at` and the closest name there is: a fix that writes it in (`did you mean `x`?` as its
/// text). The name is the token at `at`, or the one after it when `at` is the `.` of `.name`.
pub fn did_you_mean<'e>(
    b: DiagnosticBuilder<'e, TokenIndex>,
    tokens: &Tokens,
    at: TokenIndex,
    suggestion: Option<&str>,
) -> DiagnosticBuilder<'e, TokenIndex> {
    let Some(suggestion) = suggestion else { return b };
    let name_at = if tokens.get_kind(at) == Tok::Dot && at.index() + 1 < tokens.size() {
        TokenIndex::new(at.value() + 1)
    } else {
        at
    };
    let text = suggestion.strip_prefix('.').unwrap_or(suggestion);
    b.fix(replace(tokens, name_at, text, format!("did you mean `{suggestion}`?")))
}

/// The source text from the token `first` through the token `last`, as written (its spacing kept).
pub fn source_text(tokens: &Tokens, first: TokenIndex, last: TokenIndex) -> String {
    let start = tokens.get_token_offset(first) as usize;
    let end = tokens.get_token_offset(last) as usize + tokens.get_token_text(last).len();
    tokens.source.as_str().get(start..end).unwrap_or_default().to_string()
}
