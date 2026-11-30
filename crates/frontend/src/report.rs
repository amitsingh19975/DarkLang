//! What reports share: fix-its built from tokens, and folder diagnostic reporting.

use dark_lang_common::index::Index;
use dark_lang_common::lexer::token_buffer::{TokenDiagnosticConverter, TokenIndex};
use dark_lang_diagnostics::basic::{DiagnosticBuilder, Fix};
use dark_lang_diagnostics::emitter::Emitter;
use dark_lang_diagnostics::errors::diganostic_error::{
    AmbiguousName, BadArguments, ExportGeneric, ExportName, ExternArguments, ExternBody, ExternLibrary, LibraryName, NeedsVm, NotAType, NotCheckedYet, NotCompileTime,
    TooDeep, UnknownBuilder, UnknownName,
};
use dark_lang_diagnostics::span::Span;

use crate::comptime::fold::{Located, Problem as FoldProblem};
use crate::session::Session;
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

/// A fix that writes `before` ahead of the tokens `first..=last` and `after` behind them (`unsafe { p.* }`).
pub fn wrap(tokens: &Tokens, first: TokenIndex, last: TokenIndex, before: &str, after: &str, why: String) -> Fix {
    let end = token_span(tokens, last).end() as u32;
    Fix::insert(tokens.get_token_offset(first), before.to_owned(), Some(why)).with_edit(
        dark_lang_diagnostics::basic::Edit::Insert { at: end, text: after.to_owned().into(), padding: (0, 0), relative: false },
    )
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

/// Reports what the folder found, each place once: a problem in a type function's body is found by every call of it.
pub fn report_fold_problems(s: &mut Session, problems: Vec<Located>) {
    for p in problems {
        if !s.reported.insert((p.file, p.at)) {
            continue;
        }
        let tokens = s.sources.lexed(p.file);
        let converter = TokenDiagnosticConverter::new(tokens);
        let emitter = Emitter::with_registry(&s.consumer, &converter, s.codes.clone());
        fold_report(&emitter, tokens, p.at, &p.problem).emit().expect("emits");
    }
}

/// A folder's problem as a report.
pub fn fold_report<'e>(
    emitter: &'e Emitter<'e, TokenIndex>,
    tokens: &Tokens,
    at: TokenIndex,
    problem: &FoldProblem,
) -> DiagnosticBuilder<'e, TokenIndex> {
    match problem {
        FoldProblem::UnknownName { name, suggestion } => {
            did_you_mean(emitter.error(at, UnknownName::diag(name)), tokens, at, suggestion.as_deref())
        }
        FoldProblem::AmbiguousName { name } => emitter.error(at, AmbiguousName::diag(name)),
        FoldProblem::NotCompileTime { name } => emitter.error(at, NotCompileTime::diag(name)),
        FoldProblem::NotAType => emitter.error(at, NotAType::diag()),
        FoldProblem::NeedsVm => emitter.error(at, NeedsVm::diag()),
        FoldProblem::UnknownBuilder { path } => emitter.error(at, UnknownBuilder::diag(path)),
        FoldProblem::BadArguments { what } => emitter.error(at, BadArguments::diag(what)),
        FoldProblem::TooDeep => emitter.error(at, TooDeep::diag()),
        FoldProblem::NotBuiltYet(what) => emitter.error(at, NotCheckedYet::diag(what)),
        FoldProblem::ExportGeneric(name) => emitter
            .error(at, ExportGeneric::diag(name))
            .help("export a function with the types written, which calls it: `@export addI32 :: fn(a: i32, b: i32) -> i32 = add(a, b)`"),
        FoldProblem::ExternBody(name) => emitter
            .error(at, ExternBody::diag(name))
            .help(format!("declare it with no body: `@extern(libc, cc = .c) {name} :: fn(...) -> R`")),
        FoldProblem::ExternLibrary(name) => emitter
            .error(at, ExternLibrary::diag(name))
            .help("a library is declared once and named by its functions: `libc :: @library(\"c\")`, then `@extern(libc)`"),
        FoldProblem::ExternArguments(what, help) => emitter.error(at, ExternArguments::diag(what)).help(help.clone()),
        FoldProblem::LibraryName => emitter
            .error(at, LibraryName::diag())
            .help("`libc :: @library(\"c\")`: a name the platform finds (`c`, `m`) or a path"),
        FoldProblem::ExportName => emitter
            .error(at, ExportName::diag())
            .help("`@export add :: fn(...)` exports it as `@add`; `@export(\"my_add\")` as `@my_add`"),
    }
}
