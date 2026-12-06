//! What reports share: fix-its built from tokens, and folder diagnostic reporting.

use dark_lang_common::index::Index;
use dark_lang_common::lexer::token_buffer::{TokenDiagnosticConverter, TokenIndex};
use dark_lang_diagnostics::basic::{DiagnosticBuilder, Fix};
use dark_lang_diagnostics::emitter::Emitter;
use dark_lang_diagnostics::errors::diganostic_error::{
    AmbiguousName, BadArguments, ComptimeFailed, ExportArguments, ExportGeneric, ExportName, ExternArguments, ExternBody, ExternLibrary, LibraryName, MissingMembers, NotATrait, NeedsVm, NotAType, NotCheckedYet, NotCompileTime,
    PinnedCopyConflict, SomeNeedsBound, TooDeep, TraitParamNeedsSome, UnexpectedTraitMember, UnknownBuilder, UnknownName,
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

/// The bytes from the start of `first` through the end of `last` (inclusive).
pub fn span_between(tokens: &Tokens, first: TokenIndex, last: TokenIndex) -> Span {
    let start = tokens.get_token_offset(first) as usize;
    let end = tokens.get_token_offset(last) as usize + tokens.get_token_text(last).len();
    Span::new(start, end.max(start))
}

/// Byte length for a single-line primary/secondary underline from `first` through `last`.
/// Falls back to `first`'s own token length when the range crosses lines.
pub fn single_line_len(tokens: &Tokens, first: TokenIndex, last: TokenIndex) -> usize {
    if tokens.get_line_number_from_token_index(first) == tokens.get_line_number_from_token_index(last) {
        let s = span_between(tokens, first, last);
        s.end().saturating_sub(s.start())
    } else {
        tokens.get_token_text(first).len()
    }
}

/// A fix that writes `text` in place of the token `at`.
pub fn replace(tokens: &Tokens, at: TokenIndex, text: &str, why: String) -> Fix {
    Fix::replace(token_span(tokens, at), text.to_owned(), Some(why))
}

/// A fix that replaces the inclusive token range `first..=last` with `text`.
pub fn replace_span(tokens: &Tokens, first: TokenIndex, last: TokenIndex, text: &str, why: String) -> Fix {
    Fix::replace(span_between(tokens, first, last), text.to_owned(), Some(why))
}

/// A fix that replaces from the start of `first` up to (but not including) the start of `before_next`
/// (e.g. replacing `"out "` with `"&"` in `out a` → `&a`).
pub fn replace_prefix(
    tokens: &Tokens,
    first: TokenIndex,
    before_next: TokenIndex,
    text: &str,
    why: String,
) -> Option<Fix> {
    let start = tokens.get_token_offset(first) as usize;
    let end = tokens.get_token_offset(before_next) as usize;
    (end > start).then(|| Fix::replace(Span::new(start, end), text.to_owned(), Some(why)))
}

/// A fix that deletes from the start of `first` up to (but not including) the start of `before_next`
/// (e.g. deleting `"inout "` from `inout d` → `d`, or `"&"` from `&4` → `4`).
pub fn delete_prefix(tokens: &Tokens, first: TokenIndex, before_next: TokenIndex, why: String) -> Option<Fix> {
    let start = tokens.get_token_offset(first) as usize;
    let end = tokens.get_token_offset(before_next) as usize;
    (end > start).then(|| Fix::delete(Span::new(start, end), Some(why)))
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
        FoldProblem::ComptimeFailed(why) => emitter.error(at, ComptimeFailed::diag(why)),
        FoldProblem::UnknownBuilder { path } => emitter.error(at, UnknownBuilder::diag(path)),
        FoldProblem::BadArguments { what } => emitter.error(at, BadArguments::diag(what)),
        FoldProblem::TooDeep => emitter.error(at, TooDeep::diag()),
        FoldProblem::NotBuiltYet(what) => emitter.error(at, NotCheckedYet::diag(what)),
        FoldProblem::ExportGeneric(name) => emitter
            .error(at, ExportGeneric::diag(name))
            .help("export a function with the types written, which calls it: `@export addI32 :: fn(a: i32, b: i32) -> i32 = add(a, b)`"),
        FoldProblem::ExternBody(name) => emitter
            .error(at, ExternBody::diag(name))
            .help(format!("remove the body; the declaration says how to call it: `@extern(libc, cc = .c) {name} :: fn(...) -> R`")),
        FoldProblem::ExternLibrary(name) => emitter
            .error(at, ExternLibrary::diag(name))
            .help("a library is declared once and named by its functions: `libc :: @library(\"c\")`, then `@extern(libc)`"),
        FoldProblem::ExternArguments(what, help) => emitter.error(at, ExternArguments::diag(what)).help(help.clone()),
        FoldProblem::NotATrait(name) => emitter
            .error(at, NotATrait::diag(name))
            .help("after `:` come traits: the ones a trait refines (`Ord :: trait: Eq, Hash { ... }`) or a type conforms to (`extend Point: Eq, Hash { ... }`)"),
        FoldProblem::MissingMembers { ty, tr, names, stubs, fields, unmet } => {
            // what is wrong, in words: the members missing, the fields missing, the requirements not met
            let list = |items: Vec<String>| match items.len() {
                0 => String::new(),
                1 => items[0].clone(),
                n => format!("{} and {}", items[..n - 1].join(", "), items[n - 1]),
            };
            let mut what = Vec::new();
            if !names.is_empty() {
                what.push(format!("it doesn't have {}", list(names.iter().map(|n| if n.contains(' ') { n.clone() } else { format!("`{n}`") }).collect())));
            }
            if !fields.is_empty() {
                let field_names = fields.iter().map(|f| format!("`{}`", f.split(':').next().unwrap_or(f).trim())).collect();
                let noun = if fields.len() == 1 { "field" } else { "fields" };
                what.push(format!("it has no {noun} {}", list(field_names)));
            }
            if !unmet.is_empty() {
                what.push(if unmet.len() == 1 { "it fails a requirement".to_owned() } else { format!("it fails {} requirements", unmet.len()) });
            }
            let mut help = Vec::new();
            if !stubs.is_empty() {
                help.push(format!("write in this block:\n{}", stubs.iter().map(|s| format!("    {s}")).collect::<Vec<_>>().join("\n")));
            }
            if !fields.is_empty() {
                help.push(format!("add to `{ty}`'s declaration (an extension can't add fields):\n{}", fields.iter().map(|s| format!("    {s}")).collect::<Vec<_>>().join("\n")));
            }
            if !unmet.is_empty() {
                help.push(format!("`{tr}` requires that:\n{}", unmet.iter().map(|s| format!("    {s}")).collect::<Vec<_>>().join("\n")));
            }
            help.push(format!("`extend {ty}: {tr}` promises everything `{tr}` asks for (and what the traits it refines ask for)"));
            emitter.error(at, MissingMembers::diag(ty, tr, &what.join("; "))).help(help.join("\n"))
        }
        FoldProblem::LibraryName => emitter
            .error(at, LibraryName::diag())
            .help("`libc :: @library(\"c\")`: a name the platform finds (`c`, `m`) or a path"),
        FoldProblem::ExportName => emitter
            .error(at, ExportName::diag())
            .help("`@export(\"my_add\") add :: fn(...)` exports it as `my_add`; `@export` alone keeps its own name, `add`"),
        FoldProblem::ExportArguments(what, help) => emitter.error(at, ExportArguments::diag(what)).help(help.clone()),
        FoldProblem::PinnedCopyConflict(name) => emitter.error(at, PinnedCopyConflict::diag(name)),
        FoldProblem::TraitParamNeedsSome { name, is_trait } => {
            let kind = if *is_trait { "trait" } else { "type predicate" };
            let help = if *is_trait {
                format!("write `some {name}` for static generic dispatch, or `Dyn({name})` for dynamic dispatch")
            } else {
                format!("write `some {name}` for a predicate-bounded generic parameter")
            };
            let fix = insert_before(tokens, at, "some ", format!("add `some` before `{name}`"));
            emitter
                .error(at, TraitParamNeedsSome::diag(kind, name))
                .help(help)
                .fix(fix)
        }
        FoldProblem::SomeNeedsBound { ty } => emitter.error(at, SomeNeedsBound::diag(ty)),
        FoldProblem::UnexpectedTraitMember { detail, help } => {
            emitter.error(at, UnexpectedTraitMember::diag(detail)).help(help.clone())
        }
    }
}
