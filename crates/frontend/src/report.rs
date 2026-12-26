//! What reports share: fix-its built from tokens, and folder diagnostic reporting.

use dark_lang_common::index::Index;
use dark_lang_common::lexer::token_buffer::{TokenDiagnosticConverter, TokenIndex};
use dark_lang_diagnostics::annotated_string::AnnotatedString;
use dark_lang_diagnostics::basic::{DiagnosticBuilder, Fix};
use dark_lang_diagnostics::diag_msg;
use dark_lang_diagnostics::emitter::Emitter;
use dark_lang_diagnostics::errors::diganostic_error::{
    AmbiguousName, BadArguments, TagError, WhereFalse, ComptimeFailed, EnumOpenValue, EnumValueNeeded, EnumValuePayload, EnumValueTwice, EnumValueType, ExportArguments, ExportGeneric, TwoContexts, ContextNotLast, UnsafeIr, ExportName, ExternArguments, ExternBody, ExternLibrary, InvalidCopyDecl, InvalidDropAttr, LibraryName, MissingMembers, NotATrait, NeedsVm, NotAType, NotCheckedYet, NotCompileTime,
    PinnedCopyConflict, SomeNeedsBound, TooDeep, TraitParamNeedsSome, UnexpectedTraitMember, UnknownBuilder, UnknownName,
};
use dark_lang_diagnostics::span::Span;

use crate::comptime::fold::{Located, Problem as FoldProblem};
use crate::session::Session;
use crate::syntax::{NodeId, NodeKind as K, Tok, Tokens, Tree};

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

/// A fix that replaces the opening token `first` with `open` and the closing token `last` with `close`
/// (e.g. `(1, 2)` -> `[1, 2]` or `[1, 2]` -> `(1, 2)`).
pub fn replace_delimiters(
    tokens: &Tokens,
    first: TokenIndex,
    last: TokenIndex,
    open: &str,
    close: &str,
    why: String,
) -> Option<Fix> {
    if first == last {
        return None;
    }
    Some(
        Fix::replace(token_span(tokens, first), open.to_owned(), Some(why)).with_edit(
            dark_lang_diagnostics::basic::Edit::Replace {
                span: token_span(tokens, last),
                text: close.to_owned().into(),
                relative: false,
            },
        ),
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

/// Parses inline `` `...` `` spans in `s` into `TextAnnotation::Code` segments so terminal
/// themes render inline code fragments richly while preserving the literal text for plain output.
pub fn rich_text(s: &str) -> AnnotatedString {
    let mut b = AnnotatedString::builder();
    let mut rest = s;
    while let Some(open) = rest.find('`') {
        if open > 0 {
            b = b.text(&rest[..open]);
        }
        let after_open = &rest[open + 1..];
        if let Some(close) = after_open.find('`') {
            if close > 0 {
                // Keep the backticks inside the Code segment so bold/styled code rendering
                // works while existing plain-text checks remain intact.
                b = b.code(&rest[open..open + 1 + close + 1]);
            } else {
                b = b.text("``");
            }
            rest = &after_open[close + 1..];
        } else {
            b = b.text(&rest[open..]);
            return b.build();
        }
    }
    if !rest.is_empty() {
        b = b.text(rest);
    }
    b.build()
}

/// Widens the primary underline to `len` (when `len > 0`) and attaches a matching-width
/// inline `found` label at `at`.
pub fn with_primary_label<'e>(
    mut b: DiagnosticBuilder<'e, TokenIndex>,
    at: TokenIndex,
    len: usize,
    msg: impl Into<AnnotatedString>,
) -> DiagnosticBuilder<'e, TokenIndex> {
    if len > 0 {
        b = b.set_primary_marker_len(len);
    }
    b = b.found_at_loc(at, msg);
    if len > 0 {
        b = b.set_label_marker_len(len);
    }
    b
}

/// Single-line underline width for an optional CST node, falling back to `0` (single token).
pub fn node_marker_len(tokens: &Tokens, tree: Option<&Tree>, node: Option<NodeId>) -> usize {
    let (Some(tree), Some(node)) = (tree, node) else {
        return 0;
    };
    let span = tree.span(node);
    if !span.is_valid() {
        return 0;
    }
    let len = single_line_len(tokens, span.start_index(), span.end_index());
    let tok_len = tokens.get_token_text(span.start_index()).len();
    if len > tok_len { len } else { 0 }
}

/// Short single-line snippet of `node` (truncated if > 48 chars) for diagnostic messages.
fn short_node_snippet(tokens: &Tokens, tree: Option<&Tree>, node: Option<NodeId>) -> Option<String> {
    let (tree, node) = (tree?, node?);
    let span = tree.span(node);
    if !span.is_valid() {
        return None;
    }
    if tokens.get_line_number_from_token_index(span.start_index())
        != tokens.get_line_number_from_token_index(span.end_index())
    {
        return None;
    }
    let txt = source_text(tokens, span.start_index(), span.end_index());
    let trimmed = txt.trim();
    if trimmed.is_empty() || trimmed.len() > 48 {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

/// Reports what the folder found, each place once: a problem in a type function's body is found by every call of it.
pub fn report_fold_problems(s: &mut Session, problems: Vec<Located>) {
    for p in problems {
        if !s.reported.insert((p.file, p.at)) {
            continue;
        }
        let tokens = s.sources.lexed(p.file);
        let tree = s.sources.tree(p.file);
        let converter = TokenDiagnosticConverter::new(tokens);
        let emitter = Emitter::with_registry(&s.consumer, &converter, s.codes.clone());
        fold_report(&emitter, tokens, Some(tree), p.at, p.node, None, &p.problem).emit().expect("emits");
    }
}

/// Describes a CST expression that couldn't be folded at compile time (`E261`) with a specific
/// inline label and actionable help instead of a one-size-fits-all boilerplate message.
fn describe_needs_vm(
    tokens: &Tokens,
    tree: Option<&Tree>,
    node: Option<NodeId>,
) -> (AnnotatedString, AnnotatedString) {
    let snippet = short_node_snippet(tokens, tree, node);
    let Some((tree, n)) = tree.zip(node) else {
        return (
            diag_msg!("cannot be evaluated at compile time"),
            diag_msg!(
                "ensure every value and type referenced here is known at compile time (not a runtime local or parameter)"
            ),
        );
    };
    let kind = tree.kind(n);
    // Implicit enum variant (`.a` or `.b(42)`) without a known target enum type at comptime.
    let is_implicit_variant_call =
        kind == K::Call && tree.kind(tree.child(n, 0)) == K::ImplicitMember;
    if kind == K::ImplicitMember || is_implicit_variant_call {
        let label = match &snippet {
            Some(s) => diag_msg!("implicit variant " found(s) " has no target enum type at compile time"),
            None => diag_msg!("implicit variant cannot be evaluated without a known target enum type"),
        };
        let help = match &snippet {
            Some(s) => diag_msg!(
                "qualify the enum name explicitly (e.g. " code(format!("MyEnum{s}"))
                ") or give the declaration an explicit type annotation"
            ),
            None => diag_msg!(
                "qualify the enum name explicitly (e.g. " code("MyEnum.variant(...)")
                ") or give the declaration an explicit type annotation"
            ),
        };
        return (label, help);
    }
    if kind == K::ImplicitStruct {
        return (
            diag_msg!("implicit struct literal has no target type at compile time"),
            diag_msg!(
                "name the struct type explicitly (e.g. " code("MyStruct.{ ... }")
                ") or give the declaration an explicit type annotation"
            ),
        );
    }
    if kind == K::Call {
        let label = match &snippet {
            Some(s) => diag_msg!("call " found(s) " cannot be evaluated at compile time"),
            None => diag_msg!("call cannot be evaluated at compile time"),
        };
        return (
            label,
            diag_msg!(
                "ensure the callee and all of its arguments are known at compile time and can run on the compile-time VM"
            ),
        );
    }
    if kind == K::Form {
        return (
            diag_msg!("this expression cannot be evaluated at compile time here"),
            diag_msg!(
                "ensure all values referenced inside it are compile-time known (not runtime locals or parameters)"
            ),
        );
    }
    if matches!(kind, K::Fn | K::Closure) {
        return (
            diag_msg!("closure or function literal cannot be evaluated here"),
            diag_msg!(
                "compile-time positions require a concrete value or type rather than an uncalled closure"
            ),
        );
    }
    if kind == K::KeyPath {
        return (
            diag_msg!("key path cannot be folded without an explicit root type"),
            diag_msg!(
                "write the root type explicitly (e.g. " code("\\MyType.field")
                ") so it can be resolved at compile time"
            ),
        );
    }
    let label = match &snippet {
        Some(s) => diag_msg!(found(s) " cannot be evaluated at compile time"),
        None => diag_msg!("cannot be evaluated at compile time"),
    };
    let help = diag_msg!(
        "ensure every value and type referenced here is known at compile time (not a runtime local or parameter)"
    );
    (label, help)
}

/// A folder's problem as a report.
pub fn fold_report<'e>(
    emitter: &'e Emitter<'e, TokenIndex>,
    tokens: &Tokens,
    tree: Option<&Tree>,
    at: TokenIndex,
    node: Option<NodeId>,
    marker_len: Option<usize>,
    problem: &FoldProblem,
) -> DiagnosticBuilder<'e, TokenIndex> {
    let len = marker_len.unwrap_or_else(|| node_marker_len(tokens, tree, node));
    match problem {
        FoldProblem::UnknownName { name, suggestion } => {
            let label = match suggestion {
                Some(s) => diag_msg!("not found in this scope (did you mean " expected(s) "?)"),
                None => diag_msg!(found(name) " is not declared in this scope"),
            };
            let b = with_primary_label(emitter.error(at, UnknownName::diag(name)), at, len, label);
            did_you_mean(b, tokens, at, suggestion.as_deref())
        }
        FoldProblem::AmbiguousName { name } => with_primary_label(
            emitter.error(at, AmbiguousName::diag(name)),
            at,
            len,
            diag_msg!(found(name) " matches declarations from multiple imported modules"),
        ),
        FoldProblem::NotCompileTime { name } => with_primary_label(
            emitter.error(at, NotCompileTime::diag(name)),
            at,
            len,
            diag_msg!(found(name) " is a runtime binding, not a compile-time constant"),
        ),
        FoldProblem::NotAType => {
            let label = match short_node_snippet(tokens, tree, node) {
                Some(s) => diag_msg!(found(s) " is a value or non-type expression, expected a " expected("type")),
                None => diag_msg!("expected a " expected("type") " here"),
            };
            with_primary_label(emitter.error(at, NotAType::diag()), at, len, label)
        }
        FoldProblem::NeedsVm => {
            let (label, help) = describe_needs_vm(tokens, tree, node);
            let mut diag = NeedsVm::diag();
            diag.help = None;
            with_primary_label(emitter.error(at, diag), at, len, label).help(help)
        }
        FoldProblem::ComptimeFailed(why) => with_primary_label(
            emitter.error(at, ComptimeFailed::diag(why)),
            at,
            len,
            diag_msg!("compile-time evaluation trapped here: " found(why)),
        ),
        FoldProblem::UnknownBuilder { path } => with_primary_label(
            emitter.error(at, UnknownBuilder::diag(path)),
            at,
            len,
            diag_msg!("unknown compiler builtin " found(path)),
        ),
        FoldProblem::WhereFalse { of, why } => {
            let listed = if why.is_empty() { "it doesn't hold for these arguments".to_owned() } else { why.join("\n") };
            with_primary_label(emitter.error(at, WhereFalse::diag(of)), at, len, diag_msg!("refused here"))
                .help(diag_msg!(val(rich_text(&listed))))
        }
        FoldProblem::Tag { what } => with_primary_label(
            emitter.error(at, TagError::diag(what)),
            at,
            len,
            diag_msg!(val(rich_text(what))),
        ),
        FoldProblem::BadArguments { what } => with_primary_label(
            emitter.error(at, BadArguments::diag(what)),
            at,
            len,
            diag_msg!("invalid arguments: expected " val(rich_text(what))),
        ),
        FoldProblem::TooDeep => with_primary_label(
            emitter.error(at, TooDeep::diag()),
            at,
            len,
            diag_msg!("exceeded maximum compile-time recursion depth"),
        ),
        FoldProblem::NotBuiltYet(what) => with_primary_label(
            emitter.error(at, NotCheckedYet::diag(what)),
            at,
            len,
            diag_msg!(val(rich_text(what)) " is not implemented yet"),
        ),
        FoldProblem::ExportGeneric(name) => with_primary_label(
            emitter.error(at, ExportGeneric::diag(name)),
            at,
            len,
            diag_msg!("cannot export/extern generic function " found(name)),
        )
        .help(diag_msg!(
            "export a function with the types written, which calls it: "
            code(format!("@export {name}I32 :: fn(a: i32, b: i32) -> i32 = {name}(a, b)"))
        )),
        FoldProblem::TwoContexts(name) => with_primary_label(
            emitter.error(at, TwoContexts::diag(name)),
            at,
            len,
            diag_msg!("two context parameters"),
        )
        .help(diag_msg!("pass the other one as data: a " code("Context") ", by value")),
        FoldProblem::UnsafeIr(name) => emitter.error(at, UnsafeIr::diag(name)),
        FoldProblem::ContextNotLast(name) => with_primary_label(
            emitter.error(at, ContextNotLast::diag(name)),
            at,
            len,
            diag_msg!("the context parameter comes before another"),
        )
        .help(diag_msg!("move it to the end of the parameter list, where every function takes it")),
        FoldProblem::ExternBody(name) => with_primary_label(
            emitter.error(at, ExternBody::diag(name)),
            at,
            len,
            diag_msg!(code("@import") " function " found(name) " cannot have a body"),
        )
        .help(diag_msg!(
            "remove the body; the declaration describes the foreign signature: "
            code(format!("@import(libc, cc = .c) {name} :: fn(...) -> R"))
        )),
        FoldProblem::ExternLibrary(name) => with_primary_label(
            emitter.error(at, ExternLibrary::diag(name)),
            at,
            len,
            diag_msg!(found(name) " is not declared with " code("@library")),
        )
        .help(diag_msg!(
            "declare a library once and pass it to " code("@import") ": "
            code("libc :: @library(\"c\")") ", then " code("@import(libc)")
        )),
        FoldProblem::ExternArguments(what, help) => with_primary_label(
            emitter.error(at, ExternArguments::diag(what)),
            at,
            len,
            diag_msg!("invalid " code("@import") " argument"),
        )
        .help(rich_text(help)),
        FoldProblem::EnumValueNeeded(variant) => with_primary_label(
            emitter.error(at, EnumValueNeeded::diag(variant)),
            at,
            len,
            diag_msg!(found(variant) " has no value"),
        )
        .help(diag_msg!("write one: " code("name = value"))),
        FoldProblem::EnumValueTwice { variant, first } => with_primary_label(
            emitter.error(at, EnumValueTwice::diag(variant, first)),
            at,
            len,
            diag_msg!("the value of " found(first) " again"),
        )
        .help(diag_msg!("give each variant its own value, so that " code("from") " has one answer")),
        FoldProblem::EnumValuePayload(variant) => with_primary_label(
            emitter.error(at, EnumValuePayload::diag(variant)),
            at,
            len,
            diag_msg!("a payload here"),
        )
        .help(diag_msg!("remove the payload, or the type after " code("enum:"))),
        FoldProblem::EnumValueType { variant, ty } => with_primary_label(
            emitter.error(at, EnumValueType::diag(variant, ty)),
            at,
            len,
            diag_msg!("expected a " expected(ty) " constant"),
        )
        .help(diag_msg!("the value is computed while compiling, from literals and constants")),
        FoldProblem::EnumOpenValue(ty) => with_primary_label(
            emitter.error(at, EnumOpenValue::diag(ty)),
            at,
            len,
            diag_msg!("open, but backed by " found(ty)),
        )
        .help(diag_msg!("an open enum accepts any integer of its tag type: back it with an integer")),
        FoldProblem::NotATrait(name) => with_primary_label(
            emitter.error(at, NotATrait::diag(name)),
            at,
            len,
            diag_msg!(found(name) " is not a trait"),
        )
        .help(diag_msg!(
            "list traits after " code(":") " — either trait refinement ("
            code("Ord :: trait: Eq, Hash { ... }") ") or conformance ("
            code("extend Point: Eq, Hash { ... }") ")"
        )),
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
            let summary = what.join("; ");
            with_primary_label(
                emitter.error(at, MissingMembers::diag(ty, tr, &summary)),
                at,
                len,
                diag_msg!(code(ty) " is missing required items for trait " expected(tr)),
            )
            .help(rich_text(&help.join("\n")))
        }
        FoldProblem::LibraryName => with_primary_label(
            emitter.error(at, LibraryName::diag()),
            at,
            len,
            diag_msg!("expected a non-empty string library name"),
        )
        .help(diag_msg!(
            "write " code("libc :: @library(\"c\")") " using a library name (" code("c") ", " code("m") ") or path"
        )),
        FoldProblem::ExportName => with_primary_label(
            emitter.error(at, ExportName::diag()),
            at,
            len,
            diag_msg!("expected a non-empty string symbol name"),
        )
        .help(diag_msg!(
            code("@export(\"my_add\") add :: fn(...)") " exports as " code("my_add") "; bare " code("@export") " keeps the function's own name"
        )),
        FoldProblem::ExportArguments(what, help) => with_primary_label(
            emitter.error(at, ExportArguments::diag(what)),
            at,
            len,
            diag_msg!("invalid " code("@export") " argument"),
        )
        .help(rich_text(help)),
        FoldProblem::PinnedCopyConflict(name) => with_primary_label(
            emitter.error(at, PinnedCopyConflict::diag(name)),
            at,
            len,
            diag_msg!(found(name) " cannot be both " code("Copy") " and " code("~Move")),
        ),
        FoldProblem::TraitParamNeedsSome { name, is_trait } => {
            let kind = if *is_trait { "trait" } else { "type predicate" };
            let help = if *is_trait {
                diag_msg!(
                    "write " code(format!("some {name}")) " for static generic dispatch, or "
                    code(format!("Dyn({name})")) " for dynamic dispatch"
                )
            } else {
                diag_msg!("write " code(format!("some {name}")) " for a predicate-bounded generic parameter")
            };
            let fix = insert_before(tokens, at, "some ", format!("add `some` before `{name}`"));
            with_primary_label(
                emitter.error(at, TraitParamNeedsSome::diag(kind, name)),
                at,
                len,
                diag_msg!("missing " expected("some") " before " val(kind) " " code(name)),
            )
            .help(help)
            .fix(fix)
        }
        FoldProblem::SomeNeedsBound { ty } => with_primary_label(
            emitter.error(at, SomeNeedsBound::diag(ty)),
            at,
            len,
            diag_msg!(found(ty) " is not a trait or type predicate"),
        ),
        FoldProblem::UnexpectedTraitMember { detail, help } => with_primary_label(
            emitter.error(at, UnexpectedTraitMember::diag(detail)),
            at,
            len,
            diag_msg!("not declared by any trait in this " code("extend") " block"),
        )
        .help(rich_text(help)),
        FoldProblem::InvalidDropAttr { message, found_label, help, note, fix } => {
            let mut diag = InvalidDropAttr::diag("");
            diag.message = message.clone();
            let mut b = with_primary_label(
                emitter.error(at, diag),
                at,
                len,
                found_label.clone(),
            );
            if let Some((note_at, note_node, note_msg)) = note {
                b = b.note_at_loc(*note_at, note_msg.clone());
                let nlen = node_marker_len(tokens, tree, *note_node);
                if nlen > 0 {
                    b = b.set_label_marker_len(nlen);
                }
            }
            b = b.help(help.clone());
            if let Some(fix) = fix {
                b = b.fix(fix.clone());
            }
            b
        }
        FoldProblem::InvalidCopyDecl { message, found_label, help, note, fix } => {
            let mut diag = InvalidCopyDecl::diag("");
            diag.message = message.clone();
            let mut b = with_primary_label(
                emitter.error(at, diag),
                at,
                len,
                found_label.clone(),
            );
            if let Some((note_at, note_node, note_msg)) = note {
                b = b.note_at_loc(*note_at, note_msg.clone());
                let nlen = node_marker_len(tokens, tree, *note_node);
                if nlen > 0 {
                    b = b.set_label_marker_len(nlen);
                }
            }
            b = b.help(help.clone());
            if let Some(fix) = fix {
                b = b.fix(fix.clone());
            }
            b
        }
    }
}
