//! Emitting checker diagnostics in source order, once per location.

use dark_lang_adt::atomic_stack::AtomicStack;

use dark_lang_common::lexer::token_buffer::{
    SourceBufferDiagnosticConverter, TokenDiagnosticConverter, TokenIndex,
};
use dark_lang_diagnostics::annotated_string::AnnotatedString;
use dark_lang_diagnostics::basic::{Diagnostic, DiagnosticBuilder, DiagnosticBuilderContext, Fix};
use dark_lang_diagnostics::consumer::Consumer;
use dark_lang_diagnostics::converter::LocationConverter;
use dark_lang_diagnostics::diag_msg;
use dark_lang_diagnostics::emitter::Emitter;
use dark_lang_diagnostics::errors::diganostic_error::{
    AmbiguousOverload, BadArgMode, BadArguments, BadMeasure, BadPositionalParam, BreakValues, InvariantFieldWrite, OldValue, PostNamesMoved,
    ClosureCaptureNotAllowed, ClosureEscape, ClosureModeViolation, ClosureNeedsTypes,
    ContinueBlock, DeferEscape, GpuOnly, GpuUnsupportedType, IndexOutOfBounds, InterpIntoStr, IsBindingHere, NotCompileTime, NotInCheck, IrAttribute, MissingReturn, IrSpread, NoFallback, InoutBinderOnPlace, HandlerName, ErrorName, RunReadsLocal, NoContextHere,
    AmbiguousResult, CtIfUnknown, IsMatchesAll, NeedsUnsafe, NotAPrefix, NotASuffix, NotAPointer, NotIndexable, OutsideLoop, UnknownLabel, LiteralDoesntFit, MemberNeedsType,
    MissingField, NoDefaultType, NoOverload, NoSuchField, NoVariant, NotAValue, NotAssignable,
    NotCallable, NotCheckedYet, NotExhaustive, NotIterable, PatternMismatch, PayloadCount,
    PinnedMove, PrivateField, ValueTypeMismatch,
};
use dark_lang_diagnostics::span::Span;

use super::Problem;
use crate::comptime::expansion::ExpansionConverter;
use crate::ids::FileId;
use crate::report::{did_you_mean, fold_report, rich_text, with_primary_label};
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
pub(super) struct CaptureConsumer(AtomicStack<Diagnostic>);

impl CaptureConsumer {
    pub(super) fn take(&self) -> Vec<Diagnostic> {
        self.0.take_all()
    }
}

impl Consumer for CaptureConsumer {
    fn consume(&self, d: Diagnostic) -> std::io::Result<()> {
        self.0.push(d);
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
                let tree = s.sources.get(file).tree.get();
                let converter = TokenDiagnosticConverter::new(tokens);
                let emitter = Emitter::with_registry(&s.consumer, &converter, s.codes.clone());
                checked_report(&emitter, tokens, tree, at, *inner)
                    .note(diag_msg!(
                        "in expansion of " code(&macro_name) " at " code(format!("{exp_path}:{err_line}:{err_col}"))
                    ))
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
                        diag_msg!(
                            "expanded code from " code(&macro_name)
                            " (" code(format!("{caller_name}:{caller_line}:{caller_col}")) ")"
                        ),
                    )
                    .emit()
                    .expect("emits");
            }
            continue;
        }
        let tree = s.sources.get(file).tree.get();
        let converter = TokenDiagnosticConverter::new(tokens);
        let emitter = Emitter::with_registry(&s.consumer, &converter, s.codes.clone());
        checked_report(&emitter, tokens, tree, at, p).emit().expect("emits");
    }
}

enum Extra {
    Help(AnnotatedString),
    Fixed(Fix),
    Note(TokenIndex, AnnotatedString),
    PlainNote(AnnotatedString),
    ExpectedAt(TokenIndex, usize, AnnotatedString),
}

/// A checker's problem as a report, with full-node underlines, inline primary labels, rich text,
/// notes, help, and fix-its.
fn checked_report<'e>(
    emitter: &'e Emitter<'e, TokenIndex>,
    tokens: &Tokens,
    tree: Option<&Tree>,
    at: TokenIndex,
    mut p: Problem,
) -> DiagnosticBuilder<'e, TokenIndex> {
    let mut extras: Vec<Extra> = Vec::new();
    let mut marker_len: usize = 0;
    let mut custom_found: Option<AnnotatedString> = None;

    // Peel wrapper layers so `marker_len`, `custom_found`, and `has_help` are known before
    // building the base diagnostic (preventing duplicate labels and keeping widths in sync).
    loop {
        match p {
            Problem::Help(inner, help) => {
                extras.push(Extra::Help(help));
                p = *inner;
            }
            Problem::Fixed(inner, fix) => {
                extras.push(Extra::Fixed(fix));
                p = *inner;
            }
            Problem::Note(inner, note_at, note) => {
                extras.push(Extra::Note(note_at, note));
                p = *inner;
            }
            Problem::PlainNote(inner, note) => {
                extras.push(Extra::PlainNote(note));
                p = *inner;
            }
            Problem::ExpectedAt(inner, exp_at, len, msg) => {
                extras.push(Extra::ExpectedAt(exp_at, len, msg));
                p = *inner;
            }
            Problem::FoundLabel(inner, msg) => {
                if custom_found.is_none() {
                    custom_found = Some(msg);
                }
                p = *inner;
            }
            Problem::MarkerLen(inner, len) => {
                if marker_len == 0 && len > 0 {
                    marker_len = len;
                }
                p = *inner;
            }
            Problem::InExpansion { inner, .. } => {
                p = *inner;
            }
            other => {
                p = other;
                break;
            }
        }
    }
    extras.reverse();
    let has_help = extras.iter().any(|e| matches!(e, Extra::Help(_)));

    let mut attach = |b: DiagnosticBuilder<'e, TokenIndex>, default_label: AnnotatedString| {
        let label = custom_found.take().unwrap_or(default_label);
        with_primary_label(b, at, marker_len, label)
    };

    let mut b = match p {
        Problem::Diagnostic(diag) => DiagnosticBuilder::from_diagnostic(emitter, *diag),
        Problem::Fold(fp) => {
            let b = fold_report(
                emitter,
                tokens,
                tree,
                at,
                None,
                (marker_len > 0).then_some(marker_len),
                &fp,
            );
            b
        }
        Problem::Custom(d) => emitter.error(at, d.message.as_ref()),
        Problem::Mismatch { expected, found } => {
            let mut b = attach(
                emitter.error(at, ValueTypeMismatch::diag(&expected, &found)),
                diag_msg!("expected " expected(&expected) ", found " found(&found)),
            );
            if !has_help {
                if found == "no value" || found == "()" {
                    b = b.help(diag_msg!(
                        "this expression produces no value; return or evaluate a value of type " expected(&expected)
                    ));
                } else if found == "type" {
                    b = b.help(diag_msg!(
                        "found a type expression where a value of type " expected(&expected) " is required"
                    ));
                }
            }
            b
        }
        Problem::NotCallable(name) => {
            let mut b = attach(
                emitter.error(at, NotCallable::diag(&name)),
                diag_msg!(found(&name) " is not a function or callable value"),
            );
            if !has_help {
                b = b.help(diag_msg!(
                    "only functions, closures, and callable types can be called with " code("(...)")
                ));
            }
            b
        }
        Problem::NotCheckedYet(what) => attach(
            emitter.error(at, NotCheckedYet::diag(&what)),
            diag_msg!(val(rich_text(&what)) " is not supported by the checker yet"),
        ),
        Problem::DoesntFit { value, ty } => attach(
            emitter.error(at, LiteralDoesntFit::diag(&value, &ty)),
            diag_msg!("literal " found(&value) " is out of range for " expected(&ty)),
        ),
        Problem::IndexOutOfBounds { index, len } => {
            let idx_s = index.to_string();
            let mut b = attach(
                emitter.error(at, IndexOutOfBounds::diag(&idx_s, len)),
                diag_msg!("index " found(&idx_s) " is outside " expected(format!("0..{len}"))),
            );
            if !has_help {
                b = b.help(if len == 0 {
                    diag_msg!("an empty array has no valid indices")
                } else {
                    diag_msg!("valid indices for this array are " expected(format!("0..={}", len - 1)))
                });
            }
            b
        }
        Problem::NoDefault(path) => attach(
            emitter.error(at, NoDefaultType::diag(path)),
            diag_msg!("cannot infer a default type for this literal"),
        ),
        Problem::NotAValue(name) => attach(
            emitter.error(at, NotAValue::diag(&name)),
            diag_msg!(found(&name) " does not evaluate to a runtime value here"),
        ),
        Problem::InvariantFieldWrite(field, ty) => attach(
            emitter.error(at, InvariantFieldWrite::diag(&field, &ty)),
            diag_msg!("written outside its package"),
        ),
        Problem::Old(why) => attach(emitter.error(at, OldValue::diag(why)), diag_msg!("this `old`")),
        Problem::Measure(ty) => attach(emitter.error(at, BadMeasure::diag(&ty)), diag_msg!("not an unsigned integer")),
        Problem::PostNamesMoved(name) => attach(emitter.error(at, PostNamesMoved::diag(&name)), diag_msg!("moved into the function")),
        Problem::Arguments(what) => attach(
            emitter.error(at, BadArguments::diag(&what)),
            diag_msg!("expected " val(rich_text(&what))),
        ),
        Problem::NoOverload { what, args } => {
            let mut b = attach(
                emitter.error(at, NoOverload::diag(&what, &args)),
                diag_msg!("no matching overload of " val(rich_text(&what)) " for " found(&args)),
            );
            if !has_help {
                b = b.help(diag_msg!(
                    "check the argument count and types, or convert arguments explicitly with "
                    code(".to(...)")
                ));
            }
            b
        }
        Problem::NeedsType(what) => attach(
            emitter.error(at, MemberNeedsType::diag(&what)),
            diag_msg!("cannot infer target type for " found(&what)),
        ),
        Problem::ClosureNeedsTypes => {
            let mut b = attach(
                emitter.error(at, ClosureNeedsTypes::diag()),
                diag_msg!("closure parameter types cannot be inferred here"),
            );
            if !has_help {
                b = b.help(diag_msg!(
                    "annotate parameter types explicitly (e.g. " code("{ |x: i32| ... }")
                    ") or pass the closure where a function type is expected"
                ));
            }
            b
        }
        Problem::NotIterable(ty) => {
            let mut b = attach(
                emitter.error(at, NotIterable::diag(&ty)),
                diag_msg!(found(&ty) " does not conform to " expected("Iterator")),
            );
            if !has_help {
                b = b.help(diag_msg!(
                    code("for") " loops require a range, slice, array, or a type implementing " code("Iterator")
                ));
            }
            b
        }
        Problem::NotExhaustive(missing) => {
            let mut b = attach(
                emitter.error(at, NotExhaustive::diag(&missing)),
                diag_msg!("missing " code("match") " case(s): " val(rich_text(&missing))),
            );
            if !has_help {
                b = b.help(diag_msg!(
                    "handle " val(rich_text(&missing)) " explicitly, or add a wildcard arm " code("_ => ...")
                ));
            }
            b
        }
        Problem::PatternMismatch(ty) => {
            let mut b = attach(
                emitter.error(at, PatternMismatch::diag(&ty)),
                diag_msg!("pattern does not match value of type " expected(&ty)),
            );
            if !has_help {
                b = b.help(diag_msg!(
                    "write a pattern compatible with " expected(&ty) ", or use " code("_") " to match any value"
                ));
            }
            b
        }
        Problem::PayloadCount { variant, expected, found } => {
            let mut b = attach(
                emitter.error(at, PayloadCount::diag(&variant, expected, found)),
                diag_msg!(
                    code(&variant) " takes " expected(expected) " payload value(s), found " found(found)
                ),
            );
            if !has_help {
                b = b.help(if expected == 0 {
                    diag_msg!(code(&variant) " carries no payload; drop the parentheses")
                } else {
                    diag_msg!("supply exactly " expected(expected) " value(s) for " code(&variant))
                });
            }
            b
        }
        Problem::MissingField { name, ty } => {
            let mut b = attach(
                emitter.error(at, MissingField::diag(&name, &ty)),
                diag_msg!("missing required field " expected(&name) " of " code(&ty)),
            );
            if !has_help {
                b = b.help(diag_msg!(
                    "add " code(format!("{name} = ...")) " to this struct literal, or spread a base value with " code("..base")
                ));
            }
            b
        }
        Problem::NoField { name, ty, suggestion } => {
            let label = match &suggestion {
                Some(s) => diag_msg!("no field " found(&name) " on " code(&ty) " (did you mean " expected(s) "?)"),
                None => diag_msg!("no field " found(&name) " on " code(&ty)),
            };
            let b = attach(emitter.error(at, NoSuchField::diag(&name, &ty)), label);
            did_you_mean(b, tokens, at, suggestion.as_deref())
        }
        Problem::NotAssignable(what) => attach(
            emitter.error(at, NotAssignable::diag(&what)),
            diag_msg!(found(&what) " is not a mutable place"),
        ),
        Problem::NoVariant { name, ty, suggestion } => {
            let label = match &suggestion {
                Some(s) => diag_msg!("no variant " found(&name) " on " code(&ty) " (did you mean " expected(s) "?)"),
                None => diag_msg!("no variant " found(&name) " on " code(&ty)),
            };
            let b = attach(emitter.error(at, NoVariant::diag(&name, &ty)), label);
            did_you_mean(b, tokens, at, suggestion.as_deref())
        }
        Problem::Ambiguous(what) => attach(
            emitter.error(at, AmbiguousOverload::diag(&what)),
            diag_msg!("multiple overloads of " val(rich_text(&what)) " match equally well"),
        ),
        Problem::OutsideLoop(what) => {
            let mut b = attach(
                emitter.error(at, OutsideLoop::diag(what)),
                diag_msg!(code(what) " has no enclosing loop"),
            );
            if !has_help {
                b = b.help(diag_msg!(
                    "use " code(what) " inside a " code("for") ", " code("while") ", or " code("loop")
                    " — or label an enclosing block for " code("break .label")
                ));
            }
            b
        }
        Problem::MustTailPosition(what) => {
            attach(
                emitter.error(at, dark_lang_diagnostics::errors::diganostic_error::BadArguments::diag(what)),
                diag_msg!(found(what)),
            )
        }
        Problem::DeferEscape(what) => {
            let mut b = attach(
                emitter.error(at, DeferEscape::diag(what)),
                diag_msg!(code(what) " cannot escape a " code("defer")),
            );
            if !has_help {
                b = b.help(diag_msg!(
                    "the enclosing scope is already exiting; handle control flow locally inside " code("defer")
                ));
            }
            b
        }
        Problem::UnknownLabel { name, suggestion } => {
            let label = match &suggestion {
                Some(s) => diag_msg!("no enclosing label " found(&name) " (did you mean " expected(s) "?)"),
                None => diag_msg!("no enclosing loop or block labeled " found(&name)),
            };
            let b = attach(emitter.error(at, UnknownLabel::diag(&name)), label);
            did_you_mean(b, tokens, at, suggestion.as_deref())
        }
        Problem::ContinueBlock(name) => {
            let mut b = attach(
                emitter.error(at, ContinueBlock::diag(&name)),
                diag_msg!(code(&name) " refers to a block, not a loop"),
            );
            if !has_help {
                b = b.help(diag_msg!(
                    "use " code(format!("break {name}")) " to exit a labeled block, or target a loop label with " code("continue")
                ));
            }
            b
        }
        Problem::BreakValues => {
            let mut b = attach(
                emitter.error(at, BreakValues::diag()),
                diag_msg!("inconsistent " code("break") " values in this loop"),
            );
            if !has_help {
                b = b.help(diag_msg!(
                    "either give every " code("break") " a value of the same type, or omit values on all of them"
                ));
            }
            b
        }
        Problem::IsBindingHere { name, where_ } => {
            let mut b = attach(
                emitter.error(at, IsBindingHere::diag(&name, where_)),
                diag_msg!(code(&name) " is not guaranteed to be bound along this path"),
            );
            if !has_help {
                b = b.help(diag_msg!(
                    "bindings introduced by " code("is") " are only in scope where the pattern is guaranteed to match"
                ));
            }
            b
        }
        Problem::IrSpread(why) => {
            let mut b = attach(emitter.error(at, IrSpread::diag(&why)), diag_msg!("spread here"));
            if !has_help {
                b = b.help(diag_msg!("write a named tuple or a struct known while compiling: " code("..(fastmath = \"nsz\")")));
            }
            b
        }
        Problem::NoFallback(ty) => attach(emitter.error(at, NoFallback::diag(&ty)), diag_msg!("no value to fall back from")),
        Problem::ErrorName(why) => attach(emitter.error(at, ErrorName::diag(&why)), diag_msg!("no error to name")),
        Problem::InoutBinder => attach(emitter.error(at, InoutBinderOnPlace::diag()), diag_msg!("here")),
        Problem::HandlerName(why) => attach(emitter.error(at, HandlerName::diag(&why)), diag_msg!("here")),
        Problem::MissingReturn(ty) => {
            let mut b = attach(emitter.error(at, MissingReturn::diag(&ty)), diag_msg!("control can go on past here"));
            if !has_help {
                b = b.help(diag_msg!("end every path with " code("return") ", or write the body as " code("= expression")));
            }
            b
        }
        Problem::IrAttribute(name) => {
            let mut b = attach(
                emitter.error(at, IrAttribute::diag(&name)),
                diag_msg!("an attribute is part of the instruction, not a value it takes"),
            );
            if !has_help {
                b = b.help(diag_msg!("use a constant or a " code("$") " parameter, or bind it as a value with " code("%")));
            }
            b
        }
        Problem::NotInCheck => emitter.error(at, NotInCheck::diag()),
        Problem::NotCompileTime(name) => {
            let mut b = attach(
                emitter.error(at, NotCompileTime::diag(&name)),
                diag_msg!(found(&name) " is a runtime value, and this parameter is " code("$") ": known while compiling"),
            );
            if !has_help {
                b = b.help(diag_msg!(
                    "pass a constant, or declare the parameter " code("$$") " to take either"
                ));
            }
            b
        }
        Problem::NoContextHere(name) => emitter
            .error(at, NoContextHere::diag(&name))
            .help(diag_msg!("call it from a Dark function, or give this one the " code("dark") " convention")),
        Problem::GpuOnly(name) => emitter
            .error(at, GpuOnly::diag(&name))
            .help(diag_msg!("call it inside a " code("fn.gpu") " function or a " code("gpu.launch { ... }") " block")),
        Problem::GpuUnsupportedType { ty, reason, help } => emitter
            .error(at, GpuUnsupportedType::diag(&ty, reason))
            .help(diag_msg!(val(help))),
        Problem::RunReadsLocal(name) => {
            let mut b = attach(
                emitter.error(at, RunReadsLocal::diag(&name)),
                diag_msg!("runtime local " found(&name) " cannot be read inside " code("#run")),
            );
            if !has_help {
                b = b.help(diag_msg!(
                    "declare " code(&name) " as a compile-time constant (" code("::")
                    ") or pass compile-time values into " code("#run")
                ));
            }
            b
        }
        Problem::NeedsUnsafe(what) => {
            let mut b = attach(
                emitter.error(at, NeedsUnsafe::diag(what)),
                diag_msg!(val(rich_text(what)) " requires an " expected("unsafe") " block"),
            );
            if !has_help {
                b = b.help(diag_msg!(
                    "wrap the operation in " code("unsafe { ... }") " after verifying its safety invariants"
                ));
            }
            b
        }
        Problem::NotAPointer(ty) => {
            let mut b = attach(
                emitter.error(at, NotAPointer::diag(&ty)),
                diag_msg!("cannot dereference value of non-pointer type " found(&ty)),
            );
            if !has_help {
                b = b.help(diag_msg!(
                    code(".*") " requires a type implementing " code("Deref")
                ));
            }
            b
        }
        Problem::NotIndexable(ty) => {
            let mut b = attach(
                emitter.error(at, NotIndexable::diag(&ty)),
                diag_msg!(found(&ty) " cannot be indexed with " code("[...]")),
            );
            if !has_help {
                b = b.help(diag_msg!(
                    "indexing requires an array, slice, string, or a type implementing " code("Index")
                ));
            }
            b
        }
        Problem::InterpIntoStr => {
            let mut b = attach(
                emitter.error(at, InterpIntoStr::diag()),
                diag_msg!("interpolated string with runtime values cannot be a static " expected("str")),
            );
            if !has_help {
                b = b.help(diag_msg!(
                    "use an owned " code("String") " type (or ensure all interpolated expressions are compile-time constants)"
                ));
            }
            b
        }
        Problem::IsMatchesAll(name) => {
            let mut b = attach(
                emitter.error(at, IsMatchesAll::diag(&name)),
                diag_msg!("irrefutable binding " found(&name) " always matches"),
            );
            if !has_help {
                b = b.help(diag_msg!(
                    "to compare against an existing variable use " code("==") ", or match an enum variant with " code(".variant")
                ));
            }
            b
        }
        Problem::CtIfUnknown => {
            let mut b = attach(
                emitter.error(at, CtIfUnknown::diag()),
                diag_msg!("condition is not known at compile time"),
            );
            if !has_help {
                b = b.help(diag_msg!(
                    "use a regular runtime " code("if") " for runtime conditions, or pass a compile-time constant / " code("$") " parameter to " code("#if")
                ));
            }
            b
        }
        Problem::NotASuffix(name) => {
            let mut b = attach(
                emitter.error(at, NotASuffix::diag(&name)),
                diag_msg!("unknown literal suffix " found(&name)),
            );
            if !has_help {
                b = b.help(diag_msg!(
                    "use a numeric type suffix (e.g. " code("u8") ", " code("i64") ", " code("f32")
                    ") or declare a custom suffix with " code("fn.suffix")
                ));
            }
            b
        }
        Problem::NotAPrefix(name) => {
            let mut b = attach(
                emitter.error(at, NotAPrefix::diag(&name)),
                diag_msg!("unknown string prefix " found(&name)),
            );
            if !has_help {
                b = b.help(diag_msg!(
                    "use a built-in prefix like " code("f\"...\"") " or declare a custom prefix with " code("fn.prefix")
                ));
            }
            b
        }
        Problem::AmbiguousResult(what, results) => {
            let mut b = attach(
                emitter.error(at, AmbiguousResult::diag(&what, &results)),
                diag_msg!("return type cannot be inferred from context"),
            );
            if !has_help {
                b = b.help(diag_msg!(
                    "add a type annotation (e.g. " code("x: T = ...") ") to pick among " val(rich_text(&results))
                ));
            }
            b
        }
        Problem::PinnedMove(ty) => attach(
            emitter.error(at, PinnedMove::diag(&ty)),
            diag_msg!("cannot move or copy " code("~Move") " type " found(&ty)),
        ),
        Problem::BadArgMode(detail) => attach(
            emitter.error(at, BadArgMode::diag(&detail)),
            diag_msg!("invalid parameter/argument mode here"),
        ),
        Problem::BadPositionalParam(detail) => attach(
            emitter.error(at, BadPositionalParam::diag(&detail)),
            diag_msg!("invalid positional closure parameter here"),
        ),
        Problem::ClosureCaptureNotAllowed(detail) => attach(
            emitter.error(at, ClosureCaptureNotAllowed::diag(&detail)),
            diag_msg!("capture is not allowed here"),
        ),
        Problem::ClosureModeViolation(detail) => attach(
            emitter.error(at, ClosureModeViolation::diag(&detail)),
            diag_msg!("capture mode conflict here"),
        ),
        Problem::ClosureEscape(detail) => attach(
            emitter.error(at, ClosureEscape::diag(&detail)),
            diag_msg!("closure cannot escape this scope"),
        ),
        Problem::PrivateField(detail) => attach(
            emitter.error(at, PrivateField::diag(&detail)),
            diag_msg!("field is not visible in this scope"),
        ),
        // Already peeled above:
        Problem::Help(..)
        | Problem::Fixed(..)
        | Problem::Note(..)
        | Problem::PlainNote(..)
        | Problem::ExpectedAt(..)
        | Problem::FoundLabel(..)
        | Problem::MarkerLen(..)
        | Problem::InExpansion { .. } => unreachable!("wrapper peeled above"),
    };

    for extra in extras {
        b = match extra {
            Extra::Help(h) => b.help(h),
            Extra::Fixed(fix) => b.fix(fix),
            Extra::Note(note_at, note) => b.note_at_loc(note_at, note),
            Extra::PlainNote(note) => b.note(note),
            Extra::ExpectedAt(exp_at, len, msg) => {
                let b = b.expected_at_loc(exp_at, msg);
                if len > 0 { b.set_label_marker_len(len) } else { b }
            }
        };
    }
    b
}
