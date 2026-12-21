//! CST-driven syntax highlighting for Dark (`.dk`) source files.
//!
//! Uses the real Dark lexer (`syntax::lex`) and lossless CST (`syntax::parse`) so comments,
//! strings, numbers, attributes, keywords, and every type position are classified from the
//! actual syntax tree rather than a hardcoded word list.

use std::sync::{Arc, OnceLock};

use dark_lang_common::{
    cst::CstChild,
    index::Index,
    lexer::{
        source_manager::SourceManager,
        token::Tok,
        token_buffer::{TokenIndex, TokenKind},
    },
    value_store::SharedValueStores,
};
use dark_lang_diagnostics::{
    basic::Diagnostic,
    code_registry::DiagnosticCodeRegistry,
    consumer::Consumer,
};

use super::{
    forms::Forms,
    lex::{Tokens, lex},
    ops::Operators,
    parse::{ParseCx, Words, parse},
    tree::{NodeId, NodeKind as K, Tree},
};
use crate::vm::CompileVm;

/// Syntax highlight category for a source span.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HighlightKind {
    Plain,
    Keyword,
    Type,
    String,
    Number,
    Comment,
    Attr,
}

struct DiscardConsumer;

impl Consumer for DiscardConsumer {
    fn consume(&self, _diagnostic: Diagnostic) -> std::io::Result<()> {
        Ok(())
    }
}

/// Highlights a Dark source file using the real lexer and CST, returning one vector of
/// `(line_byte_start, line_byte_end, HighlightKind)` spans per 0-based line.
pub fn highlight_lines(source_text: &str) -> Vec<Vec<(usize, usize, HighlightKind)>> {
    let line_starts = compute_line_starts(source_text);
    let line_count = line_starts.len();
    let mut per_line: Vec<Vec<(usize, usize, HighlightKind)>> = vec![Vec::new(); line_count];

    if source_text.is_empty() {
        return per_line;
    }

    let stores = Arc::new(SharedValueStores::new());
    let source = Arc::new(SourceManager::from_string("<highlight>", source_text.to_owned()));
    let consumer: Arc<dyn Consumer> = Arc::new(DiscardConsumer);
    static CODES: OnceLock<Arc<DiagnosticCodeRegistry>> = OnceLock::new();
    let codes = Arc::clone(CODES.get_or_init(|| {
        let reg = DiagnosticCodeRegistry::new();
        dark_lang_diagnostics::errors::diganostic_error::register_all_codes(&reg);
        Arc::new(reg)
    }));
    let tokens = lex(stores.clone(), &source, consumer.clone(), codes.clone());
    let ops = Operators::default();
    let words = Words::new(&stores);
    let forms = Arc::new(Forms::default());
    let vm = CompileVm::new(stores.clone());
    let (tree, _) = parse(
        &tokens,
        ParseCx {
            ops: &ops,
            words: &words,
            forms: &forms,
            import_groups: &[],
            vm: &vm,
            consumer,
            codes,
        },
    );

    let mut raw_spans: Vec<(usize, usize, HighlightKind)> = Vec::new();

    // 1. All comments from the lexer (line, doc, and multi-line block comments).
    for c in &tokens.comments {
        let s = (c.span.start_u32() as usize).min(source_text.len());
        let e = (c.span.end_u32() as usize).min(source_text.len());
        if s < e {
            raw_spans.push((s, e, HighlightKind::Comment));
        }
    }

    // 2. Walk the lossless CST to classify every token by its syntactic role.
    let root = tree.root();
    if root.is_valid() {
        walk_node(&tree, &tokens, root, false, false, &mut raw_spans);
    }

    // 3. Sort spans by start offset and split across line boundaries.
    raw_spans.sort_by_key(|&(s, e, _)| (s, e));
    for (s, e, kind) in raw_spans {
        if kind == HighlightKind::Plain || s >= e {
            continue;
        }
        push_span_split(&line_starts, source_text, s, e, kind, &mut per_line);
    }

    per_line
}

fn compute_line_starts(text: &str) -> Vec<usize> {
    let mut starts = vec![0usize];
    for (i, b) in text.bytes().enumerate() {
        if b == b'\n' {
            starts.push(i + 1);
        }
    }
    starts
}

fn push_span_split(
    line_starts: &[usize],
    text: &str,
    start: usize,
    end: usize,
    kind: HighlightKind,
    per_line: &mut [Vec<(usize, usize, HighlightKind)>],
) {
    let mut pos = start;
    while pos < end {
        let line_idx = match line_starts.binary_search(&pos) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        };
        let line_start = line_starts[line_idx];
        let next_line_start = line_starts.get(line_idx + 1).copied().unwrap_or(text.len());
        let mut line_end = next_line_start;
        if line_end > line_start && text.as_bytes()[line_end - 1] == b'\n' {
            line_end -= 1;
        }
        if line_end > line_start && text.as_bytes()[line_end - 1] == b'\r' {
            line_end -= 1;
        }
        let seg_end = end.min(line_end);
        if pos < seg_end {
            per_line[line_idx].push((pos - line_start, seg_end - line_start, kind));
        }
        if next_line_start <= pos {
            break;
        }
        pos = next_line_start;
    }
}

fn token_byte_span(tokens: &Tokens, tok: TokenIndex) -> Option<(usize, usize)> {
    let start = tokens.get_token_offset(tok) as usize;
    let len = tokens.get_token_text(tok).len();
    if len == 0 {
        None
    } else {
        Some((start, start + len))
    }
}

fn is_keyword_owner(k: K) -> bool {
    matches!(
        k,
        K::Fn
            | K::Struct
            | K::Enum
            | K::Union
            | K::Trait
            | K::Extend
            | K::Rewrite
            | K::Return
            | K::Yield
            | K::Break
            | K::Continue
            | K::Defer
            | K::Unsafe
            | K::Scoped
            | K::Use
            | K::UseSyntax
            | K::UseExport
            | K::LetElse
            | K::ConstElse
            | K::Is
            | K::NotIs
            | K::SomeType
            | K::WithMode
            | K::WithFrom
            | K::Where
            | K::Within
            | K::MoveClosure
            | K::Run
            | K::Insert
            | K::Quote
            | K::TokenQuote
            | K::Form
            | K::UsingField
    )
}

fn is_control_word(w: &str) -> bool {
    matches!(w, "if" | "else" | "for" | "while" | "loop" | "match" | "and" | "or" | "not")
}

fn is_prim_or_simd_type(w: &str) -> bool {
    let pos_digits = |s: &str| {
        !s.is_empty() && s.as_bytes()[0] != b'0' && s.bytes().all(|b| b.is_ascii_digit())
    };
    if matches!(w, "bool" | "str" | "char" | "usize" | "isize" | "bf16" | "never") {
        return true;
    }
    match w.as_bytes().first() {
        Some(b'i' | b'u') if pos_digits(&w[1..]) => return true,
        Some(b'f') if matches!(&w[1..], "16" | "32" | "64" | "128") => return true,
        _ => {}
    }
    if let Some((elem, lanes)) = w.split_once('x')
        && pos_digits(lanes)
    {
        return matches!(elem, "bool" | "f16" | "bf16" | "f32" | "f64" | "f128")
            || (matches!(elem.as_bytes().first(), Some(b'i' | b'u')) && pos_digits(&elem[1..]));
    }
    false
}

fn child_is_type_slot(parent: K, node_idx: usize) -> bool {
    match parent {
        K::FnType
        | K::SomeType
        | K::ArrayType
        | K::SliceType
        | K::TensorType
        | K::VecType
        | K::Binder
        | K::BakeBinder
        | K::Supers => true,
        K::Var | K::Const => node_idx == 2,
        K::Param | K::VariadicParam | K::ParamSplice => node_idx == 3,
        K::Field | K::CtField | K::UsingField => node_idx == 2,
        K::Fn | K::Closure | K::MoveClosure | K::Handler => node_idx == 2,
        K::ClosureParam | K::Ascribe | K::TupleField => node_idx == 1,
        K::StructLit | K::PatStruct | K::Extend | K::Within => node_idx == 0,
        K::Enum | K::IrParam => node_idx == 2,
        _ => false,
    }
}

fn walk_node(
    tree: &Tree,
    tokens: &Tokens,
    node: NodeId,
    in_type: bool,
    in_attr: bool,
    out: &mut Vec<(usize, usize, HighlightKind)>,
) {
    let k = tree.kind(node);
    let node_in_attr =
        in_attr || matches!(k, K::Attr | K::Attrs | K::MetaAttrs | K::Directive | K::HashName);
    let mut node_child_idx = 0usize;

    for child in tree.cst.children_of(node) {
        match child {
            CstChild::Node(sub) => {
                let sub_in_type = if matches!(k, K::Block | K::ExprBody) {
                    false
                } else {
                    in_type || child_is_type_slot(k, node_child_idx)
                };
                node_child_idx += 1;
                walk_node(tree, tokens, sub, sub_in_type, node_in_attr, out);
            }
            CstChild::Token(tok) => {
                let Some((s, e)) = token_byte_span(tokens, tok) else {
                    continue;
                };
                let tk = tokens.get_kind(tok);
                let kind = match k {
                    K::Str | K::Char | K::InterpText | K::SpecText => HighlightKind::String,
                    K::Int | K::Real => HighlightKind::Number,
                    K::Bool | K::Mode => HighlightKind::Keyword,
                    _ if node_in_attr => HighlightKind::Attr,
                    K::Name => {
                        let text = tokens.get_token_text(tok);
                        if in_type || is_prim_or_simd_type(text.as_ref()) {
                            HighlightKind::Type
                        } else if is_control_word(text.as_ref()) {
                            HighlightKind::Keyword
                        } else {
                            HighlightKind::Plain
                        }
                    }
                    _ => match tk {
                        Tok::StringLiteral | Tok::CharLiteral => HighlightKind::String,
                        Tok::IntLiteral | Tok::RealLiteral => HighlightKind::Number,
                        _ if TokenKind::is_identifier(&tk) => {
                            if is_keyword_owner(k)
                                || is_control_word(tokens.get_token_text(tok).as_ref())
                            {
                                HighlightKind::Keyword
                            } else if in_type {
                                HighlightKind::Type
                            } else {
                                HighlightKind::Plain
                            }
                        }
                        _ => HighlightKind::Plain,
                    },
                };
                if kind != HighlightKind::Plain {
                    out.push((s, e, kind));
                }
            }
        }
    }
}
