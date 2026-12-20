use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicUsize, Ordering},
};

use dark_lang_adt::bit_vec::BitVector;
use dark_lang_adt::map::ConcurrentMap;
use dark_lang_common::index::Index;
use dark_lang_common::lexer::{
    char_utils::{is_op_char, scan_operator_prefix},
    chunks::{ChunkConfig, lex_parallel},
    engine::{self, Lexer},
    language::{Language, Section},
    source_manager::SourceManager,
    token_buffer::{TokenIndex, TokenKind, TokenizedBuffer},
};
use dark_lang_dil::lexer::lex::Ir;
use dark_lang_common::value_store::SharedValueStores;
use dark_lang_diagnostics::{basic::Diagnostic, code_registry::DiagnosticCodeRegistry, consumer::Consumer};

use super::Tok;

pub type Tokens = TokenizedBuffer<Tok>;

/// Whether the char-literal token `at` is a byte literal (`b'a'`, `b'\xFF'`): its text starts with the `b`, which
/// the lexer keeps in the token. A byte literal is a `u8`, whatever its context.
pub fn is_byte_literal(tokens: &Tokens, at: dark_lang_common::lexer::token_buffer::TokenIndex) -> bool {
    tokens.source.as_bytes().get(tokens.get_token_offset(at) as usize) == Some(&b'b')
}

/// Process-wide content-keyed lexed template (error/warning-free sources only).
/// Remaps token store IDs into the caller's [`SharedValueStores`] via [`SharedValueStores::absorb`]
/// so unchanged stdlib/source files skip lexing completely while producing identical tokens.
struct LexTemplate {
    source: Arc<SourceManager>,
    tokens: Tokens,
    string_tokens: Vec<u32>,
    int_tokens: Vec<u32>,
    real_tokens: Vec<u32>,
}

impl LexTemplate {
    fn new(source: Arc<SourceManager>, tokens: Tokens) -> Self {
        let mut string_tokens = Vec::new();
        let mut int_tokens = Vec::new();
        let mut real_tokens = Vec::new();
        for (i, t) in tokens.token_infos.iter().enumerate() {
            let k = t.kind;
            if k.is_identifier() || k.is_string_literal() || k.is_format_text() {
                string_tokens.push(i as u32);
            } else if k.is_integer_literal() {
                int_tokens.push(i as u32);
            } else if k.is_real_literal() {
                real_tokens.push(i as u32);
            }
        }
        Self {
            source,
            tokens,
            string_tokens,
            int_tokens,
            real_tokens,
        }
    }
}

struct CountingConsumer {
    inner: Arc<dyn Consumer>,
    count: AtomicUsize,
}

impl Consumer for CountingConsumer {
    fn consume(&self, d: Diagnostic) -> std::io::Result<()> {
        self.count.fetch_add(1, Ordering::Relaxed);
        self.inner.consume(d)
    }
}

fn remap_tokens(tpl: &LexTemplate, stores: Arc<SharedValueStores>, source: Arc<SourceManager>) -> Tokens {
    let map = stores.absorb(&tpl.tokens.value_store);
    let mut token_infos = tpl.tokens.token_infos.clone();
    for &idx in &tpl.string_tokens {
        let t = &mut token_infos[idx as usize];
        t.payload = map.strings[t.payload as usize];
    }
    for &idx in &tpl.int_tokens {
        let t = &mut token_infos[idx as usize];
        t.payload = map.ints[t.payload as usize];
    }
    for &idx in &tpl.real_tokens {
        let t = &mut token_infos[idx as usize];
        t.payload = map.reals[t.payload as usize];
    }
    Tokens {
        value_store: stores,
        source,
        token_infos,
        line_infos: tpl.tokens.line_infos.clone(),
        expected_parse_tree_size: tpl.tokens.expected_parse_tree_size,
        has_errors: false,
        recovery_tokens: BitVector::new(),
        comments: tpl.tokens.comments.clone(),
    }
}

pub fn lex(
    stores: Arc<SharedValueStores>,
    source: &Arc<SourceManager>,
    consumer: Arc<dyn Consumer>,
    codes: Arc<DiagnosticCodeRegistry>,
) -> Tokens {
    // Two-stage process-wide cache:
    // - 1st sight of `(len, hash)` in this process: record `None` and lex directly into `stores` (zero
    //   `local_stores`, `LexTemplate`, or `remap_tokens` overhead for single-shot CLI invocations).
    // - 2nd sight (multi-session runs like `cargo test` or `dark-lsp`): populate `Some(Arc<LexTemplate>)`.
    // - 3rd+ sight: serve directly via `remap_tokens`.
    static LEX_CACHE: OnceLock<ConcurrentMap<(usize, u64), Option<Arc<LexTemplate>>>> = OnceLock::new();
    let text = source.source();
    let use_cache = text.len() >= 128;
    let populate_key = if use_cache {
        let key = (text.len(), source.content_hash());
        let cache = LEX_CACHE.get_or_init(ConcurrentMap::default);
        if let Some(entry) = cache.get(&key) {
            if let Some(tpl) = entry.value().clone() {
                drop(entry);
                if Arc::ptr_eq(&tpl.source, source) || tpl.source.source() == text {
                    return remap_tokens(&tpl, stores, source.clone());
                }
                None
            } else {
                drop(entry);
                Some((cache, key))
            }
        } else {
            if cache.len() < 1024 {
                cache.insert(key, None);
            }
            None
        }
    } else {
        None
    };

    if let Some((cache, key)) = populate_key {
        let local_stores = Arc::new(SharedValueStores::new());
        let counter = Arc::new(CountingConsumer {
            inner: consumer,
            count: AtomicUsize::new(0),
        });
        let local_tokens = if let Some(tokens) =
            lex_parallel::<Dark>(&local_stores, source, &codes, &ChunkConfig::default())
        {
            tokens
        } else {
            engine::lex::<Dark>(local_stores, source.clone(), counter.clone(), codes)
        };
        let clean = !local_tokens.has_errors && counter.count.load(Ordering::Relaxed) == 0;
        let tpl = LexTemplate::new(source.clone(), local_tokens);
        let out = remap_tokens(&tpl, stores, source.clone());
        if clean {
            cache.insert(key, Some(Arc::new(tpl)));
        }
        return out;
    }

    if let Some(tokens) = lex_parallel::<Dark>(&stores, source, &codes, &ChunkConfig::default()) {
        return tokens;
    }

    engine::lex::<Dark>(stores, source.clone(), consumer, codes)
}

const ASCII_OP: [bool; 128] = {
    let mut t = [false; 128];
    let ops = b"/=-+*%<>!&|^~.?";
    let mut i = 0;
    while i < ops.len() {
        t[ops[i] as usize] = true;
        i += 1;
    }
    t
};

pub struct Dark;

impl Language for Dark {
    type Kind = Tok;

    const IDENTIFIER: Tok = Tok::Identifier;
    const INT_LITERAL: Tok = Tok::IntLiteral;
    const REAL_LITERAL: Tok = Tok::RealLiteral;
    const STRING_LITERAL: Tok = Tok::StringLiteral;
    const CHAR_LITERAL: Tok = Tok::CharLiteral;
    // `b'a'`, `b'\xFF'` (a byte, typed `u8`)
    const BYTE_LITERAL: bool = true;
    const FORMAT_BEGIN: Tok = Tok::FormatBegin;
    const FORMAT_TEXT: Tok = Tok::FormatText;
    const FORMAT_END: Tok = Tok::FormatEnd;
    const L_PAREN: Tok = Tok::LParen;
    const R_PAREN: Tok = Tok::RParen;
    const L_BRACE: Tok = Tok::LBrace;
    const R_BRACE: Tok = Tok::RBrace;
    const L_BRACKET: Tok = Tok::LBracket;
    const R_BRACKET: Tok = Tok::RBracket;
    const FILE_START: Tok = Tok::FileStart;
    const FILE_END: Tok = Tok::FileEnd;
    const ERROR: Tok = Tok::Error;
    // `{x:>8}`, `{x:>{w}.{p}}` (section 46)
    const FORMAT_SPEC: Option<Tok> = Some(Tok::FormatSpec);
    const RAW_IDENTIFIER: Option<Tok> = Some(Tok::RawIdentifier);
    // `fn.ir ... { IR }` and `#ir ... { IR }` (sections 7 and 8)
    const SECTION: Option<Section<Self>> = Some(Section {
        word: "ir",
        header: ir_header,
        lex: |lx, at, begin| lx.embed::<Ir>(at, begin),
    });

    fn word(text: &str) -> Option<Tok> {
        match text {
            "true" => Some(Tok::TrueLiteral),
            "false" => Some(Tok::FalseLiteral),
            _ => None,
        }
    }

    #[inline(always)]
    fn punctuation(lx: &mut Lexer<'_, Self>, pos: usize) -> usize {
        let text = lx.text();
        let bytes = text.as_bytes();
        let single = match bytes[pos] {
            b'_' => return lx.identifier(pos),
            b',' => Tok::Comma,
            b';' => Tok::Semi,
            b'@' => Tok::At,
            b'#' => Tok::Hash,
            b'$' => Tok::Dollar,
            b'\\' => Tok::Backslash,
            b':' if bytes.get(pos + 1) == Some(&b':') => {
                lx.token(Tok::ColonColon, pos);
                return pos + 2;
            }
            b':' => Tok::Colon,
            b if b < 0x80 && ASCII_OP[b as usize] => {
                let next = bytes.get(pos + 1).copied().unwrap_or(0);
                // Fast path for 1-char ASCII operators (`.`, `=`, `+`, `-`, `*`, `<`, `>`, etc.):
                // avoids cross-crate `scan_operator_prefix` and 8KB `OP_BMP` lookups.
                let next_continues = if next < 0x80 {
                    ASCII_OP[next as usize] && (next != b'.' || b == b'.')
                } else {
                    true
                };
                if !next_continues {
                    match b {
                        b'.' => {
                            lx.token(Tok::Dot, pos);
                        }
                        b'=' => {
                            lx.token(Tok::Eq, pos);
                        }
                        _ => {
                            let id = lx.intern(&text[pos..pos + 1]);
                            lx.token_with(Tok::Operator, pos, id.value());
                        }
                    }
                    return pos + 1;
                }
                // `.*` is always its own 2-byte operator token (`p.*.x`).
                if b == b'.' && next == b'*' {
                    let id = lx.intern(".*");
                    lx.token_with(Tok::Operator, pos, id.value());
                    return pos + 2;
                }
                // Fast path for 2-char ASCII operators (`->`, `=>`, `==`, `!=`, `<=`, `>=`, `+=`, `&&`, `||`, `..`).
                if next < 0x80 {
                    let next2 = bytes.get(pos + 2).copied().unwrap_or(0);
                    let next2_continues = if next2 < 0x80 {
                        ASCII_OP[next2 as usize] && (next2 != b'.' || b == b'.')
                    } else {
                        true
                    };
                    if !next2_continues {
                        match (b, next) {
                            (b'-', b'>') => {
                                lx.token(Tok::Arrow, pos);
                            }
                            (b'=', b'>') => {
                                lx.token(Tok::FatArrow, pos);
                            }
                            _ => {
                                let id = lx.intern(&text[pos..pos + 2]);
                                lx.token_with(Tok::Operator, pos, id.value());
                            }
                        }
                        return pos + 2;
                    }
                }
                return operator(lx, pos);
            }
            b if b >= 0x80 && text[pos..].chars().next().is_some_and(is_op_char) => {
                return operator(lx, pos);
            }
            _ => return lx.error(pos),
        };
        lx.token(single, pos);
        pos + 1
    }

    fn can_form_real(lx: &Lexer<'_, Self>, _: usize, end: usize) -> bool {
        let bytes = lx.text().as_bytes();
        bytes.get(end) == Some(&b'.') && bytes.get(end + 1).is_some_and(u8::is_ascii_digit)
    }

    fn starts_token(b: u8) -> bool {
        matches!(b, b',' | b';' | b':' | b'@' | b'#' | b'$' | b'\\' | b'`') || is_op_char(b as char)
    }

    // a declaration's line: at column 0, and not the end of a body. IR sections are inside bodies, so a cut here is
    // never inside one (one that is sends the file to the sequential lexer, which stays right)
    // `[] :: ...`: the subscript operator, declared or overloaded (section 33), is one operator token there; `[]`
    // anywhere else is a pair of brackets (an empty array)
    #[inline(always)]
    fn bracket_token(lx: &mut Lexer<'_, Self>, pos: usize) -> Option<usize> {
        let bytes = lx.text().as_bytes();
        if bytes.get(pos + 1) != Some(&b']') {
            return None;
        }
        let rest = &bytes[pos + 2..];
        let gap = rest.iter().take_while(|&&b| b == b' ' || b == b'\t').count();
        if !rest[gap..].starts_with(b"::") {
            return None;
        }
        let id = lx.intern("[]");
        lx.token_with(Tok::Operator, pos, id.value());
        Some(pos + 2)
    }

    fn can_cut(source: &[u8], start: usize) -> bool {
        !matches!(source[start], b' ' | b'\t' | b'}' | b')' | b']')
    }
}

/// Whether the `{` the lexer is at opens IR text, and which: after `fn.ir` (the word glued after `fn.`) an `fn.ir` body,
/// after `#ir` (glued after `#`) a snippet. What comes between the word and the `{` must be the header (the
/// parameters, `-> T`, a snippet's bindings): at the header's own depth no `=` or `;`, and no line end, except one that
/// a `->` or a `,` carries over or the `{` itself starts. So a bodiless `fn.ir(...) -> T` ends at its line, and a
/// function type with a default (`f: fn.ir(i32) -> i32 = g`) opens nothing.
fn ir_header(t: &Tokens, word: TokenIndex) -> Option<Tok> {
    let infos = &t.token_infos;
    let i = word.value() as usize;
    let glued = |j: usize| !infos[j].has_leading_space;
    let begin = if i >= 2
        && infos[i - 1].kind == Tok::Dot
        && glued(i)
        && glued(i - 1)
        && infos[i - 2].kind == Tok::Identifier
        && t.value_store.identifiers().get(infos[i - 2].identifier_id()) == "fn"
    {
        Tok::IrFnBegin
    } else if i >= 1 && infos[i - 1].kind == Tok::Hash && glued(i) {
        Tok::IrSnippetBegin
    } else {
        return None;
    };
    let mut depth = 0i32;
    let mut prev = infos[i].kind;
    for info in &infos[i + 1..] {
        let k = info.kind;
        if depth == 0 {
            if matches!(k, Tok::Eq | Tok::Semi) {
                return None;
            }
            if info.has_newline_before && k != Tok::Arrow && !matches!(prev, Tok::Arrow | Tok::Comma) {
                return None;
            }
        }
        if k.is_opening_symbol() {
            depth += 1;
        } else if k.is_closing_symbol() {
            depth -= 1;
            if depth < 0 {
                return None;
            }
        }
        prev = k;
    }
    Some(begin)
}

fn operator(lx: &mut Lexer<'_, Dark>, pos: usize) -> usize {
    let text = lx.text();
    let run = scan_operator_prefix(&text.as_bytes()[pos..]);
    // `.*` (the dereference) is a token of its own, so `p.*.x` is `p`, `.*`, `.x` (section 22)
    let len = if run.starts_with(b".*") {
        2
    } else {
        run.windows(2)
            .position(|w| w == b"//" || w == b"/*")
            .unwrap_or(run.len())
            .max(1)
    };
    let spelling = &text[pos..pos + len];
    let kind = match spelling {
        "=" => Tok::Eq,
        "->" => Tok::Arrow,
        "=>" => Tok::FatArrow,
        "." => Tok::Dot,
        _ => Tok::Operator,
    };
    match kind {
        Tok::Operator => {
            let id = lx.intern(spelling);
            lx.token_with(Tok::Operator, pos, id.value());
        }
        kind => {
            lx.token(kind, pos);
        }
    }
    pos + len
}
