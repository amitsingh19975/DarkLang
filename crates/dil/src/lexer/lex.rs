//! The IR's lexer: the shared lexer (`dark_lang_common::lexer::engine`) with the IR's tokens and rules.

use std::sync::Arc;

use dark_lang_common::lexer::{
    chunks::lex_parallel,
    engine::{self, Lexer},
    language::Language,
    source_manager::SourceManager,
};
use dark_lang_common::value_store::SharedValueStores;
use dark_lang_diagnostics::{code_registry::DiagnosticCodeRegistry, consumer::Consumer};

use super::Tok;
use crate::parser::cst::parallel::ParallelConfig;

pub type TokenizedBuffer = dark_lang_common::lexer::token_buffer::TokenizedBuffer<Tok>;

pub fn lex(
    store: Arc<SharedValueStores>,
    source_buffer: Arc<SourceManager>,
    consumer: Arc<dyn Consumer>,
    codes: Arc<DiagnosticCodeRegistry>,
) -> TokenizedBuffer {
    lex_with(store, source_buffer, consumer, codes, &ParallelConfig::default())
}

/// [`lex`] with control over when to lex on several threads. The buffer is the same either way, value ids included.
pub fn lex_with(
    store: Arc<SharedValueStores>,
    source_buffer: Arc<SourceManager>,
    consumer: Arc<dyn Consumer>,
    codes: Arc<DiagnosticCodeRegistry>,
    cfg: &ParallelConfig,
) -> TokenizedBuffer {
    if let Some(buffer) = lex_parallel::<Ir>(&store, &source_buffer, &codes, &cfg.lex_chunks()) {
        return buffer;
    }
    engine::lex::<Ir>(store, source_buffer, consumer, codes)
}

/// The IR's tokens and rules.
pub struct Ir;


impl Language for Ir {
    type Kind = Tok;

    const IDENTIFIER: Tok = Tok::Identifier;
    const INT_LITERAL: Tok = Tok::IntLiteral;
    const REAL_LITERAL: Tok = Tok::RealLiteral;
    const STRING_LITERAL: Tok = Tok::StringLiteral;
    const CHAR_LITERAL: Tok = Tok::CharLiteral;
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
    const COMMENT_NEEDS_SPACE: bool = true;

    fn word(text: &str) -> Option<Tok> {
        match text {
            "true" => Some(Tok::TrueLiteral),
            "false" => Some(Tok::FalseLiteral),
            _ => None,
        }
    }

    #[inline(always)]
    fn punctuation(lx: &mut Lexer<'_, Self>, pos: usize) -> usize {
        use Tok::*;
        let bytes = lx.text().as_bytes();
        let next = bytes.get(pos + 1).copied();
        let (kind, len) = match bytes[pos] {
            b',' => (Comma, 1),
            // a name may start with `_` (`%_ev`, `_pad: i8`)
            b'_' => return lx.identifier(pos),
            b'%' => (Percentage, 1),
            b'@' => (At, 1),
            b'^' => (Caret, 1),
            b'!' => (Bang, 1),
            b'#' => (Hash, 1),
            b';' => (Semi, 1),
            b'?' => (Question, 1),
            b'$' => (Dollar, 1),
            b'~' => (Tilde, 1),
            b'+' => (Plus, 1),
            b'*' => (Star, 1),
            b'/' => (Divide, 1),
            b'=' if next == Some(b'>') => (FatArrow, 2),
            b'=' => (Eq, 1),
            b':' if next == Some(b':') => (ColonColon, 2),
            b':' => (Colon, 1),
            b'-' if next == Some(b'>') => (Arrow, 2),
            b'-' => (Minus, 1),
            b'.' if next == Some(b'.') && bytes.get(pos + 2) == Some(&b'.') => (DotDotDot, 3),
            b'.' => (Dot, 1),
            b'<' if next == Some(b'=') => (LAngleEq, 2),
            b'<' => (LAngle, 1),
            b'>' if next == Some(b'=') => (RAngleEq, 2),
            b'>' => (RAngle, 1),
            _ => return lx.error(pos),
        };
        lx.token(kind, pos);
        pos + len
    }

    /// Glued to a sigil or a name (`#2.5`, `%1.2`, `a.1.2`) the dots separate path components, so only operators,
    /// separators and openers let a real form: `[1.0, 2.0]`, `<0.5>`, `(1.5)`, `k = 2.5`, `-1.5`.
    fn can_form_real(lx: &Lexer<'_, Self>, _: usize, _: usize) -> bool {
        use Tok::*;
        lx.has_leading_space()
            || lx.last_kind().is_some_and(|k| {
                matches!(
                    k,
                    Dot | Arrow
                        | Plus
                        | Minus
                        | LBracket
                        | LParen
                        | LBrace
                        | LAngle
                        | Comma
                        | Colon
                        | Eq
                        | Semi
                        | Star
                        | Divide
                )
            })
    }

    fn starts_token(b: u8) -> bool {
        matches!(
            b,
            b',' | b';'
                | b':'
                | b'@'
                | b'`'
                | b'#'
                | b'~'
                | b'*'
                | b'%'
                | b'^'
                | b'<'
                | b'>'
                | b'!'
                | b'='
                | b'.'
                | b'?'
                | b'$'
                | b'+'
                | b'-'
        )
    }
}

#[cfg(test)]
mod tests {
    use dark_lang_common::lexer::token_buffer::TokenIndex;
    use dark_lang_diagnostics::consumer::StringConsumer;

    use super::*;

    fn lexed(src: &str) -> (TokenizedBuffer, String) {
        let consumer = StringConsumer::new();
        let buf = lex(
            Arc::new(SharedValueStores::new()),
            Arc::new(SourceManager::from_string("<test>", src.to_owned())),
            consumer.clone(),
            dark_lang_diagnostics::code_registry(),
        );
        (buf, consumer.take())
    }

    #[test]
    fn a_name_may_start_with_an_underscore() {
        let (buf, report) = lexed("%_ev: !llvm.struct<(_pad: i8, _: i8)>");
        assert!(report.is_empty(), "{report}");
        let names: Vec<_> = (0..buf.token_infos.len())
            .map(|i| TokenIndex::new(i as i32))
            .filter(|&t| buf.get_kind(t) == Tok::Identifier)
            .map(|t| buf.get_token_text(t).into_owned())
            .collect();
        assert!(["_ev", "_pad", "_"].iter().all(|want| names.iter().any(|n| n == want)), "{names:?}");
    }

    #[test]
    fn an_unknown_multi_byte_character_is_one_error_token_and_reports_without_a_panic() {
        let (buf, report) = lexed("%x → %y");
        let errors: Vec<_> = (0..buf.token_infos.len())
            .map(|i| TokenIndex::new(i as i32))
            .filter(|&t| buf.get_kind(t) == Tok::Error)
            .map(|t| buf.get_token_text(t).into_owned())
            .collect();
        assert_eq!(errors, ["→"]);
        assert!(report.contains("E040"), "{report}");
    }

    #[test]
    fn a_format_strings_text_resolves_hex_and_unicode_escapes() {
        let (buf, report) = lexed(r#"f"a {%x} \x41\u{42}\u{1F600} {{""#);
        assert!(report.is_empty(), "{report}");
        let texts: Vec<_> = buf
            .token_infos
            .iter()
            .enumerate()
            .filter(|(_, t)| t.kind == Tok::FormatText)
            .map(|(i, _)| buf.get_token_text(TokenIndex::new(i as i32)).into_owned())
            .collect();
        assert_eq!(texts, ["a ", " AB\u{1F600} {"]);
    }
}
