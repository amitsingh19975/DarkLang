//! Lexer behaviour that does not depend on the parser.

use std::sync::Arc;

use dark_lang_common::{
    index::Index,
    lexer::{source_manager::SourceManager, token_buffer::TokenIndex},
    value_store::SharedValueStores,
};
use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

use crate::lexer::{
    lex::{TokenizedBuffer, lex},
    Tok,
};

fn lexed(src: &str) -> (TokenizedBuffer, Arc<StringConsumer>) {
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let store = Arc::new(SharedValueStores::new());
    let source = Arc::new(SourceManager::from_string("<test>", src.to_owned()));
    let codes = dark_lang_diagnostics::code_registry();
    (lex(store, source, consumer, codes), capture)
}

/// `(kind, text, line)` of every token but the file's start and end.
fn tokens(src: &str) -> Vec<(Tok, String, i32)> {
    let (buf, _) = lexed(src);
    (1..buf.size() as i32 - 1)
        .map(|i| {
            let t = TokenIndex::new(i);
            (
                buf.get_kind(t),
                buf.get_token_text(t).into_owned(),
                buf.get_line(t).value(),
            )
        })
        .collect()
}

mod block_comments {
    use super::*;

    #[test]
    fn a_comment_on_one_line() {
        let t = tokens("a /* x */ b\nc\n");
        assert_eq!(
            t.iter().map(|t| t.1.as_str()).collect::<Vec<_>>(),
            ["a", "b", "c"]
        );
    }

    #[test]
    fn a_comment_across_lines_is_skipped_once() {
        let t = tokens("a\n/* first\n   second\n   third */\nb\n");
        // nothing inside the comment is lexed, and what follows is on its own line
        assert_eq!(
            t.iter().map(|t| t.1.as_str()).collect::<Vec<_>>(),
            ["a", "b"]
        );
        assert_eq!(t[0].2, 0);
        assert_eq!(t[1].2, 4);
    }

    #[test]
    fn code_after_the_end_of_a_multi_line_comment_keeps_its_line() {
        let t = tokens("/* one\n two */ x y\nz\n");
        assert_eq!(
            t.iter().map(|t| (t.1.as_str(), t.2)).collect::<Vec<_>>(),
            [("x", 1), ("y", 1), ("z", 2)]
        );
    }

    #[test]
    fn nested_comments() {
        let t = tokens("a /* outer\n /* inner\n */ still outer\n */ b\n");
        assert_eq!(
            t.iter().map(|t| (t.1.as_str(), t.2)).collect::<Vec<_>>(),
            [("a", 0), ("b", 3)]
        );
    }

    #[test]
    fn lines_inside_a_comment_have_their_indent() {
        let (buf, _) = lexed("a\n/* x\n    y\n\t z */\nb\n");
        let indent = |line| {
            buf.get_line_info(dark_lang_common::lexer::token_buffer::LineIndex::new(line))
                .indent
        };
        assert_eq!((indent(2), indent(3)), (4, 2));
    }

    #[test]
    fn comments_are_recorded_once() {
        let (buf, _) = lexed("a\n/* x\n y */\nb\n");
        assert_eq!(buf.comments.len(), 1);
    }
}

mod unterminated {
    use super::*;

    #[test]
    fn an_unterminated_block_comment_is_reported_and_ends_the_file() {
        let (buf, capture) = lexed("a\n/* never closed\nb\n");
        assert!(buf.has_error());
        assert!(capture.take().contains("error"));
        let kinds: Vec<_> = (0..buf.size() as i32)
            .map(|i| buf.get_kind(TokenIndex::new(i)))
            .collect();
        assert_eq!(
            kinds,
            [
                Tok::FileStart,
                Tok::Identifier,
                Tok::FileEnd
            ]
        );
    }
}

mod format_strings {
    use super::*;
    use Tok::*;

    fn kinds(src: &str) -> Vec<Tok> {
        tokens(src).into_iter().map(|t| t.0).collect()
    }

    #[test]
    fn a_format_string_is_text_and_placeholders_made_of_ordinary_tokens() {
        let t = tokens("f\"index {%i} of {%n:u}!\"");
        assert_eq!(
            t.iter().map(|t| t.0).collect::<Vec<_>>(),
            [
                FormatBegin,
                FormatText,
                LBrace,
                Percentage,
                Identifier,
                RBrace,
                FormatText,
                LBrace,
                Percentage,
                Identifier,
                Colon,
                Identifier,
                RBrace,
                FormatText,
                FormatEnd
            ]
        );
        let texts: Vec<&str> = t
            .iter()
            .filter(|t| t.0 == FormatText)
            .map(|t| t.1.as_str())
            .collect();
        assert_eq!(texts, ["index ", " of ", "!"]);
    }

    #[test]
    fn doubled_braces_and_quotes_are_text_in_f_strings() {
        let t = tokens("f\"{{x}} \\\"q\\\" \\\\ {%v}\"");
        assert_eq!(t[0].0, FormatBegin);
        assert_eq!((t[1].0, t[1].1.as_str()), (FormatText, "{x} \"q\" \\ "));
    }

    #[test]
    fn a_plain_string_or_f_string_with_only_doubled_braces_is_a_plain_string() {
        assert_eq!(kinds("\"a {b} c\""), [StringLiteral]);
        assert_eq!(kinds("f\"a {{b}} c\""), [StringLiteral]);
    }

    #[test]
    fn a_plain_string_closing_brace_is_text_and_unmatched_in_f_string_is_reported() {
        assert_eq!(kinds("\"a } b\""), [StringLiteral]);
        let (buf, diagnostics) = lexed("f\"a } {%x}\"");
        assert!(buf.has_errors);
        assert!(diagnostics.take().contains("E326"));
    }

    #[test]
    fn a_format_string_nests_inside_a_placeholder() {
        let k = kinds("f\"a {f\"b {%x}\"} c\"");
        assert_eq!(k.iter().filter(|k| **k == FormatBegin).count(), 2);
        assert_eq!(k.iter().filter(|k| **k == FormatEnd).count(), 2);
        assert_eq!(k.iter().filter(|k| **k == LBrace).count(), 2);
        assert_eq!(k.iter().filter(|k| **k == RBrace).count(), 2);
    }

    #[test]
    fn a_raw_string_keeps_its_braces_and_raw_f_string_interpolates_with_its_hashes() {
        assert_eq!(kinds("#\"={rax},{rax}\"#"), [StringLiteral]);
        assert_eq!(kinds("#\"{\"id\": #{%x}}\"#"), [StringLiteral]);
        let t = tokens("f#\"{\"id\": #{%x}}\"#");
        assert_eq!(
            t.iter().map(|t| t.0).collect::<Vec<_>>(),
            [FormatBegin, FormatText, LBrace, Percentage, Identifier, RBrace, FormatText, FormatEnd]
        );
        assert_eq!(t[1].1, "{\"id\": ");
        assert_eq!(t[6].1, "}");
    }

    #[test]
    fn a_raw_f_string_escape_takes_its_hashes() {
        let t = tokens("f#\"a\\#nb \\n {x} #{%v}\"#");
        assert_eq!(t[0].0, FormatBegin);
        assert_eq!(t[1].1, "a\nb \\n {x} ");
    }

    #[test]
    fn a_raw_string_without_its_closing_hashes_is_unterminated() {
        let (buf, diagnostics) = lexed("#\"two words\" = 1");
        assert!(buf.has_errors);
        let shown = diagnostics.take();
        assert!(shown.contains("E030") && shown.contains("Insert `\"#`"), "{shown}");
    }

    #[test]
    fn a_hash_not_before_a_quote_is_a_hash() {
        assert_eq!(kinds("#a"), [Hash, Identifier]);
    }

    #[test]
    fn an_identifier_f_with_space_is_an_identifier_and_glued_is_format_string() {
        assert_eq!(kinds("f \"x\""), [Identifier, StringLiteral]);
        assert_eq!(kinds("f\"x\""), [StringLiteral]);
    }

    #[test]
    fn a_format_string_that_never_ends_is_reported() {
        let (buf, diagnostics) = lexed("f\"abc {%x}\n%x");
        assert!(buf.has_errors);
        let shown = diagnostics.take();
        assert!(
            shown.contains("E030") && shown.contains("missing its terminator"),
            "{shown}"
        );
    }
}
