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
    tokens::IrTokenKind,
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
fn tokens(src: &str) -> Vec<(IrTokenKind, String, i32)> {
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
                IrTokenKind::FileStart,
                IrTokenKind::Identifier,
                IrTokenKind::FileEnd
            ]
        );
    }
}

mod format_strings {
    use super::*;
    use IrTokenKind::*;

    fn kinds(src: &str) -> Vec<IrTokenKind> {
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
    fn braces_and_quotes_in_the_text_are_escaped() {
        let t = tokens("f\"{{x}} \\\"q\\\" \\\\ \"");
        assert_eq!(
            t.iter().map(|t| t.0).collect::<Vec<_>>(),
            [FormatBegin, FormatText, FormatEnd]
        );
        assert_eq!(t[1].1, "{x} \"q\" \\ ");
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
    fn a_plain_string_and_an_identifier_f_are_what_they_were() {
        assert_eq!(kinds("\"a {b} c\""), [StringLiteral]);
        assert_eq!(kinds("f \"x\""), [Identifier, StringLiteral]);
        assert_eq!(kinds("fx\"y\""), [Identifier, StringLiteral]);
    }

    #[test]
    fn a_format_string_that_never_ends_is_reported() {
        let (buf, diagnostics) = lexed("f\"abc\n%x");
        assert!(buf.has_errors);
        let shown = diagnostics.take();
        assert!(
            shown.contains("E030") && shown.contains("missing its terminator"),
            "{shown}"
        );
    }

    #[test]
    fn a_lone_closing_brace_is_an_error_token() {
        assert!(kinds("f\"a } b\"").contains(&Error));
    }
}
