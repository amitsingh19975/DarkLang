//! The language's lexer: tokens, values, flags, format strings, errors, and lexing through the scheduler.

use std::sync::Arc;

use dark_lang_common::lexer::chunks::{ChunkConfig, lex_parallel};
use dark_lang_common::lexer::engine;
use dark_lang_common::lexer::source_manager::SourceManager;
use dark_lang_common::index::Index;
use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_common::value_store::SharedValueStores;
use dark_lang_diagnostics::consumer::StringConsumer;
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::syntax::lex::Dark;
use dark_lang_frontend::syntax::{Tok, Tokens, lex};
use dark_lang_frontend::units::{FileStage, UnitId};

/// The tokens of `src` and what was reported.
fn lexed(src: &str) -> (Tokens, String) {
    let consumer = StringConsumer::new();
    let tokens = lex(
        Arc::new(SharedValueStores::new()),
        &Arc::new(SourceManager::from_string("t.dk", src.to_owned())),
        consumer.clone(),
        dark_lang_diagnostics::code_registry(),
    );
    (tokens, consumer.take())
}

/// The token at `i` of a buffer (taken so a call reads as `token(&t, i)`).
fn token(_: &Tokens, i: usize) -> TokenIndex {
    TokenIndex::new(i as i32)
}

/// Every token but the file's start and end, as `Kind:text`.
fn show(t: &Tokens) -> Vec<String> {
    (1..t.size() - 1)
        .map(|i| format!("{:?}:{}", t.get_kind(token(t, i)), t.get_token_text(token(t, i))))
        .collect()
}

/// The tokens of `src`, which must lex without a report.
fn ok(src: &str) -> Vec<String> {
    let (t, report) = lexed(src);
    assert!(report.is_empty(), "{src}: {report}");
    assert!(!t.has_errors);
    show(&t)
}

fn codes(report: &str) -> Vec<&str> {
    report
        .lines()
        .filter_map(|l| l.strip_prefix("error[").and_then(|r| r.split(']').next()))
        .collect()
}

#[test]
fn names_are_identifiers_and_there_are_no_keywords() {
    assert_eq!(
        ok("fn struct if x_1 _tmp naïve a$b"),
        [
            "Identifier:fn",
            "Identifier:struct",
            "Identifier:if",
            "Identifier:x_1",
            "Identifier:_tmp",
            "Identifier:naïve",
            "Identifier:a$b"
        ]
    );
    assert_eq!(ok("true false"), ["TrueLiteral:true", "FalseLiteral:false"]);
}

#[test]
fn a_raw_identifier_names_its_word() {
    assert_eq!(
        ok("`if` `Info` `_tmp` `naïve` `testing a vec` f"),
        [
            "RawIdentifier:if",
            "RawIdentifier:Info",
            "RawIdentifier:_tmp",
            "RawIdentifier:naïve",
            "RawIdentifier:testing a vec",
            "Identifier:f"
        ]
    );
    // empty, whitespace-only, or unterminated backtick raw identifiers report E327
    for bad in ["``", "`   `", "`if"] {
        let (_, report) = lexed(bad);
        assert_eq!(codes(&report), ["E327"], "for `{bad}`:\n{report}");
    }
}

#[test]
fn sigils_are_tokens_of_their_own() {
    assert_eq!(ok("$T"), ["Dollar:$", "Identifier:T"]);
    assert_eq!(ok("$$n"), ["Dollar:$", "Dollar:$", "Identifier:n"]);
    assert_eq!(ok("x#loc"), ["Identifier:x", "Hash:#", "Identifier:loc"]);
    assert_eq!(ok("@inline"), ["At:@", "Identifier:inline"]);
    assert_eq!(ok(".{ }"), ["Dot:.", "LBrace:{", "RBrace:}"]);
    assert_eq!(ok("a :: b; c, d"), [
        "Identifier:a",
        "ColonColon:::",
        "Identifier:b",
        "Semi:;",
        "Identifier:c",
        "Comma:,",
        "Identifier:d"
    ]);
}

#[test]
fn operators_are_maximal_runs() {
    assert_eq!(ok("x := 1"), ["Identifier:x", "Colon::", "Eq:=", "IntLiteral:1"]);
    assert_eq!(ok("a == -1"), ["Identifier:a", "Operator:==", "Operator:-", "IntLiteral:1"]);
    assert_eq!(ok("a =-1"), ["Identifier:a", "Operator:=-", "IntLiteral:1"]);
    assert_eq!(ok("a => b -> c"), ["Identifier:a", "FatArrow:=>", "Identifier:b", "Arrow:->", "Identifier:c"]);
    // a `.` is in a run only if the run starts with one
    assert_eq!(ok("a+.b"), ["Identifier:a", "Operator:+", "Operator:.", "Identifier:b"].map(|s| s.replace("Operator:.", "Dot:.")));
    assert_eq!(ok("0..<10"), ["IntLiteral:0", "Operator:..<", "IntLiteral:10"]);
    assert_eq!(ok("a?.b"), ["Identifier:a", "Operator:?", "Dot:.", "Identifier:b"]);
    assert_eq!(ok("x ≤ y"), ["Identifier:x", "Operator:≤", "Identifier:y"]);
}

#[test]
fn an_operators_payload_is_its_spelling() {
    let (t, _) = lexed("a + b");
    let plus = token(&t, 2);
    assert_eq!(t.get_kind(plus), Tok::Operator);
    assert_eq!(t.value_store.identifiers().get(t.get_identifier(plus)), "+");
}

#[test]
fn a_comment_inside_an_operator_run_ends_it() {
    assert_eq!(ok("a +// note\nb"), ["Identifier:a", "Operator:+", "Identifier:b"]);
    assert_eq!(ok("a +/* note */b"), ["Identifier:a", "Operator:+", "Identifier:b"]);
}

#[test]
fn numbers_and_their_values() {
    assert_eq!(ok("4.add(1)"), [
        "IntLiteral:4",
        "Dot:.",
        "Identifier:add",
        "LParen:(",
        "IntLiteral:1",
        "RParen:)"
    ]);
    assert_eq!(ok("0..10"), ["IntLiteral:0", "Operator:..", "IntLiteral:10"]);
    assert_eq!(ok("1.5 2.0e3"), ["RealLiteral:1.5", "RealLiteral:2.0e3"]);

    let (t, report) = lexed("42 0x1F 1_000 123456789012345678901234567890");
    assert!(report.is_empty(), "{report}");
    let values: Vec<String> = (1..t.size() - 1)
        .map(|i| t.value_store.get_int(&t.get_int_literal(token(&t, i))).to_string())
        .collect();
    assert_eq!(values, ["42", "31", "1000", "123456789012345678901234567890"]);
}

#[test]
fn strings_resolve_their_escapes() {
    // plain strings never interpolate: `{` and `}` are literal characters without escaping
    let (t, report) = lexed(r#""a\tb\n" "{x}" "{" "}" 'c' "\x41\u{1F600}""#);
    assert!(report.is_empty(), "{report}");
    let values: Vec<String> = (1..t.size() - 1)
        .filter(|&i| t.get_kind(token(&t, i)) == Tok::StringLiteral)
        .map(|i| t.value_store.string_literals().get(t.get_string_literal(token(&t, i))).to_owned())
        .collect();
    assert_eq!(values, ["a\tb\n", "{x}", "{", "}", "A\u{1F600}"]);
    assert_eq!(t.get_kind(token(&t, 5)), Tok::CharLiteral);
    // `\{` and `\}` are no longer valid escapes in Dark strings
    for bad in [r#""\{""#, r#""\}""#, r#"f"\{x}""#, r#"f"\{ {x}""#] {
        let (_, report) = lexed(bad);
        assert!(report.contains("E019"), "for `{bad}`:\n{report}");
    }
}

#[test]
fn f_strings_escape_braces_like_rust() {
    // `{{` and `}}` escape literal braces in `f"..."`, both with and without placeholders
    let (t, report) = lexed(r#"f"{{x}}" f"a }} b" f"hello""#);
    assert!(report.is_empty(), "{report}");
    let values: Vec<String> = (1..t.size() - 1)
        .filter(|&i| t.get_kind(token(&t, i)) == Tok::StringLiteral)
        .map(|i| t.value_store.string_literals().get(t.get_string_literal(token(&t, i))).to_owned())
        .collect();
    assert_eq!(values, ["{x}", "a } b", "hello"]);

    assert_eq!(ok(r#"f"{{ {n} }}""#), [
        "FormatBegin:\"",
        "FormatText:{ ",
        "LBrace:{",
        "Identifier:n",
        "RBrace:}",
        "FormatText: }",
        "FormatEnd:\""
    ]);
    // lone unmatched `}` in `f"..."` reports E326 (both with and without placeholders)
    let (_, report) = lexed(r#"f"a } b""#);
    assert_eq!(codes(&report), ["E326"], "{report}");
    let (_, report) = lexed(r#"f"{a} }""#);
    assert_eq!(codes(&report), ["E326"], "{report}");
    // `f` followed by space or parens remains an ordinary identifier
    assert_eq!(ok(r#"f "hi" f(1)"#), [
        "Identifier:f",
        "StringLiteral:\"hi\"",
        "Identifier:f",
        "LParen:(",
        "IntLiteral:1",
        "RParen:)"
    ]);
}

#[test]
fn a_raw_string_takes_its_text_as_written() {
    let (t, report) = lexed(r###"#"a "quoted" \n {x} #{y}"# ##"one # and #{x} ##{y}"##"###);
    assert!(report.is_empty(), "{report}");
    let values: Vec<String> = (1..t.size() - 1)
        .map(|i| t.value_store.string_literals().get(t.get_string_literal(token(&t, i))).to_owned())
        .collect();
    assert_eq!(values, [r#"a "quoted" \n {x} #{y}"#, "one # and #{x} ##{y}"]);
}

#[test]
fn placeholders_lex_as_tokens() {
    assert_eq!(ok(r#"f"n = {n}""#), [
        "FormatBegin:\"",
        "FormatText:n = ",
        "LBrace:{",
        "Identifier:n",
        "RBrace:}",
        "FormatEnd:\""
    ]);
    assert_eq!(ok(r#"f"{x=}""#), ["FormatBegin:\"", "LBrace:{", "Identifier:x", "Eq:=", "RBrace:}", "FormatEnd:\""]);
    // a plain string and nested f-string inside a placeholder
    assert_eq!(ok(r#"f"{f("}")}""#), [
        "FormatBegin:\"",
        "LBrace:{",
        "Identifier:f",
        "LParen:(",
        "StringLiteral:\"}\"",
        "RParen:)",
        "RBrace:}",
        "FormatEnd:\""
    ]);
    assert_eq!(ok(r#"f"a {f"b {x}"}""#), [
        "FormatBegin:\"",
        "FormatText:a ",
        "LBrace:{",
        "FormatBegin:\"",
        "FormatText:b ",
        "LBrace:{",
        "Identifier:x",
        "RBrace:}",
        "FormatEnd:\"",
        "RBrace:}",
        "FormatEnd:\""
    ]);
    // a raw f-string's placeholder takes its `#`, leaving plain `{` and `}` literal
    assert_eq!(ok(r##"f#"{a} #{b}"#"##), [
        "FormatBegin:\"",
        "FormatText:{a} ",
        "LBrace:{",
        "Identifier:b",
        "RBrace:}",
        "FormatEnd:\""
    ]);
}

#[test]
fn a_format_spec_is_text_with_holes() {
    assert_eq!(ok(r#"f"{ms:.2}""#), [
        "FormatBegin:\"",
        "LBrace:{",
        "Identifier:ms",
        "Colon::",
        "FormatSpec:.2",
        "RBrace:}",
        "FormatEnd:\""
    ]);
    assert_eq!(ok(r#"f"{x:>{w}.{p}}""#), [
        "FormatBegin:\"",
        "LBrace:{",
        "Identifier:x",
        "Colon::",
        "FormatSpec:>",
        "LBrace:{",
        "Identifier:w",
        "RBrace:}",
        "FormatSpec:.",
        "LBrace:{",
        "Identifier:p",
        "RBrace:}",
        "RBrace:}",
        "FormatEnd:\""
    ]);
    // a `:` inside the expression's own brackets is not the spec's
    assert_eq!(ok(r#"f"{f(a: 1):?}""#)[6..], ["IntLiteral:1", "RParen:)", "Colon::", "FormatSpec:?", "RBrace:}", "FormatEnd:\""]);
    // `::` is a path, not a spec
    assert!(ok(r#"f"{a::b}""#).contains(&"ColonColon:::".to_owned()));
}

#[test]
fn a_brace_that_never_closes_on_its_line_is_one_error_and_text() {
    let (t, report) = lexed(r#"f"{x:>8" y"#);
    assert_eq!(codes(&report), ["E251"]);
    assert_eq!(show(&t), ["StringLiteral:f\"{x:>8\"", "Identifier:y"]);
    // with real placeholders too, the stray `{` is text in the string's pieces
    let (t, report) = lexed(r#"f"{a} {b""#);
    assert_eq!(codes(&report), ["E251"]);
    assert_eq!(show(&t)[4..], ["FormatText: {b", "FormatEnd:\""]);
}

#[test]
fn the_newline_flag_is_on_the_first_token_of_a_line() {
    let (t, _) = lexed("a b // c\n  d /* e\n f */ g\nh \"x\ny\" i");
    let flagged: Vec<String> = (1..t.size() - 1)
        .map(|i| token(&t, i))
        .filter(|&i| t.has_newline_before(i))
        .map(|i| t.get_token_text(i).into_owned())
        .collect();
    // `g` follows a comment that ends a line; the line inside the string is not between tokens
    assert_eq!(flagged, ["d", "g", "h"]);
    assert!(!t.has_newline_before(token(&t, 1)), "the first token follows the file start");
}

#[test]
fn comments_are_kept_and_are_no_tokens() {
    use dark_lang_common::lexer::token_buffer::CommentKind;

    let (t, _) = lexed("a // one\n// two\nb /* three /* nested */ */ c");
    assert_eq!(show(&t), ["Identifier:a", "Identifier:b", "Identifier:c"]);
    // a comment that starts where the last one ended (the next line) joins it
    assert_eq!(t.comments.len(), 2);
    assert_eq!(t.comments[0].kind, CommentKind::Plain);
    assert_eq!(t.comments[1].kind, CommentKind::Plain);

    // Doc comments (`///`, `//!`) classify cleanly, merge across bare `///` / `//!` lines,
    // never merge across different comment kinds, and treat `////` dividers as plain comments.
    let src = "\
//! Module header
//!
//! Second paragraph.
// plain note
/// Item doc
///
/// More details.
//// divider line
x :: 1
";
    let (t, report) = lexed(src);
    assert!(report.is_empty(), "doc comments must not emit lexer errors:\n{report}");
    let kinds: Vec<CommentKind> = t.comments.iter().map(|c| c.kind).collect();
    assert_eq!(
        kinds,
        [
            CommentKind::InnerDoc,
            CommentKind::Plain,
            CommentKind::OuterDoc,
            CommentKind::Plain,
        ]
    );
}

#[test]
fn errors_are_reported_and_kept_as_tokens() {
    // a string may span lines, so one never closed runs to the end of the file
    let (t, report) = lexed("x \"open\ny");
    assert_eq!(codes(&report), ["E030"]);
    assert_eq!(show(&t), ["Identifier:x", "Error:\"open\ny"]);

    let (_, report) = lexed("a /* open");
    assert_eq!(codes(&report), ["E027"]);

    let (t, report) = lexed("a \x07 b");
    assert_eq!(codes(&report), ["E040"]);
    assert_eq!(show(&t), ["Identifier:a", "Error:\x07", "Identifier:b"]);
}

#[test]
fn a_b_glued_to_a_char_literal_is_one_byte_literal_token() {
    // `b'a'` is one char-literal token that starts at its `b`; its text keeps the prefix and its payload is the byte
    let (t, report) = lexed(r"b'a' b'\x41' b'\xFF' b'\x00' b'\n' b'\'' b'\\' b' '");
    assert!(report.is_empty(), "{report}");
    let literals: Vec<(String, u32)> = (1..t.size() - 1)
        .map(|i| (t.get_token_text(token(&t, i)).into_owned(), t.get_char_literal(token(&t, i)) as u32))
        .collect();
    assert_eq!(
        literals,
        [
            ("b'a'".to_owned(), 97),
            (r"b'\x41'".to_owned(), 0x41),
            (r"b'\xFF'".to_owned(), 0xFF),
            (r"b'\x00'".to_owned(), 0),
            (r"b'\n'".to_owned(), 10),
            (r"b'\''".to_owned(), 39),
            (r"b'\\'".to_owned(), 92),
            ("b' '".to_owned(), 32),
        ]
    );
    for i in 1..t.size() - 1 {
        assert_eq!(t.get_kind(token(&t, i)), Tok::CharLiteral);
    }
    // a name `b` that is not glued to the quote, and names that merely end in `b`, are unchanged
    assert_eq!(ok("b 'a'"), ["Identifier:b", "CharLiteral:'a'"]);
    assert_eq!(ok("ab'c'"), ["Identifier:ab", "CharLiteral:'c'"]);
    // a byte holds one ASCII character or a `\xNN` escape
    for (src, code) in [
        ("b'é'", "E342"),
        (r"b'\u{1F600}'", "E342"),
        (r"b'\u{e9}'", "E342"),
        ("b'ab'", "E035"),
        ("b''", "E028"),
    ] {
        let (_, report) = lexed(src);
        assert_eq!(codes(&report), [code], "for `{src}`:\n{report}");
    }
    // a Latin-1 character is offered as its escape
    let (_, report) = lexed("b'é'");
    assert!(report.contains("xE9"), "{report}");
    // a char literal still rejects `\x`, which is a byte's escape only
    let (_, report) = lexed(r"'\xE9'");
    assert_eq!(codes(&report), ["E033"], "{report}");
    let (_, report) = lexed("b'a");
    assert!(codes(&report).contains(&"E030"), "{report}");
}

#[test]
fn a_mismatched_bracket_is_balanced_by_a_recovery_token() {
    let (t, report) = lexed("f(a, [b)");
    assert_eq!(codes(&report), ["E038"]);
    let close_bracket = (0..t.size()).map(|i| token(&t, i)).find(|&i| t.get_kind(i) == Tok::RBracket).unwrap();
    assert!(t.is_recovery_token(close_bracket));
    // every pair links
    let open_paren = token(&t, 2);
    assert_eq!(t.get_kind(open_paren), Tok::LParen);
    assert_eq!(t.get_kind(t.get_matched_closing_token(open_paren)), Tok::RParen);

    let (t, report) = lexed("a )");
    assert_eq!(codes(&report), ["E039"]);
    assert_eq!(show(&t), ["Identifier:a", "Error:)"]);
}

// MARK: IR sections

/// The kinds of `src`'s tokens.
fn kinds(src: &str) -> Vec<String> {
    let (t, report) = lexed(src);
    assert!(report.is_empty(), "{src}: {report}");
    (1..t.size() - 1)
        .map(|i| format!("{:?}", t.get_kind(token(&t, i))))
        .collect()
}

#[test]
fn an_ir_body_is_a_section_of_ir_tokens() {
    // after `fn.ir` and its header, the `{ ... }` is lexed by the IR's rules (`%` and `^` are its own tokens), between
    // a begin and an end token; the header is the language's (`%` an operator)
    let k = kinds("f :: fn.ir(%a: i32) -> i32 {\n    ^bb0: func.return %a : i32\n}");
    let begin = k.iter().position(|k| k == "IrFnBegin").expect("a section");
    assert_eq!(&k[begin + 1..begin + 4], ["LBrace", "Caret", "Identifier"], "{k:?}");
    assert!(k[begin..].contains(&"Percentage".to_string()) && !k[..begin].contains(&"Percentage".to_string()), "{k:?}");
    assert_eq!(&k[k.len() - 2..], ["RBrace", "IrFnEnd"]);
    // an `#ir` snippet's body: the other pair; its bindings are the language's tokens
    let k = kinds("x := #ir(%p = &y, !T = i32) -> T { %r = arith.addi %p, %p : T }");
    let begin = k.iter().position(|k| k == "IrSnippetBegin").expect("a section");
    assert!(!k[..begin].contains(&"Percentage".to_string()), "{k:?}");
    assert_eq!(k.last().map(String::as_str), Some("IrSnippetEnd"));
}

#[test]
fn the_ir_tokens_are_the_ir_lexers() {
    let (t, report) = lexed("f :: fn.ir() { %r = arith.constant 1 : i32 }");
    assert!(report.is_empty(), "{report}");
    let begin = (0..t.size())
        .map(|i| token(&t, i))
        .find(|&i| t.get_kind(i) == Tok::IrFnBegin)
        .expect("a section");
    // the section's own token text, and its pair; the IR's brackets are paired in the file's buffer too
    let end = t.get_matched_closing_token(begin);
    assert_eq!(t.get_kind(end), Tok::IrFnEnd);
    let open = TokenIndex::new(begin.value() + 1);
    assert_eq!(t.get_matched_closing_token(open).value(), end.value() - 1);
    let text: Vec<_> = (begin.value() + 1..end.value())
        .map(|i| t.get_token_text(TokenIndex::new(i)).into_owned())
        .collect();
    assert_eq!(text, ["{", "%", "r", "=", "arith", ".", "constant", "1", ":", "i32", "}"]);
}

#[test]
fn a_header_that_ends_opens_no_section() {
    // a bodiless `fn.ir` ends at its line: the next function's `{` is the language's
    let section = |k: Vec<String>| k.iter().any(|k| k.starts_with("Ir"));
    assert!(!section(kinds("h :: fn.ir(%a: i32) -> i32\nk :: fn() { }")));
    // a function type with a default, and `ir` that isn't glued after `fn.` or `#`
    assert!(!section(kinds("f: fn.ir(i32) -> i32 = g\nif ir { }")));
    // a header that goes on over lines: after a `,`, at `->`, or the `{` on the next line
    let k = kinds("f :: fn.ir(%a: i32,\n  %b: i32)\n    -> i32\n{\n    func.return %a : i32\n}");
    assert!(k.contains(&"IrFnBegin".to_string()), "{k:?}");
}

#[test]
fn a_large_file_lexed_in_chunks_is_the_file_lexed_whole() {
    let mut src = String::new();
    for i in 0..2000 {
        src += &format!(
            "// f{i}\nf{i} :: fn(a: i32) -> i32 {{\n    x := a + {i} * 2.5 // tail\n    log(\"{{x:>8}} {{a=}}\")\n    return x /* c */\n}}\n\
             g{i} :: fn.ir(%a: i32) -> i32 {{\n    %r = arith.addi %a, %a : i32 // ir\n    func.return %r : i32\n}}\n"
        );
    }
    let codes = dark_lang_diagnostics::code_registry();
    let store = Arc::new(SharedValueStores::new());
    let source = Arc::new(SourceManager::from_string("t.dk", src.clone()));
    let chunked = lex_parallel::<Dark>(
        &store,
        &source,
        &codes,
        &ChunkConfig { threads: 4, min_bytes: 0, min_chunk_bytes: 4096 },
    )
    .expect("the file is cut into chunks");
    let whole = engine::lex::<Dark>(
        Arc::new(SharedValueStores::new()),
        Arc::new(SourceManager::from_string("t.dk", src)),
        StringConsumer::new(),
        codes,
    );
    assert!(!whole.has_errors);
    assert_eq!(chunked.token_infos, whole.token_infos);
    assert_eq!(chunked.line_infos, whole.line_infos);
    assert_eq!(chunked.comments, whole.comments);
}

#[test]
fn a_file_is_lexed_once_through_the_scheduler() {
    let mut fe = Frontend::new(StringConsumer::new());
    let package = fe.add_package("app");
    let a = fe.add_file(package, "a.dk", "x := 1");
    let b = fe.add_file(package, "b.dk", "y := 2");
    let keys = [
        fe.key(UnitId::File(a), FileStage::Lexed),
        fe.key(UnitId::File(b), FileStage::Lexed),
        // asked twice, made once
        fe.key(UnitId::File(a), FileStage::Lexed),
    ];
    assert!(matches!(fe.run(&keys), Outcome::Done));
    assert_eq!(fe.sched.task_count(), 2);
    assert_eq!(show(fe.session.sources.lexed(a)), ["Identifier:x", "Colon::", "Eq:=", "IntLiteral:1"]);
    assert!(fe.sched.stages().reached(keys[1]));
}


#[test]
fn the_subscript_is_one_token_where_it_is_declared() {
    // `[] ::` declares or overloads the operator; `[]` elsewhere is an empty array's brackets
    assert_eq!(
        ok("[] :: x\nx := []"),
        ["Operator:[]", "ColonColon:::", "Identifier:x", "Identifier:x", "Colon::", "Eq:=", "LBracket:[", "RBracket:]"]
    );
}
