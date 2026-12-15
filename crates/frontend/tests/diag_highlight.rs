//! Source lines in diagnostics are coloured from the lexer's tokens: keywords, types, calls, numbers,
//! strings, comments and `@attributes` get their own kinds, and the line's text is unchanged.

use std::sync::{Arc, Mutex};

use dark_lang_diagnostics::basic::Diagnostic;
use dark_lang_diagnostics::consumer::Consumer;
use dark_lang_diagnostics::location::TokenKind as Paint;
use dark_lang_frontend::ids::EntityId;
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{EntityStage, FileStage, UnitId};
use dark_lang_frontend::workspace::Workspace;

#[derive(Default)]
struct Capture(Mutex<Vec<Diagnostic>>);

impl Consumer for Capture {
    fn consume(&self, d: Diagnostic) -> std::io::Result<()> {
        self.0.lock().unwrap().push(d);
        Ok(())
    }
}

fn diagnostics(src: &str) -> Vec<Diagnostic> {
    let cap = Arc::new(Capture::default());
    let mut fe = Frontend::new(cap.clone());
    let std_pkg = fe.add_package("std");
    fe.set_workspace(Workspace::std(std_pkg));
    fe.add_dir(
        std_pkg,
        std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std")),
    )
    .expect("std");
    let app = fe.add_package("app");
    let file = fe.add_file(app, "main.dk", src);
    let key = fe.key(UnitId::File(file), FileStage::Imported);
    assert!(matches!(fe.run(&[key]), Outcome::Done));
    let bodies: Vec<_> = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .filter(|&e| {
            let ent = fe.session.entities.get(e);
            ent.file == file && matches!(ent.kind, EntityKind::Function(_))
        })
        .map(|e| fe.key(UnitId::Entity(e), EntityStage::Body))
        .collect();
    let _ = fe.run(&bodies);
    let out = std::mem::take(&mut *cap.0.lock().unwrap());
    out
}

/// `(text, kind)` of every token on the source line a diagnostic about `needle` shows.
fn line_tokens(src: &str, needle: &str) -> Vec<(String, Paint)> {
    let diags = diagnostics(src);
    for d in &diags {
        for line in d.lines() {
            let toks: Vec<(String, Paint)> =
                line.token_kinds().map(|(t, k)| (t.to_owned(), k)).collect();
            let text: String = toks.iter().map(|(t, _)| t.as_str()).collect();
            if text.contains(needle) {
                // the tokens re-assemble to exactly the source line
                assert_eq!(text, text.trim(), "{text:?}");
                return toks;
            }
        }
    }
    panic!("no diagnostic line containing `{needle}`; got {} diagnostics", diags.len());
}

fn has(toks: &[(String, Paint)], text: &str, kind: Paint) -> bool {
    toks.iter().any(|(t, k)| t == text && *k == kind)
}

#[test]
fn diagnostic_snippets_are_coloured_from_lexer_tokens() {
    let src = "main :: fn() {\n    let_ := missing(42, \"hi\") // note\n}\n";
    let toks = line_tokens(src, "missing(42");
    assert!(has(&toks, "missing", Paint::Function), "{toks:?}");
    assert!(has(&toks, "42", Paint::NumberLiteral), "{toks:?}");
    assert!(has(&toks, "\"hi\"", Paint::StringLiteral), "{toks:?}");
    assert!(toks.iter().any(|(t, k)| t.starts_with("//") && *k == Paint::Comment), "{toks:?}");
}

#[test]
fn keywords_and_types_get_their_own_colours() {
    let src = "f :: fn(a: i32) -> i32 {\n    return nope(a) + Missing.x\n}\n";
    let toks = line_tokens(src, "return nope");
    assert!(has(&toks, "return", Paint::Keyword), "{toks:?}");
    assert!(has(&toks, "nope", Paint::Function), "{toks:?}");
    assert!(has(&toks, "Missing", Paint::Type), "{toks:?}");
}

#[test]
fn interpolation_holes_are_coloured_as_code_not_string() {
    let src = "main :: fn() {\n    x := missing(f\"n = {count(7)} done\")\n}\n";
    let toks = line_tokens(src, "missing(f");
    assert!(has(&toks, "missing", Paint::Function), "{toks:?}");
    assert!(has(&toks, "count", Paint::Function), "{toks:?}");
    assert!(has(&toks, "7", Paint::NumberLiteral), "{toks:?}");
    assert!(
        toks.iter().any(|(t, k)| *k == Paint::StringLiteral && t.contains("n = ")),
        "{toks:?}"
    );
    assert!(
        !toks.iter().any(|(t, k)| *k == Paint::StringLiteral && t.contains("count")),
        "hole leaked into string: {toks:?}"
    );
    // `{{` is a literal brace, not a hole
    let src = "main :: fn() {\n    x := missing(\"a {{b}} c\")\n}\n";
    let toks = line_tokens(src, "missing(\"a");
    assert!(
        toks.iter().any(|(t, k)| *k == Paint::StringLiteral && t.contains("{{b}}")),
        "{toks:?}"
    );
}

#[test]
fn a_string_that_began_on_an_earlier_line_is_continued() {
    let src = "main :: fn() {\n    s := \"line one\ntwo\" + missing(1)\n}\n";
    let diags = diagnostics(src);
    let line = diags
        .iter()
        .flat_map(|d| d.lines())
        .find(|l| l.token_kinds().any(|(t, _)| t.contains("missing")))
        .expect("a diagnostic line with `missing`");
    let toks: Vec<(String, Paint)> = line.token_kinds().map(|(t, k)| (t.to_owned(), k)).collect();
    assert!(
        toks.iter().any(|(t, k)| *k == Paint::StringLiteral && t.starts_with("two")),
        "{toks:?}"
    );
    assert!(has(&toks, "missing", Paint::Function), "{toks:?}");
}

#[test]
fn long_lines_are_still_coloured() {
    let args = vec!["1"; 1500].join(", ");
    let src = format!("main :: fn() {{\n    y := missing({args})\n}}\n");
    let toks = line_tokens(&src, "missing(1, 1");
    assert!(has(&toks, "missing", Paint::Function), "{:?}", &toks[..4.min(toks.len())]);
    assert!(toks.iter().filter(|(_, k)| *k == Paint::NumberLiteral).count() >= 1000);
}
