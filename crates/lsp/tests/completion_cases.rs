//! Completion as a user types it: one case per editing situation, with the labels that must (and must not)
//! be offered at the cursor `|`. Mirrors how an editor filters by the typed prefix.

use std::str::FromStr;

use dark_lang_lsp::frontend_doc::DkAnalysis;
use lsp_types::Uri;

const PRELUDE: &str = "Color :: enum {\n    red,\n    green,\n    pink,\n}\n\nP :: struct {\n    x: i64,\n    y: i64,\n}\n\nextend P {\n    len2 :: fn(self) -> i64 = self.x * self.x + self.y * self.y\n    origin :: fn() -> P = .{ x = 0, y = 0 }\n    moved :: fn(self) -> P = self\n}\n\npaint :: fn(c: Color) -> i64 = 1\n\n";

/// `(name, body with the cursor at `|`, labels that must appear, labels that must not)`
const CASES: &[(&str, &str, &[&str], &[&str])] = &[
    ("self_static", "extend P {\n    fresh :: fn() -> P = Self.|\n}\n", &["origin"], &["len2", "x"]),
    ("self_static_pfx", "extend P {\n    fresh :: fn() -> P = Self.or|\n}\n", &["origin"], &[]),
    ("self_variants", "extend Color {\n    first :: fn() -> Color = Self.|\n}\n", &["red", "green", "pink"], &[]),
    ("self_chain", "extend P {\n    fresh :: fn() -> P {\n        return Self.origin().|\n    }\n}\n", &["x", "y", "len2"], &["origin"]),
    ("self_as_type", "extend P {\n    fresh :: fn() -> Se| = .{ x = 0, y = 0 }\n}\n", &["Self"], &[]),
    ("self_as_type_in_body", "extend P {\n    fresh :: fn() -> P {\n        v: Se| = Self.origin()\n        return v\n    }\n}\n", &["Self"], &[]),
    ("let_annot_spaced_colon", "main :: fn() -> i64 {\n    a : Color = .|\n    return 0\n}\n", &["red", "green", "pink"], &["ok", "wrap"]),
    ("let_annot_in_busy_fn", "main :: fn(x: i64) -> i64 {\n    a : Color = .|\n    assert(x > 0)\n    tmp: i64 = 1\n    return tmp\n}\n", &["red", "green", "pink"], &["ok"]),
    ("let_annot", "main :: fn() -> i64 {\n    a: Color = .|\n    return 0\n}\n", &["red", "green", "pink"], &["ok", "wrap"]),
    ("let_annot_pfx", "main :: fn() -> i64 {\n    a: Color = .gr|\n    return 0\n}\n", &["green"], &[]),
    ("type_recv", "main :: fn() -> i64 {\n    a := Color.|\n    return 0\n}\n", &["red", "green", "pink"], &[]),
    ("fn_arg", "main :: fn() -> i64 {\n    return paint(.|)\n}\n", &["red", "green", "pink"], &["ok", "wrap"]),
    ("fn_arg_2nd", "two :: fn(n: i64, c: Color) -> i64 = n\nmain :: fn() -> i64 {\n    return two(1, .|)\n}\n", &["red", "pink"], &["ok"]),
    ("return_enum", "pick :: fn() -> Color {\n    return .|\n}\n", &["red", "green", "pink"], &["ok"]),
    ("match_arm", "name :: fn(c: Color) -> i64 {\n    return match c {\n        .|\n    }\n}\n", &["red", "green", "pink"], &["ok"]),
    ("eq_compare", "main :: fn(c: Color) -> bool {\n    return c == .|\n}\n", &["red", "green", "pink"], &["ok"]),
    ("field_init", "Q :: struct { c: Color, n: i64 }\nmain :: fn() -> Q {\n    return Q.{ c = .|, n = 1 }\n}\n", &["red", "green", "pink"], &["ok"]),
    ("option_some", "main :: fn() -> i64 {\n    o: Option(i64) = .|\n    return 0\n}\n", &["some", "none"], &["red"]),
    ("assign", "main :: fn() -> i64 {\n    a: Color = .red\n    a = .|\n    return 0\n}\n", &["red", "green", "pink"], &["ok"]),
    ("fields", "main :: fn(p: P) -> i64 {\n    return p.|\n}\n", &["x", "y", "len2"], &["origin"]),
    ("fields_pfx", "main :: fn(p: P) -> i64 {\n    return p.le|\n}\n", &["len2"], &[]),
    ("static_fn", "main :: fn() -> P {\n    return P.|\n}\n", &["origin"], &["len2"]),
    ("chain_call", "main :: fn(p: P) -> i64 {\n    return p.moved().moved().|\n}\n", &["x", "y", "len2", "moved"], &["origin"]),
    ("chain_static", "main :: fn() -> i64 {\n    return P.origin().|\n}\n", &["x", "y", "len2"], &["origin"]),
    ("static_enum", "main :: fn() -> i64 {\n    a: Color = Color.gr|\n    return 0\n}\n", &["green"], &[]),
    ("local_after", "main :: fn() -> i64 {\n    p := P.origin()\n    return p.|\n}\n", &["x", "y", "len2"], &[]),
    ("type_pos", "main :: fn(c: Col|) -> i64 = 1\n", &["Color"], &[]),
    ("ident_local", "main :: fn(count: i64) -> i64 {\n    total := 1i64\n    return tot|\n}\n", &["total"], &[]),
    ("ident_fn", "main :: fn() -> i64 {\n    return pai|\n}\n", &["paint"], &[]),
    ("use_path", "use std.core.|\n", &["option", "result"], &[]),
    ("use_items", "use std.core.option.{ |\n", &["Option"], &[]),
    ("attr", "@|\nmain :: fn() -> i64 = 1\n", &["inline", "pure"], &[]),
    ("lit_fields", "main :: fn() -> P {\n    return P.{ | }\n}\n", &["x", "y"], &[]),
    ("lit_fields2", "main :: fn() -> P {\n    return P.{ x = 1, | }\n}\n", &["y"], &["x"]),
    ("anon_lit", "main :: fn() -> i64 {\n    p: P = .{ | }\n    return 0\n}\n", &["x", "y"], &[]),
    ("kw_stmt", "main :: fn(count: i64) -> i64 {\n    |\n    return 0\n}\n", &["if", "for", "return", "match", "count", "paint"], &[]),
    ("in_comment", "main :: fn(p: P) -> i64 {\n    // p.|\n    return 0\n}\n", &[], &["x", "len2", "ok", "wrap"]),
    ("in_string", "main :: fn(p: P) -> i64 {\n    s := \"p.|\"\n    return 0\n}\n", &[], &["x", "len2", "ok", "wrap"]),
    ("opt_methods", "main :: fn() -> i64 {\n    o: Option(i64) = .some(1)\n    return o.|\n}\n", &["unwrapOr"], &[]),
    ("vec_ctor", "main :: fn() -> i64 {\n    v := Vec(i64).|\n    return 0\n}\n", &["new"], &[]),
    ("type_arg", "main :: fn() -> i64 {\n    o: Option(Col|) = .none\n    return 0\n}\n", &["Color"], &[]),
    ("enum_method", "extend Color {\n    warm :: fn(self) -> bool = true\n}\nmain :: fn(c: Color) -> bool {\n    return c.|\n}\n", &["warm"], &[]),
    ("self_in_ext", "extend P {\n    sum :: fn(self) -> i64 = self.|\n}\n", &["x", "y", "len2"], &[]),
    ("str_method", "main :: fn() -> i64 {\n    s := \"abc\"\n    return s.|\n}\n", &["len"], &[]),
];

#[test]
fn completion_offers_the_right_labels_in_every_editing_situation() {
    let mut failures = Vec::new();
    for (name, body, want, forbid) in CASES {
        let full = format!("{PRELUDE}{body}");
        let idx = full.find('|').expect("cursor marker");
        let src = full.replacen('|', "", 1);
        let uri = Uri::from_str("file:///completion_case.dk").unwrap();
        let a = DkAnalysis::analyze(uri, &src);
        let pos = a.line_index.position(&src, idx);
        let prefix: String = src[..idx]
            .chars()
            .rev()
            .take_while(|c| c.is_alphanumeric() || *c == '_')
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        let labels: Vec<String> = a
            .completion(pos)
            .into_iter()
            .map(|i| i.label)
            .filter(|l| prefix.is_empty() || l.to_lowercase().starts_with(&prefix.to_lowercase()))
            .collect();
        let missing: Vec<&&str> = want.iter().filter(|w| !labels.iter().any(|l| l == **w)).collect();
        let unexpected: Vec<&&str> = forbid.iter().filter(|f| labels.iter().any(|l| l == **f)).collect();
        if !missing.is_empty() || !unexpected.is_empty() {
            failures.push(format!(
                "{name}: missing {missing:?}, unexpected {unexpected:?}, got {:?}",
                labels.iter().take(8).collect::<Vec<_>>()
            ));
        }
    }
    assert!(failures.is_empty(), "{} of {} cases failed:\n{}", failures.len(), CASES.len(), failures.join("\n"));
}
