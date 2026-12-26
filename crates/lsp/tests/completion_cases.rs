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
    // Compiler attributes `@...` and attribute argument completions `@attr(|)`.
    ("attr_all", "@|\nmain :: fn() -> i64 = 1\n", &["private", "pure", "inline", "repr", "drop", "copy", "explicit", "export", "import", "contextless", "unsafe", "test", "cold", "hot", "c"], &[]),
    ("attr_prefix", "@pr|\nmain :: fn() -> i64 = 1\n", &["private"], &["pure"]),
    ("attr_arg_inline", "@inline(|)\nmain :: fn() -> i64 = 1\n", &["always", "never", "hint"], &[]),
    ("attr_arg_repr", "@repr(|)\nS :: struct { a: i64 }\n", &["c", "packed", "transparent"], &[]),
    ("attr_arg_private", "@private(|)\nmain :: fn() -> i64 = 1\n", &["file"], &[]),
    ("attr_arg_drop", "@drop(|)\nmain :: fn() -> i64 = 1\n", &[".explicit"], &[]),
    ("attr_arg_copy", "@copy(|)\nS :: struct { a: i64 }\n", &[".explicit"], &[]),
    ("attr_arg_export", "@export(|)\nmain :: fn() -> i64 = 1\n", &[".c", ".naked", "cc = .c", "cc = .naked"], &[]),
    ("attr_arg_export_block", "@export(|) {\n    f :: fn() -> i64 = 1\n}\nmain :: fn() -> i64 = 1\n", &["cc = .c", "cc = .naked"], &[]),
    ("attr_arg_extern_block", "@import(|) {\n    f :: fn()\n}\nmain :: fn() -> i64 = 1\n", &[".c", "cc = .c", "naming = .snake"], &[".naked", "cc = .naked"]),
    ("attr_in_block", "@export(cc = .c) {\n    @|\n    f :: fn() {}\n}\nmain :: fn() -> i64 = 1\n", &["inline", "export"], &[]),
    // Compile-time directives `#...`.
    ("hash_all", "main :: fn() -> i64 {\n    #|\n    return 0\n}\n", &["run", "if", "for", "match", "code", "tokens", "insert", "ir", "loc", "known", "assert"], &[]),
    ("hash_prefix", "main :: fn() -> i64 {\n    #as|\n    return 0\n}\n", &["assert"], &["run"]),
    ("hash_ir_strict", "main :: fn() -> i64 {\n    #ir.|\n    return 0\n}\n", &["strict"], &[]),
    // Keyword flavours (`fn.`, `struct.`, `enum.`, `use.`).
    ("flavour_fn", "op :: fn.|\n", &["op", "trait", "ident", "suffix", "prefix"], &[]),
    ("flavour_struct", "S :: struct.|\n", &["comptime", "opaque"], &[]),
    ("flavour_enum", "E :: enum.|\n", &["comptime"], &[]),
    ("flavour_use", "use.|\n", &["export", "syntax"], &[]),
    // Primitive types in type position (including f16/bf16/f128/never).
    ("type_pos_primitives", "main :: fn(x: f|) -> i64 = 1\n", &["f16", "f32", "f64", "f128"], &["for", "false"]),
    // Inside `trait { ... }`: `Self`, trait generic params, associated types, `self.` methods, `Self.` static/assoc.
    ("trait_self_type", "Add :: trait($Rhs: type) {\n    Output: type\n    add :: fn(self, rhs: Rhs) -> Se|\n}\n", &["Self"], &[]),
    ("trait_generic_param", "Add :: trait($Rhs: type) {\n    Output: type\n    add :: fn(self, rhs: Rh|) -> Self\n}\n", &["Rhs"], &[]),
    ("trait_assoc_type", "Add :: trait($Rhs: type) {\n    Output: type\n    add :: fn(self, rhs: Rhs) -> Out|\n}\n", &["Output"], &[]),
    ("trait_default_self_method", "Base :: trait {\n    baseVal :: fn(self) -> i64\n}\nSub :: trait: Base {\n    val :: fn(self) -> i64\n    doubled :: fn(self) -> i64 {\n        return self.|\n    }\n}\n", &["val", "baseVal", "doubled"], &[]),
    ("trait_self_static_and_assoc", "Zero :: trait {\n    Output: type\n    zero :: fn() -> Self\n    make :: fn(self) -> Self {\n        return Self.|\n    }\n}\n", &["zero", "Output"], &["make"]),
    // Inside `extend T: Tr { ... }`: `Self`, trait params, associated types.
    ("extend_trait_param", "Add :: trait($Rhs: type) {\n    Output: type\n    add :: fn(self, rhs: Rhs) -> Output\n}\nextend P: Add(P) {\n    Output :: P\n    add :: fn(self, rhs: Rh|) -> Output\n}\n", &["Rhs"], &[]),
    ("extend_trait_self", "Add :: trait($Rhs: type) {\n    Output: type\n    add :: fn(self, rhs: Rhs) -> Output\n}\nextend P: Add(P) {\n    Output :: P\n    add :: fn(self, rhs: Se|) -> Output\n}\n", &["Self"], &[]),
    // Member & UCS completion inside call arguments `f(a.|` / `f(a.|)`.
    ("call_arg_closed_param", "take :: fn(n: i64) -> i64 = n\nucsFn :: fn(p: P) -> i64 = p.x\nmain :: fn(a: P) -> i64 {\n    return take(a.|)\n}\n", &["x", "y", "len2", "ucsFn"], &["origin"]),
    ("call_arg_unclosed_param", "take :: fn(n: i64) -> i64 = n\nucsFn :: fn(p: P) -> i64 = p.x\nmain :: fn(a: P) -> i64 {\n    return take(a.|\n}\n", &["x", "y", "len2", "ucsFn"], &["origin"]),
    ("call_arg_closed_local", "take :: fn(n: i64) -> i64 = n\nucsFn :: fn(p: P) -> i64 = p.x\nmain :: fn() -> i64 {\n    a := P.origin()\n    return take(a.|)\n}\n", &["x", "y", "len2", "ucsFn"], &["origin"]),
    ("call_arg_unclosed_local", "take :: fn(n: i64) -> i64 = n\nucsFn :: fn(p: P) -> i64 = p.x\nmain :: fn() -> i64 {\n    a := P.origin()\n    return take(a.|\n}\n", &["x", "y", "len2", "ucsFn"], &["origin"]),
    ("call_arg_unclosed_prefix", "take :: fn(n: i64) -> i64 = n\nucsFn :: fn(p: P) -> i64 = p.x\nmain :: fn() -> i64 {\n    a := P.origin()\n    return take(a.uc|\n}\n", &["ucsFn"], &[]),
    ("call_arg_2nd_unclosed", "take2 :: fn(n: i64, m: i64) -> i64 = n + m\nucsFn :: fn(p: P) -> i64 = p.x\nmain :: fn() -> i64 {\n    a := P.origin()\n    return take2(1, a.|\n}\n", &["x", "y", "len2", "ucsFn"], &["origin"]),
    ("call_arg_unclosed_stmt", "take :: fn(n: i64) -> i64 = n\nucsFn :: fn(p: P) -> i64 = p.x\nmain :: fn() -> i64 {\n    a := P.origin()\n    take(a.|\n    return 0\n}\n", &["x", "y", "len2", "ucsFn"], &["origin"]),
    ("call_arg_unclosed_int_ucs", "take :: fn(n: i64) -> i64 = n\ndouble :: fn(x: i64) -> i64 = x * 2\nmain :: fn() -> i64 {\n    a := 10i64\n    take(a.|\n    return 0\n}\n", &["double"], &[]),
    ("call_arg_unclosed_vec", "take :: fn(n: usize) -> usize = n\nmain :: fn() -> i64 {\n    a := Vec(i64).new()\n    take(a.|\n    return 0\n}\n", &["len", "push"], &["new"]),
    ("call_arg_closed_vec", "take :: fn(n: usize) -> usize = n\nmain :: fn() -> i64 {\n    a := Vec(i64).new()\n    take(a.|)\n    return 0\n}\n", &["len", "push"], &["new"]),
    ("call_arg_unclosed_str", "take :: fn(n: usize) -> usize = n\nmain :: fn() -> i64 {\n    a := \"hello\"\n    take(a.|\n    return 0\n}\n", &["len"], &[]),
    ("call_arg_unclosed_expr_ucs", "take :: fn(n: i64) -> i64 = n\ndouble :: fn(x: i64) -> i64 = x * 2\nmain :: fn() -> i64 {\n    a := 1i64 + 2i64\n    take(a.|\n    return 0\n}\n", &["double"], &[]),
    ("call_arg_unclosed_chained_local", "take :: fn(n: i64) -> i64 = n\nucsFn :: fn(p: P) -> i64 = p.x\nmain :: fn() -> i64 {\n    p := P.origin()\n    q := p.moved()\n    take(q.|\n    return 0\n}\n", &["x", "y", "len2", "ucsFn"], &["origin"]),
    ("call_arg_unclosed_chained_prefix", "take :: fn(n: i64) -> i64 = n\nucsFn :: fn(p: P) -> i64 = p.x\nmain :: fn() -> i64 {\n    p := P.origin()\n    q := p.moved()\n    take(q.le|\n    return 0\n}\n", &["len2"], &[]),
    ("call_arg_generic_ucs", "take :: fn(n: i64) -> i64 = n\ngenUcs :: fn($T: type, xs: Vec(T)) -> i64 = 1\nmain :: fn() -> i64 {\n    a := Vec(i64).new()\n    take(a.|)\n    return 0\n}\n", &["len", "genUcs"], &["new"]),
    ("call_arg_unclosed_struct_lit", "take :: fn(n: i64) -> i64 = n\nucsFn :: fn(p: P) -> i64 = p.x\nmain :: fn() -> i64 {\n    a := P.{ x = 1, y = 2 }\n    take(a.|\n    return 0\n}\n", &["x", "y", "len2", "ucsFn"], &["origin"]),
    ("call_arg_unknown_callee", "ucsFn :: fn(p: P) -> i64 = p.x\nmain :: fn() -> i64 {\n    a := P.origin()\n    unknownFn(a.|\n    return 0\n}\n", &["x", "y", "len2", "ucsFn"], &["origin"]),
    // `use mod.{ ... }` brace list completion: only module members, never keywords or auto-imports.
    ("use_brace_empty", "use std.core.option.{ |\n", &["Option"], &["if", "for", "Color", "P"]),
    ("use_brace_prefix", "use std.core.option.{ Opt|\n", &["Option"], &[]),
    ("use_brace_second", "use std.core.result.{ Result, |\n", &[], &["Result", "if", "for"]),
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
