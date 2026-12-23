//! Phase 1 tests for Dark documentation: lazy side-channel extraction (`///`, `//!`, `@doc(...)`),
//! parameter / return / named-tuple / struct / enum / `fn.syntax` docs, `LineMap` source spans,
//! and detached / misplaced / duplicate / invalid doc diagnostics.

use std::sync::Arc;

use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};
use dark_lang_frontend::doc::{
    CalloutKind, DocDiagnostic, DoctestOptions, FenceModifier, ResolvedLink,
    rewrite_inline_assertions, run_doctests,
};
use dark_lang_frontend::ids::{EntityId, FileId};
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::syntax::NodeKind as K;
use dark_lang_frontend::units::{FileStage, UnitId};

use dark_lang_frontend::names::scope::{Lookup, lookup};

fn declare_file(name: &str, src: &str) -> (Frontend, FileId, Arc<StringConsumer>) {
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let mut f = Frontend::new(consumer);
    let pkg = f.add_package("test");
    let file = f.add_file(pkg, name, src);
    let key = f.key(UnitId::File(file), FileStage::Declared);
    assert!(matches!(f.run(&[key]), Outcome::Done), "{}", capture.take());
    (f, file, capture)
}

fn entity_named(f: &Frontend, file: FileId, name: &str) -> EntityId {
    let id = f.session.stores.identifiers().intern(name);
    match lookup(&f.session.sources, &f.session.entities, file, id) {
        Lookup::Found(list) => list[0],
        other => panic!("entity `{name}` not found in file: {other:?}"),
    }
}

#[test]
fn file_item_param_return_and_named_tuple_docs_extract_cleanly() {
    let src = "\
//! Math utilities.
//!
//! Provides distance and division helpers.

/// Searches `haystack` for `needle`.
///
/// Always returns the earliest byte offset.
@export(\"find_bytes\")
find :: fn(
    /// Slice to search.
    haystack: i64,
    /// Byte to find.
    needle: i64,
)
/// Byte index of the first match, or -1 if not found.
-> i64 = haystack + needle

/// Divides `a` by `b`.
divmod :: fn(a: i64, b: i64) -> (
    /// Truncated quotient (`a / b`).
    quotient: i64,
    /// Remainder with the sign of `a`.
    remainder: i64,
) = (quotient = a, remainder = b)

/// Parses an integer.
///
/// > [!RETURNS]
/// > The parsed value on success.
///
/// > [!ERRORS]
/// > Fails on empty input.
parse_int :: fn(s: i64) -> i64 = s
";
    let (f, file, _) = declare_file("math.dk", src);

    // 1. File doc (`//!`)
    let fdoc = f.session.file_doc(file).expect("file doc");
    assert_eq!(fdoc.summary.as_deref(), Some("Math utilities."));
    assert_eq!(
        fdoc.raw_markdown,
        "Math utilities.\n\nProvides distance and division helpers."
    );

    // 2. Function with item doc + stacked `@export` + param docs + inline `/// -> R`
    let find_id = entity_named(&f, file, "find");
    let find_doc = f.session.fn_doc(find_id).expect("find fn_doc");
    let item = find_doc.item.as_ref().expect("find item doc");
    assert_eq!(item.summary.as_deref(), Some("Searches `haystack` for `needle`."));
    assert_eq!(
        item.raw_markdown,
        "Searches `haystack` for `needle`.\n\nAlways returns the earliest byte offset."
    );
    // LineMap maps normalized Markdown substrings back to the exact bytes in `src`.
    let needle_pos = item.raw_markdown.find("`needle`").expect("needle");
    let needle_span = item
        .line_map
        .source_span(needle_pos..needle_pos + "`needle`".len())
        .expect("source span");
    assert_eq!(&src[needle_span.start()..needle_span.end()], "`needle`");

    assert_eq!(find_doc.params.len(), 2);
    assert_eq!(
        find_doc.params[0].as_ref().unwrap().raw_markdown,
        "Slice to search."
    );
    assert_eq!(
        find_doc.params[1].as_ref().unwrap().raw_markdown,
        "Byte to find."
    );
    assert_eq!(
        find_doc.return_doc.as_ref().unwrap().raw_markdown,
        "Byte index of the first match, or -1 if not found."
    );
    assert!(find_doc.duplicate_return_doc.is_none());

    // 3. Named tuple return field docs
    let div_id = entity_named(&f, file, "divmod");
    let div_doc = f.session.fn_doc(div_id).expect("divmod fn_doc");
    assert_eq!(div_doc.return_field_docs.len(), 2);
    assert_eq!(
        div_doc.return_field_docs[0].as_ref().unwrap().raw_markdown,
        "Truncated quotient (`a / b`)."
    );
    assert_eq!(
        div_doc.return_field_docs[1].as_ref().unwrap().raw_markdown,
        "Remainder with the sign of `a`."
    );

    // 4. `> [!RETURNS]` and `> [!ERRORS]` callouts unify into `return_doc`
    let parse_id = entity_named(&f, file, "parse_int");
    let parse_doc = f.session.fn_doc(parse_id).expect("parse_int fn_doc");
    assert_eq!(
        parse_doc.return_doc.as_ref().unwrap().raw_markdown,
        "The parsed value on success."
    );
    let parse_item = parse_doc.item.as_ref().unwrap();
    assert_eq!(
        parse_item.callout(CalloutKind::Errors).unwrap().body,
        "Fails on empty input."
    );

    // Zero doc diagnostics on clean file.
    assert!(f.session.check_file_docs(file).is_empty());
}

#[test]
fn struct_enum_syntax_and_doc_attribute_work() {
    let src = "\
/// A 2D point.
Point :: struct {
    /// Horizontal coordinate.
    x: i32,
    /// Vertical coordinate.
    y: i32,
}

/// Primary colors.
Color :: enum {
    /// Red channel.
    red,
    /// Green channel.
    green,
}

@doc(\"Generated summary.\")
@doc(hidden)
internal_helper :: fn() -> i32 = 1
";
    let (f, file, _) = declare_file("types.dk", src);

    let pt = entity_named(&f, file, "Point");
    assert_eq!(f.session.entity_doc(pt).unwrap().raw_markdown, "A 2D point.");
    let tree = f.session.sources.tree(file);
    let fields: Vec<_> = (0..tree.len())
        .map(|i| dark_lang_frontend::syntax::NodeId::new(i as i32))
        .filter(|&n| tree.kind(n) == K::Field)
        .filter_map(|n| f.session.member_doc(file, n).map(|d| d.raw_markdown.clone()))
        .collect();
    assert_eq!(fields, ["Horizontal coordinate.", "Vertical coordinate."]);

    let variants: Vec<_> = (0..tree.len())
        .map(|i| dark_lang_frontend::syntax::NodeId::new(i as i32))
        .filter(|&n| tree.kind(n) == K::Variant)
        .filter_map(|n| f.session.member_doc(file, n).map(|d| d.raw_markdown.clone()))
        .collect();
    assert_eq!(variants, ["Red channel.", "Green channel."]);

    let helper = entity_named(&f, file, "internal_helper");
    let hdoc = f.session.entity_doc(helper).expect("helper @doc");
    assert_eq!(hdoc.raw_markdown, "Generated summary.");
    assert!(hdoc.hidden);

    assert!(f.session.check_file_docs(file).is_empty());
}

#[test]
fn doc_include_attribute_loads_external_markdown() {
    let dir = std::env::temp_dir().join(format!("dark_doc_include_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let md_path = dir.join("guide.md");
    std::fs::write(&md_path, "Loaded from external guide.\n\nDetails here.\n").unwrap();
    let src_path = dir.join("mod.dk");
    let src = "@doc(include = \"guide.md\")\nrun :: fn() -> i32 = 42\n";

    let (f, file, _) = declare_file(src_path.to_str().unwrap(), src);
    let run = entity_named(&f, file, "run");
    let d = f.session.entity_doc(run).expect("included doc");
    assert_eq!(d.summary.as_deref(), Some("Loaded from external guide."));
    assert!(d.raw_markdown.contains("Details here."));
    assert!(f.session.check_file_docs(file).is_empty());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn detached_misplaced_duplicate_and_invalid_docs_are_reported() {
    let src = "\
/// Detached across blank line

a :: fn() -> i32 = 1

/// Interrupted by plain comment
// TODO: fix later
b :: fn() -> i32 = 2

//! Misplaced inner doc after declarations

/// Conflicting return docs.
///
/// > [!RETURNS]
/// > From callout.
c :: fn()
/// From inline arrow.
-> i32 = 3

@doc(bogus)
d :: fn() -> i32 = 4
";
    let (f, file, capture) = declare_file("bad_docs.dk", src);

    // `a` and `b` must NOT receive detached doc comments.
    assert!(f.session.entity_doc(entity_named(&f, file, "a")).is_none());
    assert!(f.session.entity_doc(entity_named(&f, file, "b")).is_none());

    let diags = f.session.check_file_docs(file);
    assert_eq!(
        diags
            .iter()
            .filter(|d| matches!(d, DocDiagnostic::DetachedDocComment { .. }))
            .count(),
        2,
        "{diags:?}"
    );
    assert_eq!(
        diags
            .iter()
            .filter(|d| matches!(d, DocDiagnostic::MisplacedInnerDoc { .. }))
            .count(),
        1,
        "{diags:?}"
    );
    assert_eq!(
        diags
            .iter()
            .filter(|d| matches!(d, DocDiagnostic::DuplicateReturnDoc { .. }))
            .count(),
        1,
        "{diags:?}"
    );
    assert_eq!(
        diags
            .iter()
            .filter(|d| matches!(d, DocDiagnostic::InvalidDocAttr { .. }))
            .count(),
        1,
        "{diags:?}"
    );

    // Emitting through the diagnostic consumer renders exact codes E316..E319.
    let count = f.session.report_file_docs(file);
    assert_eq!(count, 5);
    let rendered = capture.take();
    assert!(rendered.contains("E316"), "{rendered}");
    assert!(rendered.contains("E317"), "{rendered}");
    assert!(rendered.contains("E318"), "{rendered}");
    assert!(rendered.contains("E319"), "{rendered}");
}

#[test]
fn intra_doc_links_resolve_params_members_overloads_conformances_and_suggest_typos() {
    let src = "\
Eq :: trait {
    eq :: fn(self, other: Self) -> bool
}

/// A 2D point with [`Point.x`] and [`Point.y`], implementing [`Point: Eq`].
Point :: struct {
    x: i32,
    y: i32,
}

extend Point: Eq {
    eq :: fn(self, other: Point) -> bool = self.x == other.x
    distance :: fn(self) -> i32 = self.x + self.y
}

Color :: enum {
    red,
    green,
}

/// Adds two `i32`s using [`a`] and [`b`]; see also [`add(i64, i64)`], [`Point.distance`], [`Color.red`], [custom][`Point`], and [`its x`][`Point.x`].
/// Broken link: [`Piont`] and [`Point.distanc`].
add :: fn(a: i32, b: i32) -> i32 = a + b
add :: fn(a: i64, b: i64) -> i64 = a + b
";
    let (f, file, capture) = declare_file("links.dk", src);

    let add_id = entity_named(&f, file, "add");
    let add_doc = f.session.entity_doc(add_id).expect("add doc");
    let targets: Vec<&str> = add_doc.links.iter().map(|l| l.raw_target.as_str()).collect();
    assert_eq!(
        targets,
        ["a", "b", "add(i64, i64)", "Point.distance", "Color.red", "Point", "Point.x", "Piont", "Point.distanc"]
    );
    assert_eq!(add_doc.links[5].label.as_deref(), Some("custom"));
    // a code-styled label is a label, not a link of its own
    assert_eq!(add_doc.links[6].label.as_deref(), Some("`its x`"));

    // Parameter links resolve on `add`
    assert!(matches!(
        f.session.resolve_doc_link(file, Some(add_id), "a"),
        ResolvedLink::Param { index: 0, .. }
    ));
    assert!(matches!(
        f.session.resolve_doc_link(file, Some(add_id), "b"),
        ResolvedLink::Param { index: 1, .. }
    ));
    // Overload disambiguation
    let ov_i64 = f.session.resolve_doc_link(file, Some(add_id), "add(i64, i64)");
    let ov_i32 = f.session.resolve_doc_link(file, Some(add_id), "add(i32, i32)");
    assert!(matches!(ov_i64, ResolvedLink::Entity(_)));
    assert!(matches!(ov_i32, ResolvedLink::Entity(_)));
    assert_ne!(ov_i64, ov_i32);
    // Unqualified overloaded name returns OverloadSet
    assert!(matches!(
        f.session.resolve_doc_link(file, Some(add_id), "add"),
        ResolvedLink::OverloadSet(ref v) if v.len() == 2
    ));
    // Field, variant, method, and conformance links
    assert!(matches!(
        f.session.resolve_doc_link(file, None, "Point.x"),
        ResolvedLink::Field { index: 0, .. }
    ));
    assert!(matches!(
        f.session.resolve_doc_link(file, None, "Color.red"),
        ResolvedLink::Variant { index: 0, .. }
    ));
    assert!(matches!(
        f.session.resolve_doc_link(file, None, "Point.distance"),
        ResolvedLink::Entity(_)
    ));
    assert!(matches!(
        f.session.resolve_doc_link(file, None, "Point: Eq"),
        ResolvedLink::Conformance { .. }
    ));

    // Broken links report E320 with did-you-mean suggestions!
    let broken = f.session.check_file_doc_links(file);
    assert_eq!(broken.len(), 2, "{broken:?}");
    assert!(matches!(
        &broken[0],
        DocDiagnostic::BrokenDocLink { target, suggestion: Some(s), .. } if target == "Piont" && s == "Point"
    ));
    assert!(matches!(
        &broken[1],
        DocDiagnostic::BrokenDocLink { target, suggestion: Some(s), .. } if target == "Point.distanc" && s == "distance"
    ));

    let count = f.session.report_file_docs(file);
    assert_eq!(count, 2);
    let report = capture.take();
    assert!(report.contains("E320") && report.contains("Point"), "{report}");
}

#[test]
fn compiler_facts_and_safety_lint_surface_metadata() {
    let src = "\
Eq :: trait {
    eq :: fn(self, other: Self) -> bool
}

Point :: struct {
    x: i32,
    y: i32,
}

extend Point: Eq {
    eq :: fn(self, other: Point) -> bool = self.x == other.x
}

@pure
@export(\"fast_add\", cc = .c)
add :: fn(a: i32, b: i32) -> i32 = a + b

/// Safe raw write.
///
/// > [!SAFETY]
/// > Caller guarantees valid pointer.
@unsafe
good_unsafe :: fn() {}

/// Undocumented safety invariants.
@unsafe
bad_unsafe :: fn() {}
";
    let (f, file, _) = declare_file("facts.dk", src);

    let add_id = entity_named(&f, file, "add");
    let add_facts = f.session.entity_facts(add_id);
    assert!(add_facts.pure && add_facts.noexit);

    let pt_id = entity_named(&f, file, "Point");
    let pt_facts = f.session.entity_facts(pt_id);
    assert_eq!(pt_facts.conformances, ["Eq"]);

    let safety_diags = f.session.check_safety_docs(file);
    assert_eq!(safety_diags.len(), 1, "{safety_diags:?}");
    assert!(matches!(
        &safety_diags[0],
        DocDiagnostic::MissingSafetyDoc { name, .. } if name == "bad_unsafe"
    ));
}

#[test]
fn doctests_run_in_process_with_inline_assertions_setup_and_all_modifiers() {
    assert_eq!(
        rewrite_inline_assertions("add(2, 3) // => 5"),
        "__doctest_assert(add(2, 3) == 5)"
    );

    let src = "\
//! Module math doctests.
//!
//! ```dark
//! add(10, 20) // => 30
//! ```

use std.core.base

libc :: @library(\"c\")
@extern(libc, cc = .c) exit :: fn(code: i32)
@extern(libc, cc = .c) abort :: fn()

/// Adds two integers.
///
/// ```dark setup
/// base :: fn() -> i32 = 40
/// ```
///
/// ```dark
/// assert(add(base(), 2) == 42)
/// add(2, 3) // => 5
/// ```
///
/// ```dark check
/// x: i32 = add(1, 2)
/// ```
///
/// ```dark error(E270)
/// bad: i32 = true
/// ```
///
/// ```dark panic(\"integer overflow\")
/// big: i32 = 2147483647
/// add(big, 1);
/// ```
///
/// ```dark exit(7)
/// exit_now()
/// ```
///
/// ```dark abort
/// abort_now()
/// ```
///
/// ```dark ignore
/// this is not valid dark syntax @@@
/// ```
add :: fn(a: i32, b: i32) -> i32 = a + b

exit_now :: fn() { exit(7) }
abort_now :: fn() { abort() }
";
    let summary = run_doctests(&[("app", &[("math.dk", src)])], &DoctestOptions::default());
    assert!(
        summary.all_passed(),
        "expected all doctests to pass, got:\n{:#?}",
        summary.results
    );
    assert_eq!(summary.passed, 7, "{:#?}", summary.results);
    assert_eq!(summary.ignored, 1, "{:#?}", summary.results);
    assert_eq!(summary.failed, 0);

    // Fence info parsing sanity check
    let (lang, mods) = dark_lang_frontend::doc::parse_fence_info("dark panic(\"boom\") exit(2)");
    assert_eq!(lang, "dark");
    assert_eq!(
        mods,
        [
            FenceModifier::Panic(Some("boom".to_owned())),
            FenceModifier::Exit(2)
        ]
    );
}

#[test]
fn doc_generator_renders_html_markdown_and_json() {
    use dark_lang_frontend::doc::{DocFormat, write_docs};

    let src = "\
//! Geometry utilities for [`Point`].

/// A 2D point in screen space.
Point :: struct {
    /// Horizontal offset.
    x: i32,
    /// Vertical offset.
    y: i32,
}

/// Primary palette colors.
Color :: enum {
    /// Crimson red.
    red,
    /// Emerald green.
    green,
}

/// Divides [`n`] by [`d`], returning quotient and remainder.
///
/// > [!SAFETY]
/// > Caller must guarantee [`d`] is non-zero.
///
/// ```dark setup
/// HIDDEN_SETUP_MARKER :: 12345
/// ```
///
/// ```dark
/// divmod(7, 3) // => (2, 1)
/// ```
@unsafe
divmod :: fn(
    /// Dividend.
    n: i32,
    /// Divisor.
    d: i32,
) -> (
    /// Integer quotient.
    q: i32,
    /// Non-negative remainder.
    r: i32,
) = (n / d, n % d)

/// Internal helper that must never appear in generated docs.
@doc(hidden)
secret_internal :: fn() -> i32 = 99
";

    let (f, file, _capture) = declare_file("geom.dk", src);

    let tmp_root = std::env::temp_dir().join(format!(
        "dark_doc_render_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_root);

    // 1. HTML output (+ search-index.json)
    let html_dir = tmp_root.join("html");
    let html_files = write_docs(&f.session, &[file], &html_dir, DocFormat::Html)
        .expect("write html docs");
    assert!(html_files.iter().any(|p| p.ends_with("index.html")));
    assert!(html_files.iter().any(|p| p.ends_with("search-index.json")));
    assert!(html_files.iter().any(|p| p.ends_with("assets/style.css")));
    assert!(html_files.iter().any(|p| p.ends_with("assets/app.js")));
    assert!(html_files.iter().any(|p| p.ends_with("assets/src-viewer.js")));
    assert!(html_files.iter().any(|p| p.ends_with("assets/search-index.js")));
    assert!(html_files.iter().any(|p| p.ends_with("src/test_geom.html")));
    assert!(html_files.iter().any(|p| p.ends_with("src/test_geom.js")));
    assert!(html_files.iter().any(|p| p.ends_with("test_geom.struct.Point.html")));
    assert!(html_files.iter().any(|p| p.ends_with("test_geom.enum.Color.html")));

    let page_path = html_files
        .iter()
        .find(|p| p.file_name().and_then(|n| n.to_str()) == Some("test_geom.html"))
        .expect("test_geom.html generated");
    let html = std::fs::read_to_string(page_path).unwrap();
    assert!(html.contains("Geometry utilities for"), "{html}");
    assert!(
        html.contains("href=\"test_geom.struct.Point.html\""),
        "expected clickable link to dedicated Point page: {html}"
    );
    assert!(html.contains("class=\"callout callout-safety\""), "{html}");
    assert!(
        html.contains("<span class=\"badge\" data-badge=\"unsafe\">@unsafe</span>"),
        "{html}"
    );
    assert!(html.contains("Integer quotient."), "{html}");
    assert!(html.contains("Non-negative remainder."), "{html}");
    assert!(html.contains("divmod("), "{html}");
    assert!(html.contains("href=\"src/test_geom.html#L"), "expected source line link: {html}");
    assert!(
        !html.contains("HIDDEN_SETUP_MARKER"),
        "dark setup block must be stripped from rendered docs"
    );
    assert!(
        !html.contains("secret_internal"),
        "@doc(hidden) item must be omitted from rendered docs"
    );

    // Dedicated Rustdoc-style struct & enum pages carry fields, variants, and indented signatures.
    let point_html = std::fs::read_to_string(html_dir.join("test_geom.struct.Point.html")).unwrap();
    assert!(point_html.contains("Horizontal offset."), "{point_html}");
    assert!(point_html.contains("id=\"field-x\""), "{point_html}");
    assert!(point_html.contains("\n    x: <span class=\"tok-type\">i32</span>,"), "{point_html}");
    let color_html = std::fs::read_to_string(html_dir.join("test_geom.enum.Color.html")).unwrap();
    assert!(color_html.contains("Crimson red."), "{color_html}");
    assert!(color_html.contains("id=\"variant-red\""), "{color_html}");

    let search_json = std::fs::read_to_string(html_dir.join("search-index.json")).unwrap();
    assert!(search_json.contains("\"name\": \"test.geom.divmod\""), "{search_json}");
    assert!(search_json.contains("\"name\": \"test.geom.Point\""), "{search_json}");
    assert!(!search_json.contains("secret_internal"), "{search_json}");

    // 2. Markdown output
    let md_dir = tmp_root.join("md");
    let md_files = write_docs(&f.session, &[file], &md_dir, DocFormat::Markdown)
        .expect("write md docs");
    let md_page = md_files
        .iter()
        .find(|p| p.file_name().and_then(|n| n.to_str()) == Some("test_geom.md"))
        .expect("test_geom.md generated");
    let md = std::fs::read_to_string(md_page).unwrap();
    assert!(md.contains("## `divmod`"), "{md}");
    assert!(md.contains("| `n` | `i32` | Dividend. |"), "{md}");
    assert!(md.contains("| `q` | `i32` | Integer quotient. |"), "{md}");
    assert!(md.contains("| `x` | `i32` | Horizontal offset. |"), "{md}");
    assert!(md.contains("| `red` | `` | Crimson red. |"), "{md}");
    assert!(!md.contains("HIDDEN_SETUP_MARKER"), "{md}");
    assert!(!md.contains("secret_internal"), "{md}");

    // 3. JSON output
    let json_dir = tmp_root.join("json");
    let json_files = write_docs(&f.session, &[file], &json_dir, DocFormat::Json)
        .expect("write json docs");
    assert_eq!(json_files.len(), 1);
    let json = std::fs::read_to_string(&json_files[0]).unwrap();
    assert!(json.contains("\"modules\""), "{json}");
    assert!(json.contains("\"name\": \"divmod\""), "{json}");
    assert!(json.contains("\"summary\": \"A 2D point in screen space.\""), "{json}");
    assert!(!json.contains("secret_internal"), "{json}");

    let _ = std::fs::remove_dir_all(&tmp_root);
}

#[test]
fn stdlib_all_modules_have_valid_docs_and_links() {
    use dark_lang_frontend::workspace::Workspace;
    use std::path::Path;

    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let mut f = Frontend::new(consumer);
    let stdlib_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/stdlib");
    let std_pkg = f.add_package("std");
    let files = f.add_dir(std_pkg, &stdlib_root.join("std")).expect("load std");
    f.set_workspace(Workspace::std(std_pkg));

    let keys: Vec<_> = files
        .iter()
        .map(|&fid| f.key(UnitId::File(fid), FileStage::Imported))
        .collect();
    assert!(matches!(f.run(&keys), Outcome::Done), "{}", capture.take());

    let mut all_issues = Vec::new();
    for &fid in &files {
        let name = f.session.sources.get(fid).module.clone();
        assert!(
            f.session.file_doc(fid).is_some(),
            "stdlib module `{name}` is missing a `//!` module doc comment"
        );
        for d in f.session.check_file_docs(fid) {
            all_issues.push(format!("{name}: {d:?}"));
        }
        for d in f.session.check_file_doc_links(fid) {
            all_issues.push(format!("{name}: {d:?}"));
        }
        for d in f.session.check_safety_docs(fid) {
            all_issues.push(format!("{name}: {d:?}"));
        }
    }
    assert!(
        all_issues.is_empty(),
        "stdlib doc diagnostics found:\n{}",
        all_issues.join("\n")
    );
}

#[test]
fn doc_hidden_members_and_doc_opaque_hide_struct_and_enum_bodies() {
    use dark_lang_frontend::doc::{collect_docs, render_html};

    let src = "\
//! Test module for hidden fields, hidden variants, and `@doc(opaque)`.

/// All fields hidden via `@doc(hidden)`.
@repr(transparent)
Handle :: struct {
    @doc(hidden)
    raw: u64,
}

/// Struct with one public field and one `@doc(hidden)` field.
Mixed :: struct {
    /// Public value.
    value: i32,
    @doc(hidden)
    internal_tag: u8,
}

/// Whole body hidden via `@doc(opaque)`.
@doc(opaque)
OpaqueBox :: struct {
    a: i32,
    b: i32,
}

/// Enum with a `@doc(hidden)` internal variant.
Status :: enum {
    /// Succeeded.
    ok,
    @doc(hidden)
    internal_sentinel,
}

/// Enum whose entire body is `@doc(opaque)`.
@doc(opaque)
SecretKind :: enum {
    alpha,
    beta,
}
";
    let (f, file, _capture) = declare_file("hidden_bodies.dk", src);
    assert!(f.session.check_file_docs(file).is_empty());

    let modules = collect_docs(&f.session, &[file]);
    assert_eq!(modules.len(), 1);
    let items = &modules[0].items;
    let by_name = |n: &str| items.iter().find(|i| i.name == n).expect(n);

    // 1. All-hidden struct fields -> `{ /* internal */ }` and empty Fields table.
    let handle = by_name("Handle");
    assert_eq!(handle.signature, "@repr(transparent)\nHandle :: struct { /* internal */ }");
    assert!(handle.fields.is_empty());

    // 2. Partial hidden struct field -> visible field + `/* ... */`, only visible in Fields table.
    let mixed = by_name("Mixed");
    assert!(mixed.signature.contains("value: i32,"), "{}", mixed.signature);
    assert!(mixed.signature.contains("/* ... */"), "{}", mixed.signature);
    assert!(!mixed.signature.contains("internal_tag"), "{}", mixed.signature);
    assert_eq!(mixed.fields.len(), 1);
    assert_eq!(mixed.fields[0].name, "value");

    // 3. `@doc(opaque)` struct -> `{ /* internal */ }` and empty Fields table.
    let opaque_box = by_name("OpaqueBox");
    assert_eq!(opaque_box.signature, "OpaqueBox :: struct { /* internal */ }");
    assert!(opaque_box.fields.is_empty());

    // 4. Enum with `@doc(hidden)` variant -> visible variant + `/* ... */`, only visible in Variants.
    let status = by_name("Status");
    assert!(status.signature.contains("ok,"), "{}", status.signature);
    assert!(status.signature.contains("/* ... */"), "{}", status.signature);
    assert!(!status.signature.contains("internal_sentinel"), "{}", status.signature);
    assert_eq!(status.variants.len(), 1);
    assert_eq!(status.variants[0].name, "ok");

    // 5. `@doc(opaque)` enum -> `{ /* internal */ }` and empty Variants table.
    let secret = by_name("SecretKind");
    assert_eq!(secret.signature, "SecretKind :: enum { /* internal */ }");
    assert!(secret.variants.is_empty());

    // Rendered HTML (module page + all dedicated type/enum pages) must not leak any hidden field/variant names.
    for (fname, content) in render_html(&modules) {
        if fname.ends_with(".html") && !fname.starts_with("src/") {
            assert!(!content.contains("internal_tag"), "{fname}: {content}");
            assert!(!content.contains("internal_sentinel"), "{fname}: {content}");
            assert!(!content.contains("alpha"), "{fname}: {content}");
        }
    }
}

#[test]
fn stdlib_core_doctests_pass() {
    use std::path::Path;

    // every `.dk` under `core`, its subdirectories included (`core/geom/vec.dk`)
    fn collect(dir: &Path, prefix: &str, out: &mut Vec<(String, String)>) {
        for e in std::fs::read_dir(dir).expect("read a stdlib directory").filter_map(|e| e.ok()) {
            let path = e.path();
            let name = format!("{prefix}/{}", e.file_name().to_string_lossy());
            if path.is_dir() {
                collect(&path, &name, out);
            } else if path.extension().and_then(|s| s.to_str()) == Some("dk") {
                out.push((name, std::fs::read_to_string(&path).expect("read .dk")));
            }
        }
    }
    let core_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/stdlib/std/core");
    let mut entries: Vec<(String, String)> = Vec::new();
    collect(&core_dir, "core", &mut entries);
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    let borrowed: Vec<(&str, &str)> = entries
        .iter()
        .map(|(n, s)| (n.as_str(), s.as_str()))
        .collect();
    let summary = run_doctests(&[("std", &borrowed)], &DoctestOptions::default());
    assert!(
        summary.all_passed(),
        "stdlib core doctest failures:\n{:#?}",
        summary
            .results
            .iter()
            .filter(|r| matches!(r.status, dark_lang_frontend::doc::DoctestStatus::Failed(_)))
            .collect::<Vec<_>>()
    );
    assert!(
        summary.passed >= 20,
        "expected >= 20 passing stdlib doctests, got {} (ignored {})",
        summary.passed,
        summary.ignored
    );
}

#[test]
fn private_items_members_and_extensions_are_hidden_from_docs() {
    use dark_lang_frontend::doc::{collect_docs, render_html, render_json, render_markdown};

    let src = "\
//! Public module with private internals.

/// Public struct with a private field.
Boxed :: struct {
    /// Visible public field.
    pub_val: i32,
    @private
    pkg_secret: i32,
    @private(file)
    file_secret: i32,
}

/// Public struct whose fields are all private.
OpaqueHandle :: struct {
    @private
    raw_handle: u64,
}

/// Public enum with a private variant.
Event :: enum {
    /// Public event.
    ready,
    @private
    internal_tick,
}

/// Public trait with a private helper member.
Service :: trait {
    /// Public trait method.
    run :: fn(self)
    @private
    internal_hook :: fn(self)
}

/// Package-private helper type.
@private
PrivateHelper :: struct {
    x: i32,
}

extend PrivateHelper {
    helper_method :: fn(self) -> i32 = self.x
}

/// File-private helper function.
@private(file)
file_only_fn :: fn() -> i32 = 1

/// Private trait that must not leak into `Implements:` or extensions.
@private
InternalTrait :: trait {
    seal :: fn(self)
}

extend Boxed: InternalTrait {
    seal :: fn(self) {}
}

extend Boxed {
    /// Public method on `Boxed`.
    get :: fn(self) -> i32 = self.pub_val
    @private
    secret_method :: fn(self) -> i32 = self.pkg_secret
}
";
    let (f, file, _capture) = declare_file("privacy.dk", src);
    assert!(f.session.check_file_docs(file).is_empty());

    let modules = collect_docs(&f.session, &[file]);
    assert_eq!(modules.len(), 1);
    let m = &modules[0];

    // Only public top-level items are exported.
    let names: Vec<&str> = m.items.iter().map(|i| i.name.as_str()).collect();
    assert_eq!(names, ["Boxed", "OpaqueHandle", "Event", "Service"]);

    // Struct with mixed public/private fields hides private fields and keeps public ones.
    let boxed = m.items.iter().find(|i| i.name == "Boxed").unwrap();
    assert_eq!(boxed.fields.len(), 1);
    assert_eq!(boxed.fields[0].name, "pub_val");
    assert!(boxed.signature.contains("pub_val: i32,"), "{}", boxed.signature);
    assert!(boxed.signature.contains("/* ... */"), "{}", boxed.signature);
    assert!(!boxed.signature.contains("pkg_secret"));
    assert!(!boxed.signature.contains("file_secret"));
    assert!(boxed.facts.conformances.is_empty(), "{:?}", boxed.facts.conformances);

    // All-private struct renders `{ /* internal */ }` with no Fields table.
    let handle = m.items.iter().find(|i| i.name == "OpaqueHandle").unwrap();
    assert_eq!(handle.signature, "OpaqueHandle :: struct { /* internal */ }");
    assert!(handle.fields.is_empty());

    // Enum hides private variant.
    let ev = m.items.iter().find(|i| i.name == "Event").unwrap();
    assert_eq!(ev.variants.len(), 1);
    assert_eq!(ev.variants[0].name, "ready");
    assert!(!ev.signature.contains("internal_tick"));

    // Trait hides private member.
    let svc = m.items.iter().find(|i| i.name == "Service").unwrap();
    assert_eq!(svc.trait_methods.len(), 1);
    assert_eq!(svc.trait_methods[0].name, "run");
    assert!(!svc.signature.contains("internal_hook"));

    // Only `extend Boxed` (with public method `get`) is exported; `extend PrivateHelper`
    // and `extend Boxed: InternalTrait` and `secret_method` are omitted.
    assert_eq!(m.extensions.len(), 1, "{:#?}", m.extensions);
    assert_eq!(m.extensions[0].methods.len(), 1);
    assert_eq!(m.extensions[0].methods[0].name, "get");

    // Verify none of the private identifiers leak into HTML, search index, Markdown, or JSON.
    let html_files = render_html(&modules);
    let search_json = &html_files
        .iter()
        .find(|(k, _)| k == "search-index.json")
        .unwrap()
        .1;
    let md_files = render_markdown(&modules);
    let page_md = &md_files
        .iter()
        .find(|(k, _)| k == "test_privacy.md")
        .unwrap()
        .1;
    let doc_json = render_json(&modules);

    for forbidden in [
        "pkg_secret",
        "file_secret",
        "raw_handle",
        "internal_tick",
        "internal_hook",
        "PrivateHelper",
        "helper_method",
        "file_only_fn",
        "InternalTrait",
        "seal",
        "secret_method",
    ] {
        for (fname, content) in &html_files {
            if fname.ends_with(".html") && !fname.starts_with("src/") {
                assert!(!content.contains(forbidden), "{fname} leaked `{forbidden}`");
            }
        }
        assert!(!search_json.contains(forbidden), "search index leaked `{forbidden}`");
        assert!(!page_md.contains(forbidden), "Markdown leaked `{forbidden}`");
        assert!(!doc_json.contains(forbidden), "JSON leaked `{forbidden}`");
    }
}

#[test]
fn rustdoc_type_pages_colocate_methods_traits_and_ucs_functions() {
    use dark_lang_frontend::doc::{collect_docs, render_html};

    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let mut f = Frontend::new(consumer);
    let pkg = f.add_package("app");
    let vec_file = f.add_file(
        pkg,
        "vec.dk",
        "\
//! Vector math module.

/// Printable trait.
Show :: trait {
    /// Formats `self`.
    show :: fn(self) -> i32
}

/// A 2D vector.
Vec2 :: struct {
    /// Horizontal component.
    x: i32,
    /// Vertical component.
    y: i32,
}

extend Vec2 {
    /// Squared Euclidean length.
    len_sq :: fn(self) -> i32 = self.x * self.x + self.y * self.y
}

extend Vec2: Show {
    /// Returns sum of components.
    show :: fn(self) -> i32 = self.x + self.y
}

/// Universal-call helper taking `Vec2` as first parameter (`v.dot(other)`).
dot :: fn(a: Vec2, b: Vec2) -> i32 = a.x * b.x + a.y * b.y

/// Constructor returning `Vec2`.
origin :: fn() -> Vec2 = Vec2.{ x = 0, y = 0 }
",
    );
    let extra_file = f.add_file(
        pkg,
        "extra.dk",
        "\
//! Cross-module extensions on `Vec2`.
use .vec.{ Vec2 }

extend Vec2 {
    /// Cross-module inherent method.
    manhattan :: fn(self) -> i32 = self.x + self.y
}
",
    );
    let keys = [
        f.key(UnitId::File(vec_file), FileStage::Imported),
        f.key(UnitId::File(extra_file), FileStage::Imported),
    ];
    assert!(matches!(f.run(&keys), Outcome::Done), "{}", capture.take());

    let modules = collect_docs(&f.session, &[vec_file, extra_file]);
    let html_files = render_html(&modules);
    let get_file = |name: &str| {
        html_files
            .iter()
            .find(|(k, _)| k == name)
            .unwrap_or_else(|| panic!("missing generated file `{name}`"))
            .1
            .as_str()
    };

    // 1. Dedicated `Vec2` page co-locates fields, same-module & cross-module methods,
    //    trait impls, UCS function (`dot`), and constructor (`origin`) + sidebar navigation!
    let vec_page = get_file("app_vec.struct.Vec2.html");
    assert!(vec_page.contains("Fields"), "{vec_page}");
    assert!(vec_page.contains("href=\"#field-x\""), "{vec_page}");
    assert!(vec_page.contains("Methods"), "{vec_page}");
    assert!(vec_page.contains("len_sq"), "{vec_page}");
    assert!(vec_page.contains("manhattan"), "{vec_page}");
    assert!(vec_page.contains("from app.extra"), "{vec_page}");
    assert!(vec_page.contains("Trait Impls"), "{vec_page}");
    assert!(vec_page.contains("app_vec.trait.Show.html"), "{vec_page}");
    assert!(vec_page.contains("Functions (UCS)"), "{vec_page}");
    assert!(vec_page.contains("dot"), "{vec_page}");
    assert!(vec_page.contains("origin"), "{vec_page}");

    // 2. Dedicated `Show` trait page lists `Vec2` under Implementors!
    let show_page = get_file("app_vec.trait.Show.html");
    assert!(show_page.contains("Implementors"), "{show_page}");
    assert!(show_page.contains("app_vec.struct.Vec2.html"), "{show_page}");

    // 3. Module page groups Structs & Traits cleanly without duplicating `extend Vec2` or nesting `<a>` tags!
    //    Types inside code blocks (signatures, tables, examples) are clickable links to their defs!
    let mod_page = get_file("app_vec.html");
    assert!(mod_page.contains("app_vec.struct.Vec2.html"), "{mod_page}");
    assert!(mod_page.contains("app_vec.trait.Show.html"), "{mod_page}");
    assert!(
        mod_page.contains("<a class=\"tok-type tok-link\" href=\"app_vec.struct.Vec2.html\">Vec2</a>"),
        "expected clickable type link inside code block: {mod_page}"
    );
    assert!(
        vec_page.contains("<a class=\"tok-type tok-link\" href=\"app_vec.trait.Show.html\">Show</a>"),
        "expected clickable trait link inside extension header: {vec_page}"
    );
    assert!(!mod_page.contains("<a class=\"item-dir-row\""), "{mod_page}");
    assert!(!mod_page.contains("Blanket &amp; Primitive Implementations"), "{mod_page}");
}

#[test]
fn guide_and_tutorial_ship_with_the_html_site() {
    use dark_lang_frontend::doc::render_html;

    let files: std::collections::HashMap<String, String> = render_html(&[]).into_iter().collect();
    for page in ["index.html", "book.html", "tutorial.html", "book-ownership.html", "tutorial-6-tests.html"] {
        assert!(files.contains_key(page), "missing {page}");
    }
    // every link between the guide pages leads to a page, and to a heading where it names one
    for (name, html) in files.iter().filter(|(name, _)| name.ends_with(".html")) {
        for href in html.split("href=\"").skip(1).filter_map(|rest| rest.split('"').next()) {
            if href.starts_with("http") || href.starts_with("assets/") {
                continue;
            }
            let (page, anchor) = href.split_once('#').unwrap_or((href, ""));
            let target = if page.is_empty() { Some(html) } else { files.get(page) };
            let target = target.unwrap_or_else(|| panic!("{name}: broken link {href}"));
            assert!(anchor.is_empty() || target.contains(&format!("id=\"{anchor}\"")), "{name}: broken anchor {href}");
        }
    }
}
