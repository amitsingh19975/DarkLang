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

/// Adds two `i32`s using [`a`] and [`b`]; see also [`add(i64, i64)`], [`Point.distance`], [`Color.red`], and [custom][`Point`].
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
        ["a", "b", "add(i64, i64)", "Point.distance", "Color.red", "Point", "Piont", "Point.distanc"]
    );
    assert_eq!(add_doc.links[5].label.as_deref(), Some("custom"));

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

@export(\"fast_add\", cc = .c)
add :: fn.pure(a: i32, b: i32) -> i32 = a + b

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

use core.base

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

    let page_path = html_files
        .iter()
        .find(|p| p.file_name().and_then(|n| n.to_str()) == Some("test_geom.html"))
        .expect("test_geom.html generated");
    let html = std::fs::read_to_string(page_path).unwrap();
    assert!(html.contains("Geometry utilities for"), "{html}");
    assert!(
        html.contains("href=\"#struct-Point-"),
        "expected clickable resolved link: {html}"
    );
    assert!(html.contains("class=\"callout callout-safety\""), "{html}");
    assert!(
        html.contains("<span class=\"badge\" data-badge=\"unsafe\">@unsafe</span>"),
        "{html}"
    );
    assert!(html.contains("Integer quotient."), "{html}");
    assert!(html.contains("Non-negative remainder."), "{html}");
    assert!(html.contains("Horizontal offset."), "{html}");
    assert!(html.contains("Crimson red."), "{html}");
    assert!(html.contains("divmod("), "{html}");
    assert!(html.contains("href=\"src/test_geom.html#L"), "expected source line link: {html}");
    // Struct fields inside signatures must preserve their 4-space indentation.
    assert!(html.contains("\n    x: <span class=\"tok-type\">i32</span>,"), "{html}");
    assert!(
        !html.contains("HIDDEN_SETUP_MARKER"),
        "dark setup block must be stripped from rendered docs"
    );
    assert!(
        !html.contains("secret_internal"),
        "@doc(hidden) item must be omitted from rendered docs"
    );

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
    let core_pkg = f.add_package("core");
    let std_pkg = f.add_package("std");
    let mut files = f.add_dir(core_pkg, &stdlib_root.join("core")).expect("load core");
    files.extend(f.add_dir(std_pkg, &stdlib_root.join("std")).expect("load std"));
    f.set_workspace(Workspace::std(core_pkg, std_pkg));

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
