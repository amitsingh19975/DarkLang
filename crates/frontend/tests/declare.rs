//! Declaring: an entity per top-level declaration, each module's scope, `use` resolved (globs, item imports, module
//! aliases), the import checks, and looking names up (own names, then globs; no re-export; did-you-mean).

use std::path::Path;

use dark_lang_diagnostics::consumer::StringConsumer;
use dark_lang_frontend::ids::{EntityId, FileId};
use dark_lang_frontend::names::scope::{Lookup, lookup};
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::entity::{EntityKind, Flavour, Import, Visibility};
use dark_lang_frontend::units::{EntityStage, FileStage, UnitId};
use dark_lang_frontend::workspace::Workspace;

/// Packages of files (`(package, [(name, text)])`), every file declared and its imports checked: the front end, the
/// files by package, and what was reported.
fn declared(packages: &[(&str, &[(&str, &str)])]) -> (Frontend, Vec<Vec<FileId>>, String) {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let mut files = Vec::new();
    for (package, sources) in packages {
        let p = fe.add_package(package);
        files.push(
            sources
                .iter()
                .map(|(name, text)| fe.add_file(p, name, *text))
                .collect::<Vec<_>>(),
        );
    }
    let keys: Vec<_> = files
        .iter()
        .flatten()
        .map(|&f| fe.key(UnitId::File(f), FileStage::Imported))
        .collect();
    assert!(matches!(fe.run(&keys), Outcome::Done), "every file is declared");
    let report = consumer.take();
    (fe, files, report)
}

fn app(sources: &[(&str, &str)]) -> (Frontend, Vec<FileId>, String) {
    let (fe, mut files, report) = declared(&[("app", sources)]);
    (fe, files.remove(0), report)
}

/// The name `name` looked up in `file`.
fn find(fe: &Frontend, file: FileId, name: &str) -> Lookup {
    let id = fe.session.stores.identifiers().intern(name);
    lookup(&fe.session.sources, &fe.session.entities, file, id)
}

/// The one entity `name` names in `file`.
fn one(fe: &Frontend, file: FileId, name: &str) -> EntityId {
    match find(fe, file, name) {
        Lookup::Found(ids) if ids.len() == 1 => ids[0],
        other => panic!("{name}: {other:?}"),
    }
}

fn codes(report: &str) -> Vec<&str> {
    report
        .lines()
        .filter_map(|l| l.strip_prefix("error[").and_then(|x| x.split(']').next()))
        .collect()
}

// MARK: Entities

#[test]
fn every_declaration_is_an_entity_of_its_kind() {
    let src = "f :: fn() { }\n\
               g :: fn.ir(%a: i32) -> i32 {\n    func.return %a : i32\n}\n\
               h :: fn.op(a: i32) -> i32 = a\n\
               S :: struct { x: i32 }\n\
               E :: enum { a, b }\n\
               U :: union { a: i32 }\n\
               T :: trait { }\n\
               N :: 3\n\
               v := 1\n\
               - :: @operator(.prefix, name = \"negation\")\n\
               extend S { }\n\
               @private p :: 1\n\
               @private(file) q :: 2\n";
    let (fe, files, report) = app(&[("a.dk", src)]);
    assert!(report.is_empty(), "{report}");
    let f = files[0];
    let kind = |name| fe.session.entities.get(one(&fe, f, name)).kind;
    assert_eq!(kind("f"), EntityKind::Function(Flavour::Plain));
    assert_eq!(kind("g"), EntityKind::Function(Flavour::Ir));
    assert_eq!(kind("h"), EntityKind::Function(Flavour::Op));
    assert_eq!(kind("S"), EntityKind::Struct);
    assert_eq!(kind("E"), EntityKind::Enum);
    assert_eq!(kind("U"), EntityKind::Union);
    assert_eq!(kind("T"), EntityKind::Trait);
    assert_eq!(kind("N"), EntityKind::Constant);
    assert_eq!(kind("v"), EntityKind::Variable);
    assert_eq!(kind("-"), EntityKind::Operator);
    let vis = |name| fe.session.entities.get(one(&fe, f, name)).visibility;
    assert_eq!(vis("p"), Visibility::Package);
    assert_eq!(vis("q"), Visibility::File);
    assert_eq!(vis("N"), Visibility::Public);
    // the extension has no name; every entity reached `Declared`
    assert_eq!(fe.session.entities.len(), 13);
    let extension = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| fe.session.entities.get(e).kind == EntityKind::Extension)
        .expect("the extension");
    assert_eq!(fe.session.entities.get(extension).name, None);
    for i in 0..fe.session.entities.len() {
        let key = fe.key(UnitId::Entity(EntityId::new(i as i32)), EntityStage::Declared);
        assert!(fe.sched.stages().reached(key));
    }
}

#[test]
fn functions_and_operators_share_a_name_and_nothing_else_does() {
    let (fe, files, report) = app(&[(
        "a.dk",
        "f :: fn() { }\nf :: fn(a: i32) { }\n\
         + :: @operator(.prefix)\n+ :: @operator(.infix)\n\
         x :: 1\nx :: fn() { }\nS :: struct { }\nS :: 2\n",
    )]);
    assert_eq!(codes(&report), ["E255", "E255"], "{report}");
    assert!(report.contains("first declared here"), "{report}");
    let f = files[0];
    assert!(matches!(find(&fe, f, "f"), Lookup::Found(ids) if ids.len() == 2));
    assert!(matches!(find(&fe, f, "+"), Lookup::Found(ids) if ids.len() == 2));
    // the first declaration keeps the name
    assert_eq!(fe.session.entities.get(one(&fe, f, "x")).kind, EntityKind::Constant);
    assert_eq!(fe.session.entities.get(one(&fe, f, "S")).kind, EntityKind::Struct);
}

#[test]
fn lowering_has_no_producer_yet() {
    let (mut fe, files, _) = app(&[("a.dk", "f :: fn() { }")]);
    let f = one(&fe, files[0], "f");
    match fe.run(&[fe.key(UnitId::Entity(f), EntityStage::Lowered)]) {
        Outcome::Stuck(r) => assert_eq!(r.no_producer.len(), 1),
        Outcome::Done => panic!("nothing lowers yet"),
    }
}

// MARK: Imports

#[test]
fn a_glob_sees_another_modules_public_names_but_not_its_imports() {
    let (fe, files, report) = app(&[
        ("a.dk", "use .b\nmine :: 1\n"),
        ("b.dk", "use .c.{ deep }\nshared :: 2\n@private(file) hidden :: 3\n@private kept :: 4\n"),
        ("c.dk", "deep :: 5\n"),
    ]);
    assert!(report.is_empty(), "{report}");
    let (a, b) = (files[0], files[1]);
    let shared = one(&fe, a, "shared");
    assert_eq!(fe.session.entities.get(shared).file, b);
    one(&fe, a, "mine");
    // package-private is seen in the package; file-private and an import are not
    one(&fe, a, "kept");
    assert!(matches!(find(&fe, a, "hidden"), Lookup::Missing { .. }));
    assert!(matches!(find(&fe, a, "deep"), Lookup::Missing { .. }));
    // the module that imports it sees the declaration it names
    assert_eq!(fe.session.entities.get(one(&fe, b, "deep")).file, files[2]);
}

#[test]
fn a_name_two_globs_declare_is_ambiguous_and_a_miss_suggests() {
    let (fe, files, report) = app(&[
        ("a.dk", "use .b\nuse .c\n"),
        ("b.dk", "both :: 1\nlength :: 2\n"),
        ("c.dk", "both :: 3\n"),
    ]);
    assert!(report.is_empty(), "{report}");
    assert!(matches!(find(&fe, files[0], "both"), Lookup::Ambiguous(m) if m.as_slice() == [files[1], files[2]]));
    assert_eq!(find(&fe, files[0], "lenght"), Lookup::Missing);
    let typo = fe.session.stores.identifiers().intern("lenght");
    assert_eq!(
        dark_lang_frontend::names::scope::suggest_in_scope(
            &fe.session.sources,
            &fe.session.entities,
            files[0],
            typo,
        ),
        Some("length".into()),
    );
}

#[test]
fn item_imports_and_module_aliases() {
    let (fe, files, report) = app(&[
        ("a.dk", "use .b.{ x, y }\nz :: use .b.w\nm :: use .b\n"),
        ("b.dk", "x :: 1\ny :: fn() { }\ny :: fn(a: i32) { }\nw :: 2\n"),
    ]);
    assert!(report.is_empty(), "{report}");
    let (a, b) = (files[0], files[1]);
    // an item import stands for what it names: an overload set stays one
    assert_eq!(fe.session.entities.get(one(&fe, a, "x")).file, b);
    assert!(matches!(find(&fe, a, "y"), Lookup::Found(ids) if ids.len() == 2));
    assert_eq!(fe.session.entities.get(one(&fe, a, "z")).file, b);
    // a module alias is the import
    assert_eq!(
        fe.session.entities.get(one(&fe, a, "m")).kind,
        EntityKind::Import(Import::Module(b))
    );
}

#[test]
fn imports_across_packages() {
    let (fe, files, report) = declared(&[
        ("geom", &[("vec.dk", "Vec2 :: struct { }\n@private inner :: 1\n"), ("module.dk", "entry :: 1\n")]),
        ("app", &[("main.dk", "use geom.vec\nuse geom\nV :: use geom.vec.Vec2\n")]),
    ]);
    assert!(report.is_empty(), "{report}");
    let main = files[1][0];
    assert_eq!(fe.session.entities.get(one(&fe, main, "Vec2")).file, files[0][0]);
    assert_eq!(fe.session.entities.get(one(&fe, main, "V")).file, files[0][0]);
    // `use geom` is the package's entry module; package-private names stay in the package
    assert_eq!(fe.session.entities.get(one(&fe, main, "entry")).file, files[0][1]);
    assert!(matches!(find(&fe, main, "inner"), Lookup::Missing { .. }));
}

#[test]
fn modules_that_import_from_each_other_are_declared() {
    let (fe, files, report) = app(&[
        ("a.dk", "use .b.{ fromB }\nfromA :: 1\n"),
        ("b.dk", "use .a.{ fromA }\nfromB :: 2\n"),
    ]);
    assert!(report.is_empty(), "{report}");
    assert_eq!(fe.session.entities.get(one(&fe, files[0], "fromB")).file, files[1]);
    assert_eq!(fe.session.entities.get(one(&fe, files[1], "fromA")).file, files[0]);
}

#[test]
fn import_errors() {
    let (_, _, report) = declared(&[
        ("lib", &[("m.dk", "@private secret :: 1\nopen :: 2\n")]),
        (
            "app",
            &[
                (
                    "a.dk",
                    "use .nowhere\nuse lib.gone\nuse lib.m.{ opne, secret }\nuse .b.{ local }\nuse nopkg\n",
                ),
                ("b.dk", "@private(file) local :: 1\n"),
            ],
        ),
    ]);
    assert_eq!(
        codes(&report),
        ["E256", "E256", "E257", "E258", "E258", "E256"],
        "{report}"
    );
    assert!(report.contains("did you mean `open`?"), "{report}");
    assert!(report.contains("private to its package") && report.contains("private to its file"), "{report}");
}

#[test]
fn an_unknown_module_suggests_the_closest() {
    let (_, _, report) = declared(&[
        ("geom", &[("vec.dk", "Vec2 :: struct { }\n")]),
        ("app", &[("main.dk", "use geom.vecc\nuse geomm.vec\n")]),
    ]);
    assert_eq!(codes(&report), ["E256", "E256"], "{report}");
    // a fix-it that writes the module's, and the package's, name in
    assert!(report.contains("vecc → vec") && report.contains("geomm → geom"), "{report}");
}

#[test]
fn an_import_clashing_with_a_declaration_is_declared_twice() {
    let (_, _, report) = app(&[("a.dk", "use .b.{ x }\nx :: 1\n"), ("b.dk", "x :: 2\n")]);
    assert_eq!(codes(&report), ["E255"], "{report}");
}

#[test]
fn use_export_glob_selective_transitive_diamond_and_cycle() {
    let (fe, files, report) = declared(&[
        (
            "lib",
            &[
                ("leaf.dk", "Leaf :: struct { }\nright :: 1\n@private pkgOnly :: 2\n@private(file) fileOnly :: 3\n"),
                ("mid.dk", "use.export .leaf\nMid :: struct { }\n"),
                ("sel.dk", "use.export .leaf.{ Leaf }\nuse.export .mid.Mid\n"),
                ("facade.dk", "use.export .mid\n@private use.export .internal\n"),
                ("internal.dk", "Internal :: struct { }\n"),
                ("sibling.dk", "use .facade\n"),
                ("cyc_a.dk", "use.export .cyc_b\nfromA :: 1\n"),
                ("cyc_b.dk", "use.export .cyc_a\nfromB :: 2\n"),
            ],
        ),
        (
            "app",
            &[
                // Diamond import: both `lib.facade` and `lib.leaf` expose `Leaf` (same entity -> not ambiguous)
                ("main.dk", "use lib.facade\nuse lib.leaf\nuse lib.sel.{ Leaf, Mid }\nuse lib.cyc_a\n"),
            ],
        ),
    ]);
    assert!(report.is_empty(), "{report}");
    let leaf = files[0][0];
    let mid = files[0][1];
    let internal = files[0][4];
    let sibling = files[0][5];
    let cyc_a = files[0][6];
    let cyc_b = files[0][7];
    let app_main = files[1][0];

    // Transitive glob + diamond re-export resolves cleanly to the original entity.
    assert_eq!(fe.session.entities.get(one(&fe, app_main, "Leaf")).file, leaf);
    assert_eq!(fe.session.entities.get(one(&fe, app_main, "Mid")).file, mid);
    assert_eq!(fe.session.entities.get(one(&fe, app_main, "right")).file, leaf);

    // `@private use.export` is visible inside the same package (`sibling`), hidden across packages (`app_main`).
    assert_eq!(fe.session.entities.get(one(&fe, sibling, "Internal")).file, internal);
    assert!(matches!(find(&fe, app_main, "Internal"), Lookup::Missing { .. }));
    // `@private` and `@private(file)` items in `leaf` never leak through public `use.export` to `app`.
    assert!(matches!(find(&fe, app_main, "pkgOnly"), Lookup::Missing { .. }));
    assert!(matches!(find(&fe, app_main, "fileOnly"), Lookup::Missing { .. }));
    // Mutual `use.export` cycle terminates and exposes both sides.
    assert_eq!(fe.session.entities.get(one(&fe, app_main, "fromA")).file, cyc_a);
    assert_eq!(fe.session.entities.get(one(&fe, app_main, "fromB")).file, cyc_b);
}

#[test]
fn use_export_visibility_and_suggestions() {
    let (_, _, report) = declared(&[
        (
            "lib",
            &[
                ("secret.dk", "@private hidden :: 1\nopen :: 2\n"),
                // Publicly re-exporting a `@private` item must fail with E258 + `@private use.export` fix-it.
                ("bad.dk", "use.export .secret.{ hidden }\n"),
                ("good.dk", "@private use.export .secret.{ hidden }\nuse.export .secret.{ open }\n"),
            ],
        ),
        (
            "app",
            &[
                // External package cannot import a `@private use.export` item, and typo suggests re-exported `open`.
                ("main.dk", "use lib.good.{ hidden, opne }\n"),
            ],
        ),
    ]);
    assert_eq!(codes(&report), ["E258", "E258", "E257"], "{report}");
    assert!(report.contains("@private use.export"), "expected @private use.export help:\n{report}");
    assert!(report.contains("did you mean `open`?"), "expected suggestion through re-export:\n{report}");
}

// MARK: Libraries

#[test]
fn the_tests_library_declares_without_a_report() {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let lib = fe.add_package("lib");
    fe.set_workspace(Workspace::core(lib));
    let files = fe
        .add_dir(lib, Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/lib")))
        .expect("the tests' library");
    let keys: Vec<_> = files
        .iter()
        .map(|&f| fe.key(UnitId::File(f), FileStage::Imported))
        .collect();
    assert!(matches!(fe.run(&keys), Outcome::Done));
    assert_eq!(consumer.take(), "");
    // the forms are functions of the syntax flavour (`` `if` `` is named `if`)
    let forms = files[0];
    assert_eq!(
        fe.session.entities.get(one(&fe, forms, "if")).kind,
        EntityKind::Function(Flavour::Syntax)
    );
}

#[test]
fn nested_submodules_resolve_absolute_relative_and_suggestions() {
    let (fe, files, report) = declared(&[
        (
            "std",
            &[
                ("core/base.dk", "BaseTy :: struct { }\n"),
                ("core/fmt.dk", "use .base.{ BaseTy }\nFmt :: struct { }\n"),
                ("io.dk", "use .core.base.{ BaseTy }\nuse std.core.fmt.Fmt\nPrinter :: struct { }\n"),
            ],
        ),
        (
            "app",
            &[(
                "main.dk",
                "use std.core.base\n\
                 use std.core.fmt.{ Fmt }\n\
                 p :: use std.io.Printer\n\
                 m :: use std.core.base\n",
            )],
        ),
    ]);
    assert!(report.is_empty(), "{report}");
    let main = files[1][0];
    assert_eq!(fe.session.entities.get(one(&fe, main, "BaseTy")).kind, EntityKind::Struct);
    assert_eq!(fe.session.entities.get(one(&fe, main, "Fmt")).kind, EntityKind::Struct);
    assert_eq!(fe.session.entities.get(one(&fe, main, "p")).kind, EntityKind::Struct);
    assert!(matches!(fe.session.entities.get(one(&fe, main, "m")).kind, EntityKind::Import(Import::Module(_))));

    // Typo in nested submodule suggests sibling submodule name (`bas → base`)
    let (_, _, bad_report) = declared(&[
        ("std", &[("core/base.dk", "BaseTy :: struct { }\n")]),
        ("app", &[("main.dk", "use std.core.bas\n")]),
    ]);
    assert_eq!(codes(&bad_report), ["E256"], "{bad_report}");
    assert!(bad_report.contains("bas → base"), "{bad_report}");
}

/// A library's platform module for another target imports headers this machine does not have: that is an error only for a
/// program that reaches the module.
#[test]
fn a_librarys_failed_header_import_is_reported_only_if_reached() {
    let reached = |program: &str| {
        let consumer = StringConsumer::new();
        let mut fe = Frontend::new(consumer.clone());
        let std = fe.add_package("std");
        fe.set_workspace(dark_lang_frontend::workspace::Workspace::std(std));
        let other = fe.add_file(std, "other.dk", "use @c(\"no/such/header.h\")\n");
        let app = fe.add_package("app");
        let main = fe.add_file(app, "main.dk", program);
        let keys = [other, main].map(|f| fe.key(UnitId::File(f), FileStage::Imported));
        assert!(matches!(fe.run(&keys), Outcome::Done), "every file is declared");
        consumer.take()
    };
    assert_eq!(codes(&reached("x :: 1\n")), [""; 0]);
    assert_eq!(codes(&reached("use std.other\n")), ["E256"]);
}
