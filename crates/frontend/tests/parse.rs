//! The parser: trees of each construct, forms matched from the trusted packages and `use.syntax` imports (the tests give
//! their own library, `tests/lib`), errors and their usage lines, and a library parsed losslessly.

use std::path::Path;
use std::sync::Arc;

use dark_lang_common::cst::CstChild;
use dark_lang_common::index::Index;
use dark_lang_diagnostics::consumer::StringConsumer;
use dark_lang_frontend::ids::{FileId, PackageId};
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::syntax::Tree;
use dark_lang_frontend::units::{FileStage, UnitId};
use dark_lang_frontend::workspace::Workspace;
use dark_lang_common::cst::NodeId;
use dark_lang_dil::parser::cst::CstOps;

/// The tests' own library (the compiler has none built in): `forms.dk` declares its forms, `uses.dk` imports them.
const LIB: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/lib");

/// A front end with the tests' library as its core (no std), trusted: its forms are active in every other package.
fn with_lib(consumer: Arc<StringConsumer>) -> (Frontend, PackageId) {
    let mut fe = Frontend::new(consumer);
    let lib = fe.add_package("lib");
    fe.set_workspace(Workspace::core(lib));
    fe.add_dir(lib, Path::new(LIB)).expect("the tests' library");
    (fe, lib)
}

/// Parses the library's files.
fn parse_lib(fe: &mut Frontend, lib: PackageId) {
    let keys: Vec<_> = fe
        .session
        .sources
        .files_of(lib)
        .map(|f| fe.key(UnitId::File(f), FileStage::Parsed))
        .collect();
    fe.run(&keys);
}

/// `src` parsed as a file of its own package, with the tests' library as the core: its tree's dump and what was
/// reported about it (the library is parsed first and its own reports dropped).
fn parsed(src: &str) -> (String, String) {
    let consumer = StringConsumer::new();
    let (mut fe, lib) = with_lib(consumer.clone());
    parse_lib(&mut fe, lib);
    consumer.take();
    let pk = fe.add_package("app");
    let f = fe.add_file(pk, "x.dk", src);
    fe.run(&[fe.key(UnitId::File(f), FileStage::Parsed)]);
    let dump = fe.session.sources.tree(f).dump(fe.session.sources.lexed(f));
    (dump, consumer.take())
}

/// The error codes reported about `x.dk`, in order.
fn codes(src: &str) -> Vec<String> {
    let (_, report) = parsed(src);
    report
        .lines()
        .filter_map(|l| l.strip_prefix("error[").and_then(|x| x.split(']').next()))
        .map(str::to_string)
        .collect()
}

/// The dump of `src`'s only statement (the `File` node's single child).
fn tree(src: &str) -> String {
    let (dump, report) = parsed(src);
    assert!(report.is_empty(), "{src:?}:\n{report}");
    dump.strip_prefix("(File ")
        .and_then(|d| d.strip_suffix(')'))
        .unwrap_or(&dump)
        .to_string()
}

// MARK: Forms from the table

#[test]
fn an_if_chain_is_the_if_form() {
    assert_eq!(
        tree("if a { x() }"),
        "(if Name:a (Block (Call Name:x)) (List) None)"
    );
    assert_eq!(
        tree("if a { } else if b { } else { }"),
        "(if Name:a (Block) (List (elseIf Name:b (Block))) (Block))"
    );
    // `else` on the next line goes on with the chain
    assert_eq!(
        tree("if a { }\nelse { }"),
        "(if Name:a (Block) (List) (Block))"
    );
    // as a value
    assert_eq!(
        tree("x := if a { 1 } else { 2 }"),
        "(Var None Name:x None (if Name:a (Block Int:1) (List) (Block Int:2)))"
    );
}

#[test]
fn compile_time_forms_are_their_own() {
    assert_eq!(
        tree("#if a { } else #if b { } else { }"),
        "(ctIf Name:a (Block) (List (ctElseIf Name:b (Block))) (Block))"
    );
    assert_eq!(
        tree("#for f in fs { }"),
        "(ctFor (List (loopClause (PatBind None Name:f) Name:fs)) (Block))"
    );
    assert_eq!(
        tree("#match k { .a => 1, }"),
        "(ctMatch Name:k (List (matchArm (PatVariant ImplicitMember:a) None Int:1)))"
    );
}

#[test]
fn using_if_is_a_statement_in_a_block_and_an_item_in_a_file() {
    assert_eq!(
        tree("using #if c { x :: 1 }"),
        "(usingCtIfItem Name:c (Block (Const None Name:x None Int:1)) (List) None)"
    );
    let (dump, report) = parsed("f :: fn() { using #if c { x := 1 } }");
    assert!(report.is_empty(), "{report}");
    assert!(dump.contains("(usingCtIfStmt Name:c"), "{dump}");
}

#[test]
fn loops() {
    assert_eq!(tree("while c { }"), "(while Name:c None (Block))");
    assert_eq!(tree("while c with o { }"), "(while Name:c Name:o (Block))");
    assert_eq!(tree("for { }"), "(forEver (Block))");
    assert_eq!(
        tree("for x in xs, y in ys { }"),
        "(for (List (loopClause (PatBind None Name:x) Name:xs) (loopClause (PatBind None Name:y) Name:ys)) None (Block))"
    );
    assert_eq!(
        tree("for i in 0..n with .{ unroll = 4 } { }"),
        "(for (List (loopClause (PatBind None Name:i) (Binary .. Int:0 Name:n))) (ImplicitStruct (FieldInit Name:unroll Int:4)) (Block))"
    );
    assert_eq!(
        tree("for.parallel (i, j) in xs with fast { for.reduce s += 1 }"),
        "(forParallel (List (loopClause (PatTuple (PatBind None Name:i) (PatBind None Name:j)) Name:xs)) Name:fast (Block (forReduce (Binary += Name:s Int:1))))"
    );
    assert_eq!(
        tree("for outer@{ break@outer }"),
        "(forEver (Labeled Name:outer (Block (Break Name:outer None))))"
    );
}

#[test]
fn match_arms() {
    assert_eq!(
        tree("match x { .a => 1, .b(v) if v > 0 => { v } .c => 3 }"),
        "(match Name:x (List (matchArm (PatVariant ImplicitMember:a) None Int:1) \
         (matchArm (PatVariant ImplicitMember:b (PatBind None Name:v)) (Binary > Name:v Int:0) (Block Name:v)) \
         (matchArm (PatVariant ImplicitMember:c) None Int:3)))"
    );
    // a struct literal in an arm's value and struct patterns (`Point.{ x }`, `.{ x }`)
    assert_eq!(
        tree("match x { Point.{ x = 0, y } => Point.{ x = 1 }, .{ x } => .{ x = 2 }, }"),
        "(match Name:x (List \
         (matchArm (PatStruct Name:Point (PatField Name:x (PatValue Int:0)) (PatField Name:y None)) None (StructLit Name:Point (FieldInit Name:x Int:1))) \
         (matchArm (PatStruct None (PatField Name:x None)) None (ImplicitStruct (FieldInit Name:x Int:2)))))"
    );
}

#[test]
fn an_if_inside_a_match_arm_still_has_a_head() {
    // The `if` nested in the match's brackets keeps its own head: `b {` is the then-block, not a
    // call of `b` with a trailing closure.
    assert_eq!(
        codes("f :: fn(x: T) = match x { .flag(b) => if b { 1 } else { 0 }, .none => 2, }"),
        Vec::<String>::new()
    );
    assert_eq!(
        codes("f :: fn(x: T) = match x { .a => if p { 1 } else if q { 2 } else { 3 }, }"),
        Vec::<String>::new()
    );
    // Trailing closures in an arm body outside a head keep working.
    assert_eq!(
        codes("f :: fn(x: T) = match x { .a => xs.map { 1 }, }"),
        Vec::<String>::new()
    );
}

#[test]
fn a_head_takes_no_struct_literal_or_trailing_closure() {
    assert_eq!(tree("if p { }"), "(if Name:p (Block) (List) None)");
    assert_eq!(
        tree("while xs.ok() { }"),
        "(while (Call (Member Name:xs Name:ok)) None (Block))"
    );
    // `Type.{ ... }` is unambiguous even in a head expression and works for lowercase types too
    assert_eq!(
        tree("if x == Point.{ x = 1 } { }"),
        "(if (Binary == Name:x (StructLit Name:Point (FieldInit Name:x Int:1))) (Block) (List) None)"
    );
    assert_eq!(
        tree("s := str.{ bytes = b }"),
        "(Var None Name:s None (StructLit Name:str (FieldInit Name:bytes Name:b)))"
    );
}

#[test]
fn without_forms_nothing_is_a_form() {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let pk = fe.add_package("app");
    let f = fe.add_file(pk, "x.dk", "x := if");
    fe.run(&[fe.key(UnitId::File(f), FileStage::Parsed)]);
    assert_eq!(
        fe.session.sources.tree(f).dump(fe.session.sources.lexed(f)),
        "(File (Var None Name:x None Name:if))"
    );
}

#[test]
fn every_entry_form_has_a_usage_line() {
    let (mut fe, lib) = with_lib(StringConsumer::new());
    parse_lib(&mut fe, lib);
    let pk = fe.add_package("app");
    let f = fe.add_file(pk, "x.dk", "x");
    fe.run(&[fe.key(UnitId::File(f), FileStage::Parsed)]);
    let forms = fe.session.forms.clone().expect("the library's forms");
    let lines: Vec<String> = forms
        .iter()
        .filter(|f| f.category.is_some())
        .map(|f| format!("{}: {}", f.name, forms.plain(&f.name).unwrap()))
        .collect();
    assert_eq!(
        lines,
        [
            "if: if <c> { <then> } [else if <c> { <body> }...] [else { <body> }]",
            "ctIf: #if <c> { <then> } [<arms>...] [<last>]",
            "usingCtIfStmt: using #if <c> { <then> } [<arms>...] [<last>]",
            "usingCtIfItem: using #if <c> { <then> } [<arms>...] [<last>]",
            "match: match <s> { [<p> [if <g>] => <body>, ...] }",
            "ctMatch: #match <s> { [<p> [if <g>] => <body>, ...] }",
            "for: for <p> in <it>, ... [with <opts>] { <body> }",
            "while: while <c> [with <opts>] { <body> }",
            "forEver: for { <body> }",
            "ctFor: #for <p> in <it>, ... { <body> }",
            "forParallel: for.parallel <p> in <it>, ... [with <opts>] { <body> }",
            "forReduce: for.reduce <body>",
            "irSnippet: #ir [<binds>] [<result>] { <body> }",
        ]
    );
}

#[test]
fn a_struct_literal_may_end_with_a_base() {
    assert_eq!(
        tree("b := A.{ a = 2, ..a }"),
        "(Var None Name:b None (StructLit Name:A (FieldInit Name:a Int:2) (StructBase Name:a)))"
    );
    assert_eq!(
        tree("c: A = .{ ..base(), }"),
        "(Var None Name:c Name:A (ImplicitStruct (StructBase (Call Name:base))))"
    );
    // the base comes last
    assert_eq!(codes("d := A.{ ..a, b = 1 }"), ["E283"]);
}

#[test]
fn within_restricts_an_integer_type_to_a_range() {
    // ranges bind tighter: no parentheses
    assert_eq!(
        tree("Percent :: u32 within 0..=100"),
        "(Const None Name:Percent None (Within Name:u32 (Binary ..= Int:0 Int:100)))"
    );
    assert_eq!(
        tree("Index :: usize within 0..n"),
        "(Const None Name:Index None (Within Name:usize (Binary .. Int:0 Name:n)))"
    );
}

// MARK: IR text

#[test]
fn an_ir_function_has_ir_parameters_and_an_ir_body() {
    assert_eq!(
        tree("add :: fn.ir(%a: i32, %b: move Ptr(u8)) -> i32 {\n    %r = arith.addi %a, %a : i32\n    func.return %r : i32\n}"),
        "(Const None Name:add None (Fn (Member Name:ir) (Params (IrParam Ssa:a None Name:i32) \
         (IrParam Ssa:b Mode:move (Call Name:Ptr Name:u8))) Name:i32 None (IrBody)))"
    );
}

#[test]
fn an_ir_snippet_is_a_form_with_value_and_type_bindings() {
    assert_eq!(
        tree("x := #ir(%p = &count, !T = Base(a.Type)) -> T {\n    %r = arith.muli %len, %k : T\n}"),
        "(Var None Name:x None (irSnippet (List (irBind Ssa:p (Prefix & Name:count)) \
         (irTypeBind Name:T (Call Name:Base (Member Name:a Name:Type)))) Name:T (IrBody)))"
    );
    assert_eq!(
        tree("x := #ir {\n    %r = arith.addi %a, %a : i32\n}"),
        "(Var None Name:x None (irSnippet None None (IrBody)))"
    );
}

#[test]
fn an_ir_section_parses_as_ir_where_it_is_in_the_file() {
    // DIL's parser on the section's tokens, where they are in the file's buffer, when the file is parsed: its tree is kept
    // for lowering, and its errors are the file's
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let pk = fe.add_package("app");
    let src = "f :: fn.ir() {\n    %r = arith.addi %a, %a : i32\n}\ng :: fn.ir() {\n    %r = arith.addi %a, %a : i32\n    %s = 1 +\n}";
    let f = fe.add_file(pk, "x.dk", src);
    fe.run(&[fe.key(UnitId::File(f), FileStage::Parsed)]);
    let report = consumer.take();
    assert!(report.contains("x.dk:6:"), "the IR's error is reported at its line in the file:\n{report}");
    let tree = fe.session.sources.tree(f);
    // the one that parsed is kept, by its `IrBody`; the other isn't
    assert_eq!(tree.ir.len(), 1);
    let (body, cst) = &tree.ir[0];
    assert_eq!(tree.kind(*body), dark_lang_frontend::syntax::NodeKind::IrBody);
    let tokens = fe.session.sources.lexed(f);
    let ops: Vec<String> = (0..cst.len())
        .filter_map(|n| cst.op_info(NodeId::new(n as i32)))
        .map(|op| tokens.value_store.string_literals_ref().get(op.kind.name()).to_string())
        .collect();
    assert_eq!(ops, ["arith.addi"]);
}

// MARK: Syntax imports

/// Files of the package `app` (no trusted list: only `use.syntax` brings forms), parsed with the tests' library as the
/// package `lib`: each file's dump, and what was reported.
fn app(files: &[(&str, &str)]) -> (Vec<String>, String) {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let lib = fe.add_package("lib");
    fe.add_dir(lib, Path::new(LIB)).expect("the tests' library");
    let app = fe.add_package("app");
    let ids: Vec<FileId> = files
        .iter()
        .map(|(name, text)| fe.add_file(app, name, *text))
        .collect();
    let keys: Vec<_> = ids
        .iter()
        .map(|&f| fe.key(UnitId::File(f), FileStage::Parsed))
        .collect();
    fe.run(&keys);
    let dumps = ids
        .iter()
        .map(|&f| match fe.session.sources.get(f).tree.get() {
            Some(t) => t.dump(fe.session.sources.lexed(f)),
            None => "(not parsed)".to_string(),
        })
        .collect();
    (dumps, consumer.take())
}

#[test]
fn a_syntax_import_activates_a_modules_forms_from_its_line() {
    let (dumps, report) = app(&[("a.dk", "x := if\nuse.syntax lib.forms\nif c { }")]);
    assert!(report.is_empty(), "{report}");
    assert_eq!(
        dumps[0],
        "(File (Var None Name:x None Name:if) (UseSyntax (Member Name:lib Name:forms)) (if Name:c (Block) (List) None))"
    );
}

#[test]
fn a_syntax_import_is_scoped_to_its_block() {
    let (dumps, report) = app(&[(
        "a.dk",
        "f :: fn() {\n    use.syntax lib.forms\n    if c { }\n}\ny := if",
    )]);
    assert!(report.is_empty(), "{report}");
    assert!(
        dumps[0].contains("(if Name:c") && dumps[0].ends_with("(Var None Name:y None Name:if))"),
        "{}",
        dumps[0]
    );
}

#[test]
fn a_forms_body_is_never_read() {
    // a body that is not one `builtin.node.X(...)` call or one capture (several statements, a call to another
    // function, an IR body) is never read: a node of the form, its captures in source order
    let forms = "note :: fn.syntax(note, m: .expr) {\n    x := m\n    log(x)\n    x\n}\n\
                 unless :: fn.syntax(unless, c: .expr, body: .block, last: .opt(note)) -> stmt {\n    \
                 n := builtin.node.not(c)\n    builtin.node.if(n, body, last)\n}\n\
                 twice :: fn.syntax(twice, e: .expr) -> expr = fn.ir(%e: i32) -> i32 { %r = arith.addi %e, %e : i32 }";
    let (dumps, report) = app(&[
        ("forms.dk", forms),
        ("a.dk", "use.syntax .forms\nunless c { } note 1\ny := twice 2\nunless d { }"),
    ]);
    assert!(report.is_empty(), "{report}");
    assert_eq!(
        dumps[1],
        "(File (UseSyntax ImplicitMember:forms) (unless Name:c (Block) (note Int:1)) \
         (Var None Name:y None (twice Int:2)) (unless Name:d (Block) None))"
    );
}

#[test]
fn a_relative_import_names_a_module_of_the_same_package() {
    let forms = "elseEnd :: fn.syntax(else, body: .block) { body }\n\
                 `if` :: fn.syntax(if, c: .expr, then: .block, last: .opt(elseEnd)) -> expr { builtin.node.if(c, then, last) }";
    let (dumps, report) = app(&[
        ("forms.dk", forms),
        ("a.dk", "use.syntax .forms\nif c { } else { }"),
    ]);
    assert!(report.is_empty(), "{report}");
    assert_eq!(
        dumps[1],
        "(File (UseSyntax ImplicitMember:forms) (if Name:c (Block) (Block)))"
    );
}

#[test]
fn an_import_of_no_module_is_reported() {
    let (_, report) = app(&[("a.dk", "use.syntax lib.nothing")]);
    assert!(
        report.contains("error[E254]: no module lib.nothing to import syntax from"),
        "{report}"
    );
}

#[test]
fn a_namespaced_import_writes_its_forms_after_its_name() {
    let src = "t :: use.syntax lib.forms\nt.for x in xs { }\ny := for";
    let (dumps, report) = app(&[("a.dk", src)]);
    assert!(report.is_empty(), "{report}");
    assert_eq!(
        dumps[0],
        "(File (Const None Name:t None (UseSyntax (Member Name:lib Name:forms))) \
         (for (List (loopClause (PatBind None Name:x) Name:xs)) None (Block)) (Var None Name:y None Name:for))"
    );
    // scoped to its block, as any import
    let (dumps, report) = app(&[(
        "a.dk",
        "f :: fn() {\n    t :: use.syntax lib.forms\n}\nt.for",
    )]);
    assert!(report.is_empty(), "{report}");
    assert!(
        dumps[0].ends_with("(Member Name:t Name:for))"),
        "{}",
        dumps[0]
    );
}

#[test]
fn a_plain_use_is_not_a_syntax_import() {
    let (dumps, report) = app(&[("a.dk", "use lib.forms\nx := if")]);
    assert!(report.is_empty(), "{report}");
    assert!(
        dumps[0].ends_with("(Var None Name:x None Name:if))"),
        "{}",
        dumps[0]
    );
}

#[test]
fn files_that_import_each_others_syntax_are_a_cycle() {
    let mut fe = Frontend::new(StringConsumer::new());
    let app = fe.add_package("app");
    let a = fe.add_file(app, "a.dk", "use.syntax .b");
    let b = fe.add_file(app, "b.dk", "use.syntax .a");
    let keys = [
        fe.key(UnitId::File(a), FileStage::Parsed),
        fe.key(UnitId::File(b), FileStage::Parsed),
    ];
    assert!(matches!(fe.run(&keys), Outcome::Stuck(_)));
}

#[test]
fn a_trusted_package_does_not_see_its_own_forms() {
    let consumer = StringConsumer::new();
    let (mut fe, lib) = with_lib(consumer.clone());
    let f = fe.add_file(lib, "plain.dk", "x := if");
    parse_lib(&mut fe, lib);
    assert!(consumer.take().is_empty());
    assert_eq!(
        fe.session.sources.tree(f).dump(fe.session.sources.lexed(f)),
        "(File (Var None Name:x None Name:if))"
    );
}

// MARK: Forms of one pattern

/// A module of forms with an `if` of the given pattern, named `name`.
fn if_form(name: &str, attrs: &str, pattern: &str) -> String {
    format!("{attrs}\n{name} :: fn.syntax({pattern}) -> expr {{ builtin.node.if(c, then) }}\n")
}

/// The library's `if` pattern, which its sub-forms `elseIf` and `elseEnd` complete.
const IF: &str = "if, c: .expr, then: .block, arms: .many(elseIf), last: .opt(elseEnd)";

#[test]
fn of_two_forms_of_one_pattern_in_a_file_the_first_wins() {
    let forms = if_form("a", "", "if, c: .expr, then: .block")
        + &if_form("b", "", "if, cond: .expr, body: .block");
    let (dumps, report) = app(&[("f.dk", &forms), ("a.dk", "use.syntax .f\nif c { }")]);
    assert!(report.is_empty(), "{report}");
    assert_eq!(
        dumps[1],
        "(File (UseSyntax ImplicitMember:f) (a Name:c (Block)))"
    );
}

#[test]
fn forms_differing_only_in_gluing_are_one_pattern() {
    let forms = if_form("a", "", "#, if, c: .expr, then: .block")
        + &if_form("b", "", "#, .glued, if, c: .expr, then: .block");
    let (dumps, report) = app(&[("f.dk", &forms), ("a.dk", "use.syntax .f\n#if c { }")]);
    assert!(report.is_empty(), "{report}");
    assert!(dumps[1].ends_with("(a Name:c (Block)))"), "{}", dumps[1]);
}

#[test]
fn of_two_imports_bringing_one_pattern_the_first_wins() {
    let mine = "use.syntax lib.forms\n".to_string() + &if_form("myIf", "", IF);
    let (dumps, report) = app(&[
        ("mine.dk", &mine),
        ("a.dk", "use.syntax lib.forms\nuse.syntax .mine\nif c { }"),
    ]);
    assert!(report.is_empty(), "{report}");
    assert!(
        dumps[1].ends_with("(if Name:c (Block) (List) None))"),
        "{}",
        dumps[1]
    );
}

#[test]
fn a_trusted_form_wins_over_an_imported_one() {
    let consumer = StringConsumer::new();
    let (mut fe, lib) = with_lib(consumer.clone());
    parse_lib(&mut fe, lib);
    let pk = fe.add_package("app");
    fe.add_file(pk, "mine.dk", if_form("myIf", "", IF));
    let a = fe.add_file(pk, "a.dk", "use.syntax .mine\nif c { }");
    fe.run(&[fe.key(UnitId::File(a), FileStage::Parsed)]);
    assert!(consumer.take().is_empty());
    let dump = fe.session.sources.tree(a).dump(fe.session.sources.lexed(a));
    assert!(dump.ends_with("(if Name:c (Block) (List) None))"), "{dump}");
}

#[test]
fn a_shadow_form_wins_over_the_ones_before_it() {
    let mine = "use.syntax lib.forms\n".to_string() + &if_form("myIf", "@shadow", IF);
    let (dumps, report) = app(&[
        ("mine.dk", &mine),
        ("a.dk", "use.syntax lib.forms\nuse.syntax .mine\nif c { }"),
    ]);
    assert!(report.is_empty(), "{report}");
    assert!(
        dumps[1].ends_with("(myIf Name:c (Block) (List) None))"),
        "{}",
        dumps[1]
    );
}

#[test]
fn a_namespaced_import_reaches_a_form_another_one_hides() {
    let other = "use.syntax lib.forms\n".to_string() + &if_form("myIf", "", IF);
    let (dumps, report) = app(&[
        ("other.dk", &other),
        (
            "a.dk",
            "use.syntax lib.forms\no :: use.syntax .other\nif c { }\no.if c { }",
        ),
    ]);
    assert!(report.is_empty(), "{report}");
    assert!(
        dumps[1].contains("(if Name:c") && dumps[1].contains("(myIf Name:c"),
        "{}",
        dumps[1]
    );
}

// MARK: Library modes

#[test]
fn std_sees_cores_forms_and_every_package_sees_both() {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let std = fe.add_package("std");
    fe.set_workspace(Workspace::std(std));
    fe.add_dir_under(std, "core", Path::new(LIB))
        .expect("the tests' library");
    // std uses core's `if` with no import, and adds a form of its own
    let s = fe.add_file(std, "more.dk", "unless :: fn.syntax(unless, c: .expr, then: .block) -> expr { builtin.node.unless(c, then) }\nf :: fn() { if a { } }");
    let pk = fe.add_package("app");
    let a = fe.add_file(pk, "a.dk", "if a { }\nunless b { }");
    fe.run(&[
        fe.key(UnitId::File(s), FileStage::Parsed),
        fe.key(UnitId::File(a), FileStage::Parsed),
    ]);
    assert!(consumer.take().is_empty());
    let dump = |f| fe.session.sources.tree(f).dump(fe.session.sources.lexed(f));
    assert!(dump(s).contains("(if Name:a"), "{}", dump(s));
    assert_eq!(
        dump(a),
        "(File (if Name:a (Block) (List) None) (unless Name:b (Block)))"
    );
}

#[test]
fn only_trusted_packages_make_syntax_global() {
    // an untrusted file's syntax import stays in that file: the next file of its package has no forms
    let (dumps, report) = app(&[("a.dk", "use.syntax lib.forms\nif c { }"), ("b.dk", "x := if")]);
    assert!(report.is_empty(), "{report}");
    assert!(dumps[0].contains("(if Name:c"), "{}", dumps[0]);
    assert_eq!(dumps[1], "(File (Var None Name:x None Name:if))");
}

#[test]
fn a_bare_build_has_no_forms_but_its_imports() {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let lib = fe.add_package("lib");
    fe.set_workspace(Workspace::bare());
    fe.add_dir(lib, Path::new(LIB)).expect("the tests' library");
    let pk = fe.add_package("app");
    let a = fe.add_file(pk, "a.dk", "x := if\nuse.syntax lib.forms\nif c { }");
    fe.run(&[fe.key(UnitId::File(a), FileStage::Parsed)]);
    assert!(consumer.take().is_empty());
    let dump = fe.session.sources.tree(a).dump(fe.session.sources.lexed(a));
    assert!(
        dump.starts_with("(File (Var None Name:x None Name:if)") && dump.contains("(if Name:c"),
        "{dump}"
    );
}

// MARK: Errors inside a form

#[test]
fn a_form_error_labels_the_form_and_marks_the_item() {
    let (_, report) = parsed("for x xs { }");
    assert!(
        report.contains("error[E253]: for expects `in` here, found `xs`"),
        "{report}"
    );
    assert!(report.contains("in this for"), "{report}");
    assert!(
        report.contains("syntax: for <p> in <it>, ... [with <opts>] { <body> }"),
        "{report}"
    );
    assert!(report.contains("or: for { <body> }"), "{report}");
    let (_, report) = parsed("if a { } else x");
    assert!(
        report.contains("if expects a block here, found `x`"),
        "{report}"
    );
    let (_, report) = parsed("match x { .a 1, }");
    assert!(
        report.contains("match expects `=>` here, found `1`"),
        "{report}"
    );
    assert!(
        report.contains("syntax: match <s> { [<p> [if <g>] => <body>, ...] }"),
        "{report}"
    );
}

#[test]
fn one_report_per_form_error() {
    assert_eq!(codes("if { }"), ["E253"]);
    assert_eq!(codes("while x\n  y()"), ["E253"]);
    assert_eq!(codes("#for x xs { }"), ["E253"]);
    assert_eq!(codes("match x\nfoo"), ["E253"]);
}

// MARK: Line ends

#[test]
fn a_method_chain_goes_on_at_a_leading_dot() {
    assert_eq!(
        tree("x := xs\n    .filter(f)\n    .len()"),
        "(Var None Name:x None (Call (Member (Call (Member Name:xs Name:filter) Name:f) Name:len)))"
    );
}

#[test]
fn an_infix_operator_goes_on_and_a_prefix_one_starts_a_statement() {
    // `+ b` is infix by its spaces: the line goes on
    assert_eq!(tree("x := a\n    + b"), "(Var None Name:x None (Binary + Name:a Name:b))");
    // `-b` is prefix by its spaces: a statement of its own
    let (dump, report) = parsed("x := a\n-b");
    assert!(report.is_empty(), "{report}");
    assert_eq!(dump, "(File (Var None Name:x None Name:a) (Prefix - Name:b))");
}

#[test]
fn a_paren_on_a_new_line_is_not_a_call() {
    let (dump, report) = parsed("f()\n(a, b) = pair()");
    assert!(report.is_empty(), "{report}");
    assert_eq!(dump, "(File (Call Name:f) (Assign (Tuple Name:a Name:b) (Call Name:pair)))");
}

#[test]
fn return_takes_a_value_only_from_its_own_line() {
    let (dump, report) = parsed("f :: fn() {\n    return\n    x\n}");
    assert!(report.is_empty(), "{report}");
    assert!(dump.contains("(Block (Return None) Name:x)"), "{dump}");
    assert!(tree("f :: fn() { return x }").contains("(Return Name:x)"));
}

#[test]
fn inside_brackets_a_line_end_means_nothing() {
    assert_eq!(tree("f(a,\n  b)"), "(Call Name:f Name:a Name:b)");
    assert_eq!(tree("x := [1,\n 2]"), "(Var None Name:x None (Array Int:1 Int:2))");
}

#[test]
fn a_semicolon_drops_a_value_and_two_on_a_line_are_an_error() {
    assert_eq!(tree("f();"), "(Discard (Call Name:f))");
    assert_eq!(codes("x := 1 y := 2"), ["E247"]);
}

#[test]
fn an_operator_declaration_starts_its_line() {
    let (dump, report) = parsed("x := 1\n- :: fn.op.prefix(a: V) -> V { a }");
    assert!(report.is_empty(), "{report}");
    assert!(dump.contains("(Const None Name:- None (Fn"), "{dump}");
}

// MARK: Recovery

#[test]
fn an_error_inside_brackets_stays_inside() {
    // the bad argument is skipped inside the call; the statement after it parses
    let (dump, report) = parsed("f(a b)\ng()");
    assert_eq!(report.matches("error[").count(), 1, "{report}");
    assert!(dump.ends_with("(Call Name:g))"), "{dump}");
}

#[test]
fn one_report_per_statement_and_recovery_at_the_next_line() {
    let (dump, report) = parsed("x := a b c d\ny := 2");
    assert_eq!(report.matches("error[").count(), 1, "{report}");
    assert!(dump.ends_with("(Var None Name:y None Int:2))"), "{dump}");
}

// MARK: Expressions

#[test]
fn named_tuples() {
    assert_eq!(
        tree("p := (x = 1, y = 2.0)"),
        "(Var None Name:p None (Tuple (NamedArg Name:x Int:1) (NamedArg Name:y Real:2.0)))"
    );
    assert_eq!(
        tree("t := (x: i32)"),
        "(Var None Name:t None (Tuple (TupleField Name:x Name:i32)))"
    );
    assert_eq!(tree("e := (a)"), "(Var None Name:e None (Paren Name:a))");
    assert_eq!(codes("q := (1, y = 2)"), ["E252"]);
}

#[test]
fn partial_application_and_operators_as_values() {
    assert_eq!(
        tree("f(a = _, .., _)"),
        "(Call Name:f (NamedArg Name:a Hole) Rest Hole)"
    );
    assert_eq!(tree("f(...xs)"), "(Call Name:f (Spread Name:xs))");
    assert_eq!(
        tree("r := fold(xs, 0, +)"),
        "(Var None Name:r None (Call Name:fold Name:xs Int:0 Name:+))"
    );
    assert_eq!(
        tree("v := f((..))"),
        "(Var None Name:v None (Call Name:f (Paren (Prefix ..))))"
    );
}

#[test]
fn dereference_is_postfix() {
    assert_eq!(
        tree("p.*.x = 1"),
        "(Assign (Member (Postfix .* Name:p) Name:x) Int:1)"
    );
}

#[test]
fn a_function_type_takes_unnamed_parameters() {
    assert_eq!(
        tree("g: fn(i32, Ptr(u8)) -> i32"),
        "(Var None Name:g (FnType (Params (Param None None None Name:i32 None) (Param None None None (Call Name:Ptr Name:u8) None)) Name:i32) None)"
    );
}

/// `#run e` runs now, `#code { }` is a quote, `#insert(e)` splices into one (or names a member); each is its own node.
#[test]
fn compile_time_words() {
    assert_eq!(tree("x := #run fib(30)"), "(Var None Name:x None (Run (Call Name:fib Int:30)))");
    assert_eq!(tree("q := #code { y := 1 }"), "(Var None Name:q None (Quote (Block (Var None Name:y None Int:1))))");
    assert_eq!(
        tree("q := #code { a.#insert(n) = #insert(v) }"),
        "(Var None Name:q None (Quote (Block (Assign (Member Name:a (Insert Name:n)) (Insert Name:v)))))"
    );
}

/// `#( )` and `#{ }` are gone: an error with a fix that writes the new word (`#run` in code, `#insert` in a quote).
#[test]
fn the_old_compile_time_spellings_say_what_to_write() {
    let (_, report) = parsed("x := #(fib(30))");
    assert!(report.contains("E306") && report.contains("#run e"), "{report}");
    let (_, report) = parsed("q := #{ y := 1 }");
    assert!(report.contains("E306") && report.contains("#code { }"), "{report}");
    let (_, report) = parsed("q := #code { a = #(v) }");
    assert!(report.contains("E306") && report.contains("#insert(e)") && report.contains("+insert"), "{report}");
}

#[test]
fn errors() {
    assert_eq!(codes("x := a < b < c"), ["E248"]);
    assert_eq!(codes("x := a <+> b"), ["E250"]);
    assert_eq!(codes("x := a+ b"), ["E249"]);
}

// MARK: The library

/// Every token of the tree exactly once, in order, and every node after its children.
fn assert_lossless(tree: &Tree, tokens: usize, name: &str) {
    let mut seen = Vec::new();
    for n in 0..tree.len() {
        let id = dark_lang_frontend::syntax::NodeId::new(n as i32);
        for c in tree.cst.children_of(id).iter() {
            match c {
                CstChild::Token(t) => seen.push(t.index()),
                CstChild::Node(c) => assert!(
                    c.index() < n,
                    "{name}: node {n} before its child {}",
                    c.index()
                ),
            }
        }
    }
    seen.sort_unstable();
    assert_eq!(
        seen,
        (0..tokens).collect::<Vec<_>>(),
        "{name}: every token once"
    );
}

#[test]
fn the_library_parses_losslessly_and_uses_its_own_forms() {
    let consumer = StringConsumer::new();
    let (mut fe, lib) = with_lib(consumer.clone());
    parse_lib(&mut fe, lib);
    let report = consumer.take();
    assert!(report.is_empty(), "{report}");
    for f in fe.session.sources.files_of(lib).collect::<Vec<FileId>>() {
        let tokens = fe.session.sources.lexed(f);
        assert_lossless(fe.session.sources.tree(f), tokens.size(), &format!("{f}"));
    }
    // uses.dk imported its package's forms
    let uses = fe.session.sources.files_of(lib).last().expect("uses.dk");
    let dump = fe
        .session
        .sources
        .tree(uses)
        .dump(fe.session.sources.lexed(uses));
    assert!(
        dump.contains("(if Name:a")
            && dump.contains("(for (List")
            && dump.contains("(match Name:b"),
        "{dump}"
    );
}

#[test]
fn keypaths_parse_losslessly() {
    let src = "\
f :: fn() {
    a := \\Point.x
    b := \\.name
    c := \\User.address.city
    d := \\(i32, str).0
    e := \\.0.1
    g := \\Option(i32).some
    h := \\std.core.option.Option(i32).some
    i := \\Point.x.offset()
    j := \\User.address.then(\\.city)
}
";
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let pkg = fe.add_package("app");
    let f = fe.add_file(pkg, "keypaths.dk", src);
    let key = fe.key(UnitId::File(f), FileStage::Parsed);
    assert!(matches!(fe.run(&[key]), Outcome::Done));
    let report = consumer.take();
    assert!(report.is_empty(), "{report}");
    let tree = fe.session.sources.tree(f);
    let tokens = fe.session.sources.lexed(f);
    assert_lossless(tree, tokens.size(), "keypaths");
    let dump = tree.dump(tokens);
    assert!(dump.contains("(KeyPath Name:Point Name:x)"), "{dump}");
    assert!(dump.contains("(KeyPath None Name:name)"), "{dump}");
    assert!(dump.contains("(KeyPath Name:User Name:address Name:city)"), "{dump}");
    assert!(dump.contains("(KeyPath (Call Name:Option Name:i32) Name:some)"), "{dump}");
    assert!(dump.contains("(KeyPath Name:std Name:core Name:option (Call Name:Option Name:i32) Name:some)"), "{dump}");
    // `\Point.x.offset()` parses as `(Call (Member (KeyPath Name:Point Name:x) Name:offset))`
    assert!(dump.contains("(Call (Member (KeyPath Name:Point Name:x) Name:offset))"), "{dump}");
}

#[test]
fn type_shorthands_parse_losslessly_and_disambiguate_expressions() {
    let src = "\
A :: [3]i32
S :: []u8
V :: [..]str
O :: ?i32
R :: i32 ! str
M :: [2][3]f32
NO :: []?i32
NV :: [..]?i32
ON :: ?[]i32
OV :: ?[..]i32
OR :: ?i32 ! str
RO :: i32 ! ?str
AR :: [3]i32 ! str
FN :: fn([3]i32, inout [..]i32, ?i32) -> i32 ! str
OFN :: ?fn(i32) -> i32

f :: fn(xs: [$N]$T, s: in []T, v: inout [..]T, o: ?T, r: in T ! str) -> ?fn(i32) -> i32 {
    a := [1, 2, 3]
    b := [1]
    c := []
    d := [a][0]
    e := !true
    g := o?
    h := o!
    k := o !is .none
    return .none
}
";
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let pkg = fe.add_package("app");
    let f = fe.add_file(pkg, "shorthands.dk", src);
    let key = fe.key(UnitId::File(f), FileStage::Parsed);
    assert!(matches!(fe.run(&[key]), Outcome::Done));
    let report = consumer.take();
    assert!(report.is_empty(), "{report}");
    let tree = fe.session.sources.tree(f);
    let tokens = fe.session.sources.lexed(f);
    assert_lossless(tree, tokens.size(), "shorthands");
    let dump = tree.dump(tokens);
    assert!(dump.contains("(ArrayType Int:3 Name:i32)"), "{dump}");
    assert!(dump.contains("(SliceType Name:u8)"), "{dump}");
    assert!(dump.contains("(VecType Name:str)"), "{dump}");
    assert!(dump.contains("(Prefix ? Name:i32)"), "{dump}");
    assert!(dump.contains("(Binary ! Name:i32 Name:str)"), "{dump}");
    assert!(dump.contains("(ArrayType Int:2 (ArrayType Int:3 Name:f32))"), "{dump}");
    assert!(dump.contains("(SliceType (Prefix ? Name:i32))"), "{dump}");
    assert!(dump.contains("(VecType (Prefix ? Name:i32))"), "{dump}");
    assert!(dump.contains("(Prefix ? (SliceType Name:i32))"), "{dump}");
    assert!(dump.contains("(Prefix ? (VecType Name:i32))"), "{dump}");
    assert!(dump.contains("(Binary ! (Prefix ? Name:i32) Name:str)"), "{dump}");
    assert!(dump.contains("(Binary ! Name:i32 (Prefix ? Name:str))"), "{dump}");
    assert!(dump.contains("(Binary ! (ArrayType Int:3 Name:i32) Name:str)"), "{dump}");
    // Value expressions remain untouched:
    assert!(dump.contains("(Array Int:1 Int:2 Int:3)"), "{dump}");
    assert!(dump.contains("(Array Int:1)"), "{dump}");
    assert!(dump.contains("(Index (Array Name:a) Int:0)"), "{dump}");
    assert!(dump.contains("(Prefix ! Bool:true)"), "{dump}");
    assert!(dump.contains("(Postfix ? Name:o)"), "{dump}");
    assert!(dump.contains("(Postfix ! Name:o)"), "{dump}");
    assert!(dump.contains("(NotIs Name:o"), "{dump}");
}

#[test]
fn ptr_and_dict_type_shorthands_parse_losslessly() {
    let src = "\
P :: *i32
PP :: **u8
PA :: *[3]i32
AP :: [3]*i32
SP :: []*u8
VP :: [..]*i32
OP :: ?*i32
PO :: *?i32
PR :: *i32 ! str
RP :: i32 ! *u8
D :: [str: i64]
DN :: [str: [..]i64]
AD :: [3][str: i64]
VD :: [..][str: i64]
OD :: ?[str: i64]
PD :: *[str: i64]
DR :: [str: i64] ! str
F :: fn(*u8, [str: i64]) -> *i32 ! str

f :: fn(p: *$T, d: [$K: $V], x: i32, y: i32) {
    m := x * y
    a := [x] * y
    e := [:]
    lit := [\"a\": 1, \"b\": 2]
}
";
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let pkg = fe.add_package("app");
    let f = fe.add_file(pkg, "ptr_dict.dk", src);
    let key = fe.key(UnitId::File(f), FileStage::Parsed);
    assert!(matches!(fe.run(&[key]), Outcome::Done));
    let report = consumer.take();
    assert!(report.is_empty(), "{report}");
    let tree = fe.session.sources.tree(f);
    let tokens = fe.session.sources.lexed(f);
    assert_lossless(tree, tokens.size(), "ptr_dict");
    let dump = tree.dump(tokens);
    assert!(dump.contains("(Prefix * Name:i32)"), "{dump}");
    assert!(dump.contains("(Prefix ** Name:u8)"), "{dump}");
    assert!(dump.contains("(Prefix * (ArrayType Int:3 Name:i32))"), "{dump}");
    assert!(dump.contains("(ArrayType Int:3 (Prefix * Name:i32))"), "{dump}");
    assert!(dump.contains("(SliceType (Prefix * Name:u8))"), "{dump}");
    assert!(dump.contains("(VecType (Prefix * Name:i32))"), "{dump}");
    assert!(dump.contains("(Prefix ?* Name:i32)"), "{dump}");
    assert!(dump.contains("(Prefix *? Name:i32)"), "{dump}");
    assert!(dump.contains("(Binary ! (Prefix * Name:i32) Name:str)"), "{dump}");
    assert!(dump.contains("(Binary ! Name:i32 (Prefix * Name:u8))"), "{dump}");
    assert!(dump.contains("(Dict (Entry Name:str Name:i64))"), "{dump}");
    assert!(dump.contains("(Dict (Entry Name:str (VecType Name:i64)))"), "{dump}");
    assert!(dump.contains("(ArrayType Int:3 (Dict (Entry Name:str Name:i64)))"), "{dump}");
    assert!(dump.contains("(VecType (Dict (Entry Name:str Name:i64)))"), "{dump}");
    assert!(dump.contains("(Prefix ? (Dict (Entry Name:str Name:i64)))"), "{dump}");
    assert!(dump.contains("(Prefix * (Dict (Entry Name:str Name:i64)))"), "{dump}");
    assert!(dump.contains("(Binary ! (Dict (Entry Name:str Name:i64)) Name:str)"), "{dump}");
    // Expressions remain untouched:
    assert!(dump.contains("(Binary * Name:x Name:y)"), "{dump}");
    assert!(dump.contains("(Binary * (Array Name:x) Name:y)"), "{dump}");
    assert!(dump.contains("(Var None Name:e None (Dict))"), "{dump}");
    assert!(dump.contains("(Dict (Entry Str:\"a\" Int:1) (Entry Str:\"b\" Int:2))"), "{dump}");
}
