//! The checker: function bodies walked with their side tables. Locals and their scopes, parameters, literals and the
//! library's default types, calls with plain parameters, `return`, the `if`/`while`/`for { }` forms, and what is
//! reported (in source order, once).

use dark_lang_diagnostics::consumer::StringConsumer;
use dark_lang_frontend::check::side::NodeState;
use dark_lang_frontend::ids::{EntityId, FileId};
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::syntax::NodeKind;
use dark_lang_frontend::types::display;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{EntityStage, FileStage, UnitId};
use dark_lang_frontend::workspace::Workspace;

/// The test's core package, trusted: what the stdlib's `base.dk` makes, its default literal types, and the forms.
const CORE: &str = "builtin :: use @compiler(builtin)
Signedness :: enum { @compiler(Integer.signed) signed, @compiler(Integer.unsigned) unsigned }
usize :: builtin.index.make(.unsigned)
SInt :: fn($N: usize, $Lanes: usize = 1) -> type = builtin.integer.make(N, Lanes, .signed)
UInt :: fn($N: usize, $Lanes: usize = 1) -> type = builtin.integer.make(N, Lanes, .unsigned)
Mask :: fn($Lanes: usize = 1) -> type = builtin.mask.make(Lanes)
bool :: Mask()
i32 :: SInt(32)
u8 :: UInt(8)
i8 :: SInt(8)
@compiler(Literal.default.int)
IntLiteralType :: i32
@compiler(Literal.default.bool)
BoolLiteralType :: bool

+  :: @operator(.infix, group = .addition, name = \"addition\")
-  :: @operator(.prefix, name = \"negation\")
== :: @operator(.infix, group = .comparison, name = \"equality\")
!  :: @operator(.prefix, name = \"logical not\")
&& :: @operator(.infix, group = .logicalAnd, lazy = .rhs, name = \"logical and\")

IntSpec :: struct { @compiler(Spec.signed) signed: bool, @compiler(Spec.bits) bits: usize, @compiler(Spec.lanes) lanes: usize }
intSpec :: fn(T: type) -> IntSpec = builtin.integer.spec(T)
Integer :: fn(T: type) -> bool = builtin.integer.is(T)
Signed :: fn(T: type) -> bool = Integer(T) && intSpec(T).signed
Unsigned :: fn(T: type) -> bool = Integer(T) && !intSpec(T).signed
Base :: fn(T: type) -> type = builtin.integer.base(T)

+ :: fn.op(a: Unsigned, b: Base(a.Type)) -> Base(a.Type) = a
+ :: fn.op(a: Signed, b: Base(a.Type)) -> Base(a.Type) = a
- :: fn.op.prefix(a: Signed) -> Base(a.Type) = a
== :: fn.op(a: Integer, b: Base(a.Type)) -> bool where intSpec(a.Type).lanes == 1 = true
! :: fn.op.prefix(a: bool) -> bool = a
&& :: fn.op(a: bool, b: bool) -> bool = a
";

const FORMS: &str = "@private
elseIf :: fn.syntax(else, if, c: .expr, body: .block) {
    builtin.node.elseIf(c, body)
}
@private
elseEnd :: fn.syntax(else, body: .block) {
    body
}
r#if :: fn.syntax(if, c: .expr, then: .block, arms: .many(elseIf), last: .opt(elseEnd)) -> expr {
    builtin.node.if(c, then, arms, last)
}
r#while :: fn.syntax(while, c: .expr, body: .block) -> expr {
    builtin.node.while(c, body)
}
forEver :: fn.syntax(for, body: .block) -> expr {
    builtin.node.loop(body)
}
loopClause :: fn.syntax(p: .pat, in, it: .expr) {
    builtin.node.loopClause(p, it)
}
r#for :: fn.syntax(for, clauses: .some(loopClause, \",\"), body: .block) -> expr {
    builtin.node.for(clauses, body)
}
";

/// `src` in a module of its own package, with the test's core trusted: every function of it checked. The front end,
/// its file, and what was reported.
fn checked(src: &str) -> (Frontend, FileId, String) {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let core = fe.add_package("core");
    fe.set_workspace(Workspace::core(core));
    fe.add_file(core, "core.dk", CORE);
    fe.add_file(core, "syntax.dk", format!("builtin :: use @compiler(builtin)\n{FORMS}"));
    let app = fe.add_package("app");
    let file = fe.add_file(app, "a.dk", format!("use core.core\n{src}"));
    assert!(matches!(fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]), Outcome::Done));
    let keys: Vec<_> = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .filter(|&e| {
            let entity = fe.session.entities.get(e);
            entity.file == file && matches!(entity.kind, EntityKind::Function(_))
        })
        .map(|e| fe.key(UnitId::Entity(e), EntityStage::Body))
        .collect();
    let outcome = fe.run(&keys);
    assert!(matches!(outcome, Outcome::Done), "{outcome:?}");
    (fe, file, consumer.take())
}

fn codes(report: &str) -> Vec<&str> {
    report
        .lines()
        .filter_map(|l| l.strip_prefix("error[").and_then(|x| x.split(']').next()))
        .collect()
}

/// The type of the `i`-th local declared in `file` (in node order), as a message shows it.
fn local_type(fe: &Frontend, file: FileId, i: usize) -> String {
    let tree = fe.session.sources.tree(file);
    let decl = tree
        .decls
        .iter()
        .map(|d| d.node)
        .filter(|&n| tree.kind(n) == NodeKind::Var)
        .nth(i)
        .expect("a local");
    let side = &fe.session.sides[&file];
    assert_eq!(side.state(decl), NodeState::Done);
    display::name(&fe.session, side.ty(decl).expect("a type"))
}

#[test]
fn a_body_with_locals_calls_and_forms_checks() {
    let (fe, f, report) = checked(
        "add :: fn(a: i32, b: i32) -> i32 { return a }
f :: fn(x: u8) -> i32 {
    y := 1
    z: u8 = 200
    w := add(y, b = 2)
    v := x
    if true { return w } else if false { } else { }
    while true { }
    for { }
    return add(1, 2)
}
",
    );
    assert!(report.is_empty(), "{report}");
    // the literal took the default type; the written type and the result's
    assert_eq!(local_type(&fe, f, 0), "i32");
    assert_eq!(local_type(&fe, f, 1), "u8");
    assert_eq!(local_type(&fe, f, 2), "i32");
    assert_eq!(local_type(&fe, f, 3), "u8");
}

#[test]
fn a_block_sees_the_locals_around_it_and_keeps_its_own() {
    let (_, _, report) = checked(
        "f :: fn() {
    x := 1
    if true {
        y: u8 = x
        q := 2
    }
    r := q
    x := x
}
",
    );
    // `x` outside is an i32; `q` ended with its block
    assert_eq!(codes(&report), ["E270", "E259"], "{report}");
    assert!(report.contains("expected u8, found i32"), "{report}");
    // a one-letter name gets no guess
    assert!(!report.contains("did you mean"), "{report}");
}

#[test]
fn type_errors() {
    let (_, _, report) = checked(
        "add :: fn(a: i32, b: i32) -> i32 { return a }
g :: fn(x: u8) -> i32 {
    z: u8 = 300
    if 1 { }
    add(1)
    add(1, 2, 3)
    add(1, c = 2)
    return x
}
",
    );
    assert_eq!(codes(&report), ["E273", "E270", "E263", "E263", "E263", "E270"], "{report}");
    assert!(report.contains("expected bool, found an integer literal"), "{report}");
}

#[test]
fn names_that_mean_nothing_or_nothing_callable() {
    let (_, _, report) = checked(
        "add :: fn(a: i32, b: i32) -> i32 { return a }
n :: 3
f :: fn() -> i32 {
    n()
    return addd(1, 2)
}
",
    );
    assert_eq!(codes(&report), ["E271", "E259"], "{report}");
    assert!(report.contains("did you mean `add`?"), "{report}");
}

#[test]
fn what_isnt_checked_yet_is_reported_once_per_body() {
    let (_, _, report) = checked(
        "f :: fn(a: i32, b: i32) -> i32 {
    c := { |x| x }
    d := { |y| y }
    return a
}
",
    );
    assert_eq!(codes(&report), ["E272"], "{report}");
}


#[test]
fn a_constant_reads_as_its_value() {
    let (fe, f, report) = checked("n :: 7\nf :: fn() { x: u8 = n\n y := n }\n");
    assert!(report.is_empty(), "{report}");
    assert_eq!(local_type(&fe, f, 0), "u8");
    assert_eq!(local_type(&fe, f, 1), "i32");
}

// MARK: Operators and overloads

#[test]
fn operators_are_the_librarys_overloads() {
    let (fe, f, report) = checked(
        "g :: fn(a: i32, b: u8) -> i32 {
    x := a + 1
    y := 1 + a
    z := b + 200
    w := 2 + 3
    c := a == 3
    d := !c && true
    n: i8 = -1
    e := -a
    return x + y
}
",
    );
    assert!(report.is_empty(), "{report}");
    let types: Vec<String> = (0..8).map(|i| local_type(&fe, f, i)).collect();
    // a literal takes the other operand's type, or the default when both are literals
    assert_eq!(types, ["i32", "i32", "u8", "i32", "bool", "bool", "i8", "i32"]);
}

#[test]
fn no_overload_fits() {
    let (_, _, report) = checked(
        "g :: fn(a: i32, b: u8, c: bool) {
    x := a + b
    y := b + 300
    z := -b
    w := c + 1
}
",
    );
    assert_eq!(codes(&report), ["E276"; 4], "{report}");
    assert!(report.contains("no `+` takes i32 and u8"), "{report}");
}

#[test]
fn generic_and_overloaded_functions() {
    let (fe, f, report) = checked(
        "id :: fn(x: $T) -> T = x
twice :: fn(a: Integer) -> a.Type = a
pick :: fn(a: i32) -> i32 = a
pick :: fn(a: u8) -> u8 = a
g :: fn(b: u8, c: bool) {
    v := id(c)
    w := twice(b)
    p := pick(b)
    bad := twice(c)
    both := pick(1)
}
",
    );
    assert_eq!(codes(&report), ["E276", "E277"], "{report}");
    assert_eq!(local_type(&fe, f, 0), "bool");
    assert_eq!(local_type(&fe, f, 1), "u8");
    assert_eq!(local_type(&fe, f, 2), "u8");
}

// MARK: Records and places

const SHAPES: &str = "Point :: struct { x: i32, y: i32 }
Pair :: struct($T: type) { a: T, b: T }
Opts :: struct { size: u8 = 4, on: bool }
Color :: enum { red, green, blue }
paint :: fn(c: Color, at: Point) { }
";

#[test]
fn fields_struct_literals_and_variants() {
    let (fe, f, report) = checked(&format!(
        "{SHAPES}g :: fn(p: Point, q: Pair(u8)) {{
    x := p.x
    b := q.b
    r := Point {{ x = 1, y = x }}
    o: Opts = .{{ on = true }}
    c := Color.green
    d: Color = .blue
    paint(.red, .{{ x = 2, y = 3 }})
    s := r.y
}}
"
    ));
    assert!(report.is_empty(), "{report}");
    let types: Vec<String> = (0..7).map(|i| local_type(&fe, f, i)).collect();
    assert_eq!(types, ["i32", "u8", "Point", "Opts", "Color", "Color", "i32"]);
}

#[test]
fn record_and_variant_errors() {
    let (_, _, report) = checked(&format!(
        "{SHAPES}g :: fn(p: Point) {{
    a := p.z
    b := Point {{ x = 1 }}
    c := Point {{ x = 1, y = 2, w = 3 }}
    d := Color.gren
    e := .red
    f: Color = .pink
}}
"
    ));
    assert_eq!(codes(&report), ["E280", "E279", "E280", "E282", "E278", "E282"], "{report}");
    assert!(report.contains("did you mean `.green`?"), "{report}");
}

#[test]
fn assignment_writes_places() {
    let (_, _, report) = checked(&format!(
        "{SHAPES}total: i32 = 0
g :: fn(p: Point, inout q: Point, n: i32) {{
    x := 1
    x = 2
    x += 3
    q.x = 4
    total = x
    r := p
    r.y = 5
    n = 1
    p.x = 2
    x = Color.red
}}
"
    ));
    assert_eq!(codes(&report), ["E281", "E281", "E270"], "{report}");
}

#[test]
fn a_struct_literal_takes_the_rest_from_a_base() {
    let (fe, f, report) = checked(&format!(
        "{SHAPES}g :: fn(p: Point) {{
    a := Point {{ x = 1, y = 2 }}
    b := Point {{ x = 2, ..a }}
    c: Point = .{{ y = 3, ..p }}
    d := Point {{ ..p }}
    e := Point {{ x = 1, ..Color.red }}
}}
"
    ));
    // the base is a value of the literal's type: no field is missing, and the others come from it
    assert_eq!(codes(&report), ["E270"], "{report}");
    assert!(report.contains("expected Point, found Color"), "{report}");
    let types: Vec<String> = (0..4).map(|i| local_type(&fe, f, i)).collect();
    assert_eq!(types, ["Point", "Point", "Point", "Point"]);
}
