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
>  :: @operator(.infix, group = .comparison, name = \"greater than\")
!  :: @operator(.prefix, name = \"logical not\")
&& :: @operator(.infix, group = .logicalAnd, lazy = .rhs, name = \"logical and\")

TypeFlags :: struct { signed: bool, scalable: bool }
TypeInfo :: struct { bits: usize, lanes: usize, flags: TypeFlags }
@compiler(Type.info)
typeInfo :: fn($T: type) -> in TypeInfo
Integer :: fn(T: type) -> bool = builtin.integer.is(T)
Signed :: fn(T: type) -> bool = Integer(T) && T.Info.flags.signed
Unsigned :: fn(T: type) -> bool = Integer(T) && !T.Info.flags.signed
Base :: fn(T: type) -> type = builtin.integer.base(T)

+ :: fn.op(a: some Unsigned, b: Base(a.Type)) -> Base(a.Type) = a
+ :: fn.op(a: some Signed, b: Base(a.Type)) -> Base(a.Type) = a
- :: fn.op.prefix(a: some Signed) -> Base(a.Type) = a
== :: fn.op(a: some Integer, b: Base(a.Type)) -> bool where a.Type.Info.lanes == 1 = true
> :: fn.op(a: some Integer, b: Base(a.Type)) -> bool where a.Type.Info.lanes == 1 = true
! :: fn.op.prefix(a: bool) -> bool = a
&& :: fn.op(a: bool, b: bool) -> bool = a

|| :: @operator(.infix, group = .logicalOr, lazy = .rhs, name = \"logical or\")
[] :: @operator(.subscript, name = \"index\")
|| :: fn.op(a: bool, b: bool) -> bool = a

FloatFormat :: enum { @compiler(Float.f32) f32, @compiler(Float.f64) f64 }
Float :: fn($F: FloatFormat, $Lanes: usize = 1) -> type = builtin.float.make(F, Lanes)
f32 :: Float(.f32)
f64 :: Float(.f64)
@compiler(Literal.default.float)
FloatLiteralType :: f64
@compiler(FixedArray)
@repr(transparent)
FixedArray :: struct($T: type, $N: usize) { raw: builtin.array.make(T, N) }
extend FixedArray($T, $N) {
    [] :: fn.op.subscript(self, i: usize) -> T = self.raw[i]
}
@compiler(Access)
Access :: enum { in, inout, move }
@compiler(Safety)
Safety :: enum { safe, unsafe }
@explicit @compiler(Deref)
Deref :: trait($mode: Access = .in, $safety: Safety = .safe) {
    Target: type
    @unsafe(safety == .unsafe)
    deref :: fn(mode self) -> mode Self.Target
}
@compiler(Ptr)
@repr(transparent)
Ptr :: struct($T: type) { raw: builtin.ptr.make(T) }
extend Ptr($T): Deref {
    @unsafe deref :: fn(in self) -> _ T = self.raw.*
}

str :: struct { len: usize }
@compiler(Literal.default.string)
StringLiteralType :: str
@compiler(Interp.Text)
Text :: struct { len: usize }
String :: struct { len: usize }
extend String {
    fromText :: fn(t: Text) -> Self = String.{ len = t.len }
}
@compiler(Literal.default.interp)
InterpolationType :: String

@compiler(Option)
Option :: enum($T: type) { none, some(T) }

@compiler(CallingConvention)
CallingConvention :: enum { dark, c, sysv, unix64, win64, gnuw64, aapcs64, cdecl, stdcall, fastcall, thiscall, pascal, register, vfp, naked }
Range :: struct($T: type) { start: T, end: T }
.. :: @operator(.infix, group = .range, name = \"range\")
.. :: fn.op(a: some Integer, b: Base(a.Type)) -> Range(Base(a.Type)) = Range(Base(a.Type)).{ start = a, end = b }
extend Range($T) where Integer(T) {
    next :: fn(inout self) -> Option(T) = .none
}
";

const FORMS: &str = "@private
elseIf :: fn.syntax(else, if, c: .expr, body: .block) {
    builtin.node.elseIf(c, body)
}
@private
elseEnd :: fn.syntax(else, body: .block) {
    body
}
`if` :: fn.syntax(if, c: .expr, then: .block, arms: .many(elseIf), last: .opt(elseEnd)) -> expr {
    builtin.node.if(c, then, arms, last)
}
`while` :: fn.syntax(while, c: .expr, body: .block) -> expr {
    builtin.node.while(c, body)
}
forEver :: fn.syntax(for, body: .block) -> expr {
    builtin.node.loop(body)
}
loopClause :: fn.syntax(p: .pat, in, it: .expr) {
    builtin.node.loopClause(p, it)
}
`for` :: fn.syntax(for, clauses: .some(loopClause, \",\"), body: .block) -> expr {
    builtin.node.for(clauses, body)
}
@private
matchGuard :: fn.syntax(if, g: .expr) {
    g
}
@private
matchArm :: fn.syntax(p: .pat, g: .opt(matchGuard), =>, body: .oneOf(.block, .expr)) {
    builtin.node.arm(p, g, body)
}
`match` :: fn.syntax(match, s: .expr, \"{\", arms: .many(matchArm, \",\"), \"}\") -> expr {
    builtin.node.match(s, arms)
}
@private
irBind :: fn.syntax(name: .ssa, =, v: .expr) {
    builtin.node.irBind(name, v)
}
@private
irTypeBind :: fn.syntax(!, .glued, name: .iden, =, t: .type) {
    builtin.node.irTypeBind(name, t)
}
@private
irBinds :: fn.syntax(\"(\", binds: .many(.oneOf(irBind, irTypeBind), \",\"), \")\") {
    binds
}
@private
irResult :: fn.syntax(->, t: .type) {
    t
}
irSnippet :: fn.syntax(#, .glued, ir, binds: .opt(irBinds), result: .opt(irResult), body: .irRegion) -> expr {
    builtin.node.irSnippet(binds, result, body)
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
fn a_generic_function_may_name_a_type_it_computes() {
    let (_, _, report) = checked(
        "Same :: fn($T: type) -> type = T
f :: fn(x: $T) -> T {
    U :: Same(T)
    y: U = x
    return y
}
",
    );
    assert_eq!(codes(&report), Vec::<&str>::new(), "{report}");
}

#[test]
fn what_a_fallback_takes_is_checked() {
    let (_, _, report) = checked(
        "f :: fn(x: i32) -> i32 = x ?? 2
",
    );
    assert_eq!(codes(&report), vec!["E351"], "{report}");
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
    x := [\"a\": 1]
    y := [\"b\": 2]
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
twice :: fn(a: some Integer) -> a.Type = a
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
    r := Point.{{ x = 1, y = x }}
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
    b := Point.{{ x = 1 }}
    c := Point.{{ x = 1, y = 2, w = 3 }}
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
    a := Point.{{ x = 1, y = 2 }}
    b := Point.{{ x = 2, ..a }}
    c: Point = .{{ y = 3, ..p }}
    d := Point.{{ ..p }}
    e := Point.{{ x = 1, ..Color.red }}
}}
"
    ));
    // the base is a value of the literal's type: no field is missing, and the others come from it
    assert_eq!(codes(&report), ["E270"], "{report}");
    assert!(report.contains("expected Point, found Color"), "{report}");
    let types: Vec<String> = (0..4).map(|i| local_type(&fe, f, i)).collect();
    assert_eq!(types, ["Point", "Point", "Point", "Point"]);
}

// MARK: Variants, match and methods

const ENUMS: &str = "Shape :: enum { circle(i32), rect(i32, i32), point }
Opt :: enum($T: type) { none, some(T) }
";

#[test]
fn payload_variants_match_and_branch_values() {
    let (fe, f, report) = checked(&format!(
        "{ENUMS}area :: fn(s: Shape) -> i32 {{
    return match s {{
        .circle(r) => r,
        .rect(w, h) if w > 0 => w + h,
        .rect(w, _) => w,
        .point => 0,
    }}
}}
g :: fn(o: Opt(u8)) {{
    a := Shape.circle(1)
    b: Shape = .rect(2, 3)
    c := match o {{ .some(v) => v, .none => 0 }}
    d := if true {{ 1 }} else {{ 2 }}
    e: Opt(u8) = .some(4)
    f := match true {{ true => 1, false => {{ 2 }} }}
}}
"
    ));
    assert!(report.is_empty(), "{report}");
    let types: Vec<String> = (0..6).map(|i| local_type(&fe, f, i)).collect();
    // a branch's literal takes the other branches' type: `.none => 0` is a `u8`
    assert_eq!(types, ["Shape", "Shape", "u8", "i32", "Opt(u8)", "i32"]);
}

#[test]
fn match_and_variant_errors() {
    let (_, _, report) = checked(&format!(
        "{ENUMS}h :: fn(s: Shape, o: Opt(u8)) {{
    m := match s {{ .circle(r) => r, .point => 0 }}
    n := match s {{ .circle(a, b) => 1, _ => 2 }}
    p := match 3 {{ 1 => 1 }}
    q := Shape.circle()
    r := .point
    t := match o {{ .somee(v) => 1, _ => 2 }}
    w: i32 = if true {{ 1 }} else {{ Shape.point }}
}}
"
    ));
    assert_eq!(codes(&report), ["E284", "E286", "E284", "E286", "E278", "E282", "E270"], "{report}");
    assert!(report.contains("leaves out `.rect`"), "{report}");
    assert!(report.contains("did you mean `.some`?"), "{report}");
}

#[test]
fn a_method_call_is_a_function_with_its_receiver_first() {
    let (fe, f, report) = checked(
        "double :: fn(a: i32) -> i32 = a + a
k :: fn(x: i32) {
    y := x.double()
    z := x.nope()
}
",
    );
    assert_eq!(codes(&report), ["E276"], "{report}");
    assert_eq!(local_type(&fe, f, 0), "i32");
}


// MARK: Rich reports

#[test]
fn reports_say_how_to_write_it_right() {
    let (_, _, report) = checked(&format!(
        "{ENUMS}{SHAPES}add :: fn(a: i32, b: i32) -> i32 = a
h :: fn(s: Shape, p: Point, n: i32) {{
    m := match s {{ .circle(r) => r, .point => 0 }}
    q := Shape.circle()
    z: u8 = 300
    add(1, c = 2)
    n = 1
    w := Point.{{ x = 1 }}
    v := p + 1
    c := Color.gren
}}
"
    ));
    // the arms to add, written out; the variant's shape; the type's range; the callee as declared
    assert!(report.contains(".rect(_, _) => …,"), "{report}");
    assert!(report.contains("it is `.circle(i32)`"), "{report}");
    assert!(report.contains("`u8` holds 0 to 255"), "{report}");
    assert!(report.contains("it is declared `add :: fn(a: i32, b: i32) -> i32`"), "{report}");
    // a fix-it that writes `inout` in on the parameter line, with a note at the parameter
    assert!(
        report.contains("make `n` an `inout` parameter") && report.contains("inout n: i32"),
        "{report}"
    );
    assert!(report.contains("`y = …`"), "{report}");
    // the overloads that were tried
    assert!(report.contains("none of these fits") && report.contains("+ :: fn.op(a: some Signed"), "{report}");
    // one suggestion: a fix-it that replaces the name
    assert!(report.contains("gren → green"), "{report}");
}

// MARK: Closures, function values, extensions

#[test]
fn closures_and_function_values() {
    let (fe, f, report) = checked(
        "apply :: fn(f: fn(i32) -> i32, x: i32) -> i32 = f(x)
inc :: fn(x: i32) -> i32 = x + 1
g :: fn(n: i32) {
    a := apply({ |x| x + n }, 2)
    b := { |x: i32| x + 1 }
    c := b(3)
    d := apply(inc, 4)
    h: fn(i32) -> bool = { |v| v == 0 }
    e := { |v| v }
    k := apply({ |p, q| p }, 1)
}
",
    );
    // a closure's parameters take the expected function type's; one with none to take is reported
    assert_eq!(codes(&report), ["E287", "E270"], "{report}");
    assert!(report.contains("found a closure of 2 parameter(s)"), "{report}");
    let types: Vec<String> = (0..5).map(|i| local_type(&fe, f, i)).collect();
    assert_eq!(types, ["i32", "fn(i32) -> i32", "i32", "i32", "fn(i32) -> bool"]);
}

#[test]
fn extension_methods_and_static_members() {
    let (fe, f, report) = checked(&format!(
        "{SHAPES}extend Point {{
    sum :: fn(self) -> i32 = self.x + self.y
    origin :: fn() -> Self = Self.{{ x = 0, y = 0 }}
    scaled :: fn(self, k: i32) -> Self = Point.{{ x = self.x, y = self.y }}
}}
g :: fn(p: Point) {{
    a := p.sum()
    b := Point.origin()
    c := p.scaled(2).sum()
    d := Point.nothing()
}}
"
    ));
    assert_eq!(codes(&report), ["E280"], "{report}");
    let types: Vec<String> = (0..3).map(|i| local_type(&fe, f, i)).collect();
    assert_eq!(types, ["i32", "Point", "i32"]);
}

#[test]
fn a_using_field_lends_its_names() {
    let (fe, f, report) = checked(
        "Base :: struct { id: i32 }
Derived :: struct { using base: Base, name: u8 }
g :: fn(d: Derived) {
    a := d.id
    b := d.base.id
    c := d.name
}
",
    );
    assert!(report.is_empty(), "{report}");
    let types: Vec<String> = (0..3).map(|i| local_type(&fe, f, i)).collect();
    assert_eq!(types, ["i32", "i32", "u8"]);
}

// MARK: Generic extensions and the iteration protocol

#[test]
fn generic_extension_methods_bind_their_target() {
    let (fe, f, report) = checked(
        "Pair :: struct($T: type) { a: T, b: T }
extend Pair($T) {
    first :: fn(self) -> T = self.a
    swap :: fn(self) -> Self = Pair(T).{ a = self.b, b = self.a }
}
extend $T where Integer(T) {
    twice :: fn(self) -> Self = self
}
g :: fn(q: Pair(u8), n: i32, c: bool) {
    a := q.first()
    b := q.swap()
    d := n.twice()
    e := c.twice()
}
",
    );
    // `bool` is no integer: the blanket extension leaves it out
    assert_eq!(codes(&report), ["E276"], "{report}");
    let types: Vec<String> = (0..3).map(|i| local_type(&fe, f, i)).collect();
    assert_eq!(types, ["u8", "Pair(u8)", "i32"]);
}

#[test]
fn a_for_loop_takes_its_elements_from_next() {
    let (fe, f, report) = checked(
        "Counter :: struct { n: u8 }
extend Counter {
    next :: fn(inout self) -> Option(u8) = .none
}
Bag :: struct { n: u8 }
extend Bag {
    iter :: fn(self) -> Counter = Counter.{ n = self.n }
}
g :: fn(k: u8, c: Counter, bag: Bag) {
    for i in 0..10 { a := i }
    for j in 0..k { b := j }
    for x in c { d := x }
    for y in bag { e := y }
}
",
    );
    assert!(report.is_empty(), "{report}");
    let types: Vec<String> = (0..4).map(|i| local_type(&fe, f, i)).collect();
    // a literal start takes the end's type: `0..k` counts in `u8`
    assert_eq!(types, ["i32", "u8", "u8", "u8"]);
}

#[test]
fn a_for_loop_over_what_has_no_next() {
    let (_, _, report) = checked("g :: fn() {\n    for z in 5 { }\n}\n");
    assert_eq!(codes(&report), ["E288"], "{report}");
}

// MARK: Control, data and strings

#[test]
fn loops_and_labeled_blocks_give_values() {
    let (fe, f, report) = checked(
        "g :: fn(n: i32) -> i32 {
    a := for { break 1 }
    b := for i in 0..n { if i > 3 { break i } }
    c := while n > 0 { break }
    d := found@ {
        if n > 0 { break@found 2 }
        3
    }
    for i in 0..n outer@{
        for j in 0..n {
            if j > i { continue@outer }
            if j == i { break@outer }
        }
    }
    defer g(0)
    return a
}
",
    );
    assert!(report.is_empty(), "{report}");
    let types: Vec<String> = (0..4).map(|i| local_type(&fe, f, i)).collect();
    // `for { }` gives its `break`s' value; a loop that can run out gives an `Option`
    assert_eq!(types, ["i32", "Option(i32)", "()", "i32"]);
}

#[test]
fn breaks_that_go_nowhere() {
    let (_, _, report) = checked(
        "g :: fn(n: i32) {
    break
    for outer@{ continue@oter }
    blk@ { continue@blk }
    for { h := { |a: i32| break } }
    for { if n > 0 { break 1 } else { break } }
}
",
    );
    assert_eq!(codes(&report), ["E289", "E290", "E291", "E289", "E292"], "{report}");
    assert!(report.contains("did you mean `outer`?"), "{report}");
    assert!(report.contains("a closure's body is not part of the loop"), "{report}");
}

#[test]
fn kotlin_style_label_diagnostics() {
    let (_, _, report) = checked(
        "apply :: fn(x: i32, f: fn(i32) -> i32) -> i32 = f(x)
g :: fn(n: i32) -> i32 {
    for i in 0..n { break@while }
    blk@{ continue@blk }
    while n > 0 test@{ continue@tst }
    if n > 0 { continue@if }
    if n > 0 { break@if 1 }
    _ := apply(n) { |x| return@g x }
    _ := apply(n) { |x| return@aply x }
    return@bad 0
}
",
    );
    assert_eq!(
        codes(&report),
        ["E290", "E291", "E290", "E291", "E270", "E289", "E290", "E290"],
        "{report}"
    );
    assert!(report.contains("did you mean `test`?"), "{report}");
    assert!(report.contains("did you mean `apply`?"), "{report}");
    assert!(report.contains("cannot return directly to outer `g`"), "{report}");
}

#[test]
fn an_is_test_binds_where_it_holds() {
    let (_, _, report) = checked(
        "g :: fn(o: Option(u8)) -> u8 {
    if o is .some(v) && v > 1 { return v }
    if o !is .some(w) { return 0 } else { return w }
    while o is .some(x) { return x }
    return 0
}
",
    );
    assert!(report.is_empty(), "{report}");
}

#[test]
fn an_is_binding_read_where_the_test_failed() {
    let (_, _, report) = checked(
        "g :: fn(o: Option(u8)) -> u8 {
    if o is .some(v) { } else { return v }
    if o !is .some(w) { return w }
    b := o is x
    return 0
}
",
    );
    assert_eq!(codes(&report), ["E293", "E293", "E298"], "{report}");
    assert!(report.contains("in the `else` branch of its test"), "{report}");
}

const DATA: &str = "Point :: struct { x: i32, y: i32 }
";

#[test]
fn tuples_arrays_pointers_and_floats() {
    let (fe, f, report) = checked(&format!(
        "{DATA}g :: fn(p: Ptr(Point), q: Ptr(i32), xs: FixedArray(u8, 3), pt: Point) {{
    t := (1, true)
    u: (u8, bool) = (2, false)
    a := t.0
    nt := (x = 1, y = 2)
    b := nt.y
    arr := [1, 2, 3]
    c := xs[1]
    d := unsafe {{ q.* }}
    e := unsafe {{ p.x }}
    r := 1.5
    h: f32 = 2.5
    m := match u {{ (k, _) => k }}
    z := match pt {{ Point.{{ x, y = 0 }} => x, .{{ x, y = 1 }} => x, _ => 1 }}
    arr[0] = 5
    unsafe {{ p.y = 3 }}
}}
"
    ));
    assert!(report.is_empty(), "{report}");
    let types: Vec<String> = (0..13).map(|i| local_type(&fe, f, i)).collect();
    assert_eq!(
        types,
        [
            "(i32, bool)",
            "(u8, bool)",
            "i32",
            "(x: i32, y: i32)",
            "i32",
            "FixedArray(i32, 3)",
            "u8",
            "i32",
            "i32",
            "f64",
            "f32",
            "u8",
            "i32"
        ]
    );
}

#[test]
fn pointers_need_unsafe_and_values_need_their_shape() {
    let (_, _, report) = checked(&format!(
        "{DATA}g :: fn(p: Ptr(Point), n: i32, t: (i32, i32)) {{
    a := p.*
    b := p.x
    c := n.*
    d := n[0]
    e: (u8, u8) = (1, 2, 3)
    f := t.2
    h: u8 = 1.5
}}
"
    ));
    assert_eq!(codes(&report), ["E294", "E294", "E295", "E296", "E270", "E280", "E270"], "{report}");
    assert!(report.contains("its elements are `.0` to `.1`"), "{report}");
}

#[test]
fn unsafe_fn_body_is_an_unsafe_context_and_safe_callers_need_unsafe() {
    let (_, _, ok_report) = checked(&format!(
        "{DATA}
@unsafe
rawHelper :: fn(p: Ptr($T)) -> T = p.*

@unsafe
rawWrap :: fn(p: Ptr($T)) -> T = rawHelper(p)

extend Ptr($T) {{
    @unsafe
    rawRead :: fn(self) -> T = self.*
}}

@unsafe
inspectPoint :: fn(p: Ptr(Point)) -> i32 {{
    a := p.*
    b := p.x
    d := rawWrap(p)
    e := p.rawRead()
    return a.x + b + d.x + e.y
}}

safeCaller :: fn(p: Ptr(Point)) -> i32 {{
    return unsafe {{ inspectPoint(p) + rawWrap(p).x + p.rawRead().y }}
}}
"
    ));
    assert!(ok_report.is_empty(), "expected @unsafe bodies and unsafe blocks to check cleanly:\n{ok_report}");

    let (_, _, err_report) = checked(&format!(
        "{DATA}
@unsafe
rawHelper :: fn(p: Ptr($T)) -> T = p.*

@unsafe
rawConcrete :: fn(p: Ptr(Point)) -> i32 = p.x

extend Ptr($T) {{
    @unsafe
    rawRead :: fn(self) -> T = self.*
}}

safeBad :: fn(p: Ptr(Point)) -> i32 {{
    a := rawHelper(p).x
    b := rawConcrete(p)
    c := p.rawRead().y
    return a + b + c
}}
"
    ));
    assert_eq!(codes(&err_report), ["E294", "E294", "E294"], "{err_report}");
}

#[test]
fn an_interpolated_string_is_what_it_lands_in() {
    let (fe, f, report) = checked(
        "g :: fn(n: i32) {
    s := f\"{n} items\"
    w: Text = f\"{n + 1}\"
    v: str = f\"{n}\"
    plain: str = \"{n} is literal\"
    escaped: str = f\"{{literal}}\"
}
",
    );
    assert_eq!(codes(&report), ["E297"], "{report}");
    assert!(report.contains("write `String`"), "{report}");
    assert_eq!(local_type(&fe, f, 0), "String");
    assert_eq!(local_type(&fe, f, 1), "Text");
    assert_eq!(local_type(&fe, f, 3), "str");
    assert_eq!(local_type(&fe, f, 4), "str");
}

#[test]
fn a_method_call_looks_through_a_pointer() {
    let (fe, f, report) = checked(&format!(
        "{DATA}extend Point {{
    sum :: fn(self) -> i32 = self.x + self.y
}}
extend Ptr($T) {{
    isNull :: fn(self) -> bool = false
}}
g :: fn(p: Ptr(Point)) {{
    a := p.isNull()
    b := unsafe {{ p.sum() }}
    c := p.sum()
}}
"
    ));
    // the pointer's own method is safe; the pointee's needs `unsafe`
    assert_eq!(codes(&report), ["E294"], "{report}");
    assert_eq!(local_type(&fe, f, 0), "bool");
    assert_eq!(local_type(&fe, f, 1), "i32");
}

#[test]
fn a_struct_overloads_the_subscript() {
    let (fe, f, report) = checked(
        "Grid :: struct { w: usize }
extend Grid {
    [] :: fn.op.subscript(self, x: usize, y: usize) -> u8 = 0
}
Bag :: struct { n: i32 }
[] :: fn.op.subscript(b: Bag, i: i32) -> i32 = b.n
g :: fn(gr: Grid, b: Bag, xs: FixedArray(i32, 2), n: i32) {
    a := gr[1, 2]
    c := b[0]
    d := xs[1]
    e := n[0]
    h := gr[true, 1]
}
",
    );
    // the module's `[]` is `Bag`'s, which an `i32` doesn't fit; `Grid`'s takes two `usize`s
    assert_eq!(codes(&report), ["E276", "E276"], "{report}");
    assert!(report.contains("no `[]` takes Grid"), "{report}");
    let types: Vec<String> = (0..3).map(|i| local_type(&fe, f, i)).collect();
    assert_eq!(types, ["u8", "i32", "i32"]);
}

#[test]
fn a_type_with_no_subscript() {
    let (_, _, report) = checked("g :: fn(n: i32) {\n    e := n[0]\n}\n");
    assert_eq!(codes(&report), ["E296"], "{report}");
    assert!(report.contains("[] :: fn.op.subscript(self, i: usize)"), "{report}");
}

// MARK: The library

/// A name a `where` uses that nothing declares is reported: it used to bound nothing, without a word.
#[test]
fn an_unknown_name_in_a_where_clause_is_reported() {
    let (_, _, said) = checked(
        r#"
f :: fn(a: $W) -> W where Nonsense(W) = a
g :: fn(a: $W) -> W where Copy(Wrod) = a
"#,
    );
    assert!(said.contains("Nonsense"), "{said}");
    assert!(said.contains("Wrod"), "{said}");
}

/// Every function body of the real `core` library checks. Only features explicitly marked not checked yet (E272) are allowed.
#[test]
fn the_core_library_checks() {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let core = fe.add_package("std");
    fe.set_workspace(Workspace::core(core));
    let files = fe
        .add_dir_under(core, "core", std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std/core")))
        .expect("the core library");
    let keys: Vec<_> = files.iter().map(|&f| fe.key(UnitId::File(f), FileStage::Imported)).collect();
    assert!(matches!(fe.run(&keys), Outcome::Done));
    let bodies: Vec<_> = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .filter(|&e| {
            let entity = fe.session.entities.get(e);
            files.contains(&entity.file) && matches!(entity.kind, EntityKind::Function(_))
        })
        .map(|e| fe.key(UnitId::Entity(e), EntityStage::Body))
        .collect();
    let outcome = fe.run(&bodies);
    assert!(matches!(outcome, Outcome::Done), "{outcome:?}");
    let report = consumer.take();
    // each report's code and place: `error[E259]: ...` then `├─[base.dk:128:28]`
    let lines: Vec<&str> = report.lines().collect();
    let unexpected: Vec<String> = lines
        .iter()
        .enumerate()
        .filter_map(|(i, l)| {
            let code = l.strip_prefix("error[")?.split(']').next()?;
            let at = lines.get(i + 1)?.split('[').nth(1)?.trim_end_matches(']');
            (code != "E272").then(|| format!("{code} at {at}"))
        })
        .collect();
    assert!(unexpected.is_empty(), "{unexpected:?}\n{report}");
}

// MARK: Generic bodies, inline IR, places and arguments

#[test]
fn a_generic_body_checks_what_its_bounds_say_and_defers_the_rest() {
    let (fe, f, report) = checked(
        "Box :: struct($T: type) { v: T }
extend Box($T) where Integer(T) {
    bigger :: fn(self, o: T) -> bool = self.v > o
    next :: fn(self) -> T = self.v + 1
}
show :: fn(x: $T) -> i32 {
    x.anything(1)
    y := x.field
    return 0
}
bad :: fn(x: $T) {
    z: u8 = true
}
g :: fn(b: Box(u8)) {
    c := b.bigger(3)
    d := b.next()
}
",
    );
    // a concrete mistake in a generic body is still one; what `T` decides is the instance's
    assert_eq!(codes(&report), ["E270"], "{report}");
    // `show`'s `y` and `bad`'s `z` come first
    let types: Vec<String> = (2..4).map(|i| local_type(&fe, f, i)).collect();
    assert_eq!(types, ["bool", "u8"]);
}

/// `Self.new()` in a generic extension is `Deferred` until an instance fixes `Self`; writing one of its fields
/// (`v.len = n`) is the instance's to check, as reading one already was, and not an "no field" error.
#[test]
fn a_field_write_through_a_deferred_receiver_is_left_to_the_instance() {
    let (_, _, report) = checked(
        "Holder :: struct($T: type) { len: i32 }
extend Holder($T) {
    new :: fn() -> Self = .{ len = 0 }
    make :: fn(n: i32) -> Self {
        v := Self.new()
        v.len = n
        return v
    }
}
",
    );
    assert!(codes(&report).is_empty(), "{report}");
}

#[test]
fn inline_ir_takes_its_type_from_its_bindings_or_where_it_goes() {
    let (fe, f, report) = checked(
        "wrapAdd :: fn(a: some Integer, b: Base(a.Type)) -> Base(a.Type) {
    return #ir(!T = Base(a.Type), %one = 1) {
        %r = arith.addi %a, %b : T
        scf.yield %r : T
    }
}
g :: fn(x: u8) {
    y := wrapAdd(x, 2)
    z := #ir(%v = x) -> u8 {
        scf.yield %v : u8
    }
    w: i32 = #ir() {
        %c = arith.constant 1 : i32
        scf.yield %c : i32
    }
    t := x.Type
}
",
    );
    assert!(report.is_empty(), "{report}");
    let types: Vec<String> = (0..4).map(|i| local_type(&fe, f, i)).collect();
    assert_eq!(types, ["u8", "u8", "i32", "type"]);
}

#[test]
fn places_projections_function_fields_and_named_arguments() {
    let (fe, f, report) = checked(
        "W :: struct { n: i32 }
S :: struct { w: W, f: fn(i32) -> i32 }
extend S {
    writer :: fn(inout self) -> inout W
    add :: fn(self, a: i32, b: i32 = 2) -> i32 = a
}
take :: fn(w: inout W) { }
pick :: fn(a: i32, b: i32 = 1) -> i32 = a
pick :: fn(a: bool) -> bool = a
g :: fn(s: S) {
    t := s
    take(&t.writer())
    a := s.f(3)
    b := s.add(1, b = 5)
    c := s.add(1)
    d := pick(a = 4)
    e := pick(true)
    take(&s.w)
}
",
    );
    // `s` is a parameter with no mode: `&s.w` can't change it
    assert_eq!(codes(&report), ["E281"], "{report}");
    let types: Vec<String> = (1..6).map(|i| local_type(&fe, f, i)).collect();
    assert_eq!(types, ["i32", "i32", "i32", "i32", "bool"]);
}

#[test]
fn compile_time_arguments_nested_binders_and_type_defaults() {
    let (fe, f, report) = checked(
        "Tag :: struct($T: type) { v: T }
Ev :: struct($K: type, $extra: bool = false) { k: K }
conv :: fn(x: i32, $U: type) -> U
untag :: fn(t: Tag($T)) -> T
g :: fn(t: Tag(u8)) {
    a := conv(1, u8)
    b := untag(t)
    c: Ev(i32) = Ev(i32).{ k = 1 }
}
",
    );
    assert!(report.is_empty(), "{report}");
    let types: Vec<String> = (0..3).map(|i| local_type(&fe, f, i)).collect();
    assert_eq!(types, ["u8", "u8", "Ev(i32, false)"]);
}

#[test]
fn a_bare_generic_with_every_parameter_defaulted_is_its_default_instance() {
    let (fe, f, report) = checked(
        "Vec2 :: struct($T: type = i32) { x: T, y: T }
extend Vec2($T) {
    zero :: fn() -> Self = .{ x = 0, y = 0 }
}
Tree :: struct($T: type = i32) { v: T, next: Ptr(Tree) }
Holder :: struct { at: Vec2 }
twice :: fn(p: Vec2) -> Vec2 = p
g :: fn(h: Holder, t: Tree) {
    a: Vec2 = .{ x = 1, y = 2 }
    b: Vec2(_) = .{ x = 1u8, y = 2u8 }
    c := Vec2.{ x = 3, y = 4 }
    d := Vec2.zero()
    e := twice(a)
    k := h.at
    v := t.v
    o: Option(Vec2) = .some(a)
}
",
    );
    assert!(report.is_empty(), "{report}");
    let types: Vec<String> = (0..8).map(|i| local_type(&fe, f, i)).collect();
    assert_eq!(
        types,
        ["Vec2(i32)", "Vec2(u8)", "Vec2(i32)", "Vec2(i32)", "Vec2(i32)", "Vec2(i32)", "i32", "Option(Vec2(i32))"]
    );
}

#[test]
fn a_bare_generic_with_a_parameter_left_without_default_stays_the_constructor() {
    let (_fe, _f, report) = checked(
        "Pair :: struct($A: type, $B: type = i32) { a: A, b: B }
g :: fn() {
    p: Pair = .{ a = 1, b = 2 }
    q := p.a
}
",
    );
    assert!(!report.is_empty(), "a bare `Pair` has no default for `A`");
}

#[test]
fn a_whole_number_literal_fits_a_float_only_when_held_exactly() {
    let (_fe, _f, report) = checked(
        "g :: fn() {
    a: f32 = 16777216
    b: f64 = -9007199254740992
    c: f32 = 16777217
}
",
    );
    // 2^24 and -2^53 are held exactly; 2^24 + 1 is not an `f32`
    assert_eq!(codes(&report), ["E273"], "{report}");
}

#[test]
fn a_mode_word_glued_to_what_follows_is_a_name() {
    // `out.m = 2` is the local `out`, not the marker `out` on `.m`; `set(out r)` is still the marker
    let (fe, f, report) = checked(
        "S :: struct { m: i32 }
set :: fn(x: out i32) { x = 7 }
g :: fn() {
    out := S.{ m = 1 }
    out.m = 2
    in := out.m
    r: i32 = 0
    set(out r)
}
",
    );
    assert!(report.is_empty(), "{report}");
    assert_eq!(local_type(&fe, f, 0), "S");
    assert_eq!(local_type(&fe, f, 1), "i32");
}

#[test]
fn a_where_clause_that_pins_a_binder_makes_the_body_read_it_as_that_type() {
    // `where T == f32`: the function is made for `f32` alone, so `.{ v = x }` with `x: f32` fits `Self`
    let (fe, f, report) = checked(
        "B :: struct($T: type) { v: T }
extend B($T) {
    mk :: fn(x: f32) -> Self where T == f32 = .{ v = x }
}
g :: fn() {
    b := B(f32).mk(1.5)
}
",
    );
    assert!(report.is_empty(), "{report}");
    assert_eq!(local_type(&fe, f, 0), "B(f32)");
}

#[test]
fn an_operator_overload_in_an_extension() {
    let (fe, f, report) = checked(
        "V :: struct { x: i32 }
extend V {
    + :: fn.op(self, o: V) -> V = V.{ x = self.x + o.x }
}
g :: fn(a: V, b: V) {
    c := a + b
}
",
    );
    assert!(report.is_empty(), "{report}");
    assert_eq!(local_type(&fe, f, 0), "V");
}

#[test]
fn info_is_a_types_record() {
    let (_, _, report) = checked("g :: fn(x: i32) {\n    i := x.Info\n}\n");
    // a value's record is its type's: the fix names the type first
    assert_eq!(codes(&report), ["E280"], "{report}");
    assert!(report.contains("x.Type.Info"), "{report}");
}

#[test]
fn export_needs_one_instance_and_a_string() {
    let (_, _, report) = checked("@export id :: fn(x: $T) -> T = x\n@export(1) f :: fn() { }\n");
    assert_eq!(codes(&report), ["E299", "E300"], "{report}");
    assert!(report.contains("with the types written"), "{report}");
}

#[test]
fn export_cc_and_naked_are_checked() {
    let (_, _, report) = checked(
        "libc :: @library(\"c\")
@export(\"bad_cc\", cc = .bogus) a :: fn() { }
@export(\"no_body\", cc = .naked) b :: fn()
@export(\"wrong_enum\", cc = FloatFormat.f32) w :: fn() { }
@import(libc, cc = .naked) c :: fn()
@import(libc, cc = CallingConvention.naked) d :: fn()
",
    );
    assert_eq!(codes(&report), ["E315", "E315", "E315", "E303", "E303"], "{report}");
    assert!(report.contains(".naked"), "{report}");
}

#[test]
fn extern_and_library_say_how_to_write_them() {
    let (_, _, report) = checked(
        "libc :: @library(\"c\")
@import(libc) a :: fn() -> i32 = 1
@import(nothing) b :: fn() -> i32
notLib :: 3
@import(notLib) c :: fn() -> i32
@import(libc, cc = .fancy) d :: fn() -> i32
@import(libc, \"x\") e :: fn() -> i32
",
    );
    assert_eq!(codes(&report), ["E301", "E302", "E302", "E303", "E303"], "{report}");
    assert!(report.contains(".c, .sysv"), "{report}");
}

#[test]
fn extern_and_export_blocks_take_what_their_functions_share() {
    let (_, _, report) = checked(
        "libc :: @library(\"c\")
@import(libc, name = \"x\") { a :: fn() }
@export(\"x\") { b :: fn() {} }
@private @export { c :: fn() {} }
@import { d :: fn() }
@import(libc) {
    N :: 1
    @export e :: fn()
}
",
    );
    assert_eq!(codes(&report), ["E387"; 6], "{report}");
}

#[test]
fn a_function_has_no_other_calling_convention_than_its_block() {
    let (_, _, report) = checked(
        "libc :: @library(\"c\")
@export(cc = .c) {
    @export(\"same\", cc = .c) a :: fn() {}
    @export(cc = .sysv) b :: fn() {}
}
@import(libc, cc = .c) {
    @import(name = \"abs\", cc = .sysv) c :: fn(x: i32) -> i32
}
@export(.c) { @export(.sysv) e :: fn() {} }
@export {
    @export(cc = .sysv) d :: fn() {}
}
",
    );
    assert_eq!(codes(&report), ["E315", "E303", "E315"], "{report}");
}

#[test]
fn what_is_wrong_with_a_block_function_is_said_as_outside_one() {
    let (_, _, report) = checked(
        "libc :: @library(\"c\")
@import(libc) { a :: fn() -> i32 = 1 }
@import(nothing) { b :: fn() }
@export { id :: fn(x: $T) -> T = x }
",
    );
    assert_eq!(codes(&report), ["E301", "E302", "E299"], "{report}");
}

#[test]
fn naming_is_snake_and_only_for_imports() {
    let (_, _, report) = checked(
        "libc :: @library(\"c\")
@import(libc, naming = .camel) a :: fn()
@export(naming = .snake) b :: fn() {}
",
    );
    assert_eq!(codes(&report), ["E303", "E315"], "{report}");
}

/// Every header and body of `src`'s file made (traits and extensions are made lazily otherwise; an extension's conformance
/// is checked at its body): what was reported.
fn headers(src: &str) -> (Frontend, FileId, String) {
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
        .filter(|&e| fe.session.entities.get(e).file == file)
        .flat_map(|e| [fe.key(UnitId::Entity(e), EntityStage::Header), fe.key(UnitId::Entity(e), EntityStage::Body)])
        .collect();
    fe.run(&keys);
    (fe, file, consumer.take())
}

/// A trait refines traits as a Swift protocol inherits protocols (`trait: Eq, Hash`): what they require it requires, and
/// what it (or one of them) provides answers it. `extend T: A, B { }` writes the members and is checked against every
/// trait, refined ones included: what is missing is reported at the block with a stub for each (E310). A name after `:`
/// that is no trait is E309; traits that refine each other wait on each other (E264).
#[test]
fn traits_refine_traits_and_extensions_conform_to_several() {
    let src = "Eq :: trait {\n    eq :: fn(self, other: Self) -> bool\n}
Hash :: trait {\n    hash :: fn(self) -> i32\n    seed :: fn() -> i32 { return 7 }\n}
Ord :: trait: Eq, Hash {\n    less :: fn(self, other: Self) -> bool\n}
P :: struct { x: i32 }
extend P: Ord {\n    eq :: fn(self, other: Self) -> bool = true\n    less :: fn(self, other: Self) -> bool = false\n}
Q :: struct { x: i32 }
extend Q: Eq, Hash {\n    eq :: fn(self, other: Self) -> bool = true\n    hash :: fn(self) -> i32 = 1\n}
";
    let (_, _, report) = headers(src);
    assert_eq!(codes(&report), ["E310"], "{report}");
    // `P` misses `hash` (from `Hash`, which `Ord` refines), not `seed` (provided)
    assert!(report.contains("P doesn't conform to Ord") && report.contains("`hash`"), "{report}");
    assert!(report.contains("hash :: fn(self) -> i32") && !report.contains("`seed`"), "{report}");
    let (_, _, report) = headers("N :: 3\nT :: trait: N { }\n");
    assert_eq!(codes(&report), ["E309"], "{report}");
    let (_, _, report) = headers("A :: trait: B { }\nB :: trait: A { }\n");
    assert_eq!(codes(&report), ["E312"], "{report}");
}

/// A body bounded by a trait (`a: some Add`) checks once: what it calls on `a` is the trait's to promise and each instance's to
/// have.
#[test]
fn a_trait_bounded_body_checks() {
    let (_, _, report) = checked("Add :: trait {\n    add :: fn(self, b: Self) -> Self\n}\nplus :: fn(a: some Add, b: a.Type) -> a.Type = a.add(b)\n");
    assert!(report.is_empty(), "{report}");
}

#[test]
fn strict_some_bounds_inline_where_and_const_type_bounds() {
    // 1. Bare trait / predicate params fail with E332 + `some` fix-it; `some` on concrete type / binder fails with E333.
    let bad = "\
use std.core.base
Add :: trait { add :: fn(self, b: Self) -> Self }
Point :: struct { x: i32 }
f1 :: fn(a: Add) -> i32 = 1
f2 :: fn(a: Integer) -> i32 = 1
f3 :: fn(a: some i32) -> i32 = a
f4 :: fn(a: some Point) -> i32 = a.x
f5 :: fn(a: some $T) -> T = a
";
    let report = check_with_core(&[("main.dk", bad)]);
    assert_eq!(report.matches("E332").count(), 2, "expected 2 E332 bare trait/predicate errors:\n{report}");
    assert_eq!(report.matches("E333").count(), 3, "expected 3 E333 `some` on concrete/binder errors:\n{report}");
    assert!(report.contains("Dyn(Add)"), "expected Dyn(Add) hint for bare trait:\n{report}");
    assert!(report.contains("add `some` before `Integer`"), "expected `some` fix-it:\n{report}");

    // 2. Inline `where` on fn params (including with defaults and compound predicates), `$T: Integer`/`$T: Trait`
    //    compile-time type params, and `struct($T: type where ..., $N: usize where ...)` all check cleanly!
    let ok = "\
use std.core.base
Ordered :: trait {
    gt :: fn(self, other: Self) -> bool
}
Box :: struct { v: i64 }
extend Box: Ordered {
    gt :: fn(self, other: Box) -> bool = self.v > other.v
}
maxOf :: fn(a: $T where Ordered(T), b: T) -> T = if a.gt(b) { a } else { b }
addWithDefault :: fn(a: $T where Integer(T) && T.Info.flags.signed = 5, b: T) -> T = a + b
bitsOf :: fn($T: Integer) -> usize = T.Info.bits
tagOf :: fn($T: Ordered) -> i32 = 1

IntWrap :: struct($T: Integer) { val: T }
NonEmpty :: struct($T: type where Integer(T), $N: usize where N > 0) { count: usize }

ok :: fn() -> i64 {
    m := maxOf(Box.{ v = 10 }, Box.{ v = 25 })
    s := addWithDefault(b = 3)
    b := bitsOf(u32)
    t := tagOf(Box)
    w := IntWrap(i64).{ val = m.v }
    ne := NonEmpty(i32, 4).{ count = b }
    return w.val + s.to(i64) + t.to(i64) + ne.count.to(i64)
}
";
    let report = check_with_core(&[("main.dk", ok)]);
    assert!(report.is_empty(), "expected clean check for inline where & $T bounds, got:\n{report}");

    // 3. Violating inline `where` or `$T: Integer` / `struct($T: Integer, $N: usize where N > 0)` is rejected.
    let violated = "\
use std.core.base
bitsOf :: fn($T: Integer) -> usize = T.Info.bits
onlySigned :: fn(a: $T where Integer(T) && T.Info.flags.signed) -> T = a
IntWrap :: struct($T: Integer) { val: T }
NonEmpty :: struct($T: type where Integer(T), $N: usize where N > 0) { count: usize }

bad :: fn(u: u32) {
    _ = bitsOf(bool)
    _ = onlySigned(u)
    w: IntWrap(bool) = .{ val = true }
    ne: NonEmpty(i32, 0) = .{ count = 0 }
    _ = w
    _ = ne
}
";
    let report = check_with_core(&[("main.dk", violated)]);
    assert!(report.contains("E276"), "expected E276 for violated fn bounds:\n{report}");
    assert!(report.contains("does not satisfy `Integer`"), "expected struct `$T: Integer` error:\n{report}");
    assert!(report.contains("generic argument for `N`"), "expected struct `where N > 0` error:\n{report}");
}

/// The library's `Requires` (core/trait.dk): the context a `fn.trait` registers its requirements in, every member a
/// compiler binding; its declarations make headers with nothing reported.
#[test]
fn requires_is_declared_by_the_library() {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let core = fe.add_package("std");
    fe.set_workspace(Workspace::core(core));
    let files = fe
        .add_dir_under(core, "core", std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std/core")))
        .expect("the core library");
    let keys: Vec<_> = files.iter().map(|&f| fe.key(UnitId::File(f), FileStage::Imported)).collect();
    assert!(matches!(fe.run(&keys), Outcome::Done));
    let trait_dk = files.iter().copied().find(|&f| std::str::from_utf8(&fe.session.sources.get(f).text).is_ok_and(|t| t.contains("Requires :: struct.opaque"))).expect("trait.dk");
    let headers: Vec<_> = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .filter(|&e| fe.session.entities.get(e).file == trait_dk)
        .map(|e| fe.key(UnitId::Entity(e), EntityStage::Header))
        .collect();
    assert!(headers.len() >= 11, "Requires and its members: {}", headers.len());
    fe.run(&headers);
    let report = consumer.take();
    assert!(report.is_empty(), "{report}");
    assert!(fe.session.bindings.contains_key("Requires"));
}

/// `extend T: Tr { }` against an `fn.trait`: each member its body registers (refined traits' too), each field, and each
/// `require` (folded with the subject bound to `T`) is checked; what fails is one E310 at the block, listing it all.
#[test]
fn an_extension_conforms_to_an_fn_trait() {
    let src = "W :: struct { x: i32 }
Named :: fn.trait(r: Requires($T)) {
    r.field(\"name\", i32)
}
Bark :: fn.trait(r: Requires($T)) {
    r.method(\"bark\", fn() -> i32)
    r.extends(Named)
}
Wide :: fn.trait(r: Requires($T)) {
    r.require(T.Info.bits > 16, \"needs more than 16 bits\")
}
extend W: Bark { }
extend i8: Wide { }
extend i32: Wide { }
";
    let (_, _, report) = headers(src);
    assert_eq!(codes(&report), ["E310", "E310"], "{report}");
    assert!(report.contains("`bark`") && report.contains("name") && report.contains("needs more than 16 bits"), "{report}");
}

/// `extend T: Tr` counts members written in any extension of `T`, compares signatures, asks for associated types by
/// name, and for a `@drop` function when the trait registers `hasDrop`.
#[test]
fn conformance_counts_members_anywhere_and_compares_signatures() {
    let src = "V :: struct { x: i32 }
Show :: trait {
    show :: fn(self) -> i32
}
Num :: trait {
    Wide: type
}
Owned :: fn.trait(r: Requires($T)) {
    r.hasDrop()
}
extend V {
    show :: fn(self) -> i32 = self.x
}
extend V: Show { }
W :: struct { x: i32 }
extend W: Show {
    show :: fn(self) -> bool = true
}
extend V: Num { }
extend W: Num {
    Wide :: i32
}
extend V: Owned { }
";
    let (_, _, report) = headers(src);
    assert_eq!(codes(&report), ["E310", "E310", "E310"], "{report}");
    assert!(report.contains("show (another signature)") && report.contains("it has `show :: fn(self) -> bool`"), "{report}");
    assert!(report.contains("`Wide`") && report.contains("a `@drop` function"), "{report}");
}

/// Trait conformance `extend T: Tr { ... }` blocks are strictly constrained to the methods, functions,
/// associated types, associated values, operators, and `@drop` hooks declared by `Tr` (and its supertraits):
/// extra methods, functions, associated types, associated values, variables, operators, duplicates, or kind
/// mismatches are rejected with `E335`, while inherent `extend T { ... }` blocks remain unconstrained.
#[test]
fn trait_extend_rejects_extra_methods_assoc_types_and_values() {
    let valid = r#"
Show :: trait {
    Elem: type
    Rank: usize
    show :: fn(self) -> i32
    describe :: fn(self) -> i32 { return self.show() }
}
Eq :: trait {
    eq :: fn(self, other: Self) -> bool
}
Hash :: trait {
    hash :: fn(self) -> i32
}
Ord :: trait: Eq, Hash {
    less :: fn(self, other: Self) -> bool
}
Marker :: trait {}
Owned :: fn.trait(r: Requires($T)) {
    r.hasDrop()
}

Good :: struct { x: i32 }
extend Good {
    helper :: fn(self) -> i32 = self.x
    ExtraAssoc :: i32
    EXTRA_VAL :: 7
}
extend Good: Show {
    Elem :: i32
    Rank :: 1
    show :: fn(self) -> i32 = self.x
    describe :: fn(self) -> i32 = self.x
}
extend Good: Ord {
    eq :: fn(self, other: Self) -> bool = true
    hash :: fn(self) -> i32 = self.x
    less :: fn(self, other: Self) -> bool = false
}
extend Good: Marker {}

Multi :: struct { x: i32 }
extend Multi: Eq, Hash {
    eq :: fn(self, other: Self) -> bool = true
    hash :: fn(self) -> i32 = self.x
}

OwnedVal :: struct { x: i32 }
extend OwnedVal: Owned {
    @drop free :: fn(move self) {}
}

Box :: struct($T: type) { v: T }
extend Box($T): Show {
    Elem :: T
    Rank :: 1
    show :: fn(self) -> i32 = 1
}
"#;
    let (_, _, report) = headers(valid);
    assert!(report.is_empty(), "valid trait conformances should pass cleanly, got:\n{report}");

    // 1. Extra method, static function, associated type, associated value, vars, operator, and marker member.
    let extras = r#"
Show :: trait {
    Elem: type
    Rank: usize
    show :: fn(self) -> i32
}
Marker :: trait {}

Bad :: struct { x: i32 }
extend Bad: Show {
    Elem :: i32
    Rank :: 1
    show :: fn(self) -> i32 = self.x
    extraMethod :: fn(self) -> i32 = self.x
    extraFn :: fn() -> i32 = 2
    ExtraType :: bool
    EXTRA_VAL :: 99
    extraVar := 10
    typedVar: i32 = 20
    + :: fn.op(a: Bad, b: Bad) -> Bad = a
}
extend Bad: Marker {
    sneaky :: fn(self) -> i32 = self.x
}
"#;
    let (_, _, report) = headers(extras);
    assert_eq!(codes(&report), ["E335"; 8], "expected 8 E335 errors for extra members, got:\n{report}");
    assert!(report.contains("method `extraMethod` is not a member of `Show`"), "{report}");
    assert!(report.contains("function `extraFn` is not a member of `Show`"), "{report}");
    assert!(report.contains("`ExtraType` is not a member of `Show`"), "{report}");
    assert!(report.contains("associated value `EXTRA_VAL` is not a member of `Show`"), "{report}");
    assert!(report.contains("`extraVar`"), "{report}");
    assert!(report.contains("`typedVar`"), "{report}");
    assert!(report.contains("operator `+` is not a member of `Show`"), "{report}");
    assert!(report.contains("method `sneaky` is not a member of `Marker`"), "{report}");

    // 2. Generic extension and multi-trait extension also reject extra members.
    let generic_and_multi = r#"
Show :: trait {
    Elem: type
    show :: fn(self) -> i32
}
Eq :: trait { eq :: fn(self, other: Self) -> bool }
Hash :: trait { hash :: fn(self) -> i32 }

Wrap :: struct($T: type) { v: T }
extend Wrap($T): Show {
    Elem :: T
    show :: fn(self) -> i32 = 1
    helper :: fn(self) -> T = self.v
    BonusType :: T
    BONUS :: 42
}

Pair :: struct { x: i32 }
extend Pair: Eq, Hash {
    eq :: fn(self, other: Self) -> bool = true
    hash :: fn(self) -> i32 = self.x
    extra :: fn(self) -> i32 = self.x
}
"#;
    let (_, _, report) = headers(generic_and_multi);
    assert_eq!(codes(&report), ["E335"; 4], "expected 4 E335 errors on generic/multi trait extends, got:\n{report}");
    assert!(report.contains("`helper` is not a member of `Show`"), "{report}");
    assert!(report.contains("`BonusType` is not a member of `Show`"), "{report}");
    assert!(report.contains("`BONUS` is not a member of `Show`"), "{report}");
    assert!(report.contains("`extra` is not a member of `Eq` or `Hash`"), "{report}");

    // 3. Duplicate overload and kind mismatches inside trait extend blocks.
    let dup_and_kind = r#"
Show :: trait {
    Elem: type
    Rank: usize
    show :: fn(self) -> i32
}
Dup :: struct { x: i32 }
extend Dup: Show {
    Elem :: i32
    Rank :: 1
    show :: fn(self) -> i32 = self.x
    show :: fn(self, y: i32) -> i32 = y
}
WrongKinds :: struct { x: i32 }
extend WrongKinds: Show {
    Elem :: fn(self) -> i32 = self.x
    Rank: usize = 1
    show :: 42
}
"#;
    let (_, _, report) = headers(dup_and_kind);
    let e335_count = report.matches("E335").count();
    assert_eq!(e335_count, 4, "expected 4 E335 errors for duplicate + kind mismatches, got:\n{report}");
    assert!(report.contains("duplicate member `show`"), "{report}");
    assert!(report.contains("cannot implement an associated type or value"), "{report}");
    assert!(report.contains("cannot implement a method or function"), "{report}");
    assert!(report.contains("with `::` (`Rank :: ...`)"), "{report}");
}

fn check_with_core(files_src: &[(&str, &str)]) -> String {
    use dark_lang_frontend::workspace::Workspace;
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let core = fe.add_package("std");
    let app = fe.add_package("app");
    fe.set_workspace(Workspace::core(core));
    fe.add_dir_under(core, "core", std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std/core")))
        .expect("core");
    let mut app_files = Vec::new();
    for &(name, src) in files_src {
        app_files.push(fe.add_file(app, name, src));
    }
    let imp: Vec<_> = app_files.iter().map(|&f| fe.key(UnitId::File(f), FileStage::Imported)).collect();
    fe.run(&imp);
    let bodies: Vec<_> = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .filter(|&e| {
            let ent = fe.session.entities.get(e);
            app_files.contains(&ent.file)
                && matches!(ent.kind, EntityKind::Function(_) | EntityKind::Struct | EntityKind::Enum | EntityKind::Union)
        })
        .map(|e| {
            let stage = if matches!(fe.session.entities.get(e).kind, EntityKind::Function(_)) {
                EntityStage::Body
            } else {
                EntityStage::Header
            };
            fe.key(UnitId::Entity(e), stage)
        })
        .collect();
    fe.run(&bodies);
    consumer.take()
}

#[test]
fn keypaths_typecheck_coercions_visibility_and_packed_guard() {

    // 1. Valid KeyPath, MemberPath, CasePath, inferred root, Swift SE-0249 fix (literal AND variable), and packed direct index
    let ok_src = "\
use std.core.base
use std.core.option.{ Option }
use std.core.keypath.{ KeyPath, MemberPath, CasePath, offsetOf }

Addr  :: struct { zip: i32 }
User  :: struct { name: i32, addr: Addr }
Color :: enum { red, green }
Writer :: trait {
    write :: fn(inout self, n: i32)
}
@repr(packed)
Flags :: struct { a: UInt(3), b: UInt(5) }

extend User {
    score :: fn(self) -> i32 = self.name
}

apply :: fn(u: User, f: fn(User) -> i32) -> i32 = f(u)
takeMember :: fn(m: MemberPath(Writer, fn(Writer, i32) -> ())) {}
takeCase :: fn(c: CasePath(Option(i32), i32)) {}

ok :: fn(inout u: User, f: Flags) -> i32 {
    kp1: KeyPath(User, i32) = \\User.name
    kp2: KeyPath(User, i32) = \\.name
    kp3 := \\User.addr.zip
    id: KeyPath(User, User) = \\.self
    u[kp1];
    u[kp2];
    u[kp3];
    u[\\.addr.zip];
    u[kp1] = 7
    u[\\.addr.zip] = 99
    // Both literal AND variable KeyPaths coerce to `fn(User) -> i32` (fixes Swift SE-0249 quirk)
    apply(u, \\.name);
    apply(u, \\User.name);
    apply(u, kp1);
    // Trait MemberPath and concrete MemberPath
    takeMember(\\.write)
    mw := \\Writer.write
    ms := \\User.score
    // Enum CasePaths (with & without payload)
    takeCase(\\.some)
    cs := \\Option(i32).some
    cr := \\Color.red
    // Tuple KeyPath
    t := (10, 20)
    tkp := \\(isize, isize).1
    t[tkp];
    // Direct static index into `@repr(packed)` is allowed
    f[\\Flags.b];
    offsetOf(\\User.addr.zip);
    return u[kp1]
}
";
    let report = check_with_core(&[("main.dk", ok_src)]);
    assert!(report.is_empty(), "{report}");

    // 2. `@private(file)` field cannot be referenced by a KeyPath from another file in the same package
    let priv_def = "\
use std.core.base
Secret :: struct {
    @private(file)
    token: i32,
    pubVal: i32,
}
";
    let priv_use = "\
use std.core.base
use std.core.keypath.{ KeyPath }
use .secret.{ Secret }
bad :: fn() {
    kp := \\Secret.token
}
";
    let report = check_with_core(&[("secret.dk", priv_def), ("main.dk", priv_use)]);
    assert!(report.contains("@private"), "{report}");

    // 3. Runtime byte-offset KeyPath into `@repr(packed)` struct is rejected clearly
    let packed_bad = "\
use std.core.base
use std.core.keypath.{ KeyPath }
@repr(packed)
Flags :: struct { a: UInt(3), b: UInt(5) }
bad :: fn() {
    kp := \\Flags.b
}
";
    let report = check_with_core(&[("main.dk", packed_bad)]);
    assert!(report.contains("@repr(packed)"), "{report}");
}

#[test]
fn wildcard_discard_assignments_declarations_and_params() {
    let ok = "\
_ :: 1
_ :: 2
_ := 3
_ := 4

ignoreParams :: fn(_: i32, _: i32) -> i32 {
    _ = 3
    _ = 4
    _ := 5
    _: i32 = 6
    _ :: 7
    _ :: 8
    return 42
}
";
    let (_, _, report) = checked(ok);
    assert!(report.is_empty(), "{report}");

    // `_` must never enter scope as a readable variable
    let bad = "\
f :: fn() -> i32 {
    _ := 4
    return _
}
";
    let (_, _, report) = checked(bad);
    assert!(!report.is_empty(), "reading `_` must be an error");
}

#[test]
fn dyn_object_safety_satisfaction_and_mutability_checks() {
    // 1. Unsatisfied trait coercion error
    let unsat = "\
use std.core.base
use std.core.dyn.{ Dyn }

Shape :: trait { area :: fn(self) -> i32 }
NotAShape :: struct { x: i32 }
measure :: fn(s: Dyn(Shape)) -> i32 = s.area()
bad :: fn() -> i32 = measure(NotAShape.{ x = 1 })
";
    let report = check_with_core(&[("main.dk", unsat)]);
    assert!(report.contains("does not satisfy"), "{report}");

    // 2. Object-safety: method returning `Self`
    let self_ret = "\
use std.core.base
use std.core.dyn.{ Dyn }

Cloneable :: trait { clone :: fn(self) -> Self }
Boxed :: struct { v: i32 }
extend Boxed: Cloneable { clone :: fn(self) -> Boxed = self }
useIt :: fn(c: Dyn(Cloneable)) -> i32 = 0
bad :: fn() -> i32 = useIt(Boxed.{ v = 1 })
";
    let report = check_with_core(&[("main.dk", self_ret)]);
    assert!(report.contains("object-safe"), "{report}");

    // 3. Object-safety: static method (no `self`)
    let static_m = "\
use std.core.base
use std.core.dyn.{ Dyn }

Factory :: trait { make :: fn() -> i32 }
Item :: struct { v: i32 }
extend Item: Factory { make :: fn() -> i32 = 1 }
useIt :: fn(f: Dyn(Factory)) -> i32 = 0
bad :: fn() -> i32 = useIt(Item.{ v = 1 })
";
    let report = check_with_core(&[("main.dk", static_m)]);
    assert!(report.contains("object-safe"), "{report}");

    // 4. Calling `inout self` trait method on immutable `in Dyn(Counter)` is rejected
    let immut_mut = "\
use std.core.base
use std.core.dyn.{ Dyn }

Counter :: trait {
    add :: fn(inout self, n: i32)
}
bad :: fn(c: Dyn(Counter)) {
    c.add(1)
}
";
    let report = check_with_core(&[("main.dk", immut_mut)]);
    assert!(report.contains("inout"), "{report}");

    // 5. `r.asDyn(WrongTrait)` assigned to `Dyn(Shape)` reports trait mismatch
    let mismatch_tr = "\
use std.core.base
use std.core.dyn.{ Dyn }

Shape :: trait { area :: fn(self) -> i32 }
Other :: trait { ping :: fn(self) -> i32 }
Rect :: struct { w: i32 }
extend Rect: Shape { area :: fn(self) -> i32 = self.w }
extend Rect: Other { ping :: fn(self) -> i32 = self.w }
bad :: fn() {
    r := Rect.{ w = 3 }
    d: Dyn(Shape) = r.asDyn(Other)
    _ = d
}
";
    let report = check_with_core(&[("main.dk", mismatch_tr)]);
    assert!(report.contains("expects trait"), "{report}");

    // 6. Unresolvable `_` placeholder (e.g. `o: Option(_) = .none` or `x: Option(_)`) reports a clear error
    let unres_opt = "\
use std.core.base
use std.core.option.{ Option }
bad :: fn() {
    o: Option(_) = .none
    _ = o
}
";
    let report = check_with_core(&[("main.dk", unres_opt)]);
    assert!(!report.is_empty(), "unresolvable `Option(_) = .none` must fail");

    // 7. `Ptr(T).asDyn(Tr)` outside `unsafe` requires an `unsafe` block
    let ptr_safe = "\
use std.core.base
use std.core.dyn.{ Dyn }
use std.core.ptr.{ Ptr }

Shape :: trait { area :: fn(self) -> i32 }
Rect :: struct { w: i32 }
extend Rect: Shape { area :: fn(self) -> i32 = self.w }
bad :: fn(p: Ptr(Rect)) {
    d := p.asDyn(Shape)
    _ = d
}
";
    let report = check_with_core(&[("main.dk", ptr_safe)]);
    assert!(report.contains("unsafe"), "expected NeedsUnsafe for Ptr.asDyn outside unsafe:\n{report}");

    // 8. Implicit `Ptr(T)` -> `Dyn(Tr)` is rejected with a clear hint to use `unsafe { ptr.asDyn(Tr) }`
    let ptr_implicit = "\
use std.core.base
use std.core.dyn.{ Dyn }
use std.core.ptr.{ Ptr }

Shape :: trait { area :: fn(self) -> i32 }
Rect :: struct { w: i32 }
extend Rect: Shape { area :: fn(self) -> i32 = self.w }
bad :: fn(p: Ptr(Rect)) {
    unsafe {
        d: Dyn(Shape) = p
        _ = d
    }
}
";
    let report = check_with_core(&[("main.dk", ptr_implicit)]);
    assert!(
        report.contains("raw pointer") && report.contains("asDyn(Shape)"),
        "expected raw-pointer hint for implicit Ptr -> Dyn:\n{report}"
    );
}

#[test]
fn fast_local_bidirectional_inference_and_statement_wall() {
    // 1. Left-to-right closure parameter & return synthesis (free generic calls & chained method pipelines)
    let ok_closures = "\
use std.core.base
use std.core.ops
use std.core.option.{ Option }

apply :: fn(a: $T, f: fn(T) -> $R) -> R = f(a)

extend Option($T) {
    map :: fn(self, f: fn(T) -> $U) -> Option(U) = match self {
        .some(v) => .some(f(v)),
        .none => .none,
    }
    fold :: fn(self, init: $Acc, f: fn(Acc, T) -> Acc) -> Acc = match self {
        .some(v) => f(init, v),
        .none => init,
    }
}

test :: fn() -> i64 {
    r1: i64 = apply(10i64, { |x| x + 1 })
    r2: isize = apply(5, { |x| x * 2 })
    opt := Option(i64).some(20)
    mapped: Option(i64) = opt.map({ |x| x + 1 }).map({ |y| y * 2 })
    folded: i64 = mapped.fold(0i64, { |acc, x| acc + x })
    _ = r2
    return r1 + folded
}
";
    let report = check_with_core(&[("main.dk", ok_closures)]);
    assert!(report.is_empty(), "{report}");

    // 2. Hard Statement-Boundary Wall: NO backward cross-statement flow (`b := Box.empty(); b.put(3)` MUST fail at line 1)
    let wall_static = "\
use std.core.base
use std.core.option.{ Option }

Box :: struct($T: type) { val: Option(T) }
extend Box($T) {
    empty :: fn() -> Self = .{ val = .none }
    put :: fn(inout self, v: T) { self.val = .some(v) }
}

bad :: fn() {
    b := Box.empty()
    b.put(3)
}
";
    let report = check_with_core(&[("main.dk", wall_static)]);
    assert!(report.contains("E278") && report.contains("Box.empty"), "{report}");

    // 3. Hard Statement-Boundary Wall on return-only generic free function (`o := makeNone()`)
    let wall_fn = "\
use std.core.base
use std.core.option.{ Option }

makeNone :: fn() -> Option($T) = .none

bad :: fn() {
    o := makeNone()
    _ = o
}
";
    let report = check_with_core(&[("main.dk", wall_fn)]);
    assert!(report.contains("E278") && report.contains("makeNone"), "{report}");

    // 4. Exact range errors on deferred operators AND ordinary generic functions (`x: u8 = 300 + 1`, `y: u8 = add(300, 1)`)
    let range_err = "\
use std.core.base
use std.core.ops

add :: fn(a: $T, b: T) -> T = a + b

bad :: fn() {
    x: u8 = 300 + 1
    y: u8 = add(300, 1)
    _ = x
    _ = y
}
";
    let report = check_with_core(&[("main.dk", range_err)]);
    assert!(report.matches("E273").count() == 2 && report.contains("300") && report.contains("u8"), "{report}");

    // 5. Type errors on deferred expressions report `NoOverload` (`1 + true`) and `Mismatch` (`b: bool = 1 + 2`), never vague
    // `NeedsType`; `1 + 1.5` is an `f64` (a whole number fits a float)
    let bad_ops = "\
use std.core.base
use std.core.ops

bad :: fn() {
    z := 1 + true
    b: bool = 1 + 2
    f := 1 + 1.5
    _ = z
    _ = b
    _ = f
}
";
    let report = check_with_core(&[("main.dk", bad_ops)]);
    assert!(
        report.contains("E276") && report.contains("E270") && report.contains("expected bool, found isize") && !report.contains("E278"),
        "{report}"
    );

    // 6. Custom generic operator overloads on user containers + stdlib non-basic operators propagate expected types uniformly!
    let custom_op = "\
use std.core.base
use std.core.ops

Box :: struct($T: type) { val: T }
extend Box($T) {
    of :: fn(v: T) -> Self = .{ val = v }
}
+ :: fn.op(a: Box($T), b: Box(T)) -> Box(T) = .{ val = a.val + b.val }

test :: fn() -> i64 {
    b1: Box(i64) = Box.of(10) + Box.of(20)
    b2: Box(u8) = Box.of(10) + Box.of(20)
    w: u8 = 250 +% 10
    s: u8 = 250 +| 20
    sh: i64 = 1 << 4
    _ = b2
    _ = w
    _ = s
    return b1.val + sh
}
";
    let report = check_with_core(&[("main.dk", custom_op)]);
    assert!(report.is_empty(), "{report}");
}

#[test]
fn pinned_marker_enforces_no_move_no_copy_and_transitive_pinning() {
    // 1. Valid usage: in-place construction, passing by `in` / `inout`, projections, borrowed `in` fields, and `Ptr(Pinned)`
    let ok = "\
use std.core.base
use std.core.slice.{ Slice }
use std.core.dyn.{ Dyn }
use std.core.fmt.{ Writer }
use std.core.ptr.{ Ptr }

@repr(transparent)
RelPtr :: struct($T: type): ~Move {
    @private(file) off: i32,
}
extend RelPtr($T) {
    @unsafe fromOffset :: fn(off: i32) -> Self = .{ off = off }
    offset :: fn(self) -> i32 = self.off
}

RelSlice :: struct($T: type): ~Move {
    @private(file) off: i32,
    @private(file) len: u32,
}

Outer :: struct {
    tag: i64,
    rel: RelPtr(i32),
}

BorrowedHolder :: struct {
    rs: in RelSlice(u8),
}

// Custom movable sink conforming to `std.core.fmt.Writer` (no `Pinned`, no `unsafe` downcast!)
BufSink :: struct {
    count: usize,
}
extend BufSink: Writer {
    write :: fn(inout self, bytes: Slice(u8)) {
        self.count = self.count + bytes.len()
    }
}

makeRel :: fn(off: i32) -> RelPtr(i32) = unsafe { RelPtr(i32).fromOffset(off) }
readRel :: fn(r: in RelPtr(i32)) -> i32 = r.offset()
readOuter :: fn(o: Outer) -> i32 = readRel(o.rel)
projectRel :: fn(r: in RelPtr(i32)) -> in RelPtr(i32) = r
writeViaDyn :: fn(w: inout Dyn(Writer), bytes: Slice(u8)) {
    w.write(bytes)
}
copyPtr :: fn(p: Ptr(RelPtr(i32))) -> Ptr(RelPtr(i32)) {
    q := p
    return q
}

test :: fn(rs: in RelSlice(u8), bytes: Slice(u8)) -> i32 {
    r := unsafe { RelPtr(i32).fromOffset(12) }
    o := Outer.{ tag = 1, rel = unsafe { RelPtr(i32).fromOffset(34) } }
    bh := BorrowedHolder.{ rs = rs }
    sink := BufSink.{ count = 0 }
    writeViaDyn(&sink, bytes)
    _ = bh
    _ = makeRel(5)
    _ = projectRel(r)
    return readRel(r) + readOuter(o)
}
";
    let report = check_with_core(&[("main.dk", ok)]);
    assert!(report.is_empty(), "{report}");

    // 2. Moving/copying existing `~Move` places (direct or transitive) is rejected with E322
    let bad_moves = "\
use std.core.base

@repr(transparent)
RelPtr :: struct($T: type): ~Move {
    @private(file) off: i32,
}
extend RelPtr($T) {
    @unsafe fromOffset :: fn(off: i32) -> Self = .{ off = off }
}

Outer :: struct {
    rel: RelPtr(i32),
}

takeMove :: fn(x: move RelPtr(i32)) { _ = x }
badReturn :: fn(r: in RelPtr(i32)) -> RelPtr(i32) = r

bad :: fn() {
    r := unsafe { RelPtr(i32).fromOffset(4) }
    r2 := r
    o := Outer.{ rel = r }
    t := (r, 1)
    a := [r]
    takeMove(r)
    _ = r2
    _ = o
    _ = t
    _ = a
}
";
    let report = check_with_core(&[("main.dk", bad_moves)]);
    assert!(
        report.matches("E322").count() == 6,
        "expected 6 E322 pinned-move errors, got:\n{report}"
    );

    // 3. `: Copy` on a type marked or containing `~Move` (directly or transitively) is rejected with E323
    let bad_copy = "\
use std.core.base

@repr(transparent)
RelPtr :: struct($T: type): ~Move {
    off: i32,
}

RelSlice :: struct($T: type): ~Move {
    off: i32,
    len: u32,
}

DirectClause :: struct: Copy, ~Move {
    x: i32,
}

Transitive :: struct: Copy {
    r: RelPtr(i32),
}

EnumPinned :: enum: Copy {
    none,
    some(RelSlice(u8)),
}

EnumDirect :: enum: Copy, ~Move {
    a,
    b,
}
";
    let report = check_with_core(&[("main.dk", bad_copy)]);
    assert!(
        report.matches("E323").count() == 4,
        "expected 4 E323 Copy+~Move conflict errors, got:\n{report}"
    );

    // 4. `Move` is a structural trait queryable via `where Move(T)` / `where !Move(T)`
    let trait_bounds = "\
use std.core.base
use std.core.marker.{ Move }

PinNode :: struct: ~Move { id: i64 }
Plain :: struct { id: i64 }

onlyUnmovable :: fn($T: type, x: in T) where !Move(T) { _ = x }
onlyMovable :: fn($T: type, x: in T) where Move(T) { _ = x }

ok :: fn(p: in PinNode, u: in Plain) {
    onlyUnmovable(PinNode, p)
    onlyMovable(Plain, u)
}
bad1 :: fn(u: in Plain) { onlyUnmovable(Plain, u) }
bad2 :: fn(p: in PinNode) { onlyMovable(PinNode, p) }
";
    let report = check_with_core(&[("main.dk", trait_bounds)]);
    assert!(
        report.matches("E276").count() == 2,
        "expected 2 E276 trait-bound failures for Move(T) / !Move(T), got:\n{report}"
    );
}

#[test]
fn call_site_mode_markers_interchangeable_and_relaxed_forwarding() {
    // 1. Valid: `&x` and `inout x` interchangeably for `inout` places, `&x` and `out x` for `out` places,
    //    bare `x`, `in x`, and `&x` (including rvalue temporaries like `&4`) for `in`/default,
    //    bare `x` and `move x` (including temporaries like `move 4`) for `move`,
    //    implicit method receiver, and Rust-like relaxed forwarding for `inout` params, `inout self`,
    //    `-> inout T` projections, and `p.*`.
    let ok = "
Boxed :: struct { v: i32 }
bump :: fn(x: inout i32, delta: in i32) { x = x + delta }
initOut :: fn(dst: out i32, v: i32) { dst = v }
takeMove :: fn(v: move i32) -> i32 = v
readDefault :: fn(v: i32) -> i32 = v
projectMut :: fn(b: inout Boxed) -> inout i32 = b.v

extend Boxed {
    add :: fn(inout self, d: i32) {
        // Relaxed forwarding of field rooted in `inout self` (no `&` required)
        bump(self.v, d)
        // Explicit `&` and `inout` also remain accepted
        bump(&self.v, in d)
        bump(inout self.v, &d)
    }
}

forwardInout :: fn(x: inout i32, b: inout Boxed, o: out i32) {
    // Relaxed forwarding: `x` is already `inout`, `o` is already `out`, `projectMut(b)` returns `-> inout i32`
    bump(x, &1)
    bump(projectMut(b), 2)
    initOut(o, &3)
}

caller :: fn() -> i32 {
    a := 10
    b := Boxed.{ v = 5 }
    c: i32 = 0
    bump(&a, 1)
    bump(inout a, in 2)
    bump(&a, &3)
    initOut(&c, 7)
    initOut(out c, &8)
    b.add(&3)
    forwardInout(&a, inout b, out c)
    return takeMove(move a) + takeMove(move 4) + takeMove(4) + readDefault(&5) + b.v + c
}
";
    let (_, _, report) = checked(ok);
    assert!(report.is_empty(), "expected clean check, got:\n{report}");

    // 2. Invalid: missing marker on local `inout`/`out`, `&rvalue` on `inout`/`out`,
    //    wrong mode marker (`inout`/`out` on `in`, `&`/`inout`/`in` on `move`, `out` on `inout`, `inout` on `out`),
    //    and standalone `&x`/`&4`/`inout x`.
    let bad = "
bump :: fn(x: inout i32, delta: in i32) { x = x + delta }
initOut :: fn(dst: out i32, v: i32) { dst = v }
takeMove :: fn(v: move i32) -> i32 = v

badCalls :: fn() {
    a := 10
    d := 1
    // Missing `&` / `inout` on local variable
    bump(a, d)
    // `&` rvalue temporary is NOT allowed on `inout` parameter
    bump(&4, d)
    // `inout` not allowed on read-only `in` parameter
    bump(&a, inout d)
    // `out` not allowed on `inout` parameter
    bump(out a, d)
    // Missing `&` / `out` on local variable
    initOut(a, d)
    // `&` rvalue temporary is NOT allowed on `out` parameter
    initOut(&4, d)
    // `inout` not allowed on `out` parameter
    initOut(inout a, d)
    // `&` / `inout` / `in` not allowed on `move` parameter
    _ = takeMove(&4)
    _ = takeMove(inout a)
    _ = takeMove(in a)
    // `&x`, `&4`, and `inout x` are call-site markers, never standalone values
    y := &a
    w := &4
    z := inout a
    _ = y
    _ = w
    _ = z
}
";
    let (_, _, report) = checked(bad);
    assert_eq!(
        codes(&report),
        ["E324", "E281", "E324", "E324", "E324", "E281", "E324", "E324", "E324", "E324", "E324", "E324", "E324"],
        "{report}"
    );
    assert!(report.contains("Ptr.of(x)"), "standalone &x should hint Ptr.of(x):\n{report}");
    assert!(
        report.contains("temporary binding (`&value`) is only allowed for `in` parameters"),
        "expected temporary-binding note on `&4` for inout/out:\n{report}"
    );
    assert!(
        report.contains("parameter requires a mutable place because it is `inout`")
            && report.contains("parameter requires a mutable place because it is `out`"),
        "expected callee parameter declaration labels on `&4` errors:\n{report}"
    );
    assert!(
        report.contains("replace `out` with `&`")
            && report.contains("remove `inout`")
            && report.contains("replace `&` with `move`")
            && report.contains("replace `inout` with `move`")
            && report.contains("take a pointer with `Ptr.of(a)`")
            && report.contains("remove `&`"),
        "expected rich mode fix-its in diagnostic output:\n{report}"
    );
}

#[test]
fn shorthand_closures_inline_fn_and_return_semantics() {
    // 1. Valid: Swift/Kotlin `$0`/`$1` shorthand, trailing closures, generic left-to-right inference,
    //    0-arg shorthand closures vs eager blocks, `move { ... }`, and inline anonymous `fn(...)`.
    let ok = "
Point :: struct { x: i32, y: i32 }
Box :: struct($T: type) { val: T }
extend Box($T) {
    map :: fn(self, f: fn(T) -> $U) -> Box(U) = .{ val = f(self.val) }
}

apply :: fn(a: $T, f: fn(T) -> $R) -> R = f(a)
apply2 :: fn(a: i32, b: i32, f: fn(i32, i32) -> bool) -> bool = f(a, b)
spawn :: fn(f: fn()) { f() }
run :: fn(f: fn() -> $R) -> R = f()
work :: fn() {}
takeI32 :: fn(x: i32) -> i32 = x

okCases :: fn(n: i32, flag: bool) -> i32 {
    // Positional shorthand `$0` / `$1`, direct and trailing
    a := apply(10, { $0 + 1 })
    b := apply(10) { $0 + n }
    c := apply2(3, 4) { $0 == $1 }
    // Generic left-to-right chaining with `$0`
    bx := Box(i32).{ val = 20 }
    mapped := bx.map { $0 + 1 }.map { $0 == 21 }
    // Nested `if` inside shorthand closure + nested shorthand closure
    d := apply(5) {
        if $0 == 0 {
            0
        } else {
            $0 + 1
        }
    }
    e := apply(5) { apply($0) { $0 + 2 } }
    // 0-arg shorthand closures (with early `return` targeting the closure, not `okCases`)
    spawn { work() }
    spawn {
        if flag {
            return
        }
        work()
    }
    f0: fn() -> u8 = { 42 }
    r0 := run { 7 }
    // Eager block expressions still evaluate immediately when not expecting `fn()`
    eager := {
        tmp := 1
        tmp + 2
    }
    eagerU8: u8 = {
        tmp := 1
        _ = tmp
        42
    }
    eagerCall := takeI32({
        tmp := 3
        tmp + 4
    })
    // `move` closures (with `$0`, with `|...|`, and 0-arg standalone / expected)
    m1 := apply(10, move { $0 + n })
    m2 := apply(10, move { |x| x + n })
    spawn(move { work() })
    m0 := move { 9 }
    // Inline anonymous `fn(...)` expressions (single-expr and multi-statement block)
    pbox := Box(Point).{ val = .{ x = 3, y = 4 } }
    px := pbox.map(fn(p) = p.x)
    fn1 := fn(x: i32) -> i32 = x + 1
    fn2 := fn(x: i32) = x + 2
    fn3 := fn(x: i32) -> i32 {
        return x + 3
    }
    fn4 := fn(x: i32) {
        return x + 4
    }
    fn5: fn(i32) -> i32 = fn(x) {
        return x + 5
    }
    fn6 := apply(10, fn(x) = x + 6)
    // Early `return` inside explicit `{ |...| ... }` closure
    cl := { |x: i32|
        if x == 0 {
            return 1
        }
        x + 2
    }
    _ = c
    _ = mapped
    _ = f0
    _ = eagerU8
    _ = m0
    _ = px
    return a + b + d + e + r0 + eager + eagerCall + m1 + m2 + fn1(1) + fn2(1) + fn3(1) + fn4(1) + fn5(1) + fn6 + cl(1)
}
";
    let (fe, f, report) = checked(ok);
    assert!(report.is_empty(), "expected clean check, got:\n{report}");
    // Note: post-order `K::Var` list includes inner `tmp` bindings inside eager blocks.
    assert_eq!(local_type(&fe, f, 0), "i32");          // a
    assert_eq!(local_type(&fe, f, 2), "bool");         // c
    assert_eq!(local_type(&fe, f, 4), "Box(bool)");    // mapped
    assert_eq!(local_type(&fe, f, 7), "fn() -> u8");   // f0
    assert_eq!(local_type(&fe, f, 8), "i32");          // r0
    assert_eq!(local_type(&fe, f, 10), "i32");         // eager
    assert_eq!(local_type(&fe, f, 12), "u8");          // eagerU8
    assert_eq!(local_type(&fe, f, 14), "i32");         // eagerCall
    assert_eq!(local_type(&fe, f, 17), "fn() -> i32"); // m0
    assert_eq!(local_type(&fe, f, 19), "Box(i32)");    // px
    assert_eq!(local_type(&fe, f, 20), "fn(i32) -> i32"); // fn1
    assert_eq!(local_type(&fe, f, 21), "fn(i32) -> i32"); // fn2
    assert_eq!(local_type(&fe, f, 22), "fn(i32) -> i32"); // fn3
    assert_eq!(local_type(&fe, f, 23), "fn(i32) -> i32"); // fn4
    assert_eq!(local_type(&fe, f, 24), "fn(i32) -> i32"); // fn5
    assert_eq!(local_type(&fe, f, 25), "i32");            // fn6
    assert_eq!(local_type(&fe, f, 26), "fn(i32) -> i32"); // cl

    // 2. Errors: Option 4A missing `return` in `fn(...) { ... }`, misplaced `$0` (`E325`),
    //    arity mismatch on `$1`, unconstrained closures (`E287`), and no implicit expected parameter names (`E259`).
    let bad = "
apply1 :: fn(a: i32, f: fn(i32) -> i32) -> i32 = f(a)
takeNamed :: fn(f: fn(size: i32) -> i32) -> i32 = f(1)

badCases :: fn() {
    // Option 4A: multi-statement `fn` block with non-unit return type must use explicit `return`
    noRet := fn(x: i32) -> i32 {
        x + 1
    }
    // `$0` outside any shorthand closure
    outside := $0
    // `$0` inside explicit `{ |x| ... }` closure
    inExplicit := apply1(1, { |x| $0 + x })
    // `$0` inside inline `fn(...)`
    inFn := fn(x: i32) -> i32 = $0
    // Out-of-range `$1` on a 1-parameter expected function type
    tooMany := apply1(1, { $0 + $1 })
    // Unconstrained shorthand closure and inline fn
    untypedPos := { $0 + 1 }
    untypedFn := fn(x) = x + 1
    // No implicit parameter-name capture from expected `fn(size: i32) -> i32`
    noImplicit := takeNamed({ size + 1 })
    _ = noRet
    _ = outside
    _ = inExplicit
    _ = inFn
    _ = tooMany
    _ = untypedPos
    _ = untypedFn
    _ = noImplicit
}
";
    let (_, _, report) = checked(bad);
    assert_eq!(
        codes(&report),
        ["E270", "E325", "E325", "E325", "E270", "E287", "E287", "E270", "E259"],
        "{report}"
    );
    assert!(
        report.contains("multi-statement `fn` blocks require an explicit `return`"),
        "expected Option 4A hint:\n{report}"
    );
    assert!(
        report.contains("`$0` can only be used inside a shorthand `{ ... }` closure"),
        "expected `$0` outside hint:\n{report}"
    );
    assert!(
        report.contains("`$0` cannot be used inside a closure with an explicit parameter"),
        "expected `$0` explicit hint:\n{report}"
    );
    assert!(
        report.contains("a closure of at least 2 parameter(s)"),
        "expected arity mismatch for `$1`:\n{report}"
    );
}

#[test]
fn arbitrary_width_int_types_resolve_and_check_ranges() {
    // Define `i<X>`, `u<X>`, `i<X>x<L>`, and a custom value resolver right in Dark via `fn.ident`!
    let prelude = r#"
builtin :: use @compiler(builtin)
Signedness :: enum {
    @compiler(Integer.signed) signed,
    @compiler(Integer.unsigned) unsigned,
}
usize :: builtin.index.make(.unsigned)
SInt :: fn($N: usize, $Lanes: usize = 1) -> type = builtin.integer.make(N, Lanes, .signed)
UInt :: fn($N: usize, $Lanes: usize = 1) -> type = builtin.integer.make(N, Lanes, .unsigned)
signedInt :: fn.ident("i", $bits: usize) -> type where bits >= 1 && bits <= 65535 = SInt(bits)
unsignedInt :: fn.ident("u", $bits: usize) -> type where bits >= 1 && bits <= 65535 = UInt(bits)
signedVec :: fn.ident("i", $bits: usize, "x", $lanes: usize) -> type where bits >= 1 && bits <= 65535 && lanes >= 1 = SInt(bits, lanes)
constTen :: fn.ident("TEN_", $k: usize) -> usize where k >= 1 = k * 10
"#;
    let ok = format!(
        "{prelude}\n{}",
        r#"
Pair :: struct {
    flags: u3,
    wide: i1024,
}

takeWide :: fn(a: u3, b: i1024) -> u3 = a
takeVec :: fn(v: i24x4) -> i24x4 = v

f :: fn() -> i32 {
    a: u3 = 1
    b := 7u3
    b2 := 5_u3
    b3 := 0b101_u3
    c: i3 = -4
    c2 := -4i3
    c3 := -4_i3
    d: i3 = 3
    e: u1 = 1
    g: i1 = -1
    g2 := -1i1
    minI8 := -128i8
    hexU8 := 0xff_u8
    h: i24 = 8388607
    maxU128: u128 = 340282366920938463463374607431768211455
    big: i1024 = 1
    huge := 0x1_0000_0000_0000_0000_0000_0000_0000_0000i1024
    huge2 := 0x1_0000_0000_0000_0000_0000_0000_0000_0000_i1024
    negHuge := -0x1_0000_0000_0000_0000_0000_0000_0000_0000i1024
    forty: usize = TEN_4
    p := Pair.{ flags = a, wide = huge }
    _ = takeWide(p.flags, p.wide)
    _ = (b, b2, b3, c, c2, c3, d, e, g, g2, minI8, hexU8, h, maxU128, big, huge2, negHuge, forty)
    // Local variables shadow `fn.ident` resolvers cleanly.
    i1: i32 = 5
    u3: i32 = 9
    _ = u3
    return i1
}
"#
    );
    let (_, _, report) = checked(&ok);
    assert!(report.is_empty(), "expected fn.ident arbitrary-width integer types to check cleanly, got:\n{report}");

    let bad = format!(
        "{prelude}\n{}",
        r#"
badRanges :: fn() {
    a: u3 = 8
    b: u3 = -1
    c: i3 = 4
    d: i3 = -5
    e: i1 = 1
    f: u128 = 0x1_0000_0000_0000_0000_0000_0000_0000_0000
    g: u256 = -0x1_0000_0000_0000_0000_0000_0000_0000_0000
    s1 := 8u3
    s2 := -5i3
    s3 := -1_u3
    s4 := 128i8
    _ = (a, b, c, d, e, f, g, s1, s2, s3, s4)
}
badNames :: fn(x: i0, y: u0, z: i08, w: i65536) {
    _ = (x, y, z, w)
}
"#
    );
    let (_, _, report) = checked(&bad);
    assert!(report.contains("`u3` holds 0 to 7"), "{report}");
    assert!(report.contains("`i3` holds -4 to 3"), "{report}");
    assert!(report.contains("`i1` holds -1 to 0"), "{report}");
    assert!(report.contains("`i8` holds -128 to 127"), "{report}");
    assert!(report.contains("`u128` holds 0 to 340282366920938463463374607431768211455"), "{report}");
    assert!(report.contains("`u256` holds 0 to 2^256 - 1"), "{report}");
    assert_eq!(report.matches("E259").count(), 4, "expected 4 E259 errors for i0/u0/i08/i65536:\n{report}");
}

#[test]
fn default_int_type_widens_and_dispatches_signed_and_unsigned() {
    let src = r#"
use std.core.base
use std.core.ops

expectType :: fn($Expected: type, x: Expected) -> Expected = x
takesUnsigned :: fn(x: some Unsigned) -> x.Type = x
takesSigned :: fn(x: some Signed) -> x.Type = x

checkDefaults :: fn(flag: bool) -> bool {
    a := 1
    b := -42
    min64 := -9223372036854775808
    wide128 := 0x8000_0000_0000_0000
    huge130 := 0x1_0000_0000_0000_0000_0000_0000_0000_0000

    _ = expectType(isize, a)
    _ = expectType(isize, b)
    _ = expectType(isize, min64)
    _ = expectType(i128, wide128)
    _ = expectType(i130, huge130)

    arr := [1, 0x8000_0000_0000_0000]
    _ = expectType([2]i128, arr)

    br := if flag { 1 } else { 0x8000_0000_0000_0000 }
    _ = expectType(i128, br)

    expr := 1 + 0x8000_0000_0000_0000
    _ = expectType(i128, expr)

    u := takesUnsigned(42)
    _ = expectType(usize, u)
    uBig := takesUnsigned(0x1_0000_0000_0000_0000)
    _ = expectType(u128, uBig)

    s := takesSigned(42)
    _ = expectType(isize, s)

    #if defaultIntType(8, true) != isize { return bad_isize() }
    #if defaultIntType(8, false) != usize { return bad_usize() }
    #if defaultIntType(65, true) != i128 { return bad_i128() }
    #if defaultIntType(65, false) != u128 { return bad_u128() }
    #if defaultIntType(130, true) != i130 { return bad_i130() }
    #if defaultIntType(130, false) != u130 { return bad_u130() }

    return 3 < 4
}
"#;
    let report = check_with_core(&[("main.dk", src)]);
    assert!(report.is_empty(), "expected defaultIntType test to check cleanly, got:\n{report}");
}

#[test]
fn enum_inference_in_closures_generics_comptime_and_errors() {
    let ok_src = r#"
use std.core.base
use std.core.option.{ Option }

E :: enum { a, b };
P :: enum { a, b(i32), c(E) };
G :: enum($T: type) { none, some(T) };

t1 :: fn() -> E { return .a };
t2 :: fn() -> E = .a;
p1 :: fn() -> P { return .b(42) };
p2 :: fn() -> P = .b(42);
p3 :: fn() -> P { return .c(.a) };
g1 :: fn($T: type) -> G(T) { return .none };
g2 :: fn($T: type, $x: T) -> G(T) { return .some(x) };
ctLocal :: fn() -> E {
    x: E = .a;
    x = .b;
    return x;
};
ctLocalP :: fn() -> P {
    x: P = .b(9);
    x = .c(.a);
    return x;
};
ctMatch :: fn(n: i32) -> P = match n { 0 => .a, _ => .b(n) };

C1 :: t1();
C2 :: t2();
C3 :: p1();
C4 :: p2();
C5 :: p3();
C6 :: g1(i32);
C7 :: g2(i32, 42);
C8 :: ctLocal();
C9 :: ctLocalP();
C10 :: ctMatch(5);
EQ1 :: if p1() == .b(42) { 1 } else { 0 };
EQ2 :: if .b(42) == p1() { 1 } else { 0 };

applyE :: fn(f: fn() -> E) -> E = f()
applyP :: fn(f: fn() -> P) -> P = f()
applyBoolE :: fn(f: fn(bool) -> E) -> E = f(true)
id :: fn(x: $T) -> T = x
takeOpt :: fn(x: Option($T)) -> i32 = 1

useAll :: fn() -> i32 {
    _ = C1
    _ = C2
    _ = C3
    _ = C4
    _ = C5
    _ = C6
    _ = C7
    _ = C8
    _ = C9
    _ = C10
    _ = EQ1
    _ = EQ2
    _ = applyE(fn() { return .a })
    _ = applyE(fn() = .a)
    _ = applyE({ .a })
    _ = applyP(fn() { return .b(3) })
    _ = applyP(fn() = .b(3))
    _ = applyBoolE(fn(c: bool) = if c { .a } else { .b })
    _ = applyBoolE(fn(c: bool) { if c { return .a }; return .b })
    f: fn() -> E = fn() { return .a }
    _ = f()
    e: E = id(.a)
    p: P = id(.b(5))
    _ = e
    _ = p
    return takeOpt(.some(5i32))
}
"#;
    let report = check_with_core(&[("main.dk", ok_src)]);
    assert!(report.is_empty(), "expected enum inference cases to check cleanly, got:\n{report}");

    let err_src = r#"
use std.core.base

E :: enum { a, b }

badTail :: fn() -> E { .a }
badIf :: fn(c: bool) -> E { if c { .a } else { .b } }
badIfNoElse :: fn(c: bool) -> i32 {
    if c { .a }
    return 0
}
badClosure :: fn() -> i32 {
    f := fn() { return .a }
    _ = f()
    return 0
}
badVariant :: fn() -> i32 {
    x := .foo(1)
    _ = x
    return 0
}
"#;
    let err_report = check_with_core(&[("main.dk", err_src)]);
    assert_eq!(err_report.matches("E278").count(), 5, "expected 5 E278 errors:\n{err_report}");
    assert!(err_report.contains(".foo(...) has no type to belong to"), "expected clean variant formatting:\n{err_report}");
}

#[test]
fn local_constants_comptime_value_args_and_nested_match_exhaustiveness() {
    let ok_src = r#"
use std.core.base
use std.core.option.{ Option }
use std.core.simd.{ Simd }

E :: enum { a, b }
P :: enum { x(E), y }

pickE :: fn($e: E) -> i32 {
    #if e == .a { return 10 }
    return 20
}
pickDef :: fn($e: E = .a) -> i32 = match e { .a => 1, .b => 2 }
matchNested :: fn(p: P) -> i32 = match p { .x(.a) => 1, .x(.b) => 2, .y => 3 }
matchNestedOr :: fn(p: P) -> i32 = match p { .x(.a | .b) => 1, .y => 2 }
matchOptBool :: fn(o: ?bool) -> i32 = match o { .some(true) => 1, .some(false) => 2, .none => 3 }
matchTuple :: fn(t: (bool, E)) -> i32 = match t { (true, .a) => 1, (true, .b) => 2, (false, _) => 3 }

checkAll :: fn() -> i32 {
    N :: 4
    arr: [N]i32 = [1, 2, 3, 4]
    V :: Simd(i32)
    v := V.splat(arr[0])
    e :: E.b
    _ = v
    return pickE(e) + pickDef() + matchNested(.x(.a)) + matchNestedOr(.y) + matchOptBool(.none) + matchTuple((false, .a))
}
"#;
    let report = check_with_core(&[("main.dk", ok_src)]);
    assert!(report.is_empty(), "expected local constants / comptime args / nested match to check cleanly:\n{report}");

    let err_src = r#"
use std.core.base

E :: enum { a, b }
P :: enum { x(E), y }

missNested :: fn(p: P) -> i32 = match p { .x(.a) => 1, .y => 2 }
missTuple :: fn(t: (bool, E)) -> i32 = match t { (true, .a) => 1, (false, _) => 2 }
assignLocalConst :: fn() -> i32 {
    c :: 1i32
    c = 2i32
    return c
}
"#;
    let err_report = check_with_core(&[("main.dk", err_src)]);
    assert!(err_report.contains(".x(.b) =>"), "expected `.x(.b)` witness:\n{err_report}");
    assert!(err_report.contains("leaves out `(true, .b)`"), "expected `(true, .b)` witness:\n{err_report}");
    assert!(err_report.contains("E281"), "expected E281 assigning local constant:\n{err_report}");
}

#[test]
fn rich_frontend_diagnostics_across_errors() {
    // 1. Struct called like a constructor (`S(.b, .c(.a))` -> E270), comptime implicit variant
    //    failure (`p1 :: fn() -> P { return .b(42) }`; `C3 :: p1()` -> E261), and failed constant
    //    used as a value (`_ = C3` -> E275).
    let repro = r#"
use std.core.base
m :: use std.core.base

E :: enum { a, b }
P :: enum { a, b(i32), c(E) }
S :: struct { first: E, second: P }

s1 :: fn() -> S = S(.b, .c(.a))

p1 :: fn() -> P {
    while false { }
    return .b(42i32)
}

C3 :: p1()
C3_BAD :: while false { }
C4 :: .b(42i32)
REC :: S.{ first = E.a, second = P.a }

ov :: fn(x: i32) -> i32 = x
ov :: fn(x: i64) -> i64 = x

useBad :: fn() {
    _ = C3
    _ = C3_BAD
    _ = C4
    _ = m
    _ = REC
    _ = ov
    n: i64 = 1i32
    _ = n
}
"#;
    let rep = check_with_core(&[("repro.dk", repro)]);
    // E270 on `S(.b, .c(.a))`: full span, expected-at return type, struct declaration note, brace-syntax help.
    assert!(
        rep.contains("error[E270]: expected S, found type")
            && rep.contains("expected S because of return type")
            && rep.contains("evaluates to a type, not a value of S")
            && rep.contains("S is a struct declared here")
            && rep.contains("structs are constructed with brace syntax, not call syntax")
            && rep.contains("S.{")
            && rep.contains("first = ..., second = ... }"),
        "expected rich E270 for struct call syntax:\n{rep}"
    );
    // Untyped implicit variant (`C4 :: .b(42i32)`) reports a clear target-type error without stale boilerplate.
    // (`C3_BAD :: while false { }` now executes cleanly on the DIL VM.)
    assert!(
        rep.contains("cannot infer target type for .b(...)")
            && !rep.contains("which compile-time code doesn't use yet"),
        "expected rich diagnostic for untyped implicit variant:\n{rep}"
    );
    // E275 on module import `m` and overloaded function `ov` (a constant struct like `REC` is a value):
    // specific cause + declaration note + tailored help (never generic boilerplate).
    assert!(
        rep.contains("error[E275]: m is not a value")
            && rep.contains("m is an imported module, not a value")
            && rep.contains("module m is imported here")
            && !rep.contains("REC is not a value")
            && rep.contains("error[E275]: ov is not a value")
            && rep.contains("ov refers to 2 overloaded functions")
            && !rep.contains("a type, a module or a function names no value here"),
        "expected rich E275 with declaration notes and tailored help:\n{rep}"
    );
    // E270 on numeric mismatch (`i32` -> `i64`): expected-at annotation + conversion help.
    assert!(
        rep.contains("error[E270]: expected i64, found i32")
            && rep.contains("expected i64 because of this type annotation")
            && rep.contains(".to()")
            && rep.contains(".to(.try)")
            && rep.contains(".to(i64)"),
        "expected rich E270 for numeric conversion mismatch:\n{rep}"
    );

    // 2. Option/Result unwrap hints, plus broad checker diagnostics (E284, E288, E295, E296, E287, E308).
    let broad = r#"
use std.core.base
use std.core.option.{ Option }
use std.core.result.{ Result }

Color :: enum { red, green, blue }

unwrapHints :: fn(o: Option(i32), r: Result(i32, i32), c: Color, n: i32) {
    a: i32 = o
    b: i32 = r
    _ = a
    _ = b
    _ = match c { .red => 1 }
    for x in n { _ = x }
    _ = n.*
    _ = n[0]
    f := { |x| x }
    _ = f
    #if n == 1i32 { }
}
"#;
    let broad_rep = check_with_core(&[("broad.dk", broad)]);
    assert!(
        broad_rep.contains("unwrap the Option with ??")
            && broad_rep.contains("propagate errors with ?")
            && broad_rep.contains("error[E284]")
            && broad_rep.contains("missing match case(s)")
            && broad_rep.contains("error[E288]")
            && broad_rep.contains("does not conform to Iterator")
            && broad_rep.contains("error[E295]")
            && broad_rep.contains("cannot dereference value of non-pointer type")
            && broad_rep.contains("error[E276]")
            && broad_rep.contains("no matching overload of `[]`")
            && broad_rep.contains("error[E287]")
            && broad_rep.contains("closure parameter types cannot be inferred here")
            && broad_rep.contains("error[E308]")
            && broad_rep.contains("condition is not known at compile time"),
        "expected rich labels and help across broad checker diagnostics:\n{broad_rep}"
    );
}

#[test]
fn rich_literal_and_generic_array_mismatch_diagnostics() {
    let src = r#"
use std.core.base

Point :: struct { x: i32, y: i32 }

f :: fn($T: type, $D: usize) {
    a: [D]T = [0, 0]
    a2: [D]T = []
    b: [4]i32 = [1, 2]
    c: Point = [1, 2]
    d: Point = (1, 2)
    e: i32 = .{ x = 1 }
    g: i32 = .some(1)
    h: i32 = { $0 + 1 }
    j: [2]i32 = (1, 2)
    k: (i32, i32) = [1, 2]
    _ = a
    _ = a2
    _ = b
    _ = c
    _ = d
    _ = e
    _ = g
    _ = h
    _ = j
    _ = k
}
"#;
    let rep = check_with_core(&[("arr_lit.dk", src)]);
    assert!(
        rep.contains("expected FixedArray(T, D)")
            && rep.contains("cannot initialize fixed array of generic length D with a 2-element")
            && rep.contains("expected FixedArray(T, D) because of this type annotation")
            && rep.contains("use default initialization for generic-length array")
            && rep.contains("expected 4 element(s) for FixedArray(i32, 4), found 2 element(s)")
            && rep.contains("change array length to `2`")
            && rep.contains("[_]i32")
            && rep.contains("Point is a struct declared here")
            && rep.contains("construct a value of Point with .{ x = ..., y = ... }")
            && rep.contains("i32 is not a struct and cannot be constructed with .{ ... }")
            && rep.contains("no static method .some(...) on i32")
            && rep.contains("i32 is not a function type")
            && rep.contains("use square brackets for an array literal")
            && rep.contains("use parentheses for a tuple literal")
            && !rep.contains("FixedArray(i32, 2) is a struct declared here"),
        "expected rich literal and generic array mismatch diagnostics:\n{rep}"
    );
}

#[test]
fn union_all_bits_valid_safety_and_dynamic_member_bounds() {
    let src = r#"
use std.core.base

// AllBitsValid union: safe to read without `unsafe`
SafeOverlay :: union {
    raw: u32
    using struct { lo: u16, hi: u16 }
}

// Non-AllBitsValid union (`bool` has invalid bit patterns): reading requires `unsafe`
UnsafeUnion :: union {
    flag: bool
    bits: u8
}

// Non-conforming type with `getMember` must NOT trigger dynamic member lookup
Plain :: struct { v: i32 }
extend Plain {
    getMember :: fn(self, $name: str) -> i32 = self.v
}

test :: fn(s: SafeOverlay, u: UnsafeUnion, p: Plain) {
    _ = s.raw
    _ = s.lo
    _ = unsafe { u.flag }
    _ = u.flag
    _ = p.anything
}
"#;
    let rep = check_with_core(&[("union_dm.dk", src)]);
    assert!(
        rep.contains("error[E294]")
            && rep.contains("reading a union field")
            && rep.contains("error[E280]: Plain has no field anything")
            && !rep.contains("s.raw")
            && !rep.contains("s.lo"),
        "expected E294 on non-AllBitsValid union read and E280 on non-DynamicMember type:\n{rep}"
    );
}

#[test]
fn named_and_multi_trailing_closures() {
    let src = r#"
use std.core.base

Boxed :: struct { v: i32 }
extend Boxed {
    apply :: fn(self, by: fn(i32) -> i32) -> i32 = by(self.v)
}

combine :: fn(a: i32, b: i32, first: fn(i32) -> i32, second: fn(i32) -> i32) -> i32 =
    first(a) + second(b)

outer :: fn(x: i32, onDone: fn(i32) -> i32) -> i32 = onDone(x)

noop :: fn(x: i32) -> i32 = x

test :: fn(b: Boxed) -> i32 {
    // 1. Bare callee + named trailing closure
    r1 := b.apply by = { |x| x + 1 }

    // 2. Call with parens + multiple comma-separated named trailing closures (single-line)
    r2 := combine(10, 20) first = { |x| x + 1 }, second = { |y| y * 2 }

    // 3. Multi-line continuation after comma
    r3 := combine(10, 20) first = { |x|
        x + 2
    },
    second = { |y|
        y * 3
    }

    // 4. Anonymous first trailing closure + named follow-up
    r4 := combine(10, 20) { |x| x + 1 }, second = { |y| y * 2 }

    // 5. `move` trailing closure
    k: i32 = 5
    r5 := b.apply by = move { |x| x + k }

    // 6. Inside an outer call's paren list, `, onDone = { ... }` stays outer's argument
    r6 := outer(b.apply by = { |x| x + 1 }, onDone = { |v| v * 2 })

    // 7. Newline without comma is a separate statement (local assignment), not a trailing closure
    f: fn(i32) -> i32 = { |x| x }
    _ = noop(1)
    f = { |x| x + 1 }
    r7 := f(1)

    return r1 + r2 + r3 + r4 + r5 + r6 + r7
}
"#;
    let rep = check_with_core(&[("trailing_named.dk", src)]);
    assert!(rep.is_empty(), "unexpected diagnostics:\n{rep}");
}

#[test]
fn omitted_return_inferred_type_params() {
    let ok_src = r#"
use std.core.base
use std.core.mem.{zeroed}
use std.core.iter.{FromIterator}

Sum :: struct { total: i32 }

extend Sum: FromIterator {
    Item :: i32
    fromIter :: fn(it: $I) -> Sum where Iterator(I) && I.Item == i32 {
        acc: i32 = 0
        cur := it
        while cur.next() is .some(v) {
            acc = acc + v
        }
        return .{ total = acc }
    }
}

makeZero :: fn() -> i32 {
    x: i32 = unsafe { zeroed() }
    y := unsafe { zeroed(i32) }
    return x + y
}

collectInferred :: fn(xs: Slice(i32)) -> Sum {
    s: Sum = xs.map({ |x| x * 2 }).collect()
    return s
}
"#;
    let rep = check_with_core(&[("infer_ret_ty.dk", ok_src)]);
    assert!(rep.is_empty(), "unexpected diagnostics for return-inferred type params:\n{rep}");

    let err_src = r#"
use std.core.base
use std.core.mem.{zeroed}

bad :: fn() {
    z := unsafe { zeroed() }
    _ = z
}
"#;
    let err_rep = check_with_core(&[("infer_ret_ty_err.dk", err_src)]);
    assert!(
        err_rep.contains("E278") || err_rep.contains("cannot infer") || err_rep.contains("needs a type"),
        "expected needs-type diagnostic when return type is unannotated:\n{err_rep}"
    );
}

#[test]
fn suffixed_literal_patterns_check() {
    let ok_src = r#"
use std.core.base

classifyByte :: fn(b: u8) -> i32 = match b {
    0u8 => 0,
    1u8..=10u8 => 1,
    32u8 => 2,
    _ => 3,
}

classifySigned :: fn(x: i8) -> i32 = match x {
    -10i8 ..= -1i8 => -1,
    0i8 => 0,
    1i8 => 1,
    _ => 2,
}

classifyFloat :: fn(x: f32) -> i32 = match x {
    -1.5f32 => -1,
    0.0f32 => 0,
    _ => 1,
}
"#;
    let rep = check_with_core(&[("suffixed_pat.dk", ok_src)]);
    assert!(rep.is_empty(), "unexpected diagnostics for suffixed literal patterns:\n{rep}");

    let err_src = r#"
use std.core.base

bad :: fn(b: u8) -> i32 = match b {
    32u16 => 1,
    _ => 0,
}
"#;
    let err_rep = check_with_core(&[("suffixed_pat_err.dk", err_src)]);
    assert!(!err_rep.is_empty(), "expected mismatch diagnostic for 32u16 against u8");
}

/// A field of a type the generic body names for itself is only known per instance; so is a pointer to it, which fits
/// where the signature's `Ptr` of the binder goes (`std.thread`'s `spawnWith`).
#[test]
fn a_pointer_to_a_field_of_a_local_type_fits_the_result_in_a_generic_body() {
    let source = "use std.core.base
use std.core.ptr.{ Ptr }
use std.core.mem.{ Uninit }

Packet :: struct($F: type, $R: type) { entry: Uninit(F), result: Uninit(R) }
Handle :: struct($T: type) { at: Ptr(Uninit(T)) }

make :: fn(f: move some fn() -> $R, packet: Ptr(u8)) -> Handle(R) {
    Laid :: Packet(f.Type, R)
    p := packet.cast(Laid)
    return .{ at = unsafe { Ptr.of(p.*.result) } }
}
";
    let report = check_with_core(&[("main.dk", source)]);
    assert!(report.is_empty(), "{report}");
}
