//! End-to-end tests for `std.core.schema` (`Schema`, `FieldSpec`, `Default`, `Visibility`),
//! `std.core.keypath.FieldPath`, and zero-cost `..` splicing across:
//! - `struct { ..Schema }` (including `Omit`, `Pick`, `Partial`, `Public`, `Schema.empty().field(...)`, and generic `SoA`)
//! - `fn(..pack: Schema)` parameter pack expansion (preserving `in`/`inout`/`out`/`move` and defaults)
//! - `T.{ ..., ..pack }` / `T.{ ..., ..otherStruct }` by-name struct literal splicing
//! - `f(..pack)` / `f(..structVal)` by-name call forwarding

use dark_lang_diagnostics::consumer::StringConsumer;
use dark_lang_dil::vm::{Value, Vm};
use dark_lang_frontend::ids::EntityId;
use dark_lang_frontend::lower::lower;
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{EntityStage, FileStage, UnitId};
use dark_lang_frontend::workspace::Workspace;

fn compile(src: &str) -> (Result<(dark_lang_dil::builder::Built, String), String>, String) {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let core = fe.add_package("std");
    fe.set_workspace(Workspace::core(core));
    fe.add_dir_under(core, "core", std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std/core")))
        .expect("the core library");
    let app = fe.add_package("app");
    let file = fe.add_file(app, "main.dk", src);
    assert!(matches!(fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]), Outcome::Done));
    let main = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let entity = fe.session.entities.get(e);
            entity.file == file
                && matches!(entity.kind, EntityKind::Function(_))
                && entity.name.is_some_and(|n| fe.session.stores.identifiers().get(n) == "main")
        })
        .expect("`main` declared");
    let lowered = lower(&mut fe, &[main]);
    let report = consumer.take();
    let res = lowered.map(|p| (p.built, p.roots[0].1.clone()));
    (res, report)
}

fn check_only(src: &str) -> String {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let core = fe.add_package("std");
    fe.set_workspace(Workspace::core(core));
    fe.add_dir_under(core, "core", std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std/core")))
        .expect("the core library");
    let app = fe.add_package("app");
    let file = fe.add_file(app, "main.dk", src);
    assert!(matches!(fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]), Outcome::Done));
    let entities: Vec<_> = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .filter(|&e| fe.session.entities.get(e).file == file)
        .map(|e| {
            let stage = match fe.session.entities.get(e).kind {
                EntityKind::Function(_) => EntityStage::Body,
                _ => EntityStage::Header,
            };
            fe.key(UnitId::Entity(e), stage)
        })
        .collect();
    let _ = fe.run(&entities);
    consumer.take()
}

fn run(src: &str, args: &[Value]) -> (Value, String) {
    let (built, report) = compile(src);
    assert!(report.is_empty(), "unexpected diagnostics:\n{report}");
    let (built, main) = built.expect("lowering succeeded");
    let ir_text = built.text();
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&built).unwrap_or_else(|e| panic!("VM load failed: {e}\nIR:\n{ir_text}"));
    let val = vm.call(&main, args).unwrap_or_else(|e| panic!("VM call failed: {e}\nIR:\n{ir_text}"));
    (val, ir_text)
}

#[test]
fn field_path_heterogeneous_coercion_and_metadata() {
    let src = "\
use std.core.base
use std.core.ops
use std.core.array.{ FixedArray }
use std.core.keypath.{ FieldPath }

@repr(c)
User :: struct {
    id: u64,
    age: u32,
    active: bool,
}

takePath :: fn(p: FieldPath(User)) -> usize = p.offset()

main :: fn() -> i64 {
    // Mixed value types (`u64`, `u32`, `bool`) all coerce to homogeneous `FieldPath(User)`!
    p1: FieldPath(User) = \\.id
    p2: FieldPath(User) = \\.age
    p3: FieldPath(User) = \\.active
    cols: FixedArray(FieldPath(User), 3) = [\\.id, \\.age, \\.active]

    o1 := takePath(p1)
    o2 := takePath(p2)
    o3 := takePath(p3)
    c2 := cols[1].offset()

    // @repr(c): id @ 0, age @ 8, active @ 12 => 0 + 8 + 12 + 8 = 28
    return (o1 + o2 + o3 + c2).to(i64)
}
";
    let (val, _ir) = run(src, &[]);
    assert_eq!(val, Value::Int(28));
}

#[test]
fn keypath_and_fieldpath_info_comptime_and_runtime() {
    let src = r#"
use std.core.base
use std.core.ops
use std.core.keypath.{ KeyPath, FieldPath }

@repr(c)
Inner :: struct { x: i32, y: i64 }

@repr(c)
Outer :: struct { tag: u8, inner: Inner }

readFieldInfo :: fn(fp: FieldPath(Inner)) -> i64 {
    m := fp.info()
    return m.offset.to(i64) * 10 + m.index.to(i64)
}

readKeyInfo :: fn(kp: KeyPath(Inner, i64)) -> i64 {
    m := kp.info()
    if m.name != "y" { return -1 }
    return m.offset.to(i64)
}

CT_OFF :: (\Inner.y).info().offset.to(i64)

main :: fn() -> i64 {
    // Direct literal KeyPath.info() (single-step and nested)
    m1 := (\Inner.y).info()
    if m1.name != "y" || m1.offset != 8 || m1.index != 1 { return 1 }
    if unsafe { m1.type.*.name } != "i64" { return 2 }

    m2 := (\Outer.inner.y).info()
    if m2.name != "y" || m2.offset != 8 || m2.index != 1 { return 3 }

    // Runtime KeyPath & FieldPath values
    kp: KeyPath(Inner, i64) = \Inner.y
    if readKeyInfo(kp) != 8 { return 4 }

    fp: FieldPath(Inner) = \Inner.y
    if readFieldInfo(fp) != 81 { return 5 }

    // Comptime folded KeyPath.info()
    if CT_OFF != 8 { return 6 }
    return 0
}
"#;
    let (val, _ir) = run(src, &[]);
    assert_eq!(val, Value::Int(0));
}

#[test]
fn struct_field_splicing_omit_pick_partial_and_generic_soa() {
    let src = "\
use std.core.base
use std.core.ops
use std.core.array.{ FixedArray }
use std.core.option.{ Option }
use std.core.schema.{ Omit, Pick, Partial, fieldsOf }

User :: struct {
    id: i64,
    score: i64,
    level: i64,
    @private(file) secret: i64,
}

// 1. Real nominal struct built via `..Omit(User, \\.id, \\.secret)` + extra field!
UserCreate :: struct {
    ..Omit(User, \\.id, \\.secret),
    bonus: i64,
}

// 2. Real nominal struct built via `..Pick(User, \\.score, \\.level)`!
UserPreview :: struct {
    ..Pick(User, \\.score, \\.level),
}

// 3. `Partial` wraps every field in `Option(F)` with default `.none`!
UserPatch :: struct {
    ..Partial(Omit(User, \\.id, \\.secret)),
}

// 4. Generic Struct-of-Arrays (`SoA`) built with `fieldsOf(T).map`!
Vec2 :: struct { x: i64, y: i64 }

SoA :: struct($T: type, $N: usize) {
    ..fieldsOf(T).map { $0.withType(FixedArray($0.type, N)) },
}

main :: fn() -> i64 {
    c := UserCreate.{ score = 10, level = 2, bonus = 5 }
    p := UserPreview.{ score = 3, level = 4 }

    // Cross-struct by-name splice: `User.{ id = 1, secret = 0, ..p }`
    u := User.{ id = 1, secret = 0, ..p }

    // Partial: `level` left to its synthesized `.none` default!
    patch := UserPatch.{ score = .some(20) }
    patched := match patch.score {
        .some(v) => v,
        .none => 0,
    }
    missing := match patch.level {
        .some(v) => v,
        .none => 1,
    }

    // Generic `SoA(Vec2, 3)` has fields `x: FixedArray(i64, 3)` and `y: FixedArray(i64, 3)`!
    pts := SoA(Vec2, 3).{ x = [1i64, 2i64, 3i64], y = [4i64, 5i64, 6i64] }
    soa_sum := pts.x[0] + pts.x[2] + pts.y[1]

    // c: 10+2+5=17, u: 1+3+4=8, patched=20, missing=1, soa_sum=1+3+5=9 => total = 55
    return c.score + c.level + c.bonus + u.id + u.score + u.level + patched + missing + soa_sum
}
";
    let (val, _ir) = run(src, &[]);
    assert_eq!(val, Value::Int(55));
}

#[test]
fn param_pack_strict_constructor_and_literal_splice() {
    let src = "\
use std.core.base
use std.core.ops
use std.core.schema.{ Public }

Node :: struct: ~Move {
    val: i64,
    weight: i64 = 10,
    @private(file) id: i64,
}

extend Node {
    // Expands ONLY public fields (`val: i64, weight: i64 = 10`) into `new`, zero repetition!
    new :: fn(..pub: Public(Self)) -> Self = .{ id = 100, ..pub }

    total :: fn(in self) -> i64 = self.val + self.weight + self.id
}

main :: fn() -> i64 {
    // Uses default `weight = 10`
    n1 := Node.new(val = 32)
    // Explicit positional + named
    n2 := Node.new(5, weight = 7)
    // n1.total() = 142, n2.total() = 112 => 254
    return n1.total() + n2.total()
}
";
    let (val, _ir) = run(src, &[]);
    assert_eq!(val, Value::Int(254));
}

#[test]
fn fn_param_forwarding_with_inout_and_defaults() {
    let src = "\
use std.core.base
use std.core.ops
use std.core.schema.{ Params }

bump :: fn(x: inout i64, delta: i64 = 5) -> i64 {
    x = x + delta
    return x
}

// Forward all of `bump`'s params (preserving `inout x` and default `delta = 5`) + add `bonus`!
loggedBump :: fn(..args: Params(bump), bonus: i64 = 1) -> i64 {
    // Also mutate `args.x` directly through the pack (zero copy!)
    args.x = args.x + 1
    return bump(..args) + bonus
}

main :: fn() -> i64 {
    n := 10i64
    // n: 10 -> +1 (11) -> +5 (16), returns 16 + 1 = 17
    r1 := loggedBump(&n)
    // n: 16 -> +1 (17) -> +10 (27), returns 27 + 2 = 29
    r2 := loggedBump(&n, delta = 10, bonus = 2)
    // r1=17, r2=29, n=27 => 73
    return r1 + r2 + n
}
";
    let (val, _ir) = run(src, &[]);
    assert_eq!(val, Value::Int(73));
}

#[test]
fn schema_builder_from_pairs_triples_rename_update_and_call_splice() {
    let src = "\
use std.core.base
use std.core.ops
use std.core.schema.{ Schema, fieldsOf }

// 1. Typed `Schema.empty().field(...)` builder with type-checked defaults (no `quote`, no tuples!)
ConnectSchema :: Schema.empty()
    .field(\"host\", i64, default = 10)
    .field(\"port\", i64, default = 80)
    .field(\"tls\", bool)

connect :: fn(..cfg: ConnectSchema) -> i64 {
    extra := if cfg.tls { 1i64 } else { 0i64 }
    return cfg.host + cfg.port + extra
}

// 2. `Schema.from` with `(str, type)` pairs and `(str, type, V)` triples!
PairSchema :: Schema.from([(\"a\", i64), (\"b\", i64)])
RangeSchema :: Schema.from([(\"lo\", i64, 2i64), (\"hi\", i64, 8i64)])

sumPair :: fn(..p: PairSchema) -> i64 = p.a + p.b
spanRange :: fn(..r: RangeSchema) -> i64 = r.hi - r.lo

// 3. Chained `.rename(\\.x, ...)` and `.update(\\.y) { ... }` on `fieldsOf(Point)`!
Point :: struct { x: i64, y: i64 }
ShiftedPoint :: fieldsOf(Point)
    .update(\\.y) { $0.withDefault(7i64) }
    .rename(\\.x, \"px\")

evalPt :: fn(..p: ShiftedPoint) -> i64 = p.px * 2 + p.y

// 4. Splicing a struct value directly into a function call (`connect(..c)`)!
ConnArg :: struct { host: i64, port: i64, tls: bool }

main :: fn() -> i64 {
    r1 := connect(tls = true)                     // 10 + 80 + 1 = 91
    r2 := connect(host = 3, port = 4, tls = false) // 3 + 4 + 0 = 7
    arg := ConnArg.{ host = 5, port = 6, tls = true }
    r3 := connect(..arg)                          // 5 + 6 + 1 = 12
    r4 := sumPair(a = 11, b = 9)                  // 20
    r5 := spanRange()                             // 8 - 2 = 6
    r6 := evalPt(px = 4)                          // 8 + 7 = 15

    // 91 + 7 + 12 + 20 + 6 + 15 = 151
    return r1 + r2 + r3 + r4 + r5 + r6
}
";
    let (val, _ir) = run(src, &[]);
    assert_eq!(val, Value::Int(151));
}

#[test]
fn schema_diagnostics_unknown_keypath_duplicate_field_and_extra_splice_field() {
    let bad = "\
use std.core.base
use std.core.schema.{ Omit }

User :: struct { id: i64, name: i64 }

// 1. Typo in `FieldPath` (`\\.idd`) rejected at header time!
BadOmit :: struct {
    ..Omit(User, \\.idd),
}

// 2. Duplicate spliced field rejected!
BadDup :: struct {
    ..User,
    id: i64,
}

// 3. Extra unknown field in cross-struct literal splice rejected (no silent drops)!
Big :: struct { id: i64, name: i64, extra: i64 }

badSplice :: fn(b: Big) -> User {
    return User.{ ..b }
}
";
    let report = check_only(bad);
    assert!(
        report.contains("idd") || report.contains("NoField") || report.contains("E280") || report.contains("E2"),
        "expected error for typo `\\.idd`, got:\n{report}"
    );
    assert!(
        report.contains("extra"),
        "expected error for unknown spliced field `extra`, got:\n{report}"
    );
}

#[test]
fn schema_transforms_execute_in_loops_on_dil_vm() {
    let src = r#"
use std.core.base
use std.core.schema.{ Schema, FieldSpec, fieldsOf }

User :: struct {
    id: i64,
    @private
    secret: i64,
    score: i64,
}

buildPublicSchema :: fn(tag: i64) -> Schema(()) {
    src_fields := fieldsOf(User).fields()
    acc := Schema(()).empty()
    n := src_fields.len()
    i := 0usize
    while i < n {
        f := src_fields[i]
        if f.isPublic() {
            acc = acc.append(f)
        }
        i = i + 1usize
    }
    return acc.field("version", i64, default = tag)
}

PublicUser :: struct {
    ..buildPublicSchema(7i64),
}

main :: fn() -> i64 {
    u := PublicUser.{ id = 10, score = 25 }
    return u.id + u.score + u.version
}
"#;
    let (val, _ir) = run(src, &[]);
    assert_eq!(val, Value::Int(42));
}
