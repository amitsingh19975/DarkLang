//! Headers and sizes: types made by the library with the compiler's builders, constants and type functions folded at
//! compile time, function signatures, a struct's fields, an enum's variants, what can't be folded (reported once), and
//! each type's layout by DIL's rules.

use std::sync::Arc;

use dark_lang_diagnostics::consumer::StringConsumer;
use dark_lang_frontend::comptime::value::CtValue;
use dark_lang_frontend::ids::{EntityId, FileId, TypeId};
use dark_lang_frontend::names::scope::{Lookup, lookup};
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::types::header::{Header, Mode, ParamKind};
use dark_lang_frontend::types::ty::{FloatFormat, Type};
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{EntityStage, FileStage, UnitId};

/// What the stdlib's `base.dk` does to make its scalars, in a module of the test's own.
const CORE: &str = "builtin :: use @compiler(builtin)
Signedness :: enum { @compiler(Integer.signed) signed, @compiler(Integer.unsigned) unsigned }
FloatFormat :: enum { @compiler(Float.f32) f32, @compiler(Float.f64) f64 }
usize :: builtin.index.make(.unsigned)
SInt :: fn($N: usize, $Lanes: usize = 1) -> type = builtin.integer.make(N, Lanes, .signed)
UInt :: fn($N: usize, $Lanes: usize = 1) -> type = builtin.integer.make(N, Lanes, .unsigned)
Mask :: fn($Lanes: usize = 1) -> type = builtin.mask.make(Lanes)
Float :: fn($F: FloatFormat, $Lanes: usize = 1) -> type = builtin.float.make(F, Lanes)
bool :: Mask()
i32 :: SInt(32)
u8 :: UInt(8)
u16 :: UInt(16)
f32 :: Float(.f32)
";

/// `src` as a module that imports the test's core (and `builtin`, since an import isn't handed on): every entity of
/// it headed. The front end, its file, the report.
fn headed(src: &str) -> (Frontend, FileId, String) {
    let (fe, file, consumer) = headed_with(src);
    let report = consumer.take();
    (fe, file, report)
}

/// `headed`, keeping the consumer for what is run next.
fn headed_with(src: &str) -> (Frontend, FileId, Arc<StringConsumer>) {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let app = fe.add_package("app");
    fe.add_file(app, "core.dk", CORE);
    let file = fe.add_file(app, "a.dk", format!("use .core\nbuiltin :: use @compiler(builtin)\n{src}"));
    assert!(matches!(
        fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]),
        Outcome::Done
    ));
    let keys: Vec<_> = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .filter(|&e| fe.session.entities.get(e).file == file)
        .map(|e| fe.key(UnitId::Entity(e), EntityStage::Header))
        .collect();
    let outcome = fe.run(&keys);
    assert!(matches!(outcome, Outcome::Done), "{outcome:?}");
    (fe, file, consumer)
}

fn entity(fe: &Frontend, file: FileId, name: &str) -> EntityId {
    let id = fe.session.stores.identifiers().intern(name);
    match lookup(&fe.session.sources, &fe.session.entities, file, id) {
        Lookup::Found(ids) => ids[0],
        other => panic!("{name}: {other:?}"),
    }
}

fn header<'a>(fe: &'a Frontend, file: FileId, name: &str) -> &'a Header {
    fe.session
        .entities
        .header(entity(fe, file, name))
        .unwrap_or_else(|| panic!("{name} has a header"))
}

/// The type a constant names.
fn alias(fe: &Frontend, file: FileId, name: &str) -> TypeId {
    match header(fe, file, name) {
        Header::Constant(CtValue::Type(t)) => *t,
        other => panic!("{name}: {other:?}"),
    }
}

fn ty(fe: &Frontend, t: TypeId) -> &Type {
    fe.session.types.get(t)
}

fn codes(report: &str) -> Vec<&str> {
    report
        .lines()
        .filter_map(|l| l.strip_prefix("error[").and_then(|x| x.split(']').next()))
        .collect()
}

// MARK: Types

#[test]
fn the_scalars_are_what_the_builders_make() {
    let (fe, f, report) = headed(
        "a :: i32\nb :: SInt(32)\nc :: SInt(32, Lanes = 4)\nd :: bool\ne :: f32\nf :: usize\ng :: Float(.f64, 2)\n",
    );
    assert!(report.is_empty(), "{report}");
    let int = Type::Int { bits: 32, lanes: 1, signed: true, scalable: false };
    assert_eq!(ty(&fe, alias(&fe, f, "a")), &int);
    // one type, however it is written
    assert_eq!(alias(&fe, f, "a"), alias(&fe, f, "b"));
    assert_eq!(ty(&fe, alias(&fe, f, "c")), &Type::Int { bits: 32, lanes: 4, signed: true, scalable: false });
    assert_eq!(ty(&fe, alias(&fe, f, "d")), &Type::Mask { lanes: 1, scalable: false });
    assert_eq!(ty(&fe, alias(&fe, f, "e")), &Type::Float { format: FloatFormat::F32, lanes: 1, scalable: false });
    assert_eq!(ty(&fe, alias(&fe, f, "f")), &Type::Index { signed: false });
    assert_eq!(ty(&fe, alias(&fe, f, "g")), &Type::Float { format: FloatFormat::F64, lanes: 2, scalable: false });
}

#[test]
fn constants_fold_operators_and_enum_variants() {
    let (fe, f, report) = headed("n :: 2 * 8 + 1\nok :: n > 16 && !false\ns :: Signedness.unsigned\nw :: SInt(n - 1)\n");
    assert!(report.is_empty(), "{report}");
    assert!(matches!(header(&fe, f, "n"), Header::Constant(CtValue::Int(17))));
    assert!(matches!(header(&fe, f, "ok"), Header::Constant(CtValue::Bool(true))));
    assert!(matches!(header(&fe, f, "s"), Header::Constant(CtValue::Variant { index: 1, .. })));
    assert_eq!(ty(&fe, alias(&fe, f, "w")), &Type::Int { bits: 16, lanes: 1, signed: true, scalable: false });
}

// MARK: Headers

#[test]
fn a_functions_signature() {
    let (fe, f, report) = headed(
        "f :: fn(a: i32, inout b: u8, $T: type, $$n: usize, ...rest: i32) -> T = a\ng :: fn() { }\n",
    );
    assert!(report.is_empty(), "{report}");
    let Header::Function(h) = header(&fe, f, "f") else { panic!() };
    let kinds: Vec<_> = h.params.iter().map(|p| (p.kind, p.mode)).collect();
    assert_eq!(
        kinds,
        [
            (ParamKind::Run, Mode::Default),
            (ParamKind::Run, Mode::Inout),
            (ParamKind::Const, Mode::Default),
            (ParamKind::Bake, Mode::Default),
            (ParamKind::Pack, Mode::Default),
        ]
    );
    assert_eq!(h.params[1].ty, alias(&fe, f, "u8"));
    assert_eq!(*ty(&fe, h.params[2].ty), Type::Type);
    // the result is the type parameter `T`, the third parameter of `f`
    let owner = entity(&fe, f, "f");
    assert_eq!(*ty(&fe, h.result.expect("a result")), Type::Param { owner, index: 2 });
    assert!(h.body.is_some());
    let Header::Function(g) = header(&fe, f, "g") else { panic!() };
    assert!(g.params.is_empty() && g.result.is_none() && g.body.is_none());
}

#[test]
fn a_generic_structs_fields_and_an_instance() {
    let (fe, f, report) = headed(
        "Pair :: struct($T: type) { a: T, @compiler(Pair.b) b: i32, $c: usize }\nP :: Pair(i32)\n",
    );
    assert!(report.is_empty(), "{report}");
    let pair = entity(&fe, f, "Pair");
    let Header::Record(h) = header(&fe, f, "Pair") else { panic!() };
    assert_eq!(h.params.len(), 1);
    assert_eq!(*ty(&fe, h.fields[0].ty), Type::Param { owner: pair, index: 0 });
    assert_eq!(h.fields[1].binding.as_deref(), Some("Pair.b"));
    assert!(h.fields[2].compile_time);
    let i32 = alias(&fe, f, "i32");
    assert_eq!(
        *ty(&fe, alias(&fe, f, "P")),
        Type::Nominal { entity: pair, args: Box::new([CtValue::Type(i32)]) }
    );
}

#[test]
fn an_enums_variants() {
    let (fe, f, report) = headed(
        "Opt :: enum($T: type) { none, some(T) }\n\
         E :: enum: u8 { a = 1, b }\n\
         @repr(c)\n\
         GenTag :: enum($T: type): u8 { empty, full(T) }\n",
    );
    assert!(report.is_empty(), "{report}");
    let Header::Enum(h) = header(&fe, f, "Opt") else { panic!() };
    assert_eq!(h.variants.len(), 2);
    assert!(h.variants[0].payload.is_empty());
    assert_eq!(h.variants[1].payload.len(), 1);
    let Header::Enum(e) = header(&fe, f, "E") else { panic!() };
    // `enum: u8` names the tag's type; `@repr(...)` carries layout words
    assert!(e.repr.is_empty());
    assert_eq!(e.tag, Some(alias(&fe, f, "u8")));
    // a written value, and the next one counting up from it
    assert_eq!((e.variants[0].tag, e.variants[0].explicit), (1, true));
    assert_eq!((e.variants[1].tag, e.variants[1].explicit), (2, false));
    let Header::Enum(gt) = header(&fe, f, "GenTag") else { panic!() };
    assert_eq!(gt.params.len(), 1);
    assert_eq!(gt.repr.len(), 1);
    assert_eq!(gt.tag, Some(alias(&fe, f, "u8")));
    assert_eq!(gt.variants.len(), 2);
}

// MARK: Errors

#[test]
fn what_cant_be_folded_is_reported() {
    let (_, _, report) = headed(
        "a :: SInnt(32)\n\
         b :: struct { x: 3 }\n\
         Vm :: fn($N: usize) -> type\n\
         c :: Vm(8)\n\
         d :: builtin.nothing.make(1)\n\
         e :: SInt(32, 1, 2)\n\
         v := 1\n\
         g :: v\n",
    );
    // headers finish in the scheduler's order, not the file's
    let mut found = codes(&report);
    found.sort();
    assert_eq!(found, ["E259", "E260", "E261", "E262", "E263", "E266"], "{report}");
    assert!(report.contains("did you mean `SInt`?"), "{report}");
}

#[test]
fn a_problem_in_a_type_functions_body_is_reported_once() {
    let (_, _, report) = headed("Bad :: fn($N: usize) -> type = builtin.nothing.make(N)\na :: Bad(1)\nb :: Bad(2)\n");
    assert_eq!(codes(&report), ["E262"], "{report}");
}

#[test]
fn a_constant_that_needs_itself_is_a_cycle() {
    let (fe, f, report) = headed("a :: b\nb :: a\nc :: a\n");
    assert_eq!(codes(&report), ["E264"], "{report}");
    // the others finish, with the error type
    for name in ["a", "b", "c"] {
        assert_eq!(ty(&fe, alias(&fe, f, name)), &Type::Error);
    }
}

// MARK: Sizes

/// `src` headed, then every struct, union and enum of it sized.
fn sized(src: &str) -> (Frontend, FileId, String) {
    let (mut fe, file, consumer) = headed_with(src);
    let keys: Vec<_> = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .filter(|&e| {
            let entity = fe.session.entities.get(e);
            entity.file == file
                && matches!(entity.kind, EntityKind::Struct | EntityKind::Union | EntityKind::Enum)
        })
        .map(|e| fe.key(UnitId::Entity(e), EntityStage::Sized))
        .collect();
    let outcome = fe.run(&keys);
    assert!(matches!(outcome, Outcome::Done), "{outcome:?}");
    let report = consumer.take();
    (fe, file, report)
}

/// (size, align, offsets) of the type `name`.
fn layout(fe: &Frontend, file: FileId, name: &str) -> (u64, u64, Vec<u64>) {
    let l = fe
        .session
        .entities
        .layout(entity(fe, file, name))
        .unwrap_or_else(|| panic!("{name} is sized"));
    (l.size, l.align, l.offsets.clone())
}

#[test]
fn a_struct_keeps_c_order_unless_repr_reorder() {
    let (fe, f, report) = sized(
        "S :: struct { a: u8, b: i32, c: u8 }
@repr(c)
C :: struct { a: u8, b: i32, c: u8 }
@repr(reorder)
R :: struct { a: u8, b: i32, c: u8 }
B :: struct { flag: bool, x: u8 }
",
    );
    assert!(report.is_empty(), "{report}");
    // plain structs and `@repr(c)` use declaration (C) field order; `@repr(reorder)` sorts by decreasing alignment
    assert_eq!(layout(&fe, f, "S"), (12, 4, vec![0, 4, 8]));
    assert_eq!(layout(&fe, f, "C"), (12, 4, vec![0, 4, 8]));
    assert_eq!(layout(&fe, f, "R"), (8, 4, vec![4, 0, 5]));
    assert_eq!(layout(&fe, f, "B"), (2, 1, vec![0, 1]));
}

#[test]
fn a_packed_struct_is_one_integer_of_its_bits() {
    let (fe, f, report) = sized(
        "@repr(packed)
P :: struct { a: UInt(3), b: UInt(5), c: u8 }
@repr(reorder, packed)
RP :: struct { a: UInt(3), b: UInt(5), c: u8 }
",
    );
    assert!(report.is_empty(), "{report}");
    // bit offsets, from the least significant bit
    assert_eq!(layout(&fe, f, "P"), (2, 2, vec![0, 3, 8]));
    // `@repr(reorder, packed)` sorts fields by decreasing bit width (c: 8b @ 0, b: 5b @ 8, a: 3b @ 13)
    assert_eq!(layout(&fe, f, "RP"), (2, 2, vec![13, 8, 0]));
}

#[test]
fn a_struct_holds_another_by_value_and_vectors_by_their_lanes() {
    let (fe, f, report) = sized(
        "@repr(c)
Outer :: struct { tag: u8, inner: Inner }
@repr(c)
Inner :: struct { x: i32, y: i32 }
V :: struct { v: SInt(32, 4), s: u8 }
",
    );
    assert!(report.is_empty(), "{report}");
    assert_eq!(layout(&fe, f, "Inner"), (8, 4, vec![0, 4]));
    assert_eq!(layout(&fe, f, "Outer"), (12, 4, vec![0, 4]));
    let (size, align, offsets) = layout(&fe, f, "V");
    assert_eq!((size, align, offsets[0]), (32, 16, 0));
}

#[test]
fn a_union_is_its_storage_and_an_enum_its_tag_and_payloads() {
    let (fe, f, report) = sized(
        "U :: union { a: u8, b: i32 }
W :: union { a: u8, b: SInt(32, 3) }
         Color :: enum { red, green, blue }
Wide :: enum: u16 { a, b }
Big :: enum { a = 300, b }
         Maybe :: enum { none, some(i32) }
Pair :: enum { none, both(u8, i32) }
@repr(c)
MaybeC :: enum { none, some(i32) }
@repr(c)
PairC :: enum { none, both(u8, i32) }
",
    );
    assert!(report.is_empty(), "{report}");
    assert_eq!(layout(&fe, f, "U").0, 4);
    assert_eq!(layout(&fe, f, "Color").0, 1);
    assert_eq!(layout(&fe, f, "Wide").0, 2);
    assert_eq!(layout(&fe, f, "Big").0, 2);
    // Default enums reorder fields and pack small fields alongside the tag (like Rust's `#[repr(Rust)]`).
    assert_eq!(layout(&fe, f, "Maybe"), (8, 4, vec![4, 0]));
    assert_eq!(layout(&fe, f, "Pair"), (8, 4, vec![4, 5, 0]));
    // `@repr(c)` enums keep C order: tag first, then payload storage.
    assert_eq!(layout(&fe, f, "MaybeC"), (8, 4, vec![0, 4]));
    assert_eq!(layout(&fe, f, "PairC"), (12, 4, vec![0, 4]));
}

#[test]
fn a_type_that_contains_itself_by_value() {
    let (_, _, report) = sized("Node :: struct { next: Node }
A :: struct { b: B }
B :: struct { a: A }
C :: struct { a: A }
");
    assert_eq!(codes(&report), ["E269", "E269"], "{report}");
}

#[test]
fn what_has_no_size_at_run_time() {
    let (_, _, report) = sized(
        "G :: struct($T: type) { x: T }
K :: struct { t: type }
O :: struct.opaque
@repr(transparent)
T :: struct { a: u8, b: u8 }
M :: struct.comptime { x: u8 }
",
    );
    assert_eq!(codes(&report), ["E268"; 5], "{report}");
    // the message names the field that makes it so
    assert!(report.contains("field `t`"), "{report}");
}

#[test]
fn an_empty_struct_takes_no_room() {
    let (fe, f, report) = sized(
        "Empty :: struct { }\n@repr(c)\nS :: struct { a: u8, e: Empty, b: u8 }\nU :: enum { only }\nT :: enum: u8 { only }\n",
    );
    assert!(report.is_empty(), "{report}");
    // as Rust's: size 0, alignment 1, and a field of it adds nothing
    assert_eq!(layout(&fe, f, "Empty"), (0, 1, vec![]));
    assert_eq!(layout(&fe, f, "S"), (2, 1, vec![0, 1, 1]));
    // one variant has no tag, unless one is written
    assert_eq!(layout(&fe, f, "U").0, 0);
    assert_eq!(layout(&fe, f, "T").0, 1);
}

#[test]
fn updated_core_meta_and_build_structs_match_compiler_schemas_and_layouts() {
    use dark_lang_common::lexer::token_buffer::TokenIndex;
    use dark_lang_frontend::comptime::meta;
    use dark_lang_frontend::types::layout::{SizeStop, Sizer, Unsized};
    use dark_lang_frontend::workspace::Workspace;

    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let core = fe.add_package("std");
    fe.set_workspace(Workspace::core(core));
    let files = fe
        .add_dir_under(core, "core", std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std/core")))
        .expect("the core library");
    let imported: Vec<_> = files.iter().map(|&f| fe.key(UnitId::File(f), FileStage::Imported)).collect();
    assert!(matches!(fe.run(&imported), Outcome::Done));

    // Head every struct/enum/function in core so schemas and builders can inspect them.
    let all_headers: Vec<_> = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .filter(|&e| {
            let entity = fe.session.entities.get(e);
            files.contains(&entity.file)
                && matches!(
                    entity.kind,
                    EntityKind::Struct | EntityKind::Union | EntityKind::Enum | EntityKind::Function(_) | EntityKind::Constant
                )
        })
        .map(|e| fe.key(UnitId::Entity(e), EntityStage::Header))
        .collect();
    assert!(matches!(fe.run(&all_headers), Outcome::Done));

    // 1. Every updated `@compiler(...)` struct matches its cheap field schema (and `Meta.Ir` remains opaque).
    meta::verify_struct_schemas(&fe.session, fe.sched.stages()).expect("core meta/build struct schemas match compiler");

    // 2. Exercise the compiler's `CtValue::Record` builders.
    let span = meta::build_span(&fe.session, fe.sched.stages(), "app.dk", 12, 4).expect("build_span");
    let CtValue::Record(span_fields) = &span else { panic!("expected Span record") };
    assert_eq!(span_fields.len(), 3);

    let tok_span = meta::build_span_at_token(&fe.session, fe.sched.stages(), files[0], TokenIndex::new(0))
        .expect("build_span_at_token");
    assert!(matches!(tok_span, CtValue::Record(_)));

    let args = meta::build_args(&fe.session, fe.sched.stages(), &["--release".into(), "--jobs=8".into()]).expect("build_args");
    assert!(matches!(args, CtValue::Record(_)));

    let art = meta::build_artifact(&fe.session, fe.sched.stages(), "out/app", "aarch64-apple-darwin", 4096)
        .expect("build_artifact");
    assert!(matches!(art, CtValue::Record(_)));

    let res = meta::build_result(&fe.session, fe.sched.stages(), true, vec![art], vec![], 7).expect("build_result");
    assert!(matches!(res, CtValue::Record(_)));

    let pkg = meta::build_package(&fe.session, fe.sched.stages(), "app", "/work/app", "MIT", vec![], Some(span))
        .expect("build_package");
    assert!(matches!(pkg, CtValue::Record(_)));

    let out = meta::build_output(&fe.session, fe.sched.stages(), "x86_64-unknown-linux-gnu", vec![]).expect("build_output");
    assert!(matches!(out, CtValue::Record(_)));

    // 3. Pure-data structs without `NonZero` (`within` isn't built yet) have concrete runtime layouts
    //    (`Args`, `Artifact`, `Output`), while structs holding `type` or opaque handles fail sizing
    //    naturally without needing `.comptime`.
    let sized_targets = [
        ("Args", fe.session.well_known.build.args.unwrap()),
        ("Artifact", fe.session.well_known.build.artifact.unwrap()),
        ("Output", fe.session.well_known.meta.output.unwrap()),
    ];
    for (name, e) in sized_targets {
        let key = fe.key(UnitId::Entity(e), EntityStage::Sized);
        assert!(matches!(fe.run(&[key]), Outcome::Done), "{name} should size cleanly");
        let l = fe.session.entities.layout(e).unwrap_or_else(|| panic!("{name} has layout"));
        assert!(l.size > 0, "{name} has non-zero runtime size");
    }

    let wk = &fe.session.well_known;
    let sizer = Sizer::eager(&fe.session, fe.sched.stages());
    assert!(matches!(
        sizer.entity(wk.meta.signature.unwrap()),
        Err(SizeStop::Unsized(Unsized::Opaque | Unsized::CompileTime, _))
    ));
    assert!(matches!(
        sizer.entity(wk.meta.local.unwrap()),
        Err(SizeStop::Unsized(Unsized::Opaque | Unsized::CompileTime, _))
    ));
    assert!(matches!(
        sizer.entity(wk.meta.call_node.unwrap()),
        Err(SizeStop::Unsized(Unsized::Opaque | Unsized::CompileTime, _))
    ));
    assert!(matches!(
        sizer.entity(wk.meta.ir.unwrap()),
        Err(SizeStop::Unsized(Unsized::Opaque, None))
    ));
}

#[test]
fn rust_style_enum_niche_and_reorder_layouts() {
    use dark_lang_frontend::types::layout::Sizer;

    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let core = fe.add_package("std");
    fe.add_dir_under(core, "core", std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std/core")))
        .expect("core");
    fe.set_workspace(dark_lang_frontend::workspace::Workspace::core(core));
    let app = fe.add_package("app");
    let src = "\
use std.core.base
use std.core.option.{ Option }
use std.core.ptr.{ Ptr }
use std.core.slice.{ Slice }
use std.core.str.{ str }

@repr(packed)
TypeRef :: struct { index: u31 }

Color :: enum { red, green, blue }
@repr(open)
OpenColor :: enum: u8 { red, green }
Tri :: enum { a, b, val(bool) }
Wrap :: enum { only(i64) }
FlatMulti :: enum { a(u8, i32), b(u16, u8) }
@repr(c)
MaybeBoolC :: enum { none, some(bool) }
@repr(c)
PairC :: enum { none, both(u8, i32) }
Pair :: enum { none, both(u8, i32) }
@repr(packed)
BitPacked :: struct { a: UInt(3), b: UInt(5), c: u8 }

OptPtr :: Option(Ptr(i32))
OptOptPtr :: Option(Option(Ptr(i32)))
OptSlice :: Option(Slice(u8))
OptStr :: Option(str)
OptNzU32 :: Option(NonZero(u32))
OptNzI32 :: Option(NonZero(i32))
OptWithin :: Option(u8 within 0..=10)
OptBool :: Option(bool)
OptOptBool :: Option(Option(bool))
OptOptOptBool :: Option(Option(Option(bool)))
OptTupleBool :: Option((i64, bool))
OptColor :: Option(Color)
OptOpenColor :: Option(OpenColor)
OptI64 :: Option(i64)
OptOptI64 :: Option(Option(i64))
OptTypeRef :: Option(TypeRef)
";
    let file = fe.add_file(app, "main.dk", src);
    let imp = fe.key(UnitId::File(file), FileStage::Imported);
    assert!(matches!(fe.run(&[imp]), Outcome::Done));
    let keys: Vec<_> = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .filter(|&e| {
            let ent = fe.session.entities.get(e);
            ent.file == file && matches!(ent.kind, EntityKind::Struct | EntityKind::Enum | EntityKind::Constant)
        })
        .map(|e| fe.key(UnitId::Entity(e), EntityStage::Sized))
        .collect();
    assert!(matches!(fe.run(&keys), Outcome::Done));
    let report = consumer.take();
    assert!(report.is_empty(), "{report}");

    let sz = |name: &str| {
        let l = fe.session.entities.layout(entity(&fe, file, name)).unwrap_or_else(|| panic!("{name} sized"));
        (l.size, l.align)
    };
    let sizer = Sizer::eager(&fe.session, fe.sched.stages());
    let _ = sizer;

    // Non-null aligned pointers: alignment-derived niches `0..alignOf(T)` (`Ptr(i32)` has 4 niches -> nested Option stays 8B!)
    assert_eq!(sz("OptPtr"), (8, 8));
    assert_eq!(sz("OptOptPtr"), (8, 8));
    // `Slice` and `str` wrap 1D `memref<?xT>` (5-word descriptor = 40 B; null aligned-ptr niche -> `Option` stays 40 B!)
    assert_eq!(sz("OptSlice"), (40, 8));
    assert_eq!(sz("OptStr"), (40, 8));
    // NonZero & restricted `within` integers: zero-overhead niche
    assert_eq!(sz("OptNzU32"), (4, 4));
    assert_eq!(sz("OptNzI32"), (4, 4));
    assert_eq!(sz("OptWithin"), (1, 1));
    // `bool` (254 niches) and nested `Option(Option(Option(bool)))`
    assert_eq!(sz("OptBool"), (1, 1));
    assert_eq!(sz("OptOptBool"), (1, 1));
    assert_eq!(sz("OptOptOptBool"), (1, 1));
    // Niche borrowed from field inside tuple
    assert_eq!(sz("OptTupleBool"), (16, 8));
    // Fieldless enum niche vs `@repr(open)` (no niche!)
    assert_eq!(sz("OptColor"), (1, 1));
    assert_eq!(sz("OptOpenColor"), (2, 1));
    // Tagged `Option(i64)` (16B) donates its tag niche to `Option(Option(i64))` (still 16B!)
    assert_eq!(sz("OptI64"), (16, 8));
    assert_eq!(sz("OptOptI64"), (16, 8));
    // Single-field `@repr(packed)` `TypeRef { index: u31 }` donates its spare bit to `Option(TypeRef)` (4B!)
    assert_eq!(sz("OptTypeRef"), (4, 4));
    // Multi-unit-variant niche, tagless single-variant, flattened multi-variant, and `reorder` single-data
    assert_eq!(sz("Tri"), (1, 1));
    assert_eq!(sz("Wrap"), (8, 8));
    assert_eq!(sz("Pair"), (8, 4));
    assert_eq!(sz("FlatMulti"), (8, 4));
    // `@repr(c)` opts out of niche and reorder; `@repr(packed)` stays decoupled bit-packed integer
    assert_eq!(sz("MaybeBoolC"), (2, 1));
    assert_eq!(sz("PairC"), (12, 4));
    assert_eq!(layout(&fe, file, "BitPacked"), (2, 2, vec![0, 3, 8]));
}

#[test]
fn generic_extension_static_methods_and_constants_fold_at_comptime() {
    use dark_lang_frontend::workspace::Workspace;

    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let core = fe.add_package("std");
    fe.set_workspace(Workspace::core(core));
    fe.add_dir_under(core, "core", std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std/core")))
        .expect("core");
    let app = fe.add_package("app");
    let src = "\
extend $T where Integer(T) {
    minVal :: fn() -> Base(T) = lowOf(Self)
    maxVal :: fn() -> Base(T) = highOf(Self)
    bitWidth :: fn() -> usize = T.Info.bits
    byteWidth :: fn() -> usize = Self.Info.bits / 8
    MIN_C :: lowOf(Self)
    MAX_C :: highOf(Self)
    BITS_C :: T.Info.bits
    pureIr :: fn() -> Base(T) {
        return #ir(!U = Base(T)) {
            %z = arith.constant 42 : U
            scf.yield %z : U
        }
    }

    impureIr :: fn() -> Base(T) {
        return #ir(!U = Base(T)) {
            %one = arith.constant 1 : i64
            %p = llvm.alloca %one x U : (i64) -> !llvm.ptr
            %v = llvm.load %p : !llvm.ptr -> U
            scf.yield %v : U
        }
    }
}

I8_MIN :: i8.minVal()
I8_MAX :: i8.maxVal()
U8_MAX :: u8.maxVal()
I32_BITS :: i32.bitWidth()
U16_BYTES :: u16.byteWidth()
I32_PURE_IR :: i32.pureIr()
C_I8_MIN :: i8.MIN_C
C_U8_MAX :: u8.MAX_C
C_I64_BITS :: i64.BITS_C
Buf :: [i32.byteWidth()]u8
";
    let file = fe.add_file(app, "main.dk", src);
    assert!(matches!(fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]), Outcome::Done));
    let consts: Vec<_> = ["I8_MIN", "I8_MAX", "U8_MAX", "I32_BITS", "U16_BYTES", "I32_PURE_IR", "C_I8_MIN", "C_U8_MAX", "C_I64_BITS", "Buf"]
        .iter()
        .map(|name| fe.key(UnitId::Entity(entity(&fe, file, name)), EntityStage::Header))
        .collect();
    assert!(matches!(fe.run(&consts), Outcome::Done));
    let report = consumer.take();
    assert!(report.is_empty(), "expected clean fold, got:\n{report}");

    let val_of = |name: &str| match fe.session.entities.header(entity(&fe, file, name)) {
        Some(Header::Constant(v)) => v.clone(),
        other => panic!("expected constant for {name}, got {other:?}"),
    };
    assert_eq!(val_of("I8_MIN"), CtValue::Int(-128));
    assert_eq!(val_of("I8_MAX"), CtValue::Int(127));
    assert_eq!(val_of("U8_MAX"), CtValue::Int(255));
    assert_eq!(val_of("I32_BITS"), CtValue::Int(32));
    assert_eq!(val_of("U16_BYTES"), CtValue::Int(2));
    assert_eq!(val_of("I32_PURE_IR"), CtValue::Int(42));
    assert_eq!(val_of("C_I8_MIN"), CtValue::Int(-128));
    assert_eq!(val_of("C_U8_MAX"), CtValue::Int(255));
    assert_eq!(val_of("C_I64_BITS"), CtValue::Int(64));
    let buf_ty = alias(&fe, file, "Buf");
    assert!(
        matches!(ty(&fe, buf_ty), Type::Nominal { args, .. } if args.get(1) == Some(&CtValue::Int(4))),
        "expected [4]u8, got {:?}",
        ty(&fe, buf_ty)
    );

    // Static extension methods with local stack `#ir` (`llvm.alloca` / `llvm.load`) now execute directly on the DIL VM!
    let vm_file = fe.add_file(app, "vm_ir.dk", "use .main\nVM_IR :: i32.impureIr()\n");
    assert!(matches!(fe.run(&[fe.key(UnitId::File(vm_file), FileStage::Imported)]), Outcome::Done));
    let vm_key = fe.key(UnitId::Entity(entity(&fe, vm_file, "VM_IR")), EntityStage::Header);
    assert!(matches!(fe.run(&[vm_key]), Outcome::Done));
    let vm_report = consumer.take();
    assert!(vm_report.is_empty(), "expected local-stack #ir static method to run on DIL VM, got:\n{vm_report}");
}

#[test]
fn pure_ir_and_scalar_extension_methods_fold_at_comptime() {
    use dark_lang_frontend::workspace::Workspace;

    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let core = fe.add_package("std");
    fe.set_workspace(Workspace::core(core));
    fe.add_dir_under(core, "core", std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std/core")))
        .expect("core");
    let app = fe.add_package("app");
    let src = r#"
SWAP_U16 :: (0x1234u16).byteSwap()
SWAP_ASC :: 0x1234.(u16).byteSwap()
ONES_U32 :: (255u32).countOnes()
TZ_U32 :: (16u32).trailingZeros()
LZ_U8 :: (1u8).leadingZeros()
LZ_U128 :: (1u128).leadingZeros()
WRAP_U8 :: (300u32).to(u8, .wrap)
WIDEN_I64 :: (-42i32).to(i64)
WIDEN_U32 :: (200u8).to(u32)
CHAINED :: (0x1234u16).byteSwap().countOnes()
FMA_F64 :: (2.0).fma(3.0, 4.0)
DIRECT_IR :: #ir(%x = 0x1234u16, !U = u16) -> u16 {
    %r = math.bswap %x : U
    scf.yield %r : U
}
Buf :: [(16u32).trailingZeros()]u8

helper :: fn(x: u16) -> usize {
    y: u16 = x.byteSwap()
    return y.countOnes()
}
FROM_FN :: helper(0x1234u16)
"#;
    let file = fe.add_file(app, "main.dk", src);
    assert!(matches!(fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]), Outcome::Done));
    let names = [
        "SWAP_U16",
        "SWAP_ASC",
        "ONES_U32",
        "TZ_U32",
        "LZ_U8",
        "LZ_U128",
        "WRAP_U8",
        "WIDEN_I64",
        "WIDEN_U32",
        "CHAINED",
        "FMA_F64",
        "DIRECT_IR",
        "Buf",
        "FROM_FN",
    ];
    let keys: Vec<_> = names
        .iter()
        .map(|name| fe.key(UnitId::Entity(entity(&fe, file, name)), EntityStage::Header))
        .collect();
    assert!(matches!(fe.run(&keys), Outcome::Done));
    let report = consumer.take();
    assert!(report.is_empty(), "expected clean fold for pure #ir & scalar methods, got:\n{report}");

    let val_of = |name: &str| match fe.session.entities.header(entity(&fe, file, name)) {
        Some(Header::Constant(v)) => v.clone(),
        other => panic!("expected constant for {name}, got {other:?}"),
    };
    assert_eq!(val_of("SWAP_U16"), CtValue::Int(0x3412));
    assert_eq!(val_of("SWAP_ASC"), CtValue::Int(0x3412));
    assert_eq!(val_of("ONES_U32"), CtValue::Int(8));
    assert_eq!(val_of("TZ_U32"), CtValue::Int(4));
    assert_eq!(val_of("LZ_U8"), CtValue::Int(7));
    assert_eq!(val_of("LZ_U128"), CtValue::Int(127));
    assert_eq!(val_of("WRAP_U8"), CtValue::Int(44));
    assert_eq!(val_of("WIDEN_I64"), CtValue::Int(-42));
    assert_eq!(val_of("WIDEN_U32"), CtValue::Int(200));
    assert_eq!(val_of("CHAINED"), CtValue::Int(5));
    assert_eq!(val_of("FMA_F64"), CtValue::float(10.0));
    assert_eq!(val_of("DIRECT_IR"), CtValue::Int(0x3412));
    assert_eq!(val_of("FROM_FN"), CtValue::Int(5));
    let buf_ty = alias(&fe, file, "Buf");
    assert!(
        matches!(ty(&fe, buf_ty), Type::Nominal { args, .. } if args.get(1) == Some(&CtValue::Int(4))),
        "expected [4]u8, got {:?}",
        ty(&fe, buf_ty)
    );

    // `cf.assert` trap inside `#ir` must fail cleanly with `E305` (`ComptimeFailed`).
    let trap_src = r#"
TRAP :: #ir(%ok = false) -> i32 {
    cf.assert %ok, "boom at comptime"
    %z = arith.constant 0 : i32
    scf.yield %z : i32
}
"#;
    let trap_file = fe.add_file(app, "trap.dk", trap_src);
    assert!(matches!(fe.run(&[fe.key(UnitId::File(trap_file), FileStage::Imported)]), Outcome::Done));
    let trap_key = fe.key(UnitId::Entity(entity(&fe, trap_file, "TRAP")), EntityStage::Header);
    assert!(matches!(fe.run(&[trap_key]), Outcome::Done));
    let trap_report = consumer.take();
    assert!(
        trap_report.contains("E305")
            && trap_report.contains("boom at comptime")
            && !trap_report.contains("__fold_ir$"),
        "expected clean E305 with assertion message for trapped #ir, got:\n{trap_report}"
    );

    // Method `where` constraint violation (`u7` bits % 8 != 0) must fail cleanly.
    let where_file = fe.add_file(app, "bad_where.dk", "BAD_SWAP :: (5u7).byteSwap()\n");
    assert!(matches!(fe.run(&[fe.key(UnitId::File(where_file), FileStage::Imported)]), Outcome::Done));
    let where_key = fe.key(UnitId::Entity(entity(&fe, where_file, "BAD_SWAP")), EntityStage::Header);
    assert!(matches!(fe.run(&[where_key]), Outcome::Done));
    let where_report = consumer.take();
    assert!(
        !where_report.is_empty(),
        "expected error for (5u7).byteSwap() violating where constraint"
    );
}
