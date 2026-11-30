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
    let int = Type::Int { bits: 32, lanes: 1, signed: true };
    assert_eq!(ty(&fe, alias(&fe, f, "a")), &int);
    // one type, however it is written
    assert_eq!(alias(&fe, f, "a"), alias(&fe, f, "b"));
    assert_eq!(ty(&fe, alias(&fe, f, "c")), &Type::Int { bits: 32, lanes: 4, signed: true });
    assert_eq!(ty(&fe, alias(&fe, f, "d")), &Type::Mask { lanes: 1 });
    assert_eq!(ty(&fe, alias(&fe, f, "e")), &Type::Float { format: FloatFormat::F32, lanes: 1 });
    assert_eq!(ty(&fe, alias(&fe, f, "f")), &Type::Index { signed: false });
    assert_eq!(ty(&fe, alias(&fe, f, "g")), &Type::Float { format: FloatFormat::F64, lanes: 2 });
}

#[test]
fn constants_fold_operators_and_enum_variants() {
    let (fe, f, report) = headed("n :: 2 * 8 + 1\nok :: n > 16 && !false\ns :: Signedness.unsigned\nw :: SInt(n - 1)\n");
    assert!(report.is_empty(), "{report}");
    assert!(matches!(header(&fe, f, "n"), Header::Constant(CtValue::Int(17))));
    assert!(matches!(header(&fe, f, "ok"), Header::Constant(CtValue::Bool(true))));
    assert!(matches!(header(&fe, f, "s"), Header::Constant(CtValue::Variant { index: 1, .. })));
    assert_eq!(ty(&fe, alias(&fe, f, "w")), &Type::Int { bits: 16, lanes: 1, signed: true });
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
    let (fe, f, report) = headed("Opt :: enum($T: type) { none, some(T) }\nE :: enum(u8) { a = 1, b }\n");
    assert!(report.is_empty(), "{report}");
    let Header::Enum(h) = header(&fe, f, "Opt") else { panic!() };
    assert_eq!(h.variants.len(), 2);
    assert!(h.variants[0].payload.is_empty());
    assert_eq!(h.variants[1].payload.len(), 1);
    let Header::Enum(e) = header(&fe, f, "E") else { panic!() };
    // `u8` names the tag's type: no layout word is left
    assert!(e.repr.is_empty());
    assert_eq!(e.tag, Some(alias(&fe, f, "u8")));
    assert_eq!(e.variants[0].value, Some(1));
}

// MARK: Errors

#[test]
fn what_cant_be_folded_is_reported() {
    let (_, _, report) = headed(
        "a :: SInnt(32)\n\
         b :: struct { x: 3 }\n\
         Vm :: fn($N: usize) -> type { return SInt(N) }\n\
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
fn a_struct_is_reordered_unless_it_says_c() {
    let (fe, f, report) = sized(
        "S :: struct { a: u8, b: i32, c: u8 }
C :: struct(c) { a: u8, b: i32, c: u8 }
B :: struct { flag: bool, x: u8 }
",
    );
    assert!(report.is_empty(), "{report}");
    // the most aligned first, the offsets by position as written
    assert_eq!(layout(&fe, f, "S"), (8, 4, vec![4, 0, 5]));
    assert_eq!(layout(&fe, f, "C"), (12, 4, vec![0, 4, 8]));
    assert_eq!(layout(&fe, f, "B"), (2, 1, vec![0, 1]));
}

#[test]
fn a_packed_struct_is_one_integer_of_its_bits() {
    let (fe, f, report) = sized("P :: struct(packed) { a: UInt(3), b: UInt(5), c: u8 }
");
    assert!(report.is_empty(), "{report}");
    // bit offsets, from the least significant bit
    assert_eq!(layout(&fe, f, "P"), (2, 2, vec![0, 3, 8]));
}

#[test]
fn a_struct_holds_another_by_value_and_vectors_by_their_lanes() {
    let (fe, f, report) = sized(
        "Outer :: struct(c) { tag: u8, inner: Inner }
Inner :: struct(c) { x: i32, y: i32 }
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
Wide :: enum(u16) { a, b }
Big :: enum { a = 300, b }
         Maybe :: enum { none, some(i32) }
Pair :: enum { none, both(u8, i32) }
",
    );
    assert!(report.is_empty(), "{report}");
    assert_eq!(layout(&fe, f, "U").0, 4);
    assert_eq!(layout(&fe, f, "Color").0, 1);
    assert_eq!(layout(&fe, f, "Wide").0, 2);
    assert_eq!(layout(&fe, f, "Big").0, 2);
    // a tag then the payloads' storage, in C's order
    assert_eq!(layout(&fe, f, "Maybe"), (8, 4, vec![0, 4]));
    assert_eq!(layout(&fe, f, "Pair"), (12, 4, vec![0, 4]));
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
O :: struct(opaque)
         T :: struct(transparent) { a: u8, b: u8 }
M :: struct.comptime { x: u8 }
",
    );
    assert_eq!(codes(&report), ["E268"; 5], "{report}");
    // the message names the field that makes it so
    assert!(report.contains("field `t`"), "{report}");
}

#[test]
fn an_empty_struct_takes_no_room() {
    let (fe, f, report) =
        sized("Empty :: struct { }\nS :: struct(c) { a: u8, e: Empty, b: u8 }\nU :: enum { only }\nT :: enum(u8) { only }\n");
    assert!(report.is_empty(), "{report}");
    // as Rust's: size 0, alignment 1, and a field of it adds nothing
    assert_eq!(layout(&fe, f, "Empty"), (0, 1, vec![]));
    assert_eq!(layout(&fe, f, "S"), (2, 1, vec![0, 1, 1]));
    // one variant has no tag, unless one is written
    assert_eq!(layout(&fe, f, "U").0, 0);
    assert_eq!(layout(&fe, f, "T").0, 1);
}
