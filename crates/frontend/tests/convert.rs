//! Tests for `core.convert`: `@explicit` `From` / `TryFrom`, pure `Into` / `TryInto` predicates,
//! dual-arity `.into()` / `.into(U)` and `.tryInto()` / `.tryInto(U)`, lossless numeric / `within` /
//! `NonZero` / float / SIMD widening, `isize`/`usize` portability, and fallible range checks.

use std::sync::Arc;

use dark_lang_diagnostics::consumer::StringConsumer;
use dark_lang_dil::vm::{Value, Vm};
use dark_lang_frontend::ids::EntityId;
use dark_lang_frontend::lower::lower;
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{EntityStage, FileStage, UnitId};
use dark_lang_frontend::workspace::Workspace;

fn setup(src: &str) -> (Frontend, dark_lang_frontend::ids::FileId, Arc<StringConsumer>) {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let core = fe.add_package("core");
    fe.set_workspace(Workspace::core(core));
    fe.add_dir(core, std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/core")))
        .expect("the core library");
    let app = fe.add_package("app");
    let file = fe.add_file(app, "main.dk", src.to_owned());
    (fe, file, consumer)
}

fn check_report(src: &str) -> String {
    let (mut fe, file, consumer) = setup(src);
    assert!(matches!(fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]), Outcome::Done));
    let goals: Vec<_> = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .filter(|&e| fe.session.entities.get(e).file == file)
        .map(|e| fe.key(UnitId::Entity(e), EntityStage::Body))
        .collect();
    assert!(matches!(fe.run(&goals), Outcome::Done));
    consumer.take()
}

fn run(src: &str, args: &[Value]) -> Result<Value, String> {
    let (mut fe, file, consumer) = setup(src);
    assert!(matches!(fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]), Outcome::Done));
    let main = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let entity = fe.session.entities.get(e);
            entity.file == file
                && matches!(entity.kind, EntityKind::Function(_))
                && entity.name.is_some_and(|n| fe.session.stores.identifiers().get(n) == "main")
        })
        .expect("a main");
    let lowered = lower(&mut fe, &[main]);
    let report = consumer.take();
    let lowered = match lowered {
        Ok(p) => p,
        Err(e) => return Err(format!("{e}\n{report}")),
    };
    assert!(report.is_empty(), "unexpected diagnostics:\n{report}");
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&lowered.built).map_err(|e| format!("loads: {e}"))?;
    vm.call(&lowered.roots[0].1, args)
}

#[test]
fn user_defined_from_and_dual_arity_into_run() {
    let got = run(
        "UserId :: struct { raw: i32 }

extend UserId: From(i32) {
    from :: fn(value: move i32) -> UserId = UserId.{ raw = value }
}

extend i64: From(UserId) {
    from :: fn(value: move UserId) -> i64 = value.raw.into(i64)
}

acceptId :: fn(id: UserId) -> i32 = id.raw

main :: fn() -> i64 {
    a: UserId = 10i32.into()
    b := 20i32.into(UserId)
    c := acceptId(5i32.into())
    same: UserId = a.into()
    same2 := b.into(UserId)
    return same.into(i64) + same2.into(i64) + c.into(i64) + 7i32.into(i64)
}
",
        &[],
    );
    assert_eq!(got, Ok(Value::Int(42)));
}

#[test]
fn explicit_from_rejects_unannotated_from_method() {
    let report = check_report(
        "Token :: struct { raw: i32 }

extend Token {
    from :: fn(value: move i32) -> Token = Token.{ raw = value }
}

main :: fn() -> Token {
    return 7i32.into(Token)
}
",
    );
    assert!(!report.is_empty(), "expected @explicit From to reject inherent `from` without `: From(i32)`");
}

#[test]
fn lossless_int_float_and_simd_widening_run() {
    let got = run(
        "main :: fn() -> i64 {
    a: u8 = 200u8
    b: i16 = a.into()
    c: i64 = b.into()
    d := (-12i8).into(i32).into(i64)
    f1: f32 = 1.5f
    f2: f64 = f1.into()
    f3: f64 = 10i16.into()
    v1: i16x4 = i16x4.splat(3i16)
    v2: i32x4 = v1.into()
    v3 := v2.into(i64x4)
    lane0 := v3.get(0)
    ok := f2 == 1.5 && f3 == 10.0 && lane0 == 3i64
    return if ok { c + d } else { -1i64 }
}
",
        &[],
    );
    assert_eq!(got, Ok(Value::Int(188)));
}

#[test]
fn within_and_nonzero_provably_lossless_into_runs() {
    let got = run(
        "Small :: u32 within 0..=255
NegTiny :: i32 within (-10)..=(-1)
PosTiny :: u32 within 1..=100

main :: fn() -> i32 {
    s: Small = unsafe { Small.newUnchecked(200u32) }
    b: u8 = s.into()
    f: f16 = s.into()
    n: NegTiny = unsafe { NegTiny.newUnchecked(-5i32) }
    n8: i8 = n.into()
    nz: NonZero(i32) = n.into()
    nz64: NonZero(i64) = nz.into()
    p: PosTiny = unsafe { PosTiny.newUnchecked(42u32) }
    nzu8: NonZero(u8) = p.into()
    wide: u32 = nzu8.into()
    ok := b == 200u8 && f.into(f32) == 200.0f && n8 == -5i8 && nz64.get() == -5i64
    return if ok { wide.to(i32) } else { -1i32 }
}
",
        &[],
    );
    assert_eq!(got, Ok(Value::Int(42)));
}

#[test]
fn lossy_and_non_portable_into_rejected() {
    // Narrowing integer
    let r1 = check_report("main :: fn(x: i64) -> i32 = x.into()\n");
    assert!(!r1.is_empty(), "i64 -> i32 must not be Into");

    // Signed -> unsigned
    let r2 = check_report("main :: fn(x: i32) -> u64 = x.into()\n");
    assert!(!r2.is_empty(), "i32 -> u64 must not be Into");

    // usize -> u64 (target-dependent <= 64 disallowed)
    let r3 = check_report("main :: fn(x: usize) -> u64 = x.into()\n");
    assert!(!r3.is_empty(), "usize -> u64 must not be Into");

    // isize -> i64 (target-dependent <= 64 disallowed)
    let r4 = check_report("main :: fn(x: isize) -> i64 = x.into()\n");
    assert!(!r4.is_empty(), "isize -> i64 must not be Into");

    // u32 -> usize (assumes >= 32-bit pointer)
    let r5 = check_report("main :: fn(x: u32) -> usize = x.into()\n");
    assert!(!r5.is_empty(), "u32 -> usize must not be Into");

    // f16 <-> bf16
    let r6 = check_report("main :: fn(x: f16) -> bf16 = x.into()\n");
    assert!(!r6.is_empty(), "f16 -> bf16 must not be Into");

    // i32 -> f32 (precision loss above 2^24)
    let r7 = check_report("main :: fn(x: i32) -> f32 = x.into()\n");
    assert!(!r7.is_empty(), "i32 -> f32 must not be Into");

    // within range too wide for u8
    let r8 = check_report("TooWide :: u32 within 0..=300\nmain :: fn(x: TooWide) -> u8 = x.into()\n");
    assert!(!r8.is_empty(), "u32 within 0..=300 -> u8 must not be Into");
}

#[test]
fn usize_wider_than_64_and_bounded_usize_allowed() {
    let got = run(
        "SmallIdx :: usize within 0..=255

main :: fn() -> i32 {
    idx: usize = 99
    wideU: u128 = idx.into()
    wideI: i128 = idx.into()
    s: SmallIdx = unsafe { SmallIdx.newUnchecked(42) }
    byte: u8 = s.into()
    fromU16: usize = 1000u16.into()
    ok := wideU == 99u128 && wideI == 99i128 && fromU16 == 1000
    return if ok { byte.into(i32) } else { -1i32 }
}
",
        &[],
    );
    assert_eq!(got, Ok(Value::Int(42)));
}

#[test]
fn try_from_and_try_into_including_within_and_generic_wrapper_run() {
    let got = run(
        "Wrap :: struct($T: type) { inner: T }
WrapErr :: struct {}

// Rust issue #50133: generic TryFrom<Wrapper<T>> for T works cleanly without conflict,
// and without colliding with i32's numeric RangeError!
extend $T: TryFrom(Wrap(T)) {
    tryFrom :: fn(value: move Wrap(T)) -> Result(T, WrapErr) = .ok(value.inner)
}

Percent :: u32 within 0..=100

main :: fn() -> i32 {
    r1 := 200i32.tryInto(u8)
    r2 := 300i32.tryInto(u8)
    r3: Result(Percent, RangeError) = 50i32.tryInto()
    r4 := 150i32.tryInto(Percent)
    r5 := 0u32.tryInto(NonZero(u32))
    r6 := 7u32.tryInto(NonZero(u32))
    r7 := (10usize).tryInto(u64)
    // Infallible Into also works via .tryInto() with `never` error!
    r8 := 12i32.tryInto(i64)
    w := Wrap(i32).{ inner = 42i32 }
    r9 := w.tryInto(i32)
    ok1 := match r1 { .ok(v) => v == 200u8, .err(_) => false }
    ok2 := match r2 { .ok(_) => false, .err(_) => true }
    ok3 := match r3 { .ok(v) => v.get() == 50u32, .err(_) => false }
    ok4 := match r4 { .ok(_) => false, .err(_) => true }
    ok5 := match r5 { .ok(_) => false, .err(_) => true }
    ok6 := match r6 { .ok(v) => v.get() == 7u32, .err(_) => false }
    ok7 := match r7 { .ok(v) => v == 10u64, .err(_) => false }
    ok8 := match r8 { .ok(v) => v == 12i64, .err(_) => false }
    val := match r9 { .ok(v) => v, .err(_) => -1i32 }
    return if ok1 && ok2 && ok3 && ok4 && ok5 && ok6 && ok7 && ok8 { val } else { -1i32 }
}
",
        &[],
    );
    assert_eq!(got, Ok(Value::Int(42)));
}

#[test]
fn disjoint_within_try_into_rejected() {
    let report = check_report(
        "NegOnly :: i32 within -100..=-1
main :: fn(x: NegOnly) -> Result(u8, RangeError) = x.tryInto()
",
    );
    assert!(!report.is_empty(), "provably disjoint i32 within -100..=-1 -> u8 should be rejected");
}

#[test]
fn generic_fn_bounded_by_into_works() {
    let got = run(
        "addAsI64 :: fn(a: $A, b: $B) -> i64 where Into(A, i64) && Into(B, i64) {
    return a.into(i64) + b.into(i64)
}

main :: fn() -> i64 {
    return addAsI64(20i32, 22u16)
}
",
        &[],
    );
    assert_eq!(got, Ok(Value::Int(42)));
}

#[test]
fn arbitrary_width_integers_beyond_128_bits_into_and_try_into() {
    // Compile-time check up to 65535-bit max width + disjoint rejection
    let ok_max = check_report(
        "widenMax :: fn(a: u1024, b: i1024, c: u128) -> (u65535, i65535, i129) {
    return (a.into(), b.into(), c.into())
}
",
    );
    assert!(ok_max.is_empty(), "unexpected diagnostics on 65535-bit widening:\n{ok_max}");

    let bad_narrow = check_report("main :: fn(x: i1024) -> i256 = x.into()\n");
    assert!(!bad_narrow.is_empty(), "i1024 -> i256 must not be Into");

    let bad_sign = check_report("main :: fn(x: u256) -> i256 = x.into()\n");
    assert!(!bad_sign.is_empty(), "u256 -> i256 must not be Into");

    let bad_disjoint = check_report(
        "NegOnly :: i32 within (-100)..=(-1)
main :: fn(x: u256) -> Result(NegOnly, RangeError) = x.tryInto()
",
    );
    assert!(!bad_disjoint.is_empty(), "u256 -> i32 within (-100)..=(-1) is disjoint and must be rejected");

    // End-to-end runtime execution with i256, u256, i257, i1024, within -> u256, NonZero -> i1024, and >128-bit tryInto
    let got = run(
        "Small :: u32 within 0..=100

main :: fn() -> i32 {
    s: Small = unsafe { Small.newUnchecked(42u32) }
    s256: u256 = s.into()
    s257: i257 = s256.into()
    nz: NonZero(i32) = unsafe { NonZero(i32).newUnchecked(-7i32) }
    nz1024: i1024 = nz.into()
    idx: usize = 99
    idx256: u256 = idx.into()
    big: i256 = (1i256 << 200i256)
    // 2^200 overflows i128, but fits in u256
    r_ovf := big.tryInto(i128)
    r_fit := big.tryInto(u256)
    neg_big: i256 = -1i256
    r_neg := neg_big.tryInto(u256)
    r_back := s257.tryInto(i32)
    r_nz := nz1024.tryInto(i32)
    ok1 := match r_ovf { .ok(_) => false, .err(_) => true }
    ok2 := match r_fit { .ok(v) => v == (1u256 << 200u256), .err(_) => false }
    ok3 := match r_neg { .ok(_) => false, .err(_) => true }
    ok4 := match r_nz { .ok(v) => v == -7i32, .err(_) => false }
    ok5 := idx256 == 99u256
    val := match r_back { .ok(v) => v, .err(_) => -1i32 }
    return if ok1 && ok2 && ok3 && ok4 && ok5 { val } else { -1i32 }
}
",
        &[],
    );
    assert_eq!(got, Ok(Value::Int(42)));
}

#[test]
fn trait_qualified_assoc_projection_explicit_inferred_and_generic() {
    let src = "
@copy ParseErr :: struct { pos: i32 }
@copy WrapErr  :: struct { code: i32 }
@copy TextTag  :: struct { raw: i32 }
@copy Wrap     :: struct($T: type) { inner: T }

// Explicit associated type `Error :: ParseErr` scoped to `TryFrom(TextTag)`
extend i32: TryFrom(TextTag) {
    Error :: ParseErr
    tryFrom :: fn(value: move TextTag) -> Result(i32, ParseErr) {
        if value.raw < 0i32 {
            return .err(ParseErr.{ pos = -value.raw })
        }
        return .ok(value.raw)
    }
}

// Omitted `Error` -> witness-inferred as `WrapErr` scoped to `TryFrom(Wrap(T))`
extend $T: TryFrom(Wrap(T)) {
    tryFrom :: fn(value: move Wrap(T)) -> Result(T, WrapErr) = .ok(value.inner)
}

// General parameterized trait with an associated `Output` type
Combine :: trait($Rhs: type) {
    Output: type
    combine :: fn(self, rhs: Rhs) -> Self.Output
}

@copy Boxed :: struct { n: i32 }

extend Boxed: Combine(i32) {
    Output :: i64
    combine :: fn(self, rhs: i32) -> i64 = self.n.to(i64) + rhs.to(i64)
}

extend Boxed: Combine(Boxed) {
    combine :: fn(self, rhs: Boxed) -> Boxed = Boxed.{ n = self.n + rhs.n }
}

join :: fn(a: $A, b: $B) -> Combine(A, B).Output where Combine(A, B) = a.combine(b)

// Zero-arg trait disambiguation: `Dual` conforms to both `Alpha` and `Beta` with distinct `Item` types
Alpha :: trait {
    Item: type
    alpha :: fn(self) -> Self.Item
}

Beta :: trait {
    Item: type
    beta :: fn(self) -> Self.Item
}

@copy Dual :: struct { v: i32 }

extend Dual: Alpha {
    Item :: i32
    alpha :: fn(self) -> i32 = self.v
}

extend Dual: Beta {
    Item :: bool
    beta :: fn(self) -> bool = self.v > 0i32
}

main :: fn() -> i32 {
    // Same destination `i32`, three distinct `TryFrom(i32, Src).Error` types
    e1: TryFrom(i32, TextTag).Error = ParseErr.{ pos = 7i32 }
    e2: TryFrom(i32, Wrap(i32)).Error = WrapErr.{ code = 3i32 }
    e3: TryFrom(i32, i64).Error = RangeError.{}
    _ = e3

    t_err := TextTag.{ raw = -5i32 }.tryInto(i32)
    t_pos := match t_err { .ok(_) => 0i32, .err(p) => p.pos }
    w_ok := Wrap(i32).{ inner = 10i32 }.tryInto(i32)
    w_val := match w_ok { .ok(v) => v, .err(_) => 0i32 }

    // Parameterized `Combine(A, B).Output` in generic return signature
    b1 := Boxed.{ n = 4i32 }
    b2 := Boxed.{ n = 6i32 }
    sum64: Combine(Boxed, i32).Output = join(b1, 2i32)
    sumBox: Combine(Boxed, Boxed).Output = join(b1, b2)

    // Zero-arg trait disambiguation: `Alpha(Dual).Item` vs `Beta(Dual).Item`
    d := Dual.{ v = 1i32 }
    ai: Alpha(Dual).Item = d.alpha()
    bi: Beta(Dual).Item = d.beta()

    bonus := if bi { ai } else { 0i32 }
    return e1.pos + e2.code + t_pos + w_val + sum64.to(i32) + sumBox.n + bonus
}
";
    let got = run(src, &[]);
    // 7 + 3 + 5 + 10 + 6 + 10 + 1 = 42
    assert_eq!(got, Ok(Value::Int(42)));
}

#[test]
fn ambiguous_unqualified_assoc_suggests_trait_qualification() {
    let report = check_report(
        "Alpha :: trait {
    Item: type
    alpha :: fn(self) -> Self.Item
}

Beta :: trait {
    Item: type
    beta :: fn(self) -> Self.Item
}

@copy Dual :: struct { v: i32 }

extend Dual: Alpha {
    Item :: i32
    alpha :: fn(self) -> i32 = self.v
}

extend Dual: Beta {
    Item :: bool
    beta :: fn(self) -> bool = self.v > 0i32
}

bad :: fn(x: Dual.Item) { _ = x }
",
    );
    assert!(
        report.contains("E263") && report.contains("Trait(Dual, ...).Item"),
        "expected ambiguity diagnostic suggesting trait qualification:\n{report}"
    );
}
