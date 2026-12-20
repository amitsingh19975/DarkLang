//! Runtime tests for `std.core.geom`: vectors, sizes, rectangles, insets, transforms, angles, and the custom format
//! words a type reads from `Format.custom` (`{a:rad}`).

use dark_lang_diagnostics::consumer::StringConsumer;
use dark_lang_dil::vm::{Value, Vm};
use dark_lang_frontend::ids::EntityId;
use dark_lang_frontend::lower::lower;
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{FileStage, UnitId};
use dark_lang_frontend::workspace::Workspace;

fn run_main(src: &str) -> Result<Value, String> {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    fe.session.build.info_level = dark_lang_frontend::workspace::InfoLevel::Full;
    let std_pkg = fe.add_package("std");
    fe.set_workspace(Workspace::std(std_pkg));
    fe.add_dir(
        std_pkg,
        std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std")),
    )
    .expect("std");
    let app = fe.add_package("app");
    let file = fe.add_file(app, "main.dk", src);
    let key = fe.key(UnitId::File(file), FileStage::Imported);
    assert!(matches!(fe.run(&[key]), Outcome::Done));
    let main = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let ent = fe.session.entities.get(e);
            ent.file == file
                && matches!(ent.kind, EntityKind::Function(_))
                && ent.name.map(|n| fe.session.stores.identifiers().get(n)) == Some("main")
        })
        .expect("main function");
    let lowered = lower(&mut fe, &[main]);
    let diags = consumer.take();
    let lowered = match lowered {
        Ok(p) => p,
        Err(e) => return Err(format!("lower error: {e}\n{diags}")),
    };
    if !diags.is_empty() {
        return Err(format!("diagnostics:\n{diags}"));
    }
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&lowered.built).map_err(|e| format!("loads: {e}"))?;
    vm.call(&lowered.roots[0].1, &[])
        .map_err(|e| format!("vm error: {e}"))
}

#[test]
fn vectors_add_scale_measure_and_turn() {
    let src = r#"
use std.core.geom.{ Vec2, Vec3, Vec4, Angle }
main :: fn() -> i64 {
    a := Vec2.new(3, 4)
    assert(a.length() == 5 && a.lengthSquared() == 25)
    assert(a + Vec2.one() == Vec2.new(4, 5) && a - a == Vec2.zero())
    assert(a * 2 == Vec2.new(6, 8) && 2 * a == a * 2 && a / 2 == Vec2.new(1.5, 2) && -a == Vec2.new(-3, -4))
    assert(a * Vec2.new(2, 3) == Vec2.new(6, 12))
    assert(a.normalize() == Vec2.new(0.6, 0.8) && Vec2.zero().normalize() == Vec2.zero())
    assert(a.dot(Vec2.unitX()) == 3 && Vec2.unitX().cross(Vec2.unitY()) == 1 && Vec2.unitX().perp() == Vec2.unitY())
    assert(a.lerp(Vec2.zero(), 0.5) == Vec2.new(1.5, 2) && a.distance(Vec2.zero()) == 5)
    assert(a.clamp(Vec2.zero(), Vec2.splat(3.5)) == Vec2.new(3, 3.5) && a.maxElement() == 4)
    assert(Vec2.unitX().rotate(Angle.deg(90)).round() == Vec2.unitY())
    assert((Vec2.fromAngle(Angle.deg(90)) - Vec2.unitY()).length() < 0.000001)
    assert(Vec2.new(-1.5, 2.5).floor() == Vec2.new(-2, 2) && Vec2.new(-1.5, 2.5).abs() == Vec2.new(1.5, 2.5))

    i := Vec2(i32).new(1, 2)
    assert(i + i == Vec2(i32).new(2, 4) && i.dot(i) == 5 && i * 3 == Vec2(i32).new(3, 6))

    assert(Vec3.unitX().cross(Vec3.unitY()) == Vec3.unitZ() && Vec3.new(1, 2, 2).length() == 3)
    assert(Vec3.fromVec2(a, 1).xy == a)
    q := Vec4.new(1, 2, 3, 4)
    assert(q.dot(q) == 30 && Vec4.fromVec3(Vec3.one(), 0).xyz == Vec3.one())
    assert(q.bgr == Vec3.new(3, 2, 1) && q.xxxx == Vec4.splat(1))
    assert(q.sum() == 10 && q.product() == 24 && q.minElement() == 1 && q.maxElement() == 4)
    assert(Vec3.new(1, -2, 3).abs() == Vec3.new(1, 2, 3))
    assert(Vec2.new(1, -1).reflect(Vec2.unitY()) == Vec2.new(1, 1))
    assert(Vec2.new(3, 4).project(Vec2.unitX()) == Vec2.new(3, 0))
    assert(Vec2.new(1.25, 2.75).fract().approxEq(Vec2.new(0.25, 0.75), 0.0001))

    // Direct SIMD PartialEq (int, float, mask)
    vf1: f32x4 = [1.0, 2.0, 3.0, 4.0]
    vf2: f32x4 = [1.0, 2.0, 3.0, 4.0]
    vf3: f32x4 = [1.0, 2.0, 9.0, 4.0]
    assert(vf1 == vf2 && vf1 != vf3)
    vi1: i32x4 = [10, 20, 30, 40]
    vi2: i32x4 = [10, 20, 30, 40]
    vi3: i32x4 = [10, 20, 30, 41]
    assert(vi1 == vi2 && vi1 != vi3)
    vm1: boolx4 = [true, false, true, false]
    vm2: boolx4 = [true, false, true, false]
    vm3: boolx4 = [true, true, true, false]
    assert(vm1 == vm2 && vm1 != vm3)
    return 1
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(1));
}

#[test]
fn rectangles_measure_hit_test_intersect_and_split() {
    let src = r#"
use std.core.geom.{ Vec2, Size, Rect, Insets }
main :: fn() -> i64 {
    r: Rect = .{ x = 10, y = 20, w = 100, h = 50 }
    assert(r.maxX() == 110 && r.maxY() == 70 && r.center() == Vec2.new(60, 45) && r.area() == 5000)
    assert(r.origin() == Vec2.new(10, 20) && r.size() == Size.new(100, 50) && r.end() == Vec2.new(110, 70))
    assert(r.contains(Vec2.new(10, 20)) && !r.contains(Vec2.new(110, 20)))
    assert(r.intersect(Rect.new(100, 0, 50, 50)) == .some(Rect.new(100, 20, 10, 30)))
    assert(r.intersect(Rect.new(110, 20, 5, 5)) == .none && !r.intersects(Rect.new(110, 20, 5, 5)))
    assert(r.union(Rect.new(0, 0, 5, 5)) == Rect.new(0, 0, 110, 70))
    assert(r.containsRect(r.shrink(1)) && !r.shrink(1).containsRect(r))
    assert(r.offset(Vec2.new(1, 2)) == Rect.new(11, 22, 100, 50) && r.grow(5) == Rect.new(5, 15, 110, 60))

    pad := Insets.symmetric(h = 8, v = 4)
    assert(pad.horizontal() == 16 && pad.vertical() == 8 && pad.size() == Size.new(16, 8))
    assert(r.inset(pad) == Rect.new(18, 24, 84, 42) && r.inset(pad).outset(pad) == r)

    s := r.splitLeft(30)
    assert(s.head == Rect.new(10, 20, 30, 50) && s.rest == Rect.new(40, 20, 70, 50))
    t := r.splitTop(80)
    assert(t.head == r && t.rest.isEmpty())

    assert(Rect.fromPoints(Vec2.new(5, 5), Vec2.new(1, 2)) == Rect.new(1, 2, 4, 3))
    assert(Rect.centered(Vec2.zero(), Size.square(2)) == Rect.new(-1, -1, 2, 2))
    assert(Rect.new(0.5, 0.5, 1, 1).roundOut() == Rect.new(0, 0, 2, 2))

    p := Rect(i32).new(0, 0, 7, 9)
    assert(p.center() == Vec2(i32).new(3, 4) && Size(i32).new(4, 3).area() == 12)
    return 1
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(1));
}

#[test]
fn transforms_compose_invert_and_project() {
    let src = r#"
use std.core.geom.{ Vec2, Vec3, Vec4, Rect, Affine2, Mat, Mat2, Mat3, Mat4, Angle }
near :: fn(a: Vec3, b: Vec3) -> bool = (a - b).length() < 0.00001
main :: fn() -> i64 {
    t := Affine2.scale(2, 2).then(Affine2.translate(10, 0))
    assert(t.apply(Vec2.new(1, 1)) == Vec2.new(12, 2) && t.applyVector(Vec2.new(1, 1)) == Vec2.new(2, 2))
    inv := t.invert() ?? Affine2.identity()
    assert(inv.apply(Vec2.new(12, 2)) == Vec2.new(1, 1) && t.then(inv).isIdentity())
    assert(Affine2.scale(0, 1).invert() == .none && t.determinant() == 4)
    assert(Affine2.rotate(Angle.deg(90)).apply(Vec2.unitX()).round() == Vec2.unitY())
    assert(Affine2.scale(2, 3).applyRect(Rect.new(1, 1, 1, 1)) == Rect.new(2, 3, 2, 3))

    m := Mat4.scale(Vec3.splat(2)).then(Mat4.translate(Vec3.new(1, 0, 0)))
    assert(m.applyPoint(Vec3.new(1, 1, 1)) == Vec3.new(3, 2, 2) && m.applyVector(Vec3.one()) == Vec3.splat(2))
    assert(m * Mat4.identity() == m && m.transpose().transpose() == m && m.at(0, 3) == 1)
    assert(near(Mat4.rotate(Vec3.unitZ(), Angle.deg(90)).applyPoint(Vec3.unitX()), Vec3.unitY()))
    assert(Mat4.ortho(0, 800, 600, 0, -1, 1).applyPoint(Vec3.new(400, 300, 0)) == Vec3.new(0, 0, 0.5))
    assert(near(Mat4.perspective(Angle.deg(90), 1, 1, 100).applyPoint(Vec3.new(0, 0, -1)), Vec3.zero()))
    assert(near(Mat4.lookAt(Vec3.new(0, 0, 5), Vec3.zero(), Vec3.unitY()).applyPoint(Vec3.zero()), Vec3.new(0, 0, -5)))
    assert(Mat4.fromAffine2(t).applyPoint(Vec3.new(1, 1, 0)) == Vec3.new(12, 2, 0))
    assert(m * Vec4.new(1, 1, 1, 1) == Vec4.new(3, 2, 2, 1))

    // Mat2, Mat3, Mat4 determinant, invert, trace, transpose, and rectangular Mat multiplication
    m2 := Mat2.fromCols(Vec2.new(4, 2), Vec2.new(7, 6))
    assert(m2.determinant() == 10 && m2.trace() == 10)
    m2inv := m2.invert() ?? Mat2.identity()
    assert((m2 * m2inv * Vec2.new(3, 5) - Vec2.new(3, 5)).length() < 0.0001)

    m3 := Mat3.rotate(Vec3.unitZ(), Angle.deg(90))
    assert(near(m3 * Vec3.unitX(), Vec3.unitY()))
    m3inv := m3.invert() ?? Mat3.identity()
    assert(near(m3 * m3inv * Vec3.new(1, 2, 3), Vec3.new(1, 2, 3)))

    minv := m.invert() ?? Mat4.identity()
    assert(near((m * minv).applyPoint(Vec3.new(3, 4, 5)), Vec3.new(3, 4, 5)))

    rect_a := Mat(f32, 2, 3).fromCols(Vec2.new(1, 4), Vec2.new(2, 5), Vec2.new(3, 6))
    rect_b := rect_a.transpose()
    prod := rect_a * rect_b
    assert(prod.at(0, 0) == 14 && prod.at(0, 1) == 32 && prod.at(1, 0) == 32 && prod.at(1, 1) == 77)
    return 1
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(1));
}

#[test]
fn angles_convert_and_print_in_the_unit_the_format_names() {
    let src = r#"
use std.core.geom.{ Angle, Vec2 }
use std.core.fmt.{ Format }
use std.string.{ String }
main :: fn() -> i64 {
    a := Angle.deg(90)
    assert(a.degrees() == 90 && (a.radians() - f32.PI / 2).abs() < 0.000001 && Angle.turns(0.25) == Angle.rad(f32.PI / 2))
    assert((a + a).degrees() == 180 && (a * 2).degrees() == 180 && -a < a && Angle.deg(-90).normalized().degrees() == 270)
    s: String = f"{a}|{a:deg}|{a:rad}|{a:.1rad}|{a:turns}|{a:>8.2deg}|{255:x}|{Vec2.new(1, 2)}"
    assert(s.view() == "90°|90°|1.570796rad|1.6rad|0.25turns|   90.00°|ff|(1, 2)")
    return 1
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(1));
}

#[test]
fn simd_literal_splat() {
    let src = r#"
use std.core.simd.{ Simd }

BoxVec :: struct($T: type = f32, $D: usize where D <= 4 && D > 1) {
    data: Simd(T, .fixed(D))
}

extend BoxVec($T, $D) {
    zero :: fn() -> Self = .{ data = 0 }
}

main :: fn() -> i64 {
    a: i32x4 = 42
    if a.get(0) != 42 || a.get(3) != 42 { return 1 }

    b: f32x4 = 1.5
    if b.get(0) != 1.5 || b.get(3) != 1.5 { return 2 }

    c: f32x4 = 3
    if c.get(0) != 3.0 || c.get(3) != 3.0 { return 3 }

    m: boolx4 = true
    if !m.all() { return 4 }

    mf: boolx4 = false
    if mf.any() { return 5 }

    s: Simd(f32) = 2.5
    if s.get(0) != 2.5 { return 6 }

    v := BoxVec(f32, 4).zero()
    if v.data.get(0) != 0.0 || v.data.get(3) != 0.0 { return 7 }

    // Fixed-width SIMD array literal initialization `[v0, v1, ...]`
    iv: i32x4 = [10, 20, 30, 40]
    if iv.get(0) != 10 || iv.get(1) != 20 || iv.get(2) != 30 || iv.get(3) != 40 { return 8 }

    fv: f32x4 = [1, 2.5, 3, 4.5]
    if fv.get(0) != 1.0 || fv.get(1) != 2.5 || fv.get(2) != 3.0 || fv.get(3) != 4.5 { return 9 }

    mv: boolx4 = [true, false, true, false]
    if !mv.get(0) || mv.get(1) || !mv.get(2) || mv.get(3) { return 10 }

    x: f32 = 7.0
    dv: f32x4 = [x, x + 1.0, x + 2.0, x + 3.0]
    if dv.get(0) != 7.0 || dv.get(3) != 10.0 { return 11 }

    return 0
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(0));
}

#[test]
fn anon_using_union_and_dynamic_member_swizzle() {
    let src = r#"
use std.core.simd.{ Simd }

Packet :: struct {
    header: u32
    using union {
        raw: u32
        using struct { lo: u16, hi: u16 }
    }
}

OverlayVec4 :: struct($T: type = f32) {
    using union {
        data: Simd(T, .fixed(4))
        using struct { x: T, y: T, z: T, w: T }
        using struct { r: T, g: T, b: T, a: T }
    }
}

laneIndex :: fn(ch: u8) -> i64 {
    if ch == 120 || ch == 114 { return 0 }
    if ch == 121 || ch == 103 { return 1 }
    if ch == 122 || ch == 98  { return 2 }
    if ch == 119 || ch == 97  { return 3 }
    return -1
}

isValidSwizzle :: fn(dims: usize, name: str) -> bool {
    n := name.len()
    if n < 1 || n > 4 { return false }
    i: usize = 0
    while i < n {
        idx := laneIndex(name.asBytes()[i])
        if idx < 0 || idx >= dims.to(i64) { return false }
        i += 1
    }
    return true
}

isValidSingleSwizzle :: fn(dims: usize, name: str) -> bool = name.len() == 1 && isValidSwizzle(dims, name)

SwizzleRet :: fn($T: type, $D: usize, $name: str) -> type {
    #if name.len() == 1 {
        return T
    } else {
        return SwizVec(T, name.len())
    }
}

SwizVec :: struct($T: type = f32, $D: usize where D <= 4 && D > 1) {
    data: Simd(T, .fixed(D))
}

extend SwizVec($T, $D): DynamicMember {}

extend SwizVec($T, $D) {
    getMember :: fn(self, $name: str) -> SwizzleRet(T, D, name) where isValidSwizzle(D, name) {
        #if name.len() == 1 {
            idx :: laneIndex(name.asBytes()[0]).to(usize)
            return self.data.get(idx)
        } else #if name.len() == 2 {
            i0 :: laneIndex(name.asBytes()[0]).to(usize)
            i1 :: laneIndex(name.asBytes()[1]).to(usize)
            return SwizVec(T, 2).{ data = [self.data.get(i0), self.data.get(i1)] }
        } else #if name.len() == 3 {
            i0 :: laneIndex(name.asBytes()[0]).to(usize)
            i1 :: laneIndex(name.asBytes()[1]).to(usize)
            i2 :: laneIndex(name.asBytes()[2]).to(usize)
            return SwizVec(T, 3).{ data = [self.data.get(i0), self.data.get(i1), self.data.get(i2)] }
        } else {
            i0 :: laneIndex(name.asBytes()[0]).to(usize)
            i1 :: laneIndex(name.asBytes()[1]).to(usize)
            i2 :: laneIndex(name.asBytes()[2]).to(usize)
            i3 :: laneIndex(name.asBytes()[3]).to(usize)
            return SwizVec(T, 4).{ data = [self.data.get(i0), self.data.get(i1), self.data.get(i2), self.data.get(i3)] }
        }
    }

    setMember :: fn(inout self, $name: str, val: T) where isValidSingleSwizzle(D, name) {
        idx :: laneIndex(name.asBytes()[0]).to(usize)
        self.data = self.data.with(idx, val)
    }
}

main :: fn() -> i64 {
    p := Packet.{}
    p.header = 7
    p.raw = 0x0002_0001u32
    if p.header != 7 { return 1 }
    if p.lo != 1u16 || p.hi != 2u16 { return 2 }
    p.lo = 0x0005u16
    if p.raw != 0x0002_0005u32 { return 3 }

    v4 := OverlayVec4(f32).{}
    v4.data = [1.0, 2.0, 3.0, 4.0]
    if v4.x != 1.0 || v4.y != 2.0 || v4.z != 3.0 || v4.w != 4.0 { return 4 }
    if v4.r != 1.0 || v4.a != 4.0 { return 5 }
    v4.y = 9.0
    if v4.data.get(1) != 9.0 { return 6 }

    v := SwizVec(f32, 4).{ data = [10.0, 20.0, 30.0, 40.0] }
    if v.x != 10.0 || v.y != 20.0 || v.z != 30.0 || v.w != 40.0 { return 7 }
    yx := v.yx
    if yx.x != 20.0 || yx.y != 10.0 { return 8 }
    bgr := v.bgr
    if bgr.x != 30.0 || bgr.y != 20.0 || bgr.z != 10.0 { return 9 }
    xxyy := v.xxyy
    if xxyy.x != 10.0 || xxyy.y != 10.0 || xxyy.z != 20.0 || xxyy.w != 20.0 { return 10 }
    v.y = 99.0
    if v.y != 99.0 || v.data.get(1) != 99.0 { return 11 }

    return 0
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(0));
}

#[test]
fn extend_type_function_specialization_and_reverse_memo() {
    let src = r#"
use std.core.simd.{ Simd, SimdLanes }

// 1. Structural type-function specialization
Pair :: struct($A: type, $B: type) { a: A, b: B }
SamePair :: fn($T: type) -> type = Pair(T, T)

extend SamePair($T) {
    bothEqual :: fn(self) -> bool where PartialEq(T) = self.a == self.b
}

// 2. Stdlib type functions (`Simd`, `SInt`) via automatic reverse-memo
extend Simd($T, .fixed($D)) {
    laneCount :: fn(self) -> usize = D.to(usize)
    firstLane :: fn(self) -> T = self.get(0)
}

extend Simd(f32, .fixed(4)) {
    f32x4Tag :: fn(self) -> i64 = 324
}

extend SInt($Bits) {
    signedBits :: fn(self) -> usize = Bits
}

// 3. Branching user type function via automatic reverse-memo
ScalarInt :: fn($Bits: usize, $Signed: bool) -> type {
    if Signed {
        return SInt(Bits)
    } else {
        return UInt(Bits)
    }
}

extend ScalarInt($Bits, false) {
    unsignedTag :: fn(self) -> usize = Bits + 1000
}

extend ScalarInt($Bits, $Signed) {
    scalarBits :: fn(self) -> usize = Bits
}

// 4. Arithmetic + branching user type function via automatic reverse-memo
Buf :: fn($T: type, $N: usize) -> type {
    if N <= 4 {
        return [N]T
    } else {
        return [N * 2]T
    }
}

extend Buf($T, $N) {
    bufN :: fn(self) -> usize = N
}

extend Buf(f32, 3) {
    isF32x3Buf :: fn(self) -> bool = true
}

main :: fn() -> i64 {
    p := Pair(i32, i32).{ a = 7, b = 7 }
    if !p.bothEqual() { return 1 }

    v: Simd(f32, .fixed(4)) = [1.5, 2.5, 3.5, 4.5]
    if v.laneCount() != 4 { return 2 }
    if v.firstLane() != 1.5 { return 3 }
    if v.f32x4Tag() != 324 { return 4 }

    iv: Simd(i32, .fixed(2)) = [10, 20]
    if iv.laneCount() != 2 { return 5 }
    if iv.firstLane() != 10 { return 6 }

    x: i16 = 5
    if x.signedBits() != 16 { return 7 }

    u: ScalarInt(32, false) = 99
    if u.unsignedTag() != 1032 { return 8 }
    if u.scalarBits() != 32 { return 9 }

    s: ScalarInt(16, true) = 5
    if s.scalarBits() != 16 { return 10 }

    b3: Buf(f32, 3) = [1.0, 2.0, 3.0]
    if b3.bufN() != 3 { return 11 }
    if !b3.isF32x3Buf() { return 12 }

    b5: Buf(i32, 5) = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    if b5.bufN() != 5 { return 13 }

    return 0
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(0));
}

#[test]
fn vec_and_mat_bounded_index_read_write_and_oob_rejection() {
    let src = r#"
use std.core.geom.{ Vec2, Vec3, Vec4, Mat, Mat2, Mat3, Mat4 }

main :: fn() -> i64 {
    v2 := Vec2.new(10.0, 20.0)
    assert(v2[0] == 10.0 && v2[1] == 20.0)
    v2[1] = 25.0
    assert(v2.y == 25.0)

    v3 := Vec3.new(1.0, 2.0, 3.0)
    assert(v3[0] == 1.0 && v3[1] == 2.0 && v3[2] == 3.0)
    v3[2] = 9.0
    assert(v3.z == 9.0)

    v4 := Vec4.new(4.0, 5.0, 6.0, 7.0)
    assert(v4[0] == 4.0 && v4[3] == 7.0)
    v4[3] = 42.0
    assert(v4.w == 42.0)

    m2 := Mat2.fromCols(Vec2.new(1.0, 2.0), Vec2.new(3.0, 4.0))
    assert(m2[0, 0] == 1.0 && m2[1, 0] == 2.0 && m2[0, 1] == 3.0 && m2[1, 1] == 4.0)
    m2[1, 0] = 99.0
    assert(m2.at(1, 0) == 99.0)

    m3 := Mat3.identity()
    assert(m3[0, 0] == 1.0 && m3[2, 2] == 1.0 && m3[1, 2] == 0.0)
    m3[1, 2] = 7.0
    assert(m3[1, 2] == 7.0)

    m4 := Mat4.translate(Vec3.new(10.0, 20.0, 30.0))
    assert(m4[0, 3] == 10.0 && m4[1, 3] == 20.0 && m4[2, 3] == 30.0 && m4[3, 3] == 1.0)
    m4[2, 3] = 55.0
    assert(m4[2, 3] == 55.0)

    rm := Mat(f32, 2, 3).fromCols(Vec2.new(1.0, 4.0), Vec2.new(2.0, 5.0), Vec2.new(3.0, 6.0))
    assert(rm[0, 0] == 1.0 && rm[1, 2] == 6.0)
    rm[1, 2] = 88.0
    assert(rm[1, 2] == 88.0)

    return 0
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(0));

    let oob_vec2 = r#"
use std.core.geom.{ Vec2 }
main :: fn() -> i64 {
    v := Vec2.new(1.0, 2.0)
    _ = v[2]
    return 0
}
"#;
    assert!(run_main(oob_vec2).is_err(), "Vec2[2] must be rejected at compile time (u1)");

    let oob_vec3 = r#"
use std.core.geom.{ Vec3, Mat }
main :: fn() -> i64 {
    v := Vec3.new(1.0, 2.0, 3.0)
    _ = v[3]
    return 0
}
"#;
    assert!(run_main(oob_vec3).is_err(), "Vec3[3] must be rejected at compile time (u2 within 0..=2)");

    let oob_vec4 = r#"
use std.core.geom.{ Vec4 }
main :: fn() -> i64 {
    v := Vec4.new(1.0, 2.0, 3.0, 4.0)
    _ = v[4]
    return 0
}
"#;
    assert!(run_main(oob_vec4).is_err(), "Vec4[4] must be rejected at compile time (u2)");

    let oob_mat2 = r#"
use std.core.geom.{ Mat2 }
main :: fn() -> i64 {
    m := Mat2.identity()
    _ = m[2, 0]
    return 0
}
"#;
    assert!(run_main(oob_mat2).is_err(), "Mat2[2, 0] must be rejected at compile time (u1)");

    let oob_rect_mat = r#"
use std.core.geom.{ Mat, Vec2 }
main :: fn() -> i64 {
    rm := Mat(f32, 2, 3).fromCols(Vec2.new(1.0, 4.0), Vec2.new(2.0, 5.0), Vec2.new(3.0, 6.0))
    _ = rm[0, 3]
    return 0
}
"#;
    assert!(run_main(oob_rect_mat).is_err(), "Mat(f32, 2, 3)[0, 3] must be rejected at compile time (u2 within 0..=2)");
}

#[test]
fn has_op_and_operator_traits() {
    let src = r#"
use std.core.geom.{ Vec3, Mat }

Point :: struct {
    x: i64,
    y: i64,
}

extend Point: Add {
    Output :: Self
    add :: fn(in self, rhs: in Self) -> Self = .{ x = self.x + rhs.x, y = self.y + rhs.y }
}

extend Point: Neg {
    Output :: Self
    neg :: fn(in self) -> Self = .{ x = -self.x, y = -self.y }
}

extend Point: Mul(i64) {
    Output :: Self
    mul :: fn(in self, rhs: in i64) -> Self = .{ x = self.x * rhs, y = self.y * rhs }
}

sumViaTrait :: fn(a: $T, b: T) -> T.Output where Add(T) = a + b

addViaHasOp :: fn(a: $T, b: T) -> T where hasOp(T, +) = a + b

addOrKeep :: fn(a: $T, b: T) -> T {
    #if hasOp(T, (+)) {
        return a + b
    } else {
        return a
    }
}

main :: fn() -> i64 {
    // Direct operator queries (both bare `+` and parenthesized `(+)`)
    assert(hasOp(i32, +))
    assert(hasOp(i32, (+)))
    assert(!hasOp(bool, +))
    assert(!hasOp(bool, (+)))
    assert(hasOp(i32, -))
    assert(hasOp(u32, -))
    assert(hasOp(i32, -, fixity = .prefix))
    assert(!hasOp(u32, -, fixity = .prefix))
    assert(hasOp(bool, !))
    assert(!hasOp(i32, !))
    assert(hasOp(i32, ~))
    assert(!hasOp(f32, ~))
    assert(hasOp(Vec3(f32), +))
    assert(hasOp(Vec3(f32), *, f32))
    assert(!hasOp(Vec3(f32), *, bool))
    assert(!hasOp(Vec3(f32), %))
    assert(hasOp(Vec3(f32), [], u2 within 0..=2))
    assert(!hasOp(Vec3(f32), [], bool))
    assert(hasOp(Mat(f32, 2, 3), *, Mat(f32, 3, 2)))
    assert(!hasOp(Mat(f32, 2, 3), *, Mat(f32, 2, 2)))

    // Operator traits (like PartialEq)
    assert(Add(i32))
    assert(Add(f32))
    assert(!Add(bool))
    assert(Neg(i32))
    assert(!Neg(u32))
    assert(BitAnd(i32))
    assert(!BitAnd(f32))

    // User type implementing Add / Neg / Mul(i64) gets +, -, * operators automatically
    assert(Add(Point))
    assert(Neg(Point))
    assert(Mul(Point, i64))
    assert(!Div(Point))
    assert(hasOp(Point, +))
    assert(hasOp(Point, -, fixity = .prefix))
    assert(hasOp(Point, *, i64))
    assert(!hasOp(Point, /))

    p1 := Point.{ x = 3, y = 4 }
    p2 := Point.{ x = 10, y = 20 }
    p3 := p1 + p2
    assert(p3.x == 13 && p3.y == 24)
    p4 := -p1
    assert(p4.x == -3 && p4.y == -4)
    p5 := p1 * 2.(i64)
    assert(p5.x == 6 && p5.y == 8)

    // Generic functions constrained by Add(T), hasOp(T, +), and #if hasOp(T, (+))
    assert(sumViaTrait(10, 32) == 42)
    ps := sumViaTrait(p1, p2)
    assert(ps.x == 13 && ps.y == 24)
    assert(addViaHasOp(20, 22) == 42)
    assert(addOrKeep(5, 7) == 12)
    assert(addOrKeep(true, false) == true)

    return p3.x + p5.y
}
"#;
    let res = run_main(src).unwrap_or_else(|e| panic!("has_op_and_operator_traits failed:\n{e}"));
    assert_eq!(res, Value::Int(21));

    // Reject calling `where hasOp(T, +)` with a type that lacks `+`
    let bad_has_op = r#"
addOnly :: fn(a: $T, b: T) -> T where hasOp(T, +) = a + b
main :: fn() -> i64 {
    _ = addOnly(true, false)
    return 0
}
"#;
    assert!(run_main(bad_has_op).is_err(), "addOnly(bool, bool) must be rejected by where hasOp(T, +)");

    // Reject calling `where Add(T)` with a type that lacks `Add`
    let bad_trait = r#"
sumOnly :: fn(a: $T, b: T) -> T.Output where Add(T) = a + b
main :: fn() -> i64 {
    _ = sumOnly(true, false)
    return 0
}
"#;
    assert!(run_main(bad_trait).is_err(), "sumOnly(bool, bool) must be rejected by where Add(T)");
}
