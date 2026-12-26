//! Integration tests for compiler-tracked uninitialized buffers (`buf: [N]T = _`),
//! `out []T` slice parameter mode, return-region initialized prefixes (`-> []T from(dst)`),
//! and the backing `std.core.mem.Uninit(T)` layout guarantees.

use dark_lang_diagnostics::consumer::StringConsumer;
use dark_lang_dil::vm::{Value, Vm};
use dark_lang_frontend::ids::EntityId;
use dark_lang_frontend::lower::lower;
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{EntityStage, FileStage, UnitId};
use dark_lang_frontend::workspace::Workspace;

fn check_diags(src: &str) -> String {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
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
    let bodies: Vec<_> = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .filter(|&e| {
            let ent = fe.session.entities.get(e);
            ent.file == file && matches!(ent.kind, EntityKind::Function(_))
        })
        .map(|e| fe.key(UnitId::Entity(e), EntityStage::Body))
        .collect();
    let _ = fe.run(&bodies);
    consumer.take()
}

fn run_main(src: &str) -> Result<Value, String> {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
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
fn uninit_wildcard_and_out_slice_end_to_end() {
    let src = r#"
mem :: use std.core.mem
cio :: use std.core.io
use std.core.fmt.{ bufPrint }
use std.core.mem.{ Uninit, sizeOf, alignOf }

@borrows(dst)
fillSeq :: fn(dst: out []i32, count: usize) -> []i32 {
    n := if count < dst.len() { count } else { dst.len() }
    i := 0usize
    while i < n {
        dst[i] = (i * 10 + 1).to(i32)
        i = i +% 1
    }
    return unsafe { dst.sliceUnchecked(0usize, n) }
}

@borrows(dst)
forwardFill :: fn(dst: out []i32, count: usize) -> []i32 {
    if dst.isEmpty() {
        return Slice(i32).empty()
    }
    return fillSeq(out dst, count)
}

main :: fn() -> i64 {
    // 1. `_` uninitialized stack buffer + `mem.fill` & `mem.copyInto`
    buf: [32]u8 = _
    stars := mem.fill(out buf, 42u8)
    if stars.len() != 32 || stars[0] != 42u8 || stars[31] != 42u8 { return 1 }

    dst: [16]u8 = _
    copied := mem.copyInto(out dst, "dark".asBytes())
    if copied.len() != 4 || copied[0] != 'd' || copied[3] != 'k' { return 2 }

    // 2. User-defined `out []T -> []T from(dst)` and forwarding
    nums: [8]i32 = _
    seq := forwardFill(out nums, 5usize)
    if seq.len() != 5 || seq[0] != 1 || seq[4] != 41 { return 3 }

    // 3. `bufPrint` with `buf: [N]u8 = _`
    fmtBuf: [64]u8 = _
    match bufPrint(out fmtBuf, f"seq={seq[2]}") {
        .some(s) => if s != "seq=21" { return 4 },
        .none => return 5,
    }

    // 4. `Vec.spareCapacity()` (`Slice(Uninit(u8))`) coerced directly to `out []u8`
    v := Vec(u8).withCapacity(16)
    r := cio.Reader.fromStr("hello world")
    spare := v.spareCapacity()
    got := match r.read(out spare) {
        .ok(sl) => sl,
        .err(_) => return 6,
    }
    if got.len() != 11 { return 7 }
    unsafe { v.setLen(got.len()) }
    if v.len() != 11 || v[0] != 'h' || v[10] != 'd' { return 8 }

    // 5. Internal `Uninit(T)` layout guarantees: same size/align, no drop, no niche, all bits valid
    if sizeOf(Uninit(bool)) != 1 || alignOf(Uninit(i64)) != 8 { return 9 }
    if Uninit(Box(i32)).Info.flags.needsDrop { return 10 }
    if !Uninit(bool).Info.flags.allBitsValid || !Uninit(bool).Info.flags.zeroValid { return 11 }
    if sizeOf(Option(Uninit(bool))) != 2 { return 12 }

    // 8. Generic `out []T` coercion from `Slice(Uninit(E))` (`mem.fill(out spare, ...)`)
    v2 := Vec(u8).withCapacity(6)
    spare2 := v2.spareCapacity()
    filledSpare := mem.fill(out spare2, 9u8)
    if filledSpare.len() < 6 || filledSpare[0] != 9u8 || filledSpare[5] != 9u8 { return 13 }

    return 0
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(0));
}

#[test]
fn uninit_wildcard_and_out_slice_safety_diagnostics() {
    // 1. `x := _` requires an explicit type
    let d1 = check_diags("main :: fn() { x := _ }");
    assert!(
        d1.contains("write an explicit type"),
        "expected missing type diagnostic for `x := _`, got:\n{d1}"
    );

    // 2. Reading an uninitialized `buf: [16]u8 = _` local directly is rejected
    let d2 = check_diags(
        r#"
main :: fn() -> u8 {
    buf: [16]u8 = _
    return buf[0]
}
"#,
    );
    assert!(
        d2.contains("cannot read uninitialized `buf`"),
        "expected uninit read error for `buf`, got:\n{d2}"
    );

    // 3. `buf` stays uninitialized after a partial `out []u8` call (only the returned view is readable!)
    let d3 = check_diags(
        r#"
mem :: use std.core.mem
main :: fn() -> u8 {
    buf: [16]u8 = _
    _ = mem.copyInto(out buf, "hi".asBytes())
    return buf[5]
}
"#,
    );
    assert!(
        d3.contains("cannot read uninitialized `buf`"),
        "expected `buf` to remain uninitialized after `out []u8`, got:\n{d3}"
    );

    // 4. Inside a callee taking `dst: out []u8`, reading `dst[0]` without `unsafe` is rejected
    let d4 = check_diags(
        r#"
badRead :: fn(dst: out []u8) -> u8 {
    return dst[0]
}
"#,
    );
    assert!(
        d4.contains("cannot read uninitialized `out` slice `dst`"),
        "expected out-slice read error, got:\n{d4}"
    );

    // 5. Passing `dst: out []u8` to a readable `in []u8` parameter is rejected
    let d5 = check_diags(
        r#"
consume :: fn(s: []u8) -> usize = s.len()
badForward :: fn(dst: out []u8) -> usize {
    return consume(dst)
}
"#,
    );
    assert!(
        d5.contains("cannot read uninitialized `out` slice `dst`"),
        "expected out-slice forward error, got:\n{d5}"
    );

    // 6. `Vec.spareCapacity()` (`Slice(Uninit(u8))`) cannot be passed to a readable `in []u8` parameter
    let d6 = check_diags(
        r#"
consume :: fn(s: []u8) -> usize = s.len()
badSpare :: fn() -> usize {
    v := Vec(u8).withCapacity(8)
    spare := v.spareCapacity()
    return consume(spare)
}
"#,
    );
    assert!(
        !d6.is_empty(),
        "expected type mismatch passing `Slice(Uninit(u8))` to `in []u8`"
    );

    // 7. Passing an uninitialized slice header (`s: []u8 = _`) to `out []u8` is rejected
    let d7 = check_diags(
        r#"
mem :: use std.core.mem
badUninitSlice :: fn() {
    s: []u8 = _
    _ = mem.fill(out s, 1u8)
}
"#,
    );
    assert!(
        d7.contains("cannot read uninitialized `s`"),
        "expected uninit slice header error, got:\n{d7}"
    );

    // 8. Indexing an uninitialized non-array (`s: []u8 = _`) on LHS (`s[0] = 1`) is rejected
    let d8 = check_diags(
        r#"
badUninitSliceWrite :: fn() {
    s: []u8 = _
    s[0] = 1u8
}
"#,
    );
    assert!(
        d8.contains("cannot read uninitialized `s`"),
        "expected uninit slice index write error, got:\n{d8}"
    );

    // 9. Reading an uninitialized local inside an `f"..."` placeholder is rejected
    let d9 = check_diags(
        r#"
badInterpUninit :: fn() -> String {
    x: i64 = _
    return f"{x}"
}
"#,
    );
    assert!(
        d9.contains("cannot read uninitialized `x`"),
        "expected uninit read inside f-string placeholder, got:\n{d9}"
    );
}

#[test]
fn a_value_of_any_type_is_filled_through_out() {
    let src = r#"
use std.core.dyn.{ Dyn }

P :: struct { a: i32, b: i32 }
E :: enum { x, y }
mkI :: fn(o: out i32) { o = 1 }
mkP :: fn(o: out P) { o = P.{ a = 1, b = 2 } }
mkE :: fn(o: out E) { o = .y }
mkT :: fn(o: out (i32, bool)) { o = (3, true) }
mkA :: fn(o: out [4]i32) { o = [1, 2, 3, 4] }
mk :: fn(o: out $T, v: T) { o = v }
Fill :: trait { fill :: fn(self, o: out i32) }
H :: struct {}
extend H: Fill { fill :: fn(self, o: out i32) { o = 5 } }

main :: fn() -> i32 {
    i: i32 = _
    mkI(out i)
    p: P = _
    mkP(&p)
    e: E = _
    mkE(out e)
    t: (i32, bool) = _
    mkT(out t)
    a: [4]i32 = _
    mkA(out a)
    g: P = _
    mk(out g, P.{ a = 3, b = 4 })
    h := H.{}
    d: Dyn(Fill) = h
    j: i32 = _
    d.fill(out j)
    w: [2]P = _
    w[0] = P.{ a = 1, b = 2 }
    mkP(out w[1])
    r: [3]i32 = _
    n := 0usize
    while n < 3 {
        r[n] = 1
        n += 1
    }
    return i + p.a + g.b + j + t.0 + a[0]
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(15));
}

#[test]
fn every_return_gives_an_out_parameter_its_value() {
    let diags = check_diags(
        r#"
may :: fn(x: i32) -> Result(i32, bool) { return .ok(x) }
tried :: fn(o: out i32, x: i32) -> Result((), bool) {
    o = may(x)?
    return .ok(())
}
early :: fn(o: out i32, x: i32) {
    if x > 0 { return }
    o = 1
}
"#,
    );
    assert_eq!(diags.matches("`out` parameter `o` must be initialized before returning").count(), 2, "{diags}");
}
