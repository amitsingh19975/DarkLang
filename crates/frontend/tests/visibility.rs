//! Integration tests for 2.3 (strict `@private` / `@private(file)` field visibility) and
//! 2.4 (stdlib field lockdown + unified `.len()` methods).

use dark_lang_diagnostics::consumer::StringConsumer;
use dark_lang_dil::vm::{Value, Vm};
use dark_lang_frontend::ids::EntityId;
use dark_lang_frontend::lower::lower;
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{EntityStage, FileStage, UnitId};
use dark_lang_frontend::workspace::Workspace;

fn check_packages(pkgs: &[(&str, &[(&str, &str)])]) -> String {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let core = fe.add_package("core");
    let std_pkg = fe.add_package("std");
    fe.add_dir(core, std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/core")))
        .expect("core");
    fe.add_dir(std_pkg, std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std")))
        .expect("std");
    fe.set_workspace(Workspace::core(core));
    let mut user_files = Vec::new();
    for &(pkg_name, files) in pkgs {
        let pkg = fe.add_package(pkg_name);
        for &(name, src) in files {
            user_files.push(fe.add_file(pkg, name, src));
        }
    }
    let keys: Vec<_> = user_files.iter().map(|&f| fe.key(UnitId::File(f), FileStage::Imported)).collect();
    assert!(matches!(fe.run(&keys), Outcome::Done));
    let bodies: Vec<_> = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .filter(|&e| {
            let ent = fe.session.entities.get(e);
            user_files.contains(&ent.file) && matches!(ent.kind, EntityKind::Function(_))
        })
        .map(|e| fe.key(UnitId::Entity(e), EntityStage::Body))
        .collect();
    let _ = fe.run(&bodies);
    consumer.take()
}

fn run_packages(pkgs: &[(&str, &[(&str, &str)])]) -> Result<Value, String> {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let core = fe.add_package("core");
    let std_pkg = fe.add_package("std");
    fe.add_dir(core, std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/core")))
        .expect("core");
    fe.add_dir(std_pkg, std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std")))
        .expect("std");
    fe.set_workspace(Workspace::core(core));
    let mut last_file = None;
    let mut user_files = Vec::new();
    for &(pkg_name, files) in pkgs {
        let pkg = fe.add_package(pkg_name);
        for &(name, src) in files {
            let f = fe.add_file(pkg, name, src);
            user_files.push(f);
            last_file = Some(f);
        }
    }
    let main_file = last_file.expect("at least one file");
    let keys: Vec<_> = user_files.iter().map(|&f| fe.key(UnitId::File(f), FileStage::Imported)).collect();
    assert!(matches!(fe.run(&keys), Outcome::Done));
    let main = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let ent = fe.session.entities.get(e);
            ent.file == main_file
                && matches!(ent.kind, EntityKind::Function(_))
                && ent.name.is_some_and(|n| fe.session.stores.identifiers().get(n) == "main")
        })
        .expect("main");
    let lowered = lower(&mut fe, &[main]);
    let report = consumer.take();
    let lowered = match lowered {
        Ok(p) => p,
        Err(e) => return Err(format!("{e}\n{report}")),
    };
    if !report.is_empty() {
        return Err(report);
    }
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&lowered.built).map_err(|e| format!("loads: {e}"))?;
    vm.call(&lowered.roots[0].1, &[])
}

#[test]
fn package_vs_file_visibility_strict_enforcement_and_schema_constructor() {
    let secret = "\
use core.base
use core.schema.{ Public }

PkgOnly :: struct {
    pubVal: i64,
    @private pkgVal: i64 = 7,
}

Vault :: struct {
    pubVal: i64,
    @private pkgVal: i64 = 10,
    @private(file) fileVal: i64 = 20,
}

extend Vault {
    new :: fn(..pub: Public(Self)) -> Self {
        return Self.{ pkgVal = 10, fileVal = 20, ..pub }
    }
    total :: fn(self) -> i64 = self.pubVal + self.pkgVal + self.fileVal
}
";
    // 1. Same-package sibling file (`peer.dk`) CAN access `@private` fields of `PkgOnly` and `Vault.pkgVal`,
    //    and CAN use `Vault.new(pubVal = ...)` + match public fields.
    let peer_ok = "\
use core.base
use core.keypath.{ KeyPath }
use .secret.{ PkgOnly, Vault }

makePkg :: fn() -> i64 {
    p := PkgOnly.{ pubVal = 3, pkgVal = 9 }
    p.pkgVal = 11
    kp := \\PkgOnly.pkgVal
    p2 := PkgOnly.{ pubVal = 4, ..p }
    pairSum := match p2 {
        PkgOnly.{ pubVal, pkgVal } => pubVal + pkgVal,
    }
    v := Vault.new(pubVal = 5)
    vaultParts := match v {
        Vault.{ pubVal = vp, pkgVal = vk } => vp + vk,
    }
    return p[kp] + pairSum + vaultParts + v.total()
}
";
    // External package (`app`) CAN use `Vault.new(pubVal = 42)`, read `pubVal`, match `Vault.{ pubVal }`,
    // and call `v.total()` cleanly end-to-end.
    let app_ok = "\
use core.base
use lib.secret.{ Vault }
use lib.peer.{ makePkg }

main :: fn() -> i64 {
    v := Vault.new(pubVal = 42)
    pv := match v {
        Vault.{ pubVal } => pubVal,
    }
    return pv + v.total() + makePkg()
}
";
    // pubVal(42) + total(72) + makePkg(11 + 4 + 11 + 5 + 10 + 35 = 76) = 190
    assert_eq!(
        run_packages(&[
            ("lib", &[("secret.dk", secret), ("peer.dk", peer_ok)]),
            ("app", &[("main.dk", app_ok)]),
        ]),
        Ok(Value::Int(190))
    );

    // 2. Same-package sibling file (`peer.dk`) CANNOT touch `@private(file)` field `Vault.fileVal`
    //    via read, write, literal (with or without naming it), `..base` update, pattern, keypath, or splice.
    let peer_bad = "\
use core.base
use core.keypath.{ KeyPath }
use .secret.{ Vault }

Other :: struct { pubVal: i64, pkgVal: i64, fileVal: i64 }
sink :: fn(pubVal: i64, pkgVal: i64, fileVal: i64) -> i64 = pubVal + pkgVal + fileVal

bad :: fn() {
    v := Vault.new(pubVal = 1)
    _ = v.fileVal
    v.fileVal = 2
    _ = Vault.{ pubVal = 1 }
    _ = Vault.{ pubVal = 1, ..v }
    if v is Vault.{ fileVal } { _ = fileVal }
    _ = \\Vault.fileVal
    _ = Other.{ ..v }
    _ = sink(..v)
}
";
    let report = check_packages(&[("lib", &[("secret.dk", secret), ("peer.dk", peer_bad)])]);
    assert!(
        report.matches("E331").count() >= 8,
        "expected >= 8 E331 errors for `@private(file)` access across sibling files, got:\n{report}"
    );

    // 3. External package (`app`) CANNOT touch `@private` package-private fields (`PkgOnly.pkgVal`) either.
    let app_bad = "\
use core.base
use core.keypath.{ KeyPath }
use lib.secret.{ PkgOnly, Vault }

bad :: fn(v: Vault) {
    _ = v.pkgVal
    _ = PkgOnly.{ pubVal = 1 }
    _ = \\PkgOnly.pkgVal
    if PkgOnly.{ pubVal = 1, pkgVal = 2 } is PkgOnly.{ pkgVal } { _ = pkgVal }
}
";
    let report = check_packages(&[
        ("lib", &[("secret.dk", secret)]),
        ("app", &[("main.dk", app_bad)]),
    ]);
    assert!(
        report.matches("E331").count() >= 4,
        "expected >= 4 E331 errors for cross-package `@private` access, got:\n{report}"
    );
}

#[test]
fn pointer_auto_deref_reaches_pointee_field_shadowed_by_private_ptr_raw() {
    let ok = "\
use core.base
use core.ptr.{ Ptr }

Boxed :: struct { raw: i64 }

readAndWrite :: fn(p: Ptr(Boxed)) -> i64 {
    unsafe {
        p.raw = p.raw + 1
        return p.raw
    }
}
";
    let report = check_packages(&[("app", &[("main.dk", ok)])]);
    assert!(report.is_empty(), "expected auto-deref to reach Boxed.raw, got:\n{report}");

    // When the pointee does NOT have a `raw` field, `p.raw` reports E331 on `Ptr.raw`.
    let bad = "\
use core.base
use core.ptr.{ Ptr }

bad :: fn(p: Ptr(i64)) {
    _ = p.raw
}
";
    let report = check_packages(&[("app", &[("main.dk", bad)])]);
    assert!(report.contains("E331"), "expected E331 for Ptr(i64).raw, got:\n{report}");
}

#[test]
fn stdlib_field_lockdown_and_unified_len_and_safe_constructors() {
    // 1. All invariant-bearing stdlib fields reject direct external reads/writes/construction with E331.
    let bad = "\
use core.base
use core.slice.{ Slice }
use core.str.{ str }
use core.ptr.{ Ptr }
use core.dyn.{ Dyn }
use core.array.{ FixedArray }
use core.reflection.{ RelPtr, RelSlice }
use core.iter.{ StepBy }
use std.allocator.{ Align }
use std.string.{ String }
use std.any.{ Any }

T :: trait { f :: fn(self) -> i64 }

bad :: fn(xs: Slice(i64), s: str, a: Align, rp: in RelPtr(i32), rs: in RelSlice(u8), d: Dyn(T), arr: FixedArray(i64, 2), st: String, any: in Any) {
    _ = xs.ptr
    _ = xs.len
    _ = Slice(i64).{ ptr = xs.asPtr(), len = 0 }
    _ = s.bytes
    _ = str.{ bytes = s.asBytes() }
    _ = a.log2
    _ = Align.{ log2 = 3 }
    _ = rp.off
    _ = RelPtr(i32).{ off = 0 }
    _ = rs.off
    _ = rs.len
    _ = d.data
    _ = d.vtable
    _ = arr.raw
    _ = st.ptr
    _ = st.len
    _ = st.cap
    _ = any.type
    _ = any.data
    _ = StepBy(Slice(i64)).{ base = xs, step = 0 }
}
";
    let report = check_packages(&[("app", &[("main.dk", bad)])]);
    assert!(
        report.matches("E331").count() >= 18,
        "expected >= 18 E331 errors locking down stdlib fields, got:\n{report}"
    );

    // 2. Public safe getters, checked constructors, `@unsafe` raw constructors, and unified `.len()` run end-to-end.
    let ok = "\
use core.base
use core.slice.{ Slice }
use core.str.{ str }
use core.array.{ FixedArray }
use core.reflection.{ RelPtr, RelSlice }
use core.iter
use std.allocator.{ Align }

checkSlice :: fn(...xs: i64) -> i64 {
    if xs.isEmpty() { return 0 }
    raw := unsafe { Slice(i64).fromRaw(xs.asPtr(), xs.len()) }
    return raw.len().to(i64) + raw[1]
}

main :: fn() -> i64 {
    arr: FixedArray(i64, 3) = [10, 20, 30]
    s: str = \"hello\"
    s2 := unsafe { str.fromBytesUnchecked(s.asBytes()) }
    if s.isEmpty() || s2.len() != 5 { return 1 }

    a8 := unsafe { Align.fromLog2Unchecked(3) }
    if a8.bytes() != 8 || a8.log2() != 3 { return 2 }

    a16 := match Align.fromBytes(16) {
        .some(a) => a,
        .none => return 3,
    }
    if a16.bytes() != 16 || a16.log2() != 4 || !a16.isAligned(32) || a16.alignUp(18) != 32 { return 4 }

    if Align.fromBytes(0) is .some(_) { return 5 }
    if Align.fromBytes(12) is .some(_) { return 6 }
    if Align.fromLog2(64) is .some(_) { return 7 }
    a4 := match Align.fromLog2(2) {
        .some(a) => a,
        .none => return 8,
    }
    if a4.bytes() != 4 { return 9 }

    rp := unsafe { RelPtr(i32).fromOffset(24) }
    if rp.isNull() || rp.offset() != 24 { return 10 }
    rs := unsafe { RelSlice(u8).fromRaw(8, 4) }
    if rs.isEmpty() || rs.offset() != 8 || rs.len() != 4 { return 11 }

    iterSum := arr.take(2).sum()
    return arr.len().to(i64) + s.len().to(i64) + checkSlice(10, 20, 30) + iterSum
}
";
    // arr.len(3) + s.len(5) + checkSlice(3 + 20 = 23) + iterSum(10 + 20 = 30) = 61
    assert_eq!(run_packages(&[("app", &[("main.dk", ok)])]), Ok(Value::Int(61)));
}

#[test]
fn automatic_core_and_std_prelude_and_shadowing() {
    // 1. ZERO `use` lines: primitives, operators, ranges, indexing, `FixedArray`, `Slice`, `str`,
    //    `Option`, `Result`, `assert`, `PartialEq`/`Eq`, `String`, `Align`, `Any`, `Context` all work!
    let no_imports = "\
takesStdTypes :: fn(s: in String, a: in Any, c: in Context) -> usize = s.len()

main :: fn() -> i64 {
    arr: FixedArray(i64, 3) = [10, 20, 30]
    total: i64 = 0
    for i in 0..3.(usize) {
        total = total + arr[i]
    }
    assert(total == 60)
    assert(\"hi\" == \"hi\" && \"hi\" != \"bye\")

    opt: Option(i64) = .some(total)
    res: Result(i64, i64) = .ok(7)
    a16 := match Align.fromBytes(16) {
        .some(a) => a.bytes().to(i64),
        .none => 0,
    }
    v1 := match opt { .some(v) => v, .none => 0 }
    v2 := match res { .ok(v) => v, .err(_) => 0 }
    return v1 + v2 + a16
}
";
    // 60 + 7 + 16 = 83
    assert_eq!(run_packages(&[("app", &[("main.dk", no_imports)])]), Ok(Value::Int(83)));

    // 2. Local declarations AND explicit `use` globs cleanly shadow prelude names with no ambiguity.
    let custom_mod = "\
Result :: struct { val: i64 }
";
    let shadowing = "\
use .custom

Option :: struct { x: i64 }

main :: fn() -> i64 {
    o := Option.{ x = 12 }
    r := Result.{ val = 30 }
    return o.x + r.val
}
";
    assert_eq!(
        run_packages(&[("app", &[("custom.dk", custom_mod), ("main.dk", shadowing)])]),
        Ok(Value::Int(42))
    );
}
