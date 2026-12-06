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
    _ = xs.raw
    _ = Slice(i64).{ raw = xs.raw }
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
    _ = st.buf
    _ = st.len
    _ = st.alloc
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

#[test]
fn type_shorthands_desugar_end_to_end() {
    // All 5 shorthands work without explicit `use` (via core/std prelude) and are identical to their canonical types:
    //   [N]T   -> FixedArray(T, N)
    //   [..]T  -> Vec(T)
    //   []T    -> Slice(T)
    //   ?T     -> Option(T)
    //   T ! E  -> Result(T, E)
    let ok = "\
Arr3 :: [3]i64
SliceI64 :: []i64
VecI64 :: [..]i64
OptI64 :: ?i64
ResI64 :: i64 ! str

extend [$N]i64 {
    sumAll :: fn(in self) -> i64 {
        total: i64 = 0
        for i in 0..N {
            total = total + self[i]
        }
        return total
    }
}

firstOf3 :: fn(xs: [3]$T) -> T = xs[0]

sumSlice :: fn(xs: []i64) -> i64 {
    total: i64 = 0
    for i in 0..xs.len() {
        total = total + xs[i]
    }
    return total
}

sumViaVariadic :: fn(...xs: i64) -> i64 = sumSlice(xs)

genericUnwrapOr :: fn(opt: ?$T, fallback: T) -> T = match opt {
    .some(v) => v,
    .none => fallback,
}

genericResultOr :: fn(res: $T ! $E, fallback: T) -> T = match res {
    .ok(v) => v,
    .err(_) => fallback,
}

inspectVec :: fn(v: in [..]$T) -> usize = v.len() + v.cap()

checkNested :: fn(grid: [2][2]i64, opts: [2]?i64) -> i64 ! str {
    a := grid[0][0] + grid[0][1] + grid[1][0] + grid[1][1]
    b := genericUnwrapOr(opts[0], 0) + genericUnwrapOr(opts[1], 5)
    return .ok(a + b)
}

main :: fn() -> i64 {
    // 1. Compile-time type identity checks
    #if [3]i64 != FixedArray(i64, 3) { return -1 }
    #if [..]i64 != Vec(i64) { return -2 }
    #if []i64 != Slice(i64) { return -3 }
    #if ?i64 != Option(i64) { return -4 }
    #if i64 ! str != Result(i64, str) { return -5 }
    #if [2][3]i32 != FixedArray(FixedArray(i32, 3), 2) { return -6 }
    #if []?i32 != Slice(Option(i32)) { return -7 }
    #if ?[]i32 != Option(Slice(i32)) { return -8 }
    #if [3]i32 ! str != Result(FixedArray(i32, 3), str) { return -9 }
    #if ?i32 ! str != Result(Option(i32), str) { return -10 }
    #if i32 ! ?str != Result(i32, Option(str)) { return -11 }
    #if Arr3 != FixedArray(i64, 3) { return -12 }
    #if SliceI64 != Slice(i64) { return -13 }
    #if VecI64 != Vec(i64) { return -14 }
    #if OptI64 != Option(i64) { return -15 }
    #if ResI64 != Result(i64, str) { return -16 }

    // 2. `[N]T` -> FixedArray(T, N), including `extend [$N]i64`
    arr: [3]i64 = [10, 20, 30]
    arr_canonical: FixedArray(i64, 3) = arr
    s1 := arr_canonical.sumAll()
    assert(firstOf3(arr) == 10)

    // 3. `[..]T` -> Vec(T), including static calls in expression position and `asSlice()` -> `[]T`
    v1: [..]i64 = Vec.new()
    v2: Vec(i64) = ([..]i64).new()
    assert(v1.isEmpty() && v2.isEmpty())
    assert(inspectVec(v1) == 0)
    empty_sl: []i64 = v2.asSlice()
    assert(empty_sl.len() == 0)

    // 4. `[]T` -> Slice(T)
    s2 := sumViaVariadic(10, 20, 30)

    // 5. `?T` -> Option(T), including expression-position `(?T).some(...)` and `(?T).none`
    o1: ?i64 = (?i64).some(7)
    o2: Option(i64) = (?i64).none
    s3 := genericUnwrapOr(o1, 0) + genericUnwrapOr(o2, 3)

    // 6. `T ! E` -> Result(T, E), including expression-position `(T ! E).ok(...)` and `.err(...)`
    r1: i64 ! str = (i64 ! str).ok(11)
    r2: Result(i64, str) = (i64 ! str).err(\"nope\")
    s4 := genericResultOr(r1, 0) + genericResultOr(r2, 4)

    // 7. Nested `[2][2]i64`, `[2]?i64`, and `i64 ! str`
    grid: [2][2]i64 = [[1, 2], [3, 4]]
    opts: [2]?i64 = [.some(10), .none]
    s5 := genericResultOr(checkNested(grid, opts), 0)

    // 60 + 60 + (7 + 3) + (11 + 4) + (10 + 15) = 170
    return s1 + s2 + s3 + s4 + s5
}
";
    assert_eq!(run_packages(&[("app", &[("main.dk", ok)])]), Ok(Value::Int(170)));

    // Vec's invariant-bearing fields remain locked down with E331 even when typed via `[..]T`.
    let bad_vec = "\
bad :: fn(v: [..]i64) {
    _ = v.buf
    _ = v.len
    _ = v.alloc
}
";
    let report = check_packages(&[("app", &[("main.dk", bad_vec)])]);
    assert_eq!(
        report.matches("E331").count(),
        3,
        "expected 3 E331 errors for [..]i64 private fields, got:\n{report}"
    );
}

#[test]
fn ptr_dict_and_vec_from_slice_end_to_end() {
    // 1. `*T` -> `Ptr(T)`, `[K: V]` -> `Dict(K, V)`, `[]T` array literal, `[:]`, and `[..]T = []` -> `Vec.fromSlice([])`.
    let ok = "\
PtrI64 :: *i64
DictStrI64 :: [str: i64]

ptrAddr :: fn(p: *$T) -> u64 = p.addr()
dictLen :: fn(d: in [$K: $V]) -> usize = d.len()

sumSlice :: fn(xs: []i64) -> i64 {
    total: i64 = 0
    for i in 0..xs.len() {
        total = total + xs[i]
    }
    return total
}

main :: fn() -> i64 {
    #if *i64 != Ptr(i64) { return -1 }
    #if **u8 != Ptr(Ptr(u8)) { return -2 }
    #if ?*i32 != Option(Ptr(i32)) { return -3 }
    #if [3]*i32 != FixedArray(Ptr(i32), 3) { return -4 }
    #if *i32 ! str != Result(Ptr(i32), str) { return -5 }
    #if [str: i64] != Dict(str, i64) { return -6 }
    #if [i32: ?str] != Dict(i32, Option(str)) { return -7 }
    #if [3][str: i64] != FixedArray(Dict(str, i64), 3) { return -8 }
    #if [str: i64] ! str != Result(Dict(str, i64), str) { return -9 }
    #if PtrI64 != Ptr(i64) { return -10 }
    #if DictStrI64 != Dict(str, i64) { return -11 }

    // `*T` in expression and value position
    p: *i64 = (*i64).dangling()
    p_canonical: Ptr(i64) = p
    assert(ptrAddr(p_canonical) == 8)

    // `[K: V]` in expression and value position, plus `[:]` empty dict literal
    d1: [str: i64] = [str: i64].new()
    d2: Dict(str, i64) = [:]
    assert(d1.isEmpty() && d2.isEmpty())
    assert(dictLen(d1) == 0 && dictLen(d2) == 0)
    assert(!d1.contains(\"missing\"))
    got := match d1.get(\"missing\") {
        .some(v) => v,
        .none => 12,
    }

    // `[]T` initialized directly from array literal `[10, 20, 30]`
    sl: []i64 = [10, 20, 30]
    s := sumSlice(sl)

    // `[..]T = []` desugars through `Vec(i64).fromSlice([])` -> empty Vec
    v_empty: [..]i64 = []
    assert(v_empty.isEmpty() && v_empty.len() == 0)

    // 12 + 60 = 72
    return got + s
}
";
    assert_eq!(run_packages(&[("app", &[("main.dk", ok)])]), Ok(Value::Int(72)));

    // 2. `a: [..]i64 = [1, 2, 3, 4]` and `m: [str: i64] = ["a": 1, "b": 2]` typecheck and run end-to-end
    //    via `Vec.fromSlice` / `Vec.push` and `Dict.new` + `Dict.insert` backed by `memref` + `Context.allocator`!
    let init_src = "\
main :: fn() -> i64 {
    a: [..]i64 = [1, 2, 3, 4]
    a.push(5)
    a.push(6)
    assert(a.len() == 6 && a.cap() >= 6)
    sum: i64 = 0
    for x in a.asSlice() {
        sum += x
    }
    m: [str: i64] = [\"a\": 10, \"b\": 20]
    _ = m.insert(\"c\", 30)
    v := match m.get(\"b\") { .some(n) => n, .none => 0 }
    // sum(1..=6) = 21, v = 20, m.len() = 3 => 44
    return sum + v + m.len().to(i64)
}
";
    let report = check_packages(&[("app", &[("main.dk", init_src)])]);
    assert!(report.is_empty(), "expected no type errors for [..]T and [K: V] literals, got:\n{report}");
    assert_eq!(run_packages(&[("app", &[("main.dk", init_src)])]), Ok(Value::Int(44)));

    // 3. `Dict`'s invariant-bearing fields are locked down with E331 even when typed via `[K: V]`.
    let bad_dict = "\
bad :: fn(d: [str: i64]) {
    _ = d.keys
    _ = d.vals
    _ = d.len
    _ = d.alloc
}
";
    let report = check_packages(&[("app", &[("main.dk", bad_dict)])]);
    assert_eq!(
        report.matches("E331").count(),
        4,
        "expected 4 E331 errors for [str: i64] private fields, got:\n{report}"
    );
}

#[test]
fn view_and_view_mut_coercion_end_to_end() {
    let ok = "\
mapI32 :: fn(x: inout []i32, f: fn(i32) -> i32) {
    for i in 0..x.len() {
        x[i] = f(x[i])
    }
}

mapGeneric :: fn(x: inout []$T, f: fn(T) -> T) {
    for i in 0..x.len() {
        x[i] = f(x[i])
    }
}

sumSlice :: fn(xs: []i32) -> i32 {
    total: i32 = 0
    for i in 0..xs.len() {
        total = total + xs[i]
    }
    return total
}

sumGeneric :: fn(xs: []$T) -> usize = xs.len()

sumFromInParam :: fn(a: in [3]i32) -> i32 = sumSlice(a)

makeArr :: fn() -> [3]i32 = [10, 20, 30]

// User-defined custom container opting into BOTH View and ViewMut:
SmallBuf :: struct {
    data: [4]i32,
    count: usize,
}

extend SmallBuf: View([]i32) {
    asView :: fn(in self) -> []i32 = unsafe { Slice(i32).fromRaw(self.data.asPtr(), self.count) }
}

extend SmallBuf: ViewMut([]i32) {
    asViewMut :: fn(inout self) -> []i32 = unsafe { Slice(i32).fromRaw(self.data.asMutPtr(), self.count) }
}

// Read-only custom container opting into ONLY View (not ViewMut):
ReadOnlyBuf :: struct {
    data: [2]i32,
}

extend ReadOnlyBuf: View([]i32) {
    asView :: fn(in self) -> []i32 = unsafe { Slice(i32).fromRaw(self.data.asPtr(), 2) }
}

strLen :: fn(s: str) -> usize = s.len()

main :: fn() -> i64 {
    // 1. FixedArray -> inout []i32 (mutates in place, like example1.dk)
    t0: [3]i32 = [1, 2, 3]
    mapI32(&t0) { $0 * 2 }
    assert(t0[0] == 2 && t0[1] == 4 && t0[2] == 6)

    // 2. Generic `inout []$T` infers `T = i32` through `View` and mutates in place
    mapGeneric(&t0) { $0 + 1 }
    assert(t0[0] == 3 && t0[1] == 5 && t0[2] == 7)

    // 3. FixedArray -> `[]i32` (in param, local binding, generic `[]$T`, by-value rvalue)
    s1 := sumSlice(t0)
    assert(s1 == 15)
    assert(sumGeneric(t0) == 3)
    sl: []i32 = t0
    assert(sl[1] == 5)
    assert(sumFromInParam(t0) == 15)
    assert(sumSlice(makeArr()) == 60)

    // 4. Vec -> `[]i32` and `inout []i32`
    v: [..]i32 = []
    assert(sumSlice(v) == 0)
    mapI32(&v) { $0 * 2 }
    assert(v.len() == 0)

    // 5. User-defined `SmallBuf` coerces to both `[]i32` and `inout []i32`
    buf := SmallBuf.{ data = [10, 20, 30, 99], count = 3 }
    assert(sumSlice(buf) == 60)
    mapI32(&buf) { $0 * 2 }
    assert(buf.data[0] == 20 && buf.data[1] == 40 && buf.data[2] == 60 && buf.data[3] == 99)

    // 6. Read-only `ReadOnlyBuf` coerces to `[]i32`
    ro := ReadOnlyBuf.{ data = [4, 6] }
    assert(sumSlice(ro) == 10)

    // 7. `String` -> `str` via `View(str)`
    empty_s := String.new()
    assert(strLen(empty_s) == 0)

    // 15 + 60 + 20 + 40 + 60 + 10 = 205
    return (s1 + sumSlice(makeArr()) + sumSlice(buf) + sumSlice(ro)).to(i64)
}
";
    assert_eq!(run_packages(&[("app", &[("main.dk", ok)])]), Ok(Value::Int(205)));

    // 8. Mode & ViewMut safety checks:
    //    - Read-only `View` type (`ReadOnlyBuf`) MUST NOT coerce to `inout []i32`
    //    - Missing `&` on `inout []i32` MUST report E327
    //    - Passing `in` param by `&` to `inout []i32` MUST fail
    let bad = "\
mapI32 :: fn(x: inout []i32, f: fn(i32) -> i32) {
    for i in 0..x.len() { x[i] = f(x[i]) }
}

ReadOnlyBuf :: struct { data: [2]i32 }
extend ReadOnlyBuf: View([]i32) {
    asView :: fn(in self) -> []i32 = unsafe { Slice(i32).fromRaw(self.data.asPtr(), 2) }
}

badReadOnly :: fn() {
    ro := ReadOnlyBuf.{ data = [1, 2] }
    mapI32(&ro) { $0 * 2 }
}

badMissingAmp :: fn() {
    arr: [3]i32 = [1, 2, 3]
    mapI32(arr) { $0 * 2 }
}

badStringMut :: fn(s: inout str) { _ = s }
badStringCall :: fn() {
    st := String.new()
    badStringMut(&st)
}
";
    let report = check_packages(&[("app", &[("main.dk", bad)])]);
    assert!(report.contains("ReadOnlyBuf") && report.contains("ViewMut"), "expected ReadOnlyBuf rejected for inout []i32 with ViewMut help, got:\n{report}");
    assert!(report.contains("E324"), "expected E324 for missing `&` on inout []i32, got:\n{report}");
    assert!(report.contains("String") && report.contains("ViewMut(str)"), "expected String rejected for inout str with ViewMut(str) help, got:\n{report}");
}

#[test]
fn vec_push_custom_arena_context_and_memref_ir_end_to_end() {
    let src = "\
use core.loc.{ Loc }
use std.allocator.{ Align, Allocator, HeapAllocator }
use std.context.{ Context }

// Pure Dark custom bump arena: zero `#ir`, zero `memref` in user code — just normal slices!
Arena :: struct {
    slab: []u8,
    offset: usize,
}

extend Arena: Allocator {
    alloc :: fn(inout self, size: usize, align: Align, at: Loc = #loc) -> move Option([]u8) {
        _ = at
        start := align.alignUp(self.offset)
        end := start + size
        if end > self.slab.len() {
            return .none
        }
        self.offset = end
        return .some(self.slab.slice(start, end))
    }

    resize :: fn(inout self, buf: move []u8, newSize: usize, align: Align, at: Loc = #loc) -> move ([]u8, bool) {
        dstOpt: Option([]u8) = self.alloc(newSize, align, at)
        if dstOpt is .some(dst) {
            n := if buf.len() < newSize { buf.len() } else { newSize }
            for i in 0..n {
                unsafe { dst.writeUninit(i, buf[i]) }
            }
            return (dst, true)
        }
        return (buf, false)
    }

    free :: fn(inout self, buf: move []u8, align: Align) {
        _ = (buf, align)
    }
}

sumSlice :: fn(xs: []i64) -> i64 {
    total: i64 = 0
    for i in 0..xs.len() {
        total += xs[i]
    }
    return total
}

main :: fn() -> i64 {
    // 1. Default heap Vec: push across capacities 0 -> 4 -> 8 -> 16, pop, mutate, sub-slice
    v: [..]i64 = Vec.new()
    for i in 1..=10 {
        v.push(i.to(i64))
    }
    assert(v.len() == 10 && v.cap() == 16)
    last := match v.pop() { .some(x) => x, .none => -1 }
    assert(last == 10 && v.len() == 9)
    v[0] = 100
    // v = [100, 2, 3, 4, 5, 6, 7, 8, 9]
    // sub = v.asSlice().slice(2, 6) = [3, 4, 5, 6] => sum = 18
    sub := v.asSlice().slice(2, 6)
    assert(sub.len() == 4 && sub[0] == 3 && sub[3] == 6)
    heapSum := sumSlice(v.asSlice()) + sumSlice(sub)

    // 2. Custom Arena via Context.allocator: zero-IR bump allocation + grow/resize
    h := HeapAllocator.{}
    slabOpt: Option([]u8) = h.alloc(256, Align.of(i64))
    slab := match slabOpt { .some(b) => b, .none => [] }
    arena := Arena.{ slab = slab, offset = 0 }
    localCtx := Context.{ allocator = arena.asDyn(Allocator) }
    av := Vec(i64).withContext(localCtx)
    for i in 1..=6 {
        av.push(i.to(i64) * 10)
    }
    assert(av.len() == 6 && av.cap() == 8)
    assert(arena.offset >= 96)
    arenaSum := sumSlice(av.asSlice())

    // heapSum = (100+2+3+4+5+6+7+8+9 = 144) + 18 = 162
    // arenaSum = 10+20+30+40+50+60 = 210
    // total = 372
    return heapSum + arenaSum
}
";
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let core = fe.add_package("core");
    let std_pkg = fe.add_package("std");
    fe.add_dir(core, std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/core")))
        .expect("core");
    fe.add_dir(std_pkg, std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std")))
        .expect("std");
    fe.set_workspace(Workspace::core(core));
    let app = fe.add_package("app");
    let main_file = fe.add_file(app, "main.dk", src);
    let imp = fe.key(UnitId::File(main_file), FileStage::Imported);
    assert!(matches!(fe.run(&[imp]), Outcome::Done));
    let main = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let ent = fe.session.entities.get(e);
            ent.file == main_file
                && matches!(ent.kind, EntityKind::Function(_))
                && ent.name.is_some_and(|n| fe.session.stores.identifiers().get(n) == "main")
        })
        .expect("main");
    let lowered = lower(&mut fe, &[main]).unwrap_or_else(|e| panic!("lower failed: {e}\n{}", consumer.take()));
    let report = consumer.take();
    assert!(report.is_empty(), "unexpected diagnostics:\n{report}");

    let ir = lowered.built.text();
    for needle in [
        "memref<?xi64>",
        "memref.load",
        "memref.store",
        "memref.dim",
        "memref.subview",
        "memref.view",
        "memref.alloc",
        "memref.realloc",
    ] {
        assert!(ir.contains(needle), "expected `{needle}` in lowered DIL IR:\n{ir}");
    }

    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&lowered.built).expect("VM load");
    assert_eq!(vm.call(&lowered.roots[0].1, &[]), Ok(Value::Int(372)));
}

#[test]
fn allocator_typed_single_element_and_slice_helpers_end_to_end() {
    let src = "\
Node :: struct {
    val: i64,
    weight: i64,
}

Empty :: struct {}

main :: fn() -> i64 {
    ctx := Context.default()
    total: i64 = 0

    // 1. Single-element `create` + `destroy` via `Dyn(Allocator)` returns 1-word `*Node`
    match ctx.allocator.create(Node) {
        .some(p) => {
            unsafe {
                p.write(Node.{ val = 10, weight = 20 })
                total += p.*.val + p.*.weight
                ctx.allocator.destroy(p)
            }
        },
        .none => {},
    }

    // 2. Single-element `new` + `destroy` via `Dyn(Allocator)`
    match ctx.allocator.new(Node.{ val = 15, weight = 25 }) {
        .some(p) => {
            unsafe {
                total += p.*.val + p.*.weight
                ctx.allocator.destroy(p)
            }
        },
        .none => {},
    }

    // 3. Slice `allocSlice` + `freeSlice` via `Dyn(Allocator)`
    match ctx.allocator.allocSlice(i64, 3) {
        .some(xs) => {
            unsafe {
                xs.writeUninit(0, 100)
                xs.writeUninit(1, 200)
                xs.writeUninit(2, 300)
            }
            total += xs[0] + xs[1] + xs[2]
            unsafe { ctx.allocator.freeSlice(xs) }
        },
        .none => {},
    }

    // 4. Zero-sized types do not allocate or trap on destroy/freeSlice
    match ctx.allocator.create(Empty) {
        .some(ep) => { unsafe { ctx.allocator.destroy(ep) } },
        .none => {},
    }
    match ctx.allocator.allocSlice(Empty, 5) {
        .some(es) => {
            total += es.len().to(i64)
            unsafe { ctx.allocator.freeSlice(es) }
        },
        .none => {},
    }

    // 5. Concrete `HeapAllocator` directly via `extend $A where Allocator(A)`
    h := HeapAllocator.{}
    match h.new(Node.{ val = 7, weight = 8 }) {
        .some(q) => {
            unsafe {
                n := q.read()
                total += n.val + n.weight
                h.free(q)
            }
        },
        .none => {},
    }

    // 6. Return-type overloading on `alloc(size, align)` -> `Option(*u8)` vs `Option([]u8)` on `Dyn(Allocator)`
    dynPtrOpt: Option(*u8) = ctx.allocator.alloc(8, Align.of(i64))
    match dynPtrOpt {
        .some(raw) => {
            unsafe {
                ip := raw.cast(i64)
                ip.write(11)
                total += ip.read()
                ctx.allocator.free(raw, 8, Align.of(i64))
            }
        },
        .none => {},
    }
    dynBufOpt: Option([]u8) = ctx.allocator.alloc(8, Align.of(i64))
    match dynBufOpt {
        .some(raw) => {
            total += raw.len().to(i64)
            ctx.allocator.free(raw, Align.of(i64))
        },
        .none => {},
    }

    // 7. Overloaded `alloc(T)` -> `*T` and `alloc(T, n)` -> `[]T` with unified `free(p)` / `free(xs)`
    match ctx.allocator.alloc(Node) {
        .some(p) => {
            unsafe {
                p.write(Node.{ val = 3, weight = 4 })
                total += p.*.val + p.*.weight
                ctx.allocator.free(p)
            }
        },
        .none => {},
    }
    match ctx.allocator.alloc(i64, 2) {
        .some(xs) => {
            unsafe {
                xs.writeUninit(0, 5)
                xs.writeUninit(1, 6)
            }
            total += xs[0] + xs[1]
            unsafe { ctx.allocator.free(xs) }
        },
        .none => {},
    }

    // 8. Return-type overloading + unified `free` on concrete `HeapAllocator`
    hpOpt: Option(*u8) = h.alloc(8, Align.of(i64))
    match hpOpt {
        .some(raw) => {
            unsafe {
                ip := raw.cast(i64)
                ip.write(13)
                total += ip.read()
                h.free(raw, 8, Align.of(i64))
            }
        },
        .none => {},
    }
    hbOpt: Option([]u8) = h.alloc(8, Align.of(i64))
    match hbOpt {
        .some(raw) => {
            total += raw.len().to(i64)
            h.free(raw, Align.of(i64))
        },
        .none => {},
    }
    match h.alloc(i64, 2) {
        .some(xs) => {
            unsafe {
                xs.writeUninit(0, 1)
                xs.writeUninit(1, 2)
            }
            total += xs[0] + xs[1]
            unsafe { h.free(xs) }
        },
        .none => {},
    }

    return total
}
";
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let core = fe.add_package("core");
    let std_pkg = fe.add_package("std");
    fe.add_dir(core, std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/core"))).unwrap();
    fe.add_dir(std_pkg, std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std"))).unwrap();
    fe.set_workspace(Workspace::core(core));
    let app = fe.add_package("app");
    let main_file = fe.add_file(app, "main.dk", src);
    let imp = fe.key(UnitId::File(main_file), FileStage::Imported);
    assert!(matches!(fe.run(&[imp]), Outcome::Done));
    let main = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let ent = fe.session.entities.get(e);
            ent.file == main_file
                && matches!(ent.kind, EntityKind::Function(_))
                && ent.name.is_some_and(|n| fe.session.stores.identifiers().get(n) == "main")
        })
        .expect("main");
    let lowered = lower(&mut fe, &[main]).unwrap_or_else(|e| panic!("{e}\n{}", consumer.take()));
    let report = consumer.take();
    assert!(report.is_empty(), "unexpected diagnostics:\n{report}");

    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&lowered.built).expect("VM load");
    // 690 + 11 + 8 + 3 + 4 + 5 + 6 + 13 + 8 + 1 + 2 = 751
    assert_eq!(vm.call(&lowered.roots[0].1, &[]), Ok(Value::Int(751)));
    assert!(vm.leak_report().is_clean(), "{}", vm.leak_report().render());
}

#[test]
fn tier3_swisstable_dict_vec_str_align_and_bit_intrinsics_end_to_end() {
    let src = r#"
use core.reflection.{ sizeOf }
use std.allocator.{ Align }

UnitTag :: struct {}

main :: fn() -> i64 {
    // 1. Align.fromBytes via trailingZeros + 1-byte Option(Align) niche!
    assert(sizeOf(Option(Align)) == 1)
    a16 := match Align.fromBytes(16) { .some(a) => a.bytes(), .none => 0 }
    a64 := match Align.fromBytes(64) { .some(a) => a.log2().to(usize), .none => 0 }
    assert(a16 == 16 && a64 == 6)
    assert(Align.fromBytes(0).isNone() && Align.fromBytes(18).isNone())

    // 2. Bit intrinsics + fma
    assert(40u64.trailingZeros() == 3usize)
    assert(16u32.leadingZeros() == 27usize)
    assert(0b101101u64.countOnes() == 4usize)
    assert(0x01020304u32.byteSwap() == 0x04030201u32)
    assert(2.0f64.fma(3.0, 4.0) == 10.0)

    // 3. SIMD SwissTable Dict(i64, i64) across multiple rehashes, updates, deletes & tombstone reuse
    d := Dict(i64, i64).withCapacity(4)
    i: i64 = 0
    while i < 40 {
        prev := d.insert(i, i * 10)
        assert(prev.isNone())
        i += 1
    }
    assert(d.len() == 40 && d.cap() >= 64)
    // Update existing key
    old := d.insert(15, 999)
    assert(match old { .some(v) => v == 150, .none => false })
    assert(match d.get(15) { .some(v) => v == 999, .none => false })
    // Delete odd keys and verify even keys remain intact
    i = 1
    while i < 40 {
        rem := d.remove(i)
        assert(rem.isSome())
        assert(!d.contains(i))
        i += 2
    }
    assert(d.len() == 20)
    // Re-insert deleted keys (exercises tombstone slot reuse + same-cap rehash)
    i = 1
    while i < 40 {
        _ = d.insert(i, i * 100)
        i += 2
    }
    assert(d.len() == 40)
    sum: i64 = 0
    i = 0
    while i < 40 {
        sum += match d.get(i) { .some(v) => v, .none => -100000 }
        i += 1
    }
    d.clear()
    assert(d.isEmpty())

    // 4. SIMD SwissTable Dict(str, i64)
    sd: [str: i64] = ["alpha": 1, "beta": 2, "gamma": 3, "delta": 4]
    assert(sd.contains("gamma") && !sd.contains("omega"))
    assert(match sd.remove("beta") { .some(v) => v == 2, .none => false })
    assert(!sd.contains("beta") && sd.len() == 3)

    // 5. SIMD str.eq (>32 bytes equal & unequal) and str.findByte (SIMD lane + scalar tail + miss)
    longA := "abcdefghijklmnopqrstuvwxyz0123456789_dark_simd_eq!"
    longB := "abcdefghijklmnopqrstuvwxyz0123456789_dark_simd_eq!"
    longC := "abcdefghijklmnopqrstuvwxyz0123456789_dark_simd_eX!"
    assert(longA == longB)
    assert(longA != longC)
    assert(match longA.findByte(122u8) { .some(p) => p == 25, .none => false })
    assert(match longA.findByte(33u8) { .some(p) => p == 49, .none => false })
    assert(longA.findByte(64u8).isNone())

    // 6. Vec.withCapacity / reserve / fromSlice (bulk memref.copy) + ZST Vec(UnitTag)
    v := Vec(i64).withCapacity(16)
    assert(v.cap() >= 16 && v.isEmpty())
    v.push(10)
    v.push(20)
    v.reserve(32)
    assert(v.cap() >= 34)
    v2: [..]i64 = [1, 2, 3, 4, 5]
    assert(v2.len() == 5 && v2[0] == 1 && v2[4] == 5)
    zv := Vec(UnitTag).new()
    zv.push(.{})
    zv.push(.{})
    assert(zv.len() == 2 && zv.pop().isSome() && zv.len() == 1)

    // sum = even(0..38)*10 + odd(1..39)*100 = 3800 + 40000 = 43800
    // wait: key 15 was deleted then re-inserted as 15*100 = 1500
    // even keys: 0+2+...+38 = 19*20 = 380 -> *10 = 3800
    // odd keys: 1+3+...+39 = 20*20 = 400 -> *100 = 40000
    // total = 43800
    return sum
}
"#;
    assert_eq!(run_packages(&[("app", &[("main.dk", src)])]), Ok(Value::Int(43800)));
}

#[test]
fn use_export_forwards_types_extensions_operators_and_ident_resolvers_end_to_end() {
    let lib_types = "\
Point :: struct { x: i64, y: i64 }
";
    let lib_ext = "\
use .types.{ Point }

extend Point {
    sum :: fn(self) -> i64 = self.x + self.y
}

+ :: fn.op(a: Point, b: Point) -> Point = Point.{ x = a.x + b.x, y = a.y + b.y }

scaledInt :: fn.ident(\"k\", $n: usize) -> type where n >= 1 && n <= 64 = SInt(n)
";
    let lib_internal = "\
secretFactor :: fn() -> i64 = 7
";
    let lib_facade = "\
use.export .types
use.export .ext
@private use.export .internal
";
    let lib_peer = "\
use .facade

peerBonus :: fn() -> i64 = secretFactor()
";
    let app_main = "\
use mylib.facade
use mylib.peer.{ peerBonus }

main :: fn() -> i64 {
    p1 := Point.{ x = 10, y = 20 }
    p2 := Point.{ x = 3, y = 4 }
    p3 := p1 + p2
    v: k32 = 5
    return p3.sum() + v.to(i64) + peerBonus()
}
";
    assert_eq!(
        run_packages(&[
            (
                "mylib",
                &[
                    ("types.dk", lib_types),
                    ("ext.dk", lib_ext),
                    ("internal.dk", lib_internal),
                    ("facade.dk", lib_facade),
                    ("peer.dk", lib_peer),
                ],
            ),
            ("app", &[("main.dk", app_main)]),
        ]),
        Ok(Value::Int(49)) // (13 + 24) + 5 + 7 = 49
    );

    // External package cannot call `secretFactor()` re-exported via `@private use.export .internal`.
    let bad_app = "\
use mylib.facade

main :: fn() -> i64 = secretFactor()
";
    let rep = check_packages(&[
        (
            "mylib",
            &[
                ("types.dk", lib_types),
                ("ext.dk", lib_ext),
                ("internal.dk", lib_internal),
                ("facade.dk", lib_facade),
            ],
        ),
        ("app", &[("main.dk", bad_app)]),
    ]);
    assert!(rep.contains("E259"), "expected E259 for @private use.export from external package:\n{rep}");
}

#[test]
fn auto_empty_nonempty_vec_detection_end_to_end() {
    let src = "\
use core.iter

@export
empty_vec_folded :: fn() -> i64 {
    v := Vec(i64).new()
    if !v.isEmpty() {
        return -999
    }
    total: i64 = 42
    for x in v {
        total = total +% x
    }
    res := match v.first() {
        .some(x) => x,
        .none => total,
    }
    v.drop()
    return res
}

@export
non_empty_vec_checked :: fn(v: in Vec(i64)) -> i64 {
    if v.isEmpty() {
        return 0
    }
    a := v[0]
    b := v[v.len() -% 1]
    c := match v.first() {
        .some(x) => x,
        .none => -999,
    }
    d := match v.last() {
        .some(x) => x,
        .none => -999,
    }
    return a +% b +% c +% d
}

@export
vec_after_push_non_empty :: fn(v: inout Vec(i64), x: i64) -> i64 {
    v.push(x)
    if v.isEmpty() {
        return -999
    }
    return match v.last() {
        .some(val) => val,
        .none => -999,
    }
}

main :: fn() -> i64 {
    if empty_vec_folded() != 42 { return 1 }

    empty := Vec(i64).new()
    if non_empty_vec_checked(empty) != 0 { return 2 }
    empty.drop()

    v := Vec(i64).new()
    if vec_after_push_non_empty(&v, 10) != 10 { return 3 }
    if vec_after_push_non_empty(&v, 30) != 30 { return 4 }
    if non_empty_vec_checked(v) != 80 { return 5 }
    v.drop()

    return 0
}
";
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let core = fe.add_package("core");
    let std_pkg = fe.add_package("std");
    fe.add_dir(core, std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/core"))).unwrap();
    fe.add_dir(std_pkg, std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std"))).unwrap();
    fe.set_workspace(Workspace::core(core));
    let app = fe.add_package("app");
    let main_file = fe.add_file(app, "main.dk", src);
    let imp = fe.key(UnitId::File(main_file), FileStage::Imported);
    assert!(matches!(fe.run(&[imp]), Outcome::Done));
    let roots: Vec<EntityId> = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .filter(|&e| {
            let ent = fe.session.entities.get(e);
            ent.file == main_file
                && matches!(ent.kind, EntityKind::Function(_))
                && ent.name.is_some_and(|n| {
                    matches!(
                        fe.session.stores.identifiers().get(n),
                        "main" | "empty_vec_folded" | "non_empty_vec_checked" | "vec_after_push_non_empty"
                    )
                })
        })
        .collect();
    let mut lowered = lower(&mut fe, &roots).unwrap_or_else(|e| panic!("{e}\n{}", consumer.take()));
    let report = consumer.take();
    assert!(report.is_empty(), "unexpected diagnostics:\n{report}");

    let mut registry = dark_lang_dil::parser::pass::PassRegistry::new();
    dark_lang_dil::parser::passes::register_standard(&mut registry);
    let pipeline = dark_lang_dil::parser::pass::Pipeline::parse(
        dark_lang_dil::parser::passes::OPT,
        &registry,
    )
    .expect("valid OPT pipeline");
    let mut pm = dark_lang_dil::parser::pass::PassManager::new();
    pm.set_pipeline(pipeline);
    let codes = dark_lang_diagnostics::code_registry();
    let capture = StringConsumer::new();
    let consumer_dyn: std::sync::Arc<dyn dark_lang_diagnostics::consumer::Consumer> = capture.clone();
    pm.run(&lowered.built.ctx, &mut lowered.built.module, &consumer_dyn, &codes)
        .unwrap_or_else(|e| panic!("OPT failed: {e:?}\n{}", capture.take()));

    let after_ir = lowered.built.text();
    let extract_fn = |fname: &str| -> &str {
        let marker = format!("func.func @{fname}(");
        let start = after_ir
            .find(&marker)
            .unwrap_or_else(|| panic!("missing {marker}:\n{after_ir}"));
        let rest = &after_ir[start..];
        let end = rest[1..].find("\nfunc.func ").map(|i| i + 1).unwrap_or(rest.len());
        &rest[..end]
    };

    let empty_ir = extract_fn("empty_vec_folded");
    assert!(
        !empty_ir.contains("-999")
            && !empty_ir.contains("affine.for")
            && !empty_ir.contains("scf.for")
            && !empty_ir.contains("dyn.call"),
        "expected empty_vec_folded to eliminate loop, dead branch, and drop free call:\n{empty_ir}"
    );

    let checked_ir = extract_fn("non_empty_vec_checked");
    assert!(
        !checked_ir.contains("Vec index out of bounds") && !checked_ir.contains("-999"),
        "expected non_empty_vec_checked to eliminate bounds checks and `.none` arms:\n{checked_ir}"
    );

    let push_ir = extract_fn("vec_after_push_non_empty");
    assert!(
        !push_ir.contains("-999"),
        "expected vec_after_push_non_empty to prove `v.len >= 1` after `push` and fold `.none` away:\n{push_ir}"
    );

    let main_sym = lowered
        .roots
        .iter()
        .find(|(_, sym)| sym.starts_with("main"))
        .expect("main symbol")
        .1
        .clone();
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&lowered.built).expect("VM load");
    assert_eq!(vm.call(&main_sym, &[]), Ok(Value::Int(0)));
    assert!(vm.leak_report().is_clean(), "{}", vm.leak_report().render());
}
