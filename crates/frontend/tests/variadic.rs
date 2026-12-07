//! End-to-end tests for variadic parameters (`...xs: T`, `...[N] xs: T`, `...[$N] xs: T`),
//! spread arguments (`f(...arr)`, `f(...slice)`, `g[...coords]`), post-variadic named/default
//! arguments, variadic subscripts, generics, and diagnostics.

use std::path::Path;
use std::sync::Arc;

use dark_lang_diagnostics::consumer::StringConsumer;
use dark_lang_dil::vm::{Value, Vm};
use dark_lang_frontend::ids::{EntityId, FileId};
use dark_lang_frontend::lower::lower;
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{EntityStage, FileStage, UnitId};
use dark_lang_frontend::workspace::Workspace;

/// Core stdlib modules loaded for tests (explicit list so unrelated WIP files do not interfere).
const CORE_FILES: &[&str] = &[
    "syntax.dk",
    "base.dk",
    "int.dk",
    "float.dk",
    "simd.dk",
    "ops.dk",
    "index.dk",
    "ptr.dk",
    "mem.dk",
    "array.dk",
    "slice.dk",
    "view.dk",
    "char.dk",
    "str.dk",
    "cmp.dk",
    "convert.dk",
    "error.dk",
    "option.dk",
    "result.dk",
    "range.dk",
    "iter.dk",
    "trait.dk",
    "literal.dk",
    "loc.dk",
    "diag.dk",
    "assert.dk",
    "compiler.dk",
    "reflection.dk",
    "dyn.dk",
    "keypath.dk",
    "fmt.dk",
    "loop.dk",
    "meta.dk",
    "build.dk",
];

fn setup(src: &str) -> (Frontend, Arc<StringConsumer>, FileId) {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let core = fe.add_package("core");
    fe.set_workspace(Workspace::core(core));
    let core_dir = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/core"));
    for name in CORE_FILES {
        let path = core_dir.join(name);
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        fe.add_file(core, name, text);
    }
    let app = fe.add_package("app");
    let source = format!("use core.base\nuse core.array\nuse core.slice\nuse core.range\nuse core.option\n{src}");
    let file = fe.add_file(app, "main.dk", source);
    (fe, consumer, file)
}

fn check_report(src: &str) -> String {
    let (mut fe, consumer, file) = setup(src);
    let _ = fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]);
    let goals: Vec<_> = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .filter(|&e| fe.session.entities.get(e).file == file)
        .map(|e| fe.key(UnitId::Entity(e), EntityStage::Body))
        .collect();
    let _ = fe.run(&goals);
    consumer.take()
}

fn lower_ir(src: &str) -> Result<String, String> {
    let (mut fe, consumer, file) = setup(src);
    assert!(matches!(fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]), Outcome::Done));
    let main_entity: EntityId = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let ent = fe.session.entities.get(e);
            ent.file == file
                && matches!(ent.kind, EntityKind::Function(_))
                && ent.name.is_some_and(|n| fe.session.stores.identifiers().get(n) == "main")
        })
        .expect("`main` function");
    let prog = lower(&mut fe, &[main_entity]);
    let report = consumer.take();
    let prog = match prog {
        Ok(p) => p,
        Err(e) => return Err(format!("lower failed: {e}\n{report}")),
    };
    assert!(report.is_empty(), "unexpected diagnostics:\n{report}");
    Ok(prog.built.to_string())
}

fn run(src: &str, args: &[Value]) -> Result<Value, String> {
    let (mut fe, consumer, file) = setup(src);
    assert!(matches!(fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]), Outcome::Done));
    let main_entity: EntityId = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let ent = fe.session.entities.get(e);
            ent.file == file
                && matches!(ent.kind, EntityKind::Function(_))
                && ent.name.is_some_and(|n| fe.session.stores.identifiers().get(n) == "main")
        })
        .expect("`main` function");
    let prog = lower(&mut fe, &[main_entity]);
    let report = consumer.take();
    let prog = match prog {
        Ok(p) => p,
        Err(e) => return Err(format!("lower failed: {e}\n{report}")),
    };
    assert!(report.is_empty(), "unexpected diagnostics:\n{report}");
    let main_sym = prog.roots[0].1.clone();
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&prog.built).map_err(|e| format!("vm load failed: {e}"))?;
    vm.call(&main_sym, args)
}

#[test]
fn dynamic_slice_variadic_runs_end_to_end() {
    let src = r#"
sum :: fn(...xs: i64) -> i64 {
    total: i64 = 0
    for x in xs {
        total = total + x
    }
    return total
}

forward :: fn(...xs: i64) -> i64 = sum(...xs)

scaled :: fn(factor: i64, ...xs: i64, bias: i64 = 0) -> i64 {
    return factor * sum(...xs) + bias
}

main :: fn() -> i64 {
    a := sum()                               // 0
    b := sum(10)                             // 10
    c := sum(1, 2, 3, 4)                     // 10
    d := forward(5, 6, 7)                    // 18
    arr: FixedArray(i64, 3) = [2, 3, 4]
    e := sum(...arr)                         // 9
    f := sum(1, ...arr, 5)                   // 15
    g := sum(...[10, 20, 30])                // 60
    h := scaled(2, 3, 4)                     // 2 * 7 + 0 = 14
    k := scaled(2, 3, 4, bias = 5)           // 2 * 7 + 5 = 19
    return a + b + c + d + e + f + g + h + k
}
"#;
    let res = run(src, &[]).expect("runs");
    assert_eq!(res, Value::Int(155));
}

#[test]
fn fixed_arity_variadic_desugars_to_fixed_array() {
    let src = r#"
RANK :: 3

dot3 :: fn(...[3] v: i64) -> i64 {
    // Internal representation is literally `FixedArray(i64, 3)` — normal array assignment & ops work directly.
    copy: FixedArray(i64, 3) = v
    return copy[0] * 1 + copy[1] * 10 + copy[2] * 100
}

forward3 :: fn(...[RANK] v: i64) -> i64 {
    return dot3(...v)
}

withPrefix :: fn(scale: i64, ...[3] v: i64, offset: i64 = 1) -> i64 {
    return scale * dot3(...v) + offset
}

main :: fn() -> i64 {
    a := dot3(1, 2, 3)                       // 321
    arr: FixedArray(i64, 3) = [4, 5, 6]
    b := dot3(...arr)                        // 654
    pair: FixedArray(i64, 2) = [8, 9]
    c := dot3(7, ...pair)                    // 987
    d := forward3(...[2, 1, 0])              // 12
    e := withPrefix(2, 1, 0, 0)              // 2 * 1 + 1 = 3
    f := withPrefix(2, 1, 0, 0, offset = 10) // 2 * 1 + 10 = 12
    return a + b + c + d + e + f
}
"#;
    let res = run(src, &[]).expect("runs");
    assert_eq!(res, Value::Int(321 + 654 + 987 + 12 + 3 + 12));
}

#[test]
fn inferred_fixed_arity_variadic_monomorphizes_per_count_and_checks_where() {
    let src = r#"
countOf :: fn(...[$N] xs: i64) -> usize = N

sumFixed :: fn(...[$N] xs: i64) -> i64 {
    total: i64 = 0
    for i in 0..N {
        total = total + xs[i]
    }
    return total
}

nonEmptyFirst :: fn(...[$N] xs: i64) -> i64 where N > 0 = xs[0]

echo :: fn(...[$N] xs: i64) -> FixedArray(i64, N) = xs

forwardInferred :: fn(...[$N] xs: i64) -> i64 = sumFixed(...xs)

main :: fn() -> i64 {
    c0 := countOf()                          // 0
    c3 := countOf(1, 2, 3)                   // 3
    s1 := sumFixed(42)                       // 42
    s4 := sumFixed(10, 20, 30, 40)           // 100
    f1 := nonEmptyFirst(7, 8, 9)             // 7
    e2 := echo(11, 22)
    s2 := e2[0] + e2[1]                      // 33
    arr: FixedArray(i64, 3) = [3, 4, 5]
    fw := forwardInferred(...arr)            // 12
    mx := forwardInferred(1, ...arr)         // 13
    bonus: i64 = if c0 == 0 && c3 == 3 { 3 } else { 0 }
    return bonus + s1 + s4 + f1 + s2 + fw + mx
}
"#;
    let res = run(src, &[]).expect("runs");
    assert_eq!(res, Value::Int(3 + 42 + 100 + 7 + 33 + 12 + 13));
}

#[test]
fn generic_variadics_and_variadic_subscript_with_spread() {
    let src = r#"
sumAny :: fn(...xs: $T) -> T where Integer(T) {
    total: T = 0
    for x in xs {
        total = total + x
    }
    return total
}

sumFixedAny :: fn(...[$N] xs: $T) -> T where Integer(T) {
    total: T = 0
    for i in 0..N {
        total = total + xs[i]
    }
    return total
}

Grid :: struct {
    w: usize,
    data: FixedArray(i64, 6),
}

extend Grid {
    [] :: fn.op.subscript(self, ...[2] i: usize) -> i64 {
        return self.data[i[0] * self.w + i[1]]
    }
}

main :: fn() -> i64 {
    a: i64 = sumAny(1, 2, 3, 4)              // 10 (bidirectional literal inference)
    b := sumFixedAny(10i64, 20i64, 30i64)    // 60
    g := Grid.{ w = 3, data = [10, 20, 30, 40, 50, 60] }
    v1 := g[1, 2]                            // 60
    coords: FixedArray(usize, 2) = [0, 1]
    v2 := g[...coords]                       // 20
    tail: FixedArray(usize, 1) = [0]
    v3 := g[1, ...tail]                      // 40
    return a + b + v1 + v2 + v3
}
"#;
    let res = run(src, &[]).expect("runs");
    assert_eq!(res, Value::Int(10 + 60 + 60 + 20 + 40));
}

#[test]
fn some_trait_parameter_with_dependent_variadic_rank() {
    let src = r#"
Index2 :: trait {
    Elem: type
    Rank: usize
    at :: fn(self, ...[Self.Rank] i: usize) -> Self.Elem
}

Mat2 :: struct {
    data: FixedArray(i64, 4),
}

extend Mat2: Index2 {
    Elem :: i64
    Rank :: 2
    at :: fn(self, ...[2] i: usize) -> i64 = self.data[i[0] * 2 + i[1]]
}

readAt :: fn(item: some Index2, ...[item.Type.Rank] i: usize) -> item.Type.Elem = item.at(...i)

main :: fn() -> i64 {
    m := Mat2.{ data = [5, 15, 25, 35] }
    c: FixedArray(usize, 2) = [1, 0]
    return readAt(m, 0, 1) + readAt(m, ...c)
}
"#;
    let res = run(src, &[]).expect("runs");
    assert_eq!(res, Value::Int(15 + 25));
}

#[test]
fn variadic_diagnostics_reject_invalid_declarations_and_calls() {
    // 1. Duplicate variadic parameter
    let r = check_report("bad :: fn(...a: i64, ...b: i64) -> i64 = 0");
    assert!(r.contains("at most one variadic"), "expected duplicate variadic error:\n{r}");

    // 2. Default value on variadic parameter
    let r = check_report("bad :: fn(...a: i64 = 1) -> i64 = 0");
    assert!(r.contains("default value"), "expected default-on-variadic error:\n{r}");

    // 3. Fixed-arity count mismatch (too few / too many)
    let r = check_report(
        r#"
dot3 :: fn(...[3] v: i64) -> i64 = v[0]
main :: fn() -> i64 = dot3(1, 2)
"#,
    );
    assert!(!r.is_empty(), "expected count mismatch error for dot3(1, 2)");

    let r = check_report(
        r#"
dot3 :: fn(...[3] v: i64) -> i64 = v[0]
main :: fn() -> i64 = dot3(1, 2, 3, 4)
"#,
    );
    assert!(!r.is_empty(), "expected count mismatch error for dot3(1, 2, 3, 4)");

    // 4. Spreading dynamic `Slice` into fixed-arity `...[3]` or `...[$N]`
    let r = check_report(
        r#"
dot3 :: fn(...[3] v: i64) -> i64 = v[0]
bad :: fn(s: Slice(i64)) -> i64 = dot3(...s)
"#,
    );
    assert!(!r.is_empty(), "expected error spreading dynamic Slice into ...[3]");

    let r = check_report(
        r#"
countOf :: fn(...[$N] v: i64) -> usize = N
bad :: fn(s: Slice(i64)) -> usize = countOf(...s)
"#,
    );
    assert!(!r.is_empty(), "expected error spreading dynamic Slice into ...[$N]");

    // 5. Spreading a dynamic Slice or wrong-length FixedArray into a non-variadic function
    let r = check_report(
        r#"
plain :: fn(a: i64, b: i64) -> i64 = a + b
bad :: fn(s: Slice(i64)) -> i64 = plain(...s)
"#,
    );
    assert!(!r.is_empty(), "expected error spreading dynamic Slice into non-variadic function");

    let r = check_report(
        r#"
plain :: fn(a: i64, b: i64) -> i64 = a + b
main :: fn() -> i64 {
    arr: FixedArray(i64, 3) = [1, 2, 3]
    return plain(...arr)
}
"#,
    );
    assert!(!r.is_empty(), "expected error spreading wrong-length FixedArray(i64, 3) into 2-param fn");

    // 6. Naming the variadic parameter at call site
    let r = check_report(
        r#"
sum :: fn(...xs: i64) -> i64 = 0
main :: fn() -> i64 = sum(xs = 1)
"#,
    );
    assert!(!r.is_empty(), "expected error naming variadic parameter");

    // 7. Violating `where N > 0` on inferred `...[$N]`
    let r = check_report(
        r#"
first :: fn(...[$N] xs: i64) -> i64 where N > 0 = xs[0]
main :: fn() -> i64 = first()
"#,
    );
    assert!(!r.is_empty(), "expected where N > 0 failure for first()");

    // 8. Mixing dynamic Slice spread with other args
    let r = check_report(
        r#"
sum :: fn(...xs: i64) -> i64 = 0
bad :: fn(s: Slice(i64)) -> i64 = sum(1, ...s)
"#,
    );
    assert!(!r.is_empty(), "expected error mixing dynamic Slice spread with extra args");

    // 9. Dependent fixed-arity rank mismatch (`item: some Index2, ...[item.Type.Rank]`)
    let r = check_report(
        r#"
Index2 :: trait {
    Elem: type
    Rank: usize
    at :: fn(self, ...[Self.Rank] i: usize) -> Self.Elem
}
Mat2 :: struct { data: FixedArray(i64, 4) }
extend Mat2: Index2 {
    Elem :: i64
    Rank :: 2
    at :: fn(self, ...[2] i: usize) -> i64 = self.data[i[0] * 2 + i[1]]
}
readAt :: fn(item: some Index2, ...[item.Type.Rank] i: usize) -> item.Type.Elem = item.at(...i)
main :: fn() -> i64 {
    m := Mat2.{ data = [1, 2, 3, 4] }
    return readAt(m, 0)
}
"#,
    );
    assert!(!r.is_empty(), "expected dependent rank mismatch error for readAt(m, 0)");
}

#[test]
fn inferred_variadic_loop_lowers_to_affine_for_and_supports_zero_arity_and_cross_forwarding() {
    let src = r#"
emptyFixed :: fn(...[0] _xs: i64) -> i64 = 7

sumSlice :: fn(...xs: i64) -> i64 {
    total: i64 = 0
    for x in xs {
        total = total + x
    }
    return total
}

sumSome :: fn(...xs: some Integer) -> i64 {
    total: i64 = 0
    for x in xs {
        total = total + x
    }
    return total
}

forwardFixedToSlice :: fn(...[3] xs: i64) -> i64 = sumSlice(...xs)

sumFixed :: fn(...[$N] xs: i64) -> i64 {
    total: i64 = 0
    for i in 0..N {
        total = total + xs[i]
    }
    return total
}

main :: fn() -> i64 {
    a := emptyFixed()
    b := forwardFixedToSlice(10, 20, 30)
    c := sumFixed(1, 2, 3, 4)
    d := sumSome(5i64, 6i64)
    return a + b + c + d
}
"#;
    let ir = lower_ir(src).expect("lowers cleanly");
    assert!(ir.contains("affine.for"), "expected `for i in 0..N` to lower to `affine.for`:\n{ir}");
    let res = run(src, &[]).expect("runs");
    assert_eq!(res, Value::Int(7 + 60 + 10 + 11));
}

#[test]
fn wildcard_inferred_fixed_arity_variadic() {
    let src = r#"
countOf :: fn(...[$N] xs: i64) -> usize = N

sumWild :: fn(...[_] xs: i64) -> i64 {
    total: i64 = 0
    for i in 0..xs.len() {
        total = total + xs[i]
    }
    return total
}

forwardWild :: fn(...[_] xs: i64) -> usize = countOf(...xs)

main :: fn() -> i64 {
    a := sumWild()                           // 0
    b := sumWild(10, 20, 30)                 // 60
    arr: FixedArray(i64, 2) = [4, 5]
    c := sumWild(1, ...arr, 6)               // 16
    n0 := forwardWild()                      // 0
    n4 := forwardWild(1, 2, 3, 4)            // 4
    bonus: i64 = if n0 == 0 && n4 == 4 { 4 } else { 0 }
    return a + b + c + bonus
}
"#;
    let res = run(src, &[]).expect("runs");
    assert_eq!(res, Value::Int(0 + 60 + 16 + 4));

    // Dynamic `Slice` cannot be spread into `...[_]`
    let r = check_report(
        r#"
sumWild :: fn(...[_] xs: i64) -> i64 = 0
bad :: fn(s: Slice(i64)) -> i64 = sumWild(...s)
"#,
    );
    assert!(!r.is_empty(), "expected error spreading dynamic Slice into ...[_]");
}

#[test]
fn free_variadic_subscript_operator_with_some_trait_and_dependent_rank() {
    let src = r#"
Index2 :: trait {
    Elem: type
    Rank: usize
    at :: fn(self, ...[Self.Rank] i: usize) -> Self.Elem
}

[] :: fn.op.subscript(item: some Index2, ...[item.Type.Rank] i: usize) -> item.Type.Elem = item.at(...i)

Mat2 :: struct {
    data: FixedArray(i64, 4),
}

extend Mat2: Index2 {
    Elem :: i64
    Rank :: 2
    at :: fn(self, ...[2] i: usize) -> i64 = self.data[i[0] * 2 + i[1]]
}

Vec1 :: struct {
    data: FixedArray(i64, 3),
}

extend Vec1: Index2 {
    Elem :: i64
    Rank :: 1
    at :: fn(self, ...[1] i: usize) -> i64 = self.data[i[0]]
}

main :: fn() -> i64 {
    m := Mat2.{ data = [10, 20, 30, 40] }
    v := Vec1.{ data = [1, 2, 3] }
    c: FixedArray(usize, 2) = [1, 1]
    return m[0, 1] + m[...c] + v[2]
}
"#;
    let res = run(src, &[]).expect("runs");
    assert_eq!(res, Value::Int(20 + 40 + 3));
}

#[test]
fn fixed_variadic_matches_scalar_params_in_traits_and_calls() {
    let src = r#"
Index2 :: trait {
    Elem: type
    Rank: usize
    at :: fn(self, ...[Self.Rank] i: usize) -> Self.Elem
}

[] :: fn.op.subscript(item: some Index2, ...[item.Type.Rank] i: usize) -> item.Type.Elem = item.at(...i)

// 1D: satisfies `...[1] i: usize` with a single scalar parameter `i: usize`!
Vec1 :: struct {
    data: FixedArray(i64, 3),
}

extend Vec1: Index2 {
    Elem :: i64
    Rank :: 1
    at :: fn(self, i: usize) -> i64 = self.data[i]
}

// 2D: satisfies `...[2] i: usize` with two scalar parameters `r: usize, c: usize`!
Mat2 :: struct {
    data: FixedArray(i64, 4),
}

extend Mat2: Index2 {
    Elem :: i64
    Rank :: 2
    at :: fn(self, r: usize, c: usize) -> i64 = self.data[r * 2 + c]
}

// Reverse: trait requires scalar params `r, c`, impl satisfies with `...[2] i: usize`!
Grid2 :: trait {
    cell :: fn(self, r: usize, c: usize) -> i64
}

extend Mat2: Grid2 {
    cell :: fn(self, ...[2] i: usize) -> i64 = self.data[i[0] * 2 + i[1]]
}

readCell :: fn(g: some Grid2, r: usize, c: usize) -> i64 = g.cell(r, c)

// Spreading fixed-size arrays and array literals into ordinary non-variadic functions
combine3 :: fn(a: i64, b: i64, c: i64 = 9) -> i64 = a * 100 + b * 10 + c

main :: fn() -> i64 {
    v := Vec1.{ data = [1, 2, 3] }
    m := Mat2.{ data = [10, 20, 30, 40] }
    c: FixedArray(usize, 2) = [1, 0]
    a := v[2]                                // 3
    b := m[0, 1]                             // 20
    d := m[...c]                             // 30
    e := readCell(m, 1, 1)                   // 40
    arr3: FixedArray(i64, 3) = [1, 2, 3]
    pair: FixedArray(i64, 2) = [4, 5]
    p1 := combine3(...arr3)                  // 123
    p2 := combine3(7, ...pair)               // 745
    p3 := combine3(...[2, 3], c = 4)         // 234
    p4 := combine3(...pair)                  // 459 (uses default c = 9)
    return a + b + d + e + p1 + p2 + p3 + p4
}
"#;
    let res = run(src, &[]).expect("runs");
    assert_eq!(res, Value::Int(3 + 20 + 30 + 40 + 123 + 745 + 234 + 459));

    // Trait conformance catches wrong scalar arity for `...[Self.Rank]`
    let r = check_report(
        r#"
Index2 :: trait {
    Elem: type
    Rank: usize
    at :: fn(self, ...[Self.Rank] i: usize) -> Self.Elem
}
BadMat :: struct { data: FixedArray(i64, 4) }
extend BadMat: Index2 {
    Elem :: i64
    Rank :: 2
    at :: fn(self, r: usize) -> i64 = self.data[r]
}
"#,
    );
    assert!(!r.is_empty(), "expected trait conformance error when Rank=2 impl only takes 1 scalar param");

    // Trait conformance catches wrong fixed-variadic rank (`...[3]` vs `Rank = 2`)
    let r = check_report(
        r#"
Index2 :: trait {
    Elem: type
    Rank: usize
    at :: fn(self, ...[Self.Rank] i: usize) -> Self.Elem
}
BadMat2 :: struct { data: FixedArray(i64, 4) }
extend BadMat2: Index2 {
    Elem :: i64
    Rank :: 2
    at :: fn(self, ...[3] i: usize) -> i64 = self.data[i[0]]
}
"#,
    );
    assert!(!r.is_empty(), "expected trait conformance error when Rank=2 impl takes ...[3]");
}

#[test]
fn infer_associated_types_and_variadic_rank_from_witness_methods() {
    let src = r#"
Index2 :: trait {
    Elem: type
    Rank: usize
    at :: fn(self, ...[Self.Rank] i: usize) -> Self.Elem
}

[] :: fn.op.subscript(item: some Index2, ...[item.Type.Rank] i: usize) -> item.Type.Elem = item.at(...i)

// Neither `Elem` nor `Rank` written: inferred as `Elem :: i64`, `Rank :: 1`
Vec1 :: struct {
    data: FixedArray(i64, 3),
}

extend Vec1: Index2 {
    at :: fn(self, i: usize) -> i64 = self.data[i]
}

// Neither `Elem` nor `Rank` written: inferred as `Elem :: i64`, `Rank :: 2`
Mat2 :: struct {
    data: FixedArray(i64, 4),
}

extend Mat2: Index2 {
    at :: fn(self, r: usize, c: usize) -> i64 = self.data[r * 2 + c]
}

// Generic 1D container: infers `Elem :: T`, `Rank :: 1`
Single :: struct($T: type) {
    val: T,
}

extend Single($T): Index2 {
    at :: fn(self, _i: usize) -> T = self.val
}

// Generic N-D container: infers `Elem :: T`, `Rank :: R` from `...[R] i: usize`
ConstGrid :: struct($T: type, $R: usize) {
    val: T,
}

extend ConstGrid($T, $R): Index2 {
    at :: fn(self, ...[R] _i: usize) -> T = self.val
}

// Nested generic associated type inference (`Option(Self.Item)` -> `Option(i64)` => `Item :: i64`)
Iter2 :: trait {
    Item: type
    peek :: fn(self) -> Option(Self.Item)
}

One :: struct {
    v: i64,
}

extend One: Iter2 {
    peek :: fn(self) -> Option(i64) = .some(self.v)
}

firstOrZero :: fn(it: some Iter2) -> Option(it.Type.Item) = it.peek()

main :: fn() -> i64 {
    v := Vec1.{ data = [1, 2, 3] }
    m := Mat2.{ data = [10, 20, 30, 40] }
    s := Single(i64).{ val = 7 }
    g := ConstGrid(i64, 3).{ val = 9 }
    c: FixedArray(usize, 2) = [1, 0]
    // Inferred associated type and rank are usable directly as type-level members too:
    x: Mat2.Elem = 5
    pair: FixedArray(i64, Mat2.Rank) = [x, 6]
    one := One.{ v = 100 }
    o := firstOrZero(one)
    ov: i64 = match o {
        .some(n) => n,
        .none => 0,
    }
    return v[2] + m[0, 1] + m[...c] + s[0] + g[0, 1, 2] + pair[0] + pair[1] + ov
}
"#;
    let res = run(src, &[]).expect("runs");
    assert_eq!(res, Value::Int(3 + 20 + 30 + 7 + 9 + 5 + 6 + 100));

    // Negative 1: wrong coordinate type (`i64` instead of `usize`) is still caught even when Rank/Elem are inferred
    let r = check_report(
        r#"
Index2 :: trait {
    Elem: type
    Rank: usize
    at :: fn(self, ...[Self.Rank] i: usize) -> Self.Elem
}
BadCoords :: struct { data: FixedArray(i64, 4) }
extend BadCoords: Index2 {
    at :: fn(self, r: i64, c: i64) -> i64 = self.data[0]
}
"#,
    );
    assert!(!r.is_empty(), "expected signature mismatch for non-usize coords");

    // Negative 2: conflicting inferred associated types across two witness methods
    let r = check_report(
        r#"
RW :: trait {
    Elem: type
    read :: fn(self) -> Self.Elem
    write :: fn(self, v: Self.Elem)
}
BadRW :: struct { v: i64 }
extend BadRW: RW {
    read :: fn(self) -> i64 = self.v
    write :: fn(self, _v: bool) {}
}
"#,
    );
    assert!(r.contains("conflicting inferred"), "expected conflicting inferred error:\n{r}");

    // Negative 3: `...[_]` leaves `Rank` unconstrained -> reported as missing `Rank`
    let r = check_report(
        r#"
Index2 :: trait {
    Elem: type
    Rank: usize
    at :: fn(self, ...[Self.Rank] i: usize) -> Self.Elem
}
Unconstrained :: struct { v: i64 }
extend Unconstrained: Index2 {
    at :: fn(self, ...[_] _i: usize) -> i64 = self.v
}
"#,
    );
    assert!(r.contains("Rank"), "expected missing Rank error when impl uses ...[_]:\n{r}");

    // Negative 4: wrong kind for associated constant (`Rank: usize` given a type `i64` or negative `-1`)
    let r = check_report(
        r#"
Index2 :: trait {
    Elem: type
    Rank: usize
    at :: fn(self, ...[Self.Rank] i: usize) -> Self.Elem
}
BadRankType :: struct { v: i64 }
extend BadRankType: Index2 {
    Elem :: i64
    Rank :: i64
    at :: fn(self, i: usize) -> i64 = self.v
}
"#,
    );
    assert!(!r.is_empty(), "expected error when Rank: usize is given type i64");

    let r = check_report(
        r#"
Index2 :: trait {
    Elem: type
    Rank: usize
    at :: fn(self, ...[Self.Rank] i: usize) -> Self.Elem
}
BadElemVal :: struct { v: i64 }
extend BadElemVal: Index2 {
    Elem :: 42
    Rank :: 1
    at :: fn(self, i: usize) -> i64 = self.v
}
"#,
    );
    assert!(!r.is_empty(), "expected error when Elem: type is given integer 42");
}

#[test]
fn core_index_and_index_mut_work_end_to_end() {
    let src = r#"
use core.index

Vec1 :: struct {
    data: FixedArray(i64, 3),
}

extend Vec1: Index {
    index :: fn(in self, i: usize) -> in i64 = self.data[i]
}

Mat2 :: struct {
    data: FixedArray(i64, 4),
}

extend Mat2: Index {
    index :: fn(in self, r: usize, c: usize) -> in i64 = self.data[r * 2 + c]
}

extend Mat2: IndexMut {
    indexMut :: fn(inout self, r: usize, c: usize) -> inout i64 = self.data[r * 2 + c]
}

main :: fn() -> i64 {
    v := Vec1.{ data = [1, 2, 3] }
    m := Mat2.{ data = [10, 20, 30, 40] }
    c: FixedArray(usize, 2) = [1, 0]
    arr: FixedArray(i64, 3) = [4, 5, 6]
    arr_sum: i64 = 0
    for x in arr {
        arr_sum = arr_sum + x
    }
    return v[2] + m[0, 1] + m[...c] + arr_sum
}
"#;
    let res = run(src, &[]).expect("runs");
    assert_eq!(res, Value::Int(3 + 20 + 30 + 15));

    // Mutating contexts (`m[r, c] = v`, `m[r, c] += 1`, `&m[r, c]`) select `IndexMut`'s `[]` cleanly
    let r = check_report(
        r#"
use core.index

Mat2 :: struct {
    data: FixedArray(i64, 4),
}

extend Mat2: Index {
    index :: fn(in self, r: usize, c: usize) -> in i64 = self.data[r * 2 + c]
}

extend Mat2: IndexMut {
    indexMut :: fn(inout self, r: usize, c: usize) -> inout i64 = self.data[r * 2 + c]
}

bump :: fn(x: inout i64) { x = x + 1 }

checkMut :: fn() {
    m := Mat2.{ data = [1, 2, 3, 4] }
    m[0, 1] = 99
    m[1, 0] += 5
    bump(&m[1, 1])
}
"#,
    );
    assert!(r.is_empty(), "expected IndexMut mutating subscripts to check cleanly:\n{r}");

    // Read-only `Index` type cannot be assigned through `[]`
    let r = check_report(
        r#"
use core.index

ReadOnly :: struct {
    data: FixedArray(i64, 3),
}

extend ReadOnly: Index {
    index :: fn(in self, i: usize) -> in i64 = self.data[i]
}

bad :: fn() {
    v := ReadOnly.{ data = [1, 2, 3] }
    v[0] = 5
}
"#,
    );
    assert!(!r.is_empty(), "expected error assigning through read-only Index");

    // Runtime out-of-bounds indexing on FixedArray traps via `core.assert`
    let err = run(
        r#"
main :: fn(idx: usize) -> i64 {
    arr: FixedArray(i64, 3) = [10, 20, 30]
    return arr[idx]
}
"#,
        &[Value::Int(5)],
    )
    .expect_err("expected FixedArray OOB trap");
    assert!(
        err.contains("index out of bounds"),
        "expected OOB message for FixedArray:\n{err}"
    );

    // Out-of-bounds indexing on Slice traps via `core.assert`
    let err = run(
        r#"
readAt :: fn(...xs: i64) -> i64 = xs[4]
main :: fn() -> i64 = readAt(10, 20)
"#,
        &[],
    )
    .expect_err("expected Slice OOB trap");
    assert!(
        err.contains("index out of bounds"),
        "expected OOB message for Slice:\n{err}"
    );

    // Direct `core.assert` (`assert`, `debugAssert`, `panic`) end-to-end
    let res = run(
        r#"
use core.assert

main :: fn() -> i64 {
    assert(1 + 1 == 2)
    assert(3 < 4, "three is less than four")
    debugAssert(10 == 10, "debug check passes")
    return 42
}
"#,
        &[],
    )
    .expect("passing asserts run cleanly");
    assert_eq!(res, Value::Int(42));

    let err = run(
        r#"
use core.assert
main :: fn() -> i64 {
    assert(false, "custom invariant failed")
    return 0
}
"#,
        &[],
    )
    .expect_err("failing assert must trap");
    assert!(err.contains("custom invariant failed"), "expected custom assert msg:\n{err}");

    let err = run(
        r#"
use core.assert
main :: fn() -> i64 {
    debugAssert(false, "debug check failed")
    return 0
}
"#,
        &[],
    )
    .expect_err("failing debugAssert in debug mode must trap");
    assert!(err.contains("debug check failed"), "expected debugAssert msg:\n{err}");

    let err = run(
        r#"
use core.assert
main :: fn() -> i64 {
    panic("kaboom")
}
"#,
        &[],
    )
    .expect_err("panic must trap");
    assert!(err.contains("kaboom"), "expected panic msg:\n{err}");
}

#[test]
fn named_variadic_pack_with_trailing_positional_and_named_args() {
    let src = r#"
use core.base
use core.ops
use core.array.FixedArray
use core.slice.Slice

combine :: fn(a: i32, ...args: usize, b: i32) -> i64 {
    total: i64 = a.to(i64) * 1000 + b.to(i64)
    for x in args {
        total += x.wrapTo(i64) * 10
    }
    return total
}

combineFixed :: fn(a: i32, ...[2] args: usize, b: i32) -> i64 {
    return a.to(i64) * 1000 + (args[0] + args[1]).wrapTo(i64) * 10 + b.to(i64)
}

combineInferred :: fn(a: usize, ...[$N] args: usize, b: usize) -> usize {
    total: usize = a * 1000 + N * 100 + b
    for i in 0..N {
        total += args[i]
    }
    return total
}

forwardSlice :: fn(...xs: usize) -> i64 {
    return combine(2, args = xs, 7)
}

main :: fn() -> i64 {
    // Positional pack + trailing named `b`
    r1 := combine(4, 1, 2, 3, 4, b = 5)           // 4000 + 100 + 5 = 4105
    // Named pack literal + trailing positional `b`
    r2 := combine(4, args = [1, 2, 3, 4], 5)      // 4105
    // Named pack literal + trailing named `b`
    r3 := combine(a = 4, args = [1, 2, 3, 4], b = 5) // 4105
    // Empty named pack literal `[]` + trailing positional `b`
    r4 := combine(4, args = [], 5)                // 4005
    // Named pack with FixedArray variable
    arr: FixedArray(usize, 3) = [2, 3, 5]
    r5 := combine(1, args = arr, 9)               // 1000 + 100 + 9 = 1109
    // Named pack with Slice variable
    r6 := forwardSlice(3, 4)                      // 2000 + 70 + 7 = 2077
    // Fixed-arity & inferred-arity named pack + trailing positional `b`
    r7 := combineFixed(3, args = [4, 6], 8)       // 3000 + 100 + 8 = 3108
    r8 := combineInferred(1, args = [10, 20, 30], 2) // 1000 + 300 + 2 + 60 = 1362

    if r1 != 4105 { return 1 }
    if r2 != 4105 { return 2 }
    if r3 != 4105 { return 3 }
    if r4 != 4005 { return 4 }
    if r5 != 1109 { return 5 }
    if r6 != 2077 { return 6 }
    if r7 != 3108 { return 7 }
    if r8 != 1362 { return 8 }
    return 0
}
"#;
    assert_eq!(run(src, &[]).unwrap(), Value::Int(0));

    // Reject positional argument colliding with named variadic `args = [...]`
    let bad1 = check_report(
        r#"
test :: fn(a: i32, ...args: usize, b: i32) {}
main :: fn() {
    test(4, 10, args = [1, 2], 5)
}
"#,
    );
    assert!(!bad1.is_empty(), "expected collision error when positional arg also occupies named variadic");

    // Reject too many trailing positional arguments after named variadic `args = [...]`
    let bad2 = check_report(
        r#"
test :: fn(a: i32, ...args: usize, b: i32) {}
main :: fn() {
    test(4, args = [1, 2], 5, 6)
}
"#,
    );
    assert!(!bad2.is_empty(), "expected error for extra trailing positional argument after named variadic");
}
