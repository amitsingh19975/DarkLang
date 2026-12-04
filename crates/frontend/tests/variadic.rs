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
    "ops.dk",
    "ptr.dk",
    "array.dk",
    "slice.dk",
    "str.dk",
    "option.dk",
    "result.dk",
    "range.dk",
    "trait.dk",
    "literal.dk",
    "loc.dk",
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
    Elem :: type
    Rank :: usize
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

    // 5. Spreading into a non-variadic function
    let r = check_report(
        r#"
plain :: fn(a: i64, b: i64) -> i64 = a + b
main :: fn() -> i64 {
    arr: FixedArray(i64, 2) = [1, 2]
    return plain(...arr)
}
"#,
    );
    assert!(!r.is_empty(), "expected error spreading into non-variadic function");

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
    Elem :: type
    Rank :: usize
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
    Elem :: type
    Rank :: usize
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
