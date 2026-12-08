//! End-to-end differential & mutation fuzzers for the Dark frontend + DIL VM.
//!
//! 1. **3-way differential fuzzer** (`fuzz_dk_programs_differential` / `fuzz_dk_long`):
//!    Generates random well-typed, terminating `.dk` programs exercising control flow, Kotlin-style
//!    labels (`break@while`, `break@for`, `break@if`, `break@match`, named `lbl@{ ... }`,
//!    `return@fnName`, `return@closure`, `return@callee`), value-position `if` without `else`
//!    (`Option(T)`), `defer`, `struct`, `union`, payload `enum`, tuples, arrays, SIMD `i32x4`,
//!    closures, `inout`, generics, `Dyn(Trait)`, `Within`, narrow/wide integers, floats, and
//!    void comptime helpers.
//!    Asserts 3-way agreement:
//!      Runtime Bytecode VM == Runtime Tree VM == Comptime DIL VM (`CT_k :: case_k(...)`).
//!
//! 2. **Mutation crash fuzzer** (`fuzz_dk_mutations_never_panic` / `fuzz_dk_mutations_long`):
//!    Mutates a rich corpus of `.dk` programs (deletions, swaps, duplications, token injections)
//!    and runs lex -> parse -> check -> lower to verify the compiler never panics on malformed input.
//!
//! Override seed/iterations via environment variables:
//!   `FUZZ_SEED=12345 FUZZ_COUNT=200 cargo test -p dark-lang-frontend --test fuzz_vm -- --ignored --nocapture`

use dark_lang_diagnostics::consumer::StringConsumer;
use dark_lang_dil::vm::{Value, Vm};
use dark_lang_frontend::ids::EntityId;
use dark_lang_frontend::lower::lower;
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{FileStage, UnitId};
use dark_lang_frontend::workspace::Workspace;

#[derive(Clone, Copy)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn range(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }

    fn i64_range(&mut self, lo: i64, hi: i64) -> i64 {
        let span = (hi - lo + 1) as u64;
        lo + (self.next_u64() % span) as i64
    }

    fn bool(&mut self) -> bool {
        self.next_u64() & 1 == 1
    }
}

/// Shared declarations prepended once per batch file so every generated case can exercise
/// structs, unions, payload enums, traits/`Dyn`, closures, generics, SIMD, and `inout` helpers.
const SHARED_PRELUDE: &str = r#"
use std.core.base
use std.core.ops
use std.core.range
use std.core.iter
use std.core.convert
use std.core.option.{ Option }
use std.core.loop.{ LoopOptions, ParallelOptions }
use std.core.dyn.{ Dyn, VTable, Witness, FromDyn, FromDynOwned, DynDispatch }

Pair :: struct {
    a: i64,
    b: i64,
}

OuterUsing :: struct {
    using inner: Pair,
    extra: i64,
}

irTripleAdd :: fn.ir(%u: i64, %v: i64) -> i64 {
    %c3 = arith.constant 3 : i64
    %m = arith.muli %u, %c3 : i64
    %r = arith.addi %m, %v : i64
    func.return %r : i64
}

ctTag :: fn($T: type, x: T) -> i64 {
    return #match T {
        i64 => x + 7i64,
        _ => 3i64,
    }
}

WordUnion :: union {
    asInt: i64,
    asU64: u64,
}

Choice :: enum {
    empty,
    single(i64),
    both(i64, i64),
}

Scorer :: trait {
    score :: fn(self) -> i64
}

Bonus :: struct {
    base: i64,
    mult: i64,
}

extend Bonus: Scorer {
    score :: fn(self) -> i64 = self.base * self.mult + 3
}

Flat :: struct {
    v: i64,
}

extend Flat: Scorer {
    score :: fn(self) -> i64 = self.v + 11
}

evalDyn :: fn(s: Dyn(Scorer)) -> i64 = s.score()

bumpInout :: fn(dst: inout i64, delta: i64) {
    dst += delta
}

applyFn :: fn(x: i64, f: fn(i64) -> i64) -> i64 = f(x)

pickGeneric :: fn($T: type, cond: bool, a: T, b: T) -> T {
    if cond {
        return@pickGeneric a
    }
    return b
}

noopVoid :: fn(x: i64) {
    tmp := x + 1
    if tmp == 0 {
        return
    }
}

choiceVal :: fn(c: Choice) -> i64 {
    return match c {
        .empty => 5i64,
        .single(v) => v * 2 + 1,
        .both(x, y) => x - y + 7,
    }
}
"#;

/// Generates a self-contained, overflow-safe, terminating `.dk` case function `case_{idx}`
/// plus its comptime constant `CT_{idx}` and wrapper `ct_{idx}`.
fn gen_dk_case(rng: &mut Rng, idx: usize) -> (String, i64, i64) {
    let arg_x = rng.i64_range(-20, 20);
    let arg_y = rng.i64_range(-20, 20);
    let mut body = String::new();
    body.push_str(&format!("case_{idx} :: fn(x: i64, y: i64) -> i64 {{\n"));
    body.push_str("    acc: i64 = x * 3 + y\n");

    let n_stmts = 3 + rng.range(5);
    for s in 0..n_stmts {
        let v = format!("v{s}");
        match rng.range(21) {
            0 => {
                // Value-position `if` without `else` -> Option(i64), with `break@if` + match unwrap.
                let thresh = rng.i64_range(-10, 10);
                let early = rng.i64_range(-15, 15);
                let fallback = rng.i64_range(-15, 15);
                body.push_str(&format!(
                    "    opt_{s} := if x > {thresh} {{\n        if y > 0 {{ break@if {early}i64 }}\n        x + y\n    }}\n    {v} := match opt_{s} {{\n        .some(n) => n,\n        .none => {fallback}i64,\n    }}\n    acc += {v}\n"
                ));
            }
            1 => {
                // `if`/`else if`/`else` with `break@if` returning a value.
                let k1 = rng.i64_range(-10, 10);
                let k2 = rng.i64_range(-10, 10);
                body.push_str(&format!(
                    "    {v} := if acc > {k1} {{\n        if y < {k2} {{ break@if x + 17i64 }}\n        y * 2 + 1\n    }} else if x == y {{\n        9i64\n    }} else {{\n        x - y\n    }}\n    acc += {v}\n"
                ));
            }
            2 => {
                // Bounded `while` returning `Option(i64)` via `break@while val` + `continue@while`.
                let lim = rng.i64_range(3, 9);
                let stop = rng.i64_range(1, lim);
                body.push_str(&format!(
                    "    wi_{s}: i64 = 0\n    ws_{s}: i64 = 0\n    wopt_{s} := while wi_{s} < {lim} {{\n        wi_{s} += 1\n        if wi_{s} == 2 {{ continue@while }}\n        ws_{s} += wi_{s}\n        if wi_{s} == {stop} && x > 0 {{ break@while ws_{s} + 5 }}\n    }}\n    {v} := match wopt_{s} {{\n        .some(n) => n,\n        .none => ws_{s} + 1,\n    }}\n    acc += {v}\n"
                ));
            }
            3 => {
                // Named `while cond outer@{ ... }` with nested `for` breaking outer label with value.
                let lim = rng.i64_range(2, 6);
                body.push_str(&format!(
                    "    oi_{s}: i64 = 0\n    wopt_{s} := while oi_{s} < {lim} outer_{s}@{{\n        oi_{s} += 1\n        for j in 0i64..4 {{\n            if j == 2 && y >= 0 {{ break@outer_{s} oi_{s} * 10 + j }}\n        }}\n    }}\n    {v} := match wopt_{s} {{\n        .some(n) => n,\n        .none => oi_{s} * 3,\n    }}\n    acc += {v}\n"
                ));
            }
            4 => {
                // Counted `for i in lo..hi` and `lo..=hi` with `continue@for` / `break@for`.
                let hi = rng.i64_range(3, 8);
                let op = if rng.bool() { "..=" } else { ".." };
                body.push_str(&format!(
                    "    fs_{s}: i64 = 0\n    for i in 0i64{op}{hi} {{\n        if i == 1 {{ continue@for }}\n        fs_{s} += i\n        if i == 5 {{ break@for }}\n    }}\n    acc += fs_{s}\n"
                ));
            }
            5 => {
                // Bounded infinite `for spin@{ ... break@spin val }`.
                let target = rng.i64_range(2, 6);
                body.push_str(&format!(
                    "    k_{s}: i64 = 0\n    {v} := for spin_{s}@{{\n        k_{s} += 1\n        if k_{s} >= {target} {{ break@spin_{s} k_{s} * 4 + x }}\n    }}\n    acc += {v}\n"
                ));
            }
            6 => {
                // Named value block `blk@{ ... break@blk val }` + `match` with `break@match`.
                let c = rng.i64_range(0, 2);
                body.push_str(&format!(
                    "    {v} := blk_{s}@{{\n        m := match (x + {c}) & 3 {{\n            0 => {{\n                if y > 0 {{ break@match 13i64 }}\n                19i64\n            }},\n            1 => 23i64,\n            _ => 29i64,\n        }}\n        if m > 20 {{ break@blk_{s} m - 5 }}\n        m + 2\n    }}\n    acc += {v}\n"
                ));
            }
            7 => {
                // Closures with capture + Kotlin-style `return@applyFn` and named `cb@{ |n| return@cb }`.
                let k = rng.i64_range(-5, 5);
                body.push_str(&format!(
                    "    cap_{s} := y + ({k}i64)\n    r1_{s} := applyFn(x, {{ |n|\n        if n > 0 {{ return@applyFn n + cap_{s} }}\n        n - cap_{s}\n    }})\n    r2_{s} := applyFn(r1_{s}, cb_{s}@{{ |n|\n        if n < 0 {{ return@cb_{s} 0 - n }}\n        return@closure n + 1\n    }})\n    acc += r2_{s}\n"
                ));
            }
            8 => {
                // Struct + tuple + fixed array indexing.
                body.push_str(&format!(
                    "    p_{s} := Pair.{{ a = x + 1, b = y - 2 }}\n    tup_{s} := (p_{s}.a, p_{s}.b)\n    arr_{s}: [4]i64 = [tup_{s}.0, tup_{s}.1, x + y, x - y]\n    idx_{s} := (acc & 3).to(usize)\n    acc += arr_{s}[idx_{s}]\n"
                ));
            }
            9 => {
                // `union` write & `unsafe` read back (deterministic bit reinterpretation).
                let c = rng.i64_range(-100, 100);
                body.push_str(&format!(
                    "    u_{s} := WordUnion.{{ asInt = x + ({c}i64) }}\n    bits_{s} := unsafe {{ u_{s}.asU64 }}\n    u2_{s} := WordUnion.{{ asU64 = bits_{s} ^ 5u64 }}\n    acc += (unsafe {{ u2_{s}.asInt }}) & 255\n"
                ));
            }
            10 => {
                // Payload `enum` construction + `match`.
                let tag = rng.range(3);
                let ctor = match tag {
                    0 => "Choice.empty".to_owned(),
                    1 => "Choice.single(x + 3)".to_owned(),
                    _ => "Choice.both(x, y)".to_owned(),
                };
                body.push_str(&format!(
                    "    c_{s} := {ctor}\n    acc += choiceVal(c_{s})\n"
                ));
            }
            11 => {
                // `Dyn(Scorer)` trait object dispatch.
                body.push_str(&format!(
                    "    b_{s} := Bonus.{{ base = x, mult = 2 }}\n    f_{s} := Flat.{{ v = y }}\n    {v} := if x >= 0 {{ evalDyn(b_{s}) }} else {{ evalDyn(f_{s}) }}\n    acc += {v}\n"
                ));
            }
            12 => {
                // Narrow/unsigned/wide integer arithmetic + wrapping ops + `.to(...)`.
                body.push_str(&format!(
                    "    n8_{s} := (x & 31).to(i8)\n    u16_{s} := ((y & 63) + 1).to(u16)\n    w128_{s} := n8_{s}.to(i128) * 3i128 + u16_{s}.to(i128)\n    acc += (w128_{s} & 1023i128).to(i64)\n"
                ));
            }
            13 => {
                // Floating-point (`f64` and `f32`) exact small integer arithmetic via lossless `.into(...)`.
                body.push_str(&format!(
                    "    fa_{s} := (x & 63).to(i32).into(f64) * 0.5 + (y & 63).to(i32).into(f64)\n    fb_{s} := (y & 63).to(i16).into(f32) + 2.0f32\n    if fa_{s} > fb_{s}.into(f64) {{ acc += 7 }} else {{ acc -= 3 }}\n"
                ));
            }
            14 => {
                // `inout` helper + generic `pickGeneric` + void helper call.
                let delta = rng.i64_range(-9, 9);
                body.push_str(&format!(
                    "    noopVoid(acc)\n    bumpInout(&acc, {delta}i64)\n    acc += pickGeneric(i64, x > y, x, y)\n"
                ));
            }
            15 => {
                // SIMD `i32x4` vector ops + mask reduction.
                body.push_str(&format!(
                    "    xi_{s} := (x & 31).to(i32)\n    yi_{s} := (y & 31).to(i32)\n    sv_{s} := i32x4.fromArray([xi_{s}, yi_{s}, xi_{s} + 1i32, yi_{s} + 2i32])\n    sm_{s} := sv_{s} .> i32x4.splat(5i32)\n    acc += sv_{s}.reduceAdd().to(i64) + sm_{s}.countOnes().to(i64)\n"
                ));
            }
            16 => {
                // `defer` inside a nested block (runs on block exit).
                let k = rng.i64_range(1, 11);
                body.push_str(&format!(
                    "    d_{s}: i64 = 0\n    {{\n        defer {{ d_{s} += {k} }}\n        d_{s} += x & 7\n    }}\n    acc += d_{s}\n"
                ));
            }
            17 => {
                // Promoted `using` struct fields (read + write) + `.Type` + standalone `fn.ir`.
                body.push_str(&format!(
                    "    ou_{s} := OuterUsing.{{ inner = Pair.{{ a = x, b = y }}, extra = 5 }}\n    ou_{s}.a += 3\n    if ou_{s}.a.Type == i64 {{ acc += irTripleAdd(ou_{s}.a, ou_{s}.b) + ou_{s}.extra }}\n"
                ));
            }
            18 => {
                // Compile-time `#match` and `#for` unrolling.
                body.push_str(&format!(
                    "    acc += ctTag(i64, x)\n    #for k in 0i64..4 {{\n        acc += k\n    }}\n"
                ));
            }
            19 => {
                // `for.parallel` + `for.reduce` + `with .{ ... }` options.
                let lim = rng.i64_range(4, 16);
                body.push_str(&format!(
                    "    ps_{s}: i64 = 0\n    for.parallel pi in 0i64..{lim} with .{{ deterministic = true }} {{\n        for.reduce {{ ps_{s} += pi + (x & 7) }}\n    }}\n    acc += ps_{s}\n"
                ));
            }
            _ => {
                // 4-byte Unicode scalar `char`: literals, `fromU32`/`toU32`/`lenUtf8`, niche `Option(char)`, char range `match`.
                let code = match rng.range(4) {
                    0 => 48 + (rng.range(10) as u32), // '0'..='9'
                    1 => 97 + (rng.range(26) as u32), // 'a'..='z'
                    2 => 0x1F600,                     // '😀'
                    _ => 0xD800,                      // surrogate -> `.none`
                };
                body.push_str(&format!(
                    "    ch_opt_{s} := char.fromU32({code}u32)\n    ch_v_{s} := match ch_opt_{s} {{\n        .some(ch) => {{\n            match ch {{\n                '0'..='9' => ch.toU32().to(i64) + ch.lenUtf8().to(i64),\n                'a'..='z' => ch.toAsciiUppercase().toU32().to(i64),\n                '\\u{{1F600}}' => ch.lenUtf8().to(i64) * 17,\n                _ => 3i64,\n            }}\n        }},\n        .none => 11i64,\n    }}\n    acc += ch_v_{s}\n"
                ));
            }
        }
        // Keep `acc` bounded so subsequent arithmetic never overflows signed 64-bit.
        body.push_str("    acc = (acc & 4095) - 2048\n");
    }

    body.push_str(&format!(
        "    return@case_{idx} acc\n}}\nCT_{idx} :: case_{idx}({arg_x}, {arg_y})\nct_{idx} :: fn() -> i64 = CT_{idx}\n\n"
    ));
    (body, arg_x, arg_y)
}

fn compile_and_check_batch(batch_src: &str, cases: &[(usize, i64, i64)], seed: u64) {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let core = fe.add_package("std");
    fe.set_workspace(Workspace::core(core));
    fe.add_dir_under(
        core,
        "core",
        std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std/core")),
    )
    .expect("core");
    let app = fe.add_package("app");
    let file = fe.add_file(app, "fuzz.dk", batch_src.to_owned());
    assert!(
        matches!(fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]), Outcome::Done),
        "scheduler did not complete (seed={seed})"
    );

    let mut roots: Vec<EntityId> = Vec::with_capacity(cases.len() * 2);
    for &(idx, _, _) in cases {
        for want in [format!("case_{idx}"), format!("ct_{idx}")] {
            let e = (0..fe.session.entities.len())
                .map(|i| EntityId::new(i as i32))
                .find(|&e| {
                    let ent = fe.session.entities.get(e);
                    ent.file == file
                        && matches!(ent.kind, EntityKind::Function(_))
                        && ent.name.is_some_and(|n| fe.session.stores.identifiers().get(n) == want)
                })
                .unwrap_or_else(|| {
                    panic!(
                        "missing `{want}` (seed={seed})\nreport:\n{}\nsource:\n{batch_src}",
                        consumer.take()
                    )
                });
            roots.push(e);
        }
    }

    let lowered = lower(&mut fe, &roots).unwrap_or_else(|e| {
        panic!(
            "lowering failed (seed={seed}): {e}\nreport:\n{}\nsource:\n{batch_src}",
            consumer.take()
        )
    });
    let report = consumer.take();
    assert!(
        report.is_empty(),
        "unexpected frontend diagnostics (seed={seed}):\n{report}\nsource:\n{batch_src}"
    );

    let vm_bc = Vm::new();
    vm_bc.set_leak_report(false);
    vm_bc.set_bytecode(true);
    vm_bc
        .add_built(&lowered.built)
        .unwrap_or_else(|e| panic!("vm_bc load failed (seed={seed}): {e}\nsource:\n{batch_src}"));

    let vm_tree = Vm::new();
    vm_tree.set_leak_report(false);
    vm_tree.set_bytecode(false);
    vm_tree
        .add_built(&lowered.built)
        .unwrap_or_else(|e| panic!("vm_tree load failed (seed={seed}): {e}\nsource:\n{batch_src}"));

    for (pos, &(idx, arg_x, arg_y)) in cases.iter().enumerate() {
        let rt_name = &lowered.roots[pos * 2].1;
        let ct_name = &lowered.roots[pos * 2 + 1].1;
        let args = [Value::Int(arg_x), Value::Int(arg_y)];

        let rt_bc = vm_bc.call(rt_name, &args).unwrap_or_else(|e| {
            panic!("runtime bytecode VM error on case_{idx}({arg_x}, {arg_y}) (seed={seed}): {e}\nsource:\n{batch_src}")
        });
        let rt_tree = vm_tree.call(rt_name, &args).unwrap_or_else(|e| {
            panic!("runtime tree VM error on case_{idx}({arg_x}, {arg_y}) (seed={seed}): {e}\nsource:\n{batch_src}")
        });
        let ct_val = vm_bc.call(ct_name, &[]).unwrap_or_else(|e| {
            panic!("comptime wrapper error on ct_{idx} (seed={seed}): {e}\nsource:\n{batch_src}")
        });

        assert_eq!(
            rt_bc, rt_tree,
            "RUNTIME BYTECODE vs TREE MISMATCH on case_{idx}({arg_x}, {arg_y}) (seed={seed})\nsource:\n{batch_src}"
        );
        assert_eq!(
            rt_bc, ct_val,
            "RUNTIME vs COMPTIME VM MISMATCH on case_{idx}({arg_x}, {arg_y}) (seed={seed})\nsource:\n{batch_src}"
        );
    }
}

fn run_dk_differential_fuzz(total: usize, seed: u64) {
    let mut rng = Rng::new(seed);
    let batch_size = 20usize;
    let mut done = 0usize;
    while done < total {
        let take = (total - done).min(batch_size);
        let mut src = String::from(SHARED_PRELUDE);
        let mut cases = Vec::with_capacity(take);
        for offset in 0..take {
            let idx = done + offset;
            let (snippet, ax, ay) = gen_dk_case(&mut rng, idx);
            src.push_str(&snippet);
            cases.push((idx, ax, ay));
        }
        compile_and_check_batch(&src, &cases, seed);
        done += take;
    }
}

#[test]
fn fuzz_dk_programs_differential() {
    let seed = std::env::var("FUZZ_SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0xDA4C_0001_2026_u64);
    let count = std::env::var("FUZZ_COUNT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(40);
    run_dk_differential_fuzz(count, seed);
}

#[test]
#[ignore]
fn fuzz_dk_long() {
    let seed = std::env::var("FUZZ_SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0xDA4C_9999_2026_u64);
    let count = std::env::var("FUZZ_COUNT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(200);
    run_dk_differential_fuzz(count, seed);
}

// ---------------------------------------------------------------------------
// Mutation Crash Fuzzer: random broken `.dk` programs must never panic.
// ---------------------------------------------------------------------------

const MUTATION_SEEDS: &[&str] = &[
    r#"main :: fn(x: i64) -> i64 {
    r := if x > 0 { if x == 5 { break@if 10i64 } 99i64 }
    return match r { .some(v) => v, .none => 0i64 }
}"#,
    r#"main :: fn(n: i64) -> i64 {
    i: i64 = 0
    r := while i < n outer@{
        i += 1
        if i == 3 { break@outer i * 2 }
        continue@while
    }
    return match r { .some(v) => v, .none => 0i64 }
}"#,
    r#"apply :: fn(x: i64, f: fn(i64) -> i64) -> i64 = f(x)
main :: fn(x: i64) -> i64 = apply(x, cb@{ |v| if v < 0 { return@cb 0i64 } return@apply v + 1 })"#,
    r#"U :: union { a: i64, b: f64 }
S :: struct { x: i32, y: U }
E :: enum { a, b(S), c(i64, i64) }
main :: fn() -> i64 {
    u := U.{ a = 7 }
    e := E.b(S.{ x = 1, y = u })
    return match e { .a => 0, .b(s) => unsafe { s.y.a }, .c(p, q) => p + q }
}"#,
    r#"Tr :: trait { run :: fn(self) -> i64 }
Boxed :: struct { v: i64 }
extend Boxed: Tr { run :: fn(self) -> i64 = self.v }
main :: fn() -> i64 { b := Boxed.{ v = 42 }; return b.run() }"#,
    r#"id :: fn($T: type, x: T) -> T = x
main :: fn() -> i64 = id(i64, 123)"#,
    r#"main :: fn(a: i32) -> i32 {
    return #ir(%k = 1i32) -> i32 {
        %r = arith.addi %a, %k : i32
        scf.yield %r : i32
    }
}"#,
    r#"main :: fn(x: i64) -> i64 {
    acc: i64 = 0
    defer { acc += 1 }
    for i in 0i64..=4 { acc += i }
    return acc
}"#,
];

const FRAGMENTS: &[&str] = &[
    "break@if ",
    "break@while ",
    "break@for ",
    "break@match ",
    "break@lbl ",
    "continue@while ",
    "continue@for ",
    "return@main ",
    "return@fn ",
    "return@closure ",
    "lbl@{ ",
    "@{ ",
    " } ",
    " { ",
    " :: ",
    " := ",
    " -> ",
    " => ",
    " ..= ",
    " .. ",
    " |x| ",
    " inout ",
    " #ir ",
    " #code ",
    " #run ",
    " @packed ",
    " union ",
    " struct ",
    " enum ",
    " match ",
    " defer ",
    " while ",
    " for ",
    " if ",
    " else ",
    " 0xFF ",
    " \"str\" ",
    " 'a' ",
    " ? ",
    " () ",
    " [] ",
    "\n",
];

fn mutate_source(rng: &mut Rng, base: &str) -> String {
    let mut bytes = base.as_bytes().to_vec();
    let ops = 1 + rng.range(5);
    for _ in 0..ops {
        if bytes.is_empty() {
            bytes.extend_from_slice(FRAGMENTS[rng.range(FRAGMENTS.len())].as_bytes());
            continue;
        }
        match rng.range(5) {
            0 => {
                // Delete a random slice.
                let a = rng.range(bytes.len());
                let len = 1 + rng.range((bytes.len() - a).min(24).max(1));
                bytes.drain(a..(a + len).min(bytes.len()));
            }
            1 => {
                // Insert a random Dark syntax fragment.
                let at = rng.range(bytes.len() + 1);
                let frag = FRAGMENTS[rng.range(FRAGMENTS.len())].as_bytes();
                bytes.splice(at..at, frag.iter().copied());
            }
            2 => {
                // Duplicate a random slice.
                let a = rng.range(bytes.len());
                let len = 1 + rng.range((bytes.len() - a).min(20).max(1));
                let chunk = bytes[a..(a + len).min(bytes.len())].to_vec();
                let at = rng.range(bytes.len() + 1);
                bytes.splice(at..at, chunk);
            }
            3 => {
                // Replace a byte with random ASCII punctuation/alphanumeric.
                let at = rng.range(bytes.len());
                bytes[at] = (32 + rng.range(95)) as u8;
            }
            _ => {
                // Truncate at a random point.
                let at = rng.range(bytes.len());
                bytes.truncate(at);
            }
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

fn run_mutation_crash_fuzz(count: usize, seed: u64) {
    let mut rng = Rng::new(seed);
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let core = fe.add_package("std");
    fe.set_workspace(Workspace::core(core));
    fe.add_dir_under(
        core,
        "core",
        std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std/core")),
    )
    .expect("core");

    let trace = std::env::var_os("FUZZ_TRACE").is_some();
    for case in 0..count {
        let base = MUTATION_SEEDS[rng.range(MUTATION_SEEDS.len())];
        let mutated = mutate_source(&mut rng, base);
        let full = format!("use std.core.base\n{mutated}\n");
        if trace {
            eprintln!("=== mutation case {case} (seed={seed}) ===\n{full}");
        }
        let pkg = fe.add_package(&format!("mut_{case}"));
        let file = fe.add_file(pkg, &format!("m_{case}.dk"), full.clone());
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]);
            let fns: Vec<EntityId> = (0..fe.session.entities.len())
                .map(|i| EntityId::new(i as i32))
                .filter(|&e| {
                    let ent = fe.session.entities.get(e);
                    ent.file == file && matches!(ent.kind, EntityKind::Function(_))
                })
                .collect();
            if !fns.is_empty() {
                let _ = lower(&mut fe, &fns);
            }
        }));
        let _ = consumer.take();
        if let Err(payload) = outcome {
            let msg = payload
                .downcast_ref::<String>()
                .map(|s| s.as_str())
                .or_else(|| payload.downcast_ref::<&str>().copied())
                .unwrap_or("<non-string panic>");
            panic!("FRONTEND PANIC on mutation case {case} (seed={seed}): {msg}\nsource:\n{full}");
        }
    }
}

#[test]
fn fuzz_regression_malformed_inputs_never_panic() {
    // Permanent regressions for every real crash/stack-overflow caught by the mutation fuzzer.
    let regressions = [
        // 1. `fold::fn_type` panicked on Error CST node inside `fn(...)` params.
        "id :: fn(&T: type, T = x\nmain :: fn() -> v64 = id(i64, 123)",
        // 2. `lexer::engine::diagnose_and_fix_mismatched_brackets` closed unclosed brackets FIFO instead of LIFO.
        "main :: fn() -> i64 {\n    e := E.b(S.{ x = 1, y = u [)\n    return 0\n}",
        // 3. `check::record::fields` called `get_identifier` on a non-identifier error token in `U.{= ...}`.
        "U :: union { a: i64, b: f64 }\nmain :: fn() -> i64 {\n    u := U.{= E.b a = 7 }\n    return 0\n}",
        // 4. `desugar::run_defers` infinitely recursed (stack overflow) on `return` inside `defer`.
        "main :: fn(x: i64) -> i64 {\n    acc: i64 = 0\n    defer { acc += return@fn 1 }\n    for i in 0i64..=4 { acc += i }\n    return acc\n}",
    ];
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let core = fe.add_package("std");
    fe.set_workspace(Workspace::core(core));
    fe.add_dir_under(
        core,
        "core",
        std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std/core")),
    )
    .expect("core");
    for (idx, src) in regressions.iter().enumerate() {
        let pkg = fe.add_package(&format!("reg_{idx}"));
        let file = fe.add_file(pkg, &format!("reg_{idx}.dk"), format!("use std.core.base\n{src}\n"));
        let _ = fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]);
        let fns: Vec<EntityId> = (0..fe.session.entities.len())
            .map(|i| EntityId::new(i as i32))
            .filter(|&e| {
                let ent = fe.session.entities.get(e);
                ent.file == file && matches!(ent.kind, EntityKind::Function(_))
            })
            .collect();
        if !fns.is_empty() {
            let _ = lower(&mut fe, &fns);
        }
        let _ = consumer.take();
    }
}

#[test]
fn fuzz_dk_mutations_never_panic() {
    let seed = std::env::var("FUZZ_SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0xBAD0_0001_2026_u64);
    let count = std::env::var("FUZZ_COUNT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(80);
    run_mutation_crash_fuzz(count, seed);
}

#[test]
#[ignore]
fn fuzz_dk_mutations_long() {
    let seed = std::env::var("FUZZ_SEED")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0xBAD0_9999_2026_u64);
    let count = std::env::var("FUZZ_COUNT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(400);
    run_mutation_crash_fuzz(count, seed);
}
