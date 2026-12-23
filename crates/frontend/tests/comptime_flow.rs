//! Runtime & diagnostic tests for flat comptime control flow:
//! - `r :: expr ?? { ... }` (comptime Option/Result unwrap with diverging fallback)
//! - `pat :: expr else { ... }` (comptime pattern binding with diverging else)
//! - `#if expr is pat { ... }` (comptime pattern test & binding)
//! - `#continue` and `#break` inside `#for` (with per-iteration scoping)
//! - `TypeInfo.record()` and `TypeInfo.variants()` helpers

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
    vm.set_check_memory(true);
    vm.set_leak_report(false);
    vm.add_built(&lowered.built).map_err(|e| format!("loads: {e}"))?;
    vm.call(&lowered.roots[0].1, &[])
        .map_err(|e| format!("vm error: {e}"))
}

#[test]
fn comptime_flat_flow_coalesce_const_else_if_is_and_for_continue_break() {
    let src = r#"
use std.core.option.{ Option }
use std.core.result.{ Result }

Inner :: struct {
    nested: i64,
}

Config :: struct {
    using inner: Inner,
    count: i64,
    label: str,
    limit: i64,
}

Color :: enum: u8 {
    red,
    green,
    blue,
}

// 1. `r :: T.Info.record() ?? { ... }` + `#for` with `#continue` and no extra `{ { ... } }`!
sumDirectI64Fields :: fn($T: type, val: in T) -> i64 {
    r :: T.Info.record() ?? { return -1 }

    total: i64 = 0
    #for m in r.members {
        F :: m.ty()
        #if m.isUsing {
            total += sumDirectI64Fields(F, val.#insert(m.ident()))
            #continue
        }
        #if F != i64 {
            #continue
        }
        // Only typechecked for non-using `i64` fields (`label: str` was skipped by `#continue`!).
        total += val.#insert(m.ident())
    }
    return total
}

// 2. `#for` with `#break`: stops unrolling at the first matching field.
firstI64Field :: fn($T: type, val: in T) -> i64 {
    r :: T.Info.record() ?? { return -1 }
    found: i64 = -1
    #for m in r.members {
        F :: m.ty()
        #if m.isUsing || F != i64 {
            #continue
        }
        found = val.#insert(m.ident())
        #break
    }
    return found
}

// 3. `pat :: expr else { ... }` (comptime pattern binding with diverging else).
variantCount :: fn($T: type) -> usize {
    .some(info) :: T.Info.detail else { return 0 }
    .variants(v) :: info.* else { return 0 }
    return v.variants.len()
}

// 4. `#if expr is pat { ... }` (and `TypeInfo.variants()`).
enumCountIfIs :: fn($T: type) -> usize {
    #if T.Info.variants() is .some(v) {
        return v.variants.len()
    }
    return 99
}

// 5. `r :: Result ?? { |e| ... }` at comptime.
ctResultHelper :: fn($ok: bool) -> Result(i64, i64) {
    #if ok {
        return .ok(42)
    } else {
        return .err(7)
    }
}

unwrapCtResult :: fn($ok: bool) -> i64 {
    v :: ctResultHelper(ok) ?? { |errCode|
        return errCode * 10
    }
    return v + 1
}

// 6. Arbitrary comptime expressions on the right of `::` (nested `??`, chained `??`, value fallback, VM calls):
ctLoopSum :: fn(n: i64) -> i64 {
    acc: i64 = 0
    i: i64 = 1
    while i <= n {
        acc += i
        i += 1
    }
    return acc
}

chainedComptimeConsts :: fn() -> i64 {
    a :: ctLoopSum(5); b :: a * 2; c :: (ctResultHelper(true) ?? { return -1 }) + b
    return c
}

// 7. Value-position `#if ... else #if ... else { #continue }` inside `#for`:
sumByCtIfExpr :: fn($T: type, x: in T) -> i64 {
    r :: T.Info.record() ?? { return 0 }
    total: i64 = 0
    #for m in r.members {
        F :: m.ty()
        add := #if F == i64 {
            x.#insert(m.ident())
        } else #if F == str {
            x.#insert(m.ident()).len().to(i64)
        } else {
            #continue
        }
        total += add
    }
    return total
}

nestedMemberCount :: fn($T: type) -> usize {
    n :: (T.Info.record() ?? { return 0 }).members.len()
    return n
}

comptimeFallbackValues :: fn() -> i64 {
    a :: ctResultHelper(false) ?? { |e| e * 3 }
    b :: ctResultHelper(false) ?? ctResultHelper(true) ?? { return -1 }
    return a + b
}

main :: fn() -> i64 {
    cfg := Config.{ inner = Inner.{ nested = 100 }, count = 10, label = "hi", limit = 25 }
    assert(sumDirectI64Fields(Config, cfg) == 135)
    assert(sumDirectI64Fields(i64, 5) == -1)

    assert(firstI64Field(Config, cfg) == 10)
    assert(firstI64Field(i64, 5) == -1)

    assert(variantCount(Color) == 3)
    assert(variantCount(Config) == 0)
    assert(variantCount(i64) == 0)

    assert(enumCountIfIs(Color) == 3)
    assert(enumCountIfIs(Config) == 99)

    assert(unwrapCtResult(true) == 43)
    assert(unwrapCtResult(false) == 70)

    assert(nestedMemberCount(Config) == 4)
    assert(nestedMemberCount(i64) == 0)
    assert(comptimeFallbackValues() == 63)
    assert(chainedComptimeConsts() == 72)
    assert(sumByCtIfExpr(Config, cfg) == 37)

    return 1
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(1));
}

#[test]
fn ct_continue_outside_ct_for_or_in_runtime_if_is_rejected() {
    let err1 = run_main(
        r#"
main :: fn() -> i64 {
    #continue
    return 1
}
"#,
    )
    .unwrap_err();
    assert!(
        err1.contains("#continue"),
        "expected diagnostic mentioning #continue, got: {err1}"
    );

    let err2 = run_main(
        r#"
Point :: struct { x: i64, y: i64 }

main :: fn() -> i64 {
    p := Point.{ x = 1, y = 2 }
    r :: Point.Info.record() ?? { return 0 }
    #for m in r.members {
        if p.#insert(m.ident()) == 1 {
            #break
        }
    }
    return 1
}
"#,
    )
    .unwrap_err();
    assert!(
        err2.contains("#break") && err2.contains("runtime"),
        "expected diagnostic rejecting #break inside runtime if, got: {err2}"
    );
}

#[test]
fn non_comptime_rhs_of_const_decl_is_rejected() {
    let err = run_main(
        r#"
helper :: fn(x: i64) -> i64 {
    bad :: x + 1
    return bad
}

main :: fn() -> i64 {
    return helper(10)
}
"#,
    )
    .unwrap_err();
    assert!(
        err.contains("compile") || err.contains("E261") || err.contains("E259") || err.contains("`::`"),
        "expected compile-time error for runtime RHS of `::`, got: {err}"
    );
}

#[test]
fn ct_for_auto_outlines_repeated_arms_with_inlinehint_and_runs_correctly() {
    let src = r#"
use std.core.option.{ Option }

Wide :: struct {
    a0: i64, a1: i64, a2: i64, a3: i64, a4: i64,
    s0: str, s1: str, s2: str, s3: str,
    b0: bool, b1: bool, b2: bool, b3: bool,
}

accumulate :: fn($T: type, x: in T) -> i64 {
    r :: T.Info.record() ?? { return 0 }
    acc: i64 = 0
    #for m in r.members {
        F :: m.ty()
        #if F == i64 {
            v := x.#insert(m.ident())
            if v > 0 { acc += v * 2 }
        } else #if F == str {
            acc += x.#insert(m.ident()).len().to(i64)
        } else #if F == bool {
            if x.#insert(m.ident()) { acc += 10 }
        }
    }
    return acc
}

findFirstPositive :: fn($T: type, x: in T, outIdx: inout i64) {
    r :: T.Info.record() ?? { return }
    #for m in r.members {
        F :: m.ty()
        #if F != i64 { #continue }
        v := x.#insert(m.ident())
        if v > 5 {
            outIdx = v
            return
        }
    }
}

main :: fn() -> i64 {
    w := Wide.{
        a0 = 1, a1 = -3, a2 = 4, a3 = 7, a4 = 9,
        s0 = "ab", s1 = "cde", s2 = "f", s3 = "ghij",
        b0 = true, b1 = false, b2 = true, b3 = false,
    }
    // i64 > 0: (1 + 4 + 7 + 9) * 2 = 42; str lens: 2 + 3 + 1 + 4 = 10; bools true: 2 * 10 = 20 => 72
    total := accumulate(Wide, w)
    found: i64 = 0
    findFirstPositive(Wide, w, &found)
    assert(total == 72)
    assert(found == 7)
    return total + found
}
"#;
    // 1. Verify runtime semantics on DIL VM
    assert_eq!(run_main(src).unwrap(), Value::Int(79));

    // 2. Verify outlined helper functions exist in DIL with `inlinehint` attribute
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
        .expect("main");
    let lowered = lower(&mut fe, &[main]).expect("lower");
    let ir = lowered.built.text();
    assert!(
        ir.contains("$cl") && ir.contains("inlinehint"),
        "expected outlined `$cl` helper with `inlinehint` in DIL:\n{ir}"
    );
}

#[test]
#[ignore]
fn bench_comptime_reflection_and_unrolling() {
    use std::fmt::Write as _;
    use std::time::Instant;

    // Generate a realistic heavy comptime program:
    // - 3 structs of 48 fields each (144 fields total, mixed types, half skipped by `#continue`)
    // - 1 enum of 64 variants exercising `enum.name()`, `enum.tag()`, `enum.from()`, `fmt.debug`, `cmp.eq`, `hash`
    // - Multiple reflection passes per struct (`T.Info.record()`, `#for m in r.members`, `F :: m.ty()`, `#if`, `#continue`)
    let mut src = String::with_capacity(16 * 1024);
    src.push_str("use std.core.option.{ Option }\nuse std.core.enum\nuse std.core.cmp\nuse std.hash\n\n");
    for s_idx in 0..3 {
        writeln!(src, "BigStruct{s_idx} :: struct {{").unwrap();
        for f in 0..48 {
            let ty = match f % 4 {
                0 => "i64",
                1 => "str",
                2 => "bool",
                _ => "u32",
            };
            writeln!(src, "    f{f}: {ty},").unwrap();
        }
        src.push_str("}\n\n");
    }
    src.push_str("BigEnum :: enum: u16 {\n");
    for v in 0..64 {
        writeln!(src, "    v{v},").unwrap();
    }
    src.push_str("}\n\n");
    src.push_str(
        r#"
countI64Fields :: fn($T: type) -> usize {
    r :: T.Info.record() ?? { return 0 }
    n: usize = 0
    #for m in r.members {
        F :: m.ty()
        #if F != i64 { #continue }
        n += 1
    }
    return n
}

sumI64Fields :: fn($T: type, x: in T) -> i64 {
    r :: T.Info.record() ?? { return 0 }
    acc: i64 = 0
    #for m in r.members {
        F :: m.ty()
        #if F != i64 { #continue }
        acc += x.#insert(m.ident())
    }
    return acc
}

sumStrLens :: fn($T: type, x: in T) -> usize {
    r :: T.Info.record() ?? { return 0 }
    acc: usize = 0
    #for m in r.members {
        F :: m.ty()
        #if F != str { #continue }
        acc += x.#insert(m.ident()).len()
    }
    return acc
}

countBoolTrue :: fn($T: type, x: in T) -> usize {
    r :: T.Info.record() ?? { return 0 }
    acc: usize = 0
    #for m in r.members {
        F :: m.ty()
        #if F != bool { #continue }
        if x.#insert(m.ident()) { acc += 1 }
    }
    return acc
}

countEnumVariants :: fn($E: type) -> usize {
    v :: E.Info.variants() ?? { return 0 }
    n: usize = 0
    #for _ in v.variants { n += 1 }
    return n
}

main :: fn() -> i64 {
"#,
    );
    for s_idx in 0..3 {
        writeln!(src, "    s{s_idx} := BigStruct{s_idx}.{{").unwrap();
        for f in 0..48 {
            match f % 4 {
                0 => writeln!(src, "        f{f} = {f}i64,").unwrap(),
                1 => writeln!(src, "        f{f} = \"field_{f}\",").unwrap(),
                2 => writeln!(src, "        f{f} = {},", f % 8 == 2).unwrap(),
                _ => writeln!(src, "        f{f} = {f}u32,").unwrap(),
            }
        }
        src.push_str("    }\n");
        writeln!(
            src,
            "    t{s_idx} := countI64Fields(BigStruct{s_idx}).to(i64) + sumI64Fields(BigStruct{s_idx}, s{s_idx}) + sumStrLens(BigStruct{s_idx}, s{s_idx}).to(i64) + countBoolTrue(BigStruct{s_idx}, s{s_idx}).to(i64)"
        )
        .unwrap();
    }
    src.push_str(
        r#"    e := BigEnum.v42
    en := e.name().len().to(i64) + countEnumVariants(BigEnum).to(i64) + (BigEnum.from(42u16) ?? BigEnum.v0).tag().to(i64)
    return t0 + t1 + t2 + en
}
"#,
    );

    // Warmup + 5 measured runs: split into stdlib/main setup vs comptime checking vs DIL lowering
    let measure = || -> (f64, f64, f64, usize, usize) {
        let t_total = Instant::now();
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
        let file = fe.add_file(app, "main.dk", &src);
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
            .expect("main");
        let t_check = Instant::now();
        let check_key = fe.key(UnitId::Entity(main), dark_lang_frontend::units::EntityStage::Desugared);
        assert!(matches!(fe.run(&[check_key]), Outcome::Done));
        let check_ms = t_check.elapsed().as_secs_f64() * 1000.0;
        let t_lower = Instant::now();
        let lowered = lower(&mut fe, &[main]).expect("lower");
        let lower_ms = t_lower.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        let diags = consumer.take();
        assert!(diags.is_empty(), "diags: {diags}");
        assert!(!lowered.roots.is_empty());
        let ops = lowered.built.module.ops.len();
        let blocks = lowered.built.module.blocks.len();
        (check_ms, lower_ms, total_ms, ops, blocks)
    };

    let (_, _, _, ops, blocks) = measure(); // warmup
    let mut checks = Vec::new();
    let mut lowers = Vec::new();
    let mut totals = Vec::new();
    for _ in 0..5 {
        let (c, l, t, _, _) = measure();
        checks.push(c);
        lowers.push(l);
        totals.push(t);
    }
    checks.sort_by(|a, b| a.total_cmp(b));
    lowers.sort_by(|a, b| a.total_cmp(b));
    totals.sort_by(|a, b| a.total_cmp(b));
    println!(
        "COMPTIME_BENCH median check={:.2}ms lower={:.2}ms total={:.2}ms (min check={:.2}ms lower={:.2}ms) | DIL ops={ops} blocks={blocks}",
        checks[2], lowers[2], totals[2], checks[0], lowers[0]
    );
    dark_lang_frontend::profile::finish();
}

#[test]
fn ct_for_auto_outlines_valued_return_scope_tags_and_inout_fields() {
    let src = r#"
use std.core.reflection.{ TypeInfo }
use std.core.option.{ Option }
use std.core.result.{ Result }
use std.cli.{ opt }

Config :: struct {
    #[opt(long = "x")]
    a0: i64,
    a1: i64,
    #[opt(long = "z")]
    a2: i64,
    a3: i64,
    a4: i64,
}

bump :: fn(x: inout i64, delta: i64) -> () ! i64 {
    if delta < 0 { return .err(-1) }
    x += delta
    return .ok(())
}

applyByName :: fn($T: type, target: inout T, key: str, delta: i64) -> bool ! i64 {
    r :: T.Info.record() ?? { return .ok(false) }
    #for m in r.members {
        F :: m.ty()
        #if F != i64 { #continue }
        tag := m.tag(opt)
        matched := if tag is .some(t) { t.long == key || m.name == key } else { m.name == key }
        if matched {
            bump(&target.#insert(m.ident()), delta)?
            return .ok(true)
        }
    }
    return .ok(false)
}

main :: fn() -> i64 {
    cfg := Config.{ a0 = 1, a1 = 2, a2 = 3, a3 = 4, a4 = 5 }
    r1 := applyByName(Config, &cfg, "x", 10)
    r2 := applyByName(Config, &cfg, "a3", 20)
    r3 := applyByName(Config, &cfg, "missing", 5)
    r4 := applyByName(Config, &cfg, "z", -9)
    assert(r1 is .ok(true))
    assert(r2 is .ok(true))
    assert(r3 is .ok(false))
    assert(r4 is .err(-1))
    // 11 + 2 + 3 + 24 + 5 = 45
    return cfg.a0 + cfg.a1 + cfg.a2 + cfg.a3 + cfg.a4
}
"#;
    // 1. Verify runtime semantics (valued early return, `?` Scope/Break, `m.tag`, `&target.f_i`).
    assert_eq!(run_main(src).unwrap(), Value::Int(45));

    // 2. Verify `applyByName` emitted an outlined `$cl` helper with `inlinehint`.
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
        .expect("main");
    let lowered = lower(&mut fe, &[main]).expect("lower");
    let diags = consumer.take();
    assert!(diags.is_empty(), "diags: {diags}");
    let dil_text = lowered.built.text();
    assert!(
        dil_text.contains("applyByName") && dil_text.contains("$cl0") && dil_text.contains("inlinehint"),
        "expected outlined applyByName $cl0 helper with `inlinehint` in DIL:\n{dil_text}"
    );
}

#[test]
#[ignore]
fn bench_cli_32_fields() {
    use std::fmt::Write;
    use std::time::Instant;

    let mut src = String::from(
        r#"
use std.cli.{ parse, help, opt, pos }

BigCli :: struct {
"#,
    );
    for i in 0..32 {
        match i % 4 {
            0 => writeln!(src, "    flag{i}: bool = false,").unwrap(),
            1 => writeln!(src, "    name{i}: str = \"\",").unwrap(),
            2 => writeln!(src, "    num{i}: i64 = 0,").unwrap(),
            _ => writeln!(src, "    opt{i}: ?str = .none,").unwrap(),
        }
    }
    src.push_str(
        r#"}

main :: fn(args: []str) -> i64 {
    match parse(BigCli, args) {
        .ok(parsed) => {
            help(BigCli)
            return parsed.num2
        }
        .err(_) => return 1
    }
}
"#,
    );

    let measure = || -> (f64, f64, f64, usize, usize, usize) {
        let t_total = Instant::now();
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
        let file = fe.add_file(app, "main.dk", &src);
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
            .expect("main");
        let t_check = Instant::now();
        let check_key =
            fe.key(UnitId::Entity(main), dark_lang_frontend::units::EntityStage::Desugared);
        assert!(matches!(fe.run(&[check_key]), Outcome::Done));
        let check_ms = t_check.elapsed().as_secs_f64() * 1000.0;
        let t_lower = Instant::now();
        let lowered = lower(&mut fe, &[main]).expect("lower");
        let lower_ms = t_lower.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        let diags = consumer.take();
        assert!(diags.is_empty(), "diags: {diags}");
        let ops = lowered.built.module.ops.len();
        let blocks = lowered.built.module.blocks.len();
        let dil = lowered.built.text();
        let inlinehint_fns = dil.matches("inlinehint").count();
        (check_ms, lower_ms, total_ms, ops, blocks, inlinehint_fns)
    };

    let (_, _, _, ops, blocks, inlinehint_fns) = measure();
    let mut checks = Vec::new();
    let mut lowers = Vec::new();
    let mut totals = Vec::new();
    for _ in 0..5 {
        let (c, l, t, _, _, _) = measure();
        checks.push(c);
        lowers.push(l);
        totals.push(t);
    }
    checks.sort_by(|a, b| a.total_cmp(b));
    lowers.sort_by(|a, b| a.total_cmp(b));
    totals.sort_by(|a, b| a.total_cmp(b));
    println!(
        "CLI_32_BENCH median check={:.2}ms lower={:.2}ms total={:.2}ms (min check={:.2}ms lower={:.2}ms) | DIL ops={ops} blocks={blocks} inlinehint_fns={inlinehint_fns}",
        checks[2], lowers[2], totals[2], checks[0], lowers[0]
    );
}

#[test]
fn vm_executes_comptime_loops_slice_methods_and_generic_ext_statics() {
    let src = r#"
use std.core.slice.{ Slice }

sumDims :: fn($Dims: []isize) -> isize {
    acc: isize = 0
    for k in 0usize..Dims.len() {
        acc = acc + Dims[k]
    }
    return acc
}

ShapeBuf :: struct($Dims: []isize) {
    strides: [Dims.len()]usize,
}

extend ShapeBuf($Dims) {
    rankViaLoop :: fn() -> usize {
        c: usize = 0
        i: usize = 0
        while i < Dims.len() {
            c = c + 1
            i = i + 1
        }
        return c
    }

    firstDimOrZero :: fn() -> isize {
        return match Dims.first() {
            .some(v) => v,
            .none => 0,
        }
    }
}

main :: fn() -> i64 {
    s :: sumDims([2, 3, 4])
    r :: ShapeBuf([2, 3, 4]).rankViaLoop()
    f :: ShapeBuf([7, 8]).firstDimOrZero()
    empty :: ShapeBuf([]).firstDimOrZero()
    b: ShapeBuf([2, 3, 4]) = ShapeBuf([2, 3, 4]).{ strides = [12, 4, 1] }
    return (s + f + empty).to(i64, .wrap) + r.to(i64, .wrap) + b.strides.len().to(i64, .wrap)
}
"#;
    let out = run_main(src).unwrap();
    // s = 9, f = 7, empty = 0, r = 3, b.strides.len() = 3 -> 9 + 7 + 0 + 3 + 3 = 22
    assert_eq!(out, Value::Int(22));
}

#[test]
fn vm_executes_top_level_and_local_constants_with_loops_floats_and_overloaded_ops() {
    let src = r#"
Vec2 :: struct { x: i64, y: i64 }

+ :: fn.op(a: Vec2, b: Vec2) -> Vec2 = Vec2.{ x = a.x + b.x, y = a.y + b.y }

TOP_SUM :: {
    s: i64 = 0
    for i in 0i64..10 {
        s = s + i
    }
    s
}

TOP_VEC :: Vec2.{ x = 1, y = 2 } + Vec2.{ x = 3, y = 4 }

TOP_FLOAT :: 1.5 + 2.5 * 3.0

genericLoopConst :: fn($N: i64) -> i64 {
    localSum :: {
        acc: i64 = 0
        k: i64 = 1
        while k <= N {
            acc = acc + k
            k = k + 1
        }
        acc
    }
    return localSum
}

main :: fn() -> i64 {
    lv :: Vec2.{ x = 10, y = 20 } + TOP_VEC
    g := genericLoopConst(5)
    f := TOP_FLOAT.to(i64, .clamp)
    return TOP_SUM + lv.x + lv.y + g + f
}
"#;
    let out = run_main(src).unwrap();
    // TOP_SUM = 45, TOP_VEC = (4, 6), lv = (14, 26), g = 15, f = 9 -> 45 + 14 + 26 + 15 + 9 = 109
    assert_eq!(out, Value::Int(109));
}

#[test]
fn vm_executes_type_position_array_lengths_and_generic_const_args() {
    let src = r#"
use std.core.array.{ FixedArray }

LoopArr :: [{
    n: usize = 0
    for i in 1usize..4 {
        n = n + i
    }
    n
}]i64

FloatArr :: FixedArray(i64, (2.5 + 1.5).to(usize, .clamp))

main :: fn() -> i64 {
    a: LoopArr = [1, 2, 3, 4, 5, 6]
    b: FloatArr = [10, 20, 30, 40]
    return a.len().to(i64, .wrap) + b.len().to(i64, .wrap) + a[5] + b[3]
}
"#;
    let out = run_main(src).unwrap();
    // a.len() = 6, b.len() = 4, a[5] = 6, b[3] = 40 -> 56
    assert_eq!(out, Value::Int(56));
}

#[test]
fn vm_executes_within_enum_discriminants_ct_if_and_ct_match() {
    let src = r#"
Small :: i64 within {
    lo: i64 = 1
    while lo < 4 { lo = lo + 1 }
    lo
}..={
    hi: i64 = 0
    for i in 1i64..=5 { hi = hi + i }
    hi
}

Status :: enum {
    ok = {
        s: i64 = 0
        for i in 1i64..=4 { s = s + i }
        s
    },
    warn = (10.5 + 9.5).to(i64, .clamp),
}

pickBranch :: fn($N: i64) -> i64 {
    #if ({
        s: i64 = 0
        k: i64 = 1
        while k <= N {
            s = s + k
            k = k + 1
        }
        s > 10
    }) {
        return 100
    } else {
        return 1
    }
}

main :: fn() -> i64 {
    v: Small = 10
    a := pickBranch(5)
    b := pickBranch(3)
    m := #match ({
        x: i64 = 1
        while x < 4 { x = x + 1 }
        x
    }) {
        4 => 7i64,
        _ => 0i64,
    }
    return v.to(i64) + Status.ok.tag().to(i64) + Status.warn.tag().to(i64) + a + b + m
}
"#;
    let out = run_main(src).unwrap();
    // v=10, ok=10, warn=20, a=100, b=1, m=7 -> 148
    assert_eq!(out, Value::Int(148));
}

#[test]
fn vm_executes_call_site_const_args_and_ct_for_iterable() {
    let src = r#"
addConst :: fn($N: i64, x: i64) -> i64 = x + N

main :: fn() -> i64 {
    r := addConst((12.5 + 2.5).to(i64, .clamp), 10)
    total: i64 = 0
    #for v in ({
        arr: [3]i64 = [0, 0, 0]
        i: usize = 0
        while i < 3 {
            arr[i] = (i.to(i64, .wrap) + 1) * 10
            i = i + 1
        }
        arr
    }) {
        total = total + v
    }
    return r + total
}
"#;
    let out = run_main(src).unwrap();
    // r = 15 + 10 = 25, total = 10 + 20 + 30 = 60 -> 85
    assert_eq!(out, Value::Int(85));
}

#[test]
fn vm_marshals_comptime_arena_pointer_across_vm_calls() {
    let src = r#"
use std.core.ptr.{ Ptr }
use std.core.reflection

@extern(name = "malloc")
@contextless
malloc :: fn(bytes: usize) -> Ptr(u8)

Node :: struct {
    val: i64,
    next: Option(Ptr(Node)),
}

makeList :: fn(a: i64, b: i64) -> Ptr(Node) {
    tail := unsafe { malloc(64).cast(Node) }
    head := unsafe { malloc(64).cast(Node) }
    unsafe {
        tail.write(Node.{ val = b, next = .none })
        head.write(Node.{ val = a, next = .some(tail) })
    }
    return head
}

sumList :: fn(head: Ptr(Node)) -> i64 {
    h := unsafe { head.read() }
    rest := match h.next {
        .some(t) => unsafe { t.read().val },
        .none => 0,
    }
    return h.val + rest
}

LIST :: makeList(30, 47)
TOTAL :: sumList(LIST)

main :: fn() -> i64 = TOTAL
"#;
    let out = run_main(src).unwrap();
    assert_eq!(out, Value::Int(77));
}

#[test]
fn vm_marshals_function_arguments_thin_and_fat() {
    let src = r#"
addTen :: fn(x: i64) -> i64 = x + 10
mulTwo :: fn(x: i64) -> i64 = x * 2

applyFat :: fn(f: fn(i64) -> i64, x: i64) -> i64 = f(x)
applyThin :: fn(f: fn.thin(i64) -> i64, x: i64) -> i64 = f(x)

A :: applyFat(addTen, 32)
B :: applyThin(mulTwo, 15)

main :: fn() -> i64 = A + B
"#;
    let out = run_main(src).unwrap();
    // 42 + 30 = 72
    assert_eq!(out, Value::Int(72));
}

#[test]
fn f128_constant_slice_assert_and_dyn_abi() {
    let src = r#"
use std.core.assert.{ assert }
use std.core.dyn.{ Dyn }

Scorer :: trait {
    add :: fn(self, x: f128) -> f128
}

Offset :: struct { bias: f128 }

extend Offset: Scorer {
    add :: fn(self, x: f128) -> f128 = self.bias + x
}

VALS: Slice(f128) : [1.5f128, 2.25f128]

callDyn :: fn(s: Dyn(Scorer), x: f128) -> f128 = s.add(x)

main :: fn() -> i64 {
    sum: f128 = VALS[0] + VALS[1]
    assert(sum == 3.75f128)
    off := Offset.{ bias = 0.25f128 }
    total := callDyn(&off, sum)
    assert(total == 4.0f128)
    return 4
}
"#;
    let out = run_main(src).unwrap();
    assert_eq!(out, Value::Int(4));
}

#[test]
fn softfloat_f128_f16_bf16_runtime_and_comptime() {
    let src = r#"
use std.core.assert.{ assert }
softfloat :: use std.core.softfloat

// Comptime f128 arithmetic via std.core.softfloat
quadMath :: fn(a: f128, b: f128) -> f128 {
    s := a + b
    d := s - 0.5f128
    p := d * 3.0f128
    return p / 2.0f128
}

// (1.5 + 2.5 - 0.5) * 3 / 2 = 3.5 * 3 / 2 = 5.25
CT_QUAD :: quadMath(1.5f128, 2.5f128)

main :: fn() -> i64 {
    // Comptime result check
    assert(CT_QUAD == 5.25f128)
    assert(CT_QUAD.to(f64) == 5.25)
    assert(CT_QUAD.to(f32) == 5.25f)
    assert(5.25.to(f128) == 5.25f128)
    assert(5.25f.to(f128) == 5.25f128)

    // True > 53-bit quad precision (f64 rounds 1.0 + 2^-60 to 1.0, f128 preserves it)
    one: f128 = 1.0f128
    tiny: f128 = 1.0f128 / 1152921504606846976.0f128 // 2^-60
    sum := one + tiny
    assert(sum > one)
    assert(sum != one)
    assert(sum - one == tiny)

    // Negation, abs, copysign, ordering
    neg := -CT_QUAD
    assert(neg < 0.0f128)
    assert(neg.abs() == CT_QUAD)
    assert(CT_QUAD.copysign(-1.0f128) == neg)
    assert(1.0f128 <= 1.0f128 && 2.0f128 >= 1.0f128)

    // NaN semantics (0.0 / 0.0)
    nan := 0.0f128 / 0.0f128
    assert(nan != nan)
    assert(!(nan == nan))
    assert(!(nan < 0.0f128) && !(nan > 0.0f128))

    // f16 & bf16 soft-float fallback routines directly
    h1 := softfloat.f32ToF16(1.5f)
    h2 := softfloat.f32ToF16(2.25f)
    assert(softfloat.f16ToF32(softfloat.f16Add(h1, h2)) == 3.75f)
    assert(softfloat.f16ToF32(softfloat.f16Mul(h1, h2)) == 3.375f)
    assert(softfloat.f16ToF32(softfloat.f16Div(softfloat.f32ToF16(7.5f), h1)) == 5.0f)

    b1 := softfloat.f32ToBf16(1.5f)
    b2 := softfloat.f32ToBf16(2.5f)
    assert(softfloat.bf16ToF32(softfloat.bf16Add(b1, b2)) == 4.0f)
    assert(softfloat.bf16ToF32(softfloat.bf16Mul(b1, b2)) == 3.75f)
    assert(softfloat.bf16ToF32(softfloat.bf16Sub(b2, b1)) == 1.0f)

    return 0
}
"#;
    let out = run_main(src).unwrap();
    assert_eq!(out, Value::Int(0));
}

#[test]
fn spread_tuple_into_non_variadic_and_variadic_calls() {
    let src = r#"
combine :: fn(a: i64, flag: bool, b: i64) -> i64 = if flag { a + b } else { a - b }

sumAll :: fn(...xs: i64) -> i64 {
    total: i64 = 0
    for x in xs {
        total += x
    }
    return total
}

main :: fn() -> i64 {
    t: (i64, bool, i64) = (10, true, 7)
    r1 := combine(...t)
    r2 := combine(...(20, false, 3))
    pair: (i64, i64) = (2, 3)
    r3 := sumAll(1, ...pair, ...(4, 5))
    // 17 + 17 + 15 = 49
    return r1 + r2 + r3
}
"#;
    let out = run_main(src).unwrap();
    assert_eq!(out, Value::Int(49));
}

#[test]
fn fn_type_params_result_and_union_arena_snapshot() {
    let src = r#"
use std.core.ptr.{ Ptr }
use std.core.reflection

@extern(name = "malloc")
@contextless
malloc :: fn(bytes: usize) -> Ptr(u8)

F :: (fn(i64, bool, i64) -> i64)

pick :: fn(a: i64, flag: bool, b: i64) -> i64 = if flag { a + b } else { a - b }

Bits :: union {
    asI64: i64,
    asU64: u64,
}

makeUnionPtr :: fn(v: i64) -> Ptr(Bits) {
    p := unsafe { malloc(16).cast(Bits) }
    unsafe { p.write(Bits.{ asI64 = v }) }
    return p
}

readUnionPtr :: fn(p: Ptr(Bits)) -> i64 = unsafe { p.read().asI64 }

U_PTR :: makeUnionPtr(55)
U_VAL :: readUnionPtr(U_PTR)

main :: fn() -> i64 {
    args: F.Params = (12, true, 10)
    res: F.Result = pick(...args)
    // 22 + 55 = 77
    return res + U_VAL
}
"#;
    let out = run_main(src).unwrap();
    assert_eq!(out, Value::Int(77));
}

#[test]
fn vm_executes_variadic_functions_at_comptime() {
    let src = r#"
sumScaled :: fn(...xs: i64, scale: i64 = 1) -> i64 {
    total: i64 = 0
    for x in xs {
        total += x
    }
    return total * scale
}

sumThree :: fn(...[3] xs: i64) -> i64 = xs[0] + xs[1] + xs[2]

PAIR: (i64, i64) : (4i64, 5i64)

A :: sumScaled(10, 20, 30)
B :: sumScaled(1, ...PAIR, scale = 2)
C :: sumThree(7, 8, 9)

main :: fn() -> i64 = A + B + C
"#;
    let out = run_main(src).unwrap();
    // 60 + 20 + 24 = 104
    assert_eq!(out, Value::Int(104));
}

#[test]
fn mixed_dynamic_slice_spread_in_variadic_calls() {
    let src = r#"
weightedSum :: fn(...xs: i64) -> i64 {
    total: i64 = 0
    idx: i64 = 1
    for x in xs {
        total += x * idx
        idx += 1
    }
    return total
}

main :: fn() -> i64 {
    a1: [2]i64 = [20, 30]
    a2: [2]i64 = [50, 60]
    s1: Slice(i64) = a1
    s2: Slice(i64) = a2
    // Sequence: [10, 20, 30, 40, 50, 60, 70]
    // Weighted: 10*1 + 20*2 + 30*3 + 40*4 + 50*5 + 60*6 + 70*7 = 10+40+90+160+250+360+490 = 1400
    return weightedSum(10, ...s1, 40, ...s2, 70)
}
"#;
    let out = run_main(src).unwrap();
    assert_eq!(out, Value::Int(1400));
}

#[test]
fn reflection_member_and_variant_ident_splice() {
    let src = r#"
use std.core.reflection
use std.core.syntax.{ Code }

Vec2 :: struct { x: i64, y: i64 }
Dir :: enum { up, down }

getField :: fn($T: type, $idx: usize, obj: Code) -> Code {
    rec :: T.Info.record() ?? { return #code { 0 } }
    id := rec.members[idx].ident()
    return #code { #insert(obj).#insert(id) }
}

main :: fn() -> i64 {
    v := Vec2.{ x = 13, y = 29 }
    a := #insert(getField(Vec2, 0, v))
    b := #insert(getField(Vec2, 1, v))
    vars :: Dir.Info.variants() ?? { return -1 }
    vid :: vars.variants[1].ident()
    d := Dir.#insert(vid)
    bonus: i64 = match d {
        .up => 1,
        .down => 100,
    }
    return a + b + bonus
}
"#;
    let out = run_main(src).unwrap();
    // 13 + 29 + 100 = 142
    assert_eq!(out, Value::Int(142));
}

#[test]
fn syntax_handles_show_debug_and_ident_text() {
    let src = r#"
use std.core.reflection
use std.core.syntax.{ Code, Token }
use std.core.fmt.{ CountingWriter, Format }

Pair :: struct { alpha: i64, beta: i64 }

measure :: fn() -> usize {
    rec :: Pair.Info.record() ?? { return 0 }
    id := rec.members[0].ident()
    tok := Token.ident("hello")
    code := #code { 1 + 2 }

    cw := CountingWriter.new()
    f := Format.{}

    // "alpha" (5) + "\"alpha\"" (7)
    id.show(&cw, f)
    id.debug(&cw, f)
    // "hello" (5) + "\"hello\"" (7)
    tok.show(&cw, f)
    tok.debug(&cw, f)
    // code.text() (codeLen) + quoted code.text() (codeLen + 2)
    code.show(&cw, f)
    code.debug(&cw, f)

    base := cw.count()
    codeLen := code.text().len()
    // base - (2 * codeLen + 2) == 5 + 7 + 5 + 7 == 24
    return (base - (2 * codeLen + 2)) * 100 + id.text().len()
}

RES :: measure()

main :: fn() -> usize = RES
"#;
    let out = run_main(src).unwrap();
    // 24 * 100 + 5 = 2405
    assert_eq!(out, Value::Int(2405));
}

#[test]
fn vm_executes_variadic_packs_and_spliced_schema_structs() {
    let src = r#"
use std.core.schema

sumInferred :: fn(...[$N] xs: usize) -> usize {
    total: usize = 0
    for x in xs {
        total += x
    }
    return total * 10 + N
}

sumWild :: fn(...[_] xs: usize) -> usize {
    total: usize = 0
    for x in xs {
        total += x
    }
    return total
}

Base :: struct { a: usize, b: usize }

Tagged :: struct($T: type) {
    ..T.Schema,
    tag: usize,
}

makeTagged :: fn(a: usize, b: usize, tag: usize) -> Tagged(Base) {
    return Tagged(Base).{ a = a, b = b, tag = tag }
}

sumTagged :: fn(t: Tagged(Base)) -> usize {
    return t.a + t.b + t.tag
}

V1 :: sumInferred(3, 4, 5)
V2 :: sumWild(10, 20)
T1 :: makeTagged(7, 8, 9)
S1 :: sumTagged(T1)

main :: fn() -> usize = V1 + V2 + S1
"#;
    let out = run_main(src).unwrap();
    // V1 = (3+4+5)*10 + 3 = 123
    // V2 = 30
    // S1 = 7 + 8 + 9 = 24
    // Total = 177
    assert_eq!(out, Value::Int(177));
}

#[test]
fn run_inside_code_quote_and_insert() {
    let src = r#"
use std.core.syntax.{ Code }

compute :: fn(a: i64, b: i64) -> i64 {
    acc: i64 = 0
    for i in a..b {
        acc += i * i
    }
    return acc
}

makeExpr :: fn(x: Code) -> Code {
    return #code {
        c := #run compute(1, 5)
        (#run compute(2, 4)) + c + #insert(x)
    }
}

main :: fn() -> i64 {
    v: i64 = 12
    // compute(1, 5) = 1 + 4 + 9 + 16 = 30
    // compute(2, 4) = 4 + 9 = 13
    // 13 + 30 + 12 = 55
    return #insert(makeExpr(v))
}
"#;
    let out = run_main(src).unwrap();
    assert_eq!(out, Value::Int(55));
}

#[test]
fn wide_int_256_comptime_vm_marshaling() {
    let src = r#"
makeWideU :: fn(shift: u256, lo: u256) -> u256 {
    one: u256 = 1
    return (one << shift) + lo
}

addWideU :: fn(a: u256, b: u256) -> u256 = a + b

makeWideNeg :: fn(shift: i256, lo: i256) -> i256 {
    one: i256 = 1
    return -((one << shift) + lo)
}

U_BIG :: makeWideU(200, 42)
U_SUM :: addWideU(U_BIG, 8)
I_NEG :: makeWideNeg(200, 17)

main :: fn() -> i64 {
    expectedU := makeWideU(200, 50)
    if U_SUM != expectedU { return 1 }
    expectedI := makeWideNeg(200, 17)
    if I_NEG != expectedI { return 2 }
    // Verify U_SUM > U_BIG and I_NEG < 0 at runtime too
    if !(U_SUM > U_BIG) { return 3 }
    zero: i256 = 0
    if !(I_NEG < zero) { return 4 }
    return 0
}
"#;
    let out = run_main(src).unwrap();
    assert_eq!(out, Value::Int(0));
}

#[test]
fn some_fn_value_closure_comptime_vm_marshaling() {
    let src = r#"
makeAdder :: fn(base: i64) -> some fn(i64) -> i64 {
    return { [move base] |x: i64| x + base }
}

ADD5 :: makeAdder(5)

main :: fn() -> i64 {
    return ADD5(37)
}
"#;
    let out = run_main(src).unwrap();
    assert_eq!(out, Value::Int(42));
}

#[test]
fn meta_decl_of_and_decl_queries() {
    let src = r#"
use std.core.meta.{ declOf, DeclKind }
use std.core.fmt.{ CountingWriter, Format }

/// A documented 2D widget.
Widget :: struct { x: i64, y: i64 }

@private(file)
Mode :: enum { a, b }

inspect :: fn() -> usize {
    d1 := declOf(Widget) ?? { return 1 }
    d2 := declOf(Mode) ?? { return 2 }
    if d1.name() != "Widget" { return 3 }
    if d1.ident().text() != "Widget" { return 4 }
    if d1.kind() != .record { return 5 }
    if !d1.isPublic() { return 6 }
    if d1.doc().len() == 0 { return 7 }

    if d2.name() != "Mode" { return 8 }
    if d2.kind() != .variants { return 9 }
    if d2.isPublic() { return 10 }

    cw := CountingWriter.new()
    d1.show(&cw, Format.{})
    if cw.count() == 0 { return 11 }
    if declOf(i64) is .some(_) { return 12 }
    return 0
}

RES :: inspect()

main :: fn() -> usize = RES
"#;
    let out = run_main(src).unwrap();
    assert_eq!(out, Value::Int(0));
}

#[test]
fn default_trait_auto_impl_struct_literals_and_generics() {
    let src = r#"
use std.core.default.{ take }

Vec3 :: struct { x: i64, y: i64, z: i64 }

Custom :: struct { port: i64, host: str }

extend Custom: Default {
    default :: fn() -> Self = .{ port = 8080, host = "localhost" }
}

Holder :: struct {
    cfg: Custom,
    count: i64,
}

makeDefault :: fn($T: type) -> T where Default(T) {
    x: T = .{}
    return x
}

main :: fn() -> i64 {
    // 1. Primitives & core types
    if i64.default() != 0 { return 1 }
    if bool.default() != false { return 2 }
    if str.default().len() != 0 { return 3 }
    if Option(i64).default() is .some(_) { return 4 }

    // 2. Auto-default ZeroValid struct via A.{}, .{}, and A.{ x = 7, .. }
    v0 := Vec3.{}
    v1: Vec3 = .{}
    v2 := Vec3.{ x = 7, .. }
    if v0.x != 0 || v0.y != 0 || v0.z != 0 { return 5 }
    if v1.x != 0 || v1.y != 0 || v1.z != 0 { return 6 }
    if v2.x != 7 || v2.y != 0 || v2.z != 0 { return 7 }

    // 3. Custom Default override respected by C.{}, C.{ port = 9000, .. }, and nested Holder.{}
    c0 := Custom.{}
    if c0.port != 8080 || c0.host != "localhost" { return 8 }
    c1 := Custom.{ port = 9000, .. }
    if c1.port != 9000 || c1.host != "localhost" { return 9 }
    h0 := Holder.{}
    if h0.cfg.port != 8080 || h0.cfg.host != "localhost" || h0.count != 0 { return 10 }

    // 4. Generic Default creation via `.{}`
    gv := makeDefault(Vec3)
    gc := makeDefault(Custom)
    if gv.x != 0 || gc.port != 8080 { return 11 }

    // 5. Option.unwrapOrDefault and default.take
    noneOpt: Option(i64) = .none
    someOpt: Option(i64) = .some(42)
    if noneOpt.unwrapOrDefault() != 0 { return 12 }
    if someOpt.unwrapOrDefault() != 42 { return 13 }

    n: i64 = 99
    old := take(&n)
    if old != 99 || n != 0 { return 14 }

    return 0
}
"#;
    let out = run_main(src).unwrap();
    assert_eq!(out, Value::Int(0));
}

#[test]
fn no_default_opt_out_is_enforced_directly_and_transitively() {
    let src = r#"
NoDef :: struct: ~Default { id: i64 }
Wrap :: struct { inner: NoDef, tag: i64 }

main :: fn() -> i64 {
    a := NoDef.{}
    b := NoDef.{ id = 1, .. }
    c := Wrap.{}
    return a.id + b.id + c.tag
}
"#;
    let err = run_main(src).unwrap_err();
    assert!(
        err.contains("NoDef") && err.contains("Wrap"),
        "expected errors for ~Default struct NoDef and transitive Wrap, got:\n{err}"
    );
}

#[test]
fn comptime_run_string_concat_and_interp_as_str() {
    let src = r#"
+ :: fn.op($l: str, $r: str) -> str {
    return #run f"{l}{r}"
}

tag :: fn($T: type, $x: T) -> str {
    return #run f"val={x}"
}

main :: fn() -> i64 {
    s :: "hello" + "world"
    if s != "helloworld" { return 1 }

    s2 := "a" + "b"
    if s2 != "ab" { return 2 }

    e1 :: "" + ""
    if e1 != "" { return 3 }

    e2 :: "" + "x"
    if e2 != "x" { return 4 }

    e3 :: "y" + ""
    if e3 != "y" { return 5 }

    c :: ("foo" + "_") + "bar"
    if c != "foo_bar" { return 6 }

    d :: #run f"num={42}"
    if d != "num=42" { return 7 }

    t1 :: tag(i64, 99)
    if t1 != "val=99" { return 8 }

    t2 :: tag(str, "ok")
    if t2 != "val=ok" { return 9 }

    return 0
}
"#;
    let out = run_main(src).unwrap();
    assert_eq!(out, Value::Int(0));
}

#[test]
fn declaration_macros_run_on_struct_enum_union_and_fn() {
    let src = r#"
use std.core.meta.{Declared, Header, Sized, Change}

addSum :: fn(s: Header(.record)) -> Change {
    name := s.decl().ident()
    nFields := s.members().len()
    return .add(#code {
        extend #insert(name) {
            sum :: fn(self) -> i64 = self.x + self.y
            fieldCount :: fn() -> usize = #insert(nFields)
        }
    })
}

addEnumTag :: fn(e: Header(.variants), val: i64) -> Change {
    name := e.decl().ident()
    nVars := e.members().len()
    return .add(#code {
        extend #insert(name) {
            magic :: fn() -> i64 = #insert(val)
            variantCount :: fn() -> usize = #insert(nVars)
        }
    })
}

addUnionSize :: fn(u: Sized(.record)) -> Change {
    name := u.decl().ident()
    sz := u.size()
    return .add(#code {
        extend #insert(name) {
            byteSize :: fn() -> u64 = #insert(sz)
        }
    })
}

addCompanion :: fn(f: Declared(.function)) -> Change {
    return .add(#code {
        fnCompanion :: fn() -> i64 = 123
    })
}

#[addSum]
Point :: struct {
    x: i64,
    y: i64,
}

#[addEnumTag(77)]
Color :: enum {
    red,
    green,
    blue,
}

#[addUnionSize]
Bits :: union {
    i: i64,
    f: f64,
}

#[addCompanion]
dummy :: fn() -> i64 = 0

main :: fn() -> i64 {
    p := Point.{ x = 10, y = 32 }
    if p.sum() != 42 { return 1 }
    if Point.fieldCount() != 2 { return 2 }
    if Color.magic() != 77 { return 3 }
    if Color.variantCount() != 3 { return 4 }
    if Bits.byteSize() != 8 { return 5 }
    if fnCompanion() != 123 { return 6 }
    return dummy()
}
"#;
    let out = run_main(src).unwrap();
    assert_eq!(out, Value::Int(0));
}

#[test]
fn implicit_static_method_calls_work_on_non_nominal_and_generic_simd_types() {
    let src = r#"
MyVec :: struct($T: type = f32, $D: usize where D <= 4 && D > 1) {
    data: Simd(T, .fixed(D)),
}

extend MyVec($T, $D) {
    zero :: fn() -> Self = .{ data = .splat(0) }
    filled :: fn(v: T) -> Self = .{ data = .splat(v) }
}

main :: fn() -> i64 {
    a := MyVec(f32, 4).zero()
    b := MyVec(f32, 4).filled(3.0)
    c: f32x4 = .splat(2.0)
    d: i32x4 = .splat(5)
    if a.data.get(0) != 0.0 || a.data.get(3) != 0.0 { return 1 }
    if b.data.get(0) != 3.0 || b.data.get(3) != 3.0 { return 2 }
    if c.get(0) != 2.0 || c.get(3) != 2.0 { return 3 }
    if d.get(0) != 5 || d.get(3) != 5 { return 4 }
    return 0
}
"#;
    let out = run_main(src).unwrap();
    assert_eq!(out, Value::Int(0));
}

#[test]
fn comprehensive_meta_decl_param_and_member_reflection() {
    let src = r#"
use std.core.meta.{Header, Change}

inspectRec :: fn(h: Header(.record)) -> Change {
    d := h.decl()
    ps := d.params()
    ms := h.members()
    pCount := ps.len()
    mCount := ms.len()
    hasC := d.hasRepr("c")
    hasDef0 := ps[0].defaultCode is .some(_)
    hasWhere1 := ps[1].whereClause is .some(_)
    isGen := d.isGeneric()
    m0HasDef := ms[0].defaultCode() is .some(_)
    m1Priv := !ms[1].isPublic()
    optOutCount := d.optedOut().len()
    return .add(#code {
        metaCheck :: fn() -> i64 {
            if #insert(pCount) != 2 { return 1 }
            if #insert(mCount) != 2 { return 2 }
            if !#insert(hasC) { return 3 }
            if !#insert(hasDef0) { return 4 }
            if !#insert(hasWhere1) { return 5 }
            if !#insert(isGen) { return 6 }
            if !#insert(m0HasDef) { return 7 }
            if !#insert(m1Priv) { return 8 }
            if #insert(optOutCount) != 1 { return 9 }
            return 0
        }
    })
}

#[inspectRec]
@repr(c)
Boxed :: struct($T: type = i64, $N: usize where N > 0): ~Default {
    val: T = 0,
    @private
    tag: u8,
}

main :: fn() -> i64 = metaCheck()
"#;
    let out = run_main(src).unwrap();
    assert_eq!(out, Value::Int(0));
}

#[test]
fn field_type_queries_on_types_and_values() {
    let src = r#"
use std.core.simd.{Simd}
use std.core.mem.{zeroed}

Point :: struct {
    x: i32,
    y: f64,
}

Outer :: struct {
    inner: Point,
    tag: u8,
}

Base :: struct {
    id: i64,
}

Derived :: struct {
    using base: Base,
    flag: bool,
}

Pair :: (a: i32, b: f64)

MyVec :: struct($T: type, $D: usize) {
    data: Simd(T, .fixed(D)),
}

extend MyVec($T, $D) {
    zerp :: fn() -> Self = .{ data = unsafe { zeroed(Self.data.Type) } }

    check_self_field_type :: fn(self) -> usize {
        ST :: self.data.Type
        z := unsafe { zeroed(ST) }
        _ = z
        return ST.Info.lanes
    }
}

TopX :: Point.x.Type
TopNested :: Outer.inner.y.Type
TopUsing :: Derived.id.Type
TopTuple :: Pair.b.Type
TopVecData :: MyVec(f32, 4).data.Type

main :: fn() -> i64 {
    v := MyVec(f32, 4).zerp()
    if v.check_self_field_type() != 4 { return 1 }

    p := Point.{ x = 42, y = 3.5 }
    XT :: p.x.Type
    zx: XT = unsafe { zeroed(p.x.Type) }
    if zx != 0 { return 2 }

    tx: TopX = 10
    ty: TopNested = 2.5
    tu: TopUsing = 99
    tt: TopTuple = 1.25
    tv: TopVecData = unsafe { zeroed(MyVec(f32, 4).data.Type) }
    _ = (tx, ty, tu, tt, tv)

    return 0
}
"#;
    let out = run_main(src).unwrap();
    assert_eq!(out, Value::Int(0));
}

#[test]
fn bare_type_field_without_type_suffix_is_rejected() {
    let runtime_src = r#"
Point :: struct { x: i32 }
main :: fn() -> i64 {
    v := Point.x
    return v.(i64)
}
"#;
    assert!(
        run_main(runtime_src).is_err(),
        "bare `Point.x` without `.Type` should be rejected"
    );

    let top_const_src = r#"
Point :: struct { x: i32 }
X :: Point.x
main :: fn() -> i64 = X.(i64)
"#;
    assert!(
        run_main(top_const_src).is_err(),
        "bare top-level `X :: Point.x` without `.Type` should be rejected"
    );

    let local_const_src = r#"
Point :: struct { x: i32 }
main :: fn() -> i64 {
    p := Point.{ x = 1 }
    X :: p.x
    return X.(i64)
}
"#;
    assert!(
        run_main(local_const_src).is_err(),
        "bare local `X :: p.x` without `.Type` should be rejected"
    );
}

#[test]
fn return_type_inference_through_unsafe_and_type_hole_disambiguation() {
    let src = r#"
use std.core.simd.{Simd}
use std.core.mem.{zeroed}

makeZero :: fn() -> $T {
    return unsafe { zeroed(T) }
}

MyVec :: struct($T: type, $D: usize) {
    data: Simd(T, .fixed(D)),
}

extend MyVec($T, $D) {
    zero1 :: fn() -> Self = unsafe { makeZero() }
    zero2 :: fn() -> Self = unsafe { zeroed(_) }

    check_array_hole :: fn(self) -> usize {
        v: [D]T = unsafe { zeroed(_) }
        self.data.store(&v, 0)
        return D
    }
}

pick :: fn($T: type) -> T {
    return unsafe { zeroed(T) }
}
pick :: fn(x: i32) -> i32 = x + 10

add :: fn(a: i32, b: i32) -> i32 = a + b

main :: fn() -> i64 {
    a: i32 = unsafe { makeZero() }
    b: i32 = unsafe { zeroed(_) }
    if a != 0 || b != 0 { return 1 }

    v1 := MyVec(f32, 4).zero1()
    v2 := MyVec(f32, 4).zero2()
    if v1.check_array_hole() != 4 { return 2 }
    if v2.check_array_hole() != 4 { return 3 }

    p_val: i64 = pick(_)
    if p_val != 0 { return 4 }

    p_fn: fn(i32) -> i32 = pick(_)
    if p_fn(5) != 15 { return 5 }

    inc := add(_, 1)
    if inc(41) != 42 { return 6 }

    return 0
}
"#;
    let out = run_main(src).unwrap();
    assert_eq!(out, Value::Int(0));

    let unconstrained = r#"
use std.core.mem.{zeroed}
main :: fn() -> i64 {
    x := unsafe { zeroed(_) }
    _ = x
    return 0
}
"#;
    assert!(
        run_main(unconstrained).is_err(),
        "unconstrained `zeroed(_)` without expected type should be rejected"
    );
}

#[test]
fn universal_display_and_trait_opt_out() {
    let src = r#"
use std.core.simd.{Simd}
use std.core.dyn.{Dyn}
use std.core.fmt.{Display, Writer, Format, FixedWriter}

MyVec :: struct($T: type, $D: usize) {
    data: Simd(T, .fixed(D)),
}

MyUnion :: union {
    i: i32,
    f: f32,
}

Custom :: struct {
    x: i32,
}

extend Custom: Display {
    show :: fn(self, w: inout Dyn(Writer), f: Format) {
        w.print(f"Custom({self.x})")
    }
}

add1 :: fn(x: i32) -> i32 = x + 1

render :: fn(x: $T, buf: inout [256]u8) -> str {
    view := buf.asView()
    w := FixedWriter.fromBuf(out view)
    x.show(&w, Format.{})
    return w.asStr()
}

main :: fn() -> i64 {
    buf: [256]u8 = unsafe { std.core.mem.zeroed(_) }

    vf: f32x4 = [1.0, 2.0, 3.0, 4.0]
    vi: i32x4 = [10, 20, 30, 40]
    vm: boolx4 = [true, false, true, false]
    if render(vf, inout buf) != "[1.0, 2.0, 3.0, 4.0]" { return 1 }
    if render(vi, inout buf) != "[10, 20, 30, 40]" { return 2 }
    if render(vm, inout buf) != "[true, false, true, false]" { return 3 }

    mv := MyVec(f32, 4).{ data = [1.0, 2.0, 3.0, 4.0] }
    if render(mv, inout buf) != "MyVec(f32, 4) { data: [1.0, 2.0, 3.0, 4.0] }" { return 4 }

    u: () = ()
    if render(u, inout buf) != "()" { return 5 }

    un := MyUnion.{ i = 42 }
    if render(un, inout buf) != "MyUnion { <union> }" { return 6 }

    fp: fn(i32) -> i32 = add1
    if render(fp, inout buf).len() == 0 { return 7 }

    c := Custom.{ x = 7 }
    if render(c, inout buf) != "Custom(7)" { return 8 }

    return 0
}
"#;
    let out = run_main(src).unwrap();
    assert_eq!(out, Value::Int(0));

    let opt_out_src = r#"
use std.core.fmt.{Display, Format, FixedWriter}

Secret :: struct: ~Display {
    token: i32,
}

main :: fn() -> i64 {
    buf: [64]u8 = unsafe { std.core.mem.zeroed(_) }
    view := buf.asView()
    w := FixedWriter.fromBuf(out view)
    s := Secret.{ token = 123 }
    s.show(&w, Format.{})
    return 0
}
"#;
    assert!(
        run_main(opt_out_src).is_err(),
        "struct opting out with `: ~Display` should not satisfy Display or inherit blanket `.show`"
    );
}

#[test]
fn comptime_resolves_custom_and_overridden_fn_op_via_vm() {
    let src = r#"
Vec2 :: struct {
    x: i64,
    y: i64,
}

+ :: fn.op(a: Vec2, b: Vec2) -> Vec2 {
    return Vec2.{ x = a.x + b.x, y = a.y + b.y }
}

- :: fn.op.prefix(a: Vec2) -> Vec2 {
    return Vec2.{ x = -a.x, y = -a.y }
}

V1 :: Vec2.{ x = 10, y = 20 }
V2 :: Vec2.{ x = 3, y = 7 }
VSUM :: V1 + V2
VNEG :: -VSUM
HALF_F64: f64 : 7 / 2
QUARTER_F32: f32 : 1 / 4

main :: fn() -> i64 {
    if VSUM.x != 13 || VSUM.y != 27 { return 1 }
    if VNEG.x != -13 || VNEG.y != -27 { return 2 }
    if HALF_F64 != 3.5 { return 3 }
    if QUARTER_F32 != 0.25 { return 4 }
    return 0
}
"#;
    let out = run_main(src).unwrap();
    assert_eq!(out, Value::Int(0));
}

#[test]
fn tailcall_attribute_on_functions_and_call_sites() {
    let src = r#"
@tailcall
sumDown :: fn(n: i64, acc: i64) -> i64 {
    if n <= 0 {
        return acc
    }
    return sumDown(n - 1, acc + n)
}

@tailcall(must)
sumDownMust :: fn(n: i64, acc: i64) -> i64 {
    if n <= 0 {
        return acc
    }
    return @tailcall(must) sumDownMust(n - 1, acc + n)
}

@tailcall(never)
sumSmallNoTail :: fn(n: i64, acc: i64) -> i64 {
    if n <= 0 {
        return acc
    }
    return sumSmallNoTail(n - 1, acc + n)
}

addOne :: fn(x: i64) -> i64 = x + 1

forwardCall :: fn(x: i64) -> i64 {
    return @tailcall addOne(x)
}

main :: fn() -> i64 {
    // 10_000 iterations succeeds cleanly in O(1) stack via `tco-annotated` in VM_LOWER!
    a := sumDown(10000, 0)
    b := sumDownMust(10000, 0)
    c := sumSmallNoTail(10, 0)
    d := forwardCall(41)
    if a != 50005000 { return 1 }
    if b != 50005000 { return 2 }
    if c != 55 { return 3 }
    if d != 42 { return 4 }
    return 0
}
"#;
    let out = run_main(src).unwrap();
    assert_eq!(out, Value::Int(0));

    // `@tailcall(must)` outside tail position must produce a clear compile-time error.
    let bad = r#"
addOne :: fn(x: i64) -> i64 = x + 1
bad :: fn(x: i64) -> i64 {
    return 1 + @tailcall(must) addOne(x)
}
main :: fn() -> i64 = bad(1)
"#;
    let err = run_main(bad).unwrap_err();
    assert!(
        err.contains("tail position"),
        "expected non-tail `@tailcall(must)` diagnostic, got:\n{err}"
    );
}

#[test]
fn a_function_run_at_compile_time_directly_has_a_context() {
    let src = r#"
use std.string.{ String }

size :: fn() -> usize {
    a := String.from("abc")
    b := String.from("defg")
    return a.len() + b.len()
}

N :: #run String.from(".dk").len()
M :: #run size() + size()

main :: fn() -> i64 {
    if N != 3 { return 1 }
    if M != 14 { return 2 }
    return 0
}
"#;
    assert_eq!(run_main(src).unwrap(), Value::Int(0));
}
