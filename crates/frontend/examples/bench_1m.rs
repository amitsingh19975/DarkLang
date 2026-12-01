//! 1,000,000+ LOC full-syntax frontend stress benchmark.
//!
//! Exercises the entire supported language surface against the real `core` and `std` libraries across
//! hundreds of cross-importing modules:
//! - structs (plain, `using` fields, function fields, `()` fields, generic structs & default type args)
//! - enums (unit + payload variants), unions, constants, `@library` + `@extern`
//! - `trait` sugar (required/provided methods, assoc types, refinement `trait: A, B`)
//! - `fn.trait(r: Requires($T))` (`r.method`, `r.field`, `r.extends`, `r.require`, `r.hasDrop`)
//! - `extend T: Tr1, Tr2` (full trait conformance, methods, static members, `inout self`, `+ :: fn.op`,
//!   `[] :: fn.op.subscript`, `@drop`, `fromString`, generic `extend Pair($T)`, custom `next` iterator)
//! - generic functions (`$T`, nested binders `Tag($T)`, `$U: type`, trait bounds, `where` clauses)
//! - return-type overloading + `e.(T)` ascription, named & default arguments, `fn.pure`
//! - literal suffixes (`5u8`, `2.5f32`, `fn.suffix`), string prefixes (`Path"..."`, `fn.prefix`)
//! - string literals & interpolation, closures & function values, inline `#ir`, compile-time `#if`
//! - tuples, named tuples, fixed arrays, pointers & `unsafe`, struct update `..base`, `defer`, `inout`
//! - `if`/`else if`/`else`, `is` bindings, `&&`/`||`, `match` with guards/tuple/struct patterns
//! - `for .. in 0..n`, `1..=n`, multi-clause `for`, custom iterator `for`, `while`, `for { break v }`,
//!   labeled loops (`continue@outer`), labeled blocks (`break@found v`)
//!
//! Run with:
//!   cargo run -p dark-lang-frontend --example bench_1m --release
//!   cargo run -p dark-lang-frontend --example bench_1m --release -- --files 200 --funcs 55 --both

use std::fmt::Write;
use std::path::Path;
use std::time::Instant;

use dark_lang_common::index::Index;
use dark_lang_diagnostics::consumer::StringConsumer;
use dark_lang_frontend::ids::{EntityId, FileId};
use dark_lang_frontend::lower::lower;
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{EntityStage, FileStage, UnitId};
use dark_lang_frontend::workspace::Workspace;

/// Generates one realistic module covering every supported syntax feature.
/// With `funcs_per_file = 56`, each file is ~5,060 LOC (~200 files = ~1.01M LOC).
fn gen_full_syntax_file(m: usize, funcs_per_file: usize) -> String {
    let mut s = String::with_capacity(funcs_per_file * 3200 + 8192);
    writeln!(s, "use core.base").unwrap();
    writeln!(s, "use core.range").unwrap();
    writeln!(s, "use core.option").unwrap();
    writeln!(s, "use core.str").unwrap();
    writeln!(s, "use core.slice").unwrap();
    writeln!(s, "use core.trait").unwrap();
    writeln!(s, "use core.ptr").unwrap();
    writeln!(s, "use core.array").unwrap();
    writeln!(s, "use std.string").unwrap();
    if m > 0 {
        writeln!(s, "use .m{}", m - 1).unwrap();
    }

    // Constants, `@library`, `@extern`, structs (`using`, unit field, fn field, generics with defaults), enum, union
    writeln!(
        s,
        r#"
FLAG_{m} :: true
LIMIT_{m} :: 12

lib_{m} :: @library("c")
@extern(lib_{m}, cc = .c)
ext_abs_{m} :: fn.pure(x: i32) -> i32

Base_{m} :: struct {{ id: i32 }}
Derived_{m} :: struct {{ using base: Base_{m}, tag: u8 }}
Point_{m} :: struct {{ x: i32, y: i32, name: i32, marker: () }}
Shape_{m} :: enum {{ dot, circle(i32), rect(i32, i32) }}
Bits_{m} :: union {{ i: i32, f: f32 }}
Pair_{m} :: struct($T: type) {{ a: T, b: T }}
Tagged_{m} :: struct($K: type, $extra: bool = false) {{ key: K }}
Grid_{m} :: struct {{ w: usize }}
Callback_{m} :: struct {{ base: i32, apply_fn: fn(i32) -> i32 }}
Counter_{m} :: struct {{ at: i32, end: i32 }}
Scale_{m} :: struct {{ by: i32 }}
PathBuf_{m} :: struct {{ bytes: Slice(u8) }}

Eq_{m} :: trait {{
    eq :: fn(self, other: Self) -> bool
}}
Hash_{m} :: trait {{
    hash :: fn(self) -> i32
    seed :: fn() -> i32 {{ return 7 }}
}}
Ord_{m} :: trait: Eq_{m}, Hash_{m} {{
    less :: fn(self, other: Self) -> bool
}}
Add_{m} :: trait {{
    add :: fn(self, b: Self) -> Self
}}
HasWide_{m} :: trait {{
    Wide: type
}}
Named_{m} :: fn.trait(r: Requires($T)) {{
    r.field("name", i32)
}}
Speak_{m} :: fn.trait(r: Requires($T)) {{
    r.method("speak", fn() -> i32)
    r.extends(Named_{m})
}}
WideInt_{m} :: fn.trait(r: Requires($T)) {{
    r.require(intSpec(T).bits >= 32, "needs at least 32 bits")
}}
Owned_{m} :: fn.trait(r: Requires($T)) {{
    r.hasDrop()
}}

extend Point_{m}: Ord_{m}, Add_{m}, HasWide_{m}, Speak_{m}, Owned_{m} {{
    Wide :: i64
    sum :: fn(self) -> i32 = self.x + self.y
    origin :: fn() -> Self = Self {{ x = 0, y = 0, name = 0, marker = () }}
    scaled :: fn(self, k: i32 = 2) -> Self = Point_{m} {{ x = self.x * k, y = self.y * k, ..self }}
    bump :: fn(inout self, d: i32) {{ self.x += d }}
    eq :: fn(self, other: Self) -> bool = self.x == other.x && self.y == other.y
    hash :: fn(self) -> i32 = self.x * 31 + self.y
    less :: fn(self, other: Self) -> bool = self.x < other.x || (self.x == other.x && self.y < other.y)
    add :: fn(self, b: Self) -> Self = Point_{m} {{ x = self.x + b.x, y = self.y + b.y, ..self }}
    speak :: fn(self) -> i32 = self.x + self.name
    + :: fn.op(self, o: Point_{m}) -> Point_{m} = self.add(o)
    @drop drop :: fn(move self) {{ }}
}}

extend Pair_{m}($T) {{
    first :: fn(self) -> T = self.a
    swap :: fn(self) -> Self = Pair_{m}(T) {{ a = self.b, b = self.a }}
}}

extend Grid_{m} {{
    [] :: fn.op.subscript(self, x: usize, y: usize) -> u8 = 0
}}

extend Counter_{m} {{
    next :: fn(inout self) -> Option(i32) {{
        if self.at >= self.end {{ return .none }}
        v := self.at
        self.at += 1
        return .some(v)
    }}
}}

extend PathBuf_{m} {{
    fromString :: fn(bytes: Slice(u8)) -> Self = Self {{ bytes = bytes }}
}}

px_{m} :: fn.suffix(n: i32) -> Scale_{m} = Scale_{m} {{ by = n }}
cnt_{m} :: fn.prefix(text: str) -> i64 = text.len().to(i64) * 10

zero_{m} :: fn() -> i32 = 2
zero_{m} :: fn() -> i64 = 5

add_named_{m} :: fn(a: i32, b: i32 = 3) -> i32 = a + b
apply_cb_{m} :: fn(f: fn(i32) -> i32, x: i32) -> i32 = f(x)
take_pt_{m} :: fn(p: inout Point_{m}) {{ p.y += 1 }}
id_gen_{m} :: fn(x: $T) -> T = x
untag_{m} :: fn(t: Tagged_{m}($T)) -> T = t.key
plus_trait_{m} :: fn(a: Add_{m}, b: a.Type) -> a.Type = a.add(b)
speak_where_{m} :: fn(a: $T) -> i32 where Speak_{m}(T) = a.speak() + 1
check_wide_{m} :: fn(a: WideInt_{m}) -> i32 = 7
ir_add_{m} :: fn(a: i32) -> i32 {{
    return #ir(%k = 3) -> i32 {{
        %r = arith.addi %a, %k : i32
        scf.yield %r : i32
    }}
}}
"#
    )
    .unwrap();

    // Generate `funcs_per_file` rich functions exercising control flow, patterns, traits, generics,
    // overloading, ascription, suffixes, prefixes, loops, defer, inout, `#if`, `#ir`, tuples, arrays,
    // pointers/`unsafe`, `using`, closures, subscript, string interpolation, and cross-module calls.
    for i in 0..funcs_per_file {
        let next_call = if i + 1 < funcs_per_file {
            format!("work_{m}_{}(p, s, n)", i + 1)
        } else if m > 0 {
            format!("entry_{}(n)", m - 1)
        } else {
            "p.sum() + n".to_string()
        };

        writeln!(
            s,
            r#"work_{m}_{i} :: fn(p: Point_{m}, s: Shape_{m}, n: i32) -> i32 {{
    local_p := Point_{m} {{ x = p.x + n, ..p }}
    local_p.x = local_p.x + 1
    local_p.y += 2
    local_p.bump(1)
    take_pt_{m}(&local_p)
    summed := (local_p + Point_{m}.origin()).scaled(k = 2)
    via_trait := Add_{m}.add(summed, p)
    via_bound := plus_trait_{m}(via_trait, p)
    spoken := speak_where_{m}(via_bound) + Speak_{m}.speak(p)
    wide_v := check_wide_{m}(n)
    lit_u8 := 5u8
    scaled_lit := 3px_{m}
    pbuf := PathBuf_{m}"/tmp/m{m}"
    pref_len := cnt_{m}"hello"
    z32: i32 = zero_{m}()
    z64 := zero_{m}().(i64) + 10.(i64)
    named_v := add_named_{m}(1, b = 4)
    gen_v := id_gen_{m}(n) + untag_{m}(Tagged_{m}(i32) {{ key = 3 }})
    ir_v := ir_add_{m}(z32)
    ct_v := 0
    #if FLAG_{m} {{
        ct_v += 1
    }} else {{
        ct_v += unknown_dead_branch()
    }}
    total := spoken + wide_v + lit_u8.to(i32) + scaled_lit.by + pbuf.bytes.len.to(i32) + pref_len.to(i32) + z64.to(i32) + named_v + gen_v + ir_v + ct_v
    for k in 0..LIMIT_{m} {{
        if k < 4 && k + 1 > 0 {{
            total += k
        }} else if k == 8 || k == 9 {{
            total += 2
        }} else {{
            total += 1
        }}
    }}
    for a in 1..=4, b in a..4 {{
        total += a + b
    }}
    c := Counter_{m} {{ at = 0, end = 3 }}
    for cv in c {{
        total += cv
    }}
    w := 0
    while w < 3 {{
        w += 1
        total += w
    }}
    loop_res := for {{
        w += 1
        if w >= 5 {{ break w * 2 }}
    }}
    found_val := found@ {{
        outer@ for oi in 0..5 {{
            defer total += 1
            for oj in 0..2 {{
                if oi == 2 {{ continue@outer }}
            }}
            if oi == 4 {{ break@found oi }}
        }}
        break@found 0
    }}
    opt: Option(i32) = .some(found_val)
    if opt is .some(ov) {{
        total += ov
    }}
    matched := match s {{
        .dot => 0,
        .circle(r) => r * 2 + loop_res,
        .rect(rw, rh) if rw > 0 => rw + rh,
        .rect(rw, _) => rw,
    }}
    branch_v := if matched > 0 {{ matched + 1 }} else {{ 0 }}
    return total + branch_v + {next_call}
}}"#
        )
        .unwrap();

        // Every 4th function also generates a rich check-only syntax block (closures, pointers/unsafe,
        // `using`, tuples, named tuples, fixed arrays, subscript overloads, generic extensions, string
        // interpolation, floats, struct/tuple match patterns) so 100% of checked syntax scales to 1M LOC!
        if i % 4 == 0 {
            writeln!(
                s,
                r#"extra_syntax_{m}_{i} :: fn(pp: Ptr(Point_{m}), qp: Ptr(i32), xs: FixedArray(u8, 3), gr: Grid_{m}, d: Derived_{m}, cb: Callback_{m}, pair: Pair_{m}(i32)) -> i32 {{
    t := (1, true)
    u: (u8, bool) = (2, false)
    nt := (x = 10, y = 20)
    arr := [1, 2, 3]
    arr[0] = 5
    el := xs[1]
    cell := gr[1, 2]
    def_arg := add_named_{m}(2) + d.id + d.base.id + d.tag.to(i32)
    fl := 1.5
    f32_v: f32 = 2.5f32
    deref_q := unsafe {{ qp.* }}
    deref_px := unsafe {{ pp.x }}
    deref_sum := unsafe {{ pp.sum() }}
    unsafe {{ pp.y = 3 }}
    cl1 := apply_cb_{m}({{ |v| v + def_arg }}, t.0 + nt.y)
    cl2 := {{ |v: i32| v + 1 }}
    cl3 := cl2(cb.apply_fn(cl1))
    swapped := pair.swap().first()
    interp := "m={m} v={{cl3}} fl={{fl}}"
    m_tup := match u {{ (k, _) => k }}
    m_st := match unsafe {{ pp.* }} {{ Point_{m}{{ x, y = 0 }} => x, _ => 1 }}
    return deref_q + deref_px + deref_sum + el.to(i32) + cell.to(i32) + swapped + m_tup.to(i32) + m_st + if f32_v > 0.0f32 {{ 1 }} else {{ 0 }}
}}"#
            )
            .unwrap();
        }
    }

    writeln!(
        s,
        "entry_{m} :: fn(n: i32) -> i32 = work_{m}_0(Point_{m}.origin(), .circle(3), n)"
    )
    .unwrap();
    s
}

fn run_bench(num_files: usize, funcs_per_file: usize, threads: usize, test_lower: bool) {
    let t_gen = Instant::now();
    let sources: Vec<String> = (0..num_files)
        .map(|m| gen_full_syntax_file(m, funcs_per_file))
        .collect();
    let total_lines: usize = sources.iter().map(|s| s.lines().count()).sum();
    let total_bytes: usize = sources.iter().map(|s| s.len()).sum();
    let gen_ms = t_gen.elapsed().as_secs_f64() * 1e3;

    let stdlib = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/stdlib");
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    fe.set_threads(threads);

    let core = fe.add_package("core");
    let std_pkg = fe.add_package("std");
    fe.set_workspace(Workspace::std(core, std_pkg));
    fe.add_dir(core, &stdlib.join("core")).expect("core stdlib");
    fe.add_dir(std_pkg, &stdlib.join("std")).expect("std stdlib");

    let app = fe.add_package("app");
    let files: Vec<FileId> = sources
        .iter()
        .enumerate()
        .map(|(i, src)| fe.add_file(app, &format!("m{i}.dk"), src.as_str()))
        .collect();

    let t0 = Instant::now();
    let lex_keys: Vec<_> = files.iter().map(|&f| fe.key(UnitId::File(f), FileStage::Lexed)).collect();
    assert!(matches!(fe.run(&lex_keys), Outcome::Done));
    let t_lex = t0.elapsed();

    let t1 = Instant::now();
    let parse_keys: Vec<_> = files.iter().map(|&f| fe.key(UnitId::File(f), FileStage::Parsed)).collect();
    assert!(matches!(fe.run(&parse_keys), Outcome::Done));
    let t_parse = t1.elapsed();

    let t2 = Instant::now();
    let decl_keys: Vec<_> = files.iter().map(|&f| fe.key(UnitId::File(f), FileStage::Imported)).collect();
    assert!(matches!(fe.run(&decl_keys), Outcome::Done));
    let t_decl = t2.elapsed();

    let mut file_set = vec![false; fe.session.sources.len()];
    for &f in &files {
        file_set[f.index()] = true;
    }

    let mut all_entities = Vec::new();
    let mut desugar_fns = Vec::new();
    for i in 0..fe.session.entities.len() {
        let e = EntityId::new(i as i32);
        let ent = fe.session.entities.get(e);
        if !file_set.get(ent.file.index()).copied().unwrap_or(false) {
            continue;
        }
        all_entities.push(e);
        if matches!(ent.kind, EntityKind::Function(_))
            && ent.name.is_some_and(|n| {
                let name = fe.session.stores.identifiers().get(n);
                name.starts_with("work_") || name.starts_with("entry_")
            })
        {
            desugar_fns.push(e);
        }
    }

    let t3 = Instant::now();
    let hdr_keys: Vec<_> = all_entities
        .iter()
        .map(|&e| fe.key(UnitId::Entity(e), EntityStage::Header))
        .collect();
    assert!(matches!(fe.run(&hdr_keys), Outcome::Done));
    let t_hdr = t3.elapsed();

    let t4 = Instant::now();
    let body_keys: Vec<_> = all_entities
        .iter()
        .map(|&e| fe.key(UnitId::Entity(e), EntityStage::Body))
        .collect();
    assert!(matches!(fe.run(&body_keys), Outcome::Done));
    let t_check = t4.elapsed();

    let errors = consumer.take();
    assert!(
        errors.is_empty(),
        "unexpected frontend errors on full-syntax corpus:\n{}",
        errors.chars().take(2500).collect::<String>()
    );

    let t5 = Instant::now();
    let desugar_keys: Vec<_> = desugar_fns
        .iter()
        .map(|&e| fe.key(UnitId::Entity(e), EntityStage::Desugared))
        .collect();
    assert!(matches!(fe.run(&desugar_keys), Outcome::Done));
    let t_desugar = t5.elapsed();

    for &e in &desugar_fns {
        if let Some(Err(why)) = fe.session.cores.get(&e) {
            panic!("desugar failed on entity {e:?}: {why}");
        }
    }

    let total_nodes: usize = files.iter().map(|&f| fe.session.sources.tree(f).len()).sum();
    let total = t_lex + t_parse + t_decl + t_hdr + t_check + t_desugar;
    let mode = if threads == 1 {
        "1T".to_string()
    } else if threads == 0 {
        format!("{}T", dark_lang_common::par::threads(0))
    } else {
        format!("{threads}T")
    };

    println!(
        "Full-Syntax Corpus [{mode}]: {num_files} files, {total_lines} LOC ({:.1} MB, gen {gen_ms:.0} ms), {total_nodes} nodes, {} entities ({} desugared fns)",
        total_bytes as f64 / (1024.0 * 1024.0),
        all_entities.len(),
        desugar_fns.len(),
    );
    println!(
        "  lex:     {:8.2} ms  ({:7.1} kLOC/s)",
        t_lex.as_secs_f64() * 1e3,
        total_lines as f64 / t_lex.as_secs_f64() / 1e3
    );
    println!(
        "  parse:   {:8.2} ms  ({:7.1} kLOC/s)",
        t_parse.as_secs_f64() * 1e3,
        total_lines as f64 / t_parse.as_secs_f64() / 1e3
    );
    println!(
        "  decl:    {:8.2} ms  ({:7.1} kLOC/s)",
        t_decl.as_secs_f64() * 1e3,
        total_lines as f64 / t_decl.as_secs_f64() / 1e3
    );
    println!(
        "  header:  {:8.2} ms  ({:7.1} kLOC/s)",
        t_hdr.as_secs_f64() * 1e3,
        total_lines as f64 / t_hdr.as_secs_f64() / 1e3
    );
    println!(
        "  check:   {:8.2} ms  ({:7.1} kLOC/s)",
        t_check.as_secs_f64() * 1e3,
        total_lines as f64 / t_check.as_secs_f64() / 1e3
    );
    println!(
        "  desugar: {:8.2} ms  ({:7.1} kLOC/s)",
        t_desugar.as_secs_f64() * 1e3,
        total_lines as f64 / t_desugar.as_secs_f64() / 1e3
    );
    println!(
        "  total:   {:8.2} ms  ({:7.1} kLOC/s) | steps: {} | tasks: {}",
        total.as_secs_f64() * 1e3,
        total_lines as f64 / total.as_secs_f64() / 1e3,
        fe.sched.steps(),
        fe.sched.task_count(),
    );

    if test_lower {
        let entry_name = format!("entry_{}", num_files.min(4) - 1);
        let entry = desugar_fns
            .iter()
            .copied()
            .find(|&e| {
                fe.session
                    .entities
                    .get(e)
                    .name
                    .is_some_and(|n| fe.session.stores.identifiers().get(n) == entry_name)
            })
            .expect("entry function");
        let t_low = Instant::now();
        let prog = lower(&mut fe, &[entry]).expect("full-syntax lowering succeeds");
        let low_ms = t_low.elapsed().as_secs_f64() * 1e3;
        println!(
            "  lower({entry_name}): {:8.2} ms  ({} bytes IR)",
            low_ms,
            prog.built.text().len()
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut num_files = 200usize;
    let mut funcs_per_file = 62usize;
    let mut both = false;
    let mut test_lower = false;
    let mut explicit_threads: Option<usize> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--files" if i + 1 < args.len() => {
                num_files = args[i + 1].parse().expect("--files N");
                i += 2;
            }
            "--funcs" if i + 1 < args.len() => {
                funcs_per_file = args[i + 1].parse().expect("--funcs N");
                i += 2;
            }
            "--threads" if i + 1 < args.len() => {
                explicit_threads = Some(args[i + 1].parse().expect("--threads N"));
                i += 2;
            }
            "--both" => {
                both = true;
                i += 1;
            }
            "--lower" => {
                test_lower = true;
                i += 1;
            }
            _ => i += 1,
        }
    }

    if let Some(t) = explicit_threads {
        run_bench(num_files, funcs_per_file, t, test_lower);
        return;
    }
    if both {
        run_bench(num_files, funcs_per_file, 1, false);
    }
    run_bench(num_files, funcs_per_file, 0, test_lower);
}
