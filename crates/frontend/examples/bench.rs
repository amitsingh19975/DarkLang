use std::path::Path;
use std::time::Instant;

use dark_lang_common::index::Index;
use dark_lang_diagnostics::consumer::StringConsumer;
use dark_lang_frontend::check::side::Side;
use dark_lang_frontend::ids::{EntityId, FileId};
use dark_lang_frontend::sched::{Cx, Driver, Need, Outcome, Scheduler, Step};
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{EntityStage, FileStage, Gen, Key, Stages, UnitId};
use dark_lang_frontend::workspace::Workspace;

const CORE: &str = r#"builtin :: use @compiler(builtin)
Signedness :: enum { @compiler(Integer.signed) signed, @compiler(Integer.unsigned) unsigned }
usize :: builtin.index.make(.unsigned)
SInt :: fn($N: usize, $Lanes: usize = 1) -> type = builtin.integer.make(N, Lanes, .signed)
UInt :: fn($N: usize, $Lanes: usize = 1) -> type = builtin.integer.make(N, Lanes, .unsigned)
Mask :: fn($Lanes: usize = 1) -> type = builtin.mask.make(Lanes)
bool :: Mask()
i32 :: SInt(32)
u8 :: UInt(8)
i8 :: SInt(8)
@compiler(Literal.default.int)
IntLiteralType :: i32
@compiler(Literal.default.bool)
BoolLiteralType :: bool

+  :: @operator(.infix, group = .addition, name = "addition")
-  :: @operator(.prefix, name = "negation")
== :: @operator(.infix, group = .comparison, name = "equality")
>  :: @operator(.infix, group = .comparison, name = "greater than")
!  :: @operator(.prefix, name = "logical not")
&& :: @operator(.infix, group = .logicalAnd, lazy = .rhs, name = "logical and")

IntSpec :: struct { @compiler(Spec.signed) signed: bool, @compiler(Spec.bits) bits: usize, @compiler(Spec.lanes) lanes: usize }
intSpec :: fn(T: type) -> IntSpec = builtin.integer.spec(T)
Integer :: fn(T: type) -> bool = builtin.integer.is(T)
Signed :: fn(T: type) -> bool = Integer(T) && intSpec(T).signed
Unsigned :: fn(T: type) -> bool = Integer(T) && !intSpec(T).signed
Base :: fn(T: type) -> type = builtin.integer.base(T)

+ :: fn.op(a: Unsigned, b: Base(a.Type)) -> Base(a.Type) = a
+ :: fn.op(a: Signed, b: Base(a.Type)) -> Base(a.Type) = a
- :: fn.op.prefix(a: Signed) -> Base(a.Type) = a
== :: fn.op(a: Integer, b: Base(a.Type)) -> bool where intSpec(a.Type).lanes == 1 = true
> :: fn.op(a: Integer, b: Base(a.Type)) -> bool where intSpec(a.Type).lanes == 1 = true
! :: fn.op.prefix(a: bool) -> bool = a
&& :: fn.op(a: bool, b: bool) -> bool = a
"#;

const FORMS: &str = r#"builtin :: use @compiler(builtin)
@private
elseIf :: fn.syntax(else, if, c: .expr, body: .block) {
    builtin.node.elseIf(c, body)
}
@private
elseEnd :: fn.syntax(else, body: .block) {
    body
}
r#if :: fn.syntax(if, c: .expr, then: .block, arms: .many(elseIf), last: .opt(elseEnd)) -> expr {
    builtin.node.if(c, then, arms, last)
}
r#while :: fn.syntax(while, c: .expr, body: .block) -> expr {
    builtin.node.while(c, body)
}
forEver :: fn.syntax(for, body: .block) -> expr {
    builtin.node.loop(body)
}
@private
matchGuard :: fn.syntax(if, g: .expr) {
    g
}
@private
matchArm :: fn.syntax(p: .pat, g: .opt(matchGuard), =>, body: .oneOf(.block, .expr)) {
    builtin.node.arm(p, g, body)
}
r#match :: fn.syntax(match, s: .expr, "\{", arms: .many(matchArm, ","), "}") -> expr {
    builtin.node.match(s, arms)
}
"#;

fn gen_file(file_idx: usize, funcs_per_file: usize) -> String {
    use std::fmt::Write;
    let mut s = String::with_capacity(funcs_per_file * 450);
    writeln!(s, "use core.core").unwrap();
    writeln!(s, "use core.extra1").unwrap();
    writeln!(s, "use core.extra2").unwrap();
    writeln!(s, "use core.extra3").unwrap();
    writeln!(s, "Point{file_idx} :: struct {{ x: i32, y: i32 }}").unwrap();
    writeln!(s, "Shape{file_idx} :: enum {{ circle(i32), rect(i32, i32), point }}").unwrap();
    writeln!(
        s,
        "extend Point{file_idx} {{\n    sum :: fn(self) -> i32 = self.x + self.y\n    origin :: fn() -> Self = Self {{ x = 0, y = 0 }}\n}}"
    )
    .unwrap();
    writeln!(s, "apply{file_idx} :: fn(f: fn(i32) -> i32, x: i32) -> i32 = f(x)").unwrap();

    // Reverse-order call chain so forward references exercise deferral/scheduling
    for i in 0..funcs_per_file {
        let next = if i + 1 < funcs_per_file {
            format!("fn_{file_idx}_{}(p, s, a)", i + 1)
        } else {
            "p.sum() + a".to_string()
        };
        writeln!(
            s,
            "fn_{file_idx}_{i} :: fn(p: Point{file_idx}, s: Shape{file_idx}, a: i32) -> i32 {{\n\
             \x20   x := p.x + a + 1\n\
             \x20   y := p.y + x\n\
             \x20   q := Point{file_idx} {{ x = x, y = y }}\n\
             \x20   z := q.sum()\n\
             \x20   c := apply{file_idx}({{ |v| v + x }}, z)\n\
             \x20   m := match s {{\n\
             \x20       .circle(r) => r + c,\n\
             \x20       .rect(w, h) if w > 0 => w + h,\n\
             \x20       .rect(w, _) => w,\n\
             \x20       .point => 0,\n\
             \x20   }}\n\
             \x20   r := if m > 0 {{ m + 1 }} else {{ c }}\n\
             \x20   return r + {next}\n\
             }}"
        )
        .unwrap();
    }
    s
}

fn gen_extra_module(tag: usize, decls: usize) -> String {
    use std::fmt::Write;
    let mut s = String::new();
    for i in 0..decls {
        writeln!(s, "extra_{tag}_sym_{i} :: {i}").unwrap();
    }
    s
}

fn bench_corpus(num_files: usize, funcs_per_file: usize, threads: usize) {
    let sources: Vec<String> = (0..num_files).map(|i| gen_file(i, funcs_per_file)).collect();
    let total_lines: usize = sources.iter().map(|s| s.lines().count()).sum();
    let extra1 = gen_extra_module(1, 80);
    let extra2 = gen_extra_module(2, 80);
    let extra3 = gen_extra_module(3, 80);

    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    fe.set_threads(threads);
    let core = fe.add_package("core");
    fe.set_workspace(Workspace::core(core));
    fe.add_file(core, "core.dk", CORE);
    fe.add_file(core, "syntax.dk", FORMS);
    fe.add_file(core, "extra1.dk", extra1);
    fe.add_file(core, "extra2.dk", extra2);
    fe.add_file(core, "extra3.dk", extra3);

    let app = fe.add_package("app");
    let files: Vec<FileId> = sources
        .iter()
        .enumerate()
        .map(|(i, src)| fe.add_file(app, &format!("f{i}.dk"), src.as_str()))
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

    let app_fns: Vec<EntityId> = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .filter(|&e| {
            let ent = fe.session.entities.get(e);
            files.contains(&ent.file) && matches!(ent.kind, EntityKind::Function(_))
        })
        .collect();

    let t3 = Instant::now();
    let hdr_keys: Vec<_> = app_fns.iter().map(|&e| fe.key(UnitId::Entity(e), EntityStage::Header)).collect();
    assert!(matches!(fe.run(&hdr_keys), Outcome::Done));
    let t_hdr = t3.elapsed();

    let t4 = Instant::now();
    let body_keys: Vec<_> = app_fns.iter().map(|&e| fe.key(UnitId::Entity(e), EntityStage::Body)).collect();
    assert!(matches!(fe.run(&body_keys), Outcome::Done));
    let t_check = t4.elapsed();

    let t5 = Instant::now();
    let desugar_keys: Vec<_> = app_fns.iter().map(|&e| fe.key(UnitId::Entity(e), EntityStage::Desugared)).collect();
    assert!(matches!(fe.run(&desugar_keys), Outcome::Done));
    let t_desugar = t5.elapsed();

    let total_nodes: usize = files.iter().map(|&f| fe.session.sources.tree(f).len()).sum();
    let s = Side::new(1000);
    let side_bytes_per_node = (s.state.capacity() * std::mem::size_of_val(&s.state[0])
        + s.ty.capacity() * std::mem::size_of_val(&s.ty[0])
        + s.res.capacity() * std::mem::size_of_val(&s.res[0]))
        / 1000;
    let errors = consumer.take();
    assert!(errors.is_empty(), "unexpected errors:\n{errors}");

    let total = t_lex + t_parse + t_decl + t_hdr + t_check + t_desugar;
    let mode = if threads == 1 {
        "1T".to_string()
    } else if threads == 0 {
        format!("{}T", dark_lang_common::par::threads(0))
    } else {
        format!("{threads}T")
    };
    println!(
        "Corpus [{mode}]: {num_files} files, {total_lines} LOC, {total_nodes} nodes, {} fns",
        app_fns.len()
    );
    println!(
        "  lex:     {:7.2} ms  ({:7.1} kLOC/s)",
        t_lex.as_secs_f64() * 1e3,
        total_lines as f64 / t_lex.as_secs_f64() / 1e3
    );
    println!(
        "  parse:   {:7.2} ms  ({:7.1} kLOC/s)",
        t_parse.as_secs_f64() * 1e3,
        total_lines as f64 / t_parse.as_secs_f64() / 1e3
    );
    println!(
        "  decl:    {:7.2} ms  ({:7.1} kLOC/s)",
        t_decl.as_secs_f64() * 1e3,
        total_lines as f64 / t_decl.as_secs_f64() / 1e3
    );
    println!(
        "  header:  {:7.2} ms  ({:7.1} kLOC/s)",
        t_hdr.as_secs_f64() * 1e3,
        total_lines as f64 / t_hdr.as_secs_f64() / 1e3
    );
    println!(
        "  check:   {:7.2} ms  ({:7.1} kLOC/s)",
        t_check.as_secs_f64() * 1e3,
        total_lines as f64 / t_check.as_secs_f64() / 1e3
    );
    println!(
        "  desugar: {:7.2} ms  ({:7.1} kLOC/s)",
        t_desugar.as_secs_f64() * 1e3,
        total_lines as f64 / t_desugar.as_secs_f64() / 1e3
    );
    println!(
        "  total:   {:7.2} ms  ({:7.1} kLOC/s) | side: ~{} B/node | steps: {}",
        total.as_secs_f64() * 1e3,
        total_lines as f64 / total.as_secs_f64() / 1e3,
        side_bytes_per_node,
        fe.sched.steps()
    );
}

fn bench_stdlib() {
    let stdlib = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/stdlib");
    let t0 = Instant::now();
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let core = fe.add_package("core");
    let std_pkg = fe.add_package("std");
    fe.set_workspace(Workspace::std(core, std_pkg));
    let mut files = fe.add_dir(core, &stdlib.join("core")).unwrap();
    files.extend(fe.add_dir(std_pkg, &stdlib.join("std")).unwrap());
    let keys: Vec<_> = files.iter().map(|&f| fe.key(UnitId::File(f), FileStage::Imported)).collect();
    assert!(matches!(fe.run(&keys), Outcome::Done));
    let elapsed = t0.elapsed();
    let nodes: usize = files.iter().map(|&f| fe.session.sources.tree(f).len()).sum();
    println!(
        "Stdlib ({} files, {} nodes): lex+parse+declare in {:.2} ms",
        files.len(),
        nodes,
        elapsed.as_secs_f64() * 1e3
    );
}

struct Chain {
    n: usize,
}
impl Driver for Chain {
    type Task = usize;
    fn producer(&self, _: &Stages, k: Key) -> Option<Key> {
        Some(k)
    }
    fn make(&mut self, _: &Stages, p: Key) -> usize {
        match p.unit() {
            UnitId::Entity(e) => e.index(),
            _ => unreachable!(),
        }
    }
    fn step(&mut self, task: &mut usize, cx: &mut Cx<'_>) -> Step {
        let i = *task;
        if i + 1 < self.n {
            let next = Key::entity(EntityId::new((i + 1) as i32), EntityStage::Header, Gen(0));
            if cx.need(next) == Need::Wait {
                return Step::wait(next);
            }
        }
        let me = Key::entity(EntityId::new(i as i32), EntityStage::Header, Gen(0));
        cx.advance(me);
        Step::Done
    }
}

fn bench_scheduler(n: usize) {
    let mut s = Scheduler::new();
    for _ in 0..n {
        s.stages().add_entity();
    }
    let mut d = Chain { n };
    let root = Key::entity(EntityId::new(0), EntityStage::Header, Gen(0));
    let t0 = Instant::now();
    assert!(matches!(s.run(&mut d, &[root]), Outcome::Done));
    let elapsed = t0.elapsed();
    println!(
        "Scheduler reverse chain ({n} tasks, {} steps): {:.2} ms ({:.1} ns/park+resume)",
        s.steps(),
        elapsed.as_secs_f64() * 1e3,
        elapsed.as_nanos() as f64 / n as f64
    );
}

fn bench_lower(funcs: usize) {
    use std::fmt::Write;
    let mut src = String::with_capacity(funcs * 420);
    writeln!(src, "use core.base").unwrap();
    writeln!(src, "use core.range").unwrap();
    writeln!(src, "Point :: struct {{ x: i32, y: i32 }}").unwrap();
    writeln!(src, "Shape :: enum {{ circle(i32), rect(i32, i32), dot }}").unwrap();
    for i in 0..funcs {
        let next = if i + 1 < funcs {
            format!("f_{}(n, p, s)", i + 1)
        } else {
            "p.x + p.y".to_string()
        };
        writeln!(
            src,
            "f_{i} :: fn(n: i32, p: Point, s: Shape) -> i32 {{\n\
             \x20   acc := 0\n\
             \x20   for j in 0..n {{\n\
             \x20       if j > 1 && j < 10 {{ acc += j }}\n\
             \x20   }}\n\
             \x20   m := match s {{\n\
             \x20       .circle(r) => r + acc,\n\
             \x20       .rect(w, h) => w + h,\n\
             \x20       .dot => 0,\n\
             \x20   }}\n\
             \x20   q := Point {{ x = m, y = p.y }}\n\
             \x20   return q.x + {next}\n\
             }}"
        )
        .unwrap();
    }
    writeln!(src, "main :: fn(n: i32) -> i32 = f_0(n, Point {{ x = 1, y = 2 }}, .circle(3))").unwrap();
    let lines = src.lines().count();

    let stdlib = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/stdlib");
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let core = fe.add_package("core");
    fe.set_workspace(Workspace::core(core));
    fe.add_dir(core, &stdlib.join("core")).unwrap();
    let app = fe.add_package("app");
    let file = fe.add_file(app, "main.dk", src);
    assert!(matches!(fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]), Outcome::Done));
    let main = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let ent = fe.session.entities.get(e);
            ent.file == file
                && matches!(ent.kind, EntityKind::Function(_))
                && ent.name.is_some_and(|n| fe.session.stores.identifiers().get(n) == "main")
        })
        .expect("main");
    let all_fns: Vec<EntityId> = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .filter(|&e| fe.session.entities.get(e).file == file && matches!(fe.session.entities.get(e).kind, EntityKind::Function(_)))
        .collect();
    let desugared: Vec<_> = all_fns.iter().map(|&e| fe.key(UnitId::Entity(e), EntityStage::Desugared)).collect();
    assert!(matches!(fe.run(&desugared), Outcome::Done));

    let t0 = Instant::now();
    let _prog = dark_lang_frontend::lower::lower(&mut fe, &[main]).expect("lowers");
    let t_lower = t0.elapsed();
    let errors = consumer.take();
    assert!(errors.is_empty(), "unexpected errors:\n{errors}");
    println!(
        "Lower ({funcs} fns, {lines} LOC): {:7.2} ms  ({:7.1} kLOC/s)",
        t_lower.as_secs_f64() * 1e3,
        lines as f64 / t_lower.as_secs_f64() / 1e3
    );
}

fn main() {
    bench_stdlib();
    bench_scheduler(20_000);
    bench_corpus(4, 200, 1);
    bench_corpus(4, 200, 0);
    bench_corpus(16, 200, 1);
    bench_corpus(16, 200, 0);
    bench_corpus(1, 500, 1);
    bench_corpus(1, 500, 0);
    bench_lower(100);
}
