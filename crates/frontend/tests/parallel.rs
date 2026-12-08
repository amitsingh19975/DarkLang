//! Determinism tests for parallel frontend execution (frontend-arch.md section 11):
//! parallel mode (2, 4, and all threads) must produce byte-identical diagnostics, side tables, and lowered DIL IR
//! compared to strict single-threaded execution (`threads = 1`).

use std::fmt::Write;
use std::path::Path;

use dark_lang_diagnostics::consumer::StringConsumer;
use dark_lang_frontend::ids::EntityId;
use dark_lang_frontend::lower::lower;
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{EntityStage, FileStage, UnitId};
use dark_lang_frontend::workspace::Workspace;

fn compile_and_lower(threads: usize) -> (String, String) {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    fe.set_threads(threads);
    let core = fe.add_package("std");
    fe.set_workspace(Workspace::core(core));
    let stdlib = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/stdlib/std/core");
    fe.add_dir_under(core, "core", &stdlib).expect("core stdlib");

    let app = fe.add_package("app");
    let mut files = Vec::new();
    for m in 0..8 {
        let mut src = String::new();
        writeln!(src, "use std.core.base").unwrap();
        writeln!(src, "use std.core.range").unwrap();
        writeln!(src, "Pt{m} :: struct {{ x: i32, y: i32 }}").unwrap();
        writeln!(src, "Sh{m} :: enum {{ c(i32), r(i32, i32), dot }}").unwrap();
        writeln!(src, "extend Pt{m} {{ sum :: fn(self) -> i32 = self.x + self.y }}").unwrap();
        for i in 0..20 {
            let next = if i + 1 < 20 {
                format!("f_{m}_{}(p, s, n)", i + 1)
            } else {
                "p.sum() + n".to_string()
            };
            writeln!(
                src,
                "f_{m}_{i} :: fn(p: Pt{m}, s: Sh{m}, n: i32) -> i32 {{\n\
                 \x20   acc: i32 = 0\n\
                 \x20   for j in 0..n {{ if j > 0 {{ acc += j }} }}\n\
                 \x20   v := match s {{ .c(r) => r + acc, .r(w, h) => w + h, .dot => 0 }}\n\
                 \x20   q := Pt{m}.{{ x = v, y = p.y }}\n\
                 \x20   return q.sum() + {next}\n\
                 }}"
            )
            .unwrap();
        }
        files.push(fe.add_file(app, &format!("m{m}.dk"), src));
    }

    let mut main_src = String::from("use std.core.base\n");
    for m in 0..8 {
        writeln!(main_src, "use .m{m}").unwrap();
    }
    writeln!(main_src, "main :: fn(n: i32) -> i32 {{").unwrap();
    writeln!(main_src, "    acc: i32 = 0").unwrap();
    for m in 0..8 {
        writeln!(main_src, "    acc += f_{m}_0(Pt{m}.{{ x = {m}, y = 1 }}, .c({m}), n)").unwrap();
    }
    writeln!(main_src, "    return acc\n}}").unwrap();
    let main_file = fe.add_file(app, "main.dk", main_src);
    files.push(main_file);

    let imp: Vec<_> = files.iter().map(|&f| fe.key(UnitId::File(f), FileStage::Imported)).collect();
    assert!(matches!(fe.run(&imp), Outcome::Done));

    let all_fns: Vec<EntityId> = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .filter(|&e| {
            let ent = fe.session.entities.get(e);
            files.contains(&ent.file) && matches!(ent.kind, EntityKind::Function(_))
        })
        .collect();
    let desugared: Vec<_> = all_fns
        .iter()
        .map(|&e| fe.key(UnitId::Entity(e), EntityStage::Desugared))
        .collect();
    assert!(matches!(fe.run(&desugared), Outcome::Done));

    let main_ent = all_fns
        .iter()
        .copied()
        .find(|&e| {
            let ent = fe.session.entities.get(e);
            ent.file == main_file && ent.name.is_some_and(|n| fe.session.stores.identifiers().get(n) == "main")
        })
        .expect("main");

    let prog = lower(&mut fe, &[main_ent])
        .unwrap_or_else(|e| panic!("lowers: {e}\ndiagnostics:\n{}", consumer.take()));
    (prog.built.to_string(), consumer.take())
}

#[test]
fn parallel_ir_is_byte_identical_to_single_threaded() {
    let (ir_1, err_1) = compile_and_lower(1);
    assert!(err_1.is_empty(), "unexpected errors:\n{err_1}");
    for threads in [2, 4, 0] {
        let (ir_n, err_n) = compile_and_lower(threads);
        assert!(err_n.is_empty(), "threads={threads} unexpected errors:\n{err_n}");
        assert_eq!(ir_1, ir_n, "DIL IR differed between threads=1 and threads={threads}");
    }
}

fn compile_with_errors(threads: usize) -> String {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    fe.set_threads(threads);
    let core = fe.add_package("std");
    fe.set_workspace(Workspace::core(core));
    let stdlib = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/stdlib/std/core");
    fe.add_dir_under(core, "core", &stdlib).expect("core stdlib");

    let app = fe.add_package("app");
    let mut files = Vec::new();
    for m in 0..8 {
        let src = format!(
            "use std.core.base\n\
             bad_hdr_{m} :: fn(x: NoSuchType{m}) -> i32 = 0\n\
             bad_body_{m} :: fn(x: i32) -> i32 {{\n\
             \x20   y: bool = x\n\
             \x20   return unknown_var_{m}\n\
             }}\n\
             bad_op_{m} :: fn(a: bool, b: i32) -> i32 = a + b\n"
        );
        files.push(fe.add_file(app, &format!("err{m}.dk"), src));
    }

    let imp: Vec<_> = files.iter().map(|&f| fe.key(UnitId::File(f), FileStage::Imported)).collect();
    let _ = fe.run(&imp);
    let fns: Vec<_> = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .filter(|&e| {
            let ent = fe.session.entities.get(e);
            files.contains(&ent.file) && matches!(ent.kind, EntityKind::Function(_))
        })
        .map(|e| fe.key(UnitId::Entity(e), EntityStage::Body))
        .collect();
    let _ = fe.run(&fns);
    consumer.take()
}

#[test]
fn parallel_diagnostics_are_byte_identical_to_single_threaded() {
    let diag_1 = compile_with_errors(1);
    assert!(!diag_1.is_empty(), "expected diagnostics");
    for threads in [2, 4, 0] {
        let diag_n = compile_with_errors(threads);
        assert_eq!(diag_1, diag_n, "diagnostics differed between threads=1 and threads={threads}");
    }
}
