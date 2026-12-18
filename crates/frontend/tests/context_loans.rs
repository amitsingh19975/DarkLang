//! Loans through the context: a container made while `context.allocator` is an arena holds the arena's loan.

use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};
use dark_lang_dil::vm::Vm;
use dark_lang_frontend::ids::EntityId;
use dark_lang_frontend::lower::lower;
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{FileStage, UnitId};
use dark_lang_frontend::workspace::Workspace;

/// What the checks say of `src`: the front end's report, then what loading it into the VM finds.
fn checks(src: &str) -> String {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let std_pkg = fe.add_package("std");
    fe.set_workspace(Workspace::std(std_pkg));
    fe.add_dir(std_pkg, std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std")))
        .expect("the std library");
    let app = fe.add_package("app");
    let file = fe.add_file(app, "main.dk", src);
    assert!(matches!(fe.run(&[fe.key(UnitId::File(file), FileStage::Imported)]), Outcome::Done));
    let main = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let entity = fe.session.entities.get(e);
            entity.file == file
                && matches!(entity.kind, EntityKind::Function(_))
                && entity.name.is_some_and(|n| fe.session.stores.identifiers().get(n) == "main")
        })
        .expect("`main` declared");
    let lowered = lower(&mut fe, &[main]);
    let report = consumer.take();
    match lowered {
        Ok(p) => format!("{report}{}", Vm::new().add_built(&p.built).err().unwrap_or_default()),
        Err(e) => format!("{report}{e}"),
    }
}

const PROGRAM: &str = "
use std.core.base
use std.core.ops
use std.core.index
use std.core.dyn.{ Dyn }
use std.allocator.{ Allocator }
use std.arena.{ Arena }
use std.collections.vec.{ Vec }
use std.context.{ context }

main :: fn() -> i32 {
    arena := Arena.new()
    %BODY%
    return 0
}
";

fn run(body: &str) -> String {
    checks(&PROGRAM.replace("%BODY%", body))
}

#[test]
fn a_vec_made_under_an_arena_context_cannot_be_used_after_the_arena_is_reset() {
    let refused = run("context.allocator = arena.asDyn(Allocator)\n    v := Vec(i64).new()\n    v.push(7)\n    arena.reset()\n    n := v.len()");
    assert!(refused.contains("E176"), "{refused}");
    // not used after the reset
    let fine = run("context.allocator = arena.asDyn(Allocator)\n    v := Vec(i64).new()\n    v.push(7)\n    n := v.len()\n    arena.reset()");
    assert!(!fine.contains("E176"), "{fine}");
}

#[test]
fn a_vec_made_before_the_context_was_assigned_is_not_the_arenas() {
    let fine = run("v := Vec(i64).new()\n    v.push(7)\n    context.allocator = arena.asDyn(Allocator)\n    arena.reset()\n    n := v.len()");
    assert!(!fine.contains("E176"), "{fine}");
    // and one made with no context change at all
    let plain = run("v := Vec(i64).new()\n    v.push(7)\n    arena.reset()\n    n := v.len()");
    assert!(!plain.contains("E176"), "{plain}");
}
