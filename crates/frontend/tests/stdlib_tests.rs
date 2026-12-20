//! Discovers and executes all inline `#[test]` functions declared inside the Dark standard library (`std/`).

use dark_lang_diagnostics::consumer::StringConsumer;
use dark_lang_dil::vm::Vm;
use dark_lang_frontend::ids::EntityId;
use dark_lang_frontend::lower::lower;
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::syntax::NodeKind as K;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{FileStage, UnitId};
use dark_lang_frontend::workspace::Workspace;

#[test]
fn run_all_stdlib_inline_tests() {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    fe.session.build.info_level = dark_lang_frontend::workspace::InfoLevel::Full;
    let std_pkg = fe.add_package("std");
    fe.set_workspace(Workspace::std(std_pkg));
    let std_files = fe
        .add_dir(
            std_pkg,
            std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std")),
        )
        .expect("load std");

    let keys: Vec<_> = std_files
        .iter()
        .map(|&f| fe.key(UnitId::File(f), FileStage::Imported))
        .collect();
    assert!(matches!(fe.run(&keys), Outcome::Done), "std files failed to import");

    let mut test_entities: Vec<(EntityId, String)> = Vec::new();
    for i in 0..fe.session.entities.len() {
        let e = EntityId::new(i as i32);
        let ent = fe.session.entities.get(e);
        if !matches!(ent.kind, EntityKind::Function(_)) {
            continue;
        }
        let tree = fe.session.sources.tree(ent.file);
        let tokens = fe.session.sources.lexed(ent.file);
        let attrs = tree.child(ent.node, 0);
        if tree.kind(attrs) != K::Attrs {
            continue;
        }
        let mut is_test = false;
        for group in tree.nodes(attrs).filter(|&g| tree.kind(g) == K::MetaAttrs) {
            for mark in tree.nodes(group) {
                let path = if tree.kind(mark) == K::Call { tree.child(mark, 0) } else { mark };
                let mark_name = match tree.kind(path) {
                    K::Name => tree.token(path).map(|t| tokens.get_identifier(t)),
                    K::Member => tree.token(tree.child(path, 1)).map(|t| tokens.get_identifier(t)),
                    _ => None,
                };
                if mark_name.map(|id| fe.session.stores.identifiers().get(id)) == Some("test") {
                    is_test = true;
                    break;
                }
            }
        }
        if is_test {
            let file_path = fe.session.sources.get(ent.file).module.clone();
            let fn_name = ent
                .name
                .map(|n| fe.session.stores.identifiers().get(n).to_owned())
                .unwrap_or_else(|| format!("entity#{i}"));
            test_entities.push((e, format!("{file_path}::{fn_name}")));
        }
    }

    assert!(
        test_entities.len() >= 9,
        "expected at least 9 stdlib #[test] functions, found {}",
        test_entities.len()
    );

    let roots: Vec<EntityId> = test_entities.iter().map(|(e, _)| *e).collect();
    let lowered = lower(&mut fe, &roots);
    let diags = consumer.take();
    let lowered = lowered.unwrap_or_else(|e| panic!("stdlib #[test] lowering failed: {e}\n{diags}"));
    assert!(diags.is_empty(), "stdlib #[test] diagnostics:\n{diags}");

    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&lowered.built).expect("load stdlib tests into VM");

    for ((_, label), (_, sym)) in test_entities.iter().zip(&lowered.roots) {
        if let Err(err) = vm.call(sym, &[]) {
            panic!("stdlib #[test] `{label}` failed: {err}");
        }
    }
}
