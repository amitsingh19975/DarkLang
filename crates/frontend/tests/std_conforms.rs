//! A library's `extend T: Trait` is only checked when something asks for it, so a wrong method signature in the
//! stdlib used to pass unnoticed: the conformance just didn't hold where it was used. This checks all of them.

use dark_lang_diagnostics::consumer::StringConsumer;
use dark_lang_frontend::ids::EntityId;
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{EntityStage, FileStage, UnitId};
use dark_lang_frontend::workspace::Workspace;

#[test]
fn every_stdlib_extension_conforms_to_its_traits() {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let std_pkg = fe.add_package("std");
    fe.set_workspace(Workspace::std(std_pkg));
    let root = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std"));
    let files = fe.add_dir(std_pkg, root).expect("the standard library");
    let keys: Vec<_> = files.iter().map(|&f| fe.key(UnitId::File(f), FileStage::Imported)).collect();
    assert!(matches!(fe.run(&keys), Outcome::Done));
    let extensions: Vec<_> = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .filter(|&e| fe.session.entities.get(e).kind == EntityKind::Extension)
        .map(|e| fe.key(UnitId::Entity(e), EntityStage::Body))
        .collect();
    assert!(extensions.len() > 100, "only {} extensions found", extensions.len());
    let _ = fe.run(&extensions);
    let report = consumer.take();
    assert!(!report.contains("E310"), "{report}");
}
