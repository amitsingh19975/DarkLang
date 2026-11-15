//! Every file in `examples/dil` is a program the front end accepts: it parses, converts, and
//! passes the structural and type verifiers. (The target checks, which reject assembly for
//! another architecture, belong to `dark --check` and are not run here.)

use std::{path::PathBuf, sync::Arc};

use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

use super::convert::run;
use crate::parser::{
    pass::{PassManager, PassRegistry, Pipeline},
    passes::register_standard,
};

fn example_files() -> Vec<PathBuf> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples/dil");
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "dil"))
        // `9x_*.dil` are invalid on purpose, for diagnostic tests
        .filter(|p| !p.file_name().unwrap().to_string_lossy().starts_with('9'))
        .collect();
    files.sort();
    files
}

#[test]
fn every_example_parses_and_verifies() {
    let files = example_files();
    assert!(files.len() >= 10, "the examples directory was not found");
    let mut failures = Vec::new();
    for path in files {
        let src = std::fs::read_to_string(&path).unwrap();
        let mut c = run(&src);
        if !c.has_error {
            let mut registry = PassRegistry::new();
            register_standard(&mut registry);
            let pipeline = Pipeline::parse("verify-structure, verify-types", &registry).unwrap();
            let capture = StringConsumer::new();
            let consumer: Arc<dyn Consumer> = capture.clone();
            let codes = dark_lang_diagnostics::code_registry();
            let mut manager = PassManager::new();
            manager.set_pipeline(pipeline);
            if manager
                .run(&c.ctx, &mut c.module, &consumer, &codes)
                .is_err()
            {
                c.has_error = true;
                c.diagnostics.push_str(&capture.take());
            }
        }
        if c.has_error {
            failures.push(format!("{}:\n{}", path.display(), c.diagnostics));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
