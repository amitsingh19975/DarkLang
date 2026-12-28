//! Random programs ([`crate::testing::programs`]) run with and without `check-elim`: each must give the same result, or stop
//! at the same check, on every input. A difference is a check the pass deleted though it can fail.
//!
//! `CHECK_ELIM_FUZZ=N` runs `N` programs (`CHECK_ELIM_SEED` the first one).

use std::sync::{mpsc, Arc};
use std::time::Duration;

use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};
use rayon::prelude::*;

use crate::{
    parser::{
        pass::{PassManager, PassRegistry, Pipeline},
        passes::register_standard,
    },
    testing::{
        convert::run,
        programs::{inputs, program, Rng},
    },
    vm::{Value, Vm},
};

/// `source` after `check-elim`.
fn without_checks(source: &str) -> Result<String, String> {
    let mut parsed = run(source);
    if parsed.has_error {
        return Err(format!("does not parse:\n{}", parsed.diagnostics));
    }
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let mut registry = PassRegistry::new();
    register_standard(&mut registry);
    let mut manager = PassManager::new();
    manager.set_pipeline(Pipeline::parse("check-elim, verify-structure, verify-types", &registry).expect("known passes"));
    if manager.run(&parsed.ctx, &mut parsed.module, &consumer, &dark_lang_diagnostics::code_registry()).is_err() {
        return Err(format!("the pass failed:\n{}", capture.take()));
    }
    let mut text = String::new();
    crate::parser::ir::dumper::Writer::new(&mut text).write_module(&parsed.ctx, &parsed.module).map_err(|e| e.to_string())?;
    Ok(text)
}

pub(crate) fn loaded(source: &str) -> Result<Vm, String> {
    let vm = Vm::new();
    vm.set_leak_report(false);
    // (an access past an array the program allocates is then reported, not a crash)
    vm.set_check_memory(true);
    vm.add_source(source).map_err(|e| format!("does not load:\n{e}"))?;
    Ok(vm)
}

/// How a call ended, as far as two builds of one program have to agree: the value, or the check that stopped it.
fn outcome(vm: &Vm, args: &[Value]) -> Result<Value, String> {
    vm.call("f", args).map_err(|e| e.split("check").nth(1).and_then(|rest| rest.split(':').next()).map_or_else(|| e.clone(), |n| format!("check{n}")))
}

pub(crate) const LIMIT: Duration = Duration::from_secs(20);

/// Ends the process with `report` unless what this returns is dropped within [`LIMIT`]: a VM that runs cannot be stopped.
pub(crate) fn watch(report: String) -> mpsc::Sender<()> {
    let (done, waiting) = mpsc::channel();
    std::thread::spawn(move || {
        if waiting.recv_timeout(LIMIT) == Err(mpsc::RecvTimeoutError::Timeout) {
            eprintln!("programs are wrong: {report}");
            std::process::abort();
        }
    });
    done
}

/// Whether the program of `seed` behaves the same without the checks the pass deletes, and how many it deleted.
fn differs(seed: u64) -> Result<usize, String> {
    let mut rng = Rng(seed);
    let source = program(&mut rng, false);
    let fail = |why: String| format!("seed {seed}: {why}\n{source}");
    let optimized = without_checks(&source).map_err(fail)?;
    let deleted = source.matches("cf.assert").count().saturating_sub(optimized.matches("cf.assert").count());
    let (before, after) = (loaded(&source).map_err(fail)?, loaded(&optimized).map_err(fail)?);
    let _watched = watch(fail(format!("still running after {} s", LIMIT.as_secs())));
    for args in inputs(&mut rng) {
        let (expected, got) = (outcome(&before, &args), outcome(&after, &args));
        if expected != got {
            return Err(fail(format!("with {args:?} it gives {expected:?}, without the checks {got:?}\n--- after check-elim\n{optimized}")));
        }
    }
    Ok(deleted)
}

#[test]
fn check_elim_changes_nothing_a_program_does() {
    let number = |name: &str, or: u64| std::env::var(name).ok().and_then(|n| n.parse().ok()).unwrap_or(or);
    let (first, programs) = (number("CHECK_ELIM_SEED", 0), number("CHECK_ELIM_FUZZ", 300));
    let (deleted, wrong): (Vec<_>, Vec<_>) = (first..first + programs).into_par_iter().map(differs).partition(Result::is_ok);
    let deleted: usize = deleted.into_iter().filter_map(Result::ok).sum();
    let wrong: Vec<String> = wrong.into_iter().filter_map(Result::err).collect();
    let shortest = wrong.iter().min_by_key(|why| why.len());
    assert!(wrong.is_empty(), "{} of {programs} programs differ; the shortest:\n{}", wrong.len(), shortest.expect("one"));
    // a fuzzer whose checks are never deleted tests nothing
    assert!(programs < 50 || deleted > programs as usize / 10, "only {deleted} checks deleted in {programs} programs");
}
