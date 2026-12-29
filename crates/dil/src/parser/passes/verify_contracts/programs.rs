//! Random programs ([`crate::testing::programs`]) with a `pre`, `post`s and loop invariants are given to `verify-contracts`, and
//! whatever it proves is then run: a check that fails on an input the `pre` allows is a proof of something false.
//!
//! Most checks of a random program can fail, so each is asked about on its own, then a few together.
//!
//! `VERIFY_FUZZ=N` runs `N` programs (`VERIFY_FUZZ_SEED` the first one).

use std::sync::Arc;

use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};
use rayon::prelude::*;

use super::VerifyContractsPass;
use crate::{
    parser::{pass::PassManager, passes::check_elim::fuzz::{loaded, watch, LIMIT}},
    testing::{
        convert::run,
        programs::{inputs, program, Rng},
    },
    vm::Value,
};

/// The number of the check `line` holds.
fn check_on(line: &str) -> Option<u32> {
    line.split("check").nth(1)?.split(':').next()?.parse().ok()
}

/// `source` with only the checks `kept`. A `pre` of the program's own has no number and always stays.
fn only(source: &str, kept: &[u32]) -> String {
    source.lines().filter(|line| check_on(line).is_none_or(|n| kept.contains(&n))).map(|line| format!("{line}\n")).collect()
}

/// Whether every check of `source` is proved, but for what `@run` does, which is how the program is run and no part of it.
fn proved(source: &str) -> Result<bool, String> {
    let source = &source[..source.find("func.func @run(").unwrap_or(source.len())];
    let mut parsed = run(source);
    if parsed.has_error {
        return Err(format!("does not parse:\n{}", parsed.diagnostics));
    }
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let mut manager = PassManager::new();
    let functions = ["f", "helper", "poke"].map(str::to_owned).to_vec();
    manager.add(VerifyContractsPass { functions: Some(functions), cache: None, report: false });
    Ok(manager.run(&parsed.ctx, &mut parsed.module, &consumer, &dark_lang_diagnostics::code_registry()).is_ok())
}

/// Runs `source` on inputs its `pre` allows: none may fail.
fn holds(source: &str, rng: &mut Rng) -> Result<(), String> {
    let vm = loaded(source)?;
    for _ in 0..4 {
        for [a, b, c, d] in inputs(rng) {
            let length = Value::Int((1 + rng.below(8) as i128) as _);
            let args = [a, b, c, d, length];
            match vm.call("run", &args) {
                Ok(_) => {}
                Err(e) if e.contains("pre:") => {}
                Err(e) => return Err(format!("proved, yet with {args:?}: {e}")),
            }
        }
    }
    Ok(())
}

/// The sets of checks of the program of `seed` that were proved; an error if one of them does not hold.
fn wrong(seed: u64) -> Result<usize, String> {
    let mut rng = Rng(seed);
    let source = program(&mut rng, true);
    let mut checks: Vec<u32> = source.lines().filter_map(check_on).collect();
    checks.sort_unstable();
    checks.dedup();
    let mut sets: Vec<Vec<u32>> = checks.iter().map(|&n| vec![n]).collect();
    if checks.len() > 1 {
        sets.push(checks.clone());
        for _ in 0..3 {
            sets.push(checks.iter().copied().filter(|_| !rng.one_in(3)).collect());
        }
    }
    let mut count = 0;
    for kept in sets {
        let source = only(&source, &kept);
        let fail = |why: String| format!("seed {seed}, checks {kept:?}: {why}\n{source}");
        if proved(&source).map_err(fail)? {
            count += 1;
            // (a loop proved to end that does not would otherwise hang the test)
            let watched = watch(fail(format!("proved, yet still running after {} s", LIMIT.as_secs())));
            holds(&source, &mut rng).map_err(fail)?;
            drop(watched);
        }
    }
    Ok(count)
}

#[test]
fn what_is_proved_of_a_program_holds_when_it_runs() {
    let number = |name: &str, or: u64| std::env::var(name).ok().and_then(|n| n.parse().ok()).unwrap_or(or);
    let (first, programs) = (number("VERIFY_FUZZ_SEED", 0), number("VERIFY_FUZZ", 25));
    let (proved, failed): (Vec<_>, Vec<_>) = (first..first + programs).into_par_iter().map(wrong).partition(Result::is_ok);
    let proved: usize = proved.into_iter().filter_map(Result::ok).sum();
    let failed: Vec<String> = failed.into_iter().filter_map(Result::err).collect();
    let shortest = failed.iter().min_by_key(|why| why.len());
    assert!(failed.is_empty(), "{} of {programs} programs are wrong; the shortest:\n{}", failed.len(), shortest.expect("one"));
    eprintln!("{proved} sets of checks proved in {programs} programs");
    // a fuzzer of which nothing is proved tests nothing
    assert!(programs < 20 || proved > programs as usize, "only {proved} sets of checks proved in {programs} programs");
}

/// The form an `assert` takes when its message is put together as it fails: a branch to a `cf.panic`. One the program wrote
/// stays and is relied on; any other has to be shown.
#[test]
fn an_assert_that_branches_to_a_panic_is_relied_on_where_the_program_wrote_it() {
    let source = |marks: &str| {
        format!(
            "func.func @f(%a: i32) {{\n %zero = arith.constant 0 : i32\n %c = arith.cmpi sgt, %a, %zero : i32\n \
             cf.cond_br %c, ^ok, ^fail\n^fail:\n cf.panic \"x\" {{{marks}}}\n^ok:\n %d = arith.cmpi sge, %a, %zero : i32\n \
             cf.assert %d, \"y\"\n func.return\n}}"
        )
    };
    assert_eq!(proved(&source("user_assert, assert_sink")), Ok(true));
    assert_eq!(proved(&source("assert_sink")), Ok(false));
}
