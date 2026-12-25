//! `corpus.smt2`: the questions the verifier asked while proving the `verify` tests, each with the answer Z3 gave, which the
//! compiler's solver is tested against (`doc/prover.md`). Z3 is used here alone: by these tests, where it is installed. Made
//! again, when what the verifier asks changes, by
//!
//! ```text
//! DARK_QUERY_LOG=/tmp/queries cargo nextest run -p dark-lang-cli --test verify
//! (for f in /tmp/queries/*.smt2; do cat $f; echo '(reset)'; done) > corpus.smt2
//! ```

use std::ffi::{OsStr, OsString};
use std::io::{BufRead as _, BufReader, Write as _};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::{Duration, Instant};

use super::smtlib;
use crate::parser::dialects::tables::smt_solver::Verdict;

const CORPUS: &str = include_str!("corpus.smt2");

/// A Z3 process that answers one query after another.
pub(super) struct Solver {
    child: Child,
    input: Option<ChildStdin>,
    output: BufReader<ChildStdout>,
}

impl Solver {
    /// `DARK_Z3` names it, else `z3` on the path.
    pub(super) fn start() -> Result<Solver, String> {
        let path = std::env::var_os("DARK_Z3").unwrap_or_else(|| OsString::from("z3"));
        let mut child = Command::new(path)
            .args([OsStr::new("-in"), OsStr::new("-smt2")])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| e.to_string())?;
        let (input, output) = (child.stdin.take(), child.stdout.take().map(BufReader::new));
        let Some(output) = output else { return Err("its answers can't be read".to_owned()) };
        Ok(Solver { child, input, output })
    }

    /// What it prints for `query`, asked as if it were the first, within a limit of its own count of work.
    pub(super) fn ask(&mut self, query: &str) -> Result<String, String> {
        const END: &str = "end-of-answer";
        let input = self.input.as_mut().ok_or("it is closed")?;
        write!(input, "(reset)\n(set-option :rlimit 50000000)\n{query}(echo \"{END}\")\n").and_then(|()| input.flush()).map_err(|e| e.to_string())?;
        let mut answer = String::new();
        loop {
            let start = answer.len();
            if self.output.read_line(&mut answer).map_err(|e| e.to_string())? == 0 {
                return Err(format!("it stopped after `{}`", answer.trim()));
            }
            // (some versions quote what they echo)
            if answer[start..].trim().trim_matches('"') == END {
                answer.truncate(start);
                return Ok(answer);
            }
        }
    }
}

impl Drop for Solver {
    fn drop(&mut self) {
        // end of input ends it
        self.input = None;
        let _ = self.child.wait();
    }
}

/// Each query with the verdict recorded for it.
fn queries() -> impl Iterator<Item = (&'static str, &'static str)> {
    CORPUS.split("(reset)\n").filter(|q| !q.trim().is_empty()).map(|q| {
        let (verdict, query) = q.split_once('\n').expect("a verdict, then the query");
        (verdict.trim_start_matches("; "), query)
    })
}

/// `value` as `query` would write it for `name`, a bit-vector or a Bool.
pub(super) fn literal(query: &str, name: &str, value: u128) -> String {
    let declared = format!("(declare-const {name} (_ BitVec ");
    match query.split_once(&declared).and_then(|(_, after)| after.split(')').next()?.parse::<u32>().ok()) {
        Some(width) => format!("(_ bv{value} {width})"),
        None => (value != 0).to_string(),
    }
}

#[test]
fn every_query_still_gets_its_answer() {
    assert!(queries().all(|(verdict, _)| matches!(verdict, "sat" | "unsat" | "unknown")));
    // (Z3 is a developer's dependency of these tests, not of the compiler)
    let Ok(mut solver) = Solver::start() else {
        eprintln!("no z3: the corpus was not replayed");
        return;
    };
    let wrong: Vec<String> = queries()
        .filter_map(|(verdict, query)| {
            let answer = solver.ask(query).expect("z3 answers");
            let got = answer.lines().next().unwrap_or("").to_owned();
            (got != verdict).then(|| format!("{verdict}, not {got}:\n{query}"))
        })
        .collect();
    assert!(wrong.is_empty(), "{} of {} differ\n{}", wrong.len(), queries().count(), wrong.join("\n"));
}

/// Our solver's answer to each query beside Z3's. It may give up, never contradict, and its models have to satisfy the query.
///
/// `cargo test --release -p dark-lang-dil --lib -- corpus::our_solver --nocapture` prints each query's answers and times.
#[test]
fn our_solver_never_contradicts() {
    let mut z3 = Solver::start().ok();
    let mut wrong = Vec::new();
    let (mut same, mut gave_up, mut unread) = (0, 0, 0);
    let (mut ours_total, mut theirs_total) = (Duration::ZERO, Duration::ZERO);
    for (at, (verdict, query)) in queries().enumerate() {
        let theirs = z3.as_mut().map(|z3| {
            let start = Instant::now();
            z3.ask(query).expect("z3 answers");
            start.elapsed()
        });
        let start = Instant::now();
        let ours = smtlib::answer(query);
        let took = start.elapsed();
        ours_total += took;
        theirs_total += theirs.unwrap_or_default();
        // a model of ours has to satisfy the query, which Z3 is asked
        if let (Ok((Verdict::Sat, model)), Some(z3)) = (&ours, z3.as_mut()) {
            let fixed: String = model.iter().map(|(name, value)| format!("(assert (= {name} {}))\n", literal(query, name, *value))).collect();
            let narrowed = query.replace("(check-sat)\n", &format!("{fixed}(check-sat)\n"));
            let answer = z3.ask(&narrowed).expect("z3 answers");
            if answer.lines().next() != Some("sat") {
                wrong.push(format!("{at}: not a model, {model:?}:\n{query}"));
            }
        }
        let ours = match ours.as_ref().map(|(verdict, _)| verdict) {
            Ok(Verdict::Sat) => "sat",
            Ok(Verdict::Unsat) => "unsat",
            Ok(Verdict::Unknown) => "unknown",
            Err(_) => "unread",
        };
        println!("{at:4} z3 {verdict:7} {:>9} ours {ours:7} {:>9}", theirs.map_or_else(|| "-".to_owned(), |t| format!("{t:.1?}")), format!("{took:.1?}"));
        match ours {
            "unread" => unread += 1,
            _ if ours == verdict => same += 1,
            // (either may give up where the other does not)
            "unknown" => gave_up += 1,
            _ if verdict == "unknown" => same += 1,
            _ => wrong.push(format!("{at}: z3 says {verdict}, ours {ours}:\n{query}")),
        }
    }
    let from_facts = queries().filter(|(_, query)| smtlib::from_facts(query)).count();
    println!("{from_facts} answered from facts alone");
    println!("same {same}, ours gave up {gave_up}, unread {unread}, contradicted {}; z3 {theirs_total:.2?}, ours {ours_total:.2?}", wrong.len());
    assert_eq!(unread, 0, "queries our reader does not know");
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
