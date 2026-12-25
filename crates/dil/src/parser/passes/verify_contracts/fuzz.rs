//! Random queries, asked of our solver and of Z3 (`doc/prover.md`, "Fuzzing"). Ours may give up where Z3 decides (a *gap*); it may
//! never say the opposite, give a model that is not one, fail to read a query, or panic. Without `z3` there is nothing to compare.
//!
//! The test run asks a few hundred small ones. For a long search:
//!
//! ```text
//! DARK_FUZZ=20000 DARK_FUZZ_SEED=1 cargo test --release -p dark-lang-dil --lib -- fuzz --nocapture
//! ```
//!
//! A query is made from its seed alone, so a failure is made again by `DARK_FUZZ_SEED=<its seed> DARK_FUZZ=1`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use super::corpus::{literal, Solver};
use super::smtlib;
use crate::parser::dialects::tables::smt_solver::Verdict;

/// splitmix64: the same numbers from the same seed, everywhere.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn pick<T: Copy>(&mut self, of: &[T]) -> T {
        of[self.below(of.len())]
    }
}

const SMALL: &[u32] = &[1, 2, 3, 4, 5, 7, 8];
const WIDE: &[u32] = &[1, 3, 8, 11, 16, 17, 31, 32, 33, 63, 64, 64, 64, 65, 100, 127, 128];

fn mask(width: u32) -> u128 {
    if width >= 128 { u128::MAX } else { (1 << width) - 1 }
}

fn bv(value: u128, width: u32) -> String {
    format!("(_ bv{} {width})", value & mask(width))
}

/// The numbers where arithmetic changes its mind, and small ones.
fn constant(rng: &mut Rng, width: u32) -> String {
    let top = 1u128 << (width - 1).min(127);
    let value = match rng.below(9) {
        0 => 0,
        1 => 1,
        2 => mask(width),
        3 => top,
        4 => top - 1,
        5 => 1u128 << rng.below(width.min(128) as usize),
        6 => u128::from(rng.next()) << 64 | u128::from(rng.next()),
        _ => rng.below(100) as u128,
    };
    bv(value, width)
}

const BINARY: &[&str] = &["bvadd", "bvsub", "bvmul", "bvand", "bvor", "bvxor", "bvshl", "bvlshr", "bvashr", "bvudiv", "bvurem", "bvsdiv", "bvsrem", "bvsmod"];
const COMPARE: &[&str] = &["bvult", "bvule", "bvugt", "bvuge", "bvslt", "bvsle", "bvsgt", "bvsge", "=", "distinct"];
const OVERFLOW: &[&str] = &["bvuaddo", "bvsaddo", "bvusubo", "bvssubo", "bvumulo", "bvsmulo", "bvsdivo"];

/// A term of `width` bits over the variables `v0..`.
fn term(rng: &mut Rng, width: u32, vars: usize, depth: u32) -> String {
    if depth == 0 || rng.below(3) == 0 {
        return if rng.below(4) == 0 { constant(rng, width) } else { format!("v{}", rng.below(vars)) };
    }
    let next = depth - 1;
    match rng.below(10) {
        0 => format!("({} {})", rng.pick(&["bvnot", "bvneg"]), term(rng, width, vars, next)),
        1 => format!("(ite {} {} {})", condition(rng, width, vars, next), term(rng, width, vars, next), term(rng, width, vars, next)),
        // a part of a term, widened back
        2 if width > 1 => {
            let kept = 1 + rng.below(width as usize - 1) as u32;
            let low = rng.below((width - kept + 1) as usize) as u32;
            let extend = rng.pick(&["zero_extend", "sign_extend"]);
            format!("((_ {extend} {}) ((_ extract {} {low}) {}))", width - kept, low + kept - 1, term(rng, width, vars, next))
        }
        3 if width > 1 => {
            let kept = 1 + rng.below(width as usize - 1) as u32;
            format!("(concat ((_ extract {} 0) {}) ((_ extract {} 0) {}))", kept - 1, term(rng, width, vars, next), width - kept - 1, term(rng, width, vars, next))
        }
        _ => format!("({} {} {})", rng.pick(BINARY), term(rng, width, vars, next), term(rng, width, vars, next)),
    }
}

fn condition(rng: &mut Rng, width: u32, vars: usize, depth: u32) -> String {
    let next = depth.saturating_sub(1);
    match rng.below(if depth == 0 { 7 } else { 10 }) {
        0 => format!("({} {} {})", rng.pick(OVERFLOW), term(rng, width, vars, next), term(rng, width, vars, next)),
        7 => format!("(not {})", condition(rng, width, vars, next)),
        8 => format!("({} {} {})", rng.pick(&["and", "or", "=>", "xor"]), condition(rng, width, vars, next), condition(rng, width, vars, next)),
        _ => format!("({} {} {})", rng.pick(COMPARE), term(rng, width, vars, next), term(rng, width, vars, next)),
    }
}

/// What holds of all numbers, or of those the first part allows: what a program's contracts tend to say. `a`, `b`, `c` are the
/// variables, `0` and `1` the constants.
const LAWS: &[(&str, &str)] = &[
    ("(distinct b 0)", "(bvule (bvudiv a b) a)"),
    ("(distinct b 0)", "(bvult (bvurem a b) b)"),
    ("true", "(bvule (bvurem a b) a)"),
    ("(distinct b 0)", "(bvule (bvmul (bvudiv a b) b) a)"),
    ("(distinct b 0)", "(= (bvadd (bvmul (bvudiv a b) b) (bvurem a b)) a)"),
    ("(distinct b 0)", "(= (bvsub a (bvurem a b)) (bvmul (bvudiv a b) b))"),
    ("(distinct b 0)", "(= (bvadd (bvmul (bvsdiv a b) b) (bvsrem a b)) a)"),
    ("(bvugt b 1)", "(=> (distinct a 0) (bvult (bvudiv a b) a))"),
    ("(and (distinct c 0) (bvule a b))", "(bvule (bvudiv a c) (bvudiv b c))"),
    ("(and (distinct b 0) (bvule b c))", "(bvuge (bvudiv a b) (bvudiv a c))"),
    ("(bvule a b)", "(and (bvuge (bvadd a (bvlshr (bvsub b a) 1)) a) (bvule (bvadd a (bvlshr (bvsub b a) 1)) b))"),
    ("(not (bvuaddo a b))", "(bvuge (bvadd a b) a)"),
    ("(bvule b a)", "(bvule (bvsub a b) a)"),
    ("(bvule b a)", "(= (bvadd (bvsub a b) b) a)"),
    ("(and (not (bvumulo a b)) (distinct b 0))", "(= (bvudiv (bvmul a b) b) a)"),
    ("(and (not (bvumulo a b)) (distinct b 0))", "(bvuge (bvmul a b) a)"),
    ("(and (bvule a c) (bvule b c) (not (bvumulo c c)))", "(bvule (bvmul a b) (bvmul c c))"),
    ("(and (bvsge a 0) (bvsge b 0) (not (bvsaddo a b)))", "(bvsge (bvadd a b) a)"),
    ("(and (bvsgt b 0) (bvsge a 0))", "(and (bvsge (bvsdiv a b) 0) (bvsle (bvsdiv a b) a))"),
    ("true", "(= (bvmul a (bvadd b c)) (bvadd (bvmul a b) (bvmul a c)))"),
    ("true", "(= (bvmul (bvmul a b) c) (bvmul a (bvmul b c)))"),
    ("true", "(= (bvmul a b) (bvmul b a))"),
    ("true", "(= (bvsub (bvadd a b) b) a)"),
    ("true", "(= (bvmul a 8) (bvshl a 3))"),
    ("true", "(bvule (bvand a b) (bvor a b))"),
    ("true", "(= (bvadd (bvand a b) (bvor a b)) (bvadd a b))"),
    ("true", "(bvule (bvlshr a b) a)"),
    ("(and (bvult a c) (bvult b c))", "(bvult (ite (bvult a b) b a) c)"),
    ("(and (bvult a b) (bvule b c))", "(bvult a c)"),
    ("(and (bvult a b) (bvult b c))", "(bvult (bvadd a 1) c)"),
    ("(and (distinct b 0) (bvult a (bvmul b c)) (not (bvumulo b c)))", "(bvult (bvudiv a b) c)"),
    ("(and (bvule a 1000) (bvule b 1000) (bvuge (concat #b0 a) (concat #b0 0)))", "(bvule (bvadd a b) 2000)"),
];

/// A law with its names filled in; its constants are read at `width` bits.
fn law(rng: &mut Rng, text: &str, width: u32) -> String {
    let mut terms: Vec<String> = (0..3).map(|i| format!("v{i}")).collect();
    // sometimes a law of terms, not of variables
    if rng.below(5) == 0 {
        let at = rng.below(3);
        terms[at] = term(rng, width, 3, 1);
    }
    let mut out = String::new();
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        let taken = if c == '(' || c == ')' || c == ' ' { 1 } else { rest.find(['(', ')', ' ']).unwrap_or(rest.len()) };
        let word = &rest[..taken];
        match word {
            "a" => out.push_str(&terms[0]),
            "b" => out.push_str(&terms[1]),
            "c" => out.push_str(&terms[2]),
            _ => match word.parse::<u128>() {
                Ok(n) => out.push_str(&bv(n, width)),
                Err(_) => out.push_str(word),
            },
        }
        rest = &rest[taken..];
    }
    out
}

struct Query {
    text: String,
    /// The law it was made from, if one was.
    law: Option<usize>,
    width: u32,
}

fn query(seed: u64, widths: &[u32]) -> Query {
    let rng = &mut Rng(seed);
    let width = rng.pick(widths);
    let mut text: String = (0..3).map(|i| format!("(declare-const v{i} (_ BitVec {width}))\n")).collect();
    let (given, goal, from) = if rng.below(2) == 0 {
        let at = rng.below(LAWS.len());
        let (given, goal) = LAWS[at];
        // (the law's names mean the same in both parts, so both are filled from one state)
        let state = rng.next();
        let given = vec![law(&mut Rng(state), given, width)];
        (given, law(&mut Rng(state), goal, width), Some(at))
    } else {
        let given = (0..rng.below(3))
            .map(|_| {
                if rng.below(2) == 0 {
                    format!("({} v{} {})", rng.pick(COMPARE), rng.below(3), constant(rng, width))
                } else {
                    condition(rng, width, 3, 1)
                }
            })
            .collect();
        (given, condition(rng, width, 3, 3), None)
    };
    for fact in given {
        text += &format!("(assert (=> true {fact}))\n");
    }
    text += &format!("(assert (and true (not {goal})))\n(check-sat)\n(get-value (v0 v1 v2))\n");
    Query { text, law: from, width }
}

enum Found {
    Same,
    /// Z3 decided it and ours did not.
    Gap(Verdict),
    /// Ours decided it and Z3 did not, or neither did.
    Ahead,
    Wrong(String),
}

fn compare(z3: &mut Solver, query: &str) -> Found {
    let answer = match z3.ask(query) {
        Ok(answer) => answer,
        Err(e) => return Found::Wrong(format!("z3: {e}")),
    };
    let theirs = answer.lines().next().unwrap_or("");
    if !matches!(theirs, "sat" | "unsat" | "unknown") {
        return Found::Wrong(format!("z3 does not read it: {answer}"));
    }
    let (ours, model) = match std::panic::catch_unwind(|| smtlib::answer(query)) {
        Ok(Ok(ours)) => ours,
        Ok(Err(e)) => return Found::Wrong(format!("not read: {e}")),
        Err(_) => return Found::Wrong("it panicked".to_owned()),
    };
    if ours == Verdict::Sat {
        let fixed: String = model.iter().map(|(name, value)| format!("(assert (= {name} {}))\n", literal(query, name, *value))).collect();
        let narrowed = query.replace("(check-sat)\n", &format!("{fixed}(check-sat)\n"));
        match z3.ask(&narrowed) {
            Ok(answer) if answer.starts_with("sat") => {}
            Ok(answer) if answer.starts_with("unsat") => return Found::Wrong(format!("not a model: {model:?}")),
            _ => {}
        }
    }
    match (theirs, ours) {
        ("sat", Verdict::Unsat) => Found::Wrong("z3 says sat, ours unsat".to_owned()),
        ("unsat", Verdict::Sat) => Found::Wrong("z3 says unsat, ours sat".to_owned()),
        ("sat", Verdict::Sat) | ("unsat", Verdict::Unsat) => Found::Same,
        ("sat", Verdict::Unknown) => Found::Gap(Verdict::Sat),
        ("unsat", Verdict::Unknown) => Found::Gap(Verdict::Unsat),
        _ => Found::Ahead,
    }
}

#[test]
fn random_queries_get_no_wrong_answer() {
    if Solver::start().is_err() {
        eprintln!("no z3: nothing to compare with");
        return;
    }
    let number = |name: &str| std::env::var(name).ok().and_then(|n| n.parse::<u64>().ok());
    let asked = number("DARK_FUZZ");
    let (count, widths) = asked.map_or((400, SMALL), |n| (n, WIDE));
    let first = number("DARK_FUZZ_SEED").unwrap_or(0);
    let next = AtomicU64::new(0);
    let (wrong, gaps) = (Mutex::new(Vec::new()), Mutex::new(Vec::new()));
    let (same, ahead) = (AtomicU64::new(0), AtomicU64::new(0));
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(if asked.is_some() { 64 } else { 2 }));
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let mut z3 = Solver::start().expect("z3 starts");
                loop {
                    let at = next.fetch_add(1, Ordering::Relaxed);
                    if at >= count {
                        break;
                    }
                    let seed = first + at;
                    let q = query(seed, widths);
                    match compare(&mut z3, &q.text) {
                        Found::Same => drop(same.fetch_add(1, Ordering::Relaxed)),
                        Found::Ahead => drop(ahead.fetch_add(1, Ordering::Relaxed)),
                        Found::Gap(verdict) => {
                            // (a long search tells what it finds as it goes)
                            if asked.is_some() {
                                println!("gap: seed {seed} width {} law {:?} {verdict:?}", q.width, q.law);
                            }
                            gaps.lock().unwrap().push((q.law, q.width, verdict == Verdict::Unsat, seed, q.text));
                        }
                        Found::Wrong(why) => {
                            if asked.is_some() {
                                println!("WRONG: seed {seed}: {why}\n{}", q.text);
                            }
                            wrong.lock().unwrap().push(format!("seed {seed}: {why}\n{}", q.text));
                        }
                    }
                    if asked.is_some() && at % 200 == 0 {
                        println!("asked {at}");
                    }
                }
            });
        }
    });
    let (wrong, mut gaps) = (wrong.into_inner().unwrap(), gaps.into_inner().unwrap());
    gaps.sort();
    if asked.is_some() {
        println!("{count} queries: {} the same, {} ours alone or neither, {} gaps, {} wrong", same.into_inner(), ahead.into_inner(), gaps.len(), wrong.len());
        // by law: how many, and at which widths
        for law in (0..LAWS.len()).map(Some).chain([None]) {
            let of: Vec<_> = gaps.iter().filter(|g| g.0 == law).collect();
            if let Some(narrowest) = of.iter().min_by_key(|g| (g.1, g.4.len())) {
                let unsat = of.iter().filter(|g| g.2).count();
                let mut at: Vec<u32> = of.iter().map(|g| g.1).collect();
                at.sort_unstable();
                at.dedup();
                let name = law.map_or("random", |l| LAWS[l].1);
                println!("gap ×{} ({unsat} unsat) {name} at widths {at:?}, e.g. seed {}", of.len(), narrowest.3);
                if law.is_none() {
                    println!("{}", narrowest.4);
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{} wrong:\n{}", wrong.len(), wrong.iter().take(5).cloned().collect::<Vec<_>>().join("\n"));
}
