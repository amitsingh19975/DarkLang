//! Fuzzer for loans (`crates/dil/src/doc/loans.md`): random programs that view two buffers, write them, read through
//! the views and rebind them, under `if` and `for`.
//!
//! The fuzzer decides for itself whether a program breaks a loan (a buffer written while a view of it is still read
//! later) and checks the compiler agrees:
//!
//! - **broken** programs must be rejected (soundness: one accepted reads memory it was promised would not change);
//! - **sound** programs must be accepted (precision), and give the value the fuzzer's own interpreter gives. One known
//!   case is refused: a view rebound inside a loop.
//!
//! `FUZZ_SEED=7 FUZZ_COUNT=2000 cargo test -p dark-lang-frontend --test fuzz_loans -- --ignored --nocapture`

use std::fmt::Write as _;

use dark_lang_diagnostics::consumer::StringConsumer;
use dark_lang_dil::vm::{Value, Vm};
use dark_lang_frontend::ids::EntityId;
use dark_lang_frontend::lower::lower;
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{FileStage, UnitId};
use dark_lang_frontend::workspace::Workspace;

const BUFS: [&str; 2] = ["a", "b"];
const VIEWS: [&str; 2] = ["v", "w"];
const LEN: usize = 4;

#[derive(Clone, Copy)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn range(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 as usize) % n
    }
}

#[derive(Debug, Clone)]
enum Stmt {
    /// `a[i] = k`
    Write { buf: usize, at: usize, value: i64 },
    /// `acc += v[i]`
    ReadView { view: usize, at: usize },
    /// `acc += a[i]`
    ReadBuf { buf: usize, at: usize },
    /// `v = b.asSlice()`
    Rebind { view: usize, buf: usize },
    /// `if acc % 2 == 0 { .. } else { .. }`
    If(Vec<Stmt>, Vec<Stmt>),
    /// `for i in 0..2 { .. }`
    For(Vec<Stmt>),
}

fn block(rng: &mut Rng, depth: u32) -> Vec<Stmt> {
    let n = 1 + rng.range(if depth == 0 { 6 } else { 3 });
    (0..n).map(|_| stmt(rng, depth)).collect()
}

fn stmt(rng: &mut Rng, depth: u32) -> Stmt {
    let pick = rng.range(if depth < 2 { 12 } else { 10 });
    match pick {
        0..=2 => Stmt::Write { buf: rng.range(2), at: rng.range(LEN), value: rng.range(20) as i64 },
        3..=5 => Stmt::ReadView { view: rng.range(2), at: rng.range(LEN) },
        6..=7 => Stmt::ReadBuf { buf: rng.range(2), at: rng.range(LEN) },
        8..=9 => Stmt::Rebind { view: rng.range(2), buf: rng.range(2) },
        10 => Stmt::If(block(rng, depth + 1), block(rng, depth + 1)),
        _ => Stmt::For(block(rng, depth + 1)),
    }
}

fn render(stmts: &[Stmt], indent: usize, loops: &mut u32, out: &mut String) {
    let pad = " ".repeat(indent * 4);
    for s in stmts {
        match s {
            Stmt::Write { buf, at, value } => {
                writeln!(out, "{pad}{}[{at}] = {value}", BUFS[*buf]).unwrap();
            }
            Stmt::ReadView { view, at } => writeln!(out, "{pad}acc += {}[{at}]", VIEWS[*view]).unwrap(),
            Stmt::ReadBuf { buf, at } => writeln!(out, "{pad}acc += {}[{at}]", BUFS[*buf]).unwrap(),
            Stmt::Rebind { view, buf } => {
                writeln!(out, "{pad}{} = {}.asSlice()", VIEWS[*view], BUFS[*buf]).unwrap();
            }
            Stmt::If(then, other) => {
                writeln!(out, "{pad}if acc % 2 == 0 {{").unwrap();
                render(then, indent + 1, loops, out);
                writeln!(out, "{pad}}} else {{").unwrap();
                render(other, indent + 1, loops, out);
                writeln!(out, "{pad}}}").unwrap();
            }
            Stmt::For(body) => {
                *loops += 1;
                writeln!(out, "{pad}for i{loops} in 0i64..2 {{").unwrap();
                render(body, indent + 1, loops, out);
                writeln!(out, "{pad}}}").unwrap();
            }
        }
    }
}

fn program(stmts: &[Stmt]) -> String {
    let mut body = String::new();
    render(stmts, 1, &mut 0, &mut body);
    format!(
        "use std.core.base\nuse std.core.ops\nuse std.core.range\nuse std.core.index\n\n\
         main :: fn() -> i64 {{\n    a: [4]i64 = [1, 2, 3, 4]\n    b: [4]i64 = [5, 6, 7, 8]\n    \
         v := a.asSlice()\n    w := b.asSlice()\n    acc := 0i64\n{body}    return acc\n}}\n"
    )
}

// MARK: The oracle

/// Which buffers each view may look at (a bit per buffer), going forward.
type Points = [u8; 2];
/// Which views may still be read, going backward.
type Live = u8;

fn live_before(stmts: &[Stmt], after: Live) -> Live {
    stmts.iter().rev().fold(after, |live, s| match s {
        Stmt::ReadView { view, .. } => live | (1 << view),
        Stmt::Rebind { view, .. } => live & !(1 << view),
        Stmt::If(then, other) => live_before(then, live) | live_before(other, live),
        Stmt::For(body) => loop_live(body, live),
        Stmt::Write { .. } | Stmt::ReadBuf { .. } => live,
    })
}

/// What is live at the head of a loop that leaves with `exit` live.
fn loop_live(body: &[Stmt], exit: Live) -> Live {
    let mut head = exit;
    loop {
        let next = exit | live_before(body, head);
        if next == head {
            return head;
        }
        head = next;
    }
}

fn points_after(stmts: &[Stmt], mut points: Points) -> Points {
    for s in stmts {
        match s {
            Stmt::Rebind { view, buf } => points[*view] = 1 << buf,
            Stmt::If(then, other) => {
                let (x, y) = (points_after(then, points), points_after(other, points));
                points = [x[0] | y[0], x[1] | y[1]];
            }
            Stmt::For(body) => points = loop_points(body, points),
            _ => {}
        }
    }
    points
}

fn loop_points(body: &[Stmt], entry: Points) -> Points {
    let mut head = entry;
    loop {
        let out = points_after(body, head);
        let next = [head[0] | out[0], head[1] | out[1]];
        if next == head {
            return head;
        }
        head = next;
    }
}

/// Whether some write hits a buffer a view still needs: `points` on the way in, `after` what is read later.
fn breaks(stmts: &[Stmt], mut points: Points, after: Live) -> bool {
    for (i, s) in stmts.iter().enumerate() {
        let live = live_before(&stmts[i + 1..], after);
        let broken = match s {
            Stmt::Write { buf, .. } => (0..2).any(|v| live & (1 << v) != 0 && points[v] & (1 << buf) != 0),
            Stmt::If(then, other) => breaks(then, points, live) || breaks(other, points, live),
            Stmt::For(body) => breaks(body, loop_points(body, points), loop_live(body, live)),
            _ => false,
        };
        if broken {
            return true;
        }
        points = points_after(std::slice::from_ref(s), points);
    }
    false
}

struct State {
    bufs: [[i64; LEN]; 2],
    views: [usize; 2],
    acc: i64,
}

fn interpret(stmts: &[Stmt], st: &mut State) {
    for s in stmts {
        match s {
            Stmt::Write { buf, at, value } => st.bufs[*buf][*at] = *value,
            Stmt::ReadView { view, at } => st.acc += st.bufs[st.views[*view]][*at],
            Stmt::ReadBuf { buf, at } => st.acc += st.bufs[*buf][*at],
            Stmt::Rebind { view, buf } => st.views[*view] = *buf,
            Stmt::If(then, other) => interpret(if st.acc % 2 == 0 { then } else { other }, st),
            Stmt::For(body) => {
                for _ in 0..2 {
                    interpret(body, st);
                }
            }
        }
    }
}

// MARK: The compiler

/// What the compiler made of `src`: the value `main` gave, or the diagnostics that refused it.
fn compile_and_run(src: &str) -> Result<Value, String> {
    let consumer = StringConsumer::new();
    let mut fe = Frontend::new(consumer.clone());
    let std_pkg = fe.add_package("std");
    fe.set_workspace(Workspace::std(std_pkg));
    fe.add_dir(std_pkg, std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/stdlib/std")))
        .expect("std");
    let app = fe.add_package("app");
    let file = fe.add_file(app, "main.dk", src);
    let key = fe.key(UnitId::File(file), FileStage::Imported);
    assert!(matches!(fe.run(&[key]), Outcome::Done));
    let main = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let ent = fe.session.entities.get(e);
            ent.file == file
                && matches!(ent.kind, EntityKind::Function(_))
                && ent.name.is_some_and(|n| fe.session.stores.identifiers().get(n) == "main")
        })
        .expect("main function");
    let lowered = lower(&mut fe, &[main]);
    let diags = consumer.take();
    let lowered = lowered.map_err(|e| format!("{e}\n{diags}"))?;
    if !diags.is_empty() {
        return Err(diags);
    }
    let vm = Vm::new();
    vm.set_leak_report(false);
    vm.add_built(&lowered.built).map_err(|e| e.to_string())?;
    vm.call(&lowered.roots[0].1, &[]).map_err(|e| format!("vm error: {e}"))
}

/// The codes a loan may be refused with: the IR's (`E176`) and the front end's for a view used after a write.
fn is_loan_error(report: &str) -> bool {
    report.contains("E176") || report.contains("E324")
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Disagreement {
    /// A broken program was accepted.
    Unsound,
    /// A sound program was refused with a loan error.
    Refused,
    /// Anything else: another diagnostic, a wrong value.
    Other,
}

fn check(stmts: &[Stmt]) -> Result<(), (Disagreement, String)> {
    let broken = breaks(stmts, [1, 2], 0);
    match (broken, compile_and_run(&program(stmts))) {
        (true, Err(e)) if is_loan_error(&e) => Ok(()),
        (true, Err(e)) => Err((Disagreement::Other, format!("broken program refused for another reason:\n{e}"))),
        (true, Ok(v)) => Err((Disagreement::Unsound, format!("a write under a live view was accepted (gave {v:?})"))),
        (false, Err(e)) if is_loan_error(&e) => Err((Disagreement::Refused, format!("sound program refused:\n{e}"))),
        (false, Err(e)) => Err((Disagreement::Other, format!("sound program failed:\n{e}"))),
        (false, Ok(v)) => {
            let mut st = State { bufs: [[1, 2, 3, 4], [5, 6, 7, 8]], views: [0, 1], acc: 0 };
            interpret(stmts, &mut st);
            if v == Value::Int(st.acc.into()) {
                Ok(())
            } else {
                Err((Disagreement::Other, format!("gave {v:?}, expected {}", st.acc)))
            }
        }
    }
}

/// Every program one step smaller: a statement gone, or an `if` or `for` replaced by what it holds.
fn smaller(stmts: &[Stmt]) -> Vec<Vec<Stmt>> {
    let mut out = Vec::new();
    for i in 0..stmts.len() {
        let with = |new: Vec<Stmt>| {
            let mut s = stmts.to_vec();
            s.splice(i..=i, new);
            s
        };
        out.push(with(Vec::new()));
        match &stmts[i] {
            Stmt::If(then, other) => {
                out.push(with(then.clone()));
                out.push(with(other.clone()));
                out.extend(smaller(then).into_iter().map(|t| with(vec![Stmt::If(t, other.clone())])));
                out.extend(smaller(other).into_iter().map(|o| with(vec![Stmt::If(then.clone(), o)])));
            }
            Stmt::For(body) => {
                out.push(with(body.clone()));
                out.extend(smaller(body).into_iter().map(|b| with(vec![Stmt::For(b)])));
            }
            _ => {}
        }
    }
    out
}

/// The smallest program found that still disagrees in the same way.
fn shrink(mut stmts: Vec<Stmt>, kind: Disagreement) -> Vec<Stmt> {
    while let Some(next) = smaller(&stmts).into_iter().find(|s| matches!(check(s), Err((k, _)) if k == kind)) {
        stmts = next;
    }
    stmts
}

/// `refusals`: whether a sound program refused fails the run. The long run only reports them: see
/// [`known_gap_a_view_rebound_in_a_loop`].
fn fuzz(first: u64, count: u64, refusals: bool) {
    let (mut broken, mut failures) = (0, Vec::new());
    for seed in first..first + count {
        let stmts = block(&mut Rng::new(seed), 0);
        broken += u64::from(breaks(&stmts, [1, 2], 0));
        if let Err((kind, _)) = check(&stmts) {
            failures.push((seed, kind, stmts));
        }
    }
    let of = |k| failures.iter().filter(|f| f.1 == k).count();
    println!(
        "{count} programs, {broken} breaking a loan; accepted but unsound: {}, refused but sound: {}, other: {}",
        of(Disagreement::Unsound),
        of(Disagreement::Refused),
        of(Disagreement::Other)
    );
    assert!(
        broken > 0 && broken < count,
        "the generator makes both kinds: {broken} of {count} break a loan"
    );
    // the worst kind first, shrunk
    let worst = [Disagreement::Unsound, Disagreement::Other, Disagreement::Refused]
        .into_iter()
        .filter(|&k| refusals || k != Disagreement::Refused)
        .find_map(|k| failures.iter().find(|f| f.1 == k));
    if let Some((seed, kind, stmts)) = worst {
        let small = shrink(stmts.clone(), *kind);
        let why = check(&small).expect_err("it still disagrees").1;
        panic!("seed {seed}: {kind:?}: {why}\n--- program ---\n{}", program(&small));
    }
}

fn env(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|s| s.parse().ok()).unwrap_or(default)
}

#[test]
fn fuzz_loans_agree_with_the_checker() {
    fuzz(env("FUZZ_SEED", 1), env("FUZZ_COUNT", 60), true);
}

#[test]
#[ignore]
fn fuzz_loans_long() {
    fuzz(env("FUZZ_SEED", 1000), env("FUZZ_COUNT", 1000), false);
}

/// `w` is never read, so writing `b` is allowed. The loop takes `w`'s old value in as a loop argument, which counts as a
/// use of it, and the program is refused (safely: nothing unsound is accepted).
#[test]
#[ignore = "known: a view rebound in a loop is treated as read on the way in"]
fn known_gap_a_view_rebound_in_a_loop() {
    let stmts = [Stmt::Write { buf: 1, at: 2, value: 1 }, Stmt::For(vec![Stmt::Rebind { view: 1, buf: 0 }])];
    assert!(!breaks(&stmts, [1, 2], 0));
    check(&stmts).unwrap_or_else(|(_, why)| panic!("{why}"));
}

/// `examples/loans` run as written (the refused programs in them are comments).
#[test]
fn the_loan_examples_run() {
    for (name, src) in [
        ("views.dk", include_str!("../../../examples/loans/views.dk")),
        ("containers.dk", include_str!("../../../examples/loans/containers.dk")),
        ("overlap.dk", include_str!("../../../examples/loans/overlap.dk")),
        ("arena.dk", include_str!("../../../examples/loans/arena.dk")),
        ("region.dk", include_str!("../../../examples/loans/region.dk")),
    ] {
        let got = compile_and_run(src);
        assert!(matches!(got, Ok(Value::Int(0))), "{name}: {got:?}");
    }
}
