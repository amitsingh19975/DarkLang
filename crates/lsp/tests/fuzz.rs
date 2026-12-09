//! Mutation fuzzing of the `.dk` language server: real programs are damaged the way typing damages them (deleted and
//! duplicated ranges, dropped or doubled brackets, stray quotes, multi-byte characters, truncation), and every feature
//! is asked its question at random positions, including ones a client could never send (past the end of the file, in
//! the middle of a character). A panic, a hang or a stack overflow is a crash of the editor's server, so none may occur.
//!
//! - `DARK_FUZZ_ITERS` (default 40): mutated inputs per run. `DARK_FUZZ_SEED`: the start seed (runs are deterministic).
//! - `DARK_FUZZ_LIB_DIR`: the stdlib folder to mount instead of the repository's.
//! - Each distinct panic (by source location and feature) is reported once, with its shrunk input saved under
//!   `target/fuzz-crashes/`. The input being analysed is always in `target/fuzz-crashes/last_input.dk`, which is what
//!   to look at after an abort (stack overflow) or the watchdog's hang report.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use dark_lang_lsp::frontend_doc::DkAnalysis;
use dark_lang_lsp::workspace::path_to_uri;
use lsp_types::{FormattingOptions, Position, Range};

/// xorshift64*: small, fast, and the same on every machine.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        if n == 0 { 0 } else { (self.next() % n as u64) as usize }
    }
    fn chance(&mut self, percent: usize) -> bool {
        self.below(100) < percent
    }
}

thread_local! {
    /// `message @ file:line:col` of the last panic on this thread (the hook keeps the output quiet).
    static LAST_PANIC: RefCell<String> = const { RefCell::new(String::new()) };
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().expect("repository root")
}

fn crash_dir() -> PathBuf {
    let dir = repo_root().join("target/fuzz-crashes");
    std::fs::create_dir_all(&dir).expect("crash folder");
    dir
}

/// Real programs to damage: the examples, the LSP fixtures, and a library file (editing the stdlib is its own path).
fn corpus() -> Vec<(PathBuf, String)> {
    let root = repo_root();
    let mut files = Vec::new();
    let mut stack = vec![
        root.join("crates/frontend/examples"),
        root.join("crates/lsp/tests/fixtures"),
        root.join("examples"),
    ];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                if !e.file_name().to_string_lossy().starts_with('.') {
                    stack.push(p);
                }
            } else if p.extension().and_then(|x| x.to_str()) == Some("dk") {
                files.push(p);
            }
        }
    }
    files.push(root.join("crates/frontend/src/stdlib/std/core/char.dk"));
    files.sort();
    files
        .into_iter()
        .filter_map(|p| std::fs::read_to_string(&p).ok().map(|t| (p, t)))
        // foreign imports run clang for every distinct mutated attribute: a different test, and slow
        .filter(|(_, t)| !["@c(", "@cpp(", "@objc(", "@swift(", "@python(", "@rust(", "@py(", "@rs("].iter().any(|k| t.contains(k)))
        .collect()
}

const TOKENS: &[&str] = &[
    "(", ")", "{", "}", "[", "]", ".", "..", "..=", "::", ":", ":=", "=", "=>", "->", ",", ";", "?", "!", "&", "&&", "||", "*", "+", "-",
    "/", "<", ">", "==", "'", "\"", "b'", "b'\\x", "'\\", "\\", "#", "@", "$", "`", "fn", "struct", "enum", "extend", "match", "if", "else",
    "for", "while", "return", "use", "self", "Self", "unsafe", "defer", "where", "trait", "x", "foo", "T", "$T", ".{", "Self.", ".some(",
    "#code {", "#insert(", "f\"{", "}\"", "é", "€", "😀", "\u{0}", "\t", "\r\n", "\n", "    ", "0", "1u8", "1.5", "0xFF", "'a'", "b'a'",
    "/// ", "//! ", "// ", "/*", "*/", "@private(file)", "@inline", "fn.op", "fn.syntax", "(x: i64)", "x := ", "return ", ".to(u8, .try)",
];

fn boundary(text: &str, mut at: usize) -> usize {
    at = at.min(text.len());
    while !text.is_char_boundary(at) {
        at -= 1;
    }
    at
}

fn mutate(rng: &mut Rng, text: &str) -> String {
    let mut s = text.to_owned();
    for _ in 0..1 + rng.below(8) {
        let len = s.len();
        let at = boundary(&s, rng.below(len + 1));
        match rng.below(16) {
            // delete the whole word (a name, a keyword) under the cursor: the construct loses a part
            10 | 11 => {
                let bytes = s.as_bytes();
                let is_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
                let mut a = at;
                while a > 0 && is_word(bytes[a - 1]) {
                    a -= 1;
                }
                let mut b = at;
                while b < bytes.len() && is_word(bytes[b]) {
                    b += 1;
                }
                s.replace_range(boundary(&s, a)..boundary(&s, b), "");
            }
            // cut the file short in the middle of a line and add a half-typed ending
            12 => {
                s.truncate(at);
                s.push_str(TOKENS[rng.below(TOKENS.len())]);
            }
            // break or join lines
            13 => s.insert(at, '\n'),
            14 => {
                let line_end = s[at..].find('\n').map_or(s.len(), |i| at + i);
                if line_end < s.len() {
                    s.remove(line_end);
                }
            }
            // wrap a range in brackets or quotes
            15 => {
                let end = boundary(&s, at + rng.below(30));
                let (open, close) = [("(", ")"), ("{", "}"), ("[", "]"), ("\"", "\""), ("f\"{", "}\"")][rng.below(5)];
                s.insert_str(end, close);
                s.insert_str(at, open);
            }
            // delete a range
            0 | 1 => {
                let end = boundary(&s, at + rng.below(24));
                s.replace_range(at..end, "");
            }
            // duplicate a range
            2 => {
                let end = boundary(&s, at + rng.below(60));
                let piece = s[at..end].to_owned();
                s.insert_str(at, &piece);
            }
            // insert a token (the common case: a half-typed construct)
            3..=5 => s.insert_str(at, TOKENS[rng.below(TOKENS.len())]),
            // replace a range by a token
            6 => {
                let end = boundary(&s, at + rng.below(12));
                s.replace_range(at..end, TOKENS[rng.below(TOKENS.len())]);
            }
            // truncate (the file as it is while typing at the end)
            7 => s.truncate(at),
            // swap two lines
            8 => {
                let mut lines: Vec<&str> = s.split('\n').collect();
                if lines.len() > 2 {
                    let (a, b) = (rng.below(lines.len()), rng.below(lines.len()));
                    lines.swap(a, b);
                    s = lines.join("\n");
                }
            }
            // drop every closing bracket of one kind
            _ => {
                let c = [')', '}', ']'][rng.below(3)];
                s = s.chars().filter(|&x| x != c || rng.chance(70)).collect();
            }
        }
    }
    s
}

/// A position a client may send: usually valid, sometimes not (past the end, in the middle of a character).
fn position(rng: &mut Rng, a: &DkAnalysis, src: &str) -> Position {
    match rng.below(8) {
        0 => Position::new(rng.below(src.lines().count() + 4) as u32, rng.below(300) as u32),
        1 => Position::new(u32::MAX, u32::MAX),
        2 => {
            // an odd column on a line with multi-byte characters: half a surrogate pair
            let line = rng.below(src.lines().count().max(1)) as u32;
            Position::new(line, 1 + 2 * rng.below(40) as u32)
        }
        _ => a.line_index.position(src, boundary(src, rng.below(src.len() + 1))),
    }
}

/// Every feature, asked at `pos` / over `range`: `(name, call)`.
#[allow(clippy::type_complexity)]
fn features<'a>(a: &'a DkAnalysis, rng: &mut Rng, pos: Position, range: Range) -> Vec<(&'static str, Box<dyn Fn() + 'a>)> {
    let rename_to = ["", "x y", "é", "fn", "123", "a.b", "_"][rng.below(7)];
    let mut v: Vec<(&'static str, Box<dyn Fn() + 'a>)> = vec![
        ("hover", Box::new(move || drop(a.hover(pos)))),
        ("completion", Box::new(move || drop(a.completion(pos)))),
        ("completion_snippets", Box::new(move || drop(a.completion_with_options(pos, true)))),
        ("resolve_completion", Box::new(move || {
            if let Some(i) = a.completion(pos).into_iter().next() {
                drop(a.resolve_completion(i));
            }
        })),
        ("signature_help", Box::new(move || drop(a.signature_help(pos)))),
        ("goto_definition", Box::new(move || drop(a.goto_definition(pos)))),
        ("goto_type_definition", Box::new(move || drop(a.goto_type_definition(pos)))),
        ("references", Box::new(move || drop(a.references(pos, true)))),
        ("references_no_decl", Box::new(move || drop(a.references(pos, false)))),
        ("document_highlight", Box::new(move || drop(a.document_highlight(pos)))),
        ("prepare_rename", Box::new(move || drop(a.prepare_rename(pos)))),
        ("rename", Box::new(move || drop(a.rename(pos, rename_to)))),
        ("rename_key", Box::new(move || {
            if let Some(k) = a.rename_key_at(pos) {
                drop(a.rename_edits_by_key(&k, rename_to));
            }
        })),
        ("implementations", Box::new(move || drop(a.implementations(pos)))),
        ("selection_range", Box::new(move || drop(a.selection_range(pos)))),
        ("call_hierarchy", Box::new(move || {
            if let Some(items) = a.prepare_call_hierarchy(pos) {
                for item in items {
                    drop(a.outgoing_calls_at(item.selection_range.start, &a.uri));
                    if let Some((origin, key)) = dark_lang_lsp::frontend_calls::key_from_item(&item) {
                        drop(a.incoming_calls_in_file(&key, &origin));
                    }
                }
            }
        })),
        ("code_actions", Box::new(move || drop(a.code_actions(range)))),
        ("inlay_hints", Box::new(move || drop(a.inlay_hints(range)))),
        ("code_lenses", Box::new(move || {
            for lens in a.code_lenses() {
                if let Some((kind, p)) = DkAnalysis::lens_position(&lens) {
                    drop(a.finish_lens(lens, &kind, 1, p));
                }
            }
        })),
        ("document_symbols", Box::new(move || drop(a.document_symbols()))),
        ("folding_ranges", Box::new(move || drop(a.folding_ranges()))),
        ("semantic_tokens", Box::new(move || drop(a.semantic_tokens()))),
        ("format", Box::new(move || {
            drop(a.format(&FormattingOptions { tab_size: 4, insert_spaces: true, ..Default::default() }))
        })),
    ];
    // a random subset keeps an iteration fast; the order varies
    for i in (1..v.len()).rev() {
        v.swap(i, rng.below(i + 1));
    }
    v.truncate(14);
    v
}

/// Progress the hang watchdog watches.
static ITERATION: AtomicU64 = AtomicU64::new(0);

/// Panics seen by the hook: the server catches a panic in an analysis itself, so the fuzzer counts them to know.
static PANICS: AtomicU64 = AtomicU64::new(0);

/// Analyses `text`; a panic (caught by the server's own safety net or not) is `Err`.
fn analyze_checked(path: &Path, text: &str, lib: Option<&Path>) -> Result<DkAnalysis, ()> {
    let before = PANICS.load(Ordering::SeqCst);
    let uri = path_to_uri(path).expect("a file uri");
    let a = catch_unwind(AssertUnwindSafe(|| DkAnalysis::analyze_with_options(uri, text, lib, &Default::default())));
    match a {
        Ok(a) if PANICS.load(Ordering::SeqCst) == before => Ok(a),
        _ => Err(()),
    }
}

fn analyze(path: &Path, text: &str, lib: Option<&Path>) -> DkAnalysis {
    analyze_checked(path, text, lib).unwrap_or_else(|()| panic!("analysis panicked"))
}

/// What happens to `text` when `feature` is asked at byte `offset` (`None` = the analysis itself): the panic's location.
fn replay(path: &Path, text: &str, feature: &str, offset: usize, lib: Option<&Path>) -> Option<String> {
    let result = catch_unwind(AssertUnwindSafe(|| {
        let a = analyze(path, text, lib);
        if feature == "analyze" {
            return;
        }
        let at = boundary(text, offset);
        let pos = a.line_index.position(text, at);
        let range = Range::new(a.line_index.position(text, at.saturating_sub(8)), pos);
        let mut rng = Rng(7);
        for (name, call) in features(&a, &mut rng, pos, range) {
            if name == feature {
                call();
            }
        }
        // the features list is a random subset: ask the named one directly as well
        let mut rng = Rng(1);
        for _ in 0..40 {
            for (name, call) in features(&a, &mut rng, pos, range) {
                if name == feature {
                    call();
                }
            }
        }
    }));
    result.err().map(|_| LAST_PANIC.with(|p| p.borrow().clone()))
}

/// Shrinks `text` while `feature` keeps panicking at the same place: whole lines first, then ever smaller pieces.
fn shrink(path: &Path, text: &str, feature: &str, offset: usize, lib: Option<&Path>, place: &str) -> String {
    let still = |t: &str| replay(path, t, feature, offset.min(t.len()), lib).as_deref() == Some(place);
    let mut cur = text.to_owned();
    let deadline = Instant::now() + Duration::from_secs(40);
    let mut chunk = cur.len() / 2;
    while chunk >= 1 && Instant::now() < deadline {
        let mut at = 0;
        let mut progressed = false;
        while at < cur.len() && Instant::now() < deadline {
            let end = boundary(&cur, at + chunk);
            let start = boundary(&cur, at);
            if end > start {
                let mut cand = cur.clone();
                cand.replace_range(start..end, "");
                if still(&cand) {
                    cur = cand;
                    progressed = true;
                    continue;
                }
            }
            at = end.max(at + 1);
        }
        if !progressed {
            chunk /= 2;
        }
    }
    cur
}

/// Runs `f` on a thread with the stack the server gives its analysis threads (the test harness's 2 MB is less).
fn on_server_stack(f: impl FnOnce() + Send + 'static) {
    let h = std::thread::Builder::new().stack_size(64 << 20).spawn(f).expect("a thread");
    if let Err(e) = h.join() {
        std::panic::resume_unwind(e);
    }
}

#[test]
fn the_server_never_panics_hangs_or_overflows_on_damaged_programs() {
    on_server_stack(fuzz_damaged_programs);
}

fn fuzz_damaged_programs() {
    let iters: usize = std::env::var("DARK_FUZZ_ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(40);
    let seed: u64 = std::env::var("DARK_FUZZ_SEED").ok().and_then(|v| v.parse().ok()).unwrap_or(0xDA12_C0DE);
    let lib = std::env::var("DARK_FUZZ_LIB_DIR").ok().map(PathBuf::from);
    let lib = lib.as_deref();

    // keep panics quiet and remember where they were
    std::panic::set_hook(Box::new(|info| {
        PANICS.fetch_add(1, Ordering::SeqCst);
        let loc = info.location().map_or_else(String::new, |l| format!("{}:{}:{}", l.file(), l.line(), l.column()));
        let msg = info.payload().downcast_ref::<&str>().map(|s| (*s).to_owned())
            .or_else(|| info.payload().downcast_ref::<String>().cloned())
            .unwrap_or_default();
        LAST_PANIC.with(|p| *p.borrow_mut() = format!("{} @ {loc}", msg.lines().next().unwrap_or("")));
    }));

    // a hang aborts the run with the input that caused it (a stack overflow aborts by itself)
    std::thread::spawn(|| {
        let (mut last, mut since) = (u64::MAX, Instant::now());
        loop {
            std::thread::sleep(Duration::from_millis(500));
            let now = ITERATION.load(Ordering::Relaxed);
            if now != last {
                (last, since) = (now, Instant::now());
            } else if since.elapsed() > Duration::from_secs(60) {
                eprintln!("FUZZ HANG: iteration {now} ran over 60s; the input is in target/fuzz-crashes/last_input.dk");
                std::process::abort();
            }
        }
    });

    let corpus = corpus();
    assert!(!corpus.is_empty(), "no corpus");
    let mut rng = Rng(seed);
    // distinct crash -> (path, input, feature, byte offset)
    let mut crashes: BTreeMap<String, (PathBuf, String, &'static str, usize)> = BTreeMap::new();
    let last_input = crash_dir().join("last_input.dk");

    for it in 0..iters {
        ITERATION.store(it as u64 + 1, Ordering::Relaxed);
        let (path, original) = &corpus[rng.below(corpus.len())];
        let text = if rng.chance(8) { original.clone() } else { mutate(&mut rng, original) };
        std::fs::write(&last_input, &text).ok();
        let analysis = analyze_checked(path, &text, lib);
        let a = match analysis {
            Ok(a) => a,
            Err(_) => {
                let place = LAST_PANIC.with(|p| p.borrow().clone());
                crashes.entry(format!("analyze: {place}")).or_insert((path.clone(), text.clone(), "analyze", 0));
                continue;
            }
        };
        for _ in 0..3 {
            let pos = position(&mut rng, &a, &text);
            let at = a.line_index.offset(&text, pos);
            let start = position(&mut rng, &a, &text);
            let range = if rng.chance(50) { Range::new(pos, pos) } else { Range::new(start.min_by_order(pos), start.max_by_order(pos)) };
            for (name, call) in features(&a, &mut rng, pos, range) {
                // an abort (stack overflow) leaves this behind: the feature and where it was asked
                std::fs::write(crash_dir().join("last_call.txt"), format!("{name} at {pos:?} range {range:?}")).ok();
                if catch_unwind(AssertUnwindSafe(call)).is_err() {
                    let place = LAST_PANIC.with(|p| p.borrow().clone());
                    crashes.entry(format!("{name}: {place}")).or_insert((path.clone(), text.clone(), name, at));
                }
            }
        }
    }

    if crashes.is_empty() {
        return;
    }
    let mut report = format!("{} distinct crash(es) in {iters} inputs (seed {seed}):\n", crashes.len());
    for (i, (key, (path, text, feature, at))) in crashes.iter().enumerate() {
        let place = key.split_once(": ").map_or(key.as_str(), |(_, p)| p);
        let small = shrink(path, text, feature, *at, lib, place);
        let file = crash_dir().join(format!("crash_{i:02}_{feature}.dk"));
        std::fs::write(&file, &small).ok();
        report.push_str(&format!(
            "\n[{i}] {key}\n    file {}\n    input shrunk {} -> {} bytes, saved to {}\n    {:?}\n",
            path.file_name().unwrap_or_default().to_string_lossy(),
            text.len(),
            small.len(),
            file.display(),
            small.chars().take(160).collect::<String>()
        ));
    }
    // the quiet hook was ours: put the default back so the report prints
    drop(std::panic::take_hook());
    panic!("{report}");
}

/// Ordering of positions, so a random range is always start <= end.
trait PositionOrder {
    fn min_by_order(self, other: Self) -> Self;
    fn max_by_order(self, other: Self) -> Self;
}
impl PositionOrder for Position {
    fn min_by_order(self, other: Self) -> Self {
        if (self.line, self.character) <= (other.line, other.character) { self } else { other }
    }
    fn max_by_order(self, other: Self) -> Self {
        if (self.line, self.character) <= (other.line, other.character) { other } else { self }
    }
}

/// Inputs the fuzzer once crashed the front end with, shrunk: each must now analyse and answer every feature.
#[test]
fn programs_that_once_crashed_the_front_end_are_analysed() {
    on_server_stack(crashed_programs);
}

fn crashed_programs() {
    const CASES: &[&str] = &[
        // `..` with no operand folded as a prefix operator with a child
        "t:..",
        // an index whose bracket was never closed folded with no index expression
        "io::use std.io\nl:fn()->Result(4,io.IoError[)",
        // a format string where a method name belongs read as an identifier
        "IoErr::=\ncase1ChainedResult::fn(l)->Result(2,IoErr){{{}}\nmatch case1ChainedResult(true){.err(e)e.f\"{}\"}}",
    ];
    let lib = std::env::var("DARK_FUZZ_LIB_DIR").ok().map(PathBuf::from);
    for (i, text) in CASES.iter().enumerate() {
        let path = repo_root().join(format!("crates/lsp/tests/fixtures/_crash_{i}.dk"));
        for feature in ["analyze", "hover", "completion", "code_actions"] {
            // the analysis does not depend on the position: once; the features at every few bytes
            let step = if feature == "analyze" { text.len() + 1 } else { 4 };
            for at in (0..=text.len()).step_by(step) {
                if !text.is_char_boundary(at) {
                    continue;
                }
                ITERATION.fetch_add(1, Ordering::Relaxed); // the hang watchdog counts progress
                let place = replay(&path, text, feature, at, lib.as_deref());
                assert_eq!(place, None, "case {i} ({text:?}), {feature} at {at}");
            }
        }
    }
}
