//! Every ```` ```dark ```` sample of the guide does what the page says: it compiles and runs (or is
//! refused, for `dark error`, with its code for `dark error(E1)`, or stops, for `dark panic`; `dark ignore` is a
//! fragment that is only shown), and the ```` ```output ```` block under it
//! is what it really printed.
//! A ```` ```dil ```` sample is IR: it runs `@main`, or is only checked without one; `dil pass(P)` shows the
//! program after the passes `P`.

use std::path::Path;
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

struct Sample {
    /// Whether it is IR (a `dil` fence).
    ir: bool,
    /// The passes of a `dil pass(..)` sample.
    passes: Option<String>,
    /// `""`, `"error"` or `"panic"`.
    kind: String,
    /// The diagnostic a refused program must report.
    error: Option<String>,
    code: String,
    output: String,
}

fn samples(markdown: &str) -> Vec<Sample> {
    let mut samples: Vec<Sample> = Vec::new();
    let mut lines = markdown.lines();
    // whether only blank lines have passed since the last sample
    let mut after_sample = false;
    while let Some(line) = lines.next() {
        let Some(info) = line.strip_prefix("```") else {
            after_sample &= line.is_empty();
            continue;
        };
        let body: String = lines.by_ref().take_while(|l| *l != "```").map(|l| format!("{l}\n")).collect();
        let ir = info.strip_prefix("dil");
        if let Some(kind) = ir.or_else(|| info.strip_prefix("dark")) {
            let mut kind = kind.trim().to_owned();
            let mut passes = None;
            if let Some(list) = kind.strip_prefix("pass(").and_then(|k| k.strip_suffix(')')) {
                passes = Some(list.to_owned());
                kind = String::new();
            }
            let mut error = None;
            if let Some(code) = kind.strip_prefix("error(").and_then(|k| k.strip_suffix(')')) {
                error = Some(code.to_owned());
                kind = "error".to_owned();
            }
            if kind == "ignore" {
                after_sample = false;
                continue;
            }
            samples.push(Sample { ir: ir.is_some(), passes, kind, error, code: body, output: String::new() });
            after_sample = true;
            continue;
        }
        if info == "output" && after_sample {
            samples.last_mut().unwrap().output = body.trim_end().to_owned();
        }
        after_sample = false;
    }
    samples
}

/// What the page shows of a run: the diagnostics of a refused program, a panic without its
/// backtrace, or what the program wrote (without the VM's line for the returned value).
fn shown(sample: &Sample, stdout: &str, stderr: &str) -> String {
    let text = match sample.kind.as_str() {
        "error" => stderr.to_owned(),
        "panic" => stderr.split("\nbacktrace").next().unwrap_or_default().to_owned(),
        _ if sample.code.contains("#[test]") => String::new(),
        _ if sample.ir => stdout.to_owned(),
        _ => stdout
            .lines()
            .filter(|l| !(l.starts_with("main$") || l.starts_with("__start$")))
            .map(|l| format!("{l}\n"))
            .collect(),
    };
    text.trim_end().to_owned()
}

/// The "use of moved value" diagnostic underlines with `^` in one run and `╍` in the next. A place in the core library
/// is named without its line: that moves with every edit there.
fn comparable(text: &str) -> String {
    let mut in_core = false;
    let lines = text.lines().map(|line| {
        if let Some((head, place)) = line.split_once("─[") {
            in_core = place.starts_with("core/");
            if in_core {
                return format!("{head}─[{}]", place.split(':').next().unwrap_or_default());
            }
        }
        // the excerpt under it numbers that line
        let excerpt = line.trim_start().trim_start_matches(|c: char| c.is_ascii_digit());
        if in_core && excerpt.len() < line.trim_start().len() && excerpt.starts_with(" |") {
            return excerpt.to_owned();
        }
        line.to_owned()
    });
    lines.collect::<Vec<_>>().join("\n").replace('^', "╍")
}

/// Runs the sample `i` of `chapter` in a folder of its own under `out`, and says how it differs from the page.
fn wrong(out: &Path, chapter: &str, i: usize, sample: &Sample) -> Option<String> {
    let dir = out.join(format!("{chapter}_{i}"));
    std::fs::create_dir_all(&dir).unwrap();
    let file = if sample.ir { "main.dil" } else { "main.dk" };
    std::fs::write(dir.join(file), &sample.code).unwrap();
    let mut dark = Command::new(env!("CARGO_BIN_EXE_dark"));
    dark.current_dir(&dir);
    if sample.ir {
        dark.arg("dil");
    }
    dark.arg(file);
    if let Some(passes) = &sample.passes {
        dark.args(["--pipeline", passes, "--dump-ir"]);
    } else if sample.ir {
        // (the generic form names a function in its properties)
        let main = sample.code.contains("func.func @main(") || sample.code.contains("sym_name = \"main\"");
        if sample.kind != "error" && main {
            dark.args(["--run", "main"]);
        } else {
            dark.arg("--check");
        }
    } else if sample.code.contains("\nmain ::") || sample.code.starts_with("main ::") {
        dark.args(["--run", "main"]);
        if sample.kind.is_empty() {
            dark.arg("--fail-on-leaks");
        }
    } else if sample.code.contains("#[test]") {
        dark.arg("--test");
    }
    let run = dark.output().unwrap();
    let (stdout, stderr) = (String::from_utf8_lossy(&run.stdout), String::from_utf8_lossy(&run.stderr));
    // a refused sample that names its code shows no diagnostic on the page
    let got = match &sample.error {
        Some(code) if stderr.contains(&format!("error[{code}]")) => sample.output.clone(),
        _ => shown(sample, &stdout, &stderr),
    };
    let refused = sample.error.as_ref().is_some_and(|code| !stderr.contains(&format!("error[{code}]")));
    let same = run.status.success() == sample.kind.is_empty() && !refused && comparable(&got) == comparable(&sample.output);
    (!same).then(|| {
        format!("{chapter} sample {i}: {}\n--- the page shows\n{}\n--- it printed\n{got}\n{stderr}", run.status, sample.output)
    })
}

#[test]
fn guide_samples_do_what_the_pages_say() {
    let book = Path::new(env!("CARGO_MANIFEST_DIR")).join("../frontend/src/doc/book");
    let out = Path::new(env!("CARGO_TARGET_TMPDIR")).join("guide_samples");
    let mut all = Vec::new();
    for entry in std::fs::read_dir(&book).unwrap() {
        let path = entry.unwrap().path();
        let chapter = path.file_stem().unwrap().to_str().unwrap().to_owned();
        for (i, sample) in samples(&std::fs::read_to_string(&path).unwrap()).into_iter().enumerate() {
            all.push((chapter.clone(), i, sample));
        }
    }
    assert!(all.len() > 80, "found only {} samples", all.len());
    // each sample is a program of its own: they run side by side
    let next = AtomicUsize::new(0);
    let failures = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(1, |n| n.get()) {
            scope.spawn(|| {
                while let Some((chapter, i, sample)) = all.get(next.fetch_add(1, Ordering::Relaxed)) {
                    if let Some(failure) = wrong(&out, chapter, *i, sample) {
                        failures.lock().unwrap().push(failure);
                    }
                }
            });
        }
    });
    let mut failures = failures.into_inner().unwrap();
    failures.sort();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The examples on the dialects' pages: each, put into what its page's `dil setup` block declares, passes `--check`.
#[test]
fn every_dialect_example_checks() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../frontend/src/doc/dialects");
    let out = std::env::temp_dir().join(format!("dark-dialect-examples-{}.dil", std::process::id()));
    // what may stand at the top of a module, and so is not put inside a function
    const TOP: [&str; 7] = ["func.func", "memref.global", "gen.trait", "type.def", "type.trait", "module", "rewrite."];
    let mut wrong = Vec::new();
    for entry in std::fs::read_dir(dir).expect("the dialect pages") {
        let path = entry.expect("a page").path();
        let md = std::fs::read_to_string(&path).expect("a readable page");
        let block = |text: &str, fence: &str| text.split_once(fence).and_then(|(_, rest)| rest.split_once("```")).map(|(b, _)| b.to_owned());
        let setup = block(&md, "```dil setup\n").unwrap_or_else(|| "func.func @example()\n".to_owned());
        let lines: Vec<&str> = setup.lines().collect();
        let Some((head, declarations)) = lines.split_last() else { continue };
        for section in md.split("\n## ").skip(1) {
            let Some(example) = block(section, "```dil\n") else { continue };
            let whole = TOP.iter().any(|t| example.starts_with(t)) || example.contains("func.func");
            let declarations = declarations.join("\n");
            let text = if whole { format!("{declarations}\n{example}") } else { format!("{declarations}\n{head} {{\n{example}  func.return\n}}\n") };
            std::fs::write(&out, text).expect("a temporary file");
            let run = std::process::Command::new(env!("CARGO_BIN_EXE_dark")).args(["dil", "--check"]).arg(&out).output().expect("run dark");
            if !run.status.success() {
                wrong.push(format!("{}: {}", section.lines().next().unwrap_or_default(), String::from_utf8_lossy(&run.stderr)));
            }
        }
    }
    let _ = std::fs::remove_file(&out);
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
