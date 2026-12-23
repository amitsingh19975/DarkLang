//! Every ```` ```dark ```` sample of the guide does what the page says: it compiles and runs (or is
//! refused, for `dark error`, with its code for `dark error(E1)`, or stops, for `dark panic`; `dark ignore` is a
//! fragment that is only shown), and the ```` ```output ```` block under it
//! is what it really printed.

use std::path::Path;
use std::process::Command;

struct Sample {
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
        if let Some(kind) = info.strip_prefix("dark") {
            let mut kind = kind.trim().to_owned();
            let mut error = None;
            if let Some(code) = kind.strip_prefix("error(").and_then(|k| k.strip_suffix(')')) {
                error = Some(code.to_owned());
                kind = "error".to_owned();
            }
            if kind == "ignore" {
                after_sample = false;
                continue;
            }
            samples.push(Sample { kind, error, code: body, output: String::new() });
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
        _ => stdout
            .lines()
            .filter(|l| !(l.starts_with("main$") || l.starts_with("__start$")))
            .map(|l| format!("{l}\n"))
            .collect(),
    };
    text.trim_end().to_owned()
}

/// The "use of moved value" diagnostic underlines with `^` in one run and `╍` in the next.
fn comparable(text: &str) -> String {
    text.replace('^', "╍")
}

#[test]
fn guide_samples_do_what_the_pages_say() {
    let book = Path::new(env!("CARGO_MANIFEST_DIR")).join("../frontend/src/doc/book");
    let out = Path::new(env!("CARGO_TARGET_TMPDIR")).join("guide_samples");
    let mut failures = Vec::new();
    let mut count = 0;
    for entry in std::fs::read_dir(&book).unwrap() {
        let path = entry.unwrap().path();
        let chapter = path.file_stem().unwrap().to_str().unwrap().to_owned();
        for (i, sample) in samples(&std::fs::read_to_string(&path).unwrap()).iter().enumerate() {
            count += 1;
            let dir = out.join(format!("{chapter}_{i}"));
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("main.dk"), &sample.code).unwrap();
            let mut dark = Command::new(env!("CARGO_BIN_EXE_dark"));
            dark.arg("main.dk").current_dir(&dir);
            if sample.code.contains("\nmain ::") || sample.code.starts_with("main ::") {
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
            if run.status.success() != sample.kind.is_empty()
                || sample.error.as_ref().is_some_and(|code| !stderr.contains(&format!("error[{code}]")))
                || comparable(&got) != comparable(&sample.output) {
                failures.push(format!(
                    "{chapter} sample {i}: {}\n--- the page shows\n{}\n--- it printed\n{got}\n{stderr}",
                    run.status, sample.output
                ));
            }
        }
    }
    assert!(count > 80, "found only {count} samples");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
