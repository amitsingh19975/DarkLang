//! What `dark doc` does on the host side: the standard library's site when there is no project to
//! document, and opening the site it wrote in the browser.

use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};

use dark_lang_diagnostics::consumer::{ColorChoice, ErrorTrackingConsumer, StreamConsumer};
use dark_lang_frontend::doc::{DocFormat, write_docs};
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::{FileStage, UnitId};
use dark_lang_frontend::workspace::{BuildConfig, Workspace};

/// The front page of the first HTML site this run wrote.
static SITE: Mutex<Option<PathBuf>> = Mutex::new(None);

/// Remembers that an HTML site was written into `dir`, for [`open_written`].
pub(crate) fn site_written(dir: &Path) {
    let mut site = SITE.lock().unwrap_or_else(|e| e.into_inner());
    site.get_or_insert_with(|| dir.join("index.html"));
}

/// Opens the site [`site_written`] recorded, if there is one.
pub(crate) fn open_written() {
    let site = SITE.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(page) = site {
        open_in_browser(&page);
    }
}

/// Opens `page` with the system's browser. Nothing happens when nobody is watching: output that is
/// not a terminal (a script, a test) or a CI run.
pub fn open_in_browser(page: &Path) {
    if !std::io::stdout().is_terminal() || std::env::var_os("CI").is_some() {
        return;
    }
    let mut command = if cfg!(target_os = "macos") {
        Command::new("open")
    } else if cfg!(windows) {
        let mut command = Command::new("cmd");
        command.args(["/C", "start", ""]);
        command
    } else {
        Command::new("xdg-open")
    };
    println!("opening {}", page.display());
    let status = command.arg(page).stdout(Stdio::null()).stderr(Stdio::null()).status();
    if !status.is_ok_and(|s| s.success()) {
        eprintln!("warning: can't open a browser; open {} yourself", page.display());
    }
}

/// The words of `dark doc` that matter when documenting the standard library.
pub(crate) struct DocWords {
    /// `--std`: the standard library even inside a project.
    pub(crate) std: bool,
    /// A target, a `.dk` file, or a flag only the build program understands.
    pub(crate) other: bool,
    pub(crate) out: Option<String>,
    pub(crate) format: DocFormat,
}

impl DocWords {
    pub(crate) fn parse(words: &[String]) -> Result<Self, String> {
        let mut parsed = DocWords { std: false, other: false, out: None, format: DocFormat::Html };
        let mut words = words.iter();
        while let Some(word) = words.next() {
            let (flag, inline) = match word.split_once('=') {
                Some((flag, value)) => (flag, Some(value.to_owned())),
                None => (word.as_str(), None),
            };
            let mut value = || {
                inline.clone().or_else(|| words.next().cloned()).ok_or_else(|| format!("`{flag}` takes a value"))
            };
            match flag {
                "--std" => parsed.std = true,
                "--doc-out" => parsed.out = Some(value()?),
                "--doc-format" => {
                    parsed.format = match value()?.as_str() {
                        "html" => DocFormat::Html,
                        "md" | "markdown" => DocFormat::Markdown,
                        "json" => DocFormat::Json,
                        other => return Err(format!("unknown `--doc-format` `{other}` (html, md or json)")),
                    }
                }
                _ => parsed.other = true,
            }
        }
        Ok(parsed)
    }
}

/// Whether `root` holds something `dark doc` can document.
pub(crate) fn has_project(root: &Path) -> bool {
    ["build.dk", "pkg.dk", "main.dk", "src/main.dk", "src/lib.dk"].iter().any(|f| root.join(f).is_file())
}

fn default_std_dir() -> PathBuf {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map_or_else(std::env::temp_dir, PathBuf::from)
        .join(".dark")
        .join("doc")
        .join("std")
}

/// Documents the standard library in `lib_dir` into `out` (`~/.dark/doc/std` without one).
pub(crate) fn std_docs(lib_dir: &str, out: Option<&str>, format: DocFormat) -> Result<i32, String> {
    let out = out.map_or_else(default_std_dir, PathBuf::from);
    let consumer = Arc::new(ErrorTrackingConsumer::new(StreamConsumer::stderr(ColorChoice::Auto)));
    let mut fe = Frontend::new(consumer.clone());
    fe.set_build_config(BuildConfig::host());
    let std = fe.add_package("std");
    let files = fe
        .add_dir(std, &Path::new(lib_dir).join("std"))
        .map_err(|e| format!("can't read the library `std` in {lib_dir}: {e}"))?;
    fe.set_workspace(Workspace::std(std));
    let keys: Vec<_> = files.iter().map(|&f| fe.key(UnitId::File(f), FileStage::Imported)).collect();
    if let Outcome::Stuck(report) = fe.run(&keys) {
        return Err(format!("the build is stuck: {report:?}"));
    }
    let written = write_docs(&fe.session, &files, &out, format)
        .map_err(|e| format!("failed to write docs to {}: {e}", out.display()))?;
    println!("wrote {} doc file(s) to {}", written.len(), out.display());
    if format == DocFormat::Html {
        site_written(&out);
    }
    Ok(if consumer.seen_error() { 1 } else { 0 })
}
