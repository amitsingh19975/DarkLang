//! `dark build` and `dark run` (frontend-syntax.md section 15), in their first form.
//!
//! The build is a Dark program: `default/build.dk`, which ships with the toolchain and holds the command line, the
//! default `build` and the making and running. A project's `build.dk` declares its own `build`, which is then run
//! between that file's `start` and `finish`. What they call on `dark` to do are the functions [`host`] registers in the
//! VM it runs on. A `build.dk` with a `main` of its own is run as it is.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};

use dark_lang_dil::vm::{Value, Vm};

mod cache;
mod clib;
mod compile;
mod test_worker;
pub use test_worker::{TEST_WORKER_ARG, run_test_worker};
mod docs;
mod git;
mod inspect;
mod pkg;
mod scaffold;
mod semver;

pub use inspect::{ResolvedDepSnapshot, WorkspaceSnapshot, inspect_workspace_for_file};
pub use docs::open_in_browser;
pub use scaffold::{cmd_add, cmd_init, cmd_new, cmd_publish};

/// Runs `dark build` or `dark run` with `words` after it, in the current folder; the exit status. `lib_dir` is the
/// standard library's folder unless `--lib-dir` or `DARK_LIB_DIR` names another. Every other word is the build
/// program's to read.
pub fn project(command: &str, words: &[String], lib_dir: &str) -> Result<i32, String> {
    let mut lib_dir = std::env::var("DARK_LIB_DIR").unwrap_or_else(|_| lib_dir.to_owned());
    let mut no_cache = false;
    let mut open = true;
    let mut rest = Vec::new();
    let mut words = words.iter();
    while let Some(word) = words.next() {
        match word.as_str() {
            // driver-level options consumed before forwarding to build.dk
            "--lib-dir" => lib_dir = words.next().ok_or("`--lib-dir` takes a folder")?.clone(),
            "--no-cache" => no_cache = true,
            // (a build taken from the cache proves nothing, and would have nothing to report)
            "--verify-report" => {
                no_cache = true;
                dark_lang_frontend::workspace::enable_verify_report();
            }
            "--check-elim" | "--check-elim=trap" => {
                dark_lang_frontend::workspace::enable_check_elim(word.ends_with("trap"));
            }
            "--no-open" if command == "doc" => open = false,
            "--timing" => dark_lang_frontend::profile::enable(),
            "--" => {
                rest.push(word.clone());
                rest.extend(words.cloned());
                break;
            }
            _ => rest.push(word.clone()),
        }
    }
    cache::set_disabled(no_cache);
    let mut root = std::env::current_dir().map_err(|e| format!("can't read the current folder: {e}"))?;
    // If the first positional argument before `--` is an existing directory, run the command in that project folder
    // (except for `fmt`, where positional arguments are targets, and `test` on a stdlib path, which is passed to `build.dk`).
    if command != "fmt" {
        // the value of a `doc` option is not the project folder (`--doc-out docs`)
        let option_value = |i: usize| {
            command == "doc" && i > 0 && matches!(rest[i - 1].as_str(), "--doc-out" | "--doc-format" | "--doctest-filter")
        };
        let positional = rest
            .iter()
            .take_while(|w| w.as_str() != "--")
            .enumerate()
            .position(|(i, w)| !w.starts_with('-') && !option_value(i));
        if let Some(pos) = positional {
            let candidate = root.join(&rest[pos]);
            let is_stdlib_test = command == "test" && find_stdlib_root(&candidate).is_some();
            if candidate.is_dir() && !is_stdlib_test {
                root = candidate.canonicalize().unwrap_or(candidate);
                rest.remove(pos);
            }
        }
    }
    // Fast path for `dark fmt` when no custom project `build.dk` exists: format directly in-process
    // without creating `build/.runner/` or booting the DIL VM (~5ms vs ~1.4s warm / ~12s cold).
    if command == "fmt" && !has_custom_build_script(&root) {
        let code = dark_lang_frontend::profile::span("driver.fmt", || run_default_fmt(&root, &rest));
        dark_lang_frontend::profile::finish();
        return code;
    }
    // With nothing to document here (or with `--std`), `dark doc` is the standard library's site.
    if command == "doc" && !rest.iter().any(|w| w == "-h" || w == "--help") {
        let words = docs::DocWords::parse(&rest)?;
        if words.std || (!words.other && !docs::has_project(&root)) {
            let code = docs::std_docs(&lib_dir, words.out.as_deref(), words.format)?;
            if open {
                docs::open_written();
            }
            dark_lang_frontend::profile::finish();
            return Ok(code);
        }
    }
    let program = dark_lang_frontend::profile::span("driver.prepare", || prepare(&root))?;
    let target = dark_lang_features::target::TargetSpec::host(false).triple.llvm_string();
    let folder = root.file_name().and_then(|n| n.to_str()).unwrap_or("app");
    let mut argv = vec![command.to_owned(), folder.to_owned(), target];
    argv.extend(rest);

    let show_status = std::io::IsTerminal::is_terminal(&std::io::stderr());
    if show_status {
        let _ = write!(std::io::stderr(), "\r\x1b[2m  loading build ({command})...\x1b[0m");
        let _ = std::io::stderr().flush();
    }
    let code = compile::run_build_program_in_process(&program, &root, &lib_dir, &argv)?;
    if show_status {
        let _ = write!(std::io::stderr(), "\r\x1b[2K");
        let _ = std::io::stderr().flush();
    }
    if command == "doc" && open && code == 0 {
        docs::open_written();
    }
    dark_lang_frontend::profile::finish();
    Ok(code)
}

/// What `dark` adds after a `build.dk` that declares only `build`.
const MAIN: &str = r#"
__dark_build :: use std.build
__dark_main :: fn(args: []str) -> i32 = __dark_build.run(args, build)
"#;

/// The build program as it is run.
struct Program {
    file: PathBuf,
    /// The function to run.
    entry: &'static str,
}

fn is_build_script_text(text: &str) -> bool {
    text.lines().any(|l| {
        l.strip_prefix("main").is_some_and(|r| r.trim_start().starts_with("::"))
            || l.strip_prefix("build").is_some_and(|r| r.trim_start().starts_with("::"))
    })
}

/// If `path` is the stdlib root (`.../stdlib` or `.../stdlib/std`) or any file/directory inside it,
/// returns the `.../std` directory containing `core/base.dk`.
fn find_stdlib_root(path: &Path) -> Option<PathBuf> {
    let canon = path.canonicalize().ok()?;
    if canon.join("std/core/base.dk").is_file() {
        return Some(canon.join("std"));
    }
    if canon.join("core/base.dk").is_file() {
        return Some(canon);
    }
    let mut cur = if canon.is_file() { canon.parent()?.to_path_buf() } else { canon };
    loop {
        if cur.join("core/base.dk").is_file() {
            return Some(cur);
        }
        if !cur.pop() {
            return None;
        }
    }
}

fn has_custom_build_script(root: &Path) -> bool {
    let own = root.join("build.dk");
    own.is_file() && std::fs::read_to_string(&own).is_ok_and(|t| is_build_script_text(&t))
}

fn run_default_fmt(base: &Path, args: &[String]) -> Result<i32, String> {
    let mut opts = dark_lang_frontend::fmt::FormatOptions::for_path(base);
    let mut check = false;
    let mut show_diff = false;
    let mut to_stdout = false;
    let mut paths: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-h" | "--help" => {
                println!(
                    "Usage: dark fmt [OPTIONS] [FILES]...\n\n\
                     Format Dark source files\n\n\
                     Options:\n\
                       --check            Check formatting without writing files\n\
                       --diff             Print unified diffs for files that would change\n\
                       --stdout           Print formatted source to stdout\n\
                       --indent <N>       Spaces per indentation level (default: 4)\n\
                       --max-width <N>    Target maximum line width in columns (default: 100)\n\
                       --max-cols <N>     Alias for --max-width\n\
                       --tabs             Indent with tabs instead of spaces\n\
                       -h, --help         Print help"
                );
                return Ok(0);
            }
            "--check" => check = true,
            "--diff" => show_diff = true,
            "--stdout" => to_stdout = true,
            "--tabs" => opts.use_tabs = true,
            "--indent" => {
                i += 1;
                let v = args.get(i).ok_or("`--indent` requires a number")?;
                opts.indent = v.parse::<usize>().map_err(|_| format!("invalid `--indent`: {v}"))?.max(1);
            }
            "--max-width" | "--max-cols" => {
                i += 1;
                let v = args.get(i).ok_or_else(|| format!("`{arg}` requires a number"))?;
                opts.max_width = v.parse::<usize>().map_err(|_| format!("invalid `{arg}`: {v}"))?.max(20);
            }
            "--" => {
                paths.extend(args[i + 1..].iter().cloned());
                break;
            }
            s if s.starts_with("--indent=") => {
                let v = &s["--indent=".len()..];
                opts.indent = v.parse::<usize>().map_err(|_| format!("invalid `--indent`: {v}"))?.max(1);
            }
            s if s.starts_with("--max-width=") => {
                let v = &s["--max-width=".len()..];
                opts.max_width = v.parse::<usize>().map_err(|_| format!("invalid `--max-width`: {v}"))?.max(20);
            }
            s if s.starts_with("--max-cols=") => {
                let v = &s["--max-cols=".len()..];
                opts.max_width = v.parse::<usize>().map_err(|_| format!("invalid `--max-cols`: {v}"))?.max(20);
            }
            s if s.starts_with('-') => {
                return Err(format!("unknown option `{s}` for `dark fmt`"));
            }
            _ => paths.push(arg.to_owned()),
        }
        i += 1;
    }

    run_fmt_files(base, &paths, &opts, check, show_diff, to_stdout)
}

fn run_fmt_files(
    base_fmt: &Path,
    paths: &[String],
    opts: &dark_lang_frontend::fmt::FormatOptions,
    check: bool,
    show_diff: bool,
    to_stdout: bool,
) -> Result<i32, String> {
    let mut targets: Vec<PathBuf> = Vec::new();
    fn collect_dk(dir: &Path, root: &Path, out: &mut Vec<PathBuf>) {
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        entries.sort();
        for p in entries {
            let Some(name) = p.file_name().and_then(|n| n.to_str()) else { continue };
            if name.starts_with('.') {
                continue;
            }
            if p.is_dir() {
                let is_build_output = name == "build"
                    && (p == root.join("build")
                        || p.join(".runner").exists()
                        || p.join(".cache").exists());
                if !is_build_output && !matches!(name, "target" | "deps") {
                    collect_dk(&p, root, out);
                }
            } else if name.ends_with(".dk") {
                out.push(p);
            }
        }
    }

    if paths.is_empty() {
        collect_dk(base_fmt, base_fmt, &mut targets);
    } else {
        for rel in paths {
            let p = if Path::new(rel).is_absolute() {
                PathBuf::from(rel)
            } else {
                base_fmt.join(rel)
            };
            if p.is_dir() {
                collect_dk(&p, base_fmt, &mut targets);
            } else if p.is_file() {
                targets.push(p);
            } else {
                eprintln!("error: `{rel}` not found");
                return Ok(1);
            }
        }
    }

    let mut needs_fmt = false;
    let mut changed_count = 0usize;
    for path in &targets {
        let src = std::fs::read_to_string(path)
            .map_err(|e| format!("can't read {}: {e}", path.display()))?;
        let formatted = dark_lang_frontend::fmt::format_source(&src, opts);
        let display = path
            .strip_prefix(base_fmt)
            .unwrap_or(path)
            .to_string_lossy();
        if to_stdout {
            print!("{formatted}");
            continue;
        }
        if formatted != src {
            needs_fmt = true;
            changed_count += 1;
            if show_diff {
                print!("{}", dark_lang_frontend::fmt::unified_diff(&display, &src, &formatted));
            }
            if check {
                println!("would reformat {display}");
            } else {
                std::fs::write(path, &formatted)
                    .map_err(|e| format!("can't write {}: {e}", path.display()))?;
                println!("formatted {display}");
            }
        }
    }
    if check && needs_fmt {
        return Ok(1);
    }
    if !to_stdout && !check && changed_count == 0 {
        println!("all {} file(s) already formatted", targets.len());
    }
    Ok(0)
}

/// Lays the build program out under `build/.runner`: the project's `build.dk` (or the toolchain's
/// default `build.dk`), appending `__dark_main` when it declares `build` without its own `main`.
fn prepare(root: &Path) -> Result<Program, String> {
    let toolchain = std::env::var("DARK_BUILD_DIR").map_or_else(|_| PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/default")), PathBuf::from);
    let read = |file: &Path| std::fs::read_to_string(file).map_err(|e| format!("can't read {}: {e}", file.display()));
    let write = |file: &Path, text: &str| std::fs::write(file, text).map_err(|e| format!("can't write {}: {e}", file.display()));
    let folder = root.join("build").join(".runner");
    let file = folder.join("build.dk");
    std::fs::create_dir_all(&folder).map_err(|e| format!("can't make {}: {e}", folder.display()))?;
    let own = root.join("build.dk");
    let mut text = if own.exists() {
        let candidate = read(&own)?;
        if is_build_script_text(&candidate) {
            candidate
        } else {
            read(&toolchain.join("build.dk"))?
        }
    } else {
        read(&toolchain.join("build.dk"))?
    };
    if text.lines().any(|l| l.strip_prefix("main").is_some_and(|r| r.trim_start().starts_with("::"))) {
        write(&file, &text)?;
        return Ok(Program { file, entry: "main" });
    }
    text.push_str(MAIN);
    write(&file, &text)?;
    Ok(Program { file, entry: "__dark_main" })
}

/// One discovered test case held by the host for a test job (all timing and UI live in Dark).
pub(crate) struct TestEntry {
    pub(crate) name: String,
    pub(crate) module: String,
    pub(crate) slow: bool,
    pub(crate) ignore: Option<String>,
    pub(crate) panics: Option<String>,
    pub(crate) detail: Option<String>,
}

/// Event delivered from the compiler / VM host to `std.build` over a job's unified event channel.
pub(crate) enum HostEvent {
    /// Compiler entered a pipeline phase (`0=lexing..6=linking`, with label such as file name).
    Phase(i64, String),
    /// Held declaration event (`kind_tag`: 0=fn, 1=struct, 2=enum, 3=union, 4=trait, 5=const, 6=other; `name`).
    Declared(i64, String),
    /// Test compilation finished and discovered `count` tests.
    TestsReady(usize),
    /// A test case is about to start executing.
    TestStarting(usize),
    /// A test case was skipped.
    TestSkipped(usize),
    /// A test case finished executing (`passed`, duration in nanoseconds).
    TestFinished(usize, bool, u64),
    /// All work for this job finished with exit status (`0` = ok).
    Done(i32),
}

/// Reply sent from `std.build` back to a held compiler event over the bidirectional channel.
pub(crate) enum HostReply {
    Keep,
    Add(String),
    Replace(String),
    Remove,
}

/// Per-artifact isolated compilation job configured via typed enum tags from `std.build`.
#[derive(Default)]
struct CompileJob {
    mode: i64,
    opt: i64,
    safety: i64,
    verify: i64,
    verify_unused: bool,
    unproven: i64,
    contracts: i64,
    fast_math_mask: u8,
    libs: i64,
    check_only: bool,
    target_triple: Option<String>,
    // LLVM backend config
    lto: i64,
    code_model: i64,
    reloc_model: i64,
    frame_pointer: i64,
    debug_info: i64,
    llvm_flags_mask: i64,
    inline_threshold: i64,
    cpu: Option<String>,
    tune_cpu: Option<String>,
    features: Vec<String>,
    passes: Option<String>,
    emit_llvm_ir: Option<String>,
    emit_asm: Option<String>,
    emit_obj: Option<String>,
    llvm_args: Vec<String>,
    // Linker config
    linker: i64,
    strip: bool,
    static_link: bool,
    gc_sections: bool,
    link_libc: Option<bool>,
    sysroot: Option<String>,
    links: Vec<(i64, String)>,
    link_args: Vec<String>,
    // Defines & headers
    defines: Vec<(String, String)>,
    emit_header: Option<String>,
    // Doc generation / checking / doctest
    doc_enabled: bool,
    doc_format: i64,
    doc_check: bool,
    doc_test: bool,
    doc_out_dir: Option<String>,
    doc_filter: Option<String>,
    // Preludes, manual sources, and package dependencies
    preludes_cleared: bool,
    added_preludes: Vec<String>,
    removed_preludes: Vec<String>,
    extra_files: Vec<(String, String)>,
    syntax_files: Vec<(String, String, bool)>,
    extra_modules: Vec<(String, String)>,
    deps: Vec<(String, git::DepOrigin)>,
    registry: Option<String>,
    dep_permissions: Vec<(String, u8, String)>,
    dep_options: std::collections::HashMap<String, Vec<compile::PkgOptionValue>>,
    dep_trusted: std::collections::HashMap<String, bool>,
    c_libs: Vec<clib::CLibSpec>,
    swift_libs: Vec<clib::SwiftLibSpec>,
    pkg_configs: Vec<String>,
    // Test runner & unified bidirectional event channel
    test_enabled: bool,
    test_skip_slow: bool,
    test_filter: Option<String>,
    test_bin: Option<PathBuf>,
    tests: Vec<TestEntry>,
    subscribe_mask: i64,
    events: Option<Arc<Mutex<std::sync::mpsc::Receiver<HostEvent>>>>,
    replies: Option<std::sync::mpsc::Sender<HostReply>>,
}

/// Per-invocation run arguments.
#[derive(Default)]
struct RunJob {
    args: Vec<String>,
}

/// What the build program has asked for so far.
#[derive(Default)]
struct Asked {
    jobs: Vec<CompileJob>,
    runs: Vec<RunJob>,
    /// Pinned host strings shared directly with the VM as zero-copy `str` slices for the build's lifetime.
    string_arena: Vec<Box<str>>,
    /// Loaded build plugin commands exported by trusted dependencies' `pkg.dk`.
    loaded_pkg_plugins: Vec<pkg::LoadedPkgPlugin>,
    /// The status to end with: the last failure's, or the program's that was run.
    status: i32,
}

/// A build in progress, for the VM its build program runs on.
pub struct Build(Arc<Mutex<Asked>>);

impl Build {
    /// The status to end with.
    pub fn status(&self) -> i32 {
        self.0.lock().expect("not poisoned").status
    }
}

pub(crate) fn vm_fields(v: &Value) -> Result<&[Value], String> {
    match v {
        Value::Struct(fields) => Ok(fields.as_slice()),
        _ => Err(format!("expected struct value, got {v:?}")),
    }
}

fn vm_handle_id(v: &Value) -> Result<usize, String> {
    match v {
        Value::Int(id) => Ok(*id as usize),
        Value::Struct(fields) if !fields.is_empty() => Ok(fields[0].int()? as usize),
        _ => Err(format!("expected handle value, got {v:?}")),
    }
}

fn vm_memref_words(v: &Value) -> Result<[i64; 5], String> {
    fn collect(v: &Value, out: &mut Vec<i64>) -> Result<(), String> {
        match v {
            Value::Struct(inner) => {
                for f in inner.iter() {
                    collect(f, out)?;
                }
                Ok(())
            }
            other => {
                out.push(other.int()?);
                Ok(())
            }
        }
    }
    let mut words = Vec::with_capacity(5);
    collect(v, &mut words)?;
    if words.len() != 5 {
        return Err(format!("expected 5-word rank-1 memref descriptor, got {} words", words.len()));
    }
    Ok([words[0], words[1], words[2], words[3], words[4]])
}

pub(crate) fn vm_str(v: &Value) -> Result<String, String> {
    let [_, aligned, offset, size, _] = vm_memref_words(v)?;
    let len = size.max(0) as usize;
    if len == 0 || aligned == 0 {
        return Ok(String::new());
    }
    // SAFETY: `str` is a valid UTF-8 byte slice in the VM's address space for the duration of the call.
    let bytes = unsafe {
        let base = (aligned as usize as *const u8).add(offset.max(0) as usize);
        std::slice::from_raw_parts(base, len)
    };
    Ok(String::from_utf8_lossy(bytes).into_owned())
}

pub(crate) fn vm_opt_str(v: &Value) -> Result<Option<String>, String> {
    let [_, aligned, offset, size, _] = vm_memref_words(v)?;
    if aligned == 0 {
        return Ok(None);
    }
    let len = size.max(0) as usize;
    if len == 0 {
        return Ok(Some(String::new()));
    }
    // SAFETY: non-null `Option(str)` points to valid UTF-8 bytes in the VM's address space.
    let bytes = unsafe {
        let base = (aligned as usize as *const u8).add(offset.max(0) as usize);
        std::slice::from_raw_parts(base, len)
    };
    Ok(Some(String::from_utf8_lossy(bytes).into_owned()))
}

fn vm_u8_slice(v: &Value) -> Result<Vec<u8>, String> {
    let [_, aligned, offset, size, _] = vm_memref_words(v)?;
    let len = size.max(0) as usize;
    if len == 0 || aligned == 0 {
        return Ok(Vec::new());
    }
    // SAFETY: valid `memref<?xu8>` in the VM's address space.
    let bytes = unsafe {
        let base = (aligned as usize as *const u8).add(offset.max(0) as usize);
        std::slice::from_raw_parts(base, len)
    };
    Ok(bytes.to_vec())
}

pub(crate) fn vm_str_slice(v: &Value) -> Result<Vec<String>, String> {
    let [_, aligned, offset, size, stride] = vm_memref_words(v)?;
    let len = size.max(0) as usize;
    if len == 0 || aligned == 0 {
        return Ok(Vec::new());
    }
    let step = stride.max(1) as usize;
    let mut out = Vec::with_capacity(len);
    // Each `str` element in memory is a 5-word `[alloc, aligned, offset, size, stride]` descriptor (40 bytes).
    for i in 0..len {
        let elem_idx = offset.max(0) as usize + i * step;
        // SAFETY: `memref<?xmemref<?xi8>>` stores contiguous 5-word memref descriptors.
        let words = unsafe {
            let ptr = (aligned as usize as *const [i64; 5]).add(elem_idx);
            *ptr
        };
        let slen = words[3].max(0) as usize;
        if slen == 0 || words[1] == 0 {
            out.push(String::new());
        } else {
            let bytes = unsafe {
                let sbase = (words[1] as usize as *const u8).add(words[2].max(0) as usize);
                std::slice::from_raw_parts(sbase, slen)
            };
            out.push(String::from_utf8_lossy(bytes).into_owned());
        }
    }
    Ok(out)
}

fn vm_link_spec_slice(v: &Value) -> Result<Vec<(i64, String)>, String> {
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RawLinkSpec {
        name: [i64; 5],
        kind: u8,
        _pad: [u8; 7],
    }
    let [_, aligned, offset, size, stride] = vm_memref_words(v)?;
    let len = size.max(0) as usize;
    if len == 0 || aligned == 0 {
        return Ok(Vec::new());
    }
    let step = stride.max(1) as usize;
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let elem_idx = offset.max(0) as usize + i * step;
        // SAFETY: `LinkSpec { name: str, kind: LinkKind }` has 40-byte `str` + 1-byte `u8` + 7-byte pad.
        let raw = unsafe {
            let ptr = (aligned as usize as *const RawLinkSpec).add(elem_idx);
            *ptr
        };
        let slen = raw.name[3].max(0) as usize;
        let name = if slen == 0 || raw.name[1] == 0 {
            String::new()
        } else {
            let bytes = unsafe {
                let sbase = (raw.name[1] as usize as *const u8).add(raw.name[2].max(0) as usize);
                std::slice::from_raw_parts(sbase, slen)
            };
            String::from_utf8_lossy(bytes).into_owned()
        };
        out.push((i64::from(raw.kind), name));
    }
    Ok(out)
}

fn vm_opt_bool(v: &Value) -> Result<Option<bool>, String> {
    match v {
        Value::Int(0) => Ok(Some(false)),
        Value::Int(1) => Ok(Some(true)),
        Value::Int(_) => Ok(None),
        Value::Struct(fields) if fields.len() >= 2 => {
            if fields[0].int()? == 0 {
                Ok(None)
            } else {
                Ok(Some(fields[1].int()? != 0))
            }
        }
        _ => Err(format!("expected Option(bool), got {v:?}")),
    }
}

fn vm_opt_enum(v: &Value, variant_count: i64) -> Result<Option<i64>, String> {
    match v {
        Value::Int(n) => {
            if *n >= 0 && *n < variant_count {
                Ok(Some(*n))
            } else {
                Ok(None)
            }
        }
        Value::Struct(fields) if fields.len() >= 2 => {
            if fields[0].int()? == 0 {
                Ok(None)
            } else {
                Ok(Some(fields[1].int()?))
            }
        }
        _ => Err(format!("expected Option(enum), got {v:?}")),
    }
}

fn vm_opt_int(v: &Value) -> Result<Option<i64>, String> {
    match v {
        Value::Struct(fields) if fields.len() >= 2 => {
            if fields[0].int()? == 0 {
                Ok(None)
            } else {
                Ok(Some(fields[1].int()?))
            }
        }
        _ => Err(format!("expected Option(int), got {v:?}")),
    }
}

fn memref_descriptor(ptr: usize, len: usize) -> Value {
    Value::Struct(Arc::new(vec![
        Value::Int(ptr as i64),
        Value::Int(ptr as i64),
        Value::Int(0),
        Value::Struct(Arc::new(vec![Value::Int(len as i64)])),
        Value::Struct(Arc::new(vec![Value::Int(1)])),
    ]))
}

pub(crate) fn rust_str_to_vm(arena: &mut Vec<Box<str>>, s: &str) -> Value {
    if s.is_empty() {
        // Non-null dangling pointer for empty `str` so `Option(str)` null-niche stays `.some("")`.
        return memref_descriptor(1, 0);
    }
    let boxed: Box<str> = s.into();
    let ptr = boxed.as_ptr() as usize;
    let len = boxed.len();
    arena.push(boxed);
    memref_descriptor(ptr, len)
}

fn rust_opt_str_to_vm(arena: &mut Vec<Box<str>>, opt: Option<&str>) -> Value {
    match opt {
        Some(s) => rust_str_to_vm(arena, s),
        None => memref_descriptor(0, 0),
    }
}

fn raw_event_value(
    arena: &mut Vec<Box<str>>,
    tag: u8,
    phase: i64,
    decl_kind: i64,
    a: i64,
    b: bool,
    c: i64,
    text: &str,
) -> Value {
    Value::Struct(Arc::new(vec![
        Value::Int(i64::from(tag)),
        Value::Int(phase),
        Value::Int(decl_kind),
        Value::Int(a),
        Value::Int(i64::from(b)),
        Value::Int(c),
        rust_str_to_vm(arena, text),
    ]))
}

fn tri_bool_bits(v: Option<bool>, shift: u32) -> i64 {
    match v {
        None => 0,
        Some(true) => 1i64 << shift,
        Some(false) => 2i64 << shift,
    }
}

fn fast_math_string(mask: u8) -> Option<String> {
    if mask == 0 {
        return None;
    }
    if mask == 0x7f {
        return Some("fast".to_owned());
    }
    let mut parts = Vec::new();
    if mask & 1 != 0 { parts.push("reassoc"); }
    if mask & 2 != 0 { parts.push("nnan"); }
    if mask & 4 != 0 { parts.push("ninf"); }
    if mask & 8 != 0 { parts.push("nsz"); }
    if mask & 16 != 0 { parts.push("arcp"); }
    if mask & 32 != 0 { parts.push("contract"); }
    if mask & 64 != 0 { parts.push("afn"); }
    Some(parts.join(","))
}

/// Registers in `vm` the direct `@compiler(Build.*)` host functions declared in `std.core.compiler`.
pub fn host(vm: &Vm, root: PathBuf, lib_dir: String) -> Result<Build, String> {
    let asked = Arc::new(Mutex::new(Asked::default()));

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_new", move |_| {
        let mut guard = state.lock().expect("not poisoned");
        let id = guard.jobs.len() as i64;
        guard.jobs.push(CompileJob { opt: -1, inline_threshold: -1, frame_pointer: 1, debug_info: 1, ..Default::default() });
        Ok(Value::Struct(Arc::new(vec![Value::Int(id)])))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_set_options", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let mode = args.get(1).ok_or("missing mode")?.int()?;
        let opt = vm_opt_enum(args.get(2).ok_or("missing opt")?, 3)?.unwrap_or(-1);
        let safety = args.get(3).ok_or("missing safety")?.int()?;
        let fm = vm_fields(args.get(4).ok_or("missing fastMath")?)?;
        let mut mask: u8 = 0;
        for (bit, f) in fm.iter().take(7).enumerate() {
            if f.int()? != 0 {
                mask |= 1u8 << bit;
            }
        }
        let libs = args.get(5).ok_or("missing libs")?.int()?;
        let check_only = args.get(6).ok_or("missing checkOnly")?.int()? != 0;
        let verify = args.get(7).ok_or("missing verify")?.int()?;
        let verify_unused = args.get(8).ok_or("missing verifyUnused")?.int()? != 0;
        let unproven = args.get(9).ok_or("missing unproven")?.int()?;
        let contracts = args.get(10).ok_or("missing contracts")?.int()?;
        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        job.verify = verify;
        job.verify_unused = verify_unused;
        job.unproven = unproven;
        job.contracts = contracts;
        job.mode = mode;
        job.opt = opt;
        job.safety = safety;
        job.fast_math_mask = mask;
        job.libs = libs;
        job.check_only = check_only;
        Ok(Value::Int(0))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_set_llvm", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let f = vm_fields(args.get(1).ok_or("missing LlvmConfig")?)?;
        if f.len() < 20 {
            return Err(format!("expected 20 fields in LlvmConfig, got {}", f.len()));
        }
        let cpu = vm_opt_str(&f[0])?;
        let tune_cpu = vm_opt_str(&f[1])?;
        let features = vm_str_slice(&f[2])?;
        let lto = f[3].int()?;
        let code_model = f[4].int()?;
        let reloc_model = f[5].int()?;
        let frame_pointer = f[6].int()?;
        let debug_info = f[7].int()?;
        let vec_loops = vm_opt_bool(&f[8])?;
        let vec_slp = vm_opt_bool(&f[9])?;
        let unroll = vm_opt_bool(&f[10])?;
        let merge_fns = f[11].int()? != 0;
        let fn_secs = f[12].int()? != 0;
        let data_secs = f[13].int()? != 0;
        let inline_threshold = vm_opt_int(&f[14])?.unwrap_or(-1);
        let passes = vm_opt_str(&f[15])?;
        let emit_llvm_ir = vm_opt_str(&f[16])?;
        let emit_asm = vm_opt_str(&f[17])?;
        let emit_obj = vm_opt_str(&f[18])?;
        let llvm_args = vm_str_slice(&f[19])?;

        let mut flags: i64 = 0;
        flags |= tri_bool_bits(vec_loops, 0);
        flags |= tri_bool_bits(vec_slp, 2);
        flags |= tri_bool_bits(unroll, 4);
        if merge_fns { flags |= 64; }
        if fn_secs { flags |= 128; }
        if data_secs { flags |= 256; }

        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        job.lto = lto;
        job.code_model = code_model;
        job.reloc_model = reloc_model;
        job.frame_pointer = frame_pointer;
        job.debug_info = debug_info;
        job.llvm_flags_mask = flags;
        job.inline_threshold = inline_threshold;
        if let Some(s) = cpu { job.cpu = Some(s); }
        if let Some(s) = tune_cpu { job.tune_cpu = Some(s); }
        job.features.extend(features);
        if let Some(s) = passes { job.passes = Some(s); }
        if let Some(s) = emit_llvm_ir { job.emit_llvm_ir = Some(s); }
        if let Some(s) = emit_asm { job.emit_asm = Some(s); }
        if let Some(s) = emit_obj { job.emit_obj = Some(s); }
        job.llvm_args.extend(llvm_args);
        Ok(Value::Int(0))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_add_llvm_arg", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let arg = vm_str(args.get(1).ok_or("missing arg")?)?;
        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        job.llvm_args.push(arg);
        Ok(Value::Int(0))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_set_linker", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let f = vm_fields(args.get(1).ok_or("missing LinkOptions")?)?;
        if f.len() < 8 {
            return Err(format!("expected 8 fields in LinkOptions, got {}", f.len()));
        }
        let linker = f[0].int()?;
        let strip = f[1].int()? != 0;
        let static_link = f[2].int()? != 0;
        let gc_sections = f[3].int()? != 0;
        let deps = vm_link_spec_slice(&f[4])?;
        let raw_args = vm_str_slice(&f[5])?;
        let link_libc = f[6].int()? != 0;
        let sysroot = vm_opt_str(&f[7])?;
        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        job.linker = linker;
        job.strip = strip;
        job.static_link = static_link;
        job.gc_sections = gc_sections;
        job.link_libc = Some(link_libc);
        job.sysroot = sysroot;
        job.links.extend(deps);
        job.link_args.extend(raw_args);
        Ok(Value::Int(0))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_set_target", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let triple = vm_str(args.get(1).ok_or("missing triple")?)?;
        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        if !triple.is_empty() {
            job.target_triple = Some(triple);
        }
        Ok(Value::Int(0))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_define", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let name = vm_str(args.get(1).ok_or("missing name")?)?;
        let val = vm_str(args.get(2).ok_or("missing value")?)?;
        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        job.defines.push((name, val));
        Ok(Value::Int(0))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_link", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let f = vm_fields(args.get(1).ok_or("missing LinkSpec")?)?;
        if f.len() < 2 {
            return Err("expected 2 fields in LinkSpec".to_owned());
        }
        let name = vm_str(&f[0])?;
        let kind = f[1].int()?;
        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        job.links.push((kind, name));
        Ok(Value::Int(0))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_link_arg", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let arg = vm_str(args.get(1).ok_or("missing arg")?)?;
        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        job.link_args.push(arg);
        Ok(Value::Int(0))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_emit_header", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let path = vm_str(args.get(1).ok_or("missing path")?)?;
        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        job.emit_header = Some(path);
        Ok(Value::Int(0))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_set_doc", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let f = vm_fields(args.get(1).ok_or("missing DocOptions")?)?;
        if f.len() < 5 {
            return Err("expected 5 fields in DocOptions".to_owned());
        }
        let out_dir = vm_opt_str(&f[0])?;
        let format = f[1].int()?;
        let check_docs = f[2].int()? != 0;
        let doctest = f[3].int()? != 0;
        let filter = vm_opt_str(&f[4])?;
        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        job.doc_enabled = true;
        job.doc_format = format;
        job.doc_check = check_docs;
        job.doc_test = doctest;
        job.doc_out_dir = out_dir.filter(|s| !s.is_empty());
        job.doc_filter = filter.filter(|s| !s.is_empty());
        Ok(Value::Int(0))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_set_test", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let f = vm_fields(args.get(1).ok_or("missing TestOptions")?)?;
        if f.len() < 2 {
            return Err("expected 2 fields in TestOptions".to_owned());
        }
        let filter = vm_opt_str(&f[0])?;
        let skip_slow = f[1].int()? != 0;
        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        job.test_enabled = true;
        job.test_skip_slow = skip_slow;
        job.test_filter = filter.filter(|s| !s.is_empty());
        Ok(Value::Int(0))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_subscribe", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let kinds = vm_u8_slice(args.get(1).ok_or("missing events")?)?;
        let mut mask: i64 = 0;
        for k in kinds {
            if k == 1 {
                // EventKind.declared
                mask |= 1;
            }
        }
        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        job.subscribe_mask |= mask;
        Ok(Value::Int(0))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_clear_preludes", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        job.preludes_cleared = true;
        job.added_preludes.clear();
        job.removed_preludes.clear();
        Ok(Value::Int(0))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_add_prelude", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let module_path = vm_str(args.get(1).ok_or("missing modulePath")?)?;
        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        job.removed_preludes.retain(|p| p != &module_path);
        if !job.added_preludes.contains(&module_path) {
            job.added_preludes.push(module_path);
        }
        Ok(Value::Int(0))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_remove_prelude", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let module_path = vm_str(args.get(1).ok_or("missing modulePath")?)?;
        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        job.added_preludes.retain(|p| p != &module_path);
        if !job.removed_preludes.contains(&module_path) {
            job.removed_preludes.push(module_path);
        }
        Ok(Value::Int(0))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_add_file", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let path = vm_str(args.get(1).ok_or("missing path")?)?;
        let module = vm_str(args.get(2).ok_or("missing module")?)?;
        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        job.extra_files.push((path, module));
        Ok(Value::Int(0))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_add_syntax", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let path = vm_str(args.get(1).ok_or("missing path")?)?;
        let module = vm_str(args.get(2).ok_or("missing module")?)?;
        let prelude = args.get(3).map_or(Ok(0), Value::int)? != 0;
        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        job.syntax_files.push((path, module, prelude));
        Ok(Value::Int(0))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_add_module", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let dir = vm_str(args.get(1).ok_or("missing dir")?)?;
        let name = vm_str(args.get(2).ok_or("missing name")?)?;
        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        job.extra_modules.push((dir, name));
        Ok(Value::Int(0))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_add_dep_path", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let name = vm_str(args.get(1).ok_or("missing name")?)?;
        let dir = vm_str(args.get(2).ok_or("missing dir")?)?;
        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        let origin = git::DepOrigin::Path(dir);
        if let Some(existing) = job.deps.iter_mut().find(|(n, _)| n == &name) {
            existing.1 = origin;
        } else {
            job.deps.push((name, origin));
        }
        Ok(Value::Int(0))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_add_dep_git", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let name = vm_str(args.get(1).ok_or("missing name")?)?;
        let url = vm_str(args.get(2).ok_or("missing url")?)?;
        let tag = vm_str(args.get(3).ok_or("missing tag")?)?;
        let branch = vm_str(args.get(4).ok_or("missing branch")?)?;
        let commit = vm_str(args.get(5).ok_or("missing commit")?)?;
        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        let origin = git::DepOrigin::Git(git::GitDep {
            url,
            tag: (!tag.is_empty()).then_some(tag),
            branch: (!branch.is_empty()).then_some(branch),
            commit: (!commit.is_empty()).then_some(commit),
        });
        if let Some(existing) = job.deps.iter_mut().find(|(n, _)| n == &name) {
            existing.1 = origin;
        } else {
            job.deps.push((name, origin));
        }
        Ok(Value::Int(0))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_add_dep_registry", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let name = vm_str(args.get(1).ok_or("missing name")?)?;
        let constraint = vm_str(args.get(2).ok_or("missing constraint")?)?;
        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        let origin = git::DepOrigin::Registry(constraint);
        if let Some(existing) = job.deps.iter_mut().find(|(n, _)| n == &name) {
            existing.1 = origin;
        } else {
            job.deps.push((name, origin));
        }
        Ok(Value::Int(0))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_set_registry", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let url = vm_str(args.get(1).ok_or("missing registry url")?)?;
        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        if !url.is_empty() {
            job.registry = Some(url);
        }
        Ok(Value::Int(0))
    })?;

    let (state, base, lib_for_update) = (asked.clone(), root.clone(), lib_dir.clone());
    vm.add_host_function("__dark_build_job_update_deps", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let cfg = {
            let guard = state.lock().expect("not poisoned");
            let job = guard.jobs.get(id).ok_or("invalid build job id")?;
            compile::JobConfig::from_job(job)
        };
        match pkg::resolve_and_setup_deps(&base, &cfg, &lib_for_update, true) {
            Ok(_) => Ok(Value::Int(1)),
            Err(e) => {
                eprintln!("error: {e}");
                state.lock().expect("not poisoned").status = 1;
                Ok(Value::Int(0))
            }
        }
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_grant_dep_permission", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let name = vm_str(args.get(1).ok_or("missing name")?)?;
        let kind = args.get(2).ok_or("missing kind")?.int()? as u8;
        let pattern = vm_str(args.get(3).ok_or("missing pattern")?)?;
        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        job.dep_permissions.push((name, kind, pattern));
        Ok(Value::Int(0))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_add_dep_option", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let dep_name = vm_str(args.get(1).ok_or("missing dep name")?)?;
        let key = vm_str(args.get(2).ok_or("missing option key")?)?;
        let kind = args.get(3).ok_or("missing option kind")?.int()? as u8;
        let text_val = vm_str(args.get(4).ok_or("missing option textVal")?)?;
        let int_val = args.get(5).ok_or("missing option intVal")?.int()?;
        let bool_val = args.get(6).ok_or("missing option boolVal")?.int()? != 0;
        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        job.dep_options.entry(dep_name).or_default().push(compile::PkgOptionValue {
            key,
            kind,
            text_val,
            int_val,
            bool_val,
        });
        Ok(Value::Int(0))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_set_dep_trusted", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let name = vm_str(args.get(1).ok_or("missing dep name")?)?;
        let trusted = args.get(2).ok_or("missing trusted")?.int()? != 0;
        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        job.dep_trusted.insert(name, trusted);
        Ok(Value::Int(0))
    })?;

    let (state, base, lib_for_plugins) = (asked.clone(), root.clone(), lib_dir.clone());
    vm.add_host_function("__dark_build_job_load_pkg_plugins", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let cfg = {
            let guard = state.lock().expect("not poisoned");
            let job = guard.jobs.get(id).ok_or("invalid build job id")?;
            compile::JobConfig::from_job(job)
        };
        match pkg::load_pkg_plugins(&base, &cfg, &lib_for_plugins) {
            Ok(plugins) => {
                let n = plugins.len();
                state.lock().expect("not poisoned").loaded_pkg_plugins = plugins;
                Ok(Value::Int(n as i64))
            }
            Err(e) => {
                eprintln!("error: {e}");
                state.lock().expect("not poisoned").status = 1;
                Ok(Value::Int(0))
            }
        }
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_pkg_plugin_cmd_name", move |args| {
        let idx = args.get(1).ok_or("missing plugin index")?.int()? as usize;
        let mut guard = state.lock().expect("not poisoned");
        let name = guard
            .loaded_pkg_plugins
            .get(idx)
            .map(|p| p.cmd_name.clone())
            .unwrap_or_default();
        Ok(rust_str_to_vm(&mut guard.string_arena, &name))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_pkg_plugin_cmd_about", move |args| {
        let idx = args.get(1).ok_or("missing plugin index")?.int()? as usize;
        let mut guard = state.lock().expect("not poisoned");
        let about = guard
            .loaded_pkg_plugins
            .get(idx)
            .map(|p| p.about.clone())
            .unwrap_or_default();
        Ok(rust_str_to_vm(&mut guard.string_arena, &about))
    })?;

    let (state, base, lib_for_run) = (asked.clone(), root.clone(), lib_dir.clone());
    vm.add_host_function("__dark_build_job_run_pkg_plugin_cmd", move |args| {
        let idx = args.get(1).ok_or("missing plugin index")?.int()? as usize;
        let cli_args = vm_str_slice(args.get(2).ok_or("missing args")?)?;
        let plugin = {
            let guard = state.lock().expect("not poisoned");
            guard.loaded_pkg_plugins.get(idx).cloned()
        };
        let Some(plugin) = plugin else {
            return Ok(Value::Int(1));
        };
        match pkg::run_pkg_plugin(&plugin, &cli_args, &base, &lib_for_run) {
            Ok(code) => Ok(Value::Int(i64::from(code))),
            Err(e) => {
                eprintln!("error: {e}");
                state.lock().expect("not poisoned").status = 1;
                Ok(Value::Int(1))
            }
        }
    })?;

    vm.add_host_function("__dark_build_job_register_pkg_plugin_meta", move |_args| {
        Ok(Value::Int(0))
    })?;

    let base_fmt = root.clone();
    vm.add_host_function("__dark_build_job_format", move |args| {
        let paths = vm_str_slice(args.get(1).ok_or("missing paths")?)?;
        let f = vm_fields(args.get(2).ok_or("missing FmtOptions")?)?;
        if f.len() < 6 {
            return Err("expected 6 fields in FmtOptions".to_owned());
        }
        let opts = dark_lang_frontend::fmt::FormatOptions {
            indent: f[0].int()?.max(1) as usize,
            max_width: f[1].int()?.max(20) as usize,
            use_tabs: f[2].int()? != 0,
        };
        let check = f[3].int()? != 0;
        let show_diff = f[4].int()? != 0;
        let to_stdout = f[5].int()? != 0;
        let code = run_fmt_files(&base_fmt, &paths, &opts, check, show_diff, to_stdout)?;
        Ok(Value::Int(i64::from(code)))
    })?;

    let (state, base) = (asked.clone(), root.clone());
    vm.add_host_function("__dark_build_job_add_c_lib", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let spec = clib::decode_c_lib_spec(args.get(1).ok_or("missing CLibConfig")?, base.clone())?;
        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        job.c_libs.push(spec);
        Ok(Value::Int(0))
    })?;

    let (state, base) = (asked.clone(), root.clone());
    vm.add_host_function("__dark_build_job_add_swift_lib", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let spec = clib::decode_swift_lib_spec(args.get(1).ok_or("missing SwiftLibConfig")?, base.clone())?;
        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        job.swift_libs.push(spec);
        Ok(Value::Int(0))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_link_pkg_config", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let name = vm_str(args.get(1).ok_or("missing name")?)?;
        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        job.pkg_configs.push(name);
        Ok(Value::Int(0))
    })?;

    let (state, base, lib_for_test) = (asked.clone(), root.clone(), lib_dir.clone());
    vm.add_host_function("__dark_build_job_start_test", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let source = vm_str(args.get(1).ok_or("missing source")?)?;
        let sources = vm_str(args.get(2).ok_or("missing sourcesDir")?)?;
        let bin_rel = vm_str(args.get(3).ok_or("missing output")?)?;
        let bin_path = base.join(&bin_rel);
        let (cfg, skip_slow) = {
            let guard = state.lock().expect("not poisoned");
            let job = guard.jobs.get(id).ok_or("invalid build job id")?;
            (compile::JobConfig::from_job(job), job.test_skip_slow)
        };

        let (tx, rx) = std::sync::mpsc::channel::<HostEvent>();
        let (reply_tx, _reply_rx) = std::sync::mpsc::channel::<HostReply>();
        {
            let mut guard = state.lock().expect("not poisoned");
            let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
            job.events = Some(Arc::new(Mutex::new(rx)));
            job.replies = Some(reply_tx);
            job.test_bin = Some(bin_path.clone());
        }

        let state_bg = state.clone();
        let base_bg = base.clone();
        let lib_bg = lib_for_test.clone();
        std::thread::spawn(move || {
            let candidate = base_bg.join(&source);
            if let Some(std_root) = find_stdlib_root(&candidate) {
                compile::run_stdlib_tests_events(
                    &std_root,
                    &candidate,
                    &cfg,
                    skip_slow,
                    &state_bg,
                    id,
                    &tx,
                );
                return;
            }
            let entries = match compile::compile_test_binary_in_process(
                &cfg,
                &base_bg,
                &lib_bg,
                &source,
                &sources,
                &bin_path,
                &tx,
            ) {
                Ok(e) => e,
                Err(e) => {
                    if !e.is_empty() && e != "test compilation failed" {
                        eprintln!("error: {e}");
                    }
                    state_bg.lock().expect("not poisoned").status = 1;
                    let _ = tx.send(HostEvent::Done(1));
                    return;
                }
            };
            let plan: Vec<(usize, bool, bool, Option<String>)> = entries
                .iter()
                .enumerate()
                .map(|(idx, t)| (idx, t.ignore.is_some(), t.slow, t.panics.clone()))
                .collect();
            let count = entries.len();
            {
                let mut guard = state_bg.lock().expect("not poisoned");
                if let Some(job) = guard.jobs.get_mut(id) {
                    job.tests = entries;
                }
            }
            let _ = tx.send(HostEvent::TestsReady(count));

            let mut any_failed = false;
            for (tidx, is_ignored, is_slow, panics) in plan {
                if is_ignored || (skip_slow && is_slow) {
                    let _ = tx.send(HostEvent::TestSkipped(tidx));
                    continue;
                }
                let _ = tx.send(HostEvent::TestStarting(tidx));
                let proc_start = std::time::Instant::now();
                let out = Command::new(&bin_path).arg(tidx.to_string()).output();
                let fallback_ns = proc_start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                let (passed, detail, duration_ns) = match out {
                    Ok(o) => {
                        let raw_stderr = String::from_utf8_lossy(&o.stderr);
                        let mut measured_ns: Option<u64> = None;
                        let mut cleaned_stderr = String::new();
                        for line in raw_stderr.lines() {
                            if let Some(rest) = line.strip_prefix("__DARK_TEST_NS__=") {
                                if let Ok(ns) = rest.trim().parse::<u64>() {
                                    measured_ns = Some(ns);
                                    continue;
                                }
                            }
                            if !cleaned_stderr.is_empty() {
                                cleaned_stderr.push('\n');
                            }
                            cleaned_stderr.push_str(line);
                        }
                        let dur_ns = measured_ns.unwrap_or(fallback_ns);
                        let combined = format!("{}{}", String::from_utf8_lossy(&o.stdout), cleaned_stderr);
                        if let Some(expected) = panics {
                            if !o.status.success() && combined.contains(&expected) {
                                (true, None, dur_ns)
                            } else if o.status.success() {
                                (false, Some(format!("expected panic containing `{expected}`, but test succeeded")), dur_ns)
                            } else {
                                (false, Some(format!("expected panic containing `{expected}`, got:\n{}", combined.trim())), dur_ns)
                            }
                        } else if o.status.success() {
                            (true, None, dur_ns)
                        } else {
                            let msg = if combined.trim().is_empty() {
                                format!("exited with status {}", o.status)
                            } else {
                                combined.trim().to_owned()
                            };
                            (false, Some(msg), dur_ns)
                        }
                    }
                    Err(e) => (false, Some(format!("failed to spawn test process: {e}")), fallback_ns),
                };
                if !passed {
                    any_failed = true;
                }
                {
                    let mut guard = state_bg.lock().expect("not poisoned");
                    if !passed {
                        guard.status = 1;
                    }
                    if let Some(job) = guard.jobs.get_mut(id)
                        && let Some(t) = job.tests.get_mut(tidx)
                    {
                        t.detail = detail;
                    }
                }
                let _ = tx.send(HostEvent::TestFinished(tidx, passed, duration_ns));
            }
            let _ = tx.send(HostEvent::Done(if any_failed { 1 } else { 0 }));
        });
        Ok(Value::Int(0))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_poll_event", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let timeout_ms = args.get(1).ok_or("missing timeoutMs")?.int()?.max(1) as u64;
        let rx = {
            let guard = state.lock().expect("not poisoned");
            guard.jobs.get(id).and_then(|j| j.events.clone())
        };
        let Some(rx) = rx else {
            let mut guard = state.lock().expect("not poisoned");
            return Ok(raw_event_value(&mut guard.string_arena, 0, 0, 0, 0, false, 0, ""));
        };
        let ev = rx
            .lock()
            .expect("not poisoned")
            .recv_timeout(std::time::Duration::from_millis(timeout_ms));
        let mut guard = state.lock().expect("not poisoned");
        let arena = &mut guard.string_arena;
        Ok(match ev {
            Ok(HostEvent::Phase(pid, label)) => raw_event_value(arena, 5, pid, 0, 0, false, 0, &label),
            Ok(HostEvent::Declared(kind_tag, name)) => raw_event_value(arena, 7, 0, kind_tag, 0, false, 0, &name),
            Ok(HostEvent::TestsReady(count)) => raw_event_value(arena, 6, 0, 0, count as i64, false, 0, ""),
            Ok(HostEvent::TestStarting(idx)) => raw_event_value(arena, 1, 0, 0, idx as i64, false, 0, ""),
            Ok(HostEvent::TestSkipped(idx)) => raw_event_value(arena, 2, 0, 0, idx as i64, false, 0, ""),
            Ok(HostEvent::TestFinished(idx, passed, dur_ns)) => {
                raw_event_value(arena, 3, 0, 0, idx as i64, passed, dur_ns as i64, "")
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => raw_event_value(arena, 4, 0, 0, 0, false, 0, ""),
            Ok(HostEvent::Done(status)) => raw_event_value(arena, 0, 0, 0, i64::from(status), false, 0, ""),
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => raw_event_value(arena, 0, 0, 0, 1, false, 0, ""),
        })
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_send_reply", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let kind = args.get(1).ok_or("missing kind")?.int()?;
        let payload = vm_str(args.get(2).ok_or("missing code")?)?;
        let reply = match kind {
            1 => HostReply::Add(payload),
            2 => HostReply::Replace(payload),
            3 => HostReply::Remove,
            _ => HostReply::Keep,
        };
        let guard = state.lock().expect("not poisoned");
        if let Some(job) = guard.jobs.get(id)
            && let Some(ref tx) = job.replies
        {
            let _ = tx.send(reply);
        }
        Ok(Value::Int(0))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_test_name", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let tidx = args.get(1).ok_or("missing index")?.int()? as usize;
        let mut guard = state.lock().expect("not poisoned");
        let name = guard
            .jobs
            .get(id)
            .and_then(|j| j.tests.get(tidx))
            .map(|t| t.name.clone())
            .unwrap_or_default();
        Ok(rust_str_to_vm(&mut guard.string_arena, &name))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_test_module", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let tidx = args.get(1).ok_or("missing index")?.int()? as usize;
        let mut guard = state.lock().expect("not poisoned");
        let module = guard
            .jobs
            .get(id)
            .and_then(|j| j.tests.get(tidx))
            .map(|t| t.module.clone())
            .unwrap_or_default();
        Ok(rust_str_to_vm(&mut guard.string_arena, &module))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_test_ignore", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let tidx = args.get(1).ok_or("missing index")?.int()? as usize;
        let mut guard = state.lock().expect("not poisoned");
        let ign = guard
            .jobs
            .get(id)
            .and_then(|j| j.tests.get(tidx))
            .and_then(|t| t.ignore.clone());
        Ok(rust_opt_str_to_vm(&mut guard.string_arena, ign.as_deref()))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_test_panics", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let tidx = args.get(1).ok_or("missing index")?.int()? as usize;
        let mut guard = state.lock().expect("not poisoned");
        let pan = guard
            .jobs
            .get(id)
            .and_then(|j| j.tests.get(tidx))
            .and_then(|t| t.panics.clone());
        Ok(rust_opt_str_to_vm(&mut guard.string_arena, pan.as_deref()))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_test_detail", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let tidx = args.get(1).ok_or("missing index")?.int()? as usize;
        let mut guard = state.lock().expect("not poisoned");
        let det = guard
            .jobs
            .get(id)
            .and_then(|j| j.tests.get(tidx))
            .and_then(|t| t.detail.clone());
        Ok(rust_opt_str_to_vm(&mut guard.string_arena, det.as_deref()))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_test_is_slow", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let tidx = args.get(1).ok_or("missing index")?.int()? as usize;
        let guard = state.lock().expect("not poisoned");
        let slow = guard
            .jobs
            .get(id)
            .and_then(|j| j.tests.get(tidx))
            .is_some_and(|t| t.slow);
        Ok(Value::Int(i64::from(slow)))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_cleanup", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let mut guard = state.lock().expect("not poisoned");
        if let Some(job) = guard.jobs.get_mut(id)
            && let Some(bin) = job.test_bin.take()
            && cache::is_disabled()
        {
            let _ = std::fs::remove_file(&bin);
        }
        Ok(Value::Int(0))
    })?;

    let (state, base, lib_for_start) = (asked.clone(), root.clone(), lib_dir.clone());
    vm.add_host_function("__dark_build_job_start_compile", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let kind = args.get(1).ok_or("missing kind")?.int()?;
        let source = vm_str(args.get(2).ok_or("missing source")?)?;
        let sources = vm_str(args.get(3).ok_or("missing sourcesDir")?)?;
        let output = vm_str(args.get(4).ok_or("missing output")?)?;
        let cfg = {
            let guard = state.lock().expect("not poisoned");
            let job = guard.jobs.get(id).ok_or("invalid build job id")?;
            compile::JobConfig::from_job(job)
        };
        let (tx, rx) = std::sync::mpsc::channel::<HostEvent>();
        let (reply_tx, reply_rx) = std::sync::mpsc::channel::<HostReply>();
        {
            let mut guard = state.lock().expect("not poisoned");
            let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
            job.events = Some(Arc::new(Mutex::new(rx)));
            job.replies = Some(reply_tx);
        }
        let state_bg = state.clone();
        let base_bg = base.clone();
        let lib_bg = lib_for_start.clone();
        let compile_thread = std::thread::Builder::new().name("dark-compile".to_owned()).stack_size(64 << 20);
        let spawned = compile_thread.spawn(move || {
            let ok = match compile::compile_artifact_in_process(
                &cfg,
                &base_bg,
                &lib_bg,
                kind,
                &source,
                &sources,
                &output,
                Some(&tx),
                Some(&reply_rx),
            ) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("error: {e}");
                    false
                }
            };
            if !ok {
                state_bg.lock().expect("not poisoned").status = 1;
            }
            let _ = tx.send(HostEvent::Done(if ok { 0 } else { 1 }));
        });
        spawned.map_err(|e| format!("can't start the compiler thread: {e}"))?;
        Ok(Value::Int(0))
    })?;

    let (state, base) = (asked.clone(), root.clone());
    vm.add_host_function("__dark_build_job_compile", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing job")?)?;
        let kind = args.get(1).ok_or("missing kind")?.int()?;
        let source = vm_str(args.get(2).ok_or("missing source")?)?;
        let sources = vm_str(args.get(3).ok_or("missing sourcesDir")?)?;
        let output = vm_str(args.get(4).ok_or("missing output")?)?;
        let cfg = {
            let guard = state.lock().expect("not poisoned");
            let job = guard.jobs.get(id).ok_or("invalid build job id")?;
            compile::JobConfig::from_job(job)
        };
        let built = match compile::compile_artifact_in_process(
            &cfg,
            &base,
            &lib_dir,
            kind,
            &source,
            &sources,
            &output,
            None,
            None,
        ) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("error: {e}");
                false
            }
        };
        if !built {
            eprintln!("error: `{source}` did not build");
            state.lock().expect("not poisoned").status = 1;
        }
        Ok(Value::Int(i64::from(built)))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_command_new", move |_| {
        let mut guard = state.lock().expect("not poisoned");
        let id = guard.runs.len() as i64;
        guard.runs.push(RunJob::default());
        Ok(Value::Struct(Arc::new(vec![Value::Int(id)])))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_command_arg", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing command")?)?;
        let arg = vm_str(args.get(1).ok_or("missing arg")?)?;
        let mut guard = state.lock().expect("not poisoned");
        let run = guard.runs.get_mut(id).ok_or("invalid run job id")?;
        run.args.push(arg);
        Ok(Value::Int(0))
    })?;

    let (state, base) = (asked.clone(), root.clone());
    vm.add_host_function("__dark_build_command_exec", move |args| {
        let id = vm_handle_id(args.first().ok_or("missing command")?)?;
        let raw_path = vm_str(args.get(1).ok_or("missing path")?)?;
        let path = if raw_path == "@dark" {
            std::env::current_exe().map_err(|e| format!("can't locate dark binary: {e}"))?
        } else {
            base.join(&raw_path)
        };
        let program_args = state
            .lock()
            .expect("not poisoned")
            .runs
            .get(id)
            .ok_or("invalid run job id")?
            .args
            .clone();
        let ran = Command::new(&path)
            .args(&program_args)
            .status()
            .map_err(|e| format!("can't run {}: {e}", path.display()))?;
        let status = ran.code().unwrap_or(1);
        state.lock().expect("not poisoned").status = status;
        Ok(Value::Int(i64::from(status)))
    })?;

    let (state, root_str) = (asked.clone(), root.to_string_lossy().into_owned());
    vm.add_host_function("__dark_build_project_root", move |_| {
        let mut guard = state.lock().expect("not poisoned");
        Ok(rust_str_to_vm(&mut guard.string_arena, &root_str))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_fail", move |args| {
        eprintln!("error: {}", vm_str(args.first().ok_or("missing message")?)?);
        state.lock().expect("not poisoned").status = 1;
        Ok(Value::Int(0))
    })?;
    Ok(Build(asked))
}
