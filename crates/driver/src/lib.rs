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

/// Runs `dark build` or `dark run` with `words` after it, in the current folder; the exit status. `lib_dir` is the
/// standard library's folder unless `--lib-dir` or `DARK_LIB_DIR` names another. Every other word is the build
/// program's to read.
pub fn project(command: &str, words: &[String], lib_dir: &str) -> Result<i32, String> {
    let mut lib_dir = std::env::var("DARK_LIB_DIR").unwrap_or_else(|_| lib_dir.to_owned());
    let mut rest = Vec::new();
    let mut words = words.iter();
    while let Some(word) = words.next() {
        match word.as_str() {
            // the one option read here: the build program itself is compiled with it
            "--lib-dir" => lib_dir = words.next().ok_or("`--lib-dir` takes a folder")?.clone(),
            "--" => {
                rest.push(word.clone());
                rest.extend(words.cloned());
                break;
            }
            _ => rest.push(word.clone()),
        }
    }
    let dark = std::env::current_exe().map_err(|e| format!("can't find `dark` itself: {e}"))?;
    let mut root = std::env::current_dir().map_err(|e| format!("can't read the current folder: {e}"))?;
    // If the first positional argument before `--` is an existing directory, run the command in that project folder.
    if let Some(pos) = rest.iter().take_while(|w| w.as_str() != "--").position(|w| !w.starts_with('-')) {
        let candidate = root.join(&rest[pos]);
        if candidate.is_dir() {
            root = candidate.canonicalize().unwrap_or(candidate);
            rest.remove(pos);
        }
    }
    let program = prepare(&root)?;
    let target = dark_lang_features::target::TargetSpec::host(false).triple.llvm_string();
    let folder = root.file_name().and_then(|n| n.to_str()).unwrap_or("app");

    let mut run = Command::new(&dark);
    run.current_dir(&root)
        .arg(&program.file)
        .args(["--lib-dir", &lib_dir, "--run", program.entry, "--no-jit", "--build-host"]);
    if program.imports {
        run.arg("--sources").arg(&program.folder);
    }
    for word in [command, folder, &target].into_iter().chain(rest.iter().map(String::as_str)) {
        run.args(["--arg", word]);
    }
    let show_status = std::io::IsTerminal::is_terminal(&std::io::stderr());
    if show_status {
        let _ = write!(std::io::stderr(), "\r\x1b[2m  loading build ({command})...\x1b[0m");
        let _ = std::io::stderr().flush();
    }
    let status = run.status().map_err(|e| format!("can't run the build program: {e}"))?;
    if show_status {
        let _ = write!(std::io::stderr(), "\r\x1b[2K");
        let _ = std::io::stderr().flush();
    }
    Ok(status.code().unwrap_or(1))
}

/// What `dark` adds after a project's `build.dk`, which declares only `build`.
const MAIN: &str = r#"
__dark_toolchain :: use .toolchain.build
__dark_main :: fn(args: []str) -> i32 {
    r := __dark_toolchain.start(args)
    if !r.done {
        build(&r.w)
        __dark_toolchain.finish(&r)
    }
    return r.status
}
"#;

/// The build program as it is run.
struct Program {
    folder: PathBuf,
    file: PathBuf,
    /// The function to run.
    entry: &'static str,
    /// It imports the toolchain's file, beside it.
    imports: bool,
}

/// Lays the build program out under `build/.runner`: the toolchain's `build.dk` as it is for a folder with none, else
/// the project's, with `main` added after it (its own lines keep their numbers) and the toolchain's beside it.
fn prepare(root: &Path) -> Result<Program, String> {
    let toolchain = std::env::var("DARK_BUILD_DIR").map_or_else(|_| PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/default")), PathBuf::from);
    let read = |file: &Path| std::fs::read_to_string(file).map_err(|e| format!("can't read {}: {e}", file.display()));
    let write = |file: &Path, text: &str| std::fs::write(file, text).map_err(|e| format!("can't write {}: {e}", file.display()));
    let folder = root.join("build").join(".runner");
    let file = folder.join("build.dk");
    let beside = folder.join("toolchain");
    std::fs::create_dir_all(&beside).map_err(|e| format!("can't make {}: {e}", beside.display()))?;
    let own = root.join("build.dk");
    let default = read(&toolchain.join("build.dk"))?;
    if !own.exists() {
        write(&file, &default)?;
        return Ok(Program { folder, file, entry: "main", imports: false });
    }
    let mut text = read(&own)?;
    if text.lines().any(|l| l.strip_prefix("main").is_some_and(|r| r.trim_start().starts_with("::"))) {
        write(&file, &text)?;
        return Ok(Program { folder, file, entry: "main", imports: false });
    }
    text.push_str(MAIN);
    write(&file, &text)?;
    write(&beside.join("build.dk"), &default)?;
    Ok(Program { folder, file, entry: "__dark_main", imports: true })
}

/// One discovered test case held by the host for a test job (UI/reporting lives in Dark).
struct TestEntry {
    name: String,
    slow: bool,
    ignore: Option<String>,
    panics: Option<String>,
    elapsed_us: u64,
    detail: Option<String>,
}

/// Per-artifact isolated compilation job configured via typed enum tags from `std.build`.
#[derive(Default)]
struct CompileJob {
    mode: i64,
    opt: i64,
    safety: i64,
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
    // Test runner
    test_enabled: bool,
    test_skip_slow: bool,
    test_filter: Option<String>,
    test_bin: Option<PathBuf>,
    tests: Vec<TestEntry>,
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

/// The text of the `str` the VM passes as an address and a length.
fn text(args: &[Value], at: usize) -> Result<String, String> {
    match (args.get(at), args.get(at + 1)) {
        (Some(Value::Int(address)), Some(Value::Int(len))) => {
            // SAFETY: a `str` of the running program: its bytes, alive for the call
            let bytes = unsafe { std::slice::from_raw_parts(*address as usize as *const u8, (*len).max(0) as usize) };
            Ok(String::from_utf8_lossy(bytes).into_owned())
        }
        _ => Err("a build function takes text".to_owned()),
    }
}

fn int_arg(args: &[Value], at: usize) -> Result<i64, String> {
    match args.get(at) {
        Some(Value::Int(v)) => Ok(*v),
        _ => Err(format!("expected integer argument at index {at}")),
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

/// Registers in `vm` the typed per-job functions `std.build` declares: what a build program calls
/// on `dark` to do, in the current folder. `lib_dir` is the standard library it compiles with.
pub fn host(vm: &Vm, lib_dir: String) -> Result<Build, String> {
    let dark = std::env::current_exe().map_err(|e| format!("can't find `dark` itself: {e}"))?;
    let root = std::env::current_dir().map_err(|e| format!("can't read the current folder: {e}"))?;
    let asked = Arc::new(Mutex::new(Asked::default()));

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_new", move |_| {
        let mut guard = state.lock().expect("not poisoned");
        let id = guard.jobs.len() as i64;
        guard.jobs.push(CompileJob { opt: -1, inline_threshold: -1, frame_pointer: 1, debug_info: 1, ..Default::default() });
        Ok(Value::Int(id))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_options", move |args| {
        let id = int_arg(args, 0)? as usize;
        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        job.mode = int_arg(args, 1)?;
        job.opt = int_arg(args, 2)?;
        job.safety = int_arg(args, 3)?;
        job.fast_math_mask = int_arg(args, 4)? as u8;
        job.libs = int_arg(args, 5)?;
        job.check_only = int_arg(args, 6)? != 0;
        Ok(Value::Int(0))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_llvm", move |args| {
        let id = int_arg(args, 0)? as usize;
        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        job.lto = int_arg(args, 1)?;
        job.code_model = int_arg(args, 2)?;
        job.reloc_model = int_arg(args, 3)?;
        job.frame_pointer = int_arg(args, 4)?;
        job.debug_info = int_arg(args, 5)?;
        job.llvm_flags_mask = int_arg(args, 6)?;
        job.inline_threshold = int_arg(args, 7)?;
        Ok(Value::Int(0))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_llvm_str", move |args| {
        let id = int_arg(args, 0)? as usize;
        let slot = int_arg(args, 1)?;
        let val = text(args, 2)?;
        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        match slot {
            0 => job.cpu = Some(val),
            1 => job.tune_cpu = Some(val),
            2 => job.features.push(val),
            3 => job.passes = Some(val),
            4 => job.emit_llvm_ir = Some(val),
            5 => job.emit_asm = Some(val),
            6 => job.emit_obj = Some(val),
            7 => job.llvm_args.push(val),
            _ => {}
        }
        Ok(Value::Int(0))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_linker", move |args| {
        let id = int_arg(args, 0)? as usize;
        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        job.linker = int_arg(args, 1)?;
        job.strip = int_arg(args, 2)? != 0;
        job.static_link = int_arg(args, 3)? != 0;
        job.gc_sections = int_arg(args, 4)? != 0;
        Ok(Value::Int(0))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_link_arg", move |args| {
        let id = int_arg(args, 0)? as usize;
        let arg = text(args, 1)?;
        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        job.link_args.push(arg);
        Ok(Value::Int(0))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_target", move |args| {
        let id = int_arg(args, 0)? as usize;
        let triple = text(args, 1)?;
        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        if !triple.is_empty() {
            job.target_triple = Some(triple);
        }
        Ok(Value::Int(0))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_define", move |args| {
        let id = int_arg(args, 0)? as usize;
        let name = text(args, 1)?;
        let val = text(args, 3)?;
        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        job.defines.push((name, val));
        Ok(Value::Int(0))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_link", move |args| {
        let id = int_arg(args, 0)? as usize;
        let kind = int_arg(args, 1)?;
        let name = text(args, 2)?;
        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        job.links.push((kind, name));
        Ok(Value::Int(0))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_header", move |args| {
        let id = int_arg(args, 0)? as usize;
        let path = text(args, 1)?;
        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        job.emit_header = Some(path);
        Ok(Value::Int(0))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_doc", move |args| {
        let id = int_arg(args, 0)? as usize;
        let format = int_arg(args, 1)?;
        let check_docs = int_arg(args, 2)? != 0;
        let doctest = int_arg(args, 3)? != 0;
        let out_dir = text(args, 4)?;
        let filter = text(args, 6)?;
        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        job.doc_enabled = true;
        job.doc_format = format;
        job.doc_check = check_docs;
        job.doc_test = doctest;
        if !out_dir.is_empty() {
            job.doc_out_dir = Some(out_dir);
        }
        if !filter.is_empty() {
            job.doc_filter = Some(filter);
        }
        Ok(Value::Int(0))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_job_test", move |args| {
        let id = int_arg(args, 0)? as usize;
        let skip_slow = int_arg(args, 1)? != 0;
        let filter = text(args, 2)?;
        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        job.test_enabled = true;
        job.test_skip_slow = skip_slow;
        if !filter.is_empty() {
            job.test_filter = Some(filter);
        }
        Ok(Value::Int(0))
    })?;

    let (state, base, dark_for_test, lib_for_test) = (asked.clone(), root.clone(), dark.clone(), lib_dir.clone());
    vm.add_host_function("__dark_build_test_prepare", move |args| {
        let id = int_arg(args, 0)? as usize;
        let source = text(args, 1)?;
        let sources = text(args, 3)?;
        let bin_rel = text(args, 5)?;
        let bin_path = base.join(&bin_rel);
        let manifest_path = base.join(format!("{bin_rel}.manifest"));
        if let Some(parent) = bin_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("can't make {}: {e}", parent.display()))?;
        }

        let mut compile = Command::new(&dark_for_test);
        compile
            .arg(base.join(&source))
            .args(["--lib-dir", &lib_for_test])
            .arg("--test")
            .arg("--test-manifest")
            .arg(&manifest_path)
            .arg("-o")
            .arg(&bin_path);
        if !sources.is_empty() {
            compile.arg("--sources").arg(base.join(&sources));
        }
        {
            let guard = state.lock().expect("not poisoned");
            let job = guard.jobs.get(id).ok_or("invalid build job id")?;
            if let Some(ref f) = job.test_filter {
                compile.args(["--test-filter", f]);
            }
            if job.mode == 1 {
                compile.arg("--release");
            }
            for (name, val) in &job.defines {
                compile.args(["--define", &format!("{name}={val}")]);
            }
            for (lk, name) in &job.links {
                match lk {
                    2 => { compile.args(["--link-arg", "-framework", "--link-arg", name]); }
                    3 => { compile.args(["--link-arg", &format!("-L{name}")]); }
                    _ => { compile.args(["--link", name]); }
                }
            }
            for arg in &job.link_args {
                compile.args(["--link-arg", arg]);
            }
        }
        let ok = compile.status().map_err(|e| format!("can't run the compiler: {e}"))?.success();
        if !ok {
            let _ = std::fs::remove_file(&manifest_path);
            state.lock().expect("not poisoned").status = 1;
            return Ok(Value::Int(-1));
        }
        let raw = std::fs::read_to_string(&manifest_path).unwrap_or_default();
        let _ = std::fs::remove_file(&manifest_path);
        let mut entries = Vec::new();
        for line in raw.lines() {
            if line.is_empty() {
                continue;
            }
            let mut cols = line.splitn(4, '\t');
            let name = cols.next().unwrap_or("").to_owned();
            let slow = cols.next().unwrap_or("0") == "1";
            let ign = cols.next().unwrap_or("");
            let pan = cols.next().unwrap_or("");
            entries.push(TestEntry {
                name,
                slow,
                ignore: (!ign.is_empty()).then(|| ign.to_owned()),
                panics: (!pan.is_empty()).then(|| pan.to_owned()),
                elapsed_us: 0,
                detail: None,
            });
        }
        let count = entries.len() as i64;
        let mut guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get_mut(id).ok_or("invalid build job id")?;
        job.test_bin = Some(bin_path);
        job.tests = entries;
        Ok(Value::Int(count))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_test_meta", move |args| {
        let id = int_arg(args, 0)? as usize;
        let tidx = int_arg(args, 1)? as usize;
        let field = int_arg(args, 2)?;
        let dst_ptr = int_arg(args, 3)? as usize as *mut u8;
        let dst_cap = int_arg(args, 4)?.max(0) as usize;
        let guard = state.lock().expect("not poisoned");
        let job = guard.jobs.get(id).ok_or("invalid build job id")?;
        let t = job.tests.get(tidx).ok_or("invalid test index")?;
        if field == 3 {
            return Ok(Value::Int(i64::from(t.slow)));
        }
        let src_opt: Option<&str> = match field {
            0 => Some(t.name.as_str()),
            1 => t.ignore.as_deref(),
            2 => t.panics.as_deref(),
            4 => t.detail.as_deref(),
            _ => None,
        };
        let Some(src) = src_opt else {
            return Ok(Value::Int(-1));
        };
        let bytes = src.as_bytes();
        let n = bytes.len().min(dst_cap);
        if n > 0 && !dst_ptr.is_null() {
            // SAFETY: caller passed a valid writable slice buffer of `dst_cap` bytes
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst_ptr, n) };
        }
        Ok(Value::Int(n as i64))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_test_exec", move |args| {
        let id = int_arg(args, 0)? as usize;
        let tidx = int_arg(args, 1)? as usize;
        let (bin, panics) = {
            let guard = state.lock().expect("not poisoned");
            let job = guard.jobs.get(id).ok_or("invalid build job id")?;
            let bin = job.test_bin.clone().ok_or("test binary not compiled")?;
            let t = job.tests.get(tidx).ok_or("invalid test index")?;
            (bin, t.panics.clone())
        };
        let t0 = std::time::Instant::now();
        let out = Command::new(&bin).arg(tidx.to_string()).output();
        let elapsed_us = t0.elapsed().as_micros() as u64;
        let (passed, detail) = match out {
            Ok(o) => {
                let combined = format!(
                    "{}{}",
                    String::from_utf8_lossy(&o.stdout),
                    String::from_utf8_lossy(&o.stderr)
                );
                if let Some(expected) = panics {
                    if !o.status.success() && combined.contains(&expected) {
                        (true, None)
                    } else if o.status.success() {
                        (false, Some(format!("expected panic containing `{expected}`, but test succeeded")))
                    } else {
                        (false, Some(format!("expected panic containing `{expected}`, got:\n{}", combined.trim())))
                    }
                } else if o.status.success() {
                    (true, None)
                } else {
                    let msg = if combined.trim().is_empty() {
                        format!("exited with status {}", o.status)
                    } else {
                        combined.trim().to_owned()
                    };
                    (false, Some(msg))
                }
            }
            Err(e) => (false, Some(format!("failed to spawn test process: {e}"))),
        };
        let mut guard = state.lock().expect("not poisoned");
        if !passed {
            guard.status = 1;
        }
        if let Some(job) = guard.jobs.get_mut(id)
            && let Some(t) = job.tests.get_mut(tidx)
        {
            t.elapsed_us = elapsed_us;
            t.detail = detail;
        }
        Ok(Value::Int(i64::from(passed)))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_test_elapsed_us", move |args| {
        let id = int_arg(args, 0)? as usize;
        let tidx = int_arg(args, 1)? as usize;
        let guard = state.lock().expect("not poisoned");
        let us = guard
            .jobs
            .get(id)
            .and_then(|j| j.tests.get(tidx))
            .map(|t| t.elapsed_us as i64)
            .unwrap_or(0);
        Ok(Value::Int(us))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_test_cleanup", move |args| {
        let id = int_arg(args, 0)? as usize;
        let mut guard = state.lock().expect("not poisoned");
        if let Some(job) = guard.jobs.get_mut(id)
            && let Some(bin) = job.test_bin.take()
        {
            let _ = std::fs::remove_file(&bin);
        }
        Ok(Value::Int(0))
    })?;

    let (state, base) = (asked.clone(), root.clone());
    vm.add_host_function("__dark_build_job_compile", move |args| {
        let id = int_arg(args, 0)? as usize;
        let kind = int_arg(args, 1)?;
        let source = text(args, 2)?;
        let sources = text(args, 4)?;
        let output = text(args, 6)?;

        let mut compile = Command::new(&dark);
        compile.arg(base.join(&source)).args(["--lib-dir", &lib_dir]);

        {
            let guard = state.lock().expect("not poisoned");
            let job = guard.jobs.get(id).ok_or("invalid build job id")?;

            if job.test_enabled {
                compile.arg("--test");
                if job.test_skip_slow {
                    compile.arg("--skip-slow");
                }
                if let Some(f) = &job.test_filter {
                    compile.args(["--test-filter", f]);
                }
            } else if job.doc_enabled {
                if let Some(dir) = &job.doc_out_dir {
                    compile.arg("--doc").arg(base.join(dir));
                    match job.doc_format {
                        1 => { compile.args(["--doc-format", "md"]); }
                        2 => { compile.args(["--doc-format", "json"]); }
                        _ => { compile.args(["--doc-format", "html"]); }
                    }
                }
                if job.doc_check {
                    compile.arg("--check-docs");
                }
                if job.doc_test {
                    compile.arg("--doctest");
                    if let Some(f) = &job.doc_filter {
                        compile.args(["--doctest-filter", f]);
                    }
                }
                if job.doc_out_dir.is_none() && !job.doc_check && !job.doc_test {
                    compile.arg("--doc").arg(base.join("build/doc"));
                }
            } else if job.check_only {
                compile.arg("--check");
            } else {
                if let Some(folder) = Path::new(&output).parent()
                    && !folder.as_os_str().is_empty()
                {
                    std::fs::create_dir_all(base.join(folder))
                        .map_err(|e| format!("can't make {}: {e}", folder.display()))?;
                }
                match kind {
                    2 => { compile.arg("--emit-dylib").arg(base.join(&output)); }
                    1 => { compile.arg("--emit-obj").arg(base.join(&output)); }
                    _ => { compile.arg("-o").arg(base.join(&output)); }
                }
            }

            if !sources.is_empty() {
                compile.arg("--sources").arg(base.join(&sources));
            }

            // Build mode & opt level
            if job.mode == 1 {
                compile.arg("--release");
            }
            match job.opt {
                0 => { compile.args(["--opt", "0"]); }
                1 => { compile.args(["--opt", "2"]); }
                2 => { compile.args(["--opt", "3"]); }
                _ => {}
            }

            // Safety checks
            match job.safety {
                1 => { compile.arg("--safety-checks"); }
                2 => { compile.arg("--no-safety-checks"); }
                _ => {}
            }

            // Fast-math
            if let Some(fm) = fast_math_string(job.fast_math_mask) {
                compile.arg(format!("--fast-math={fm}"));
            }

            // Standard library prelude
            match job.libs {
                1 => { compile.args(["--lib", "core"]); }
                2 => { compile.args(["--lib", "none"]); }
                _ => {}
            }

            // Target triple
            if let Some(triple) = &job.target_triple {
                compile.args(["--target", triple]);
            }

            // Extra LLVM emission & pipeline options
            if let Some(p) = &job.passes {
                compile.args(["--pipeline", p]);
            }
            if let Some(ll) = &job.emit_llvm_ir {
                compile.arg("--emit-llvm").arg(base.join(ll));
            }
            if let Some(s) = &job.emit_asm {
                compile.arg("--emit-asm").arg(base.join(s));
            }
            if let Some(o) = &job.emit_obj {
                compile.arg("--emit-obj").arg(base.join(o));
            }
            if let Some(hdr) = &job.emit_header {
                compile.arg("--emit-header").arg(base.join(hdr));
            }

            // LLVM backend options forwarded via `DARK_LLVM_OPTS`
            let mut llvm_opts = Vec::new();
            if job.inline_threshold >= 0 {
                llvm_opts.push(format!("-inline-threshold={}", job.inline_threshold));
            }
            let vec_loops = job.llvm_flags_mask & 3;
            if vec_loops == 1 { llvm_opts.push("-vectorize-loops=true".to_owned()); }
            else if vec_loops == 2 { llvm_opts.push("-vectorize-loops=false".to_owned()); }
            let vec_slp = (job.llvm_flags_mask >> 2) & 3;
            if vec_slp == 1 { llvm_opts.push("-vectorize-slp=true".to_owned()); }
            else if vec_slp == 2 { llvm_opts.push("-vectorize-slp=false".to_owned()); }
            if job.llvm_flags_mask & 128 != 0 {
                llvm_opts.push("-function-sections".to_owned());
            }
            if job.llvm_flags_mask & 256 != 0 {
                llvm_opts.push("-data-sections".to_owned());
            }
            llvm_opts.extend(job.llvm_args.iter().cloned());
            if !llvm_opts.is_empty() {
                compile.env("DARK_LLVM_OPTS", llvm_opts.join(" "));
            }

            // Defines
            for (name, val) in &job.defines {
                compile.args(["--define", &format!("{name}={val}")]);
            }

            // Linker selection & typed linker flags
            match job.linker {
                1 => { compile.args(["--link-arg", "-fuse-ld=lld"]); }
                2 => { compile.args(["--link-arg", "-fuse-ld=mold"]); }
                3 => { compile.args(["--link-arg", "-fuse-ld=gold"]); }
                _ => {}
            }
            if job.strip {
                compile.args(["--link-arg", "-Wl,-S"]);
            }
            if job.static_link {
                compile.args(["--link-arg", "-static"]);
            }
            if job.gc_sections {
                if cfg!(target_os = "macos") {
                    compile.args(["--link-arg", "-Wl,-dead_strip"]);
                } else {
                    compile.args(["--link-arg", "-Wl,--gc-sections"]);
                }
            }
            for (lk, name) in &job.links {
                match lk {
                    2 => {
                        compile.args(["--link-arg", "-framework"]);
                        compile.args(["--link-arg", name]);
                    }
                    3 => {
                        compile.args(["--link-arg", &format!("-L{name}")]);
                    }
                    _ => {
                        compile.args(["--link", name]);
                    }
                }
            }
            for arg in &job.link_args {
                compile.args(["--link-arg", arg]);
            }
        }

        let built = compile.status().map_err(|e| format!("can't run the compiler: {e}"))?.success();
        if !built {
            eprintln!("error: `{source}` did not build");
            state.lock().expect("not poisoned").status = 1;
        }
        Ok(Value::Int(i64::from(built)))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_run_new", move |_| {
        let mut guard = state.lock().expect("not poisoned");
        let id = guard.runs.len() as i64;
        guard.runs.push(RunJob::default());
        Ok(Value::Int(id))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_run_arg", move |args| {
        let id = int_arg(args, 0)? as usize;
        let arg = text(args, 1)?;
        let mut guard = state.lock().expect("not poisoned");
        let run = guard.runs.get_mut(id).ok_or("invalid run job id")?;
        run.args.push(arg);
        Ok(Value::Int(0))
    })?;

    let (state, base) = (asked.clone(), root.clone());
    vm.add_host_function("__dark_build_run_exec", move |args| {
        let id = int_arg(args, 0)? as usize;
        let path = base.join(text(args, 1)?);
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

    let base = root;
    vm.add_host_function("__dark_build_exists", move |args| {
        let p = base.join(text(args, 0)?);
        Ok(Value::Int(i64::from(p.exists())))
    })?;

    let state = asked.clone();
    vm.add_host_function("__dark_build_fail", move |args| {
        eprintln!("error: {}", text(args, 0)?);
        state.lock().expect("not poisoned").status = 1;
        Ok(Value::Int(0))
    })?;
    Ok(Build(asked))
}
