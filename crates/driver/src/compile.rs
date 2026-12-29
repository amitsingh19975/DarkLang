//! In-process compilation engine for `dark-lang-driver`: runs `Frontend`, `lower`, and `compile_aot`
//! directly in the same process as the build VM, streaming compiler pipeline and intercept events over
//! bidirectional `mpsc` channels with zero child `dark` subprocess spawns.

use crate::test_worker::{self, TestReport, TestRequest};
use std::ffi::{CString, c_char};
use std::path::Path;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender};

use dark_lang_diagnostics::consumer::{ColorChoice, ErrorTrackingConsumer, StreamConsumer};
use dark_lang_dil::vm::{Value, Vm};
use dark_lang_frontend::comptime::value::CtValue;
use dark_lang_frontend::ids::{EntityId, FileId};
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::syntax::NodeKind as K;
use dark_lang_frontend::types::header::Header;
use dark_lang_frontend::types::ty::Type;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{EntityStage, FileStage, UnitId};
use dark_lang_frontend::workspace::{BuildConfig, BuildMode, OptLevel, Workspace};

use crate::{CompileJob, HostEvent, HostReply, Program, TestEntry, fast_math_string, host};

/// Collects all `.dk` files in `dir` except optional `entry`, `build.dk`, and `pkg.dk`.
pub(crate) fn package_files(dir: &Path, entry: Option<&Path>) -> std::io::Result<Vec<(String, String)>> {
    let entry = entry.map(std::fs::canonicalize).transpose()?;
    let mut found = Vec::new();
    let mut pending = vec![(dir.to_path_buf(), String::new())];
    while let Some((folder, prefix)) = pending.pop() {
        for item in std::fs::read_dir(&folder)? {
            let at = item?.path();
            let Some(name) = at.file_name().and_then(|n| n.to_str()).map(str::to_owned) else {
                continue;
            };
            if at.is_dir() {
                if !name.starts_with('.') && !matches!(name.as_str(), "build" | "tests" | "deps") {
                    pending.push((at, format!("{prefix}{name}/")));
                }
            } else if name.ends_with(".dk")
                && !(prefix.is_empty() && matches!(name.as_str(), "build.dk" | "pkg.dk"))
                && entry.as_ref().is_none_or(|e| std::fs::canonicalize(&at).ok().as_ref() != Some(e))
            {
                found.push((format!("{prefix}{name}"), std::fs::read_to_string(&at)?));
            }
        }
    }
    found.sort();
    Ok(found)
}

fn declares_entry(text: &str, name: &str) -> bool {
    text.lines().any(|line| {
        line.strip_prefix(name)
            .map(str::trim_start)
            .and_then(|rest| rest.strip_prefix("::"))
            .is_some_and(|rest| rest.trim_start().starts_with("fn"))
    })
}

pub(crate) fn make_c_argv(prog: &str, run_args: &[String]) -> (Vec<CString>, Vec<*const c_char>) {
    let mut cstrings = Vec::with_capacity(1 + run_args.len());
    cstrings.push(CString::new(prog.replace('\0', "")).unwrap_or_default());
    for a in run_args {
        cstrings.push(CString::new(a.replace('\0', "")).unwrap_or_default());
    }
    let ptrs = cstrings.iter().map(|s| s.as_ptr()).collect();
    (cstrings, ptrs)
}

pub(crate) fn exec_build_vm(
    built: dark_lang_dil::builder::Built,
    entry_sym: &str,
    name: &str,
    program: &Program,
    root: &Path,
    lib_dir: &str,
    run_args: &[String],
    needs_vm_lower: bool,
    save_cache_fp: Option<&str>,
) -> Result<i32, String> {
    let vm = Vm::new();
    let build = host(&vm, root.to_path_buf(), lib_dir.to_owned())?;
    let mut built = built;
    if needs_vm_lower {
        dark_lang_frontend::profile::span("driver.runner_vm_lower", || {
            vm.prepare_comptime_built(&mut built)
        })
        .map_err(|e| format!("the build program failed to lower for the VM:\n{e}"))?;
    }
    if let Some(fp) = save_cache_fp
        && !crate::cache::is_disabled()
    {
        let encoded = dark_lang_frontend::profile::span("driver.runner_dilb_encode", || {
            dark_lang_dil::parser::ir::binary::encode_module(&built.ctx, &built.module)
        });
        match encoded {
            Ok(bytes) => crate::cache::save_runner_dilb(root, fp, entry_sym, &bytes),
            Err(_) => crate::cache::save_runner_dil(root, fp, entry_sym, &built.text()),
        }
    }
    dark_lang_frontend::profile::span("driver.runner_vm_load", || {
        vm.add_prelowered_comptime_built(built, name)
    })
    .map_err(|e| format!("the build program failed to load into the VM:\n{e}"))?;

    let prog_display = program.file.to_string_lossy();
    let (_cstrings, ptrs) = make_c_argv(&prog_display, run_args);
    let values = [
        Value::Int(ptrs.len() as i64),
        Value::Int(ptrs.as_ptr() as usize as i64),
    ];
    match dark_lang_frontend::profile::span("driver.runner_vm_exec", || {
        vm.call_traced(entry_sym, &values)
    }) {
        Ok(value) => {
            let asked = build.status();
            let own = match value {
                Value::Int(i) => i32::try_from(i).unwrap_or(1),
                _ => 0,
            };
            Ok(if asked != 0 { asked } else { own })
        }
        Err(e) => {
            eprintln!("{}", e.render());
            Ok(101)
        }
    }
}

/// Compiles and executes the project's build program (`build.dk`) in-process on the DIL VM,
/// using the Level 2 DIL runner cache (`build/.runner/build.dil`) when inputs are unchanged.
pub(crate) fn run_build_program_in_process(
    program: &Program,
    root: &Path,
    lib_dir: &str,
    run_args: &[String],
) -> Result<i32, String> {
    let name = program
        .file
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("build.dk");

    // Level 2 cache: reuse pre-lowered binary DIL (`DILB`) of `build.dk` when `dark` exe,
    // `build.dk`, and `std` are unchanged (zero text lex/parse, zero VM_LOWER passes).
    let (runner_fp, cached_bin, cached_txt) =
        dark_lang_frontend::profile::span("driver.runner_cache_lookup", || {
            let fp = crate::cache::runner_fingerprint(&program.file, program.entry, lib_dir);
            let bin = crate::cache::load_runner_dilb(root, &fp);
            let txt = if bin.is_none() {
                crate::cache::load_runner_dil(root, &fp)
            } else {
                None
            };
            (fp, bin, txt)
        });
    if let Some((entry_sym, dilb_bytes)) = cached_bin {
        let ctx = Arc::new(dark_lang_dil::parser::ir::context::Context::new());
        let decoded = dark_lang_frontend::profile::span("driver.runner_dilb_decode", || {
            dark_lang_dil::parser::ir::binary::decode_module(&ctx, &dilb_bytes)
        });
        if let Ok(module) = decoded {
            let built = dark_lang_dil::builder::Built { ctx, module };
            return exec_build_vm(built, &entry_sym, name, program, root, lib_dir, run_args, false, None);
        }
    }
    if let Some((entry_sym, dil_text)) = cached_txt {
        let ctx = Arc::new(dark_lang_dil::parser::ir::context::Context::new());
        let parsed = dark_lang_frontend::profile::span("driver.runner_dil_parse", || {
            dark_lang_dil::vm::parse_module(&ctx, &dil_text, name)
        });
        if let Ok(module) = parsed {
            let built = dark_lang_dil::builder::Built { ctx, module };
            return exec_build_vm(built, &entry_sym, name, program, root, lib_dir, run_args, false, None);
        }
    }

    let consumer = Arc::new(ErrorTrackingConsumer::new(StreamConsumer::stderr(ColorChoice::Auto)));
    let mut fe = Frontend::new(consumer.clone());
    fe.set_build_config(BuildConfig::host());
    fe.allow_project_code();

    let std_pkg = fe.add_package("std");
    let std_files = dark_lang_frontend::profile::span("driver.add_std_dir", || {
        fe.add_dir(std_pkg, &Path::new(lib_dir).join("std"))
    })
    .map_err(|e| format!("can't read the library `std` in {lib_dir}: {e}"))?;
    let mut ws = Workspace::std(std_pkg);
    // Register `std/core/syntax.dk` explicitly so the frontend skips scanning all 70+ `std` files for `fn.syntax`.
    let syntax_fid = std_files.iter().copied().find(|&fid| {
        fe.session.sources.get(fid).text.id().replace('\\', "/") == "core/syntax.dk"
    });
    if let Some(sf) = syntax_fid {
        ws.syntax_files.push((sf, true));
    }
    fe.set_workspace(ws);

    let mut text = std::fs::read_to_string(&program.file)
        .map_err(|e| format!("can't read {}: {e}", program.file.display()))?;
    text.push_str(&format!(
        "\nuse std.start.{{ startProgram }}\n__start :: fn(argc: i32, argv: u64) -> i32 = startProgram({}, argc, argv)\n",
        program.entry
    ));

    let app = fe.add_package("app");
    if let Some(parent) = program.file.parent()
        && !parent.as_os_str().is_empty()
        && parent.exists()
    {
        dark_lang_clang_import::add_default_search_dir(parent);
    }
    let prog_file = fe.add_file(app, name, text);

    if let Some(sf) = syntax_fid {
        let gkey = fe.key(UnitId::File(sf), FileStage::Grammar);
        if let Outcome::Stuck(report) = fe.run(&[gkey]) {
            return Err(format!("std syntax failed: {report:?}"));
        }
    }
    // Only import `prog_file` (pulls in only the `std` modules transitively used by `build.dk`).
    let prog_import = fe.key(UnitId::File(prog_file), FileStage::Imported);
    if let Outcome::Stuck(report) = fe.run(&[prog_import]) {
        return Err(format!("the build program is stuck: {report:?}"));
    }
    fe.check_type_decls(&[prog_file]);
    let bodies: Vec<_> = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .filter(|&e| {
            let entity = fe.session.entities.get(e);
            entity.file == prog_file && matches!(entity.kind, EntityKind::Function(_) | EntityKind::Extension)
        })
        .map(|e| fe.key(UnitId::Entity(e), EntityStage::Body))
        .collect();
    if let Outcome::Stuck(report) = fe.run(&bodies) {
        return Err(format!("the build program is stuck: {report:?}"));
    }
    for run in fe.top_level_runs(prog_file) {
        if consumer.seen_error() {
            break;
        }
        let key = fe.key(UnitId::Entity(run), EntityStage::Runnable);
        if let Outcome::Stuck(report) = fe.run(&[key]) {
            return Err(format!("the build program is stuck: {report:?}"));
        }
    }
    if consumer.seen_error() {
        return Ok(1);
    }

    let entry = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let entity = fe.session.entities.get(e);
            entity.file == prog_file
                && matches!(entity.kind, EntityKind::Function(_))
                && entity.name.is_some_and(|n| fe.session.stores.identifiers().get(n) == "__start")
        })
        .ok_or_else(|| "the build program has no `__start` entrypoint".to_owned())?;

    let lowered = dark_lang_frontend::lower::lower(&mut fe, &[entry])?;
    if consumer.seen_error() {
        return Ok(1);
    }

    let entry_sym = lowered.roots[0].1.clone();
    exec_build_vm(
        lowered.built,
        &entry_sym,
        name,
        program,
        root,
        lib_dir,
        run_args,
        true,
        Some(&runner_fp),
    )
}

/// A typed key-value option passed from `build.dk` to a package's `pkg.dk` `Options` struct.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct PkgOptionValue {
    pub key: String,
    pub kind: u8, // 0 = str, 1 = bool, 2 = i64
    pub text_val: String,
    pub int_val: i64,
    pub bool_val: bool,
}

/// Snapshot of a `CompileJob`'s configuration passed to the in-process compiler thread.
#[derive(Clone)]
pub(crate) struct JobConfig {
    pub mode: i64,
    pub opt: i64,
    pub safety: i64,
    pub verify: i64,
    pub verify_unused: bool,
    pub unproven: i64,
    /// `ContractMode`: 0 checks them, 1 leaves them out.
    pub contracts: i64,
    pub fast_math_mask: u8,
    pub libs: i64,
    pub check_only: bool,
    pub target_triple: Option<String>,
    pub emit_llvm_ir: Option<String>,
    pub emit_asm: Option<String>,
    pub emit_obj: Option<String>,
    pub strip: bool,
    pub static_link: bool,
    pub gc_sections: bool,
    pub link_libc: Option<bool>,
    pub sysroot: Option<String>,
    pub links: Vec<(i64, String)>,
    pub link_args: Vec<String>,
    pub llvm_args: Vec<String>,
    pub defines: Vec<(String, String)>,
    pub doc_enabled: bool,
    pub doc_format: i64,
    pub doc_check: bool,
    pub doc_test: bool,
    pub doc_out_dir: Option<String>,
    pub doc_filter: Option<String>,
    pub test_filter: Option<String>,
    pub subscribe_mask: i64,
    pub preludes_cleared: bool,
    pub added_preludes: Vec<String>,
    pub removed_preludes: Vec<String>,
    pub extra_files: Vec<(String, String)>,
    pub syntax_files: Vec<(String, String, bool)>,
    pub extra_modules: Vec<(String, String)>,
    pub deps: Vec<(String, crate::git::DepOrigin)>,
    pub registry: Option<String>,
    pub dep_permissions: Vec<(String, u8, String)>,
    pub dep_options: std::collections::HashMap<String, Vec<PkgOptionValue>>,
    pub dep_trusted: std::collections::HashMap<String, bool>,
    pub c_libs: Vec<crate::clib::CLibSpec>,
    pub swift_libs: Vec<crate::clib::SwiftLibSpec>,
    pub pkg_configs: Vec<String>,
}

impl JobConfig {
    pub(crate) fn default_for_inspect() -> Self {
        Self::from_job(&CompileJob::default())
    }

    pub fn from_job(job: &CompileJob) -> Self {
        Self {
            mode: job.mode,
            opt: job.opt,
            safety: job.safety,
            verify: job.verify,
            verify_unused: job.verify_unused,
            unproven: job.unproven,
            contracts: job.contracts,
            fast_math_mask: job.fast_math_mask,
            libs: job.libs,
            check_only: job.check_only,
            target_triple: job.target_triple.clone(),
            emit_llvm_ir: job.emit_llvm_ir.clone(),
            emit_asm: job.emit_asm.clone(),
            emit_obj: job.emit_obj.clone(),
            strip: job.strip,
            static_link: job.static_link,
            gc_sections: job.gc_sections,
            link_libc: job.link_libc,
            sysroot: job.sysroot.clone(),
            links: job.links.clone(),
            link_args: job.link_args.clone(),
            llvm_args: job.llvm_args.clone(),
            defines: job.defines.clone(),
            doc_enabled: job.doc_enabled,
            doc_format: job.doc_format,
            doc_check: job.doc_check,
            doc_test: job.doc_test,
            doc_out_dir: job.doc_out_dir.clone(),
            doc_filter: job.doc_filter.clone(),
            test_filter: job.test_filter.clone(),
            subscribe_mask: job.subscribe_mask,
            preludes_cleared: job.preludes_cleared,
            added_preludes: job.added_preludes.clone(),
            removed_preludes: job.removed_preludes.clone(),
            extra_files: job.extra_files.clone(),
            syntax_files: job.syntax_files.clone(),
            extra_modules: job.extra_modules.clone(),
            deps: job.deps.clone(),
            registry: job.registry.clone(),
            dep_permissions: job.dep_permissions.clone(),
            dep_options: job.dep_options.clone(),
            dep_trusted: job.dep_trusted.clone(),
            c_libs: job.c_libs.clone(),
            swift_libs: job.swift_libs.clone(),
            pkg_configs: job.pkg_configs.clone(),
        }
    }

    pub(crate) fn build_config(&self, is_test: bool) -> Result<(BuildConfig, Option<dark_lang_features::target::TargetSpec>), String> {
        let mut build = BuildConfig::host();
        let target_spec = if let Some(ref spec) = self.target_triple {
            let parsed: dark_lang_features::target::TargetSpec = spec.parse().map_err(|e| format!("{e}"))?;
            build.link_libc = BuildConfig::default_link_libc(&parsed);
            build.target = parsed.clone();
            Some(parsed)
        } else {
            None
        };
        if is_test {
            build.mode = BuildMode::Test;
            build.safety_checks = true;
            if self.mode == 1 {
                build.opt = OptLevel::Speed;
            }
        } else if self.mode == 1 {
            build.mode = BuildMode::Release;
            build.opt = OptLevel::Speed;
            build.safety_checks = BuildConfig::default_safety_checks(BuildMode::Release);
        } else if self.mode == 2 {
            build.mode = BuildMode::Profile;
        }
        if !is_test {
            match self.safety {
                1 => build.safety_checks = true,
                2 => build.safety_checks = false,
                _ => {}
            }
        }
        build.verify = match self.verify {
            1 => dark_lang_frontend::workspace::Verify::All,
            2 => dark_lang_frontend::workspace::Verify::Off,
            _ => dark_lang_frontend::workspace::Verify::Contracts,
        };
        build.verify_unused = self.verify_unused;
        build.contracts = self.contracts != 1;
        build.unproven = match self.unproven {
            1 => dark_lang_frontend::workspace::Unproven::Warn,
            2 => dark_lang_frontend::workspace::Unproven::Error,
            _ => dark_lang_frontend::workspace::Unproven::Ignore,
        };
        if crate::cache::is_disabled() {
            build.proof_cache = None;
        }
        if let Some(link_libc) = self.link_libc {
            build.link_libc = link_libc;
        }
        if let Some(fm) = fast_math_string(self.fast_math_mask) {
            build.fast_math = dark_lang_dil::parser::dialects::arith::fastmath::parse(&fm)
                .map_err(|e| format!("invalid fast-math `{fm}`: {e}"))?;
        }
        Ok((build, target_spec))
    }

    fn collect_link_args(&self) -> (Vec<String>, Vec<String>) {
        let mut link_libs = Vec::new();
        let mut link_args = Vec::new();
        if self.link_libc == Some(false) {
            link_args.push("-nodefaultlibs".to_owned());
        }
        if self.strip {
            link_args.push("-Wl,-S".to_owned());
        }
        if self.static_link {
            link_args.push("-static".to_owned());
        }
        if let Some(ref sr) = self.sysroot
            && !sr.is_empty()
        {
            link_args.push(format!("--sysroot={sr}"));
        }
        if self.gc_sections {
            if target_is_apple(self.target_triple.as_deref()) {
                link_args.push("-Wl,-dead_strip".to_owned());
            } else {
                link_args.push("-Wl,--gc-sections".to_owned());
            }
        }
        for (lk, name) in &self.links {
            match lk {
                2 => {
                    link_args.push("-framework".to_owned());
                    link_args.push(name.clone());
                }
                3 => link_args.push(format!("-L{name}")),
                _ => link_libs.push(name.clone()),
            }
        }
        link_args.extend(self.link_args.iter().cloned());
        (link_libs, link_args)
    }

    fn opt_level(&self) -> u8 {
        match self.opt {
            0 => 0,
            1 => 2,
            2 => 3,
            _ => if self.mode == 1 { 3 } else { 0 },
        }
    }
}

fn setup_frontend(
    cfg: &JobConfig,
    lib_dir: &str,
    is_test: bool,
    allow_project_code: bool,
    consumer: Arc<ErrorTrackingConsumer>,
) -> Result<(Frontend, Vec<FileId>, Option<dark_lang_features::target::TargetSpec>, DepArtifacts), String> {
    let mut fe = Frontend::new(consumer);
    let (build, target_spec) = cfg.build_config(is_test)?;
    fe.set_build_config(build);
    for (k, v) in &cfg.defines {
        fe.define(k, CtValue::Bytes(v.as_bytes().into()));
    }
    if allow_project_code {
        fe.allow_project_code();
    }
    let mut files = Vec::new();
    let mut std_artifacts = DepArtifacts::default();
    match cfg.libs {
        1 => {
            fe.set_workspace(Workspace::bare());
        }
        _ => {
            let std_dir = Path::new(lib_dir).join("std");
            let std_setup = crate::pkg::load_std_pkg_setup(cfg, lib_dir)?;
            let std = fe.add_package("std");
            fe.set_workspace(Workspace::std(std));
            apply_pkg_setup_to_package(
                &mut fe,
                std,
                "std",
                &std_dir,
                &std_setup,
                true,
                &mut files,
                &mut std_artifacts,
            )?;
        }
    }
    Ok((fe, files, target_spec, std_artifacts))
}

/// Computes the final automatic prelude list from `std/pkg.dk` preludes, dependency-exported preludes
/// (`p.addPrelude(...)`), and root workspace overrides (`w.addPrelude`, `w.removePrelude`, `w.clearPreludes`).
fn apply_effective_preludes(
    fe: &mut Frontend,
    cfg: &JobConfig,
    std_preludes: &[String],
    pkg_preludes: &[String],
) {
    let mut effective: Vec<String> = Vec::new();
    let mut push_unique = |p: &str| {
        if !effective.iter().any(|e| e == p) {
            effective.push(p.to_owned());
        }
    };
    if !cfg.preludes_cleared {
        for p in std_preludes {
            push_unique(p);
        }
        for p in pkg_preludes {
            push_unique(p);
        }
    }
    for p in &cfg.added_preludes {
        push_unique(p);
    }
    effective.retain(|p| !cfg.removed_preludes.contains(p));
    fe.session.workspace.preludes = Some(effective);
}

/// Parses and compiles every registered `addSyntax(...)` file to `FileStage::Grammar` in order,
/// blocking before any other package or application file is parsed.
fn compile_syntax_files_blocking(fe: &mut Frontend) -> Result<(), String> {
    let syntax_files = fe.session.workspace.syntax_files.clone();
    for (f, _) in syntax_files {
        let key = fe.key(UnitId::File(f), FileStage::Grammar);
        if let Outcome::Stuck(report) = fe.run(&[key]) {
            return Err(format!("syntax file compilation is stuck: {report:?}"));
        }
    }
    Ok(())
}

/// Adds any manually registered `.dk` files (`addFile`), priority syntax files (`addSyntax`),
/// and globbed module directories (`addModule`) to `app`.
fn add_extra_sources(
    fe: &mut Frontend,
    app: dark_lang_frontend::ids::PackageId,
    root: &Path,
    cfg: &JobConfig,
    files: &mut Vec<FileId>,
) -> Result<(), String> {
    for (file_rel, mod_name, prelude) in &cfg.syntax_files {
        let file_path = root.join(file_rel);
        let content = std::fs::read_to_string(&file_path)
            .map_err(|e| format!("can't read syntax file `{}`: {e}", file_path.display()))?;
        let virtual_rel = if mod_name.is_empty() {
            file_rel.replace('\\', "/")
        } else {
            let mut p = mod_name.replace('.', "/");
            if !p.ends_with(".dk") {
                p.push_str(".dk");
            }
            p
        };
        let fid = fe.add_file(app, &virtual_rel, content);
        fe.add_syntax_file(fid, *prelude);
        files.push(fid);
    }
    for (dir_rel, mount_name) in &cfg.extra_modules {
        let dir_path = root.join(dir_rel);
        let prefix = if mount_name.is_empty() {
            dir_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_owned()
        } else {
            mount_name.replace('.', "/")
        };
        let added = if prefix.is_empty() {
            fe.add_dir(app, &dir_path)
        } else {
            fe.add_dir_under(app, &prefix, &dir_path)
        }
        .map_err(|e| format!("can't read module directory `{}`: {e}", dir_path.display()))?;
        files.extend(added);
    }
    for (file_rel, mod_name) in &cfg.extra_files {
        let file_path = root.join(file_rel);
        let content = std::fs::read_to_string(&file_path)
            .map_err(|e| format!("can't read source file `{}`: {e}", file_path.display()))?;
        let virtual_rel = if mod_name.is_empty() {
            file_rel.clone()
        } else {
            let mut p = mod_name.replace('.', "/");
            if !p.ends_with(".dk") {
                p.push_str(".dk");
            }
            p
        };
        files.push(fe.add_file(app, &virtual_rel, content));
    }
    Ok(())
}

#[derive(Default)]
struct DepArtifacts {
    links: Vec<(i64, String)>,
    preludes: Vec<String>,
    c_libs: Vec<crate::clib::CLibSpec>,
    pkg_configs: Vec<String>,
}

fn target_is_apple(target_triple: Option<&str>) -> bool {
    match target_triple {
        Some(t) if !t.is_empty() => {
            t.contains("apple") || t.contains("darwin") || t.contains("macos") || t.contains("ios")
        }
        _ => cfg!(target_os = "macos"),
    }
}

/// Builds all declared C/C++/ObjC/Swift libraries and resolves `pkg-config` entries, registering
/// their header search directories with `dark_lang_clang_import` (for `use @c(...)` / `@cpp` / `@objc`)
/// and returning `(extra_link_libs, extra_link_args)` for the AOT linker.
#[allow(clippy::too_many_arguments)]
fn prepare_native_libs(
    root: &Path,
    is_release: bool,
    target_triple: Option<&str>,
    sysroot: Option<&str>,
    root_c_libs: &[crate::clib::CLibSpec],
    dep_c_libs: &[crate::clib::CLibSpec],
    root_swift_libs: &[crate::clib::SwiftLibSpec],
    dep_swift_libs: &[crate::clib::SwiftLibSpec],
    root_pkg_configs: &[String],
    dep_pkg_configs: &[String],
) -> Result<(Vec<String>, Vec<String>), String> {
    let mut link_libs = Vec::new();
    let mut link_args = Vec::new();

    if let Some(sr) = sysroot
        && !sr.is_empty()
    {
        let usr_inc = Path::new(sr).join("usr").join("include");
        if usr_inc.is_dir() {
            dark_lang_clang_import::add_default_search_dir(&usr_inc);
        }
    }

    let is_apple = target_is_apple(target_triple);
    for spec in root_c_libs.iter().chain(dep_c_libs.iter()) {
        let (archive_opt, include_dirs) =
            crate::clib::build_c_library(root, spec, is_release, target_triple, sysroot)?;
        for dir in &include_dirs {
            dark_lang_clang_import::add_default_search_dir(dir);
        }
        if let Some(archive) = archive_opt {
            link_args.push(archive.to_string_lossy().into_owned());
            let has_objcxx = spec.sources.iter().any(|s| s.ends_with(".mm"));
            if spec.cpp || has_objcxx {
                let cpp_lib = if is_apple { "c++" } else { "stdc++" };
                if !link_libs.iter().any(|l| l == cpp_lib) {
                    link_libs.push(cpp_lib.to_owned());
                }
            }
        }
        for fw in &spec.frameworks {
            link_args.push("-framework".to_owned());
            link_args.push(fw.clone());
        }
    }

    for spec in root_swift_libs.iter().chain(dep_swift_libs.iter()) {
        let (archive, header_dir) =
            crate::clib::build_swift_library(root, spec, is_release, target_triple)?;
        dark_lang_clang_import::add_default_search_dir(&header_dir);
        link_args.push(archive.to_string_lossy().into_owned());
        for fw in &spec.frameworks {
            link_args.push("-framework".to_owned());
            link_args.push(fw.clone());
        }
    }

    for name in root_pkg_configs.iter().chain(dep_pkg_configs.iter()) {
        let (include_dirs, pc_libs, pc_args) =
            crate::clib::resolve_pkg_config(name, target_triple, sysroot)?;
        for dir in &include_dirs {
            dark_lang_clang_import::add_default_search_dir(dir);
        }
        link_libs.extend(pc_libs);
        link_args.extend(pc_args);
    }

    Ok((link_libs, link_args))
}

fn resolve_deps_if_any(
    root: &Path,
    cfg: &JobConfig,
    lib_dir: &str,
) -> Result<Vec<crate::pkg::ResolvedDep>, String> {
    if cfg.deps.is_empty() {
        return Ok(Vec::new());
    }
    crate::pkg::resolve_and_setup_deps(root, cfg, lib_dir, false)
}

fn collect_dep_native_specs(
    resolved: &[crate::pkg::ResolvedDep],
) -> (Vec<crate::clib::CLibSpec>, Vec<crate::clib::SwiftLibSpec>, Vec<String>) {
    let mut c_libs = Vec::new();
    let mut swift_libs = Vec::new();
    let mut pkg_configs = Vec::new();
    for dep in resolved {
        c_libs.extend(dep.setup.c_libs.iter().cloned());
        swift_libs.extend(dep.setup.swift_libs.iter().cloned());
        pkg_configs.extend(dep.setup.pkg_configs.iter().cloned());
    }
    (c_libs, swift_libs, pkg_configs)
}

/// Computes a deterministic Level 1 build fingerprint covering compiler binary, `JobConfig`,
/// `std` sources, entry & package `.dk` files, extra files/modules, resolved dependencies,
/// compiled C archives, and `pkg-config` flags.
#[allow(clippy::too_many_arguments)]
fn compute_build_fingerprint(
    cfg: &JobConfig,
    root: &Path,
    lib_dir: &str,
    kind: i64,
    is_test: bool,
    src_path: &Path,
    sources_rel: &str,
    output_rel: &str,
    resolved_deps: &[crate::pkg::ResolvedDep],
    native_link_libs: &[String],
    native_link_args: &[String],
) -> Result<String, String> {
    let mut fp = crate::cache::Fingerprint::new();
    fp.update_compiler_identity();
    fp.update_i64(kind);
    fp.update_bool(is_test);
    fp.update_str(sources_rel);
    fp.update_str(output_rel);
    fp.update_job_config(cfg);
    fp.update_dir_dk_stat(&Path::new(lib_dir).join("std"));
    fp.update_file_content(src_path);

    // Local C/C++ headers sitting next to the entry file (used by relative `use @c(...)`).
    if let Some(parent) = src_path.parent()
        && let Ok(entries) = std::fs::read_dir(parent)
    {
        let mut hdrs: Vec<_> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && matches!(
                        p.extension().and_then(|e| e.to_str()),
                        Some("h" | "hpp" | "hh" | "hxx")
                    )
            })
            .collect();
        hdrs.sort();
        fp.update_u64(hdrs.len() as u64);
        for h in hdrs {
            fp.update_file_stat(&h);
        }
    }

    if !sources_rel.is_empty() {
        let sdir = root.join(sources_rel);
        let pkg = package_files(&sdir, Some(src_path))
            .map_err(|e| format!("can't read package in {}: {e}", sdir.display()))?;
        fp.update_u64(pkg.len() as u64);
        for (rel, content) in pkg {
            fp.update_str(&rel);
            fp.update_str(&content);
        }
    }

    fp.update_u64(cfg.extra_files.len() as u64);
    for (file_rel, mod_name) in &cfg.extra_files {
        fp.update_str(mod_name);
        fp.update_file_content(&root.join(file_rel));
    }
    fp.update_u64(cfg.syntax_files.len() as u64);
    for (file_rel, mod_name, prelude) in &cfg.syntax_files {
        fp.update_str(mod_name);
        fp.update_bool(*prelude);
        fp.update_file_content(&root.join(file_rel));
    }
    fp.update_u64(cfg.extra_modules.len() as u64);
    for (dir_rel, mount_name) in &cfg.extra_modules {
        fp.update_str(mount_name);
        fp.update_dir_dk_stat(&root.join(dir_rel));
    }

    fp.update_u64(resolved_deps.len() as u64);
    for dep in resolved_deps {
        fp.update_str(&dep.name);
        fp.update_dir_dk_stat(&dep.dir);
        let pkg_dk = dep.dir.join("pkg.dk");
        if pkg_dk.is_file() {
            fp.update_file_content(&pkg_dk);
        }
        fp.update_u64(dep.setup.defines.len() as u64);
        for (k, v) in &dep.setup.defines {
            fp.update_str(k);
            fp.update_str(v);
        }
        fp.update_u64(dep.setup.links.len() as u64);
        for (k, v) in &dep.setup.links {
            fp.update_i64(*k);
            fp.update_str(v);
        }
        fp.update_u64(dep.setup.sources.len() as u64);
        for (m, t) in &dep.setup.sources {
            fp.update_str(m);
            fp.update_str(t);
        }
        fp.update_u64(dep.setup.preludes.len() as u64);
        for p in &dep.setup.preludes {
            fp.update_str(p);
        }
    }

    fp.update_u64(native_link_libs.len() as u64);
    for l in native_link_libs {
        fp.update_str(l);
    }
    fp.update_u64(native_link_args.len() as u64);
    for a in native_link_args {
        fp.update_str(a);
        let p = Path::new(a);
        if p.is_file() {
            fp.update_file_stat(p);
        }
    }

    Ok(fp.finish_hex())
}

/// Applies a single package's `PkgSetupOutput` (used for both `std/pkg.dk` and library dependencies).
#[allow(clippy::too_many_arguments)]
fn apply_pkg_setup_to_package(
    fe: &mut Frontend,
    pkg_id: dark_lang_frontend::ids::PackageId,
    pkg_name: &str,
    pkg_dir: &Path,
    setup_out: &crate::pkg::PkgSetupOutput,
    allow_syntax_prelude: bool,
    files: &mut Vec<FileId>,
    artifacts: &mut DepArtifacts,
) -> Result<(), String> {
    for p in &setup_out.preludes {
        if !artifacts.preludes.contains(p) {
            artifacts.preludes.push(p.clone());
        }
    }

    for (k, v) in &setup_out.defines {
        fe.define(k, CtValue::Bytes(v.as_bytes().into()));
    }
    for (kind, name) in &setup_out.links {
        if *kind == 3 {
            let full = pkg_dir.join(name);
            artifacts.links.push((*kind, full.to_string_lossy().into_owned()));
        } else {
            artifacts.links.push((*kind, name.clone()));
        }
    }
    artifacts.c_libs.extend(setup_out.c_libs.iter().cloned());
    artifacts.pkg_configs.extend(setup_out.pkg_configs.iter().cloned());

    let mut mounted_syntax = std::collections::HashSet::new();
    for (file_rel, mod_name, prelude) in &setup_out.syntax_files {
        let file_path = pkg_dir.join(file_rel);
        let content = std::fs::read_to_string(&file_path)
            .map_err(|e| format!("can't read package `{pkg_name}` syntax file `{}`: {e}", file_path.display()))?;
        let virtual_rel = if mod_name.is_empty() {
            file_rel.replace('\\', "/")
        } else {
            let mut p = mod_name.replace('.', "/");
            if !p.ends_with(".dk") {
                p.push_str(".dk");
            }
            p
        };
        let fid = fe.add_file(pkg_id, &virtual_rel, content);
        fe.add_syntax_file(fid, *prelude && allow_syntax_prelude);
        files.push(fid);
        mounted_syntax.insert(virtual_rel);
    }

    let has_explicit_sources = !setup_out.dirs.is_empty()
        || !setup_out.files.is_empty()
        || !setup_out.sources.is_empty();

    if has_explicit_sources {
        for (dir_rel, mount_name) in &setup_out.dirs {
            let dir_path = pkg_dir.join(dir_rel);
            if !dir_path.is_dir() {
                return Err(format!(
                    "package `{pkg_name}` `addDir(\"{dir_rel}\")` does not exist in {}",
                    pkg_dir.display()
                ));
            }
            for (rel, content) in package_files(&dir_path, None)
                .map_err(|e| format!("can't read package `{pkg_name}` dir `{}`: {e}", dir_path.display()))?
            {
                let virtual_rel = if mount_name.is_empty() {
                    rel
                } else {
                    format!("{}/{rel}", mount_name.replace('.', "/"))
                };
                if mounted_syntax.contains(&virtual_rel) {
                    continue;
                }
                files.push(fe.add_file(pkg_id, &virtual_rel, content));
            }
        }
        for (file_rel, mod_name) in &setup_out.files {
            let file_path = pkg_dir.join(file_rel);
            let content = std::fs::read_to_string(&file_path)
                .map_err(|e| format!("can't read package `{pkg_name}` file `{}`: {e}", file_path.display()))?;
            let virtual_rel = if mod_name.is_empty() {
                file_rel.clone()
            } else {
                let mut p = mod_name.replace('.', "/");
                if !p.ends_with(".dk") {
                    p.push_str(".dk");
                }
                p
            };
            if mounted_syntax.contains(&virtual_rel) {
                continue;
            }
            files.push(fe.add_file(pkg_id, &virtual_rel, content));
        }
        for (mod_name, src_text) in &setup_out.sources {
            let mut virtual_rel = mod_name.replace('.', "/");
            if !virtual_rel.ends_with(".dk") {
                virtual_rel.push_str(".dk");
            }
            files.push(fe.add_file(pkg_id, &virtual_rel, src_text.clone()));
        }
    } else {
        let has_root_dk = std::fs::read_dir(pkg_dir)
            .map_err(|e| format!("can't read dependency `{pkg_name}` in {}: {e}", pkg_dir.display()))?
            .flatten()
            .any(|ent| {
                let name = ent.file_name().to_string_lossy().into_owned();
                ent.path().is_file()
                    && name.ends_with(".dk")
                    && !matches!(name.as_str(), "build.dk" | "pkg.dk")
            });
        let src_root = if !has_root_dk && pkg_dir.join("src").is_dir() {
            pkg_dir.join("src")
        } else {
            pkg_dir.to_path_buf()
        };
        for (rel, content) in package_files(&src_root, None)
            .map_err(|e| format!("can't read dependency `{pkg_name}` in {}: {e}", src_root.display()))?
        {
            if mounted_syntax.contains(&rel) {
                continue;
            }
            files.push(fe.add_file(pkg_id, &rel, content));
        }
    }
    Ok(())
}

/// Loads already-resolved dependencies into `fe`, applying package defines and returning
/// any native links and preludes requested by dependencies.
fn load_resolved_deps(
    fe: &mut Frontend,
    resolved: &[crate::pkg::ResolvedDep],
    files: &mut Vec<FileId>,
) -> Result<DepArtifacts, String> {
    let mut artifacts = DepArtifacts::default();
    for dep in resolved {
        let dep_pkg = fe.add_package(&dep.name);
        apply_pkg_setup_to_package(
            fe,
            dep_pkg,
            &dep.name,
            &dep.dir,
            &dep.setup,
            dep.trusted,
            files,
            &mut artifacts,
        )?;
    }
    Ok(artifacts)
}

fn emit_phase(tx: Option<&Sender<HostEvent>>, phase: i64, label: &str) {
    if let Some(tx) = tx {
        let _ = tx.send(HostEvent::Phase(phase, label.to_owned()));
    }
}

/// Runs bidirectional `.declared` intercept if subscribed (`subscribe_mask & 1 != 0`), returning
/// the possibly mutated source text for the entry file.
fn run_declared_intercept(
    fe: &Frontend,
    prog_file: FileId,
    source_text: &str,
    tx: &Sender<HostEvent>,
    reply_rx: &Receiver<HostReply>,
) -> Option<String> {
    let mut additions = Vec::new();
    let mut replacements: Vec<(usize, usize, String)> = Vec::new();
    let tree = fe.session.sources.tree(prog_file);
    let tokens = fe.session.sources.lexed(prog_file);
    let src_bytes = source_text.as_bytes();

    for i in 0..fe.session.entities.len() {
        let e = EntityId::new(i as i32);
        let ent = fe.session.entities.get(e);
        if ent.file != prog_file {
            continue;
        }
        let Some(name_id) = ent.name else { continue };
        let name = fe.session.stores.identifiers().get(name_id).to_owned();
        if name == "__start" {
            continue;
        }
        let kind_tag: i64 = match ent.kind {
            EntityKind::Function(_) => 0,
            EntityKind::Struct => 1,
            EntityKind::Enum => 2,
            EntityKind::Union => 3,
            EntityKind::Trait => 4,
            EntityKind::Constant => 5,
            _ => 6,
        };
        if tx.send(HostEvent::Declared(kind_tag, name)).is_err() {
            break;
        }
        match reply_rx.recv() {
            Ok(HostReply::Keep) | Err(_) => {}
            Ok(HostReply::Add(code)) => {
                additions.push(code);
            }
            Ok(HostReply::Replace(code)) => {
                if let Some((start, end)) = node_byte_range(tree, tokens, ent.node, src_bytes.len()) {
                    replacements.push((start, end, code));
                }
            }
            Ok(HostReply::Remove) => {
                if let Some((start, end)) = node_byte_range(tree, tokens, ent.node, src_bytes.len()) {
                    replacements.push((start, end, String::new()));
                }
            }
        }
    }

    if additions.is_empty() && replacements.is_empty() {
        return None;
    }
    let mut mutated = source_text.to_owned();
    replacements.sort_by(|a, b| b.0.cmp(&a.0));
    for (start, end, rep) in replacements {
        if start <= end && end <= mutated.len() {
            mutated.replace_range(start..end, &rep);
        }
    }
    for code in additions {
        mutated.push('\n');
        mutated.push_str(&code);
        mutated.push('\n');
    }
    Some(mutated)
}

fn node_byte_range(
    tree: &dark_lang_frontend::syntax::tree::Tree,
    tokens: &dark_lang_common::lexer::token_buffer::TokenizedBuffer<dark_lang_dil::lexer::Tok>,
    node: dark_lang_common::cst::NodeId,
    max_len: usize,
) -> Option<(usize, usize)> {
    let span = tree.span(node);
    if !span.is_valid() {
        return None;
    }
    let first = span.start_index();
    let last = span.end_index();
    let start = tokens.get_token_offset(first) as usize;
    let end = (tokens.get_token_offset(last) as usize) + tokens.get_token_text(last).len();
    (start <= end && end <= max_len).then_some((start, end))
}

/// Compiles a regular build artifact (`executable`, `staticLibrary`, `sharedLibrary`, `check`, or `doc`) in-process.
pub(crate) fn compile_artifact_in_process(
    cfg: &JobConfig,
    root: &Path,
    lib_dir: &str,
    kind: i64,
    source_rel: &str,
    sources_rel: &str,
    output_rel: &str,
    event_tx: Option<&Sender<HostEvent>>,
    reply_rx: Option<&Receiver<HostReply>>,
) -> Result<bool, String> {
    let src_path = root.join(source_rel);
    let file_name = src_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(source_rel);
    let raw_text = std::fs::read_to_string(&src_path)
        .map_err(|e| format!("can't read {}: {e}", src_path.display()))?;

    let is_dylib = kind == 2;
    let is_static = kind == 1;
    let wants_aot = !cfg.check_only
        && !cfg.doc_enabled
        && (!output_rel.is_empty() || cfg.emit_llvm_ir.is_some() || cfg.emit_asm.is_some() || cfg.emit_obj.is_some());
    let allow_project_code = wants_aot || cfg.doc_test;

    let starts = !cfg.check_only
        && !cfg.doc_enabled
        && !is_dylib
        && !is_static
        && !output_rel.is_empty()
        && cfg.libs == 0
        && declares_entry(&raw_text, "main");

    let mut source_text = raw_text;

    // Optional Phase 2 bidirectional `.declared` intercept before full checking/lowering!
    if cfg.subscribe_mask & 1 != 0
        && let (Some(tx), Some(rx)) = (event_tx, reply_rx)
    {
        let consumer = Arc::new(ErrorTrackingConsumer::new(StreamConsumer::stderr(ColorChoice::Auto)));
        let (mut fe, mut files, _, std_artifacts) = setup_frontend(cfg, lib_dir, false, false, consumer.clone())?;
        let app = fe.add_package("app");
        let prog = fe.add_file(app, file_name, source_text.clone());
        files.push(prog);
        apply_effective_preludes(&mut fe, cfg, &std_artifacts.preludes, &[]);
        compile_syntax_files_blocking(&mut fe)?;
        emit_phase(event_tx, 1, file_name);
        let key = fe.key(UnitId::File(prog), FileStage::Declared);
        if matches!(fe.run(&[key]), Outcome::Done)
            && !consumer.seen_error()
            && let Some(mutated) = run_declared_intercept(&fe, prog, &source_text, tx, rx)
        {
            source_text = mutated;
        }
    }

    // Resolve dependencies and build C/C++ libraries before checking the Level 1 artifact cache.
    let resolved_deps = resolve_deps_if_any(root, cfg, lib_dir)?;
    let (dep_c_libs, dep_swift_libs, dep_pkg_configs) = collect_dep_native_specs(&resolved_deps);
    let (native_link_libs, native_link_args) = prepare_native_libs(
        root,
        cfg.mode == 1,
        cfg.target_triple.as_deref(),
        cfg.sysroot.as_deref(),
        &cfg.c_libs,
        &dep_c_libs,
        &cfg.swift_libs,
        &dep_swift_libs,
        &cfg.pkg_configs,
        &dep_pkg_configs,
    )?;

    let can_cache_artifact = wants_aot
        && !output_rel.is_empty()
        && cfg.subscribe_mask == 0
        && cfg.emit_llvm_ir.is_none()
        && cfg.emit_asm.is_none()
        && cfg.emit_obj.is_none();
    let artifact_fp = if can_cache_artifact && !crate::cache::is_disabled() {
        let fp = compute_build_fingerprint(
            cfg,
            root,
            lib_dir,
            kind,
            false,
            &src_path,
            sources_rel,
            output_rel,
            &resolved_deps,
            &native_link_libs,
            &native_link_args,
        )?;
        if crate::cache::is_artifact_fresh(root, output_rel, &fp) {
            return Ok(true);
        }
        Some(fp)
    } else {
        None
    };

    let mut text = source_text;
    if starts {
        text.push_str(
            "\nuse std.start.{ startProgram }\n__start :: fn(argc: i32, argv: u64) -> i32 = startProgram(main, argc, argv)\n",
        );
    }

    let consumer = Arc::new(ErrorTrackingConsumer::new(StreamConsumer::stderr(ColorChoice::Auto)));
    let (mut fe, mut files, target_spec, std_artifacts) =
        setup_frontend(cfg, lib_dir, false, allow_project_code, consumer.clone())?;
    let app = fe.add_package("app");
    if let Some(parent) = src_path.parent()
        && !parent.as_os_str().is_empty()
        && parent.exists()
    {
        dark_lang_clang_import::add_default_search_dir(parent);
    }
    let mut app_files = Vec::new();
    let program = fe.add_file(app, file_name, text.clone());
    app_files.push(program);
    if !sources_rel.is_empty() {
        let sdir = root.join(sources_rel);
        for (rel, content) in package_files(&sdir, Some(&src_path))
            .map_err(|e| format!("can't read package in {}: {e}", sdir.display()))?
        {
            app_files.push(fe.add_file(app, &rel, content));
        }
    }
    add_extra_sources(&mut fe, app, root, cfg, &mut app_files)?;
    let mut dep_artifacts = load_resolved_deps(&mut fe, &resolved_deps, &mut files)?;
    dep_artifacts.links.extend(std_artifacts.links);
    apply_effective_preludes(&mut fe, cfg, &std_artifacts.preludes, &dep_artifacts.preludes);
    compile_syntax_files_blocking(&mut fe)?;

    emit_phase(event_tx, 0, file_name);
    // Demand-driven import: only import the application's own files; the scheduler pulls in
    // only the `std` and dependency modules transitively referenced by `app_files` and preludes.
    let keys: Vec<_> = app_files
        .iter()
        .map(|&f| fe.key(UnitId::File(f), FileStage::Imported))
        .collect();
    if let Outcome::Stuck(report) = fe.run(&keys) {
        return Err(format!("the build is stuck: {report:?}"));
    }
    emit_phase(event_tx, 2, file_name);
    if cfg.verify == 2 && fe.has_proofs() {
        eprintln!("note: the proofs were skipped (verify is off)");
    }

    if cfg.doc_check {
        fe.session.report_file_docs(program);
    }
    let effective_doc_out = cfg.doc_out_dir.as_deref().or_else(|| {
        (cfg.doc_enabled && !cfg.doc_check && !cfg.doc_test).then_some("build/doc")
    });
    if let Some(out_dir) = effective_doc_out {
        let fmt = match cfg.doc_format {
            1 => dark_lang_frontend::doc::DocFormat::Markdown,
            2 => dark_lang_frontend::doc::DocFormat::Json,
            _ => dark_lang_frontend::doc::DocFormat::Html,
        };
        let out_path = root.join(out_dir);
        let written = dark_lang_frontend::doc::write_docs(&fe.session, &[program], &out_path, fmt)
            .map_err(|e| format!("failed to write docs to {out_dir}: {e}"))?;
        println!("wrote {} doc file(s) to {}", written.len(), out_dir);
        if fmt == dark_lang_frontend::doc::DocFormat::Html {
            crate::docs::site_written(&out_path);
        }
        return Ok(!consumer.seen_error());
    }
    if cfg.doc_test {
        let opts = dark_lang_frontend::doc::DoctestOptions {
            worker_exe: std::env::current_exe().ok(),
            filter: cfg.doc_filter.clone(),
            ..Default::default()
        };
        let summary = dark_lang_frontend::doc::run_doctests(&[("app", &[(file_name, text.as_str())])], &opts);
        for res in &summary.results {
            match &res.status {
                dark_lang_frontend::doc::DoctestStatus::Passed => {
                    let mode = if res.isolated_subprocess { " [isolated]" } else { "" };
                    println!("doctest {} ... ok{mode}", res.name);
                }
                dark_lang_frontend::doc::DoctestStatus::Ignored => {
                    println!("doctest {} ... ignored", res.name);
                }
                dark_lang_frontend::doc::DoctestStatus::Failed(why) => {
                    eprintln!("doctest {} ... FAILED\n{why}", res.name);
                }
            }
        }
        println!(
            "\ndoctest result: {}. {} passed; {} failed; {} ignored",
            if summary.all_passed() { "ok" } else { "FAILED" },
            summary.passed,
            summary.failed,
            summary.ignored
        );
        return Ok(summary.all_passed() && !consumer.seen_error());
    }

    emit_phase(event_tx, 3, file_name);
    fe.check_type_decls(&[program]);
    let bodies: Vec<_> = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .filter(|&e| {
            let entity = fe.session.entities.get(e);
            entity.file == program && matches!(entity.kind, EntityKind::Function(_) | EntityKind::Extension)
        })
        .map(|e| fe.key(UnitId::Entity(e), EntityStage::Body))
        .collect();
    if let Outcome::Stuck(report) = fe.run(&bodies) {
        return Err(format!("the build is stuck: {report:?}"));
    }
    for run in fe.top_level_runs(program) {
        if consumer.seen_error() {
            break;
        }
        let key = fe.key(UnitId::Entity(run), EntityStage::Runnable);
        if let Outcome::Stuck(report) = fe.run(&[key]) {
            return Err(format!("the build is stuck: {report:?}"));
        }
    }
    if consumer.seen_error() {
        return Ok(false);
    }
    if !wants_aot {
        // a check that builds nothing still proves what it is asked to
        if let Err(e) = dark_lang_frontend::lower::prove(&mut fe, program, &app_files) {
            eprintln!("error: {e}");
            return Ok(false);
        }
        if let Err(e) = dark_lang_frontend::lower::check_context_use(&mut fe, program) {
            eprintln!("error: {e}");
            return Ok(false);
        }
        return Ok(!consumer.seen_error());
    }

    #[cfg(not(feature = "run"))]
    {
        let _ = (target_spec, is_static, is_dylib, output_rel);
        return Err("AOT compilation requires the `run` (LLVM/MLIR) feature".to_owned());
    }
    #[cfg(feature = "run")]
    {
        use dark_lang_mlir::aot::{AotOptions, EntryReturn, compile_aot};
        use dark_lang_mlir::frontend::Program as MlirProgram;

        let entry_name = if starts { "__start" } else { "main" };
        let mut roots: Vec<EntityId> = Vec::new();
        let mut entry_entity: Option<EntityId> = None;
        for i in 0..fe.session.entities.len() {
            let e = EntityId::new(i as i32);
            let entity = fe.session.entities.get(e);
            if entity.file != program || !matches!(entity.kind, EntityKind::Function(_)) {
                continue;
            }
            let is_entry = entity
                .name
                .is_some_and(|n| fe.session.stores.identifiers().get(n) == entry_name);
            let is_exported = matches!(
                fe.session.entities.header(e),
                Some(Header::Function(h)) if h.export.is_some()
            );
            if is_entry {
                entry_entity = Some(e);
            }
            if is_entry || is_exported {
                roots.push(e);
            }
        }
        if roots.is_empty() {
            eprintln!("error: the program has no `{entry_name}` or `@export` function to compile");
            return Ok(false);
        }

        emit_phase(event_tx, 4, file_name);
        let proofs = dark_lang_frontend::lower::proof_roots(&fe, &app_files);
        roots.extend(proofs.into_iter().filter(|p| !roots.contains(p)).collect::<Vec<_>>());
        let mut lowered = match dark_lang_frontend::lower::lower(&mut fe, &roots) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("error: {e}");
                return Ok(false);
            }
        };
        if let Some(ref spec) = target_spec {
            lowered.built.module.target = spec.clone();
        }
        if consumer.seen_error() {
            return Ok(false);
        }

        let entry_symbol = entry_entity.and_then(|ent| {
            lowered
                .roots
                .iter()
                .find(|(e, _)| *e == ent)
                .map(|(_, sym)| sym.clone())
        });
        let entry_return = entry_entity
            .and_then(|ent| match fe.session.entities.header(ent) {
                Some(Header::Function(h)) => h.result.map(|r| match fe.session.types.get(r) {
                    Type::Unit => EntryReturn::Void,
                    Type::Int { bits: 32, .. } => EntryReturn::I32,
                    _ => EntryReturn::I64,
                }),
                _ => None,
            })
            .unwrap_or(EntryReturn::Void);
        let entry_return = if starts { EntryReturn::Start } else { entry_return };

        let (mut link_libs, mut link_args) = cfg.collect_link_args();
        for (lk, name) in &dep_artifacts.links {
            match lk {
                2 => {
                    link_args.push("-framework".to_owned());
                    link_args.push(name.clone());
                }
                3 => link_args.push(format!("-L{name}")),
                _ => link_libs.push(name.clone()),
            }
        }
        link_libs.extend(native_link_libs);
        link_args.extend(native_link_args);
        let out_path = (!output_rel.is_empty()).then(|| root.join(output_rel));
        if let Some(ref p) = out_path
            && let Some(parent) = p.parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = std::fs::create_dir_all(parent);
        }

        let (output, emit_obj, emit_dylib) = if is_dylib {
            (None, cfg.emit_obj.as_ref().map(|p| root.join(p)), out_path)
        } else if is_static {
            (None, out_path, None)
        } else {
            (out_path, cfg.emit_obj.as_ref().map(|p| root.join(p)), None)
        };

        emit_phase(event_tx, 5, file_name);
        let cgu_cache_dir = (!crate::cache::is_disabled()).then(|| root.join("build").join(".cache").join("cgu"));
        let mut aot_opts = AotOptions {
            opt_level: cfg.opt_level(),
            target: target_spec,
            emit_llvm: cfg.emit_llvm_ir.as_ref().map(|p| root.join(p)),
            emit_asm: cfg.emit_asm.as_ref().map(|p| root.join(p)),
            emit_obj,
            output,
            emit_dylib,
            entry_symbol,
            entry_return,
            link_libs,
            link_args,
            llvm_args: cfg.llvm_args.clone(),
            cgu_std_symbols: lowered.std_symbols,
            cgu_cache_dir,
            ..AotOptions::default()
        };
        // fingerprinting the whole program prints all of it: only for a build that may read or write that object
        if !crate::cache::is_disabled() && !aot_opts.may_compile_in_units() {
            let obj_fp = crate::cache::object_fingerprint(&lowered.built.text(), cfg);
            aot_opts.cached_object = Some(root.join("build").join(".cache").join("obj").join(format!("{obj_fp}.o")));
        }
        if let Err(e) = compile_aot(&MlirProgram::Built(lowered.built), &aot_opts) {
            eprintln!("error: AOT compilation failed:\n{e}");
            return Ok(false);
        }
        if let Some(fp) = artifact_fp {
            crate::cache::save_artifact_hash(root, output_rel, &fp);
        }
        Ok(true)
    }
}

/// Discovers `#[test]` functions and compiles a native test binary directly in-process, streaming
/// compiler phases into `event_tx` and returning the discovered [`TestEntry`] metadata in memory.
pub(crate) fn compile_test_binary_in_process(
    cfg: &JobConfig,
    root: &Path,
    lib_dir: &str,
    source_rel: &str,
    sources_rel: &str,
    bin_path: &Path,
    event_tx: &Sender<HostEvent>,
) -> Result<Vec<TestEntry>, String> {
    let src_path = root.join(source_rel);
    let file_name = src_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(source_rel);

    // Resolve dependencies and build C/C++ libraries before checking the Level 1 test cache.
    let resolved_deps = resolve_deps_if_any(root, cfg, lib_dir)?;
    let (dep_c_libs, dep_swift_libs, dep_pkg_configs) = collect_dep_native_specs(&resolved_deps);
    let (native_link_libs, native_link_args) = prepare_native_libs(
        root,
        cfg.mode == 1,
        cfg.target_triple.as_deref(),
        cfg.sysroot.as_deref(),
        &cfg.c_libs,
        &dep_c_libs,
        &cfg.swift_libs,
        &dep_swift_libs,
        &cfg.pkg_configs,
        &dep_pkg_configs,
    )?;

    let bin_rel = bin_path.to_string_lossy();
    let test_fp = if !crate::cache::is_disabled() {
        let fp = compute_build_fingerprint(
            cfg,
            root,
            lib_dir,
            0,
            true,
            &src_path,
            sources_rel,
            &bin_rel,
            &resolved_deps,
            &native_link_libs,
            &native_link_args,
        )?;
        if let Some(cached) = crate::cache::load_test_cache(root, bin_path, &fp) {
            return Ok(cached);
        }
        Some(fp)
    } else {
        None
    };

    let source_text = std::fs::read_to_string(&src_path)
        .map_err(|e| format!("can't read {}: {e}", src_path.display()))?;

    emit_phase(Some(event_tx), 0, file_name);
    let consumer = Arc::new(ErrorTrackingConsumer::new(StreamConsumer::stderr(ColorChoice::Auto)));
    let (mut scan_fe, mut files, _, scan_std) = setup_frontend(cfg, lib_dir, true, true, consumer.clone())?;
    let app = scan_fe.add_package("app");
    if let Some(parent) = src_path.parent()
        && !parent.as_os_str().is_empty()
        && parent.exists()
    {
        dark_lang_clang_import::add_default_search_dir(parent);
    }
    let mut app_files = Vec::new();
    let program = scan_fe.add_file(app, file_name, source_text.clone());
    app_files.push(program);
    if !sources_rel.is_empty() {
        let sdir = root.join(sources_rel);
        for (rel, content) in package_files(&sdir, Some(&src_path))
            .map_err(|e| format!("can't read package in {}: {e}", sdir.display()))?
        {
            app_files.push(scan_fe.add_file(app, &rel, content));
        }
    }
    add_extra_sources(&mut scan_fe, app, root, cfg, &mut app_files)?;
    let scan_deps = load_resolved_deps(&mut scan_fe, &resolved_deps, &mut files)?;
    apply_effective_preludes(&mut scan_fe, cfg, &scan_std.preludes, &scan_deps.preludes);
    compile_syntax_files_blocking(&mut scan_fe)?;

    let keys: Vec<_> = app_files
        .iter()
        .map(|&f| scan_fe.key(UnitId::File(f), FileStage::Imported))
        .collect();
    if let Outcome::Stuck(report) = scan_fe.run(&keys) {
        return Err(format!("test scan stuck: {report:?}"));
    }
    emit_phase(Some(event_tx), 2, file_name);

    let bodies: Vec<_> = (0..scan_fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .filter(|&e| {
            let entity = scan_fe.session.entities.get(e);
            entity.file == program && matches!(entity.kind, EntityKind::Function(_) | EntityKind::Extension)
        })
        .map(|e| scan_fe.key(UnitId::Entity(e), EntityStage::Body))
        .collect();
    if let Outcome::Stuck(report) = scan_fe.run(&bodies) {
        return Err(format!("test scan stuck: {report:?}"));
    }
    if consumer.seen_error() {
        return Err("test compilation failed".to_owned());
    }

    let tree = scan_fe.session.sources.tree(program);
    let tokens = scan_fe.session.sources.lexed(program);
    let result_ent = scan_fe.session.well_known.result;

    let mut discovered: Vec<(TestEntry, bool)> = Vec::new();
    for i in 0..scan_fe.session.entities.len() {
        let e = EntityId::new(i as i32);
        let ent = scan_fe.session.entities.get(e);
        if ent.file != program || !matches!(ent.kind, EntityKind::Function(_)) {
            continue;
        }
        let Some(name_id) = ent.name else { continue };
        let fn_name = scan_fe.session.stores.identifiers().get(name_id).to_owned();
        let attrs = tree.child(ent.node, 0);
        // in a `#[test] { ... }` block, what takes nothing and gives nothing (or a `Result`) is a test
        let block = test_block_of(tree, ent.node);
        if tree.kind(attrs) != K::Attrs && block.is_none() {
            continue;
        }
        let mut found_test = false;
        let mut slow = false;
        let mut ignore: Option<String> = None;
        let mut panics: Option<String> = None;
        let in_block = block.filter(|_| runs_as_test(&scan_fe, e));
        for group in in_block
            .into_iter()
            .chain(Some(attrs))
            .filter(|&a| tree.kind(a) == K::Attrs)
            .flat_map(|a| tree.nodes(a))
            .filter(|&g| tree.kind(g) == K::MetaAttrs)
        {
            for mark in tree.nodes(group) {
                let path = if tree.kind(mark) == K::Call { tree.child(mark, 0) } else { mark };
                let mark_name = match tree.kind(path) {
                    K::Name => tree.token(path).map(|t| tokens.get_identifier(t)),
                    K::Member => tree.token(tree.child(path, 1)).map(|t| tokens.get_identifier(t)),
                    _ => None,
                };
                if mark_name.map(|id| scan_fe.session.stores.identifiers().get(id)) != Some("test") {
                    continue;
                }
                found_test = true;
                if tree.kind(mark) == K::Call {
                    for arg in tree.nodes(mark).skip(1) {
                        if tree.kind(arg) == K::NamedArg {
                            let aname = tree
                                .token(tree.child(arg, 0))
                                .map(|t| scan_fe.session.stores.identifiers().get(tokens.get_identifier(t)));
                            let aval = tree.child(arg, 1);
                            match aname {
                                Some("slow") => {
                                    if tree.kind(aval) == K::Bool {
                                        slow = tree.token(aval).is_some_and(|t| {
                                            tokens.get_kind(t) == dark_lang_dil::lexer::Tok::TrueLiteral
                                        });
                                    }
                                }
                                Some("ignore") => {
                                    if tree.kind(aval) == K::Str {
                                        ignore = tree.token(aval).map(|t| {
                                            scan_fe
                                                .session
                                                .stores
                                                .string_literals()
                                                .get(tokens.get_string_literal(t))
                                                .to_owned()
                                        });
                                    }
                                }
                                Some("panics") => {
                                    if tree.kind(aval) == K::Str {
                                        panics = tree.token(aval).map(|t| {
                                            scan_fe
                                                .session
                                                .stores
                                                .string_literals()
                                                .get(tokens.get_string_literal(t))
                                                .to_owned()
                                        });
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
        if !found_test {
            continue;
        }
        let returns_result = match scan_fe.session.entities.header(e) {
            Some(Header::Function(h)) => h.result.is_some_and(|r| {
                matches!(
                    scan_fe.session.types.get(r),
                    Type::Nominal { entity, .. } if Some(*entity) == result_ent
                )
            }),
            _ => false,
        };
        discovered.push((
            TestEntry {
                name: fn_name,
                module: file_name.to_owned(),
                slow,
                ignore,
                panics,
                detail: None,
            },
            returns_result,
        ));
    }

    if let Some(ref flt) = cfg.test_filter {
        discovered.retain(|(t, _)| t.name.contains(flt.as_str()));
    }
    if discovered.is_empty() {
        return Ok(Vec::new());
    }

    let mut harness = source_text;
    harness.push_str(
        "\n__dark_test_ptr :: use std.core.ptr\n\
         __dark_test_io :: use std.io\n\
         __dark_test_time :: use std.time\n\
         __dark_test_entry :: fn(argc: i32, argv: __dark_test_ptr.Ptr(__dark_test_ptr.Ptr(u8))) -> i32 {\n\
             if argc < 2 { return 2 }\n\
             p := unsafe { argv.add(1usize).read() }\n\
             idx: i64 = 0\n\
             i: usize = 0\n\
             while true {\n\
                 b := unsafe { p.add(i).read() }\n\
                 if b == 0u8 { break }\n\
                 if b >= 48u8 && b <= 57u8 { idx = idx * 10 + (b - 48u8).to(i64) }\n\
                 i += 1\n\
             }\n\
             t0 := __dark_test_time.Instant.now()\n\
             rc: i32 = 2\n",
    );
    for (idx, (t, returns_result)) in discovered.iter().enumerate() {
        if *returns_result {
            harness.push_str(&format!(
                "    if idx == {idx} {{\n\
                     match `{}`() {{\n\
                         .ok(_) => {{ rc = 0 }},\n\
                         .err(e) => {{\n\
                             __dark_test_io.eprintln(f\"test returned error: {{e}}\")\n\
                             rc = 1\n\
                         }}\n\
                     }}\n\
                 }}\n",
                t.name
            ));
        } else {
            harness.push_str(&format!(
                "    if idx == {idx} {{ `{}`(); rc = 0 }}\n",
                t.name
            ));
        }
    }
    harness.push_str(
        "    elapsed := t0.elapsed()\n\
             __dark_test_io.eprintln(f\"__DARK_TEST_NS__={elapsed.asNanos()}\")\n\
             return rc\n\
         }\n",
    );

    #[cfg(not(feature = "run"))]
    {
        let _ = (harness, bin_path);
        return Err("test compilation requires the `run` (LLVM/MLIR) feature".to_owned());
    }
    #[cfg(feature = "run")]
    {
        use dark_lang_mlir::aot::{AotOptions, EntryReturn, compile_aot};
        use dark_lang_mlir::frontend::Program as MlirProgram;

        emit_phase(Some(event_tx), 1, file_name);
        let consumer2 = Arc::new(ErrorTrackingConsumer::new(StreamConsumer::stderr(ColorChoice::Auto)));
        let (mut fe, _, _, std_artifacts2) = setup_frontend(cfg, lib_dir, true, true, consumer2.clone())?;
        let app2 = fe.add_package("app");
        let prog2 = fe.add_file(app2, file_name, harness);
        let mut extra2 = Vec::new();
        if !sources_rel.is_empty() {
            let sdir = root.join(sources_rel);
            for (rel, content) in package_files(&sdir, Some(&src_path))
                .map_err(|e| format!("can't read package in {}: {e}", sdir.display()))?
            {
                extra2.push(fe.add_file(app2, &rel, content));
            }
        }
        add_extra_sources(&mut fe, app2, root, cfg, &mut extra2)?;
        let mut dep_artifacts2 = load_resolved_deps(&mut fe, &resolved_deps, &mut extra2)?;
        dep_artifacts2.links.extend(std_artifacts2.links);
        apply_effective_preludes(&mut fe, cfg, &std_artifacts2.preludes, &dep_artifacts2.preludes);
        compile_syntax_files_blocking(&mut fe)?;
        let key2 = fe.key(UnitId::File(prog2), FileStage::Imported);
        if let Outcome::Stuck(report) = fe.run(&[key2]) {
            return Err(format!("test build stuck: {report:?}"));
        }
        emit_phase(Some(event_tx), 3, file_name);
        let bodies2: Vec<_> = (0..fe.session.entities.len())
            .map(|i| EntityId::new(i as i32))
            .filter(|&e| {
                let entity = fe.session.entities.get(e);
                entity.file == prog2 && matches!(entity.kind, EntityKind::Function(_) | EntityKind::Extension)
            })
            .map(|e| fe.key(UnitId::Entity(e), EntityStage::Body))
            .collect();
        let _ = fe.run(&bodies2);
        if consumer2.seen_error() {
            return Err("test compilation failed".to_owned());
        }

        let entry = (0..fe.session.entities.len())
            .map(|i| EntityId::new(i as i32))
            .find(|&e| {
                let entity = fe.session.entities.get(e);
                entity.file == prog2
                    && matches!(entity.kind, EntityKind::Function(_))
                    && entity.name.is_some_and(|n| fe.session.stores.identifiers().get(n) == "__dark_test_entry")
            })
            .ok_or_else(|| "__dark_test_entry not found".to_owned())?;

        emit_phase(Some(event_tx), 4, file_name);
        let lowered = dark_lang_frontend::lower::lower(&mut fe, &[entry])?;
        let entry_symbol = lowered.roots.first().map(|(_, s)| s.clone());
        if let Some(parent) = bin_path.parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = std::fs::create_dir_all(parent);
        }
        let (mut link_libs, mut link_args) = cfg.collect_link_args();
        for (lk, name) in &dep_artifacts2.links {
            match lk {
                2 => {
                    link_args.push("-framework".to_owned());
                    link_args.push(name.clone());
                }
                3 => link_args.push(format!("-L{name}")),
                _ => link_libs.push(name.clone()),
            }
        }
        link_libs.extend(native_link_libs);
        link_args.extend(native_link_args);
        emit_phase(Some(event_tx), 5, file_name);
        let cached_object = (!crate::cache::is_disabled()).then(|| {
            let obj_fp = crate::cache::object_fingerprint(&lowered.built.text(), cfg);
            root.join("build").join(".cache").join("obj").join(format!("{obj_fp}.o"))
        });
        let aot_opts = AotOptions {
            opt_level: cfg.opt_level(),
            output: Some(bin_path.to_path_buf()),
            entry_symbol,
            entry_return: EntryReturn::Start,
            link_libs,
            link_args,
            cached_object,
            ..AotOptions::default()
        };
        compile_aot(&MlirProgram::Built(lowered.built), &aot_opts)?;
        let entries: Vec<TestEntry> = discovered.into_iter().map(|(t, _)| t).collect();
        if let Some(fp) = test_fp {
            crate::cache::save_test_cache(root, bin_path, &fp, &entries);
        }
        Ok(entries)
    }
}

/// Runs inline `#[test]` functions inside `std_root` (filtered to `target_path` and `cfg.test_filter`)
/// on the DIL VM, streaming standard [`HostEvent`]s so `default/build.dk` (`std.build` + `std.testing`)
/// drives 100% of the TUI rendering in Dark.
pub(crate) fn run_stdlib_tests_events(
    std_root: &Path,
    target_path: &Path,
    cfg: &JobConfig,
    skip_slow: bool,
    state_bg: &Arc<std::sync::Mutex<crate::Asked>>,
    job_id: usize,
    event_tx: &Sender<HostEvent>,
) {
    let request = TestRequest { std_root, target: target_path, filter: cfg.test_filter.as_deref(), skip_slow, from: 0 };
    test_worker::run(&request, &mut |report| {
        let event = match report {
            TestReport::Phase(phase, label) => HostEvent::Phase(phase, label),
            TestReport::Ready(tests) => {
                let count = tests.len();
                if let Some(job) = state_bg.lock().expect("not poisoned").jobs.get_mut(job_id) {
                    job.tests = tests;
                }
                HostEvent::TestsReady(count)
            }
            TestReport::Starting(index) => HostEvent::TestStarting(index),
            TestReport::Skipped(index) => HostEvent::TestSkipped(index),
            TestReport::Finished(index, passed, nanos, detail) => {
                if !passed
                    && let Some(job) = state_bg.lock().expect("not poisoned").jobs.get_mut(job_id)
                    && let Some(test) = job.tests.get_mut(index)
                {
                    test.detail = detail;
                }
                HostEvent::TestFinished(index, passed, nanos)
            }
            TestReport::Done(status) => {
                if status != 0 {
                    state_bg.lock().expect("not poisoned").status = 1;
                }
                HostEvent::Done(status)
            }
        };
        let _ = event_tx.send(event);
    });
}

/// Compiles the stdlib's tests and runs them, telling what happens. The last report is always [`TestReport::Done`].
pub(crate) fn run_stdlib_tests(request: &TestRequest, told: &mut dyn FnMut(TestReport)) {
    let &TestRequest { std_root, target: target_path, filter, skip_slow, from } = request;
    let std_canon = std_root.canonicalize().unwrap_or_else(|_| std_root.to_path_buf());
    let target_canon = target_path.canonicalize().unwrap_or_else(|_| target_path.to_path_buf());
    let is_file_target = target_canon.is_file();
    let module_filter: Option<String> = if target_canon == std_canon || std_canon.starts_with(&target_canon) {
        None
    } else if let Ok(rel) = target_canon.strip_prefix(&std_canon) {
        let mut parts: Vec<String> = Vec::new();
        for comp in rel.components() {
            let s = comp.as_os_str().to_string_lossy();
            let s = s.strip_suffix(".dk").unwrap_or(&s);
            if !s.is_empty() {
                parts.push(s.to_owned());
            }
        }
        Some(parts.join("."))
    } else {
        None
    };

    let target_label = module_filter
        .as_deref()
        .map(|m| format!("std.{m}"))
        .unwrap_or_else(|| "std".to_owned());
    told(TestReport::Phase(0, target_label.clone()));

    let consumer = Arc::new(ErrorTrackingConsumer::new(StreamConsumer::stderr(ColorChoice::Auto)));
    let mut fe = Frontend::new(consumer.clone());
    fe.session.build.info_level = dark_lang_frontend::workspace::InfoLevel::Full;
    let std_pkg = fe.add_package("std");
    fe.set_workspace(Workspace::std(std_pkg));
    let std_files = match fe.add_dir(std_pkg, &std_canon) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("error: can't load stdlib from {}: {e}", std_canon.display());
            told(TestReport::Done(1));
            return;
        }
    };

    told(TestReport::Phase(2, target_label.clone()));
    let keys: Vec<_> = std_files
        .iter()
        .map(|&f| fe.key(UnitId::File(f), FileStage::Imported))
        .collect();
    if let Outcome::Stuck(report) = fe.run(&keys) {
        eprintln!("error: stdlib test scan stuck: {report:?}");
        told(TestReport::Done(1));
        return;
    }

    let mut discovered: Vec<(EntityId, TestEntry)> = Vec::new();
    for i in 0..fe.session.entities.len() {
        let e = EntityId::new(i as i32);
        let ent = fe.session.entities.get(e);
        if !matches!(ent.kind, EntityKind::Function(_)) {
            continue;
        }
        let module = fe.session.sources.get(ent.file).module.clone();
        if let Some(ref mf) = module_filter {
            let matches_mod = if is_file_target {
                module == *mf
            } else {
                module == *mf || module.starts_with(&format!("{mf}."))
            };
            if !matches_mod {
                continue;
            }
        }
        let tree = fe.session.sources.tree(ent.file);
        let tokens = fe.session.sources.lexed(ent.file);
        let attrs = tree.child(ent.node, 0);
        // in a `#[test] { ... }` block, what takes nothing and gives nothing (or a `Result`) is a test
        let block = test_block_of(tree, ent.node);
        if tree.kind(attrs) != K::Attrs && block.is_none() {
            continue;
        }
        let mut found_test = false;
        let mut slow = false;
        let mut ignore: Option<String> = None;
        let mut panics: Option<String> = None;
        let in_block = block.filter(|_| runs_as_test(&fe, e));
        for group in in_block
            .into_iter()
            .chain(Some(attrs))
            .filter(|&a| tree.kind(a) == K::Attrs)
            .flat_map(|a| tree.nodes(a))
            .filter(|&g| tree.kind(g) == K::MetaAttrs)
        {
            for mark in tree.nodes(group) {
                let path = if tree.kind(mark) == K::Call { tree.child(mark, 0) } else { mark };
                let mark_name = match tree.kind(path) {
                    K::Name => tree.token(path).map(|t| tokens.get_identifier(t)),
                    K::Member => tree.token(tree.child(path, 1)).map(|t| tokens.get_identifier(t)),
                    _ => None,
                };
                if mark_name.map(|id| fe.session.stores.identifiers().get(id)) != Some("test") {
                    continue;
                }
                found_test = true;
                if tree.kind(mark) == K::Call {
                    for arg in tree.nodes(mark).skip(1) {
                        if tree.kind(arg) == K::NamedArg {
                            let aname = tree
                                .token(tree.child(arg, 0))
                                .map(|t| fe.session.stores.identifiers().get(tokens.get_identifier(t)));
                            let aval = tree.child(arg, 1);
                            match aname {
                                Some("slow") => {
                                    if tree.kind(aval) == K::Bool {
                                        slow = tree.token(aval).is_some_and(|t| {
                                            tokens.get_kind(t) == dark_lang_dil::lexer::Tok::TrueLiteral
                                        });
                                    }
                                }
                                Some("ignore") => {
                                    if tree.kind(aval) == K::Str {
                                        ignore = tree.token(aval).map(|t| {
                                            fe.session
                                                .stores
                                                .string_literals()
                                                .get(tokens.get_string_literal(t))
                                                .to_owned()
                                        });
                                    }
                                }
                                Some("panics") => {
                                    if tree.kind(aval) == K::Str {
                                        panics = tree.token(aval).map(|t| {
                                            fe.session
                                                .stores
                                                .string_literals()
                                                .get(tokens.get_string_literal(t))
                                                .to_owned()
                                        });
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
        if !found_test {
            continue;
        }
        let name = ent
            .name
            .map(|n| fe.session.stores.identifiers().get(n).to_owned())
            .unwrap_or_else(|| format!("entity#{i}"));
        if let Some(flt) = filter {
            if !name.contains(flt) && !module.contains(flt) {
                continue;
            }
        }
        discovered.push((
            e,
            TestEntry {
                name,
                module: format!("std.{module}"),
                slow,
                ignore,
                panics,
                detail: None,
            },
        ));
    }

    // Group tests contiguously by module so streaming group cards in `workspace.dk` stay cleanly grouped.
    let mut mod_order: Vec<String> = Vec::new();
    for (_, entry) in &discovered {
        if !mod_order.contains(&entry.module) {
            mod_order.push(entry.module.clone());
        }
    }
    discovered.sort_by_key(|(_, entry)| mod_order.iter().position(|m| m == &entry.module).unwrap_or(0));

    let mut run_indices: Vec<usize> = Vec::new();
    for (idx, (_, t)) in discovered.iter().enumerate() {
        if t.ignore.is_none() && !(skip_slow && t.slow) {
            run_indices.push(idx);
        }
    }

    told(TestReport::Phase(3, target_label.clone()));
    let roots: Vec<EntityId> = run_indices.iter().map(|&idx| discovered[idx].0).collect();
    let lowered = match dark_lang_frontend::lower::lower(&mut fe, &roots) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("error: stdlib test lowering failed: {e}");
            told(TestReport::Done(1));
            return;
        }
    };
    if consumer.seen_error() {
        told(TestReport::Done(1));
        return;
    }

    let vm = Vm::new();
    vm.set_leak_report(false);
    if let Err(e) = vm.add_built(&lowered.built) {
        eprintln!("error: VM load failed: {e}");
        told(TestReport::Done(1));
        return;
    }

    let mut sym_for_idx: Vec<Option<String>> = vec![None; discovered.len()];
    for (root_pos, &disc_idx) in run_indices.iter().enumerate() {
        sym_for_idx[disc_idx] = Some(lowered.roots[root_pos].1.clone());
    }

    let plan: Vec<(usize, bool, bool, Option<String>)> = discovered
        .iter()
        .enumerate()
        .map(|(idx, (_, t))| (idx, t.ignore.is_some(), t.slow, t.panics.clone()))
        .collect();
    told(TestReport::Ready(discovered.into_iter().map(|(_, t)| t).collect()));

    let mut any_failed = false;
    for (tidx, is_ignored, is_slow, panics) in plan {
        if tidx < from {
            continue;
        }
        if is_ignored || (skip_slow && is_slow) {
            told(TestReport::Skipped(tidx));
            continue;
        }
        told(TestReport::Starting(tidx));
        let sym = sym_for_idx[tidx].as_deref().expect("runnable test symbol");
        let limit = if is_slow { SLOW_TEST_LIMIT } else { TEST_LIMIT };
        let (end, lived) = run_stdlib_test(&vm, sym, limit);
        let duration_ns = lived.as_nanos().min(u64::MAX as u128) as u64;
        let (passed, detail) = match (end, &panics) {
            (TestEnd::Returned, None) => (true, None),
            (TestEnd::Failed(err), Some(want)) if err.contains(want.as_str()) => (true, None),
            (TestEnd::Returned, Some(want)) => (
                false,
                Some(format!("expected panic containing `{want}`, but test passed")),
            ),
            (TestEnd::Failed(err), Some(want)) => (
                false,
                Some(format!("expected panic containing `{want}`, got: {err}")),
            ),
            // a test that took the process down or never ended has not panicked, whatever was expected
            (TestEnd::Failed(err), _) => (false, Some(err)),
            #[cfg(unix)]
            (TestEnd::Broke(err), _) => (false, Some(err)),
        };
        any_failed |= !passed;
        told(TestReport::Finished(tidx, passed, duration_ns, detail));
    }
    told(TestReport::Done(if any_failed { 1 } else { 0 }));
}

/// How long a test may run before it is stopped, and a `#[test(slow = true)]` one.
pub(crate) const TEST_LIMIT: std::time::Duration = std::time::Duration::from_secs(120);
pub(crate) const SLOW_TEST_LIMIT: std::time::Duration = std::time::Duration::from_secs(600);

/// How a test run in the VM ended.
enum TestEnd {
    Returned,
    /// It panicked, or stopped with an error.
    Failed(String),
    /// It crashed or ran out of time (without `fork` the worker's supervisor sees that, not the worker).
    #[cfg(unix)]
    Broke(String),
}

/// Runs the test `sym` in a fork of `vm`, so that it starts from the VM as loaded and can't take the run with it.
#[cfg(unix)]
fn run_stdlib_test(vm: &Vm, sym: &str, limit: std::time::Duration) -> (TestEnd, std::time::Duration) {
    use dark_lang_dil::vm::fork::ForkedOutcome;
    let (outcome, lived) = match vm.fork_call(sym, limit) {
        Ok(call) => call.wait(),
        Err(why) => return (TestEnd::Broke(why), std::time::Duration::ZERO),
    };
    let end = match outcome {
        ForkedOutcome::Finished(Ok(())) => TestEnd::Returned,
        ForkedOutcome::Finished(Err(message)) => TestEnd::Failed(message),
        ForkedOutcome::Signal(signal) => TestEnd::Broke(format!("the test crashed (signal {signal})")),
        ForkedOutcome::Exit(code) => TestEnd::Broke(format!("the test ended its process with status {code}")),
        ForkedOutcome::TimedOut => TestEnd::Broke(format!("the test was stopped after {} s", limit.as_secs())),
    };
    (end, lived)
}

/// Runs the test `sym` in `vm` itself, there being no `fork`: what a failed test allocated is given back. Nothing stops it.
#[cfg(not(unix))]
fn run_stdlib_test(vm: &Vm, sym: &str, _limit: std::time::Duration) -> (TestEnd, std::time::Duration) {
    let before = vm.checkpoint();
    let started = std::time::Instant::now();
    let result = vm.call(sym, &[]);
    let lived = started.elapsed();
    match result {
        Ok(_) => (TestEnd::Returned, lived),
        Err(message) => {
            vm.reclaim(before);
            (TestEnd::Failed(message), lived)
        }
    }
}

/// The attributes of the `#[test] { ... }` block the declaration `node` is in.
fn test_block_of(tree: &dark_lang_frontend::syntax::Tree, node: dark_lang_frontend::syntax::NodeId) -> Option<dark_lang_frontend::syntax::NodeId> {
    use dark_lang_frontend::syntax::NodeKind as K;
    tree.nodes(tree.root())
        .filter(|&n| tree.kind(n) == K::Attributed && tree.kind(tree.child(n, 1)) == K::Block)
        .find(|&n| {
            tree.nodes(tree.child(n, 1))
                .any(|item| item == node || (tree.kind(item) == K::Discard && tree.child(item, 0) == node))
        })
        .map(|n| tree.child(n, 0))
}

/// Whether the function `e` can be run as a test: it takes nothing, and gives nothing or a `Result`.
fn runs_as_test(fe: &Frontend, e: EntityId) -> bool {
    let result_ent = fe.session.well_known.result;
    match fe.session.entities.header(e) {
        Some(Header::Function(h)) => {
            h.params.is_empty()
                && h.result.is_none_or(|r| match fe.session.types.get(r) {
                    Type::Unit => true,
                    Type::Nominal { entity, .. } => Some(*entity) == result_ent,
                    _ => false,
                })
        }
        _ => false,
    }
}
