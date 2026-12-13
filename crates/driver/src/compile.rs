//! In-process compilation engine for `dark-lang-driver`: runs `Frontend`, `lower`, and `compile_aot`
//! directly in the same process as the build VM, streaming compiler pipeline and intercept events over
//! bidirectional `mpsc` channels with zero child `dark` subprocess spawns.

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

fn make_c_argv(prog: &str, run_args: &[String]) -> (Vec<CString>, Vec<*const c_char>) {
    let mut cstrings = Vec::with_capacity(1 + run_args.len());
    cstrings.push(CString::new(prog.replace('\0', "")).unwrap_or_default());
    for a in run_args {
        cstrings.push(CString::new(a.replace('\0', "")).unwrap_or_default());
    }
    let ptrs = cstrings.iter().map(|s| s.as_ptr()).collect();
    (cstrings, ptrs)
}

/// Compiles and executes the project's build program (`build.dk`) in-process on the DIL VM.
pub(crate) fn run_build_program_in_process(
    program: &Program,
    root: &Path,
    lib_dir: &str,
    run_args: &[String],
) -> Result<i32, String> {
    let consumer = Arc::new(ErrorTrackingConsumer::new(StreamConsumer::stderr(ColorChoice::Auto)));
    let mut fe = Frontend::new(consumer.clone());
    fe.set_build_config(BuildConfig::host());
    fe.allow_project_code();

    let std_pkg = fe.add_package("std");
    let mut files = fe
        .add_dir(std_pkg, &Path::new(lib_dir).join("std"))
        .map_err(|e| format!("can't read the library `std` in {lib_dir}: {e}"))?;
    fe.set_workspace(Workspace::std(std_pkg));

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
    let name = program
        .file
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("build.dk");
    let prog_file = fe.add_file(app, name, text);
    files.push(prog_file);

    let keys: Vec<_> = files
        .iter()
        .map(|&f| fe.key(UnitId::File(f), FileStage::Imported))
        .collect();
    if let Outcome::Stuck(report) = fe.run(&keys) {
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

    let vm = Vm::new();
    let build = host(&vm, root.to_path_buf(), lib_dir.to_owned())?;
    vm.add_comptime_built(&lowered.built, name)
        .map_err(|e| format!("the build program failed to load into the VM:\n{e}"))?;

    let prog_display = program.file.to_string_lossy();
    let (_cstrings, ptrs) = make_c_argv(&prog_display, run_args);
    let values = [
        Value::Int(ptrs.len() as i64),
        Value::Int(ptrs.as_ptr() as usize as i64),
    ];
    match vm.call_traced(&lowered.roots[0].1, &values) {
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

/// Snapshot of a `CompileJob`'s configuration passed to the in-process compiler thread.
#[derive(Clone)]
pub(crate) struct JobConfig {
    pub mode: i64,
    pub opt: i64,
    pub safety: i64,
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
    pub links: Vec<(i64, String)>,
    pub link_args: Vec<String>,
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
    pub extra_modules: Vec<(String, String)>,
    pub deps: Vec<(String, crate::git::DepOrigin)>,
    pub dep_permissions: Vec<(String, u8, String)>,
    pub c_libs: Vec<crate::clib::CLibSpec>,
    pub pkg_configs: Vec<String>,
}

impl JobConfig {
    pub fn from_job(job: &CompileJob) -> Self {
        Self {
            mode: job.mode,
            opt: job.opt,
            safety: job.safety,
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
            links: job.links.clone(),
            link_args: job.link_args.clone(),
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
            extra_modules: job.extra_modules.clone(),
            deps: job.deps.clone(),
            dep_permissions: job.dep_permissions.clone(),
            c_libs: job.c_libs.clone(),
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
        if self.gc_sections {
            if cfg!(target_os = "macos") {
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
            _ => if self.mode == 1 { 3 } else { 2 },
        }
    }
}

fn setup_frontend(
    cfg: &JobConfig,
    lib_dir: &str,
    is_test: bool,
    allow_project_code: bool,
    consumer: Arc<ErrorTrackingConsumer>,
) -> Result<(Frontend, Vec<FileId>, Option<dark_lang_features::target::TargetSpec>), String> {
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
    let workspace = match cfg.libs {
        1 => {
            let std = fe.add_package("std");
            files.extend(
                fe.add_dir_under(std, "core", &Path::new(lib_dir).join("std").join("core"))
                    .map_err(|e| format!("can't read `std.core` in {lib_dir}: {e}"))?,
            );
            Workspace::core(std)
        }
        2 => Workspace::bare(),
        _ => {
            let std = fe.add_package("std");
            files.extend(
                fe.add_dir(std, &Path::new(lib_dir).join("std"))
                    .map_err(|e| format!("can't read `std` in {lib_dir}: {e}"))?,
            );
            Workspace::std(std)
        }
    };
    fe.set_workspace(workspace);
    Ok((fe, files, target_spec))
}

/// Computes the final automatic prelude list from `Libs` defaults, dependency-exported preludes
/// (`p.addPrelude(...)`), and root workspace overrides (`w.addPrelude`, `w.removePrelude`, `w.clearPreludes`).
fn apply_effective_preludes(fe: &mut Frontend, cfg: &JobConfig, pkg_preludes: &[String]) {
    if !cfg.preludes_cleared
        && cfg.added_preludes.is_empty()
        && cfg.removed_preludes.is_empty()
        && pkg_preludes.is_empty()
    {
        return;
    }
    let mut effective: Vec<String> = Vec::new();
    let mut push_unique = |p: &str| {
        if !effective.iter().any(|e| e == p) {
            effective.push(p.to_owned());
        }
    };
    if !cfg.preludes_cleared {
        match cfg.libs {
            1 => push_unique("std.core.prelude"),
            2 => {}
            _ => {
                push_unique("std.core.prelude");
                push_unique("std.prelude");
            }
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

/// Adds any manually registered `.dk` files (`addFile`) and globbed module directories (`addModule`)
/// to `app`, skipping files already loaded into the package.
fn add_extra_sources(
    fe: &mut Frontend,
    app: dark_lang_frontend::ids::PackageId,
    root: &Path,
    cfg: &JobConfig,
    files: &mut Vec<FileId>,
) -> Result<(), String> {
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

/// Builds all declared C/C++ libraries and resolves `pkg-config` entries, registering their
/// header search directories with `dark_lang_clang_import` (for `use @c(...)`) and returning
/// `(extra_link_libs, extra_link_args)` for the AOT linker.
fn prepare_native_libs(
    root: &Path,
    is_release: bool,
    root_c_libs: &[crate::clib::CLibSpec],
    dep_c_libs: &[crate::clib::CLibSpec],
    root_pkg_configs: &[String],
    dep_pkg_configs: &[String],
) -> Result<(Vec<String>, Vec<String>), String> {
    let mut link_libs = Vec::new();
    let mut link_args = Vec::new();

    for spec in root_c_libs.iter().chain(dep_c_libs.iter()) {
        let (archive_opt, include_dirs) = crate::clib::build_c_library(root, spec, is_release)?;
        for dir in &include_dirs {
            dark_lang_clang_import::add_default_search_dir(dir);
        }
        if let Some(archive) = archive_opt {
            link_args.push(archive.to_string_lossy().into_owned());
            if spec.cpp {
                let cpp_lib = if cfg!(target_os = "macos") { "c++" } else { "stdc++" };
                if !link_libs.iter().any(|l| l == cpp_lib) {
                    link_libs.push(cpp_lib.to_owned());
                }
            }
        }
    }

    for name in root_pkg_configs.iter().chain(dep_pkg_configs.iter()) {
        let (include_dirs, pc_libs, pc_args) = crate::clib::resolve_pkg_config(name)?;
        for dir in &include_dirs {
            dark_lang_clang_import::add_default_search_dir(dir);
        }
        link_libs.extend(pc_libs);
        link_args.extend(pc_args);
    }

    Ok((link_libs, link_args))
}

/// Resolves the transitive local-path dependency graph (via `pkg.dk` static `dependencies`),
/// runs any library `pkg.dk` `setup(p: inout Package)` in a restricted VM, loads each dependency
/// into its own frontend package (`fe.add_package(name)`), applies package defines, and returns
/// any native links, preludes, C libraries, and pkg-config entries requested by dependencies.
fn add_package_deps(
    fe: &mut Frontend,
    root: &Path,
    cfg: &JobConfig,
    lib_dir: &str,
    files: &mut Vec<FileId>,
) -> Result<DepArtifacts, String> {
    if cfg.deps.is_empty() {
        return Ok(DepArtifacts::default());
    }
    let resolved = crate::pkg::resolve_and_setup_deps(root, cfg, lib_dir, false)?;
    let mut artifacts = DepArtifacts::default();
    for dep in resolved {
        let dep_pkg = fe.add_package(&dep.name);
        let setup_out = dep.setup;
        for p in &setup_out.preludes {
            if !artifacts.preludes.contains(p) {
                artifacts.preludes.push(p.clone());
            }
        }

        for (k, v) in &setup_out.defines {
            fe.define(k, CtValue::Bytes(v.as_bytes().into()));
        }
        for (kind, name) in setup_out.links {
            if kind == 3 {
                // Search path relative to this dependency's directory.
                let full = dep.dir.join(&name);
                artifacts.links.push((kind, full.to_string_lossy().into_owned()));
            } else {
                artifacts.links.push((kind, name));
            }
        }
        artifacts.c_libs.extend(setup_out.c_libs);
        artifacts.pkg_configs.extend(setup_out.pkg_configs);

        let has_explicit_sources = !setup_out.dirs.is_empty()
            || !setup_out.files.is_empty()
            || !setup_out.sources.is_empty();

        if has_explicit_sources {
            for (dir_rel, mount_name) in &setup_out.dirs {
                let dir_path = dep.dir.join(dir_rel);
                if !dir_path.is_dir() {
                    return Err(format!(
                        "package `{}` `addDir(\"{dir_rel}\")` does not exist in {}",
                        dep.name,
                        dep.dir.display()
                    ));
                }
                for (rel, content) in package_files(&dir_path, None)
                    .map_err(|e| format!("can't read package `{}` dir `{}`: {e}", dep.name, dir_path.display()))?
                {
                    let virtual_rel = if mount_name.is_empty() {
                        rel
                    } else {
                        format!("{}/{rel}", mount_name.replace('.', "/"))
                    };
                    files.push(fe.add_file(dep_pkg, &virtual_rel, content));
                }
            }
            for (file_rel, mod_name) in &setup_out.files {
                let file_path = dep.dir.join(file_rel);
                let content = std::fs::read_to_string(&file_path)
                    .map_err(|e| format!("can't read package `{}` file `{}`: {e}", dep.name, file_path.display()))?;
                let virtual_rel = if mod_name.is_empty() {
                    file_rel.clone()
                } else {
                    let mut p = mod_name.replace('.', "/");
                    if !p.ends_with(".dk") {
                        p.push_str(".dk");
                    }
                    p
                };
                files.push(fe.add_file(dep_pkg, &virtual_rel, content));
            }
            for (mod_name, src_text) in &setup_out.sources {
                let mut virtual_rel = mod_name.replace('.', "/");
                if !virtual_rel.ends_with(".dk") {
                    virtual_rel.push_str(".dk");
                }
                files.push(fe.add_file(dep_pkg, &virtual_rel, src_text.clone()));
            }
        } else {
            let has_root_dk = std::fs::read_dir(&dep.dir)
                .map_err(|e| format!("can't read dependency `{}` in {}: {e}", dep.name, dep.dir.display()))?
                .flatten()
                .any(|ent| {
                    let name = ent.file_name().to_string_lossy().into_owned();
                    ent.path().is_file()
                        && name.ends_with(".dk")
                        && !matches!(name.as_str(), "build.dk" | "pkg.dk")
                });
            let src_root = if !has_root_dk && dep.dir.join("src").is_dir() {
                dep.dir.join("src")
            } else {
                dep.dir.clone()
            };
            for (rel, content) in package_files(&src_root, None)
                .map_err(|e| format!("can't read dependency `{}` in {}: {e}", dep.name, src_root.display()))?
            {
                files.push(fe.add_file(dep_pkg, &rel, content));
            }
        }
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
        let (mut fe, mut files, _) = setup_frontend(cfg, lib_dir, false, false, consumer.clone())?;
        let app = fe.add_package("app");
        let prog = fe.add_file(app, file_name, source_text.clone());
        files.push(prog);
        emit_phase(event_tx, 1, file_name);
        let key = fe.key(UnitId::File(prog), FileStage::Declared);
        if matches!(fe.run(&[key]), Outcome::Done)
            && !consumer.seen_error()
            && let Some(mutated) = run_declared_intercept(&fe, prog, &source_text, tx, rx)
        {
            source_text = mutated;
        }
    }

    let mut text = source_text;
    if starts {
        text.push_str(
            "\nuse std.start.{ startProgram }\n__start :: fn(argc: i32, argv: u64) -> i32 = startProgram(main, argc, argv)\n",
        );
    }

    let consumer = Arc::new(ErrorTrackingConsumer::new(StreamConsumer::stderr(ColorChoice::Auto)));
    let (mut fe, mut files, target_spec) = setup_frontend(cfg, lib_dir, false, allow_project_code, consumer.clone())?;
    let app = fe.add_package("app");
    if let Some(parent) = src_path.parent()
        && !parent.as_os_str().is_empty()
        && parent.exists()
    {
        dark_lang_clang_import::add_default_search_dir(parent);
    }
    let program = fe.add_file(app, file_name, text.clone());
    files.push(program);
    if !sources_rel.is_empty() {
        let sdir = root.join(sources_rel);
        for (rel, content) in package_files(&sdir, Some(&src_path))
            .map_err(|e| format!("can't read package in {}: {e}", sdir.display()))?
        {
            files.push(fe.add_file(app, &rel, content));
        }
    }
    add_extra_sources(&mut fe, app, root, cfg, &mut files)?;
    let dep_artifacts = add_package_deps(&mut fe, root, cfg, lib_dir, &mut files)?;
    let (native_link_libs, native_link_args) = prepare_native_libs(
        root,
        cfg.mode == 1,
        &cfg.c_libs,
        &dep_artifacts.c_libs,
        &cfg.pkg_configs,
        &dep_artifacts.pkg_configs,
    )?;
    apply_effective_preludes(&mut fe, cfg, &dep_artifacts.preludes);

    emit_phase(event_tx, 0, file_name);
    let keys: Vec<_> = files
        .iter()
        .map(|&f| fe.key(UnitId::File(f), FileStage::Imported))
        .collect();
    if let Outcome::Stuck(report) = fe.run(&keys) {
        return Err(format!("the build is stuck: {report:?}"));
    }
    emit_phase(event_tx, 2, file_name);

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
        let aot_opts = AotOptions {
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
            ..AotOptions::default()
        };
        if let Err(e) = compile_aot(&MlirProgram::Built(lowered.built), &aot_opts) {
            eprintln!("error: AOT compilation failed:\n{e}");
            return Ok(false);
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
    let source_text = std::fs::read_to_string(&src_path)
        .map_err(|e| format!("can't read {}: {e}", src_path.display()))?;

    emit_phase(Some(event_tx), 0, file_name);
    let consumer = Arc::new(ErrorTrackingConsumer::new(StreamConsumer::stderr(ColorChoice::Auto)));
    let (mut scan_fe, mut files, _) = setup_frontend(cfg, lib_dir, true, true, consumer.clone())?;
    let app = scan_fe.add_package("app");
    if let Some(parent) = src_path.parent()
        && !parent.as_os_str().is_empty()
        && parent.exists()
    {
        dark_lang_clang_import::add_default_search_dir(parent);
    }
    let program = scan_fe.add_file(app, file_name, source_text.clone());
    files.push(program);
    if !sources_rel.is_empty() {
        let sdir = root.join(sources_rel);
        for (rel, content) in package_files(&sdir, Some(&src_path))
            .map_err(|e| format!("can't read package in {}: {e}", sdir.display()))?
        {
            files.push(scan_fe.add_file(app, &rel, content));
        }
    }
    add_extra_sources(&mut scan_fe, app, root, cfg, &mut files)?;
    let scan_deps = add_package_deps(&mut scan_fe, root, cfg, lib_dir, &mut files)?;
    let (native_link_libs, native_link_args) = prepare_native_libs(
        root,
        cfg.mode == 1,
        &cfg.c_libs,
        &scan_deps.c_libs,
        &cfg.pkg_configs,
        &scan_deps.pkg_configs,
    )?;
    apply_effective_preludes(&mut scan_fe, cfg, &scan_deps.preludes);

    let keys: Vec<_> = files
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
        if tree.kind(attrs) != K::Attrs {
            continue;
        }
        let mut found_test = false;
        let mut slow = false;
        let mut ignore: Option<String> = None;
        let mut panics: Option<String> = None;
        for group in tree.nodes(attrs).filter(|&g| tree.kind(g) == K::MetaAttrs) {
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
                     match {}() {{\n\
                         .ok(_) => {{ rc = 0 }},\n\
                         .err(e) => {{\n\
                             __dark_test_io.eprintln(f\"test returned error: {{e:?}}\")\n\
                             rc = 1\n\
                         }}\n\
                     }}\n\
                 }}\n",
                t.name
            ));
        } else {
            harness.push_str(&format!(
                "    if idx == {idx} {{ {}(); rc = 0 }}\n",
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
        let (mut fe, _, _) = setup_frontend(cfg, lib_dir, true, true, consumer2.clone())?;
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
        let dep_artifacts2 = add_package_deps(&mut fe, root, cfg, lib_dir, &mut extra2)?;
        apply_effective_preludes(&mut fe, cfg, &dep_artifacts2.preludes);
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
        let aot_opts = AotOptions {
            opt_level: cfg.opt_level(),
            output: Some(bin_path.to_path_buf()),
            entry_symbol,
            entry_return: EntryReturn::Start,
            link_libs,
            link_args,
            ..AotOptions::default()
        };
        compile_aot(&MlirProgram::Built(lowered.built), &aot_opts)?;
        Ok(discovered.into_iter().map(|(t, _)| t).collect())
    }
}
