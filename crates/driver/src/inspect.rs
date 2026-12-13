//! Cached `build.dk` / `pkg.dk` workspace inspection for editor tooling (`dark-lang-lsp`).
//!
//! Runs `build.dk` (or a library's `pkg.dk`) in an isolated inspect-only VM without compiling or
//! executing any project artifacts, caches the resulting [`WorkspaceSnapshot`] by manifest mtimes,
//! and exposes resolved dependencies, `addSyntax` files, preludes, defines, and C include dirs.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::UNIX_EPOCH;

use dark_lang_dil::vm::{Value, Vm};

use crate::compile::JobConfig;
use crate::pkg::{has_pkg_setup, load_std_pkg_setup, resolve_and_setup_deps, run_pkg_setup};

/// Resolved dependency metadata returned by [`inspect_workspace_for_file`].
#[derive(Clone, Debug)]
pub struct ResolvedDepSnapshot {
    pub name: String,
    pub dir: PathBuf,
    pub trusted: bool,
    pub dirs: Vec<(String, String)>,
    pub files: Vec<(String, String)>,
    pub syntax_files: Vec<(String, String, bool)>,
    pub sources: Vec<(String, String)>,
    pub preludes: Vec<String>,
    pub defines: Vec<(String, String)>,
    pub c_include_dirs: Vec<PathBuf>,
}

/// Snapshot of a project's `build.dk` or `pkg.dk` configuration for LSP semantic analysis.
#[derive(Clone, Debug, Default)]
pub struct WorkspaceSnapshot {
    /// Directory containing `build.dk` or `pkg.dk`.
    pub root: PathBuf,
    /// `true` when discovered from a standalone library `pkg.dk` (no `build.dk`).
    pub is_library_pkg: bool,
    /// `0 = std`, `1 = none`.
    pub libs: i64,
    /// Preludes exported by `std/pkg.dk` (when `libs == 0`).
    pub std_preludes: Vec<String>,
    pub preludes_cleared: bool,
    pub added_preludes: Vec<String>,
    pub removed_preludes: Vec<String>,
    pub extra_files: Vec<(String, String)>,
    pub syntax_files: Vec<(String, String, bool)>,
    pub extra_modules: Vec<(String, String)>,
    pub defines: Vec<(String, String)>,
    pub c_include_dirs: Vec<PathBuf>,
    pub deps: Vec<ResolvedDepSnapshot>,
}

fn file_mtime_nanos(path: &Path) -> u128 {
    std::fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos())
}

fn find_manifest_root(file: &Path) -> Option<(PathBuf, bool)> {
    let mut dir = if file.is_dir() {
        file.to_path_buf()
    } else {
        file.parent()?.to_path_buf()
    };
    for _ in 0..10 {
        if dir.join("build.dk").is_file() {
            return Some((dir, false));
        }
        if dir.join("pkg.dk").is_file() {
            return Some((dir, true));
        }
        if !dir.pop() {
            break;
        }
    }
    None
}

fn declares_fn(text: &str, name: &str) -> bool {
    text.lines().any(|line| {
        line.trim_start()
            .strip_prefix(name)
            .map(str::trim_start)
            .and_then(|r| r.strip_prefix("::"))
            .map(str::trim_start)
            .is_some_and(|r| r.starts_with("fn"))
    })
}

fn manifest_signature(root: &Path, is_pkg: bool, dep_dirs: &[PathBuf]) -> u128 {
    let mut sig = file_mtime_nanos(&root.join(if is_pkg { "pkg.dk" } else { "build.dk" }));
    for d in dep_dirs {
        sig = sig.wrapping_mul(31).wrapping_add(file_mtime_nanos(&d.join("pkg.dk")));
    }
    sig
}

/// Inspects the nearest `build.dk` or `pkg.dk` enclosing `file`, returning a cached
/// [`WorkspaceSnapshot`] (or `Ok(None)` if `file` is not inside a Dark project).
pub fn inspect_workspace_for_file(file: &Path, lib_dir: &str) -> Result<Option<WorkspaceSnapshot>, String> {
    let Some((raw_root, is_pkg)) = find_manifest_root(file) else {
        return Ok(None);
    };
    let root = std::fs::canonicalize(&raw_root).unwrap_or(raw_root);

    static CACHE: OnceLock<Mutex<HashMap<(PathBuf, bool), (u128, WorkspaceSnapshot)>>> = OnceLock::new();
    let cache_key = (root.clone(), is_pkg);
    {
        let guard = CACHE
            .get_or_init(|| Mutex::new(HashMap::new()))
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some((saved_sig, snap)) = guard.get(&cache_key) {
            let dep_dirs: Vec<PathBuf> = snap.deps.iter().map(|d| d.dir.clone()).collect();
            let cur_sig = manifest_signature(&root, is_pkg, &dep_dirs);
            if *saved_sig == cur_sig {
                return Ok(Some(snap.clone()));
            }
        }
    }

    let snap = if is_pkg {
        inspect_library_pkg(&root, lib_dir)?
    } else {
        match inspect_build_dk(&root, lib_dir)? {
            Some(s) => s,
            None => return Ok(None),
        }
    };

    let dep_dirs: Vec<PathBuf> = snap.deps.iter().map(|d| d.dir.clone()).collect();
    let sig = manifest_signature(&root, is_pkg, &dep_dirs);
    CACHE
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(cache_key, (sig, snap.clone()));
    Ok(Some(snap))
}

fn inspect_build_dk(root: &Path, lib_dir: &str) -> Result<Option<WorkspaceSnapshot>, String> {
    let build_file = root.join("build.dk");
    let mut text = std::fs::read_to_string(&build_file)
        .map_err(|e| format!("can't read {}: {e}", build_file.display()))?;
    if declares_fn(&text, "main") || !declares_fn(&text, "build") {
        return Ok(None);
    }
    text.push_str(
        "\n__dark_inspect_b :: use std.build\n\
         __dark_inspect_main :: fn(args: []str) -> i32 {\n\
             r := __dark_inspect_b.start(args)\n\
             build(&r.w)\n\
             j := __dark_inspect_b.Job.new()\n\
             j.setOptions(libs = r.w.options.libs)\n\
             r.w.pkg.applyToJob(j)\n\
             return 0\n\
         }\n\
         use std.start.{ startProgram }\n\
         __start :: fn(argc: i32, argv: u64) -> i32 = startProgram(__dark_inspect_main, argc, argv)\n",
    );

    let (built, start_sym) = crate::pkg::compile_plugin_script("build.dk inspect", text, lib_dir)?;
    let vm = Vm::new();
    let asked = crate::host(&vm, root.to_path_buf(), lib_dir.to_owned())?;
    vm.add_comptime_built(&built, "build.dk")
        .map_err(|e| format!("build.dk inspect failed to load into VM:\n{e}"))?;
    let target = dark_lang_features::target::TargetSpec::host(false).triple.llvm_string();
    let folder = root.file_name().and_then(|n| n.to_str()).unwrap_or("app");
    let run_args = vec!["check".to_owned(), folder.to_owned(), target];
    let prog_display = build_file.to_string_lossy();
    let (_cstrings, ptrs) = crate::compile::make_c_argv(&prog_display, &run_args);
    let values = [
        Value::Int(ptrs.len() as i64),
        Value::Int(ptrs.as_ptr() as usize as i64),
    ];
    let _ = vm
        .call(&start_sym, &values)
        .map_err(|e| format!("build.dk inspect execution failed:\n{e}"))?;

    let cfg = {
        let guard = asked.0.lock().expect("not poisoned");
        let Some(job) = guard.jobs.first() else {
            return Ok(None);
        };
        JobConfig::from_job(job)
    };

    let std_preludes = if cfg.libs == 1 {
        Vec::new()
    } else {
        load_std_pkg_setup(&cfg, lib_dir)
            .map(|s| s.preludes)
            .unwrap_or_else(|_| vec!["std.core.prelude".to_owned(), "std.prelude".to_owned()])
    };

    let resolved = resolve_and_setup_deps(root, &cfg, lib_dir, false)?;
    let mut c_include_dirs = Vec::new();
    for clib in &cfg.c_libs {
        for inc in &clib.include {
            c_include_dirs.push(root.join(inc));
        }
    }

    let deps = resolved
        .into_iter()
        .map(|d| {
            let mut dep_incs = Vec::new();
            for clib in &d.setup.c_libs {
                for inc in &clib.include {
                    dep_incs.push(d.dir.join(inc));
                }
            }
            ResolvedDepSnapshot {
                name: d.name,
                dir: d.dir,
                trusted: d.trusted,
                dirs: d.setup.dirs,
                files: d.setup.files,
                syntax_files: d.setup.syntax_files,
                sources: d.setup.sources,
                preludes: d.setup.preludes,
                defines: d.setup.defines,
                c_include_dirs: dep_incs,
            }
        })
        .collect();

    Ok(Some(WorkspaceSnapshot {
        root: root.to_path_buf(),
        is_library_pkg: false,
        libs: cfg.libs,
        std_preludes,
        preludes_cleared: cfg.preludes_cleared,
        added_preludes: cfg.added_preludes,
        removed_preludes: cfg.removed_preludes,
        extra_files: cfg.extra_files,
        syntax_files: cfg.syntax_files,
        extra_modules: cfg.extra_modules,
        defines: cfg.defines,
        c_include_dirs,
        deps,
    }))
}

fn inspect_library_pkg(root: &Path, lib_dir: &str) -> Result<WorkspaceSnapshot, String> {
    let pkg_name = root.file_name().and_then(|n| n.to_str()).unwrap_or("pkg");
    let empty_cfg = JobConfig::default_for_inspect();
    let setup = if has_pkg_setup(root)? {
        run_pkg_setup(pkg_name, root, &[(255, String::new())], &[], &empty_cfg, lib_dir)?
    } else {
        Default::default()
    };
    let std_preludes = load_std_pkg_setup(&empty_cfg, lib_dir)
        .map(|s| s.preludes)
        .unwrap_or_else(|_| vec!["std.core.prelude".to_owned(), "std.prelude".to_owned()]);

    let mut dep_cfg = JobConfig::default_for_inspect();
    dep_cfg.deps = setup.deps.clone();
    let resolved = if dep_cfg.deps.is_empty() {
        Vec::new()
    } else {
        resolve_and_setup_deps(root, &dep_cfg, lib_dir, false)?
    };
    let mut c_include_dirs = Vec::new();
    for clib in &setup.c_libs {
        for inc in &clib.include {
            c_include_dirs.push(root.join(inc));
        }
    }
    let deps = resolved
        .into_iter()
        .map(|d| {
            let mut dep_incs = Vec::new();
            for clib in &d.setup.c_libs {
                for inc in &clib.include {
                    dep_incs.push(d.dir.join(inc));
                }
            }
            ResolvedDepSnapshot {
                name: d.name,
                dir: d.dir,
                trusted: d.trusted,
                dirs: d.setup.dirs,
                files: d.setup.files,
                syntax_files: d.setup.syntax_files,
                sources: d.setup.sources,
                preludes: d.setup.preludes,
                defines: d.setup.defines,
                c_include_dirs: dep_incs,
            }
        })
        .collect();

    Ok(WorkspaceSnapshot {
        root: root.to_path_buf(),
        is_library_pkg: true,
        libs: 0,
        std_preludes,
        preludes_cleared: false,
        added_preludes: setup.preludes,
        removed_preludes: Vec::new(),
        extra_files: setup.files,
        syntax_files: setup.syntax_files,
        extra_modules: setup.dirs,
        defines: setup.defines,
        c_include_dirs,
        deps,
    })
}
