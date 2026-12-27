//! Restricted in-process `pkg.dk` `setup(p: inout Package)` runner and transitive dependency
//! graph resolver with capability-based permissions granted exclusively by the root `build.dk`.

use std::collections::{HashMap, HashSet};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use dark_lang_diagnostics::consumer::{ColorChoice, StreamConsumer};
use dark_lang_dil::vm::{Value, Vm};
use dark_lang_frontend::ids::EntityId;
use dark_lang_frontend::sched::Outcome;
use dark_lang_frontend::session::Frontend;
use dark_lang_frontend::units::entity::EntityKind;
use dark_lang_frontend::units::{EntityStage, FileStage, UnitId};
use dark_lang_frontend::workspace::{BuildPermissions, Workspace};

use crate::clib::{CLibSpec, SwiftLibSpec, decode_c_lib_spec, decode_swift_lib_spec, validate_rel_path};
use crate::compile::JobConfig;
use crate::git::{DepOrigin, GitDep, Lockfile, fetch_git_dep};
use crate::semver::{Version, VersionReq, resolve_registry_dep};
use crate::{vm_fields, vm_str};

/// Output collected from running a library's `pkg.dk` `setup(p: inout Package)`.
#[derive(Clone, Debug, Default)]
pub(crate) struct PkgSetupOutput {
    pub dirs: Vec<(String, String)>,
    pub files: Vec<(String, String)>,
    pub syntax_files: Vec<(String, String, bool)>,
    pub plugins: Vec<String>,
    pub sources: Vec<(String, String)>,
    pub defines: Vec<(String, String)>,
    pub links: Vec<(i64, String)>,
    pub deps: Vec<(String, DepOrigin)>,
    pub preludes: Vec<String>,
    pub c_libs: Vec<CLibSpec>,
    pub swift_libs: Vec<SwiftLibSpec>,
    pub pkg_configs: Vec<String>,
}

/// A resolved local-path dependency together with its `setup` output.
#[derive(Clone, Debug)]
pub(crate) struct ResolvedDep {
    pub name: String,
    pub dir: PathBuf,
    pub setup: PkgSetupOutput,
    pub trusted: bool,
}

/// A discovered build plugin command exported by a trusted dependency's `pkg.dk`.
#[derive(Clone, Debug)]
pub(crate) struct LoadedPkgPlugin {
    pub pkg_name: String,
    pub plugin_path: PathBuf,
    pub cmd_name: String,
    pub about: String,
}

/// Loads `std`'s package setup by running `<lib_dir>/std/pkg.dk` (backed by the unified
/// `run_pkg_setup` in-process and `~/.dark/cache/pkg/` cache).
pub(crate) fn load_std_pkg_setup(cfg: &JobConfig, lib_dir: &str) -> Result<PkgSetupOutput, String> {
    let std_dir = Path::new(lib_dir).join("std");
    let pkg_file = std_dir.join("pkg.dk");
    if !pkg_file.is_file() {
        return Ok(PkgSetupOutput {
            dirs: vec![(".".to_owned(), String::new())],
            preludes: vec!["std.core.prelude".to_owned(), "std.prelude".to_owned()],
            ..Default::default()
        });
    }
    let std_opts: Vec<crate::compile::PkgOptionValue> = cfg.dep_options.get("std").cloned().unwrap_or_default();
    run_pkg_setup("std", &std_dir, &[(255, String::new())], &std_opts, cfg, lib_dir)
}

fn pkg_cache_dir() -> Option<PathBuf> {
    if let Some(h) = std::env::var_os("HOME") {
        let dir = PathBuf::from(h).join(".dark").join("cache").join("pkg");
        if dir.is_dir() || std::fs::create_dir_all(&dir).is_ok() {
            return Some(dir);
        }
    }
    Some(std::env::temp_dir().join("dark_pkg_cache"))
}

fn join_escaped_list(items: &[String]) -> String {
    items
        .iter()
        .map(|s| crate::cache::escape_field(s).replace('\x1f', "\\x1f"))
        .collect::<Vec<_>>()
        .join("\x1f")
}

fn split_escaped_list(s: &str) -> Vec<String> {
    if s.is_empty() {
        return Vec::new();
    }
    s.split('\x1f')
        .map(|p| crate::cache::unescape_field(&p.replace("\\x1f", "\x1f")))
        .collect()
}

fn serialize_pkg_setup_cache(out: &PkgSetupOutput) -> String {
    use crate::cache::escape_field as esc;
    let mut s = String::new();
    for (p, m, pre) in &out.syntax_files {
        s.push_str(&format!("syntax\t{}\t{}\t{}\n", esc(p), esc(m), if *pre { 1 } else { 0 }));
    }
    for pl in &out.plugins {
        s.push_str(&format!("plugin\t{}\n", esc(pl)));
    }
    for (d, m) in &out.dirs {
        s.push_str(&format!("dir\t{}\t{}\n", esc(d), esc(m)));
    }
    for (f, m) in &out.files {
        s.push_str(&format!("file\t{}\t{}\n", esc(f), esc(m)));
    }
    for (m, src) in &out.sources {
        s.push_str(&format!("source\t{}\t{}\n", esc(m), esc(src)));
    }
    for p in &out.preludes {
        s.push_str(&format!("prelude\t{}\n", esc(p)));
    }
    for (k, v) in &out.defines {
        s.push_str(&format!("define\t{}\t{}\n", esc(k), esc(v)));
    }
    for (k, v) in &out.links {
        s.push_str(&format!("link\t{k}\t{}\n", esc(v)));
    }
    for (name, origin) in &out.deps {
        match origin {
            DepOrigin::Path(dir) => s.push_str(&format!("dep_path\t{}\t{}\n", esc(name), esc(dir))),
            DepOrigin::Git(g) => s.push_str(&format!(
                "dep_git\t{}\t{}\t{}\t{}\t{}\n",
                esc(name),
                esc(&g.url),
                esc(g.tag.as_deref().unwrap_or("")),
                esc(g.branch.as_deref().unwrap_or("")),
                esc(g.commit.as_deref().unwrap_or("")),
            )),
            DepOrigin::Registry(req) => s.push_str(&format!("dep_reg\t{}\t{}\n", esc(name), esc(req))),
        }
    }
    for p in &out.pkg_configs {
        s.push_str(&format!("pkgconfig\t{}\n", esc(p)));
    }
    for c in &out.c_libs {
        s.push_str(&format!(
            "clib\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
            esc(&c.base_dir.to_string_lossy()),
            esc(&c.name),
            join_escaped_list(&c.sources),
            join_escaped_list(&c.include),
            join_escaped_list(&c.defines),
            join_escaped_list(&c.flags),
            if c.cpp { 1 } else { 0 },
            esc(c.std.as_deref().unwrap_or("")),
            join_escaped_list(&c.frameworks),
        ));
    }
    for sw in &out.swift_libs {
        s.push_str(&format!(
            "swiftlib\t{}\t{}\t{}\t{}\t{}\n",
            esc(&sw.base_dir.to_string_lossy()),
            esc(&sw.name),
            join_escaped_list(&sw.sources),
            join_escaped_list(&sw.frameworks),
            join_escaped_list(&sw.flags),
        ));
    }
    s
}

fn parse_pkg_setup_cache(text: &str) -> Option<PkgSetupOutput> {
    use crate::cache::unescape_field as unesc;
    let mut out = PkgSetupOutput::default();
    for line in text.lines() {
        if line.is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split('\t').collect();
        match parts.as_slice() {
            ["syntax", p, m, pre] => out.syntax_files.push((unesc(p), unesc(m), *pre == "1")),
            ["plugin", pl] => out.plugins.push(unesc(pl)),
            ["dir", d, m] => out.dirs.push((unesc(d), unesc(m))),
            ["file", f, m] => out.files.push((unesc(f), unesc(m))),
            ["source", m, src] => out.sources.push((unesc(m), unesc(src))),
            ["prelude", p] => out.preludes.push(unesc(p)),
            ["define", k, v] => out.defines.push((unesc(k), unesc(v))),
            ["link", k, v] => out.links.push((k.parse().ok()?, unesc(v))),
            ["dep_path", name, dir] => out.deps.push((unesc(name), DepOrigin::Path(unesc(dir)))),
            ["dep_git", name, url, tag, branch, commit] => out.deps.push((
                unesc(name),
                DepOrigin::Git(GitDep {
                    url: unesc(url),
                    tag: (!tag.is_empty()).then(|| unesc(tag)),
                    branch: (!branch.is_empty()).then(|| unesc(branch)),
                    commit: (!commit.is_empty()).then(|| unesc(commit)),
                }),
            )),
            ["dep_reg", name, req] => out.deps.push((unesc(name), DepOrigin::Registry(unesc(req)))),
            ["pkgconfig", p] => out.pkg_configs.push(unesc(p)),
            ["clib", base, name, srcs, incs, defs, flags, cpp, std, fws] => out.c_libs.push(CLibSpec {
                base_dir: PathBuf::from(unesc(base)),
                name: unesc(name),
                sources: split_escaped_list(srcs),
                include: split_escaped_list(incs),
                defines: split_escaped_list(defs),
                flags: split_escaped_list(flags),
                cpp: *cpp == "1",
                std: (!std.is_empty()).then(|| unesc(std)),
                frameworks: split_escaped_list(fws),
            }),
            ["swiftlib", base, name, srcs, fws, flags] => out.swift_libs.push(SwiftLibSpec {
                base_dir: PathBuf::from(unesc(base)),
                name: unesc(name),
                sources: split_escaped_list(srcs),
                frameworks: split_escaped_list(fws),
                flags: split_escaped_list(flags),
            }),
            _ => return None,
        }
    }
    Some(out)
}

/// Returns `true` if `pkg_dir/pkg.dk` exists and declares a `setup` function.
pub(crate) fn has_pkg_setup(pkg_dir: &Path) -> Result<bool, String> {
    let pkg_file = pkg_dir.join("pkg.dk");
    if !pkg_file.is_file() {
        return Ok(false);
    }
    let text = std::fs::read_to_string(&pkg_file)
        .map_err(|e| format!("can't read {}: {e}", pkg_file.display()))?;
    Ok(text.lines().any(|line| {
        line.trim_start()
            .strip_prefix("setup")
            .map(str::trim_start)
            .and_then(|r| r.strip_prefix("::"))
            .map(str::trim_start)
            .is_some_and(|r| r.starts_with("fn"))
    }))
}

fn has_granted_permission(granted: &[(u8, String)], kind: u8, pattern: &str) -> bool {
    granted.iter().any(|(gk, gpat)| {
        *gk == 255
            || (*gk == kind
                && (gpat.is_empty() || gpat == "*" || gpat == "**" || gpat == pattern))
    })
}

/// Resolves the transitive dependency graph (local path + git) starting from the root's `w.dependency(...)`
/// declarations, fetching git deps into `~/.dark/cache` and pinning/verifying `dark.lock`, running each
/// library's `pkg.dk` `setup(p: inout Package)` in a restricted VM with only root-granted capabilities,
/// and enforcing root overrides, conflict detection, repo-boundary path checks, and strict DAG (cycle detection).
pub(crate) fn resolve_and_setup_deps(
    root: &Path,
    cfg: &JobConfig,
    lib_dir: &str,
    force_update: bool,
) -> Result<Vec<ResolvedDep>, String> {
    let root_overrides: HashMap<String, DepOrigin> = cfg.deps.iter().cloned().collect();
    let mut lock = Lockfile::load(root)?;

    let mut perms_by_pkg: HashMap<String, Vec<(u8, String)>> = HashMap::new();
    for (name, kind, pat) in &cfg.dep_permissions {
        perms_by_pkg
            .entry(name.clone())
            .or_default()
            .push((*kind, pat.clone()));
    }

    let mut resolved_map: HashMap<String, ResolvedDep> = HashMap::new();
    let mut resolved_versions: HashMap<String, Version> = HashMap::new();
    let mut registry_reqs: HashMap<String, Vec<VersionReq>> = HashMap::new();
    let mut order: Vec<String> = Vec::new();
    let mut visiting: Vec<String> = Vec::new();
    let mut visited: HashSet<String> = HashSet::new();

    #[allow(clippy::too_many_arguments)]
    fn visit(
        name: &str,
        origin: &DepOrigin,
        parent_dir: &Path,
        parent_git_root: Option<&Path>,
        root: &Path,
        cfg: &JobConfig,
        lib_dir: &str,
        force_update: bool,
        lock: &mut Lockfile,
        root_overrides: &HashMap<String, DepOrigin>,
        perms_by_pkg: &HashMap<String, Vec<(u8, String)>>,
        resolved_map: &mut HashMap<String, ResolvedDep>,
        resolved_versions: &mut HashMap<String, Version>,
        registry_reqs: &mut HashMap<String, Vec<VersionReq>>,
        order: &mut Vec<String>,
        visiting: &mut Vec<String>,
        visited: &mut HashSet<String>,
    ) -> Result<(), String> {
        if let Some(pos) = visiting.iter().position(|n| n == name) {
            let mut cycle: Vec<&str> = visiting[pos..].iter().map(String::as_str).collect();
            cycle.push(name);
            return Err(format!("dependency cycle: {}", cycle.join(" -> ")));
        }

        let mut re_resolved_registry = false;
        let (dir, own_git_root) = match origin {
            DepOrigin::Path(rel) => {
                let candidate = parent_dir.join(rel);
                let canon = std::fs::canonicalize(&candidate).map_err(|_| {
                    format!(
                        "dependency `{name}` path `{}` does not exist or is not a directory",
                        candidate.display()
                    )
                })?;
                if let Some(git_root) = parent_git_root {
                    let git_canon = std::fs::canonicalize(git_root).unwrap_or_else(|_| git_root.to_path_buf());
                    if !canon.starts_with(&git_canon) {
                        return Err(format!(
                            "git library dependency `{name}` path `{rel}` escapes outside its repository"
                        ));
                    }
                }
                (canon, parent_git_root.map(Path::to_path_buf))
            }
            DepOrigin::Git(git_dep) => {
                let fetched = fetch_git_dep(name, git_dep, lock, force_update)?;
                let canon = std::fs::canonicalize(&fetched).unwrap_or(fetched);
                (canon.clone(), Some(canon))
            }
            DepOrigin::Registry(constraint) => {
                let req = VersionReq::parse(constraint)?;
                let reqs = registry_reqs.entry(name.to_owned()).or_default();
                if !reqs.iter().any(|r| r.raw == req.raw) {
                    reqs.push(req.clone());
                }
                if let Some(existing_ver) = resolved_versions.get(name) {
                    if req.matches(existing_ver) || root_overrides.contains_key(name) {
                        return Ok(());
                    }
                    // Diamond constraint narrowed the compatible version set: re-resolve against all constraints!
                    let (ver, rdir, rgit) = resolve_registry_dep(
                        name,
                        reqs,
                        cfg.registry.as_deref(),
                        root,
                        lock,
                        true,
                    )?;
                    resolved_versions.insert(name.to_owned(), ver);
                    re_resolved_registry = true;
                    (rdir, rgit)
                } else {
                    let (ver, rdir, rgit) = resolve_registry_dep(
                        name,
                        reqs,
                        cfg.registry.as_deref(),
                        root,
                        lock,
                        force_update,
                    )?;
                    resolved_versions.insert(name.to_owned(), ver);
                    (rdir, rgit)
                }
            }
        };

        if !dir.is_dir() {
            return Err(format!(
                "dependency `{name}` path `{}` is not a directory",
                dir.display()
            ));
        }
        if !re_resolved_registry {
            if let Some(existing) = resolved_map.get(name) {
                let existing_canon = std::fs::canonicalize(&existing.dir).unwrap_or_else(|_| existing.dir.clone());
                if existing_canon != dir && !root_overrides.contains_key(name) {
                    return Err(format!(
                        "conflicting sources for dependency `{name}`: `{}` vs `{}` (override it in root `build.dk`)",
                        existing.dir.display(),
                        dir.display()
                    ));
                }
                return Ok(());
            }
            if visited.contains(name) {
                return Ok(());
            }
        }

        visiting.push(name.to_owned());
        let granted = perms_by_pkg.get(name).map(Vec::as_slice).unwrap_or(&[]);
        let pkg_opts = cfg.dep_options.get(name).map(Vec::as_slice).unwrap_or(&[]);
        let setup = if has_pkg_setup(&dir)? {
            run_pkg_setup(name, &dir, granted, pkg_opts, cfg, lib_dir)?
        } else {
            if !pkg_opts.is_empty() {
                return Err(format!(
                    "package `{name}` has no `pkg.dk` `setup`, but received option `{}`",
                    pkg_opts[0].key
                ));
            }
            PkgSetupOutput::default()
        };

        for (child_name, child_origin) in &setup.deps {
            let (effective_origin, effective_parent, effective_git_root) =
                if let Some(ov) = root_overrides.get(child_name) {
                    (ov, root, None)
                } else {
                    (child_origin, dir.as_path(), own_git_root.as_deref())
                };
            visit(
                child_name,
                effective_origin,
                effective_parent,
                effective_git_root,
                root,
                cfg,
                lib_dir,
                force_update,
                lock,
                root_overrides,
                perms_by_pkg,
                resolved_map,
                resolved_versions,
                registry_reqs,
                order,
                visiting,
                visited,
            )?;
        }

        visiting.pop();
        visited.insert(name.to_owned());
        let trusted = cfg.dep_trusted.get(name).copied().unwrap_or(true);
        resolved_map.insert(
            name.to_owned(),
            ResolvedDep {
                name: name.to_owned(),
                dir,
                setup,
                trusted,
            },
        );
        if !order.iter().any(|n| n == name) {
            order.push(name.to_owned());
        }
        Ok(())
    }

    for (name, origin) in &cfg.deps {
        visit(
            name,
            origin,
            root,
            None,
            root,
            cfg,
            lib_dir,
            force_update,
            &mut lock,
            &root_overrides,
            &perms_by_pkg,
            &mut resolved_map,
            &mut resolved_versions,
            &mut registry_reqs,
            &mut order,
            &mut visiting,
            &mut visited,
        )?;
    }

    lock.save(root)?;

    Ok(order
        .into_iter()
        .filter_map(|n| resolved_map.remove(&n))
        .collect())
}

/// Validates that `rel` does not escape outside `pkg_dir` (no `..` traversal or absolute path).
fn validate_pkg_rel_path(pkg_name: &str, rel: &str) -> Result<(), String> {
    let p = Path::new(rel);
    if p.is_absolute()
        || p.components()
            .any(|c| matches!(c, Component::ParentDir | Component::RootDir | Component::Prefix(_)))
    {
        return Err(format!(
            "package `{pkg_name}` path `{rel}` escapes outside the package directory"
        ));
    }
    Ok(())
}

/// Returns `true` if `pkg.dk`'s `setup :: fn(...)` declares a second `Options` parameter.
fn setup_takes_options(text: &str) -> bool {
    text.lines().any(|line| {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed
            .strip_prefix("setup")
            .map(str::trim_start)
            .and_then(|r| r.strip_prefix("::"))
            .map(str::trim_start)
            .and_then(|r| r.strip_prefix("fn"))
            .map(str::trim_start)
            .and_then(|r| r.strip_prefix('('))
        {
            if let Some(close) = rest.find(')') {
                return rest[..close].contains(',');
            }
        }
        false
    })
}

/// Runs a library's `pkg.dk` `setup(p: inout Package)` (or `setup(p: inout Package, opts: Options)`)
/// in an isolated DIL VM exposing ONLY the restricted `Build.Package.*` host functions and enforcing
/// root-granted capabilities.
pub(crate) fn run_pkg_setup(
    pkg_name: &str,
    pkg_dir: &Path,
    granted: &[(u8, String)],
    options: &[crate::compile::PkgOptionValue],
    cfg: &JobConfig,
    lib_dir: &str,
) -> Result<PkgSetupOutput, String> {
    let pkg_file = pkg_dir.join("pkg.dk");
    let raw_text = std::fs::read_to_string(&pkg_file)
        .map_err(|e| format!("can't read {}: {e}", pkg_file.display()))?;

    let use_cache = !crate::cache::is_disabled();
    let canon_dir = pkg_dir.canonicalize().unwrap_or_else(|_| pkg_dir.to_path_buf());
    let mut fp = crate::cache::Fingerprint::new();
    fp.update_compiler_identity();
    fp.update_str("pkg-setup-v2");
    fp.update_str(pkg_name);
    fp.update_str(&canon_dir.to_string_lossy());
    fp.update_str(&raw_text);
    fp.update_opt_str(cfg.target_triple.as_deref());
    fp.update_u64(granted.len() as u64);
    for (k, pat) in granted {
        fp.update_u64(u64::from(*k));
        fp.update_str(pat);
    }
    fp.update_u64(options.len() as u64);
    for o in options {
        fp.update_str(&o.key);
        fp.update_u64(u64::from(o.kind));
        fp.update_str(&o.text_val);
        fp.update_i64(o.int_val);
        fp.update_bool(o.bool_val);
    }
    let fp_hex = fp.finish_hex();

    static PKG_SETUP_MEM: OnceLock<Mutex<HashMap<String, PkgSetupOutput>>> = OnceLock::new();
    if use_cache
        && let Some(hit) = PKG_SETUP_MEM
            .get_or_init(|| Mutex::new(HashMap::new()))
            .lock()
            .expect("not poisoned")
            .get(&fp_hex)
            .cloned()
    {
        return Ok(hit);
    }
    let cache_path = pkg_cache_dir().map(|d| d.join(format!("setup_{fp_hex}.txt")));
    if use_cache
        && let Some(cp) = &cache_path
        && let Ok(cached_text) = std::fs::read_to_string(cp)
        && let Some(parsed) = parse_pkg_setup_cache(&cached_text)
    {
        PKG_SETUP_MEM
            .get_or_init(|| Mutex::new(HashMap::new()))
            .lock()
            .expect("not poisoned")
            .insert(fp_hex, parsed.clone());
        return Ok(parsed);
    }

    let mut text = raw_text;
    if setup_takes_options(&text) {
        text.push_str(
            "\n__dark_build :: use std.build\n\
             __dark_pkg_main :: fn(args: []str) -> i32 = __dark_build.runPackageWithOptions(args, Options, setup)\n\
             use std.start.{ startProgram }\n\
             __start :: fn(argc: i32, argv: u64) -> i32 = startProgram(__dark_pkg_main, argc, argv)\n",
        );
    } else {
        text.push_str(
            "\n__dark_build :: use std.build\n\
             __dark_pkg_main :: fn(args: []str) -> i32 = __dark_build.runPackage(args, setup)\n\
             use std.start.{ startProgram }\n\
             __start :: fn(argc: i32, argv: u64) -> i32 = startProgram(__dark_pkg_main, argc, argv)\n",
        );
    }

    let consumer = StreamConsumer::stderr(ColorChoice::Auto);
    let mut fe = Frontend::new(consumer);
    // `pkg.dk` executes on the host inside the DIL VM, so always compile it for the host with libc enabled
    // regardless of whether the target artifact is freestanding (`w.removeLibc()`) or cross-compiled.
    let mut build_cfg = dark_lang_frontend::workspace::BuildConfig::default();
    build_cfg.permissions = BuildPermissions {
        fs_read: has_granted_permission(granted, 0, ""),
        fs_write: has_granted_permission(granted, 1, ""),
        net: has_granted_permission(granted, 2, ""),
        process: has_granted_permission(granted, 3, ""),
        native: has_granted_permission(granted, 4, ""),
        raw_flags: has_granted_permission(granted, 5, ""),
    };
    fe.set_build_config(build_cfg);
    let std_pkg = fe.add_package("std");
    let std_files = fe
        .add_dir(std_pkg, &Path::new(lib_dir).join("std"))
        .map_err(|e| format!("can't read stdlib in {lib_dir}: {e}"))?;
    let mut ws = Workspace::std(std_pkg);
    let syntax_fid = std_files.iter().copied().find(|&fid| {
        fe.session.sources.get(fid).text.id().replace('\\', "/") == "core/syntax.dk"
    });
    if let Some(sf) = syntax_fid {
        ws.syntax_files.push((sf, true));
    }
    fe.set_workspace(ws);
    let app = fe.add_package("pkg_setup");
    let prog_file = fe.add_file(app, "pkg.dk", text);

    if let Some(sf) = syntax_fid {
        let gkey = fe.key(UnitId::File(sf), FileStage::Grammar);
        if let Outcome::Stuck(report) = fe.run(&[gkey]) {
            return Err(format!("`{pkg_name}` pkg.dk std syntax failed: {report:?}"));
        }
    }
    let prog_import = fe.key(UnitId::File(prog_file), FileStage::Imported);
    if let Outcome::Stuck(report) = fe.run(&[prog_import]) {
        return Err(format!("`{pkg_name}` pkg.dk setup is stuck: {report:?}"));
    }
    fe.check_type_decls(&[prog_file]);
    let bodies: Vec<_> = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .filter(|&e| {
            let entity = fe.session.entities.get(e);
            entity.file == prog_file
                && matches!(entity.kind, EntityKind::Function(_) | EntityKind::Extension)
        })
        .map(|e| fe.key(UnitId::Entity(e), EntityStage::Body))
        .collect();
    if let Outcome::Stuck(report) = fe.run(&bodies) {
        return Err(format!("`{pkg_name}` pkg.dk setup is stuck: {report:?}"));
    }

    let start_entity = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let entity = fe.session.entities.get(e);
            entity.file == prog_file
                && matches!(entity.kind, EntityKind::Function(_))
                && entity
                    .name
                    .is_some_and(|n| fe.session.stores.identifiers().get(n) == "__start")
        })
        .ok_or_else(|| format!("`{pkg_name}` pkg.dk has no `__start` entrypoint"))?;

    let lowered = dark_lang_frontend::lower::lower(&mut fe, &[start_entity])
        .map_err(|e| format!("failed to lower `{pkg_name}` pkg.dk: {e}"))?;
    let start_sym = lowered
        .roots
        .first()
        .map(|(_, sym)| sym.clone())
        .ok_or_else(|| format!("`{pkg_name}` pkg.dk failed to lower `__start`"))?;

    let vm = Vm::new();
    let out = Arc::new(Mutex::new(PkgSetupOutput::default()));
    let granted_vec: Arc<Vec<(u8, String)>> = Arc::new(granted.to_vec());
    let pkg_name_owned = pkg_name.to_owned();

    {
        let state = out.clone();
        let pname = pkg_name_owned.clone();
        vm.add_host_function("__dark_build_pkg_add_dir", move |args| {
            let dir = vm_str(args.get(1).ok_or("missing dir")?)?;
            let name = vm_str(args.get(2).ok_or("missing name")?)?;
            validate_pkg_rel_path(&pname, &dir)?;
            state.lock().expect("not poisoned").dirs.push((dir, name));
            Ok(Value::Int(0))
        })?;
    }
    {
        let state = out.clone();
        let pname = pkg_name_owned.clone();
        vm.add_host_function("__dark_build_pkg_add_file", move |args| {
            let path = vm_str(args.get(1).ok_or("missing path")?)?;
            let module = vm_str(args.get(2).ok_or("missing module")?)?;
            validate_pkg_rel_path(&pname, &path)?;
            state.lock().expect("not poisoned").files.push((path, module));
            Ok(Value::Int(0))
        })?;
    }
    {
        let state = out.clone();
        let pname = pkg_name_owned.clone();
        vm.add_host_function("__dark_build_pkg_add_syntax", move |args| {
            let path = vm_str(args.get(1).ok_or("missing path")?)?;
            let module = vm_str(args.get(2).ok_or("missing module")?)?;
            let prelude = args.get(3).map_or(Ok(0), Value::int)? != 0;
            validate_pkg_rel_path(&pname, &path)?;
            state.lock().expect("not poisoned").syntax_files.push((path, module, prelude));
            Ok(Value::Int(0))
        })?;
    }
    {
        let state = out.clone();
        let pname = pkg_name_owned.clone();
        vm.add_host_function("__dark_build_pkg_add_plugin", move |args| {
            let path = vm_str(args.get(1).ok_or("missing plugin path")?)?;
            validate_rel_path(&pname, &path)?;
            state.lock().expect("not poisoned").plugins.push(path);
            Ok(Value::Int(0))
        })?;
    }
    {
        let state = out.clone();
        vm.add_host_function("__dark_build_pkg_add_source", move |args| {
            let module = vm_str(args.get(1).ok_or("missing module")?)?;
            let src_text = vm_str(args.get(2).ok_or("missing text")?)?;
            state.lock().expect("not poisoned").sources.push((module, src_text));
            Ok(Value::Int(0))
        })?;
    }
    {
        let state = out.clone();
        vm.add_host_function("__dark_build_pkg_add_dep_path", move |args| {
            let dep_name = vm_str(args.get(1).ok_or("missing dep name")?)?;
            let dep_dir = vm_str(args.get(2).ok_or("missing dep dir")?)?;
            state
                .lock()
                .expect("not poisoned")
                .deps
                .push((dep_name, DepOrigin::Path(dep_dir)));
            Ok(Value::Int(0))
        })?;
    }
    {
        let state = out.clone();
        vm.add_host_function("__dark_build_pkg_add_dep_git", move |args| {
            let dep_name = vm_str(args.get(1).ok_or("missing dep name")?)?;
            let url = vm_str(args.get(2).ok_or("missing url")?)?;
            let tag = vm_str(args.get(3).ok_or("missing tag")?)?;
            let branch = vm_str(args.get(4).ok_or("missing branch")?)?;
            let commit = vm_str(args.get(5).ok_or("missing commit")?)?;
            state.lock().expect("not poisoned").deps.push((
                dep_name,
                DepOrigin::Git(GitDep {
                    url,
                    tag: (!tag.is_empty()).then_some(tag),
                    branch: (!branch.is_empty()).then_some(branch),
                    commit: (!commit.is_empty()).then_some(commit),
                }),
            ));
            Ok(Value::Int(0))
        })?;
    }
    {
        let state = out.clone();
        vm.add_host_function("__dark_build_pkg_add_dep_registry", move |args| {
            let dep_name = vm_str(args.get(1).ok_or("missing dep name")?)?;
            let constraint = vm_str(args.get(2).ok_or("missing constraint")?)?;
            state
                .lock()
                .expect("not poisoned")
                .deps
                .push((dep_name, DepOrigin::Registry(constraint)));
            Ok(Value::Int(0))
        })?;
    }
    {
        let state = out.clone();
        vm.add_host_function("__dark_build_pkg_define", move |args| {
            let name = vm_str(args.get(1).ok_or("missing name")?)?;
            let value = vm_str(args.get(2).ok_or("missing value")?)?;
            state.lock().expect("not poisoned").defines.push((name, value));
            Ok(Value::Int(0))
        })?;
    }
    {
        let state = out.clone();
        let perms = granted_vec.clone();
        let pname = pkg_name_owned.clone();
        vm.add_host_function("__dark_build_pkg_link_spec", move |args| {
            let f = vm_fields(args.get(1).ok_or("missing LinkSpec")?)?;
            if f.len() < 2 {
                return Err("expected 2 fields in LinkSpec".to_owned());
            }
            let name = vm_str(&f[0])?;
            let kind = f[1].int()?;
            if !has_granted_permission(&perms, 4, "") {
                return Err(format!(
                    "package `{pname}` tried to link native library `{name}` without `.native` permission (grant it in root `build.dk` via `permissions = [.native]`)"
                ));
            }
            state.lock().expect("not poisoned").links.push((kind, name));
            Ok(Value::Int(0))
        })?;
    }
    {
        let state = out.clone();
        let pname = pkg_name_owned.clone();
        vm.add_host_function("__dark_build_pkg_add_prelude", move |args| {
            let raw = vm_str(args.get(1).ok_or("missing modulePath")?)?;
            let qualified = if raw.starts_with(&format!("{pname}.")) || raw.starts_with("std.") {
                raw
            } else {
                format!("{pname}.{raw}")
            };
            let mut guard = state.lock().expect("not poisoned");
            if !guard.preludes.contains(&qualified) {
                guard.preludes.push(qualified);
            }
            Ok(Value::Int(0))
        })?;
    }
    {
        let state = out.clone();
        let pname = pkg_name_owned.clone();
        vm.add_host_function("__dark_build_pkg_remove_prelude", move |args| {
            let raw = vm_str(args.get(1).ok_or("missing modulePath")?)?;
            let qualified = if raw.starts_with(&format!("{pname}.")) || raw.starts_with("std.") {
                raw
            } else {
                format!("{pname}.{raw}")
            };
            state.lock().expect("not poisoned").preludes.retain(|p| p != &qualified);
            Ok(Value::Int(0))
        })?;
    }
    {
        let state = out.clone();
        vm.add_host_function("__dark_build_pkg_clear_preludes", move |_args| {
            state.lock().expect("not poisoned").preludes.clear();
            Ok(Value::Int(0))
        })?;
    }
    {
        let state = out.clone();
        let perms = granted_vec.clone();
        let pname = pkg_name_owned.clone();
        let pdir = pkg_dir.to_path_buf();
        vm.add_host_function("__dark_build_pkg_c_library", move |args| {
            let spec = decode_c_lib_spec(args.get(1).ok_or("missing CLibConfig")?, pdir.clone())?;
            if !has_granted_permission(&perms, 4, "") {
                return Err(format!(
                    "package `{pname}` tried to compile C/C++ library `{}` without `.native` permission (grant it in root `build.dk` via `permissions = [.native]`)",
                    spec.name
                ));
            }
            if !spec.flags.is_empty() && !has_granted_permission(&perms, 5, "") {
                return Err(format!(
                    "package `{pname}` tried to pass raw C/C++ compiler flags for `{}` without `.rawFlags` permission (grant it in root `build.dk` via `permissions = [.native, .rawFlags]`)",
                    spec.name
                ));
            }
            for s in &spec.sources {
                validate_rel_path(&pname, s)?;
            }
            for inc in &spec.include {
                validate_rel_path(&pname, inc)?;
            }
            state.lock().expect("not poisoned").c_libs.push(spec);
            Ok(Value::Int(0))
        })?;
    }
    {
        let state = out.clone();
        let perms = granted_vec.clone();
        let pname = pkg_name_owned.clone();
        let pdir = pkg_dir.to_path_buf();
        vm.add_host_function("__dark_build_pkg_swift_library", move |args| {
            let spec = decode_swift_lib_spec(args.get(1).ok_or("missing SwiftLibConfig")?, pdir.clone())?;
            if !has_granted_permission(&perms, 4, "") {
                return Err(format!(
                    "package `{pname}` tried to compile Swift library `{}` without `.native` permission (grant it in root `build.dk` via `permissions = [.native]`)",
                    spec.name
                ));
            }
            if !spec.flags.is_empty() && !has_granted_permission(&perms, 5, "") {
                return Err(format!(
                    "package `{pname}` tried to pass raw swiftc flags for `{}` without `.rawFlags` permission (grant it in root `build.dk` via `permissions = [.native, .rawFlags]`)",
                    spec.name
                ));
            }
            for s in &spec.sources {
                validate_rel_path(&pname, s)?;
            }
            state.lock().expect("not poisoned").swift_libs.push(spec);
            Ok(Value::Int(0))
        })?;
    }
    {
        let state = out.clone();
        let perms = granted_vec.clone();
        let pname = pkg_name_owned.clone();
        vm.add_host_function("__dark_build_pkg_link_pkg_config", move |args| {
            let name = vm_str(args.get(1).ok_or("missing name")?)?;
            if !has_granted_permission(&perms, 4, "") {
                return Err(format!(
                    "package `{pname}` tried to link pkg-config library `{name}` without `.native` permission (grant it in root `build.dk` via `permissions = [.native]`)"
                ));
            }
            state.lock().expect("not poisoned").pkg_configs.push(name);
            Ok(Value::Int(0))
        })?;
    }

    let opts_arc: Arc<Vec<crate::compile::PkgOptionValue>> = Arc::new(options.to_vec());
    let string_arena: Arc<Mutex<Vec<Box<str>>>> = Arc::new(Mutex::new(Vec::new()));
    {
        let opts = opts_arc.clone();
        vm.add_host_function("__dark_build_pkg_option_count", move |_args| {
            Ok(Value::Int(opts.len() as i64))
        })?;
    }
    {
        let opts = opts_arc.clone();
        let arena = string_arena.clone();
        vm.add_host_function("__dark_build_pkg_option_key", move |args| {
            let idx = args.get(1).ok_or("missing option index")?.int()? as usize;
            let key = opts.get(idx).map(|o| o.key.as_str()).unwrap_or("");
            let mut a = arena.lock().expect("not poisoned");
            Ok(crate::rust_str_to_vm(&mut a, key))
        })?;
    }
    {
        let opts = opts_arc.clone();
        vm.add_host_function("__dark_build_pkg_option_kind", move |args| {
            let idx = args.get(1).ok_or("missing option index")?.int()? as usize;
            let kind = opts.get(idx).map(|o| o.kind).unwrap_or(0);
            Ok(Value::Int(i64::from(kind)))
        })?;
    }
    {
        let opts = opts_arc.clone();
        let arena = string_arena.clone();
        vm.add_host_function("__dark_build_pkg_option_text", move |args| {
            let idx = args.get(1).ok_or("missing option index")?.int()? as usize;
            let val = opts.get(idx).map(|o| o.text_val.as_str()).unwrap_or("");
            let mut a = arena.lock().expect("not poisoned");
            Ok(crate::rust_str_to_vm(&mut a, val))
        })?;
    }
    {
        let opts = opts_arc.clone();
        vm.add_host_function("__dark_build_pkg_option_int", move |args| {
            let idx = args.get(1).ok_or("missing option index")?.int()? as usize;
            let val = opts.get(idx).map(|o| o.int_val).unwrap_or(0);
            Ok(Value::Int(val))
        })?;
    }
    {
        let opts = opts_arc.clone();
        vm.add_host_function("__dark_build_pkg_option_bool", move |args| {
            let idx = args.get(1).ok_or("missing option index")?.int()? as usize;
            let val = opts.get(idx).map(|o| o.bool_val).unwrap_or(false);
            Ok(Value::Int(if val { 1 } else { 0 }))
        })?;
    }

    vm.add_built(&lowered.built)
        .map_err(|e| format!("`{pkg_name}` pkg.dk failed to load into VM:\n{e}"))?;
    let ret = vm
        .call(&start_sym, &[Value::Int(0), Value::Int(0)])
        .map_err(|e| format!("`{pkg_name}` pkg.dk setup failed:\n{e}"))?;
    if ret.int().unwrap_or(0) != 0 {
        return Err(format!("`{pkg_name}` pkg.dk setup failed"));
    }

    let result = out.lock().expect("not poisoned").clone();
    if use_cache {
        if let Some(cp) = &cache_path {
            if let Some(parent) = cp.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let _ = std::fs::write(cp, serialize_pkg_setup_cache(&result));
        }
        PKG_SETUP_MEM
            .get_or_init(|| Mutex::new(HashMap::new()))
            .lock()
            .expect("not poisoned")
            .insert(fp_hex, result.clone());
    }
    Ok(result)
}

pub(crate) fn compile_plugin_script(
    label: &str,
    text: String,
    lib_dir: &str,
) -> Result<(dark_lang_dil::builder::Built, String), String> {
    let consumer = StreamConsumer::stderr(ColorChoice::Auto);
    let mut fe = Frontend::new(consumer);
    fe.set_build_config(dark_lang_frontend::workspace::BuildConfig::default());
    let std_pkg = fe.add_package("std");
    let std_files = fe
        .add_dir(std_pkg, &Path::new(lib_dir).join("std"))
        .map_err(|e| format!("can't read stdlib in {lib_dir}: {e}"))?;
    let mut ws = Workspace::std(std_pkg);
    let syntax_fid = std_files.iter().copied().find(|&fid| {
        fe.session.sources.get(fid).text.id().replace('\\', "/") == "core/syntax.dk"
    });
    if let Some(sf) = syntax_fid {
        ws.syntax_files.push((sf, true));
    }
    fe.set_workspace(ws);
    let app = fe.add_package("pkg_plugin");
    let prog_file = fe.add_file(app, "plugin.dk", text);

    if let Some(sf) = syntax_fid {
        let gkey = fe.key(UnitId::File(sf), FileStage::Grammar);
        if let Outcome::Stuck(report) = fe.run(&[gkey]) {
            return Err(format!("{label} std syntax failed: {report:?}"));
        }
    }
    let prog_import = fe.key(UnitId::File(prog_file), FileStage::Imported);
    if let Outcome::Stuck(report) = fe.run(&[prog_import]) {
        return Err(format!("{label} is stuck: {report:?}"));
    }
    fe.check_type_decls(&[prog_file]);
    let bodies: Vec<_> = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .filter(|&e| {
            let ent = fe.session.entities.get(e);
            ent.file == prog_file && matches!(ent.kind, EntityKind::Function(_) | EntityKind::Extension)
        })
        .map(|e| fe.key(UnitId::Entity(e), EntityStage::Body))
        .collect();
    if let Outcome::Stuck(report) = fe.run(&bodies) {
        return Err(format!("{label} is stuck: {report:?}"));
    }
    let start_entity = (0..fe.session.entities.len())
        .map(|i| EntityId::new(i as i32))
        .find(|&e| {
            let entity = fe.session.entities.get(e);
            entity.file == prog_file
                && matches!(entity.kind, EntityKind::Function(_))
                && entity
                    .name
                    .is_some_and(|n| fe.session.stores.identifiers().get(n) == "__start")
        })
        .ok_or_else(|| format!("{label} has no `__start` entrypoint"))?;
    let lowered = dark_lang_frontend::lower::lower(&mut fe, &[start_entity])
        .map_err(|e| format!("failed to lower {label}: {e}"))?;
    let start_sym = lowered
        .roots
        .first()
        .map(|(_, s)| s.clone())
        .ok_or_else(|| format!("{label} failed to lower `__start`"))?;
    Ok((lowered.built, start_sym))
}

/// Loads all build plugins exported via `p.addPlugin(...)` from `trusted == true` dependencies.
/// Untrusted dependencies (`trusted = false`) have their plugins skipped.
pub(crate) fn load_pkg_plugins(
    root: &Path,
    cfg: &JobConfig,
    lib_dir: &str,
) -> Result<Vec<LoadedPkgPlugin>, String> {
    let resolved = resolve_and_setup_deps(root, cfg, lib_dir, false)?;
    let mut loaded = Vec::new();
    for dep in &resolved {
        if !dep.trusted || dep.setup.plugins.is_empty() {
            continue;
        }
        for rel in &dep.setup.plugins {
            let plugin_path = dep.dir.join(rel);
            let raw_text = std::fs::read_to_string(&plugin_path)
                .map_err(|e| format!("can't read package `{}` plugin `{}`: {e}", dep.name, plugin_path.display()))?;

            let use_cache = !crate::cache::is_disabled();
            let mut mfp = crate::cache::Fingerprint::new();
            mfp.update_compiler_identity();
            mfp.update_str("pkg-plugin-meta-v1");
            mfp.update_str(&dep.name);
            mfp.update_str(&raw_text);
            mfp.update_dir_dk_stat(&Path::new(lib_dir).join("std"));
            let meta_cache = pkg_cache_dir().map(|d| d.join(format!("plugin_meta_{}.txt", mfp.finish_hex())));
            if use_cache
                && let Some(cp) = &meta_cache
                && let Ok(cached) = std::fs::read_to_string(cp)
            {
                for line in cached.lines() {
                    if let Some((n, a)) = line.split_once('\t') {
                        loaded.push(LoadedPkgPlugin {
                            pkg_name: dep.name.clone(),
                            plugin_path: plugin_path.clone(),
                            cmd_name: crate::cache::unescape_field(n),
                            about: crate::cache::unescape_field(a),
                        });
                    }
                }
                continue;
            }

            let mut text = raw_text;
            text.push_str(
                "\n__dark_build :: use std.build\n\
                 __dark_plugin_meta_main :: fn(args: []str) -> i32 {\n\
                     _ = args\n\
                     j := __dark_build.Job.new()\n\
                     if plugin.command() is .some(name) {\n\
                         j.registerPkgPluginMeta(name, plugin.about())\n\
                     }\n\
                     return 0\n\
                 }\n\
                 use std.start.{ startProgram }\n\
                 __start :: fn(argc: i32, argv: u64) -> i32 = startProgram(__dark_plugin_meta_main, argc, argv)\n",
            );

            let label = format!("`{}` plugin `{rel}`", dep.name);
            let (built, start_sym) = compile_plugin_script(&label, text, lib_dir)?;

            let vm = Vm::new();
            let discovered: Arc<Mutex<Vec<(String, String)>>> = Arc::new(Mutex::new(Vec::new()));
            // (a `Job` is a struct of its id)
            vm.add_host_function("__dark_build_job_new", move |_args| Ok(Value::Struct(Arc::new(vec![Value::Int(0)]))))?;
            {
                let d = discovered.clone();
                vm.add_host_function("__dark_build_job_register_pkg_plugin_meta", move |args| {
                    let name = vm_str(args.get(1).ok_or("missing plugin command name")?)?;
                    let about = vm_str(args.get(2).ok_or("missing plugin about")?)?;
                    d.lock().expect("not poisoned").push((name, about));
                    Ok(Value::Int(0))
                })?;
            }
            vm.add_built(&built)
                .map_err(|e| format!("{label} failed to load into VM:\n{e}"))?;
            vm.call(&start_sym, &[Value::Int(0), Value::Int(0)])
                .map_err(|e| format!("{label} discovery failed:\n{e}"))?;

            let mut meta_out = String::new();
            for (cmd_name, about) in discovered.lock().expect("not poisoned").drain(..) {
                meta_out.push_str(&format!(
                    "{}\t{}\n",
                    crate::cache::escape_field(&cmd_name),
                    crate::cache::escape_field(&about)
                ));
                loaded.push(LoadedPkgPlugin {
                    pkg_name: dep.name.clone(),
                    plugin_path: plugin_path.clone(),
                    cmd_name,
                    about,
                });
            }
            if use_cache
                && let Some(cp) = &meta_cache
            {
                if let Some(parent) = cp.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                let _ = std::fs::write(cp, meta_out);
            }
        }
    }
    Ok(loaded)
}

/// Executes a loaded package plugin's `plugin.run(&w, ctx)` inside the full build VM.
pub(crate) fn run_pkg_plugin(
    plugin: &LoadedPkgPlugin,
    args: &[String],
    root: &Path,
    lib_dir: &str,
) -> Result<i32, String> {
    let raw_text = std::fs::read_to_string(&plugin.plugin_path)
        .map_err(|e| format!("can't read package `{}` plugin `{}`: {e}", plugin.pkg_name, plugin.plugin_path.display()))?;

    let mut run_args = Vec::with_capacity(args.len() + 1);
    run_args.push(plugin.cmd_name.clone());
    run_args.extend(args.iter().cloned());
    let prog = crate::Program {
        file: plugin.plugin_path.clone(),
        entry: "__start",
    };

    let use_cache = !crate::cache::is_disabled();
    let mut rfp = crate::cache::Fingerprint::new();
    rfp.update_compiler_identity();
    rfp.update_str("pkg-plugin-run-v1");
    rfp.update_str(&plugin.pkg_name);
    rfp.update_str(&raw_text);
    rfp.update_dir_dk_stat(&Path::new(lib_dir).join("std"));
    let fp_hex = rfp.finish_hex();
    let dil_path = pkg_cache_dir().map(|d| d.join(format!("plugin_run_{fp_hex}.dil")));
    let meta_path = pkg_cache_dir().map(|d| d.join(format!("plugin_run_{fp_hex}.meta")));

    if use_cache
        && let (Some(dp), Some(mp)) = (&dil_path, &meta_path)
        && let (Ok(entry_sym), Ok(dil_text)) = (std::fs::read_to_string(mp), std::fs::read_to_string(dp))
    {
        let entry_sym = entry_sym.trim();
        if !entry_sym.is_empty() {
            let ctx = Arc::new(dark_lang_dil::parser::ir::context::Context::new());
            if let Ok(module) = dark_lang_dil::vm::parse_module(&ctx, &dil_text, &plugin.cmd_name) {
                let built = dark_lang_dil::builder::Built { ctx, module };
                return crate::compile::exec_build_vm(
                    built,
                    entry_sym,
                    &plugin.cmd_name,
                    &prog,
                    root,
                    lib_dir,
                    &run_args,
                    true,
                    None,
                );
            }
        }
    }

    let mut text = raw_text;
    text.push_str(
        "\n__dark_build :: use std.build\n\
         __dark_plugin_run_main :: fn(args: []str) -> i32 {\n\
             r := __dark_build.start(args)\n\
             return plugin.run(&r.w, .{ args = r.cliArgs, runArgs = r.runArgs })\n\
         }\n\
         use std.start.{ startProgram }\n\
         __start :: fn(argc: i32, argv: u64) -> i32 = startProgram(__dark_plugin_run_main, argc, argv)\n",
    );

    let label = format!("`{}` plugin `{}`", plugin.pkg_name, plugin.cmd_name);
    let (built, start_sym) = compile_plugin_script(&label, text, lib_dir)?;

    if use_cache
        && let (Some(dp), Some(mp)) = (&dil_path, &meta_path)
    {
        if let Some(parent) = dp.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if std::fs::write(dp, built.text()).is_ok() {
            let _ = std::fs::write(mp, &start_sym);
        }
    }

    crate::compile::exec_build_vm(
        built,
        &start_sym,
        &plugin.cmd_name,
        &prog,
        root,
        lib_dir,
        &run_args,
        true,
        None,
    )
}
