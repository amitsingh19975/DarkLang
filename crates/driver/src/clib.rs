//! Native C/C++ library compilation (`cLibrary`) and `pkg-config` integration (`linkPkgConfig`)
//! for `build.dk` workspaces and `pkg.dk` library packages.

use std::collections::BTreeSet;
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

use dark_lang_dil::vm::Value;

use crate::{vm_fields, vm_opt_str, vm_str, vm_str_slice};

/// A C, C++, Objective-C, or Objective-C++ library declared by `w.cLibrary(...)` or `p.cLibrary(...)`.
#[derive(Clone, Debug)]
pub(crate) struct CLibSpec {
    pub base_dir: PathBuf,
    pub name: String,
    pub sources: Vec<String>,
    pub include: Vec<String>,
    pub defines: Vec<String>,
    pub flags: Vec<String>,
    pub cpp: bool,
    pub std: Option<String>,
    pub frameworks: Vec<String>,
}

/// A Swift static library declared by `w.swiftLibrary(...)` or `p.swiftLibrary(...)`.
#[derive(Clone, Debug)]
pub(crate) struct SwiftLibSpec {
    pub base_dir: PathBuf,
    pub name: String,
    pub sources: Vec<String>,
    pub frameworks: Vec<String>,
    pub flags: Vec<String>,
}

/// Decodes a Dark `CLibConfig` struct value from the build/pkg VM.
///
/// Field layout (in declaration order):
///   0: name: str
///   1: sources: []str
///   2: include: []str
///   3: defines: []str
///   4: flags: []str
///   5: cpp: bool
///   6: std: Option(str)
///   7: frameworks: []str
pub(crate) fn decode_c_lib_spec(val: &Value, base_dir: PathBuf) -> Result<CLibSpec, String> {
    let f = vm_fields(val)?;
    if f.len() < 8 {
        return Err(format!("expected 8 fields in CLibConfig, got {}", f.len()));
    }
    let name = vm_str(&f[0])?;
    if name.is_empty()
        || name.contains('/')
        || name.contains('\\')
        || name.contains("..")
    {
        return Err(format!("invalid cLibrary name `{name}`"));
    }
    let sources = vm_str_slice(&f[1])?;
    let include = vm_str_slice(&f[2])?;
    let defines = vm_str_slice(&f[3])?;
    let flags = vm_str_slice(&f[4])?;
    let cpp = f[5].int()? != 0;
    let std = vm_opt_str(&f[6])?;
    let frameworks = vm_str_slice(&f[7])?;
    Ok(CLibSpec {
        base_dir,
        name,
        sources,
        include,
        defines,
        flags,
        cpp,
        std,
        frameworks,
    })
}

/// Decodes a Dark `SwiftLibConfig` struct value from the build/pkg VM.
///
/// Field layout:
///   0: name: str
///   1: sources: []str
///   2: frameworks: []str
///   3: flags: []str
pub(crate) fn decode_swift_lib_spec(val: &Value, base_dir: PathBuf) -> Result<SwiftLibSpec, String> {
    let f = vm_fields(val)?;
    if f.len() < 4 {
        return Err(format!("expected 4 fields in SwiftLibConfig, got {}", f.len()));
    }
    let name = vm_str(&f[0])?;
    if name.is_empty()
        || name.contains('/')
        || name.contains('\\')
        || name.contains("..")
    {
        return Err(format!("invalid swiftLibrary name `{name}`"));
    }
    let sources = vm_str_slice(&f[1])?;
    let frameworks = vm_str_slice(&f[2])?;
    let flags = vm_str_slice(&f[3])?;
    Ok(SwiftLibSpec {
        base_dir,
        name,
        sources,
        frameworks,
        flags,
    })
}

/// Ensures `rel` does not escape outside `pkg_name`'s package directory.
pub(crate) fn validate_rel_path(pkg_name: &str, rel: &str) -> Result<(), String> {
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

/// Simple wildcard matcher supporting `*` and `?` on a single path segment.
fn wildcard_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_pi, mut star_ti) = (None, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_pi = Some(pi);
            star_ti = ti;
            pi += 1;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

fn collect_glob_dir(
    dir: &Path,
    file_pat: &str,
    recursive: bool,
    out: &mut BTreeSet<PathBuf>,
) -> Result<(), String> {
    let entries = std::fs::read_dir(dir)
        .map_err(|e| format!("can't read directory `{}`: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("can't read entry in `{}`: {e}", dir.display()))?;
        let path = entry.path();
        if path.is_dir() {
            if recursive {
                collect_glob_dir(&path, file_pat, true, out)?;
            }
        } else if path.is_file()
            && let Some(fname) = path.file_name().and_then(|n| n.to_str())
            && wildcard_match(file_pat, fname)
        {
            out.insert(path);
        }
    }
    Ok(())
}

/// Expands literal paths, single-directory globs (`dir/*.c`), and recursive globs (`dir/**/*.c`).
pub(crate) fn expand_source_globs(base_dir: &Path, patterns: &[String]) -> Result<Vec<PathBuf>, String> {
    let mut matched = BTreeSet::new();
    for raw in patterns {
        let pat = raw.replace('\\', "/");
        if !pat.contains('*') && !pat.contains('?') {
            let full = base_dir.join(&pat);
            if !full.is_file() {
                return Err(format!("C/C++ source file `{}` does not exist", full.display()));
            }
            matched.insert(full);
            continue;
        }

        let before_count = matched.len();
        if let Some((prefix, rest)) = pat.split_once("/**/") {
            let start_dir = if prefix.is_empty() {
                base_dir.to_path_buf()
            } else {
                base_dir.join(prefix)
            };
            if start_dir.is_dir() {
                collect_glob_dir(&start_dir, rest, true, &mut matched)?;
            }
        } else if let Some(rest) = pat.strip_prefix("**/") {
            if base_dir.is_dir() {
                collect_glob_dir(base_dir, rest, true, &mut matched)?;
            }
        } else if let Some((dir_part, file_part)) = pat.rsplit_once('/') {
            let start_dir = base_dir.join(dir_part);
            if start_dir.is_dir() {
                collect_glob_dir(&start_dir, file_part, false, &mut matched)?;
            }
        } else if base_dir.is_dir() {
            collect_glob_dir(base_dir, &pat, false, &mut matched)?;
        }

        if matched.len() == before_count {
            return Err(format!(
                "C/C++ source glob `{raw}` matched no files in `{}`",
                base_dir.display()
            ));
        }
    }
    Ok(matched.into_iter().collect())
}

fn fnv1a64(parts: &[&str]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for part in parts {
        for &b in part.as_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x100000001b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}

fn newest_header_mtime(dirs: &[PathBuf]) -> Option<SystemTime> {
    let mut newest: Option<SystemTime> = None;
    let mut stack: Vec<PathBuf> = dirs.to_vec();
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else if matches!(
                p.extension().and_then(|e| e.to_str()),
                Some("h" | "hpp" | "hh" | "hxx" | "inc")
            ) && let Ok(meta) = p.metadata()
                && let Ok(mt) = meta.modified()
            {
                newest = Some(match newest {
                    Some(prev) if prev > mt => prev,
                    _ => mt,
                });
            }
        }
    }
    newest
}

/// Compiles a `CLibSpec`'s sources into `<root>/build/c[/<target>]/<name>/*.o` and archives them
/// into `<root>/build/c[/<target>]/lib<name>.a` (skipping up-to-date objects). Returns
/// `(Option<archive_path>, include_dirs)`.
pub(crate) fn build_c_library(
    root: &Path,
    spec: &CLibSpec,
    is_release: bool,
    target_triple: Option<&str>,
    sysroot: Option<&str>,
) -> Result<(Option<PathBuf>, Vec<PathBuf>), String> {
    let mut include_dirs = Vec::with_capacity(spec.include.len());
    for inc in &spec.include {
        let dir = spec.base_dir.join(inc);
        if !dir.is_dir() {
            return Err(format!(
                "cLibrary `{}` include directory `{}` does not exist",
                spec.name,
                dir.display()
            ));
        }
        include_dirs.push(std::fs::canonicalize(&dir).unwrap_or(dir));
    }

    if spec.sources.is_empty() {
        return Ok((None, include_dirs));
    }

    let sources = expand_source_globs(&spec.base_dir, &spec.sources)?;
    let c_root = match target_triple {
        Some(triple) if !triple.is_empty() => root.join("build").join("c").join(triple),
        _ => root.join("build").join("c"),
    };
    let obj_dir = c_root.join(&spec.name);
    std::fs::create_dir_all(&obj_dir)
        .map_err(|e| format!("can't create {}: {e}", obj_dir.display()))?;

    let compiler = if spec.cpp {
        std::env::var("CXX").unwrap_or_else(|_| "c++".to_owned())
    } else {
        std::env::var("CC").unwrap_or_else(|_| "cc".to_owned())
    };
    let opt_flag = if is_release { "-O2" } else { "-g" };

    let mut hash_parts: Vec<String> = vec![compiler.clone(), opt_flag.to_owned()];
    if let Some(ref std_ver) = spec.std
        && !std_ver.is_empty()
    {
        hash_parts.push(format!("-std={std_ver}"));
    }
    if let Some(triple) = target_triple
        && !triple.is_empty()
    {
        hash_parts.push(format!("-target={triple}"));
    }
    if let Some(sr) = sysroot
        && !sr.is_empty()
    {
        hash_parts.push(format!("--sysroot={sr}"));
    }
    for inc in &include_dirs {
        hash_parts.push(format!("-I{}", inc.display()));
    }
    for def in &spec.defines {
        hash_parts.push(format!("-D{def}"));
    }
    hash_parts.extend(spec.flags.iter().cloned());
    let hash_refs: Vec<&str> = hash_parts.iter().map(String::as_str).collect();
    let flags_hash = fnv1a64(&hash_refs);

    let header_mtime = newest_header_mtime(&include_dirs);
    let mut obj_paths = Vec::with_capacity(sources.len());
    let mut any_rebuilt = false;

    for src in &sources {
        let rel = src.strip_prefix(&spec.base_dir).unwrap_or(src);
        let flat = rel
            .to_string_lossy()
            .replace(['/', '\\', ' '], "__");
        let obj_path = obj_dir.join(format!("{flat}.o"));
        let hash_path = obj_dir.join(format!("{flat}.o.hash"));

        let up_to_date = if obj_path.is_file()
            && std::fs::read_to_string(&hash_path).ok().as_deref() == Some(flags_hash.as_str())
            && let (Ok(src_mt), Ok(obj_mt)) = (
                src.metadata().and_then(|m| m.modified()),
                obj_path.metadata().and_then(|m| m.modified()),
            ) {
            obj_mt >= src_mt && header_mtime.is_none_or(|hm| obj_mt >= hm)
        } else {
            false
        };

        if !up_to_date {
            let ext = src.extension().and_then(|e| e.to_str()).unwrap_or("");
            let is_objcxx = ext == "mm";
            let is_objc = ext == "m" || is_objcxx;
            let src_compiler = if is_objcxx && !spec.cpp {
                std::env::var("CXX").unwrap_or_else(|_| "c++".to_owned())
            } else {
                compiler.clone()
            };
            let mut cmd = Command::new(&src_compiler);
            cmd.arg("-c").arg(opt_flag);
            if let Some(ref std_ver) = spec.std
                && !std_ver.is_empty()
            {
                cmd.arg(format!("-std={std_ver}"));
            }
            if is_objc {
                cmd.arg("-fobjc-arc");
            }
            if let Some(triple) = target_triple
                && !triple.is_empty()
            {
                cmd.arg("-target").arg(triple);
            }
            if let Some(sr) = sysroot
                && !sr.is_empty()
            {
                cmd.arg(format!("--sysroot={sr}"));
            }
            for inc in &include_dirs {
                cmd.arg(format!("-I{}", inc.display()));
            }
            for def in &spec.defines {
                cmd.arg(format!("-D{def}"));
            }
            for flag in &spec.flags {
                cmd.arg(flag);
            }
            cmd.arg(src).arg("-o").arg(&obj_path);
            let out = cmd
                .output()
                .map_err(|e| format!("failed to invoke `{compiler}` for `{}`: {e}", src.display()))?;
            if !out.status.success() {
                let stderr = String::from_utf8_lossy(&out.stderr);
                return Err(format!(
                    "`{compiler}` failed compiling `{}` for cLibrary `{}`:\n{stderr}",
                    src.display(),
                    spec.name
                ));
            }
            let _ = std::fs::write(&hash_path, &flags_hash);
            any_rebuilt = true;
        }
        obj_paths.push(obj_path);
    }

    let archive_path = c_root.join(format!("lib{}.a", spec.name));
    if any_rebuilt || !archive_path.is_file() {
        let mut ar = Command::new("ar");
        ar.arg("rcs").arg(&archive_path);
        for obj in &obj_paths {
            ar.arg(obj);
        }
        let out = ar
            .output()
            .map_err(|e| format!("failed to invoke `ar` for cLibrary `{}`: {e}", spec.name))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            return Err(format!(
                "`ar rcs` failed for cLibrary `{}`:\n{stderr}",
                spec.name
            ));
        }
    }

    Ok((Some(archive_path), include_dirs))
}

/// Compiles a `SwiftLibSpec`'s `.swift` sources via `swiftc -emit-library -static` into
/// `<root>/build/swift[/<target>]/<name>/lib<name>.a` alongside `<name>-Swift.h`.
/// Returns `(archive_path, header_dir)`.
pub(crate) fn build_swift_library(
    root: &Path,
    spec: &SwiftLibSpec,
    is_release: bool,
    target_triple: Option<&str>,
) -> Result<(PathBuf, PathBuf), String> {
    if spec.sources.is_empty() {
        return Err(format!("swiftLibrary `{}` requires at least one `.swift` source file", spec.name));
    }
    let sources = expand_source_globs(&spec.base_dir, &spec.sources)?;
    let out_dir = match target_triple {
        Some(triple) if !triple.is_empty() => root.join("build").join("swift").join(triple).join(&spec.name),
        _ => root.join("build").join("swift").join(&spec.name),
    };
    std::fs::create_dir_all(&out_dir)
        .map_err(|e| format!("can't create {}: {e}", out_dir.display()))?;

    let archive_path = out_dir.join(format!("lib{}.a", spec.name));
    let header_path = out_dir.join(format!("{}-Swift.h", spec.name));
    let hash_path = out_dir.join(format!("lib{}.a.hash", spec.name));

    let opt_flag = if is_release { "-O" } else { "-g" };
    let mut hash_parts = vec!["swiftc".to_owned(), spec.name.clone(), opt_flag.to_owned()];
    if let Some(triple) = target_triple
        && !triple.is_empty()
    {
        hash_parts.push(format!("-target={triple}"));
    }
    hash_parts.extend(spec.flags.iter().cloned());
    let hash_refs: Vec<&str> = hash_parts.iter().map(String::as_str).collect();
    let flags_hash = fnv1a64(&hash_refs);

    let newest_src = sources
        .iter()
        .filter_map(|s| s.metadata().ok().and_then(|m| m.modified().ok()))
        .max();
    let up_to_date = archive_path.is_file()
        && header_path.is_file()
        && std::fs::read_to_string(&hash_path).ok().as_deref() == Some(flags_hash.as_str())
        && archive_path
            .metadata()
            .and_then(|m| m.modified())
            .ok()
            .is_some_and(|amt| newest_src.is_none_or(|smt| amt >= smt));

    if !up_to_date {
        let module_cache = out_dir.join("ModuleCache");
        let _ = std::fs::create_dir_all(&module_cache);
        let mut cmd = Command::new("swiftc");
        cmd.arg("-emit-library")
            .arg("-static")
            .arg(opt_flag)
            .arg("-module-cache-path")
            .arg(&module_cache)
            .arg("-module-name")
            .arg(&spec.name)
            .arg("-emit-objc-header")
            .arg("-emit-objc-header-path")
            .arg(&header_path)
            .arg("-o")
            .arg(&archive_path);
        if let Some(triple) = target_triple
            && !triple.is_empty()
        {
            cmd.arg("-target").arg(triple);
        }
        for flag in &spec.flags {
            cmd.arg(flag);
        }
        for src in &sources {
            cmd.arg(src);
        }
        let out = cmd
            .output()
            .map_err(|e| format!("failed to invoke `swiftc` for swiftLibrary `{}`: {e}", spec.name))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            return Err(format!(
                "`swiftc` failed compiling swiftLibrary `{}`:\n{stderr}",
                spec.name
            ));
        }
        let _ = std::fs::write(&hash_path, &flags_hash);
    }

    Ok((archive_path, out_dir))
}

fn split_shell_words(s: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut cur = String::new();
    let mut chars = s.chars().peekable();
    let mut quote: Option<char> = None;
    while let Some(c) = chars.next() {
        match quote {
            Some(q) if c == q => quote = None,
            Some(_) => cur.push(c),
            None => match c {
                '\'' | '"' => quote = Some(c),
                '\\' => {
                    if let Some(next) = chars.next() {
                        cur.push(next);
                    }
                }
                c if c.is_whitespace() => {
                    if !cur.is_empty() {
                        words.push(std::mem::take(&mut cur));
                    }
                }
                _ => cur.push(c),
            },
        }
    }
    if !cur.is_empty() {
        words.push(cur);
    }
    words
}

/// Runs `pkg-config --cflags --libs <name>` (respecting `PKG_CONFIG_SYSROOT_DIR` when `sysroot`
/// is set) and returns `(include_dirs, link_libs, link_args)`.
pub(crate) fn resolve_pkg_config(
    name: &str,
    target_triple: Option<&str>,
    sysroot: Option<&str>,
) -> Result<(Vec<PathBuf>, Vec<String>, Vec<String>), String> {
    let mut cmd = Command::new("pkg-config");
    cmd.args(["--cflags", "--libs", name]);
    if let Some(sr) = sysroot
        && !sr.is_empty()
    {
        cmd.env("PKG_CONFIG_SYSROOT_DIR", sr);
        if target_triple.is_some() && std::env::var_os("PKG_CONFIG_LIBDIR").is_none() {
            let sr_path = Path::new(sr);
            let libdir = format!(
                "{}:{}",
                sr_path.join("usr/lib/pkgconfig").display(),
                sr_path.join("usr/share/pkgconfig").display()
            );
            cmd.env("PKG_CONFIG_LIBDIR", libdir);
        }
    }
    let out = cmd
        .output()
        .map_err(|e| format!("failed to invoke `pkg-config` for `{name}`: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("`pkg-config --cflags --libs {name}` failed:\n{stderr}"));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let tokens = split_shell_words(&stdout);

    let mut include_dirs = Vec::new();
    let mut link_libs = Vec::new();
    let mut link_args = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        let tok = &tokens[i];
        if let Some(dir) = tok.strip_prefix("-I") {
            let d = if dir.is_empty() && i + 1 < tokens.len() {
                i += 1;
                &tokens[i]
            } else {
                dir
            };
            if !d.is_empty() {
                include_dirs.push(PathBuf::from(d));
            }
        } else if let Some(lib) = tok.strip_prefix("-l") {
            let l = if lib.is_empty() && i + 1 < tokens.len() {
                i += 1;
                &tokens[i]
            } else {
                lib
            };
            if !l.is_empty() {
                link_libs.push(l.to_owned());
            }
        } else if tok == "-framework" && i + 1 < tokens.len() {
            link_args.push("-framework".to_owned());
            i += 1;
            link_args.push(tokens[i].clone());
        } else if tok.starts_with("-L")
            || tok.starts_with("-Wl,")
            || tok == "-pthread"
            || tok.starts_with("-F")
        {
            link_args.push(tok.clone());
        }
        i += 1;
    }
    Ok((include_dirs, link_libs, link_args))
}
