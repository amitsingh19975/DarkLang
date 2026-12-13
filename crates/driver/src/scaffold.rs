//! Project scaffolding (`dark new`, `dark init`, `dark add`) and local registry publishing (`dark publish`).

use std::path::{Path, PathBuf};

use crate::semver::Version;

const DEFAULT_BUILD_DK: &str = include_str!("../default/build.dk");

const STARTER_MAIN_DK: &str = r#"use std.io.{ println }

main :: fn() {
    println("Hello from Dark!")
}
"#;

const STARTER_PKG_DK: &str = r#"b :: use std.build

setup :: fn(p: inout b.Package) {
    p.addDir("src")
}
"#;

const STARTER_LIB_DK: &str = r#"/// Adds two integers.
add :: fn(a: i64, b: i64) -> i64 = a + b

#[test]
addsTwoNumbers :: fn() {
    assert(add(2, 3) == 5)
}
"#;

const STARTER_GITIGNORE: &str = "build/\n";

fn default_build_dk_text() -> String {
    if let Ok(dir) = std::env::var("DARK_BUILD_DIR")
        && let Ok(text) = std::fs::read_to_string(Path::new(&dir).join("build.dk"))
    {
        return text;
    }
    DEFAULT_BUILD_DK.to_owned()
}

/// `dark new <name> [--lib]`
pub fn cmd_new(args: &[String]) -> Result<(), String> {
    let mut is_lib = false;
    let mut name: Option<String> = None;
    for a in args {
        match a.as_str() {
            "--lib" => is_lib = true,
            "-h" | "--help" => {
                println!("Usage: dark new <NAME> [--lib]");
                return Ok(());
            }
            s if s.starts_with('-') => return Err(format!("unknown flag `{s}` for `dark new`")),
            s => {
                if name.is_some() {
                    return Err(format!("unexpected extra argument `{s}` for `dark new`"));
                }
                name = Some(s.to_owned());
            }
        }
    }
    let name = name.ok_or_else(|| "usage: dark new <NAME> [--lib]".to_owned())?;
    let dir = PathBuf::from(&name);
    if dir.exists() {
        return Err(format!("directory `{name}` already exists"));
    }
    std::fs::create_dir_all(&dir).map_err(|e| format!("can't create `{name}`: {e}"))?;
    init_dir(&dir, is_lib)?;
    println!(
        "Created {} `{name}`",
        if is_lib { "library package" } else { "Dark project" }
    );
    Ok(())
}

/// `dark init [--lib] [dir]`
pub fn cmd_init(args: &[String]) -> Result<(), String> {
    let mut is_lib = false;
    let mut dir: Option<PathBuf> = None;
    for a in args {
        match a.as_str() {
            "--lib" => is_lib = true,
            "-h" | "--help" => {
                println!("Usage: dark init [--lib] [DIR]");
                return Ok(());
            }
            s if s.starts_with('-') => return Err(format!("unknown flag `{s}` for `dark init`")),
            s => {
                if dir.is_some() {
                    return Err(format!("unexpected extra argument `{s}` for `dark init`"));
                }
                dir = Some(PathBuf::from(s));
            }
        }
    }
    let target = dir.unwrap_or_else(|| PathBuf::from("."));
    std::fs::create_dir_all(&target).map_err(|e| format!("can't create {}: {e}", target.display()))?;
    init_dir(&target, is_lib)?;
    println!(
        "Initialized {} in `{}`",
        if is_lib { "library package" } else { "Dark project" },
        target.display()
    );
    Ok(())
}

fn init_dir(dir: &Path, is_lib: bool) -> Result<(), String> {
    let src_dir = dir.join("src");
    std::fs::create_dir_all(&src_dir).map_err(|e| format!("can't create {}: {e}", src_dir.display()))?;

    if is_lib {
        let pkg_dk = dir.join("pkg.dk");
        if pkg_dk.exists() {
            return Err(format!("{} already exists", pkg_dk.display()));
        }
        std::fs::write(&pkg_dk, STARTER_PKG_DK)
            .map_err(|e| format!("can't write {}: {e}", pkg_dk.display()))?;
        let lib_dk = src_dir.join("lib.dk");
        if !lib_dk.exists() {
            std::fs::write(&lib_dk, STARTER_LIB_DK)
                .map_err(|e| format!("can't write {}: {e}", lib_dk.display()))?;
        }
    } else {
        let build_dk = dir.join("build.dk");
        if build_dk.exists() {
            return Err(format!("{} already exists", build_dk.display()));
        }
        std::fs::write(&build_dk, default_build_dk_text())
            .map_err(|e| format!("can't write {}: {e}", build_dk.display()))?;
        let main_dk = src_dir.join("main.dk");
        if !main_dk.exists() && !dir.join("main.dk").exists() {
            std::fs::write(&main_dk, STARTER_MAIN_DK)
                .map_err(|e| format!("can't write {}: {e}", main_dk.display()))?;
        }
    }

    let gitignore = dir.join(".gitignore");
    if !gitignore.exists() {
        let _ = std::fs::write(&gitignore, STARTER_GITIGNORE);
    }
    Ok(())
}

/// `dark add <name> [--path <dir> | --git <url> [--tag <t> | --branch <b> | --commit <c>] | --version <req>] [--untrusted]`
pub fn cmd_add(args: &[String]) -> Result<(), String> {
    let mut name: Option<String> = None;
    let mut path: Option<String> = None;
    let mut git_url: Option<String> = None;
    let mut tag: Option<String> = None;
    let mut branch: Option<String> = None;
    let mut commit: Option<String> = None;
    let mut version: Option<String> = None;
    let mut untrusted = false;

    let mut iter = args.iter();
    while let Some(a) = iter.next() {
        match a.as_str() {
            "-h" | "--help" => {
                println!(
                    "Usage: dark add <NAME> [--path <DIR> | --git <URL> [--tag <T> | --branch <B> | --commit <C>] | --version <REQ>] [--untrusted]"
                );
                return Ok(());
            }
            "--path" => path = Some(iter.next().ok_or("`--path` requires a directory")?.clone()),
            "--git" => git_url = Some(iter.next().ok_or("`--git` requires a URL")?.clone()),
            "--tag" => tag = Some(iter.next().ok_or("`--tag` requires a value")?.clone()),
            "--branch" => branch = Some(iter.next().ok_or("`--branch` requires a value")?.clone()),
            "--commit" => commit = Some(iter.next().ok_or("`--commit` requires a value")?.clone()),
            "--version" => version = Some(iter.next().ok_or("`--version` requires a semver constraint")?.clone()),
            "--untrusted" => untrusted = true,
            s if s.starts_with('-') => return Err(format!("unknown flag `{s}` for `dark add`")),
            s => {
                if name.is_some() {
                    return Err(format!("unexpected extra argument `{s}` for `dark add`"));
                }
                name = Some(s.to_owned());
            }
        }
    }

    let name = name.ok_or_else(|| "usage: dark add <NAME> [--path <DIR> | --git <URL> | --version <REQ>]".to_owned())?;
    let source_expr = if let Some(p) = path {
        format!(".path(\"{p}\")")
    } else if let Some(url) = git_url {
        let mut fields = vec![format!("url = \"{url}\"")];
        if let Some(t) = tag {
            fields.push(format!("tag = .some(\"{t}\")"));
        }
        if let Some(b) = branch {
            fields.push(format!("branch = .some(\"{b}\")"));
        }
        if let Some(c) = commit {
            fields.push(format!("commit = .some(\"{c}\")"));
        }
        format!(".git(.{{ {} }})", fields.join(", "))
    } else {
        let req = version.unwrap_or_else(|| "*".to_owned());
        format!(".version(\"{req}\")")
    };

    let cwd = std::env::current_dir().map_err(|e| format!("can't read current directory: {e}"))?;
    let (manifest_path, is_pkg) = if cwd.join("build.dk").is_file() {
        (cwd.join("build.dk"), false)
    } else if cwd.join("pkg.dk").is_file() {
        (cwd.join("pkg.dk"), true)
    } else {
        return Err("no `build.dk` or `pkg.dk` found in current directory (run `dark init` first)".to_owned());
    };

    let dep_line = if is_pkg {
        format!("    p.dependency(\"{name}\", {source_expr})\n")
    } else if untrusted {
        format!("    _ = w.dependency(\"{name}\", {source_expr}, trusted = false)\n")
    } else {
        format!("    _ = w.dependency(\"{name}\", {source_expr})\n")
    };

    let text = std::fs::read_to_string(&manifest_path)
        .map_err(|e| format!("can't read {}: {e}", manifest_path.display()))?;
    let updated = insert_dep_line(&text, &dep_line, is_pkg)?;
    std::fs::write(&manifest_path, updated)
        .map_err(|e| format!("can't write {}: {e}", manifest_path.display()))?;

    println!("Added dependency `{name}` to {}", manifest_path.file_name().unwrap().to_string_lossy());
    Ok(())
}

fn insert_dep_line(text: &str, dep_line: &str, is_pkg: bool) -> Result<String, String> {
    let fn_prefix = if is_pkg { "setup" } else { "build" };
    let lines: Vec<&str> = text.lines().collect();
    let mut fn_start = None;
    for (i, line) in lines.iter().enumerate() {
        let trimmed = line.trim_start();
        if trimmed
            .strip_prefix(fn_prefix)
            .map(str::trim_start)
            .and_then(|r| r.strip_prefix("::"))
            .map(str::trim_start)
            .is_some_and(|r| r.starts_with("fn"))
        {
            fn_start = Some(i);
            break;
        }
    }
    let Some(start) = fn_start else {
        return Err(format!("could not find `{fn_prefix} :: fn(...)` in manifest"));
    };

    // Find insertion point inside the function body: before `w.plugin(`, `b.default(`, or the closing `}`.
    let mut insert_at = None;
    let mut depth: i32 = 0;
    for (i, line) in lines.iter().enumerate().skip(start) {
        let trimmed = line.trim_start();
        if depth == 1 && !is_pkg && (trimmed.starts_with("w.plugin(") || trimmed.starts_with("b.default(")) {
            insert_at = Some(i);
            break;
        }
        for ch in line.chars() {
            if ch == '{' {
                depth += 1;
            } else if ch == '}' {
                depth -= 1;
                if depth == 0 && i >= start {
                    insert_at = Some(i);
                    break;
                }
            }
        }
        if insert_at.is_some() {
            break;
        }
    }
    let idx = insert_at.ok_or_else(|| format!("could not find end of `{fn_prefix}` block"))?;
    let mut out = String::with_capacity(text.len() + dep_line.len());
    for (i, line) in lines.iter().enumerate() {
        if i == idx {
            out.push_str(dep_line);
        }
        out.push_str(line);
        out.push('\n');
    }
    Ok(out)
}

/// `dark publish --registry <dir> --version <semver> [--name <pkg>]`
pub fn cmd_publish(args: &[String]) -> Result<(), String> {
    let mut registry: Option<PathBuf> = None;
    let mut version_str: Option<String> = None;
    let mut name: Option<String> = None;

    let mut iter = args.iter();
    while let Some(a) = iter.next() {
        match a.as_str() {
            "-h" | "--help" => {
                println!("Usage: dark publish --registry <DIR> --version <SEMVER> [--name <PKG>]");
                return Ok(());
            }
            "--registry" => {
                registry = Some(PathBuf::from(iter.next().ok_or("`--registry` requires a directory")?));
            }
            "--version" => {
                version_str = Some(iter.next().ok_or("`--version` requires a semver version")?.clone());
            }
            "--name" => {
                name = Some(iter.next().ok_or("`--name` requires a package name")?.clone());
            }
            s if s.starts_with('-') => return Err(format!("unknown flag `{s}` for `dark publish`")),
            s => return Err(format!("unexpected argument `{s}` for `dark publish`")),
        }
    }

    let registry = registry
        .or_else(|| std::env::var("DARK_REGISTRY").ok().map(PathBuf::from))
        .ok_or_else(|| "missing `--registry <DIR>` (or `DARK_REGISTRY` env var)".to_owned())?;
    let version_str = version_str.ok_or_else(|| "missing `--version <SEMVER>`".to_owned())?;
    let parsed_ver = Version::parse(&version_str)?;
    let cwd = std::env::current_dir().map_err(|e| format!("can't read current directory: {e}"))?;
    let pkg_name = name.unwrap_or_else(|| {
        cwd.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("pkg")
            .to_owned()
    });

    let index_dir = registry.join("index");
    let pkg_rel = format!("pkgs/{pkg_name}-{parsed_ver}");
    let pkg_dest = registry.join(&pkg_rel);
    std::fs::create_dir_all(&index_dir)
        .map_err(|e| format!("can't create {}: {e}", index_dir.display()))?;

    let index_file = index_dir.join(format!("{pkg_name}.index"));
    let existing = std::fs::read_to_string(&index_file).unwrap_or_default();
    if existing.lines().any(|l| l.split_whitespace().next() == Some(&parsed_ver.to_string())) {
        return Err(format!(
            "version `{parsed_ver}` of package `{pkg_name}` is already published in {}",
            index_file.display()
        ));
    }

    copy_package_tree(&cwd, &pkg_dest)?;

    let mut updated = existing;
    if !updated.is_empty() && !updated.ends_with('\n') {
        updated.push('\n');
    }
    updated.push_str(&format!("{parsed_ver} path {pkg_rel}\n"));
    std::fs::write(&index_file, updated)
        .map_err(|e| format!("can't write {}: {e}", index_file.display()))?;

    println!("Published `{pkg_name}` {parsed_ver} to {}", registry.display());
    Ok(())
}

fn copy_package_tree(src: &Path, dst: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dst).map_err(|e| format!("can't create {}: {e}", dst.display()))?;
    for entry in std::fs::read_dir(src).map_err(|e| format!("can't read {}: {e}", src.display()))? {
        let entry = entry.map_err(|e| format!("can't read entry: {e}"))?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') || matches!(name.as_str(), "build" | "target" | "deps") {
            continue;
        }
        let from = entry.path();
        let to = dst.join(&name);
        if from.is_dir() {
            copy_package_tree(&from, &to)?;
        } else if from.is_file() {
            std::fs::copy(&from, &to)
                .map_err(|e| format!("can't copy {} -> {}: {e}", from.display(), to.display()))?;
        }
    }
    Ok(())
}
