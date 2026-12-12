//! Swift interop driver (`use @swift(...)`).
//!
//! Compiles Swift source files or inline Swift snippets with `swiftc -emit-library
//! -cxx-interoperability-mode=default -emit-clang-header-path ...` (content-hash cached),
//! or consumes a pre-built `-Swift.h` + `.dylib`, and routes the resulting C++20 interop
//! header straight through Dark's Clang C++ `.bc` LTO inlining pipeline!

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use crate::{CImportSpec, ClangLang, detect_sysroot};

/// Detects the Swift toolchain's `lib/swift` directory containing `swiftToCxx/_SwiftCxxInteroperability.h`.
pub fn detect_swift_cxx_include_dir() -> Option<&'static str> {
    static SWIFT_INC: OnceLock<Option<String>> = OnceLock::new();
    SWIFT_INC
        .get_or_init(|| {
            if let Ok(v) = std::env::var("DARK_SWIFT_CXX_INCLUDE_DIR")
                && !v.is_empty()
                && Path::new(&v).join("swiftToCxx/_SwiftCxxInteroperability.h").exists()
            {
                return Some(v);
            }
            if cfg!(target_os = "macos") {
                if let Ok(out) = Command::new("xcrun").arg("--find").arg("swiftc").output()
                    && out.status.success()
                {
                    let swiftc_path = String::from_utf8_lossy(&out.stdout).trim().to_owned();
                    // `<toolchain>/usr/bin/swiftc` -> `<toolchain>/usr/lib/swift`
                    if let Some(usr_dir) = Path::new(&swiftc_path).parent().and_then(Path::parent) {
                        let cand = usr_dir.join("lib/swift");
                        if cand.join("swiftToCxx/_SwiftCxxInteroperability.h").exists() {
                            return Some(cand.to_string_lossy().into_owned());
                        }
                    }
                }
                for cand in [
                    "/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/lib/swift",
                    "/Library/Developer/CommandLineTools/usr/lib/swift",
                ] {
                    if Path::new(cand).join("swiftToCxx/_SwiftCxxInteroperability.h").exists() {
                        return Some(cand.to_owned());
                    }
                }
            } else {
                for cand in ["/usr/lib/swift", "/usr/local/lib/swift"] {
                    if Path::new(cand).join("swiftToCxx/_SwiftCxxInteroperability.h").exists() {
                        return Some(cand.to_owned());
                    }
                }
            }
            None
        })
        .as_deref()
}

/// Resolves a `ClangLang::Swift` [`CImportSpec`] into a concrete `ClangLang::Cpp` [`CImportSpec`]
/// backed by a Swift-generated `-Swift.h` C++20 interop header and compiled Swift `.dylib`/`.so`.
pub fn prepare_swift_cpp_spec(spec: &CImportSpec) -> Result<CImportSpec, String> {
    let swift_inc = detect_swift_cxx_include_dir().ok_or_else(|| {
        "could not locate Swift C++ interop headers (`swiftToCxx/_SwiftCxxInteroperability.h`); \
         ensure Xcode or Swift 5.9+ toolchain is installed, or set DARK_SWIFT_CXX_INCLUDE_DIR"
            .to_owned()
    })?;

    // Partition positional inputs into `.swift` source files vs pre-generated `-Swift.h` headers.
    let mut swift_files: Vec<PathBuf> = Vec::new();
    let mut prebuilt_headers: Vec<String> = Vec::new();
    for item in &spec.headers {
        if item.ends_with(".swift") {
            let p = PathBuf::from(item);
            if p.exists() {
                swift_files.push(p);
            } else {
                // Search include_dirs + CLI default search dirs.
                let found = spec
                    .include_dirs
                    .iter()
                    .map(|d| Path::new(d).join(item))
                    .chain(crate::default_search_dirs().into_iter().map(|d| d.join(item)))
                    .find(|cand| cand.exists());
                match found {
                    Some(fp) => swift_files.push(fp),
                    None => {
                        return Err(format!("Swift source file `{item}` not found"));
                    }
                }
            }
        } else {
            prebuilt_headers.push(item.clone());
        }
    }

    let has_inline_swift = spec
        .inline_header
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty());

    let module_name = spec
        .swift_module
        .clone()
        .or_else(|| {
            swift_files.first().and_then(|p| {
                p.file_stem()
                    .and_then(|s| s.to_str())
                    .map(sanitize_swift_module_name)
            })
        })
        .unwrap_or_else(|| "DarkSwiftMod".to_owned());

    let mut cpp_spec = CImportSpec {
        lang: ClangLang::Cpp,
        headers: Vec::new(),
        inline_header: None,
        include_dirs: spec.include_dirs.clone(),
        defines: spec.defines.clone(),
        library: spec.library.clone(),
        safe_all: spec.safe_all,
        safe_fns: spec.safe_fns.clone(),
        strip_prefixes: spec.strip_prefixes.clone(),
        nullable_ptrs: spec.nullable_ptrs,
        namespaces: spec.namespaces.clone(),
        instantiations: spec.instantiations.clone(),
        std: Some(spec.std.clone().unwrap_or_else(|| "c++20".to_owned())),
        catch_exceptions: spec.catch_exceptions,
        frameworks: spec.frameworks.clone(),
        objc_classes: Vec::new(),
        swift_module: Some(module_name.clone()),
        target: spec.target.clone(),
        build_foreign: spec.build_foreign,
    };

    if !cpp_spec.include_dirs.iter().any(|d| d == swift_inc) {
        cpp_spec.include_dirs.push(swift_inc.to_owned());
    }
    if !cpp_spec.namespaces.iter().any(|n| n == &module_name) {
        cpp_spec.namespaces.push(module_name.clone());
    }
    // Expose `swift::String` cleanly as `SwiftString` (without dumping all of `namespace swift`).
    if !cpp_spec
        .instantiations
        .iter()
        .any(|i| i.contains("swift::String"))
    {
        cpp_spec
            .instantiations
            .push("SwiftString = swift::String".to_owned());
    }

    // Mode C: pre-built `-Swift.h` + `lib = "..."` (no `swiftc` invocation needed).
    if swift_files.is_empty() && !has_inline_swift {
        if prebuilt_headers.is_empty() {
            return Err(
                "use @swift(...) requires at least one `.swift` file, `code = \"...\"`, or a `-Swift.h` header"
                    .to_owned(),
            );
        }
        cpp_spec.headers = prebuilt_headers;
        return Ok(cpp_spec);
    }

    // Modes A & B: compile `.swift` files and/or inline Swift `code = "..."` with `swiftc` (cached by content hash).
    let mut combined_sources: Vec<(String, String)> = Vec::new();
    for path in &swift_files {
        let content = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read Swift source `{}`: {e}", path.display()))?;
        let fname = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("Source.swift")
            .to_owned();
        combined_sources.push((fname, content));
    }
    if let Some(inline) = &spec.inline_header
        && !inline.trim().is_empty()
    {
        combined_sources.push(("Inline.swift".to_owned(), inline.clone()));
    }

    let mut hasher = DefaultHasher::new();
    module_name.hash(&mut hasher);
    combined_sources.hash(&mut hasher);
    spec.frameworks.hash(&mut hasher);
    spec.library.hash(&mut hasher);
    let hash = hasher.finish();

    let cache_dir = std::env::temp_dir()
        .join("dark_swift_cache")
        .join(format!("{module_name}_{hash:016x}"));
    let _ = std::fs::create_dir_all(&cache_dir);

    let ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };
    let header_path = cache_dir.join(format!("{module_name}-Swift.h"));
    let dylib_path = cache_dir.join(format!("lib{module_name}.{ext}"));

    // the header is `swiftc`'s: without one already made, there is nothing to check against
    if !spec.build_foreign && !header_path.exists() {
        return Err(format!(
            "the Swift module `{module_name}` is not built yet: build or run the program once (checking runs no compiler \
             on your sources)"
        ));
    }
    if spec.build_foreign && (!header_path.exists() || !dylib_path.exists()) {
        let mut src_paths = Vec::with_capacity(combined_sources.len());
        for (idx, (fname, content)) in combined_sources.iter().enumerate() {
            let p = cache_dir.join(format!("{idx}_{fname}"));
            std::fs::write(&p, content)
                .map_err(|e| format!("failed to write temporary Swift source `{}`: {e}", p.display()))?;
            src_paths.push(p);
        }

        let mod_cache = std::env::temp_dir().join("dark_swift_modcache");
        let _ = std::fs::create_dir_all(&mod_cache);

        let swiftc = std::env::var("DARK_SWIFTC_BIN")
            .ok()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "swiftc".to_owned());

        let mut cmd = Command::new(&swiftc);
        cmd.arg("-emit-library")
            .arg("-parse-as-library")
            .arg("-O")
            .arg("-module-name")
            .arg(&module_name)
            .arg("-cxx-interoperability-mode=default")
            .arg("-module-cache-path")
            .arg(&mod_cache)
            .arg("-emit-clang-header-path")
            .arg(&header_path);

        if cfg!(target_os = "macos") {
            if let Some(sysroot) = detect_sysroot() {
                cmd.arg("-sdk").arg(sysroot);
            }
            cmd.arg("-Xlinker")
                .arg("-install_name")
                .arg("-Xlinker")
                .arg(&dylib_path);
            for fw in &spec.frameworks {
                cmd.arg("-framework").arg(fw);
            }
        }
        for p in &src_paths {
            cmd.arg(p);
        }
        cmd.arg("-o").arg(&dylib_path);

        let output = cmd
            .output()
            .map_err(|e| format!("failed to run `{swiftc}`: {e}"))?;
        if !output.status.success() {
            let _ = std::fs::remove_file(&header_path);
            let _ = std::fs::remove_file(&dylib_path);
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!("`{swiftc}` failed to compile Swift module `{module_name}`:\n{stderr}"));
        }
    }

    cpp_spec.include_dirs.push(cache_dir.to_string_lossy().into_owned());
    cpp_spec.headers.push(header_path.to_string_lossy().into_owned());
    cpp_spec.headers.extend(prebuilt_headers);
    cpp_spec.library = Some(dylib_path.to_string_lossy().into_owned());

    Ok(cpp_spec)
}

fn sanitize_swift_module_name(raw: &str) -> String {
    let mut out = String::new();
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
        }
    }
    if out.is_empty() || out.as_bytes()[0].is_ascii_digit() {
        format!("SwiftMod_{out}")
    } else {
        out
    }
}
