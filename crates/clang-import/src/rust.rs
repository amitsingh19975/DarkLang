//! Rust interop driver (`use @rust(...)`).
//!
//! Compiles `.rs` source files, inline Rust `code = "..."` snippets, or Cargo `cdylib` crates
//! (`Cargo.toml`) via `rustc` / `cargo`, synthesizes a C11 header matching all exported
//! `#[repr(C)]` structs/enums and `pub fn` / `pub extern "C" fn` signatures, and routes the
//! result straight through Dark's Clang C importer!

use std::collections::hash_map::DefaultHasher;
use std::fmt::Write as _;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::{CImportSpec, ClangLang};

struct RsStruct {
    name: String,
    fields: Vec<(String, String)>,
}

struct RsEnum {
    name: String,
    variants: Vec<(String, Option<String>)>,
}

struct RsFn {
    name: String,
    is_extern_c: bool,
    params: Vec<(String, String)>,
    ret: String,
}

fn rust_ty_to_c(raw: &str, known_types: &[String]) -> Option<String> {
    let t = raw.trim();
    if t.is_empty() || t == "()" {
        return Some("void".to_owned());
    }
    if let Some(inner) = t.strip_prefix("*const ") {
        let ic = rust_ty_to_c(inner, known_types)?;
        return Some(if ic == "void" { "const void *".to_owned() } else { format!("const {ic} *") });
    }
    if let Some(inner) = t.strip_prefix("*mut ") {
        let ic = rust_ty_to_c(inner, known_types)?;
        return Some(if ic == "void" { "void *".to_owned() } else { format!("{ic} *") });
    }
    match t {
        "bool" => Some("bool".to_owned()),
        "i8" => Some("int8_t".to_owned()),
        "u8" => Some("uint8_t".to_owned()),
        "i16" => Some("int16_t".to_owned()),
        "u16" => Some("uint16_t".to_owned()),
        "i32" | "c_int" => Some("int32_t".to_owned()),
        "u32" | "c_uint" => Some("uint32_t".to_owned()),
        "i64" | "c_longlong" => Some("int64_t".to_owned()),
        "u64" | "c_ulonglong" => Some("uint64_t".to_owned()),
        "isize" => Some("intptr_t".to_owned()),
        "usize" => Some("size_t".to_owned()),
        "f32" => Some("float".to_owned()),
        "f64" => Some("double".to_owned()),
        "c_char" => Some("char".to_owned()),
        "c_void" => Some("void".to_owned()),
        other => {
            let short = other.rsplit("::").next().unwrap_or(other);
            if known_types.iter().any(|k| k == short) {
                Some(short.to_owned())
            } else {
                None
            }
        }
    }
}

/// Lightweight parser extracting top-level `#[repr(C)] pub struct`, `#[repr(C)] pub enum`,
/// `pub extern "C" fn`, and plain `pub fn` items from Rust source code.
fn parse_rust_exports(src: &str) -> (Vec<RsStruct>, Vec<RsEnum>, Vec<RsFn>) {
    let mut structs = Vec::new();
    let mut enums = Vec::new();
    let mut fns = Vec::new();

    // Strip line comments and track brace depth so we only inspect top-level items.
    let lines: Vec<&str> = src.lines().collect();
    let mut i = 0usize;
    let mut depth: i32 = 0;
    let mut pending_repr: Option<String> = None;

    while i < lines.len() {
        let raw_line = lines[i];
        let code_line = raw_line.split("//").next().unwrap_or("").trim();

        if depth == 0 {
            if code_line.starts_with("#[") {
                if let Some(pos) = code_line.find("repr(") {
                    let rest = &code_line[pos + 5..];
                    if let Some(end) = rest.find(')') {
                        pending_repr = Some(rest[..end].trim().to_owned());
                    }
                }
                i += 1;
                continue;
            }

            if let Some(rest) = code_line.strip_prefix("pub struct ")
                && pending_repr.as_deref() == Some("C")
            {
                let name: String = rest
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                // Gather full struct block `{ ... }`
                let mut block = String::new();
                let mut bdepth = 0i32;
                let mut j = i;
                while j < lines.len() {
                    let l = lines[j].split("//").next().unwrap_or("");
                    for ch in l.chars() {
                        if ch == '{' {
                            bdepth += 1;
                        } else if ch == '}' {
                            bdepth -= 1;
                        }
                    }
                    block.push_str(l);
                    block.push('\n');
                    j += 1;
                    if bdepth <= 0 && block.contains('{') {
                        break;
                    }
                }
                if let (Some(lbrace), Some(rbrace)) = (block.find('{'), block.rfind('}')) {
                    let body = &block[lbrace + 1..rbrace];
                    let mut fields = Vec::new();
                    for part in body.split(',') {
                        let p = part.trim();
                        if p.is_empty() {
                            continue;
                        }
                        let p = p.strip_prefix("pub ").unwrap_or(p).trim();
                        if let Some((fname, fty)) = p.split_once(':') {
                            fields.push((fname.trim().to_owned(), fty.trim().to_owned()));
                        }
                    }
                    if !name.is_empty() {
                        structs.push(RsStruct { name, fields });
                    }
                }
                pending_repr = None;
                i = j;
                continue;
            }

            if let Some(rest) = code_line.strip_prefix("pub enum ")
                && pending_repr.is_some()
            {
                let name: String = rest
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                let mut block = String::new();
                let mut bdepth = 0i32;
                let mut j = i;
                while j < lines.len() {
                    let l = lines[j].split("//").next().unwrap_or("");
                    for ch in l.chars() {
                        if ch == '{' {
                            bdepth += 1;
                        } else if ch == '}' {
                            bdepth -= 1;
                        }
                    }
                    block.push_str(l);
                    block.push('\n');
                    j += 1;
                    if bdepth <= 0 && block.contains('{') {
                        break;
                    }
                }
                if let (Some(lbrace), Some(rbrace)) = (block.find('{'), block.rfind('}')) {
                    let body = &block[lbrace + 1..rbrace];
                    let mut variants = Vec::new();
                    for part in body.split(',') {
                        let p = part.trim();
                        if p.is_empty() {
                            continue;
                        }
                        if let Some((vname, vval)) = p.split_once('=') {
                            variants.push((vname.trim().to_owned(), Some(vval.trim().to_owned())));
                        } else {
                            variants.push((p.to_owned(), None));
                        }
                    }
                    if !name.is_empty() {
                        enums.push(RsEnum { name, variants });
                    }
                }
                pending_repr = None;
                i = j;
                continue;
            }

            let fn_match = code_line
                .strip_prefix("pub extern \"C\" fn ")
                .map(|r| (r, true))
                .or_else(|| code_line.strip_prefix("pub unsafe extern \"C\" fn ").map(|r| (r, true)))
                .or_else(|| code_line.strip_prefix("pub fn ").map(|r| (r, false)));

            if let Some((rest, is_extern_c)) = fn_match {
                // Collect signature up to `{` or `;`
                let mut sig = rest.to_owned();
                let mut j = i + 1;
                while !sig.contains('{') && !sig.contains(';') && j < lines.len() {
                    sig.push(' ');
                    sig.push_str(lines[j].split("//").next().unwrap_or("").trim());
                    j += 1;
                }
                let head = sig.split('{').next().unwrap_or(&sig).trim();
                if let Some(lparen) = head.find('(')
                    && let Some(rparen) = head.rfind(')')
                {
                    let name = head[..lparen].trim();
                    if !name.is_empty() && !name.contains('<') {
                        let params_str = &head[lparen + 1..rparen];
                        let mut params = Vec::new();
                        let mut ok = true;
                        for part in params_str.split(',') {
                            let p = part.trim();
                            if p.is_empty() {
                                continue;
                            }
                            if let Some((pname, pty)) = p.split_once(':') {
                                let pname = pname.trim().trim_start_matches("mut ").trim();
                                params.push((pname.to_owned(), pty.trim().to_owned()));
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        let after = head[rparen + 1..].trim();
                        let ret = after
                            .strip_prefix("->")
                            .map(|s| s.trim().to_owned())
                            .unwrap_or_else(|| "()".to_owned());
                        if ok {
                            fns.push(RsFn {
                                name: name.to_owned(),
                                is_extern_c,
                                params,
                                ret,
                            });
                        }
                    }
                }
                pending_repr = None;
            } else if !code_line.is_empty() {
                pending_repr = None;
            }
        }

        for ch in code_line.chars() {
            if ch == '{' {
                depth += 1;
            } else if ch == '}' {
                depth -= 1;
            }
        }
        i += 1;
    }

    (structs, enums, fns)
}

/// Compiles Rust source(s) or a Cargo crate to a cached `.dylib`/`.so` + C11 header and returns
/// a ready-to-import `ClangLang::C` [`CImportSpec`].
pub fn prepare_rust_c_spec(spec: &CImportSpec) -> Result<CImportSpec, String> {
    let mut rs_file: Option<PathBuf> = None;
    let mut cargo_toml: Option<PathBuf> = None;

    for item in &spec.headers {
        let p = PathBuf::from(item);
        let resolved = if p.exists() {
            p
        } else {
            spec.include_dirs
                .iter()
                .map(|d| Path::new(d).join(item))
                .chain(crate::default_search_dirs().into_iter().map(|d| d.join(item)))
                .find(|cand| cand.exists())
                .ok_or_else(|| format!("Rust source/manifest `{item}` not found"))?
        };
        if resolved.file_name().and_then(|s| s.to_str()) == Some("Cargo.toml") {
            cargo_toml = Some(resolved);
        } else {
            rs_file = Some(resolved);
        }
    }

    let (raw_src, crate_name, cargo_dir) = if let Some(toml_path) = cargo_toml {
        let dir = toml_path
            .parent()
            .ok_or_else(|| format!("invalid Cargo.toml path `{}`", toml_path.display()))?
            .to_path_buf();
        // cargo runs inside it, so what is named from here has to be a whole path
        let dir = std::path::absolute(&dir).map_err(|e| format!("invalid crate folder `{}`: {e}", dir.display()))?;
        let toml_text = std::fs::read_to_string(&toml_path)
            .map_err(|e| format!("failed to read `{}`: {e}", toml_path.display()))?;
        let cname = toml_text
            .lines()
            .find_map(|l| {
                let l = l.trim();
                l.strip_prefix("name").and_then(|r| r.trim().strip_prefix('=')).map(|v| {
                    v.trim().trim_matches('"').replace('-', "_")
                })
            })
            .unwrap_or_else(|| "dark_rust_crate".to_owned());
        let lib_rs = dir.join("src/lib.rs");
        let src = std::fs::read_to_string(&lib_rs)
            .map_err(|e| format!("failed to read `{}`: {e}", lib_rs.display()))?;
        (src, cname, Some(dir))
    } else if let Some(path) = rs_file {
        let src = std::fs::read_to_string(&path)
            .map_err(|e| format!("failed to read `{}`: {e}", path.display()))?;
        let cname = spec
            .swift_module
            .clone()
            .or_else(|| path.file_stem().and_then(|s| s.to_str()).map(|s| s.replace('-', "_")))
            .unwrap_or_else(|| "dark_rust_mod".to_owned());
        (src, cname, None)
    } else if let Some(inline) = &spec.inline_header
        && !inline.trim().is_empty()
    {
        let cname = spec
            .swift_module
            .clone()
            .unwrap_or_else(|| "dark_rust_inline".to_owned());
        (inline.clone(), cname, None)
    } else {
        return Err("use @rust(...) requires a `.rs` file, `Cargo.toml`, or `code = \"...\"`".to_owned());
    };

    let (structs, enums, fns) = parse_rust_exports(&raw_src);
    let mut known_types: Vec<String> = Vec::new();
    for s in &structs {
        known_types.push(s.name.clone());
    }
    for e in &enums {
        known_types.push(e.name.clone());
    }

    // Generate C11 header for all exported structs, enums, and functions.
    let mut c_hdr = String::new();
    c_hdr.push_str("#pragma once\n#include <stdbool.h>\n#include <stddef.h>\n#include <stdint.h>\n\n");

    for e in &enums {
        let _ = writeln!(c_hdr, "typedef enum {} {{", e.name);
        for (vname, vval) in &e.variants {
            if let Some(val) = vval {
                let _ = writeln!(c_hdr, "    {}_{} = {},", e.name, vname, val);
            } else {
                let _ = writeln!(c_hdr, "    {}_{},", e.name, vname);
            }
        }
        let _ = writeln!(c_hdr, "}} {};\n", e.name);
    }

    for s in &structs {
        let _ = writeln!(c_hdr, "typedef struct {} {{", s.name);
        for (fname, fty) in &s.fields {
            if let Some(cty) = rust_ty_to_c(fty, &known_types) {
                let _ = writeln!(c_hdr, "    {cty} {fname};");
            }
        }
        let _ = writeln!(c_hdr, "}} {};\n", s.name);
    }

    let mut plain_wrappers = String::new();
    for f in &fns {
        let Some(ret_c) = rust_ty_to_c(&f.ret, &known_types) else {
            continue;
        };
        let mut c_params = Vec::new();
        let mut rs_wrap_params = Vec::new();
        let mut rs_wrap_args = Vec::new();
        let mut all_ok = true;
        for (pname, pty) in &f.params {
            let Some(pc) = rust_ty_to_c(pty, &known_types) else {
                all_ok = false;
                break;
            };
            c_params.push(format!("{pc} {pname}"));
            rs_wrap_params.push(format!("{pname}: {pty}"));
            rs_wrap_args.push(pname.clone());
        }
        if !all_ok {
            continue;
        }
        let c_pl = if c_params.is_empty() { "void".to_owned() } else { c_params.join(", ") };
        if f.is_extern_c || cargo_dir.is_some() {
            let _ = writeln!(c_hdr, "{ret_c} {}({c_pl});", f.name);
        } else {
            let wrap_sym = format!("__dark_rs_{}_{}", crate_name, f.name);
            let asm_sym = if cfg!(target_os = "macos") {
                format!("_{wrap_sym}")
            } else {
                wrap_sym.clone()
            };
            let _ = writeln!(c_hdr, "{ret_c} {}({c_pl}) __asm__(\"{asm_sym}\");", f.name);
            let rs_ret = if f.ret == "()" { String::new() } else { format!(" -> {}", f.ret) };
            let _ = writeln!(
                plain_wrappers,
                "#[unsafe(no_mangle)]\npub extern \"C\" fn {wrap_sym}({}){rs_ret} {{ {}({}) }}",
                rs_wrap_params.join(", "),
                f.name,
                rs_wrap_args.join(", ")
            );
        }
    }

    let mut hasher = DefaultHasher::new();
    crate_name.hash(&mut hasher);
    raw_src.hash(&mut hasher);
    c_hdr.hash(&mut hasher);
    let hash = hasher.finish();

    let cache_dir = std::env::temp_dir()
        .join("dark_rust_cache")
        .join(format!("{crate_name}_{hash:016x}"));
    let _ = std::fs::create_dir_all(&cache_dir);

    let ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };
    let hdr_path = cache_dir.join(format!("{crate_name}.h"));
    std::fs::write(&hdr_path, &c_hdr)
        .map_err(|e| format!("failed to write Rust C header `{}`: {e}", hdr_path.display()))?;

    // the bindings come from the source, so checking needs no library: its path is only named
    let dylib_path = if !spec.build_foreign {
        match &cargo_dir {
            Some(dir) => dir.join("target/release").join(format!("lib{crate_name}.{ext}")),
            None => cache_dir.join(format!("lib{crate_name}.{ext}")),
        }
    } else if let Some(dir) = cargo_dir {
        let out = Command::new("cargo")
            .arg("build")
            .arg("--release")
            // where it is looked for below, whatever `CARGO_TARGET_DIR` says
            .arg("--target-dir")
            .arg(dir.join("target"))
            .current_dir(&dir)
            .output()
            .map_err(|e| format!("failed to run `cargo build --release`: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "`cargo build --release` failed in `{}`:\n{}",
                dir.display(),
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        dir.join("target/release").join(format!("lib{crate_name}.{ext}"))
    } else {
        let dylib = cache_dir.join(format!("lib{crate_name}.{ext}"));
        if !dylib.exists() {
            let full_rs = if plain_wrappers.is_empty() {
                raw_src.clone()
            } else {
                format!("{raw_src}\n\n// Dark auto-generated C-ABI wrappers for plain `pub fn` items\n{plain_wrappers}")
            };
            let rs_path = cache_dir.join(format!("{crate_name}.rs"));
            std::fs::write(&rs_path, &full_rs)
                .map_err(|e| format!("failed to write temporary Rust source: {e}"))?;

            let rustc = std::env::var("DARK_RUSTC_BIN")
                .ok()
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "rustc".to_owned());
            let mut cmd = Command::new(&rustc);
            cmd.arg("--edition=2024")
                .arg("--crate-type=cdylib")
                .arg("-O")
                .arg("-A")
                .arg("warnings");
            if cfg!(target_os = "macos") {
                cmd.arg("-C")
                    .arg(format!("link-arg=-Wl,-install_name,{}", dylib.display()));
            }
            cmd.arg(&rs_path).arg("-o").arg(&dylib);
            let out = cmd
                .output()
                .map_err(|e| format!("failed to run `{rustc}`: {e}"))?;
            if !out.status.success() {
                let _ = std::fs::remove_file(&dylib);
                return Err(format!(
                    "`{rustc}` failed to compile Rust module `{crate_name}`:\n{}",
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
        }
        dylib
    };

    Ok(CImportSpec {
        lang: ClangLang::C,
        headers: vec![hdr_path.to_string_lossy().into_owned()],
        inline_header: None,
        include_dirs: vec![cache_dir.to_string_lossy().into_owned()],
        defines: spec.defines.clone(),
        library: Some(dylib_path.to_string_lossy().into_owned()),
        safe_all: spec.safe_all,
        safe_fns: spec.safe_fns.clone(),
        strip_prefixes: spec.strip_prefixes.clone(),
        nullable_ptrs: spec.nullable_ptrs,
        namespaces: Vec::new(),
        instantiations: Vec::new(),
        std: Some("c11".to_owned()),
        catch_exceptions: false,
        frameworks: Vec::new(),
        objc_classes: Vec::new(),
        swift_module: None,
        target: spec.target.clone(),
        build_foreign: spec.build_foreign,
    })
}
