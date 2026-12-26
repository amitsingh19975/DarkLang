//! Clang C++ API importer for Dark (`use @c(...)`, with future hooks for `@objc`, `@cpp`, `@swift`).
//!
//! Uses a thin C++ shim (`shim/clang_shim.cpp`) linked against `libclang-cpp` to extract exact
//! target-ABI layouts (`ASTRecordLayout`), link symbols (`AsmLabelAttr` / `MangleContext`),
//! declarations, and preprocessor macros, then emits idiomatic Dark bindings (plus an optional
//! cached shared library for `static inline` C helper functions).

pub mod cpp_emit;
pub mod emit;
pub mod objc_emit;
pub mod python;
pub mod swift;

use std::ffi::{CStr, CString};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};

static DEFAULT_SEARCH_DIRS: OnceLock<Mutex<Vec<PathBuf>>> = OnceLock::new();

/// Registers an extra search directory (such as the importing `.dk` source file's parent directory
/// from the CLI) so relative paths in `use @c` / `@cpp` / `@objc` / `@swift` / `@python`
/// resolve automatically without requiring redundant `include = "..."` paths.
pub fn add_default_search_dir(dir: impl Into<PathBuf>) {
    let dir = dir.into();
    if !dir.exists() {
        return;
    }
    let m = DEFAULT_SEARCH_DIRS.get_or_init(|| Mutex::new(Vec::new()));
    if let Ok(mut guard) = m.lock()
        && !guard.contains(&dir)
    {
        guard.push(dir);
    }
}

/// Returns all registered default search directories.
pub fn default_search_dirs() -> Vec<PathBuf> {
    DEFAULT_SEARCH_DIRS
        .get()
        .and_then(|m| m.lock().ok().map(|g| g.clone()))
        .unwrap_or_default()
}

use serde::Deserialize;

#[repr(C)]
struct DarkClangResult {
    ok: i32,
    data: *mut std::ffi::c_char,
    len: usize,
}

unsafe extern "C" {
    fn dark_clang_import(
        filename: *const std::ffi::c_char,
        code: *const std::ffi::c_char,
        code_len: usize,
        argv: *const *const std::ffi::c_char,
        argc: usize,
    ) -> DarkClangResult;
    fn dark_clang_free_result(res: DarkClangResult);
}

/// Source language mode passed to Clang (Phase 1: C; Phases 2–4: ObjC, C++, Swift bridging header).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ClangLang {
    C,
    ObjC,
    Cpp,
    Swift,
    Python,
}

/// Specification for a `use @c(...)` / `use @cpp(...)` import directive.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CImportSpec {
    pub lang: ClangLang,
    /// Header names to `#include` (e.g. `"stdlib.h"`, `"my_lib.h"`, `"<vector>"`).
    pub headers: Vec<String>,
    /// Optional raw C/C++ header snippet pasted directly into the virtual translation unit.
    pub inline_header: Option<String>,
    /// Additional `-I` include search directories.
    pub include_dirs: Vec<String>,
    /// Additional `-D` preprocessor defines.
    pub defines: Vec<String>,
    /// Native library name or path for `@library(...)` (defaults to `"c"` for C, `"c++"` / `"stdc++"` for C++).
    pub library: Option<String>,
    /// When `true`, imported C/C++ functions and methods are emitted without `@unsafe` (default `false`: `@unsafe`).
    pub safe_all: bool,
    /// Specific function/method names (original name or stripped Dark name) audited as safe.
    pub safe_fns: Vec<String>,
    /// Identifier prefixes stripped from imported names (e.g. `["geom_", "GEOM_"]`); ABI link symbols stay intact.
    pub strip_prefixes: Vec<String>,
    /// When `true`, pointers `T*` / `void*` map to nullable `Option(Ptr(T))` / `Option(Ptr(u8))` via the null-pointer niche.
    pub nullable_ptrs: bool,
    /// C++ namespaces whose members are promoted to top-level Dark names (e.g. `["math", "geom"]`).
    pub namespaces: Vec<String>,
    /// C++ template instantiations to emit into the virtual TU (e.g. `["IntVec = std::vector<int>", "Box<int>"]`).
    pub instantiations: Vec<String>,
    /// Optional C/C++ language standard override (e.g. `"c++20"`, `"c++17"`, `"c11"`).
    pub std: Option<String>,
    /// When `true` (`exceptions = true`), non-`noexcept` C++ functions/methods/ctors catch `std::exception`
    /// and return Dark `Result(T, str)` while `noexcept` functions still return `T` directly.
    /// When `false` (default), non-`noexcept` trampolines catch and abort with `e.what()` instead of UB-unwinding.
    pub catch_exceptions: bool,
    /// macOS frameworks to link and include headers from (e.g. `["Foundation", "Metal"]`).
    pub frameworks: Vec<String>,
    /// Objective-C class or protocol names to import from system/framework headers (e.g. `["NSString", "MTLDevice"]`).
    pub objc_classes: Vec<String>,
    /// Swift module name for `use @swift(...)` (defaults to source filename stem or `"DarkSwiftMod"`).
    pub swift_module: Option<String>,
    /// The LLVM triple the headers are read and compiled for, when it isn't this machine's: layouts, macros and
    /// `#if`s are the target's.
    pub target: Option<String>,
    /// Whether the import may run `swiftc`, which builds the project's own code. Off unless
    /// the program is being built: checking a file, in a terminal or an editor, only reads.
    pub build_foreign: bool,
}

impl Default for CImportSpec {
    fn default() -> Self {
        CImportSpec {
            lang: ClangLang::C,
            headers: Vec::new(),
            inline_header: None,
            include_dirs: Vec::new(),
            defines: Vec::new(),
            library: None,
            safe_all: false,
            safe_fns: Vec::new(),
            strip_prefixes: Vec::new(),
            nullable_ptrs: false,
            namespaces: Vec::new(),
            instantiations: Vec::new(),
            std: None,
            catch_exceptions: false,
            frameworks: Vec::new(),
            objc_classes: Vec::new(),
            swift_module: None,
            target: None,
            build_foreign: false,
        }
    }
}

/// Extracted C/C++/Objective-C translation unit returned by the Clang C++ shim.
#[derive(Clone, Debug, Deserialize)]
pub struct CUnit {
    pub pointer_bits: u32,
    pub records: Vec<CRecord>,
    pub enums: Vec<CEnum>,
    pub typedefs: Vec<CTypedef>,
    pub functions: Vec<CFunction>,
    pub macros: Vec<CMacro>,
    #[serde(default)]
    pub objc_classes: Vec<CObjCClass>,
    #[serde(default)]
    pub objc_protocols: Vec<CObjCClass>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CType {
    Void,
    Bool,
    Int {
        bits: u32,
        signed: bool,
        #[serde(default)]
        is_char: bool,
        #[serde(default)]
        is_long: bool,
    },
    Float {
        bits: u32,
    },
    Ptr {
        #[serde(default)]
        is_const: bool,
        pointee: Box<CType>,
    },
    Ref {
        #[serde(default)]
        is_const: bool,
        #[serde(default)]
        is_rvalue: bool,
        pointee: Box<CType>,
    },
    OpaquePtr {
        #[serde(default)]
        is_const: bool,
    },
    OpaqueSized {
        size: u64,
        align: u64,
    },
    Array {
        len: u64,
        elem: Box<CType>,
    },
    FnPtr {
        variadic: bool,
        ret: Box<CType>,
        params: Vec<CType>,
    },
    Record {
        name: String,
        is_union: bool,
    },
    Enum {
        name: String,
        bits: u32,
        signed: bool,
    },
    #[serde(rename = "objc_object")]
    ObjCObject {
        name: String,
        #[serde(default)]
        is_protocol: bool,
    },
    #[serde(rename = "objc_id")]
    ObjCId,
    #[serde(rename = "objc_class")]
    ObjCClass,
    #[serde(rename = "objc_sel")]
    ObjCSel,
    #[serde(rename = "objc_block")]
    ObjCBlock {
        ret: Box<CType>,
        #[serde(default)]
        params: Vec<CType>,
        #[serde(default)]
        unsupported: bool,
    },
}

#[derive(Clone, Debug, Deserialize)]
pub struct CObjCClass {
    pub name: String,
    #[serde(default)]
    pub superclass: String,
    #[serde(default)]
    pub ancestors: Vec<String>,
    #[serde(default)]
    pub is_protocol: bool,
    #[serde(default)]
    pub methods: Vec<CObjCMethod>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct CObjCMethod {
    pub selector: String,
    #[serde(default)]
    pub is_class_method: bool,
    #[serde(default)]
    pub is_instancetype: bool,
    #[serde(default)]
    pub is_property_accessor: bool,
    #[serde(default)]
    pub ret_nonnull: bool,
    pub ret: CType,
    #[serde(default)]
    pub params: Vec<CParam>,
}

fn default_true() -> bool {
    true
}

#[derive(Clone, Debug, Deserialize)]
pub struct CRecord {
    pub name: String,
    #[serde(default)]
    pub namespace: String,
    #[serde(default)]
    pub cpp_name: String,
    pub is_union: bool,
    #[serde(default = "default_true")]
    pub has_tag: bool,
    pub is_complete: bool,
    pub is_packed: bool,
    #[serde(default)]
    pub is_cpp_class: bool,
    #[serde(default = "default_true")]
    pub is_trivially_copyable: bool,
    #[serde(default = "default_true")]
    pub is_standard_layout: bool,
    #[serde(default)]
    pub is_polymorphic: bool,
    #[serde(default = "default_true")]
    pub has_public_fields_only: bool,
    #[serde(default)]
    pub has_destructor: bool,
    #[serde(default)]
    pub has_non_trivial_destructor: bool,
    #[serde(default)]
    pub is_abstract: bool,
    pub size: u64,
    pub align: u64,
    pub fields: Vec<CField>,
    #[serde(default)]
    pub constructors: Vec<CCppCtor>,
    #[serde(default)]
    pub methods: Vec<CCppMethod>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct CCppCtor {
    #[serde(default)]
    pub variadic: bool,
    #[serde(default)]
    pub is_nothrow: bool,
    pub params: Vec<CParam>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct CCppMethod {
    pub name: String,
    #[serde(default)]
    pub symbol: String,
    #[serde(default)]
    pub is_static: bool,
    #[serde(default)]
    pub is_const: bool,
    #[serde(default)]
    pub is_virtual: bool,
    #[serde(default)]
    pub is_nothrow: bool,
    #[serde(default)]
    pub variadic: bool,
    pub ret: CType,
    pub params: Vec<CParam>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct CField {
    pub name: String,
    pub offset_bits: u64,
    pub is_bitfield: bool,
    #[serde(default)]
    pub bit_width: u64,
    #[serde(rename = "type")]
    pub ty: CType,
}

#[derive(Clone, Debug, Deserialize)]
pub struct CEnum {
    pub name: String,
    #[serde(default)]
    pub namespace: String,
    #[serde(default)]
    pub cpp_name: String,
    #[serde(default)]
    pub is_scoped: bool,
    pub bits: u32,
    pub signed: bool,
    pub values: Vec<CEnumValue>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct CEnumValue {
    pub name: String,
    pub value: String,
}

#[derive(Clone, Debug, Deserialize)]
pub struct CTypedef {
    pub name: String,
    #[serde(default)]
    pub namespace: String,
    #[serde(rename = "type")]
    pub ty: CType,
}

#[derive(Clone, Debug, Deserialize)]
pub struct CFunction {
    pub name: String,
    #[serde(default)]
    pub namespace: String,
    #[serde(default)]
    pub cpp_name: String,
    pub symbol: String,
    pub variadic: bool,
    pub is_inline: bool,
    pub is_static: bool,
    pub has_body: bool,
    #[serde(default)]
    pub is_extern_c: bool,
    #[serde(default)]
    pub is_nothrow: bool,
    #[serde(default)]
    pub in_system_header: bool,
    #[serde(default)]
    pub ret_nonnull: bool,
    pub ret: CType,
    pub params: Vec<CParam>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct CParam {
    pub name: String,
    #[serde(rename = "type")]
    pub ty: CType,
}

#[derive(Clone, Debug, Deserialize)]
pub struct CMacro {
    pub name: String,
    pub is_fn: bool,
    #[serde(default)]
    pub params: Vec<String>,
    pub tokens: Vec<CMacroToken>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct CMacroToken {
    pub text: String,
    pub space: bool,
    pub kind: String,
}

/// Detects the platform SDK sysroot (on macOS: `SDKROOT`, `xcrun`, or CommandLineTools fallback).
pub fn detect_sysroot() -> Option<&'static str> {
    static SYSROOT: OnceLock<Option<String>> = OnceLock::new();
    SYSROOT
        .get_or_init(|| {
            if let Ok(v) = std::env::var("SDKROOT")
                && !v.is_empty()
                && Path::new(&v).exists()
            {
                return Some(v);
            }
            if cfg!(target_os = "macos") {
                if let Ok(out) = Command::new("xcrun").arg("--show-sdk-path").output()
                    && out.status.success()
                {
                    let s = String::from_utf8_lossy(&out.stdout).trim().to_owned();
                    if !s.is_empty() && Path::new(&s).exists() {
                        return Some(s);
                    }
                }
                for candidate in [
                    "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk",
                    "/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk",
                ] {
                    if Path::new(candidate).exists() {
                        return Some(candidate.to_owned());
                    }
                }
            }
            None
        })
        .as_deref()
}

/// Builds the virtual C/C++/ObjC translation unit source text for `spec`.
pub fn build_virtual_tu(spec: &CImportSpec) -> String {
    let mut tu = String::new();
    let inc_kw = if spec.lang == ClangLang::ObjC { "#import" } else { "#include" };
    if spec.lang == ClangLang::ObjC {
        for fw in &spec.frameworks {
            let clean: String = fw.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '_').collect();
            if !clean.is_empty() {
                tu.push_str("#define __DARK_OBJC_FW_");
                tu.push_str(&clean);
                tu.push_str(" 1\n");
            }
        }
        for cls in &spec.objc_classes {
            let clean: String = cls.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '_').collect();
            if !clean.is_empty() {
                tu.push_str("#define __DARK_OBJC_WANT_");
                tu.push_str(&clean);
                tu.push_str(" 1\n");
            }
        }
        for (idx, h) in spec.headers.iter().enumerate() {
            let trimmed = h.trim_matches(|c| matches!(c, '<' | '>' | '"'));
            if !trimmed.is_empty() {
                tu.push_str(&format!("#define __DARK_OBJC_HDR_{idx} \"{trimmed}\"\n"));
            }
        }
    }
    for h in &spec.headers {
        if h.starts_with('<') || h.starts_with('"') {
            tu.push_str(inc_kw);
            tu.push(' ');
            tu.push_str(h);
            tu.push('\n');
        } else if Path::new(h).is_absolute() || h.contains('/') {
            tu.push_str(inc_kw);
            tu.push_str(" \"");
            tu.push_str(h);
            tu.push_str("\"\n");
        } else {
            tu.push_str(inc_kw);
            tu.push_str(" \"");
            tu.push_str(h);
            tu.push_str("\"\n");
        }
    }
    if let Some(inline) = &spec.inline_header {
        tu.push_str(inline);
        tu.push('\n');
    }
    if spec.lang == ClangLang::Cpp && !spec.instantiations.is_empty() {
        tu.push_str("\n/* Dark explicit C++ template instantiations */\n");
        for (idx, inst) in spec.instantiations.iter().enumerate() {
            let trimmed = inst.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some((lhs, rhs)) = trimmed.split_once('=') {
                let alias = lhs.trim();
                let ty = rhs.trim();
                if !alias.is_empty() && !ty.is_empty() {
                    tu.push_str("using ");
                    tu.push_str(alias);
                    tu.push_str(" = ");
                    tu.push_str(ty);
                    tu.push_str(";\n");
                    // Force complete template instantiation so Clang computes ASTRecordLayout & methods.
                    tu.push_str("inline constexpr unsigned long __dark_sizeof_");
                    tu.push_str(alias);
                    tu.push_str(" = sizeof(");
                    tu.push_str(alias);
                    tu.push_str(");\n");
                }
            } else {
                let alias = format!("__dark_inst_{idx}");
                tu.push_str("using ");
                tu.push_str(&alias);
                tu.push_str(" = ");
                tu.push_str(trimmed);
                tu.push_str(";\n");
                tu.push_str("inline constexpr unsigned long __dark_sizeof_");
                tu.push_str(&alias);
                tu.push_str(" = sizeof(");
                tu.push_str(&alias);
                tu.push_str(");\n");
            }
        }
    }
    tu
}

/// Builds Clang driver arguments for `spec`.
pub fn build_clang_args(spec: &CImportSpec) -> Vec<String> {
    let mut args = Vec::new();
    match spec.lang {
        ClangLang::C | ClangLang::Python => {
            args.push("-x".to_owned());
            args.push("c".to_owned());
            let std = spec.std.as_deref().unwrap_or("c11");
            args.push(format!("-std={std}"));
        }
        ClangLang::ObjC => {
            args.push("-x".to_owned());
            args.push("objective-c".to_owned());
            args.push("-fobjc-arc".to_owned());
            args.push("-fobjc-exceptions".to_owned());
            args.push("-fblocks".to_owned());
        }
        ClangLang::Cpp | ClangLang::Swift => {
            args.push("-x".to_owned());
            args.push("c++".to_owned());
            let std = spec.std.as_deref().unwrap_or("c++20");
            args.push(format!("-std={std}"));
        }
    }
    if matches!(spec.lang, ClangLang::Cpp | ClangLang::Swift)
        && let Some(sysroot) = detect_sysroot()
    {
        let cxx_inc = Path::new(sysroot).join("usr/include/c++/v1");
        if cxx_inc.exists() {
            args.push("-nostdinc++".to_owned());
            args.push("-isystem".to_owned());
            args.push(cxx_inc.to_string_lossy().into_owned());
        }
    }
    let resource_dir = env!("DARK_CLANG_RESOURCE_DIR");
    if !resource_dir.is_empty() && Path::new(resource_dir).exists() {
        args.push("-resource-dir".to_owned());
        args.push(resource_dir.to_owned());
    }
    if let Some(target) = &spec.target {
        args.push("-target".to_owned());
        args.push(target.clone());
    }
    // the SDK found here serves this machine, and another Apple architecture of it; another system brings its own
    let ours = spec.target.as_deref().is_none_or(|t| cfg!(target_os = "macos") && t.contains("apple-"));
    if ours && let Some(sysroot) = detect_sysroot() {
        args.push("-isysroot".to_owned());
        args.push(sysroot.to_owned());
    }
    for dir in &spec.include_dirs {
        args.push(format!("-I{dir}"));
    }
    for dir in default_search_dirs() {
        args.push(format!("-I{}", dir.display()));
    }
    // a `"local.h"` found from the working directory is found the same way by the helper compiled elsewhere
    if let Ok(here) = std::env::current_dir() {
        args.push("-iquote".to_owned());
        args.push(here.to_string_lossy().into_owned());
    }
    for def in &spec.defines {
        args.push(format!("-D{def}"));
    }
    args.push("-Wno-everything".to_owned());
    args
}

/// Runs the Clang C++ shim on `spec` and returns the parsed [`CUnit`].
pub fn extract_c_unit(spec: &CImportSpec) -> Result<CUnit, String> {
    let tu = build_virtual_tu(spec);
    let args = build_clang_args(spec);
    let filename = match spec.lang {
        ClangLang::C | ClangLang::Python => "dark_c_import.c",
        ClangLang::ObjC => "dark_objc_import.m",
        ClangLang::Cpp | ClangLang::Swift => "dark_cpp_import.cpp",
    };

    let c_filename = CString::new(filename).map_err(|_| "invalid filename")?;
    let c_args: Vec<CString> = args
        .iter()
        .map(|s| CString::new(s.as_str()).map_err(|_| format!("NUL in clang arg `{s}`")))
        .collect::<Result<_, _>>()?;
    let c_arg_ptrs: Vec<*const std::ffi::c_char> = c_args.iter().map(|s| s.as_ptr()).collect();

    // SAFETY: All pointers stay valid for the duration of `dark_clang_import`, and the returned
    // buffer is freed via `dark_clang_free_result` before returning.
    let res = unsafe {
        dark_clang_import(
            c_filename.as_ptr(),
            tu.as_ptr() as *const std::ffi::c_char,
            tu.len(),
            c_arg_ptrs.as_ptr(),
            c_arg_ptrs.len(),
        )
    };
    let ok = res.ok;
    let text = if res.data.is_null() {
        String::new()
    } else {
        // SAFETY: `res.data` is a valid NUL-terminated UTF-8 buffer of length `res.len`.
        let s = unsafe { CStr::from_ptr(res.data) }.to_string_lossy().into_owned();
        unsafe { dark_clang_free_result(res) };
        s
    };

    if ok == 0 {
        return Err(text);
    }
    serde_json::from_str::<CUnit>(&text).map_err(|e| format!("failed to decode clang AST JSON: {e}"))
}

/// `code` with its includes and macros expanded, as `spec` compiles it: what a cached compile of it depends on.
pub fn preprocess(spec: &CImportSpec, code: &str) -> Option<String> {
    use std::io::Write;
    let cpp = matches!(spec.lang, ClangLang::Cpp | ClangLang::Swift);
    let compiler = if cpp { env!("DARK_CLANGXX_BIN") } else { env!("DARK_CLANG_BIN") };
    let language = match spec.lang {
        ClangLang::Cpp | ClangLang::Swift => "c++",
        ClangLang::ObjC => "objective-c",
        ClangLang::C | ClangLang::Python => "c",
    };
    let mut args = build_clang_args(spec);
    while let Some(at) = args.iter().position(|a| a == "-x") {
        args.drain(at..at + 2);
    }
    let mut child = Command::new(compiler)
        .args(["-E", "-P", "-x", language])
        .args(args)
        .arg("-")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .ok()?;
    let mut input = child.stdin.take()?;
    let code = code.to_owned();
    // fed from another thread: the output can fill its pipe before the input is all read
    let feed = std::thread::spawn(move || input.write_all(code.as_bytes()));
    let output = child.wait_with_output().ok()?;
    feed.join().ok()?.ok()?;
    output.status.success().then(|| String::from_utf8_lossy(&output.stdout).into_owned())
}

/// Compiles `code` directly to an LLVM bitcode (`.bc`) file (`-emit-llvm -c -O2`) ready for
/// `LLVMLinkModules2` cross-language inlining in AOT/JIT and ORC VM loading.
pub fn emit_bitcode_in_process(
    spec: &CImportSpec,
    filename: &str,
    code: &str,
    out_bc_path: &Path,
) -> Result<(), String> {
    let compiler = match spec.lang {
        ClangLang::Cpp | ClangLang::Swift => env!("DARK_CLANGXX_BIN"),
        ClangLang::C | ClangLang::ObjC | ClangLang::Python => env!("DARK_CLANG_BIN"),
    };
    let ext = match spec.lang {
        ClangLang::Cpp | ClangLang::Swift => "cpp",
        ClangLang::ObjC => "m",
        ClangLang::C | ClangLang::Python => "c",
    };
    let tmp_src = out_bc_path.with_extension(ext);
    std::fs::write(&tmp_src, code)
        .map_err(|e| format!("failed to write temporary bitcode source `{}`: {e}", tmp_src.display()))?;

    let mut cmd = Command::new(compiler);
    cmd.arg("-emit-llvm").arg("-c").arg("-O2").arg("-fPIC");
    let clang_args = build_clang_args(spec);
    let mut i = 0;
    while i < clang_args.len() {
        if clang_args[i] == "-x" {
            i += 2;
            continue;
        }
        cmd.arg(&clang_args[i]);
        i += 1;
    }
    let _ = filename;
    cmd.arg(&tmp_src).arg("-o").arg(out_bc_path);

    let output = cmd
        .output()
        .map_err(|e| format!("failed to run `{compiler}` to emit LLVM bitcode: {e}"))?;
    let _ = std::fs::remove_file(&tmp_src);
    if !output.status.success() {
        let _ = std::fs::remove_file(out_bc_path);
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("`{compiler}` failed to emit LLVM bitcode:\n{stderr}"));
    }
    Ok(())
}

fn fnv1a_update(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= b as u64;
        *h = h.wrapping_mul(0x100000001b3);
    }
    *h ^= 0xff;
    *h = h.wrapping_mul(0x100000001b3);
}

fn fnv1a_str_slice(h: &mut u64, items: &[String]) {
    fnv1a_update(h, &(items.len() as u64).to_le_bytes());
    for s in items {
        fnv1a_update(h, s.as_bytes());
    }
}

fn fnv1a_opt_str(h: &mut u64, s: Option<&str>) {
    match s {
        Some(v) => {
            fnv1a_update(h, &[1]);
            fnv1a_update(h, v.as_bytes());
        }
        None => fnv1a_update(h, &[0]),
    }
}

fn c_import_disk_cache_path(spec: &CImportSpec) -> Option<PathBuf> {
    if std::env::var_os("DARK_NO_CACHE").is_some() || spec.lang == ClangLang::Swift {
        return None;
    }
    let mut h: u64 = 0xcbf29ce484222325;
    fnv1a_update(&mut h, b"dark-c-import-disk-v2");
    fnv1a_update(&mut h, env!("DARK_CLANG_RESOURCE_DIR").as_bytes());
    fnv1a_opt_str(&mut h, detect_sysroot());
    fnv1a_update(&mut h, &[spec.lang as u8]);
    fnv1a_str_slice(&mut h, &spec.headers);
    fnv1a_opt_str(&mut h, spec.inline_header.as_deref());
    fnv1a_str_slice(&mut h, &spec.include_dirs);
    fnv1a_str_slice(&mut h, &spec.defines);
    fnv1a_opt_str(&mut h, spec.library.as_deref());
    fnv1a_update(&mut h, &[spec.safe_all as u8, spec.nullable_ptrs as u8, spec.catch_exceptions as u8]);
    fnv1a_str_slice(&mut h, &spec.safe_fns);
    fnv1a_str_slice(&mut h, &spec.strip_prefixes);
    fnv1a_str_slice(&mut h, &spec.namespaces);
    fnv1a_str_slice(&mut h, &spec.instantiations);
    fnv1a_opt_str(&mut h, spec.std.as_deref());
    fnv1a_str_slice(&mut h, &spec.frameworks);
    fnv1a_str_slice(&mut h, &spec.objc_classes);
    fnv1a_opt_str(&mut h, spec.target.as_deref());

    // Hash size + mtime of any local headers resolved from include/default/cwd directories so edits invalidate.
    let mut search_dirs: Vec<PathBuf> = spec.include_dirs.iter().map(PathBuf::from).collect();
    search_dirs.extend(default_search_dirs());
    if let Ok(cwd) = std::env::current_dir() {
        search_dirs.push(cwd);
    }
    for header in &spec.headers {
        let trimmed = header.trim().trim_matches(|c| c == '"' || c == '<' || c == '>');
        let direct = Path::new(trimmed);
        let found = if direct.is_absolute() && direct.is_file() {
            Some(direct.to_path_buf())
        } else {
            search_dirs.iter().map(|d| d.join(trimmed)).find(|p| p.is_file())
        };
        if let Some(p) = found
            && let Ok(meta) = std::fs::metadata(&p)
        {
            fnv1a_update(&mut h, p.to_string_lossy().as_bytes());
            fnv1a_update(&mut h, &meta.len().to_le_bytes());
            if let Ok(mtime) = meta.modified()
                && let Ok(dur) = mtime.duration_since(std::time::UNIX_EPOCH)
            {
                fnv1a_update(&mut h, &dur.as_nanos().to_le_bytes());
            }
        }
    }

    let base = std::env::var_os("HOME")
        .map(|home| PathBuf::from(home).join(".dark").join("cache").join("c_import"))
        .filter(|dir| dir.is_dir() || std::fs::create_dir_all(dir).is_ok())
        .unwrap_or_else(|| std::env::temp_dir().join("dark_c_import_cache"));
    Some(base.join(format!("{h:016x}.dk")))
}

/// Verifies that any cached `.bc` bitcode sidecar paths embedded in an emitted Dark module still exist on disk.
fn cached_dark_module_artifacts_exist(src: &str) -> bool {
    // the two ways an emitted module names a library: `@link(…, lib = "…")` and `@library("…")`
    ["lib = \"", "@library(\""].into_iter().all(|opening| {
        src.split(opening).skip(1).all(|after| {
            let Some((lib, _)) = after.split_once('"') else { return true };
            let is_file = lib.ends_with(".bc") || lib.ends_with(".dylib") || lib.ends_with(".so");
            !is_file || Path::new(lib).is_file()
        })
    })
}

/// Imports a C/C++/ObjC/Swift/Python/Rust specification and emits a ready-to-compile Dark module.
pub fn import_c_to_dark(spec: &CImportSpec) -> Result<String, String> {
    // One import at a time (the clang shim is not re-entrant); successful results are memoized in-memory
    // and persisted to `~/.dark/cache/c_import/` so fresh CLI invocations skip re-parsing SDK headers.
    let cache = IMPORT_CACHE.get_or_init(Default::default);
    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(hit) = guard.get(spec) {
        return Ok(hit.clone());
    }
    let disk_path = c_import_disk_cache_path(spec);
    if let Some(ref p) = disk_path
        && let Ok(cached) = std::fs::read_to_string(p)
        && cached_dark_module_artifacts_exist(&cached)
    {
        guard.insert(spec.clone(), cached.clone());
        return Ok(cached);
    }
    let src = import_c_to_dark_uncached(spec)?;
    if let Some(ref p) = disk_path {
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let tmp = p.with_extension(format!("dk.tmp.{}", std::process::id()));
        if std::fs::write(&tmp, &src).is_ok() {
            let _ = std::fs::rename(&tmp, p);
        }
    }
    guard.insert(spec.clone(), src.clone());
    Ok(src)
}

type ImportCache = Mutex<std::collections::HashMap<CImportSpec, String>>;
static IMPORT_CACHE: OnceLock<ImportCache> = OnceLock::new();

/// Forgets memoized imports (call when a header changed on disk, e.g. on save in an editor).
pub fn clear_import_cache() {
    if let Some(c) = IMPORT_CACHE.get() {
        c.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
}

fn import_c_to_dark_uncached(spec: &CImportSpec) -> Result<String, String> {
    match spec.lang {
        ClangLang::Swift => {
            let cpp_spec = swift::prepare_swift_cpp_spec(spec)?;
            let unit = extract_c_unit(&cpp_spec)?;
            emit::emit_dark_module(&cpp_spec, &unit)
        }
        ClangLang::Python => python::emit_python_module(spec),
        _ => {
            let unit = extract_c_unit(spec)?;
            emit::emit_dark_module(spec, &unit)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cached_module_is_stale_once_a_library_it_names_is_gone() {
        let here = std::env::current_exe().unwrap().with_extension("bc");
        std::fs::write(&here, b"x").unwrap();
        for module in [
            format!("w :: @library(\"{}\")\n", here.display()),
            format!("@link(c, lib = \"{}\")\n", here.display()),
        ] {
            assert!(cached_dark_module_artifacts_exist(&module), "{module}");
        }
        std::fs::remove_file(&here).unwrap();
        for module in [
            format!("w :: @library(\"{}\")\n", here.display()),
            format!("@link(c, lib = \"{}\")\n", here.display()),
        ] {
            assert!(!cached_dark_module_artifacts_exist(&module), "{module}");
        }
        // a system library is found by the linker, not by path
        assert!(cached_dark_module_artifacts_exist("w :: @library(\"objc\")\n"));
    }

    #[test]
    fn extracts_custom_c_structs_unions_enums_macros_and_inline_fns() {
        let header = r#"
            #define MAGIC_NUM 42
            #define MASK_BITS (1 << 4)
            #define SQR(x) ((x) * (x))
            #define MAX(a, b) ((a) > (b) ? (a) : (b))

            typedef struct {
                int x;
                int y;
            } Point;

            typedef union {
                int i;
                float f;
            } Word;

            typedef enum {
                COLOR_RED = 0,
                COLOR_GREEN = 1,
                COLOR_BLUE = 2,
            } Color;

            typedef struct OpaqueHandle OpaqueHandle;

            void reset_point(Point *p);
            int add_ints(int a, int b);

            static inline int double_val(int x) {
                return x * 2;
            }
        "#;
        let spec = CImportSpec {
            inline_header: Some(header.to_owned()),
            ..Default::default()
        };
        let unit = extract_c_unit(&spec).expect("clang shim parses custom C header");
        assert!(unit.records.iter().any(|r| r.name == "Point" && r.size == 8 && r.align == 4));
        assert!(unit.records.iter().any(|r| r.name == "Word" && r.is_union && r.size == 4));
        assert!(unit.records.iter().any(|r| r.name == "OpaqueHandle" && !r.is_complete));
        assert!(unit.enums.iter().any(|e| e.name == "Color" && e.values.len() == 3));
        assert!(unit.functions.iter().any(|f| f.name == "reset_point" && matches!(f.ret, CType::Void)));
        assert!(unit.functions.iter().any(|f| f.name == "double_val" && f.is_inline && f.has_body));
        assert!(unit.macros.iter().any(|m| m.name == "MAGIC_NUM" && !m.is_fn));
        assert!(unit.macros.iter().any(|m| m.name == "MAX" && m.is_fn && m.params == ["a", "b"]));

        let dark = emit::emit_dark_module(&spec, &unit).expect("emit dark");
        assert!(dark.contains("Point :: struct"), "{dark}");
        assert!(dark.contains("Word :: union"), "{dark}");
        assert!(dark.contains("OpaqueHandle :: struct.opaque"), "{dark}");
        assert!(dark.contains("COLOR_BLUE :: 2"), "{dark}");
        assert!(dark.contains("@unsafe\n@import(__c_lib, name = \"reset_point\", cc = .c)\nreset_point :: fn(p: Ptr(Point))"), "{dark}");
        assert!(dark.contains("@unsafe\n@import(__c_inline_lib, name = \"__dark_c_inline_double_val\", cc = .c)\ndouble_val :: fn(x: i32) -> i32"), "{dark}");
        assert!(dark.contains("MAGIC_NUM :: 42"), "{dark}");
        assert!(dark.contains("MAX :: fn(a: Code, b: Code) -> Code = #tokens"), "{dark}");

        // Test `safe_fns`, `strip_prefixes`, and `nullable_ptrs` ergonomics
        let ergo_spec = CImportSpec {
            inline_header: Some(header.to_owned()),
            safe_fns: vec!["add_ints".to_owned()],
            strip_prefixes: vec!["COLOR_".to_owned()],
            nullable_ptrs: true,
            ..Default::default()
        };
        let ergo = emit::emit_dark_module(&ergo_spec, &unit).expect("emit ergo dark");
        assert!(ergo.contains("BLUE :: 2"), "{ergo}");
        assert!(ergo.contains("reset_point :: fn(p: Option(Ptr(Point)))"), "{ergo}");
        assert!(
            !ergo.contains("@unsafe\n@import(__c_lib, name = \"add_ints\""),
            "safe-listed fn must not be @unsafe:\n{ergo}"
        );
        assert!(
            ergo.contains("@unsafe\n@import(__c_lib, name = \"reset_point\""),
            "non-safe fn must stay @unsafe:\n{ergo}"
        );
    }

    #[test]
    fn imports_real_system_stdlib_and_math_headers() {
        let spec = CImportSpec {
            headers: vec!["stdlib.h".to_owned(), "math.h".to_owned()],
            ..Default::default()
        };
        let unit = extract_c_unit(&spec).expect("clang shim parses system stdlib.h + math.h");
        assert!(unit.functions.iter().any(|f| f.name == "abs"));
        assert!(unit.functions.iter().any(|f| f.name == "malloc"));
        assert!(unit.functions.iter().any(|f| f.name == "sqrt"));
        let dark = emit::emit_dark_module(&spec, &unit).expect("emit dark for stdlib+math");
        assert!(dark.contains("abs :: fn("), "{dark}");
        assert!(dark.contains("sqrt :: fn("), "{dark}");
    }

    #[test]
    fn extracts_cpp_classes_namespaces_overloads_and_templates() {
        let header = r#"
            namespace math {
                enum class Sign : int { Neg = -1, Pos = 1 };
                int add(int a, int b);
                double add(double a, double b);

                class Acc {
                    int total_;
                public:
                    explicit Acc(int init) : total_(init) {}
                    void add(int v) { total_ += v; }
                    int get() const { return total_; }
                };
            }

            template <typename T>
            struct Holder {
                T item;
                T read() const { return item; }
            };
        "#;
        let spec = CImportSpec {
            lang: ClangLang::Cpp,
            inline_header: Some(header.to_owned()),
            namespaces: vec!["math".to_owned()],
            instantiations: vec!["IntHolder = Holder<int>".to_owned()],
            safe_fns: vec!["add".to_owned()],
            ..Default::default()
        };
        let unit = extract_c_unit(&spec).expect("extract C++ unit");
        assert_eq!(unit.functions.iter().filter(|f| f.name == "math::add").count(), 2);
        assert!(unit.records.iter().any(|r| r.name == "math::Acc" && !r.has_public_fields_only));
        assert!(unit.records.iter().any(|r| r.name == "IntHolder" && r.has_public_fields_only));

        let dark = emit::emit_dark_module(&spec, &unit).expect("emit C++ dark");
        assert!(dark.contains("Sign_Pos :: 1i32"), "{dark}");
        assert!(dark.contains("extend Acc {"), "{dark}");
        assert!(dark.contains("new :: fn("), "{dark}");
        assert!(dark.contains("delete :: fn(inout self)"), "{dark}");
        assert!(dark.contains("IntHolder :: struct {"), "{dark}");
        assert!(dark.contains("add :: fn(a: i32, b: i32) -> i32"), "{dark}");
        assert!(dark.contains("add :: fn(a: f64, b: f64) -> f64"), "{dark}");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn extracts_objc_classes_protocols_and_foundation() {
        let spec = CImportSpec {
            lang: ClangLang::ObjC,
            headers: vec!["<Foundation/Foundation.h>".to_owned(), "<Metal/Metal.h>".to_owned()],
            frameworks: vec!["Foundation".to_owned(), "Metal".to_owned()],
            objc_classes: vec!["NSString".to_owned(), "MTLDevice".to_owned()],
            ..Default::default()
        };
        let unit = extract_c_unit(&spec).expect("extract ObjC unit");
        assert!(unit.objc_classes.iter().any(|c| c.name == "NSString"));
        assert!(unit.objc_protocols.iter().any(|p| p.name == "MTLDevice"));
        assert!(unit.functions.iter().any(|f| f.name == "MTLCreateSystemDefaultDevice"));

        let dark = emit::emit_dark_module(&spec, &unit).expect("emit ObjC dark");
        assert!(dark.contains("NSString :: struct {"), "{dark}");
        assert!(dark.contains("fromStr :: fn(s: str) -> NSString"), "{dark}");
        assert!(dark.contains("extend NSString: View(str)"), "{dark}");
        assert!(dark.contains("MTLDevice :: struct {"), "{dark}");
        assert!(dark.contains("MTLCreateSystemDefaultDevice :: fn("), "{dark}");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn extracts_swift_module_structs_classes_and_strings() {
        let swift_code = r#"
            public struct Point2D {
                public var x: Double
                public var y: Double
                public init(x: Double, y: Double) { self.x = x; self.y = y }
                public func lengthSq() -> Double { return x * x + y * y }
            }

            public class Counter {
                public var value: Int64
                public init(start: Int64) { self.value = start }
                public func add(_ delta: Int64) { self.value += delta }
                public func get() -> Int64 { return self.value }
            }

            public func addInts(_ a: Int64, _ b: Int64) -> Int64 { a + b }
            public func greet(_ name: String) -> String { "Hello " + name }
        "#;
        let spec = CImportSpec {
            lang: ClangLang::Swift,
            inline_header: Some(swift_code.to_owned()),
            swift_module: Some("SwiftUnitProbe".to_owned()),
            // the header is made by `swiftc`, which only a build runs
            build_foreign: true,
            ..Default::default()
        };
        let dark = import_c_to_dark(&spec).expect("import Swift module to Dark");
        assert!(dark.contains("Point2D :: struct {"), "{dark}");
        assert!(dark.contains("Counter :: struct {"), "{dark}");
        assert!(dark.contains("SwiftString :: swift_String"), "{dark}");
        assert!(dark.contains("fromStr :: fn(s: str) -> swift_String"), "{dark}");
        assert!(dark.contains("addInts :: fn("), "{dark}");
        assert!(dark.contains("greet :: fn("), "{dark}");
        assert!(dark.contains("@drop"), "{dark}");
    }

    #[test]
    fn another_target_is_passed_to_clang_without_this_machines_sdk() {
        let spec = CImportSpec { target: Some("x86_64-unknown-linux-gnu".into()), ..Default::default() };
        let args = build_clang_args(&spec);
        let at = args.iter().position(|a| a == "-target").expect("a target");
        assert_eq!(args[at + 1], "x86_64-unknown-linux-gnu");
        assert!(!args.iter().any(|a| a == "-isysroot"), "{args:?}");
        assert!(!build_clang_args(&CImportSpec::default()).iter().any(|a| a == "-target"));
    }
}
