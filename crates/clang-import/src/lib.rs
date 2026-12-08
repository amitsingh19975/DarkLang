//! Clang C++ API importer for Dark (`use @c(...)`, with future hooks for `@objc`, `@cpp`, `@swift`).
//!
//! Uses a thin C++ shim (`shim/clang_shim.cpp`) linked against `libclang-cpp` to extract exact
//! target-ABI layouts (`ASTRecordLayout`), link symbols (`AsmLabelAttr` / `MangleContext`),
//! declarations, and preprocessor macros, then emits idiomatic Dark bindings (plus an optional
//! cached shared library for `static inline` C helper functions).

pub mod emit;

use std::ffi::{CStr, CString};
use std::path::Path;
use std::process::Command;
use std::sync::OnceLock;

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
}

/// Specification for a `use @c(...)` import directive.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CImportSpec {
    pub lang: ClangLang,
    /// Header names to `#include` (e.g. `"stdlib.h"`, `"my_lib.h"`).
    pub headers: Vec<String>,
    /// Optional raw C header snippet pasted directly into the virtual translation unit.
    pub inline_header: Option<String>,
    /// Additional `-I` include search directories.
    pub include_dirs: Vec<String>,
    /// Additional `-D` preprocessor defines.
    pub defines: Vec<String>,
    /// Native library name or path for `@library(...)` (defaults to `"c"`).
    pub library: Option<String>,
    /// When `true`, imported C functions are emitted without `@unsafe` (default `false`: all C functions are `@unsafe`).
    pub safe_all: bool,
    /// Specific function names (original C name or stripped Dark name) audited as safe (emitted without `@unsafe`).
    pub safe_fns: Vec<String>,
    /// Identifier prefixes stripped from imported C names (e.g. `["geom_", "GEOM_"]`); C ABI link symbols stay intact.
    pub strip_prefixes: Vec<String>,
    /// When `true`, C pointers `T*` / `void*` map to nullable `Option(Ptr(T))` / `Option(Ptr(u8))` via the null-pointer niche.
    pub nullable_ptrs: bool,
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
        }
    }
}

/// Extracted C translation unit returned by the Clang C++ shim.
#[derive(Clone, Debug, Deserialize)]
pub struct CUnit {
    pub pointer_bits: u32,
    pub records: Vec<CRecord>,
    pub enums: Vec<CEnum>,
    pub typedefs: Vec<CTypedef>,
    pub functions: Vec<CFunction>,
    pub macros: Vec<CMacro>,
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
    },
    Float {
        bits: u32,
    },
    Ptr {
        #[serde(default)]
        is_const: bool,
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
}

fn default_true() -> bool {
    true
}

#[derive(Clone, Debug, Deserialize)]
pub struct CRecord {
    pub name: String,
    pub is_union: bool,
    #[serde(default = "default_true")]
    pub has_tag: bool,
    pub is_complete: bool,
    pub is_packed: bool,
    pub size: u64,
    pub align: u64,
    pub fields: Vec<CField>,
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
    #[serde(rename = "type")]
    pub ty: CType,
}

#[derive(Clone, Debug, Deserialize)]
pub struct CFunction {
    pub name: String,
    pub symbol: String,
    pub variadic: bool,
    pub is_inline: bool,
    pub is_static: bool,
    pub has_body: bool,
    #[serde(default)]
    pub in_system_header: bool,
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

/// Builds the virtual C translation unit source text for `spec`.
pub fn build_virtual_tu(spec: &CImportSpec) -> String {
    let mut tu = String::new();
    for h in &spec.headers {
        if h.starts_with('<') || h.starts_with('"') {
            tu.push_str("#include ");
            tu.push_str(h);
            tu.push('\n');
        } else if Path::new(h).is_absolute() || h.contains('/') {
            // Try quoted include first (falls back to system search paths if not relative).
            tu.push_str("#include \"");
            tu.push_str(h);
            tu.push_str("\"\n");
        } else {
            // Standard system header (`stdio.h`, `stdlib.h`, `math.h`) or `-I` header:
            // `#include "..."` searches `-I` first, then system include paths!
            tu.push_str("#include \"");
            tu.push_str(h);
            tu.push_str("\"\n");
        }
    }
    if let Some(inline) = &spec.inline_header {
        tu.push_str(inline);
        tu.push('\n');
    }
    tu
}

/// Builds Clang driver arguments for `spec`.
pub fn build_clang_args(spec: &CImportSpec) -> Vec<String> {
    let mut args = Vec::new();
    match spec.lang {
        ClangLang::C => {
            args.push("-x".to_owned());
            args.push("c".to_owned());
            args.push("-std=c11".to_owned());
        }
        ClangLang::ObjC => {
            args.push("-x".to_owned());
            args.push("objective-c".to_owned());
        }
        ClangLang::Cpp => {
            args.push("-x".to_owned());
            args.push("c++".to_owned());
            args.push("-std=c++20".to_owned());
        }
    }
    let resource_dir = env!("DARK_CLANG_RESOURCE_DIR");
    if !resource_dir.is_empty() && Path::new(resource_dir).exists() {
        args.push("-resource-dir".to_owned());
        args.push(resource_dir.to_owned());
    }
    if let Some(sysroot) = detect_sysroot() {
        args.push("-isysroot".to_owned());
        args.push(sysroot.to_owned());
    }
    for dir in &spec.include_dirs {
        args.push(format!("-I{dir}"));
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
        ClangLang::C => "dark_c_import.c",
        ClangLang::ObjC => "dark_objc_import.m",
        ClangLang::Cpp => "dark_cpp_import.cpp",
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

/// Imports a C header specification via Clang and emits a ready-to-compile Dark module source string.
pub fn import_c_to_dark(spec: &CImportSpec) -> Result<String, String> {
    let unit = extract_c_unit(spec)?;
    emit::emit_dark_module(spec, &unit)
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert!(dark.contains("@unsafe\n@extern(__c_lib, name = \"reset_point\", cc = .c)\nreset_point :: fn(p: Ptr(Point))"), "{dark}");
        assert!(dark.contains("@unsafe\n@extern(__c_inline_lib, name = \"__dark_c_inline_double_val\", cc = .c)\ndouble_val :: fn(x: i32) -> i32"), "{dark}");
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
            !ergo.contains("@unsafe\n@extern(__c_lib, name = \"add_ints\""),
            "safe-listed fn must not be @unsafe:\n{ergo}"
        );
        assert!(
            ergo.contains("@unsafe\n@extern(__c_lib, name = \"reset_point\""),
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
}
