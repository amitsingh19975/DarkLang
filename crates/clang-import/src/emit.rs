//! Translates an extracted [`CUnit`] into clean, idiomatic Dark source bindings
//! (`@repr(c)` structs, unions, enums, typedefs, `@extern` functions, `static inline` wrappers,
//! object-like constants, and function-like `Code` macros built with `#tokens { ... }.toCode()`).

use std::collections::{HashMap, HashSet};
use std::collections::hash_map::DefaultHasher;
use std::fmt::Write;
use std::hash::{Hash, Hasher};
use std::path::PathBuf;

use crate::{
    CEnum, CFunction, CImportSpec, CMacro, CMacroToken, CRecord, CType, CUnit,
    build_virtual_tu, emit_bitcode_in_process,
};

fn is_dark_keyword(s: &str) -> bool {
    matches!(
        s,
        "fn" | "struct"
            | "enum"
            | "union"
            | "trait"
            | "extend"
            | "rewrite"
            | "if"
            | "else"
            | "use"
            | "in"
            | "inout"
            | "out"
            | "move"
            | "return"
            | "break"
            | "continue"
            | "defer"
            | "unsafe"
            | "where"
            | "is"
            | "within"
            | "from"
            | "some"
            | "using"
            | "while"
            | "for"
            | "match"
            | "true"
            | "false"
            | "self"
            | "Self"
            | "type"
            | "bool"
            | "char"
            | "str"
            | "usize"
            | "isize"
            | "i8"
            | "i16"
            | "i32"
            | "i64"
            | "i128"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "u128"
            | "f16"
            | "f32"
            | "f64"
            | "f128"
            | "Ptr"
            | "Option"
            | "Slice"
            | "Result"
            | "FixedArray"
            | "Code"
            | "Token"
            | "TokenStream"
            | "TokenTree"
    )
}

pub(crate) fn is_valid_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first == '_' || first.is_ascii_alphabetic())
        && chars.all(|c| c == '_' || c.is_ascii_alphanumeric())
}

pub(crate) fn sanitize_ident(name: &str) -> String {
    if is_dark_keyword(name) {
        format!("{name}_")
    } else {
        name.to_owned()
    }
}

pub(crate) fn strip_and_sanitize(name: &str, prefixes: &[String]) -> String {
    for p in prefixes {
        if !p.is_empty()
            && let Some(rest) = name.strip_prefix(p.as_str())
            && is_valid_ident(rest)
            && !rest.starts_with('_')
        {
            return sanitize_ident(rest);
        }
    }
    sanitize_ident(name)
}

pub(crate) fn int_type_name(bits: u32, signed: bool) -> Option<&'static str> {
    match (signed, bits) {
        (true, 8) => Some("i8"),
        (false, 8) => Some("u8"),
        (true, 16) => Some("i16"),
        (false, 16) => Some("u16"),
        (true, 32) => Some("i32"),
        (false, 32) => Some("u32"),
        (true, 64) => Some("i64"),
        (false, 64) => Some("u64"),
        (true, 128) => Some("i128"),
        (false, 128) => Some("u128"),
        _ => None,
    }
}

pub(crate) fn float_type_name(bits: u32) -> Option<&'static str> {
    match bits {
        16 => Some("f16"),
        32 => Some("f32"),
        64 => Some("f64"),
        128 => Some("f128"),
        _ => None,
    }
}

/// Formats a [`CType`] into Dark type syntax. Returns `None` if the type cannot be cleanly
/// represented in a Dark value/parameter position (e.g. unsized or exotic target-specific types).
///
/// `allow_fn_ptr` is `true` only for direct non-nullable C function parameters (where Dark lowers
/// `fn(...)` to a thin C function pointer). In structs, unions, typedefs, and nullable-pointer mode,
/// C function pointers map to `Ptr(u8)` / `Option(Ptr(u8))` so `@repr(c)` layouts stay exact 8-byte
/// pointers and optional C callbacks accept `.none` / `null`.
fn format_dark_type(
    ty: &CType,
    record_names: &HashMap<String, String>,
    enum_names: &HashMap<String, String>,
    nullable_ptrs: bool,
    allow_void: bool,
    allow_fn_ptr: bool,
) -> Option<String> {
    let wrap_ptr = |inner: String| -> String {
        if nullable_ptrs {
            format!("Option(Ptr({inner}))")
        } else {
            format!("Ptr({inner})")
        }
    };
    match ty {
        CType::Void => {
            if allow_void {
                Some("()".to_owned())
            } else {
                None
            }
        }
        CType::Bool => Some("bool".to_owned()),
        CType::Int { bits, signed, .. } => int_type_name(*bits, *signed).map(str::to_owned),
        CType::Float { bits } => float_type_name(*bits).map(str::to_owned),
        CType::OpaquePtr { .. } => Some(wrap_ptr("u8".to_owned())),
        CType::Ptr { pointee, .. } | CType::Ref { pointee, .. } => match pointee.as_ref() {
            CType::Void => Some(wrap_ptr("u8".to_owned())),
            CType::Record { name, .. } => {
                if let Some(dname) = record_names.get(name) {
                    Some(wrap_ptr(dname.clone()))
                } else {
                    Some(wrap_ptr("u8".to_owned()))
                }
            }
            _ => match format_dark_type(pointee, record_names, enum_names, nullable_ptrs, false, false) {
                Some(inner) => Some(wrap_ptr(inner)),
                None => Some(wrap_ptr("u8".to_owned())),
            },
        },
        CType::Array { len, elem } => {
            if *len == 0 {
                return None;
            }
            let inner = format_dark_type(elem, record_names, enum_names, nullable_ptrs, false, false)?;
            Some(format!("FixedArray({inner}, {len})"))
        }
        CType::FnPtr { variadic, ret, params } => {
            if *variadic || !allow_fn_ptr || nullable_ptrs {
                return Some(wrap_ptr("u8".to_owned()));
            }
            let mut ps = Vec::with_capacity(params.len());
            for p in params {
                ps.push(format_dark_type(p, record_names, enum_names, nullable_ptrs, false, false)?);
            }
            let ret_s = format_dark_type(ret, record_names, enum_names, nullable_ptrs, true, false)?;
            if ret_s == "()" {
                Some(format!("fn({})", ps.join(", ")))
            } else {
                Some(format!("fn({}) -> {ret_s}", ps.join(", ")))
            }
        }
        CType::Record { name, .. } => record_names.get(name).cloned(),
        CType::Enum { name, bits, signed } => {
            if let Some(dname) = enum_names.get(name) {
                Some(dname.clone())
            } else {
                int_type_name(*bits, *signed).map(str::to_owned)
            }
        }
        CType::OpaqueSized { size, .. } => {
            if *size == 0 {
                None
            } else {
                Some(format!("FixedArray(u8, {size})"))
            }
        }
        CType::ObjCObject { .. } | CType::ObjCId | CType::ObjCClass | CType::ObjCSel | CType::ObjCBlock { .. } => {
            Some(wrap_ptr("Ptr(u8)".to_owned()))
        }
    }
}

/// Checks whether a `CType` is representable in a C wrapper function signature for `static inline` forwarding.
fn format_c_type(
    ty: &CType,
    typedef_names: &HashSet<&str>,
    record_has_tag: &HashMap<&str, bool>,
) -> Option<String> {
    match ty {
        CType::Void => Some("void".to_owned()),
        CType::Bool => Some("_Bool".to_owned()),
        CType::Int { bits, signed, is_char, .. } => {
            if *is_char && *bits == 8 {
                return Some("char".to_owned());
            }
            match (*signed, *bits) {
                (true, 8) => Some("signed char".to_owned()),
                (false, 8) => Some("unsigned char".to_owned()),
                (true, 16) => Some("short".to_owned()),
                (false, 16) => Some("unsigned short".to_owned()),
                (true, 32) => Some("int".to_owned()),
                (false, 32) => Some("unsigned int".to_owned()),
                (true, 64) => Some("long long".to_owned()),
                (false, 64) => Some("unsigned long long".to_owned()),
                _ => None,
            }
        }
        CType::Float { bits } => match *bits {
            32 => Some("float".to_owned()),
            64 => Some("double".to_owned()),
            _ => None,
        },
        CType::OpaquePtr { is_const } => Some(if *is_const { "const void *" } else { "void *" }.to_owned()),
        CType::Ptr { is_const, pointee } => {
            let inner = format_c_type(pointee, typedef_names, record_has_tag)?;
            if *is_const {
                Some(format!("const {inner} *"))
            } else {
                Some(format!("{inner} *"))
            }
        }
        CType::Record { name, is_union } => {
            if name.starts_with("__anon_") || !is_valid_ident(name) {
                return None;
            }
            let has_tag = record_has_tag.get(name.as_str()).copied().unwrap_or(true);
            if !has_tag || typedef_names.contains(name.as_str()) {
                Some(name.clone())
            } else if *is_union {
                Some(format!("union {name}"))
            } else {
                Some(format!("struct {name}"))
            }
        }
        CType::Enum { bits, signed, .. } => format_c_type(
            &CType::Int { bits: *bits, signed: *signed, is_char: false, is_long: false },
            typedef_names,
            record_has_tag,
        ),
        _ => None,
    }
}

/// Compiles non-system `static inline` C helper functions into a cached shared library (`.dylib`/`.so`)
/// so Dark code can call header-only `static inline` functions seamlessly on both the DIL VM and native builds.
fn compile_inline_wrappers(
    spec: &CImportSpec,
    unit: &CUnit,
    inline_fns: &[&CFunction],
) -> Option<(String, HashMap<String, String>)> {
    if inline_fns.is_empty() {
        return None;
    }
    let typedef_names: HashSet<&str> = unit.typedefs.iter().map(|td| td.name.as_str()).collect();
    let record_has_tag: HashMap<&str, bool> = unit
        .records
        .iter()
        .map(|r| (r.name.as_str(), r.has_tag))
        .collect();

    let mut wrapper_src = build_virtual_tu(spec);
    wrapper_src.push_str("\n/* Dark auto-generated non-static inline wrappers */\n");

    let mut emitted_syms: HashMap<String, String> = HashMap::new();
    for f in inline_fns {
        let Some(ret_c) = format_c_type(&f.ret, &typedef_names, &record_has_tag) else {
            continue;
        };
        let mut param_decls = Vec::with_capacity(f.params.len());
        let mut call_args = Vec::with_capacity(f.params.len());
        let mut ok = true;
        for (idx, p) in f.params.iter().enumerate() {
            // a function pointer's name goes inside its declarator, so it gets a typedef of its own
            let pt_c = if let CType::FnPtr { variadic: false, ret, params } = &p.ty {
                let part = |t: &CType| format_c_type(t, &typedef_names, &record_has_tag);
                part(ret).zip(params.iter().map(part).collect::<Option<Vec<_>>>()).map(|(ret, params)| {
                    let name = format!("__dark_fp_{}_{idx}", f.name);
                    let params = if params.is_empty() { "void".to_owned() } else { params.join(", ") };
                    let _ = writeln!(wrapper_src, "typedef {ret} (*{name})({params});");
                    name
                })
            } else {
                format_c_type(&p.ty, &typedef_names, &record_has_tag)
            };
            let Some(pt_c) = pt_c else {
                ok = false;
                break;
            };
            let aname = format!("__p{idx}");
            param_decls.push(format!("{pt_c} {aname}"));
            call_args.push(aname);
        }
        if !ok {
            continue;
        }
        let sym = format!("__dark_c_inline_{}", f.name);
        let params_str = if param_decls.is_empty() {
            "void".to_owned()
        } else {
            param_decls.join(", ")
        };
        if matches!(f.ret, CType::Void) {
            let _ = writeln!(
                wrapper_src,
                "__attribute__((visibility(\"default\"))) void {sym}({params_str}) {{ {}({}); }}",
                f.name,
                call_args.join(", ")
            );
        } else {
            let _ = writeln!(
                wrapper_src,
                "__attribute__((visibility(\"default\"))) {ret_c} {sym}({params_str}) {{ return {}({}); }}",
                f.name,
                call_args.join(", ")
            );
        }
        emitted_syms.insert(f.name.clone(), sym);
    }
    if emitted_syms.is_empty() {
        return None;
    }

    let mut hasher = DefaultHasher::new();
    // keyed by what is compiled: an edited header, another target or flag each give another file
    crate::preprocess(spec, &wrapper_src)?.hash(&mut hasher);
    crate::build_clang_args(spec).hash(&mut hasher);
    let hash = hasher.finish();

    let cache_dir: PathBuf = std::env::temp_dir().join("dark_c_inline_bc_cache");
    let _ = std::fs::create_dir_all(&cache_dir);
    let bc_path = cache_dir.join(format!("dark_c_inline_{hash:016x}.bc"));
    if !bc_path.exists()
        && emit_bitcode_in_process(spec, "dark_c_inline.c", &wrapper_src, &bc_path).is_err()
    {
        return None;
    }
    Some((bc_path.to_string_lossy().into_owned(), emitted_syms))
}

/// Emits a complete, self-contained Dark module from `unit`.
pub fn emit_dark_module(spec: &CImportSpec, unit: &CUnit) -> Result<String, String> {
    if spec.lang == crate::ClangLang::Cpp {
        return crate::cpp_emit::emit_cpp_module(spec, unit);
    }
    if spec.lang == crate::ClangLang::ObjC {
        return crate::objc_emit::emit_objc_module(spec, unit);
    }
    let mut out = String::with_capacity(4096);
    out.push_str("// Auto-generated C bindings from Clang AST (`use @c(...)`)\n");
    out.push_str("use std.core.base\n");
    out.push_str("use std.core.option.{ Option }\n");
    out.push_str("use std.core.ptr.{ Ptr }\n");
    out.push_str("use std.core.slice.{ Slice }\n");
    out.push_str("use std.core.str.{ str }\n");
    out.push_str("use std.core.array.{ FixedArray }\n");
    out.push_str("use std.core.syntax.{ Code, TokenStream }\n\n");

    let lib_name = spec.library.as_deref().unwrap_or("c");
    let _ = writeln!(out, "__c_lib :: @library(\"{}\")", escape_dark_str(lib_name));

    // Track declared top-level Dark names so system headers never emit duplicates.
    let mut declared: HashSet<String> = HashSet::new();
    declared.insert("__c_lib".to_owned());
    declared.insert("__c_inline_lib".to_owned());

    // Pre-register record and enum Dark names (after optional prefix stripping) so mutually
    // referencing pointers (`Node* next`) resolve cleanly.
    let mut record_names: HashMap<String, String> = HashMap::new();
    let mut reserved_type_names: HashSet<String> = HashSet::new();
    for r in &unit.records {
        if is_valid_ident(&r.name) {
            let candidate = strip_and_sanitize(&r.name, &spec.strip_prefixes);
            let dname = if reserved_type_names.insert(candidate.clone()) {
                candidate
            } else {
                let fallback = sanitize_ident(&r.name);
                reserved_type_names.insert(fallback.clone());
                fallback
            };
            record_names.insert(r.name.clone(), dname);
        }
    }
    let mut enum_names: HashMap<String, String> = HashMap::new();
    for e in &unit.enums {
        if is_valid_ident(&e.name)
            && !e.name.starts_with("__anon_")
            && int_type_name(e.bits, e.signed).is_some()
        {
            let candidate = strip_and_sanitize(&e.name, &spec.strip_prefixes);
            let dname = if reserved_type_names.insert(candidate.clone()) {
                candidate
            } else {
                let fallback = sanitize_ident(&e.name);
                reserved_type_names.insert(fallback.clone());
                fallback
            };
            enum_names.insert(e.name.clone(), dname);
        }
    }

    // 1. Enums (underlying integer type alias + unscoped C enumerator constants)
    for e in &unit.enums {
        emit_enum(&mut out, e, &enum_names, &spec.strip_prefixes, &mut declared);
    }

    // 2. Records (structs & unions)
    for r in &unit.records {
        emit_record(
            &mut out,
            r,
            &record_names,
            &enum_names,
            spec.nullable_ptrs,
            &mut declared,
        );
    }

    // 3. Typedefs
    for td in &unit.typedefs {
        if !is_valid_ident(&td.name) {
            continue;
        }
        let candidate = strip_and_sanitize(&td.name, &spec.strip_prefixes);
        let dname = if declared.contains(&candidate) {
            sanitize_ident(&td.name)
        } else {
            candidate
        };
        if declared.contains(&dname) {
            continue;
        }
        if let Some(target) = format_dark_type(&td.ty, &record_names, &enum_names, spec.nullable_ptrs, false, false)
            && target != dname
        {
            let _ = writeln!(out, "{dname} :: {target}");
            declared.insert(dname);
        }
    }

    // 4. Compile user (non-system) `static inline` functions into a cached helper dylib
    let inline_candidates: Vec<&CFunction> = unit
        .functions
        .iter()
        .filter(|f| {
            f.is_inline
                && f.has_body
                && !f.in_system_header
                && !f.variadic
                && !f.name.starts_with('_')
                && is_valid_ident(&f.name)
        })
        .collect();
    let inline_lib = compile_inline_wrappers(spec, unit, &inline_candidates);
    if let Some((ref path, _)) = inline_lib {
        let _ = writeln!(out, "__c_inline_lib :: @library(\"{}\")", escape_dark_str(path));
    }

    // 5. Functions (`@unsafe` by default unless opted into `safe = true` or `safe = ["..."]`)
    for f in &unit.functions {
        if f.variadic || !is_valid_ident(&f.name) {
            continue;
        }
        let candidate = strip_and_sanitize(&f.name, &spec.strip_prefixes);
        let dname = if declared.contains(&candidate) {
            sanitize_ident(&f.name)
        } else {
            candidate
        };
        if declared.contains(&dname) {
            continue;
        }
        let (lib_ident, link_sym) = if f.is_inline && f.has_body {
            match inline_lib.as_ref().and_then(|(_, syms)| syms.get(&f.name)) {
                Some(sym) => ("__c_inline_lib", sym.as_str()),
                None => {
                    // `static inline` that couldn't be wrapped: skip cleanly
                    if f.is_static {
                        continue;
                    }
                    ("__c_lib", f.symbol.as_str())
                }
            }
        } else {
            ("__c_lib", f.symbol.as_str())
        };

        let Some(ret_s) = format_dark_type(&f.ret, &record_names, &enum_names, spec.nullable_ptrs, true, false) else {
            continue;
        };
        let mut params_out = Vec::with_capacity(f.params.len());
        let mut used_param_names: HashSet<String> = HashSet::new();
        let mut params_ok = true;
        for (idx, p) in f.params.iter().enumerate() {
            let Some(pt_s) = format_dark_type(&p.ty, &record_names, &enum_names, spec.nullable_ptrs, false, true) else {
                params_ok = false;
                break;
            };
            let trimmed = p.name.trim_start_matches('_');
            let mut pname = if !trimmed.is_empty() && is_valid_ident(trimmed) {
                sanitize_ident(trimmed)
            } else {
                format!("arg{idx}")
            };
            while !used_param_names.insert(pname.clone()) {
                pname.push('_');
            }
            params_out.push(format!("{pname}: {pt_s}"));
        }
        if !params_ok {
            continue;
        }

        let is_safe = spec.safe_all
            || spec
                .safe_fns
                .iter()
                .any(|s| s == &f.name || s == &dname);
        if !is_safe {
            out.push_str("@unsafe\n");
        }
        let _ = writeln!(
            out,
            "@extern({lib_ident}, name = \"{}\", cc = .c)",
            escape_dark_str(link_sym)
        );
        if ret_s == "()" {
            let _ = writeln!(out, "{dname} :: fn({})", params_out.join(", "));
        } else {
            let _ = writeln!(out, "{dname} :: fn({}) -> {ret_s}", params_out.join(", "));
        }
        declared.insert(dname);
    }

    // 6. Macros (`#define` constants and function-like `Code` macros via `#tokens { ... }.toCode()`)
    for m in &unit.macros {
        if !is_valid_ident(&m.name) || m.name.starts_with('_') {
            continue;
        }
        let candidate = strip_and_sanitize(&m.name, &spec.strip_prefixes);
        let dname = if declared.contains(&candidate) {
            sanitize_ident(&m.name)
        } else {
            candidate
        };
        if declared.contains(&dname) {
            continue;
        }
        if !m.is_fn {
            if let Some(expr) = translate_object_macro(&m.tokens) {
                let _ = writeln!(out, "{dname} :: {expr}");
                declared.insert(dname);
            }
        } else if let Some(fn_decl) = translate_function_macro(&dname, m) {
            out.push_str(&fn_decl);
            out.push('\n');
            declared.insert(dname);
        }
    }

    // 7. Ergonomic C interop helpers (only emitted when they do not collide with any C declaration).
    if declared.insert("null".to_owned()) {
        out.push_str("@inline\nnull :: fn($T: type) -> Option(Ptr(T)) = .none\n");
    }
    if declared.insert("cstr".to_owned()) {
        out.push_str("@inline\n@unsafe\ncstr :: fn(s: str) -> Ptr(i8) = s.asBytes().asPtr().cast(i8)\n");
    }
    if declared.insert("fromCStr".to_owned()) {
        out.push_str(
            "@unsafe\nfromCStr :: fn(p: Ptr(i8)) -> str {\n    n := 0usize\n    while p.add(n).read() != 0 {\n        n = n +% 1\n    }\n    return str.fromBytesUnchecked(Slice(u8).fromRaw(p.cast(u8), n))\n}\n",
        );
    }

    Ok(out)
}

fn emit_enum(
    out: &mut String,
    e: &CEnum,
    enum_names: &HashMap<String, String>,
    strip_prefixes: &[String],
    declared: &mut HashSet<String>,
) {
    let Some(ity) = int_type_name(e.bits, e.signed) else {
        return;
    };
    if let Some(dname) = enum_names.get(&e.name)
        && declared.insert(dname.clone())
    {
        let _ = writeln!(out, "{dname} :: {ity}");
    }
    for v in &e.values {
        if !is_valid_ident(&v.name) {
            continue;
        }
        let candidate = strip_and_sanitize(&v.name, strip_prefixes);
        let vname = if declared.contains(&candidate) {
            sanitize_ident(&v.name)
        } else {
            candidate
        };
        if declared.insert(vname.clone()) {
            let _ = writeln!(out, "{vname} :: {}{ity}", v.value);
        }
    }
}

fn emit_record(
    out: &mut String,
    r: &CRecord,
    record_names: &HashMap<String, String>,
    enum_names: &HashMap<String, String>,
    nullable_ptrs: bool,
    declared: &mut HashSet<String>,
) {
    let Some(dname) = record_names.get(&r.name) else {
        return;
    };
    if !declared.insert(dname.clone()) {
        return;
    }
    if !r.is_complete {
        let _ = writeln!(out, "{dname} :: struct.opaque");
        return;
    }
    if r.is_union {
        let mut fields_out = Vec::new();
        let mut seen_fields = HashSet::new();
        for (idx, f) in r.fields.iter().enumerate() {
            if f.is_bitfield {
                continue;
            }
            let Some(ft) = format_dark_type(&f.ty, record_names, enum_names, nullable_ptrs, false, false) else {
                continue;
            };
            let mut fname = if is_valid_ident(&f.name) {
                let stripped = f.name.trim_start_matches('_');
                if !stripped.is_empty() && is_valid_ident(stripped) {
                    sanitize_ident(stripped)
                } else {
                    format!("field{idx}")
                }
            } else {
                format!("field{idx}")
            };
            while !seen_fields.insert(fname.clone()) {
                fname.push('_');
            }
            fields_out.push(format!("    {fname}: {ft},"));
        }
        if fields_out.is_empty() {
            if r.size > 0 {
                let _ = writeln!(out, "@repr(c)\n{dname} :: struct {{ raw: FixedArray(u8, {}) }}", r.size);
            } else {
                let _ = writeln!(out, "{dname} :: struct.opaque");
            }
        } else {
            let _ = writeln!(out, "{dname} :: union {{");
            for line in fields_out {
                let _ = writeln!(out, "{line}");
            }
            out.push_str("}\n");
        }
        return;
    }

    // Struct: check if any field is a bitfield or cannot be cleanly formatted.
    let has_bitfield = r.fields.iter().any(|f| f.is_bitfield);
    let mut fields_out = Vec::new();
    let mut seen_fields = HashSet::new();
    let mut all_ok = !has_bitfield;
    if all_ok {
        for (idx, f) in r.fields.iter().enumerate() {
            let Some(ft) = format_dark_type(&f.ty, record_names, enum_names, nullable_ptrs, false, false) else {
                all_ok = false;
                break;
            };
            let mut fname = if is_valid_ident(&f.name) {
                let stripped = f.name.trim_start_matches('_');
                if !stripped.is_empty() && is_valid_ident(stripped) {
                    sanitize_ident(stripped)
                } else {
                    format!("field{idx}")
                }
            } else {
                format!("field{idx}")
            };
            while !seen_fields.insert(fname.clone()) {
                fname.push('_');
            }
            fields_out.push(format!("    {fname}: {ft},"));
        }
    }

    if !all_ok {
        if r.size > 0 {
            let _ = writeln!(out, "@repr(c)\n{dname} :: struct {{ __raw: FixedArray(u8, {}) }}", r.size);
        } else {
            let _ = writeln!(out, "{dname} :: struct.opaque");
        }
        return;
    }

    if r.is_packed {
        out.push_str("@repr(packed)\n");
    } else {
        out.push_str("@repr(c)\n");
    }
    if fields_out.is_empty() {
        let _ = writeln!(out, "{dname} :: struct {{ }}");
    } else {
        let _ = writeln!(out, "{dname} :: struct {{");
        for line in fields_out {
            let _ = writeln!(out, "{line}");
        }
        out.push_str("}\n");
    }
}

/// Cleans a C numeric literal (`42U`, `0xFFUL`, `100LL`, `3.14f`) into Dark numeric syntax.
fn clean_c_number(raw: &str) -> Option<String> {
    if raw.is_empty() {
        return None;
    }
    // Hex float (`0x1.fp3`) — skip for now
    if (raw.starts_with("0x") || raw.starts_with("0X")) && (raw.contains('p') || raw.contains('P')) {
        return None;
    }
    let is_float = raw.contains('.') || (!raw.starts_with("0x") && !raw.starts_with("0X") && (raw.contains('e') || raw.contains('E')));
    if is_float {
        let trimmed = raw.trim_end_matches(|c: char| matches!(c, 'f' | 'F' | 'l' | 'L'));
        if trimmed.is_empty() || trimmed.starts_with('.') || trimmed.ends_with('.') {
            return None;
        }
        if trimmed.parse::<f64>().is_err() {
            return None;
        }
        // Dark's lexer expects `1.5e16` / `1.5e-16` (no `+` after `e`/`E`).
        let normalized = trimmed.replace("e+", "e").replace("E+", "e");
        if raw.ends_with('f') || raw.ends_with('F') {
            return Some(format!("{normalized}f32"));
        }
        return Some(normalized);
    }
    // Integer: strip U/L/LL/UL/ULL suffixes
    let trimmed = raw.trim_end_matches(|c: char| matches!(c, 'u' | 'U' | 'l' | 'L'));
    if trimmed.is_empty() {
        return None;
    }
    // Leading-zero octal (`0755`) -> convert to decimal or `0o...`
    if trimmed.len() > 1
        && trimmed.starts_with('0')
        && !trimmed.starts_with("0x")
        && !trimmed.starts_with("0X")
        && !trimmed.starts_with("0b")
        && !trimmed.starts_with("0B")
    {
        let oct = &trimmed[1..];
        if oct.chars().all(|c| ('0'..='7').contains(&c)) {
            return Some(format!("0o{oct}"));
        }
        return None;
    }
    Some(trimmed.to_owned())
}

/// Translates simple object-like C `#define` macros (numbers, strings, chars, and pure constant expressions)
/// into Dark constants. Returns `None` for complex/non-constant C macros.
pub(crate) fn translate_object_macro(tokens: &[CMacroToken]) -> Option<String> {
    if tokens.is_empty() {
        return None;
    }
    // Single string literal
    if tokens.len() == 1 && tokens[0].kind == "string" {
        let t = &tokens[0].text;
        if t.starts_with('"') && t.ends_with('"') {
            return Some(t.clone());
        }
        return None;
    }
    // Single char literal
    if tokens.len() == 1 && tokens[0].kind == "char" {
        let t = &tokens[0].text;
        if t.starts_with('\'') && t.ends_with('\'') {
            return Some(t.clone());
        }
        return None;
    }
    // Pure numeric / bitwise / arithmetic constant expression (no identifiers, casts, or statements)
    let mut out = String::new();
    let mut paren_depth: i32 = 0;
    for tok in tokens {
        match tok.kind.as_str() {
            "number" => {
                let n = clean_c_number(&tok.text)?;
                if !out.is_empty() {
                    out.push(' ');
                }
                out.push_str(&n);
            }
            "punct" => match tok.text.as_str() {
                "(" => {
                    paren_depth += 1;
                    out.push('(');
                }
                ")" => {
                    paren_depth -= 1;
                    if paren_depth < 0 {
                        return None;
                    }
                    out.push(')');
                }
                "+" | "-" | "*" | "/" | "%" | "<<" | ">>" | "&" | "|" | "^" | "~" => {
                    if !out.is_empty() && !out.ends_with('(') {
                        out.push(' ');
                    }
                    out.push_str(&tok.text);
                }
                _ => return None,
            },
            _ => return None,
        }
    }
    if paren_depth != 0 || out.trim().is_empty() {
        return None;
    }
    Some(out)
}

/// Translates a function-like C macro (`#define SQR(x) ((x) * (x))`, `#define MAX(a, b) ((a) > (b) ? (a) : (b))`)
/// into a Dark `Code` macro using `#tokens { ... #insert(...) ... }.toCode()`.
pub(crate) fn translate_function_macro(dname: &str, m: &CMacro) -> Option<String> {
    if m.params.is_empty() || m.tokens.is_empty() {
        return None;
    }
    let mut param_map: HashMap<&str, String> = HashMap::new();
    let mut sig_params = Vec::with_capacity(m.params.len());
    for p in &m.params {
        if !is_valid_ident(p) {
            return None;
        }
        let dp = sanitize_ident(p);
        sig_params.push(format!("{dp}: Code"));
        param_map.insert(p.as_str(), dp);
    }

    // Reject macros with `#`, `##`, `;`, `{`, `}`, `do`, `while`, `sizeof`, `typeof`, etc.
    for tok in &m.tokens {
        if matches!(
            tok.text.as_str(),
            "#" | "##" | ";" | "{" | "}" | "do" | "while" | "for" | "if" | "else" | "return"
                | "sizeof" | "__typeof__" | "typeof" | "__extension__"
        ) {
            return None;
        }
    }

    let body = render_c_macro_expr(&m.tokens, &param_map)?;
    Some(format!(
        "{dname} :: fn({}) -> Code = #tokens {{ {body} }}.toCode()",
        sig_params.join(", ")
    ))
}

/// Recursively renders a C macro expression token slice into `#tokens { ... }` body text,
/// turning parameter names into `#insert(p)` and top-level C ternaries `c ? a : b` into
/// `if (c) { a } else { b }`.
fn render_c_macro_expr(tokens: &[CMacroToken], params: &HashMap<&str, String>) -> Option<String> {
    if tokens.is_empty() {
        return None;
    }
    // Strip redundant outer balanced parentheses `(...)` when the whole slice is wrapped
    if tokens.first().is_some_and(|t| t.text == "(")
        && tokens.last().is_some_and(|t| t.text == ")")
        && matching_paren_end(tokens, 0) == Some(tokens.len() - 1)
    {
        let inner = render_c_macro_expr(&tokens[1..tokens.len() - 1], params)?;
        return Some(format!("({inner})"));
    }

    // Check for top-level ternary `cond ? then_part : else_part`
    if let Some((q_idx, c_idx)) = find_top_level_ternary(tokens) {
        let cond = render_c_macro_expr(&tokens[..q_idx], params)?;
        let then_e = render_c_macro_expr(&tokens[q_idx + 1..c_idx], params)?;
        let else_e = render_c_macro_expr(&tokens[c_idx + 1..], params)?;
        return Some(format!("if ({cond}) {{ {then_e} }} else {{ {else_e} }}"));
    }

    let mut out = String::new();
    let mut i = 0usize;
    while i < tokens.len() {
        let tok = &tokens[i];
        if tok.text == "(" {
            let end = matching_paren_end(tokens, i)?;
            // Reject C-style casts like `(int)(x)` where the paren group contains a type keyword
            let inner_slice = &tokens[i + 1..end];
            if is_c_cast_group(inner_slice, params) {
                return None;
            }
            let inner = render_c_macro_expr(inner_slice, params)?;
            if !out.is_empty() && !out.ends_with('(') {
                out.push(' ');
            }
            out.push('(');
            out.push_str(&inner);
            out.push(')');
            i = end + 1;
            continue;
        }
        if tok.text == ")" || tok.text == "?" || tok.text == ":" {
            return None;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        match tok.kind.as_str() {
            "ident" => {
                if let Some(dp) = params.get(tok.text.as_str()) {
                    let _ = write!(out, "#insert({dp})");
                } else {
                    // Reject unknown C identifiers/types unless they are valid simple names
                    out.push_str(&sanitize_ident(&tok.text));
                }
            }
            "number" => {
                out.push_str(&clean_c_number(&tok.text)?);
            }
            "string" | "char" => {
                out.push_str(&tok.text);
            }
            "punct" => match tok.text.as_str() {
                "+" | "-" | "*" | "/" | "%" | "==" | "!=" | "<" | "<=" | ">" | ">=" | "&&"
                | "||" | "!" | "&" | "|" | "^" | "<<" | ">>" | "~" | "," | "." => {
                    out.push_str(&tok.text);
                }
                _ => return None,
            },
            _ => return None,
        }
        i += 1;
    }
    Some(out)
}

fn matching_paren_end(tokens: &[CMacroToken], start: usize) -> Option<usize> {
    let mut depth = 0i32;
    for (i, t) in tokens.iter().enumerate().skip(start) {
        if t.text == "(" {
            depth += 1;
        } else if t.text == ")" {
            depth -= 1;
            if depth == 0 {
                return Some(i);
            }
        }
    }
    None
}

fn find_top_level_ternary(tokens: &[CMacroToken]) -> Option<(usize, usize)> {
    let mut paren = 0i32;
    let mut q_idx = None;
    let mut nested_q = 0i32;
    for (i, t) in tokens.iter().enumerate() {
        match t.text.as_str() {
            "(" => paren += 1,
            ")" => paren -= 1,
            "?" if paren == 0 => {
                if q_idx.is_none() {
                    q_idx = Some(i);
                } else {
                    nested_q += 1;
                }
            }
            ":" if paren == 0 => {
                if let Some(q) = q_idx {
                    if nested_q == 0 {
                        return Some((q, i));
                    }
                    nested_q -= 1;
                }
            }
            _ => {}
        }
    }
    None
}

fn is_c_cast_group(tokens: &[CMacroToken], params: &HashMap<&str, String>) -> bool {
    tokens.iter().any(|t| {
        t.kind == "ident"
            && !params.contains_key(t.text.as_str())
            && matches!(
                t.text.as_str(),
                "void" | "char" | "short" | "int" | "long" | "float" | "double" | "signed"
                    | "unsigned" | "const" | "volatile" | "struct" | "union" | "enum"
                    | "size_t" | "ssize_t" | "intptr_t" | "uintptr_t"
            )
    })
}

pub(crate) fn escape_dark_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            c => out.push(c),
        }
    }
    out
}
