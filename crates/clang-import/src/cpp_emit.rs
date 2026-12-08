//! Translates an extracted C++ [`CUnit`] into idiomatic Dark bindings (`use @cpp(...)`):
//! - Namespaces (`namespace = "math"` promotion or `math_Name` qualification)
//! - Overloaded C++ free functions (direct Itanium-mangled `@extern` or in-process `.bc` trampolines)
//! - `@repr(c)` standard-layout C++ structs (direct fields) and opaque-storage C++ classes (exact size/align)
//! - `extend ClassName` with `new`, `init`, `delete`, `destroy`, static methods, and instance methods
//! - C++ references (`const T&`, `T&`), `enum class`, and explicit template instantiations (`std::vector<int>`, etc.)
//! - Exception safety:
//!   - `noexcept` C++ functions emit zero `try`/`catch` overhead and return `T` directly.
//!   - Default (`exceptions = false`): non-`noexcept` trampolines catch `std::exception`, print `e.what()`
//!     to stderr, and abort cleanly instead of UB-unwinding across `extern "C"`.
//!   - Catchable mode (`exceptions = true`): non-`noexcept` functions/methods/ctors catch `std::exception`
//!     into a thread-local buffer and return Dark `Result(T, str)`.
//! - Swift-style LLVM bitcode (`.bc`) emission in-process via Clang's `EmitBCAction` so AOT & ORC JIT
//!   merge and inline C++ helpers directly into Dark LLVM IR, while the DIL VM resolves them via `ObjectLoader`.

use std::collections::{HashMap, HashSet};
use std::collections::hash_map::DefaultHasher;
use std::fmt::Write;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};

use crate::emit::{
    escape_dark_str, float_type_name, int_type_name, is_valid_ident, sanitize_ident,
    strip_and_sanitize, translate_function_macro, translate_object_macro,
};
use crate::{
    CCppCtor, CCppMethod, CEnum, CFunction, CImportSpec, CParam, CRecord, CType, CUnit,
    build_virtual_tu, emit_bitcode_in_process,
};

fn cpp_dark_name(full_name: &str, namespace: &str, spec: &CImportSpec) -> String {
    let mut base = full_name.to_owned();
    if !namespace.is_empty() && spec.namespaces.iter().any(|ns| ns == namespace) {
        let prefix = format!("{namespace}::");
        if let Some(rest) = base.strip_prefix(&prefix) {
            base = rest.to_owned();
        }
    }
    let flat = base.replace("::", "_");
    strip_and_sanitize(&flat, &spec.strip_prefixes)
}

fn is_scalar_cpp_type(ty: &CType) -> bool {
    matches!(
        ty,
        CType::Bool | CType::Int { .. } | CType::Float { .. } | CType::Enum { .. }
    )
}

struct CppNameMaps<'a> {
    record_cpp: HashMap<&'a str, &'a str>,
    record_dark: HashMap<&'a str, String>,
    enum_cpp: HashMap<&'a str, &'a str>,
    enum_dark: HashMap<&'a str, String>,
    enum_int: HashMap<&'a str, (u32, bool)>,
    nullable_ptrs: bool,
}

impl<'a> CppNameMaps<'a> {
    fn wrap_ptr(&self, inner: &str) -> String {
        if self.nullable_ptrs {
            format!("Option(Ptr({inner}))")
        } else {
            format!("Ptr({inner})")
        }
    }

    fn dark_field_type(&self, ty: &CType) -> Option<String> {
        match ty {
            CType::Void => None,
            CType::Bool => Some("bool".to_owned()),
            CType::Int { bits, signed, .. } => int_type_name(*bits, *signed).map(str::to_owned),
            CType::Float { bits } => float_type_name(*bits).map(str::to_owned),
            CType::OpaquePtr { .. } => Some(self.wrap_ptr("u8")),
            CType::Ptr { pointee, .. } => match pointee.as_ref() {
                CType::Void => Some(self.wrap_ptr("u8")),
                CType::Record { name, .. } => match self.record_dark.get(name.as_str()) {
                    Some(d) => Some(self.wrap_ptr(d)),
                    None => Some(self.wrap_ptr("u8")),
                },
                _ => match self.dark_field_type(pointee) {
                    Some(inner) => Some(self.wrap_ptr(&inner)),
                    None => Some(self.wrap_ptr("u8")),
                },
            },
            CType::Ref { .. } => Some(self.wrap_ptr("u8")),
            CType::Array { len, elem } => {
                if *len == 0 {
                    return None;
                }
                let inner = self.dark_field_type(elem)?;
                Some(format!("FixedArray({inner}, {len})"))
            }
            CType::FnPtr { .. } => Some(self.wrap_ptr("u8")),
            CType::Record { name, .. } => self.record_dark.get(name.as_str()).cloned(),
            CType::Enum { name, bits, signed } => {
                if let Some(d) = self.enum_dark.get(name.as_str()) {
                    Some(d.clone())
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
                Some(self.wrap_ptr("u8"))
            }
        }
    }

    fn cpp_type_spelling(&self, ty: &CType) -> Option<String> {
        match ty {
            CType::Void => Some("void".to_owned()),
            CType::Bool => Some("bool".to_owned()),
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
                let inner = self.cpp_type_spelling(pointee)?;
                if *is_const {
                    Some(format!("const {inner} *"))
                } else {
                    Some(format!("{inner} *"))
                }
            }
            CType::Record { name, .. } => self.record_cpp.get(name.as_str()).map(|s| (*s).to_owned()),
            CType::Enum { name, bits, signed } => {
                if let Some(&cn) = self.enum_cpp.get(name.as_str()) {
                    Some(cn.to_owned())
                } else {
                    self.cpp_type_spelling(&CType::Int { bits: *bits, signed: *signed, is_char: false, is_long: false })
                }
            }
            _ => None,
        }
    }

    fn c_abi_int(&self, bits: u32, signed: bool) -> Option<&'static str> {
        match (signed, bits) {
            (true, 8) => Some("int8_t"),
            (false, 8) => Some("uint8_t"),
            (true, 16) => Some("int16_t"),
            (false, 16) => Some("uint16_t"),
            (true, 32) => Some("int32_t"),
            (false, 32) => Some("uint32_t"),
            (true, 64) => Some("int64_t"),
            (false, 64) => Some("uint64_t"),
            _ => None,
        }
    }
}

struct ParamPlan {
    dark_name: String,
    dark_sig_ty: String,
    extern_ty: String,
    dark_call_arg: String,
    cpp_trampoline_param_ty: String,
    cpp_forward_expr: String,
    dedupe_ty: String,
}

enum RetPlan {
    Void,
    Direct {
        dark_ret_ty: String,
        extern_ret_ty: String,
        cpp_trampoline_ret_ty: String,
        cpp_wrap_prefix: String,
        cpp_wrap_suffix: String,
        /// `true` when `dark_ret_ty` is a non-null `Ptr(...)` (cannot be `mem.zeroInit`; uses `Option(Ptr(...))` out slot in `Result` mode).
        is_nonnull_ptr: bool,
    },
    OutPtr {
        dark_ret_ty: String,
        cpp_record_ty: String,
    },
}

fn plan_param(maps: &CppNameMaps<'_>, p: &CParam, idx: usize, used_names: &mut HashSet<String>) -> Option<ParamPlan> {
    let trimmed = p.name.trim_start_matches('_');
    let mut dname = if !trimmed.is_empty() && is_valid_ident(trimmed) {
        sanitize_ident(trimmed)
    } else {
        format!("arg{idx}")
    };
    while !used_names.insert(dname.clone()) {
        dname.push('_');
    }
    let cname = format!("__p{idx}");

    match &p.ty {
        CType::Bool => Some(ParamPlan {
            dark_sig_ty: "bool".to_owned(),
            extern_ty: "bool".to_owned(),
            dark_call_arg: dname.clone(),
            cpp_trampoline_param_ty: "bool".to_owned(),
            cpp_forward_expr: cname,
            dedupe_ty: "bool".to_owned(),
            dark_name: dname,
        }),
        CType::Int { bits, signed, .. } => {
            let dty = int_type_name(*bits, *signed)?.to_owned();
            let cty = maps.c_abi_int(*bits, *signed)?.to_owned();
            let cpp_ty = maps.cpp_type_spelling(&p.ty)?;
            let fwd = if cpp_ty == cty {
                cname
            } else {
                format!("static_cast<{cpp_ty}>({cname})")
            };
            Some(ParamPlan {
                dark_sig_ty: dty.clone(),
                extern_ty: dty.clone(),
                dark_call_arg: dname.clone(),
                cpp_trampoline_param_ty: cty,
                cpp_forward_expr: fwd,
                dedupe_ty: dty,
                dark_name: dname,
            })
        }
        CType::Float { bits } => {
            let dty = float_type_name(*bits)?.to_owned();
            let cty = match *bits {
                32 => "float",
                64 => "double",
                _ => return None,
            }
            .to_owned();
            Some(ParamPlan {
                dark_sig_ty: dty.clone(),
                extern_ty: dty.clone(),
                dark_call_arg: dname.clone(),
                cpp_trampoline_param_ty: cty,
                cpp_forward_expr: cname,
                dedupe_ty: dty,
                dark_name: dname,
            })
        }
        CType::Enum { name, bits, signed } => {
            let dty = maps
                .enum_dark
                .get(name.as_str())
                .cloned()
                .or_else(|| int_type_name(*bits, *signed).map(str::to_owned))?;
            let (ebits, esigned) = maps.enum_int.get(name.as_str()).copied().unwrap_or((*bits, *signed));
            let cty = maps.c_abi_int(ebits, esigned)?.to_owned();
            let cpp_ty = maps.cpp_type_spelling(&p.ty)?;
            Some(ParamPlan {
                dark_sig_ty: dty.clone(),
                extern_ty: dty.clone(),
                dark_call_arg: dname.clone(),
                cpp_trampoline_param_ty: cty,
                cpp_forward_expr: format!("static_cast<{cpp_ty}>({cname})"),
                dedupe_ty: dty,
                dark_name: dname,
            })
        }
        CType::OpaquePtr { is_const } => {
            let dty = maps.wrap_ptr("u8");
            let cty = if *is_const { "const void *" } else { "void *" }.to_owned();
            Some(ParamPlan {
                dark_sig_ty: dty.clone(),
                extern_ty: dty.clone(),
                dark_call_arg: dname.clone(),
                cpp_trampoline_param_ty: cty,
                cpp_forward_expr: cname,
                dedupe_ty: dty,
                dark_name: dname,
            })
        }
        CType::Ptr { is_const, .. } => {
            let dty = maps.dark_field_type(&p.ty)?;
            let cpp_ptr = maps.cpp_type_spelling(&p.ty).unwrap_or_else(|| {
                if *is_const {
                    "const void *".to_owned()
                } else {
                    "void *".to_owned()
                }
            });
            let cty = if *is_const { "const void *" } else { "void *" }.to_owned();
            let fwd = if cpp_ptr == cty {
                cname
            } else {
                format!("reinterpret_cast<{cpp_ptr}>({cname})")
            };
            Some(ParamPlan {
                dark_sig_ty: dty.clone(),
                extern_ty: dty.clone(),
                dark_call_arg: dname.clone(),
                cpp_trampoline_param_ty: cty,
                cpp_forward_expr: fwd,
                dedupe_ty: dty,
                dark_name: dname,
            })
        }
        CType::Record { name, .. } => {
            let dark_rec = maps.record_dark.get(name.as_str())?.clone();
            let cpp_rec = maps.record_cpp.get(name.as_str())?;
            Some(ParamPlan {
                dark_sig_ty: format!("in {dark_rec}"),
                extern_ty: format!("Ptr({dark_rec})"),
                dark_call_arg: format!("Ptr.of({dname})"),
                cpp_trampoline_param_ty: "const void *".to_owned(),
                cpp_forward_expr: format!("*static_cast<const {cpp_rec} *>({cname})"),
                dedupe_ty: dark_rec,
                dark_name: dname,
            })
        }
        CType::Ref { is_const, is_rvalue, pointee } => {
            if *is_rvalue {
                return None;
            }
            if *is_const && is_scalar_cpp_type(pointee) {
                let inner_param = CParam { name: p.name.clone(), ty: (**pointee).clone() };
                let mut tmp = HashSet::new();
                let mut inner = plan_param(maps, &inner_param, idx, &mut tmp)?;
                inner.dark_name = dname.clone();
                inner.dark_call_arg = dname;
                return Some(inner);
            }
            let inner_dark = maps.dark_field_type(pointee)?;
            let cpp_inner = maps.cpp_type_spelling(pointee)?;
            if *is_const {
                Some(ParamPlan {
                    dark_sig_ty: format!("in {inner_dark}"),
                    extern_ty: format!("Ptr({inner_dark})"),
                    dark_call_arg: format!("Ptr.of({dname})"),
                    cpp_trampoline_param_ty: "const void *".to_owned(),
                    cpp_forward_expr: format!("*static_cast<const {cpp_inner} *>({cname})"),
                    dedupe_ty: inner_dark,
                    dark_name: dname,
                })
            } else {
                Some(ParamPlan {
                    dark_sig_ty: format!("inout {inner_dark}"),
                    extern_ty: format!("Ptr({inner_dark})"),
                    dark_call_arg: format!("Ptr.of({dname})"),
                    cpp_trampoline_param_ty: "void *".to_owned(),
                    cpp_forward_expr: format!("*static_cast<{cpp_inner} *>({cname})"),
                    dedupe_ty: format!("mut:{inner_dark}"),
                    dark_name: dname,
                })
            }
        }
        _ => None,
    }
}

fn plan_ret(maps: &CppNameMaps<'_>, ret: &CType) -> Option<RetPlan> {
    match ret {
        CType::Void => Some(RetPlan::Void),
        CType::Bool => Some(RetPlan::Direct {
            dark_ret_ty: "bool".to_owned(),
            extern_ret_ty: "bool".to_owned(),
            cpp_trampoline_ret_ty: "bool".to_owned(),
            cpp_wrap_prefix: String::new(),
            cpp_wrap_suffix: String::new(),
            is_nonnull_ptr: false,
        }),
        CType::Int { bits, signed, .. } => {
            let dty = int_type_name(*bits, *signed)?.to_owned();
            let cty = maps.c_abi_int(*bits, *signed)?.to_owned();
            Some(RetPlan::Direct {
                dark_ret_ty: dty,
                extern_ret_ty: int_type_name(*bits, *signed)?.to_owned(),
                cpp_trampoline_ret_ty: cty.clone(),
                cpp_wrap_prefix: format!("static_cast<{cty}>("),
                cpp_wrap_suffix: ")".to_owned(),
                is_nonnull_ptr: false,
            })
        }
        CType::Float { bits } => {
            let dty = float_type_name(*bits)?.to_owned();
            let cty = match *bits {
                32 => "float",
                64 => "double",
                _ => return None,
            }
            .to_owned();
            Some(RetPlan::Direct {
                dark_ret_ty: dty.clone(),
                extern_ret_ty: dty,
                cpp_trampoline_ret_ty: cty,
                cpp_wrap_prefix: String::new(),
                cpp_wrap_suffix: String::new(),
                is_nonnull_ptr: false,
            })
        }
        CType::Enum { name, bits, signed } => {
            let dty = maps
                .enum_dark
                .get(name.as_str())
                .cloned()
                .or_else(|| int_type_name(*bits, *signed).map(str::to_owned))?;
            let (ebits, esigned) = maps.enum_int.get(name.as_str()).copied().unwrap_or((*bits, *signed));
            let cty = maps.c_abi_int(ebits, esigned)?.to_owned();
            Some(RetPlan::Direct {
                dark_ret_ty: dty.clone(),
                extern_ret_ty: dty,
                cpp_trampoline_ret_ty: cty.clone(),
                cpp_wrap_prefix: format!("static_cast<{cty}>("),
                cpp_wrap_suffix: ")".to_owned(),
                is_nonnull_ptr: false,
            })
        }
        CType::OpaquePtr { .. } | CType::Ptr { .. } => {
            let dty = maps.dark_field_type(ret)?;
            Some(RetPlan::Direct {
                dark_ret_ty: dty.clone(),
                extern_ret_ty: dty,
                cpp_trampoline_ret_ty: "void *".to_owned(),
                cpp_wrap_prefix: "const_cast<void *>(static_cast<const void *>(".to_owned(),
                cpp_wrap_suffix: "))".to_owned(),
                is_nonnull_ptr: !maps.nullable_ptrs,
            })
        }
        CType::Ref { pointee, .. } => {
            let inner = match pointee.as_ref() {
                CType::Void => "u8".to_owned(),
                _ => maps.dark_field_type(pointee)?,
            };
            let dty = format!("Ptr({inner})");
            Some(RetPlan::Direct {
                dark_ret_ty: dty.clone(),
                extern_ret_ty: dty,
                cpp_trampoline_ret_ty: "void *".to_owned(),
                cpp_wrap_prefix: "const_cast<void *>(static_cast<const void *>(&(".to_owned(),
                cpp_wrap_suffix: ")))".to_owned(),
                is_nonnull_ptr: true,
            })
        }
        CType::Record { name, .. } => {
            let dark_rec = maps.record_dark.get(name.as_str())?.clone();
            let cpp_rec = (*maps.record_cpp.get(name.as_str())?).to_owned();
            Some(RetPlan::OutPtr {
                dark_ret_ty: dark_rec,
                cpp_record_ty: cpp_rec,
            })
        }
        _ => None,
    }
}

fn can_direct_call_cpp_fn(f: &CFunction, spec: &CImportSpec) -> bool {
    if f.is_inline || f.has_body || f.variadic {
        return false;
    }
    // Non-`noexcept` functions need a trampoline for clean `e.what()` abort or `Result(T, str)` catching!
    if !f.is_nothrow && !f.is_extern_c {
        let _ = spec;
        return false;
    }
    let plain_ty = |t: &CType, allow_void: bool| match t {
        CType::Void => allow_void,
        CType::Bool | CType::Int { .. } | CType::Float { .. } | CType::Enum { .. }
        | CType::OpaquePtr { .. } | CType::Ptr { .. } => true,
        _ => false,
    };
    plain_ty(&f.ret, true) && f.params.iter().all(|p| plain_ty(&p.ty, false))
}

fn is_safe_item(spec: &CImportSpec, names: &[&str]) -> bool {
    spec.safe_all
        || names
            .iter()
            .any(|n| spec.safe_fns.iter().any(|s| s == n))
}

/// Wraps a C++ trampoline body with either:
/// - no guard when `is_nothrow`,
/// - clean `e.what()` + `std::abort()` when `!catch_exceptions`, or
/// - thread-local error capture returning `false` when `catch_exceptions`.
fn wrap_cpp_exc_body(
    label: &str,
    is_nothrow: bool,
    catch_exceptions: bool,
    try_body: &str,
) -> String {
    if is_nothrow {
        return format!("{{ {try_body} }}");
    }
    let esc = escape_dark_str(label);
    if catch_exceptions {
        format!(
            "{{ try {{ {try_body} }} catch (const std::exception &__e) {{ __dark_cpp_err_buf = __e.what(); return false; }} catch (...) {{ __dark_cpp_err_buf = \"unknown C++ exception in {esc}\"; return false; }} }}"
        )
    } else {
        format!(
            "{{ try {{ {try_body} }} catch (const std::exception &__e) {{ std::fprintf(stderr, \"dark: uncaught C++ exception in %s: %s\\n\", \"{esc}\", __e.what()); std::abort(); }} catch (...) {{ std::fprintf(stderr, \"dark: uncaught unknown C++ exception in %s\\n\", \"{esc}\"); std::abort(); }} }}"
        )
    }
}

/// Emits a complete, self-contained Dark module for a C++ header (`use @cpp(...)`),
/// compiling C++ trampolines in-process to cached LLVM bitcode (`.bc`) via Clang's `EmitBCAction`.
pub fn emit_cpp_module(spec: &CImportSpec, unit: &CUnit) -> Result<String, String> {
    let mut out = String::with_capacity(8192);
    out.push_str("// Auto-generated C++ bindings from Clang AST (`use @cpp(...)`)\n");
    out.push_str("use std.core.base\n");
    out.push_str("mem :: use std.core.mem\n");
    out.push_str("use std.core.assert.{ assert }\n");
    out.push_str("use std.core.index.{ Index }\n");
    out.push_str("use std.core.iter.{ Shaped, IndexedIterator }\n");
    out.push_str("use std.core.option.{ Option }\n");
    out.push_str("use std.core.result.{ Result }\n");
    out.push_str("use std.core.ptr.{ Ptr }\n");
    out.push_str("use std.core.slice.{ Slice }\n");
    out.push_str("use std.core.str.{ str }\n");
    out.push_str("use std.core.view.{ View }\n");
    out.push_str("use std.core.array.{ FixedArray }\n");
    out.push_str("use std.core.syntax.{ Code, TokenStream }\n\n");

    let default_lib = if cfg!(target_os = "macos") { "c++" } else { "stdc++" };
    let lib_name = spec.library.as_deref().unwrap_or(default_lib);
    let _ = writeln!(out, "__c_lib :: @library(\"{}\")", escape_dark_str(lib_name));

    let mut declared: HashSet<String> = HashSet::new();
    declared.insert("__c_lib".to_owned());
    declared.insert("__cpp_wrap_lib".to_owned());
    declared.insert("mem".to_owned());

    let mut record_cpp: HashMap<&str, &str> = HashMap::new();
    let mut record_dark: HashMap<&str, String> = HashMap::new();
    let mut enum_cpp: HashMap<&str, &str> = HashMap::new();
    let mut enum_dark: HashMap<&str, String> = HashMap::new();
    let mut enum_int: HashMap<&str, (u32, bool)> = HashMap::new();
    let mut reserved_types: HashSet<String> = HashSet::new();

    for r in &unit.records {
        if r.name.starts_with("__anon_") {
            continue;
        }
        let dname = cpp_dark_name(&r.name, &r.namespace, spec);
        if !is_valid_ident(&dname) {
            continue;
        }
        let final_name = if reserved_types.insert(dname.clone()) {
            dname
        } else {
            let fb = sanitize_ident(&r.name.replace("::", "_"));
            if !is_valid_ident(&fb) || !reserved_types.insert(fb.clone()) {
                continue;
            }
            fb
        };
        let cpp_sp = if r.cpp_name.is_empty() { r.name.as_str() } else { r.cpp_name.as_str() };
        record_cpp.insert(r.name.as_str(), cpp_sp);
        record_dark.insert(r.name.as_str(), final_name);
    }

    for e in &unit.enums {
        if e.name.is_empty() || e.name.starts_with("__anon_") {
            continue;
        }
        if int_type_name(e.bits, e.signed).is_none() {
            continue;
        }
        let dname = cpp_dark_name(&e.name, &e.namespace, spec);
        if !is_valid_ident(&dname) {
            continue;
        }
        let final_name = if reserved_types.insert(dname.clone()) {
            dname
        } else {
            let fb = sanitize_ident(&e.name.replace("::", "_"));
            if !is_valid_ident(&fb) || !reserved_types.insert(fb.clone()) {
                continue;
            }
            fb
        };
        let cpp_sp = if e.cpp_name.is_empty() { e.name.as_str() } else { e.cpp_name.as_str() };
        enum_cpp.insert(e.name.as_str(), cpp_sp);
        enum_dark.insert(e.name.as_str(), final_name);
        enum_int.insert(e.name.as_str(), (e.bits, e.signed));
    }

    let maps = CppNameMaps {
        record_cpp,
        record_dark,
        enum_cpp,
        enum_dark,
        enum_int,
        nullable_ptrs: spec.nullable_ptrs,
    };

    // 1. Enums
    for e in &unit.enums {
        emit_cpp_enum(&mut out, e, &maps, spec, &mut declared);
    }

    // 2. Records / C++ Classes
    for r in &unit.records {
        emit_cpp_record(&mut out, r, &maps, &mut declared);
    }

    // 3. Typedefs / `using` aliases
    for td in &unit.typedefs {
        let dname = cpp_dark_name(&td.name, &td.namespace, spec);
        if !is_valid_ident(&dname) || declared.contains(&dname) {
            continue;
        }
        if let Some(target) = maps.dark_field_type(&td.ty)
            && target != dname
        {
            let _ = writeln!(out, "{dname} :: {target}");
            declared.insert(dname);
        }
    }

    // Compute a deterministic per-import symbol prefix so multiple `use @cpp(...)`
    // declarations in the same program never collide on trampoline symbol names.
    let mut mod_hasher = DefaultHasher::new();
    spec.headers.hash(&mut mod_hasher);
    spec.inline_header.hash(&mut mod_hasher);
    spec.include_dirs.hash(&mut mod_hasher);
    spec.defines.hash(&mut mod_hasher);
    spec.library.hash(&mut mod_hasher);
    spec.std.hash(&mut mod_hasher);
    spec.instantiations.hash(&mut mod_hasher);
    spec.catch_exceptions.hash(&mut mod_hasher);
    let sym_pfx = format!("__dark_cpp_{:012x}", mod_hasher.finish() & 0xffff_ffff_ffff);

    // 4. Build C++ trampoline TU (compiled to cached LLVM bitcode `.bc`)
    let mut wrap_cpp = String::new();
    wrap_cpp.push_str("#include <cstddef>\n#include <cstdint>\n#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n#include <exception>\n#include <new>\n");
    if spec.catch_exceptions || spec.swift_module.is_some() {
        wrap_cpp.push_str("#include <string>\n");
    }
    wrap_cpp.push_str(&build_virtual_tu(spec));
    if spec.catch_exceptions {
        wrap_cpp.push_str("\nstatic thread_local std::string __dark_cpp_err_buf;\n");
    }
    wrap_cpp.push_str("\n/* Dark auto-generated extern \"C\" C++ trampolines */\nextern \"C\" {\n");
    let mut wrap_count: usize = 0;

    let mut extern_decls = String::new();
    let mut fn_and_ext_decls = String::new();

    if spec.catch_exceptions {
        let _ = writeln!(
            wrap_cpp,
            "__attribute__((visibility(\"default\"))) const char *{sym_pfx}_last_error() noexcept {{ return __dark_cpp_err_buf.c_str(); }}"
        );
        let _ = writeln!(
            extern_decls,
            "@unsafe\n@extern(__cpp_wrap_lib, name = \"{sym_pfx}_last_error\", cc = .c)\n__dark_cpp_last_error :: fn() -> Ptr(i8)"
        );
    }

    // 4a. Class constructors, destructors, and methods (`extend ClassName { ... }`)
    for r in &unit.records {
        if !r.is_complete {
            continue;
        }
        let Some(dname) = maps.record_dark.get(r.name.as_str()) else {
            continue;
        };
        let Some(&cpp_ty) = maps.record_cpp.get(r.name.as_str()) else {
            continue;
        };
        if r.constructors.is_empty() && r.methods.is_empty() && !r.has_destructor {
            continue;
        }

        let mut ext_body = String::new();
        let mut extra_trait_impls = String::new();
        let mut seen_ctor_sigs: HashSet<String> = HashSet::new();
        let mut str_ctor: Option<CppStrCtorInfo> = None;

        if !r.is_abstract {
            for ctor in &r.constructors {
                if let Some(info) = emit_cpp_ctor(
                    ctor,
                    dname,
                    cpp_ty,
                    &sym_pfx,
                    spec,
                    &maps,
                    &mut wrap_cpp,
                    &mut wrap_count,
                    &mut extern_decls,
                    &mut ext_body,
                    &mut seen_ctor_sigs,
                ) && str_ctor.is_none()
                {
                    str_ctor = Some(info);
                }
            }
        }

        if r.has_destructor {
            let del_sym = format!("{sym_pfx}_del_{wrap_count}");
            wrap_count += 1;
            let _ = writeln!(
                wrap_cpp,
                "__attribute__((visibility(\"default\"))) void {del_sym}(void *__self) noexcept {{ delete static_cast<{cpp_ty} *>(__self); }}"
            );
            let _ = writeln!(
                extern_decls,
                "@unsafe\n@extern(__cpp_wrap_lib, name = \"{del_sym}\", cc = .c)\n{del_sym} :: fn(self_ptr: Ptr({dname}))"
            );

            let dtor_sym = format!("{sym_pfx}_dtor_{wrap_count}");
            wrap_count += 1;
            let _ = writeln!(
                wrap_cpp,
                "__attribute__((visibility(\"default\"))) void {dtor_sym}(void *__self) noexcept {{ using __T = {cpp_ty}; static_cast<__T *>(__self)->~__T(); }}"
            );
            let _ = writeln!(
                extern_decls,
                "@unsafe\n@extern(__cpp_wrap_lib, name = \"{dtor_sym}\", cc = .c)\n{dtor_sym} :: fn(self_ptr: Ptr({dname}))"
            );

            let del_safe = is_safe_item(spec, &["delete", &format!("{dname}.delete")]);
            if !del_safe {
                ext_body.push_str("    @unsafe\n");
            }
            let _ = writeln!(
                ext_body,
                "    @inline\n    delete :: fn(inout self) {{ unsafe {{ {del_sym}(Ptr.of(self)) }} }}"
            );

            let dtor_safe = is_safe_item(spec, &["destroy", &format!("{dname}.destroy")]);
            if !dtor_safe {
                ext_body.push_str("    @unsafe\n");
            }
            let _ = writeln!(
                ext_body,
                "    @inline\n    destroy :: fn(slot: Ptr({dname})) {{ unsafe {{ {dtor_sym}(slot) }} }}"
            );

            // Automatic RAII `@drop` for any C++ class with a non-trivial public destructor
            // (e.g., `std::vector`, `std::string`, custom RAII handles). Stack-allocated values
            // constructed via `create(...)` / `fromStr(...)` run `~T()` automatically on scope exit,
            // while raw `Ptr(T)` values from `new(...)` remain untouched (manual `delete()`).
            if r.has_non_trivial_destructor {
                let _ = writeln!(
                    ext_body,
                    "    @drop\n    @inline\n    drop :: fn(move self) {{ unsafe {{ {dtor_sym}(Ptr.of(self)) }} }}"
                );
            }
        }

        let mut ordered_methods: Vec<&CCppMethod> = r.methods.iter().collect();
        ordered_methods.sort_by_key(|m| if m.is_const { 1u8 } else { 0u8 });
        let mut seen_methods: HashSet<String> = HashSet::new();
        let mut existing_method_names: HashSet<String> = HashSet::new();
        for m in ordered_methods {
            if let Some(mname) = emit_cpp_method(
                m,
                dname,
                cpp_ty,
                &sym_pfx,
                spec,
                &maps,
                &mut wrap_cpp,
                &mut wrap_count,
                &mut extern_decls,
                &mut ext_body,
                &mut seen_methods,
            ) {
                existing_method_names.insert(mname);
            }
        }

        emit_cpp_container_traits(
            r,
            dname,
            cpp_ty,
            &sym_pfx,
            spec,
            &maps,
            str_ctor.as_ref(),
            &existing_method_names,
            &mut wrap_cpp,
            &mut wrap_count,
            &mut extern_decls,
            &mut ext_body,
            &mut extra_trait_impls,
        );

        // Ergonomic `swift::String` synthesis (`fromStr`, `len`, `isEmpty`, `eqStr`, `copyBytes`)
        if spec.swift_module.is_some() && (dname == "SwiftString" || cpp_ty == "swift::String") {
            emit_swift_string_helpers(
                dname,
                cpp_ty,
                &sym_pfx,
                spec,
                &existing_method_names,
                &mut wrap_cpp,
                &mut wrap_count,
                &mut extern_decls,
                &mut ext_body,
            );
        }

        // Ergonomic `swift::Array<T>` (`len`, `isEmpty`, `get`, `Shaped`, `IndexedIterator` for `for x in arr`)
        // and `swift::Optional<T>` (`toOption() -> Option(T)`) synthesis!
        if spec.swift_module.is_some() {
            emit_swift_collection_helpers(
                r,
                dname,
                cpp_ty,
                &sym_pfx,
                &maps,
                &existing_method_names,
                &mut wrap_cpp,
                &mut wrap_count,
                &mut extern_decls,
                &mut ext_body,
                &mut extra_trait_impls,
            );
        }

        if !ext_body.is_empty() {
            let _ = writeln!(fn_and_ext_decls, "extend {dname} {{");
            fn_and_ext_decls.push_str(&ext_body);
            fn_and_ext_decls.push_str("}\n");
        }
        fn_and_ext_decls.push_str(&extra_trait_impls);
    }

    // 4b. Free C++ functions (preserving overloads via Dark's native function overloading!)
    let mut seen_free_sigs: HashSet<String> = HashSet::new();
    for f in &unit.functions {
        if f.variadic {
            continue;
        }
        let dname = cpp_dark_name(&f.name, &f.namespace, spec);
        if !is_valid_ident(&dname) || declared.contains(&dname) {
            continue;
        }
        emit_cpp_free_fn(
            f,
            &dname,
            &sym_pfx,
            spec,
            &maps,
            &mut wrap_cpp,
            &mut wrap_count,
            &mut extern_decls,
            &mut fn_and_ext_decls,
            &mut seen_free_sigs,
        );
    }

    wrap_cpp.push_str("} // extern \"C\"\n");

    if wrap_count > 0 {
        let bc_path = compile_cpp_bitcode(spec, &wrap_cpp)?;
        let _ = writeln!(
            out,
            "__cpp_wrap_lib :: @library(\"{}\")",
            escape_dark_str(&bc_path)
        );
        out.push_str(&extern_decls);
    }
    out.push_str(&fn_and_ext_decls);

    // 5. Macros
    for m in &unit.macros {
        if !is_valid_ident(&m.name) || m.name.starts_with('_') {
            continue;
        }
        if spec.swift_module.is_some() && m.name.starts_with("SWIFT_") {
            continue;
        }
        let dname = strip_and_sanitize(&m.name, &spec.strip_prefixes);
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

    // 6. Standard C/C++ interop helpers (non-colliding)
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

fn emit_cpp_enum(
    out: &mut String,
    e: &CEnum,
    maps: &CppNameMaps<'_>,
    spec: &CImportSpec,
    declared: &mut HashSet<String>,
) {
    let Some(ity) = int_type_name(e.bits, e.signed) else {
        return;
    };
    let dname_opt = maps.enum_dark.get(e.name.as_str()).cloned();
    if let Some(ref dname) = dname_opt
        && declared.insert(dname.clone())
    {
        let _ = writeln!(out, "{dname} :: {ity}");
    }
    for v in &e.values {
        if !is_valid_ident(&v.name) {
            continue;
        }
        let vname = if e.is_scoped {
            if let Some(ref dname) = dname_opt {
                format!("{dname}_{}", sanitize_ident(&v.name))
            } else {
                sanitize_ident(&v.name)
            }
        } else {
            strip_and_sanitize(&v.name, &spec.strip_prefixes)
        };
        if declared.insert(vname.clone()) {
            let _ = writeln!(out, "{vname} :: {}{ity}", v.value);
        }
    }
}

fn emit_cpp_record(
    out: &mut String,
    r: &CRecord,
    maps: &CppNameMaps<'_>,
    declared: &mut HashSet<String>,
) {
    let Some(dname) = maps.record_dark.get(r.name.as_str()) else {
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
        let mut seen = HashSet::new();
        for (idx, f) in r.fields.iter().enumerate() {
            if f.is_bitfield {
                continue;
            }
            let Some(ft) = maps.dark_field_type(&f.ty) else {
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
            while !seen.insert(fname.clone()) {
                fname.push('_');
            }
            fields_out.push(format!("    {fname}: {ft},"));
        }
        if fields_out.is_empty() {
            emit_opaque_sized_struct(out, dname, r.size, r.align);
        } else {
            let _ = writeln!(out, "{dname} :: union {{");
            for line in fields_out {
                let _ = writeln!(out, "{line}");
            }
            out.push_str("}\n");
        }
        return;
    }

    let expose_fields = r.is_trivially_copyable
        && r.is_standard_layout
        && !r.is_polymorphic
        && r.has_public_fields_only
        && !r.fields.iter().any(|f| f.is_bitfield);

    if expose_fields {
        let mut fields_out = Vec::new();
        let mut seen = HashSet::new();
        let mut all_ok = true;
        for (idx, f) in r.fields.iter().enumerate() {
            let Some(ft) = maps.dark_field_type(&f.ty) else {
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
            while !seen.insert(fname.clone()) {
                fname.push('_');
            }
            fields_out.push(format!("    {fname}: {ft},"));
        }
        if all_ok {
            if r.is_packed {
                out.push_str("@repr(packed)\n");
            } else {
                out.push_str("@repr(c)\n");
            }
            if fields_out.is_empty() {
                let _ = writeln!(out, "{dname} :: struct {{ empty: u8 }}");
            } else {
                let _ = writeln!(out, "{dname} :: struct {{");
                for line in fields_out {
                    let _ = writeln!(out, "{line}");
                }
                out.push_str("}\n");
            }
            return;
        }
    }

    emit_opaque_sized_struct(out, dname, r.size, r.align);
}

fn emit_opaque_sized_struct(out: &mut String, dname: &str, size: u64, align: u64) {
    if size == 0 {
        let _ = writeln!(out, "@repr(c)\n{dname} :: struct {{ empty: u8 }}");
        return;
    }
    let raw_field = if align >= 8 && size % 8 == 0 {
        format!("FixedArray(u64, {})", size / 8)
    } else if align >= 4 && size % 4 == 0 {
        format!("FixedArray(u32, {})", size / 4)
    } else if align >= 2 && size % 2 == 0 {
        format!("FixedArray(u16, {})", size / 2)
    } else {
        format!("FixedArray(u8, {size})")
    };
    let _ = writeln!(out, "@repr(c)\n{dname} :: struct {{ raw: {raw_field} }}");
}

struct CppStrCtorInfo {
    init_sym: String,
    is_nothrow: bool,
    ptr_is_i8: bool,
    len_is_u64: bool,
}

#[allow(clippy::too_many_arguments)]
fn emit_cpp_ctor(
    ctor: &CCppCtor,
    dname: &str,
    cpp_ty: &str,
    sym_pfx: &str,
    spec: &CImportSpec,
    maps: &CppNameMaps<'_>,
    wrap_cpp: &mut String,
    wrap_count: &mut usize,
    extern_decls: &mut String,
    ext_body: &mut String,
    seen_ctor_sigs: &mut HashSet<String>,
) -> Option<CppStrCtorInfo> {
    if ctor.variadic {
        return None;
    }
    let mut plans = Vec::with_capacity(ctor.params.len());
    let mut used = HashSet::new();
    used.insert("slot".to_owned());
    used.insert("ret_val".to_owned());
    for (idx, p) in ctor.params.iter().enumerate() {
        let plan = plan_param(maps, p, idx, &mut used)?;
        plans.push(plan);
    }
    let sig_key = plans.iter().map(|p| p.dedupe_ty.as_str()).collect::<Vec<_>>().join(",");
    if !seen_ctor_sigs.insert(sig_key) {
        return None;
    }

    let cpp_params: Vec<String> = plans
        .iter()
        .enumerate()
        .map(|(i, p)| format!("{} __p{i}", p.cpp_trampoline_param_ty))
        .collect();
    let cpp_args: Vec<&str> = plans.iter().map(|p| p.cpp_forward_expr.as_str()).collect();
    let ext_params: Vec<String> = plans.iter().map(|p| format!("{}: {}", p.dark_name, p.extern_ty)).collect();
    let dark_params: Vec<String> = plans.iter().map(|p| format!("{}: {}", p.dark_name, p.dark_sig_ty)).collect();
    let call_args: Vec<&str> = plans.iter().map(|p| p.dark_call_arg.as_str()).collect();

    let new_label = format!("{cpp_ty}::new");
    let init_label = format!("{cpp_ty}::init");
    let new_safe = is_safe_item(spec, &["new", &format!("{dname}.new")]);
    let init_safe = is_safe_item(spec, &["init", &format!("{dname}.init")]);
    let create_safe = is_safe_item(spec, &["create", &format!("{dname}.create")]);

    // `new(...)` (heap `new T(...)` can always throw `std::bad_alloc` even if ctor is `noexcept`,
    // unless the user did not enable `exceptions = true` — in `exceptions = true` mode, guard if `!ctor.is_nothrow`).
    let new_sym = format!("{sym_pfx}_new_{}", *wrap_count);
    *wrap_count += 1;
    if spec.catch_exceptions && !ctor.is_nothrow {
        let mut new_cpp_params = cpp_params.clone();
        new_cpp_params.push("void **__out".to_owned());
        let body = wrap_cpp_exc_body(
            &new_label,
            false,
            true,
            &format!("*__out = static_cast<void *>(new {cpp_ty}({})); return true;", cpp_args.join(", ")),
        );
        let _ = writeln!(
            wrap_cpp,
            "__attribute__((visibility(\"default\"))) bool {new_sym}({}) noexcept {body}",
            new_cpp_params.join(", ")
        );
        let mut new_ext_params = ext_params.clone();
        new_ext_params.push(format!("out_ptr: Ptr(Option(Ptr({dname})))"));
        let _ = writeln!(
            extern_decls,
            "@unsafe\n@extern(__cpp_wrap_lib, name = \"{new_sym}\", cc = .c)\n{new_sym} :: fn({}) -> bool",
            new_ext_params.join(", ")
        );
        let mut new_call_args: Vec<String> = call_args.iter().map(|s| (*s).to_owned()).collect();
        new_call_args.push("Ptr.of(ret_val)".to_owned());
        if !new_safe {
            ext_body.push_str("    @unsafe\n");
        }
        let _ = writeln!(
            ext_body,
            "    @inline\n    new :: fn({}) -> Result(Ptr({dname}), str) {{\n        ret_val: Option(Ptr({dname})) = .none\n        if unsafe {{ {new_sym}({}) }} {{\n            if ret_val is .some(p) {{ return .ok(p) }}\n        }}\n        return .err(unsafe {{ fromCStr(__dark_cpp_last_error()) }})\n    }}",
            dark_params.join(", "),
            new_call_args.join(", ")
        );
    } else {
        let body = wrap_cpp_exc_body(
            &new_label,
            ctor.is_nothrow,
            false,
            &format!("return static_cast<void *>(new {cpp_ty}({}));", cpp_args.join(", ")),
        );
        let _ = writeln!(
            wrap_cpp,
            "__attribute__((visibility(\"default\"))) void *{new_sym}({}) noexcept {body}",
            cpp_params.join(", ")
        );
        let _ = writeln!(
            extern_decls,
            "@unsafe\n@extern(__cpp_wrap_lib, name = \"{new_sym}\", cc = .c)\n{new_sym} :: fn({}) -> Ptr({dname})",
            ext_params.join(", ")
        );
        if !new_safe {
            ext_body.push_str("    @unsafe\n");
        }
        let _ = writeln!(
            ext_body,
            "    @inline\n    new :: fn({}) -> Ptr({dname}) = unsafe {{ {new_sym}({}) }}",
            dark_params.join(", "),
            call_args.join(", ")
        );
    }

    // `init(slot: Ptr(Class), ...)` (placement-new) + `create(...)` (stack-allocated RAII value)
    let init_sym = format!("{sym_pfx}_init_{}", *wrap_count);
    *wrap_count += 1;
    let mut init_cpp_params = vec!["void *__slot".to_owned()];
    init_cpp_params.extend(cpp_params);
    let mut init_ext_params = vec![format!("slot: Ptr({dname})")];
    init_ext_params.extend(ext_params);
    let mut init_dark_params = vec![format!("slot: Ptr({dname})")];
    init_dark_params.extend(dark_params.iter().cloned());
    let mut init_call_args = vec!["slot"];
    init_call_args.extend(call_args.iter().copied());
    let mut create_call_args = vec!["Ptr.of(ret_val)"];
    create_call_args.extend(call_args.iter().copied());

    if spec.catch_exceptions && !ctor.is_nothrow {
        let body = wrap_cpp_exc_body(
            &init_label,
            false,
            true,
            &format!("::new (__slot) {cpp_ty}({}); return true;", cpp_args.join(", ")),
        );
        let _ = writeln!(
            wrap_cpp,
            "__attribute__((visibility(\"default\"))) bool {init_sym}({}) noexcept {body}",
            init_cpp_params.join(", ")
        );
        let _ = writeln!(
            extern_decls,
            "@unsafe\n@extern(__cpp_wrap_lib, name = \"{init_sym}\", cc = .c)\n{init_sym} :: fn({}) -> bool",
            init_ext_params.join(", ")
        );
        if !init_safe {
            ext_body.push_str("    @unsafe\n");
        }
        let _ = writeln!(
            ext_body,
            "    @inline\n    init :: fn({}) -> Result((), str) {{\n        if unsafe {{ {init_sym}({}) }} {{ return .ok(()) }}\n        return .err(unsafe {{ fromCStr(__dark_cpp_last_error()) }})\n    }}",
            init_dark_params.join(", "),
            init_call_args.join(", ")
        );
        if !create_safe {
            ext_body.push_str("    @unsafe\n");
        }
        let _ = writeln!(
            ext_body,
            "    @inline\n    create :: fn({}) -> Result({dname}, str) {{\n        ret_val := unsafe {{ mem.zeroed({dname}) }}\n        if unsafe {{ {init_sym}({}) }} {{ return .ok(ret_val) }}\n        mem.forget(move ret_val)\n        return .err(unsafe {{ fromCStr(__dark_cpp_last_error()) }})\n    }}",
            dark_params.join(", "),
            create_call_args.join(", ")
        );
    } else {
        let body = wrap_cpp_exc_body(
            &init_label,
            ctor.is_nothrow,
            false,
            &format!("::new (__slot) {cpp_ty}({});", cpp_args.join(", ")),
        );
        let _ = writeln!(
            wrap_cpp,
            "__attribute__((visibility(\"default\"))) void {init_sym}({}) noexcept {body}",
            init_cpp_params.join(", ")
        );
        let _ = writeln!(
            extern_decls,
            "@unsafe\n@extern(__cpp_wrap_lib, name = \"{init_sym}\", cc = .c)\n{init_sym} :: fn({})",
            init_ext_params.join(", ")
        );
        if !init_safe {
            ext_body.push_str("    @unsafe\n");
        }
        let _ = writeln!(
            ext_body,
            "    @inline\n    init :: fn({}) {{ unsafe {{ {init_sym}({}) }} }}",
            init_dark_params.join(", "),
            init_call_args.join(", ")
        );
        if !create_safe {
            ext_body.push_str("    @unsafe\n");
        }
        let _ = writeln!(
            ext_body,
            "    @inline\n    create :: fn({}) -> {dname} {{\n        ret_val := unsafe {{ mem.zeroed({dname}) }}\n        unsafe {{ {init_sym}({}) }}\n        return ret_val\n    }}",
            dark_params.join(", "),
            create_call_args.join(", ")
        );
    }

    // Detect `(const char*, size_t)` constructor (e.g., `std::string`, `std::string_view`)
    // so string containers can synthesize ergonomic `fromStr(s: str)`.
    if plans.len() == 2
        && matches!(plans[0].extern_ty.as_str(), "Ptr(i8)" | "Ptr(u8)")
        && matches!(plans[1].extern_ty.as_str(), "u64" | "usize")
    {
        return Some(CppStrCtorInfo {
            init_sym,
            is_nothrow: ctor.is_nothrow,
            ptr_is_i8: plans[0].extern_ty == "Ptr(i8)",
            len_is_u64: plans[1].extern_ty == "u64",
        });
    }
    None
}

/// Shared emitter for both C++ methods (indented inside `extend`) and C++ free functions (top-level).
#[allow(clippy::too_many_arguments)]
fn emit_trampoline_pair(
    sym: &str,
    label: &str,
    dark_fn_name: &str,
    indent: &str,
    unsafe_attr: &str,
    is_nothrow: bool,
    catch_exceptions: bool,
    cpp_call: &str,
    ret_plan: RetPlan,
    mut cpp_params: Vec<String>,
    mut ext_params: Vec<String>,
    dark_params: Vec<String>,
    mut call_args: Vec<String>,
    wrap_cpp: &mut String,
    extern_decls: &mut String,
    dark_out: &mut String,
) {
    let return_result = catch_exceptions && !is_nothrow;
    let i2 = format!("{indent}    ");

    match (return_result, ret_plan) {
        (false, RetPlan::Void) => {
            let body = wrap_cpp_exc_body(label, is_nothrow, false, &format!("{cpp_call};"));
            let _ = writeln!(
                wrap_cpp,
                "__attribute__((visibility(\"default\"))) void {sym}({}) noexcept {body}",
                cpp_params.join(", ")
            );
            let _ = writeln!(
                extern_decls,
                "@unsafe\n@extern(__cpp_wrap_lib, name = \"{sym}\", cc = .c)\n{sym} :: fn({})",
                ext_params.join(", ")
            );
            let _ = writeln!(
                dark_out,
                "{unsafe_attr}{indent}@inline\n{indent}{dark_fn_name} :: fn({}) {{ unsafe {{ {sym}({}) }} }}",
                dark_params.join(", "),
                call_args.join(", ")
            );
        }
        (true, RetPlan::Void) => {
            let body = wrap_cpp_exc_body(label, false, true, &format!("{cpp_call}; return true;"));
            let _ = writeln!(
                wrap_cpp,
                "__attribute__((visibility(\"default\"))) bool {sym}({}) noexcept {body}",
                cpp_params.join(", ")
            );
            let _ = writeln!(
                extern_decls,
                "@unsafe\n@extern(__cpp_wrap_lib, name = \"{sym}\", cc = .c)\n{sym} :: fn({}) -> bool",
                ext_params.join(", ")
            );
            let _ = writeln!(
                dark_out,
                "{unsafe_attr}{indent}@inline\n{indent}{dark_fn_name} :: fn({}) -> Result((), str) {{\n{i2}if unsafe {{ {sym}({}) }} {{ return .ok(()) }}\n{i2}return .err(unsafe {{ fromCStr(__dark_cpp_last_error()) }})\n{indent}}}",
                dark_params.join(", "),
                call_args.join(", ")
            );
        }
        (
            false,
            RetPlan::Direct {
                dark_ret_ty,
                extern_ret_ty,
                cpp_trampoline_ret_ty,
                cpp_wrap_prefix,
                cpp_wrap_suffix,
                ..
            },
        ) => {
            let body = wrap_cpp_exc_body(
                label,
                is_nothrow,
                false,
                &format!("return {cpp_wrap_prefix}{cpp_call}{cpp_wrap_suffix};"),
            );
            let _ = writeln!(
                wrap_cpp,
                "__attribute__((visibility(\"default\"))) {cpp_trampoline_ret_ty} {sym}({}) noexcept {body}",
                cpp_params.join(", ")
            );
            let _ = writeln!(
                extern_decls,
                "@unsafe\n@extern(__cpp_wrap_lib, name = \"{sym}\", cc = .c)\n{sym} :: fn({}) -> {extern_ret_ty}",
                ext_params.join(", ")
            );
            let _ = writeln!(
                dark_out,
                "{unsafe_attr}{indent}@inline\n{indent}{dark_fn_name} :: fn({}) -> {dark_ret_ty} = unsafe {{ {sym}({}) }}",
                dark_params.join(", "),
                call_args.join(", ")
            );
        }
        (
            true,
            RetPlan::Direct {
                dark_ret_ty,
                extern_ret_ty,
                cpp_trampoline_ret_ty,
                cpp_wrap_prefix,
                cpp_wrap_suffix,
                is_nonnull_ptr,
            },
        ) => {
            cpp_params.push(format!("{cpp_trampoline_ret_ty} *__out"));
            let body = wrap_cpp_exc_body(
                label,
                false,
                true,
                &format!("*__out = {cpp_wrap_prefix}{cpp_call}{cpp_wrap_suffix}; return true;"),
            );
            let _ = writeln!(
                wrap_cpp,
                "__attribute__((visibility(\"default\"))) bool {sym}({}) noexcept {body}",
                cpp_params.join(", ")
            );
            if is_nonnull_ptr {
                ext_params.push(format!("out_ptr: Ptr(Option({extern_ret_ty}))"));
                call_args.push("Ptr.of(ret_val)".to_owned());
                let _ = writeln!(
                    extern_decls,
                    "@unsafe\n@extern(__cpp_wrap_lib, name = \"{sym}\", cc = .c)\n{sym} :: fn({}) -> bool",
                    ext_params.join(", ")
                );
                let _ = writeln!(
                    dark_out,
                    "{unsafe_attr}{indent}@inline\n{indent}{dark_fn_name} :: fn({}) -> Result({dark_ret_ty}, str) {{\n{i2}ret_val: Option({dark_ret_ty}) = .none\n{i2}if unsafe {{ {sym}({}) }} {{\n{i2}    if ret_val is .some(p) {{ return .ok(p) }}\n{i2}}}\n{i2}return .err(unsafe {{ fromCStr(__dark_cpp_last_error()) }})\n{indent}}}",
                    dark_params.join(", "),
                    call_args.join(", ")
                );
            } else {
                ext_params.push(format!("out_ptr: Ptr({extern_ret_ty})"));
                call_args.push("Ptr.of(ret_val)".to_owned());
                let _ = writeln!(
                    extern_decls,
                    "@unsafe\n@extern(__cpp_wrap_lib, name = \"{sym}\", cc = .c)\n{sym} :: fn({}) -> bool",
                    ext_params.join(", ")
                );
                let _ = writeln!(
                    dark_out,
                    "{unsafe_attr}{indent}@inline\n{indent}{dark_fn_name} :: fn({}) -> Result({dark_ret_ty}, str) {{\n{i2}ret_val := mem.zeroInit({dark_ret_ty})\n{i2}if unsafe {{ {sym}({}) }} {{ return .ok(ret_val) }}\n{i2}return .err(unsafe {{ fromCStr(__dark_cpp_last_error()) }})\n{indent}}}",
                    dark_params.join(", "),
                    call_args.join(", ")
                );
            }
        }
        (false, RetPlan::OutPtr { dark_ret_ty, cpp_record_ty }) => {
            cpp_params.push("void *__out".to_owned());
            ext_params.push(format!("out_ptr: Ptr({dark_ret_ty})"));
            call_args.push("Ptr.of(ret_val)".to_owned());
            let body = wrap_cpp_exc_body(
                label,
                is_nothrow,
                false,
                &format!("::new (__out) {cpp_record_ty}({cpp_call});"),
            );
            let _ = writeln!(
                wrap_cpp,
                "__attribute__((visibility(\"default\"))) void {sym}({}) noexcept {body}",
                cpp_params.join(", ")
            );
            let _ = writeln!(
                extern_decls,
                "@unsafe\n@extern(__cpp_wrap_lib, name = \"{sym}\", cc = .c)\n{sym} :: fn({})",
                ext_params.join(", ")
            );
            let _ = writeln!(
                dark_out,
                "{unsafe_attr}{indent}@inline\n{indent}{dark_fn_name} :: fn({}) -> {dark_ret_ty} {{\n{i2}ret_val := unsafe {{ mem.zeroed({dark_ret_ty}) }}\n{i2}unsafe {{ {sym}({}) }}\n{i2}return ret_val\n{indent}}}",
                dark_params.join(", "),
                call_args.join(", ")
            );
        }
        (true, RetPlan::OutPtr { dark_ret_ty, cpp_record_ty }) => {
            cpp_params.push("void *__out".to_owned());
            ext_params.push(format!("out_ptr: Ptr({dark_ret_ty})"));
            call_args.push("Ptr.of(ret_val)".to_owned());
            let body = wrap_cpp_exc_body(
                label,
                false,
                true,
                &format!("::new (__out) {cpp_record_ty}({cpp_call}); return true;"),
            );
            let _ = writeln!(
                wrap_cpp,
                "__attribute__((visibility(\"default\"))) bool {sym}({}) noexcept {body}",
                cpp_params.join(", ")
            );
            let _ = writeln!(
                extern_decls,
                "@unsafe\n@extern(__cpp_wrap_lib, name = \"{sym}\", cc = .c)\n{sym} :: fn({}) -> bool",
                ext_params.join(", ")
            );
            let _ = writeln!(
                dark_out,
                "{unsafe_attr}{indent}@inline\n{indent}{dark_fn_name} :: fn({}) -> Result({dark_ret_ty}, str) {{\n{i2}ret_val := unsafe {{ mem.zeroed({dark_ret_ty}) }}\n{i2}if unsafe {{ {sym}({}) }} {{ return .ok(ret_val) }}\n{i2}mem.forget(move ret_val)\n{i2}return .err(unsafe {{ fromCStr(__dark_cpp_last_error()) }})\n{indent}}}",
                dark_params.join(", "),
                call_args.join(", ")
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_cpp_method(
    m: &CCppMethod,
    dname: &str,
    cpp_ty: &str,
    sym_pfx: &str,
    spec: &CImportSpec,
    maps: &CppNameMaps<'_>,
    wrap_cpp: &mut String,
    wrap_count: &mut usize,
    extern_decls: &mut String,
    ext_body: &mut String,
    seen_methods: &mut HashSet<String>,
) -> Option<String> {
    if m.variadic || !is_valid_ident(&m.name) {
        return None;
    }
    let mname = sanitize_ident(&m.name);
    if matches!(mname.as_str(), "new" | "create" | "delete" | "destroy" | "drop")
        || (!m.is_static && mname == "init")
    {
        return None;
    }
    let ret_plan = plan_ret(maps, &m.ret)?;
    let mut plans = Vec::with_capacity(m.params.len());
    let mut used = HashSet::new();
    used.insert("self".to_owned());
    used.insert("ret_val".to_owned());
    for (idx, p) in m.params.iter().enumerate() {
        let plan = plan_param(maps, p, idx, &mut used)?;
        plans.push(plan);
    }
    let sig_key = format!(
        "{}#{}#{}",
        if m.is_static { "S" } else { "I" },
        mname,
        plans.iter().map(|p| p.dedupe_ty.as_str()).collect::<Vec<_>>().join(",")
    );
    if !seen_methods.insert(sig_key) {
        return None;
    }

    let sym = format!("{sym_pfx}_m_{}", *wrap_count);
    *wrap_count += 1;

    let mut cpp_params = Vec::new();
    let mut ext_params = Vec::new();
    let mut dark_params = Vec::new();
    let mut call_args = Vec::new();

    if !m.is_static {
        if m.is_const {
            cpp_params.push("const void *__self".to_owned());
            dark_params.push("in self".to_owned());
        } else {
            cpp_params.push("void *__self".to_owned());
            dark_params.push("inout self".to_owned());
        }
        ext_params.push(format!("self_ptr: Ptr({dname})"));
        call_args.push("Ptr.of(self)".to_owned());
    }

    for (i, p) in plans.iter().enumerate() {
        cpp_params.push(format!("{} __p{i}", p.cpp_trampoline_param_ty));
        ext_params.push(format!("{}: {}", p.dark_name, p.extern_ty));
        dark_params.push(format!("{}: {}", p.dark_name, p.dark_sig_ty));
        call_args.push(p.dark_call_arg.clone());
    }

    let cpp_fwd_args: Vec<&str> = plans.iter().map(|p| p.cpp_forward_expr.as_str()).collect();
    let cpp_call = if m.is_static {
        format!("{cpp_ty}::{}({})", m.name, cpp_fwd_args.join(", "))
    } else if m.is_const {
        format!("static_cast<const {cpp_ty} *>(__self)->{}({})", m.name, cpp_fwd_args.join(", "))
    } else {
        format!("static_cast<{cpp_ty} *>(__self)->{}({})", m.name, cpp_fwd_args.join(", "))
    };

    let is_safe = is_safe_item(spec, &[&m.name, &mname, &format!("{dname}.{mname}")]);
    let unsafe_attr = if is_safe { "" } else { "    @unsafe\n" };
    let label = format!("{cpp_ty}::{}", m.name);

    emit_trampoline_pair(
        &sym,
        &label,
        &mname,
        "    ",
        unsafe_attr,
        m.is_nothrow,
        spec.catch_exceptions,
        &cpp_call,
        ret_plan,
        cpp_params,
        ext_params,
        dark_params,
        call_args,
        wrap_cpp,
        extern_decls,
        ext_body,
    );
    Some(mname)
}

/// Swift-style automatic synthesis for contiguous C++ containers (`std::vector`, `std::string`,
/// `std::array`, `std::span`, `std::string_view`, or any user C++ class exposing 0-arg `data() -> T*`
/// and `size() -> Int`):
/// - `len()`, `isEmpty()`, zero-copy `asSlice()` (plus `asStr()` & `fromStr()` for `i8`/`u8` buffers)
/// - `extend ClassName: Index` (`v[i]` and `v[i] = x` when non-const `data()` exists)
/// - `extend ClassName: Shaped` (automatically unlocks native `for x in v` via `std.core.iter`!)
/// - `extend ClassName: View(Slice(Elem))` (and `View(str)` for char/byte string containers)
#[allow(clippy::too_many_arguments)]
fn emit_cpp_container_traits(
    r: &CRecord,
    dname: &str,
    cpp_ty: &str,
    sym_pfx: &str,
    spec: &CImportSpec,
    maps: &CppNameMaps<'_>,
    str_ctor: Option<&CppStrCtorInfo>,
    existing_methods: &HashSet<String>,
    wrap_cpp: &mut String,
    wrap_count: &mut usize,
    extern_decls: &mut String,
    ext_body: &mut String,
    extra_trait_impls: &mut String,
) {
    // 1. Detect 0-arg `size() -> Int`
    let has_size = r.methods.iter().any(|m| {
        !m.is_static
            && m.name == "size"
            && m.params.is_empty()
            && !m.variadic
            && matches!(m.ret, CType::Int { .. })
    });
    if !has_size {
        return;
    }

    // 2. Detect 0-arg `data() -> T*` (non-void element type)
    let mut elem_ty: Option<String> = None;
    let mut has_mut_data = false;
    let mut has_nonconst_data_method = false;
    let mut has_const_data = false;
    for m in &r.methods {
        if m.is_static || m.name != "data" || !m.params.is_empty() || m.variadic {
            continue;
        }
        let CType::Ptr { is_const: ptr_is_const, pointee } = &m.ret else {
            continue;
        };
        if matches!(pointee.as_ref(), CType::Void) {
            continue;
        }
        let Some(dt) = maps.dark_field_type(pointee) else {
            continue;
        };
        if elem_ty.is_none() {
            elem_ty = Some(dt);
        }
        if !*ptr_is_const {
            has_mut_data = true;
            if !m.is_const {
                has_nonconst_data_method = true;
            }
        }
        if m.is_const {
            has_const_data = true;
        }
    }
    let Some(elem_ty) = elem_ty else {
        return;
    };
    if !has_mut_data && !has_const_data {
        return;
    }

    // 3. Emit tiny `noexcept` bitcode trampolines (100% inlined by LLVM LTO)
    let size_sym = format!("{sym_pfx}_csize_{}", *wrap_count);
    *wrap_count += 1;
    let _ = writeln!(
        wrap_cpp,
        "__attribute__((visibility(\"default\"))) std::size_t {size_sym}(const void *__self) noexcept {{ return static_cast<std::size_t>(static_cast<const {cpp_ty} *>(__self)->size()); }}"
    );
    let _ = writeln!(
        extern_decls,
        "@unsafe\n@extern(__cpp_wrap_lib, name = \"{size_sym}\", cc = .c)\n{size_sym} :: fn(self_ptr: Ptr({dname})) -> usize"
    );

    let data_sym = format!("{sym_pfx}_cdata_{}", *wrap_count);
    *wrap_count += 1;
    if has_nonconst_data_method {
        let _ = writeln!(
            wrap_cpp,
            "__attribute__((visibility(\"default\"))) void *{data_sym}(void *__self) noexcept {{ return const_cast<void *>(static_cast<const void *>(static_cast<{cpp_ty} *>(__self)->data())); }}"
        );
    } else {
        let _ = writeln!(
            wrap_cpp,
            "__attribute__((visibility(\"default\"))) void *{data_sym}(const void *__self) noexcept {{ return const_cast<void *>(static_cast<const void *>(static_cast<const {cpp_ty} *>(__self)->data())); }}"
        );
    }
    let _ = writeln!(
        extern_decls,
        "@unsafe\n@extern(__cpp_wrap_lib, name = \"{data_sym}\", cc = .c)\n{data_sym} :: fn(self_ptr: Ptr({dname})) -> Ptr({elem_ty})"
    );

    // 4. Synthesize safe, idiomatic container methods inside `extend {dname}`
    if !existing_methods.contains("len") {
        let _ = writeln!(
            ext_body,
            "    @inline\n    len :: fn(in self) -> usize = unsafe {{ {size_sym}(Ptr.of(self)) }}"
        );
    }
    if !existing_methods.contains("isEmpty") {
        let _ = writeln!(
            ext_body,
            "    @inline\n    isEmpty :: fn(in self) -> bool = unsafe {{ {size_sym}(Ptr.of(self)) }} == 0usize"
        );
    }
    let emitted_as_slice = !existing_methods.contains("asSlice");
    if emitted_as_slice {
        let _ = writeln!(
            ext_body,
            "    @inline\n    asSlice :: fn(in self) -> Slice({elem_ty}) {{\n        n := unsafe {{ {size_sym}(Ptr.of(self)) }}\n        if n == 0usize {{ return Slice({elem_ty}).empty() }}\n        return unsafe {{ Slice({elem_ty}).fromRaw({data_sym}(Ptr.of(self)), n) }}\n    }}"
        );
    }

    let is_byte_str = matches!(elem_ty.as_str(), "i8" | "u8");
    let emitted_as_str = is_byte_str && !existing_methods.contains("asStr");
    if emitted_as_str {
        let cast_suffix = if elem_ty == "i8" { ".cast(u8)" } else { "" };
        let _ = writeln!(
            ext_body,
            "    @inline\n    asStr :: fn(in self) -> str {{\n        n := unsafe {{ {size_sym}(Ptr.of(self)) }}\n        if n == 0usize {{ return \"\" }}\n        return unsafe {{ str.fromBytesUnchecked(Slice(u8).fromRaw({data_sym}(Ptr.of(self)){cast_suffix}, n)) }}\n    }}"
        );
    }

    if is_byte_str
        && !existing_methods.contains("fromStr")
        && let Some(sc) = str_ctor
    {
        let from_str_safe = is_safe_item(spec, &["fromStr", &format!("{dname}.fromStr")]);
        if !from_str_safe {
            ext_body.push_str("    @unsafe\n");
        }
        let ptr_expr = if sc.ptr_is_i8 {
            "s.asBytes().asPtr().cast(i8)"
        } else {
            "s.asBytes().asPtr()"
        };
        let len_expr = if sc.len_is_u64 { "s.len().to(u64)" } else { "s.len()" };
        if spec.catch_exceptions && !sc.is_nothrow {
            let _ = writeln!(
                ext_body,
                "    @inline\n    fromStr :: fn(s: str) -> Result({dname}, str) {{\n        ret_val := unsafe {{ mem.zeroed({dname}) }}\n        if unsafe {{ {}(Ptr.of(ret_val), {ptr_expr}, {len_expr}) }} {{ return .ok(ret_val) }}\n        mem.forget(move ret_val)\n        return .err(unsafe {{ fromCStr(__dark_cpp_last_error()) }})\n    }}",
                sc.init_sym
            );
        } else {
            let _ = writeln!(
                ext_body,
                "    @inline\n    fromStr :: fn(s: str) -> {dname} {{\n        ret_val := unsafe {{ mem.zeroed({dname}) }}\n        unsafe {{ {}(Ptr.of(ret_val), {ptr_expr}, {len_expr}) }}\n        return ret_val\n    }}",
                sc.init_sym
            );
        }
    }

    // 5. Trait conformances: `Index`, `Shaped` (unlocks `for x in v`), `View(Slice(Elem))`, `View(str)`
    if has_mut_data {
        let _ = writeln!(
            extra_trait_impls,
            "extend {dname}: Index {{\n    @inline\n    index :: fn($m self, i: usize) -> m {elem_ty} where m != .move {{\n        assert(i < unsafe {{ {size_sym}(Ptr.of(self)) }}, \"C++ container index out of bounds\")\n        return unsafe {{ {data_sym}(Ptr.of(self)).add(i).* }}\n    }}\n}}"
        );
    } else {
        let _ = writeln!(
            extra_trait_impls,
            "extend {dname}: Index {{\n    @inline\n    index :: fn(in self, i: usize) -> in {elem_ty} {{\n        assert(i < unsafe {{ {size_sym}(Ptr.of(self)) }}, \"C++ container index out of bounds\")\n        return unsafe {{ {data_sym}(Ptr.of(self)).add(i).* }}\n    }}\n}}"
        );
    }

    let _ = writeln!(
        extra_trait_impls,
        "extend {dname}: Shaped {{\n    Rank :: 1\n    @inline(.always)\n    shape :: fn(in self) -> FixedArray(usize, 1) = [unsafe {{ {size_sym}(Ptr.of(self)) }}]\n}}"
    );

    if emitted_as_slice {
        if has_mut_data {
            let _ = writeln!(
                extra_trait_impls,
                "extend {dname}: View(Slice({elem_ty})) {{\n    @inline(.always)\n    asView :: fn($m self) -> Slice({elem_ty}) where m != .move = self.asSlice()\n}}"
            );
        } else {
            let _ = writeln!(
                extra_trait_impls,
                "extend {dname}: View(Slice({elem_ty})) {{\n    @inline(.always)\n    asView :: fn(in self) -> Slice({elem_ty}) = self.asSlice()\n}}"
            );
        }
    }

    if emitted_as_str {
        let _ = writeln!(
            extra_trait_impls,
            "extend {dname}: View(str) {{\n    @inline(.always)\n    asView :: fn(in self) -> str = self.asStr()\n}}"
        );
    }
}

/// Synthesizes ergonomic Dark helpers for `swift::String` (`SwiftString`) in `use @swift(...)` modules:
/// - `SwiftString.fromStr(s: str) -> SwiftString` (constructs a real Swift `String` from UTF-8 bytes)
/// - `s.len() -> usize` / `s.isEmpty() -> bool` (exact UTF-8 byte count)
/// - `s.eqStr(other: str) -> bool` (compares UTF-8 bytes directly against any Dark `str`)
/// - `s.copyBytes(dst: Ptr(u8), cap: usize) -> usize` (copies NUL-terminated UTF-8 into `dst`)
#[allow(clippy::too_many_arguments)]
fn emit_swift_string_helpers(
    dname: &str,
    cpp_ty: &str,
    sym_pfx: &str,
    spec: &CImportSpec,
    existing_methods: &HashSet<String>,
    wrap_cpp: &mut String,
    wrap_count: &mut usize,
    extern_decls: &mut String,
    ext_body: &mut String,
) {
    let from_sym = format!("{sym_pfx}_swstr_from_{}", *wrap_count);
    *wrap_count += 1;
    let len_sym = format!("{sym_pfx}_swstr_len_{}", *wrap_count);
    *wrap_count += 1;
    let eq_sym = format!("{sym_pfx}_swstr_eq_{}", *wrap_count);
    *wrap_count += 1;
    let copy_sym = format!("{sym_pfx}_swstr_copy_{}", *wrap_count);
    *wrap_count += 1;

    let _ = writeln!(
        wrap_cpp,
        "__attribute__((visibility(\"default\"))) void {from_sym}(void *__slot, const void *__p, std::size_t __n) noexcept {{ std::string __tmp(static_cast<const char *>(__p), __n); ::new (__slot) {cpp_ty}(__tmp); }}"
    );
    let _ = writeln!(
        wrap_cpp,
        "__attribute__((visibility(\"default\"))) std::size_t {len_sym}(const void *__self) noexcept {{ std::string __s = static_cast<std::string>(*static_cast<const {cpp_ty} *>(__self)); return __s.size(); }}"
    );
    let _ = writeln!(
        wrap_cpp,
        "__attribute__((visibility(\"default\"))) bool {eq_sym}(const void *__self, const void *__p, std::size_t __n) noexcept {{ std::string __s = static_cast<std::string>(*static_cast<const {cpp_ty} *>(__self)); return __s.size() == __n && (__n == 0 || std::memcmp(__s.data(), __p, __n) == 0); }}"
    );
    let _ = writeln!(
        wrap_cpp,
        "__attribute__((visibility(\"default\"))) std::size_t {copy_sym}(const void *__self, void *__dst, std::size_t __cap) noexcept {{ std::string __s = static_cast<std::string>(*static_cast<const {cpp_ty} *>(__self)); if (__cap == 0) return __s.size(); std::size_t __n = __s.size() < (__cap - 1) ? __s.size() : (__cap - 1); if (__n > 0) std::memcpy(__dst, __s.data(), __n); static_cast<char *>(__dst)[__n] = '\\0'; return __n; }}"
    );

    let _ = writeln!(
        extern_decls,
        "@unsafe\n@extern(__cpp_wrap_lib, name = \"{from_sym}\", cc = .c)\n{from_sym} :: fn(slot: Ptr({dname}), p: Ptr(u8), n: usize)"
    );
    let _ = writeln!(
        extern_decls,
        "@unsafe\n@extern(__cpp_wrap_lib, name = \"{len_sym}\", cc = .c)\n{len_sym} :: fn(self_ptr: Ptr({dname})) -> usize"
    );
    let _ = writeln!(
        extern_decls,
        "@unsafe\n@extern(__cpp_wrap_lib, name = \"{eq_sym}\", cc = .c)\n{eq_sym} :: fn(self_ptr: Ptr({dname}), p: Ptr(u8), n: usize) -> bool"
    );
    let _ = writeln!(
        extern_decls,
        "@unsafe\n@extern(__cpp_wrap_lib, name = \"{copy_sym}\", cc = .c)\n{copy_sym} :: fn(self_ptr: Ptr({dname}), dst: Ptr(u8), cap: usize) -> usize"
    );

    let from_safe = is_safe_item(spec, &["fromStr", &format!("{dname}.fromStr")]);
    if !from_safe {
        ext_body.push_str("    @unsafe\n");
    }
    let _ = writeln!(
        ext_body,
        "    @inline\n    fromStr :: fn(s: str) -> {dname} {{\n        ret_val := unsafe {{ mem.zeroed({dname}) }}\n        unsafe {{ {from_sym}(Ptr.of(ret_val), s.asBytes().asPtr(), s.len()) }}\n        return ret_val\n    }}"
    );
    if !existing_methods.contains("len") {
        let _ = writeln!(
            ext_body,
            "    @inline\n    len :: fn(in self) -> usize = unsafe {{ {len_sym}(Ptr.of(self)) }}"
        );
    }
    if !existing_methods.contains("isEmpty") {
        let _ = writeln!(
            ext_body,
            "    @inline\n    isEmpty :: fn(in self) -> bool = unsafe {{ {len_sym}(Ptr.of(self)) }} == 0usize"
        );
    }
    let _ = writeln!(
        ext_body,
        "    @inline\n    eqStr :: fn(in self, other: str) -> bool = unsafe {{ {eq_sym}(Ptr.of(self), other.asBytes().asPtr(), other.len()) }}"
    );
    let _ = writeln!(
        ext_body,
        "    @inline\n    @unsafe\n    copyBytes :: fn(in self, dst: Ptr(u8), cap: usize) -> usize = unsafe {{ {copy_sym}(Ptr.of(self), dst, cap) }}"
    );
}

/// Synthesizes ergonomic Dark container & optional bridges for `swift::Array<T>` and `swift::Optional<T>`:
/// - `swift::Array<T>`: `len()`, `isEmpty()`, `get(i)`, `extend T: Shaped`, `extend T: IndexedIterator` (unlocks `for x in arr`)
/// - `swift::Optional<T>`: `toOption(in self) -> Option(Elem)`
#[allow(clippy::too_many_arguments)]
fn emit_swift_collection_helpers(
    r: &CRecord,
    dname: &str,
    cpp_ty: &str,
    sym_pfx: &str,
    maps: &CppNameMaps<'_>,
    existing_methods: &HashSet<String>,
    wrap_cpp: &mut String,
    wrap_count: &mut usize,
    extern_decls: &mut String,
    ext_body: &mut String,
    extra_trait_impls: &mut String,
) {
    // 1. Detect `swift::Array<T>`: has 0-arg `getCount() -> Int` and 1-arg `append(const T&)`
    let has_get_count = r.methods.iter().any(|m| {
        !m.is_static && m.name == "getCount" && m.params.is_empty() && matches!(m.ret, CType::Int { .. })
    });
    let append_elem = r.methods.iter().find_map(|m| {
        if m.is_static || m.name != "append" || m.params.len() != 1 {
            return None;
        }
        let inner = match &m.params[0].ty {
            CType::Ref { pointee, .. } => pointee.as_ref(),
            other => other,
        };
        if matches!(inner, CType::Bool | CType::Int { .. } | CType::Float { .. }) {
            let dty = maps.dark_field_type(inner)?;
            let cty = maps.cpp_type_spelling(inner)?;
            Some((dty, cty))
        } else {
            None
        }
    });

    if has_get_count && let Some((elem_dty, elem_cty)) = append_elem {
        let len_sym = format!("{sym_pfx}_swarr_len_{}", *wrap_count);
        *wrap_count += 1;
        let get_sym = format!("{sym_pfx}_swarr_get_{}", *wrap_count);
        *wrap_count += 1;

        let _ = writeln!(
            wrap_cpp,
            "__attribute__((visibility(\"default\"))) std::size_t {len_sym}(const void *__self) noexcept {{ return static_cast<std::size_t>(static_cast<const {cpp_ty} *>(__self)->getCount()); }}"
        );
        let _ = writeln!(
            wrap_cpp,
            "__attribute__((visibility(\"default\"))) {elem_cty} {get_sym}(const void *__self, std::size_t __i) noexcept {{ return (*static_cast<const {cpp_ty} *>(__self))[static_cast<std::ptrdiff_t>(__i)]; }}"
        );
        let _ = writeln!(
            extern_decls,
            "@unsafe\n@extern(__cpp_wrap_lib, name = \"{len_sym}\", cc = .c)\n{len_sym} :: fn(self_ptr: Ptr({dname})) -> usize"
        );
        let _ = writeln!(
            extern_decls,
            "@unsafe\n@extern(__cpp_wrap_lib, name = \"{get_sym}\", cc = .c)\n{get_sym} :: fn(self_ptr: Ptr({dname}), idx: usize) -> {elem_dty}"
        );
        if !existing_methods.contains("len") {
            let _ = writeln!(
                ext_body,
                "    @inline\n    len :: fn(in self) -> usize = unsafe {{ {len_sym}(Ptr.of(self)) }}"
            );
        }
        if !existing_methods.contains("isEmpty") {
            let _ = writeln!(
                ext_body,
                "    @inline\n    isEmpty :: fn(in self) -> bool = unsafe {{ {len_sym}(Ptr.of(self)) }} == 0usize"
            );
        }
        if !existing_methods.contains("get") {
            let _ = writeln!(
                ext_body,
                "    @inline\n    get :: fn(in self, i: usize) -> {elem_dty} {{\n        assert(i < unsafe {{ {len_sym}(Ptr.of(self)) }}, \"Swift Array index out of bounds\")\n        return unsafe {{ {get_sym}(Ptr.of(self), i) }}\n    }}"
            );
        }
        let _ = writeln!(
            extra_trait_impls,
            "extend {dname}: Shaped {{\n    Rank :: 1\n    @inline(.always)\n    shape :: fn(in self) -> FixedArray(usize, 1) = [unsafe {{ {len_sym}(Ptr.of(self)) }}]\n}}"
        );
        let _ = writeln!(
            extra_trait_impls,
            "extend {dname}: IndexedIterator {{\n    Elem :: {elem_dty}\n    @inline\n    at :: fn(in self, i: usize) -> {elem_dty} {{\n        assert(i < unsafe {{ {len_sym}(Ptr.of(self)) }}, \"Swift Array index out of bounds\")\n        return unsafe {{ {get_sym}(Ptr.of(self), i) }}\n    }}\n}}"
        );
        return;
    }

    // 2. Detect `swift::Optional<T>`: has 0-arg `isSome() -> bool` and 0-arg `get() -> T`
    let has_is_some = r.methods.iter().any(|m| {
        !m.is_static && m.name == "isSome" && m.params.is_empty() && matches!(m.ret, CType::Bool)
    });
    let opt_elem = r.methods.iter().find_map(|m| {
        if m.is_static || m.name != "get" || !m.params.is_empty() {
            return None;
        }
        maps.dark_field_type(&m.ret)
    });
    if has_is_some
        && let Some(elem_dty) = opt_elem
        && !existing_methods.contains("toOption")
    {
        let _ = writeln!(
            ext_body,
            "    @inline\n    toOption :: fn(in self) -> Option({elem_dty}) {{\n        if unsafe {{ self.isSome() }} {{ return .some(unsafe {{ self.get() }}) }}\n        return .none\n    }}"
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_cpp_free_fn(
    f: &CFunction,
    dname: &str,
    sym_pfx: &str,
    spec: &CImportSpec,
    maps: &CppNameMaps<'_>,
    wrap_cpp: &mut String,
    wrap_count: &mut usize,
    extern_decls: &mut String,
    fn_decls: &mut String,
    seen_free_sigs: &mut HashSet<String>,
) {
    let Some(ret_plan) = plan_ret(maps, &f.ret) else {
        return;
    };
    let mut plans = Vec::with_capacity(f.params.len());
    let mut used = HashSet::new();
    used.insert("ret_val".to_owned());
    for (idx, p) in f.params.iter().enumerate() {
        let Some(plan) = plan_param(maps, p, idx, &mut used) else {
            return;
        };
        plans.push(plan);
    }
    let sig_key = format!(
        "{dname}#{}",
        plans.iter().map(|p| p.dedupe_ty.as_str()).collect::<Vec<_>>().join(",")
    );
    if !seen_free_sigs.insert(sig_key) {
        return;
    }

    let is_safe = is_safe_item(spec, &[&f.name, dname]);
    let unsafe_attr = if is_safe { "" } else { "@unsafe\n" };

    // Fast path: direct Itanium-mangled C++ symbol call for `noexcept` / `extern "C"` functions!
    if can_direct_call_cpp_fn(f, spec) {
        let dark_params: Vec<String> = plans.iter().map(|p| format!("{}: {}", p.dark_name, p.extern_ty)).collect();
        match ret_plan {
            RetPlan::Void => {
                let _ = writeln!(
                    fn_decls,
                    "{unsafe_attr}@extern(__c_lib, name = \"{}\", cc = .c)\n{dname} :: fn({})",
                    escape_dark_str(&f.symbol),
                    dark_params.join(", ")
                );
                return;
            }
            RetPlan::Direct { extern_ret_ty, .. } => {
                let _ = writeln!(
                    fn_decls,
                    "{unsafe_attr}@extern(__c_lib, name = \"{}\", cc = .c)\n{dname} :: fn({}) -> {extern_ret_ty}",
                    escape_dark_str(&f.symbol),
                    dark_params.join(", ")
                );
                return;
            }
            RetPlan::OutPtr { .. } => {}
        }
    }

    let sym = format!("{sym_pfx}_fn_{}", *wrap_count);
    *wrap_count += 1;

    let cpp_callee = if f.cpp_name.is_empty() { f.name.as_str() } else { f.cpp_name.as_str() };
    let cpp_params: Vec<String> = plans
        .iter()
        .enumerate()
        .map(|(i, p)| format!("{} __p{i}", p.cpp_trampoline_param_ty))
        .collect();
    let ext_params: Vec<String> = plans.iter().map(|p| format!("{}: {}", p.dark_name, p.extern_ty)).collect();
    let dark_params: Vec<String> = plans.iter().map(|p| format!("{}: {}", p.dark_name, p.dark_sig_ty)).collect();
    let call_args: Vec<String> = plans.iter().map(|p| p.dark_call_arg.clone()).collect();
    let cpp_fwd_args: Vec<&str> = plans.iter().map(|p| p.cpp_forward_expr.as_str()).collect();
    let cpp_call = format!("{cpp_callee}({})", cpp_fwd_args.join(", "));

    emit_trampoline_pair(
        &sym,
        cpp_callee,
        dname,
        "",
        unsafe_attr,
        f.is_nothrow,
        spec.catch_exceptions,
        &cpp_call,
        ret_plan,
        cpp_params,
        ext_params,
        dark_params,
        call_args,
        wrap_cpp,
        extern_decls,
        fn_decls,
    );
}

/// Emits C++ trampolines in-process to a content-hash-cached LLVM bitcode (`.bc`) file via Clang's
/// `EmitBCAction`, alongside a `.bc.libs` sidecar listing any required native libraries (`c++` / user `.dylib`).
fn compile_cpp_bitcode(spec: &CImportSpec, wrapper_src: &str) -> Result<String, String> {
    let mut hasher = DefaultHasher::new();
    wrapper_src.hash(&mut hasher);
    spec.include_dirs.hash(&mut hasher);
    spec.defines.hash(&mut hasher);
    spec.library.hash(&mut hasher);
    spec.std.hash(&mut hasher);
    let hash = hasher.finish();

    let cache_dir: PathBuf = std::env::temp_dir().join("dark_cpp_bc_cache");
    let _ = std::fs::create_dir_all(&cache_dir);
    let bc_path = cache_dir.join(format!("dark_cpp_{hash:016x}.bc"));

    if !bc_path.exists() {
        emit_bitcode_in_process(spec, "dark_cpp_wrap.cpp", wrapper_src, &bc_path)?;
    }

    // Write `.bc.libs` sidecar so AOT, ORC JIT, and bare-VM fallback automatically resolve linked C++ libraries.
    let mut libs = Vec::new();
    let default_lib = if cfg!(target_os = "macos") { "c++" } else { "stdc++" };
    libs.push(default_lib.to_owned());
    if spec.swift_module.is_some() {
        libs.push("swiftCore".to_owned());
    }
    for fw in &spec.frameworks {
        let entry = format!("framework:{fw}");
        if !libs.contains(&entry) {
            libs.push(entry);
        }
    }
    if let Some(lib) = &spec.library {
        let p = Path::new(lib);
        let entry = if p.exists() {
            std::fs::canonicalize(p)
                .unwrap_or_else(|_| p.to_path_buf())
                .to_string_lossy()
                .into_owned()
        } else {
            lib.clone()
        };
        if !libs.contains(&entry) {
            libs.push(entry);
        }
    }
    let sidecar = format!("{}.libs", bc_path.display());
    if !Path::new(&sidecar).exists() {
        let _ = std::fs::write(&sidecar, libs.join("\n"));
    }

    Ok(bc_path.to_string_lossy().into_owned())
}
