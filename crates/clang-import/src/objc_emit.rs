//! Objective-C AST -> Dark code emitter (`use @objc(...)`).
//!
//! Emits idiomatic Dark bindings for Objective-C `@interface` classes, `@protocol` interfaces,
//! categories, properties, `NS_ENUM`/`NS_OPTIONS`, C structs, and C functions, backed by cached
//! `-fobjc-arc` LLVM bitcode (`.bc`) trampolines for cross-language LTO inlining and seamless
//! ARC -> Dark `@drop` memory management.

use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};

use crate::emit::{
    escape_dark_str, int_type_name, is_valid_ident, sanitize_ident,
    strip_and_sanitize, translate_function_macro, translate_object_macro,
};

fn is_safe_item(spec: &CImportSpec, names: &[&str]) -> bool {
    if spec.safe_all {
        return true;
    }
    names.iter().any(|n| spec.safe_fns.iter().any(|s| s == n))
}
use crate::{
    CEnum, CFunction, CImportSpec, CObjCClass, CObjCMethod, CParam, CRecord, CType, CUnit,
    build_virtual_tu, emit_bitcode_in_process,
};

struct ObjCNameMaps<'a> {
    records: HashMap<&'a str, String>,
    record_c_spelling: HashMap<&'a str, String>,
    enums: HashMap<&'a str, String>,
    objc_handles: HashMap<String, (String, bool)>, // ObjC name -> (Dark name, is_protocol)
    nullable_ptrs: bool,
}

impl<'a> ObjCNameMaps<'a> {
    fn dark_field_type(&self, ty: &CType) -> Option<String> {
        match ty {
            CType::Void => Some("()".to_owned()),
            CType::Bool => Some("bool".to_owned()),
            CType::Int { bits, signed, .. } => int_type_name(*bits, *signed).map(str::to_owned),
            CType::Float { bits: 32 } => Some("f32".to_owned()),
            CType::Float { bits: 64 } => Some("f64".to_owned()),
            CType::Float { .. } => None,
            CType::OpaquePtr { .. } => Some(if self.nullable_ptrs {
                "Option(Ptr(u8))".to_owned()
            } else {
                "Ptr(u8)".to_owned()
            }),
            CType::Ptr { pointee, .. } => {
                let ptr_ty = match pointee.as_ref() {
                    CType::Void => "Ptr(u8)".to_owned(),
                    CType::FnPtr { .. } | CType::OpaquePtr { .. } => "Ptr(u8)".to_owned(),
                    CType::ObjCObject { .. } | CType::ObjCId | CType::ObjCClass | CType::ObjCSel => {
                        "Ptr(u8)".to_owned()
                    }
                    _ => match self.dark_field_type(pointee) {
                        Some(inner) if inner != "()" => format!("Ptr({inner})"),
                        _ => "Ptr(u8)".to_owned(),
                    },
                };
                Some(if self.nullable_ptrs { format!("Option({ptr_ty})") } else { ptr_ty })
            }
            CType::Array { len, elem } => {
                let inner = self.dark_field_type(elem)?;
                Some(format!("FixedArray({inner}, {len})"))
            }
            CType::Record { name, .. } => self.records.get(name.as_str()).cloned(),
            CType::Enum { name, bits, signed } => {
                if let Some(dname) = self.enums.get(name.as_str()) {
                    Some(dname.clone())
                } else {
                    int_type_name(*bits, *signed).map(str::to_owned)
                }
            }
            CType::ObjCObject { name, .. } => {
                self.objc_handles.get(name.as_str()).map(|(d, _)| d.clone()).or_else(|| Some("ObjCId".to_owned()))
            }
            CType::ObjCId => Some("ObjCId".to_owned()),
            CType::ObjCClass => Some("ObjCClass".to_owned()),
            CType::ObjCSel => Some("ObjCSel".to_owned()),
            CType::FnPtr { .. } | CType::Ref { .. } | CType::OpaqueSized { .. } | CType::ObjCBlock { .. } => None,
        }
    }

    fn c_type_spelling(&self, ty: &CType) -> Option<String> {
        match ty {
            CType::Void => Some("void".to_owned()),
            CType::Bool => Some("BOOL".to_owned()),
            CType::Int { bits, signed, is_char, is_long } => {
                if *is_char && *bits == 8 {
                    return Some("char".to_owned());
                }
                if *is_long {
                    return Some(if *signed { "long".to_owned() } else { "unsigned long".to_owned() });
                }
                match (*bits, *signed) {
                    (8, true) => Some("int8_t".to_owned()),
                    (8, false) => Some("uint8_t".to_owned()),
                    (16, true) => Some("int16_t".to_owned()),
                    (16, false) => Some("uint16_t".to_owned()),
                    (32, true) => Some("int32_t".to_owned()),
                    (32, false) => Some("uint32_t".to_owned()),
                    (64, true) => Some("int64_t".to_owned()),
                    (64, false) => Some("uint64_t".to_owned()),
                    _ => None,
                }
            }
            CType::Float { bits: 32 } => Some("float".to_owned()),
            CType::Float { bits: 64 } => Some("double".to_owned()),
            CType::Float { .. } => None,
            CType::Ptr { is_const, pointee } => {
                let inner = match pointee.as_ref() {
                    CType::Void => "void".to_owned(),
                    _ => self.c_type_spelling(pointee).unwrap_or_else(|| "void".to_owned()),
                };
                if *is_const {
                    Some(format!("const {inner} *"))
                } else {
                    Some(format!("{inner} *"))
                }
            }
            CType::OpaquePtr { is_const } => {
                Some(if *is_const { "const void *".to_owned() } else { "void *".to_owned() })
            }
            CType::Record { name, .. } => self.record_c_spelling.get(name.as_str()).cloned(),
            CType::Enum { bits, signed, .. } => match (*bits, *signed) {
                (8, true) => Some("int8_t".to_owned()),
                (8, false) => Some("uint8_t".to_owned()),
                (16, true) => Some("int16_t".to_owned()),
                (16, false) => Some("uint16_t".to_owned()),
                (32, true) => Some("int32_t".to_owned()),
                (32, false) => Some("uint32_t".to_owned()),
                (64, true) => Some("int64_t".to_owned()),
                (64, false) => Some("uint64_t".to_owned()),
                _ => None,
            },
            CType::ObjCObject { name, is_protocol } => {
                if *is_protocol {
                    Some(format!("id<{name}>"))
                } else {
                    Some(format!("{name} *"))
                }
            }
            CType::ObjCId => Some("id".to_owned()),
            CType::ObjCClass => Some("Class".to_owned()),
            CType::ObjCSel => Some("SEL".to_owned()),
            CType::FnPtr { .. } | CType::Ref { .. } | CType::Array { .. } | CType::OpaqueSized { .. } | CType::ObjCBlock { .. } => None,
        }
    }
}

struct ObjCParamPlan {
    dark_name: String,
    dark_sig_ty: String,
    extern_ty: String,
    dark_call_arg: String,
    c_trampoline_param_ty: String,
    objc_forward_expr: String,
    dedupe_ty: String,
}

/// Returns `true` iff `ty` is an Objective-C `NSError * _Nullable *` out-parameter (`NSError **`).
fn is_nserror_out_param(ty: &CType) -> bool {
    matches!(
        ty,
        CType::Ptr { is_const: false, pointee }
            if matches!(pointee.as_ref(), CType::ObjCObject { name, .. } if name == "NSError")
    )
}

fn plan_objc_param(
    maps: &ObjCNameMaps<'_>,
    p: &CParam,
    idx: usize,
    used_names: &mut HashSet<String>,
) -> Option<ObjCParamPlan> {
    let raw = if is_valid_ident(&p.name) {
        let stripped = p.name.trim_start_matches('_');
        if !stripped.is_empty() && is_valid_ident(stripped) {
            sanitize_ident(stripped)
        } else {
            format!("arg{idx}")
        }
    } else {
        format!("arg{idx}")
    };
    let mut pname = raw;
    while !used_names.insert(pname.clone()) {
        pname.push('_');
    }

    match &p.ty {
        CType::Bool => Some(ObjCParamPlan {
            dark_sig_ty: "bool".to_owned(),
            extern_ty: "bool".to_owned(),
            dark_call_arg: pname.clone(),
            c_trampoline_param_ty: "bool".to_owned(),
            objc_forward_expr: format!("(__p{idx} ? YES : NO)"),
            dedupe_ty: "bool".to_owned(),
            dark_name: pname,
        }),
        CType::Int { bits, signed, .. } => {
            let dty = int_type_name(*bits, *signed)?.to_owned();
            let cty = maps.c_type_spelling(&p.ty)?;
            Some(ObjCParamPlan {
                dark_sig_ty: dty.clone(),
                extern_ty: dty.clone(),
                dark_call_arg: pname.clone(),
                c_trampoline_param_ty: cty,
                objc_forward_expr: format!("__p{idx}"),
                dedupe_ty: dty,
                dark_name: pname,
            })
        }
        CType::Float { bits: 32 } => Some(ObjCParamPlan {
            dark_sig_ty: "f32".to_owned(),
            extern_ty: "f32".to_owned(),
            dark_call_arg: pname.clone(),
            c_trampoline_param_ty: "float".to_owned(),
            objc_forward_expr: format!("__p{idx}"),
            dedupe_ty: "f32".to_owned(),
            dark_name: pname,
        }),
        CType::Float { bits: 64 } => Some(ObjCParamPlan {
            dark_sig_ty: "f64".to_owned(),
            extern_ty: "f64".to_owned(),
            dark_call_arg: pname.clone(),
            c_trampoline_param_ty: "double".to_owned(),
            objc_forward_expr: format!("__p{idx}"),
            dedupe_ty: "f64".to_owned(),
            dark_name: pname,
        }),
        CType::Enum { bits, signed, .. } => {
            let dty = maps.dark_field_type(&p.ty)?;
            let cty = maps.c_type_spelling(&CType::Int { bits: *bits, signed: *signed, is_char: false, is_long: false })?;
            Some(ObjCParamPlan {
                dark_sig_ty: dty.clone(),
                extern_ty: dty.clone(),
                dark_call_arg: pname.clone(),
                c_trampoline_param_ty: cty,
                objc_forward_expr: format!("__p{idx}"),
                dedupe_ty: dty,
                dark_name: pname,
            })
        }
        CType::Record { name, .. } => {
            let dty = maps.records.get(name.as_str())?.clone();
            let cty = maps.record_c_spelling.get(name.as_str())?.clone();
            Some(ObjCParamPlan {
                dark_sig_ty: format!("in {dty}"),
                extern_ty: format!("Ptr({dty})"),
                dark_call_arg: format!("Ptr.of({pname})"),
                c_trampoline_param_ty: "const void *".to_owned(),
                objc_forward_expr: format!("(*(const {cty} *)__p{idx})"),
                dedupe_ty: dty,
                dark_name: pname,
            })
        }
        CType::ObjCObject { name, .. } => {
            let (dty, _) = maps
                .objc_handles
                .get(name.as_str())
                .cloned()
                .unwrap_or_else(|| ("ObjCId".to_owned(), false));
            Some(ObjCParamPlan {
                dark_sig_ty: format!("in {dty}"),
                extern_ty: "Ptr(u8)".to_owned(),
                dark_call_arg: format!("{pname}.ptr"),
                c_trampoline_param_ty: "void *".to_owned(),
                objc_forward_expr: format!("(__bridge id)__p{idx}"),
                dedupe_ty: dty,
                dark_name: pname,
            })
        }
        CType::ObjCId => Some(ObjCParamPlan {
            dark_sig_ty: "in ObjCId".to_owned(),
            extern_ty: "Ptr(u8)".to_owned(),
            dark_call_arg: format!("{pname}.ptr"),
            c_trampoline_param_ty: "void *".to_owned(),
            objc_forward_expr: format!("(__bridge id)__p{idx}"),
            dedupe_ty: "ObjCId".to_owned(),
            dark_name: pname,
        }),
        CType::ObjCClass => Some(ObjCParamPlan {
            dark_sig_ty: "ObjCClass".to_owned(),
            extern_ty: "ObjCClass".to_owned(),
            dark_call_arg: pname.clone(),
            c_trampoline_param_ty: "void *".to_owned(),
            objc_forward_expr: format!("(__bridge Class)__p{idx}"),
            dedupe_ty: "ObjCClass".to_owned(),
            dark_name: pname,
        }),
        CType::ObjCSel => Some(ObjCParamPlan {
            dark_sig_ty: "ObjCSel".to_owned(),
            extern_ty: "ObjCSel".to_owned(),
            dark_call_arg: pname.clone(),
            c_trampoline_param_ty: "void *".to_owned(),
            objc_forward_expr: format!("(SEL)__p{idx}"),
            dedupe_ty: "ObjCSel".to_owned(),
            dark_name: pname,
        }),
        CType::Ptr { is_const, pointee } => {
            // Skip double-pointers to ObjC objects (e.g. `NSError **`) and function pointers for ARC safety.
            if matches!(
                pointee.as_ref(),
                CType::ObjCObject { .. }
                    | CType::ObjCId
                    | CType::ObjCClass
                    | CType::ObjCBlock { .. }
                    | CType::FnPtr { .. }
            ) {
                return None;
            }
            let dty = maps.dark_field_type(&p.ty)?;
            Some(ObjCParamPlan {
                dark_sig_ty: dty.clone(),
                extern_ty: dty.clone(),
                dark_call_arg: pname.clone(),
                c_trampoline_param_ty: if *is_const { "const void *".to_owned() } else { "void *".to_owned() },
                objc_forward_expr: format!("__p{idx}"),
                dedupe_ty: dty,
                dark_name: pname,
            })
        }
        CType::ObjCBlock { ret, params, unsupported } => {
            if *unsupported {
                return None;
            }
            // Bridge Dark thin function pointers (`fn(A, B) -> R`) into Objective-C blocks
            // (`^R(A __b0, B __b1) { return __p0(__b0, __b1); }`) for primitive/pointer signatures!
            let is_simple_blk_scalar = |t: &CType| -> Option<(String, String, String)> {
                // Returns (dark_ty, c_fn_ty, blk_param_ty)
                match t {
                    CType::Bool => Some(("bool".to_owned(), "bool".to_owned(), "BOOL".to_owned())),
                    CType::Int { bits, signed, is_char, is_long } => {
                        let dty = int_type_name(*bits, *signed)?.to_owned();
                        let cty = maps.c_type_spelling(&CType::Int {
                            bits: *bits,
                            signed: *signed,
                            is_char: *is_char,
                            is_long: *is_long,
                        })?;
                        Some((dty, cty.clone(), cty))
                    }
                    CType::Float { bits: 32 } => Some(("f32".to_owned(), "float".to_owned(), "float".to_owned())),
                    CType::Float { bits: 64 } => Some(("f64".to_owned(), "double".to_owned(), "double".to_owned())),
                    _ => None,
                }
            };
            let (ret_dark, ret_c, ret_blk, ret_is_void) = match ret.as_ref() {
                CType::Void => ("()".to_owned(), "void".to_owned(), "void".to_owned(), true),
                other => {
                    let (d, c, b) = is_simple_blk_scalar(other)?;
                    (d, c, b, false)
                }
            };
            let mut dark_ps = Vec::with_capacity(params.len());
            let mut c_ps = Vec::with_capacity(params.len());
            let mut blk_ps = Vec::with_capacity(params.len());
            let mut call_ps = Vec::with_capacity(params.len());
            for (bi, pt) in params.iter().enumerate() {
                let (d, c, b) = is_simple_blk_scalar(pt)?;
                dark_ps.push(d);
                c_ps.push(c);
                blk_ps.push(format!("{b} __b{bi}"));
                if matches!(pt, CType::Bool) {
                    call_ps.push(format!("(__b{bi} ? true : false)"));
                } else {
                    call_ps.push(format!("__b{bi}"));
                }
            }
            let dark_fn_ty = if ret_is_void {
                format!("fn.thin({})", dark_ps.join(", "))
            } else {
                format!("fn.thin({}) -> {ret_dark}", dark_ps.join(", "))
            };
            let c_fn_params = if c_ps.is_empty() { "void".to_owned() } else { c_ps.join(", ") };
            let blk_param_str = if blk_ps.is_empty() { "void".to_owned() } else { blk_ps.join(", ") };
            let c_trampoline_param_ty = format!("{ret_c} (*__fn_p{idx})({c_fn_params})");
            let blk_body = if ret_is_void {
                format!("__p{idx}({});", call_ps.join(", "))
            } else if matches!(ret.as_ref(), CType::Bool) {
                format!("return __p{idx}({}) ? YES : NO;", call_ps.join(", "))
            } else {
                format!("return __p{idx}({});", call_ps.join(", "))
            };
            let objc_forward_expr = format!("^{ret_blk}({blk_param_str}) {{ {blk_body} }}");
            Some(ObjCParamPlan {
                dark_sig_ty: dark_fn_ty.clone(),
                extern_ty: dark_fn_ty.clone(),
                dark_call_arg: pname.clone(),
                c_trampoline_param_ty,
                objc_forward_expr,
                dedupe_ty: dark_fn_ty,
                dark_name: pname,
            })
        }
        CType::OpaquePtr { .. } => {
            let dty = maps.dark_field_type(&p.ty)?;
            Some(ObjCParamPlan {
                dark_sig_ty: dty.clone(),
                extern_ty: dty.clone(),
                dark_call_arg: pname.clone(),
                c_trampoline_param_ty: "void *".to_owned(),
                objc_forward_expr: format!("__p{idx}"),
                dedupe_ty: dty,
                dark_name: pname,
            })
        }
        _ => None,
    }
}

enum ObjCRetPlan {
    Void,
    Direct {
        dark_ret_ty: String,
        extern_ret_ty: String,
        c_ret_ty: String,
        objc_wrap_prefix: String,
        objc_wrap_suffix: String,
        is_nonnull_ptr: bool,
    },
    OutStruct {
        dark_ret_ty: String,
        c_struct_ty: String,
    },
    ObjCHandle {
        dark_handle_ty: String,
        nonnull: bool,
    },
}

fn plan_objc_ret(
    maps: &ObjCNameMaps<'_>,
    ret: &CType,
    is_instancetype: bool,
    owner_dark_name: Option<&str>,
    ret_nonnull: bool,
) -> Option<ObjCRetPlan> {
    if is_instancetype && let Some(owner) = owner_dark_name {
        return Some(ObjCRetPlan::ObjCHandle {
            dark_handle_ty: owner.to_owned(),
            nonnull: ret_nonnull,
        });
    }
    match ret {
        CType::Void => Some(ObjCRetPlan::Void),
        CType::Bool => Some(ObjCRetPlan::Direct {
            dark_ret_ty: "bool".to_owned(),
            extern_ret_ty: "bool".to_owned(),
            c_ret_ty: "bool".to_owned(),
            objc_wrap_prefix: "((".to_owned(),
            objc_wrap_suffix: ") ? true : false)".to_owned(),
            is_nonnull_ptr: false,
        }),
        CType::Int { bits, signed, .. } => {
            let dty = int_type_name(*bits, *signed)?.to_owned();
            let cty = maps.c_type_spelling(ret)?;
            Some(ObjCRetPlan::Direct {
                dark_ret_ty: dty.clone(),
                extern_ret_ty: dty,
                c_ret_ty: cty.clone(),
                objc_wrap_prefix: format!("({cty})("),
                objc_wrap_suffix: ")".to_owned(),
                is_nonnull_ptr: false,
            })
        }
        CType::Float { bits: 32 } => Some(ObjCRetPlan::Direct {
            dark_ret_ty: "f32".to_owned(),
            extern_ret_ty: "f32".to_owned(),
            c_ret_ty: "float".to_owned(),
            objc_wrap_prefix: String::new(),
            objc_wrap_suffix: String::new(),
            is_nonnull_ptr: false,
        }),
        CType::Float { bits: 64 } => Some(ObjCRetPlan::Direct {
            dark_ret_ty: "f64".to_owned(),
            extern_ret_ty: "f64".to_owned(),
            c_ret_ty: "double".to_owned(),
            objc_wrap_prefix: String::new(),
            objc_wrap_suffix: String::new(),
            is_nonnull_ptr: false,
        }),
        CType::Enum { bits, signed, .. } => {
            let dty = maps.dark_field_type(ret)?;
            let cty = maps.c_type_spelling(&CType::Int { bits: *bits, signed: *signed, is_char: false, is_long: false })?;
            Some(ObjCRetPlan::Direct {
                dark_ret_ty: dty.clone(),
                extern_ret_ty: dty,
                c_ret_ty: cty.clone(),
                objc_wrap_prefix: format!("({cty})("),
                objc_wrap_suffix: ")".to_owned(),
                is_nonnull_ptr: false,
            })
        }
        CType::Record { name, .. } => {
            let dty = maps.records.get(name.as_str())?.clone();
            let cty = maps.record_c_spelling.get(name.as_str())?.clone();
            Some(ObjCRetPlan::OutStruct { dark_ret_ty: dty, c_struct_ty: cty })
        }
        CType::ObjCObject { name, .. } => {
            let dty = maps
                .objc_handles
                .get(name.as_str())
                .map(|(d, _)| d.clone())
                .unwrap_or_else(|| "ObjCId".to_owned());
            Some(ObjCRetPlan::ObjCHandle { dark_handle_ty: dty, nonnull: ret_nonnull })
        }
        CType::ObjCId => Some(ObjCRetPlan::ObjCHandle {
            dark_handle_ty: "ObjCId".to_owned(),
            nonnull: ret_nonnull,
        }),
        CType::ObjCClass => Some(ObjCRetPlan::Direct {
            dark_ret_ty: "ObjCClass".to_owned(),
            extern_ret_ty: "ObjCClass".to_owned(),
            c_ret_ty: "void *".to_owned(),
            objc_wrap_prefix: "(__bridge void *)(".to_owned(),
            objc_wrap_suffix: ")".to_owned(),
            is_nonnull_ptr: true,
        }),
        CType::ObjCSel => Some(ObjCRetPlan::Direct {
            dark_ret_ty: "ObjCSel".to_owned(),
            extern_ret_ty: "ObjCSel".to_owned(),
            c_ret_ty: "void *".to_owned(),
            objc_wrap_prefix: "(void *)(".to_owned(),
            objc_wrap_suffix: ")".to_owned(),
            is_nonnull_ptr: true,
        }),
        CType::Ptr { pointee, .. } => {
            if matches!(
                pointee.as_ref(),
                CType::ObjCObject { .. } | CType::ObjCId | CType::ObjCClass
            ) {
                return None;
            }
            let dty = maps.dark_field_type(ret)?;
            Some(ObjCRetPlan::Direct {
                dark_ret_ty: dty.clone(),
                extern_ret_ty: dty,
                c_ret_ty: "void *".to_owned(),
                objc_wrap_prefix: "(void *)(".to_owned(),
                objc_wrap_suffix: ")".to_owned(),
                is_nonnull_ptr: !maps.nullable_ptrs,
            })
        }
        CType::OpaquePtr { .. } => {
            let dty = maps.dark_field_type(ret)?;
            Some(ObjCRetPlan::Direct {
                dark_ret_ty: dty.clone(),
                extern_ret_ty: dty,
                c_ret_ty: "void *".to_owned(),
                objc_wrap_prefix: "(void *)(".to_owned(),
                objc_wrap_suffix: ")".to_owned(),
                is_nonnull_ptr: !maps.nullable_ptrs,
            })
        }
        _ => None,
    }
}

/// Converts an Objective-C selector (e.g. `"initWithBytes:length:encoding:"`) into a valid Dark identifier
/// (`"initWithBytes_length_encoding"`).
fn selector_to_dark_name(sel: &str, strip_prefixes: &[String]) -> Option<String> {
    let trimmed = sel.trim_end_matches(':');
    if trimmed.is_empty() {
        return None;
    }
    let joined = trimmed.replace(':', "_");
    let dname = strip_and_sanitize(&joined, strip_prefixes);
    if !is_valid_ident(&dname) {
        return None;
    }
    Some(dname)
}

/// Formats an Objective-C message send expression `[receiver sel0:arg0 sel1:arg1]`.
fn format_objc_msg_send(receiver: &str, selector: &str, args: &[&str]) -> String {
    if args.is_empty() {
        return format!("[{receiver} {selector}]");
    }
    let parts: Vec<&str> = selector.split(':').filter(|s| !s.is_empty()).collect();
    if parts.len() != args.len() {
        return format!("[{receiver} {selector}]");
    }
    let mut s = format!("[{receiver}");
    for (part, arg) in parts.iter().zip(args.iter()) {
        let _ = write!(s, " {part}:{arg}");
    }
    s.push(']');
    s
}

/// Wraps an Objective-C trampoline body in `@autoreleasepool { @try { ... } @catch (id __e) { ... } }`.
fn wrap_objc_exc_body(label: &str, catch_exceptions: bool, try_body: &str) -> String {
    let esc = escape_dark_str(label);
    if catch_exceptions {
        format!(
            "{{ @autoreleasepool {{ @try {{ {try_body} }} @catch (id __e) {{ __dark_objc_set_err(__e, \"{esc}\"); return false; }} }} }}"
        )
    } else {
        format!(
            "{{ @autoreleasepool {{ @try {{ {try_body} }} @catch (id __e) {{ __dark_objc_abort(__e, \"{esc}\"); }} }} }}"
        )
    }
}

fn collect_referenced_objc_types(ty: &CType, out: &mut HashMap<String, bool>) {
    match ty {
        CType::ObjCObject { name, is_protocol } => {
            out.entry(name.clone()).or_insert(*is_protocol);
        }
        CType::Ptr { pointee, .. } | CType::Ref { pointee, .. } => {
            collect_referenced_objc_types(pointee, out);
        }
        CType::Array { elem, .. } => collect_referenced_objc_types(elem, out),
        _ => {}
    }
}

/// Emits a complete, ARC-safe Dark module for Objective-C headers (`use @objc(...)`),
/// compiling `-fobjc-arc` trampolines to cached LLVM bitcode (`.bc`).
pub fn emit_objc_module(spec: &CImportSpec, unit: &CUnit) -> Result<String, String> {
    let mut out = String::with_capacity(8192);
    out.push_str("// Auto-generated Objective-C bindings from Clang AST (`use @objc(...)`)\n");
    out.push_str("use std.core.base\n");
    out.push_str("mem :: use std.core.mem\n");
    out.push_str("use std.core.option.{ Option }\n");
    out.push_str("use std.core.result.{ Result }\n");
    out.push_str("use std.core.ptr.{ Ptr }\n");
    out.push_str("use std.core.slice.{ Slice }\n");
    out.push_str("use std.core.str.{ str }\n");
    out.push_str("use std.core.view.{ View }\n");
    out.push_str("use std.core.array.{ FixedArray }\n");
    out.push_str("use std.core.syntax.{ Code, TokenStream }\n\n");

    let mut mod_hasher = DefaultHasher::new();
    spec.headers.hash(&mut mod_hasher);
    spec.inline_header.hash(&mut mod_hasher);
    spec.include_dirs.hash(&mut mod_hasher);
    spec.defines.hash(&mut mod_hasher);
    spec.library.hash(&mut mod_hasher);
    spec.frameworks.hash(&mut mod_hasher);
    spec.objc_classes.hash(&mut mod_hasher);
    spec.catch_exceptions.hash(&mut mod_hasher);
    let sym_pfx = format!("__dark_objc_{:012x}", mod_hasher.finish() & 0xffff_ffff_ffff);

    let mut declared: HashSet<String> = HashSet::new();
    declared.insert("__objc_wrap_lib".to_owned());
    declared.insert("mem".to_owned());
    declared.insert("ObjCId".to_owned());
    declared.insert("ObjCClass".to_owned());
    declared.insert("ObjCSel".to_owned());

    // Build maps for C records, enums, and ObjC handles (classes + protocols + forward-referenced handles).
    let mut records: HashMap<&str, String> = HashMap::new();
    let mut record_c_spelling: HashMap<&str, String> = HashMap::new();
    let mut enums: HashMap<&str, String> = HashMap::new();
    let mut objc_handles: HashMap<String, (String, bool)> = HashMap::new();
    let mut reserved_types: HashSet<String> = HashSet::new();
    reserved_types.insert("ObjCId".to_owned());
    reserved_types.insert("ObjCClass".to_owned());
    reserved_types.insert("ObjCSel".to_owned());

    // First register all emitted ObjC classes and protocols so their names take priority.
    let all_objc: Vec<&CObjCClass> = unit
        .objc_classes
        .iter()
        .chain(unit.objc_protocols.iter())
        .collect();
    for cls in &all_objc {
        let dname = strip_and_sanitize(&cls.name, &spec.strip_prefixes);
        if !is_valid_ident(&dname) || !reserved_types.insert(dname.clone()) {
            continue;
        }
        objc_handles.insert(cls.name.clone(), (dname, cls.is_protocol));
    }

    // Collect any forward-referenced ObjC class/protocol names from methods and functions.
    let mut ref_objc: HashMap<String, bool> = HashMap::new();
    for cls in &all_objc {
        for m in &cls.methods {
            collect_referenced_objc_types(&m.ret, &mut ref_objc);
            for p in &m.params {
                collect_referenced_objc_types(&p.ty, &mut ref_objc);
            }
        }
    }
    for f in &unit.functions {
        collect_referenced_objc_types(&f.ret, &mut ref_objc);
        for p in &f.params {
            collect_referenced_objc_types(&p.ty, &mut ref_objc);
        }
    }
    let mut forward_objc: Vec<(String, String, bool)> = Vec::new();
    for (name, is_proto) in ref_objc {
        if objc_handles.contains_key(&name) || name.starts_with('_') {
            continue;
        }
        let dname = strip_and_sanitize(&name, &spec.strip_prefixes);
        if !is_valid_ident(&dname) || !reserved_types.insert(dname.clone()) {
            continue;
        }
        objc_handles.insert(name.clone(), (dname.clone(), is_proto));
        forward_objc.push((name, dname, is_proto));
    }
    forward_objc.sort_by(|a, b| a.0.cmp(&b.0));

    for r in &unit.records {
        if r.name.starts_with("__anon_") {
            continue;
        }
        let dname = strip_and_sanitize(&r.name, &spec.strip_prefixes);
        if !is_valid_ident(&dname) || !reserved_types.insert(dname.clone()) {
            continue;
        }
        records.insert(r.name.as_str(), dname);
        let c_sp = if r.has_tag {
            if r.is_union { format!("union {}", r.name) } else { format!("struct {}", r.name) }
        } else {
            r.name.clone()
        };
        record_c_spelling.insert(r.name.as_str(), c_sp);
    }

    for e in &unit.enums {
        if e.name.is_empty() || e.name.starts_with("__anon_") {
            continue;
        }
        if int_type_name(e.bits, e.signed).is_none() {
            continue;
        }
        let dname = strip_and_sanitize(&e.name, &spec.strip_prefixes);
        if !is_valid_ident(&dname) || !reserved_types.insert(dname.clone()) {
            continue;
        }
        enums.insert(e.name.as_str(), dname);
    }

    let maps = ObjCNameMaps {
        records,
        record_c_spelling,
        enums,
        objc_handles,
        nullable_ptrs: spec.nullable_ptrs,
    };

    // 1. Built-in ObjC handle types (`ObjCId`, `ObjCClass`, `ObjCSel`)
    out.push_str("ObjCClass :: Ptr(u8)\n");
    out.push_str("ObjCSel :: Ptr(u8)\n");
    out.push_str("@repr(c)\nObjCId :: struct {\n    ptr: Ptr(u8),\n}\n");

    // 2. Enums (`NS_ENUM` / `NS_OPTIONS` / C enums)
    for e in &unit.enums {
        emit_objc_enum(&mut out, e, &maps, spec, &mut declared);
    }

    // 3. C structs / unions (`NSRange`, `MTLSize`, `CGPoint`, ...)
    for r in &unit.records {
        emit_objc_record(&mut out, r, &maps, &mut declared);
    }

    // 4. Typedefs
    for td in &unit.typedefs {
        let dname = strip_and_sanitize(&td.name, &spec.strip_prefixes);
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

    // 5. Objective-C class & protocol handle structs (`@repr(c) Foo :: struct { ptr: Ptr(u8) }`)
    for cls in &all_objc {
        if let Some((dname, _)) = maps.objc_handles.get(&cls.name)
            && declared.insert(dname.clone())
        {
            let _ = writeln!(out, "@repr(c)\n{dname} :: struct {{\n    ptr: Ptr(u8),\n}}");
        }
    }
    for (_, dname, _) in &forward_objc {
        if declared.insert(dname.clone()) {
            let _ = writeln!(out, "@repr(c)\n{dname} :: struct {{\n    ptr: Ptr(u8),\n}}");
        }
    }

    // 6. Build Objective-C ARC trampoline `.m` TU (compiled to cached LLVM bitcode `.bc`)
    let mut wrap_m = String::new();
    wrap_m.push_str("#include <stdbool.h>\n#include <stddef.h>\n#include <stdint.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n#include <objc/runtime.h>\n");
    wrap_m.push_str(&build_virtual_tu(spec));
    wrap_m.push_str("\n/* Dark auto-generated ARC Objective-C trampolines */\n");
    wrap_m.push_str(
        r#"
static const char *__dark_objc_exc_reason(id __e, const char *__fallback) {
    if (!__e) return __fallback;
#ifdef NSFoundationVersionNumber
    if ([__e respondsToSelector:@selector(reason)]) {
        id __r = [__e performSelector:@selector(reason)];
        if (__r && [__r respondsToSelector:@selector(UTF8String)]) {
            const char *__s = (const char *)[__r UTF8String];
            if (__s) return __s;
        }
    }
    if ([__e respondsToSelector:@selector(localizedDescription)]) {
        id __d = [__e performSelector:@selector(localizedDescription)];
        if (__d && [__d respondsToSelector:@selector(UTF8String)]) {
            const char *__s = (const char *)[__d UTF8String];
            if (__s) return __s;
        }
    }
#endif
    const char *__cls = object_getClassName(__e);
    return __cls ? __cls : __fallback;
}

static __attribute__((noreturn)) void __dark_objc_abort(id __e, const char *__label) {
    const char *__msg = __dark_objc_exc_reason(__e, "unknown ObjC exception");
    fprintf(stderr, "dark: uncaught ObjC exception in %s: %s\n", __label, __msg);
    abort();
}

static _Thread_local char __dark_objc_err_buf[512];
static void __dark_objc_set_err(id __e, const char *__label) {
    const char *__msg = __dark_objc_exc_reason(__e, __label);
    snprintf(__dark_objc_err_buf, sizeof(__dark_objc_err_buf), "%s", __msg ? __msg : __label);
}
"#,
    );

    let mut extern_decls = String::new();
    let mut fn_and_ext_decls = String::new();
    let mut wrap_count: usize = 0;

    // ARC retain / release trampolines (always emitted for ObjC handles)
    let retain_sym = format!("{sym_pfx}_retain");
    let release_sym = format!("{sym_pfx}_release");
    wrap_count += 2;
    let _ = writeln!(
        wrap_m,
        "__attribute__((visibility(\"default\"))) void *{retain_sym}(void *__p) {{\n    if (!__p) return NULL;\n    id __obj = (__bridge id)__p;\n    return (__bridge_retained void *)__obj;\n}}"
    );
    let _ = writeln!(
        wrap_m,
        "__attribute__((visibility(\"default\"))) void {release_sym}(void *__p) {{\n    if (!__p) return;\n    id __obj = (__bridge_transfer id)__p;\n    (void)__obj;\n}}"
    );
    let _ = writeln!(
        extern_decls,
        "@unsafe\n@import(__objc_wrap_lib, name = \"{retain_sym}\", cc = .c)\n__dark_objc_retain :: fn(p: Ptr(u8)) -> Ptr(u8)"
    );
    let _ = writeln!(
        extern_decls,
        "@unsafe\n@import(__objc_wrap_lib, name = \"{release_sym}\", cc = .c)\n__dark_objc_release :: fn(p: Ptr(u8))"
    );

    let err_sym = format!("{sym_pfx}_last_error");
    let _ = writeln!(
        wrap_m,
        "__attribute__((visibility(\"default\"))) const char *{err_sym}(void) {{ return __dark_objc_err_buf; }}"
    );
    let _ = writeln!(
        extern_decls,
        "@unsafe\n@import(__objc_wrap_lib, name = \"{err_sym}\", cc = .c)\n__dark_objc_last_error :: fn() -> Ptr(i8)"
    );

    // `ObjCId` ARC `@drop` + `retain()` + `rawPtr()`
    fn_and_ext_decls.push_str(
        "extend ObjCId {\n    @drop\n    @inline\n    drop :: fn(move self) { unsafe { __dark_objc_release(self.ptr) } }\n    @inline\n    retain :: fn(in self) -> ObjCId = ObjCId.{ ptr = unsafe { __dark_objc_retain(self.ptr) } }\n    @inline\n    rawPtr :: fn(in self) -> Ptr(u8) = self.ptr\n}\n",
    );

    // Emit ARC `@drop` + `retain()` + `asId()` + `fromId()` for forward-referenced ObjC handles
    for (_, dname, _) in &forward_objc {
        emit_objc_handle_base_methods(&mut fn_and_ext_decls, dname);
    }

    // Emit Objective-C classes & protocols + all their methods + NSString/NSArray ergonomics
    for cls in &all_objc {
        let Some((dname, _)) = maps.objc_handles.get(&cls.name) else {
            continue;
        };
        let mut ext_body = String::new();
        let mut extra_traits = String::new();

        // Standard ARC RAII lifecycle methods on every handle
        let _ = writeln!(
            ext_body,
            "    @drop\n    @inline\n    drop :: fn(move self) {{ unsafe {{ __dark_objc_release(self.ptr) }} }}"
        );
        let _ = writeln!(
            ext_body,
            "    @inline\n    retain :: fn(in self) -> {dname} = {dname}.{{ ptr = unsafe {{ __dark_objc_retain(self.ptr) }} }}"
        );
        let _ = writeln!(
            ext_body,
            "    @inline\n    asId :: fn(in self) -> ObjCId = ObjCId.{{ ptr = unsafe {{ __dark_objc_retain(self.ptr) }} }}"
        );
        let _ = writeln!(
            ext_body,
            "    @inline\n    @unsafe\n    fromId :: fn(obj: in ObjCId) -> {dname} = {dname}.{{ ptr = unsafe {{ __dark_objc_retain(obj.ptr) }} }}"
        );
        let _ = writeln!(
            ext_body,
            "    @inline\n    rawPtr :: fn(in self) -> Ptr(u8) = self.ptr"
        );

        let mut seen_methods: HashSet<String> = HashSet::new();
        for m in &cls.methods {
            emit_objc_method(
                cls,
                m,
                dname,
                &sym_pfx,
                spec,
                &maps,
                &mut wrap_m,
                &mut wrap_count,
                &mut extern_decls,
                &mut ext_body,
                &mut seen_methods,
            );
        }

        // Ergonomic `NSString` helpers: `fromStr(s: str) -> NSString`, `asStr(in self) -> str`, `View(str)`
        if cls.name == "NSString" && !cls.is_protocol {
            let from_sym = format!("{sym_pfx}_nsstr_from_utf8");
            let to_sym = format!("{sym_pfx}_nsstr_utf8");
            wrap_count += 2;
            let _ = writeln!(
                wrap_m,
                "__attribute__((visibility(\"default\"))) void *{from_sym}(const void *__p, size_t __n) {{\n    @autoreleasepool {{\n        NSString *__s = [[NSString alloc] initWithBytes:__p length:__n encoding:4];\n        if (!__s) __dark_objc_abort(nil, \"NSString.fromStr\");\n        return (__bridge_retained void *)__s;\n    }}\n}}"
            );
            let _ = writeln!(
                wrap_m,
                "__attribute__((visibility(\"default\"))) const char *{to_sym}(void *__self, size_t *__out_len) {{\n    const char *__p = [(__bridge NSString *)__self UTF8String];\n    if (!__p) {{ *__out_len = 0; return \"\"; }}\n    *__out_len = strlen(__p);\n    return __p;\n}}"
            );
            let _ = writeln!(
                extern_decls,
                "@unsafe\n@import(__objc_wrap_lib, name = \"{from_sym}\", cc = .c)\n{from_sym} :: fn(p: Ptr(u8), n: usize) -> Ptr(u8)"
            );
            let _ = writeln!(
                extern_decls,
                "@unsafe\n@import(__objc_wrap_lib, name = \"{to_sym}\", cc = .c)\n{to_sym} :: fn(self_ptr: Ptr(u8), out_len: Ptr(usize)) -> Ptr(i8)"
            );
            let from_safe = is_safe_item(spec, &["fromStr", "NSString.fromStr"]);
            if !from_safe {
                ext_body.push_str("    @unsafe\n");
            }
            let _ = writeln!(
                ext_body,
                "    @inline\n    fromStr :: fn(s: str) -> {dname} = {dname}.{{ ptr = unsafe {{ {from_sym}(s.asBytes().asPtr(), s.len()) }} }}"
            );
            let _ = writeln!(
                ext_body,
                "    @inline\n    asStr :: fn(in self) -> str {{\n        n := 0usize\n        p := unsafe {{ {to_sym}(self.ptr, Ptr.of(n)) }}\n        if n == 0usize {{ return \"\" }}\n        return unsafe {{ str.fromBytesUnchecked(Slice(u8).fromRaw(p.cast(u8), n)) }}\n    }}"
            );
            let _ = writeln!(
                extra_traits,
                "extend {dname}: View(str) {{\n    @inline(.always)\n    asView :: fn(in self) -> str = self.asStr()\n}}"
            );
        }

        // Ergonomic `len()` / `isEmpty()` for ObjC collection classes exposing 0-arg `count -> Int`
        let has_count = cls.methods.iter().any(|m| {
            !m.is_class_method
                && m.selector == "count"
                && m.params.is_empty()
                && matches!(m.ret, CType::Int { .. })
        });
        if has_count && !seen_methods.contains("I#len#") {
            let count_sym = format!("{sym_pfx}_count_{wrap_count}");
            wrap_count += 1;
            let recv = if cls.is_protocol {
                format!("(__bridge id<{}>)__self", cls.name)
            } else {
                format!("(__bridge {} *)__self", cls.name)
            };
            let _ = writeln!(
                wrap_m,
                "__attribute__((visibility(\"default\"))) size_t {count_sym}(void *__self) {{ return (size_t)[{recv} count]; }}"
            );
            let _ = writeln!(
                extern_decls,
                "@unsafe\n@import(__objc_wrap_lib, name = \"{count_sym}\", cc = .c)\n{count_sym} :: fn(self_ptr: Ptr(u8)) -> usize"
            );
            let _ = writeln!(
                ext_body,
                "    @inline\n    len :: fn(in self) -> usize = unsafe {{ {count_sym}(self.ptr) }}"
            );
            let _ = writeln!(
                ext_body,
                "    @inline\n    isEmpty :: fn(in self) -> bool = unsafe {{ {count_sym}(self.ptr) }} == 0usize"
            );
        }

        // Synthesize implicit `View(Ancestor)` upcasts for Objective-C inheritance chains
        // (e.g. `NSImageView -> NSView`, `NSBitmapImageRep -> NSImageRep`)!
        let mut seen_ancs: HashSet<&str> = HashSet::new();
        for anc in &cls.ancestors {
            if let Some((anc_dname, _)) = maps.objc_handles.get(anc.as_str())
                && anc_dname != dname
                && seen_ancs.insert(anc_dname.as_str())
            {
                let _ = writeln!(
                    extra_traits,
                    "extend {dname}: View({anc_dname}) {{\n    @inline(.always)\n    asView :: fn(in self) -> {anc_dname} = {anc_dname}.{{ ptr = unsafe {{ __dark_objc_retain(self.ptr) }} }}\n}}"
                );
            }
        }

        let _ = writeln!(fn_and_ext_decls, "extend {dname} {{");
        fn_and_ext_decls.push_str(&ext_body);
        fn_and_ext_decls.push_str("}\n");
        fn_and_ext_decls.push_str(&extra_traits);
    }

    // 7. C functions declared in the Objective-C headers (e.g. `MTLCreateSystemDefaultDevice()`)
    let mut seen_fns: HashSet<String> = HashSet::new();
    for f in &unit.functions {
        if f.variadic {
            continue;
        }
        let dname = strip_and_sanitize(&f.name, &spec.strip_prefixes);
        if !is_valid_ident(&dname) || declared.contains(&dname) || !seen_fns.insert(dname.clone()) {
            continue;
        }
        emit_objc_c_fn(
            f,
            &dname,
            &sym_pfx,
            spec,
            &maps,
            &mut wrap_m,
            &mut wrap_count,
            &mut extern_decls,
            &mut fn_and_ext_decls,
        );
    }

    let bc_path = compile_objc_bitcode(spec, &wrap_m)?;
    let _ = writeln!(
        out,
        "__objc_wrap_lib :: @library(\"{}\")",
        escape_dark_str(&bc_path)
    );
    out.push_str(&extern_decls);
    out.push_str(&fn_and_ext_decls);

    // 8. Macros (non-system user header macros)
    for m in &unit.macros {
        if !is_valid_ident(&m.name) || m.name.starts_with('_') {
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

    // 9. Standard C/ObjC interop helpers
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

    let _ = wrap_count;
    Ok(out)
}

fn emit_objc_handle_base_methods(out: &mut String, dname: &str) {
    let _ = writeln!(
        out,
        "extend {dname} {{\n    @drop\n    @inline\n    drop :: fn(move self) {{ unsafe {{ __dark_objc_release(self.ptr) }} }}\n    @inline\n    retain :: fn(in self) -> {dname} = {dname}.{{ ptr = unsafe {{ __dark_objc_retain(self.ptr) }} }}\n    @inline\n    asId :: fn(in self) -> ObjCId = ObjCId.{{ ptr = unsafe {{ __dark_objc_retain(self.ptr) }} }}\n    @inline\n    @unsafe\n    fromId :: fn(obj: in ObjCId) -> {dname} = {dname}.{{ ptr = unsafe {{ __dark_objc_retain(obj.ptr) }} }}\n    @inline\n    rawPtr :: fn(in self) -> Ptr(u8) = self.ptr\n}}"
    );
}

fn emit_objc_enum(
    out: &mut String,
    e: &CEnum,
    maps: &ObjCNameMaps<'_>,
    spec: &CImportSpec,
    declared: &mut HashSet<String>,
) {
    let Some(ity) = int_type_name(e.bits, e.signed) else {
        return;
    };
    if let Some(dname) = maps.enums.get(e.name.as_str())
        && declared.insert(dname.clone())
    {
        let _ = writeln!(out, "{dname} :: {ity}");
    }
    for v in &e.values {
        if !is_valid_ident(&v.name) || v.name.starts_with('_') {
            continue;
        }
        let vname = strip_and_sanitize(&v.name, &spec.strip_prefixes);
        if declared.insert(vname.clone()) {
            let _ = writeln!(out, "{vname} :: {}{ity}", v.value);
        }
    }
}

fn emit_objc_record(
    out: &mut String,
    r: &CRecord,
    maps: &ObjCNameMaps<'_>,
    declared: &mut HashSet<String>,
) {
    let Some(dname) = maps.records.get(r.name.as_str()) else {
        return;
    };
    if !declared.insert(dname.clone()) {
        return;
    }
    if !r.is_complete {
        let _ = writeln!(out, "{dname} :: struct.opaque");
        return;
    }
    let has_bitfield = r.fields.iter().any(|f| f.is_bitfield);
    if !has_bitfield && !r.fields.is_empty() {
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
            if r.is_union {
                let _ = writeln!(out, "{dname} :: union {{");
            } else {
                if r.is_packed {
                    out.push_str("@repr(packed)\n");
                } else {
                    out.push_str("@repr(c)\n");
                }
                let _ = writeln!(out, "{dname} :: struct {{");
            }
            for line in fields_out {
                let _ = writeln!(out, "{line}");
            }
            out.push_str("}\n");
            return;
        }
    }
    if r.size == 0 {
        let _ = writeln!(out, "@repr(c)\n{dname} :: struct {{ empty: u8 }}");
    } else {
        let _ = writeln!(out, "@repr(c)\n{dname} :: struct {{ raw: FixedArray(u8, {}) }}", r.size);
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_objc_trampoline_pair(
    sym: &str,
    label: &str,
    dark_fn_name: &str,
    indent: &str,
    unsafe_attr: &str,
    catch_exceptions: bool,
    has_nserror_out: bool,
    objc_call: &str,
    ret_plan: ObjCRetPlan,
    mut c_params: Vec<String>,
    mut ext_params: Vec<String>,
    dark_params: Vec<String>,
    mut call_args: Vec<String>,
    wrap_m: &mut String,
    extern_decls: &mut String,
    dark_out: &mut String,
) {
    let i2 = format!("{indent}    ");
    let c_param_list = if c_params.is_empty() { "void".to_owned() } else { c_params.join(", ") };
    let returns_result = catch_exceptions || has_nserror_out;
    let esc_label = escape_dark_str(label);

    match (returns_result, ret_plan) {
        (false, ObjCRetPlan::Void) => {
            let body = wrap_objc_exc_body(label, false, &format!("{objc_call};"));
            let _ = writeln!(
                wrap_m,
                "__attribute__((visibility(\"default\"))) void {sym}({c_param_list}) {body}"
            );
            let _ = writeln!(
                extern_decls,
                "@unsafe\n@import(__objc_wrap_lib, name = \"{sym}\", cc = .c)\n{sym} :: fn({})",
                ext_params.join(", ")
            );
            let _ = writeln!(
                dark_out,
                "{unsafe_attr}{indent}@inline\n{indent}{dark_fn_name} :: fn({}) {{ unsafe {{ {sym}({}) }} }}",
                dark_params.join(", "),
                call_args.join(", ")
            );
        }
        (true, ObjCRetPlan::Void) => {
            let inner = if has_nserror_out {
                format!(
                    "NSError *__dark_err = nil; {objc_call}; if (__dark_err) {{ __dark_objc_set_err(__dark_err, \"{esc_label}\"); return false; }} return true;"
                )
            } else {
                format!("{objc_call}; return true;")
            };
            let body = wrap_objc_exc_body(label, catch_exceptions, &inner);
            let _ = writeln!(
                wrap_m,
                "__attribute__((visibility(\"default\"))) bool {sym}({c_param_list}) {body}"
            );
            let _ = writeln!(
                extern_decls,
                "@unsafe\n@import(__objc_wrap_lib, name = \"{sym}\", cc = .c)\n{sym} :: fn({}) -> bool",
                ext_params.join(", ")
            );
            let _ = writeln!(
                dark_out,
                "{unsafe_attr}{indent}@inline\n{indent}{dark_fn_name} :: fn({}) -> Result((), str) {{\n{i2}if unsafe {{ {sym}({}) }} {{ return .ok(()) }}\n{i2}return .err(unsafe {{ fromCStr(__dark_objc_last_error()) }})\n{indent}}}",
                dark_params.join(", "),
                call_args.join(", ")
            );
        }
        (
            false,
            ObjCRetPlan::Direct {
                dark_ret_ty,
                extern_ret_ty,
                c_ret_ty,
                objc_wrap_prefix,
                objc_wrap_suffix,
                ..
            },
        ) => {
            let body = wrap_objc_exc_body(
                label,
                false,
                &format!("return {objc_wrap_prefix}{objc_call}{objc_wrap_suffix};"),
            );
            let _ = writeln!(
                wrap_m,
                "__attribute__((visibility(\"default\"))) {c_ret_ty} {sym}({c_param_list}) {body}"
            );
            let _ = writeln!(
                extern_decls,
                "@unsafe\n@import(__objc_wrap_lib, name = \"{sym}\", cc = .c)\n{sym} :: fn({}) -> {extern_ret_ty}",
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
            ObjCRetPlan::Direct {
                dark_ret_ty,
                extern_ret_ty,
                c_ret_ty,
                objc_wrap_prefix,
                objc_wrap_suffix,
                is_nonnull_ptr,
            },
        ) => {
            // Cocoa `BOOL` + `NSError **` convention: `NO` indicates failure (`Result((), str)`).
            if has_nserror_out && dark_ret_ty == "bool" {
                let inner = format!(
                    "NSError *__dark_err = nil; bool __ok = (bool)({objc_call}); if (!__ok) {{ __dark_objc_set_err(__dark_err, \"{esc_label}\"); return false; }} return true;"
                );
                let body = wrap_objc_exc_body(label, catch_exceptions, &inner);
                let _ = writeln!(
                    wrap_m,
                    "__attribute__((visibility(\"default\"))) bool {sym}({c_param_list}) {body}"
                );
                let _ = writeln!(
                    extern_decls,
                    "@unsafe\n@import(__objc_wrap_lib, name = \"{sym}\", cc = .c)\n{sym} :: fn({}) -> bool",
                    ext_params.join(", ")
                );
                let _ = writeln!(
                    dark_out,
                    "{unsafe_attr}{indent}@inline\n{indent}{dark_fn_name} :: fn({}) -> Result((), str) {{\n{i2}if unsafe {{ {sym}({}) }} {{ return .ok(()) }}\n{i2}return .err(unsafe {{ fromCStr(__dark_objc_last_error()) }})\n{indent}}}",
                    dark_params.join(", "),
                    call_args.join(", ")
                );
                return;
            }
            c_params.push(format!("{c_ret_ty} *__out"));
            let inner = if has_nserror_out {
                format!(
                    "NSError *__dark_err = nil; {c_ret_ty} __r = {objc_wrap_prefix}{objc_call}{objc_wrap_suffix}; if (__dark_err) {{ __dark_objc_set_err(__dark_err, \"{esc_label}\"); return false; }} *__out = __r; return true;"
                )
            } else {
                format!("*__out = {objc_wrap_prefix}{objc_call}{objc_wrap_suffix}; return true;")
            };
            let body = wrap_objc_exc_body(label, catch_exceptions, &inner);
            let _ = writeln!(
                wrap_m,
                "__attribute__((visibility(\"default\"))) bool {sym}({}) {body}",
                c_params.join(", ")
            );
            if is_nonnull_ptr {
                ext_params.push(format!("out_ptr: Ptr(Option({extern_ret_ty}))"));
                call_args.push("Ptr.of(ret_val)".to_owned());
                let _ = writeln!(
                    extern_decls,
                    "@unsafe\n@import(__objc_wrap_lib, name = \"{sym}\", cc = .c)\n{sym} :: fn({}) -> bool",
                    ext_params.join(", ")
                );
                let _ = writeln!(
                    dark_out,
                    "{unsafe_attr}{indent}@inline\n{indent}{dark_fn_name} :: fn({}) -> Result({dark_ret_ty}, str) {{\n{i2}ret_val: Option({dark_ret_ty}) = .none\n{i2}if unsafe {{ {sym}({}) }} {{\n{i2}    if ret_val is .some(p) {{ return .ok(p) }}\n{i2}}}\n{i2}return .err(unsafe {{ fromCStr(__dark_objc_last_error()) }})\n{indent}}}",
                    dark_params.join(", "),
                    call_args.join(", ")
                );
            } else {
                ext_params.push(format!("out_ptr: Ptr({extern_ret_ty})"));
                call_args.push("Ptr.of(ret_val)".to_owned());
                let _ = writeln!(
                    extern_decls,
                    "@unsafe\n@import(__objc_wrap_lib, name = \"{sym}\", cc = .c)\n{sym} :: fn({}) -> bool",
                    ext_params.join(", ")
                );
                let _ = writeln!(
                    dark_out,
                    "{unsafe_attr}{indent}@inline\n{indent}{dark_fn_name} :: fn({}) -> Result({dark_ret_ty}, str) {{\n{i2}ret_val := unsafe {{ mem.zeroed({dark_ret_ty}) }}\n{i2}if unsafe {{ {sym}({}) }} {{ return .ok(ret_val) }}\n{i2}return .err(unsafe {{ fromCStr(__dark_objc_last_error()) }})\n{indent}}}",
                    dark_params.join(", "),
                    call_args.join(", ")
                );
            }
        }
        (false, ObjCRetPlan::OutStruct { dark_ret_ty, c_struct_ty }) => {
            c_params.push("void *__out".to_owned());
            ext_params.push(format!("out_ptr: Ptr({dark_ret_ty})"));
            call_args.push("Ptr.of(ret_val)".to_owned());
            let body = wrap_objc_exc_body(
                label,
                false,
                &format!("*({c_struct_ty} *)__out = {objc_call};"),
            );
            let _ = writeln!(
                wrap_m,
                "__attribute__((visibility(\"default\"))) void {sym}({}) {body}",
                c_params.join(", ")
            );
            let _ = writeln!(
                extern_decls,
                "@unsafe\n@import(__objc_wrap_lib, name = \"{sym}\", cc = .c)\n{sym} :: fn({})",
                ext_params.join(", ")
            );
            let _ = writeln!(
                dark_out,
                "{unsafe_attr}{indent}@inline\n{indent}{dark_fn_name} :: fn({}) -> {dark_ret_ty} {{\n{i2}ret_val := unsafe {{ mem.zeroed({dark_ret_ty}) }}\n{i2}unsafe {{ {sym}({}) }}\n{i2}return ret_val\n{indent}}}",
                dark_params.join(", "),
                call_args.join(", ")
            );
        }
        (true, ObjCRetPlan::OutStruct { dark_ret_ty, c_struct_ty }) => {
            c_params.push("void *__out".to_owned());
            ext_params.push(format!("out_ptr: Ptr({dark_ret_ty})"));
            call_args.push("Ptr.of(ret_val)".to_owned());
            let inner = if has_nserror_out {
                format!(
                    "NSError *__dark_err = nil; {c_struct_ty} __r = {objc_call}; if (__dark_err) {{ __dark_objc_set_err(__dark_err, \"{esc_label}\"); return false; }} *({c_struct_ty} *)__out = __r; return true;"
                )
            } else {
                format!("*({c_struct_ty} *)__out = {objc_call}; return true;")
            };
            let body = wrap_objc_exc_body(label, catch_exceptions, &inner);
            let _ = writeln!(
                wrap_m,
                "__attribute__((visibility(\"default\"))) bool {sym}({}) {body}",
                c_params.join(", ")
            );
            let _ = writeln!(
                extern_decls,
                "@unsafe\n@import(__objc_wrap_lib, name = \"{sym}\", cc = .c)\n{sym} :: fn({}) -> bool",
                ext_params.join(", ")
            );
            let _ = writeln!(
                dark_out,
                "{unsafe_attr}{indent}@inline\n{indent}{dark_fn_name} :: fn({}) -> Result({dark_ret_ty}, str) {{\n{i2}ret_val := unsafe {{ mem.zeroed({dark_ret_ty}) }}\n{i2}if unsafe {{ {sym}({}) }} {{ return .ok(ret_val) }}\n{i2}return .err(unsafe {{ fromCStr(__dark_objc_last_error()) }})\n{indent}}}",
                dark_params.join(", "),
                call_args.join(", ")
            );
        }
        (false, ObjCRetPlan::ObjCHandle { dark_handle_ty, nonnull }) => {
            if nonnull {
                let esc = escape_dark_str(label);
                let body = wrap_objc_exc_body(
                    label,
                    false,
                    &format!(
                        "id __res = (id)({objc_call}); if (!__res) __dark_objc_abort(nil, \"{esc} returned nil\"); return (__bridge_retained void *)__res;"
                    ),
                );
                let _ = writeln!(
                    wrap_m,
                    "__attribute__((visibility(\"default\"))) void *{sym}({c_param_list}) {body}"
                );
                let _ = writeln!(
                    extern_decls,
                    "@unsafe\n@import(__objc_wrap_lib, name = \"{sym}\", cc = .c)\n{sym} :: fn({}) -> Ptr(u8)",
                    ext_params.join(", ")
                );
                let _ = writeln!(
                    dark_out,
                    "{unsafe_attr}{indent}@inline\n{indent}{dark_fn_name} :: fn({}) -> {dark_handle_ty} = {dark_handle_ty}.{{ ptr = unsafe {{ {sym}({}) }} }}",
                    dark_params.join(", "),
                    call_args.join(", ")
                );
            } else {
                let body = wrap_objc_exc_body(
                    label,
                    false,
                    &format!("id __res = (id)({objc_call}); return (__bridge_retained void *)__res;"),
                );
                let _ = writeln!(
                    wrap_m,
                    "__attribute__((visibility(\"default\"))) void *{sym}({c_param_list}) {body}"
                );
                let _ = writeln!(
                    extern_decls,
                    "@unsafe\n@import(__objc_wrap_lib, name = \"{sym}\", cc = .c)\n{sym} :: fn({}) -> Option(Ptr(u8))",
                    ext_params.join(", ")
                );
                let _ = writeln!(
                    dark_out,
                    "{unsafe_attr}{indent}@inline\n{indent}{dark_fn_name} :: fn({}) -> Option({dark_handle_ty}) {{\n{i2}if unsafe {{ {sym}({}) }} is .some(p) {{ return .some({dark_handle_ty}.{{ ptr = p }}) }}\n{i2}return .none\n{indent}}}",
                    dark_params.join(", "),
                    call_args.join(", ")
                );
            }
        }
        (true, ObjCRetPlan::ObjCHandle { dark_handle_ty, nonnull }) => {
            c_params.push("void **__out".to_owned());
            ext_params.push("out_ptr: Ptr(Option(Ptr(u8)))".to_owned());
            call_args.push("Ptr.of(ret_val)".to_owned());
            let inner = if has_nserror_out {
                format!(
                    "NSError *__dark_err = nil; id __res = (id)({objc_call}); if (!__res) {{ __dark_objc_set_err(__dark_err, \"{esc_label}\"); return false; }} *__out = (__bridge_retained void *)__res; return true;"
                )
            } else {
                format!("id __res = (id)({objc_call}); *__out = (__bridge_retained void *)__res; return true;")
            };
            let body = wrap_objc_exc_body(label, catch_exceptions, &inner);
            let _ = writeln!(
                wrap_m,
                "__attribute__((visibility(\"default\"))) bool {sym}({}) {body}",
                c_params.join(", ")
            );
            let _ = writeln!(
                extern_decls,
                "@unsafe\n@import(__objc_wrap_lib, name = \"{sym}\", cc = .c)\n{sym} :: fn({}) -> bool",
                ext_params.join(", ")
            );
            // Under Cocoa's `NSError **` convention, `nil` IS the error case, so `.ok` always carries `T`.
            if nonnull || has_nserror_out {
                let esc = escape_dark_str(label);
                let _ = writeln!(
                    dark_out,
                    "{unsafe_attr}{indent}@inline\n{indent}{dark_fn_name} :: fn({}) -> Result({dark_handle_ty}, str) {{\n{i2}ret_val: Option(Ptr(u8)) = .none\n{i2}if unsafe {{ {sym}({}) }} {{\n{i2}    if ret_val is .some(p) {{ return .ok({dark_handle_ty}.{{ ptr = p }}) }}\n{i2}    return .err(\"ObjC call `{esc}` returned nil\")\n{i2}}}\n{i2}return .err(unsafe {{ fromCStr(__dark_objc_last_error()) }})\n{indent}}}",
                    dark_params.join(", "),
                    call_args.join(", ")
                );
            } else {
                let _ = writeln!(
                    dark_out,
                    "{unsafe_attr}{indent}@inline\n{indent}{dark_fn_name} :: fn({}) -> Result(Option({dark_handle_ty}), str) {{\n{i2}ret_val: Option(Ptr(u8)) = .none\n{i2}if unsafe {{ {sym}({}) }} {{\n{i2}    if ret_val is .some(p) {{ return .ok(.some({dark_handle_ty}.{{ ptr = p }})) }}\n{i2}    return .ok(.none)\n{i2}}}\n{i2}return .err(unsafe {{ fromCStr(__dark_objc_last_error()) }})\n{indent}}}",
                    dark_params.join(", "),
                    call_args.join(", ")
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_objc_method(
    cls: &CObjCClass,
    m: &CObjCMethod,
    dname: &str,
    sym_pfx: &str,
    spec: &CImportSpec,
    maps: &ObjCNameMaps<'_>,
    wrap_m: &mut String,
    wrap_count: &mut usize,
    extern_decls: &mut String,
    ext_body: &mut String,
    seen_methods: &mut HashSet<String>,
) {
    // Protocols cannot dispatch `+classMethod` on a static class name.
    if cls.is_protocol && m.is_class_method {
        return;
    }
    // Skip ARC-forbidden manual refcount methods (`retain`/`release`/`autorelease`/`dealloc`).
    if matches!(
        m.selector.as_str(),
        "retain" | "release" | "autorelease" | "dealloc" | "retainCount" | "zone" | "allocWithZone:" | "copyWithZone:" | "mutableCopyWithZone:"
    ) {
        return;
    }
    let has_nserror_out = m.params.last().is_some_and(|p| is_nserror_out_param(&p.ty));
    let Some(raw_mname) = selector_to_dark_name(&m.selector, &spec.strip_prefixes) else {
        return;
    };
    let mname = if has_nserror_out && raw_mname.ends_with("_error") && raw_mname.len() > 6 {
        raw_mname[..raw_mname.len() - 6].to_owned()
    } else {
        raw_mname
    };
    if matches!(
        mname.as_str(),
        "drop" | "retain" | "asId" | "fromId" | "rawPtr" | "fromStr" | "asStr" | "len" | "isEmpty"
    ) {
        return;
    }

    let Some(ret_plan) = plan_objc_ret(maps, &m.ret, m.is_instancetype, Some(dname), m.ret_nonnull)
    else {
        return;
    };

    let param_slice = if has_nserror_out { &m.params[..m.params.len() - 1] } else { &m.params[..] };
    let mut plans = Vec::with_capacity(param_slice.len());
    let mut used = HashSet::new();
    used.insert("self".to_owned());
    used.insert("ret_val".to_owned());
    for (idx, p) in param_slice.iter().enumerate() {
        let Some(plan) = plan_objc_param(maps, p, idx, &mut used) else {
            return;
        };
        plans.push(plan);
    }

    let sig_key = format!(
        "{}#{}#{}",
        if m.is_class_method { "C" } else { "I" },
        mname,
        plans.iter().map(|p| p.dedupe_ty.as_str()).collect::<Vec<_>>().join(",")
    );
    if !seen_methods.insert(sig_key) {
        return;
    }

    let sym = format!("{sym_pfx}_m_{}", *wrap_count);
    *wrap_count += 1;

    let mut c_params = Vec::new();
    let mut ext_params = Vec::new();
    let mut dark_params = Vec::new();
    let mut call_args = Vec::new();

    // Note: in ObjC, `init...` methods consume the uninitialized receiver returned by `alloc`
    // and return the initialized object (potentially a different pointer). Taking `in self` still
    // works cleanly under ARC (`[(__bridge T *)__self init...]`) because our trampoline returns
    // `(__bridge_retained void *)` for the result!
    let receiver = if m.is_class_method {
        cls.name.clone()
    } else {
        c_params.push("void *__self".to_owned());
        ext_params.push("self_ptr: Ptr(u8)".to_owned());
        dark_params.push("in self".to_owned());
        call_args.push("self.ptr".to_owned());
        if cls.is_protocol {
            format!("(__bridge id<{}>)__self", cls.name)
        } else {
            format!("(__bridge {} *)__self", cls.name)
        }
    };

    for (i, p) in plans.iter().enumerate() {
        if p.c_trampoline_param_ty.contains(&format!("__fn_p{i}")) {
            c_params.push(p.c_trampoline_param_ty.replace(&format!("__fn_p{i}"), &format!("__p{i}")));
        } else {
            c_params.push(format!("{} __p{i}", p.c_trampoline_param_ty));
        }
        ext_params.push(format!("{}: {}", p.dark_name, p.extern_ty));
        dark_params.push(format!("{}: {}", p.dark_name, p.dark_sig_ty));
        call_args.push(p.dark_call_arg.clone());
    }

    let mut objc_fwd: Vec<&str> = plans.iter().map(|p| p.objc_forward_expr.as_str()).collect();
    if has_nserror_out {
        objc_fwd.push("&__dark_err");
    }
    let objc_call = format_objc_msg_send(&receiver, &m.selector, &objc_fwd);

    let is_safe = is_safe_item(spec, &[&m.selector, &mname, &format!("{dname}.{mname}")]);
    let unsafe_attr = if is_safe { "" } else { "    @unsafe\n" };
    let label = format!("{}[{} {}]", if m.is_class_method { "+" } else { "-" }, cls.name, m.selector);

    emit_objc_trampoline_pair(
        &sym,
        &label,
        &mname,
        "    ",
        unsafe_attr,
        spec.catch_exceptions,
        has_nserror_out,
        &objc_call,
        ret_plan,
        c_params,
        ext_params,
        dark_params,
        call_args,
        wrap_m,
        extern_decls,
        ext_body,
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_objc_c_fn(
    f: &CFunction,
    dname: &str,
    sym_pfx: &str,
    spec: &CImportSpec,
    maps: &ObjCNameMaps<'_>,
    wrap_m: &mut String,
    wrap_count: &mut usize,
    extern_decls: &mut String,
    fn_decls: &mut String,
) {
    let Some(ret_plan) = plan_objc_ret(maps, &f.ret, false, None, f.ret_nonnull) else {
        return;
    };
    let mut plans = Vec::with_capacity(f.params.len());
    let mut used = HashSet::new();
    used.insert("ret_val".to_owned());
    for (idx, p) in f.params.iter().enumerate() {
        let Some(plan) = plan_objc_param(maps, p, idx, &mut used) else {
            return;
        };
        plans.push(plan);
    }

    let sym = format!("{sym_pfx}_fn_{}", *wrap_count);
    *wrap_count += 1;

    let c_params: Vec<String> = plans
        .iter()
        .enumerate()
        .map(|(i, p)| {
            if p.c_trampoline_param_ty.contains(&format!("__fn_p{i}")) {
                p.c_trampoline_param_ty.replace(&format!("__fn_p{i}"), &format!("__p{i}"))
            } else {
                format!("{} __p{i}", p.c_trampoline_param_ty)
            }
        })
        .collect();
    let ext_params: Vec<String> = plans.iter().map(|p| format!("{}: {}", p.dark_name, p.extern_ty)).collect();
    let dark_params: Vec<String> = plans.iter().map(|p| format!("{}: {}", p.dark_name, p.dark_sig_ty)).collect();
    let call_args: Vec<String> = plans.iter().map(|p| p.dark_call_arg.clone()).collect();
    let objc_fwd: Vec<&str> = plans.iter().map(|p| p.objc_forward_expr.as_str()).collect();
    let objc_call = format!("{}({})", f.name, objc_fwd.join(", "));

    let is_safe = is_safe_item(spec, &[&f.name, dname]);
    let unsafe_attr = if is_safe { "" } else { "@unsafe\n" };

    emit_objc_trampoline_pair(
        &sym,
        &f.name,
        dname,
        "",
        unsafe_attr,
        spec.catch_exceptions,
        false,
        &objc_call,
        ret_plan,
        c_params,
        ext_params,
        dark_params,
        call_args,
        wrap_m,
        extern_decls,
        fn_decls,
    );
}

/// Compiles Objective-C ARC trampolines to a content-hash-cached LLVM bitcode (`.bc`) file,
/// alongside a `.bc.libs` sidecar listing `objc`, requested macOS frameworks, and any user `.dylib`.
fn compile_objc_bitcode(spec: &CImportSpec, wrapper_src: &str) -> Result<String, String> {
    let mut hasher = DefaultHasher::new();
    wrapper_src.hash(&mut hasher);
    spec.include_dirs.hash(&mut hasher);
    spec.defines.hash(&mut hasher);
    spec.library.hash(&mut hasher);
    spec.frameworks.hash(&mut hasher);
    let hash = hasher.finish();

    let cache_dir: PathBuf = std::env::temp_dir().join("dark_objc_bc_cache");
    let _ = std::fs::create_dir_all(&cache_dir);
    let bc_path = cache_dir.join(format!("dark_objc_{hash:016x}.bc"));

    if !bc_path.exists() {
        emit_bitcode_in_process(spec, "dark_objc_wrap.m", wrapper_src, &bc_path)?;
    }

    let mut libs = vec!["objc".to_owned()];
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
