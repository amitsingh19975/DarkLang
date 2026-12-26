//! `func` for MLIR: what the modes and purity tell LLVM.
//!
//! The hints are LLVM's, not MLIR's: MLIR drops the attributes of a memref parameter when it expands the descriptor, and has no
//! constructor for a function's `memory(...)`. So they are recorded on the function as typed attributes and applied to the LLVM function
//! when the module is translated (`dark-lang-mlir::orc`):
//!
//! * `dark.pointer_hints = [[argument, "llvm.noalias", ...], ...]`: for a pointer or memref parameter, the hints of its mode (`strip-ownership`
//!   turned `own`, `borrow`, `mut`, `out` into `noalias`, `readonly`, `nocapture`, `writeonly`). `argument` is the position in the argument list
//!   LLVM sees: a pointer is one argument, and a memref is its descriptor (allocated pointer, aligned pointer, offset, sizes, strides), whose
//!   hints belong to the aligned pointer, the second.
//! * `dark.range_hints = [[position, bits, lower, upper], ...]`: a parameter or the result that has a range (`{lo, hi}` in its `arg_attrs` or `res_attrs`) as LLVM's
//!   `range(iN lower, upper)` (`upper` is not included, and the range wraps when it is below `lower`), at `position`: 0 for the result, 1 and up for the parameters.
//!   Integers of up to 64 bits.
//! * `dark.memory`: `0` for a `pure` function that takes no address, `1` for one that only reads through the addresses it takes (`memory = "none"`
//!   or `"read"`, which `export-facts` wrote).
//!
//! The parameter attributes themselves are emptied: MLIR takes only dialect attributes there, and what is ours (`own`, `mut`) stays behind.

use dark_lang_common::index::Index as _;

use crate::parser::ir::{
    attr::AttrValue,
    context::Context,
    ids::OpId,
    mlir::{MlirAttr, MlirAttrs},
    module::Module,
    types::Type,
};
use crate::vm::ffi::Kind;

const HINTS: &[&str] = &[
    "noalias",
    "nocapture",
    "readonly",
    "writeonly",
    "nonnull",
    "noundef",
    "swiftself",
];

/// The number of arguments MLIR turns a parameter of type `ty` into, and which of them is the pointer that is accessed.
fn expansion(
    ctx: &Context,
    module: &Module,
    ty: crate::parser::ir::ids::TypeId,
) -> (usize, Option<usize>) {
    match ctx.get_type(ty.base()) {
        // the types are `lower-to-mlir`'s by now: a `ptr` is `!llvm.ptr`
        Some(Type::Dialect { kind, .. }) if module.get_string(*kind) == "llvm.ptr" => (1, Some(0)),
        Some(Type::Memref { dims, .. }) => (3 + 2 * dims.len(), Some(1)),
        Some(Type::Unranked { .. }) => (2, None),
        Some(Type::Ptr) => (1, Some(0)),
        _ => (1, None),
    }
}

/// Extracts a positive integer value from an attribute dict item (`key = N` or `key = N : i64`).
fn int_attr_u64(ctx: &Context, module: &Module, v: crate::parser::ir::ids::AttrId) -> Option<u64> {
    let n = match ctx.get_attr(v)? {
        AttrValue::Int(id, _) => module.get_int(*id)?,
        AttrValue::Typed { value, .. } => match ctx.get_attr(*value)? {
            AttrValue::Int(id, _) => module.get_int(*id)?,
            _ => return None,
        },
        _ => return None,
    };
    u64::try_from(n).ok().filter(|&x| x > 0)
}

/// `{lo, hi}` of a parameter or result entry as `[position, bits, lower, upper]` (the range LLVM spells: `lower` up to, not including, `upper`), for an integer of up to
/// 64 bits whose range is not all of the width.
fn range_hint(ctx: &Context, module: &Module, entry: &AttrValue, ty: crate::parser::ir::ids::TypeId, position: usize) -> Option<MlirAttr> {
    let AttrValue::Dict(items, _) = entry else { return None };
    let bound = |name: &str| {
        let key = module.attr_key(name);
        let (_, v) = items.iter().find(|(k, _)| *k == key)?;
        match ctx.get_attr(*v)? {
            AttrValue::Int(id, _) => module.get_int(*id),
            AttrValue::Typed { value, .. } => match ctx.get_attr(*value)? {
                AttrValue::Int(id, _) => module.get_int(*id),
                _ => None,
            },
            _ => None,
        }
    };
    let (lo, hi) = (bound("lo")?, bound("hi")?);
    let bits = match ctx.get_type(ty.base()) {
        Some(Type::Integer(bits)) => *bits,
        Some(Type::Index) => 64,
        _ => return None,
    };
    if !(1..=64).contains(&bits) {
        return None;
    }
    let mask: u64 = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
    let lower = lo as u64 & mask;
    let upper = (hi as u64).wrapping_add(1) & mask;
    // every value: LLVM does not take an empty or a full range
    if lower == upper {
        return None;
    }
    Some(MlirAttr::Array(vec![
        MlirAttr::Int(position as i64, None),
        MlirAttr::Int(i64::from(bits), None),
        MlirAttr::Int(lower as i64, None),
        MlirAttr::Int(upper as i64, None),
    ]))
}

pub(super) fn attrs(ctx: &Context, module: &Module, op: OpId, attrs: &mut MlirAttrs) {
    let op_name = module.get_string(module.op(op).name);
    if op_name == "func.call" {
        generic_bindings(ctx, module, op, attrs);
        let _ = attrs.take("tail");
        let _ = attrs.take("musttail");
        let _ = attrs.take("notail");
        return;
    }
    if op_name == "func.call_indirect" {
        let _ = attrs.take("tail");
        let _ = attrs.take("musttail");
        let _ = attrs.take("notail");
        return;
    }
    if op_name != "func.func" {
        return;
    }
    // a declaration is private: MLIR forbids a public function with no body
    if module.op(op).regions.is_empty() && attrs.get("sym_visibility").is_none() {
        attrs.set("sym_visibility", MlirAttr::Str("private".to_owned()));
    }
    // a value parameter used as a dimension of the signature is written `?` in MLIR, which has no other way to: `gen.dims` says which
    // dimension is which parameter, four numbers each (0 for an input or 1 for a result, its position, the dimension, the parameter), so
    // `gen-specialize` binds it from the sizes at a call and gives the instance those sizes
    if let Some(MlirAttr::Ir(AttrValue::Type(ty, _))) = attrs.get("function_type") {
        if let Some(Type::Func(sig)) = ctx.get_type(ty.base()) {
            let mut dims = Vec::new();
            for (io, types) in [(0i64, &sig.inputs), (1, &sig.outputs)] {
                for (position, t) in types.iter().enumerate() {
                    if let Some(Type::Tensor { dims: shape, .. } | Type::Memref { dims: shape, .. }) = ctx.get_type(t.base()) {
                        for (d, dim) in shape.iter().enumerate() {
                            if let crate::parser::ir::types::Dim::Param(var) = dim {
                                dims.extend([io, position as i64, d as i64, i64::from(var.index)]);
                            }
                        }
                    }
                }
            }
            if !dims.is_empty() {
                attrs.set("gen.dims", MlirAttr::DenseI64(dims));
            }
        }
    }
    let inputs = match attrs.get("function_type") {
        Some(MlirAttr::Ir(AttrValue::Type(ty, _))) => match ctx.get_type(ty.base()) {
            Some(Type::Func(sig)) => sig.inputs.to_vec(),
            _ => Vec::new(),
        },
        _ => Vec::new(),
    };
    let mut pointer_hints: Vec<MlirAttr> = Vec::new();
    let mut value_hints: Vec<MlirAttr> = Vec::new();
    if let Some(MlirAttr::Ir(AttrValue::List(entries, _))) = attrs.get("arg_attrs").cloned() {
        let mut start = 0usize;
        for (i, entry) in entries.iter().enumerate() {
            let (width, accessed) = inputs
                .get(i)
                .map_or((1, None), |t| expansion(ctx, module, *t));
            if let AttrValue::Dict(items, _) = entry {
                if let Some(at) = accessed {
                    let mut hints: Vec<MlirAttr> = items
                        .iter()
                        .filter(|(k, _)| HINTS.contains(&module.get_string(*k)))
                        .map(|(k, _)| MlirAttr::Str(format!("llvm.{}", module.get_string(*k))))
                        .collect();
                    for &(k, v) in items {
                        match module.get_string(k) {
                            "dereferenceable" => {
                                if let Some(n) = int_attr_u64(ctx, module, v) {
                                    hints.push(MlirAttr::Str(format!("llvm.dereferenceable={n}")));
                                }
                            }
                            "align" => {
                                if let Some(a) = int_attr_u64(ctx, module, v).filter(|a| a.is_power_of_two()) {
                                    hints.push(MlirAttr::Str(format!("llvm.align={a}")));
                                }
                            }
                            _ => {}
                        }
                    }
                    if !hints.is_empty() {
                        let mut entry = vec![MlirAttr::Int((start + at) as i64, None)];
                        entry.extend(hints);
                        pointer_hints.push(MlirAttr::Array(entry));
                    }
                } else if width == 1 {
                    let hints: Vec<MlirAttr> = items
                        .iter()
                        .filter(|(k, _)| module.get_string(*k) == "noundef")
                        .map(|(k, _)| MlirAttr::Str(format!("llvm.{}", module.get_string(*k))))
                        .collect();
                    if !hints.is_empty() {
                        let mut entry = vec![MlirAttr::Int((start + 1) as i64, None)];
                        entry.extend(hints);
                        value_hints.push(MlirAttr::Array(entry));
                    }
                }
            }
            start += width;
        }
    }
    // a range (and return value hints) on a parameter or on the result, for LLVM
    let outputs = match attrs.get("function_type") {
        Some(MlirAttr::Ir(AttrValue::Type(ty, _))) => match ctx.get_type(ty.base()) {
            Some(Type::Func(sig)) => sig.outputs.to_vec(),
            _ => Vec::new(),
        },
        _ => Vec::new(),
    };
    let mut range_hints: Vec<MlirAttr> = Vec::new();
    if let Some(MlirAttr::Ir(AttrValue::List(entries, _))) = attrs.get("arg_attrs").cloned() {
        let mut start = 0usize;
        for (i, entry) in entries.iter().enumerate() {
            if let Some(ty) = inputs.get(i) {
                range_hints.extend(range_hint(ctx, module, entry, *ty, start + 1));
                start += expansion(ctx, module, *ty).0;
            }
        }
    }
    if let Some(MlirAttr::Ir(AttrValue::List(entries, _))) = attrs.get("res_attrs").cloned() {
        if let ([entry], [ty]) = (&entries[..], &outputs[..]) {
            range_hints.extend(range_hint(ctx, module, entry, *ty, 0));
            let (width, accessed) = expansion(ctx, module, *ty);
            if width == 1
                && let AttrValue::Dict(items, _) = entry
            {
                let mut hints: Vec<MlirAttr> = items
                    .iter()
                    .filter(|(k, _)| {
                        let name = module.get_string(*k);
                        name == "noundef"
                            || (accessed.is_some() && matches!(name, "nonnull" | "noalias"))
                    })
                    .map(|(k, _)| MlirAttr::Str(format!("llvm.{}", module.get_string(*k))))
                    .collect();
                if accessed.is_some() {
                    for &(k, v) in items {
                        match module.get_string(k) {
                            "dereferenceable" => {
                                if let Some(n) = int_attr_u64(ctx, module, v) {
                                    hints.push(MlirAttr::Str(format!("llvm.dereferenceable={n}")));
                                }
                            }
                            "align" => {
                                if let Some(a) = int_attr_u64(ctx, module, v).filter(|a| a.is_power_of_two()) {
                                    hints.push(MlirAttr::Str(format!("llvm.align={a}")));
                                }
                            }
                            _ => {}
                        }
                    }
                }
                if !hints.is_empty() {
                    let mut out = vec![MlirAttr::Int(0, None)];
                    out.extend(hints);
                    value_hints.push(MlirAttr::Array(out));
                }
            }
        }
    }
    if !range_hints.is_empty() {
        attrs.set("dark.range_hints", MlirAttr::Array(range_hints));
    }
    // nothing stays on the parameters: MLIR takes only dialect attributes there, and the hints go to the LLVM function
    attrs.take("arg_attrs");
    attrs.take("res_attrs");
    attrs.take("cost");
    if !pointer_hints.is_empty() {
        attrs.set("dark.pointer_hints", MlirAttr::Array(pointer_hints));
    }
    if !value_hints.is_empty() {
        attrs.set("dark.value_hints", MlirAttr::Array(value_hints));
    }
    // purity & effect lattice: what the function does to memory
    // Semantic `dark.memory` kind (translated via `llvm::MemoryEffects` in `orc.rs`):
    // 0 = memory(none), 1 = memory(argmem: read), 2 = memory(argmem: write),
    // 3 = memory(argmem: readwrite), 4 = memory(read).
    let mut has_memory = false;
    let mut is_terminating_pure = false;
    if let Some(effect) = attrs.take("memory") {
        match effect.as_str(module) {
            Some("none") => {
                attrs.set("dark.memory", MlirAttr::Int(0, None));
                has_memory = true;
                is_terminating_pure = true;
            }
            Some("read") => {
                attrs.set("dark.memory", MlirAttr::Int(1, None));
                has_memory = true;
                is_terminating_pure = true;
            }
            Some("argmem_write") => {
                attrs.set("dark.memory", MlirAttr::Int(2, None));
                has_memory = true;
            }
            Some("argmem_readwrite") => {
                attrs.set("dark.memory", MlirAttr::Int(3, None));
                has_memory = true;
            }
            _ => {}
        }
    }
    if let Some(argmem) = attrs.take("argmem_effect")
        && !has_memory
    {
        match argmem.as_str(module) {
            Some("write") => {
                attrs.set("dark.memory", MlirAttr::Int(2, None));
                has_memory = true;
            }
            Some("readwrite") => {
                attrs.set("dark.memory", MlirAttr::Int(3, None));
                has_memory = true;
            }
            _ => {}
        }
    }
    let has_readonly = attrs.take("readonly").and_then(|a| a.as_flag_bool()).unwrap_or(false);
    let has_pure = attrs.take("pure").and_then(|a| a.as_flag_bool()).unwrap_or(false);
    let is_pure_effect = is_terminating_pure || has_pure;
    if !has_memory {
        if has_pure {
            fn type_has_addr(ctx: &Context, module: &Module, ty: crate::parser::ir::ids::TypeId) -> bool {
                if expansion(ctx, module, ty).1.is_some() {
                    return true;
                }
                match ctx.get_type(ty.base()) {
                    Some(Type::Struct { fields, .. }) => {
                        fields.iter().any(|f| type_has_addr(ctx, module, f.ty))
                    }
                    Some(Type::Array { elem, .. }) => type_has_addr(ctx, module, *elem),
                    _ => false,
                }
            }
            let takes_addr = inputs.iter().any(|&t| type_has_addr(ctx, module, t));
            // LLVM's argument memory is what pointer arguments point at: a pointer inside a struct or an array passed by
            // value is not one, so such a function is left for LLVM to work out
            let inside_a_value = inputs.iter().any(|&t| {
                matches!(ctx.get_type(t.base()), Some(Type::Struct { .. } | Type::Array { .. })) && type_has_addr(ctx, module, t)
            });
            if !inside_a_value {
                attrs.set("dark.memory", MlirAttr::Int(if takes_addr { 1 } else { 0 }, None));
            }
        } else if has_readonly {
            // `readonly` may read globals or indirect memory, not just direct pointer arguments.
            attrs.set("dark.memory", MlirAttr::Int(4, None));
        }
    }

    // Function-level LLVM passthrough attributes (`noinline`, `alwaysinline`, `inline`, `cold`,
    // `nounwind`, `noreturn`): MLIR's `convert-func-to-llvm` forwards `passthrough` directly to
    // LLVM function attributes, whereas raw unprefixed DIL attributes would be dropped.
    let mut passthrough: Vec<String> = Vec::new();
    if let Some(existing) = attrs.take("passthrough") {
        match existing {
            MlirAttr::Array(items) => {
                for item in items {
                    if let MlirAttr::Str(s) = item {
                        passthrough.push(s);
                    } else if let Some(s) = item.as_str(module) {
                        passthrough.push(s.to_owned());
                    }
                }
            }
            MlirAttr::Ir(AttrValue::List(items, _)) => {
                for item in items {
                    if let AttrValue::Str(s, _) = item {
                        passthrough.push(module.get_string(s).to_owned());
                    } else if let AttrValue::Id(i, _) = item {
                        passthrough.push(module.get_ident(i).to_owned());
                    }
                }
            }
            _ => {}
        }
    }
    let mut push_flag = |flag: &str| {
        if !passthrough.iter().any(|s| s == flag) {
            passthrough.push(flag.to_owned());
        }
    };
    let cc = attrs.take("cc").and_then(|a| a.as_str(module).map(str::to_owned));
    let is_naked = cc.as_deref() == Some("naked");
    if let Some(cc) = cc {
        attrs.set("dark.cc", MlirAttr::Str(cc));
    }

    let fn_notail = attrs.take("notail").and_then(|a| a.as_flag_bool()).unwrap_or(false);
    let fn_musttail = attrs.take("musttail").and_then(|a| a.as_flag_bool()).unwrap_or(false);
    let fn_tailcall = attrs.take("tailcall").and_then(|a| a.as_flag_bool()).unwrap_or(false);
    if !fn_notail && !is_naked {
        let mut saw_must = fn_musttail;
        let mut saw_tail = fn_tailcall;
        if !saw_must {
            let m = crate::parser::rewrite::Matchers::new(module, ctx);
            for &region in &module.op(op).regions {
                for &blk in &module.region(region).blocks {
                    for inner in module.block_ops(blk) {
                        let iname = module.get_string(module.op(inner).name);
                        if matches!(iname, "func.call" | "func.call_indirect") {
                            if m.attr(inner, "musttail").is_some() {
                                saw_must = true;
                                break;
                            } else if m.attr(inner, "tail").is_some() {
                                saw_tail = true;
                            }
                        }
                    }
                    if saw_must {
                        break;
                    }
                }
            }
        }
        if saw_must {
            attrs.set("dark.tailcall", MlirAttr::Str("musttail".to_owned()));
        } else if saw_tail {
            attrs.set("dark.tailcall", MlirAttr::Str("tail".to_owned()));
        }
    }

    let noinline = attrs.take("noinline").and_then(|a| a.as_flag_bool()).unwrap_or(false);
    let alwaysinline = attrs.take("alwaysinline").and_then(|a| a.as_flag_bool()).unwrap_or(false);
    let inlinehint = attrs.take("inlinehint").and_then(|a| a.as_flag_bool()).unwrap_or(false);
    let inline = attrs.take("inline").and_then(|a| a.as_flag_bool()).unwrap_or(false);
    if is_naked {
        push_flag("naked");
        push_flag("noinline");
    } else if noinline {
        push_flag("noinline");
    } else if alwaysinline {
        push_flag("alwaysinline");
    } else if inlinehint || inline {
        push_flag("inlinehint");
    }
    for (dil_key, llvm_flag) in [
        ("cold", "cold"),
        ("hot", "hot"),
        ("optsize", "optsize"),
        ("minsize", "minsize"),
        ("willreturn", "willreturn"),
        ("nounwind", "nounwind"),
        ("nofree", "nofree"),
        ("noreturn", "noreturn"),
        ("aarch64_pstate_sm_enabled", "aarch64_pstate_sm_enabled"),
        ("aarch64_pstate_sm_body", "aarch64_pstate_sm_body"),
        ("aarch64_new_za", "aarch64_new_za"),
        ("aarch64_in_za", "aarch64_in_za"),
        ("aarch64_out_za", "aarch64_out_za"),
        ("aarch64_inout_za", "aarch64_inout_za"),
        ("aarch64_preserves_za", "aarch64_preserves_za"),
    ] {
        if attrs.take(dil_key).and_then(|a| a.as_flag_bool()).unwrap_or(false) {
            push_flag(llvm_flag);
        }
    }
    if is_pure_effect {
        // LLVM 16+ requires `willreturn` + `nounwind` alongside `memory(none)`/`memory(argmem: read)`
        // to DCE, LICM, or speculatively hoist pure calls.
        push_flag("willreturn");
        push_flag("nounwind");
    }
    // Defined Dark functions never throw C++ exceptions; emit `nounwind` to cut `.eh_frame` bloat
    // and enable LLVM IPA/inlining/tail-call optimizations (skip bodyless `@import` and `naked`).
    let has_body = module.op(op).regions.first().is_some_and(|&r| !module.region(r).blocks.is_empty());
    if has_body && !is_naked {
        push_flag("nounwind");
    }
    if !passthrough.is_empty() {
        attrs.set(
            "passthrough",
            MlirAttr::Array(passthrough.into_iter().map(MlirAttr::Str).collect()),
        );
    }

    // Strip DIL-only compile-time attributes that MLIR's `func.func` does not consume.
    attrs.take("target");
    attrs.take("runtime");
    attrs.take("noexit");
    attrs.take("resource_release");
    attrs.take("resource_invalid");
    attrs.take("resource_args");
    attrs.take("resource_releases");
}

/// A function the shared runtime holds (a body-less `func.func` with the `runtime` attribute) is called through its **entry cell**, the
/// atomic word `name$entry` the runtime patches when the JIT has native code (see `dark_lang_common::runtime`):
///
/// ```text
/// func.func private @f(i64) -> i64 attributes {runtime}      llvm.mlir.global external @f$entry : !llvm.ptr
/// %r = func.call @f(%a) : (i64) -> i64                       %c = llvm.mlir.addressof @f$entry   (then the boxed call: see below)
///                                                            %e = llvm.load %c {ordering = acquire} : !llvm.ptr -> !llvm.ptr
///                                                            %r = llvm.call %e(%a) : !llvm.ptr, (i64) -> i64
/// ```
///
/// The arguments are scalars and pointers: a memref is expanded to its descriptor by MLIR's own function conversion, which a call through
/// a cell does not get. Any other call crosses as it is.
fn kind_bits(kind: Kind) -> u32 {
    match kind {
        Kind::F16 | Kind::BF16 => 16,
        Kind::F32 => 32,
        Kind::F80 => 80,
        Kind::F128 | Kind::PpcF128 => 128,
        _ => 64,
    }
}

pub(super) fn convert(
    ctx: &Context,
    module: &Module,
    op: OpId,
    emit: &mut crate::parser::ir::mlir::MlirEmit,
) -> Result<bool, String> {
    use crate::parser::ir::mlir::{ir_attr, operands_of, result_type};
    let name = module.get_string(module.op(op).name);
    let ptr = ctx.intern_type(Type::Ptr);
    let is_runtime = |decl: OpId| {
        let d = module.op(decl);
        module.get_string(d.name) == "func.func"
            && d.sym_name.is_valid()
            && d.regions.is_empty()
            && ir_attr(ctx, module, decl, "runtime").is_some()
    };
    match name {
        "func.func" if is_runtime(op) => {
            let cell = format!(
                "{}{}",
                module.get_ident(module.op(op).sym_name),
                dark_lang_common::runtime::ENTRY_SUFFIX
            );
            emit.declare(
                "llvm.mlir.global",
                &[],
                vec![
                    ("sym_name", MlirAttr::Str(cell)),
                    ("global_type", MlirAttr::Type(ptr)),
                    ("linkage", MlirAttr::ExternalLinkage),
                ],
                1,
            );
            Ok(true)
        }
        "func.call" => {
            let Some(MlirAttr::Ir(AttrValue::SymbolRef(path, _))) =
                ir_attr(ctx, module, op, "callee")
            else {
                return Ok(false);
            };
            // a C function (`lib = "..."`) that takes or returns a struct by value: LLVM does not follow the C ABI for an aggregate (it returns `{i32, i32}` in two
            // registers, where C packs `div_t` into one), so the call is made by the VM, which has libffi, and the function that makes it stays there
            if let Some(&callee) = path.last() {
                let declared = module.top_level_symbol(callee).filter(|&d| {
                    module.get_string(module.op(d).name) == "func.func" && ir_attr(ctx, module, d, "lib").is_some()
                });
                if let Some(MlirAttr::Ir(AttrValue::Type(ty, _))) = declared.and_then(|d| ir_attr(ctx, module, d, "function_type")) {
                    if let Ok(sig) = crate::vm::ffi::Signature::of(ctx, ty, false) {
                        let by_value = |k: &Kind| matches!(k, Kind::Struct(_));
                        if by_value(&sig.ret) || sig.params.iter().any(by_value) {
                            return Err("a call to a C function with a struct by value is made by the VM, not by native code".into());
                        }
                    }
                }
            }
            let Some(&callee) = path.last() else {
                return Ok(false);
            };
            if !module.top_level_symbol(callee).is_some_and(is_runtime) {
                return Ok(false);
            }
            let cell = format!(
                "{}{}",
                module.get_ident(callee),
                dark_lang_common::runtime::ENTRY_SUFFIX
            );
            let args = operands_of(module, op);
            let kinds = module
                .op(op)
                .operands
                .iter()
                .map(|u| Kind::of_scalar(ctx, module.value(u.value).ty))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| {
                    format!("a call through an entry cell takes scalars and pointers: {e}")
                })?;
            let output = result_type(module, op, 0);
            let ret_kind = match output {
                Some(t) => Some(Kind::of_scalar(ctx, t).map_err(|e| {
                    format!("a call through an entry cell returns a scalar or a pointer: {e}")
                })?),
                None => None,
            };
            let int = |bits| ctx.intern_type(Type::Integer(bits));
            let (i64t, i128t) = (int(64), int(128));
            let aligned = || MlirAttr::Int(16, Some(i64t));
            let word_buffer = |emit: &mut crate::parser::ir::mlir::MlirEmit, bits: u32| {
                let n = emit.op(
                    "arith.constant",
                    &[],
                    &[i64t],
                    vec![("value", MlirAttr::Int(bits.div_ceil(64) as i64, Some(i64t)))],
                );
                emit.op(
                    "llvm.alloca",
                    &[n[0]],
                    &[ptr],
                    vec![
                        ("elem_type", MlirAttr::Type(i64t)),
                        ("alignment", aligned()),
                    ],
                )[0]
            };

            // the cell holds a boxed entry (`dark_lang_dil::vm::boxed`): `void(RawValue *args, RawValue *ret)`
            let address = emit.op(
                "llvm.mlir.addressof",
                &[],
                &[ptr],
                vec![("global_name", MlirAttr::Symbol(cell))],
            );
            let entry = emit.op(
                "llvm.load",
                &[address[0]],
                &[ptr],
                vec![
                    ("alignment", MlirAttr::Int(8, Some(i64t))),
                    ("ordering", MlirAttr::Int(4, Some(i64t))),
                ],
            );
            let slots = emit.op(
                "arith.constant",
                &[],
                &[i64t],
                vec![("value", MlirAttr::Int(args.len() as i64 + 1, Some(i64t)))],
            );
            let base = emit.op(
                "llvm.alloca",
                &[slots[0]],
                &[ptr],
                vec![
                    ("elem_type", MlirAttr::Type(i128t)),
                    ("alignment", aligned()),
                ],
            );
            let slot = |emit: &mut crate::parser::ir::mlir::MlirEmit, i: usize| {
                emit.op(
                    "llvm.getelementptr",
                    &[base[0]],
                    &[ptr],
                    vec![
                        ("elem_type", MlirAttr::Type(i128t)),
                        ("rawConstantIndices", MlirAttr::DenseI32(vec![i as i32])),
                    ],
                )
            };
            for (i, (value, kind)) in args.iter().zip(&kinds).enumerate() {
                let source = module.value(module.op(op).operands[i].value).ty;
                let bits = match kind {
                    Kind::Int { bits, .. } if *bits > 128 => {
                        // too wide for a slot: the words go in a buffer and the slot points at it
                        let buffer = word_buffer(emit, *bits);
                        emit.op(
                            "llvm.store",
                            &[*value, buffer],
                            &[],
                            vec![("alignment", MlirAttr::Int(8, Some(i64t)))],
                        );
                        let address = emit.op("llvm.ptrtoint", &[buffer], &[i64t], vec![]);
                        emit.op("llvm.zext", &[address[0]], &[i128t], vec![])[0]
                    }
                    Kind::Int { bits: 128, .. } => *value,
                    Kind::Int { bits, .. } if *bits > 64 => {
                        emit.op("llvm.zext", &[*value], &[i128t], vec![])[0]
                    }
                    Kind::Int { .. } => {
                        // `index` is as wide as an address
                        let narrow = if matches!(ctx.get_type(source.base()), Some(Type::Index)) {
                            emit.op("arith.index_cast", &[*value], &[i64t], vec![])[0]
                        } else {
                            *value
                        };
                        emit.op("llvm.zext", &[narrow], &[i128t], vec![])[0]
                    }
                    Kind::Narrow(_) => return Err("a small float is not passed to native code".into()),
                    Kind::Struct(_) => return Err("a struct by value is not passed to native code".into()),
                    Kind::F128 => emit.op("llvm.bitcast", &[*value], &[i128t], vec![])[0],
                    Kind::F16 | Kind::BF16 | Kind::F32 | Kind::F64 | Kind::F80 | Kind::PpcF128 => {
                        let as_int =
                            emit.op("llvm.bitcast", &[*value], &[int(kind_bits(*kind))], vec![]);
                        emit.op("llvm.zext", &[as_int[0]], &[i128t], vec![])[0]
                    }
                    Kind::Ptr => {
                        let as_int = emit.op("llvm.ptrtoint", &[*value], &[i64t], vec![]);
                        emit.op("llvm.zext", &[as_int[0]], &[i128t], vec![])[0]
                    }
                    Kind::Vector { elem, lanes } => {
                        // the lanes go to memory as they are laid out there, and the slot points at them
                        let (stored, bytes) =
                            vector_to_memory(ctx, emit, *value, source, *elem, *lanes);
                        let count = emit.op(
                            "arith.constant",
                            &[],
                            &[i64t],
                            vec![("value", MlirAttr::Int(bytes as i64, Some(i64t)))],
                        )[0];
                        let buffer = emit.op(
                            "llvm.alloca",
                            &[count],
                            &[ptr],
                            vec![
                                ("elem_type", MlirAttr::Type(int(8))),
                                ("alignment", aligned()),
                            ],
                        )[0];
                        emit.op(
                            "llvm.store",
                            &[stored, buffer],
                            &[],
                            vec![("alignment", MlirAttr::Int(1, Some(i64t)))],
                        );
                        let address = emit.op("llvm.ptrtoint", &[buffer], &[i64t], vec![]);
                        emit.op("llvm.zext", &[address[0]], &[i128t], vec![])[0]
                    }
                    Kind::Memref { rank } => {
                        // the descriptor's words go in a buffer the slot points at: the aligned pointer (twice: the allocated one is not kept), the
                        // offset, the sizes and the strides, from the memref taken apart
                        let Some(Type::Memref { elem, .. }) = ctx.get_type(source.base()).cloned()
                        else {
                            return Err("a memref argument that is not a memref".into());
                        };
                        let index = ctx.intern_type(Type::Index);
                        let base = ctx.intern_type(Type::Memref {
                            elem,
                            dims: Default::default(),
                            attrs: crate::parser::ir::ids::AttrId::INVALID,
                        });
                        let aligned = emit.op(
                            "memref.extract_aligned_pointer_as_index",
                            &[*value],
                            &[index],
                            vec![],
                        );
                        let mut types = vec![base, index];
                        types.extend(std::iter::repeat(index).take(2 * *rank));
                        let meta =
                            emit.op("memref.extract_strided_metadata", &[*value], &types, vec![]);
                        let mut words = vec![aligned[0], aligned[0]];
                        words.extend_from_slice(&meta[1..]);
                        let buffer = word_buffer(emit, (3 + 2 * *rank as u32) * 64);
                        for (k, word) in words.iter().enumerate() {
                            let as_int = emit.op("arith.index_cast", &[*word], &[i64t], vec![]);
                            let at = emit.op(
                                "llvm.getelementptr",
                                &[buffer],
                                &[ptr],
                                vec![
                                    ("elem_type", MlirAttr::Type(i64t)),
                                    ("rawConstantIndices", MlirAttr::DenseI32(vec![k as i32])),
                                ],
                            );
                            emit.op(
                                "llvm.store",
                                &[as_int[0], at[0]],
                                &[],
                                vec![("alignment", MlirAttr::Int(8, Some(i64t)))],
                            );
                        }
                        let address = emit.op("llvm.ptrtoint", &[buffer], &[i64t], vec![]);
                        emit.op("llvm.zext", &[address[0]], &[i128t], vec![])[0]
                    }
                    Kind::Void => return Err("a void argument".into()),
                };
                let target = slot(emit, i);
                emit.op(
                    "llvm.store",
                    &[bits, target[0]],
                    &[],
                    vec![("alignment", aligned())],
                );
            }
            let result_slot = slot(emit, args.len());
            // a result wider than 128 bits is written where the caller says
            let wide_result = match ret_kind {
                Some(Kind::Vector { elem, lanes }) => {
                    let count = emit.op(
                        "arith.constant",
                        &[],
                        &[i64t],
                        vec![(
                            "value",
                            MlirAttr::Int((elem.bytes() * lanes as usize) as i64, Some(i64t)),
                        )],
                    )[0];
                    let buffer = emit.op(
                        "llvm.alloca",
                        &[count],
                        &[ptr],
                        vec![
                            ("elem_type", MlirAttr::Type(int(8))),
                            ("alignment", aligned()),
                        ],
                    )[0];
                    let address = emit.op("llvm.ptrtoint", &[buffer], &[i64t], vec![]);
                    let widened = emit.op("llvm.zext", &[address[0]], &[i128t], vec![]);
                    emit.op(
                        "llvm.store",
                        &[widened[0], result_slot[0]],
                        &[],
                        vec![("alignment", aligned())],
                    );
                    Some(buffer)
                }
                Some(Kind::Memref { rank }) => {
                    let buffer = word_buffer(emit, (3 + 2 * rank as u32) * 64);
                    let address = emit.op("llvm.ptrtoint", &[buffer], &[i64t], vec![]);
                    let widened = emit.op("llvm.zext", &[address[0]], &[i128t], vec![]);
                    emit.op(
                        "llvm.store",
                        &[widened[0], result_slot[0]],
                        &[],
                        vec![("alignment", aligned())],
                    );
                    Some(buffer)
                }
                Some(Kind::Int { bits, .. }) if bits > 128 => {
                    let buffer = word_buffer(emit, bits);
                    let address = emit.op("llvm.ptrtoint", &[buffer], &[i64t], vec![]);
                    let widened = emit.op("llvm.zext", &[address[0]], &[i128t], vec![]);
                    emit.op(
                        "llvm.store",
                        &[widened[0], result_slot[0]],
                        &[],
                        vec![("alignment", aligned())],
                    );
                    Some(buffer)
                }
                _ => None,
            };
            emit.op(
                "llvm.call",
                &[entry[0], base[0], result_slot[0]],
                &[],
                vec![
                    ("operandSegmentSizes", MlirAttr::DenseI32(vec![3, 0])),
                    ("op_bundle_sizes", MlirAttr::DenseI32(vec![])),
                ],
            );
            match (ret_kind, output) {
                (Some(kind), Some(ty)) => {
                    let value = match (kind, wide_result) {
                        (Kind::Vector { elem, lanes }, Some(buffer)) => {
                            vector_from_memory(ctx, emit, buffer, ty, elem, lanes)
                        }
                        (Kind::Memref { rank }, Some(buffer)) => {
                            // MLIR's descriptor struct, rebuilt from the words the callee wrote, cast to the memref it stands for
                            let llvm = ctx.extension::<crate::parser::dialects::llvm::LlvmTypes>();
                            let mut fields = vec![ptr, ptr, i64t];
                            if rank > 0 {
                                let array = llvm.array_of(ctx, module, i64t, rank as u32);
                                fields.extend([array, array]);
                            }
                            let descriptor = llvm.struct_of(ctx, module, &fields);
                            let word = |emit: &mut crate::parser::ir::mlir::MlirEmit, k: usize| {
                                let at = emit.op(
                                    "llvm.getelementptr",
                                    &[buffer],
                                    &[ptr],
                                    vec![
                                        ("elem_type", MlirAttr::Type(i64t)),
                                        ("rawConstantIndices", MlirAttr::DenseI32(vec![k as i32])),
                                    ],
                                );
                                emit.op(
                                    "llvm.load",
                                    &[at[0]],
                                    &[i64t],
                                    vec![("alignment", MlirAttr::Int(8, Some(i64t)))],
                                )[0]
                            };
                            let mut built =
                                emit.op("llvm.mlir.undef", &[], &[descriptor], vec![])[0];
                            for k in 0..3 + 2 * rank {
                                let mut word_value = word(emit, k);
                                if k < 2 {
                                    word_value =
                                        emit.op("llvm.inttoptr", &[word_value], &[ptr], vec![])[0];
                                }
                                let position = if k < 3 {
                                    vec![k as i64]
                                } else if k < 3 + rank {
                                    vec![3, (k - 3) as i64]
                                } else {
                                    vec![4, (k - 3 - rank) as i64]
                                };
                                built = emit.op(
                                    "llvm.insertvalue",
                                    &[built, word_value],
                                    &[descriptor],
                                    vec![("position", MlirAttr::DenseI64(position))],
                                )[0];
                            }
                            emit.op(
                                "builtin.unrealized_conversion_cast",
                                &[built],
                                &[ty],
                                vec![],
                            )[0]
                        }
                        (Kind::Int { .. }, Some(buffer)) => emit.op(
                            "llvm.load",
                            &[buffer],
                            &[ty],
                            vec![("alignment", MlirAttr::Int(8, Some(i64t)))],
                        )[0],
                        _ => {
                            let raw = emit.op(
                                "llvm.load",
                                &[result_slot[0]],
                                &[i128t],
                                vec![("alignment", aligned())],
                            );
                            match kind {
                                Kind::Int { bits: 128, .. } => raw[0],
                                Kind::Int { bits, .. } if bits > 64 => {
                                    emit.op("llvm.trunc", &[raw[0]], &[ty], vec![])[0]
                                }
                                Kind::Int { bits, .. } => {
                                    if matches!(ctx.get_type(ty.base()), Some(Type::Index)) {
                                        let narrow =
                                            emit.op("llvm.trunc", &[raw[0]], &[i64t], vec![]);
                                        emit.op("arith.index_cast", &[narrow[0]], &[ty], vec![])[0]
                                    } else {
                                        emit.op("llvm.trunc", &[raw[0]], &[int(bits)], vec![])[0]
                                    }
                                }
                                Kind::F128 => emit.op("llvm.bitcast", &[raw[0]], &[ty], vec![])[0],
                                Kind::F16
                                | Kind::BF16
                                | Kind::F32
                                | Kind::F64
                                | Kind::F80
                                | Kind::PpcF128 => {
                                    let narrow = emit.op(
                                        "llvm.trunc",
                                        &[raw[0]],
                                        &[int(kind_bits(kind))],
                                        vec![],
                                    );
                                    emit.op("llvm.bitcast", &[narrow[0]], &[ty], vec![])[0]
                                }
                                Kind::Ptr => {
                                    let narrow = emit.op("llvm.trunc", &[raw[0]], &[i64t], vec![]);
                                    emit.op("llvm.inttoptr", &[narrow[0]], &[ptr], vec![])[0]
                                }
                                Kind::Memref { .. } | Kind::Vector { .. } => {
                                    return Err("a result in memory is read from its buffer".into());
                                }
                                Kind::Narrow(_) => return Err("a small float is not returned from native code".into()),
                                Kind::Struct(_) => return Err("a struct by value is not returned from native code".into()),
                                Kind::Void => return Err("a void result".into()),
                            }
                        }
                    };
                    emit.replace_with(&[value]);
                }
                _ => emit.replace_with(&[]),
            }
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// The vector type with `lanes` lanes of `elem`, one-dimensional.
fn flat_vector(
    ctx: &Context,
    elem: crate::parser::ir::ids::TypeId,
    lanes: u32,
    scalable: bool,
) -> crate::parser::ir::ids::TypeId {
    let dim = if scalable {
        crate::parser::ir::types::VecDim::Scalable(lanes / crate::vm::memory::vscale() as u32)
    } else {
        crate::parser::ir::types::VecDim::Fixed(lanes)
    };
    ctx.intern_type(Type::Vector {
        elem,
        dims: smallvec::smallvec![dim],
    })
}

/// Whether a vector type of the IR is scalable.
fn is_scalable(ctx: &Context, ty: crate::parser::ir::ids::TypeId) -> bool {
    matches!(ctx.get_type(ty.base()), Some(Type::Vector { dims, .. }) if dims.iter().any(|d| matches!(d, crate::parser::ir::types::VecDim::Scalable(_))))
}

/// The element type and the shape of a vector type of the IR.
fn vector_parts(
    ctx: &Context,
    ty: crate::parser::ir::ids::TypeId,
) -> Option<(crate::parser::ir::ids::TypeId, usize)> {
    match ctx.get_type(ty.base()) {
        Some(Type::Vector { elem, dims }) => Some((*elem, dims.len())),
        _ => None,
    }
}

/// A vector value as the one-dimensional vector of lanes in the integer types that memory has them in (an `i3` lane is a byte, an `index` lane a
/// 64 bit integer); with the number of bytes it takes.
fn vector_to_memory(
    ctx: &Context,
    emit: &mut crate::parser::ir::mlir::MlirEmit,
    value: crate::parser::ir::mlir::MlirValue,
    source: crate::parser::ir::ids::TypeId,
    scalar: crate::vm::ffi::Scalar,
    lanes: u32,
) -> (crate::parser::ir::mlir::MlirValue, usize) {
    let (elem, rank) = vector_parts(ctx, source).expect("a vector argument has a vector type");
    let scalable = is_scalable(ctx, source);
    let flat = flat_vector(ctx, elem, lanes, scalable);
    let mut current = if rank > 1 {
        emit.op("vector.shape_cast", &[value], &[flat], vec![])[0]
    } else {
        value
    };
    if matches!(ctx.get_type(elem.base()), Some(Type::Index)) {
        let wide = flat_vector(ctx, ctx.intern_type(Type::Integer(64)), lanes, scalable);
        current = emit.op("arith.index_cast", &[current], &[wide], vec![])[0];
    } else if let crate::vm::ffi::Scalar::Int { bits, .. } = scalar {
        let storage = (scalar.bytes() * 8) as u32;
        if storage != bits {
            let wide = flat_vector(
                ctx,
                ctx.intern_type(Type::Integer(storage)),
                lanes,
                scalable,
            );
            current = emit.op("arith.extui", &[current], &[wide], vec![])[0];
        }
    }
    (current, scalar.bytes() * lanes as usize)
}

/// The vector value of type `ty` that the lanes at `buffer` are.
fn vector_from_memory(
    ctx: &Context,
    emit: &mut crate::parser::ir::mlir::MlirEmit,
    buffer: crate::parser::ir::mlir::MlirValue,
    ty: crate::parser::ir::ids::TypeId,
    scalar: crate::vm::ffi::Scalar,
    lanes: u32,
) -> crate::parser::ir::mlir::MlirValue {
    let (elem, rank) = vector_parts(ctx, ty).expect("a vector result has a vector type");
    let i64t = ctx.intern_type(Type::Integer(64));
    let index = matches!(ctx.get_type(elem.base()), Some(Type::Index));
    let storage_elem = match scalar {
        crate::vm::ffi::Scalar::Int { .. } if index => i64t,
        crate::vm::ffi::Scalar::Int { .. } => {
            ctx.intern_type(Type::Integer((scalar.bytes() * 8) as u32))
        }
        _ => elem,
    };
    let scalable = is_scalable(ctx, ty);
    let stored = flat_vector(ctx, storage_elem, lanes, scalable);
    let mut current = emit.op(
        "llvm.load",
        &[buffer],
        &[stored],
        vec![("alignment", MlirAttr::Int(1, Some(i64t)))],
    )[0];
    let flat = flat_vector(ctx, elem, lanes, scalable);
    if index {
        current = emit.op("arith.index_cast", &[current], &[flat], vec![])[0];
    } else if storage_elem != elem {
        current = emit.op("arith.trunci", &[current], &[flat], vec![])[0];
    }
    if rank > 1 {
        emit.op("vector.shape_cast", &[current], &[ty], vec![])[0]
    } else {
        current
    }
}

/// A call of a generic function (`gen.call` in MLIR) says what it binds each type parameter to, as DIL's `bindings_for_call` finds it:
/// `gen.types = [i64, unit, …]`, a type for a type parameter and a unit for a value parameter (those bind from the sizes at the call).
/// `gen-specialize` takes them as they are: a struct the call passes is laid out already, and its fields cannot be read back from it. A call
/// inside a generic function binds to that function's own parameters (`!gen.param<i>`), which its instance replaces.
fn generic_bindings(ctx: &Context, module: &Module, call: OpId, attrs: &mut MlirAttrs) {
    use crate::parser::ir::symbols::SymbolUse;
    let attr = |id: OpId, key| match ctx.get_attr(module.op(id).attrs) {
        Some(AttrValue::Dict(items, _)) => items.iter().find(|(k, _)| *k == key).and_then(|(_, v)| ctx.get_attr(*v)),
        _ => None,
    };
    let Some(AttrValue::SymbolRef(path, _)) = attr(call, module.keys.callee) else {
        return;
    };
    let use_ = SymbolUse {
        block: module.op(call).parent,
        op: call,
        path: path.iter().copied().collect(),
        at: dark_lang_common::lexer::token_buffer::TokenIndex::INVALID,
        ends: Default::default(),
    };
    let Ok(callee) = module.symbols.resolve(module, &use_) else {
        return;
    };
    let Some(AttrValue::List(params, _)) = attr(callee, module.keys.generics) else {
        return;
    };
    let Some(bindings) = super::bindings::bindings_for_call(module, ctx, call, callee) else {
        return;
    };
    let entries = (0..params.len() as u32)
        .map(|i| match bindings.at(i) {
            Some(crate::parser::ir::types::Binding::Type(t)) => MlirAttr::Type(t),
            _ => MlirAttr::Unit,
        })
        .collect();
    attrs.set("gen.types", MlirAttr::Array(entries));
    // what drops each parameter's values, for `gen-specialize`: a function, or a unit
    let drops = crate::parser::dialects::generic::DROPS;
    if let Some(MlirAttr::Ir(AttrValue::List(list, _))) = attrs.take(drops) {
        let list = list
            .into_iter()
            .map(|v| if matches!(v, AttrValue::SymbolRef(..) | AttrValue::Str(..)) { MlirAttr::Ir(v) } else { MlirAttr::Unit })
            .collect();
        attrs.set("gen.drops", MlirAttr::Array(list));
    }
}
