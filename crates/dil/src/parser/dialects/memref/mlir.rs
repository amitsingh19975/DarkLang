//! `memref` for MLIR: an allocation has two operand groups (the dynamic sizes, and the symbols of its layout map), whose sizes it wants as an attribute.

use dark_lang_common::index::Index as _;
use crate::parser::ir::{
    context::Context,
    ids::OpId,
    mlir::{MlirAttr, MlirAttrs},
    module::Module,
};

pub(super) fn attrs(
    ctx: &Context,
    module: &Module,
    op: OpId,
    attrs: &mut MlirAttrs,
) -> Result<(), String> {
    use crate::parser::ir::{attr::AttrValue, types::Type};
    let data = module.op(op);
    // an attribute of the op, as the IR keeps it
    let own = |key: &str| -> Option<&AttrValue> {
        let AttrValue::Dict(items, _) = ctx.get_attr(data.attrs)? else {
            return None;
        };
        let key = module.attr_key(key);
        items
            .iter()
            .find(|(k, _)| *k == key)
            .and_then(|(_, v)| ctx.get_attr(*v))
    };
    let int = |v: &AttrValue| match v {
        AttrValue::Int(id, _) => module.get_int(*id).map(|n| n as i64),
        AttrValue::Typed { value, .. } => match ctx.get_attr(*value) {
            Some(AttrValue::Int(id, _)) => module.get_int(*id).map(|n| n as i64),
            _ => None,
        },
        _ => None,
    };
    // a list of integers where an entry that is an operand is a placeholder: the numbers (MLIR's dynamic marker for an operand) and how many are operands
    let entries = |key: &str| -> Option<(Vec<i64>, i32)> {
        let AttrValue::List(items, _) = own(key)? else {
            return None;
        };
        let mut dynamic = 0;
        let numbers = items
            .iter()
            .map(|v| {
                int(v).unwrap_or_else(|| {
                    dynamic += 1;
                    i64::MIN
                })
            })
            .collect();
        Some((numbers, dynamic))
    };
    let i32t = ctx.intern_type(Type::Integer(32));
    let i64t = ctx.intern_type(Type::Integer(64));
    match module.get_string(data.name) {
        // `subview` and `reinterpret_cast`: the static part of the offsets, sizes and strides, and how many of each are operands
        "memref.subview" | "memref.reinterpret_cast" => {
            let (offsets, sizes, strides) = (
                entries("static_offsets").ok_or("no offsets")?,
                entries("static_sizes").ok_or("no sizes")?,
                entries("static_strides").ok_or("no strides")?,
            );
            attrs.set(
                "operandSegmentSizes",
                MlirAttr::DenseI32(vec![1, offsets.1, sizes.1, strides.1]),
            );
            attrs.set("static_offsets", MlirAttr::DenseI64(offsets.0));
            attrs.set("static_sizes", MlirAttr::DenseI64(sizes.0));
            attrs.set("static_strides", MlirAttr::DenseI64(strides.0));
        }
        "memref.expand_shape" => {
            if let Some((shape, _)) = entries("static_output_shape") {
                attrs.set("static_output_shape", MlirAttr::DenseI64(shape));
            }
        }
        "memref.prefetch" => {
            for (ours, theirs) in [("is_write", "isWrite"), ("is_data_cache", "isDataCache")] {
                if let Some(v) = own(ours) {
                    attrs.set(theirs, MlirAttr::Ir(v.clone()));
                }
            }
            if let Some(n) = own("locality_hint").and_then(int) {
                attrs.set("localityHint", MlirAttr::Int(n, Some(i32t)));
            }
        }
        "memref.assume_alignment" => {
            if let Some(n) = own("alignment").and_then(int) {
                attrs.set("alignment", MlirAttr::Int(n, Some(i32t)));
            }
        }
        "memref.transpose" => {
            if let Some(AttrValue::List(order, _)) = own("permutation") {
                let order: Option<Vec<u32>> = order.iter().map(|v| int(v).map(|n| n as u32)).collect();
                attrs.set("permutation", MlirAttr::Permutation(order.ok_or("a permutation that is not numbers")?));
            }
        }
        // the kind is a number of MLIR's enum (`AtomicRMWKind`), in the order MLIR has them: by name
        "memref.atomic_rmw" => {
            let kind = match own("kind") {
                Some(AttrValue::Str(s, _)) => module.get_string(*s).to_owned(),
                Some(AttrValue::Id(id, _)) => module.get_ident(*id).to_owned(),
                _ => return Err("an atomic update with no kind".into()),
            };
            let code = [
                "addf", "addi", "andi", "assign", "maximumf", "maxnumf", "maxs", "maxu", "minimumf",
                "minnumf", "mins", "minu", "mulf", "muli", "ori", "xori",
            ]
            .iter()
            .position(|k| *k == kind)
            .ok_or_else(|| format!("MLIR has no atomic update `{kind}`"))?;
            attrs.set("kind", MlirAttr::Int(code as i64, Some(i64t)));
        }
        "memref.load" | "memref.store" => {
            if let Some(v) = attrs.take("nontemporal") {
                if let Some(b) = v.as_flag_bool() {
                    attrs.set("nontemporal", MlirAttr::Bool(b));
                }
            }
            // `readonly` is a DIL-internal hint consumed by `memref/lower.rs`; MLIR's
            // `memref.load` has no `readonly` attribute.
            attrs.take("readonly");
        }
        "memref.dealloc" | "memref.realloc" => {
            // `unchecked` is a DIL ownership-pass annotation; MLIR's memref ops have no such attribute.
            attrs.take("unchecked");
        }
        _ => {}
    }
    if matches!(
        module.get_string(data.name),
        "memref.alloca" | "memref.alloc"
    ) {
        if let Some(n) = own("alignment").and_then(int) {
            attrs.set("alignment", MlirAttr::Int(n, Some(i64t)));
        }
        attrs.set(
            "operandSegmentSizes",
            MlirAttr::DenseI32(vec![data.operands.len() as i32, 0]),
        );
    }
    Ok(())
}

/// Builds a rank-1 MLIR `memref<?xT>` (or `memref<NxT>`) descriptor from a raw `!llvm.ptr` and `index` length:
/// `!llvm.struct<(ptr, ptr, i64, array<1 x i64>, array<1 x i64>)>` cast via `builtin.unrealized_conversion_cast`
/// (which cancels out during MLIR's `convert-memref-to-llvm` + `reconcile-unrealized-casts`).
fn build_rank1_memref(
    ctx: &Context,
    module: &Module,
    emit: &mut crate::parser::ir::mlir::MlirEmit,
    ptr: crate::parser::ir::mlir::MlirValue,
    len_index: crate::parser::ir::mlir::MlirValue,
    res_ty: crate::parser::ir::ids::TypeId,
) -> crate::parser::ir::mlir::MlirValue {
    use crate::parser::ir::types::{Dim, Field, StructLayout, Type};
    let word = ctx.intern_type(Type::Integer(module.target.pointer_width()));
    let ptr_ty = ctx.intern_type(Type::Ptr);
    let arr1 = ctx.intern_type(Type::Array {
        elem: word,
        len: Dim::Fixed(1),
    });
    let fields = [
        ("alloc", ptr_ty),
        ("aligned", ptr_ty),
        ("offset", word),
        ("sizes", arr1),
        ("strides", arr1),
    ]
    .into_iter()
    .map(|(n, ty)| Field {
        name: module.intern_string(n),
        ty,
    })
    .collect();
    let desc_ty = ctx.intern_type(Type::Struct {
        fields,
        layout: StructLayout::empty(),
    });
    let c0 = emit.op("arith.constant", &[], &[word], vec![("value", MlirAttr::Int(0, Some(word)))])[0];
    let c1 = emit.op("arith.constant", &[], &[word], vec![("value", MlirAttr::Int(1, Some(word)))])[0];
    let len_w = emit.op("arith.index_cast", &[len_index], &[word], vec![])[0];
    let d0 = emit.op("llvm.mlir.undef", &[], &[desc_ty], vec![])[0];
    let d1 = emit.op("llvm.insertvalue", &[d0, ptr], &[desc_ty], vec![("position", MlirAttr::DenseI64(vec![0]))])[0];
    let d2 = emit.op("llvm.insertvalue", &[d1, ptr], &[desc_ty], vec![("position", MlirAttr::DenseI64(vec![1]))])[0];
    let d3 = emit.op("llvm.insertvalue", &[d2, c0], &[desc_ty], vec![("position", MlirAttr::DenseI64(vec![2]))])[0];
    let d4 = emit.op("llvm.insertvalue", &[d3, len_w], &[desc_ty], vec![("position", MlirAttr::DenseI64(vec![3, 0]))])[0];
    let d5 = emit.op("llvm.insertvalue", &[d4, c1], &[desc_ty], vec![("position", MlirAttr::DenseI64(vec![4, 0]))])[0];
    emit.op("builtin.unrealized_conversion_cast", &[d5], &[res_ty], vec![])[0]
}

/// Extracts the aligned base `!llvm.ptr` of a `memref` for MLIR.
/// For ranked memrefs, casts directly to the MLIR memref LLVM descriptor struct and extracts
/// field 1 (`aligned: !llvm.ptr`) without round-tripping through `inttoptr` (preserving LLVM
/// pointer provenance & cancelling out with `build_rank1_memref`).
fn extract_aligned_ptr(
    ctx: &Context,
    module: &Module,
    emit: &mut crate::parser::ir::mlir::MlirEmit,
    mem: crate::parser::ir::mlir::MlirValue,
    mem_ty: Option<crate::parser::ir::ids::TypeId>,
) -> crate::parser::ir::mlir::MlirValue {
    use crate::parser::ir::types::{Dim, Field, StructLayout, Type};
    let word = ctx.intern_type(Type::Integer(module.target.pointer_width()));
    let ptr_ty = ctx.intern_type(Type::Ptr);
    if let Some(mty) = mem_ty
        && let Some(Type::Memref { dims, .. }) = ctx.get_type(mty.base())
    {
        let rank = dims.len() as u64;
        let fields = if rank == 0 {
            vec![
                Field { name: module.intern_string("alloc"), ty: ptr_ty },
                Field { name: module.intern_string("aligned"), ty: ptr_ty },
                Field { name: module.intern_string("offset"), ty: word },
            ]
        } else {
            let arr = ctx.intern_type(Type::Array {
                elem: word,
                len: Dim::Fixed(rank),
            });
            vec![
                Field { name: module.intern_string("alloc"), ty: ptr_ty },
                Field { name: module.intern_string("aligned"), ty: ptr_ty },
                Field { name: module.intern_string("offset"), ty: word },
                Field { name: module.intern_string("sizes"), ty: arr },
                Field { name: module.intern_string("strides"), ty: arr },
            ]
        };
        let desc_ty = ctx.intern_type(Type::Struct {
            fields: fields.into_iter().collect(),
            layout: StructLayout::empty(),
        });
        let desc = emit.op("builtin.unrealized_conversion_cast", &[mem], &[desc_ty], vec![])[0];
        return emit.op(
            "llvm.extractvalue",
            &[desc],
            &[ptr_ty],
            vec![("position", MlirAttr::DenseI64(vec![1]))],
        )[0];
    }
    let index = ctx.intern_type(Type::Index);
    let idx = emit.op("memref.extract_aligned_pointer_as_index", &[mem], &[index], vec![])[0];
    let w = emit.op("arith.index_cast", &[idx], &[word], vec![])[0];
    emit.op("llvm.inttoptr", &[w], &[ptr_ty], vec![])[0]
}

/// Converts DIL-specific `memref` ops (`from_ptr`, `as_ptr`, `leak`, identity-layout 1D `subview`,
/// non-byte-source `view`, generic `alloc`/`alloca`, and shared-runtime `global`) directly to MLIR ops.
pub(super) fn convert(
    ctx: &Context,
    module: &Module,
    op: OpId,
    emit: &mut crate::parser::ir::mlir::MlirEmit,
) -> Result<bool, String> {
    use crate::parser::ir::{
        attr::AttrValue,
        mlir::{operands_of, result_type},
        types::{Dim, Type},
    };
    let op_name = module.get_string(module.op(op).name);
    if op_name == "memref.from_ptr" {
        let ops = operands_of(module, op);
        let [ptr, len] = ops[..] else {
            return Err("memref.from_ptr expects a pointer and a length".into());
        };
        let res_ty = result_type(module, op, 0).ok_or("memref.from_ptr has no result")?;
        let Some(Type::Memref { dims, attrs, .. }) = ctx.get_type(res_ty.base()) else {
            return Err("memref.from_ptr result must be a memref".into());
        };
        if dims.len() != 1 || attrs.is_valid() {
            return Err("memref.from_ptr requires a contiguous 1D memref result".into());
        }
        let m = build_rank1_memref(ctx, module, emit, ptr, len, res_ty);
        emit.replace_with(&[m]);
        return Ok(true);
    }
    if op_name == "memref.as_ptr" {
        let ops = operands_of(module, op);
        let [mem] = ops[..] else {
            return Err("memref.as_ptr expects a memref operand".into());
        };
        let mem_ty = module.op(op).operands.first().map(|u| module.value(u.value).ty);
        let ptr = extract_aligned_ptr(ctx, module, emit, mem, mem_ty);
        emit.replace_with(&[ptr]);
        return Ok(true);
    }
    // 1D identity-layout `memref.subview %m[%off][%len][1] : memref<?xT> to memref<?xT>`:
    // MLIR's `memref.subview` verifier requires a strided result layout whenever the offset is
    // dynamic or non-zero, whereas DIL identity-layout subview folds the offset into `aligned`
    // (offset = 0). Lower that case directly via pointer arithmetic + descriptor cast.
    if op_name == "memref.subview" {
        let data = module.op(op);
        let src_ty = data.operands.first().map(|u| module.value(u.value).ty);
        let res_ty = result_type(module, op, 0);
        if let (
            Some(src_ty),
            Some(res_ty),
        ) = (src_ty, res_ty)
            && let (
                Some(Type::Memref { elem: src_elem, dims: src_dims, attrs: src_attrs }),
                Some(Type::Memref { elem: res_elem, dims: res_dims, attrs: res_attrs }),
            ) = (ctx.get_type(src_ty.base()).cloned(), ctx.get_type(res_ty.base()).cloned())
            && src_dims.len() == 1
            && res_dims.len() == 1
            && !src_attrs.is_valid()
            && !res_attrs.is_valid()
            && src_elem == res_elem
        {
            let own = |key: &str| -> Option<&AttrValue> {
                let AttrValue::Dict(items, _) = ctx.get_attr(data.attrs)? else { return None };
                let key = module.attr_key(key);
                items.iter().find(|(k, _)| *k == key).and_then(|(_, v)| ctx.get_attr(*v))
            };
            let entry_int = |key: &str| -> Option<Option<i64>> {
                let AttrValue::List(items, _) = own(key)? else { return None };
                let v = items.first()?;
                Some(match v {
                    AttrValue::Int(id, _) => module.get_int(*id).map(|n| n as i64),
                    AttrValue::Typed { value, .. } => match ctx.get_attr(*value) {
                        Some(AttrValue::Int(id, _)) => module.get_int(*id).map(|n| n as i64),
                        _ => None,
                    },
                    _ => None,
                })
            };
            if let (Some(off_static), Some(size_static), Some(Some(1))) = (
                entry_int("static_offsets"),
                entry_int("static_sizes"),
                entry_int("static_strides"),
            ) && off_static != Some(0)
            {
                let ops = operands_of(module, op);
                let src = ops[0];
                let mut dyn_ops = ops[1..].iter().copied();
                let word = ctx.intern_type(Type::Integer(module.target.pointer_width()));
                let index = ctx.intern_type(Type::Index);
                let ptr_ty = ctx.intern_type(Type::Ptr);
                let base_ptr = extract_aligned_ptr(ctx, module, emit, src, Some(src_ty));
                let off_w = match off_static {
                    Some(k) => emit.op("arith.constant", &[], &[word], vec![("value", MlirAttr::Int(k, Some(word)))])[0],
                    None => {
                        let off_idx = dyn_ops.next().ok_or("memref.subview missing dynamic offset")?;
                        emit.op("arith.index_cast", &[off_idx], &[word], vec![])[0]
                    }
                };
                let size_idx = match size_static {
                    Some(n) => emit.op("arith.constant", &[], &[index], vec![("value", MlirAttr::Int(n, Some(index)))])[0],
                    None => dyn_ops.next().ok_or("memref.subview missing dynamic size")?,
                };
                let elem_llvm = if matches!(ctx.get_type(res_elem.base()), Some(Type::Index)) {
                    word
                } else {
                    res_elem
                };
                let stepped = emit.op(
                    "llvm.getelementptr",
                    &[base_ptr, off_w],
                    &[ptr_ty],
                    vec![
                        ("elem_type", MlirAttr::Type(elem_llvm)),
                        ("rawConstantIndices", MlirAttr::DenseI32(vec![i32::MIN])),
                    ],
                )[0];
                let m = build_rank1_memref(ctx, module, emit, stepped, size_idx, res_ty);
                emit.replace_with(&[m]);
                return Ok(true);
            }
        }
    }
    // 1D `memref.view` when source is not `i8` (e.g. `Slice.asBytes`: `memref<?xi64>` -> `memref<?xi8>`)
    // or when result element is a struct/pointer/index type that MLIR's `memref.view` cannot cast directly.
    if op_name == "memref.view" {
        let data = module.op(op);
        let src_ty = data.operands.first().map(|u| module.value(u.value).ty);
        let res_ty = result_type(module, op, 0);
        if let (Some(src_ty), Some(res_ty)) = (src_ty, res_ty)
            && let (
                Some(Type::Memref { elem: src_elem, dims: src_dims, attrs: src_attrs }),
                Some(Type::Memref { elem: res_elem, dims: res_dims, attrs: res_attrs }),
            ) = (ctx.get_type(src_ty.base()).cloned(), ctx.get_type(res_ty.base()).cloned())
            && src_dims.len() == 1
            && res_dims.len() == 1
            && !src_attrs.is_valid()
            && !res_attrs.is_valid()
        {
            let src_is_i8 = matches!(ctx.get_type(src_elem.base()), Some(Type::Integer(8)));
            let res_is_simple = matches!(
                ctx.get_type(res_elem.base()),
                Some(Type::Integer(_) | Type::Float(_) | Type::Vector { .. })
            );
            if !src_is_i8 || !res_is_simple {
                let ops = operands_of(module, op);
                let src = ops[0];
                let mut dyn_ops = ops[1..].iter().copied();
                let own = |key: &str| -> Option<&AttrValue> {
                    let AttrValue::Dict(items, _) = ctx.get_attr(data.attrs)? else { return None };
                    let key = module.attr_key(key);
                    items.iter().find(|(k, _)| *k == key).and_then(|(_, v)| ctx.get_attr(*v))
                };
                let shift_static = own("static_byte_shift").and_then(|a| {
                    let AttrValue::List(items, _) = a else { return None };
                    match items.first()? {
                        AttrValue::Int(id, _) => Some(module.get_int(*id).map(|n| n as i64)),
                        AttrValue::Typed { value, .. } => match ctx.get_attr(*value) {
                            Some(AttrValue::Int(id, _)) => Some(module.get_int(*id).map(|n| n as i64)),
                            _ => Some(None),
                        },
                        _ => Some(None),
                    }
                });
                let word = ctx.intern_type(Type::Integer(module.target.pointer_width()));
                let index = ctx.intern_type(Type::Index);
                let ptr_ty = ctx.intern_type(Type::Ptr);
                let base_ptr = extract_aligned_ptr(ctx, module, emit, src, Some(src_ty));
                let ptr = match shift_static {
                    Some(Some(0)) => base_ptr,
                    Some(Some(k)) => {
                        let k_w = emit.op("arith.constant", &[], &[word], vec![("value", MlirAttr::Int(k, Some(word)))])[0];
                        let elem_llvm = if matches!(ctx.get_type(src_elem.base()), Some(Type::Index)) { word } else { src_elem };
                        emit.op(
                            "llvm.getelementptr",
                            &[base_ptr, k_w],
                            &[ptr_ty],
                            vec![
                                ("elem_type", MlirAttr::Type(elem_llvm)),
                                ("rawConstantIndices", MlirAttr::DenseI32(vec![i32::MIN])),
                            ],
                        )[0]
                    }
                    _ => {
                        let shift_idx = dyn_ops.next().ok_or("memref.view missing byte shift")?;
                        let shift_w = emit.op("arith.index_cast", &[shift_idx], &[word], vec![])[0];
                        let elem_llvm = if matches!(ctx.get_type(src_elem.base()), Some(Type::Index)) { word } else { src_elem };
                        emit.op(
                            "llvm.getelementptr",
                            &[base_ptr, shift_w],
                            &[ptr_ty],
                            vec![
                                ("elem_type", MlirAttr::Type(elem_llvm)),
                                ("rawConstantIndices", MlirAttr::DenseI32(vec![i32::MIN])),
                            ],
                        )[0]
                    }
                };
                let len_idx = match res_dims[0] {
                    Dim::Fixed(n) => emit.op("arith.constant", &[], &[index], vec![("value", MlirAttr::Int(n as i64, Some(index)))])[0],
                    Dim::Dynamic => dyn_ops.next().ok_or("memref.view missing dynamic size")?,
                    Dim::Param(_) => return Err("memref.view with generic dimension".into()),
                };
                let m = build_rank1_memref(ctx, module, emit, ptr, len_idx, res_ty);
                emit.replace_with(&[m]);
                return Ok(true);
            }
        }
    }
    if op_name == "memref.global" && module.op(op).sym_name.is_valid() {
        // the bytes live in the shared runtime, and every module the JIT makes only declares the symbol (a `memref.global` with no initial value
        // is an external declaration for MLIR): defined once, shared by every function
        let data = module.op(op);
        let own = |key: &str| -> Option<&AttrValue> {
            let AttrValue::Dict(items, _) = ctx.get_attr(data.attrs)? else { return None };
            let key = module.attr_key(key);
            items.iter().find(|(k, _)| *k == key).and_then(|(_, v)| ctx.get_attr(*v))
        };
        let Some(AttrValue::Type(ty, _)) = own("type") else { return Err("a global needs a type".into()) };
        let Some(Type::Memref { elem, dims, .. }) = ctx.get_type(ty.base()) else { return Err("a global of a memref type".into()) };
        let mut count = 1u64;
        for d in dims.iter() {
            count = count.checked_mul(d.value().ok_or("a global of a size that is not known")? as u64).ok_or("a global too large")?;
        }
        let held = ctx.intern_type(Type::Array { elem: *elem, len: crate::parser::ir::types::Dim::Fixed(count) });
        let size = crate::vm::memory::size_of(module, ctx, held)?;
        let name = module.get_ident(data.sym_name).to_owned();
        let constant = own("constant").is_some();
        let bytes = super::super::llvm::memory::data_of(module, ctx, name.clone(), size, own("initial_value"), constant)?;
        let mut attrs = vec![("sym_name", MlirAttr::Str(name)), ("type", MlirAttr::Type(*ty))];
        if constant {
            attrs.push(("constant", MlirAttr::Unit));
        }
        emit.data.push(bytes);
        emit.declare("memref.global", &[], attrs, 0);
        return Ok(true);
    }
    // an allocation of a size that is a value parameter (`memref.alloca() : memref<#gen.v<1>xf32>`): MLIR writes the size `?`, so it is an
    // operand, `gen.value 1`, which `gen-specialize` makes the number (or the size of the argument the parameter came from)
    if matches!(module.get_string(module.op(op).name), "memref.alloc" | "memref.alloca") {
        let data = module.op(op);
        let result = data.results.first().map(|(v, _)| module.value(*v).ty);
        if let Some(Type::Memref { dims, .. }) = result.and_then(|t| ctx.get_type(t.base())) {
            if dims.iter().any(|d| matches!(d, crate::parser::ir::types::Dim::Param(_))) {
                let index = ctx.intern_type(Type::Index);
                let mut given = crate::parser::ir::mlir::operands_of(module, op).into_iter();
                let mut sizes = Vec::new();
                for d in dims.iter() {
                    match d {
                        crate::parser::ir::types::Dim::Dynamic => sizes.extend(given.next()),
                        crate::parser::ir::types::Dim::Param(var) => {
                            sizes.extend(emit.op("gen.value", &[], &[index], vec![("index", MlirAttr::Int(i64::from(var.index), None))]));
                        }
                        crate::parser::ir::types::Dim::Fixed(_) => {}
                    }
                }
                let own = |key: &str| -> Option<&AttrValue> {
                    let AttrValue::Dict(items, _) = ctx.get_attr(data.attrs)? else { return None };
                    let key = module.attr_key(key);
                    items.iter().find(|(k, _)| *k == key).and_then(|(_, v)| ctx.get_attr(*v))
                };
                let mut attrs = vec![("operandSegmentSizes", MlirAttr::DenseI32(vec![sizes.len() as i32, 0]))];
                if let Some(AttrValue::Int(id, _)) = own("alignment") {
                    if let Some(n) = module.integer(*id).and_then(|n| n.to_i64()) {
                        attrs.push(("alignment", MlirAttr::Int(n, Some(ctx.intern_type(Type::Integer(64))))));
                    }
                }
                let name = if module.get_string(data.name) == "memref.alloc" { "memref.alloc" } else { "memref.alloca" };
                let made = emit.op(name, &sizes, &[result.unwrap_or(index)], attrs);
                emit.replace_with(&made);
                return Ok(true);
            }
        }
    }
    if module.get_string(module.op(op).name) != "memref.leak" {
        return Ok(false);
    }
    let operands = crate::parser::ir::mlir::operands_of(module, op);
    let results = module.op(op).results.len();
    emit.replace_with(&operands[..results.min(operands.len())]);
    Ok(true)
}
