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
//! * `dark.memory`: `0` for a `pure` function that takes no address, `1` for one that only reads through the addresses it takes (`memory = "none"`
//!   or `"read"`, which `export-facts` wrote).
//!
//! The parameter attributes themselves are emptied: MLIR takes only dialect attributes there, and what is ours (`own`, `mut`) stays behind.

use dark_lang_common::index::Index as _;

use crate::vm::ffi::Kind;
use crate::parser::ir::{
    attr::AttrValue,
    context::Context,
    ids::OpId,
    mlir::{MlirAttr, MlirAttrs},
    module::Module,
    types::Type,
};

const HINTS: &[&str] = &["noalias", "nocapture", "readonly", "writeonly", "nonnull", "noundef"];

/// The number of arguments MLIR turns a parameter of type `ty` into, and which of them is the pointer that is accessed.
fn expansion(ctx: &Context, module: &Module, ty: crate::parser::ir::ids::TypeId) -> (usize, Option<usize>) {
    match ctx.get_type(ty.base()) {
        // the types are `lower-to-mlir`'s by now: a `ptr` is `!llvm.ptr`
        Some(Type::Dialect { kind, .. }) if module.get_string(*kind) == "llvm.ptr" => (1, Some(0)),
        Some(Type::Memref { dims, .. }) => (3 + 2 * dims.len(), Some(1)),
        Some(Type::Unranked { .. }) => (2, None),
        Some(Type::Ptr) => (1, Some(0)),
        _ => (1, None),
    }
}

pub(super) fn attrs(ctx: &Context, module: &Module, op: OpId, attrs: &mut MlirAttrs) {
    if module.get_string(module.op(op).name) != "func.func" {
        return;
    }
    let inputs = match attrs.get("function_type") {
        Some(MlirAttr::Ir(AttrValue::Type(ty, _))) => match ctx.get_type(ty.base()) {
            Some(Type::Func(sig)) => sig.inputs.to_vec(),
            _ => Vec::new(),
        },
        _ => Vec::new(),
    };
    let mut pointer_hints: Vec<MlirAttr> = Vec::new();
    if let Some(MlirAttr::Ir(AttrValue::List(entries, _))) = attrs.get("arg_attrs").cloned() {
        let mut start = 0usize;
        for (i, entry) in entries.iter().enumerate() {
            let (width, accessed) = inputs.get(i).map_or((1, None), |t| expansion(ctx, module, *t));
            if let (AttrValue::Dict(items, _), Some(at)) = (entry, accessed) {
                let hints: Vec<MlirAttr> = items
                    .iter()
                    .filter(|(k, _)| HINTS.contains(&module.get_string(*k)))
                    .map(|(k, _)| MlirAttr::Str(format!("llvm.{}", module.get_string(*k))))
                    .collect();
                if !hints.is_empty() {
                    let mut entry = vec![MlirAttr::Int((start + at) as i64, None)];
                    entry.extend(hints);
                    pointer_hints.push(MlirAttr::Array(entry));
                }
            }
            start += width;
        }
    }
    // nothing stays on the parameters: MLIR takes only dialect attributes there, and the hints go to the LLVM function
    attrs.take("arg_attrs");
    attrs.take("res_attrs");
    if !pointer_hints.is_empty() {
        attrs.set("dark.pointer_hints", MlirAttr::Array(pointer_hints));
    }
    // purity: what the function does to memory
    if let Some(effect) = attrs.take("memory") {
        match effect.as_str(module) {
            Some("none") => attrs.set("dark.memory", MlirAttr::Int(0, None)),
            Some("read") => attrs.set("dark.memory", MlirAttr::Int(1, None)),
            _ => {}
        }
    }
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
        _ => 64,
    }
}

pub(super) fn convert(ctx: &Context, module: &Module, op: OpId, emit: &mut crate::parser::ir::mlir::MlirEmit) -> Result<bool, String> {
    use crate::parser::ir::mlir::{operands_of, result_type, ir_attr};
    let name = module.get_string(module.op(op).name);
    let ptr = ctx.intern_type(Type::Ptr);
    let is_runtime = |decl: OpId| {
        let d = module.op(decl);
        module.get_string(d.name) == "func.func" && d.sym_name.is_valid() && d.regions.is_empty() && ir_attr(ctx, module, decl, "runtime").is_some()
    };
    match name {
        "func.func" if is_runtime(op) => {
            let cell = format!("{}{}", module.get_ident(module.op(op).sym_name), dark_lang_common::runtime::ENTRY_SUFFIX);
            emit.declare("llvm.mlir.global", &[], vec![("sym_name", MlirAttr::Str(cell)), ("global_type", MlirAttr::Type(ptr)), ("linkage", MlirAttr::ExternalLinkage)], 1);
            Ok(true)
        }
        "func.call" => {
            let Some(MlirAttr::Ir(AttrValue::SymbolRef(path, _))) = ir_attr(ctx, module, op, "callee") else { return Ok(false) };
            let Some(&callee) = path.last() else { return Ok(false) };
            if !module.block_ops(module.module_block()).any(|d| module.op(d).sym_name == callee && is_runtime(d)) {
                return Ok(false);
            }
            let cell = format!("{}{}", module.get_ident(callee), dark_lang_common::runtime::ENTRY_SUFFIX);
            let args = operands_of(module, op);
            let kinds = module
                .op(op)
                .operands
                .iter()
                .map(|u| Kind::of(ctx, module.value(u.value).ty))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| format!("a call through an entry cell takes scalars and pointers: {e}"))?;
            let output = result_type(module, op, 0);
            let ret_kind = match output {
                Some(t) => Some(Kind::of(ctx, t).map_err(|e| format!("a call through an entry cell returns a scalar or a pointer: {e}"))?),
                None => None,
            };
            let int = |bits| ctx.intern_type(Type::Integer(bits));
            let (i64t, i128t) = (int(64), int(128));
            let aligned = || MlirAttr::Int(16, Some(i64t));

            // the cell holds a boxed entry (`dark_lang_dil::vm::boxed`): `void(RawValue *args, RawValue *ret)`
            let address = emit.op("llvm.mlir.addressof", &[], &[ptr], vec![("global_name", MlirAttr::Symbol(cell))]);
            let entry = emit.op("llvm.load", &[address[0]], &[ptr], vec![("alignment", MlirAttr::Int(8, Some(i64t))), ("ordering", MlirAttr::Int(4, Some(i64t)))]);
            let slots = emit.op("arith.constant", &[], &[i64t], vec![("value", MlirAttr::Int(args.len() as i64 + 1, Some(i64t)))]);
            let base = emit.op("llvm.alloca", &[slots[0]], &[ptr], vec![("elem_type", MlirAttr::Type(i128t)), ("alignment", aligned())]);
            let slot = |emit: &mut crate::parser::ir::mlir::MlirEmit, i: usize| {
                emit.op("llvm.getelementptr", &[base[0]], &[ptr], vec![("elem_type", MlirAttr::Type(i128t)), ("rawConstantIndices", MlirAttr::DenseI32(vec![i as i32]))])
            };
            for (i, (value, kind)) in args.iter().zip(&kinds).enumerate() {
                let bits = match kind {
                    Kind::Int { bits: 128, .. } => *value,
                    Kind::Int { bits, .. } => {
                        // `index` is as wide as an address
                        let source = module.value(module.op(op).operands[i].value).ty;
                        let narrow = if matches!(ctx.get_type(source.base()), Some(Type::Index)) { emit.op("arith.index_cast", &[*value], &[i64t], vec![])[0] } else { *value };
                        let _ = bits;
                        emit.op("llvm.zext", &[narrow], &[i128t], vec![])[0]
                    }
                    Kind::F16 | Kind::BF16 | Kind::F32 | Kind::F64 => {
                        let as_int = emit.op("llvm.bitcast", &[*value], &[int(kind_bits(*kind))], vec![]);
                        emit.op("llvm.zext", &[as_int[0]], &[i128t], vec![])[0]
                    }
                    Kind::Ptr => {
                        let as_int = emit.op("llvm.ptrtoint", &[*value], &[i64t], vec![]);
                        emit.op("llvm.zext", &[as_int[0]], &[i128t], vec![])[0]
                    }
                    Kind::Void => return Err("a void argument".into()),
                };
                let target = slot(emit, i);
                emit.op("llvm.store", &[bits, target[0]], &[], vec![("alignment", aligned())]);
            }
            let result_slot = slot(emit, args.len());
            emit.op("llvm.call", &[entry[0], base[0], result_slot[0]], &[], vec![("operandSegmentSizes", MlirAttr::DenseI32(vec![3, 0])), ("op_bundle_sizes", MlirAttr::DenseI32(vec![]))]);
            match (ret_kind, output) {
                (Some(kind), Some(ty)) => {
                    let raw = emit.op("llvm.load", &[result_slot[0]], &[i128t], vec![("alignment", aligned())]);
                    let value = match kind {
                        Kind::Int { bits: 128, .. } => raw[0],
                        Kind::Int { bits, .. } => {
                            if matches!(ctx.get_type(ty.base()), Some(Type::Index)) {
                                let narrow = emit.op("llvm.trunc", &[raw[0]], &[i64t], vec![]);
                                emit.op("arith.index_cast", &[narrow[0]], &[ty], vec![])[0]
                            } else {
                                emit.op("llvm.trunc", &[raw[0]], &[int(bits)], vec![])[0]
                            }
                        }
                        Kind::F16 | Kind::BF16 | Kind::F32 | Kind::F64 => {
                            let narrow = emit.op("llvm.trunc", &[raw[0]], &[int(kind_bits(kind))], vec![]);
                            emit.op("llvm.bitcast", &[narrow[0]], &[ty], vec![])[0]
                        }
                        Kind::Ptr => {
                            let narrow = emit.op("llvm.trunc", &[raw[0]], &[i64t], vec![]);
                            emit.op("llvm.inttoptr", &[narrow[0]], &[ptr], vec![])[0]
                        }
                        Kind::Void => return Err("a void result".into()),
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
