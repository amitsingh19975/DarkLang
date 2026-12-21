//! Running a computed argument at compile time (frontend-syntax.md section 3): `findLib("ssl")` in `@library(...)` is lowered
//! with what it calls, run on the session's VM, and its value read back by its type into a compile-time value (`CtValue`),
//! kept for what reads it (`Session::comptime`). The VM is the session's: what an earlier run loaded is called, not loaded
//! again. A pure call (its value depends on its arguments alone: it reaches no other library's function, unless that is
//! `@pure`, and no mutable global, through anything it calls) is cached by what it calls and with what (`Session::comptime_cache`): written
//! twice, it runs once.
//!
//! Pointers (`Ptr(T)`), pointer-to-pointer, structs/enums/slices containing pointers, shared DAGs, and cyclic graphs are
//! validated against live VM heap/runtime memory (`Vm::validate_read`) and snapshotted into a self-contained relocatable
//! [`ConstArena`] so lowering emits native `llvm.mlir.global` data with relocations.

use std::sync::Arc;

use crate::workspace::InfoLevel;
use crate::vm::TYPE_RECORD_SIZE;
use crate::lower::typeinfo::reflection_entity;

use dark_lang_adt::map::{FastMap, FastSet};
use dark_lang_dil::builder::Built;
use dark_lang_dil::parser::ir::attr::AttrValue;
use dark_lang_dil::parser::ir::ids::{OpId, RegionId, TypeId as IrType};
use dark_lang_dil::parser::ir::layout::{field_offsets, layout_of};
use dark_lang_dil::parser::ir::module::Module;
use dark_lang_dil::parser::ir::types::Type as Ir;
use dark_lang_dil::vm::boxed::{RawValue, from_raw, to_raw};
use dark_lang_dil::vm::ffi::Kind as FfiKind;
use dark_lang_dil::vm::{Value, Vm, memory};

use crate::comptime::value::{ConstArena, CtPtr, CtValue};
use crate::ids::{EntityId, TypeId};
use crate::session::Session;
use crate::types::header::{FnHeader, Header, ParamKind};
use crate::types::layout::Sizer;
use crate::types::ty::{FloatFormat, Type};
use crate::units::Stages;
use crate::units::entity::EntityKind;
use crate::vm::FnEntry;

/// Maximum snapshotted compile-time arena size (64 MiB) to guard against malformed huge lengths.
const MAX_ARENA_BYTES: usize = 64 * 1024 * 1024;

/// What a computed call is, for the cache: the function, its arguments' types (its instance) and their values.
pub type CallKey = (EntityId, Box<[TypeId]>, Box<[CtValue]>);

/// What a run gave: the value, and whether it is pure (cacheable by the call's arguments).
pub struct Ran {
    pub value: CtValue,
    pub pure: bool,
}

/// Loads the lowered computed argument `e` (its function is `name` in `built`) into the session's VM, runs it, and reads
/// its value as its type says.
pub fn run(s: &Session, stages: &Stages, e: EntityId, built: &Built, name: &str) -> Result<Ran, String> {
    let entity = s.entities.get(e);
    // the instance of a `#run` that reads its function's `$` parameters is checked apart, with the instance's binders
    let side = if s.entities.is_computed(e) && entity.kind == crate::units::entity::EntityKind::Instance {
        s.instance_sides.get(&e).ok_or("no side table")?
    } else {
        s.sides.get(&entity.file).ok_or("no side table")?
    };
    let ty = side.ty(entity.node).ok_or("no type")?;
    let vm = s.vm.vm();
    // what this module defines, and whether each is pure, before the VM lowers it
    let pure = purity(built, name, &s.vm.loaded().impure);
    vm.add_built_named(built, name).map_err(|e| e.to_string())?;
    note_pure(s, built);
    let _host = super::host::HostCxGuard::enter(s, stages, entity.file, dark_lang_common::lexer::token_buffer::TokenIndex::INVALID);
    let value = vm.call(name, &[])?;
    // read now (before dropping `_host`): pointers, `str`, and slices reference VM memory or host temp allocs
    let reader = Reader::new(s, stages, vm, built, false);
    let value = reader.read_root(ty, &value)?;
    Ok(Ran { value, pure })
}

/// Records which of a loaded module's functions are pure.
fn note_pure(s: &Session, built: &Built) {
    for name in dark_lang_dil::parser::passes::pure_function_names(&built.module, &built.ctx) {
        s.vm.loaded().pure_functions.insert(name);
    }
}

/// Loads a lowered function or concrete generic instance `e` (`name` in `built`) into the session's VM using the
/// fast comptime loader and records its [`FnEntry`] for direct concurrent invocation from `Folder`.
pub fn load_fn(s: &Session, e: EntityId, built: Arc<Built>, name: String) -> Result<FnEntry, String> {
    let vm = s.vm.vm();
    let pure = purity(&built, &name, &s.vm.loaded().impure);
    vm.add_comptime_built(&built, &name)?;
    note_pure(s, &built);
    let entry = FnEntry { name, built, pure };
    s.vm.loaded().fn_entries.insert(e, entry.clone());
    Ok(entry)
}

/// Error from invoking a VM-loaded function at compile time.
pub enum CallError {
    /// Argument or return value could not be marshaled between `CtValue` and DIL VM representation.
    Marshal(String),
    /// A VM host intrinsic needs an unreached scheduler stage before it can continue.
    Wait(crate::units::Key),
    /// Execution depended on a symbolic generic element (e.g. dereferencing a `[$D0]` slice element).
    Generic,
    /// The function trapped/panicked while executing on the DIL VM.
    VmTrap(String, Option<dark_lang_dil::parser::ir::source::SourcePosition>),
}

/// Zero-allocation scalar conversion from [`CtValue`] to VM [`Value`] for by-value leaf parameters.
/// Returns `None` for aggregates, wide integers (>64 bits), `f128`, or mismatched shapes so the
/// caller falls back to [`Writer`].
#[inline]
fn try_write_scalar_arg(s: &Session, ty: TypeId, v: &CtValue) -> Option<Value> {
    if crate::types::layout::is_ct_handle_type(s, ty) {
        return Some(Value::Int(s.vm.handles().intern(v.clone())));
    }
    match (s.types.get(ty), v) {
        (Type::Int { bits, lanes: 1, signed, scalable: false }, CtValue::Int(i)) if *bits <= 64 => {
            int_to_vm(*i, u32::from(*bits), *signed)
        }
        (Type::Index { signed }, CtValue::Int(i)) if s.rules.pointer_width <= 64 => {
            int_to_vm(*i, s.rules.pointer_width, *signed)
        }
        (Type::Mask { lanes: 1, scalable: false }, CtValue::Bool(b)) => Some(Value::Int(i64::from(*b))),
        (Type::Float { lanes: 1, scalable: false, format }, CtValue::Float(bits)) if *format != FloatFormat::F128 => {
            Some(Value::Float(f64::from_bits(*bits)))
        }
        (Type::Type, CtValue::Type(t)) => Some(Value::Int(s.vm.type_value(*t) as i64)),
        _ => None,
    }
}

/// Zero-allocation scalar conversion from VM [`Value`] back to [`CtValue`] for by-value leaf returns.
/// Returns `None` if `ty` requires [`Reader`].
#[inline]
fn try_read_scalar_ret(s: &Session, ty: TypeId, v: &Value) -> Option<Result<CtValue, String>> {
    if crate::types::layout::is_ct_handle_type(s, ty) {
        let Value::Int(handle) = v else {
            return Some(Err("expected opaque comptime handle".into()));
        };
        return Some(
            s.vm.handles()
                .get(*handle)
                .ok_or_else(|| format!("invalid comptime handle {handle}")),
        );
    }
    match (s.types.get(ty), v) {
        (Type::Int { bits, lanes: 1, signed, scalable: false }, Value::Int(i)) if *bits <= 64 => {
            Some(Ok(CtValue::Int(extend(i128::from(*i), u32::from(*bits), *signed))))
        }
        (Type::Index { signed }, Value::Int(i)) if s.rules.pointer_width <= 64 => {
            Some(Ok(CtValue::Int(extend(i128::from(*i), s.rules.pointer_width, *signed))))
        }
        (Type::Mask { lanes: 1, scalable: false }, Value::Int(i)) => Some(Ok(CtValue::Bool(*i != 0))),
        (Type::Float { lanes: 1, scalable: false, format }, Value::Float(f)) if *format != FloatFormat::F128 => {
            Some(Ok(CtValue::float(*f)))
        }
        (Type::Unit | Type::Never, _) => Some(Ok(CtValue::Tuple(std::sync::Arc::from([])))),
        (Type::Type, Value::Int(raw)) => Some(s.vm.type_at(*raw as usize).map(CtValue::Type)),
        _ => None,
    }
}

/// Calls a previously loaded function/instance `entry` on the session's DIL VM with concrete compile-time arguments
/// `arg_vals` (indexed by `h.params`, with concrete parameter types in `param_tys`) and reads the return value back
/// as `ret_ty`. Safe to call concurrently from parallel worker threads without holding `CompileVm::loaded()`.
#[allow(clippy::too_many_arguments)]
pub fn call_loaded_fn(
    s: &Session,
    stages: &Stages,
    f: EntityId,
    h: &FnHeader,
    entry: &FnEntry,
    param_tys: &[Option<TypeId>],
    arg_vals: &[CtValue],
    ret_ty: TypeId,
    call_file: crate::ids::FileId,
    call_at: dark_lang_common::lexer::token_buffer::TokenIndex,
) -> Result<(CtValue, Vec<super::diag::EmittedDiag>), CallError> {
    let vm = s.vm.vm();

    // Zero-allocation scalar fast path: bypass `Writer`, heap `Vec<Value>`, and `Reader` when all
    // run parameters are by-value scalars/handles.
    let mut fast_args: smallvec::SmallVec<[Value; 8]> = smallvec::SmallVec::new();
    let mut all_scalar = true;
    for (i, p) in h.params.iter().enumerate() {
        if !matches!(p.kind, ParamKind::Run | ParamKind::Pack) {
            continue;
        }
        if matches!(p.kind, ParamKind::Pack) {
            all_scalar = false;
            break;
        }
        let Some(pty) = param_tys.get(i).copied().flatten() else {
            all_scalar = false;
            break;
        };
        if matches!(s.types.get(pty), Type::Unit | Type::Never) || crate::lower::types::is_erased_zst(s, pty) {
            continue;
        }
        let Some(arg) = arg_vals.get(i) else {
            all_scalar = false;
            break;
        };
        let by_ptr = (i == 0 && s.is_view_receiver_by_ptr(f))
            || crate::lower::types::param_mode_by_ptr(s, stages, h, p.mode, pty, true);
        if by_ptr {
            all_scalar = false;
            break;
        }
        match try_write_scalar_arg(s, pty, arg) {
            Some(v) => fast_args.push(v),
            None => {
                all_scalar = false;
                break;
            }
        }
    }
    if all_scalar && !crate::lower::types::result_mode_by_ptr(s, stages, h, ret_ty, true) {
        let _host = super::host::HostCxGuard::enter(s, stages, call_file, call_at);
        let raw_out = match vm.call_traced(&entry.name, &fast_args) {
            Ok(v) => v,
            Err(vm_err) => {
                if let Some(key) = super::host::take_wait_key() {
                    return Err(CallError::Wait(key));
                }
                let pos = vm_err.report.as_ref().and_then(|r| r.primary.clone());
                return Err(CallError::VmTrap(vm_err.message, pos));
            }
        };
        let emitted = super::host::take_emitted_diags();
        if matches!(s.types.get(ret_ty), Type::Unit | Type::Never) {
            return Ok((CtValue::Tuple(std::sync::Arc::from([])), emitted));
        }
        if crate::lower::types::is_erased_zst(s, ret_ty) {
            return Ok((CtValue::Record(std::sync::Arc::from([])), emitted));
        }
        if let Some(res) = try_read_scalar_ret(s, ret_ty, &raw_out) {
            return Ok((res.map_err(CallError::Marshal)?, emitted));
        }
        let val = read_value_comptime(s, stages, vm, &entry.built, ret_ty, &raw_out).map_err(CallError::Marshal)?;
        return Ok((val, emitted));
    }

    let mut writer = Writer::new(s, stages, vm, &entry.built, true);
    let mut vm_args: Vec<Value> = Vec::with_capacity(h.params.len());
    for (i, p) in h.params.iter().enumerate() {
        if !matches!(p.kind, ParamKind::Run | ParamKind::Pack) {
            continue;
        }
        let pty = param_tys
            .get(i)
            .copied()
            .flatten()
            .ok_or_else(|| CallError::Marshal(format!("parameter `{}` has no concrete type", s.stores.identifiers().get(p.name))))?;
        if matches!(s.types.get(pty), Type::Unit | Type::Never) || crate::lower::types::is_erased_zst(s, pty) {
            continue;
        }
        let arg = arg_vals
            .get(i)
            .ok_or_else(|| CallError::Marshal(format!("missing argument for `{}`", s.stores.identifiers().get(p.name))))?;
        let by_ptr = (i == 0 && s.is_view_receiver_by_ptr(f))
            || crate::lower::types::param_mode_by_ptr(s, stages, h, p.mode, pty, true);
        vm_args.push(writer.write_arg(pty, arg, by_ptr).map_err(CallError::Marshal)?);
    }
    let _host = super::host::HostCxGuard::enter(s, stages, call_file, call_at);
    let raw_out = match vm.call_traced(&entry.name, &vm_args) {
        Ok(v) => v,
        Err(vm_err) => {
            if let Some(key) = super::host::take_wait_key() {
                return Err(CallError::Wait(key));
            }
            if writer.has_symbolic_slice {
                return Err(CallError::Generic);
            }
            let pos = vm_err.report.as_ref().and_then(|r| r.primary.clone());
            return Err(CallError::VmTrap(vm_err.message, pos));
        }
    };
    let emitted = super::host::take_emitted_diags();
    if matches!(s.types.get(ret_ty), Type::Unit | Type::Never) {
        return Ok((CtValue::Tuple(std::sync::Arc::from([])), emitted));
    }
    if crate::lower::types::is_erased_zst(s, ret_ty) {
        return Ok((CtValue::Record(std::sync::Arc::from([])), emitted));
    }
    let out_val = if crate::lower::types::result_mode_by_ptr(s, stages, h, ret_ty, true) {
        let Value::Int(addr) = raw_out else {
            return Err(CallError::Marshal("expected pointer return value from VM".into()));
        };
        let ir = writer.ir_type(ret_ty).map_err(CallError::Marshal)?;
        let (size, _) = writer.ir_layout(ir).map_err(CallError::Marshal)?;
        let addr = addr as u64 as usize;
        if size > 0 {
            vm.validate_read(addr, size).map_err(|m| CallError::VmTrap(m, None))?;
        }
        // SAFETY: `vm.validate_read` verified `[addr, addr + size)` is live VM memory.
        unsafe { writer.vm_load(addr, ir).map_err(CallError::Marshal)? }
    } else {
        raw_out
    };
    // Read BEFORE dropping `_host` and `writer` so any returned slices/strings stay valid in VM heap!
    let val = read_value_comptime(s, stages, vm, &entry.built, ret_ty, &out_val).map_err(CallError::Marshal)?;
    Ok((val, emitted))
}

/// Reads a VM return value of frontend type `ty` into a self-contained [`CtValue`].
pub(crate) fn read_value(
    s: &Session,
    stages: &Stages,
    vm: &Vm,
    built: &Built,
    ty: TypeId,
    v: &Value,
) -> Result<CtValue, String> {
    read_value_mode(s, stages, vm, built, ty, v, false, false)
}

/// Reads a comptime VM value (including opaque `i64` handles and comptime structs/enums) into a [`CtValue`].
pub(crate) fn read_value_comptime(
    s: &Session,
    stages: &Stages,
    vm: &Vm,
    built: &Built,
    ty: TypeId,
    v: &Value,
) -> Result<CtValue, String> {
    read_value_mode(s, stages, vm, built, ty, v, true, true)
}

/// Reads a by-pointer (`!llvm.ptr`) VM host parameter of frontend type `ty` from VM memory into a [`CtValue`].
pub(crate) fn read_value_at_ptr_comptime(
    s: &Session,
    stages: &Stages,
    vm: &Vm,
    built: &Built,
    ty: TypeId,
    ptr_val: &Value,
) -> Result<CtValue, String> {
    let Value::Int(addr) = ptr_val else {
        return Err("expected pointer for by-ptr host parameter".into());
    };
    let addr = *addr as u64 as usize;
    let mut reader = Reader::new(s, stages, vm, built, true);
    reader.allow_stack = true;
    let ir = reader.ir_type(ty)?;
    let (size, _) = reader.ir_layout(ir)?;
    if size > 0 && addr == 0 {
        return Err("null pointer for by-ptr host parameter".into());
    }
    // SAFETY: during a synchronous VM host call, caller-passed `!llvm.ptr` arguments point to live stack/heap storage of `ty`.
    let loaded = unsafe { reader.vm_load(addr, ir)? };
    reader.read_root(ty, &loaded)
}

/// Writes a [`CtValue`] of frontend type `ty` into a comptime VM [`Value`], registering any temporary VM heap
/// buffers on the active [`HostCxGuard`] so they stay alive until the top-level VM call completes.
pub(crate) fn write_value_for_host(
    s: &Session,
    stages: &Stages,
    ty: TypeId,
    v: &CtValue,
) -> Result<Value, String> {
    let vm = s.vm.vm();
    let built = s.vm.host_built();
    let mut writer = Writer::new(s, stages, vm, built, true);
    let out = writer.write(ty, v)?;
    writer.transfer_allocs_to_host();
    Ok(out)
}

/// Why a type record couldn't be written into VM memory.
pub(crate) enum NoRecord {
    /// A type's members or layout aren't known yet.
    Wait(crate::units::Key),
    Failed(String),
}

/// The address of `ty`'s `TypeInfo` record, which is `ty`'s value, written once along with the records it points to.
pub(crate) fn type_record(s: &Session, stages: &Stages, ty: TypeId) -> Result<usize, NoRecord> {
    // published only when the whole graph is written, so nobody takes a half-built record for a written one
    let mut pending = Pending::default();
    let at = write_type_record(s, stages, ty, &mut pending)?;
    for (value, detail) in pending.details {
        s.vm.type_details().entry(value).or_insert(detail);
    }
    for ty in pending.types {
        s.vm.written_records().insert(ty);
    }
    Ok(at)
}

/// What one request for a record has written and not published yet.
#[derive(Default)]
struct Pending {
    types: FastSet<TypeId>,
    details: Vec<(CtValue, usize)>,
}

fn write_type_record(
    s: &Session,
    stages: &Stages,
    root: TypeId,
    pending: &mut Pending,
) -> Result<usize, NoRecord> {
    use crate::lower::typeinfo::{build_type_detail_ct, type_info_ct};
    use crate::types::layout::{SizeStop, type_summary};
    let root_at = s.vm.type_value(root);
    if pending.types.contains(&root) || s.vm.written_records().contains(&root) {
        return Ok(root_at);
    }
    let missing = || NoRecord::Failed("`core.reflection` is missing a type record's parts".into());
    let option = s.well_known.option.ok_or_else(missing)?;
    let some_index = match s.entities.header(option) {
        Some(Header::Enum(h)) => h.variants.iter().position(|v| !v.payload.is_empty()).unwrap_or(1) as u32,
        _ => return Err(missing()),
    };
    let none = CtValue::Variant { ty: option, index: 1 - some_index };
    let some = |at: usize| CtValue::VariantOf {
        ty: option,
        index: some_index,
        payload: std::sync::Arc::from([CtValue::Ptr(CtPtr::Vm(at))]),
    };
    let info_ty = s.entities.nominal_type(reflection_entity(s, "TypeInfo").ok_or_else(missing)?, &s.types);
    let detail_ty = s.entities.nominal_type(reflection_entity(s, "TypeDetail").ok_or_else(missing)?, &s.types);
    let type_kind = s.well_known.type_kind.ok_or_else(missing)?;
    let float_format = s.well_known.float_format.ok_or_else(missing)?;

    let vm = s.vm.vm();
    let mut writer = Writer::new(s, stages, vm, s.vm.host_built(), true);
    let root_size_stop = |stop: SizeStop| match stop {
        SizeStop::Wait(key) => NoRecord::Wait(key),
        _ => NoRecord::Failed(format!("no type record for {}", crate::types::display::name(s, root))),
    };
    // the record types' own layouts may not be computed yet
    for record_ty in [info_ty, detail_ty] {
        writer.sizer().ir(record_ty).map_err(root_size_stop)?;
    }
    let info_ir = writer.ir_type(info_ty).map_err(NoRecord::Failed)?;
    if writer.ir_layout(info_ir).map_err(NoRecord::Failed)?.0 > TYPE_RECORD_SIZE {
        return Err(NoRecord::Failed("`TypeInfo` has outgrown the memory kept for a record".into()));
    }

    let mut work = Vec::with_capacity(8);
    work.push(root);
    while let Some(ty) = work.pop() {
        // (a type that refers to itself finds itself pending)
        if pending.types.contains(&ty) || s.vm.written_records().contains(&ty) {
            continue;
        }
        let size_stop = |stop: SizeStop| match stop {
            SizeStop::Wait(key) => NoRecord::Wait(key),
            _ => NoRecord::Failed(format!("no type record for {}", crate::types::display::name(s, ty))),
        };
        let summary = type_summary(s, stages, ty).map_err(size_stop)?;
        let at = s.vm.type_value(ty);
        pending.types.insert(ty);

        let mut detail = none.clone();
        if s.build.info_level == InfoLevel::Full {
            let built = build_type_detail_ct(s, stages, ty, |child| {
                let child_at = s.vm.type_value(child);
                if !pending.types.contains(&child) && !s.vm.written_records().contains(&child) {
                    work.push(child);
                }
                Ok(CtValue::Ptr(CtPtr::Vm(child_at)))
            });
            match built {
                Ok(Some(value)) => {
                    let shared = s.vm.type_details().get(&value).map(|at| *at);
                    let detail_at = match shared.or_else(|| pending.details.iter().find(|(v, _)| *v == value).map(|&(_, at)| at)) {
                        Some(at) => at,
                        None => {
                            let at = writer.alloc_value(detail_ty).map_err(NoRecord::Failed)?;
                            writer.store(at, detail_ty, &value).map_err(NoRecord::Failed)?;
                            pending.details.push((value, at));
                            at
                        }
                    };
                    detail = some(detail_at);
                }
                Ok(None) => {}
                Err(SizeStop::Wait(key)) => return Err(NoRecord::Wait(key)),
                Err(_) => {}
            }
        }
        let value = type_info_ct(s, ty, &summary, type_kind, float_format, detail);
        writer.store(at, info_ty, &value).map_err(NoRecord::Failed)?;
    }
    // the records live as long as the VM
    writer.allocs.clear();
    Ok(root_at)
}

/// Fast zero-`Arc` string writer for comptime host intrinsics (`Token.text`, `Code.text`, `TokenStream.text`):
/// copies `bytes` directly into a VM buffer and wraps it as `str` (`Memref` or 1-field `Struct`) without
/// allocating an intermediate `Arc<[u8]>` or re-running `Sizer` when `is_bare_memref` is cached.
pub(crate) fn write_str_bytes_for_host(
    s: &Session,
    stages: &Stages,
    ty: TypeId,
    bytes: &[u8],
    cached_bare_memref: &std::sync::OnceLock<bool>,
) -> Result<Value, String> {
    let vm = s.vm.vm();
    let bare_memref = match cached_bare_memref.get() {
        Some(&b) => b,
        None => {
            let built = s.vm.host_built();
            let writer = Writer::new(s, stages, vm, built, true);
            let ir = writer.ir_type(ty)?;
            let b = matches!(built.ctx.get_type(ir.base()), Some(Ir::Memref { .. }));
            let _ = cached_bare_memref.set(b);
            b
        }
    };
    let addr = if bytes.is_empty() {
        1usize
    } else {
        let p = vm.heap().aligned_alloc(1, bytes.len());
        if p.is_null() {
            return Err("compile-time VM string allocation failed".into());
        }
        // SAFETY: `p` is a freshly allocated writable VM buffer of `bytes.len()` bytes.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), p as *mut u8, bytes.len()) };
        super::host::register_temp_allocs(std::iter::once(p));
        p as usize
    };
    let desc = Writer::make_memref_1d(addr, bytes.len());
    if bare_memref {
        Ok(desc)
    } else {
        Ok(Value::Struct(Arc::new(vec![desc])))
    }
}

/// Calls a 1-argument DIL VM fat closure `(fn_ptr, env_ptr)` synchronously from inside a comptime host callback
/// (used by `Schema.filter`, `Schema.map`, `Schema.update`).
pub(crate) fn call_vm_closure_1(
    s: &Session,
    stages: &Stages,
    fn_ptr: usize,
    env_ptr: usize,
    arg_ty: TypeId,
    arg_val: &CtValue,
    ret_ty: TypeId,
) -> Result<CtValue, String> {
    let vm = s.vm.vm();
    let built = s.vm.host_built();
    let sym = vm
        .fn_name_at(fn_ptr)
        .ok_or_else(|| format!("unknown comptime closure pointer {fn_ptr:#x}"))?;
    let by_ptr = crate::lower::types::type_pass_by_ptr_with(s, stages, arg_ty, true);
    let mut writer = Writer::new(s, stages, vm, built, true);
    let vm_arg = writer.write_arg(arg_ty, arg_val, by_ptr)?;
    let vm_out = vm.call(&sym, &[Value::Int(env_ptr as i64), vm_arg])?;
    read_value_comptime(s, stages, vm, built, ret_ty, &vm_out)
}

fn read_value_mode(
    s: &Session,
    stages: &Stages,
    vm: &Vm,
    built: &Built,
    ty: TypeId,
    v: &Value,
    comptime_vm: bool,
    allow_stack: bool,
) -> Result<CtValue, String> {
    if comptime_vm && crate::types::layout::is_ct_handle_type(s, ty) {
        let Value::Int(handle) = v else {
            return Err("expected opaque comptime handle".into());
        };
        return s
            .vm
            .handles()
            .get(*handle)
            .ok_or_else(|| format!("invalid comptime handle {handle}"));
    }
    // Zero-allocation fast path for primitive scalars (covers >95% of `#ir` folds and scalar `#run`s).
    let mut cur = ty;
    loop {
        match (s.types.get(cur), v) {
            (Type::Int { bits, lanes: 1, signed, scalable: false }, Value::Int(i)) => {
                return Ok(CtValue::Int(extend(i128::from(*i), u32::from(*bits), *signed)));
            }
            (Type::Index { signed }, Value::Int(i)) => {
                return Ok(CtValue::Int(extend(i128::from(*i), s.rules.pointer_width, *signed)));
            }
            (Type::Mask { lanes: 1, scalable: false }, Value::Int(i)) => return Ok(CtValue::Bool(*i != 0)),
            (Type::Float { format, lanes: 1, scalable: false }, Value::Float(f)) if *format != FloatFormat::F128 => {
                return Ok(CtValue::float(*f));
            }
            (Type::Within { base, .. }, _) => cur = *base,
            (Type::Unit | Type::Never, _) => return Ok(CtValue::Tuple(std::sync::Arc::from([]))),
            (Type::Type, Value::Int(raw)) => return s.vm.type_at(*raw as usize).map(CtValue::Type),
            _ => break,
        }
    }
    let mut reader = Reader::new(s, stages, vm, built, comptime_vm);
    reader.allow_stack = allow_stack;
    reader.read_root(ty, v)
}

/// Adds to `impure` what `built` defines that a pure function doesn't reach (other libraries' functions, mutable globals,
/// the functions that reach either, directly or through what they call), and says whether `root` is pure. What the module
/// declares and an earlier one defined is in `impure` already when it isn't pure.
fn purity(built: &Built, root: &str, impure: &dark_lang_adt::map::ConcurrentSet<String>) -> bool {
    let module = &built.module;
    let ctx = &built.ctx;
    let (lib, constant, pure, ct_impure) = (
        module.attr_key("lib"),
        module.attr_key("constant"),
        module.attr_key("pure"),
        module.attr_key("ct_impure"),
    );
    let mut reaches: FastMap<String, FastSet<String>> = FastMap::default();
    for op in module.block_ops(module.module_block()) {
        let data = module.op(op);
        if !dark_lang_common::index::Index::is_valid(&data.sym_name) {
            continue;
        }
        let symbol = module.get_ident(data.sym_name).to_owned();
        let kind = module.get_string(data.name);
        let defined = data.regions.iter().any(|&r| !module.region(r).blocks.is_empty());
        if kind == "func.func" && defined {
            let mut refs = FastSet::default();
            for &r in &data.regions {
                symbols_in(built, r, &mut refs);
            }
            reaches.insert(symbol, refs);
        } else if kind == "func.func" {
            // another library's function (unless `@pure`), or an impure compile-time host binding (e.g. `Diag.emit`)
            if ctx.get_attr_key(data.attrs, &ct_impure).is_some()
                || (ctx.get_attr_key(data.attrs, &lib).is_some() && ctx.get_attr_key(data.attrs, &pure).is_none())
            {
                impure.insert(symbol);
            }
        } else if kind.ends_with(".global") && ctx.get_attr_key(data.attrs, &constant).is_none() {
            impure.insert(symbol);
        }
    }
    // what reaches something impure is impure: to a fixed point over the module's calls
    loop {
        let found: Vec<String> = reaches
            .iter()
            .filter(|(f, refs)| !impure.contains(f.as_str()) && refs.iter().any(|r| impure.contains(r.as_str())))
            .map(|(f, _)| f.clone())
            .collect();
        if found.is_empty() {
            break;
        }
        for f in found {
            impure.insert(f);
        }
    }
    !impure.contains(root)
}

/// The symbols the ops of region `r` name (a callee, a global's address, a table's entries), nested regions too.
fn symbols_in(built: &Built, r: RegionId, out: &mut FastSet<String>) {
    let module = &built.module;
    for &block in &module.region(r).blocks {
        for op in module.block_ops(block) {
            symbols_of(built, op, out);
        }
    }
}

fn symbols_of(built: &Built, op: OpId, out: &mut FastSet<String>) {
    let module = &built.module;
    let data = module.op(op);
    if let Some(attrs) = built.ctx.get_attr(data.attrs) {
        symbols_in_attr(module, attrs, built, out);
    }
    for &r in &data.regions {
        symbols_in(built, r, out);
    }
}

fn symbols_in_attr(module: &Module, a: &AttrValue, built: &Built, out: &mut FastSet<String>) {
    match a {
        AttrValue::SymbolRef(path, _) => {
            let names: Vec<&str> = path.iter().map(|&p| module.get_ident(p)).collect();
            out.insert(names.join("::"));
        }
        AttrValue::List(items, _) => items.iter().for_each(|i| symbols_in_attr(module, i, built, out)),
        AttrValue::Dict(items, _) => {
            for (_, v) in items {
                if let Some(v) = built.ctx.get_attr(*v) {
                    symbols_in_attr(module, v, built, out);
                }
            }
        }
        _ => {}
    }
}

/// Relocatable byte arena built while snapshotting pointers reachable from a compile-time VM return value.
struct ArenaBuilder {
    bytes: Vec<u8>,
    align: u32,
    relocs: Vec<(u32, u32)>,
    /// `(vm_address, pointee_ty) -> arena_byte_offset`: breaks cycles and preserves pointer identity across DAGs.
    visited: FastMap<(usize, TypeId), u32>,
    /// `(vm_address, byte_len) -> arena_byte_offset`: deduplicates byte buffers (`str`, `Slice(u8)`).
    visited_bytes: FastMap<(usize, usize), u32>,
}

impl ArenaBuilder {
    fn new() -> Self {
        ArenaBuilder {
            bytes: Vec::new(),
            align: 1,
            relocs: Vec::new(),
            visited: FastMap::default(),
            visited_bytes: FastMap::default(),
        }
    }

    fn alloc_aligned(&mut self, size: usize, align: usize) -> Result<u32, String> {
        let align = align.max(1);
        let rem = self.bytes.len() % align;
        let pad = if rem == 0 { 0 } else { align - rem };
        let start = self
            .bytes
            .len()
            .checked_add(pad)
            .ok_or_else(|| "compile-time constant arena size overflow".to_owned())?;
        let end = start
            .checked_add(size)
            .ok_or_else(|| "compile-time constant arena size overflow".to_owned())?;
        if end > MAX_ARENA_BYTES {
            return Err(format!(
                "compile-time pointer snapshot exceeds {MAX_ARENA_BYTES}-byte limit"
            ));
        }
        self.bytes.resize(end, 0);
        self.align = self.align.max(align.min(16) as u32);
        u32::try_from(start).map_err(|_| "compile-time constant arena offset exceeds 32 bits".to_owned())
    }

    fn finish(self) -> Arc<ConstArena> {
        Arc::new(ConstArena {
            bytes: self.bytes.into(),
            align: self.align,
            relocs: self.relocs.into(),
        })
    }
}

struct Reader<'a> {
    s: &'a Session,
    stages: &'a Stages,
    vm: &'a Vm,
    built: &'a Built,
    comptime_vm: bool,
    /// True only while reading arguments synchronously inside a VM host callback where caller stack allocas are live.
    allow_stack: bool,
    arena: ArenaBuilder,
    placeholder: Option<Arc<ConstArena>>,
    ir_types: std::cell::RefCell<FastMap<TypeId, IrType>>,
    vm_ir_types: std::cell::RefCell<FastMap<IrType, IrType>>,
}

impl<'a> Reader<'a> {
    fn new(s: &'a Session, stages: &'a Stages, vm: &'a Vm, built: &'a Built, comptime_vm: bool) -> Self {
        Reader {
            s,
            stages,
            vm,
            built,
            comptime_vm,
            allow_stack: false,
            arena: ArenaBuilder::new(),
            placeholder: None,
            ir_types: std::cell::RefCell::new(FastMap::default()),
            vm_ir_types: std::cell::RefCell::new(FastMap::default()),
        }
    }

    fn sizer(&self) -> Sizer<'a> {
        if self.comptime_vm {
            Sizer::eager_comptime(self.s, self.stages)
        } else {
            Sizer::eager(self.s, self.stages)
        }
    }

    fn placeholder_arena(&mut self) -> Arc<ConstArena> {
        self.placeholder
            .get_or_insert_with(|| {
                Arc::new(ConstArena {
                    bytes: Arc::new([]),
                    align: 1,
                    relocs: Box::new([]),
                })
            })
            .clone()
    }

    fn ir_type(&self, ty: TypeId) -> Result<IrType, String> {
        if self.comptime_vm
            && let Some(ir) = self.s.vm.host_layouts().ir_types.get(&ty)
        {
            return Ok(*ir);
        }
        if let Some(&ir) = self.ir_types.borrow().get(&ty) {
            return Ok(ir);
        }
        let ir = self
            .sizer()
            .ir(ty)
            .map_err(|_| format!("`{}` has no run-time memory layout", crate::types::display::name(self.s, ty)))?;
        if self.comptime_vm {
            self.s.vm.host_layouts().ir_types.insert(ty, ir);
        } else {
            self.ir_types.borrow_mut().insert(ty, ir);
        }
        Ok(ir)
    }

    fn ir_layout(&self, ir: IrType) -> Result<(usize, usize), String> {
        if self.comptime_vm
            && let Some(l) = self.s.vm.host_layouts().ir_layouts.get(&ir)
        {
            return Ok(*l);
        }
        let l = layout_of(&self.built.module, &self.built.ctx, ir)
            .ok_or_else(|| "a type with no layout in compile-time VM memory".to_owned())?;
        let pair = (l.size as usize, l.align as usize);
        if self.comptime_vm {
            self.s.vm.host_layouts().ir_layouts.insert(ir, pair);
        }
        Ok(pair)
    }

    fn enum_layout_cached(
        &self,
        ty: TypeId,
        entity: EntityId,
        args: &[CtValue],
    ) -> Result<Arc<crate::types::layout::EnumLayout>, String> {
        if self.comptime_vm
            && let Some(el) = self.s.vm.host_layouts().enum_layouts.get(&ty)
        {
            return Ok(Arc::clone(el.value()));
        }
        let el = self
            .sizer()
            .enum_layout(entity, args)
            .map_err(|_| "whose enum layout isn't ready".to_owned())?;
        let el = Arc::new(el);
        if self.comptime_vm {
            self.s.vm.host_layouts().enum_layouts.insert(ty, Arc::clone(&el));
        }
        Ok(el)
    }

    fn read_root(mut self, ty: TypeId, v: &Value) -> Result<CtValue, String> {
        let mut ct = self.read(ty, v)?;
        if !self.arena.bytes.is_empty()
            && let Some(ref placeholder) = self.placeholder
        {
            let final_arena = self.arena.finish();
            bind_arena(&mut ct, placeholder, &final_arena);
        }
        Ok(ct)
    }

    /// Reads VM value `v` of frontend type `ty` into a self-contained [`CtValue`] using an explicit `Vec` stack
    /// so arbitrarily deep nested structs, tuples, arrays, and variants never overflow the Rust call stack.
    fn read(&mut self, root_ty: TypeId, root_v: &Value) -> Result<CtValue, String> {
        use dark_lang_common::value_store::IdentifierId;
        // Zero-clone fast path for leaf/handle types (avoids cloning `Value`, `Type`, or touching `Vec`).
        if self.comptime_vm && crate::types::layout::is_ct_handle_type(self.s, root_ty) {
            let Value::Int(handle) = root_v else {
                return Err("expected opaque comptime handle".into());
            };
            return self
                .s
                .vm
                .handles()
                .get(*handle)
                .ok_or_else(|| format!("invalid comptime handle {handle}"));
        }
        match (self.s.types.get(root_ty), root_v) {
            (Type::Int { bits, lanes: 1, signed, scalable: false }, Value::Int(i)) => {
                return Ok(CtValue::Int(extend(i128::from(*i), u32::from(*bits), *signed)));
            }
            (Type::Index { signed }, Value::Int(i)) => {
                return Ok(CtValue::Int(extend(i128::from(*i), self.s.rules.pointer_width, *signed)));
            }
            (Type::Mask { lanes: 1, scalable: false }, Value::Int(i)) => return Ok(CtValue::Bool(*i != 0)),
            (Type::Float { lanes: 1, scalable: false, format }, Value::Float(f))
                if *format != FloatFormat::F128 =>
            {
                return Ok(CtValue::float(*f));
            }
            (Type::Unit | Type::Never, _) => return Ok(CtValue::Tuple(std::sync::Arc::from([]))),
            (Type::Type, Value::Int(raw)) => return self.s.vm.type_at(*raw as usize).map(CtValue::Type),
            _ => {}
        }
        enum ReadFrame {
            Tuple {
                pending: Vec<(TypeId, Value)>,
                done: Vec<CtValue>,
            },
            SomeFn {
                ty: TypeId,
                pending: Vec<(TypeId, Value)>,
                done: Vec<CtValue>,
            },
            Array {
                elem: TypeId,
                pending: Vec<Value>,
                done: Vec<CtValue>,
            },
            Vector {
                elem: TypeId,
                pending: Vec<Value>,
                done: Vec<CtValue>,
            },
            Record {
                cur_name: IdentifierId,
                pending: Vec<(IdentifierId, TypeId, Value)>,
                done: Vec<(IdentifierId, CtValue)>,
            },
            Transparent {
                field: IdentifierId,
            },
            VariantOf {
                ty: EntityId,
                index: u32,
                pending: Vec<(TypeId, Value)>,
                done: Vec<CtValue>,
            },
        }

        let mut stack: Vec<ReadFrame> = Vec::new();
        let mut cur_ty = root_ty;
        let mut cur_v = root_v.clone();

        'outer: loop {
            let ty = cur_ty;
            let v = &cur_v;
            let produced: CtValue = if self.comptime_vm && crate::types::layout::is_ct_handle_type(self.s, ty) {
                let Value::Int(handle) = v else {
                    return Err("expected opaque comptime handle".into());
                };
                self.s
                    .vm
                    .handles()
                    .get(*handle)
                    .ok_or_else(|| format!("invalid comptime handle {handle}"))?
            } else {
                let cant = |why: &str| format!("its value is a `{}`, {why}", crate::types::display::name(self.s, ty));
                match (self.s.types.get(ty).clone(), v) {
                    (Type::Within { base, .. }, _) => {
                        cur_ty = base;
                        continue 'outer;
                    }
                    (Type::Int { bits, lanes: 1, signed, scalable: false }, Value::Int(i)) => {
                        CtValue::Int(extend(i128::from(*i), u32::from(bits), signed))
                    }
                    (Type::Int { bits, lanes: 1, signed, scalable: false }, Value::Wide(w)) => {
                        if bits <= 128 {
                            let raw = w.to_i128().ok_or_else(|| cant("wider than 128 bits"))?;
                            CtValue::Int(extend(raw, u32::from(bits), signed))
                        } else {
                            let iv = dark_lang_dil::builder::IntValue::from_vm_wide(w, u32::from(bits), signed);
                            CtValue::WideInt(std::sync::Arc::new(iv))
                        }
                    }
                    (Type::Int { bits, lanes, signed, scalable: false }, Value::Vector(_) | Value::Simd(_)) if lanes > 1 => {
                        let elem_ty = self.s.types.intern(Type::Int { bits, lanes: 1, signed, scalable: false });
                        let items = v.lanes().ok_or_else(|| cant("not a vector in the VM"))?;
                        let mut pending: Vec<Value> = items.iter().rev().cloned().collect();
                        if let Some(first) = pending.pop() {
                            let cap = items.len();
                            stack.push(ReadFrame::Vector { elem: elem_ty, pending, done: Vec::with_capacity(cap) });
                            cur_ty = elem_ty;
                            cur_v = first;
                            continue 'outer;
                        }
                        CtValue::Vector(Box::new([]))
                    }
                    (Type::Index { signed }, Value::Int(i)) => {
                        CtValue::Int(extend(i128::from(*i), self.s.rules.pointer_width, signed))
                    }
                    (Type::Mask { lanes: 1, scalable: false }, Value::Int(i)) => CtValue::Bool(*i != 0),
                    (Type::Mask { lanes, scalable: false }, Value::Vector(_) | Value::Simd(_)) if lanes > 1 => {
                        let elem_ty = self.s.types.intern(Type::Mask { lanes: 1, scalable: false });
                        let items = v.lanes().ok_or_else(|| cant("not a vector in the VM"))?;
                        let mut pending: Vec<Value> = items.iter().rev().cloned().collect();
                        if let Some(first) = pending.pop() {
                            let cap = items.len();
                            stack.push(ReadFrame::Vector { elem: elem_ty, pending, done: Vec::with_capacity(cap) });
                            cur_ty = elem_ty;
                            cur_v = first;
                            continue 'outer;
                        }
                        CtValue::Vector(Box::new([]))
                    }
                    (Type::Float { format: FloatFormat::F128, lanes: 1, scalable: false }, Value::BigFloat(_)) => {
                        let raw = to_raw(FfiKind::F128, v, &mut Vec::new()).map_err(|e| cant(&e))?;
                        let bits = u128::from(raw.lo) | (u128::from(raw.hi) << 64);
                        CtValue::Float128(bits)
                    }
                    (Type::Float { lanes: 1, scalable: false, .. }, Value::Float(f)) => CtValue::float(*f),
                    (Type::Float { format, lanes, scalable: false }, Value::Vector(_) | Value::Simd(_)) if lanes > 1 => {
                        let elem_ty = self.s.types.intern(Type::Float { format, lanes: 1, scalable: false });
                        let items = v.lanes().ok_or_else(|| cant("not a vector in the VM"))?;
                        let mut pending: Vec<Value> = items.iter().rev().cloned().collect();
                        if let Some(first) = pending.pop() {
                            let cap = items.len();
                            stack.push(ReadFrame::Vector { elem: elem_ty, pending, done: Vec::with_capacity(cap) });
                            cur_ty = elem_ty;
                            cur_v = first;
                            continue 'outer;
                        }
                        CtValue::Vector(Box::new([]))
                    }
                    (Type::Unit, _) => CtValue::Tuple(std::sync::Arc::from([])),
                    (Type::Type, Value::Int(raw)) => self.s.vm.type_at(*raw as usize).map(CtValue::Type)?,
                    (Type::Tuple { elems, .. }, Value::Struct(fields)) if elems.len() == fields.len() => {
                        let mut pending: Vec<(TypeId, Value)> = elems
                            .iter()
                            .copied()
                            .zip(fields.iter().cloned())
                            .rev()
                            .collect();
                        if let Some((ft, fv)) = pending.pop() {
                            let cap = elems.len();
                            stack.push(ReadFrame::Tuple { pending, done: Vec::with_capacity(cap) });
                            cur_ty = ft;
                            cur_v = fv;
                            continue 'outer;
                        }
                        CtValue::Tuple(std::sync::Arc::from([]))
                    }
                    (Type::Array { elem, .. }, Value::Struct(items)) => {
                        if is_byte(self.s, elem) {
                            let bytes: Vec<u8> = items
                                .iter()
                                .map(|i| match i {
                                    Value::Int(b) => Ok(*b as u8),
                                    _ => Err(cant("whose bytes don't read")),
                                })
                                .collect::<Result<_, _>>()?;
                            CtValue::Bytes(bytes.into())
                        } else {
                            let mut pending: Vec<Value> = items.iter().rev().cloned().collect();
                            if let Some(first) = pending.pop() {
                                let cap = items.len();
                                stack.push(ReadFrame::Array { elem, pending, done: Vec::with_capacity(cap) });
                                cur_ty = elem;
                                cur_v = first;
                                continue 'outer;
                            }
                            CtValue::Array(std::sync::Arc::from([]))
                        }
                    }
                    (Type::Ptr { pointee }, Value::Int(addr)) => {
                        let addr = *addr as u64 as usize;
                        if addr == 0 {
                            CtValue::Ptr(CtPtr::Null)
                        } else if let Ok(ty) = self.s.vm.type_at(addr) {
                            // a type's record stays that: a copy of it would be no type's
                            CtValue::Ptr(CtPtr::Value(Arc::new(CtValue::Type(ty))))
                        } else {
                            let offset = self.snapshot_pointee(addr, pointee)?;
                            CtValue::Ptr(CtPtr::Arena {
                                arena: self.placeholder_arena(),
                                offset,
                            })
                        }
                    }
                    (Type::MemRef { elem, .. }, _) => {
                        let (ptr, len) = pointer_and_length(v).ok_or_else(|| cant("not a memref descriptor"))?;
                        self.read_slice(elem, ptr, len)?
                    }
                    (Type::Fn { .. }, Value::Struct(fields)) if fields.len() == 2 => {
                        let (Value::Int(fp), Value::Int(ep)) = (&fields[0], &fields[1]) else {
                            return Err(cant("malformed function value"));
                        };
                        CtValue::VmFn { fn_ptr: *fp as u64 as usize, env_ptr: *ep as u64 as usize }
                    }
                    (Type::Fn { .. }, Value::Int(fp)) => {
                        CtValue::VmFn { fn_ptr: *fp as u64 as usize, env_ptr: 0 }
                    }
                    (Type::SomeFn { owner, closure, .. }, _) => {
                        let Some(caps) = self.s.closure_captures.get(&(owner, closure)) else {
                            return Err(cant("closure captures not yet known"));
                        };
                        let cap_tys: Vec<TypeId> = caps
                            .iter()
                            .filter(|c| c.by_val && !crate::lower::types::is_erased_zst(self.s, c.ty))
                            .map(|c| c.ty)
                            .collect();
                        if cap_tys.is_empty() {
                            CtValue::SomeFn { ty, env: std::sync::Arc::from([]) }
                        } else {
                            let Value::Struct(values) = v else {
                                return Err(cant("not a closure env struct in the VM"));
                            };
                            if values.len() != cap_tys.len() {
                                return Err(cant("closure env field count mismatch"));
                            }
                            let mut pending: Vec<(TypeId, Value)> = cap_tys
                                .into_iter()
                                .zip(values.iter().cloned())
                                .rev()
                                .collect();
                            if let Some((et, ev)) = pending.pop() {
                                let cap = pending.len() + 1;
                                stack.push(ReadFrame::SomeFn { ty, pending, done: Vec::with_capacity(cap) });
                                cur_ty = et;
                                cur_v = ev;
                                continue 'outer;
                            }
                            CtValue::SomeFn { ty, env: std::sync::Arc::from([]) }
                        }
                    }
                    (Type::Nominal { entity, args }, _) => {
                        // a `str` is its UTF-8 bytes
                        if is_str_type(self.s, ty, entity) {
                            let (ptr, len) = pointer_and_length(v).ok_or_else(|| cant("not a pointer and a length"))?;
                            let bytes = self.read_bytes_checked(ptr, len)?;
                            CtValue::Bytes(bytes.into())
                        } else if Some(entity) == self.s.well_known.slice {
                            let elem = match args.first() {
                                Some(CtValue::Type(t)) => *t,
                                _ => return Err(cant("of no element type")),
                            };
                            let (ptr, len) = pointer_and_length(v).ok_or_else(|| cant("not a pointer and a length"))?;
                            self.read_slice(elem, ptr, len)?
                        } else {
                            match (self.s.entities.get(entity).kind, self.s.entities.header(entity)) {
                                (EntityKind::Struct, Some(Header::Record(h))) => {
                                    let resolved_fields = self
                                        .s
                                        .resolve_record_fields_cached(self.stages, entity, &args, h)
                                        .unwrap_or(std::borrow::Cow::Borrowed(&h.fields));
                                    let fields: smallvec::SmallVec<[_; 4]> =
                                        resolved_fields.iter().filter(|f| !f.compile_time).collect();
                                    if h.repr.contains(&self.s.common.transparent) {
                                        let [only] = fields.as_slice() else {
                                            return Err(cant("transparent with other than one field"));
                                        };
                                        let fty = crate::types::subst::subst(self.s, only.ty, entity, &args);
                                        stack.push(ReadFrame::Transparent { field: only.name });
                                        cur_ty = fty;
                                        continue 'outer;
                                    }
                                    let Value::Struct(values) = v else {
                                        return Err(cant("not a struct in the VM"));
                                    };
                                    let mut pending: Vec<(IdentifierId, TypeId, Value)> = fields
                                        .iter()
                                        .zip(values.iter())
                                        .map(|(f, fv)| {
                                            let fty = crate::types::subst::subst(self.s, f.ty, entity, &args);
                                            (f.name, fty, fv.clone())
                                        })
                                        .rev()
                                        .collect();
                                    if let Some((fname, fty, fv)) = pending.pop() {
                                        let cap = fields.len();
                                        stack.push(ReadFrame::Record {
                                            cur_name: fname,
                                            pending,
                                            done: Vec::with_capacity(cap),
                                        });
                                        cur_ty = fty;
                                        cur_v = fv;
                                        continue 'outer;
                                    }
                                    CtValue::Record(std::sync::Arc::from([]))
                                }
                                (EntityKind::Enum, Some(Header::Enum(h))) => {
                                    let el = self
                                        .enum_layout_cached(ty, entity, &args)
                                        .map_err(|_| cant("whose enum layout isn't ready"))?;
                                    match el.as_ref() {
                                        crate::types::layout::EnumLayout::Empty { .. } => {
                                            CtValue::Variant { ty: entity, index: 0 }
                                        }
                                        crate::types::layout::EnumLayout::SingleVariant { variant, payload_tys, .. } => {
                                            let ct_payload = self.read_enum_payload(payload_tys, v, &cant)?;
                                            CtValue::VariantOf { ty: entity, index: *variant, payload: ct_payload.into() }
                                        }
                                        crate::types::layout::EnumLayout::UnitTag { .. } => {
                                            let Value::Int(tag) = v else {
                                                return Err(cant("not a tag in the VM"));
                                            };
                                            let index = find_variant_by_tag(h, i128::from(*tag))
                                                .ok_or_else(|| cant("a tag no variant has"))?;
                                            CtValue::Variant { ty: entity, index }
                                        }
                                        crate::types::layout::EnumLayout::Niche { data_variant, payload_tys, niche, unit_niches, .. } => {
                                            let leaf_bits = vm_extract_niche_bits(v, niche)
                                                .ok_or_else(|| cant("malformed niched enum in the VM"))?;
                                            if let Some(&(vi, _)) = unit_niches.iter().find(|&&(_, nv)| nv == leaf_bits) {
                                                CtValue::Variant { ty: entity, index: vi }
                                            } else {
                                                let ct_payload = self.read_enum_payload(payload_tys, v, &cant)?;
                                                CtValue::VariantOf { ty: entity, index: *data_variant, payload: ct_payload.into() }
                                            }
                                        }
                                        crate::types::layout::EnumLayout::SingleDataTagged { data_variant, payload_tys, .. } => {
                                            let Value::Struct(parts) = v else {
                                                return Err(cant("not an enum struct in the VM"));
                                            };
                                            let Some(Value::Int(tag)) = parts.first() else {
                                                return Err(cant("malformed payload enum in the VM"));
                                            };
                                            let index = find_variant_by_tag(h, i128::from(*tag))
                                                .ok_or_else(|| cant("a tag no variant has"))?;
                                            if index != *data_variant {
                                                CtValue::Variant { ty: entity, index }
                                            } else {
                                                let mut pending: Vec<(TypeId, Value)> = payload_tys
                                                    .iter()
                                                    .copied()
                                                    .zip(parts.iter().skip(1).cloned())
                                                    .rev()
                                                    .collect();
                                                if let Some((pt, pv)) = pending.pop() {
                                                    let cap = payload_tys.len();
                                                    stack.push(ReadFrame::VariantOf {
                                                        ty: entity,
                                                        index,
                                                        pending,
                                                        done: Vec::with_capacity(cap),
                                                    });
                                                    cur_ty = pt;
                                                    cur_v = pv;
                                                    continue 'outer;
                                                }
                                                CtValue::VariantOf { ty: entity, index, payload: std::sync::Arc::from([]) }
                                            }
                                        }
                                        crate::types::layout::EnumLayout::Tagged { storage_ir, .. } => {
                                            let Value::Struct(parts) = v else {
                                                return Err(cant("not an enum struct in the VM"));
                                            };
                                            let [Value::Int(tag), storage_val] = parts.as_slice() else {
                                                return Err(cant("malformed payload enum in the VM"));
                                            };
                                            let index = find_variant_by_tag(h, i128::from(*tag))
                                                .ok_or_else(|| cant("a tag no variant has"))?;
                                            let var = &h.variants[index as usize];
                                            if var.payload.is_empty() {
                                                CtValue::Variant { ty: entity, index }
                                            } else {
                                                let payload_tys: smallvec::SmallVec<[TypeId; 3]> = var
                                                    .payload
                                                    .iter()
                                                    .map(|&p| crate::types::subst::subst(self.s, p, entity, &args))
                                                    .collect();
                                                let unpacked = self.unpack_enum_payload(*storage_ir, storage_val, &payload_tys)?;
                                                let mut pending: Vec<(TypeId, Value)> = payload_tys
                                                    .iter()
                                                    .copied()
                                                    .zip(unpacked.into_iter())
                                                    .rev()
                                                    .collect();
                                                if let Some((pt, pv)) = pending.pop() {
                                                    let cap = payload_tys.len();
                                                    stack.push(ReadFrame::VariantOf {
                                                        ty: entity,
                                                        index,
                                                        pending,
                                                        done: Vec::with_capacity(cap),
                                                    });
                                                    cur_ty = pt;
                                                    cur_v = pv;
                                                    continue 'outer;
                                                }
                                                CtValue::VariantOf { ty: entity, index, payload: std::sync::Arc::from([]) }
                                            }
                                        }
                                        crate::types::layout::EnumLayout::TaggedFlat { ir, tag_ir, variants, .. } => {
                                            let (tag, raw_buf) = self.load_flat_enum_tag(*ir, *tag_ir, v)?;
                                            let index = find_variant_by_tag(h, i128::from(tag))
                                                .ok_or_else(|| cant("a tag no variant has"))?;
                                            if let Some(fv) = variants.get(index as usize).and_then(|x| x.as_ref()) {
                                                let loaded = unsafe {
                                                    self.vm_load(raw_buf.as_ptr() as usize, fv.struct_ir)?
                                                };
                                                let Value::Struct(phys_fields) = loaded else {
                                                    return Err(cant("malformed flattened enum in the VM"));
                                                };
                                                let mut logical: Vec<Option<Value>> = vec![None; fv.payload_tys.len()];
                                                for (pos, &fi) in fv.field_order.iter().enumerate() {
                                                    logical[fi] = phys_fields.get(1 + pos).cloned();
                                                }
                                                let mut pending: Vec<(TypeId, Value)> = Vec::with_capacity(fv.payload_tys.len());
                                                for (&pt, pv) in fv.payload_tys.iter().zip(logical.into_iter()).rev() {
                                                    let pv = pv.ok_or_else(|| cant("missing flattened enum field"))?;
                                                    pending.push((pt, pv));
                                                }
                                                if let Some((pt, pv)) = pending.pop() {
                                                    let cap = fv.payload_tys.len();
                                                    stack.push(ReadFrame::VariantOf {
                                                        ty: entity,
                                                        index,
                                                        pending,
                                                        done: Vec::with_capacity(cap),
                                                    });
                                                    cur_ty = pt;
                                                    cur_v = pv;
                                                    continue 'outer;
                                                }
                                                CtValue::VariantOf { ty: entity, index, payload: std::sync::Arc::from([]) }
                                            } else {
                                                CtValue::Variant { ty: entity, index }
                                            }
                                        }
                                    }
                                }
                                (EntityKind::Union, Some(Header::Record(_))) => {
                                    let ir = self.ir_type(ty)?;
                                    let (size, _) = self.ir_layout(ir)?;
                                    let mut buf = vec![0u8; size];
                                    if size > 0 {
                                        // SAFETY: `buf` is a freshly allocated writable buffer of `size` bytes matching `ir`.
                                        unsafe { self.vm_store(buf.as_mut_ptr() as usize, ir, v)? };
                                    }
                                    CtValue::Union { ty, bytes: buf.into() }
                                }
                                _ => return Err(cant("which can't come back from compile time yet")),
                            }
                        }
                    }
                    _ => return Err(cant("which can't come back from compile time yet")),
                }
            };

            let mut val = produced;
            loop {
                let Some(frame) = stack.last_mut() else {
                    return Ok(val);
                };
                match frame {
                    ReadFrame::Tuple { pending, done } => {
                        done.push(val);
                        if let Some((nt, nv)) = pending.pop() {
                            cur_ty = nt;
                            cur_v = nv;
                            continue 'outer;
                        }
                        let Some(ReadFrame::Tuple { done, .. }) = stack.pop() else { unreachable!() };
                        val = CtValue::Tuple(done.into());
                    }
                    ReadFrame::SomeFn { pending, done, .. } => {
                        done.push(val);
                        if let Some((nt, nv)) = pending.pop() {
                            cur_ty = nt;
                            cur_v = nv;
                            continue 'outer;
                        }
                        let Some(ReadFrame::SomeFn { ty, done, .. }) = stack.pop() else { unreachable!() };
                        val = CtValue::SomeFn { ty, env: done.into() };
                    }
                    ReadFrame::Array { elem, pending, done } => {
                        done.push(val);
                        if let Some(nv) = pending.pop() {
                            cur_ty = *elem;
                            cur_v = nv;
                            continue 'outer;
                        }
                        let Some(ReadFrame::Array { done, .. }) = stack.pop() else { unreachable!() };
                        val = CtValue::Array(done.into());
                    }
                    ReadFrame::Vector { elem, pending, done } => {
                        done.push(val);
                        if let Some(nv) = pending.pop() {
                            cur_ty = *elem;
                            cur_v = nv;
                            continue 'outer;
                        }
                        let Some(ReadFrame::Vector { done, .. }) = stack.pop() else { unreachable!() };
                        val = CtValue::Vector(done.into_boxed_slice());
                    }
                    ReadFrame::Record { cur_name, pending, done } => {
                        done.push((*cur_name, val));
                        if let Some((nname, nt, nv)) = pending.pop() {
                            *cur_name = nname;
                            cur_ty = nt;
                            cur_v = nv;
                            continue 'outer;
                        }
                        let Some(ReadFrame::Record { done, .. }) = stack.pop() else { unreachable!() };
                        val = CtValue::Record(done.into());
                    }
                    ReadFrame::Transparent { field } => {
                        let f = *field;
                        stack.pop();
                        val = CtValue::Record(std::sync::Arc::from([(f, val)]));
                    }
                    ReadFrame::VariantOf { pending, done, .. } => {
                        done.push(val);
                        if let Some((nt, nv)) = pending.pop() {
                            cur_ty = nt;
                            cur_v = nv;
                            continue 'outer;
                        }
                        let Some(ReadFrame::VariantOf { ty, index, done, .. }) = stack.pop() else { unreachable!() };
                        val = CtValue::VariantOf { ty, index, payload: done.into() };
                    }
                }
            }
        }
    }

    /// Reads `len` raw bytes from VM memory after verifying `[ptr, ptr + len)` is live VM memory.
    fn read_bytes_checked(&self, ptr: i64, len: i64) -> Result<Vec<u8>, String> {
        if len < 0 {
            return Err(format!("compile-time slice has negative length {len}"));
        }
        let len = len as usize;
        if len == 0 {
            return Ok(Vec::new());
        }
        let addr = ptr as u64 as usize;
        if self.allow_stack {
            if addr == 0 {
                return Err("cannot dereference null compile-time slice".into());
            }
        } else {
            self.vm.validate_read(addr, len)?;
        }
        // SAFETY: `vm.validate_read` verified `[addr, addr + len)` is inside a live VM allocation or runtime global.
        Ok(unsafe { std::slice::from_raw_parts(addr as *const u8, len) }.to_vec())
    }

    /// Reads any `Slice(elem)` from VM memory after strictly validating the entire backing range.
    fn read_slice(&mut self, elem: TypeId, ptr: i64, len: i64) -> Result<CtValue, String> {
        if len < 0 {
            return Err(format!("compile-time slice has negative length {len}"));
        }
        let len_usize = len as usize;
        if is_byte(self.s, elem) {
            return Ok(CtValue::Bytes(self.read_bytes_checked(ptr, len)?.into()));
        }
        if len_usize == 0 {
            return Ok(CtValue::Array(std::sync::Arc::from([])));
        }
        let elem_ir = self.ir_type(elem)?;
        let (elem_size, _) = self.ir_layout(elem_ir)?;
        let total_bytes = len_usize
            .checked_mul(elem_size)
            .ok_or_else(|| "compile-time slice byte size overflow".to_owned())?;
        if total_bytes > MAX_ARENA_BYTES {
            return Err(format!(
                "compile-time slice of {total_bytes} bytes exceeds {MAX_ARENA_BYTES}-byte limit"
            ));
        }
        let base = ptr as u64 as usize;
        if self.allow_stack {
            if base == 0 {
                return Err("cannot dereference null compile-time slice".into());
            }
        } else {
            self.vm.validate_read(base, total_bytes)?;
        }
        let mut out = Vec::with_capacity(len_usize);
        for i in 0..len_usize {
            let elem_addr = base + i * elem_size;
            // SAFETY: `vm.validate_read(base, total_bytes)` verified every element lies inside live VM memory.
            let vm_val = unsafe { self.vm_load(elem_addr, elem_ir)? };
            out.push(self.read(elem, &vm_val)?);
        }
        Ok(CtValue::Array(out.into()))
    }

    /// Unpacks an enum's raw `storage_val` into typed payload VM `Value`(s) by round-tripping through a local byte buffer.
    fn unpack_enum_payload(
        &self,
        storage_ir: IrType,
        storage_val: &Value,
        payload_tys: &[TypeId],
    ) -> Result<Vec<Value>, String> {
        let (storage_size, _) = self.ir_layout(storage_ir)?;
        let payload_ir = match payload_tys {
            [one] => self.ir_type(*one)?,
            many => {
                let tuple = self.s.types.intern(Type::Tuple {
                    elems: many.iter().copied().collect(),
                    names: Box::new([]),
                });
                self.ir_type(tuple)?
            }
        };
        let (payload_size, _) = self.ir_layout(payload_ir)?;
        let buf_len = storage_size.max(payload_size).max(1);
        let mut buf = vec![0u8; buf_len];
        // SAFETY: `buf` is a valid local writable/readable buffer of `buf_len >= max(storage_size, payload_size)` bytes.
        unsafe {
            self.vm_store(buf.as_mut_ptr() as usize, storage_ir, storage_val)?;
            let loaded = self.vm_load(buf.as_ptr() as usize, payload_ir)?;
            if payload_tys.len() == 1 {
                Ok(vec![loaded])
            } else if let Value::Struct(fields) = loaded {
                Ok((*fields).clone())
            } else {
                Err("malformed multi-value enum payload".into())
            }
        }
    }

    /// Validates `vm_addr` as live VM memory for `pointee`, reserves aligned space in `self.arena`,
    /// records `(vm_addr, pointee)` in `visited` before recursing (to handle cycles and shared DAGs),
    /// and writes the serialized representation (with relocations for nested pointers/slices/strings).
    fn snapshot_pointee(&mut self, vm_addr: usize, pointee: TypeId) -> Result<u32, String> {
        if let Some(&off) = self.arena.visited.get(&(vm_addr, pointee)) {
            return Ok(off);
        }
        let ir = self.ir_type(pointee)?;
        let (size, align) = self.ir_layout(ir)?;
        self.vm.validate_read(vm_addr, size)?;
        let off = self.arena.alloc_aligned(size, align)?;
        // Register BEFORE recursing so self-cycles and mutual cycles terminate immediately!
        self.arena.visited.insert((vm_addr, pointee), off);
        if size == 0 {
            return Ok(off);
        }
        // SAFETY: `vm.validate_read(vm_addr, size)` verified `[vm_addr, vm_addr + size)` is live VM memory.
        let val = unsafe { self.vm_load(vm_addr, ir)? };
        self.write_value_into_arena(off as usize, pointee, ir, &val)?;
        Ok(off)
    }

    /// Copies a validated raw byte buffer from VM memory into `self.arena`, deduplicating by `(vm_addr, len)`.
    fn snapshot_raw_bytes(&mut self, vm_addr: usize, len: usize) -> Result<u32, String> {
        if let Some(&off) = self.arena.visited_bytes.get(&(vm_addr, len)) {
            return Ok(off);
        }
        self.vm.validate_read(vm_addr, len)?;
        let off = self.arena.alloc_aligned(len, 1)?;
        // SAFETY: `vm.validate_read(vm_addr, len)` verified `[vm_addr, vm_addr + len)` is live VM memory.
        let src = unsafe { std::slice::from_raw_parts(vm_addr as *const u8, len) };
        self.arena.bytes[off as usize..off as usize + len].copy_from_slice(src);
        self.arena.visited_bytes.insert((vm_addr, len), off);
        Ok(off)
    }

    /// Writes VM value `v` of type `ty` (IR type `ir`) into `self.arena.bytes[at..]`,
    /// recursively snapshotting any nested pointers, strings, or slices and recording relocations.
    fn write_value_into_arena(&mut self, at: usize, ty: TypeId, ir: IrType, v: &Value) -> Result<(), String> {
        let (size, _) = self.ir_layout(ir)?;
        if size == 0 {
            return Ok(());
        }
        match self.s.types.get(ty).clone() {
            Type::Int { .. }
            | Type::Index { .. }
            | Type::Within { .. }
            | Type::Mask { .. }
            | Type::Float { .. }
            | Type::Type
            | Type::Fn { .. } => self.write_raw_ir(at, ir, size, v),
            Type::Unit | Type::Never => Ok(()),
            Type::MemRef { elem, .. } => {
                let (ptr, len) = pointer_and_length(v).ok_or_else(|| "expected memref value in VM".to_owned())?;
                if len < 0 {
                    return Err(format!("compile-time memref has negative length {len}"));
                }
                self.write_slice_into_arena(at, ir, elem, ptr as u64 as usize, len as usize)
            }
            Type::Ptr { pointee } => {
                let addr = v.int()? as u64 as usize;
                if addr != 0 {
                    let target_off = self.snapshot_pointee(addr, pointee)?;
                    self.arena.relocs.push((at as u32, target_off));
                }
                Ok(())
            }
            Type::Tuple { elems, .. } => {
                let Value::Struct(fields) = v else {
                    return Err("expected tuple struct value in VM".into());
                };
                let offsets = field_offsets(&self.built.module, &self.built.ctx, ir)
                    .ok_or_else(|| "tuple IR has no field offsets".to_owned())?;
                for ((&ety, fv), &off) in elems.iter().zip(fields.iter()).zip(offsets.iter()) {
                    let eir = self.ir_type(ety)?;
                    self.write_value_into_arena(at + off as usize, ety, eir, fv)?;
                }
                Ok(())
            }
            Type::Array { elem, .. } => {
                let Value::Struct(items) = v else {
                    return Err("expected array value in VM".into());
                };
                let eir = self.ir_type(elem)?;
                let (esize, _) = self.ir_layout(eir)?;
                for (i, item) in items.iter().enumerate() {
                    self.write_value_into_arena(at + i * esize, elem, eir, item)?;
                }
                Ok(())
            }
            Type::Nominal { entity, args } => {
                if Some(ty) == default_string(self.s) {
                    let (ptr, len) = pointer_and_length(v).ok_or_else(|| "expected str value in VM".to_owned())?;
                    if len < 0 {
                        return Err(format!("compile-time string has negative length {len}"));
                    }
                    let u8_ty = self.s.types.intern(Type::Int { bits: 8, lanes: 1, signed: false, scalable: false });
                    return self.write_slice_into_arena(at, ir, u8_ty, ptr as u64 as usize, len as usize);
                }
                if Some(entity) == self.s.well_known.slice {
                    let elem = match args.first() {
                        Some(CtValue::Type(t)) => *t,
                        _ => return Err("slice with no element type".into()),
                    };
                    let (ptr, len) = pointer_and_length(v).ok_or_else(|| "expected slice value in VM".to_owned())?;
                    if len < 0 {
                        return Err(format!("compile-time slice has negative length {len}"));
                    }
                    return self.write_slice_into_arena(at, ir, elem, ptr as u64 as usize, len as usize);
                }
                match (self.s.entities.get(entity).kind, self.s.entities.header(entity)) {
                    (EntityKind::Struct, Some(Header::Record(h))) => {
                        let resolved_fields = self
                            .s
                            .resolve_record_fields_cached(self.stages, entity, &args, h)
                            .unwrap_or(std::borrow::Cow::Borrowed(&h.fields));
                        let fields: smallvec::SmallVec<[_; 4]> =
                            resolved_fields.iter().filter(|f| !f.compile_time).collect();
                        if h.repr.contains(&self.s.common.transparent) {
                            let [only] = fields.as_slice() else {
                                return Err("transparent struct with other than one field".into());
                            };
                            let fty = crate::types::subst::subst(self.s, only.ty, entity, &args);
                            return self.write_value_into_arena(at, fty, ir, v);
                        }
                        if h.repr.contains(&self.s.common.packed) {
                            return self.write_raw_ir(at, ir, size, v);
                        }
                        let Value::Struct(values) = v else {
                            return Err("expected struct value in VM".into());
                        };
                        let offsets = field_offsets(&self.built.module, &self.built.ctx, ir)
                            .ok_or_else(|| "struct IR has no field offsets".to_owned())?;
                        for ((f, fv), &off) in fields.iter().zip(values.iter()).zip(offsets.iter()) {
                            let fty = crate::types::subst::subst(self.s, f.ty, entity, &args);
                            let fir = self.ir_type(fty)?;
                            self.write_value_into_arena(at + off as usize, fty, fir, fv)?;
                        }
                        Ok(())
                    }
                    (EntityKind::Enum, Some(Header::Enum(h))) => {
                        let el = Sizer::eager(self.s, self.stages)
                            .enum_layout(entity, &args)
                            .map_err(|_| "enum layout not ready".to_owned())?;
                        match el {
                            crate::types::layout::EnumLayout::Empty { .. } => Ok(()),
                            crate::types::layout::EnumLayout::UnitTag { .. } => self.write_raw_ir(at, ir, size, v),
                            crate::types::layout::EnumLayout::SingleVariant { payload_tys, .. } => {
                                self.write_enum_payload_into_arena(at, &payload_tys, ir, v)
                            }
                            crate::types::layout::EnumLayout::Niche { payload_ir, payload_tys, niche, unit_niches, .. } => {
                                let leaf_bits = vm_extract_niche_bits(v, &niche)
                                    .ok_or_else(|| "malformed niched enum in VM".to_owned())?;
                                if unit_niches.iter().any(|&(_, nv)| nv == leaf_bits) {
                                    return self.write_raw_ir(at, ir, size, v);
                                }
                                self.write_enum_payload_into_arena(at, &payload_tys, payload_ir, v)
                            }
                            crate::types::layout::EnumLayout::SingleDataTagged { tag_ir, data_variant, payload_tys, .. } => {
                                let Value::Struct(parts) = v else {
                                    return Err("expected payload enum struct value in VM".into());
                                };
                                let Some(tag_val @ Value::Int(tag)) = parts.first() else {
                                    return Err("malformed payload enum in VM".into());
                                };
                                let offsets = field_offsets(&self.built.module, &self.built.ctx, ir)
                                    .ok_or_else(|| "enum IR has no field offsets".to_owned())?;
                                let (tag_size, _) = self.ir_layout(tag_ir)?;
                                self.write_raw_ir(at + offsets[0] as usize, tag_ir, tag_size, tag_val)?;
                                let index = find_variant_by_tag(h, i128::from(*tag))
                                    .ok_or_else(|| "enum tag matches no variant".to_owned())?;
                                if index == data_variant {
                                    for (fi, (&pt, pv)) in payload_tys.iter().zip(parts.iter().skip(1)).enumerate() {
                                        let pir = self.ir_type(pt)?;
                                        self.write_value_into_arena(at + offsets[1 + fi] as usize, pt, pir, pv)?;
                                    }
                                }
                                Ok(())
                            }
                            crate::types::layout::EnumLayout::Tagged { tag_ir, storage_ir, .. } => {
                                let Value::Struct(parts) = v else {
                                    return Err("expected payload enum struct value in VM".into());
                                };
                                let [tag_val @ Value::Int(tag), storage_val] = parts.as_slice() else {
                                    return Err("malformed payload enum in VM".into());
                                };
                                let offsets = field_offsets(&self.built.module, &self.built.ctx, ir)
                                    .ok_or_else(|| "enum IR has no field offsets".to_owned())?;
                                let (tag_size, _) = self.ir_layout(tag_ir)?;
                                self.write_raw_ir(at + offsets[0] as usize, tag_ir, tag_size, tag_val)?;
                                let index = find_variant_by_tag(h, i128::from(*tag))
                                    .ok_or_else(|| "enum tag matches no variant".to_owned())?;
                                let var = &h.variants[index as usize];
                                if !var.payload.is_empty() {
                                    let payload_tys: smallvec::SmallVec<[TypeId; 3]> = var
                                        .payload
                                        .iter()
                                        .map(|&p| crate::types::subst::subst(self.s, p, entity, &args))
                                        .collect();
                                    let unpacked = self.unpack_enum_payload(storage_ir, storage_val, &payload_tys)?;
                                    let payload_at = at + offsets[1] as usize;
                                    if payload_tys.len() == 1 {
                                        let pty = payload_tys[0];
                                        let pir = self.ir_type(pty)?;
                                        self.write_value_into_arena(payload_at, pty, pir, &unpacked[0])?;
                                    } else {
                                        let tuple_ty = self.s.types.intern(Type::Tuple {
                                            elems: payload_tys.iter().copied().collect(),
                                            names: Box::new([]),
                                        });
                                        let tuple_ir = self.ir_type(tuple_ty)?;
                                        let tuple_val = Value::Struct(Arc::new(unpacked));
                                        self.write_value_into_arena(payload_at, tuple_ty, tuple_ir, &tuple_val)?;
                                    }
                                }
                                Ok(())
                            }
                            crate::types::layout::EnumLayout::TaggedFlat { tag_ir, variants, .. } => {
                                let (tag, raw_buf) = self.load_flat_enum_tag(ir, tag_ir, v)?;
                                let (tag_size, _) = self.ir_layout(tag_ir)?;
                                self.write_raw_ir(at, tag_ir, tag_size, &Value::Int(tag))?;
                                let index = find_variant_by_tag(h, i128::from(tag))
                                    .ok_or_else(|| "enum tag matches no variant".to_owned())?;
                                if let Some(fv) = variants.get(index as usize).and_then(|x| x.as_ref()) {
                                    let v_offsets = field_offsets(&self.built.module, &self.built.ctx, fv.struct_ir)
                                        .ok_or_else(|| "flattened variant IR has no offsets".to_owned())?;
                                    let loaded = unsafe {
                                        self.vm_load(raw_buf.as_ptr() as usize, fv.struct_ir)?
                                    };
                                    let Value::Struct(phys_fields) = loaded else {
                                        return Err("malformed flattened enum in VM".into());
                                    };
                                    for (pos, &fi) in fv.field_order.iter().enumerate() {
                                        let pt = fv.payload_tys[fi];
                                        let pir = self.ir_type(pt)?;
                                        let pv = phys_fields.get(1 + pos).ok_or("missing flattened enum field")?;
                                        self.write_value_into_arena(at + v_offsets[1 + pos] as usize, pt, pir, pv)?;
                                    }
                                }
                                Ok(())
                            }
                        }
                    }
                    (EntityKind::Union, Some(Header::Record(_))) => self.write_raw_ir(at, ir, size, v),
                    _ => Err(format!(
                        "`{}` cannot be snapshotted into compile-time constant memory",
                        crate::types::display::name(self.s, ty)
                    )),
                }
            }
            _ => Err(format!(
                "`{}` cannot be snapshotted into compile-time constant memory",
                crate::types::display::name(self.s, ty)
            )),
        }
    }

    /// Writes a `Slice(elem)` (or `str`, whose single field is `Slice(u8)`) into `self.arena.bytes[at..]`.
    fn write_slice_into_arena(
        &mut self,
        at: usize,
        ir: IrType,
        elem: TypeId,
        vm_ptr: usize,
        len: usize,
    ) -> Result<(), String> {
        // Unwrap single-field wrapper (`str` -> `Slice(u8)`) if needed.
        let slice_ir = match self.built.ctx.get_type(ir) {
            Some(Ir::Struct { fields, .. }) if fields.len() == 1 => fields[0].ty,
            _ => ir,
        };
        if matches!(self.built.ctx.get_type(slice_ir), Some(Ir::Memref { .. })) {
            let word = (self.s.rules.pointer_width / 8) as usize;
            let idx_ir = self.built.ctx.intern_type(Ir::Index);
            let (idx_size, _) = self.ir_layout(idx_ir)?;
            if len > 0 {
                let target_off = if is_byte(self.s, elem) {
                    self.snapshot_raw_bytes(vm_ptr, len)?
                } else {
                    let eir = self.ir_type(elem)?;
                    let (esize, ealign) = self.ir_layout(eir)?;
                    let total = len
                        .checked_mul(esize)
                        .ok_or_else(|| "compile-time slice byte size overflow".to_owned())?;
                    self.vm.validate_read(vm_ptr, total)?;
                    let base_off = self.arena.alloc_aligned(total, ealign)?;
                    for i in 0..len {
                        // SAFETY: `vm.validate_read(vm_ptr, total)` verified every element lies inside live VM memory.
                        let elem_val = unsafe {
                            self.vm_load(vm_ptr + i * esize, eir)?
                        };
                        self.write_value_into_arena(base_off as usize + i * esize, elem, eir, &elem_val)?;
                    }
                    base_off
                };
                // 1D memref descriptor: [alloc, aligned, offset, size0, stride0]
                self.arena.relocs.push((at as u32, target_off));
                self.arena.relocs.push(((at + word) as u32, target_off));
            } else {
                // Non-null dangling pointer for empty slice (matches `Ptr.dangling()` = 8)
                self.write_raw_ir(at, idx_ir, idx_size, &Value::Int(8))?;
                self.write_raw_ir(at + word, idx_ir, idx_size, &Value::Int(8))?;
            }
            self.write_raw_ir(at + 2 * word, idx_ir, idx_size, &Value::Int(0))?;
            self.write_raw_ir(at + 3 * word, idx_ir, idx_size, &Value::Int(len as i64))?;
            return self.write_raw_ir(at + 4 * word, idx_ir, idx_size, &Value::Int(1));
        }
        let offsets = field_offsets(&self.built.module, &self.built.ctx, slice_ir)
            .ok_or_else(|| "slice IR has no field offsets".to_owned())?;
        let slice_entity = self.s.well_known.slice.ok_or("no `Slice` binding")?;
        let Some(Header::Record(h)) = self.s.entities.header(slice_entity) else {
            return Err("`Slice` has no record header".into());
        };
        let mut ptr_off = None;
        let mut len_off = None;
        let c = &self.s.common;
        for (f, &off) in h.fields.iter().filter(|f| !f.compile_time).zip(offsets.iter()) {
            if f.name == c.ptr {
                ptr_off = Some(off as usize);
            } else if f.name == c.len_field {
                len_off = Some(off as usize);
            }
        }
        let (ptr_off, len_off) = (
            ptr_off.ok_or("`Slice` missing `ptr` field")?,
            len_off.ok_or("`Slice` missing `len` field")?,
        );
        if len > 0 {
            let target_off = if is_byte(self.s, elem) {
                self.snapshot_raw_bytes(vm_ptr, len)?
            } else {
                let eir = self.ir_type(elem)?;
                let (esize, ealign) = self.ir_layout(eir)?;
                let total = len
                    .checked_mul(esize)
                    .ok_or_else(|| "compile-time slice byte size overflow".to_owned())?;
                self.vm.validate_read(vm_ptr, total)?;
                let base_off = self.arena.alloc_aligned(total, ealign)?;
                for i in 0..len {
                    // SAFETY: `vm.validate_read(vm_ptr, total)` verified every element lies inside live VM memory.
                    let elem_val = unsafe {
                        memory::load(&self.built.module, &self.built.ctx, vm_ptr + i * esize, eir)?
                    };
                    self.write_value_into_arena(base_off as usize + i * esize, elem, eir, &elem_val)?;
                }
                base_off
            };
            self.arena.relocs.push(((at + ptr_off) as u32, target_off));
        }
        let idx_ir = self.built.ctx.intern_type(Ir::Index);
        let (idx_size, _) = self.ir_layout(idx_ir)?;
        self.write_raw_ir(at + len_off, idx_ir, idx_size, &Value::Int(len as i64))
    }

    /// Serializes a non-pointer IR value into `self.arena.bytes[at..at + size]` via DIL's `memory::store`.
    fn write_raw_ir(&mut self, at: usize, ir: IrType, size: usize, v: &Value) -> Result<(), String> {
        let mut buf = vec![0u8; size];
        // SAFETY: `buf` is a local writable buffer of exact `size` bytes.
        unsafe {
            memory::store(&self.built.module, &self.built.ctx, buf.as_mut_ptr() as usize, ir, v)?;
        }
        self.arena.bytes[at..at + size].copy_from_slice(&buf);
        Ok(())
    }

    fn read_enum_payload(
        &mut self,
        payload_tys: &[TypeId],
        v: &Value,
        cant: &impl Fn(&str) -> String,
    ) -> Result<Box<[CtValue]>, String> {
        if payload_tys.len() == 1 {
            Ok(Box::new([self.read(payload_tys[0], v)?]))
        } else {
            let Value::Struct(fields) = v else {
                return Err(cant("malformed multi-value enum payload in the VM"));
            };
            let mut out = Vec::with_capacity(payload_tys.len());
            for (&pt, pv) in payload_tys.iter().zip(fields.iter()) {
                out.push(self.read(pt, pv)?);
            }
            Ok(out.into())
        }
    }

    fn write_enum_payload_into_arena(
        &mut self,
        at: usize,
        payload_tys: &[TypeId],
        payload_ir: IrType,
        v: &Value,
    ) -> Result<(), String> {
        if payload_tys.len() == 1 {
            self.write_value_into_arena(at, payload_tys[0], payload_ir, v)
        } else {
            let tuple_ty = self.s.types.intern(Type::Tuple {
                elems: payload_tys.iter().copied().collect(),
                names: Box::new([]),
            });
            self.write_value_into_arena(at, tuple_ty, payload_ir, v)
        }
    }

    fn load_flat_enum_tag(&self, ir: IrType, tag_ir: IrType, v: &Value) -> Result<(i64, Vec<u8>), String> {
        let (size, _) = self.ir_layout(ir)?;
        let mut buf = vec![0u8; size.max(1)];
        // SAFETY: `buf` is a local writable buffer of at least `size` bytes.
        let tag_val = unsafe {
            self.vm_store(buf.as_mut_ptr() as usize, ir, v)?;
            self.vm_load(buf.as_ptr() as usize, tag_ir)?
        };
        let Value::Int(tag) = tag_val else {
            return Err("malformed flattened enum tag in VM".into());
        };
        Ok((tag, buf))
    }

    /// Lowers any `Ir::Memref` inside `ir` to its runtime descriptor struct so `memory::load`/`store` can read/write it.
    fn vm_ir_type(&self, ir: IrType) -> IrType {
        if self.comptime_vm
            && let Some(cached) = self.s.vm.host_layouts().vm_ir_types.get(&ir)
        {
            return *cached;
        }
        if let Some(&cached) = self.vm_ir_types.borrow().get(&ir) {
            return cached;
        }
        use dark_lang_dil::parser::ir::types::{Dim, Field, StructLayout};
        let ctx = &self.built.ctx;
        let module = &self.built.module;
        let Some(ty) = ctx.get_type(ir).cloned() else {
            return ir;
        };
        let out = match ty {
            Ir::Memref { dims, .. } => {
                let ptr = ctx.intern_type(Ir::Ptr);
                let index = ctx.intern_type(Ir::Index);
                let field = |name: &str, ty| Field { name: module.intern_string(name), ty };
                let mut fields = smallvec::smallvec![field("alloc", ptr), field("aligned", ptr), field("offset", index)];
                if !dims.is_empty() {
                    let array = ctx.intern_type(Ir::Array { elem: index, len: Dim::Fixed(dims.len() as u64) });
                    fields.push(field("sizes", array));
                    fields.push(field("strides", array));
                }
                ctx.intern_type(Ir::Struct { fields, layout: StructLayout::empty() })
            }
            Ir::Struct { fields, layout } => {
                let mut changed = false;
                let mut next = smallvec::SmallVec::with_capacity(fields.len());
                for f in fields {
                    let ft = self.vm_ir_type(f.ty);
                    changed |= ft != f.ty;
                    next.push(Field { name: f.name, ty: ft });
                }
                if changed { ctx.intern_type(Ir::Struct { fields: next, layout }) } else { ir }
            }
            Ir::Array { elem, len } => {
                let ne = self.vm_ir_type(elem);
                if ne != elem { ctx.intern_type(Ir::Array { elem: ne, len }) } else { ir }
            }
            _ => ir,
        };
        if self.comptime_vm {
            self.s.vm.host_layouts().vm_ir_types.insert(ir, out);
        } else {
            self.vm_ir_types.borrow_mut().insert(ir, out);
        }
        out
    }

    unsafe fn vm_load(&self, addr: usize, ir: IrType) -> Result<Value, String> {
        let lowered = self.vm_ir_type(ir);
        unsafe { memory::load(&self.built.module, &self.built.ctx, addr, lowered) }
    }

    unsafe fn vm_store(&self, addr: usize, ir: IrType, v: &Value) -> Result<(), String> {
        let lowered = self.vm_ir_type(ir);
        unsafe { memory::store(&self.built.module, &self.built.ctx, addr, lowered, v) }
    }
}

/// Extracts the unsigned bit pattern at `niche.path` from a VM [`Value`].
fn vm_extract_niche_bits(mut v: &Value, niche: &crate::types::layout::Niche) -> Option<u128> {
    for step in &niche.path {
        match step {
            crate::types::layout::NicheStep::Field { index, .. } => {
                let Value::Struct(fields) = v else { return None };
                v = fields.get(*index)?;
            }
            crate::types::layout::NicheStep::ArrayElem0 => {
                let Value::Struct(items) = v else { return None };
                v = items.first()?;
            }
            crate::types::layout::NicheStep::FlatTag { .. } => {
                // `TaggedFlat` storage is either a scalar integer (offset 0 = low bits) or a byte array `Value::Struct`.
                match v {
                    Value::Int(_) => {}
                    Value::Struct(items) => {
                        v = items.first()?;
                    }
                    _ => return None,
                }
            }
        }
    }
    let mask = if niche.storage_bits >= 128 {
        u128::MAX
    } else {
        (1u128 << niche.storage_bits) - 1
    };
    if niche.is_memref {
        let (aligned, _) = pointer_and_length(v)?;
        return Some((aligned as u64 as u128) & mask);
    }
    let Value::Int(bits) = v else { return None };
    Some((*bits as u64 as u128) & mask)
}

/// Replaces every placeholder `Arc<ConstArena>` inside `v` with the finalized `arena`.
fn bind_arena(v: &mut CtValue, placeholder: &Arc<ConstArena>, arena: &Arc<ConstArena>) {
    match v {
        CtValue::Ptr(CtPtr::Arena { arena: slot, .. }) if Arc::ptr_eq(slot, placeholder) => {
            *slot = arena.clone();
        }
        CtValue::Record(fields) => {
            for (_, fv) in Arc::make_mut(fields).iter_mut() {
                bind_arena(fv, placeholder, arena);
            }
        }
        CtValue::Tuple(elems) | CtValue::Array(elems) => {
            for e in Arc::make_mut(elems).iter_mut() {
                bind_arena(e, placeholder, arena);
            }
        }
        CtValue::Vector(elems) => {
            for e in elems.iter_mut() {
                bind_arena(e, placeholder, arena);
            }
        }
        CtValue::VariantOf { payload, .. } => {
            for p in Arc::make_mut(payload).iter_mut() {
                bind_arena(p, placeholder, arena);
            }
        }
        _ => {}
    }
}

fn find_variant_by_tag(h: &crate::types::header::EnumHeader, tag: i128) -> Option<u32> {
    h.variants.iter().position(|v| v.tag == tag).map(|i| i as u32)
}

/// `i` as a value of `bits` bits: sign-extended for a signed type, the bits alone for an unsigned one.
fn extend(i: i128, bits: u32, signed: bool) -> i128 {
    if bits >= 128 {
        return i;
    }
    let mask = (1i128 << bits) - 1;
    let low = i & mask;
    if signed && bits > 0 && low >> (bits - 1) & 1 == 1 { low - (1i128 << bits) } else { low }
}

/// Whether `ty` is a byte (`u8`, `i8`).
fn is_byte(s: &Session, ty: TypeId) -> bool {
    matches!(s.types.get(ty), Type::Int { bits: 8, lanes: 1, scalable: false, .. })
}

/// The default string type (`str`).
fn default_string(s: &Session) -> Option<TypeId> {
    match s.entities.header(s.well_known.default_string?)? {
        Header::Constant(CtValue::Type(t)) => Some(*t),
        _ => None,
    }
}

/// Whether `ty` (nominal `entity`) is the core `str` type, even before `Literal.default.string`'s constant header is built.
fn is_str_type(s: &Session, ty: TypeId, entity: EntityId) -> bool {
    if Some(ty) == default_string(s) {
        return true;
    }
    let Some(wk) = s.well_known.default_string else {
        return false;
    };
    let e = s.entities.get(entity);
    e.kind == EntityKind::Struct
        && e.file == s.entities.get(wk).file
        && e.name.is_some_and(|n| s.stores.identifiers().get(n) == "str")
}

/// A slice's pointer and length (a `str` is one field holding one): the first pair of integers the value holds.
fn pointer_and_length(v: &Value) -> Option<(i64, i64)> {
    match v {
        Value::Struct(fields) => match fields.as_slice() {
            [Value::Int(p), Value::Int(n)] => Some((*p, *n)),
            // 1D memref descriptor: [alloc, aligned, offset, sizes: [size0], strides: [stride0]]
            [Value::Int(_), Value::Int(aligned), Value::Int(_), Value::Struct(sizes), Value::Struct(_)] => {
                match sizes.as_slice() {
                    [Value::Int(n)] => Some((*aligned, *n)),
                    _ => None,
                }
            }
            [inner] => pointer_and_length(inner),
            _ => None,
        },
        _ => None,
    }
}

/// Marshals compile-time [`CtValue`] arguments into DIL VM [`Value`]s, allocating temporary VM heap buffers
/// for `str` / `Slice(T)` / by-pointer aggregate parameters and freeing them cleanly on drop.
struct Writer<'a> {
    s: &'a Session,
    stages: &'a Stages,
    vm: &'a Vm,
    built: &'a Built,
    comptime_vm: bool,
    ir_types: std::cell::RefCell<FastMap<TypeId, IrType>>,
    vm_ir_types: std::cell::RefCell<FastMap<IrType, IrType>>,
    allocs: Vec<*mut std::ffi::c_void>,
    written_arenas: FastMap<usize, usize>,
    has_symbolic_slice: bool,
}

impl Drop for Writer<'_> {
    fn drop(&mut self) {
        let heap = self.vm.heap();
        for p in self.allocs.drain(..) {
            // SAFETY: every pointer in `self.allocs` was allocated from `self.vm.heap()` in this `Writer`.
            unsafe { heap.free(p) };
        }
    }
}

impl<'a> Writer<'a> {
    fn new(s: &'a Session, stages: &'a Stages, vm: &'a Vm, built: &'a Built, comptime_vm: bool) -> Self {
        Writer {
            s,
            stages,
            vm,
            built,
            comptime_vm,
            ir_types: std::cell::RefCell::new(FastMap::default()),
            vm_ir_types: std::cell::RefCell::new(FastMap::default()),
            allocs: Vec::new(),
            written_arenas: FastMap::default(),
            has_symbolic_slice: false,
        }
    }

    fn sizer(&self) -> Sizer<'a> {
        if self.comptime_vm {
            Sizer::eager_comptime(self.s, self.stages)
        } else {
            Sizer::eager(self.s, self.stages)
        }
    }

    /// Moves ownership of all VM heap allocations created by this `Writer` onto the active [`HostCxGuard`]
    /// so returned slices/strings stay live until the enclosing VM call finishes.
    fn transfer_allocs_to_host(&mut self) {
        super::host::register_temp_allocs(self.allocs.drain(..));
    }

    fn alloc_aligned(&mut self, size: usize, align: usize) -> Result<usize, String> {
        let align = align.max(1).next_power_of_two();
        let size = size.max(1);
        let p = self.vm.heap().aligned_alloc(align, size);
        if p.is_null() {
            return Err("compile-time VM argument allocation failed".into());
        }
        // SAFETY: `p` is a freshly allocated writable block of `size` bytes.
        unsafe { std::ptr::write_bytes(p as *mut u8, 0, size) };
        self.allocs.push(p);
        Ok(p as usize)
    }

    fn ir_type(&self, ty: TypeId) -> Result<IrType, String> {
        if self.comptime_vm
            && let Some(ir) = self.s.vm.host_layouts().ir_types.get(&ty)
        {
            return Ok(*ir);
        }
        if let Some(&ir) = self.ir_types.borrow().get(&ty) {
            return Ok(ir);
        }
        let ir = self
            .sizer()
            .ir(ty)
            .map_err(|_| format!("`{}` has no run-time memory layout", crate::types::display::name(self.s, ty)))?;
        if self.comptime_vm {
            self.s.vm.host_layouts().ir_types.insert(ty, ir);
        } else {
            self.ir_types.borrow_mut().insert(ty, ir);
        }
        Ok(ir)
    }

    fn ir_layout(&self, ir: IrType) -> Result<(usize, usize), String> {
        if self.comptime_vm
            && let Some(l) = self.s.vm.host_layouts().ir_layouts.get(&ir)
        {
            return Ok(*l);
        }
        let l = layout_of(&self.built.module, &self.built.ctx, ir)
            .ok_or_else(|| "a type with no layout in compile-time VM memory".to_owned())?;
        let pair = (l.size as usize, l.align as usize);
        if self.comptime_vm {
            self.s.vm.host_layouts().ir_layouts.insert(ir, pair);
        }
        Ok(pair)
    }

    fn enum_layout_cached(
        &self,
        ty: TypeId,
        entity: EntityId,
        args: &[CtValue],
    ) -> Result<Arc<crate::types::layout::EnumLayout>, String> {
        if self.comptime_vm
            && let Some(el) = self.s.vm.host_layouts().enum_layouts.get(&ty)
        {
            return Ok(Arc::clone(el.value()));
        }
        let el = self
            .sizer()
            .enum_layout(entity, args)
            .map_err(|_| "whose enum layout isn't ready".to_owned())?;
        let el = Arc::new(el);
        if self.comptime_vm {
            self.s.vm.host_layouts().enum_layouts.insert(ty, Arc::clone(&el));
        }
        Ok(el)
    }

    fn vm_ir_type(&self, ir: IrType) -> IrType {
        if self.comptime_vm
            && let Some(cached) = self.s.vm.host_layouts().vm_ir_types.get(&ir)
        {
            return *cached;
        }
        if let Some(&cached) = self.vm_ir_types.borrow().get(&ir) {
            return cached;
        }
        use dark_lang_dil::parser::ir::types::{Dim, Field, StructLayout};
        let ctx = &self.built.ctx;
        let module = &self.built.module;
        let Some(ty) = ctx.get_type(ir).cloned() else {
            return ir;
        };
        let out = match ty {
            Ir::Memref { dims, .. } => {
                let ptr = ctx.intern_type(Ir::Ptr);
                let index = ctx.intern_type(Ir::Index);
                let field = |name: &str, ty| Field { name: module.intern_string(name), ty };
                let mut fields = smallvec::smallvec![field("alloc", ptr), field("aligned", ptr), field("offset", index)];
                if !dims.is_empty() {
                    let array = ctx.intern_type(Ir::Array { elem: index, len: Dim::Fixed(dims.len() as u64) });
                    fields.push(field("sizes", array));
                    fields.push(field("strides", array));
                }
                ctx.intern_type(Ir::Struct { fields, layout: StructLayout::empty() })
            }
            Ir::Struct { fields, layout } => {
                let mut changed = false;
                let mut next = smallvec::SmallVec::with_capacity(fields.len());
                for f in fields {
                    let ft = self.vm_ir_type(f.ty);
                    changed |= ft != f.ty;
                    next.push(Field { name: f.name, ty: ft });
                }
                if changed { ctx.intern_type(Ir::Struct { fields: next, layout }) } else { ir }
            }
            Ir::Array { elem, len } => {
                let ne = self.vm_ir_type(elem);
                if ne != elem { ctx.intern_type(Ir::Array { elem: ne, len }) } else { ir }
            }
            _ => ir,
        };
        if self.comptime_vm {
            self.s.vm.host_layouts().vm_ir_types.insert(ir, out);
        } else {
            self.vm_ir_types.borrow_mut().insert(ir, out);
        }
        out
    }

    unsafe fn vm_load(&self, addr: usize, ir: IrType) -> Result<Value, String> {
        let lowered = self.vm_ir_type(ir);
        unsafe { memory::load(&self.built.module, &self.built.ctx, addr, lowered) }
    }

    unsafe fn vm_store(&self, addr: usize, ir: IrType, v: &Value) -> Result<(), String> {
        let lowered = self.vm_ir_type(ir);
        unsafe { memory::store(&self.built.module, &self.built.ctx, addr, lowered, v) }
    }

    fn zero_value(&self, ir: IrType) -> Result<Value, String> {
        let (size, _) = self.ir_layout(ir)?;
        let buf = vec![0u8; size.max(1)];
        // SAFETY: `buf` is a valid zero-initialized local buffer of at least `size` bytes.
        unsafe { self.vm_load(buf.as_ptr() as usize, ir) }
    }

    fn write_arg(&mut self, ty: TypeId, v: &CtValue, by_ptr: bool) -> Result<Value, String> {
        let val = self.write(ty, v)?;
        if !by_ptr {
            return Ok(val);
        }
        let ir = self.ir_type(ty)?;
        let (size, align) = self.ir_layout(ir)?;
        let addr = self.alloc_aligned(size, align)?;
        // SAFETY: `addr` is an aligned writable allocation of at least `size` bytes in the VM heap.
        unsafe { self.vm_store(addr, ir, &val)? };
        Ok(Value::Int(addr as i64))
    }

    fn make_memref_1d(ptr: usize, len: usize) -> Value {
        Value::Struct(Arc::new(vec![
            Value::Int(ptr as i64),
            Value::Int(ptr as i64),
            Value::Int(0),
            Value::Struct(Arc::new(vec![Value::Int(len as i64)])),
            Value::Struct(Arc::new(vec![Value::Int(1)])),
        ]))
    }

    /// Fresh VM memory for one value of `ty`.
    fn alloc_value(&mut self, ty: TypeId) -> Result<usize, String> {
        let ir = self.ir_type(ty)?;
        let (size, align) = self.ir_layout(ir)?;
        self.alloc_aligned(size, align)
    }

    /// Writes `v` of type `ty` at `at`, memory [`Self::alloc_value`] made.
    fn store(&mut self, at: usize, ty: TypeId, v: &CtValue) -> Result<(), String> {
        let value = self.write(ty, v)?;
        let ir = self.ir_type(ty)?;
        // SAFETY: `at` is an aligned writable allocation of `ty`'s size in the VM heap.
        unsafe { self.vm_store(at, ir, &value) }
    }

    fn write_arena(&mut self, arena: &Arc<super::value::ConstArena>) -> Result<usize, String> {
        let key = Arc::as_ptr(arena) as usize;
        if let Some(&base) = self.written_arenas.get(&key) {
            return Ok(base);
        }
        let size = arena.bytes.len().max(1);
        let align = (arena.align as usize).max(1);
        let base = self.alloc_aligned(size, align)?;
        if !arena.bytes.is_empty() {
            // SAFETY: `base` is a freshly allocated writable VM heap block of `size >= arena.bytes.len()` bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(arena.bytes.as_ptr(), base as *mut u8, arena.bytes.len());
            }
        }
        for &(off, target_off) in arena.relocs.iter() {
            let at = off as usize;
            if at + 8 <= arena.bytes.len() {
                let target_addr = (base + target_off as usize) as u64;
                // SAFETY: `at + 8 <= arena.bytes.len() <= size`, within the freshly allocated VM block.
                unsafe {
                    std::ptr::copy_nonoverlapping(target_addr.to_ne_bytes().as_ptr(), (base + at) as *mut u8, 8);
                }
            }
        }
        self.written_arenas.insert(key, base);
        Ok(base)
    }

    /// Ensures an env-discarding closure wrapper `@__vm_env_wrap$<target>` exists in `self.vm`
    /// for passing a top-level function `entry` as a non-thin `fn(...)` value `{ fn_ptr, env_ptr }`.
    fn ensure_fn_env_wrapper(&self, entry: &crate::vm::FnEntry) -> Result<String, String> {
        use dark_lang_dil::builder::{Attr, Builder, Ty, Value as IrVal};
        let wrap_sym = format!("__vm_env_wrap${}", entry.name);
        if self.vm.has_function(&wrap_sym) {
            return Ok(wrap_sym);
        }
        let m = &entry.built.module;
        let ctx = &entry.built.ctx;
        let ft_key = m.attr_key("function_type");
        let mut fn_sig: Option<(smallvec::SmallVec<[Ty; 8]>, smallvec::SmallVec<[Ty; 1]>)> = None;
        for op_id in m.block_ops(m.module_block()) {
            let op = m.op(op_id);
            if m.get_string(op.name) != "func.func"
                || !dark_lang_common::index::Index::is_valid(&op.sym_name)
                || m.get_ident(op.sym_name) != entry.name.as_str()
            {
                continue;
            }
            if let Some(dark_lang_dil::parser::ir::attr::AttrValue::Type(tid, _)) =
                ctx.get_attr_key(op.attrs, &ft_key)
                && let Some(Ir::Func(sig)) = ctx.get_type(*tid)
            {
                let ins = sig.inputs.iter().map(|&t| Ty::from_ir(t)).collect();
                let ress = sig.outputs.iter().map(|&t| Ty::from_ir(t)).collect();
                fn_sig = Some((ins, ress));
                break;
            }
        }
        let Some((in_tys, res_tys)) = fn_sig else {
            return Err(format!("could not find signature of `{}` for VM closure wrapper", entry.name));
        };
        let mut b = Builder::with_context(ctx.clone());
        let ptr_ty = b.ptr();
        let decl_names: smallvec::SmallVec<[String; 8]> = (0..in_tys.len()).map(|i| format!("a{i}")).collect();
        let decl_args: smallvec::SmallVec<[(&str, Ty); 8]> =
            decl_names.iter().zip(in_tys.iter()).map(|(n, &t)| (n.as_str(), t)).collect();
        let mut decl = b.func(&entry.name);
        decl.private().args(&decl_args).returns(&res_tys);
        decl.declare();

        let mut wrap_args: smallvec::SmallVec<[(&str, Ty); 9]> = smallvec::SmallVec::with_capacity(1 + in_tys.len());
        wrap_args.push(("env", ptr_ty));
        wrap_args.extend(decl_args);
        let mut wf = b.func(&wrap_sym);
        wf.args(&wrap_args).returns(&res_tys);
        wf.define(|b, values| {
            let call_args: smallvec::SmallVec<[IrVal; 8]> = values.iter().skip(1).copied().collect();
            let res = b
                .op("func.call")
                .attr("callee", Attr::sym(&entry.name))
                .operands(&call_args)
                .results(&res_tys)
                .build();
            let ret_vals: smallvec::SmallVec<[IrVal; 1]> = res.iter().copied().collect();
            b.ret(&ret_vals);
        });
        let built = b.finish().map_err(|e| format!("failed to build VM closure wrapper: {e}"))?;
        self.vm.add_comptime_built(&built, &wrap_sym)?;
        Ok(wrap_sym)
    }

    fn write_bytes_memref(&mut self, bytes: &[u8]) -> Result<Value, String> {
        let addr = if bytes.is_empty() {
            1usize
        } else {
            let p = self.alloc_aligned(bytes.len(), 1)?;
            // SAFETY: `p` is a freshly allocated writable block of `bytes.len()` bytes.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), p as *mut u8, bytes.len()) };
            p
        };
        Ok(Self::make_memref_1d(addr, bytes.len()))
    }

    /// Writes [`CtValue`] `root_v` of frontend type `root_ty` into a DIL VM [`Value`] using an explicit
    /// `Vec` stack so arbitrarily deep nested structs, tuples, arrays, and variants never overflow the stack.
    fn write(&mut self, root_ty: TypeId, root_v: &CtValue) -> Result<Value, String> {
        // Zero-clone fast path for leaf/handle types (avoids cloning `CtValue`, `Type`, or touching `Vec`).
        if self.comptime_vm && crate::types::layout::is_ct_handle_type(self.s, root_ty) {
            return Ok(Value::Int(self.s.vm.handles().intern(root_v.clone())));
        }
        match (self.s.types.get(root_ty), root_v) {
            (Type::Int { bits, lanes: 1, signed, scalable: false }, CtValue::Int(i)) => {
                return int_to_vm(*i, u32::from(*bits), *signed).ok_or_else(|| {
                    format!("cannot pass `{}` to compile-time VM: invalid integer width", crate::types::display::name(self.s, root_ty))
                });
            }
            (Type::Index { signed }, CtValue::Int(i)) => {
                return int_to_vm(*i, self.s.rules.pointer_width, *signed).ok_or_else(|| {
                    format!("cannot pass `{}` to compile-time VM: invalid index width", crate::types::display::name(self.s, root_ty))
                });
            }
            (Type::Mask { lanes: 1, scalable: false }, CtValue::Bool(b)) => return Ok(Value::Int(i64::from(*b))),
            (Type::Float { lanes: 1, scalable: false, format }, CtValue::Float(bits))
                if *format != FloatFormat::F128 =>
            {
                return Ok(Value::Float(f64::from_bits(*bits)));
            }
            (Type::Unit | Type::Never, _) => return Ok(Value::Struct(Arc::new(Vec::new()))),
            (Type::Type, CtValue::Type(t)) => return Ok(Value::Int(self.s.vm.type_value(*t) as i64)),
            _ => {}
        }
        enum WriteFrame {
            Struct {
                pending: Vec<(TypeId, CtValue)>,
                done: Vec<Value>,
            },
            Vector {
                elem: TypeId,
                pending: Vec<CtValue>,
                done: Vec<Value>,
            },
            Array {
                elem: TypeId,
                pending: Vec<CtValue>,
                done: Vec<Value>,
            },
        }

        let mut stack: Vec<WriteFrame> = Vec::new();
        let mut cur_ty = root_ty;
        let mut cur_v = root_v.clone();

        'outer: loop {
            let ty = cur_ty;
            let v = &cur_v;
            let produced: Value = if self.comptime_vm && crate::types::layout::is_ct_handle_type(self.s, ty) {
                Value::Int(self.s.vm.handles().intern(v.clone()))
            } else {
                let cant = |why: &str| format!("cannot pass `{}` to compile-time VM: {why}", crate::types::display::name(self.s, ty));
                match (self.s.types.get(ty).clone(), v) {
                    (Type::Within { base, .. }, _) => {
                        cur_ty = base;
                        continue 'outer;
                    }
                    (Type::Int { bits, lanes: 1, signed, scalable: false }, CtValue::Int(i)) => {
                        int_to_vm(*i, u32::from(bits), signed).ok_or_else(|| cant("invalid integer width"))?
                    }
                    (Type::Int { bits, lanes: 1, scalable: false, .. }, CtValue::WideInt(w)) => {
                        w.to_vm_wide(u32::from(bits))
                    }
                    (Type::Index { signed }, CtValue::Int(i)) => {
                        int_to_vm(*i, self.s.rules.pointer_width, signed).ok_or_else(|| cant("invalid index width"))?
                    }
                    (Type::Mask { lanes: 1, scalable: false }, CtValue::Bool(b)) => Value::Int(i64::from(*b)),
                    (Type::Float { format: FloatFormat::F128, lanes: 1, scalable: false }, CtValue::Float128(bits)) => {
                        let raw = RawValue { lo: *bits as u64, hi: (*bits >> 64) as u64 };
                        // SAFETY: `FfiKind::F128` decodes purely from `raw.lo`/`raw.hi`.
                        unsafe { from_raw(FfiKind::F128, raw) }
                    }
                    (Type::Float { format: FloatFormat::F128, lanes: 1, scalable: false }, CtValue::Float(bits)) => {
                        dark_lang_dil::vm::num::float_from_f64(
                            dark_lang_dil::parser::ir::types::FloatKind::F128,
                            f64::from_bits(*bits),
                        )?
                    }
                    (Type::Float { format: FloatFormat::F128, lanes: 1, scalable: false }, CtValue::Int(i)) => {
                        dark_lang_dil::vm::num::float_from_i128(
                            dark_lang_dil::parser::ir::types::FloatKind::F128,
                            *i,
                        )?
                    }
                    (Type::Float { lanes: 1, scalable: false, .. }, CtValue::Float(bits)) => {
                        Value::Float(f64::from_bits(*bits))
                    }
                    (Type::Float { lanes: 1, scalable: false, .. }, CtValue::Int(i)) => Value::Float(*i as f64),
                    (Type::Int { bits, lanes, signed, scalable: false }, CtValue::Vector(vals))
                        if lanes > 1 && vals.len() == lanes as usize =>
                    {
                        let elem_ty = self.s.types.intern(Type::Int { bits, lanes: 1, signed, scalable: false });
                        let mut pending: Vec<CtValue> = vals.iter().rev().cloned().collect();
                        if let Some(first) = pending.pop() {
                            let cap = vals.len();
                            stack.push(WriteFrame::Vector { elem: elem_ty, pending, done: Vec::with_capacity(cap) });
                            cur_ty = elem_ty;
                            cur_v = first;
                            continue 'outer;
                        }
                        Value::Vector(Arc::new(Vec::new()))
                    }
                    (Type::Float { format, lanes, scalable: false }, CtValue::Vector(vals))
                        if lanes > 1 && vals.len() == lanes as usize =>
                    {
                        let elem_ty = self.s.types.intern(Type::Float { format, lanes: 1, scalable: false });
                        let mut pending: Vec<CtValue> = vals.iter().rev().cloned().collect();
                        if let Some(first) = pending.pop() {
                            let cap = vals.len();
                            stack.push(WriteFrame::Vector { elem: elem_ty, pending, done: Vec::with_capacity(cap) });
                            cur_ty = elem_ty;
                            cur_v = first;
                            continue 'outer;
                        }
                        Value::Vector(Arc::new(Vec::new()))
                    }
                    (Type::Mask { lanes, scalable: false }, CtValue::Vector(vals))
                        if lanes > 1 && vals.len() == lanes as usize =>
                    {
                        let elem_ty = self.s.types.intern(Type::Mask { lanes: 1, scalable: false });
                        let mut pending: Vec<CtValue> = vals.iter().rev().cloned().collect();
                        if let Some(first) = pending.pop() {
                            let cap = vals.len();
                            stack.push(WriteFrame::Vector { elem: elem_ty, pending, done: Vec::with_capacity(cap) });
                            cur_ty = elem_ty;
                            cur_v = first;
                            continue 'outer;
                        }
                        Value::Vector(Arc::new(Vec::new()))
                    }
                    (Type::Unit, _) => Value::Struct(Arc::new(Vec::new())),
                    (Type::Type, CtValue::Type(t)) => Value::Int(self.s.vm.type_value(*t) as i64),
                    (Type::Tuple { elems, .. }, CtValue::Tuple(vals)) if elems.len() == vals.len() => {
                        let mut pending: Vec<(TypeId, CtValue)> = elems
                            .iter()
                            .copied()
                            .zip(vals.iter().cloned())
                            .rev()
                            .collect();
                        if let Some((ft, fv)) = pending.pop() {
                            let cap = elems.len();
                            stack.push(WriteFrame::Struct { pending, done: Vec::with_capacity(cap) });
                            cur_ty = ft;
                            cur_v = fv;
                            continue 'outer;
                        }
                        Value::Struct(Arc::new(Vec::new()))
                    }
                    (Type::Array { elem, .. }, CtValue::Bytes(bs)) if is_byte(self.s, elem) => {
                        let items = bs.iter().map(|&b| Value::Int(i64::from(b))).collect();
                        Value::Struct(Arc::new(items))
                    }
                    (Type::Array { elem, .. }, CtValue::Array(items)) => {
                        let mut pending: Vec<CtValue> = items.iter().rev().cloned().collect();
                        if let Some(first) = pending.pop() {
                            let cap = items.len();
                            stack.push(WriteFrame::Array { elem, pending, done: Vec::with_capacity(cap) });
                            cur_ty = elem;
                            cur_v = first;
                            continue 'outer;
                        }
                        Value::Struct(Arc::new(Vec::new()))
                    }
                    (Type::Ptr { .. }, CtValue::Ptr(CtPtr::Null)) => Value::Int(0),
                    (Type::Ptr { .. }, CtValue::Ptr(CtPtr::Vm(at))) => Value::Int(*at as i64),
                    (Type::Ptr { .. }, CtValue::Ptr(CtPtr::Arena { arena, offset })) => {
                        let base = self.write_arena(arena)?;
                        Value::Int((base + *offset as usize) as i64)
                    }
                    (Type::Ptr { .. }, CtValue::Ptr(CtPtr::Value(inner))) if matches!(**inner, CtValue::Type(_)) => {
                        let CtValue::Type(of) = **inner else { return Err(cant("not a type's record")) };
                        match type_record(self.s, self.stages, of) {
                            Ok(record) => Value::Int(record as i64),
                            Err(_) => return Err(cant("its type's record isn't ready")),
                        }
                    }
                    (Type::MemRef { elem, .. }, _) => match v {
                        CtValue::Bytes(bs) if is_byte(self.s, elem) => self.write_bytes_memref(bs)?,
                        CtValue::Array(items) => {
                            let eir = self.ir_type(elem)?;
                            let (esize, ealign) = self.ir_layout(eir)?;
                            if items.is_empty() {
                                Self::make_memref_1d(ealign.max(1), 0)
                            } else {
                                let total = items
                                    .len()
                                    .checked_mul(esize)
                                    .ok_or_else(|| cant("memref byte size overflow"))?;
                                let base = self.alloc_aligned(total, ealign)?;
                                for (i, item) in items.iter().enumerate() {
                                    let ev = self.write(elem, item)?;
                                    // SAFETY: `base + i * esize` is within the aligned `total`-byte VM allocation.
                                    unsafe { self.vm_store(base + i * esize, eir, &ev)? };
                                }
                                Self::make_memref_1d(base, items.len())
                            }
                        }
                        _ => return Err(cant("expected memref bytes or array")),
                    },
                    (Type::Fn { thin: true, .. }, CtValue::VmFn { fn_ptr, .. }) => Value::Int(*fn_ptr as i64),
                    (Type::Fn { thin: false, .. }, CtValue::VmFn { fn_ptr, env_ptr }) => {
                        Value::Struct(Arc::new(vec![Value::Int(*fn_ptr as i64), Value::Int(*env_ptr as i64)]))
                    }
                    (Type::Fn { thin, .. }, CtValue::Function(fn_ent)) => {
                        let entry = self
                            .s
                            .vm
                            .loaded()
                            .fn_entries
                            .get(fn_ent)
                            .map(|e| e.clone())
                            .ok_or_else(|| cant("function argument not loaded in compile-time VM"))?;
                        if thin {
                            let fp = self
                                .vm
                                .fn_pointer(&entry.name)
                                .map_err(|e| cant(&format!("function pointer lookup failed: {e}")))?;
                            Value::Int(fp as i64)
                        } else {
                            let wrap_sym = self.ensure_fn_env_wrapper(&entry).map_err(|e| cant(&e))?;
                            let fp = self
                                .vm
                                .fn_pointer(&wrap_sym)
                                .map_err(|e| cant(&format!("closure wrapper pointer lookup failed: {e}")))?;
                            Value::Struct(Arc::new(vec![Value::Int(fp as i64), Value::Int(0)]))
                        }
                    }
                    (Type::SomeFn { owner, closure, .. }, CtValue::SomeFn { env, .. }) => {
                        let Some(caps) = self.s.closure_captures.get(&(owner, closure)) else {
                            return Err(cant("closure captures not yet known"));
                        };
                        let cap_tys: Vec<TypeId> = caps
                            .iter()
                            .filter(|c| c.by_val && !crate::lower::types::is_erased_zst(self.s, c.ty))
                            .map(|c| c.ty)
                            .collect();
                        if cap_tys.len() != env.len() {
                            return Err(cant("closure env field count mismatch"));
                        }
                        let mut pending: Vec<(TypeId, CtValue)> = cap_tys
                            .into_iter()
                            .zip(env.iter().cloned())
                            .rev()
                            .collect();
                        if let Some((et, ev)) = pending.pop() {
                            let cap = pending.len() + 1;
                            stack.push(WriteFrame::Struct { pending, done: Vec::with_capacity(cap) });
                            cur_ty = et;
                            cur_v = ev;
                            continue 'outer;
                        }
                        Value::Struct(Arc::new(Vec::new()))
                    }
                    (Type::Nominal { entity, args }, _) => {
                        if is_str_type(self.s, ty, entity)
                            && let CtValue::Bytes(bs) = v
                        {
                            let desc = self.write_bytes_memref(bs)?;
                            let ir = self.ir_type(ty)?;
                            match self.built.ctx.get_type(ir.base()) {
                                Some(Ir::Memref { .. }) => desc,
                                _ => Value::Struct(Arc::new(vec![desc])),
                            }
                        } else if Some(entity) == self.s.well_known.slice {
                            let elem = match args.first() {
                                Some(CtValue::Type(t)) => *t,
                                _ => return Err(cant("slice missing element type")),
                            };
                            let desc = match v {
                                CtValue::Bytes(bs) if is_byte(self.s, elem) => self.write_bytes_memref(bs)?,
                                CtValue::Array(items) => {
                                    let eir = self.ir_type(elem)?;
                                    let (esize, ealign) = self.ir_layout(eir)?;
                                    if items.is_empty() {
                                        Self::make_memref_1d(ealign.max(1), 0)
                                    } else if items.iter().any(|item| match item {
                                        CtValue::Param { .. } => true,
                                        CtValue::Type(t) => self.s.types.is_open(*t),
                                        _ => false,
                                    }) {
                                        // Symbolic slice elements (e.g. `[$D0]`): pass a null base pointer with the known
                                        // length so length-only ops (`Slice.len`, `Slice.isEmpty`) execute on the DIL VM,
                                        // while any element dereference traps cleanly and maps to `CallError::Generic`.
                                        self.has_symbolic_slice = true;
                                        Self::make_memref_1d(0, items.len())
                                    } else {
                                        let total = items
                                            .len()
                                            .checked_mul(esize)
                                            .ok_or_else(|| cant("slice byte size overflow"))?;
                                        let base = self.alloc_aligned(total, ealign)?;
                                        for (i, item) in items.iter().enumerate() {
                                            let ev = self.write(elem, item)?;
                                            // SAFETY: `base + i * esize` is within the aligned `total`-byte VM allocation.
                                            unsafe { self.vm_store(base + i * esize, eir, &ev)? };
                                        }
                                        Self::make_memref_1d(base, items.len())
                                    }
                                }
                                _ => return Err(cant("expected slice bytes or array")),
                            };
                            let ir = self.ir_type(ty)?;
                            match self.built.ctx.get_type(ir.base()) {
                                Some(Ir::Memref { .. }) => desc,
                                _ => Value::Struct(Arc::new(vec![desc])),
                            }
                        } else {
                            match (self.s.entities.get(entity).kind, self.s.entities.header(entity)) {
                                (EntityKind::Struct, Some(Header::Record(h))) => {
                                    let resolved_fields = self
                                        .s
                                        .resolve_record_fields_cached(self.stages, entity, &args, h)
                                        .unwrap_or(std::borrow::Cow::Borrowed(&h.fields));
                                    let fields: smallvec::SmallVec<[_; 4]> =
                                        resolved_fields.iter().filter(|f| !f.compile_time).collect();
                                    if h.repr.contains(&self.s.common.transparent) {
                                        let [only] = fields.as_slice() else {
                                            return Err(cant("transparent struct without exactly one field"));
                                        };
                                        let fty = crate::types::subst::subst(self.s, only.ty, entity, &args);
                                        let fv = match v {
                                            CtValue::Record(vals) => vals
                                                .iter()
                                                .find(|(n, _)| *n == only.name)
                                                .map(|(_, x)| x)
                                                .or_else(|| vals.first().map(|(_, x)| x))
                                                .ok_or_else(|| cant("missing transparent field"))?
                                                .clone(),
                                            other => other.clone(),
                                        };
                                        cur_ty = fty;
                                        cur_v = fv;
                                        continue 'outer;
                                    }
                                    // a packed struct of `bool`s given as its integer (`TypeInfo.flags`): one field a bit, in order
                                    if let CtValue::Int(bits) = v
                                        && h.repr.contains(&self.s.common.packed)
                                    {
                                        let flags = (0..fields.len()).map(|i| Value::Int(((*bits >> i) & 1) as i64));
                                        Value::Struct(Arc::new(flags.collect()))
                                    } else {
                                        let CtValue::Record(vals) = v else {
                                            return Err(cant("expected record value"));
                                        };
                                        let mut pending: Vec<(TypeId, CtValue)> = Vec::with_capacity(fields.len());
                                        for (idx, f) in fields.iter().enumerate().rev() {
                                            let fv = vals
                                                .iter()
                                                .find(|(n, _)| *n == f.name)
                                                .map(|(_, x)| x)
                                                .or_else(|| vals.get(idx).map(|(_, x)| x))
                                                .ok_or_else(|| cant("missing struct field"))?;
                                            let fty = crate::types::subst::subst(self.s, f.ty, entity, &args);
                                            pending.push((fty, fv.clone()));
                                        }
                                        if let Some((ft, fv)) = pending.pop() {
                                            let cap = fields.len();
                                            stack.push(WriteFrame::Struct { pending, done: Vec::with_capacity(cap) });
                                            cur_ty = ft;
                                            cur_v = fv;
                                            continue 'outer;
                                        }
                                        Value::Struct(Arc::new(Vec::new()))
                                    }
                                }
                                (EntityKind::Enum, Some(Header::Enum(h))) => {
                                    let (index, payload): (u32, &[CtValue]) = match v {
                                        CtValue::Variant { index, .. } => (*index, &[]),
                                        CtValue::VariantOf { index, payload, .. } => (*index, payload),
                                        CtValue::Member(name) => {
                                            let idx = h
                                                .variants
                                                .iter()
                                                .position(|var| var.name == *name)
                                                .ok_or_else(|| cant("unknown enum variant"))?;
                                            (idx as u32, &[])
                                        }
                                        _ => return Err(cant("expected enum variant")),
                                    };
                                    let tag = variant_tag(h, index).ok_or_else(|| cant("invalid variant index"))?;
                                    let el = self
                                        .enum_layout_cached(ty, entity, &args)
                                        .map_err(|_| cant("enum layout not ready"))?;
                                    match el.as_ref() {
                                        crate::types::layout::EnumLayout::Empty { .. } => Value::Struct(Arc::new(Vec::new())),
                                        crate::types::layout::EnumLayout::SingleVariant { payload_tys, .. } => {
                                            self.write_enum_payload(payload_tys, payload, &cant)?
                                        }
                                        crate::types::layout::EnumLayout::UnitTag { tag_bits, .. } => {
                                            int_to_vm(tag, *tag_bits, false).ok_or_else(|| cant("invalid tag width"))?
                                        }
                                        crate::types::layout::EnumLayout::Niche {
                                            ir,
                                            data_variant,
                                            payload_tys,
                                            niche,
                                            unit_niches,
                                            ..
                                        } => {
                                            if index == *data_variant {
                                                self.write_enum_payload(payload_tys, payload, &cant)?
                                            } else {
                                                let &(_, nv) = unit_niches
                                                    .iter()
                                                    .find(|&&(vi, _)| vi == index)
                                                    .ok_or_else(|| cant("missing niche value for unit variant"))?;
                                                let mut val = self.zero_value(*ir)?;
                                                vm_patch_niche_bits(&mut val, niche, nv)
                                                    .ok_or_else(|| cant("could not patch niche value"))?;
                                                val
                                            }
                                        }
                                        crate::types::layout::EnumLayout::SingleDataTagged {
                                            tag_bits,
                                            data_variant,
                                            payload_tys,
                                            ..
                                        } => {
                                            let tag_val =
                                                int_to_vm(tag, *tag_bits, false).ok_or_else(|| cant("invalid tag width"))?;
                                            if index == *data_variant {
                                                if payload.len() != payload_tys.len() {
                                                    return Err(cant("enum payload arity mismatch"));
                                                }
                                                let mut pending: Vec<(TypeId, CtValue)> = payload_tys
                                                    .iter()
                                                    .copied()
                                                    .zip(payload.iter().cloned())
                                                    .rev()
                                                    .collect();
                                                if let Some((pt, pv)) = pending.pop() {
                                                    let mut done = Vec::with_capacity(1 + payload_tys.len());
                                                    done.push(tag_val);
                                                    stack.push(WriteFrame::Struct { pending, done });
                                                    cur_ty = pt;
                                                    cur_v = pv;
                                                    continue 'outer;
                                                }
                                                Value::Struct(Arc::new(vec![tag_val]))
                                            } else {
                                                let mut parts = Vec::with_capacity(1 + payload_tys.len());
                                                parts.push(tag_val);
                                                for &pt in payload_tys {
                                                    let pir = self.ir_type(pt)?;
                                                    parts.push(self.zero_value(pir)?);
                                                }
                                                Value::Struct(Arc::new(parts))
                                            }
                                        }
                                        crate::types::layout::EnumLayout::Tagged { tag_bits, storage_ir, .. } => {
                                            let tag_val =
                                                int_to_vm(tag, *tag_bits, false).ok_or_else(|| cant("invalid tag width"))?;
                                            let var = h.variants.get(index as usize).ok_or_else(|| cant("invalid variant"))?;
                                            let storage_val = if var.payload.is_empty() {
                                                self.zero_value(*storage_ir)?
                                            } else {
                                                let payload_tys: smallvec::SmallVec<[TypeId; 3]> = var
                                                    .payload
                                                    .iter()
                                                    .map(|&p| crate::types::subst::subst(self.s, p, entity, &args))
                                                    .collect();
                                                self.pack_enum_payload(*storage_ir, &payload_tys, payload, &cant)?
                                            };
                                            Value::Struct(Arc::new(vec![tag_val, storage_val]))
                                        }
                                        crate::types::layout::EnumLayout::TaggedFlat { ir, tag_ir, tag_bits, variants } => {
                                            let (size, _) = self.ir_layout(*ir)?;
                                            let mut buf = vec![0u8; size.max(1)];
                                            let tag_val =
                                                int_to_vm(tag, *tag_bits, false).ok_or_else(|| cant("invalid tag width"))?;
                                            if let Some(Some(fv)) = variants.get(index as usize) {
                                                if payload.len() != fv.payload_tys.len() {
                                                    return Err(cant("flattened enum payload arity mismatch"));
                                                }
                                                let mut logical = Vec::with_capacity(fv.payload_tys.len());
                                                for (&pt, pv) in fv.payload_tys.iter().zip(payload.iter()) {
                                                    logical.push(self.write(pt, pv)?);
                                                }
                                                let mut phys = Vec::with_capacity(1 + fv.field_order.len());
                                                phys.push(tag_val);
                                                for &fi in &fv.field_order {
                                                    phys.push(logical[fi].clone());
                                                }
                                                let sv = Value::Struct(Arc::new(phys));
                                                // SAFETY: `buf` is a local writable buffer of at least `size` bytes.
                                                unsafe { self.vm_store(buf.as_mut_ptr() as usize, fv.struct_ir, &sv)? };
                                            } else {
                                                // SAFETY: `buf` is a local writable buffer of at least `size` bytes.
                                                unsafe { self.vm_store(buf.as_mut_ptr() as usize, *tag_ir, &tag_val)? };
                                            }
                                            // SAFETY: `buf` is a local readable buffer of at least `size` bytes.
                                            unsafe { self.vm_load(buf.as_ptr() as usize, *ir)? }
                                        }
                                    }
                                }
                                (EntityKind::Union, Some(Header::Record(_))) => {
                                    let CtValue::Union { bytes, .. } = v else {
                                        return Err(cant("expected union raw bytes"));
                                    };
                                    let ir = self.ir_type(ty)?;
                                    let (size, _) = self.ir_layout(ir)?;
                                    let mut buf = vec![0u8; size.max(1)];
                                    let copy_len = bytes.len().min(size);
                                    buf[..copy_len].copy_from_slice(&bytes[..copy_len]);
                                    // SAFETY: `buf` has at least `size` bytes matching `ir`.
                                    unsafe { self.vm_load(buf.as_ptr() as usize, ir)? }
                                }
                                _ => return Err(cant("unsupported nominal type")),
                            }
                        }
                    }
                    _ => return Err(cant("unsupported compile-time value")),
                }
            };

            let mut val = produced;
            loop {
                let Some(frame) = stack.last_mut() else {
                    return Ok(val);
                };
                match frame {
                    WriteFrame::Struct { pending, done } => {
                        done.push(val);
                        if let Some((nt, nv)) = pending.pop() {
                            cur_ty = nt;
                            cur_v = nv;
                            continue 'outer;
                        }
                        let Some(WriteFrame::Struct { done, .. }) = stack.pop() else { unreachable!() };
                        val = Value::Struct(Arc::new(done));
                    }
                    WriteFrame::Vector { elem, pending, done } => {
                        done.push(val);
                        if let Some(nv) = pending.pop() {
                            cur_ty = *elem;
                            cur_v = nv;
                            continue 'outer;
                        }
                        let Some(WriteFrame::Vector { done, .. }) = stack.pop() else { unreachable!() };
                        val = Value::Vector(Arc::new(done));
                    }
                    WriteFrame::Array { elem, pending, done } => {
                        done.push(val);
                        if let Some(nv) = pending.pop() {
                            cur_ty = *elem;
                            cur_v = nv;
                            continue 'outer;
                        }
                        let Some(WriteFrame::Array { done, .. }) = stack.pop() else { unreachable!() };
                        val = Value::Struct(Arc::new(done));
                    }
                }
            }
        }
    }

    fn write_enum_payload(
        &mut self,
        payload_tys: &[TypeId],
        payload: &[CtValue],
        cant: &impl Fn(&str) -> String,
    ) -> Result<Value, String> {
        if payload_tys.len() != payload.len() {
            return Err(cant("enum payload arity mismatch"));
        }
        if payload_tys.len() == 1 {
            self.write(payload_tys[0], &payload[0])
        } else {
            let mut out = Vec::with_capacity(payload_tys.len());
            for (&pt, pv) in payload_tys.iter().zip(payload.iter()) {
                out.push(self.write(pt, pv)?);
            }
            Ok(Value::Struct(Arc::new(out)))
        }
    }

    fn pack_enum_payload(
        &mut self,
        storage_ir: IrType,
        payload_tys: &[TypeId],
        payload: &[CtValue],
        cant: &impl Fn(&str) -> String,
    ) -> Result<Value, String> {
        let pv = self.write_enum_payload(payload_tys, payload, cant)?;
        let payload_ir = match payload_tys {
            [one] => self.ir_type(*one)?,
            many => {
                let tuple = self.s.types.intern(Type::Tuple {
                    elems: many.iter().copied().collect(),
                    names: Box::new([]),
                });
                self.ir_type(tuple)?
            }
        };
        let (storage_size, _) = self.ir_layout(storage_ir)?;
        let (payload_size, _) = self.ir_layout(payload_ir)?;
        let mut buf = vec![0u8; storage_size.max(payload_size).max(1)];
        // SAFETY: `buf` is a valid local buffer of `>= max(storage_size, payload_size)` bytes.
        unsafe {
            self.vm_store(buf.as_mut_ptr() as usize, payload_ir, &pv)?;
            self.vm_load(buf.as_ptr() as usize, storage_ir)
        }
    }
}

fn variant_tag(h: &crate::types::header::EnumHeader, index: u32) -> Option<i128> {
    h.variants.get(index as usize).map(|v| v.tag)
}

fn int_to_vm(i: i128, bits: u32, signed: bool) -> Option<Value> {
    if bits == 0 {
        return None;
    }
    if bits <= 64 {
        let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
        Some(Value::Int(((i as u64) & mask) as i64))
    } else if bits <= 128 {
        let u = i as u128;
        let raw = RawValue { lo: u as u64, hi: (u >> 64) as u64 };
        // SAFETY: `bits <= 128` reads only `raw.lo` and `raw.hi`.
        Some(unsafe { from_raw(FfiKind::Int { bits, signed }, raw) })
    } else {
        let n_words = (bits as usize).div_ceil(64);
        let fill = if signed && i < 0 { u64::MAX } else { 0 };
        let u = i as u128;
        let mut words = vec![fill; n_words];
        words[0] = u as u64;
        if n_words > 1 {
            words[1] = (u >> 64) as u64;
        }
        let raw = RawValue { lo: words.as_ptr() as u64, hi: 0 };
        // SAFETY: `words` stays alive for `from_raw`.
        Some(unsafe { from_raw(FfiKind::Int { bits, signed }, raw) })
    }
}

/// Patches the unsigned bit pattern `nv` at `niche.path` inside a zero-initialized VM [`Value`].
fn vm_patch_niche_bits(mut v: &mut Value, niche: &crate::types::layout::Niche, nv: u128) -> Option<()> {
    for step in &niche.path {
        match step {
            crate::types::layout::NicheStep::Field { index, .. } => {
                let Value::Struct(fields) = v else { return None };
                v = Arc::make_mut(fields).get_mut(*index)?;
            }
            crate::types::layout::NicheStep::ArrayElem0 => {
                let Value::Struct(items) = v else { return None };
                v = Arc::make_mut(items).first_mut()?;
            }
            crate::types::layout::NicheStep::FlatTag { .. } => {
                match v {
                    Value::Int(_) => {}
                    Value::Struct(items) => {
                        let bytes = nv.to_le_bytes();
                        let nbytes = (niche.storage_bits as usize).div_ceil(8);
                        let slice = Arc::make_mut(items);
                        if slice.len() < nbytes {
                            return None;
                        }
                        for i in 0..nbytes {
                            slice[i] = Value::Int(i64::from(bytes[i]));
                        }
                        return Some(());
                    }
                    _ => return None,
                }
            }
        }
    }
    if niche.is_memref {
        let Value::Struct(fields) = v else { return None };
        let fields = Arc::make_mut(fields);
        if fields.len() >= 2 {
            fields[0] = Value::Int(nv as i64);
            fields[1] = Value::Int(nv as i64);
            return Some(());
        }
        return None;
    }
    *v = int_to_vm(nv as i128, niche.storage_bits, false)?;
    Some(())
}
