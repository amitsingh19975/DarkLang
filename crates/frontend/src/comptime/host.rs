//! Compile-time DIL VM host intrinsics for `type` values and compiler type builders/queries.
//!
//! In comptime VM mode (`Lowerer::reuse == true`), `Type::Type` lowers to `i64` holding `TypeId::value() as i64`.
//! Compiler type operations (`builtin.integer.*`, `builtin.float.*`, `builtin.mask.*`, `builtin.index.make`,
//! `builtin.array.make`, `builtin.ptr.make`, `builtin.memref.make`, `builtin.never.make`) lower to direct
//! zero-FFI `func.call @__ct_*` calls into the Rust host closures registered here.
//!
//! Host closures access the active `(&Session, &Stages)` via a thread-local scoped guard ([`HostCxGuard`])
//! installed around each synchronous `vm.call(...)`, making concurrent execution from parallel worker threads
//! completely lock-free and safe without creating `Arc` cycles between `Session` and `Vm`.

use std::cell::{Cell, RefCell};
use std::sync::Arc;

use dark_lang_common::lexer::token_buffer::TokenIndex;
use dark_lang_dil::vm::{FastHostFn, Value, Vm};

use crate::comptime::diag::EmittedDiag;
use crate::comptime::value::{CtDiagLevel, CtTokenSpan, CtValue};
use crate::ids::{EntityId, FileId, TypeId};
use crate::session::Session;
use crate::types::layout::{SizeStop, Sizer};
use crate::types::ty::{FloatFormat, Type};
use crate::units::{Key, Stages};

/// Sentinel error string returned by a host function when it needs an unreached scheduler `Key`.
pub(crate) const WAIT_SENTINEL: &str = "__ct_host_wait__";

struct HostPtrs {
    s: *const Session,
    stages: *const Stages,
    call_file: FileId,
    call_at: TokenIndex,
}

thread_local! {
    static CONTEXT: Cell<i64> = const { Cell::new(0) };
    static HOST_CX: RefCell<Option<HostPtrs>> = const { RefCell::new(None) };
    static WAIT_KEY: Cell<Option<Key>> = const { Cell::new(None) };
    static EMITTED_DIAGS: RefCell<Vec<EmittedDiag>> = const { RefCell::new(Vec::new()) };
    static TEMP_ALLOCS: RefCell<Vec<*mut std::ffi::c_void>> = const { RefCell::new(Vec::new()) };
}

/// RAII guard installing `(&Session, &Stages)` and call-site metadata for the duration of a synchronous `vm.call(...)`.
pub(crate) struct HostCxGuard {
    prev: Option<HostPtrs>,
    prev_allocs: Vec<*mut std::ffi::c_void>,
    prev_diags: Vec<EmittedDiag>,
    /// The current context before the call: one that traps does not put it back itself.
    prev_context: i64,
}

impl HostCxGuard {
    pub(crate) fn enter(s: &Session, stages: &Stages, call_file: FileId, call_at: TokenIndex) -> Self {
        WAIT_KEY.with(|w| w.set(None));
        let prev = HOST_CX.with(|cell| {
            cell.borrow_mut().replace(HostPtrs {
                s: s as *const Session,
                stages: stages as *const Stages,
                call_file,
                call_at,
            })
        });
        let prev_allocs = TEMP_ALLOCS.with(|a| std::mem::take(&mut *a.borrow_mut()));
        let prev_diags = EMITTED_DIAGS.with(|d| std::mem::take(&mut *d.borrow_mut()));
        HostCxGuard { prev, prev_allocs, prev_diags, prev_context: CONTEXT.with(Cell::get) }
    }
}

impl Drop for HostCxGuard {
    fn drop(&mut self) {
        CONTEXT.with(|c| c.set(self.prev_context));
        let allocs = TEMP_ALLOCS.with(|a| std::mem::replace(&mut *a.borrow_mut(), std::mem::take(&mut self.prev_allocs)));
        if !allocs.is_empty() {
            HOST_CX.with(|cell| {
                if let Some(ptrs) = cell.borrow().as_ref() {
                    // SAFETY: `HostCxGuard` is still inside the live `Session` scope.
                    let s = unsafe { &*ptrs.s };
                    if let Some(vm) = s.vm.made() {
                        let heap = vm.heap();
                        for p in allocs {
                            // SAFETY: every pointer in `allocs` came from `vm.heap()` via `Writer::transfer_allocs_to_host`.
                            unsafe { heap.free(p) };
                        }
                    }
                }
            });
        }
        EMITTED_DIAGS.with(|d| *d.borrow_mut() = std::mem::take(&mut self.prev_diags));
        HOST_CX.with(|cell| {
            *cell.borrow_mut() = self.prev.take();
        });
    }
}

/// Takes any scheduler `Key` recorded by a host function that returned [`WAIT_SENTINEL`].
pub(crate) fn take_wait_key() -> Option<Key> {
    WAIT_KEY.with(|w| w.take())
}

/// Drains all compile-time [`EmittedDiag`]s recorded by `Diag.emit` / `Meta.report` during the active VM call.
pub(crate) fn take_emitted_diags() -> Vec<EmittedDiag> {
    EMITTED_DIAGS.with(|d| std::mem::take(&mut *d.borrow_mut()))
}

/// Registers VM heap allocations owned by host callback return values (freed when [`HostCxGuard`] drops).
pub(crate) fn register_temp_allocs(iter: impl IntoIterator<Item = *mut std::ffi::c_void>) {
    TEMP_ALLOCS.with(|a| a.borrow_mut().extend(iter));
}

fn with_cx_site<R>(f: impl FnOnce(&Session, &Stages, FileId, TokenIndex) -> Result<R, String>) -> Result<R, String> {
    // the borrow ends before `f` runs: a query may itself run code on the VM (checking a trait can evaluate a `where`),
    // which installs its own context for the nested call
    let ptrs = HOST_CX.with(|cell| cell.borrow().as_ref().map(|p| (p.s, p.stages, p.call_file, p.call_at)));
    let Some((s, stages, call_file, call_at)) = ptrs else {
        return Err("compile-time VM host intrinsic called outside active session".to_owned());
    };
    // SAFETY: `HostCxGuard` is stack-scoped inside `call_loaded_fn` while `&Session` and `&Stages` are live.
    let s = unsafe { &*s };
    let stages = unsafe { &*stages };
    f(s, stages, call_file, call_at)
}

fn with_cx<R>(f: impl FnOnce(&Session, &Stages) -> Result<R, String>) -> Result<R, String> {
    with_cx_site(|s, stages, _, _| f(s, stages))
}

#[inline]
fn arg_type(args: &[Value], idx: usize) -> Result<TypeId, String> {
    match args.get(idx) {
        Some(Value::Int(raw)) => with_cx(|s, _| s.vm.type_at(*raw as usize)),
        _ => Err(format!("expected a `type` at arg {idx}")),
    }
}

#[inline]
fn arg_int(args: &[Value], idx: usize) -> Result<i64, String> {
    match args.get(idx) {
        Some(Value::Int(v)) => Ok(*v),
        _ => Err(format!("expected integer at arg {idx}")),
    }
}

#[inline]
fn arg_bool(args: &[Value], idx: usize) -> Result<bool, String> {
    match args.get(idx) {
        Some(Value::Int(v)) => Ok(*v != 0),
        _ => Err(format!("expected bool at arg {idx}")),
    }
}

#[inline]
fn type_val(s: &Session, ty: TypeId) -> Value {
    Value::Int(s.vm.type_value(ty) as i64)
}

fn enum_variant_word(s: &Session, enum_entity: crate::ids::EntityId, tag: i128) -> Option<&str> {
    let crate::types::header::Header::Enum(h) = s.entities.header(enum_entity)? else {
        return None;
    };
    let v = h.variants.iter().find(|v| v.tag == tag)?;
    Some(match &v.binding {
        Some(b) => b.rsplit('.').next().unwrap_or(b),
        None => s.stores.identifiers().get(v.name),
    })
}

#[inline]
fn fast_cx(bail: *mut u8, f: impl FnOnce(&Session, &Stages) -> Option<i64>) -> i64 {
    let ptrs = HOST_CX.with(|cell| cell.borrow().as_ref().map(|p| (p.s, p.stages)));
    let Some((s, stages)) = ptrs else {
        unsafe { *bail = 1 };
        return 0;
    };
    // SAFETY: `HostCxGuard` is stack-scoped inside `call_loaded_fn` while `&Session` and `&Stages` are live.
    let s = unsafe { &*s };
    let stages = unsafe { &*stages };
    match f(s, stages) {
        Some(v) => v,
        None => {
            unsafe { *bail = 1 };
            0
        }
    }
}

extern "C" fn fast_ct_context_get(_bail: *mut u8) -> i64 {
    CONTEXT.with(Cell::get)
}

extern "C" fn fast_ct_context_or(own: i64, _bail: *mut u8) -> i64 {
    match CONTEXT.with(Cell::get) {
        0 => own,
        current => current,
    }
}

extern "C" fn fast_ct_context_set(address: i64, _bail: *mut u8) -> i64 {
    CONTEXT.with(|c| c.set(address));
    0
}

extern "C" fn fast_ct_int_is(raw: i64, bail: *mut u8) -> i64 {
    fast_cx(bail, |s, _| {
        let ty = s.vm.type_at(raw as usize).ok()?;
        Some(i64::from(matches!(s.types.get(ty), Type::Int { .. } | Type::Index { .. } | Type::Within { .. })))
    })
}

extern "C" fn fast_ct_int_base(raw: i64, bail: *mut u8) -> i64 {
    fast_cx(bail, |s, _| {
        let ty = s.vm.type_at(raw as usize).ok()?;
        match s.types.get(ty) {
            Type::Int { .. } | Type::Index { .. } => Some(s.vm.type_value(ty) as i64),
            Type::Within { base, .. } => Some(s.vm.type_value(*base) as i64),
            _ => None,
        }
    })
}

extern "C" fn fast_ct_type_info_field(raw: i64, tag: i64, bail: *mut u8) -> i64 {
    fast_cx(bail, |s, stages| {
        let ty = s.vm.type_at(raw as usize).ok()?;
        crate::types::layout::eval_type_info_field(s, stages, ty, tag).ok().map(|v| v as i64)
    })
}

extern "C" fn fast_ct_int_within(base_raw: i64, lo: i64, hi: i64, bail: *mut u8) -> i64 {
    fast_cx(bail, |s, _| {
        let base = s.vm.type_at(base_raw as usize).ok()?;
        let ty = crate::types::ty::make_within(s, base, i128::from(lo), i128::from(hi), false).ok()?;
        Some(s.vm.type_value(ty) as i64)
    })
}

extern "C" fn fast_ct_float_is(raw: i64, bail: *mut u8) -> i64 {
    fast_cx(bail, |s, _| {
        let ty = s.vm.type_at(raw as usize).ok()?;
        Some(i64::from(matches!(s.types.get(ty), Type::Float { .. })))
    })
}

extern "C" fn fast_ct_mask_is(raw: i64, bail: *mut u8) -> i64 {
    fast_cx(bail, |s, _| {
        let ty = s.vm.type_at(raw as usize).ok()?;
        Some(i64::from(matches!(s.types.get(ty), Type::Mask { .. })))
    })
}

extern "C" fn fast_ct_array_make(elem_raw: i64, len: i64, bail: *mut u8) -> i64 {
    fast_cx(bail, |s, _| {
        if len < 0 {
            return None;
        }
        let elem = s.vm.type_at(elem_raw as usize).ok()?;
        if crate::types::layout::type_contains_scalable(s, elem) {
            return None;
        }
        let ty = s.types.intern(Type::Array { elem, len: CtValue::Int(i128::from(len)) });
        Some(s.vm.type_value(ty) as i64)
    })
}

extern "C" fn fast_ct_ptr_make(pointee_raw: i64, bail: *mut u8) -> i64 {
    fast_cx(bail, |s, _| {
        let pointee = s.vm.type_at(pointee_raw as usize).ok()?;
        let ty = s.types.intern(Type::Ptr { pointee });
        Some(s.vm.type_value(ty) as i64)
    })
}

extern "C" fn fast_ct_memref_make(elem_raw: i64, bail: *mut u8) -> i64 {
    fast_cx(bail, |s, _| {
        let elem = s.vm.type_at(elem_raw as usize).ok()?;
        if crate::types::layout::type_contains_scalable(s, elem) {
            return None;
        }
        let ty = s.types.intern(Type::MemRef { elem, dims: None });
        Some(s.vm.type_value(ty) as i64)
    })
}

extern "C" fn fast_ct_never_make(bail: *mut u8) -> i64 {
    fast_cx(bail, |s, _| Some(s.vm.type_value(s.types.never()) as i64))
}

extern "C" fn fast_ct_type_size_of(raw: i64, bail: *mut u8) -> i64 {
    fast_cx(bail, |s, stages| {
        let ty = s.vm.type_at(raw as usize).ok()?;
        Sizer::eager(s, stages).type_layout(ty).ok().map(|l| l.size as i64)
    })
}

extern "C" fn fast_ct_type_align_of(raw: i64, bail: *mut u8) -> i64 {
    fast_cx(bail, |s, stages| {
        let ty = s.vm.type_at(raw as usize).ok()?;
        Sizer::eager(s, stages).type_layout(ty).ok().map(|l| l.align as i64)
    })
}

extern "C" fn fast_ct_span_line(h: i64, bail: *mut u8) -> i64 {
    fast_cx(bail, |s, _| {
        let v = s.vm.handles().get(h)?;
        match &v {
            CtValue::Span { file, start, .. } | CtValue::Loc { file, start, .. } => {
                Some(s.sources.lexed(*file).get_line_number_from_token_index(*start) as i64 + 1)
            }
            CtValue::ByteSpan { line, .. } => Some(i64::from(*line)),
            _ => None,
        }
    })
}

extern "C" fn fast_ct_span_col(h: i64, bail: *mut u8) -> i64 {
    fast_cx(bail, |s, _| {
        let v = s.vm.handles().get(h)?;
        match &v {
            CtValue::Span { file, start, .. } | CtValue::Loc { file, start, .. } => {
                Some(s.sources.lexed(*file).get_column_number(*start) as i64)
            }
            CtValue::ByteSpan { col, .. } => Some(i64::from(*col)),
            _ => None,
        }
    })
}

/// Registers all compile-time `type` host intrinsics on `vm` (called once on `CompileVm` initialization).
pub(crate) fn register_host_fns(vm: &Vm) {
    // the current context of compile-time code, the address of one (see the `thread-context` pass)
    let _ = vm.add_fast_host_function(
        "__ct_context_get",
        FastHostFn::Arity0(fast_ct_context_get),
        |_| Ok(Value::Int(CONTEXT.with(Cell::get))),
    );
    let _ = vm.add_fast_host_function("__ct_context_or", FastHostFn::Arity1(fast_ct_context_or), |args| match args {
        [Value::Int(own)] => Ok(Value::Int(fast_ct_context_or(*own, std::ptr::null_mut()))),
        _ => Err("a context is given by its address".to_owned()),
    });
    let _ = vm.add_fast_host_function(
        "__ct_context_set",
        FastHostFn::Arity1(fast_ct_context_set),
        |args| match args {
            [Value::Int(address)] => {
                CONTEXT.with(|c| c.set(*address));
                Ok(Value::Int(0))
            }
            _ => Err("a context is set by its address".to_owned()),
        },
    );

    let _ = vm.add_fast_host_function("__ct_int_is", FastHostFn::Arity1(fast_ct_int_is), |args| {
        with_cx(|s, _| {
            let ty = arg_type(args, 0)?;
            let is = matches!(s.types.get(ty), Type::Int { .. } | Type::Index { .. } | Type::Within { .. });
            Ok(Value::Int(i64::from(is)))
        })
    });

    let _ = vm.add_fast_host_function("__ct_int_base", FastHostFn::Arity1(fast_ct_int_base), |args| {
        with_cx(|s, _| {
            let ty = arg_type(args, 0)?;
            match s.types.get(ty) {
                Type::Int { .. } | Type::Index { .. } => Ok(type_val(s, ty)),
                Type::Within { base, .. } => Ok(type_val(s, *base)),
                _ => Err("integer.base expects an integer type".to_owned()),
            }
        })
    });

    let _ = vm.add_fast_host_function("__ct_type_info_field", FastHostFn::Arity2(fast_ct_type_info_field), |args| {
        with_cx(|s, stages| {
            let ty = arg_type(args, 0)?;
            let tag = arg_int(args, 1)?;
            match crate::types::layout::eval_type_info_field(s, stages, ty, tag) {
                Ok(v) => Ok(Value::Int(v as i64)),
                Err(SizeStop::Wait(key)) => {
                    WAIT_KEY.with(|w| w.set(Some(key)));
                    Err(WAIT_SENTINEL.to_owned())
                }
                Err(SizeStop::Unsized(crate::types::layout::Unsized::Scalable, _)) => Err(
                    "compile-time size/align of a scalable SIMD type (use `V.byteSize()` at runtime or `Simd(T, .fixed(N))`)"
                        .to_owned(),
                ),
                Err(_) => Err("layout of an unsized type".to_owned()),
            }
        })
    });

    let _ = vm.add_host_function("__ct_type_info_name", |args| {
        with_cx(|s, stages| {
            let ty = arg_type(args, 0)?;
            let display = crate::types::display::name(s, ty);
            let str_ty = s
                .well_known
                .default_string
                .and_then(|e| s.entities.header(e))
                .and_then(|h| match h {
                    crate::types::header::Header::Constant(CtValue::Type(t)) => Some(*t),
                    _ => None,
                })
                .ok_or("missing default str type")?;
            super::run::write_value_for_host(s, stages, str_ty, &CtValue::Bytes(Arc::from(display.as_bytes())))
        })
    });

    let _ = vm.add_host_function("__ct_int_make", |args| {
        with_cx(|s, _| {
            let bits = arg_int(args, 0)?;
            let lanes = arg_int(args, 1)?;
            let sign_raw = arg_int(args, 2)?;
            let (scalable, sign_enum) = match args.len() {
                3 => (false, -1i64),
                4 => (arg_bool(args, 3)?, -1i64),
                _ => (arg_bool(args, 3)?, arg_int(args, 4)?),
            };
            let signed = if sign_enum >= 0 {
                match enum_variant_word(s, crate::ids::EntityId::new(sign_enum as i32), i128::from(sign_raw)) {
                    Some("signed") => true,
                    Some("unsigned") => false,
                    _ => return Err(format!("invalid integer sign variant tag {sign_raw}")),
                }
            } else {
                sign_raw != 0
            };
            let (Ok(bits @ 1..), Ok(lanes @ 1..)) = (u16::try_from(bits), u32::try_from(lanes)) else {
                return Err("integer.make requires at least 1 bit and 1 lane".to_owned());
            };
            let ty = s.types.intern(Type::Int { bits, lanes, signed, scalable });
            Ok(type_val(s, ty))
        })
    });

    let _ = vm.add_fast_host_function("__ct_int_within", FastHostFn::Arity3(fast_ct_int_within), |args| {
        with_cx(|s, _| {
            let base = arg_type(args, 0)?;
            let lo = i128::from(arg_int(args, 1)?);
            let hi = i128::from(arg_int(args, 2)?);
            let ty = crate::types::ty::make_within(s, base, lo, hi, false).map_err(|e| e.to_string())?;
            Ok(type_val(s, ty))
        })
    });

    let _ = vm.add_fast_host_function("__ct_float_is", FastHostFn::Arity1(fast_ct_float_is), |args| {
        with_cx(|s, _| {
            let ty = arg_type(args, 0)?;
            Ok(Value::Int(i64::from(matches!(s.types.get(ty), Type::Float { .. }))))
        })
    });

    let _ = vm.add_host_function("__ct_float_make", |args| {
        with_cx(|s, _| {
            let fmt_tag = arg_int(args, 0)?;
            let lanes = arg_int(args, 1)?;
            let (scalable, fmt_enum) = match args.len() {
                2 => (false, -1i64),
                3 => (arg_bool(args, 2)?, -1i64),
                _ => (arg_bool(args, 2)?, arg_int(args, 3)?),
            };
            let format = if fmt_enum >= 0 {
                match enum_variant_word(s, crate::ids::EntityId::new(fmt_enum as i32), i128::from(fmt_tag)) {
                    Some("f16") => FloatFormat::F16,
                    Some("bf16") => FloatFormat::BF16,
                    Some("f32") => FloatFormat::F32,
                    Some("f64") => FloatFormat::F64,
                    Some("f128") => FloatFormat::F128,
                    _ => return Err(format!("invalid FloatFormat variant tag {fmt_tag}")),
                }
            } else {
                match fmt_tag {
                    0 => FloatFormat::F16,
                    1 => FloatFormat::BF16,
                    2 => FloatFormat::F32,
                    3 => FloatFormat::F64,
                    4 => FloatFormat::F128,
                    _ => return Err(format!("invalid FloatFormat tag {fmt_tag}")),
                }
            };
            let Ok(lanes @ 1..) = u32::try_from(lanes) else {
                return Err("float.make requires at least 1 lane".to_owned());
            };
            let ty = s.types.intern(Type::Float { format, lanes, scalable });
            Ok(type_val(s, ty))
        })
    });

    let _ = vm.add_fast_host_function("__ct_mask_is", FastHostFn::Arity1(fast_ct_mask_is), |args| {
        with_cx(|s, _| {
            let ty = arg_type(args, 0)?;
            Ok(Value::Int(i64::from(matches!(s.types.get(ty), Type::Mask { .. }))))
        })
    });

    let _ = vm.add_host_function("__ct_mask_make", |args| {
        with_cx(|s, _| {
            let lanes = arg_int(args, 0)?;
            let scalable = if args.len() >= 2 { arg_bool(args, 1)? } else { false };
            let Ok(lanes @ 1..) = u32::try_from(lanes) else {
                return Err("mask.make requires at least 1 lane".to_owned());
            };
            let ty = s.types.intern(Type::Mask { lanes, scalable });
            Ok(type_val(s, ty))
        })
    });

    let _ = vm.add_host_function("__ct_index_make", |args| {
        with_cx(|s, _| {
            let sign_raw = arg_int(args, 0)?;
            let sign_enum = if args.len() >= 2 { arg_int(args, 1)? } else { -1 };
            let signed = if sign_enum >= 0 {
                match enum_variant_word(s, crate::ids::EntityId::new(sign_enum as i32), i128::from(sign_raw)) {
                    Some("signed") => true,
                    Some("unsigned") => false,
                    _ => return Err(format!("invalid index sign variant tag {sign_raw}")),
                }
            } else {
                sign_raw != 0
            };
            let ty = s.types.intern(Type::Index { signed });
            Ok(type_val(s, ty))
        })
    });

    let _ = vm.add_fast_host_function("__ct_array_make", FastHostFn::Arity2(fast_ct_array_make), |args| {
        with_cx(|s, _| {
            let elem = arg_type(args, 0)?;
            let len = arg_int(args, 1)?;
            if len < 0 {
                return Err("array.make requires a non-negative length".to_owned());
            }
            if crate::types::layout::type_contains_scalable(s, elem) {
                return Err("scalable SIMD vectors cannot be stored in an array".to_owned());
            }
            let ty = s.types.intern(Type::Array { elem, len: CtValue::Int(i128::from(len)) });
            Ok(type_val(s, ty))
        })
    });

    let _ = vm.add_fast_host_function("__ct_ptr_make", FastHostFn::Arity1(fast_ct_ptr_make), |args| {
        with_cx(|s, _| {
            let pointee = arg_type(args, 0)?;
            let ty = s.types.intern(Type::Ptr { pointee });
            Ok(type_val(s, ty))
        })
    });

    let _ = vm.add_fast_host_function("__ct_memref_make", FastHostFn::Arity1(fast_ct_memref_make), |args| {
        with_cx(|s, _| {
            let elem = arg_type(args, 0)?;
            if crate::types::layout::type_contains_scalable(s, elem) {
                return Err("scalable SIMD vectors cannot be stored in a Slice".to_owned());
            }
            let ty = s.types.intern(Type::MemRef { elem, dims: None });
            Ok(type_val(s, ty))
        })
    });

    let _ = vm.add_fast_host_function("__ct_never_make", FastHostFn::Arity0(fast_ct_never_make), |_args| {
        with_cx(|s, _| Ok(type_val(s, s.types.never())))
    });

    let _ = vm.add_fast_host_function("__ct_type_size_of", FastHostFn::Arity1(fast_ct_type_size_of), |args| {
        with_cx(|s, stages| {
            let ty = arg_type(args, 0)?;
            match Sizer::eager(s, stages).type_layout(ty) {
                Ok(l) => Ok(Value::Int(l.size as i64)),
                Err(SizeStop::Wait(k)) => {
                    WAIT_KEY.with(|w| w.set(Some(k)));
                    Err(WAIT_SENTINEL.to_owned())
                }
                Err(_) => Err(format!("`{}` has no compile-time size", crate::types::display::name(s, ty))),
            }
        })
    });

    let _ = vm.add_fast_host_function("__ct_type_align_of", FastHostFn::Arity1(fast_ct_type_align_of), |args| {
        with_cx(|s, stages| {
            let ty = arg_type(args, 0)?;
            match Sizer::eager(s, stages).type_layout(ty) {
                Ok(l) => Ok(Value::Int(l.align as i64)),
                Err(SizeStop::Wait(k)) => {
                    WAIT_KEY.with(|w| w.set(Some(k)));
                    Err(WAIT_SENTINEL.to_owned())
                }
                Err(_) => Err(format!("`{}` has no compile-time alignment", crate::types::display::name(s, ty))),
            }
        })
    });

    let _ = vm.add_host_function("__ct_span_file", |args| {
        with_cx(|s, stages| {
            let Some(Value::Int(h)) = args.first() else {
                return Err("__ct_span_file: expected Span handle".into());
            };
            let v = s.vm.handles().get(*h).ok_or("invalid Span handle")?;
            let path = match &v {
                CtValue::Span { file, .. } | CtValue::Loc { file, .. } => s.sources.get(*file).text.id(),
                CtValue::ByteSpan { file, .. } => file.map(|f| s.sources.get(f).text.id()).unwrap_or(""),
                _ => return Err("__ct_span_file: handle is not a Span".into()),
            };
            let str_ty = s
                .well_known
                .default_string
                .and_then(|e| s.entities.header(e))
                .and_then(|h| match h {
                    crate::types::header::Header::Constant(CtValue::Type(t)) => Some(*t),
                    _ => None,
                })
                .ok_or("missing default str type")?;
            super::run::write_value_for_host(s, stages, str_ty, &CtValue::Bytes(Arc::from(path.as_bytes())))
        })
    });

    let _ = vm.add_fast_host_function("__ct_span_line", FastHostFn::Arity1(fast_ct_span_line), |args| {
        with_cx(|s, _| {
            let Some(Value::Int(h)) = args.first() else {
                return Err("__ct_span_line: expected Span handle".into());
            };
            let v = s.vm.handles().get(*h).ok_or("invalid Span handle")?;
            let line = match &v {
                CtValue::Span { file, start, .. } | CtValue::Loc { file, start, .. } => {
                    s.sources.lexed(*file).get_line_number_from_token_index(*start) as i64 + 1
                }
                CtValue::ByteSpan { line, .. } => i64::from(*line),
                _ => return Err("__ct_span_line: handle is not a Span".into()),
            };
            Ok(Value::Int(line))
        })
    });

    let _ = vm.add_fast_host_function("__ct_span_col", FastHostFn::Arity1(fast_ct_span_col), |args| {
        with_cx(|s, _| {
            let Some(Value::Int(h)) = args.first() else {
                return Err("__ct_span_col: expected Span handle".into());
            };
            let v = s.vm.handles().get(*h).ok_or("invalid Span handle")?;
            let col = match &v {
                CtValue::Span { file, start, .. } | CtValue::Loc { file, start, .. } => {
                    s.sources.lexed(*file).get_column_number(*start) as i64
                }
                CtValue::ByteSpan { col, .. } => i64::from(*col),
                _ => return Err("__ct_span_col: handle is not a Span".into()),
            };
            Ok(Value::Int(col))
        })
    });
}

/// Lazily registers a zero-FFI host closure constructing a `#code { ... }` quote (`CtCode::Empty` or `CtCode::Quote`)
/// from lowered splice arguments, returning its non-zero `i64` handle in `CompileVm::handles()`.
pub(crate) fn ensure_quote_host_registered(
    s: &Session,
    sym: &str,
    file: FileId,
    body: crate::syntax::NodeId,
    splice_specs: Box<[(crate::syntax::NodeId, TypeId, bool)]>,
) {
    let vm = s.vm.vm();
    if vm.has_function(sym) {
        return;
    }
    let _ = vm.add_host_function(sym, move |vm_args| {
        with_cx(|s, stages| {
            let tree = s.sources.tree(file);
            if tree.kind(body) != crate::syntax::NodeKind::Block || tree.nodes(body).next().is_none() {
                return Ok(Value::Int(s.vm.handles().empty_code()));
            }
            let vm = s.vm.vm();
            let built = s.vm.host_built();
            let mut splices: Vec<(crate::syntax::NodeId, CtValue, Option<TypeId>)> =
                Vec::with_capacity(splice_specs.len());
            for (&(ins_node, ty, by_ptr), v) in splice_specs.iter().zip(vm_args.iter()) {
                let ct = if by_ptr {
                    super::run::read_value_at_ptr_comptime(s, stages, vm, built, ty, v)?
                } else {
                    super::run::read_value_comptime(s, stages, vm, built, ty, v)?
                };
                splices.push((ins_node, ct, Some(ty)));
            }
            let code = super::value::CtCode::Quote {
                file,
                body,
                splices: splices.into_boxed_slice(),
            };
            let h = s.vm.handles().intern(CtValue::Code(Box::new(code)));
            Ok(Value::Int(h))
        })
    });
}

/// Lazily registers a zero-FFI host closure constructing a `#tokens { ... #insert(e) ... }`
/// [`CtTokenStream`] at compile time on the DIL VM using pre-compiled static chunks and zero-clone
/// handle borrowing for `TokenStream`, `Token`, `Code`, and `type` splices.
pub(crate) fn ensure_token_quote_host_registered(
    s: &Session,
    sym: &str,
    file: FileId,
    quote_node: crate::syntax::NodeId,
    splice_specs: Box<[(TypeId, bool)]>,
) {
    let vm = s.vm.vm();
    if vm.has_function(sym) {
        return;
    }
    enum SpliceMode {
        TokenStreamHandle,
        TokenHandle,
        CodeHandle,
        TypeId,
        Generic { ty: TypeId, by_ptr: bool },
    }
    let wk = &s.well_known;
    let type_ty = s.types.type_type();
    let modes: Box<[SpliceMode]> = splice_specs
        .iter()
        .map(|&(ty, by_ptr)| {
            if !by_ptr {
                if ty == type_ty {
                    return SpliceMode::TypeId;
                }
                if let Type::Nominal { entity, .. } = *s.types.get(ty) {
                    if Some(entity) == wk.token_stream.stream {
                        return SpliceMode::TokenStreamHandle;
                    }
                    if Some(entity) == wk.token_stream.token {
                        return SpliceMode::TokenHandle;
                    }
                    if Some(entity) == wk.code {
                        return SpliceMode::CodeHandle;
                    }
                }
            }
            SpliceMode::Generic { ty, by_ptr }
        })
        .collect();
    let tmpl = super::token_stream::get_or_build_token_quote_template(s, file, quote_node);
    let _ = vm.add_host_function(sym, move |vm_args| {
        with_cx(|s, stages| {
            let handles = s.vm.handles();
            match tmpl.as_ref() {
                super::token_stream::TokenQuoteTemplate::Static { stream, handle } => {
                    let h = *handle.get_or_init(|| {
                        handles.intern(CtValue::TokenStream(Box::new(stream.clone())))
                    });
                    Ok(Value::Int(h))
                }
                super::token_stream::TokenQuoteTemplate::Dynamic { span, parts } => {
                    let seq = super::token_stream::eval_token_quote_parts(parts, &mut |idx, sspan, seq| {
                        let i = idx as usize;
                        let mode = modes
                            .get(i)
                            .ok_or_else(|| "token quote splice mode out of bounds".to_owned())?;
                        let v = vm_args
                            .get(i)
                            .ok_or_else(|| "token quote splice arg missing".to_owned())?;
                        match *mode {
                            SpliceMode::TokenStreamHandle => {
                                let Value::Int(h) = *v else {
                                    return Err("expected TokenStream handle in #tokens #insert".into());
                                };
                                let Some(CtValue::TokenStream(ts)) = handles.get_ref(h) else {
                                    return Err("invalid TokenStream handle in #tokens #insert".into());
                                };
                                *seq = seq.append(&ts.seq);
                                Ok(())
                            }
                            SpliceMode::TokenHandle => {
                                let Value::Int(h) = *v else {
                                    return Err("expected Token handle in #tokens #insert".into());
                                };
                                let Some(CtValue::Token(tok)) = handles.get_ref(h) else {
                                    return Err("invalid Token handle in #tokens #insert".into());
                                };
                                super::token_stream::push_token_to_seq(seq, tok, sspan);
                                Ok(())
                            }
                            SpliceMode::CodeHandle => {
                                let Value::Int(h) = *v else {
                                    return Err("expected Code handle in #tokens #insert".into());
                                };
                                let Some(CtValue::Code(code)) = handles.get_ref(h) else {
                                    return Err("invalid Code handle in #tokens #insert".into());
                                };
                                super::token_stream::append_code_to_seq(s, seq, code);
                                Ok(())
                            }
                            SpliceMode::TypeId => {
                                let Value::Int(raw) = *v else {
                                    return Err("expected type id in #tokens #insert".into());
                                };
                                let ty = s.vm.type_at(raw as usize)?;
                                let name = crate::types::display::name(s, ty);
                                let ts = super::token_stream::lex_token_stream(&name);
                                if ts.len() == 1
                                    && let Some(super::value::CtTokenTree::Ident(tok)) = ts.first()
                                {
                                    let mut t = tok.clone();
                                    t.span = sspan;
                                    *seq = seq.push(super::value::CtTokenTree::Ident(t));
                                } else {
                                    *seq = seq.append(&ts.seq);
                                }
                                Ok(())
                            }
                            SpliceMode::Generic { ty, by_ptr } => {
                                let vm = s.vm.vm();
                                let built = s.vm.host_built();
                                let ct = if by_ptr {
                                    super::run::read_value_at_ptr_comptime(s, stages, vm, built, ty, v)?
                                } else {
                                    super::run::read_value_comptime(s, stages, vm, built, ty, v)?
                                };
                                super::token_stream::append_ct_value_to_seq(s, seq, &ct, sspan)
                            }
                        }
                    })?;
                    let stream = super::value::CtTokenStream {
                        seq,
                        trivia: super::value::empty_trivia(),
                        span: *span,
                    };
                    Ok(Value::Int(handles.intern(CtValue::TokenStream(Box::new(stream)))))
                }
            }
        })
    });
}

/// Lazily registers a zero-FFI host closure formatting an interpolated string `f"..."` at compile time on the DIL VM.
pub(crate) fn ensure_interp_host_registered(
    s: &Session,
    sym: &str,
    file: FileId,
    node: crate::syntax::NodeId,
    arg_specs: Box<[(TypeId, bool)]>,
    ret_ty: TypeId,
) {
    let vm = s.vm.vm();
    if vm.has_function(sym) {
        return;
    }
    let _ = vm.add_host_function(sym, move |vm_args| {
        with_cx(|s, stages| {
            let vm = s.vm.vm();
            let built = s.vm.host_built();
            let tree = s.sources.tree(file);
            let tokens = s.sources.lexed(file);
            let mut out = String::with_capacity(64);
            let mut arg_idx = 0usize;
            for c in tree.nodes(node) {
                match tree.kind(c) {
                    crate::syntax::NodeKind::InterpText => {
                        if let Some(at) = tree.token(c)
                            && tokens.get_kind(at) == crate::syntax::Tok::FormatText
                        {
                            let lit = dark_lang_common::value_store::StringLiteralId::new(
                                tokens.get_token_info(at).payload,
                            );
                            out.push_str(s.stores.string_literals().get(lit));
                        }
                    }
                    crate::syntax::NodeKind::Placeholder => {
                        if let Some(&(ty, by_ptr)) = arg_specs.get(arg_idx)
                            && let Some(v) = vm_args.get(arg_idx)
                        {
                            let ct = if by_ptr {
                                super::run::read_value_at_ptr_comptime(s, stages, vm, built, ty, v)?
                            } else {
                                super::run::read_value_comptime(s, stages, vm, built, ty, v)?
                            };
                            super::code::format_ct_value_in(s, &mut out, &ct);
                        }
                        arg_idx += 1;
                    }
                    _ => {}
                }
            }
            super::run::write_value_for_host(s, stages, ret_ty, &CtValue::Bytes(out.into_bytes().into()))
        })
    });
}

/// Returns `true` when bodyless `@compiler(...)` function `f` is dispatched dynamically via a zero-FFI DIL VM host
/// binding in comptime VM mode (`Lowerer::reuse == true`).
pub(crate) fn is_vm_compiler_binding(s: &Session, f: EntityId) -> bool {
    let wk = &s.well_known;
    let d = &wk.diag;
    let ts = &wk.token_stream;
    let sk = &wk.schema;
    let some = Some(f);
    some == wk.type_info
        || some == wk.type_of_record
        || some == wk.satisfies
        || some == d.new
        || some == d.at
        || some == d.code
        || some == d.label
        || some == d.note
        || some == d.help
        || some == d.fix
        || some == d.emit
        || some == d.meta_report
        || some == wk.code_kind
        || some == wk.code_text
        || some == wk.code_span
        || some == wk.code_parse
        || some == wk.code_statements
        || some == wk.code_nodes
        || some == wk.code_tokens
        || some == wk.code_form
        || some == wk.loc_of
        || some == wk.loc_file
        || some == wk.loc_line
        || some == wk.loc_col
        || some == wk.member_ident
        || some == wk.variant_ident
        || some == wk.param_ident
        || some == wk.ident_text
        || some == wk.meta.decl_of
        || some == wk.meta.decl_name
        || some == wk.meta.decl_ident
        || some == wk.meta.decl_kind_fn
        || some == wk.meta.decl_span
        || some == wk.meta.decl_loc
        || some == wk.meta.decl_doc
        || some == wk.meta.decl_is_public
        || some == wk.meta.decl_module
        || some == wk.meta.decl_is_generic
        || some == wk.meta.decl_params
        || some == wk.meta.decl_repr
        || some == wk.meta.decl_attrs
        || some == wk.meta.decl_code
        || some == wk.meta.decl_align_override
        || some == wk.meta.decl_is_unsafe
        || some == wk.meta.decl_is_pure
        || some == wk.meta.decl_traits
        || some == wk.meta.decl_opted_out
        || some == wk.meta.decl_where_clause
        || wk.meta.event_decl.contains(&f)
        || wk.meta.event_value.contains(&f)
        || wk.meta.event_type.contains(&f)
        || wk.meta.event_info.contains(&f)
        || wk.meta.event_members.contains(&f)
        || wk.meta.event_sig.contains(&f)
        || some == wk.meta.event_size
        || some == wk.meta.event_align
        || some == wk.meta.member_name
        || some == wk.meta.member_ident
        || some == wk.meta.member_type
        || some == wk.meta.member_span
        || some == wk.meta.member_offset
        || some == wk.meta.member_doc
        || some == wk.meta.member_is_public
        || some == wk.meta.member_is_using
        || some == wk.meta.member_is_comptime
        || some == wk.meta.member_mode
        || some == wk.meta.member_default_code
        || some == wk.meta.member_discriminant
        || some == wk.meta.member_payload_types
        || some == wk.meta.member_attrs
        || some == wk.default_can_auto
        || some == wk.default_is_zero
        || some == sk.default_of
        || some == sk.empty
        || some == sk.from
        || some == sk.from_pairs
        || some == sk.from_triples
        || some == sk.field
        || some == sk.field_default
        || some == sk.field_default_code
        || some == sk.omit
        || some == sk.pick
        || some == sk.omit_named
        || some == sk.pick_named
        || some == sk.rename
        || some == sk.update
        || some == sk.filter
        || some == sk.map
        || some == sk.concat
        || some == sk.append
        || some == sk.public_only
        || some == sk.partial
        || some == sk.required
        || some == sk.len
        || some == sk.fields
        || some == sk.fields_of
        || some == sk.params_of
        || some == ts.token_new
        || some == ts.token_text
        || some == ts.token_kind
        || some == ts.token_spacing
        || some == ts.token_span
        || some == ts.token_semantic
        || some == ts.token_modifier
        || some == ts.token_with_semantic
        || some == ts.token_with_modifier
        || some == ts.token_with_span
        || some == ts.empty
        || some == ts.lex
        || some == ts.from_code
        || some == ts.from_trees
        || some == ts.trees
        || some == ts.at
        || some == ts.len
        || some == ts.push
        || some == ts.append
        || some == ts.slice
        || some == ts.span
        || some == ts.comments
        || some == ts.all_tokens
        || some == ts.semantic_tokens
        || some == ts.text
        || some == ts.to_code
        || super::target::is_target_binding(s, f)
}

/// Returns `true` when compiler binding `f` has compile-time side effects (e.g. emitting diagnostics) and therefore
/// must NOT be memoized across calls.
pub(crate) fn is_impure_compiler_binding(s: &Session, f: EntityId) -> bool {
    let d = &s.well_known.diag;
    let some = Some(f);
    some == d.emit || some == d.meta_report
}

/// Lazily registers a zero-FFI `Callable::Host` closure on `s.vm.vm()` for bodyless `@compiler(...)` function `f`
/// under its lowered DIL symbol `sym`.
pub(crate) fn ensure_compiler_binding_registered(
    s: &Session,
    sym: &str,
    f: EntityId,
    param_specs: Box<[(TypeId, bool)]>,
    inst_binders: Box<[Option<TypeId>]>,
    inst_const_binders: Box<[(u16, CtValue)]>,
    ret_ty: TypeId,
) {
    let vm = s.vm.vm();
    if vm.has_function(sym) {
        return;
    }
    if Some(f) == s.well_known.type_of_record {
        // a record's address is its type's value already: only that it is one is checked
        let _ = vm.add_host_function(sym, |vm_args| {
            let Some(&Value::Int(record)) = vm_args.first() else {
                return Err("asType expects a type's record".into());
            };
            with_cx(|s, _| s.vm.type_at(record as usize).map(|_| Value::Int(record)))
        });
        return;
    }
    if Some(f) == s.well_known.type_info {
        let _ = vm.add_host_function(sym, move |vm_args| {
            let Some(Value::Int(id)) = vm_args.first() else {
                return Err("typeInfo expects a type".into());
            };
            let record = *id as usize;
            with_cx(|s, stages| type_info_address(s, stages, s.vm.type_at(record)?))
        });
        return;
    }
    // Zero-clone, zero-allocation fast-path closures for the hottest opaque-handle `TokenStream`,
    // `Token`, `Code`, and `Loc` intrinsics (bypasses `CtValue` marshaling, handle cloning, and `Writer`).
    if param_specs.iter().all(|&(_, by_ptr)| !by_ptr)
        && try_register_fast_handle_binding(s, vm, sym, f, &param_specs, ret_ty)
    {
        return;
    }
    let _ = vm.add_host_function(sym, move |vm_args| {
        with_cx_site(|s, stages, call_file, call_at| {
            let vm = s.vm.vm();
            let built = s.vm.host_built();
            let mut ct_args: smallvec::SmallVec<[CtValue; 4]> = smallvec::SmallVec::with_capacity(param_specs.len());
            for (&(pty, by_ptr), v) in param_specs.iter().zip(vm_args.iter()) {
                let ct = if by_ptr {
                    super::run::read_value_at_ptr_comptime(s, stages, vm, built, pty, v)?
                } else {
                    super::run::read_value_comptime(s, stages, vm, built, pty, v)?
                };
                ct_args.push(ct);
            }
            let ct_ret = dispatch_compiler_binding(
                s,
                stages,
                f,
                &ct_args,
                &inst_binders,
                &inst_const_binders,
                call_file,
                call_at,
            )?;
            if matches!(s.types.get(ret_ty), Type::Unit | Type::Never) {
                return Ok(Value::Int(0));
            }
            super::run::write_value_for_host(s, stages, ret_ty, &ct_ret)
        })
    });
}

/// `ty`'s record, written: the address that is also `ty`'s value. A wait is left for the `#run` that asked, which
/// tries again.
fn type_info_address(s: &Session, stages: &Stages, ty: TypeId) -> Result<Value, String> {
    use super::run::NoRecord;
    match super::run::type_record(s, stages, ty) {
        Ok(at) => Ok(Value::Int(at as i64)),
        Err(NoRecord::Wait(key)) => {
            WAIT_KEY.with(|w| w.set(Some(key)));
            Err("waiting for a type's record".into())
        }
        Err(NoRecord::Failed(why)) => Err(why),
    }
}

#[inline]
fn fast_cx_site(
    bail: *mut u8,
    f: impl FnOnce(&Session, &Stages, FileId, TokenIndex) -> Option<i64>,
) -> i64 {
    let ptrs = HOST_CX.with(|cell| cell.borrow().as_ref().map(|p| (p.s, p.stages, p.call_file, p.call_at)));
    let Some((s, stages, call_file, call_at)) = ptrs else {
        unsafe { *bail = 1 };
        return 0;
    };
    // SAFETY: `HostCxGuard` is stack-scoped inside `call_loaded_fn` while `&Session` and `&Stages` are live.
    let s = unsafe { &*s };
    let stages = unsafe { &*stages };
    match f(s, stages, call_file, call_at) {
        Some(v) => v,
        None => {
            unsafe { *bail = 1 };
            0
        }
    }
}

extern "C" fn fast_ts_empty(bail: *mut u8) -> i64 {
    fast_cx(bail, |s, _| Some(s.vm.handles().empty_token_stream()))
}

extern "C" fn fast_ts_len(h: i64, bail: *mut u8) -> i64 {
    fast_cx(bail, |s, _| match s.vm.handles().get_ref(h) {
        Some(CtValue::TokenStream(stream)) => Some(stream.len() as i64),
        _ => None,
    })
}

extern "C" fn fast_ts_slice(h: i64, lo: i64, hi: i64, bail: *mut u8) -> i64 {
    fast_cx(bail, |s, _| {
        let handles = s.vm.handles();
        let Some(CtValue::TokenStream(stream)) = handles.get_ref(h) else {
            return None;
        };
        let sliced = stream.slice(lo.max(0) as usize, hi.max(0) as usize);
        if sliced.is_empty() && matches!(sliced.span, CtTokenSpan::Synthetic) {
            return Some(handles.empty_token_stream());
        }
        Some(handles.intern(CtValue::TokenStream(Box::new(sliced))))
    })
}

extern "C" fn fast_ts_append(h1: i64, h2: i64, bail: *mut u8) -> i64 {
    fast_cx(bail, |s, _| {
        let handles = s.vm.handles();
        let (Some(CtValue::TokenStream(a)), Some(CtValue::TokenStream(b))) =
            (handles.get_ref(h1), handles.get_ref(h2))
        else {
            return None;
        };
        if b.is_empty() && b.trivia.is_empty() {
            return Some(h1);
        }
        if a.is_empty() && a.trivia.is_empty() && matches!(a.span, CtTokenSpan::Synthetic) {
            return Some(h2);
        }
        let combined = a.append(b);
        Some(handles.intern(CtValue::TokenStream(Box::new(combined))))
    })
}

extern "C" fn fast_ts_from_code(h: i64, bail: *mut u8) -> i64 {
    fast_cx(bail, |s, _| {
        let handles = s.vm.handles();
        let Some(CtValue::Code(code)) = handles.get_ref(h) else {
            return None;
        };
        match code.as_ref() {
            super::value::CtCode::Empty => return Some(handles.empty_token_stream()),
            super::value::CtCode::Node { file, node } => {
                if let Some(hit) = handles.cached_code_token_stream(*file, *node) {
                    return Some(hit);
                }
                let stream = super::token_stream::code_to_token_stream_in(s, code);
                let id = handles.intern(CtValue::TokenStream(Box::new(stream)));
                handles.cache_code_token_stream(*file, *node, id);
                return Some(id);
            }
            super::value::CtCode::Quote { file, body, splices } if splices.is_empty() => {
                if let Some(hit) = handles.cached_code_token_stream(*file, *body) {
                    return Some(hit);
                }
                let stream = super::token_stream::code_to_token_stream_in(s, code);
                let id = handles.intern(CtValue::TokenStream(Box::new(stream)));
                handles.cache_code_token_stream(*file, *body, id);
                return Some(id);
            }
            _ => {}
        }
        let stream = super::token_stream::code_to_token_stream_in(s, code);
        Some(handles.intern(CtValue::TokenStream(Box::new(stream))))
    })
}

extern "C" fn fast_ts_span(h: i64, bail: *mut u8) -> i64 {
    fast_cx(bail, |s, _| {
        let handles = s.vm.handles();
        let Some(CtValue::TokenStream(stream)) = handles.get_ref(h) else {
            return None;
        };
        let sp = super::token_stream::ct_value_of_token_span(stream.span);
        Some(handles.intern(sp))
    })
}

extern "C" fn fast_tok_kind(h: i64, bail: *mut u8) -> i64 {
    fast_cx(bail, |s, _| match s.vm.handles().get_ref(h) {
        Some(CtValue::Token(tok)) => Some(i64::from(token_kind_index(tok.kind))),
        _ => None,
    })
}

extern "C" fn fast_tok_spacing(h: i64, bail: *mut u8) -> i64 {
    fast_cx(bail, |s, _| match s.vm.handles().get_ref(h) {
        Some(CtValue::Token(tok)) => Some(i64::from(spacing_index(tok.spacing))),
        _ => None,
    })
}

extern "C" fn fast_tok_span(h: i64, bail: *mut u8) -> i64 {
    fast_cx(bail, |s, _| {
        let handles = s.vm.handles();
        let Some(CtValue::Token(tok)) = handles.get_ref(h) else {
            return None;
        };
        let sp = super::token_stream::ct_value_of_token_span(tok.span);
        Some(handles.intern(sp))
    })
}

extern "C" fn fast_tok_with_semantic(h: i64, role_idx: i64, bail: *mut u8) -> i64 {
    let Some(role) = decode_semantic_kind_index(role_idx as u32) else {
        unsafe { *bail = 1 };
        return 0;
    };
    fast_cx(bail, |s, _| {
        let handles = s.vm.handles();
        let Some(CtValue::Token(tok)) = handles.get_ref(h) else {
            return None;
        };
        let mut next = (**tok).clone();
        next.semantic = Some(role);
        Some(handles.intern(CtValue::Token(Box::new(next))))
    })
}

extern "C" fn fast_tok_with_modifier(h: i64, mod_idx: i64, bail: *mut u8) -> i64 {
    let Some(md) = decode_semantic_modifier_index(mod_idx as u32) else {
        unsafe { *bail = 1 };
        return 0;
    };
    fast_cx(bail, |s, _| {
        let handles = s.vm.handles();
        let Some(CtValue::Token(tok)) = handles.get_ref(h) else {
            return None;
        };
        let mut next = (**tok).clone();
        next.modifier = Some(md);
        Some(handles.intern(CtValue::Token(Box::new(next))))
    })
}

extern "C" fn fast_tok_with_span(h: i64, sh: i64, bail: *mut u8) -> i64 {
    fast_cx(bail, |s, _| {
        let handles = s.vm.handles();
        let Some(CtValue::Token(tok)) = handles.get_ref(h) else {
            return None;
        };
        let sv = handles.get_ref(sh)?;
        let sp = super::diag::decode_ct_span(sv)?;
        let mut next = (**tok).clone();
        next.span = sp;
        Some(handles.intern(CtValue::Token(Box::new(next))))
    })
}

extern "C" fn fast_ts_to_code(h: i64, bail: *mut u8) -> i64 {
    fast_cx_site(bail, |s, stages, call_file, _| {
        let handles = s.vm.handles();
        let Some(CtValue::TokenStream(stream)) = handles.get_ref(h) else {
            return None;
        };
        if stream.is_empty() {
            return Some(handles.empty_code());
        }
        let src = super::token_stream::render_token_stream_for_code(s, stream);
        let ct = parse_code_fragment(s, stages, call_file, &src, "TokenStream.toCode").ok()?;
        Some(handles.intern(ct))
    })
}

extern "C" fn fast_code_kind(h: i64, bail: *mut u8) -> i64 {
    fast_cx(bail, |s, _| match s.vm.handles().get_ref(h) {
        Some(CtValue::Code(code)) => Some(i64::from(super::code::code_kind_index(s, code))),
        _ => None,
    })
}

extern "C" fn fast_code_span(h: i64, bail: *mut u8) -> i64 {
    fast_cx_site(bail, |s, _, call_file, call_at| {
        let handles = s.vm.handles();
        let Some(CtValue::Code(code)) = handles.get_ref(h) else {
            return None;
        };
        let (file, start, end) = super::code::code_span_tokens_in(s, call_file, call_at, code);
        Some(handles.intern(CtValue::Span { file, start, end }))
    })
}

extern "C" fn fast_loc_of(h: i64, bail: *mut u8) -> i64 {
    fast_cx_site(bail, |s, _, call_file, call_at| {
        let handles = s.vm.handles();
        let loc = match handles.get_ref(h) {
            Some(CtValue::Span { file, start, end }) => CtValue::Loc { file: *file, start: *start, end: *end },
            _ => CtValue::Loc { file: call_file, start: call_at, end: call_at },
        };
        Some(handles.intern(loc))
    })
}

extern "C" fn fast_loc_line(h: i64, bail: *mut u8) -> i64 {
    fast_cx(bail, |s, _| match s.vm.handles().get_ref(h) {
        Some(CtValue::Loc { file, start, .. } | CtValue::Span { file, start, .. }) => {
            Some(s.sources.lexed(*file).get_line_number_from_token_index(*start) as i64 + 1)
        }
        Some(CtValue::ByteSpan { line, .. }) => Some(i64::from((*line).max(1))),
        _ => None,
    })
}

extern "C" fn fast_loc_col(h: i64, bail: *mut u8) -> i64 {
    fast_cx(bail, |s, _| match s.vm.handles().get_ref(h) {
        Some(CtValue::Loc { file, start, .. } | CtValue::Span { file, start, .. }) => {
            Some((s.sources.lexed(*file).get_column_number(*start) as i64).max(1))
        }
        Some(CtValue::ByteSpan { col, .. }) => Some(i64::from((*col).max(1))),
        _ => None,
    })
}

extern "C" fn fast_default_can_auto(raw: i64, bail: *mut u8) -> i64 {
    fast_cx_site(bail, |s, stages, call_file, _| {
        let ty = s.vm.type_at(raw as usize).ok()?;
        let Some(def_tr) = s.well_known.default_trait else {
            return Some(0);
        };
        match can_auto_default(s, stages, call_file, def_tr, ty) {
            Ok(holds) => Some(i64::from(holds)),
            Err(crate::comptime::fold::Stop::Wait(_)) => None,
            Err(_) => Some(0),
        }
    })
}

extern "C" fn fast_default_is_zero(raw: i64, bail: *mut u8) -> i64 {
    fast_cx_site(bail, |s, stages, call_file, _| {
        let ty = s.vm.type_at(raw as usize).ok()?;
        match is_trivial_zero_default(s, stages, call_file, ty) {
            Ok(holds) => Some(i64::from(holds)),
            Err(crate::comptime::fold::Stop::Wait(_)) => None,
            Err(_) => Some(0),
        }
    })
}

extern "C" fn fast_decl_ident(h: i64, bail: *mut u8) -> i64 {
    fast_cx(bail, |s, _| {
        let handles = s.vm.handles();
        let Some(CtValue::Decl(e)) = handles.get_ref(h) else {
            return None;
        };
        let id = s.entities.get(*e).name.unwrap_or_else(|| s.stores.identifiers().intern(""));
        Some(handles.intern(CtValue::Ident(id)))
    })
}

extern "C" fn fast_decl_kind(h: i64, bail: *mut u8) -> i64 {
    fast_cx(bail, |s, _| {
        let Some(CtValue::Decl(e)) = s.vm.handles().get_ref(h) else {
            return None;
        };
        use crate::units::entity::EntityKind;
        let index: i64 = match s.entities.get(*e).kind {
            EntityKind::Function(_) => 0,
            EntityKind::Struct | EntityKind::Union => 1,
            EntityKind::Enum => 2,
            EntityKind::Trait => 3,
            EntityKind::Constant | EntityKind::Variable => 4,
            _ => 5,
        };
        Some(index)
    })
}

extern "C" fn fast_decl_span(h: i64, bail: *mut u8) -> i64 {
    fast_cx(bail, |s, _| {
        let handles = s.vm.handles();
        let Some(CtValue::Decl(e)) = handles.get_ref(h) else {
            return None;
        };
        let ent = s.entities.get(*e);
        let sp = s.sources.tree(ent.file).span(ent.node);
        Some(handles.intern(CtValue::Span {
            file: ent.file,
            start: sp.start_index(),
            end: sp.end_index(),
        }))
    })
}

extern "C" fn fast_decl_loc(h: i64, bail: *mut u8) -> i64 {
    fast_cx(bail, |s, _| {
        let handles = s.vm.handles();
        let Some(CtValue::Decl(e)) = handles.get_ref(h) else {
            return None;
        };
        let ent = s.entities.get(*e);
        let sp = s.sources.tree(ent.file).span(ent.node);
        Some(handles.intern(CtValue::Loc {
            file: ent.file,
            start: sp.start_index(),
            end: sp.end_index(),
        }))
    })
}

extern "C" fn fast_decl_is_public(h: i64, bail: *mut u8) -> i64 {
    fast_cx(bail, |s, _| {
        let Some(CtValue::Decl(e)) = s.vm.handles().get_ref(h) else {
            return None;
        };
        Some(i64::from(
            s.entities.get(*e).visibility == crate::units::entity::Visibility::Public,
        ))
    })
}

extern "C" fn fast_decl_is_generic(h: i64, bail: *mut u8) -> i64 {
    fast_cx(bail, |s, _| {
        let Some(CtValue::Decl(e)) = s.vm.handles().get_ref(h) else {
            return None;
        };
        let is_gen = match s.entities.header(*e) {
            Some(crate::types::header::Header::Record(rh)) => !rh.params.is_empty(),
            Some(crate::types::header::Header::Enum(eh)) => !eh.params.is_empty(),
            Some(crate::types::header::Header::Trait(th)) => !th.params.is_empty(),
            Some(crate::types::header::Header::Function(fh)) => fh.has_generic_params,
            _ => false,
        };
        Some(i64::from(is_gen))
    })
}

extern "C" fn fast_decl_code(h: i64, bail: *mut u8) -> i64 {
    fast_cx(bail, |s, _| {
        let handles = s.vm.handles();
        let Some(CtValue::Decl(e)) = handles.get_ref(h) else {
            return None;
        };
        let ent = s.entities.get(*e);
        Some(handles.intern(CtValue::Code(Box::new(super::value::CtCode::Node {
            file: ent.file,
            node: ent.node,
        }))))
    })
}

/// Registers a direct zero-clone VM closure for hot `TokenStream`, `Token`, `Code`, `Loc`,
/// `Default`, and `Meta.Decl` bindings whose arguments and return value are plain `i64` handles
/// or `i64` scalars/unit-enum tags.
fn try_register_fast_handle_binding(
    s: &Session,
    vm: &Vm,
    sym: &str,
    f: EntityId,
    param_specs: &[(TypeId, bool)],
    ret_ty: TypeId,
) -> bool {
    let wk = &s.well_known;
    let ts = &wk.token_stream;
    let some = Some(f);

    if some == ts.push && param_specs.len() == 2 {
        let tree_ty = param_specs[1].0;
        let _ = vm.add_host_function(sym, move |vm_args| {
            let [Value::Int(h), tree_val] = vm_args else {
                return Err("TokenStream.push expects (self, tree)".into());
            };
            with_cx(|s, stages| {
                let vm = s.vm.vm();
                let built = s.vm.host_built();
                let ct_tree = super::run::read_value_comptime(s, stages, vm, built, tree_ty, tree_val)?;
                let tt = ct_to_token_tree(&ct_tree)?;
                let handles = s.vm.handles();
                let Some(CtValue::TokenStream(stream)) = handles.get_ref(*h) else {
                    return Err("TokenStream.push: invalid TokenStream handle".into());
                };
                let next = stream.push(tt);
                Ok(Value::Int(handles.intern(CtValue::TokenStream(Box::new(next)))))
            })
        });
        return true;
    }

    if some == ts.empty {
        let _ = vm.add_fast_host_function(sym, FastHostFn::Arity0(fast_ts_empty), |_| {
            with_cx(|s, _| Ok(Value::Int(s.vm.handles().empty_token_stream())))
        });
        return true;
    }
    if some == ts.len {
        let _ = vm.add_fast_host_function(sym, FastHostFn::Arity1(fast_ts_len), |vm_args| {
            let Some(Value::Int(h)) = vm_args.first() else {
                return Err("TokenStream.len expects (self)".into());
            };
            with_cx(|s, _| match s.vm.handles().get_ref(*h) {
                Some(CtValue::TokenStream(stream)) => Ok(Value::Int(stream.len() as i64)),
                _ => Err("TokenStream.len: invalid TokenStream handle".into()),
            })
        });
        return true;
    }
    if some == ts.slice {
        let _ = vm.add_fast_host_function(sym, FastHostFn::Arity3(fast_ts_slice), |vm_args| {
            let [Value::Int(h), Value::Int(lo), Value::Int(hi)] = vm_args else {
                return Err("TokenStream.slice expects (self, start, end)".into());
            };
            with_cx(|s, _| {
                let handles = s.vm.handles();
                let Some(CtValue::TokenStream(stream)) = handles.get_ref(*h) else {
                    return Err("TokenStream.slice: invalid TokenStream handle".into());
                };
                let start = (*lo).max(0) as usize;
                let end = (*hi).max(0) as usize;
                let sliced = stream.slice(start, end);
                if sliced.is_empty() && matches!(sliced.span, CtTokenSpan::Synthetic) {
                    return Ok(Value::Int(handles.empty_token_stream()));
                }
                Ok(Value::Int(handles.intern(CtValue::TokenStream(Box::new(sliced)))))
            })
        });
        return true;
    }
    if some == ts.append {
        let _ = vm.add_fast_host_function(sym, FastHostFn::Arity2(fast_ts_append), |vm_args| {
            let [Value::Int(h1), Value::Int(h2)] = vm_args else {
                return Err("TokenStream.append expects (self, other)".into());
            };
            with_cx(|s, _| {
                let handles = s.vm.handles();
                let (Some(CtValue::TokenStream(a)), Some(CtValue::TokenStream(b))) =
                    (handles.get_ref(*h1), handles.get_ref(*h2))
                else {
                    return Err("TokenStream.append: invalid TokenStream handle".into());
                };
                if b.is_empty() && b.trivia.is_empty() {
                    return Ok(Value::Int(*h1));
                }
                if a.is_empty() && a.trivia.is_empty() && matches!(a.span, CtTokenSpan::Synthetic) {
                    return Ok(Value::Int(*h2));
                }
                let combined = a.append(b);
                Ok(Value::Int(handles.intern(CtValue::TokenStream(Box::new(combined)))))
            })
        });
        return true;
    }
    if some == ts.from_code {
        let _ = vm.add_fast_host_function(sym, FastHostFn::Arity1(fast_ts_from_code), |vm_args| {
            let [Value::Int(h)] = vm_args else {
                return Err("TokenStream.fromCode expects (code)".into());
            };
            with_cx(|s, _| {
                let handles = s.vm.handles();
                let Some(CtValue::Code(code)) = handles.get_ref(*h) else {
                    return Err("TokenStream.fromCode: invalid Code handle".into());
                };
                match code.as_ref() {
                    super::value::CtCode::Empty => return Ok(Value::Int(handles.empty_token_stream())),
                    super::value::CtCode::Node { file, node } => {
                        if let Some(hit) = handles.cached_code_token_stream(*file, *node) {
                            return Ok(Value::Int(hit));
                        }
                        let stream = super::token_stream::code_to_token_stream_in(s, code);
                        let id = handles.intern(CtValue::TokenStream(Box::new(stream)));
                        handles.cache_code_token_stream(*file, *node, id);
                        return Ok(Value::Int(id));
                    }
                    super::value::CtCode::Quote { file, body, splices } if splices.is_empty() => {
                        if let Some(hit) = handles.cached_code_token_stream(*file, *body) {
                            return Ok(Value::Int(hit));
                        }
                        let stream = super::token_stream::code_to_token_stream_in(s, code);
                        let id = handles.intern(CtValue::TokenStream(Box::new(stream)));
                        handles.cache_code_token_stream(*file, *body, id);
                        return Ok(Value::Int(id));
                    }
                    _ => {}
                }
                let stream = super::token_stream::code_to_token_stream_in(s, code);
                Ok(Value::Int(handles.intern(CtValue::TokenStream(Box::new(stream)))))
            })
        });
        return true;
    }
    if some == ts.span {
        let _ = vm.add_fast_host_function(sym, FastHostFn::Arity1(fast_ts_span), |vm_args| {
            let [Value::Int(h)] = vm_args else {
                return Err("TokenStream.span expects (self)".into());
            };
            with_cx(|s, _| {
                let handles = s.vm.handles();
                let Some(CtValue::TokenStream(stream)) = handles.get_ref(*h) else {
                    return Err("TokenStream.span: invalid TokenStream handle".into());
                };
                let sp = super::token_stream::ct_value_of_token_span(stream.span);
                Ok(Value::Int(handles.intern(sp)))
            })
        });
        return true;
    }
    if some == ts.token_kind {
        let _ = vm.add_fast_host_function(sym, FastHostFn::Arity1(fast_tok_kind), |vm_args| {
            let [Value::Int(h)] = vm_args else {
                return Err("Token.kind expects (self)".into());
            };
            with_cx(|s, _| match s.vm.handles().get_ref(*h) {
                Some(CtValue::Token(tok)) => Ok(Value::Int(i64::from(token_kind_index(tok.kind)))),
                _ => Err("Token.kind: invalid Token handle".into()),
            })
        });
        return true;
    }
    if some == ts.token_spacing {
        let _ = vm.add_fast_host_function(sym, FastHostFn::Arity1(fast_tok_spacing), |vm_args| {
            let [Value::Int(h)] = vm_args else {
                return Err("Token.spacing expects (self)".into());
            };
            with_cx(|s, _| match s.vm.handles().get_ref(*h) {
                Some(CtValue::Token(tok)) => Ok(Value::Int(i64::from(spacing_index(tok.spacing)))),
                _ => Err("Token.spacing: invalid Token handle".into()),
            })
        });
        return true;
    }
    if some == ts.token_span {
        let _ = vm.add_fast_host_function(sym, FastHostFn::Arity1(fast_tok_span), |vm_args| {
            let [Value::Int(h)] = vm_args else {
                return Err("Token.span expects (self)".into());
            };
            with_cx(|s, _| {
                let handles = s.vm.handles();
                let Some(CtValue::Token(tok)) = handles.get_ref(*h) else {
                    return Err("Token.span: invalid Token handle".into());
                };
                let sp = super::token_stream::ct_value_of_token_span(tok.span);
                Ok(Value::Int(handles.intern(sp)))
            })
        });
        return true;
    }
    if some == ts.token_with_semantic {
        let _ = vm.add_fast_host_function(sym, FastHostFn::Arity2(fast_tok_with_semantic), |vm_args| {
            let [Value::Int(h), Value::Int(role_idx)] = vm_args else {
                return Err("Token.withSemantic expects (self, role)".into());
            };
            let role = decode_semantic_kind_index(*role_idx as u32)
                .ok_or("Token.withSemantic: invalid SemanticKind")?;
            with_cx(|s, _| {
                let handles = s.vm.handles();
                let Some(CtValue::Token(tok)) = handles.get_ref(*h) else {
                    return Err("Token.withSemantic: invalid Token handle".into());
                };
                let mut next = (**tok).clone();
                next.semantic = Some(role);
                Ok(Value::Int(handles.intern(CtValue::Token(Box::new(next)))))
            })
        });
        return true;
    }
    if some == ts.token_with_modifier {
        let _ = vm.add_fast_host_function(sym, FastHostFn::Arity2(fast_tok_with_modifier), |vm_args| {
            let [Value::Int(h), Value::Int(mod_idx)] = vm_args else {
                return Err("Token.withModifier expects (self, mod)".into());
            };
            let md = decode_semantic_modifier_index(*mod_idx as u32)
                .ok_or("Token.withModifier: invalid SemanticModifier")?;
            with_cx(|s, _| {
                let handles = s.vm.handles();
                let Some(CtValue::Token(tok)) = handles.get_ref(*h) else {
                    return Err("Token.withModifier: invalid Token handle".into());
                };
                let mut next = (**tok).clone();
                next.modifier = Some(md);
                Ok(Value::Int(handles.intern(CtValue::Token(Box::new(next)))))
            })
        });
        return true;
    }
    if some == ts.token_with_span {
        let _ = vm.add_fast_host_function(sym, FastHostFn::Arity2(fast_tok_with_span), |vm_args| {
            let [Value::Int(h), Value::Int(sh)] = vm_args else {
                return Err("Token.withSpan expects (self, span)".into());
            };
            with_cx(|s, _| {
                let handles = s.vm.handles();
                let Some(CtValue::Token(tok)) = handles.get_ref(*h) else {
                    return Err("Token.withSpan: invalid Token handle".into());
                };
                let Some(sv) = handles.get_ref(*sh) else {
                    return Err("Token.withSpan: invalid Span handle".into());
                };
                let sp = super::diag::decode_ct_span(sv).ok_or("Token.withSpan: expected Span")?;
                let mut next = (**tok).clone();
                next.span = sp;
                Ok(Value::Int(handles.intern(CtValue::Token(Box::new(next)))))
            })
        });
        return true;
    }
    if some == ts.at {
        let _ = vm.add_host_function(sym, move |vm_args| {
            let [Value::Int(h), Value::Int(idx)] = vm_args else {
                return Err("TokenStream.at expects (self, index)".into());
            };
            with_cx(|s, stages| {
                let Some(CtValue::TokenStream(stream)) = s.vm.handles().get_ref(*h) else {
                    return Err("TokenStream.at: invalid TokenStream handle".into());
                };
                let ct = if *idx >= 0
                    && let Some(tt) = stream.get(*idx as usize)
                {
                    option_some(s, token_tree_to_ct(tt))
                } else {
                    option_none(s)
                };
                super::run::write_value_for_host(s, stages, ret_ty, &ct)
            })
        });
        return true;
    }
    if some == ts.to_code {
        let _ = vm.add_fast_host_function(sym, FastHostFn::Arity1(fast_ts_to_code), |vm_args| {
            let [Value::Int(h)] = vm_args else {
                return Err("TokenStream.toCode expects (self)".into());
            };
            with_cx_site(|s, stages, call_file, _| {
                let handles = s.vm.handles();
                let Some(CtValue::TokenStream(stream)) = handles.get_ref(*h) else {
                    return Err("TokenStream.toCode: invalid TokenStream handle".into());
                };
                if stream.is_empty() {
                    return Ok(Value::Int(handles.empty_code()));
                }
                let src = super::token_stream::render_token_stream_for_code(s, stream);
                let ct = parse_code_fragment(s, stages, call_file, &src, "TokenStream.toCode")?;
                Ok(Value::Int(handles.intern(ct)))
            })
        });
        return true;
    }
    if some == ts.text {
        let bare = std::sync::OnceLock::new();
        let _ = vm.add_host_function(sym, move |vm_args| {
            let [Value::Int(h)] = vm_args else {
                return Err("TokenStream.text expects (self)".into());
            };
            with_cx(|s, stages| {
                let Some(CtValue::TokenStream(stream)) = s.vm.handles().get_ref(*h) else {
                    return Err("TokenStream.text: invalid TokenStream handle".into());
                };
                let text = super::token_stream::render_token_stream(stream);
                super::run::write_str_bytes_for_host(s, stages, ret_ty, text.as_bytes(), &bare)
            })
        });
        return true;
    }
    if some == ts.token_text {
        let bare = std::sync::OnceLock::new();
        let _ = vm.add_host_function(sym, move |vm_args| {
            let [Value::Int(h)] = vm_args else {
                return Err("Token.text expects (self)".into());
            };
            with_cx(|s, stages| {
                let Some(CtValue::Token(tok)) = s.vm.handles().get_ref(*h) else {
                    return Err("Token.text: invalid Token handle".into());
                };
                super::run::write_str_bytes_for_host(s, stages, ret_ty, tok.text.as_bytes(), &bare)
            })
        });
        return true;
    }
    if some == wk.code_kind {
        let _ = vm.add_fast_host_function(sym, FastHostFn::Arity1(fast_code_kind), |vm_args| {
            let [Value::Int(h)] = vm_args else {
                return Err("Code.kind expects (self)".into());
            };
            with_cx(|s, _| {
                let Some(CtValue::Code(code)) = s.vm.handles().get_ref(*h) else {
                    return Err("Code.kind: invalid Code handle".into());
                };
                Ok(Value::Int(i64::from(super::code::code_kind_index(s, code))))
            })
        });
        return true;
    }
    if some == wk.code_text {
        let bare = std::sync::OnceLock::new();
        let _ = vm.add_host_function(sym, move |vm_args| {
            let [Value::Int(h)] = vm_args else {
                return Err("Code.text expects (self)".into());
            };
            with_cx(|s, stages| {
                let Some(CtValue::Code(code)) = s.vm.handles().get_ref(*h) else {
                    return Err("Code.text: invalid Code handle".into());
                };
                super::run::write_str_bytes_for_host(
                    s,
                    stages,
                    ret_ty,
                    super::code::code_source_str_in(s, code).as_bytes(),
                    &bare,
                )
            })
        });
        return true;
    }
    if some == wk.code_nodes || some == wk.code_statements {
        let _ = vm.add_host_function(sym, move |vm_args| {
            let [Value::Int(h)] = vm_args else {
                return Err("Code.nodes/statements expects (self)".into());
            };
            with_cx(|s, stages| {
                let Some(CtValue::Code(code)) = s.vm.handles().get_ref(*h) else {
                    return Err("Code.nodes/statements: invalid Code handle".into());
                };
                let ct = super::code::code_nodes_in(s, code);
                super::run::write_value_for_host(s, stages, ret_ty, &ct)
            })
        });
        return true;
    }
    if some == wk.code_tokens {
        let _ = vm.add_host_function(sym, move |vm_args| {
            let [Value::Int(h)] = vm_args else {
                return Err("Code.tokens expects (self)".into());
            };
            with_cx(|s, stages| {
                let Some(CtValue::Code(code)) = s.vm.handles().get_ref(*h) else {
                    return Err("Code.tokens: invalid Code handle".into());
                };
                let ct = super::token_stream::code_to_tokens_in(s, code);
                super::run::write_value_for_host(s, stages, ret_ty, &ct)
            })
        });
        return true;
    }
    if some == wk.code_form {
        let _ = vm.add_host_function(sym, move |vm_args| {
            let [Value::Int(h)] = vm_args else {
                return Err("Code.form expects (self)".into());
            };
            with_cx(|s, stages| {
                let Some(CtValue::Code(code)) = s.vm.handles().get_ref(*h) else {
                    return Err("Code.form: invalid Code handle".into());
                };
                let ct = super::code::code_form_in(s, code);
                super::run::write_value_for_host(s, stages, ret_ty, &ct)
            })
        });
        return true;
    }
    if some == wk.code_span {
        let _ = vm.add_fast_host_function(sym, FastHostFn::Arity1(fast_code_span), |vm_args| {
            let [Value::Int(h)] = vm_args else {
                return Err("Code.span expects (self)".into());
            };
            with_cx_site(|s, _, call_file, call_at| {
                let handles = s.vm.handles();
                let Some(CtValue::Code(code)) = handles.get_ref(*h) else {
                    return Err("Code.span: invalid Code handle".into());
                };
                let (file, start, end) = super::code::code_span_tokens_in(s, call_file, call_at, code);
                Ok(Value::Int(handles.intern(CtValue::Span { file, start, end })))
            })
        });
        return true;
    }
    if some == wk.loc_of {
        let _ = vm.add_fast_host_function(sym, FastHostFn::Arity1(fast_loc_of), |vm_args| {
            let [Value::Int(h)] = vm_args else {
                return Err("Loc.of expects (span)".into());
            };
            with_cx_site(|s, _, call_file, call_at| {
                let handles = s.vm.handles();
                let loc = match handles.get_ref(*h) {
                    Some(CtValue::Span { file, start, end }) => CtValue::Loc { file: *file, start: *start, end: *end },
                    _ => CtValue::Loc { file: call_file, start: call_at, end: call_at },
                };
                Ok(Value::Int(handles.intern(loc)))
            })
        });
        return true;
    }
    if some == wk.loc_line {
        let _ = vm.add_fast_host_function(sym, FastHostFn::Arity1(fast_loc_line), |vm_args| {
            let [Value::Int(h)] = vm_args else {
                return Err("Loc.line expects (self)".into());
            };
            with_cx(|s, _| match s.vm.handles().get_ref(*h) {
                Some(CtValue::Loc { file, start, .. } | CtValue::Span { file, start, .. }) => {
                    let line = s.sources.lexed(*file).get_line_number_from_token_index(*start) as i64 + 1;
                    Ok(Value::Int(line))
                }
                Some(CtValue::ByteSpan { line, .. }) => Ok(Value::Int(i64::from((*line).max(1)))),
                _ => Err("Loc.line: invalid Loc/Span handle".into()),
            })
        });
        return true;
    }
    if some == wk.loc_col {
        let _ = vm.add_fast_host_function(sym, FastHostFn::Arity1(fast_loc_col), |vm_args| {
            let [Value::Int(h)] = vm_args else {
                return Err("Loc.col expects (self)".into());
            };
            with_cx(|s, _| match s.vm.handles().get_ref(*h) {
                Some(CtValue::Loc { file, start, .. } | CtValue::Span { file, start, .. }) => {
                    let col = (s.sources.lexed(*file).get_column_number(*start) as i64).max(1);
                    Ok(Value::Int(col))
                }
                Some(CtValue::ByteSpan { col, .. }) => Ok(Value::Int(i64::from((*col).max(1)))),
                _ => Err("Loc.col: invalid Loc/Span handle".into()),
            })
        });
        return true;
    }
    if param_specs.len() == 1 && !param_specs[0].1 {
        let m = &wk.meta;
        if some == wk.default_can_auto {
            let _ = vm.add_fast_host_function(sym, FastHostFn::Arity1(fast_default_can_auto), |vm_args| {
                with_cx_site(|s, stages, call_file, _| {
                    let ty = arg_type(vm_args, 0)?;
                    let Some(def_tr) = s.well_known.default_trait else {
                        return Ok(Value::Int(0));
                    };
                    match can_auto_default(s, stages, call_file, def_tr, ty) {
                        Ok(holds) => Ok(Value::Int(i64::from(holds))),
                        Err(crate::comptime::fold::Stop::Wait(key)) => {
                            WAIT_KEY.with(|w| w.set(Some(key)));
                            Err("waiting for type header".into())
                        }
                        Err(_) => Ok(Value::Int(0)),
                    }
                })
            });
            return true;
        }
        if some == wk.default_is_zero {
            let _ = vm.add_fast_host_function(sym, FastHostFn::Arity1(fast_default_is_zero), |vm_args| {
                with_cx_site(|s, stages, call_file, _| {
                    let ty = arg_type(vm_args, 0)?;
                    match is_trivial_zero_default(s, stages, call_file, ty) {
                        Ok(holds) => Ok(Value::Int(i64::from(holds))),
                        Err(crate::comptime::fold::Stop::Wait(key)) => {
                            WAIT_KEY.with(|w| w.set(Some(key)));
                            Err("waiting for type header".into())
                        }
                        Err(_) => Ok(Value::Int(0)),
                    }
                })
            });
            return true;
        }
        if some == m.decl_ident {
            let _ = vm.add_fast_host_function(sym, FastHostFn::Arity1(fast_decl_ident), |vm_args| {
                let [Value::Int(h)] = vm_args else {
                    return Err("Meta.Decl.ident expects a Decl".into());
                };
                with_cx(|s, _| {
                    let handles = s.vm.handles();
                    let Some(CtValue::Decl(e)) = handles.get_ref(*h) else {
                        return Err("Meta.Decl.ident: invalid Decl handle".into());
                    };
                    let id = s.entities.get(*e).name.unwrap_or_else(|| s.stores.identifiers().intern(""));
                    Ok(Value::Int(handles.intern(CtValue::Ident(id))))
                })
            });
            return true;
        }
        if some == m.decl_kind_fn {
            let _ = vm.add_fast_host_function(sym, FastHostFn::Arity1(fast_decl_kind), |vm_args| {
                let [Value::Int(h)] = vm_args else {
                    return Err("Meta.Decl.kind expects a Decl".into());
                };
                with_cx(|s, _| {
                    let Some(CtValue::Decl(e)) = s.vm.handles().get_ref(*h) else {
                        return Err("Meta.Decl.kind: invalid Decl handle".into());
                    };
                    use crate::units::entity::EntityKind;
                    let index: i64 = match s.entities.get(*e).kind {
                        EntityKind::Function(_) => 0,
                        EntityKind::Struct | EntityKind::Union => 1,
                        EntityKind::Enum => 2,
                        EntityKind::Trait => 3,
                        EntityKind::Constant | EntityKind::Variable => 4,
                        _ => 5,
                    };
                    Ok(Value::Int(index))
                })
            });
            return true;
        }
        if some == m.decl_span {
            let _ = vm.add_fast_host_function(sym, FastHostFn::Arity1(fast_decl_span), |vm_args| {
                let [Value::Int(h)] = vm_args else {
                    return Err("Meta.Decl.span expects a Decl".into());
                };
                with_cx(|s, _| {
                    let handles = s.vm.handles();
                    let Some(CtValue::Decl(e)) = handles.get_ref(*h) else {
                        return Err("Meta.Decl.span: invalid Decl handle".into());
                    };
                    let ent = s.entities.get(*e);
                    let sp = s.sources.tree(ent.file).span(ent.node);
                    Ok(Value::Int(handles.intern(CtValue::Span {
                        file: ent.file,
                        start: sp.start_index(),
                        end: sp.end_index(),
                    })))
                })
            });
            return true;
        }
        if some == m.decl_loc {
            let _ = vm.add_fast_host_function(sym, FastHostFn::Arity1(fast_decl_loc), |vm_args| {
                let [Value::Int(h)] = vm_args else {
                    return Err("Meta.Decl.loc expects a Decl".into());
                };
                with_cx(|s, _| {
                    let handles = s.vm.handles();
                    let Some(CtValue::Decl(e)) = handles.get_ref(*h) else {
                        return Err("Meta.Decl.loc: invalid Decl handle".into());
                    };
                    let ent = s.entities.get(*e);
                    let sp = s.sources.tree(ent.file).span(ent.node);
                    Ok(Value::Int(handles.intern(CtValue::Loc {
                        file: ent.file,
                        start: sp.start_index(),
                        end: sp.end_index(),
                    })))
                })
            });
            return true;
        }
        if some == m.decl_is_public {
            let _ = vm.add_fast_host_function(sym, FastHostFn::Arity1(fast_decl_is_public), |vm_args| {
                let [Value::Int(h)] = vm_args else {
                    return Err("Meta.Decl.isPublic expects a Decl".into());
                };
                with_cx(|s, _| {
                    let Some(CtValue::Decl(e)) = s.vm.handles().get_ref(*h) else {
                        return Err("Meta.Decl.isPublic: invalid Decl handle".into());
                    };
                    Ok(Value::Int(i64::from(
                        s.entities.get(*e).visibility == crate::units::entity::Visibility::Public,
                    )))
                })
            });
            return true;
        }
        if some == m.decl_is_generic {
            let _ = vm.add_fast_host_function(sym, FastHostFn::Arity1(fast_decl_is_generic), |vm_args| {
                let [Value::Int(h)] = vm_args else {
                    return Err("Meta.Decl.isGeneric expects a Decl".into());
                };
                with_cx(|s, _| {
                    let Some(CtValue::Decl(e)) = s.vm.handles().get_ref(*h) else {
                        return Err("Meta.Decl.isGeneric: invalid Decl handle".into());
                    };
                    let is_gen = match s.entities.header(*e) {
                        Some(crate::types::header::Header::Record(rh)) => !rh.params.is_empty(),
                        Some(crate::types::header::Header::Enum(eh)) => !eh.params.is_empty(),
                        Some(crate::types::header::Header::Trait(th)) => !th.params.is_empty(),
                        Some(crate::types::header::Header::Function(fh)) => fh.has_generic_params,
                        _ => false,
                    };
                    Ok(Value::Int(i64::from(is_gen)))
                })
            });
            return true;
        }
        if some == m.decl_code {
            let _ = vm.add_fast_host_function(sym, FastHostFn::Arity1(fast_decl_code), |vm_args| {
                let [Value::Int(h)] = vm_args else {
                    return Err("Meta.Decl.code expects a Decl".into());
                };
                with_cx(|s, _| {
                    let handles = s.vm.handles();
                    let Some(CtValue::Decl(e)) = handles.get_ref(*h) else {
                        return Err("Meta.Decl.code: invalid Decl handle".into());
                    };
                    let ent = s.entities.get(*e);
                    Ok(Value::Int(handles.intern(CtValue::Code(Box::new(
                        super::value::CtCode::Node { file: ent.file, node: ent.node },
                    )))))
                })
            });
            return true;
        }
    }

    false
}

fn decode_level(val: &CtValue) -> Option<CtDiagLevel> {
    match val {
        CtValue::Variant { index, .. } => match index {
            0 => Some(CtDiagLevel::Error),
            1 => Some(CtDiagLevel::Warning),
            2 => Some(CtDiagLevel::Note),
            3 => Some(CtDiagLevel::Help),
            _ => None,
        },
        _ => None,
    }
}

fn decode_opt_span(val: &CtValue) -> Option<CtTokenSpan> {
    match val {
        CtValue::VariantOf { payload, .. } if payload.len() == 1 => super::diag::decode_ct_span(&payload[0]),
        other => super::diag::decode_ct_span(other),
    }
}

pub(crate) fn dispatch_compiler_binding(
    s: &Session,
    stages: &Stages,
    f: EntityId,
    args: &[CtValue],
    inst_binders: &[Option<TypeId>],
    inst_const_binders: &[(u16, CtValue)],
    call_file: FileId,
    call_at: TokenIndex,
) -> Result<CtValue, String> {
    let d = &s.well_known.diag;
    let some = Some(f);

    if some == s.well_known.default_can_auto {
        let [CtValue::Type(ty)] = args else {
            return Err("Default.canAuto expects a type".into());
        };
        let Some(def_tr) = s.well_known.default_trait else {
            return Ok(CtValue::Bool(false));
        };
        return match can_auto_default(s, stages, call_file, def_tr, *ty) {
            Ok(holds) => Ok(CtValue::Bool(holds)),
            Err(crate::comptime::fold::Stop::Wait(key)) => {
                WAIT_KEY.with(|w| w.set(Some(key)));
                Err("waiting for type header".into())
            }
            Err(_) => Ok(CtValue::Bool(false)),
        };
    }
    if some == s.well_known.default_is_zero {
        let [CtValue::Type(ty)] = args else {
            return Err("Default.isTrivialZero expects a type".into());
        };
        return match is_trivial_zero_default(s, stages, call_file, *ty) {
            Ok(holds) => Ok(CtValue::Bool(holds)),
            Err(crate::comptime::fold::Stop::Wait(key)) => {
                WAIT_KEY.with(|w| w.set(Some(key)));
                Err("waiting for type header".into())
            }
            Err(_) => Ok(CtValue::Bool(false)),
        };
    }
    if some == s.well_known.satisfies {
        let [CtValue::Type(ty), tr] = args else {
            return Err("satisfies expects (type, trait)".into());
        };
        let tr = match tr {
            CtValue::Function(e) => *e,
            CtValue::Type(t) => match s.types.get(*t) {
                Type::Nominal { entity, .. } => *entity,
                _ => return Err("satisfies: not a trait".into()),
            },
            _ => return Err("satisfies: not a trait".into()),
        };
        let mut folder = crate::comptime::fold::Folder::new(s, stages);
        return match crate::types::traits::satisfies_trait(&mut folder, call_file, tr, *ty) {
            Ok(holds) => Ok(CtValue::Bool(holds)),
            Err(crate::comptime::fold::Stop::Wait(key)) => {
                WAIT_KEY.with(|w| w.set(Some(key)));
                Err("waiting for a trait's members".into())
            }
            Err(_) => Ok(CtValue::Bool(false)),
        };
    }
    if some == s.well_known.member_ident
        || some == s.well_known.variant_ident
        || some == s.well_known.param_ident
    {
        let [CtValue::Record(fields)] = args else {
            return Err("ident expects a reflection descriptor record".into());
        };
        let name_id = s.stores.identifiers().intern("name");
        let Some(name_str) = fields.iter().find(|(k, _)| *k == name_id).and_then(|(_, v)| v.text()) else {
            return Err("ident: reflection descriptor missing `name` field".into());
        };
        return Ok(CtValue::Ident(s.stores.identifiers().intern(name_str)));
    }
    if some == s.well_known.ident_text {
        let [CtValue::Ident(id)] = args else {
            return Err("Ident.text expects an Ident".into());
        };
        return Ok(CtValue::Bytes(std::sync::Arc::from(
            s.stores.identifiers().get(*id).as_bytes(),
        )));
    }
    let m = &s.well_known.meta;
    if some == m.decl_of {
        let entity = match args {
            [CtValue::Type(t)] => match s.types.get(*t) {
                Type::Nominal { entity, .. } => Some(*entity),
                _ => None,
            },
            [CtValue::Function(e)] => Some(*e),
            _ => None,
        };
        return Ok(match entity {
            Some(e) => option_some(s, CtValue::Decl(e)),
            None => option_none(s),
        });
    }
    if some == m.decl_name {
        let [CtValue::Decl(e)] = args else {
            return Err("Meta.Decl.name expects a Decl".into());
        };
        let name = s.entities.get(*e).name.map_or("", |id| s.stores.identifiers().get(id));
        return Ok(CtValue::Bytes(std::sync::Arc::from(name.as_bytes())));
    }
    if some == m.decl_ident {
        let [CtValue::Decl(e)] = args else {
            return Err("Meta.Decl.ident expects a Decl".into());
        };
        let id = s.entities.get(*e).name.unwrap_or_else(|| s.stores.identifiers().intern(""));
        return Ok(CtValue::Ident(id));
    }
    if some == m.decl_kind_fn {
        let [CtValue::Decl(e)] = args else {
            return Err("Meta.Decl.kind expects a Decl".into());
        };
        let dk_ty = m.decl_kind.ok_or("Meta.Decl.kind: missing DeclKind enum")?;
        use crate::units::entity::EntityKind;
        let index = match s.entities.get(*e).kind {
            EntityKind::Function(_) => 0,
            EntityKind::Struct | EntityKind::Union => 1,
            EntityKind::Enum => 2,
            EntityKind::Trait => 3,
            EntityKind::Constant | EntityKind::Variable => 4,
            _ => 5,
        };
        return Ok(CtValue::Variant { ty: dk_ty, index });
    }
    if some == m.decl_span {
        let [CtValue::Decl(e)] = args else {
            return Err("Meta.Decl.span expects a Decl".into());
        };
        let ent = s.entities.get(*e);
        let sp = s.sources.tree(ent.file).span(ent.node);
        return Ok(CtValue::Span { file: ent.file, start: sp.start_index(), end: sp.end_index() });
    }
    if some == m.decl_loc {
        let [CtValue::Decl(e)] = args else {
            return Err("Meta.Decl.loc expects a Decl".into());
        };
        let ent = s.entities.get(*e);
        let sp = s.sources.tree(ent.file).span(ent.node);
        return Ok(CtValue::Loc { file: ent.file, start: sp.start_index(), end: sp.end_index() });
    }
    if some == m.decl_doc {
        let [CtValue::Decl(e)] = args else {
            return Err("Meta.Decl.doc expects a Decl".into());
        };
        let doc = s.entity_doc(*e).map(|d| d.raw_markdown.clone()).unwrap_or_default();
        return Ok(CtValue::Bytes(std::sync::Arc::from(doc.as_bytes())));
    }
    if some == m.decl_is_public {
        let [CtValue::Decl(e)] = args else {
            return Err("Meta.Decl.isPublic expects a Decl".into());
        };
        return Ok(CtValue::Bool(
            s.entities.get(*e).visibility == crate::units::entity::Visibility::Public,
        ));
    }
    if some == m.decl_module {
        let [CtValue::Decl(e)] = args else {
            return Err("Meta.Decl.module expects a Decl".into());
        };
        let mod_name = s.sources.get(s.entities.get(*e).file).module.as_str();
        return Ok(CtValue::Bytes(std::sync::Arc::from(mod_name.as_bytes())));
    }
    if some == m.decl_is_generic {
        let [CtValue::Decl(e)] = args else {
            return Err("Meta.Decl.isGeneric expects a Decl".into());
        };
        let is_gen = match s.entities.header(*e) {
            Some(crate::types::header::Header::Record(rh)) => !rh.params.is_empty(),
            Some(crate::types::header::Header::Enum(eh)) => !eh.params.is_empty(),
            Some(crate::types::header::Header::Trait(th)) => !th.params.is_empty(),
            Some(crate::types::header::Header::Function(fh)) => fh.has_generic_params,
            _ => false,
        };
        return Ok(CtValue::Bool(is_gen));
    }
    if some == m.decl_params {
        let [CtValue::Decl(e)] = args else {
            return Err("Meta.Decl.params expects a Decl".into());
        };
        let owner_file = s.entities.get(*e).file;
        let mut out: Vec<CtValue> = Vec::new();
        let map_stop = |stop: super::fold::Stop| match stop {
            super::fold::Stop::Wait(key) => {
                WAIT_KEY.with(|w| w.set(Some(key)));
                WAIT_SENTINEL.to_owned()
            }
            super::fold::Stop::Failed | super::fold::Stop::Generic => {
                "Meta.Decl.params: failed to build ParamDecl".to_owned()
            }
        };
        match s.entities.header(*e) {
            Some(crate::types::header::Header::Record(rh)) => {
                for p in &rh.params {
                    out.push(
                        super::meta::build_param_decl_parts(
                            s,
                            stages,
                            owner_file,
                            p.name,
                            p.ty,
                            crate::types::header::Mode::Default,
                            true,
                            false,
                            p.default.map(|n| (owner_file, n)),
                            p.where_.map(|n| (owner_file, n)),
                            p.bound,
                        )
                        .map_err(map_stop)?,
                    );
                }
            }
            Some(crate::types::header::Header::Enum(eh)) => {
                for p in &eh.params {
                    out.push(
                        super::meta::build_param_decl_parts(
                            s,
                            stages,
                            owner_file,
                            p.name,
                            p.ty,
                            crate::types::header::Mode::Default,
                            true,
                            false,
                            p.default.map(|n| (owner_file, n)),
                            p.where_.map(|n| (owner_file, n)),
                            p.bound,
                        )
                        .map_err(map_stop)?,
                    );
                }
            }
            Some(crate::types::header::Header::Trait(th)) => {
                for p in &th.params {
                    out.push(
                        super::meta::build_param_decl_parts(
                            s,
                            stages,
                            owner_file,
                            p.name,
                            p.ty,
                            crate::types::header::Mode::Default,
                            true,
                            false,
                            p.default.map(|n| (owner_file, n)),
                            p.where_.map(|n| (owner_file, n)),
                            p.bound,
                        )
                        .map_err(map_stop)?,
                    );
                }
            }
            Some(crate::types::header::Header::Function(fh)) => {
                for p in &fh.params {
                    out.push(super::meta::build_param_decl(s, stages, owner_file, p).map_err(map_stop)?);
                }
            }
            _ => {}
        }
        return Ok(CtValue::Array(out.into()));
    }
    if some == m.decl_repr {
        let [CtValue::Decl(e)] = args else {
            return Err("Meta.Decl.repr expects a Decl".into());
        };
        let items: Vec<CtValue> = match s.entities.header(*e) {
            Some(crate::types::header::Header::Record(rh)) => rh
                .repr
                .iter()
                .map(|&id| CtValue::Bytes(std::sync::Arc::from(s.stores.identifiers().get(id).as_bytes())))
                .collect(),
            Some(crate::types::header::Header::Enum(eh)) => eh
                .repr
                .iter()
                .map(|&id| CtValue::Bytes(std::sync::Arc::from(s.stores.identifiers().get(id).as_bytes())))
                .collect(),
            _ => Vec::new(),
        };
        return Ok(CtValue::Array(items.into()));
    }
    if some == m.decl_attrs {
        let [CtValue::Decl(e)] = args else {
            return Err("Meta.Decl.attrs expects a Decl".into());
        };
        let ent = s.entities.get(*e);
        return Ok(CtValue::Array(extract_node_attrs_ct(s, ent.file, ent.node).into()));
    }
    if some == m.decl_code {
        let [CtValue::Decl(e)] = args else {
            return Err("Meta.Decl.code expects a Decl".into());
        };
        let ent = s.entities.get(*e);
        return Ok(CtValue::Code(Box::new(super::value::CtCode::Node {
            file: ent.file,
            node: ent.node,
        })));
    }
    if some == m.decl_align_override {
        let [CtValue::Decl(e)] = args else {
            return Err("Meta.Decl.alignOverride expects a Decl".into());
        };
        let align = match s.entities.header(*e) {
            Some(crate::types::header::Header::Record(rh)) => rh.align,
            _ => None,
        };
        return Ok(match align {
            Some(a) => option_some(s, CtValue::Int(i128::from(a))),
            None => option_none(s),
        });
    }
    if some == m.decl_is_unsafe {
        let [CtValue::Decl(e)] = args else {
            return Err("Meta.Decl.isUnsafe expects a Decl".into());
        };
        let val = matches!(
            s.entities.header(*e),
            Some(crate::types::header::Header::Function(fh)) if fh.is_unsafe
        );
        return Ok(CtValue::Bool(val));
    }
    if some == m.decl_is_pure {
        let [CtValue::Decl(e)] = args else {
            return Err("Meta.Decl.isPure expects a Decl".into());
        };
        let val = matches!(
            s.entities.header(*e),
            Some(crate::types::header::Header::Function(fh)) if fh.pure
        );
        return Ok(CtValue::Bool(val));
    }
    if some == m.decl_traits || some == m.decl_opted_out {
        let [CtValue::Decl(e)] = args else {
            return Err("Meta.Decl.traits/optedOut expects a Decl".into());
        };
        let want_opt_out = some == m.decl_opted_out;
        let mut items: Vec<CtValue> = Vec::new();
        let push = |items: &mut Vec<CtValue>, name: &str| {
            items.push(CtValue::Bytes(std::sync::Arc::from(name.as_bytes())));
        };
        match s.entities.header(*e) {
            Some(crate::types::header::Header::Record(rh)) => {
                if !want_opt_out {
                    if rh.copy { push(&mut items, "Copy"); }
                } else {
                    if rh.no_copy { push(&mut items, "Copy"); }
                    if rh.pinned { push(&mut items, "Move"); }
                    if rh.no_send { push(&mut items, "Send"); }
                    if rh.no_sync { push(&mut items, "Sync"); }
                    if rh.no_default { push(&mut items, "Default"); }
                    for &tr in &rh.opted_out_traits {
                        if let Some(n) = s.entities.get(tr).name {
                            push(&mut items, s.stores.identifiers().get(n));
                        }
                    }
                }
            }
            Some(crate::types::header::Header::Enum(eh)) => {
                if !want_opt_out {
                    if eh.copy { push(&mut items, "Copy"); }
                } else {
                    if eh.no_copy { push(&mut items, "Copy"); }
                    if eh.pinned { push(&mut items, "Move"); }
                    if eh.no_send { push(&mut items, "Send"); }
                    if eh.no_sync { push(&mut items, "Sync"); }
                    if eh.no_default { push(&mut items, "Default"); }
                    for &tr in &eh.opted_out_traits {
                        if let Some(n) = s.entities.get(tr).name {
                            push(&mut items, s.stores.identifiers().get(n));
                        }
                    }
                }
            }
            _ => {}
        }
        return Ok(CtValue::Array(items.into()));
    }
    if some == m.decl_where_clause {
        let [CtValue::Decl(e)] = args else {
            return Err("Meta.Decl.whereClause expects a Decl".into());
        };
        let ent = s.entities.get(*e);
        let where_node = match s.entities.header(*e) {
            Some(crate::types::header::Header::Function(fh)) => fh.where_.first().copied(),
            Some(crate::types::header::Header::Extension { where_, .. }) => *where_,
            _ => None,
        };
        return Ok(match where_node {
            Some(n) => option_some(
                s,
                CtValue::Code(Box::new(super::value::CtCode::Node { file: ent.file, node: n })),
            ),
            None => option_none(s),
        });
    }
    if some == m.decl_package {
        let [CtValue::Decl(e)] = args else {
            return Err("Meta.Decl.package expects a Decl".into());
        };
        let file = s.entities.get(*e).file;
        let src_file = s.sources.get(file);
        let pkg_name = s.sources.package_name(src_file.package);
        let ids = s.stores.identifiers();
        return Ok(CtValue::Record(std::sync::Arc::from([
            (ids.intern("name"), CtValue::Bytes(std::sync::Arc::from(pkg_name.as_bytes()))),
            (ids.intern("path"), CtValue::Bytes(std::sync::Arc::from(src_file.text.id().as_bytes()))),
            (ids.intern("license"), CtValue::Bytes(std::sync::Arc::from(&b""[..]))),
            (ids.intern("grants"), CtValue::Array(std::sync::Arc::from([]))),
            (ids.intern("usedAt"), option_none(s)),
        ])));
    }
    if some == m.sig_params_type {
        let [CtValue::Record(fields)] = args else {
            return Err("Meta.Signature.paramsType expects a Signature".into());
        };
        let ids = s.stores.identifiers();
        let params_id = ids.intern("params");
        let name_id = ids.intern("name");
        let type_id = ids.intern("type");
        let Some(CtValue::Array(params)) = fields.iter().find(|(k, _)| *k == params_id).map(|(_, v)| v) else {
            return Err("Meta.Signature.paramsType: missing params".into());
        };
        let mut elems = Vec::with_capacity(params.len());
        let mut names = Vec::with_capacity(params.len());
        for p in params.iter() {
            if let CtValue::Record(pf) = p {
                let pty = pf
                    .iter()
                    .find(|(k, _)| *k == type_id)
                    .and_then(|(_, v)| match v {
                        CtValue::Type(t) => Some(*t),
                        _ => None,
                    })
                    .unwrap_or_else(|| s.types.unit());
                let pname = pf
                    .iter()
                    .find(|(k, _)| *k == name_id)
                    .and_then(|(_, v)| v.text())
                    .unwrap_or_default();
                elems.push(pty);
                names.push(ids.intern(&pname));
            }
        }
        let tuple_ty = s.types.intern(Type::Tuple {
            elems: elems.into_boxed_slice(),
            names: names.into_boxed_slice(),
        });
        return Ok(CtValue::Type(tuple_ty));
    }
    if some == m.sig_param_names {
        let [CtValue::Record(fields)] = args else {
            return Err("Meta.Signature.paramNames expects a Signature".into());
        };
        let ids = s.stores.identifiers();
        let params_id = ids.intern("params");
        let name_id = ids.intern("name");
        let Some(CtValue::Array(params)) = fields.iter().find(|(k, _)| *k == params_id).map(|(_, v)| v) else {
            return Err("Meta.Signature.paramNames: missing params".into());
        };
        let names: Vec<CtValue> = params
            .iter()
            .filter_map(|p| match p {
                CtValue::Record(pf) => pf
                    .iter()
                    .find(|(k, _)| *k == name_id)
                    .and_then(|(_, v)| v.text())
                    .map(|t| CtValue::Bytes(std::sync::Arc::from(t.as_bytes()))),
                _ => None,
            })
            .collect();
        return Ok(CtValue::Array(names.into()));
    }
    if some == m.event_body || some == m.event_facts {
        let [CtValue::Decl(e)] = args else {
            return Err("Meta.body/facts expects a Checked handle".into());
        };
        return Ok(CtValue::Decl(*e));
    }
    if some == m.event_locals {
        let [CtValue::Decl(e)] = args else {
            return Err("Meta.locals expects a Checked handle".into());
        };
        let ent = s.entities.get(*e);
        let tree = s.sources.tree(ent.file);
        let lex = s.sources.lexed(ent.file);
        let ids = s.stores.identifiers();
        let mut out = Vec::new();
        let mut stack = vec![ent.node];
        while let Some(cur) = stack.pop() {
            if matches!(tree.kind(cur), crate::syntax::NodeKind::Var | crate::syntax::NodeKind::Const)
                && cur != ent.node
            {
                let name_node = tree.child(cur, 1);
                let name_str = tree
                    .token(name_node)
                    .map(|tok| lex.get_token_text(tok))
                    .unwrap_or_default();
                let sp = tree.span(cur);
                let span_val = CtValue::Span {
                    file: ent.file,
                    start: sp.start_index(),
                    end: sp.end_index(),
                };
                out.push(CtValue::Record(std::sync::Arc::from([
                    (ids.intern("name"), CtValue::Bytes(std::sync::Arc::from(name_str.as_bytes()))),
                    (ids.intern("ident"), CtValue::Ident(ids.intern(&name_str))),
                    (ids.intern("type"), CtValue::Type(s.types.unit())),
                    (ids.intern("span"), span_val),
                    (ids.intern("isMutable"), CtValue::Bool(tree.kind(cur) == crate::syntax::NodeKind::Var)),
                ])));
            }
            for child in tree.nodes(cur) {
                stack.push(child);
            }
        }
        return Ok(CtValue::Array(out.into()));
    }
    if some == m.body_node_count {
        let [CtValue::Decl(e)] = args else {
            return Err("Meta.Body.nodeCount expects a Body".into());
        };
        let ent = s.entities.get(*e);
        let tree = s.sources.tree(ent.file);
        let mut count = 0u32;
        let mut stack = vec![ent.node];
        while let Some(cur) = stack.pop() {
            count = count.saturating_add(1);
            for child in tree.nodes(cur) {
                stack.push(child);
            }
        }
        return Ok(CtValue::Int(i128::from(count)));
    }
    if some == m.body_code {
        let [CtValue::Decl(e)] = args else {
            return Err("Meta.Body.code expects a Body".into());
        };
        let ent = s.entities.get(*e);
        return Ok(CtValue::Code(Box::new(super::value::CtCode::Node {
            file: ent.file,
            node: ent.node,
        })));
    }
    if some == m.body_tree {
        let [CtValue::Decl(e)] = args else {
            return Err("Meta.Body.tree expects a Body".into());
        };
        let ent = s.entities.get(*e);
        let name = ent.name.map_or("<anon>", |id| s.stores.identifiers().get(id));
        let text = format!("Body({name})");
        return Ok(CtValue::Bytes(std::sync::Arc::from(text.as_bytes())));
    }
    if some == m.facts_has {
        let [CtValue::Decl(e), fact_val] = args else {
            return Err("Meta.Facts.has expects (Facts, Fact)".into());
        };
        let tag = match fact_val {
            CtValue::Variant { index, .. } => *index,
            CtValue::Int(i) => *i as u32,
            _ => 0,
        };
        let holds = match s.entities.header(*e) {
            Some(crate::types::header::Header::Function(fh)) => match tag {
                // 0: allocates, 1: io, 2: suspends, 3: usesContext, 4: mayNotReturn
                0 => fh.cost.as_ref().is_some_and(|c| c.alloc.is_some_and(|a| a > 0)),
                3 => !fh.contextless,
                4 => fh.result.is_some_and(|r| r == s.types.never()),
                _ => false,
            },
            _ => false,
        };
        return Ok(CtValue::Bool(holds));
    }
    if some == m.facts_why {
        let [CtValue::Decl(_), _] = args else {
            return Err("Meta.Facts.why expects (Facts, Fact)".into());
        };
        return Ok(option_none(s));
    }
    if some == m.ir_text {
        let [CtValue::Decl(e)] = args else {
            return Err("Meta.Ir.text expects an Ir handle".into());
        };
        let name = s.entities.get(*e).name.map_or("<anon>", |id| s.stores.identifiers().get(id));
        let text = format!("func @{name}");
        return Ok(CtValue::Bytes(std::sync::Arc::from(text.as_bytes())));
    }
    if some == m.decl_has || some == m.member_has {
        return Ok(CtValue::Bool(false));
    }
    if some == m.decl_tag || some == m.member_tag {
        return Ok(option_none(s));
    }
    if some == m.body_calls || some == m.body_members || some == m.all_items {
        return Ok(CtValue::Array(std::sync::Arc::from([])));
    }
    if some == m.body_map || some == m.body_map_blocks {
        let Some(CtValue::Decl(e)) = args.first() else {
            return Err("Meta.Body.map expects a Body".into());
        };
        let ent = s.entities.get(*e);
        return Ok(CtValue::Code(Box::new(super::value::CtCode::Node {
            file: ent.file,
            node: ent.node,
        })));
    }
    if some == m.call_node_args {
        return Ok(CtValue::Array(std::sync::Arc::from([])));
    }
    if some == m.member_node_name_span {
        return Ok(CtValue::Span {
            file: call_file,
            start: call_at,
            end: call_at,
        });
    }
    let b = &s.well_known.build;
    if some == b.args_list {
        let [CtValue::Record(fields), name_val] = args else {
            return Err("Build.Args.list expects (Args, str)".into());
        };
        let Some(name) = name_val.text() else {
            return Err("Build.Args.list: expected str name".into());
        };
        let raw_id = s.stores.identifiers().intern("raw");
        let Some(CtValue::Array(raw)) = fields.iter().find(|(k, _)| *k == raw_id).map(|(_, v)| v) else {
            return Ok(option_none(s));
        };
        let prefix = format!("--{name}=");
        for item in raw.iter() {
            if let Some(txt) = item.text()
                && let Some(rest) = txt.strip_prefix(&prefix)
            {
                let parts: Vec<CtValue> = rest
                    .split(',')
                    .map(|p| CtValue::Bytes(std::sync::Arc::from(p.as_bytes())))
                    .collect();
                return Ok(option_some(s, CtValue::Array(parts.into())));
            }
        }
        return Ok(option_none(s));
    }
    if some == b.result_symbols {
        return Ok(CtValue::Array(std::sync::Arc::from([])));
    }
    if some == b.artifact_run {
        let [CtValue::Record(fields), args_val] = args else {
            return Err("Build.Artifact.run expects (Artifact, Slice(str))".into());
        };
        let path_id = s.stores.identifiers().intern("path");
        let Some(path) = fields.iter().find(|(k, _)| *k == path_id).and_then(|(_, v)| v.text()) else {
            return Err("Build.Artifact.run: missing path".into());
        };
        let mut cmd = std::process::Command::new(&path);
        if let CtValue::Array(items) = args_val {
            for item in items.iter() {
                if let Some(arg) = item.text() {
                    cmd.arg(arg);
                }
            }
        }
        let output = cmd.output().map_err(|e| format!("Build.Artifact.run failed: {e}"))?;
        return Ok(CtValue::Bytes(std::sync::Arc::from(output.stdout)));
    }
    if m.event_decl.contains(&f) {
        let [CtValue::Decl(e)] = args else {
            return Err("Meta.decl expects an event handle".into());
        };
        return Ok(CtValue::Decl(*e));
    }
    if m.event_value.contains(&f) {
        let [CtValue::Decl(e)] = args else {
            return Err("Meta.value expects an event handle".into());
        };
        let ent = s.entities.get(*e);
        return Ok(CtValue::Code(Box::new(super::value::CtCode::Node {
            file: ent.file,
            node: ent.node,
        })));
    }
    if m.event_type.contains(&f) {
        let [CtValue::Decl(e)] = args else {
            return Err("Meta.type expects an event handle".into());
        };
        let ty = s.types.intern(Type::Nominal {
            entity: *e,
            args: Box::new([]),
        });
        return Ok(CtValue::Type(ty));
    }
    if m.event_info.contains(&f) {
        let [CtValue::Decl(e)] = args else {
            return Err("Meta.info expects an event handle".into());
        };
        let ty = s.types.intern(Type::Nominal {
            entity: *e,
            args: Box::new([]),
        });
        return match super::run::type_record(s, stages, ty) {
            Ok(addr) => Ok(CtValue::Ptr(super::value::CtPtr::Vm(addr))),
            Err(super::run::NoRecord::Wait(key)) => {
                WAIT_KEY.with(|w| w.set(Some(key)));
                Err(WAIT_SENTINEL.to_owned())
            }
            Err(super::run::NoRecord::Failed(why)) => Err(why),
        };
    }
    if m.event_members.contains(&f) {
        let [CtValue::Decl(e)] = args else {
            return Err("Meta.members expects an event handle".into());
        };
        let count = match s.entities.header(*e) {
            Some(crate::types::header::Header::Record(rh)) => rh.fields.len(),
            Some(crate::types::header::Header::Enum(eh)) => eh.variants.len(),
            _ => 0,
        };
        let items: Vec<CtValue> = (0..count)
            .map(|i| CtValue::MemberDecl { owner: *e, index: i as u32 })
            .collect();
        return Ok(CtValue::Array(items.into()));
    }
    if m.event_sig.contains(&f) {
        let [CtValue::Decl(e)] = args else {
            return Err("Meta.sig expects an event handle".into());
        };
        let Some(crate::types::header::Header::Function(fh)) = s.entities.header(*e) else {
            return Err("Meta.sig: declaration is not a function".into());
        };
        return super::meta::build_signature(s, stages, s.entities.get(*e).file, fh)
            .map_err(|stop| match stop {
                super::fold::Stop::Wait(key) => {
                    WAIT_KEY.with(|w| w.set(Some(key)));
                    WAIT_SENTINEL.to_owned()
                }
                super::fold::Stop::Failed | super::fold::Stop::Generic => {
                    "Meta.sig: failed to build signature".into()
                }
            });
    }
    if some == m.event_size || some == m.event_align {
        let [CtValue::Decl(e)] = args else {
            return Err("Meta.size/align expects a Sized handle".into());
        };
        let ty = s.types.intern(Type::Nominal {
            entity: *e,
            args: Box::new([]),
        });
        let sizer = crate::types::layout::Sizer::eager(s, stages);
        let ir = sizer.ir(ty).map_err(|_| "Meta.size/align: type has no layout".to_owned())?;
        let layout = dark_lang_dil::parser::ir::layout::layout_for(s.rules, s.vm.context(), ir)
            .ok_or_else(|| "Meta.size/align: layout unavailable".to_owned())?;
        let val = if some == m.event_size { layout.size } else { layout.align };
        return Ok(CtValue::Int(i128::from(val)));
    }
    if some == m.member_name {
        let [CtValue::MemberDecl { owner, index }] = args else {
            return Err("Meta.MemberDecl.name expects a MemberDecl".into());
        };
        let name_id = match s.entities.header(*owner) {
            Some(crate::types::header::Header::Record(rh)) => rh.fields.get(*index as usize).map(|f| f.name),
            Some(crate::types::header::Header::Enum(eh)) => eh.variants.get(*index as usize).map(|v| v.name),
            _ => None,
        };
        let name = name_id.map_or("", |id| s.stores.identifiers().get(id));
        return Ok(CtValue::Bytes(std::sync::Arc::from(name.as_bytes())));
    }
    if some == m.member_ident {
        let [CtValue::MemberDecl { owner, index }] = args else {
            return Err("Meta.MemberDecl.ident expects a MemberDecl".into());
        };
        let name_id = match s.entities.header(*owner) {
            Some(crate::types::header::Header::Record(rh)) => rh.fields.get(*index as usize).map(|f| f.name),
            Some(crate::types::header::Header::Enum(eh)) => eh.variants.get(*index as usize).map(|v| v.name),
            _ => None,
        };
        let id = name_id.unwrap_or_else(|| s.stores.identifiers().intern(""));
        return Ok(CtValue::Ident(id));
    }
    if some == m.member_type {
        let [CtValue::MemberDecl { owner, index }] = args else {
            return Err("Meta.MemberDecl.type expects a MemberDecl".into());
        };
        let ty = match s.entities.header(*owner) {
            Some(crate::types::header::Header::Record(rh)) => rh
                .fields
                .get(*index as usize)
                .map(|f| f.ty)
                .unwrap_or_else(|| s.types.unit()),
            Some(crate::types::header::Header::Enum(eh)) => match eh.variants.get(*index as usize) {
                Some(v) if v.payload.len() == 1 => v.payload[0],
                Some(v) if v.payload.len() > 1 => s.types.intern(Type::Tuple {
                    elems: v.payload.clone().into(),
                    names: Box::new([]),
                }),
                _ => s.types.unit(),
            },
            _ => s.types.unit(),
        };
        return Ok(CtValue::Type(ty));
    }
    if some == m.member_span {
        let [CtValue::MemberDecl { owner, index }] = args else {
            return Err("Meta.MemberDecl.span expects a MemberDecl".into());
        };
        let (file, node) = member_cst_node(s, *owner, *index).unwrap_or_else(|| {
            let ent = s.entities.get(*owner);
            (ent.file, ent.node)
        });
        let sp = s.sources.tree(file).span(node);
        return Ok(CtValue::Span { file, start: sp.start_index(), end: sp.end_index() });
    }
    if some == m.member_offset {
        let [CtValue::MemberDecl { owner, index }] = args else {
            return Err("Meta.MemberDecl.offset expects a MemberDecl".into());
        };
        let ty = s.types.intern(Type::Nominal {
            entity: *owner,
            args: Box::new([]),
        });
        let sizer = crate::types::layout::Sizer::eager(s, stages);
        let off = sizer.ir(ty).ok().and_then(|ir| {
            let offs = dark_lang_dil::parser::ir::layout::bit_offsets_for(s.rules, s.vm.context(), ir)?;
            offs.get(*index as usize).map(|&b| b / 8)
        });
        return Ok(match off {
            Some(o) => option_some(s, CtValue::Int(i128::from(o))),
            None => option_none(s),
        });
    }
    if some == m.member_doc {
        let [CtValue::MemberDecl { owner, index }] = args else {
            return Err("Meta.MemberDecl.doc expects a MemberDecl".into());
        };
        let text = member_cst_node(s, *owner, *index)
            .and_then(|(f, n)| {
                crate::doc::extract::extract_node_doc(s.sources.lexed(f), s.sources.tree(f), &s.common, None, n)
                    .map(|b| b.raw_markdown.trim().to_owned())
            })
            .unwrap_or_default();
        return Ok(CtValue::Bytes(std::sync::Arc::from(text.as_bytes())));
    }
    if some == m.member_is_public {
        let [CtValue::MemberDecl { owner, index }] = args else {
            return Err("Meta.MemberDecl.isPublic expects a MemberDecl".into());
        };
        let pub_flag = match s.entities.header(*owner) {
            Some(crate::types::header::Header::Record(rh)) => rh
                .fields
                .get(*index as usize)
                .is_none_or(|f| matches!(f.visibility, crate::comptime::value::CtVisibility::Public)),
            _ => true,
        };
        return Ok(CtValue::Bool(pub_flag));
    }
    if some == m.member_is_using {
        let [CtValue::MemberDecl { owner, index }] = args else {
            return Err("Meta.MemberDecl.isUsing expects a MemberDecl".into());
        };
        let val = match s.entities.header(*owner) {
            Some(crate::types::header::Header::Record(rh)) => {
                rh.fields.get(*index as usize).is_some_and(|f| f.using)
            }
            _ => false,
        };
        return Ok(CtValue::Bool(val));
    }
    if some == m.member_is_comptime {
        let [CtValue::MemberDecl { owner, index }] = args else {
            return Err("Meta.MemberDecl.isComptime expects a MemberDecl".into());
        };
        let val = match s.entities.header(*owner) {
            Some(crate::types::header::Header::Record(rh)) => {
                rh.fields.get(*index as usize).is_some_and(|f| f.compile_time)
            }
            _ => false,
        };
        return Ok(CtValue::Bool(val));
    }
    if some == m.member_mode {
        let [CtValue::MemberDecl { owner, index }] = args else {
            return Err("Meta.MemberDecl.mode expects a MemberDecl".into());
        };
        let mode_idx = match s.entities.header(*owner) {
            Some(crate::types::header::Header::Record(rh)) => match rh.fields.get(*index as usize).map(|f| f.mode) {
                Some(crate::types::header::Mode::Inout) => 1,
                Some(crate::types::header::Mode::Out) => 2,
                Some(crate::types::header::Mode::Move) => 3,
                _ => 0,
            },
            _ => 0,
        };
        let mode_ty = s
            .well_known
            .meta
            .param_decl
            .and_then(|e| match s.entities.header(e) {
                Some(crate::types::header::Header::Record(rh)) => {
                    let mid = s.stores.identifiers().intern("mode");
                    rh.fields.iter().find(|f| f.name == mid).and_then(|f| match s.types.get(f.ty) {
                        Type::Nominal { entity, .. } => Some(*entity),
                        _ => None,
                    })
                }
                _ => None,
            })
            .unwrap_or(EntityId::INVALID);
        return Ok(CtValue::Variant { ty: mode_ty, index: mode_idx });
    }
    if some == m.member_default_code {
        let [CtValue::MemberDecl { owner, index }] = args else {
            return Err("Meta.MemberDecl.defaultCode expects a MemberDecl".into());
        };
        let owner_file = s.entities.get(*owner).file;
        let def = match s.entities.header(*owner) {
            Some(crate::types::header::Header::Record(rh)) => rh
                .fields
                .get(*index as usize)
                .and_then(|f| f.default.map(|n| (f.default_file.unwrap_or(owner_file), n))),
            _ => None,
        };
        return Ok(match def {
            Some((file, node)) => option_some(
                s,
                CtValue::Code(Box::new(super::value::CtCode::Node { file, node })),
            ),
            None => option_none(s),
        });
    }
    if some == m.member_discriminant {
        let [CtValue::MemberDecl { owner, index }] = args else {
            return Err("Meta.MemberDecl.discriminant expects a MemberDecl".into());
        };
        let disc = match s.entities.header(*owner) {
            Some(crate::types::header::Header::Enum(eh)) => eh.variants.get(*index as usize).map(|v| v.tag),
            _ => None,
        };
        return Ok(match disc {
            Some(d) => option_some(s, CtValue::Int(d)),
            None => option_none(s),
        });
    }
    if some == m.member_payload_types {
        let [CtValue::MemberDecl { owner, index }] = args else {
            return Err("Meta.MemberDecl.payloadTypes expects a MemberDecl".into());
        };
        let items: Vec<CtValue> = match s.entities.header(*owner) {
            Some(crate::types::header::Header::Enum(eh)) => eh
                .variants
                .get(*index as usize)
                .map(|v| v.payload.iter().map(|&t| CtValue::Type(t)).collect())
                .unwrap_or_default(),
            _ => Vec::new(),
        };
        return Ok(CtValue::Array(items.into()));
    }
    if some == m.member_attrs {
        let [CtValue::MemberDecl { owner, index }] = args else {
            return Err("Meta.MemberDecl.attrs expects a MemberDecl".into());
        };
        let items = member_cst_node(s, *owner, *index)
            .map(|(f, n)| extract_node_attrs_ct(s, f, n))
            .unwrap_or_default();
        return Ok(CtValue::Array(items.into()));
    }
    if some == d.new {
        let [lv, mv] = args else {
            return Err("Diag.new expects (level, msg)".into());
        };
        let level = decode_level(lv).ok_or("Diag.new: invalid Level")?;
        let msg = mv.text().ok_or("Diag.new: expected str message")?;
        return Ok(CtValue::Diag(Box::new(super::diag::new_ct_diag(level, msg))));
    }
    if some == d.at {
        let [CtValue::Diag(diag), sv] = args else {
            return Err("Diag.at expects (self, span)".into());
        };
        let sp = super::diag::decode_ct_span(sv).ok_or("Diag.at: expected Span")?;
        let mut next = (**diag).clone();
        next.primary = Some(sp);
        return Ok(CtValue::Diag(Box::new(next)));
    }
    if some == d.code {
        let [CtValue::Diag(diag), cv] = args else {
            return Err("Diag.code expects (self, code)".into());
        };
        let code = cv.text().ok_or("Diag.code: expected str")?;
        let mut next = (**diag).clone();
        next.code = Some(Arc::from(code));
        return Ok(CtValue::Diag(Box::new(next)));
    }
    if some == d.label {
        let [CtValue::Diag(diag), sv, tv] = args else {
            return Err("Diag.label expects (self, span, text)".into());
        };
        let sp = super::diag::decode_ct_span(sv).ok_or("Diag.label: expected Span")?;
        let text = tv.text().ok_or("Diag.label: expected str")?;
        let mut next = (**diag).clone();
        next.labels.push((sp, Arc::from(text)));
        return Ok(CtValue::Diag(Box::new(next)));
    }
    if some == d.note {
        let [CtValue::Diag(diag), tv] = args else {
            return Err("Diag.note expects (self, text)".into());
        };
        let text = tv.text().ok_or("Diag.note: expected str")?;
        let mut next = (**diag).clone();
        next.notes.push(Arc::from(text));
        return Ok(CtValue::Diag(Box::new(next)));
    }
    if some == d.help {
        let [CtValue::Diag(diag), tv] = args else {
            return Err("Diag.help expects (self, text)".into());
        };
        let text = tv.text().ok_or("Diag.help: expected str")?;
        let mut next = (**diag).clone();
        next.helps.push(Arc::from(text));
        return Ok(CtValue::Diag(Box::new(next)));
    }
    if some == d.fix {
        let [CtValue::Diag(diag), sv, rv, mv] = args else {
            return Err("Diag.fix expects (self, span, replacement, message)".into());
        };
        let sp = super::diag::decode_ct_span(sv).ok_or("Diag.fix: expected Span")?;
        let rep = rv.text().ok_or("Diag.fix: expected str replacement")?;
        let msg = mv.text().ok_or("Diag.fix: expected str message")?;
        let mut next = (**diag).clone();
        next.fixes.push((sp, Arc::from(rep), Arc::from(msg)));
        return Ok(CtValue::Diag(Box::new(next)));
    }
    if some == d.emit {
        let [CtValue::Diag(diag)] = args else {
            return Err("Diag.emit expects (self)".into());
        };
        EMITTED_DIAGS.with(|buf| {
            buf.borrow_mut().push(EmittedDiag {
                fallback_file: call_file,
                fallback_at: call_at,
                diag: (**diag).clone(),
            });
        });
        return Ok(CtValue::Tuple(std::sync::Arc::from([])));
    }
    if some == d.meta_report {
        if args.len() < 2 {
            return Err("Meta.report expects at least (level, msg)".into());
        }
        let level = decode_level(&args[0]).ok_or("Meta.report: invalid Level")?;
        let msg = args[1].text().ok_or("Meta.report: expected str message")?;
        let mut diag = super::diag::new_ct_diag(level, msg);
        if let Some(av) = args.get(2)
            && let Some(sp) = decode_opt_span(av)
        {
            diag.primary = Some(sp);
        }
        EMITTED_DIAGS.with(|buf| {
            buf.borrow_mut().push(EmittedDiag {
                fallback_file: call_file,
                fallback_at: call_at,
                diag,
            });
        });
        return Ok(CtValue::Tuple(std::sync::Arc::from([])));
    }
    if super::target::is_target_binding(s, f) {
        return match super::target::eval_target_binding(s, stages, f, args, true) {
            Ok(Some(v)) => Ok(v),
            Ok(None) => Err("target binding returned None".into()),
            Err(super::fold::Stop::Wait(k)) => {
                WAIT_KEY.with(|w| w.set(Some(k)));
                Err(WAIT_SENTINEL.to_owned())
            }
            Err(_) => Err("target binding evaluation failed".into()),
        };
    }

    if let Some(res) = dispatch_token_stream_binding(s, f, args) {
        return res;
    }
    if let Some(res) = dispatch_schema_binding(s, stages, f, args, inst_binders, inst_const_binders, call_file) {
        return res;
    }

    let wk = &s.well_known;
    if some == wk.loc_of {
        return match args {
            [CtValue::Span { file, start, end }] => Ok(CtValue::Loc { file: *file, start: *start, end: *end }),
            [_] => Ok(CtValue::Loc { file: call_file, start: call_at, end: call_at }),
            _ => Err("Loc.of expects (span)".into()),
        };
    }
    if some == wk.loc_file {
        return match args {
            [CtValue::Loc { file, .. } | CtValue::Span { file, .. }] => {
                let path = s.sources.get(*file).text.id();
                Ok(CtValue::Bytes(Arc::from(path.as_bytes())))
            }
            [CtValue::ByteSpan { file, .. }] => {
                let path = file.map(|f| s.sources.get(f).text.id()).unwrap_or("");
                Ok(CtValue::Bytes(Arc::from(path.as_bytes())))
            }
            _ => Err("Loc.file expects (self)".into()),
        };
    }
    if some == wk.loc_line {
        return match args {
            [CtValue::Loc { file, start, .. } | CtValue::Span { file, start, .. }] => {
                let line = s.sources.lexed(*file).get_line_number_from_token_index(*start) as i128 + 1;
                Ok(CtValue::Int(line))
            }
            [CtValue::ByteSpan { line, .. }] => Ok(CtValue::Int(i128::from((*line).max(1)))),
            _ => Err("Loc.line expects (self)".into()),
        };
    }
    if some == wk.loc_col {
        return match args {
            [CtValue::Loc { file, start, .. } | CtValue::Span { file, start, .. }] => {
                let col = (s.sources.lexed(*file).get_column_number(*start) as i128).max(1);
                Ok(CtValue::Int(col))
            }
            [CtValue::ByteSpan { col, .. }] => Ok(CtValue::Int(i128::from((*col).max(1)))),
            _ => Err("Loc.col expects (self)".into()),
        };
    }
    if some == wk.code_parse {
        let [sv] = args else {
            return Err("Code.parse expects (Slice(u8))".into());
        };
        let src = sv.as_str().ok_or("Code.parse: expected UTF-8 bytes")?;
        return parse_code_fragment(s, stages, call_file, src, "Code.parse");
    }
    if some == wk.token_stream.to_code {
        let [CtValue::TokenStream(stream)] = args else {
            return Err("TokenStream.toCode expects (self)".into());
        };
        if stream.is_empty() {
            return Ok(CtValue::Code(Box::new(super::value::CtCode::Empty)));
        }
        let src = super::token_stream::render_token_stream_for_code(s, stream);
        return parse_code_fragment(s, stages, call_file, &src, "TokenStream.toCode");
    }
    if some == wk.code_span {
        return match args {
            [CtValue::Code(code)] => {
                let (file, start, end) = super::code::code_span_tokens_in(s, call_file, call_at, code);
                Ok(CtValue::Span { file, start, end })
            }
            _ => Err("Code.span expects (self)".into()),
        };
    }
    if some == wk.code_text {
        return match args {
            [CtValue::Code(code)] => {
                let text = super::code::code_source_str_in(s, code);
                Ok(CtValue::Bytes(Arc::from(text.as_bytes())))
            }
            _ => Err("Code.text expects (self)".into()),
        };
    }
    if some == wk.code_kind {
        return match args {
            [CtValue::Code(code)] => Ok(super::code::code_kind_in(s, code)),
            _ => Err("Code.kind expects (self)".into()),
        };
    }
    if some == wk.code_nodes || some == wk.code_statements {
        return match args {
            [CtValue::Code(code)] => Ok(super::code::code_nodes_in(s, code)),
            _ => Err("Code.nodes/statements expects (self)".into()),
        };
    }
    if some == wk.code_tokens {
        return match args {
            [CtValue::Code(code)] => Ok(super::token_stream::code_to_tokens_in(s, code)),
            _ => Err("Code.tokens expects (self)".into()),
        };
    }
    if some == wk.code_form {
        return match args {
            [CtValue::Code(code)] => Ok(super::code::code_form_in(s, code)),
            _ => Err("Code.form expects (self)".into()),
        };
    }

    Err(format!("unsupported VM compiler binding entity {:?}", f))
}

fn can_auto_default(
    s: &Session,
    stages: &Stages,
    call_file: FileId,
    def_tr: EntityId,
    ty: TypeId,
) -> Result<bool, crate::comptime::fold::Stop> {
    use crate::comptime::fold::Stop;
    use crate::types::header::{Header, Mode};
    use crate::units::entity::EntityKind;
    use crate::units::{EntityStage, UnitId};

    let mut folder = crate::comptime::fold::Folder::new(s, stages);
    match s.types.get(ty).clone() {
        Type::Array { elem, .. } => crate::types::traits::satisfies_trait(&mut folder, call_file, def_tr, elem),
        Type::Tuple { elems, .. } => {
            for &e in elems.iter() {
                if !crate::types::traits::satisfies_trait(&mut folder, call_file, def_tr, e)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        Type::Nominal { entity, args } => {
            if Some(entity) == s.well_known.slice
                || Some(entity) == s.well_known.option
                || Some(entity) == s.well_known.vec
                || Some(entity) == s.well_known.char_type
            {
                return Ok(false);
            }
            if let Some(wk) = s.well_known.default_string
                && let Some(Header::Constant(CtValue::Type(str_ty))) = s.entities.header(wk)
                && *str_ty == ty
            {
                return Ok(false);
            }
            if s.entities.get(entity).kind == EntityKind::Union {
                let sizer = crate::types::layout::Sizer::new(s, stages);
                return match sizer.all_bits_valid(ty) {
                    Ok(valid) => Ok(valid),
                    Err(crate::types::layout::SizeStop::Wait(k)) => Err(Stop::Wait(k)),
                    Err(_) => Ok(false),
                };
            }
            if s.entities.get(entity).kind != EntityKind::Struct {
                return Ok(false);
            }
            let hkey = stages.key(UnitId::Entity(entity), EntityStage::Header);
            match stages.status(hkey) {
                (true, _) => {}
                (false, false) => return Err(Stop::Wait(hkey)),
                (false, true) => return Ok(false),
            }
            let Some(Header::Record(h)) = s.entities.header(entity) else {
                return Ok(false);
            };
            let c = &s.common;
            if h.no_default
                || !h.invariants.is_empty()
                || h.variant == Some(c.opaque)
                || h.variant == Some(c.comptime)
            {
                return Ok(false);
            }
            let resolved = s.resolve_record_fields_cached(stages, entity, &args, h)?;
            for f in resolved.iter() {
                if f.compile_time {
                    continue;
                }
                if f.mode != Mode::Default {
                    return Ok(false);
                }
                if f.default.is_some() || f.default_val.is_some() {
                    continue;
                }
                let fty = crate::types::subst::subst(s, f.ty, entity, &args);
                if !crate::types::traits::satisfies_trait(&mut folder, call_file, def_tr, fty)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn is_trivial_zero_default(
    s: &Session,
    stages: &Stages,
    call_file: FileId,
    root_ty: TypeId,
) -> Result<bool, crate::comptime::fold::Stop> {
    use crate::comptime::fold::Stop;
    use crate::types::header::{Header, Mode};
    use crate::units::entity::EntityKind;
    use crate::units::{EntityStage, UnitId};

    let def_tr_ty = s
        .well_known
        .default_trait
        .map(|e| s.entities.nominal_type(e, &s.types));
    let default_id = s.stores.identifiers().intern("default");
    let mut folder = crate::comptime::fold::Folder::new(s, stages);
    let mut seen = smallvec::SmallVec::<[TypeId; 16]>::new();
    let mut work = smallvec::SmallVec::<[TypeId; 8]>::new();
    work.push(root_ty);
    while let Some(ty) = work.pop() {
        if seen.contains(&ty) {
            continue;
        }
        seen.push(ty);
        match s.types.get(ty).clone() {
            Type::Int { scalable: false, .. }
            | Type::Index { .. }
            | Type::Float { scalable: false, .. }
            | Type::Mask { scalable: false, .. }
            | Type::Unit => {}
            Type::Array { elem, .. } => work.push(elem),
            Type::Tuple { elems, .. } => work.extend(elems.iter().copied()),
            Type::Nominal { entity, args } => {
                if Some(entity) == s.well_known.char_type || Some(entity) == s.well_known.slice {
                    continue;
                }
                if let Some(wk) = s.well_known.default_string
                    && let Some(Header::Constant(CtValue::Type(str_ty))) = s.entities.header(wk)
                    && *str_ty == ty
                {
                    continue;
                }
                if s.entities.get(entity).kind == EntityKind::Union {
                    let sizer = crate::types::layout::Sizer::new(s, stages);
                    match sizer.all_bits_valid(ty) {
                        Ok(true) => continue,
                        Ok(false) => return Ok(false),
                        Err(crate::types::layout::SizeStop::Wait(k)) => return Err(Stop::Wait(k)),
                        Err(_) => return Ok(false),
                    }
                }
                if s.entities.get(entity).kind != EntityKind::Struct {
                    return Ok(false);
                }
                if let Some(tr_ty) = def_tr_ty
                    && crate::types::traits::member_source(&mut folder, call_file, tr_ty, default_id, ty)? == 2
                {
                    return Ok(false);
                }
                let hkey = stages.key(UnitId::Entity(entity), EntityStage::Header);
                match stages.status(hkey) {
                    (true, _) => {}
                    (false, false) => return Err(Stop::Wait(hkey)),
                    (false, true) => return Ok(false),
                }
                let Some(Header::Record(h)) = s.entities.header(entity) else {
                    return Ok(false);
                };
                let c = &s.common;
                if h.no_default
                    || !h.invariants.is_empty()
                    || h.variant == Some(c.opaque)
                    || h.variant == Some(c.comptime)
                {
                    return Ok(false);
                }
                let resolved = s.resolve_record_fields_cached(stages, entity, &args, h)?;
                for f in resolved.iter() {
                    if f.compile_time {
                        continue;
                    }
                    if f.mode != Mode::Default || f.default.is_some() || f.default_val.is_some() {
                        return Ok(false);
                    }
                    work.push(crate::types::subst::subst(s, f.ty, entity, &args));
                }
            }
            _ => return Ok(false),
        }
    }
    Ok(true)
}

fn option_none(s: &Session) -> CtValue {
    s.ct_enum_unit(s.well_known.option.unwrap_or(EntityId::INVALID), s.common.none)
}

fn option_some(s: &Session, inner: CtValue) -> CtValue {
    s.ct_enum_payload(s.well_known.option.unwrap_or(EntityId::INVALID), s.common.some, [inner])
}

/// Extracts `@...` attribute source texts attached to a declaration, field, or variant node.
fn extract_node_attrs_ct(s: &Session, file: FileId, node: crate::syntax::NodeId) -> Vec<CtValue> {
    use dark_lang_common::index::Index as _;
    use crate::syntax::NodeKind as K;
    let tree = s.sources.tree(file);
    let tokens = s.sources.lexed(file);
    let src = s.sources.get(file).text.as_str();
    let attrs = tree.child(node, 0);
    if !attrs.is_valid() || tree.kind(attrs) != K::Attrs {
        return Vec::new();
    }
    let mut out = Vec::new();
    for a in tree.nodes(attrs) {
        if tree.kind(a) == K::Attr {
            let sp = tree.span(a);
            if sp.is_valid() {
                let start = tokens.get_token_offset(sp.start_index()) as usize;
                let end_tok = sp.end_index();
                let end = (tokens.get_token_offset(end_tok) as usize + tokens.get_token_text(end_tok).len()).min(src.len());
                if let Some(raw) = src.get(start..end) {
                    let trimmed = raw.trim().strip_prefix('@').unwrap_or(raw.trim());
                    out.push(CtValue::Bytes(std::sync::Arc::from(trimmed.as_bytes())));
                }
            }
        }
    }
    out
}

/// Locates the CST `(file, node)` of the `index`-th field or variant of nominal entity `owner`.
fn member_cst_node(s: &Session, owner: EntityId, index: u32) -> Option<(FileId, crate::syntax::NodeId)> {
    use crate::syntax::NodeKind as K;
    let ent = s.entities.get(owner);
    let tree = s.sources.tree(ent.file);
    let target_name = match s.entities.header(owner) {
        Some(crate::types::header::Header::Record(rh)) => rh.fields.get(index as usize).map(|f| f.name)?,
        Some(crate::types::header::Header::Enum(eh)) => eh.variants.get(index as usize).map(|v| v.name)?,
        _ => return None,
    };
    let tokens = s.sources.lexed(ent.file);
    let mut stack: smallvec::SmallVec<[crate::syntax::NodeId; 16]> = smallvec::smallvec![ent.node];
    while let Some(node) = stack.pop() {
        match tree.kind(node) {
            K::Field | K::UsingField => {
                if let Some(tok) = tree.token(tree.child(node, 1))
                    && tokens.get_identifier(tok) == target_name
                {
                    return Some((ent.file, node));
                }
            }
            K::Variant => {
                if let Some(tok) = tree.token(tree.child(node, 1))
                    && tokens.get_identifier(tok) == target_name
                {
                    return Some((ent.file, node));
                }
            }
            _ => stack.extend(tree.nodes(node)),
        }
    }
    None
}

fn token_kind_index(k: super::value::CtTokenKind) -> u32 {
    use super::value::CtTokenKind as K;
    match k {
        K::Ident => 0,
        K::Keyword => 1,
        K::Number => 2,
        K::String => 3,
        K::Char => 4,
        K::Punct => 5,
        K::Delim => 6,
        K::Comment => 7,
        K::Whitespace => 8,
        K::Other => 9,
    }
}

fn decode_token_kind(v: &CtValue) -> Option<super::value::CtTokenKind> {
    use super::value::CtTokenKind as K;
    let CtValue::Variant { index, .. } = v else { return None };
    match index {
        0 => Some(K::Ident),
        1 => Some(K::Keyword),
        2 => Some(K::Number),
        3 => Some(K::String),
        4 => Some(K::Char),
        5 => Some(K::Punct),
        6 => Some(K::Delim),
        7 => Some(K::Comment),
        8 => Some(K::Whitespace),
        9 => Some(K::Other),
        _ => None,
    }
}

fn spacing_index(sp: super::value::CtSpacing) -> u32 {
    match sp {
        super::value::CtSpacing::Alone => 0,
        super::value::CtSpacing::Joint => 1,
    }
}

fn decode_spacing(v: &CtValue) -> Option<super::value::CtSpacing> {
    let CtValue::Variant { index, .. } = v else { return None };
    match index {
        0 => Some(super::value::CtSpacing::Alone),
        1 => Some(super::value::CtSpacing::Joint),
        _ => None,
    }
}

fn delimiter_index(d: super::value::CtDelimiter) -> u32 {
    match d {
        super::value::CtDelimiter::Parenthesis => 0,
        super::value::CtDelimiter::Bracket => 1,
        super::value::CtDelimiter::Brace => 2,
        super::value::CtDelimiter::None => 3,
    }
}

fn decode_delimiter(v: &CtValue) -> Option<super::value::CtDelimiter> {
    let CtValue::Variant { index, .. } = v else { return None };
    match index {
        0 => Some(super::value::CtDelimiter::Parenthesis),
        1 => Some(super::value::CtDelimiter::Bracket),
        2 => Some(super::value::CtDelimiter::Brace),
        3 => Some(super::value::CtDelimiter::None),
        _ => None,
    }
}

fn semantic_kind_index(k: super::value::CtSemanticKind) -> u32 {
    use super::value::CtSemanticKind as K;
    match k {
        K::Comment => 0,
        K::Keyword => 1,
        K::Namespace => 2,
        K::Function => 3,
        K::Variable => 4,
        K::Type => 5,
        K::Label => 6,
        K::Decorator => 7,
        K::Number => 8,
        K::String => 9,
        K::Operator => 10,
        K::Macro => 11,
        K::Parameter => 12,
        K::Property => 13,
        K::EnumMember => 14,
    }
}

fn decode_semantic_kind_index(index: u32) -> Option<super::value::CtSemanticKind> {
    use super::value::CtSemanticKind as K;
    match index {
        0 => Some(K::Comment),
        1 => Some(K::Keyword),
        2 => Some(K::Namespace),
        3 => Some(K::Function),
        4 => Some(K::Variable),
        5 => Some(K::Type),
        6 => Some(K::Label),
        7 => Some(K::Decorator),
        8 => Some(K::Number),
        9 => Some(K::String),
        10 => Some(K::Operator),
        11 => Some(K::Macro),
        12 => Some(K::Parameter),
        13 => Some(K::Property),
        14 => Some(K::EnumMember),
        _ => None,
    }
}

fn decode_semantic_kind(v: &CtValue) -> Option<super::value::CtSemanticKind> {
    let CtValue::Variant { index, .. } = v else { return None };
    decode_semantic_kind_index(*index)
}

fn semantic_modifier_index(m: super::value::CtSemanticModifier) -> u32 {
    use super::value::CtSemanticModifier as M;
    match m {
        M::Declaration => 0,
        M::Readonly => 1,
        M::Static => 2,
        M::DefaultLibrary => 3,
    }
}

fn decode_semantic_modifier_index(index: u32) -> Option<super::value::CtSemanticModifier> {
    use super::value::CtSemanticModifier as M;
    match index {
        0 => Some(M::Declaration),
        1 => Some(M::Readonly),
        2 => Some(M::Static),
        3 => Some(M::DefaultLibrary),
        _ => None,
    }
}

fn decode_semantic_modifier(v: &CtValue) -> Option<super::value::CtSemanticModifier> {
    let CtValue::Variant { index, .. } = v else { return None };
    decode_semantic_modifier_index(*index)
}

fn token_tree_to_ct(tt: &super::value::CtTokenTree) -> CtValue {
    match tt {
        super::value::CtTokenTree::Group { delim, stream } => CtValue::VariantOf {
            ty: EntityId::INVALID,
            index: 0,
            payload: std::sync::Arc::from([
                CtValue::Variant { ty: EntityId::INVALID, index: delimiter_index(*delim) },
                CtValue::TokenStream(Box::new(stream.clone())),
            ]),
        },
        super::value::CtTokenTree::Ident(tok) => CtValue::VariantOf {
            ty: EntityId::INVALID,
            index: 1,
            payload: std::sync::Arc::from([CtValue::Token(Box::new(tok.clone()))]),
        },
        super::value::CtTokenTree::Punct(tok) => CtValue::VariantOf {
            ty: EntityId::INVALID,
            index: 2,
            payload: std::sync::Arc::from([CtValue::Token(Box::new(tok.clone()))]),
        },
        super::value::CtTokenTree::Literal(tok) => CtValue::VariantOf {
            ty: EntityId::INVALID,
            index: 3,
            payload: std::sync::Arc::from([CtValue::Token(Box::new(tok.clone()))]),
        },
    }
}

fn parse_code_fragment(
    s: &Session,
    stages: &Stages,
    call_file: FileId,
    src: &str,
    origin: &str,
) -> Result<CtValue, String> {
    if src.trim().is_empty() {
        return Ok(CtValue::Code(Box::new(super::value::CtCode::Empty)));
    }
    if let Some((syn_file, body)) = s.sources.cached_synthetic_code(call_file, src) {
        return Ok(CtValue::Code(Box::new(super::value::CtCode::Quote {
            file: syn_file,
            body,
            splices: Box::new([]),
        })));
    }
    let imported_key = stages.key(crate::units::UnitId::File(call_file), crate::units::FileStage::Imported);
    let call_scope = if stages.reached(imported_key) {
        s.sources.get(call_file).scope.get().cloned()
    } else {
        s.sources.get(call_file).lookup_scope().map(|sc| (*sc).clone())
    };
    let Some(call_scope) = call_scope else {
        WAIT_KEY.with(|w| w.set(Some(imported_key)));
        return Err(WAIT_SENTINEL.to_owned());
    };
    let wrapped = format!("_ :: #code {{\n{src}\n}}");
    let text = Arc::new(dark_lang_common::lexer::source_manager::SourceManager::from_string(
        "<code_parse>".to_owned(),
        wrapped,
    ));
    let silent: Arc<dyn dark_lang_diagnostics::consumer::Consumer> = Arc::new(SilentHostConsumer);
    let lexed = Arc::new(crate::syntax::lex::lex(
        s.stores.clone(),
        &text,
        silent.clone(),
        s.codes.clone(),
    ));
    let forms = s.sources.tree(call_file).forms.clone();
    let (tree, had_err) = crate::syntax::parse(
        &lexed,
        crate::syntax::ParseCx {
            ops: &s.ops,
            words: &s.words,
            forms: &forms,
            import_groups: &[],
            vm: &s.vm,
            consumer: silent,
            codes: s.codes.clone(),
        },
    );
    if had_err {
        return Err(format!("{origin}: syntax error in `{src}`"));
    }
    let mut quote_body = None;
    for idx in (0..tree.len()).rev() {
        let nid = crate::syntax::NodeId::new(idx as i32);
        if tree.kind(nid) == crate::syntax::NodeKind::Quote {
            quote_body = Some(tree.child(nid, 0));
            break;
        }
    }
    let Some(body) = quote_body else {
        return Err(format!("{origin}: failed to extract parsed quote block"));
    };
    let pkg = s.sources.get(call_file).package;
    let (syn_file, body) = s.sources.add_synthetic_parsed(
        stages,
        call_file,
        src.to_owned(),
        body,
        pkg,
        text,
        lexed,
        tree,
        call_scope.clone(),
    );
    Ok(CtValue::Code(Box::new(super::value::CtCode::Quote {
        file: syn_file,
        body,
        splices: Box::new([]),
    })))
}

fn ct_to_token_tree(val: &CtValue) -> Result<super::value::CtTokenTree, String> {
    let CtValue::VariantOf { index, payload, .. } = val else {
        return Err("expected `TokenTree`".into());
    };
    match (*index, payload.as_ref()) {
        (0, [delim_v, CtValue::TokenStream(inner)]) => {
            let delim = decode_delimiter(delim_v).ok_or("invalid `Delimiter`")?;
            Ok(super::value::CtTokenTree::Group { delim, stream: (**inner).clone() })
        }
        (1, [CtValue::Token(tok)]) => Ok(super::value::CtTokenTree::Ident((**tok).clone())),
        (2, [CtValue::Token(tok)]) => Ok(super::value::CtTokenTree::Punct((**tok).clone())),
        (3, [CtValue::Token(tok)]) => Ok(super::value::CtTokenTree::Literal((**tok).clone())),
        _ => Err("invalid `TokenTree` variant".into()),
    }
}

fn dispatch_token_stream_binding(
    s: &Session,
    f: EntityId,
    args: &[CtValue],
) -> Option<Result<CtValue, String>> {
    use super::token_stream::{
        code_to_token_stream_in, collect_all_tokens, ct_value_of_token_span, default_semantic_for_kind,
        lex_token_stream, render_token_stream,
    };
    use super::value::{CtSpacing, CtToken, CtTokenStream};

    let ts = &s.well_known.token_stream;
    let some = Some(f);

    if some == ts.token_new {
        return Some((|| {
            if args.len() < 2 {
                return Err("Token.new expects (kind, text, [spacing])".into());
            }
            let kind = decode_token_kind(&args[0]).ok_or("Token.new: invalid TokenKind")?;
            let text = args[1].as_str().ok_or("Token.new: expected str text")?;
            let spacing = match args.get(2) {
                Some(sv) => decode_spacing(sv).ok_or("Token.new: invalid Spacing")?,
                None => CtSpacing::Alone,
            };
            Ok(CtValue::Token(Box::new(CtToken {
                kind,
                text: super::value::CtTokenText::from(text),
                spacing,
                span: CtTokenSpan::Synthetic,
                semantic: None,
                modifier: None,
            })))
        })());
    }
    if some == ts.token_text {
        return Some(match args {
            [CtValue::Token(tok)] => Ok(CtValue::Bytes(Arc::from(tok.text.as_bytes()))),
            _ => Err("Token.text expects (self)".into()),
        });
    }
    if some == ts.token_kind {
        return Some(match args {
            [CtValue::Token(tok)] => Ok(CtValue::Variant {
                ty: EntityId::INVALID,
                index: token_kind_index(tok.kind),
            }),
            _ => Err("Token.kind expects (self)".into()),
        });
    }
    if some == ts.token_spacing {
        return Some(match args {
            [CtValue::Token(tok)] => Ok(CtValue::Variant {
                ty: EntityId::INVALID,
                index: spacing_index(tok.spacing),
            }),
            _ => Err("Token.spacing expects (self)".into()),
        });
    }
    if some == ts.token_span {
        return Some(match args {
            [CtValue::Token(tok)] => Ok(ct_value_of_token_span(tok.span)),
            _ => Err("Token.span expects (self)".into()),
        });
    }
    if some == ts.token_semantic {
        return Some(match args {
            [CtValue::Token(tok)] => Ok(match tok.semantic {
                Some(role) => option_some(
                    s,
                    CtValue::Variant { ty: EntityId::INVALID, index: semantic_kind_index(role) },
                ),
                None => option_none(s),
            }),
            _ => Err("Token.semantic expects (self)".into()),
        });
    }
    if some == ts.token_modifier {
        return Some(match args {
            [CtValue::Token(tok)] => Ok(match tok.modifier {
                Some(md) => option_some(
                    s,
                    CtValue::Variant { ty: EntityId::INVALID, index: semantic_modifier_index(md) },
                ),
                None => option_none(s),
            }),
            _ => Err("Token.modifier expects (self)".into()),
        });
    }
    if some == ts.token_with_semantic {
        return Some((|| match args {
            [CtValue::Token(tok), rv] => {
                let role = decode_semantic_kind(rv).ok_or("Token.withSemantic: invalid SemanticKind")?;
                let mut next = (**tok).clone();
                next.semantic = Some(role);
                Ok(CtValue::Token(Box::new(next)))
            }
            _ => Err("Token.withSemantic expects (self, role)".into()),
        })());
    }
    if some == ts.token_with_modifier {
        return Some((|| match args {
            [CtValue::Token(tok), mv] => {
                let md = decode_semantic_modifier(mv).ok_or("Token.withModifier: invalid SemanticModifier")?;
                let mut next = (**tok).clone();
                next.modifier = Some(md);
                Ok(CtValue::Token(Box::new(next)))
            }
            _ => Err("Token.withModifier expects (self, mod)".into()),
        })());
    }
    if some == ts.token_with_span {
        return Some((|| match args {
            [CtValue::Token(tok), sv] => {
                let sp = super::diag::decode_ct_span(sv).ok_or("Token.withSpan: expected Span")?;
                let mut next = (**tok).clone();
                next.span = sp;
                Ok(CtValue::Token(Box::new(next)))
            }
            _ => Err("Token.withSpan expects (self, span)".into()),
        })());
    }
    if some == ts.empty {
        return Some(Ok(CtValue::TokenStream(Box::default())));
    }
    if some == ts.lex {
        return Some((|| match args {
            [sv] => {
                let src = sv.as_str().ok_or("TokenStream.lex: expected str")?;
                Ok(CtValue::TokenStream(Box::new(lex_token_stream(src))))
            }
            _ => Err("TokenStream.lex expects (src)".into()),
        })());
    }
    if some == ts.from_code {
        return Some(match args {
            [CtValue::Code(code)] => Ok(CtValue::TokenStream(Box::new(code_to_token_stream_in(s, code)))),
            _ => Err("TokenStream.fromCode expects (code)".into()),
        });
    }
    if some == ts.from_trees {
        return Some((|| {
            let [CtValue::Array(items)] = args else {
                return Err("TokenStream.fromTrees expects (Slice(TokenTree))".into());
            };
            let mut out = Vec::with_capacity(items.len());
            for item in items.iter() {
                out.push(ct_to_token_tree(item)?);
            }
            Ok(CtValue::TokenStream(Box::new(CtTokenStream::from_vecs(
                out,
                Vec::new(),
                CtTokenSpan::Synthetic,
            ))))
        })());
    }
    if some == ts.trees {
        return Some(match args {
            [CtValue::TokenStream(stream)] => {
                let mut out = Vec::with_capacity(stream.len());
                stream.for_each(&mut |tt| out.push(token_tree_to_ct(tt)));
                Ok(CtValue::Array(out.into()))
            }
            _ => Err("TokenStream.trees expects (self)".into()),
        });
    }
    if some == ts.at {
        return Some(match args {
            [CtValue::TokenStream(stream), CtValue::Int(idx)] => {
                if *idx >= 0 && let Some(tt) = stream.get(*idx as usize) {
                    Ok(option_some(s, token_tree_to_ct(tt)))
                } else {
                    Ok(option_none(s))
                }
            }
            _ => Err("TokenStream.at expects (self, index)".into()),
        });
    }
    if some == ts.len {
        return Some(match args {
            [CtValue::TokenStream(stream)] => Ok(CtValue::Int(stream.len() as i128)),
            _ => Err("TokenStream.len expects (self)".into()),
        });
    }
    if some == ts.push {
        return Some((|| {
            let [CtValue::TokenStream(stream), tt_v] = args else {
                return Err("TokenStream.push expects (self, tree)".into());
            };
            let tt = ct_to_token_tree(tt_v)?;
            Ok(CtValue::TokenStream(Box::new(stream.push(tt))))
        })());
    }
    if some == ts.append {
        return Some(match args {
            [CtValue::TokenStream(stream), CtValue::TokenStream(other)] => {
                Ok(CtValue::TokenStream(Box::new(stream.append(other))))
            }
            _ => Err("TokenStream.append expects (self, other)".into()),
        });
    }
    if some == ts.slice {
        return Some(match args {
            [CtValue::TokenStream(stream), CtValue::Int(lo), CtValue::Int(hi)] => {
                let start = (*lo).max(0) as usize;
                let end = (*hi).max(0) as usize;
                Ok(CtValue::TokenStream(Box::new(stream.slice(start, end))))
            }
            _ => Err("TokenStream.slice expects (self, start, end)".into()),
        });
    }
    if some == ts.span {
        return Some(match args {
            [CtValue::TokenStream(stream)] => Ok(ct_value_of_token_span(stream.span)),
            _ => Err("TokenStream.span expects (self)".into()),
        });
    }
    if some == ts.comments {
        return Some(match args {
            [CtValue::TokenStream(stream)] => {
                let out: Box<[CtValue]> = stream.trivia.iter().map(|t| CtValue::Token(Box::new(t.clone()))).collect();
                Ok(CtValue::Array(out.into()))
            }
            _ => Err("TokenStream.comments expects (self)".into()),
        });
    }
    if some == ts.all_tokens {
        return Some(match args {
            [CtValue::TokenStream(stream)] => {
                let out: Box<[CtValue]> =
                    collect_all_tokens(stream).into_iter().map(|t| CtValue::Token(Box::new(t))).collect();
                Ok(CtValue::Array(out.into()))
            }
            _ => Err("TokenStream.allTokens expects (self)".into()),
        });
    }
    if some == ts.semantic_tokens {
        return Some(match args {
            [CtValue::TokenStream(stream)] => {
                let span_id = s.common.span;
                let kind_id = s.common.kind;
                let mod_id = s.common.modifier;
                let tokens = collect_all_tokens(stream);
                let mut out = Vec::with_capacity(tokens.len());
                for tok in tokens {
                    let Some(role) = tok.semantic.or_else(|| default_semantic_for_kind(tok.kind)) else {
                        continue;
                    };
                    let kind_val = CtValue::Variant {
                        ty: EntityId::INVALID,
                        index: semantic_kind_index(role),
                    };
                    let mod_val = match tok.modifier {
                        Some(md) => option_some(
                            s,
                            CtValue::Variant {
                                ty: EntityId::INVALID,
                                index: semantic_modifier_index(md),
                            },
                        ),
                        None => option_none(s),
                    };
                    out.push(CtValue::Record(std::sync::Arc::from([
                        (span_id, ct_value_of_token_span(tok.span)),
                        (kind_id, kind_val),
                        (mod_id, mod_val),
                    ])));
                }
                Ok(CtValue::Array(out.into()))
            }
            _ => Err("TokenStream.semanticTokens expects (self)".into()),
        });
    }
    if some == ts.text {
        return Some(match args {
            [CtValue::TokenStream(stream)] => Ok(CtValue::Bytes(Arc::from(render_token_stream(stream).as_bytes()))),
            _ => Err("TokenStream.text expects (self)".into()),
        });
    }

    None
}

fn default_to_ct_variant(def: &super::value::CtDefault) -> CtValue {
    match def {
        super::value::CtDefault::None => CtValue::Variant { ty: EntityId::INVALID, index: 0 },
        super::value::CtDefault::Value(v) => CtValue::VariantOf {
            ty: EntityId::INVALID,
            index: 1,
            payload: std::sync::Arc::from([(**v).clone()]),
        },
        super::value::CtDefault::Code(c) => CtValue::VariantOf {
            ty: EntityId::INVALID,
            index: 2,
            payload: std::sync::Arc::from([CtValue::Code(c.clone())]),
        },
        super::value::CtDefault::Node { file, node } => CtValue::VariantOf {
            ty: EntityId::INVALID,
            index: 2,
            payload: std::sync::Arc::from([CtValue::Code(Box::new(super::value::CtCode::Node {
                file: *file,
                node: *node,
            }))]),
        },
    }
}

fn ct_variant_to_default(val: &CtValue) -> super::value::CtDefault {
    match val {
        CtValue::Default(d) => (**d).clone(),
        CtValue::Variant { index: 0, .. } => super::value::CtDefault::None,
        CtValue::VariantOf { index: 1, payload, .. } if payload.len() == 1 => {
            super::value::CtDefault::Value(Box::new(payload[0].clone()))
        }
        CtValue::VariantOf { index: 2, payload, .. } if payload.len() == 1 => match &payload[0] {
            CtValue::Code(c) => super::value::CtDefault::Code(c.clone()),
            _ => super::value::CtDefault::None,
        },
        _ => super::value::CtDefault::None,
    }
}

fn field_spec_to_ct_record(s: &Session, fs: &super::value::CtFieldSpec) -> CtValue {
    let ids = s.stores.identifiers();
    let vis_idx = match fs.visibility {
        super::value::CtVisibility::Public => 0,
        super::value::CtVisibility::Package => 1,
        super::value::CtVisibility::File => 2,
    };
    CtValue::Record(std::sync::Arc::from([
        (ids.intern("name"), CtValue::Bytes(Arc::from(ids.get(fs.name).as_bytes()))),
        (ids.intern("type"), CtValue::Type(fs.ty)),
        (ids.intern("mode"), CtValue::Variant { ty: EntityId::INVALID, index: u32::from(fs.mode) }),
        (ids.intern("visibility"), CtValue::Variant { ty: EntityId::INVALID, index: vis_idx }),
        (ids.intern("default"), default_to_ct_variant(&fs.default)),
    ]))
}

fn ct_record_to_field_spec(s: &Session, val: &CtValue) -> Result<super::value::CtFieldSpec, String> {
    if let CtValue::FieldSpec(fs) = val {
        return Ok((**fs).clone());
    }
    let CtValue::Record(fields) = val else {
        return Err("expected `FieldSpec` record".into());
    };
    let ids = s.stores.identifiers();
    let find = |k: &str| {
        let id = ids.intern(k);
        fields.iter().find(|(n, _)| *n == id).map(|(_, v)| v)
    };
    let name_str = find("name")
        .and_then(|v| v.text())
        .ok_or("FieldSpec missing `name: str`")?;
    let Some(CtValue::Type(ty)) = find("type") else {
        return Err("FieldSpec missing `type: type`".into());
    };
    let mode = match find("mode") {
        Some(CtValue::Variant { index, .. }) => *index as u8,
        _ => 0,
    };
    let visibility = match find("visibility") {
        Some(CtValue::Variant { index: 1, .. }) => super::value::CtVisibility::Package,
        Some(CtValue::Variant { index: 2, .. }) => super::value::CtVisibility::File,
        _ => super::value::CtVisibility::Public,
    };
    let default = find("default").map(ct_variant_to_default).unwrap_or(super::value::CtDefault::None);
    Ok(super::value::CtFieldSpec {
        name: ids.intern(&name_str),
        ty: *ty,
        mode,
        visibility,
        default,
    })
}

fn decode_param_mode(val: &CtValue) -> u8 {
    match val {
        CtValue::Variant { index, .. } => *index as u8,
        _ => 0,
    }
}

fn dispatch_schema_binding(
    s: &Session,
    stages: &Stages,
    f: EntityId,
    args: &[CtValue],
    inst_binders: &[Option<TypeId>],
    inst_const_binders: &[(u16, CtValue)],
    call_file: FileId,
) -> Option<Result<CtValue, String>> {
    use super::value::{CtDefault, CtFieldSpec, CtSchema, CtVisibility};

    let sk = &s.well_known.schema;
    let some = Some(f);

    if some == sk.default_of {
        return Some(match args {
            [v] => Ok(CtValue::VariantOf {
                ty: EntityId::INVALID,
                index: 1,
                payload: std::sync::Arc::from([v.clone()]),
            }),
            _ => Err("Default.of expects (val)".into()),
        });
    }
    if some == sk.empty {
        return Some(Ok(CtValue::Schema(Box::new(CtSchema {
            root: None,
            fields: Arc::from([]),
        }))));
    }
    if some == sk.from {
        return Some((|| {
            let [CtValue::Array(items)] = args else {
                return Err("Schema.from expects (Slice(FieldSpec))".into());
            };
            let mut fields = Vec::with_capacity(items.len());
            for item in items.iter() {
                fields.push(ct_record_to_field_spec(s, item)?);
            }
            Ok(CtValue::Schema(Box::new(CtSchema { root: None, fields: Arc::from(fields) })))
        })());
    }
    if some == sk.from_pairs {
        return Some((|| {
            let [CtValue::Array(items)] = args else {
                return Err("Schema.fromPairs expects (Slice((str, type)))".into());
            };
            let ids = s.stores.identifiers();
            let mut fields = Vec::with_capacity(items.len());
            for item in items.iter() {
                let CtValue::Tuple(parts) = item else {
                    return Err("Schema.fromPairs expects (str, type) tuples".into());
                };
                if parts.len() != 2 {
                    return Err("Schema.fromPairs expects 2-tuples".into());
                }
                let name = parts[0].text().ok_or("Schema.fromPairs: expected str name")?;
                let CtValue::Type(fty) = parts[1] else {
                    return Err("Schema.fromPairs: expected type".into());
                };
                fields.push(CtFieldSpec {
                    name: ids.intern(&name),
                    ty: fty,
                    mode: 0,
                    visibility: CtVisibility::Public,
                    default: CtDefault::None,
                });
            }
            Ok(CtValue::Schema(Box::new(CtSchema { root: None, fields: Arc::from(fields) })))
        })());
    }
    if some == sk.from_triples {
        return Some((|| {
            let [CtValue::Array(items)] = args else {
                return Err("Schema.fromTriples expects (Slice((str, type, V)))".into());
            };
            let ids = s.stores.identifiers();
            let mut fields = Vec::with_capacity(items.len());
            for item in items.iter() {
                let CtValue::Tuple(parts) = item else {
                    return Err("Schema.fromTriples expects 3-tuples".into());
                };
                if parts.len() != 3 {
                    return Err("Schema.fromTriples expects 3-tuples".into());
                }
                let name = parts[0].text().ok_or("Schema.fromTriples: expected str name")?;
                let CtValue::Type(fty) = parts[1] else {
                    return Err("Schema.fromTriples: expected type".into());
                };
                let default = match &parts[2] {
                    CtValue::Code(c) => CtDefault::Code(c.clone()),
                    CtValue::Default(d) => (**d).clone(),
                    other => CtDefault::Value(Box::new(other.clone())),
                };
                fields.push(CtFieldSpec {
                    name: ids.intern(&name),
                    ty: fty,
                    mode: 0,
                    visibility: CtVisibility::Public,
                    default,
                });
            }
            Ok(CtValue::Schema(Box::new(CtSchema { root: None, fields: Arc::from(fields) })))
        })());
    }
    if some == sk.field {
        return Some((|| {
            if args.len() < 2 {
                return Err("Schema.field expects (self, name, [mode])".into());
            }
            let CtValue::Schema(recv) = &args[0] else {
                return Err("Schema.field: expected Schema self".into());
            };
            let name = args[1].text().ok_or("Schema.field: expected str name")?;
            let fty = inst_binders
                .iter()
                .flatten()
                .next()
                .copied()
                .ok_or("Schema.field: missing $T binder")?;
            let mode = args.get(2).map(decode_param_mode).unwrap_or(0);
            let mut fields = recv.fields.to_vec();
            fields.push(CtFieldSpec {
                name: s.stores.identifiers().intern(&name),
                ty: fty,
                mode,
                visibility: CtVisibility::Public,
                default: CtDefault::None,
            });
            Ok(CtValue::Schema(Box::new(CtSchema { root: None, fields: Arc::from(fields) })))
        })());
    }
    if some == sk.field_default {
        return Some((|| {
            if args.len() < 3 {
                return Err("Schema.fieldDefault expects (self, name, default, [mode])".into());
            }
            let CtValue::Schema(recv) = &args[0] else {
                return Err("Schema.fieldDefault: expected Schema self".into());
            };
            let name = args[1].text().ok_or("Schema.fieldDefault: expected str name")?;
            let fty = inst_binders
                .iter()
                .flatten()
                .next()
                .copied()
                .ok_or("Schema.fieldDefault: missing $T binder")?;
            let default = CtDefault::Value(Box::new(args[2].clone()));
            let mode = args.get(3).map(decode_param_mode).unwrap_or(0);
            let mut fields = recv.fields.to_vec();
            fields.push(CtFieldSpec {
                name: s.stores.identifiers().intern(&name),
                ty: fty,
                mode,
                visibility: CtVisibility::Public,
                default,
            });
            Ok(CtValue::Schema(Box::new(CtSchema { root: None, fields: Arc::from(fields) })))
        })());
    }
    if some == sk.field_default_code {
        return Some((|| {
            if args.len() < 3 {
                return Err("Schema.fieldDefaultCode expects (self, name, defaultCode, [mode])".into());
            }
            let CtValue::Schema(recv) = &args[0] else {
                return Err("Schema.fieldDefaultCode: expected Schema self".into());
            };
            let name = args[1].text().ok_or("Schema.fieldDefaultCode: expected str name")?;
            let fty = inst_binders
                .iter()
                .flatten()
                .next()
                .copied()
                .ok_or("Schema.fieldDefaultCode: missing $T binder")?;
            let CtValue::Code(code) = &args[2] else {
                return Err("Schema.fieldDefaultCode: expected Code".into());
            };
            let mode = args.get(3).map(decode_param_mode).unwrap_or(0);
            let mut fields = recv.fields.to_vec();
            fields.push(CtFieldSpec {
                name: s.stores.identifiers().intern(&name),
                ty: fty,
                mode,
                visibility: CtVisibility::Public,
                default: CtDefault::Code(code.clone()),
            });
            Ok(CtValue::Schema(Box::new(CtSchema { root: None, fields: Arc::from(fields) })))
        })());
    }
    if some == sk.concat {
        return Some(match args {
            [CtValue::Schema(a), CtValue::Schema(b)] => {
                let mut fields = a.fields.to_vec();
                fields.extend(b.fields.iter().cloned());
                Ok(CtValue::Schema(Box::new(CtSchema { root: None, fields: Arc::from(fields) })))
            }
            _ => Err("Schema.concat expects (self, other)".into()),
        });
    }
    if some == sk.append {
        return Some((|| {
            let [CtValue::Schema(recv), spec_v] = args else {
                return Err("Schema.append expects (self, spec)".into());
            };
            let spec = ct_record_to_field_spec(s, spec_v)?;
            let mut fields = recv.fields.to_vec();
            fields.push(spec);
            Ok(CtValue::Schema(Box::new(CtSchema { root: None, fields: Arc::from(fields) })))
        })());
    }
    if some == sk.public_only {
        return Some(match args {
            [CtValue::Schema(recv)] => {
                let fields: Vec<CtFieldSpec> = recv
                    .fields
                    .iter()
                    .filter(|fs| fs.visibility == CtVisibility::Public)
                    .cloned()
                    .collect();
                Ok(CtValue::Schema(Box::new(CtSchema { root: recv.root, fields: Arc::from(fields) })))
            }
            _ => Err("Schema.publicOnly expects (self)".into()),
        });
    }
    if some == sk.partial {
        return Some((|| {
            let [CtValue::Schema(recv)] = args else {
                return Err("Schema.partial expects (self)".into());
            };
            let opt_ent = s.well_known.option.ok_or("missing `Option` type for Schema.partial")?;
            let fields: Vec<CtFieldSpec> = recv
                .fields
                .iter()
                .map(|fs| {
                    let mut c = fs.clone();
                    c.ty = s.types.intern(Type::Nominal {
                        entity: opt_ent,
                        args: Box::new([CtValue::Type(fs.ty)]),
                    });
                    c.default = CtDefault::Value(Box::new(s.ct_enum_unit(opt_ent, s.common.none)));
                    c
                })
                .collect();
            Ok(CtValue::Schema(Box::new(CtSchema { root: recv.root, fields: Arc::from(fields) })))
        })());
    }
    if some == sk.required {
        return Some(match args {
            [CtValue::Schema(recv)] => {
                let fields: Vec<CtFieldSpec> = recv
                    .fields
                    .iter()
                    .map(|fs| {
                        let mut c = fs.clone();
                        c.default = CtDefault::None;
                        c
                    })
                    .collect();
                Ok(CtValue::Schema(Box::new(CtSchema { root: recv.root, fields: Arc::from(fields) })))
            }
            _ => Err("Schema.required expects (self)".into()),
        });
    }
    if some == sk.len {
        return Some(match args {
            [CtValue::Schema(recv)] => Ok(CtValue::Int(recv.fields.len() as i128)),
            _ => Err("Schema.len expects (self)".into()),
        });
    }
    if some == sk.fields {
        return Some(match args {
            [CtValue::Schema(recv)] => {
                let out: Box<[CtValue]> = recv.fields.iter().map(|fs| field_spec_to_ct_record(s, fs)).collect();
                Ok(CtValue::Array(out.into()))
            }
            _ => Err("Schema.fields expects (self)".into()),
        });
    }
    if some == sk.omit_named || some == sk.pick_named {
        let is_omit = some == sk.omit_named;
        return Some((|| {
            let [CtValue::Schema(recv), CtValue::Array(names)] = args else {
                return Err("Schema.omitNamed/pickNamed expects (self, ...names)".into());
            };
            let ids = s.stores.identifiers();
            let mut keys = Vec::with_capacity(names.len());
            for nv in names.iter() {
                let text = nv.text().ok_or("Schema.omitNamed/pickNamed: expected str name")?;
                keys.push(ids.intern(&text));
            }
            let fields: Vec<CtFieldSpec> = recv
                .fields
                .iter()
                .filter(|fs| keys.contains(&fs.name) != is_omit)
                .cloned()
                .collect();
            Ok(CtValue::Schema(Box::new(CtSchema { root: None, fields: Arc::from(fields) })))
        })());
    }
    if some == sk.omit || some == sk.pick {
        let is_omit = some == sk.omit;
        return Some((|| {
            let [CtValue::Schema(recv)] = args else {
                return Err("Schema.omit/pick expects (self)".into());
            };
            let mut keys = Vec::new();
            for (_, v) in inst_const_binders {
                extract_keypath_field_names(v, &mut keys);
            }
            let fields: Vec<CtFieldSpec> = recv
                .fields
                .iter()
                .filter(|fs| keys.contains(&fs.name) != is_omit)
                .cloned()
                .collect();
            Ok(CtValue::Schema(Box::new(CtSchema { root: recv.root, fields: Arc::from(fields) })))
        })());
    }
    if some == sk.rename {
        return Some((|| {
            let [CtValue::Schema(recv), to_v] = args else {
                return Err("Schema.rename expects (self, to)".into());
            };
            let mut keys = Vec::new();
            for (_, v) in inst_const_binders {
                extract_keypath_field_names(v, &mut keys);
            }
            let target = *keys.first().ok_or("Schema.rename: missing $key binder")?;
            let to_str = to_v.text().ok_or("Schema.rename: expected str name")?;
            let to_id = s.stores.identifiers().intern(&to_str);
            let fields: Vec<CtFieldSpec> = recv
                .fields
                .iter()
                .map(|fs| {
                    let mut c = fs.clone();
                    if c.name == target {
                        c.name = to_id;
                    }
                    c
                })
                .collect();
            Ok(CtValue::Schema(Box::new(CtSchema { root: None, fields: Arc::from(fields) })))
        })());
    }
    if some == sk.filter {
        return Some((|| {
            let [CtValue::Schema(recv), CtValue::VmFn { fn_ptr, env_ptr }] = args else {
                return Err("Schema.filter expects (self, pred)".into());
            };
            let fs_ent = sk.field_spec.ok_or("missing FieldSpec entity")?;
            let fs_ty = s.entities.nominal_type(fs_ent, &s.types);
            let bool_ty = s.types.intern(Type::Mask { lanes: 1, scalable: false });
            let mut fields = Vec::with_capacity(recv.fields.len());
            for fs in recv.fields.iter() {
                let rec = field_spec_to_ct_record(s, fs);
                let res = super::run::call_vm_closure_1(s, stages, *fn_ptr, *env_ptr, fs_ty, &rec, bool_ty)?;
                if matches!(res, CtValue::Bool(true)) {
                    fields.push(fs.clone());
                }
            }
            Ok(CtValue::Schema(Box::new(CtSchema { root: recv.root, fields: Arc::from(fields) })))
        })());
    }
    if some == sk.map {
        return Some((|| {
            let [CtValue::Schema(recv), CtValue::VmFn { fn_ptr, env_ptr }] = args else {
                return Err("Schema.map expects (self, f)".into());
            };
            let fs_ent = sk.field_spec.ok_or("missing FieldSpec entity")?;
            let fs_ty = s.entities.nominal_type(fs_ent, &s.types);
            let mut fields = Vec::with_capacity(recv.fields.len());
            let mut names_same = true;
            for fs in recv.fields.iter() {
                let rec = field_spec_to_ct_record(s, fs);
                let res = super::run::call_vm_closure_1(s, stages, *fn_ptr, *env_ptr, fs_ty, &rec, fs_ty)?;
                let next_fs = ct_record_to_field_spec(s, &res)?;
                if next_fs.name != fs.name {
                    names_same = false;
                }
                fields.push(next_fs);
            }
            let root = if names_same { recv.root } else { None };
            Ok(CtValue::Schema(Box::new(CtSchema { root, fields: Arc::from(fields) })))
        })());
    }
    if some == sk.update {
        return Some((|| {
            let [CtValue::Schema(recv), CtValue::VmFn { fn_ptr, env_ptr }] = args else {
                return Err("Schema.update expects (self, f)".into());
            };
            let mut keys = Vec::new();
            for (_, v) in inst_const_binders {
                extract_keypath_field_names(v, &mut keys);
            }
            let target = *keys.first().ok_or("Schema.update: missing $key binder")?;
            let fs_ent = sk.field_spec.ok_or("missing FieldSpec entity")?;
            let fs_ty = s.entities.nominal_type(fs_ent, &s.types);
            let mut fields = Vec::with_capacity(recv.fields.len());
            for fs in recv.fields.iter() {
                if fs.name == target {
                    let rec = field_spec_to_ct_record(s, fs);
                    let res = super::run::call_vm_closure_1(s, stages, *fn_ptr, *env_ptr, fs_ty, &rec, fs_ty)?;
                    fields.push(ct_record_to_field_spec(s, &res)?);
                } else {
                    fields.push(fs.clone());
                }
            }
            Ok(CtValue::Schema(Box::new(CtSchema { root: recv.root, fields: Arc::from(fields) })))
        })());
    }
    if some == sk.params_of {
        return Some((|| {
            let target = inst_const_binders
                .iter()
                .find_map(|(_, v)| match v {
                    CtValue::Function(id) => Some(*id),
                    _ => None,
                })
                .ok_or("paramsOf: missing $f binder")?;
            let mut folder = super::fold::Folder::new(s, stages);
            let env = super::fold::Env::new(call_file);
            match folder.schema_from_fn(&env, crate::syntax::NodeId::INVALID, target) {
                Ok(sc) => Ok(CtValue::Schema(Box::new(sc))),
                Err(super::fold::Stop::Wait(k)) => {
                    WAIT_KEY.with(|w| w.set(Some(k)));
                    Err(WAIT_SENTINEL.to_owned())
                }
                Err(_) => Err("paramsOf: target is not a function".into()),
            }
        })());
    }
    if some == sk.fields_of {
        return Some((|| {
            let ty = inst_binders
                .first()
                .copied()
                .flatten()
                .ok_or("fieldsOf: missing $T binder")?;
            let mut folder = super::fold::Folder::new(s, stages);
            let env = super::fold::Env::new(call_file);
            match folder.schema_from_type(&env, crate::syntax::NodeId::INVALID, ty) {
                Ok(sc) => Ok(CtValue::Schema(Box::new(sc))),
                Err(super::fold::Stop::Wait(k)) => {
                    WAIT_KEY.with(|w| w.set(Some(k)));
                    Err(WAIT_SENTINEL.to_owned())
                }
                Err(_) => Err(format!(
                    "fieldsOf: `{}` is not a struct or named tuple",
                    crate::types::display::name(s, ty)
                )),
            }
        })());
    }

    None
}

fn extract_keypath_field_names(v: &CtValue, out: &mut Vec<dark_lang_common::value_store::IdentifierId>) {
    match v {
        CtValue::KeyPath(kp) => {
            if let super::value::CtKeyPath::Field { steps, .. } = kp.as_ref()
                && let Some(super::value::KeyPathStep::Field(id)) = steps.last()
            {
                out.push(*id);
            }
        }
        CtValue::Array(items) => {
            for item in items.iter() {
                extract_keypath_field_names(item, out);
            }
        }
        _ => {}
    }
}

struct SilentHostConsumer;

impl dark_lang_diagnostics::consumer::Consumer for SilentHostConsumer {
    fn consume(&self, _: dark_lang_diagnostics::basic::Diagnostic) -> std::io::Result<()> {
        Ok(())
    }
}
