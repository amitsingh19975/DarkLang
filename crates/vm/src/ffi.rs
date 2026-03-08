use libffi::low::{CodePtr, ffi_abi, ffi_abi_FFI_DEFAULT_ABI};
use libffi::middle::{Arg, Cif, Type as FfiType};
use smallvec::{SmallVec, smallvec};

use crate::context::{VMContext, VMPtr};
use crate::types::{TypeDescriptor, TypeKind};
use crate::value::Value;

pub(crate) fn vm_ty_to_ffi(ty: TypeDescriptor) -> Result<FfiType, String> {
    use crate::types::TypeKind::*;
    if ty.is_void() {
        return Ok(FfiType::void());
    }

    match (ty.kind, ty.bit_width) {
        (Bool, 8) => Ok(FfiType::u8()),
        (Unsigned, 8) => Ok(FfiType::u8()),
        (Signed, 8) => Ok(FfiType::i8()),
        (Unsigned, 16) => Ok(FfiType::u16()),
        (Signed, 16) => Ok(FfiType::i16()),
        (Unsigned, 32) => Ok(FfiType::u32()),
        (Signed, 32) => Ok(FfiType::i32()),
        (Unsigned, 64) => Ok(FfiType::u64()),
        (Signed, 64) => Ok(FfiType::i64()),
        (Float, 32) => Ok(FfiType::f32()),
        (Float, 64) => Ok(FfiType::f64()),
        (Pointer(_), _) => Ok(FfiType::pointer()),
        _ => Err(format!("unsupported FFI type: {:?}", ty)),
    }
}

fn vm_cc_to_abi(cc: u8) -> ffi_abi {
    use crate::ops::CallingConv::*;
    match crate::ops::CallingConv::from(cc) {
        C | SysV64 => ffi_abi_FFI_DEFAULT_ABI,

        #[cfg(all(target_arch = "x86_64", target_os = "windows"))]
        Win64 => libffi::raw::FFI_WIN64,

        #[cfg(all(target_arch = "x86", target_os = "windows"))]
        Stdcall => libffi::raw::FFI_STDCALL,

        #[cfg(all(target_arch = "x86", target_os = "windows"))]
        Fastcall => libffi::raw::FFI_FASTCALL,

        #[cfg(all(target_arch = "x86_64", target_os = "windows"))]
        Vectorcall => libffi::raw::FFI_VECTORCALL_PARTIAL,

        // Everything else: fall back to the platform default.
        _ => ffi_abi_FFI_DEFAULT_ABI,
    }
}

fn value_to_arg<'a>(
    val: &Value,
    ty: TypeDescriptor,
    buf: &'a mut u128,
    ctx: &VMContext,
) -> Arg<'a> {
    use crate::types::TypeKind::*;
    unsafe {
        let p = buf as *mut u128 as *mut u8;
        match (ty.kind, ty.bit_width) {
            (Bool | Unsigned, 8) => (p as *mut u8).write(val.as_u8()),
            (Signed, 8) => (p as *mut i8).write(val.as_u8() as i8),
            (Unsigned, 16) => (p as *mut u16).write(val.as_u64() as u16),
            (Signed, 16) => (p as *mut i16).write(val.as_u64() as i16),
            (Unsigned, 32) => (p as *mut u32).write(val.as_u64() as u32),
            (Signed, 32) => (p as *mut i32).write(val.as_u64() as i32),
            (Unsigned | Signed, 64) => (p as *mut u64).write(val.as_u64()),
            (Unsigned, 128) => (p as *mut u128).write(val.as_u128()),
            (Signed, 128) => (p as *mut i128).write(val.as_u128() as i128),
            (Float, 32) => (p as *mut f32).write(val.read_f64(0, ty) as f32),
            (Float, 64) => (p as *mut f64).write(val.read_f64(0, ty)),
            (Pointer(_), _) => {
                let tmp = val.as_ptr().resolve(ctx);
                (p as *mut usize).write(tmp as usize);
            }
            _ => (p as *mut u64).write(val.as_u64()),
        }
    }
    Arg::new(buf)
}

unsafe fn read_ffi_result(buf: &u128, ty: TypeDescriptor) -> Value {
    use crate::types::TypeKind::*;
    let p = buf as *const u128 as *const u8;
    if ty.is_void() {
        return Value::zero(TypeDescriptor::VOID);
    }
    match (ty.kind, ty.bit_width) {
        (Bool | Unsigned, 8) => Value::splat_int(ty, (p as *const u8).read() as i64),
        (Signed, 8) => Value::splat_int(ty, (p as *const i8).read() as i64),
        (Unsigned, 16) => Value::splat_int(ty, (p as *const u16).read() as i64),
        (Signed, 16) => Value::splat_int(ty, (p as *const i16).read() as i64),
        (Unsigned, 32) => Value::splat_int(ty, (p as *const u32).read() as i64),
        (Signed, 32) => Value::splat_int(ty, (p as *const i32).read() as i64),
        (Unsigned | Signed, 64) => Value::splat_int(ty, (p as *const i64).read()),
        (Unsigned, 128) => Value::splat_u128(ty, (p as *const u128).read()),
        (Signed, 128) => Value::splat_i128(ty, (p as *const i128).read()),
        (Float, 32) => Value::splat_float(ty, (p as *const f32).read() as f64),
        (Float, 64) => Value::splat_float(ty, (p as *const f64).read()),
        (Pointer(_), _) => Value::ptr(VMPtr((p as *const usize).read())),
        _ => Value::splat_int(ty, (p as *const i64).read()),
    }
}

pub(crate) unsafe fn ffi_dispatch(
    fn_ptr: unsafe extern "C" fn(),
    cc: u8,
    ret_ty: TypeDescriptor,
    arg_tys: &[TypeDescriptor],
    vals: &[Value],
    n_fixed: Option<usize>,
    ctx: &VMContext,
) -> Result<Value, String> {
    let code_ptr = CodePtr::from_ptr(fn_ptr as *const _);
    let ffi_ret = vm_ty_to_ffi(ret_ty)?;

    // Build effective arg types — varargs past n_fixed get C default promotions.
    let n_fixed_count = n_fixed.unwrap_or(arg_tys.len());
    let effective_tys: Vec<TypeDescriptor> = arg_tys
        .iter()
        .enumerate()
        .map(|(i, &ty)| {
            if i >= n_fixed_count {
                promote_vararg(ty)
            } else {
                ty
            }
        })
        .collect();

    let ffi_arg_tys: Vec<FfiType> = effective_tys
        .iter()
        .map(|t| vm_ty_to_ffi(*t))
        .collect::<Result<_, _>>()?;

    let cif = match n_fixed {
        None => Cif::new(ffi_arg_tys.iter().cloned(), ffi_ret),
        Some(f) => Cif::new_variadic(ffi_arg_tys.iter().cloned(), f, ffi_ret),
    };

    // Patch calling convention (libffi always preps with FFI_DEFAULT_ABI).
    let abi = vm_cc_to_abi(cc);
    if abi != libffi::low::ffi_abi_FFI_DEFAULT_ABI {
        (*cif.as_raw_ptr()).abi = abi;
    }

    // 16-byte slots cover every scalar including i128/u128.
    // Alignment of u128 (≥ 8 bytes) satisfies libffi's requirement that the
    // arg pointer be at least as aligned as the type.
    let n = vals.len();
    let mut bufs: SmallVec<[u128; 6]> = smallvec![0u128; n];
    let mut arg_ptrs: Vec<*mut std::ffi::c_void> = Vec::with_capacity(n);

    for (i, (val, &ty)) in vals.iter().zip(effective_tys.iter()).enumerate() {
        value_to_arg(val, ty, &mut bufs[i], ctx);
        arg_ptrs.push(&raw mut bufs[i] as *mut std::ffi::c_void);
    }

    let raw: u128 =
        libffi::low::call::<u128>(cif.as_raw_ptr() as *mut _, code_ptr, arg_ptrs.as_mut_ptr());
    Ok(read_ffi_result(&raw, ret_ty))
}

/// C default argument promotions for variadic arguments.
///
/// SysV64 §3.5.7 and Win64 §4: any `float` argument in a variadic position
/// is promoted to `double`; integers narrower than `int` are promoted to
/// `int` (signed) or `unsigned int` (unsigned).  Anything already `int`-wide
/// or wider passes through unchanged.
fn promote_vararg(ty: TypeDescriptor) -> TypeDescriptor {
    debug_assert_eq!(ty.lanes, 1, "FFI args must be vec<1>");
    match ty.kind {
        // float → f64
        TypeKind::Float if ty.bit_width < 64 => TypeDescriptor::scalar(TypeKind::Float, 64),
        // signed int narrower than i32 → i32
        TypeKind::Signed if ty.bit_width < 32 => TypeDescriptor::scalar(TypeKind::Signed, 32),
        // unsigned int narrower than u32 → u32
        TypeKind::Unsigned if ty.bit_width < 32 => TypeDescriptor::scalar(TypeKind::Unsigned, 32),
        _ => ty,
    }
}
