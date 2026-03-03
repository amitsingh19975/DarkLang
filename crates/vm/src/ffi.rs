use libffi::low::{CodePtr, ffi_abi, ffi_abi_FFI_DEFAULT_ABI};
use libffi::middle::{Arg, Cif, Type as FfiType};

use crate::context::{VMContext, VMPtr};
use crate::types::TypeDescriptor;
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

fn value_to_arg<'a>(val: &Value, ty: TypeDescriptor, buf: &'a mut u64, ctx: &VMContext) -> Arg<'a> {
    use crate::types::TypeKind::*;

    unsafe {
        let p = buf as *mut u64 as *mut u8;
        match (ty.kind, ty.bit_width) {
            (Bool | Unsigned, 8) => (p as *mut u8).write(val.as_u8()),
            (Signed, 8) => (p as *mut i8).write(val.as_u8() as i8),
            (Unsigned, 16) => (p as *mut u16).write(val.as_u64() as u16),
            (Signed, 16) => (p as *mut i16).write(val.as_u64() as i16),
            (Unsigned, 32) => (p as *mut u32).write(val.as_u64() as u32),
            (Signed, 32) => (p as *mut i32).write(val.as_u64() as i32),
            (Unsigned | Signed, 64) => (p as *mut u64).write(val.as_u64()),
            (Float, 32) => (p as *mut f32).write(val.read_f64(0, ty) as f32),
            (Float, 64) => (p as *mut f64).write(val.read_f64(0, ty)),
            (Pointer(_), _) => (p as *mut usize).write(val.as_ptr().resolve(ctx) as usize),
            _ => *buf = val.as_u64(),
        }
    }

    Arg::new(buf)
}

unsafe fn read_ffi_result(buf: &u64, ty: TypeDescriptor) -> Value {
    use crate::types::TypeKind::*;
    let p = buf as *const u64 as *const u8;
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
        (Float, 32) => Value::splat_float(ty, (p as *const f32).read() as f64),
        (Float, 64) => Value::splat_float(ty, (p as *const f64).read()),
        (Pointer(_), _) => {
            let addr = (p as *const usize).read();
            Value::ptr(VMPtr(addr))
        }
        _ => Value::splat_int(ty, *(buf as *const u64) as i64),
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
    let ffi_arg_tys: Vec<FfiType> = arg_tys
        .iter()
        .map(|t| vm_ty_to_ffi(*t))
        .collect::<Result<_, _>>()?;

    let cif = match n_fixed {
        None => Cif::new(ffi_arg_tys.iter().cloned(), ffi_ret),
        Some(nfixed) => Cif::new_variadic(ffi_arg_tys.iter().cloned(), nfixed, ffi_ret),
    };

    // Apply calling convention. Cif::new always uses FFI_DEFAULT_ABI;
    // we patch the raw ffi_cif abi field when a non-default ABI is requested.
    let abi = vm_cc_to_abi(cc);
    if abi != libffi::low::ffi_abi_FFI_DEFAULT_ABI {
        // SAFETY: cif is fully initialised by Cif::new above.
        // We only change the abi field — libffi reads it at call time,
        // not during prep, so patching after prep_cif is safe.
        (*cif.as_raw_ptr()).abi = abi;
    }

    let mut bufs: Vec<u64> = vec![0u64; vals.len()];
    let mut arg_ptrs: Vec<*mut std::ffi::c_void> = vals
        .iter()
        .zip(arg_tys.iter())
        .enumerate()
        .map(|(i, (val, &ty))| {
            let _ = value_to_arg(val, ty, &mut bufs[i], ctx);
            &mut bufs[i] as *mut u64 as *mut std::ffi::c_void
        })
        .collect();

    let raw: u64 =
        libffi::low::call::<u64>(cif.as_raw_ptr() as *mut _, code_ptr, arg_ptrs.as_mut_ptr());

    Ok(read_ffi_result(&raw, ret_ty))
}
