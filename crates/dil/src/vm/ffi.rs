//! Native calls: a function's signature, and calling an address with it through libffi.

use libffi::middle::{Arg, Cif, CodePtr, Type as FfiType, arg};

use crate::{
    parser::ir::{context::Context, ids::TypeId, types::{FloatKind, Type}},
    vm::Value,
};

/// What a parameter or result is to the C ABI.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Int { bits: u32, signed: bool },
    F16,
    BF16,
    F32,
    F64,
    Ptr,
    Void,
}

impl Kind {
    pub fn of(ctx: &Context, ty: TypeId) -> Result<Kind, String> {
        Ok(match ctx.get_type(ty.base()) {
            Some(Type::Integer(bits)) | Some(Type::Signed(bits)) if matches!(*bits, 1 | 8 | 16 | 32 | 64 | 128) => Kind::Int { bits: (*bits).max(8), signed: true },
            Some(Type::Unsigned(bits)) if matches!(*bits, 1 | 8 | 16 | 32 | 64 | 128) => Kind::Int { bits: (*bits).max(8), signed: false },
            Some(Type::Index) => Kind::Int { bits: 64, signed: true },
            Some(Type::Ptr) => Kind::Ptr,
            Some(Type::Float(FloatKind::F16)) => Kind::F16,
            Some(Type::Float(FloatKind::BF16)) => Kind::BF16,
            Some(Type::Float(FloatKind::F32)) => Kind::F32,
            Some(Type::Float(FloatKind::F64)) => Kind::F64,
            other => return Err(format!("{other:?} has no C representation (integers up to 128 bits, f16 to f64, ptr)")),
        })
    }

    fn ffi(self) -> FfiType {
        match self {
            Kind::Int { bits: 8, signed: true } => FfiType::i8(),
            Kind::Int { bits: 8, signed: false } => FfiType::u8(),
            Kind::Int { bits: 16, signed: true } => FfiType::i16(),
            Kind::Int { bits: 16, signed: false } => FfiType::u16(),
            Kind::Int { bits: 32, signed: true } => FfiType::i32(),
            Kind::Int { bits: 32, signed: false } => FfiType::u32(),
            Kind::Int { signed: true, .. } => FfiType::i64(),
            Kind::Int { signed: false, .. } => FfiType::u64(),
            Kind::F32 => FfiType::f32(),
            Kind::F64 => FfiType::f64(),
            Kind::Ptr => FfiType::pointer(),
            Kind::Void => FfiType::void(),
            // not C types (`call` refuses them first): they travel in the boxed entry
            Kind::F16 | Kind::BF16 => FfiType::void(),
        }
    }

    /// Whether the C ABI has this type (`i128`, `f16` and `bf16` only travel in the boxed entry).
    pub fn is_c(self) -> bool {
        !matches!(self, Kind::F16 | Kind::BF16 | Kind::Int { bits: 128, .. })
    }
}

/// The C signature of a function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Signature {
    pub params: Vec<Kind>,
    pub ret: Kind,
    /// More arguments may follow the declared ones (`printf`); they are passed as `i64` or `f64` by their `Value`.
    pub variadic: bool,
    /// The libffi ABI to call it with when it is not the platform's default (`cc = "win64"`, `"stdcall"`, ...).
    pub abi: Option<libffi::middle::FfiAbi>,
}

impl Signature {
    /// From a function type `(A, B) -> C`.
    pub fn of(ctx: &Context, function_type: TypeId, variadic: bool) -> Result<Signature, String> {
        let Some(Type::Func(sig)) = ctx.get_type(function_type.base()) else { return Err("not a function type".into()) };
        let params = sig.inputs.iter().map(|t| Kind::of(ctx, *t)).collect::<Result<Vec<_>, _>>()?;
        let ret = match sig.outputs.as_slice() {
            [] => Kind::Void,
            [one] => Kind::of(ctx, *one)?,
            _ => return Err("a C function returns one value".into()),
        };
        Ok(Signature { params, ret, variadic, abi: None })
    }
}

/// One argument in the width the callee reads.
enum Slot {
    I8(i8),
    U8(u8),
    I16(i16),
    U16(u16),
    I32(i32),
    U32(u32),
    I64(i64),
    U64(u64),
    F32(f32),
    F64(f64),
    Ptr(usize),
}

fn slot(kind: Kind, value: &Value) -> Result<Slot, String> {
    Ok(match kind {
        Kind::Int { bits, signed } => {
            let n = value.int()?;
            match (bits, signed) {
                (8, true) => Slot::I8(n as i8),
                (8, false) => Slot::U8(n as u8),
                (16, true) => Slot::I16(n as i16),
                (16, false) => Slot::U16(n as u16),
                (32, true) => Slot::I32(n as i32),
                (32, false) => Slot::U32(n as u32),
                (_, true) => Slot::I64(n),
                (_, false) => Slot::U64(n as u64),
            }
        }
        Kind::F32 => Slot::F32(value.float()? as f32),
        Kind::F64 => Slot::F64(value.float()?),
        Kind::Ptr => Slot::Ptr(value.int()? as usize),
        Kind::F16 | Kind::BF16 => return Err("f16 and bf16 are not C types".into()),
        Kind::Void => return Err("a void parameter".into()),
    })
}

/// Calls the function at `entry` with `args`.
///
/// # Safety
/// `entry` must be a C function with exactly this signature; pointers in `args` must be valid for what it does with them. (The VM calls
/// addresses that a JIT compiled from the same IR, or that `dlsym` found for a declaration the author wrote.)
pub unsafe fn call(entry: usize, sig: &Signature, args: &[Value]) -> Result<Value, String> {
    if !sig.ret.is_c() || sig.params.iter().any(|k| !k.is_c()) {
        return Err("this signature has a type C has no equivalent for (i128, f16, bf16)".into());
    }
    if args.len() < sig.params.len() || (!sig.variadic && args.len() != sig.params.len()) {
        return Err(format!("takes {} arguments, got {}", sig.params.len(), args.len()));
    }
    let kinds: Vec<Kind> = args
        .iter()
        .enumerate()
        .map(|(i, a)| match sig.params.get(i) {
            Some(k) => Ok(*k),
            None => match a {
                Value::Int(_) => Ok(Kind::Int { bits: 64, signed: true }),
                Value::Float(_) => Ok(Kind::F64),
                Value::Wide(_) | Value::BigFloat(_) => Err("a value wider than 64 bits cannot be passed to C".to_owned()),
            },
        })
        .collect::<Result<_, _>>()?;
    let slots = kinds.iter().zip(args).map(|(k, a)| slot(*k, a)).collect::<Result<Vec<_>, _>>()?;
    let types: Vec<FfiType> = kinds.iter().map(|k| k.ffi()).collect();
    let cif = match (sig.variadic, sig.abi) {
        (true, None) => Cif::new_variadic(types, sig.params.len(), sig.ret.ffi()),
        (true, Some(abi)) => Cif::new_variadic_with_abi(types, sig.params.len(), sig.ret.ffi(), abi),
        (false, None) => Cif::new(types, sig.ret.ffi()),
        (false, Some(abi)) => Cif::new_with_abi(types, sig.ret.ffi(), abi),
    };
    let passed: Vec<Arg> = slots
        .iter()
        .map(|s| match s {
            Slot::I8(v) => arg(v),
            Slot::U8(v) => arg(v),
            Slot::I16(v) => arg(v),
            Slot::U16(v) => arg(v),
            Slot::I32(v) => arg(v),
            Slot::U32(v) => arg(v),
            Slot::I64(v) => arg(v),
            Slot::U64(v) => arg(v),
            Slot::F32(v) => arg(v),
            Slot::F64(v) => arg(v),
            Slot::Ptr(v) => arg(v),
        })
        .collect();
    let code = CodePtr(entry as *mut _);
    // SAFETY: the caller's contract. Integer results narrower than a register are read as a full register (libffi widens them).
    Ok(unsafe {
        match sig.ret {
            Kind::Void => {
                cif.call::<()>(code, &passed);
                Value::Int(0)
            }
            Kind::F32 => Value::Float(cif.call::<f32>(code, &passed) as f64),
            Kind::F64 => Value::Float(cif.call::<f64>(code, &passed)),
            Kind::Ptr => Value::Int(cif.call::<usize>(code, &passed) as i64),
            Kind::F16 | Kind::BF16 => unreachable!("refused above"),
            Kind::Int { bits, signed } => {
                let raw = cif.call::<i64>(code, &passed);
                Value::Int(match (bits, signed) {
                    (8, true) => raw as i8 as i64,
                    (8, false) => raw as u8 as i64,
                    (16, true) => raw as i16 as i64,
                    (16, false) => raw as u16 as i64,
                    (32, true) => raw as i32 as i64,
                    (32, false) => raw as u32 as i64,
                    _ => raw,
                })
            }
        }
    })
}
