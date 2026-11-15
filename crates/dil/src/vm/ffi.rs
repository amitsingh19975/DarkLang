//! Native calls: a function's signature, and calling an address with it through libffi.

use libffi::middle::{Arg, Cif, CodePtr, Type as FfiType, arg};

use crate::{
    parser::ir::{
        context::Context,
        ids::TypeId,
        types::{FloatKind, Type},
    },
    vm::Value,
};

/// What a parameter or result is to the C ABI.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Int {
        bits: u32,
        signed: bool,
    },
    F16,
    BF16,
    /// One of the small floats (`f8E5M2`, `f4E2M1FN`, `tf32`, …).
    Narrow(FloatKind),
    F32,
    F64,
    /// x87 extended (80 bits).
    F80,
    F128,
    /// IBM double-double (two `f64`).
    PpcF128,
    /// A fixed vector of `lanes` lanes (all the dimensions together), passed as the address of its lanes laid out as in memory.
    Vector {
        elem: Scalar,
        lanes: u32,
    },
    /// A memref of `rank` dimensions, passed as the address of its descriptor: `alloc`, `aligned`, `offset`, `rank` sizes, `rank` strides, each a
    /// word (what `memref<..>` is in memory, and what the VM's lowered `struct<alloc, aligned, offset, size.., stride..>` is).
    Memref {
        rank: usize,
    },
    Ptr,
    Void,
}

impl Kind {
    pub fn of(ctx: &Context, ty: TypeId) -> Result<Kind, String> {
        // the descriptor a lowered memref is (as MLIR has it): two pointers, the offset, and the sizes and the strides as an array each
        // (a memref of rank 0 has neither array)
        if let Some(Type::Aggregate { fields, .. }) = ctx.get_type(ty.base()) {
            let is = |t: TypeId, want: &Type| ctx.get_type(t.base()) == Some(want);
            let head = fields.len() >= 3
                && is(fields[0].ty, &Type::Ptr)
                && is(fields[1].ty, &Type::Ptr)
                && is(fields[2].ty, &Type::Index);
            if head && fields.len() == 3 {
                return Ok(Kind::Memref { rank: 0 });
            }
            if head && fields.len() == 5 {
                let array = |t: TypeId| match ctx.get_type(t.base()) {
                    Some(Type::Array { elem, len }) if is(*elem, &Type::Index) => len.value(),
                    _ => None,
                };
                if let (Some(n), Some(m)) = (array(fields[3].ty), array(fields[4].ty)) {
                    if n == m && n > 0 {
                        return Ok(Kind::Memref { rank: n as usize });
                    }
                }
            }
        }
        if let Some(Type::Vector { elem, dims }) = ctx.get_type(ty.base()) {
            let mut lanes = 1u32;
            for d in dims {
                match d {
                    crate::parser::ir::types::VecDim::Fixed(n) => {
                        lanes = lanes
                            .checked_mul(*n)
                            .ok_or("a vector with too many lanes")?
                    }
                    // the machine's size: a scalable vector is passed as the lanes it has here
                    crate::parser::ir::types::VecDim::Scalable(n) => {
                        lanes = lanes
                            .checked_mul(*n * super::memory::vscale() as u32)
                            .ok_or("a vector with too many lanes")?
                    }
                    crate::parser::ir::types::VecDim::Param(_) => {
                        return Err("a generic vector has no size to pass".into());
                    }
                }
            }
            let scalar = match Kind::of(ctx, *elem)? {
                Kind::Int { bits, signed } => Scalar::Int { bits, signed },
                Kind::F16 => Scalar::F16,
                Kind::BF16 => Scalar::BF16,
                Kind::F32 => Scalar::F32,
                Kind::F64 => Scalar::F64,
                Kind::F80 => Scalar::F80,
                Kind::F128 => Scalar::F128,
                Kind::PpcF128 => Scalar::PpcF128,
                other => return Err(format!("a vector of {other:?} has no boxed form")),
            };
            return Ok(Kind::Vector {
                elem: scalar,
                lanes,
            });
        }
        Ok(match ctx.get_type(ty.base()) {
            Some(Type::Memref { dims, .. }) => Kind::Memref { rank: dims.len() },
            Some(Type::Integer(bits)) if *bits >= 1 => Kind::Int {
                bits: *bits,
                signed: true,
            },
            Some(Type::Signed(bits)) if *bits >= 1 => Kind::Int {
                bits: *bits,
                signed: true,
            },
            Some(Type::Unsigned(bits)) if *bits >= 1 => Kind::Int {
                bits: *bits,
                signed: false,
            },
            Some(Type::Mxi8) => Kind::Int {
                bits: 8,
                signed: true,
            },
            Some(Type::Index) => Kind::Int {
                bits: 64,
                signed: true,
            },
            Some(Type::Ptr) => Kind::Ptr,
            // a function as a value is its address
            Some(Type::Func(_)) => Kind::Ptr,
            Some(Type::Float(FloatKind::F16)) => Kind::F16,
            Some(Type::Float(FloatKind::BF16)) => Kind::BF16,
            Some(Type::Float(FloatKind::F32)) => Kind::F32,
            Some(Type::Float(FloatKind::F64)) => Kind::F64,
            Some(Type::Float(FloatKind::F80)) => Kind::F80,
            Some(Type::Float(FloatKind::F128)) => Kind::F128,
            Some(Type::Float(FloatKind::PpcF128)) => Kind::PpcF128,
            // the 8-bit, 6-bit and 4-bit floats and tf32: in memory and in the boxed entries, not in C
            Some(Type::Float(k)) if k.format().is_some() => Kind::Narrow(*k),
            other => {
                return Err(format!(
                    "{other:?} has no C representation (integers, f16 to f128, !llvm.ptr)"
                ));
            }
        })
    }

    pub(crate) fn ffi(self) -> FfiType {
        match self {
            Kind::Int { bits, signed } => match (c_bits(bits), signed) {
                (8, true) => FfiType::i8(),
                (8, false) => FfiType::u8(),
                (16, true) => FfiType::i16(),
                (16, false) => FfiType::u16(),
                (32, true) => FfiType::i32(),
                (32, false) => FfiType::u32(),
                (_, true) => FfiType::i64(),
                (_, false) => FfiType::u64(),
            },
            Kind::F32 => FfiType::f32(),
            Kind::F64 => FfiType::f64(),
            Kind::Ptr => FfiType::pointer(),
            Kind::Void => FfiType::void(),
            // not C types (`call` refuses them first): they travel in the boxed entry
            Kind::F16
            | Kind::BF16
            | Kind::Narrow(_)
            | Kind::F80
            | Kind::F128
            | Kind::PpcF128
            | Kind::Memref { .. }
            | Kind::Vector { .. } => FfiType::void(),
        }
    }

    /// Whether the C ABI (libffi) has this type: integers up to 64 bits, `f32`, `f64`, pointers. The rest only travel in the boxed entry.
    pub fn is_c(self) -> bool {
        match self {
            Kind::Int { bits, .. } => bits <= 64,
            Kind::F16
            | Kind::BF16
            | Kind::Narrow(_)
            | Kind::F80
            | Kind::F128
            | Kind::PpcF128
            | Kind::Memref { .. }
            | Kind::Vector { .. } => false,
            _ => true,
        }
    }
}

/// The width of the C integer type that holds an integer of `bits` bits.
fn c_bits(bits: u32) -> u32 {
    match bits {
        0..=8 => 8,
        9..=16 => 16,
        17..=32 => 32,
        _ => 64,
    }
}

/// The element of a vector kind: a scalar that has a size in memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scalar {
    Int { bits: u32, signed: bool },
    F16,
    BF16,
    F32,
    F64,
    F80,
    F128,
    PpcF128,
}

impl Scalar {
    pub fn kind(self) -> Kind {
        match self {
            Scalar::Int { bits, signed } => Kind::Int { bits, signed },
            Scalar::F16 => Kind::F16,
            Scalar::BF16 => Kind::BF16,
            Scalar::F32 => Kind::F32,
            Scalar::F64 => Kind::F64,
            Scalar::F80 => Kind::F80,
            Scalar::F128 => Kind::F128,
            Scalar::PpcF128 => Kind::PpcF128,
        }
    }

    /// Bytes in memory: an integer takes the next power of two of the bytes it needs, `f80` and the 128 bit floats take 16.
    pub fn bytes(self) -> usize {
        match self {
            Scalar::Int { bits, .. } => (bits as usize).div_ceil(8).next_power_of_two(),
            Scalar::F16 | Scalar::BF16 => 2,
            Scalar::F32 => 4,
            Scalar::F64 => 8,
            Scalar::F80 | Scalar::F128 | Scalar::PpcF128 => 16,
        }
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

impl Kind {
    /// The kind as a program writes the type (`i64`, `f32`, `ptr`).
    pub fn describe(self) -> String {
        match self {
            Kind::Int { bits, .. } => format!("i{bits}"),
            Kind::F16 => "f16".into(),
            Kind::Narrow(k) => k.name().into(),
            Kind::BF16 => "bf16".into(),
            Kind::F32 => "f32".into(),
            Kind::F64 => "f64".into(),
            Kind::F80 => "f80".into(),
            Kind::F128 => "f128".into(),
            Kind::PpcF128 => "ppc_f128".into(),
            Kind::Vector { lanes, .. } => format!("a vector of {lanes} lanes"),
            Kind::Memref { rank } => format!("a memref of rank {rank}"),
            Kind::Ptr => "ptr".into(),
            Kind::Void => "nothing".into(),
        }
    }
}

impl Signature {
    /// The result's kind, when there is one.
    pub fn ret_kind(&self) -> Option<Kind> {
        (self.ret != Kind::Void).then_some(self.ret)
    }

    /// From a function type `(A, B) -> C`.
    pub fn of(ctx: &Context, function_type: TypeId, variadic: bool) -> Result<Signature, String> {
        let Some(Type::Func(sig)) = ctx.get_type(function_type.base()) else {
            return Err("not a function type".into());
        };
        let params = sig
            .inputs
            .iter()
            .map(|t| Kind::of(ctx, *t))
            .collect::<Result<Vec<_>, _>>()?;
        let ret = match sig.outputs.as_slice() {
            [] => Kind::Void,
            [one] => Kind::of(ctx, *one)?,
            _ => return Err("a C function returns one value".into()),
        };
        Ok(Signature {
            params,
            ret,
            variadic,
            abi: None,
        })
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
            match (c_bits(bits), signed) {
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
        Kind::F16
        | Kind::BF16
        | Kind::Narrow(_)
        | Kind::F80
        | Kind::F128
        | Kind::PpcF128
        | Kind::Memref { .. }
        | Kind::Vector { .. } => return Err("this type is not a C type".into()),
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
        return Err(format!(
            "takes {} arguments, got {}",
            sig.params.len(),
            args.len()
        ));
    }
    let kinds: Vec<Kind> = args
        .iter()
        .enumerate()
        .map(|(i, a)| match sig.params.get(i) {
            Some(k) => Ok(*k),
            None => match a {
                Value::Int(_) => Ok(Kind::Int {
                    bits: 64,
                    signed: true,
                }),
                Value::Float(_) => Ok(Kind::F64),
                Value::Wide(_) | Value::BigFloat(_) => {
                    Err("a value wider than 64 bits cannot be passed to C".to_owned())
                }
                Value::Struct(_) | Value::Vector(_) | Value::Simd(_) => {
                    Err("an aggregate or a vector cannot be passed to C by value".to_owned())
                }
            },
        })
        .collect::<Result<_, _>>()?;
    let slots = kinds
        .iter()
        .zip(args)
        .map(|(k, a)| slot(*k, a))
        .collect::<Result<Vec<_>, _>>()?;
    let types: Vec<FfiType> = kinds.iter().map(|k| k.ffi()).collect();
    let cif = match (sig.variadic, sig.abi) {
        (true, None) => Cif::new_variadic(types, sig.params.len(), sig.ret.ffi()),
        (true, Some(abi)) => {
            Cif::new_variadic_with_abi(types, sig.params.len(), sig.ret.ffi(), abi)
        }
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
            Kind::F16
            | Kind::BF16
            | Kind::Narrow(_)
            | Kind::F80
            | Kind::F128
            | Kind::PpcF128
            | Kind::Memref { .. }
            | Kind::Vector { .. } => unreachable!("refused above"),
            // the VM keeps an integer as its low `bits`, zero above (see `num`)
            Kind::Int { bits, .. } => {
                Value::Int((cif.call::<i64>(code, &passed) as u64 & super::num::mask(bits)) as i64)
            }
        }
    })
}
