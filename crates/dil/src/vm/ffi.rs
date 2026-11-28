//! Native calls: a function's signature, and calling an address with it through libffi.

use std::sync::{Arc, Mutex, OnceLock};

use libffi::middle::{Arg, Cif, CodePtr, Ret, Type as FfiType, arg};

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
    /// A struct passed or returned by value: C's layout, its fields scalars, pointers and structs (an array in it is a struct of its elements).
    Struct(StructId),
    Ptr,
    Void,
}

/// A struct by value, as C lays it out. Interned, so a [`Kind`] stays `Copy`.
#[derive(Debug, PartialEq, Eq)]
pub struct StructInfo {
    pub members: Vec<Member>,
    pub size: usize,
    pub align: usize,
}

/// One field of a [`StructInfo`], in the order it is declared, at its byte offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Member {
    pub kind: Kind,
    pub offset: usize,
}

/// A struct kind, by number in the table of the ones made so far.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StructId(u32);

fn table() -> &'static Mutex<Vec<Arc<StructInfo>>> {
    static TABLE: OnceLock<Mutex<Vec<Arc<StructInfo>>>> = OnceLock::new();
    TABLE.get_or_init(Mutex::default)
}

impl StructId {
    pub fn info(self) -> Arc<StructInfo> {
        table().lock().expect("not poisoned")[self.0 as usize].clone()
    }

    /// The struct whose fields are `kinds`, laid out as C does: each at a multiple of its alignment, the whole padded to the largest.
    pub fn of(kinds: &[Kind]) -> Result<StructId, String> {
        let mut members = Vec::with_capacity(kinds.len());
        let (mut at, mut align) = (0usize, 1usize);
        for &kind in kinds {
            let (size, a) = kind.size_align()?;
            at = at.div_ceil(a) * a;
            members.push(Member { kind, offset: at });
            at += size;
            align = align.max(a);
        }
        if members.is_empty() {
            return Err("a struct with no fields has no C form".into());
        }
        let info = StructInfo { members, size: at.div_ceil(align) * align, align };
        let mut all = table().lock().expect("not poisoned");
        if let Some(i) = all.iter().position(|known| **known == info) {
            return Ok(StructId(i as u32));
        }
        all.push(Arc::new(info));
        Ok(StructId((all.len() - 1) as u32))
    }
}

impl Kind {
    /// Bytes and alignment in memory, for what C can pass.
    fn size_align(self) -> Result<(usize, usize), String> {
        Ok(match self {
            Kind::Int { bits, .. } => {
                let n = c_bits(bits) as usize / 8;
                (n, n)
            }
            Kind::F32 => (4, 4),
            Kind::F64 => (8, 8),
            Kind::Ptr => (std::mem::size_of::<usize>(), std::mem::align_of::<usize>()),
            Kind::Struct(id) => {
                let info = id.info();
                (info.size, info.align)
            }
            other => return Err(format!("{} has no place in a C struct", other.describe())),
        })
    }

    /// [`Kind::of`] for the places that have no struct by value: a boxed entry, a call from native code, an exported function, a callback.
    pub fn of_scalar(ctx: &Context, ty: TypeId) -> Result<Kind, String> {
        match Kind::of(ctx, ty)? {
            Kind::Struct(_) => Err("a struct by value is passed to a C function the program declares (`extern`), not through a boxed entry, a callback or native code".into()),
            kind => Ok(kind),
        }
    }

    /// The kind of a field of a struct passed to C: what C can hold in one (an array is a struct of its elements).
    fn of_field(ctx: &Context, ty: TypeId) -> Result<Kind, String> {
        if let Some(Type::Array { elem, len }) = ctx.get_type(ty.base()) {
            let n = len.value().ok_or("an array of unknown length in a struct passed to C")? as usize;
            let one = Kind::of_field(ctx, *elem)?;
            return Ok(Kind::Struct(StructId::of(&vec![one; n])?));
        }
        let kind = Kind::of(ctx, ty)?;
        if !kind.is_c() || matches!(kind, Kind::Void) {
            return Err(format!("{} has no place in a C struct", kind.describe()));
        }
        Ok(kind)
    }

    /// The kind of a struct type passed to C by value: `struct<c, ...>` (the language's own layout is not C's, and the struct is not told which it is).
    fn of_struct(ctx: &Context, ty: TypeId) -> Result<Kind, String> {
        use crate::parser::ir::types::{AggKind, Repr};
        let Some(Type::Aggregate { kind, fields, repr }) = ctx.get_type(ty.base()) else {
            return Err("not a struct".into());
        };
        if *kind != AggKind::Struct {
            return Err("a union has no C form by value (pass a pointer)".into());
        }
        if *repr != Repr::C {
            return Err("a struct passed to C is written `struct<c, ...>` (or `tuple<c, ...>`): the language's own layout is not C's (and `packed` is not a C struct)".into());
        }
        let kinds = fields.iter().map(|f| Kind::of_field(ctx, f.ty)).collect::<Result<Vec<_>, _>>()?;
        Ok(Kind::Struct(StructId::of(&kinds)?))
    }
}

impl Kind {
    pub fn of(ctx: &Context, ty: TypeId) -> Result<Kind, String> {
        // the descriptor a lowered memref is (as MLIR has it): two pointers, the offset, and the sizes and the strides as an array each
        // (a memref of rank 0 has neither array)
        // (it is C's layout, which is what the lowering makes it: a struct of the language's own layout that has the same fields is not one)
        if let Some(Type::Aggregate { fields, repr: crate::parser::ir::types::Repr::C, .. }) = ctx.get_type(ty.base()) {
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
        if matches!(ctx.get_type(ty.base()), Some(Type::Aggregate { .. })) {
            return Kind::of_struct(ctx, ty);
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
            Kind::Struct(id) => FfiType::structure(id.info().members.iter().map(|m| m.kind.ffi()).collect::<Vec<_>>()),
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
            Kind::Struct(id) => format!("a struct of {} bytes", id.info().size),
            Kind::Void => "nothing".into(),
        }
    }
}

impl Signature {
    /// This signature if it has no struct by value (what a boxed entry, an exported function and a callback can have).
    pub fn scalars(self) -> Result<Signature, String> {
        let has = |k: &Kind| matches!(k, Kind::Struct(_));
        if has(&self.ret) || self.params.iter().any(has) {
            return Err("a struct by value is only passed to a C function the program declares".into());
        }
        Ok(self)
    }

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
    /// A struct by value: its bytes as C lays them out.
    Bytes(Vec<u8>),
}

/// `value` as the bytes C holds it in, at the start of `out`.
fn write(kind: Kind, value: &Value, out: &mut [u8]) -> Result<(), String> {
    match kind {
        Kind::Int { bits, .. } => {
            let n = c_bits(bits) as usize / 8;
            super::memory::put_uint(&mut out[..n], value.int()? as u64 as u128, super::memory::NATIVE_LITTLE);
        }
        Kind::F32 => out[..4].copy_from_slice(&(value.float()? as f32).to_ne_bytes()),
        Kind::F64 => out[..8].copy_from_slice(&value.float()?.to_ne_bytes()),
        Kind::Ptr => out[..std::mem::size_of::<usize>()].copy_from_slice(&(value.int()? as usize).to_ne_bytes()),
        Kind::Struct(id) => {
            let info = id.info();
            let Value::Struct(fields) = value else {
                return Err("a struct argument is a struct value".into());
            };
            if fields.len() != info.members.len() {
                return Err(format!("a struct of {} fields, given {}", info.members.len(), fields.len()));
            }
            for (member, field) in info.members.iter().zip(fields.iter()) {
                write(member.kind, field, &mut out[member.offset..])?;
            }
        }
        other => return Err(format!("{} cannot be in a C struct", other.describe())),
    }
    Ok(())
}

/// The value of the bytes at the start of `bytes`.
fn read(kind: Kind, bytes: &[u8]) -> Value {
    match kind {
        Kind::Int { bits, .. } => {
            let n = c_bits(bits) as usize / 8;
            let word = super::memory::get_uint(&bytes[..n], super::memory::NATIVE_LITTLE) as u64;
            // the VM keeps an integer as its low `bits`, zero above (see `num`)
            Value::Int((word & super::num::mask(bits)) as i64)
        }
        Kind::F32 => Value::Float(f64::from(f32::from_ne_bytes(bytes[..4].try_into().expect("four bytes")))),
        Kind::F64 => Value::Float(f64::from_ne_bytes(bytes[..8].try_into().expect("eight bytes"))),
        Kind::Ptr => Value::Int(usize::from_ne_bytes(bytes[..std::mem::size_of::<usize>()].try_into().expect("a word")) as i64),
        Kind::Struct(id) => {
            let info = id.info();
            Value::Struct(Arc::new(info.members.iter().map(|m| read(m.kind, &bytes[m.offset..])).collect()))
        }
        _ => Value::Int(0),
    }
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
        Kind::Struct(id) => {
            let mut bytes = vec![0u8; id.info().size];
            write(kind, value, &mut bytes)?;
            Slot::Bytes(bytes)
        }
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
            Slot::Bytes(b) => arg(&b[0]),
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
            Kind::Struct(id) => {
                // room for the whole struct, in words (libffi writes a register's worth at least)
                let info = id.info();
                let mut buffer = vec![0u64; info.size.div_ceil(8).max(1)];
                cif.call_return_into(code, &passed, Ret::new(&mut buffer[0]));
                // SAFETY: the buffer is `info.size` bytes or more, and a `u64` has no padding
                let bytes = std::slice::from_raw_parts(buffer.as_ptr() as *const u8, buffer.len() * 8);
                read(sig.ret, bytes)
            }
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

#[cfg(test)]
mod tests {
    use super::*;

    const I32: Kind = Kind::Int { bits: 32, signed: true };
    const I64: Kind = Kind::Int { bits: 64, signed: true };
    const U8: Kind = Kind::Int { bits: 8, signed: false };
    const I16: Kind = Kind::Int { bits: 16, signed: true };

    fn st(kinds: &[Kind]) -> Kind {
        Kind::Struct(StructId::of(kinds).unwrap())
    }

    fn value(fields: Vec<Value>) -> Value {
        Value::Struct(Arc::new(fields))
    }

    fn sig(params: Vec<Kind>, ret: Kind) -> Signature {
        Signature { params, ret, variadic: false, abi: None }
    }

    fn fields(v: &Value) -> Vec<Value> {
        match v {
            Value::Struct(f) => f.to_vec(),
            other => panic!("not a struct: {other:?}"),
        }
    }

    #[repr(C)]
    struct Pair {
        a: i32,
        b: i32,
    }

    extern "C" fn add_pair(p: Pair, k: i64) -> i64 {
        i64::from(p.a) + i64::from(p.b) + k
    }

    #[repr(C)]
    struct Big {
        a: i64,
        b: i64,
        c: i64,
        d: i64,
    }

    extern "C" fn sum_big(b: Big) -> i64 {
        b.a + b.b + b.c + b.d
    }

    extern "C" fn make_big(x: i64) -> Big {
        Big { a: x, b: x * 2, c: x * 3, d: x * 4 }
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Floats {
        x: f32,
        y: f32,
    }

    extern "C" fn scale(f: Floats, k: f32) -> Floats {
        Floats { x: f.x * k, y: f.y * k }
    }

    #[repr(C)]
    struct Mixed {
        tag: u8,
        v: f64,
        n: i16,
    }

    extern "C" fn mix(m: Mixed) -> Mixed {
        Mixed { tag: m.tag + 1, v: m.v * 2.0, n: m.n - 1 }
    }

    #[repr(C)]
    struct Nested {
        inner: Pair,
        arr: [i16; 3],
        d: f64,
    }

    extern "C" fn nested(n: Nested) -> f64 {
        f64::from(n.inner.a) + f64::from(n.inner.b) + n.arr.iter().map(|x| f64::from(*x)).sum::<f64>() + n.d
    }

    #[test]
    fn the_layout_of_a_struct_is_cs() {
        let info = StructId::of(&[U8, Kind::F64, I16]).unwrap().info();
        let offsets: Vec<usize> = info.members.iter().map(|m| m.offset).collect();
        assert_eq!((offsets, info.size, info.align), (vec![0, 8, 16], 24, 8));
        assert_eq!(std::mem::size_of::<Mixed>(), 24);
        // the same fields are the same struct
        assert_eq!(StructId::of(&[I32, I32]).unwrap(), StructId::of(&[I32, I32]).unwrap());
        assert!(StructId::of(&[]).is_err());
    }

    #[test]
    fn a_struct_goes_in_registers_and_comes_back() {
        let pair = st(&[I32, I32]);
        let r = unsafe { call(add_pair as *const () as usize, &sig(vec![pair, I64], I64), &[value(vec![Value::Int(3), Value::Int(4)]), Value::Int(100)]) };
        assert_eq!(r, Ok(Value::Int(107)));
        // two floats: a vector register on some targets
        let floats = st(&[Kind::F32, Kind::F32]);
        let r = unsafe { call(scale as *const () as usize, &sig(vec![floats, Kind::F32], floats), &[value(vec![Value::Float(1.5), Value::Float(-2.0)]), Value::Float(2.0)]) }.unwrap();
        assert_eq!(fields(&r), [Value::Float(3.0), Value::Float(-4.0)]);
    }

    #[test]
    fn a_struct_too_big_for_registers_goes_by_memory() {
        let big = st(&[I64, I64, I64, I64]);
        let args = [value(vec![Value::Int(1), Value::Int(2), Value::Int(3), Value::Int(4)])];
        assert_eq!(unsafe { call(sum_big as *const () as usize, &sig(vec![big], I64), &args) }, Ok(Value::Int(10)));
        let r = unsafe { call(make_big as *const () as usize, &sig(vec![I64], big), &[Value::Int(5)]) }.unwrap();
        assert_eq!(fields(&r), [Value::Int(5), Value::Int(10), Value::Int(15), Value::Int(20)]);
    }

    #[test]
    fn padding_mixed_fields_and_nesting() {
        let mixed = st(&[U8, Kind::F64, I16]);
        let r = unsafe { call(mix as *const () as usize, &sig(vec![mixed], mixed), &[value(vec![Value::Int(7), Value::Float(1.25), Value::Int(10)])]) }.unwrap();
        assert_eq!(fields(&r), [Value::Int(8), Value::Float(2.5), Value::Int(9)]);
        // a struct in a struct, and an array in one (a struct of its elements)
        let pair = st(&[I32, I32]);
        let array = st(&[I16, I16, I16]);
        let outer = st(&[pair, array, Kind::F64]);
        let arg = value(vec![
            value(vec![Value::Int(1), Value::Int(2)]),
            value(vec![Value::Int(10), Value::Int(20), Value::Int(30)]),
            Value::Float(0.5),
        ]);
        assert_eq!(unsafe { call(nested as *const () as usize, &sig(vec![outer], Kind::F64), &[arg]) }, Ok(Value::Float(63.5)));
    }

    #[test]
    fn a_struct_argument_must_be_the_struct_the_signature_says() {
        let pair = st(&[I32, I32]);
        let wrong = unsafe { call(add_pair as *const () as usize, &sig(vec![pair, I64], I64), &[value(vec![Value::Int(1)]), Value::Int(0)]) };
        assert!(wrong.unwrap_err().contains("a struct of 2 fields, given 1"));
        let not_a_struct = unsafe { call(add_pair as *const () as usize, &sig(vec![pair, I64], I64), &[Value::Int(1), Value::Int(0)]) };
        assert!(not_a_struct.unwrap_err().contains("a struct value"));
    }
}
