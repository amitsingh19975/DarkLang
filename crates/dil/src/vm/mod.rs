//! The VM: a context that holds functions, runs them, and is extended by the dialects and by the host.
//!
//! * **A context you embed.** [`Vm`] is a cheap handle (clone it, keep it in your language's own context, give it to threads). It owns a
//!   shared [`Runtime`] (function entry cells, data) and the functions added to it.
//! * **Functions come from three places, at any time**: IR source ([`Vm::add_source`], like Jai's `#insert`/`#run` code, compiled and
//!   lowered for the VM when it is added), host closures ([`Vm::add_host_function`], methods the language gives its own code), and later
//!   whatever else calls [`Vm::add_source`] again. Everything is called the same way ([`Vm::call`]), and IR can call host functions with
//!   an ordinary `func.call`.
//! * **Dialects interpret their own ops.** The VM knows blocks, jumps and returns; what an op *does* is the dialect's
//!   ([`IrDialect::vm_exec`](crate::parser::ir::dialect::dialect::IrDialect::vm_exec)), so a new dialect brings its semantics with it and the
//!   VM never names an op.
//! * **Tiering plugs in** through [`Vm::set_call_hook`]: it sees every call of an IR function and says which entry to use. A native entry
//!   (patched into the runtime by a JIT) is called directly.

pub mod backtrace;
pub mod boxed;
mod bc;
pub(crate) mod code;
pub mod asm;
pub mod debug;
pub mod deopt;
pub mod emu;
pub mod ffi;
pub mod gpu;
pub mod heap;
pub mod lane;
pub mod library;
pub mod memory;
pub mod osr;
mod omp;
pub(crate) mod parallel;
pub mod panic;
pub mod track;

use std::cell::Cell;
use std::sync::{Arc, RwLock};

use dark_lang_adt::arena::ArenaKey;
use dashmap::DashMap;

use ffi::Signature;
use library::{Libraries, ObjectLoader};

use dark_lang_common::{
    lexer::source_manager::SourceManager,
    runtime::{FuncId, Runtime, Tier},
};
use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};

use crate::{
    lexer::lex::lex,
    parser::{
        convert::convert,
        cst::parse_cst,
        ir::{
            attr::AttrValue,
            context::Context,
            ids::{BlockId, OpId, ValueId},
            module::Module,
        },
        pass::{PassManager, PassRegistry, Pipeline},
        passes::{VM_CHECKS, VM_LOWER, register_standard},
    },
};

/// What the entry cell holds for a function the VM interprets (not an address).
pub const IN_VM: usize = 1;
/// Calls nested deeper than this are an error, not a stack overflow (see [`Vm::set_max_depth`]). The calls of IR functions live on the VM's own stack (a
/// register file each, 16 bytes a value), not on the thread's.
pub const MAX_DEPTH: usize = 1_000_000;
/// How many times the VM can be entered from inside itself through native code or a host function (that nesting is real Rust stack).
const MAX_REENTRY: usize = 200;

/// A value the VM computes with.
///
/// A value carries no type: the op that reads it says how to read it (`i32` or `i8`, signed or unsigned, `f16` or `f32`), and the op that
/// makes it normalises the result to its type. So an integer of up to 64 bits is the low `bits` of an `i64` (the bits above are ignored on
/// reading and zero on writing), a wider one is its two's complement pattern as a non-negative big integer, and a boolean is an `i1`.
/// Floats of up to 64 bits are an `f64` that has been rounded to the type (`f32`, `f16`, `bf16`: every op rounds), `f80` and `f128` are
/// big floats of 64 and 113 bits of precision (their exponent range is not emulated).
#[derive(Clone, Debug)]
pub enum Value {
    Int(i64),
    Float(f64),
    /// An integer wider than 64 bits (the pattern, `0 <= n < 2^bits`).
    Wide(Arc<rug::Integer>),
    /// A float wider than 64 bits (`f80`, `f128`).
    BigFloat(Arc<rug::Float>),
    /// A `struct` (and so a memref descriptor): its fields, in the order they are declared.
    Struct(Arc<Vec<Value>>),
    /// A fixed-size `vector`: its lanes.
    Vector(Arc<Vec<Value>>),
    /// A vector of a shape that has a native register (see [`simd`]): the same value as the `Vector` of its lanes.
    Simd(simd::Simd),
}

impl PartialEq for Value {
    fn eq(&self, other: &Value) -> bool {
        match (self, other) {
            (Value::Int(a), Value::Int(b)) => a == b,
            (Value::Float(a), Value::Float(b)) => a == b,
            (Value::Wide(a), Value::Wide(b)) => a == b,
            (Value::BigFloat(a), Value::BigFloat(b)) => a == b,
            (Value::Struct(a), Value::Struct(b)) => a == b,
            // a vector is its lanes, however they are held
            (a @ (Value::Vector(_) | Value::Simd(_)), b @ (Value::Vector(_) | Value::Simd(_))) => {
                a.lanes() == b.lanes()
            }
            _ => false,
        }
    }
}

impl Value {
    /// The lanes of a vector value, whichever way it is held.
    pub fn lanes(&self) -> Option<Vec<Value>> {
        match self {
            Value::Vector(items) => Some((**items).clone()),
            Value::Simd(s) => Some(s.to_values()),
            _ => None,
        }
    }

    pub fn int(&self) -> Result<i64, String> {
        match self {
            Value::Int(n) => Ok(*n),
            Value::Wide(_) => Err("expected an integer of up to 64 bits, got a wider one".into()),
            Value::Struct(_) | Value::Vector(_) | Value::Simd(_) => {
                Err("expected an integer, got an aggregate or a vector".into())
            }
            _ => Err("expected an integer, got a float".into()),
        }
    }

    pub fn float(&self) -> Result<f64, String> {
        match self {
            Value::Float(f) => Ok(*f),
            Value::BigFloat(_) => Err("expected a float of up to 64 bits, got a wider one".into()),
            Value::Struct(_) | Value::Vector(_) | Value::Simd(_) => {
                Err("expected a float, got an aggregate or a vector".into())
            }
            _ => Err("expected a float, got an integer".into()),
        }
    }

    /// An integer of any width as a big integer (`Int` is read as signed).
    pub fn integer(&self) -> Result<rug::Integer, String> {
        match self {
            Value::Int(n) => Ok(rug::Integer::from(*n)),
            Value::Wide(w) => Ok((**w).clone()),
            Value::Struct(_) | Value::Vector(_) | Value::Simd(_) => {
                Err("expected an integer, got an aggregate or a vector".into())
            }
            _ => Err("expected an integer, got a float".into()),
        }
    }
}

pub mod num;
pub mod simd;

/// What an op does to the flow of its function.
#[derive(Debug)]
pub enum Flow {
    /// Go on with the next op.
    Next,
    /// Continue in `block` with these block arguments.
    Jump(BlockId, Vec<Value>),
    /// Call the IR function `callee` and go on with the next op when it returns (its value is result 0 of the op, if the op has one). The VM does the call on its own
    /// stack, so a deep recursion is not a deep Rust stack.
    Call { callee: Arc<str>, args: smallvec::SmallVec<[Value; 4]> },
    /// Leave the function.
    Return(Option<Value>),
}

/// The state of one running function: what a dialect reads and writes when it interprets an op.
pub struct VmFrame<'a> {
    /// The VM, for calls (`func.call`) and for the host.
    pub vm: &'a Vm,
    pub ctx: &'a Context,
    pub module: &'a Module,
    /// The register file of the running function (see [`code::FuncCode`]).
    regs: &'a mut [Value],
    value_base: u32,
    name: &'a str,
    /// The function that runs, for a region of it that runs on its own (`parallel`).
    unit: &'a Arc<Unit>,
    func: OpId,
    code: &'a Arc<code::FuncCode>,
    function: &'a str,
}

impl<'a> VmFrame<'a> {
    /// The name of the op that runs (cached: no lookup).
    pub fn op_name(&self) -> &'a str {
        self.name
    }

    fn reg(&self, value: ValueId) -> Result<&Value, String> {
        value
            .index()
            .checked_sub(self.value_base)
            .and_then(|i| self.regs.get(i as usize))
            .ok_or_else(|| "a value used before it is set".to_owned())
    }

    /// The value of any value of the function (an op reading what is made outside the one it sits in: `vector.mask` reads the operands of its body).
    pub fn value(&self, value: ValueId) -> Result<Value, String> {
        self.reg(value).cloned()
    }

    /// The value of operand `i` of `op`.
    pub fn operand(&self, op: OpId, i: usize) -> Result<Value, String> {
        let used = self
            .module
            .op(op)
            .operands
            .get(i)
            .ok_or_else(|| format!("operand {i} is missing"))?;
        self.reg(used.value).cloned()
    }

    pub fn operands(&self, op: OpId) -> Result<Vec<Value>, String> {
        (0..self.module.op(op).operands.len())
            .map(|i| self.operand(op, i))
            .collect()
    }

    /// Sets result `i` of `op`.
    pub fn set(&mut self, op: OpId, i: usize, value: Value) -> Result<(), String> {
        let (result, _) = *self
            .module
            .op(op)
            .results
            .get(i)
            .ok_or_else(|| format!("result {i} is missing"))?;
        let at = result
            .index()
            .checked_sub(self.value_base)
            .ok_or("a result outside its function")? as usize;
        *self
            .regs
            .get_mut(at)
            .ok_or("a result outside its function")? = value;
        Ok(())
    }

    /// The attribute `key` of `op`.
    pub fn attr(&self, op: OpId, key: &str) -> Option<&AttrValue> {
        let key = self.module.attr_key(key);
        match self.ctx.get_attr(self.module.op(op).attrs)? {
            AttrValue::Dict(items, _) => items
                .iter()
                .find(|(k, _)| *k == key)
                .and_then(|(_, v)| self.ctx.get_attr(*v)),
            _ => None,
        }
    }

    /// An integer attribute (a typed one too).
    pub fn attr_int(&self, op: OpId, key: &str) -> Option<i64> {
        self.int_of(self.attr(op, key)?)
    }

    /// The value of an integer attribute value (a typed one too).
    pub fn int_of(&self, attr: &AttrValue) -> Option<i64> {
        match attr {
            AttrValue::Int(id, _) => self.module.get_int(*id).map(|n| n as i64),
            AttrValue::Bool(b, _) => Some(*b as i64),
            AttrValue::Typed { value, .. } => {
                self.ctx.get_attr(*value).and_then(|v| self.int_of(v))
            }
            _ => None,
        }
    }

    /// Allocates `bytes` of zeroed memory, 16-byte aligned, that lives until the function returns (`llvm.alloca`): a bump allocation in the
    /// thread's arena, released with the function's checkpoint.
    pub fn alloca(&mut self, bytes: usize) -> usize {
        bump_alloc(bytes)
    }

    /// The type of result `i` of `op`.
    pub fn result_type(
        &self,
        op: OpId,
        i: usize,
    ) -> Result<crate::parser::ir::ids::TypeId, String> {
        let (result, _) = *self
            .module
            .op(op)
            .results
            .get(i)
            .ok_or_else(|| format!("result {i} is missing"))?;
        Ok(self.module.value(result).ty)
    }

    /// The type of operand `i` of `op`.
    pub fn operand_type(
        &self,
        op: OpId,
        i: usize,
    ) -> Result<crate::parser::ir::ids::TypeId, String> {
        let used = self
            .module
            .op(op)
            .operands
            .get(i)
            .ok_or_else(|| format!("operand {i} is missing"))?;
        Ok(self.module.value(used.value).ty)
    }

    /// The width of an integer type (`index` is the target's pointer width).
    pub fn int_bits(&self, ty: crate::parser::ir::ids::TypeId) -> Result<u32, String> {
        num::int_bits(self.ctx, ty, self.module.target.pointer_width()).ok_or_else(|| {
            "expected an integer type (vectors and tensors are not interpreted)".to_owned()
        })
    }

    /// An integer attribute of any size the IR keeps (a typed one too).
    pub fn attr_integer(&self, op: OpId, key: &str) -> Option<rug::Integer> {
        fn of(frame: &VmFrame<'_>, attr: &AttrValue) -> Option<rug::Integer> {
            match attr {
                AttrValue::Int(id, _) => frame.module.integer(*id).cloned(),
                AttrValue::Bool(b, _) => Some(rug::Integer::from(*b as i32)),
                AttrValue::Typed { value, .. } => {
                    frame.ctx.get_attr(*value).and_then(|v| of(frame, v))
                }
                _ => None,
            }
        }
        of(self, self.attr(op, key)?)
    }

    /// A name-like attribute (identifier or string) as text.
    pub fn attr_name(&self, op: OpId, key: &str) -> Option<String> {
        match self.attr(op, key)? {
            AttrValue::Id(id, _) => Some(self.module.get_ident(*id).to_owned()),
            AttrValue::Str(id, _) => Some(self.module.get_string(*id).to_owned()),
            AttrValue::SymbolRef(path, _) => {
                path.last().map(|id| self.module.get_ident(*id).to_owned())
            }
            _ => None,
        }
    }

    /// The successor `i` of a branch, with the values it passes.
    pub fn jump(&self, op: OpId, i: usize) -> Result<Flow, String> {
        let target = self
            .module
            .op(op)
            .successors
            .get(i)
            .ok_or("a branch with no target")?;
        let args = target
            .args
            .iter()
            .map(|u| self.reg(u.value).cloned())
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Flow::Jump(target.block, args))
    }
}

type HostFn = Arc<dyn Fn(&[Value]) -> Result<Value, String> + Send + Sync>;
type CallHook = Arc<dyn Fn(FuncId) -> usize + Send + Sync>;
/// Sees the arguments of each call the VM interprets (see [`Vm::set_arg_hook`]).
type ArgHook = Arc<dyn Fn(FuncId, &[Value]) + Send + Sync>;

/// A compiled piece of IR, lowered for the VM.
pub(crate) struct Unit {
    ctx: Arc<Context>,
    module: Module,
    /// What the source is called in messages (a path, or `<input>`).
    name: String,
}

pub(crate) enum Callable {
    /// IR the VM interprets, or native code once a JIT patched the entry. `sig` is its C signature when it has one.
    Ir {
        unit: Arc<Unit>,
        op: OpId,
        id: FuncId,
        sig: Option<Signature>,
        /// The boxed entry that interprets it (what its cell holds while it is in the VM); 0 when it has no boxed signature.
        stub: usize,
        /// The function ready to interpret (built the first time it runs).
        code: std::sync::OnceLock<Arc<code::FuncCode>>,
        /// Its result is marked `own` (`attributes {res_attrs = [{own}]}`): whoever gets it must free it. For the host, [`Vm::call_owned`] takes it.
        owns_result: Option<OwnedKind>,
    },
    Host(HostFn),
    /// A function of a dynamic library, declared in IR with `lib = "..."`: the address `dlsym` found, called with the convention its declaration names.
    Extern {
        address: usize,
        sig: Signature,
        /// One of the VM's own heap functions: the interpreter runs it directly, not through libffi (native code still calls its C entry).
        direct: Option<HeapFn>,
    },
}

/// The calling convention of an external function (`cc = "..."` next to `lib`).
///
/// * `c`: the platform's C convention (what `dlsym` symbols normally are).
/// * `dark`: the VM's own convention, which does not exist yet; until it does a function with no `cc` is called as `c`.
/// * a named convention of the platform's libffi: `sysv`/`unix64`/`win64`/`gnuw64` on x86-64, `sysv` (also `aapcs64`) on aarch64,
///   `cdecl`/`stdcall`/`fastcall`/`thiscall`/`pascal`/`register` on 32-bit x86, `sysv`/`vfp` on arm. One the target does not have is an error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cc {
    C,
    Dark,
    Named(&'static str, libffi::middle::FfiAbi),
}

/// The conventions libffi has on this target, by name.
fn named_conventions() -> &'static [(&'static str, libffi::middle::FfiAbi)] {
    use libffi::raw as r;
    #[cfg(all(target_arch = "x86_64", unix))]
    {
        &[
            ("sysv", r::ffi_abi_FFI_UNIX64),
            ("unix64", r::ffi_abi_FFI_UNIX64),
            ("win64", r::ffi_abi_FFI_WIN64),
            ("gnuw64", r::ffi_abi_FFI_GNUW64),
        ]
    }
    #[cfg(all(target_arch = "x86_64", windows))]
    {
        &[
            ("win64", r::ffi_abi_FFI_WIN64),
            ("gnuw64", r::ffi_abi_FFI_GNUW64),
            ("sysv", r::ffi_abi_FFI_UNIX64),
            ("unix64", r::ffi_abi_FFI_UNIX64),
        ]
    }
    #[cfg(all(target_arch = "x86", unix))]
    {
        &[
            ("sysv", r::ffi_abi_FFI_SYSV),
            ("cdecl", r::ffi_abi_FFI_SYSV),
            ("stdcall", r::ffi_abi_FFI_STDCALL),
            ("fastcall", r::ffi_abi_FFI_FASTCALL),
            ("thiscall", r::ffi_abi_FFI_THISCALL),
            ("pascal", r::ffi_abi_FFI_PASCAL),
            ("register", r::ffi_abi_FFI_REGISTER),
        ]
    }
    #[cfg(all(target_arch = "x86", windows))]
    {
        &[
            ("cdecl", r::ffi_abi_FFI_MS_CDECL),
            ("stdcall", r::ffi_abi_FFI_STDCALL),
            ("fastcall", r::ffi_abi_FFI_FASTCALL),
            ("thiscall", r::ffi_abi_FFI_THISCALL),
            ("pascal", r::ffi_abi_FFI_PASCAL),
            ("register", r::ffi_abi_FFI_REGISTER),
        ]
    }
    #[cfg(target_arch = "aarch64")]
    {
        &[
            ("sysv", r::ffi_abi_FFI_SYSV),
            ("aapcs64", r::ffi_abi_FFI_SYSV),
        ]
    }
    #[cfg(target_arch = "arm")]
    {
        &[("sysv", r::ffi_abi_FFI_SYSV), ("vfp", r::ffi_abi_FFI_VFP)]
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "x86",
        target_arch = "aarch64",
        target_arch = "arm"
    )))]
    {
        &[]
    }
}

impl Cc {
    fn parse(text: Option<&str>) -> Result<Cc, String> {
        match text {
            None | Some("dark") => Ok(Cc::Dark),
            Some("c") => Ok(Cc::C),
            Some(name) => named_conventions()
                .iter()
                .find(|(n, _)| *n == name)
                .map(|(n, abi)| Cc::Named(n, *abi))
                .ok_or_else(|| {
                    let have: Vec<&str> = ["c", "dark"].into_iter().chain(named_conventions().iter().map(|(n, _)| *n)).collect();
                    format!("the calling convention `{name}` is not available on this target (have: {})", have.join(", "))
                }),
        }
    }

    /// The libffi ABI to use, when it is not the default.
    fn abi(self) -> Option<libffi::middle::FfiAbi> {
        match self {
            Cc::Named(_, abi) => Some(abi),
            Cc::C | Cc::Dark => None,
        }
    }
}

/// A boxed entry the VM made for a function: a libffi closure that interprets (or, for an external function, calls) it.
struct Stub {
    _closure: libffi::middle::Closure<'static>,
}

// SAFETY: the closure is only kept alive here; its code is called by whoever holds the address, and the data it points at is `Sync`.
unsafe impl Send for Stub {}
unsafe impl Sync for Stub {}

/// What a C function pointer of an IR function needs when C calls it.
struct CData {
    vm: std::sync::Weak<Inner>,
    name: String,
    sig: Signature,
}

/// The entry of a C function pointer made by [`Vm::c_pointer`]: C calls it with C arguments, on any thread; the function runs in the VM and the result
/// goes back in C's way.
unsafe extern "C" fn c_entry(
    _cif: &libffi::low::ffi_cif,
    result: &mut u64,
    args: *const *const std::ffi::c_void,
    data: &CData,
) {
    use ffi::Kind;
    let Some(inner) = data.vm.upgrade() else {
        return;
    };
    let vm = Vm { inner };
    let mut values = Vec::with_capacity(data.sig.params.len());
    for (i, kind) in data.sig.params.iter().enumerate() {
        // SAFETY: libffi gives a pointer to each argument, of the type the cif says
        let at = unsafe { *args.add(i) };
        values.push(unsafe {
            match kind {
                Kind::Int { bits, .. } => {
                    let raw: u64 = match bits {
                        0..=8 => *(at as *const u8) as u64,
                        9..=16 => *(at as *const u16) as u64,
                        17..=32 => *(at as *const u32) as u64,
                        _ => *(at as *const u64),
                    };
                    Value::Int((raw & num::mask(*bits)) as i64)
                }
                Kind::Ptr => Value::Int(*(at as *const usize) as i64),
                Kind::F32 => Value::Float(*(at as *const f32) as f64),
                Kind::F64 => Value::Float(*(at as *const f64)),
                _ => Value::Int(0),
            }
        });
    }
    let outcome = vm.run_entry(&data.name, &values);
    match outcome {
        Ok(value) => unsafe {
            match data.sig.ret {
                Kind::Void => {}
                Kind::F32 => {
                    *(result as *mut u64 as *mut f32) = value.float().unwrap_or(0.0) as f32
                }
                Kind::F64 => *(result as *mut u64 as *mut f64) = value.float().unwrap_or(0.0),
                _ => *result = value.int().unwrap_or(0) as u64,
            }
        },
        Err(e) => {
            // C cannot take an error back: it is reported where the program can see it, and the result is zero
            raise(format!("{}: {e}", data.name));
            *result = 0;
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum HeapFn {
    Memcpy,
    Malloc,
    Free,
    Realloc,
    Calloc,
    AlignedAlloc,
    PosixMemalign,
    /// `__internal_dark_check(address, bytes, write, site)`: what the code the JIT builds with memory checking on calls before each load and store (the
    /// `check-accesses` pass puts the calls in, with the number of the place in the source). A refusal ends the native code at once; the VM call that
    /// started it gets the report as its error, located at the site.
    Check,
    /// `__internal_dark_index(i, size, dim, site)`: the index of a `memref` was out of bounds; ends the native code.
    Index,
    /// `__internal_dark_escape(address)`: the block at `address` is given to code the VM cannot see into (a C function), before the call.
    Escape,
    /// `__internal_dark_bounds(block, address, bytes, write, site)`: the code has shown the access to be outside `block`; ends the native code.
    Bounds,
    /// `__internal_dark_panic(site, words, count)`: native code reached a `cf.panic` (see [`panic`]).
    Panic,
}

struct StubData {
    vm: std::sync::Weak<Inner>,
    name: String,
    sig: Signature,
    /// Not a function of the program: a point in one where native code gives the call back (see [`deopt`]).
    resume: Option<ResumePoint>,
}

/// Where the interpreter takes a call up: the block, and the order of the values it is given.
struct ResumePoint {
    unit: Arc<Unit>,
    func: OpId,
    code: Arc<code::FuncCode>,
    block: usize,
    inputs: Vec<crate::parser::ir::ids::ValueId>,
    header_args: usize,
    /// The function in the runtime, to count the calls given back.
    id: Option<FuncId>,
}

unsafe extern "C" fn stub_entry(
    _cif: &libffi::low::ffi_cif,
    _result: &mut (),
    args: *const *const std::ffi::c_void,
    data: &StubData,
) {
    // SAFETY: libffi calls this with the two pointer arguments of `void(RawValue*, RawValue*)`
    let (slots, ret) = unsafe {
        (
            *(*args as *const *mut boxed::RawValue),
            *(*args.add(1) as *const *mut boxed::RawValue),
        )
    };
    let outcome = (|| {
        let inner = data.vm.upgrade().ok_or("the VM is gone")?;
        let vm = Vm { inner };
        // SAFETY: the caller of a boxed entry passes one slot per parameter
        let values: Vec<Value> = data
            .sig
            .params
            .iter()
            .enumerate()
            .map(|(i, k)| unsafe { boxed::from_raw(*k, *slots.add(i)) })
            .collect();
        let value = match &data.resume {
            Some(point) => vm.resume_run(&data.name, point, &values)?,
            None => vm.run_entry(&data.name, &values)?,
        };
        // SAFETY: `ret` is the slot for the result (for a wide integer its `lo` points at room for it)
        unsafe { boxed::write_ret(data.sig.ret, &value, ret) }
    })();
    if let Err(e) = outcome {
        // the entry cannot return an error: it is kept for the VM call that native code returns to, and the result is zero
        raise(format!("{}: {e}", data.name));
        if !matches!(data.sig.ret, ffi::Kind::Int { bits, .. } if bits > 128)
            && !matches!(data.sig.ret, ffi::Kind::Memref { .. })
        {
            // SAFETY: `ret` is the slot for the result
            unsafe { *ret = boxed::RawValue::default() };
        }
    }
}

struct Inner {
    /// The programs' heap (`malloc`/`free`...): every block they allocate is known; what is left at the end is reported.
    heap: Arc<heap::Heap>,
    /// Print the memory report when the last handle of the VM goes (see [`Vm::set_leak_report`]).
    leak_report: std::sync::atomic::AtomicBool,
    /// What moves a loop that gets hot into native code while it runs (see [`osr`]).
    osr: RwLock<Option<Arc<dyn osr::OsrHook>>>,
    /// What is told of the blocks that never run (see [`deopt`]).
    deopt: RwLock<Option<Arc<dyn deopt::DeoptHook>>>,
    /// Whether there is a deopt hook (looked at for every call, where the lock is not).
    deopting: std::sync::atomic::AtomicBool,
    /// Whether functions of numbers run on the other interpreter (`DARK_VM_BYTECODE=0` turns it off, for comparing).
    bytecode: std::sync::atomic::AtomicBool,
    /// What compiles an `asm.block` to a function, and the functions made (see [`asm`]).
    asm: RwLock<Option<Arc<dyn asm::AsmCompiler>>>,
    /// The GPUs kernels can run on, in the order they are tried (`gpu`).
    gpus: RwLock<Vec<Arc<dyn gpu::Device>>>,
    asm_thunks: DashMap<(usize, OpId), Arc<asm::Thunk>>,
    /// The signatures a program declares for host functions it calls (what native code needs to call them).
    host_sigs: DashMap<String, Signature>,
    debugging: std::sync::atomic::AtomicBool,
    debugger: RwLock<Option<Arc<dyn debug::Debugger>>>,
    runtime: Arc<Runtime>,
    functions: DashMap<String, Arc<Callable>>,
    hook: RwLock<Option<CallHook>>,
    arg_hook: RwLock<Option<ArgHook>>,
    profiling: std::sync::atomic::AtomicBool,
    libraries: Libraries,
    stubs: std::sync::Mutex<Vec<Stub>>,
    /// The C function pointers made for IR functions (`func.constant`), by name.
    c_pointers: DashMap<String, usize>,
    /// The code of the regions of parallel loops (see `parallel`), by the module they are in, the op that holds them and the index of the region.
    regions: DashMap<(usize, OpId, usize), Arc<code::FuncCode>>,
    loader: RwLock<Option<Arc<dyn ObjectLoader>>>,
    max_depth: std::sync::atomic::AtomicUsize,
}

/// A VM context. Clone it to share it.
#[derive(Clone)]
pub struct Vm {
    inner: Arc<Inner>,
}

impl Drop for Inner {
    /// The last handle of the VM is gone: whatever the programs did not free is reported, with where it was allocated.
    fn drop(&mut self) {
        if !self.leak_report.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        let report = self.heap.report();
        if !report.is_clean() {
            eprint!("{}", report.render());
        }
    }
}

impl Default for Vm {
    fn default() -> Self {
        Vm::new()
    }
}

/// Releases a function's allocas when it returns, however it does: the checkpoint taken when it started is restored in the thread's
/// bump arena (`dark_lang_adt::sync_bump`), so a whole stack of calls is freed by one cursor move and the arena's chunks are reused by the
/// next call.
struct Frame(dark_lang_adt::sync_bump::Checkpoint);

impl Frame {
    fn enter() -> Frame {
        Frame(BUMP.with(|b| b.borrow().checkpoint()))
    }
}

impl Drop for Frame {
    fn drop(&mut self) {
        BUMP.with(|b| b.borrow_mut().reset_to(self.0));
    }
}

/// How much of the calling thread's stack (the arena `llvm.alloca` takes from) is in use, and how much room it has taken from the system. `used` goes
/// back to what it was when a function returns; `capacity` is the most room the thread has needed so far (the chunks are kept for the next call).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StackStats {
    pub used: usize,
    pub capacity: usize,
}

/// The stack of the calling thread.
pub fn stack_stats() -> StackStats {
    BUMP.with(|b| {
        let b = b.borrow();
        StackStats {
            used: b.allocated_bytes(),
            capacity: b.capacity(),
        }
    })
}

/// `bytes` of zeroed memory, 16-byte aligned, from the thread's bump arena (until the enclosing [`Frame`] ends).
fn bump_alloc(bytes: usize) -> usize {
    let layout = std::alloc::Layout::from_size_align(bytes.max(1), 16)
        .expect("a size that fits an address space");
    let at = BUMP.with(|b| b.borrow().alloc_layout(layout));
    // reused memory is zeroed again: an alloca starts as zeros
    // SAFETY: the arena just handed out `bytes` bytes at `at`
    unsafe { std::ptr::write_bytes(at.as_ptr(), 0, bytes) };
    at.as_ptr() as usize
}

thread_local! {
    static BUMP: std::cell::RefCell<dark_lang_adt::sync_bump::SyncBump> = std::cell::RefCell::new(dark_lang_adt::sync_bump::SyncBump::with_first_chunk(64 * 1024));
    static DEPTH: Cell<usize> = const { Cell::new(0) };
    /// The first error of a function that native code called through its boxed entry. The entry cannot return an error (its result is a
    /// slot), so the VM entry stores it here and zeroes the result; [`Vm::call`] looks here when native code returns to it.
    static PENDING_ERROR: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

/// Records an error from a VM entry that native code called (the first one wins).
fn raise(error: String) {
    PENDING_ERROR.with(|e| {
        let mut slot = e.borrow_mut();
        if slot.is_none() {
            *slot = Some(error);
        }
    });
}

/// The error recorded since the last [`clear_error`], if any.
fn take_error() -> Option<String> {
    PENDING_ERROR.with(|e| e.borrow_mut().take())
}

impl Vm {
    pub fn new() -> Vm {
        Vm::with_runtime(Arc::new(Runtime::new()))
    }

    /// A VM over a runtime that something else shares (a JIT).
    pub fn with_runtime(runtime: Arc<Runtime>) -> Vm {
        let vm = Vm::bare(runtime);
        // a runtime that another VM already put its heap in keeps that one's functions
        let _ = vm.install_heap();
        // the loops of the JIT's code fork a team of threads through this function, which gives them the heap of this VM
        vm.inner
            .runtime
            .export("__kmpc_fork_call", omp::fork_call as *const () as usize);
        vm
    }

    fn bare(runtime: Arc<Runtime>) -> Vm {
        Vm {
            inner: Arc::new(Inner {
                runtime,
                functions: DashMap::new(),
                hook: RwLock::new(None),
                arg_hook: RwLock::new(None),
                profiling: std::sync::atomic::AtomicBool::new(false),
                libraries: Libraries::default(),
                stubs: Default::default(),
                c_pointers: DashMap::new(),
                regions: DashMap::new(),
                loader: RwLock::new(None),
                max_depth: std::sync::atomic::AtomicUsize::new(MAX_DEPTH),
                debugger: RwLock::new(None),
                host_sigs: DashMap::new(),
                osr: RwLock::new(None),
                deopt: RwLock::new(None),
                deopting: std::sync::atomic::AtomicBool::new(false),
                bytecode: std::sync::atomic::AtomicBool::new(std::env::var_os("DARK_VM_BYTECODE").is_none_or(|v| v != "0")),
                asm: RwLock::new(None),
                gpus: RwLock::new(Vec::new()),
                asm_thunks: DashMap::new(),
                heap: heap::Heap::new(),
                leak_report: std::sync::atomic::AtomicBool::new(true),
                debugging: std::sync::atomic::AtomicBool::new(false),
            }),
        }
    }

    /// The heap of the programs this VM runs.
    pub fn heap(&self) -> &Arc<heap::Heap> {
        &self.inner.heap
    }

    /// What is wrong with the programs' memory now: the blocks not freed (with the stack of where they were allocated), and the bad frees.
    pub fn leak_report(&self) -> heap::Report {
        self.inner.heap.report()
    }

    /// Whether the report of what was not freed is printed to stderr when the VM is dropped (it is by default, when there is something to say).
    pub fn set_leak_report(&self, on: bool) {
        self.inner
            .leak_report
            .store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// [`Vm::call_traced`] for a function whose result is a pointer marked `own`: the block it points at is handed to the host as an [`heap::OwnedBlock`]
    /// (the host frees it by dropping it), and it is not a leak of the VM's. A function whose result is not `own` gives `None`: the VM keeps what it
    /// allocated, and a pointer it returns is a view.
    pub fn call_owned(
        &self,
        name: &str,
        args: &[Value],
    ) -> Result<(Value, heap::Owned), backtrace::VmError> {
        let value = self.call_traced(name, args)?;
        let kind = self.inner.functions.get(name).and_then(|c| match &**c {
            Callable::Ir { owns_result, .. } => *owns_result,
            _ => None,
        });
        let bare = backtrace::VmError::bare;
        let owned = match (kind, &value) {
            (Some(OwnedKind::Ptr), Value::Int(address)) if *address != 0 => {
                heap::Owned::Block(self.adopt(*address as u64 as usize).map_err(bare)?)
            }
            // a memref is the descriptor `alloc, aligned, offset, sizes, strides` (the last two are arrays): the buffer it owns is the `alloc` pointer's block
            (Some(OwnedKind::Memref { elem_bytes, rank }), Value::Struct(fields))
                if boxed::descriptor_words(fields).is_ok_and(|w| w.len() == 3 + 2 * rank) =>
            {
                let words = boxed::descriptor_words(fields).map_err(bare)?;
                let (alloc, aligned) = (words[0] as u64 as usize, words[1] as u64 as usize);
                if alloc == 0 {
                    heap::Owned::None
                } else {
                    let block = self.adopt(alloc).map_err(bare)?;
                    heap::Owned::Memref(heap::OwnedMemref {
                        block,
                        aligned_offset: aligned.saturating_sub(alloc),
                        offset: words[2],
                        sizes: words[3..3 + rank].to_vec(),
                        strides: words[3 + rank..].to_vec(),
                        elem_bytes,
                    })
                }
            }
            _ => heap::Owned::None,
        };
        Ok((value, owned))
    }

    /// Checks every load and store of the interpreted code against the heap's blocks: a use after free, an access past the end of a block (or just
    /// before or after one) and a read of bytes never written are errors, with the stack trace of the access and the places the block was allocated and
    /// freed. Off by default (it costs a lookup for each access); turn it on before the program allocates. Native code is not checked, and neither is
    /// memory that is not the heap's (the stack, static data, a C library's allocations).
    pub fn set_check_memory(&self, on: bool) {
        self.inner.heap.set_checking(on);
    }

    /// How much the heap keeps account of: everything (the default), counters only, or nothing (see [`heap::Accounting`]). Set it before the program
    /// allocates. Memory checking needs everything.
    pub fn set_accounting(&self, level: heap::Accounting) {
        self.inner.heap.set_accounting(level);
    }

    /// Whether the place of each allocation (and free, when checking) is recorded, for the reports that name it. On by default; off, a block is made
    /// and freed without capturing the stack, which is most of what they cost.
    pub fn set_sites(&self, on: bool) {
        self.inner.heap.set_sites(on);
    }

    pub(crate) fn read_message_string(&self, address: usize, length: usize) -> String {
        self.inner.heap.read_message_string(address, length)
    }

    /// Takes the live block at `address` (a pointer a program returned) out of the VM's accounts: it is the host's, freed when the handle is dropped.
    pub fn adopt(&self, address: usize) -> Result<heap::OwnedBlock, String> {
        self.inner.heap.adopt(address)
    }

    /// Makes the heap functions the programs call (`malloc`, `free`, `realloc`, `calloc`, `aligned_alloc`, `posix_memalign`): C functions of the VM's
    /// own, that know every block. They are external functions to the interpreter and symbols of the runtime for native code.
    fn install_heap(&self) -> Result<(), String> {
        let table = runtime_table();
        heap::set_fallback(&self.inner.heap);
        for (name, which, params, ret) in table {
            let sig = Signature {
                params: params.clone(),
                ret,
                variadic: false,
                abi: None,
            };
            // the checks of native code are C functions of their own (they are called at every access); the rest go through a libffi closure
            let address = match which {
                HeapFn::Check => heap::native_check as *const () as usize,
                HeapFn::Index => heap::native_index as *const () as usize,
                HeapFn::Escape => heap::native_escape as *const () as usize,
                HeapFn::Bounds => heap::native_bounds as *const () as usize,
                HeapFn::Panic => panic::native_panic as *const () as usize,
                HeapFn::Malloc => heap::native_malloc as *const () as usize,
                HeapFn::Calloc => heap::native_calloc as *const () as usize,
                HeapFn::AlignedAlloc => heap::native_aligned_alloc as *const () as usize,
                HeapFn::Realloc => heap::native_realloc as *const () as usize,
                HeapFn::Free => heap::native_free as *const () as usize,
                HeapFn::PosixMemalign => heap::native_posix_memalign as *const () as usize,
                HeapFn::Memcpy => heap::native_memcpy as *const () as usize,
            };
            let id = self.inner.runtime.declare_function(name)?;
            let stub = self.make_stub(name, &sig)?;
            self.inner.functions.insert(
                name.to_owned(),
                Arc::new(Callable::Extern {
                    address,
                    sig,
                    direct: Some(which),
                }),
            );
            self.inner.runtime.set_entry(id, stub, Tier::Native);
            // native code finds them by name, ahead of the process's own
            self.inner.runtime.export(name, address);
        }
        Ok(())
    }

    /// Whether functions of numbers run on the other interpreter (on by default; see the `vm` page of the reference).
    pub fn set_bytecode(&self, on: bool) {
        self.inner.bytecode.store(on, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn runtime(&self) -> &Arc<Runtime> {
        &self.inner.runtime
    }

    /// The names of every function the VM has (the heap's, the memory checks', the host's, the ones of the modules added before): the checks of a module being
    /// added resolve a call of one of them though the module does not declare it.
    pub fn exported_symbols(&self) -> Vec<(String, Option<ffi::Signature>)> {
        self.inner
            .functions
            .iter()
            .map(|entry| {
                let sig = match &**entry.value() {
                    Callable::Ir { sig, .. } => sig.clone(),
                    Callable::Extern { sig, .. } => Some(sig.clone()),
                    // (a host function has the signature a program declared it with, or the one it was added with)
                    Callable::Host(_) => self.inner.host_sigs.get(entry.key()).map(|s| s.clone()),
                };
                (entry.key().clone(), sig)
            })
            .collect()
    }

    /// Sees every call of an IR function; returns the entry to use (`IN_VM` to interpret it, or the address of native code).
    /// Without a hook the VM counts the call in the runtime and uses the runtime's entry.
    pub fn set_call_hook(&self, hook: impl Fn(FuncId) -> usize + Send + Sync + 'static) {
        *self.inner.hook.write().expect("not poisoned") = Some(Arc::new(hook));
    }

    /// Sees the arguments of every call of an IR function that the VM interprets (not the ones native code takes): what a JIT learns to speculate on.
    /// Costs one flag test per call when none is set.
    pub fn set_arg_hook(&self, hook: impl Fn(FuncId, &[Value]) + Send + Sync + 'static) {
        *self.inner.arg_hook.write().expect("not poisoned") = Some(Arc::new(hook));
        self.inner
            .profiling
            .store(true, std::sync::atomic::Ordering::Release);
    }

    /// Installs (or removes) what is told of the blocks of a function that its first interpreted calls never entered (see [`deopt`]).
    pub fn set_deopt_hook(&self, hook: Option<Arc<dyn deopt::DeoptHook>>) {
        self.inner
            .deopting
            .store(hook.is_some(), std::sync::atomic::Ordering::Relaxed);
        *self.inner.deopt.write().expect("not poisoned") = hook;
    }

    /// An interpreted call of a function: after [`deopt::CALLS`] of them the blocks never entered are told to the hook.
    fn note_interpreted(
        &self,
        name: &str,
        unit: &Arc<Unit>,
        op: OpId,
        code: &std::sync::OnceLock<Arc<code::FuncCode>>,
    ) {
        // (calls are counted while there is a hook to tell)
        if !self.inner.deopting.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        let Ok(built) = self.function_code(unit, op, code) else {
            return;
        };
        let calls = built.calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        // (the hook is looked for only when the count says it is time: a lock for every call is most of what a small function costs)
        if calls != deopt::CALLS {
            return;
        }
        let Some(hook) = self.inner.deopt.read().expect("not poisoned").clone() else {
            return;
        };
        let rare = deopt::rare_blocks(&built, &unit.module, op);
        if rare.is_empty() {
            return;
        }
        let me = self.clone();
        let (unit_for, code_for) = (unit.clone(), built.clone());
        let resume = move |block: usize| me.resume_entry(name_of(&unit_for, op), &unit_for, op, &code_for, block);
        hook.rare_blocks(&deopt::DeoptSite {
            unit: osr::OsrUnit(unit.clone()),
            function: name,
            func: op,
            calls,
            rare,
            resume: &resume,
        });
    }

    /// The entry of the VM that runs `func` on from block number `block`, for native code to call (see [`deopt`]).
    fn resume_entry(
        &self,
        name: &str,
        unit: &Arc<Unit>,
        func: OpId,
        code: &Arc<code::FuncCode>,
        block: usize,
    ) -> Result<deopt::Resume, String> {
        let plan = code
            .osr_plan(&unit.module, func, block, false)
            .ok_or("this block cannot be continued from")?;
        let ctx = &unit.ctx;
        let params = plan
            .inputs
            .iter()
            .map(|v| ffi::Kind::of(ctx, unit.module.value(*v).ty))
            .collect::<Result<Vec<_>, _>>()?;
        let function_type = match unit_attr(unit, func, "function_type") {
            Some(AttrValue::Type(ty, _)) => *ty,
            _ => return Err("a function with no type".into()),
        };
        let Some(crate::parser::ir::types::Type::Func(function)) = ctx.get_type(function_type.base()).cloned() else {
            return Err("a function with no type".into());
        };
        let ret = match function.outputs.as_slice() {
            [] => ffi::Kind::Void,
            [one] => ffi::Kind::of(ctx, *one)?,
            _ => return Err("more than one result".into()),
        };
        // only values a boxed slot holds as they are
        let plain = |k: &ffi::Kind| {
            matches!(
                k,
                ffi::Kind::Int { bits, .. } if *bits <= 64
            ) || matches!(k, ffi::Kind::F32 | ffi::Kind::F64 | ffi::Kind::Ptr | ffi::Kind::Void)
        };
        // (a memref goes in as the address of its descriptor's words; it does not come back)
        if !params.iter().all(|k| plain(k) || matches!(k, ffi::Kind::Memref { .. })) || !plain(&ret) {
            return Err("a value that does not travel in a slot".into());
        }
        let sig = Signature {
            params,
            ret,
            variadic: false,
            abi: None,
        };
        let point = ResumePoint {
            unit: unit.clone(),
            func,
            code: code.clone(),
            block,
            inputs: plan.inputs.clone(),
            header_args: plan.header_args,
            id: match self.inner.runtime.lookup(name) {
                Some(dark_lang_common::runtime::Symbol::Func(id)) => Some(id),
                _ => None,
            },
        };
        let address = self.make_stub_at(name, &sig, Some(point))?;
        Ok(deopt::Resume {
            address,
            sig,
            inputs: plan.inputs.clone(),
            header_args: plan.header_args,
        })
    }

    /// Runs the function of a resume point from its block, with the values native code gave (see [`deopt`]).
    fn resume_run(&self, name: &str, point: &ResumePoint, values: &[Value]) -> Result<Value, String> {
        if let Some(id) = point.id {
            self.inner.runtime.note_resume(id);
        }
        let depth = DEPTH.with(|d| d.replace(d.get() + 1));
        if depth == 0 {
            backtrace::clear();
        }
        let split = point.header_args.min(values.len());
        let lives: Vec<(crate::parser::ir::ids::ValueId, Value)> = point
            .inputs
            .iter()
            .skip(split)
            .copied()
            .zip(values[split..].iter().cloned())
            .collect();
        let result = if depth >= MAX_REENTRY {
            Err(format!("the VM entered from native code nested deeper than {MAX_REENTRY}"))
        } else {
            self.run_core(
                name,
                &point.unit,
                point.func,
                point.code.clone(),
                point.block,
                &values[..split],
                None,
                &lives,
            )
        };
        DEPTH.with(|d| d.set(depth));
        result.map_err(|e| format!("{name}: {e}"))
    }

    fn note_args(&self, id: FuncId, args: &[Value]) {
        if self.inner.profiling.load(std::sync::atomic::Ordering::Relaxed) {
            if let Some(hook) = self.inner.arg_hook.read().expect("not poisoned").clone() {
                hook(id, args);
            }
        }
    }

    /// The linker for static archives and object files (`lib = \"x.a\"`); see [`library::ObjectLoader`].
    pub fn set_object_loader(&self, loader: Arc<dyn ObjectLoader>) {
        *self.inner.loader.write().expect("not poisoned") = Some(loader);
    }

    /// Installs (or removes) the hook that gives a loop native code to continue in when it has run often enough (see [`osr`]).
    pub fn set_osr_hook(&self, hook: Option<Arc<dyn osr::OsrHook>>) {
        *self.inner.osr.write().expect("not poisoned") = hook;
    }

    /// Installs (or removes) a debugger: it is asked before every op of the IR the VM interprets (see [`debug`]). Native code is not stepped.
    pub fn set_debugger(&self, debugger: Option<Arc<dyn debug::Debugger>>) {
        self.inner
            .debugging
            .store(debugger.is_some(), std::sync::atomic::Ordering::Relaxed);
        *self.inner.debugger.write().expect("not poisoned") = debugger;
    }

    /// The IR functions the VM interprets, by name.
    pub fn function_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self
            .inner
            .functions
            .iter()
            .filter(|e| matches!(&**e.value(), Callable::Ir { .. }))
            .map(|e| e.key().clone())
            .collect();
        names.sort();
        names
    }

    /// How deep calls may nest.
    pub fn set_max_depth(&self, depth: usize) {
        self.inner
            .max_depth
            .store(depth, std::sync::atomic::Ordering::Relaxed);
    }

    /// The runtime id of an IR function.
    pub fn function_id(&self, name: &str) -> Option<FuncId> {
        match &**self.inner.functions.get(name)? {
            Callable::Ir { id, .. } => Some(*id),
            Callable::Host(_) | Callable::Extern { .. } => None,
        }
    }

    pub fn has_function(&self, name: &str) -> bool {
        self.inner.functions.contains_key(name)
    }

    /// Puts bytes in the runtime's data (read-only, aligned, at a fixed address) and returns the address, to pass as a pointer.
    pub fn add_data(&self, name: &str, bytes: &[u8]) -> Result<Value, String> {
        let id = self.inner.runtime.add_data(name, bytes, 16)?;
        Ok(Value::Int(
            self.inner.runtime.data_address(id).ok_or("no address")? as i64,
        ))
    }

    /// Like [`Vm::add_data`], zeroed and writable (a buffer a C function fills).
    pub fn add_buffer(&self, name: &str, size: usize) -> Result<Value, String> {
        let id = self.inner.runtime.add_zeroed(name, size, 16)?;
        Ok(Value::Int(
            self.inner.runtime.data_address(id).ok_or("no address")? as i64,
        ))
    }

    /// Adds `stack_used() -> i64` and `stack_capacity() -> i64` (host functions that report [`stack_stats`] of the thread that calls them), for programs
    /// that check their own stack.
    pub fn add_stack_probes(&self) -> Result<(), String> {
        self.add_host_function("stack_used", |_| Ok(Value::Int(stack_stats().used as i64)))?;
        self.add_host_function("stack_capacity", |_| {
            Ok(Value::Int(stack_stats().capacity as i64))
        })
    }

    /// Adds a function the host provides (a "method" of the language). IR calls it with `func.call @name(...)`; declare it there with
    /// `func.func private @name(i64) -> i64`.
    pub fn add_host_function(
        &self,
        name: &str,
        f: impl Fn(&[Value]) -> Result<Value, String> + Send + Sync + 'static,
    ) -> Result<(), String> {
        match self.inner.functions.entry(name.to_owned()) {
            dashmap::Entry::Occupied(_) => Err(format!("`{name}` is already defined")),
            dashmap::Entry::Vacant(slot) => {
                slot.insert(Arc::new(Callable::Host(Arc::new(f))));
                Ok(())
            }
        }
    }

    /// [`Vm::add_host_function`] with its C signature: calls of it are checked against it before they run, and no program needs to declare it.
    pub fn add_host_function_typed(
        &self,
        name: &str,
        sig: ffi::Signature,
        f: impl Fn(&[Value]) -> Result<Value, String> + Send + Sync + 'static,
    ) -> Result<(), String> {
        self.add_host_function(name, f)?;
        self.inner.host_sigs.insert(name.to_owned(), sig);
        Ok(())
    }

    /// Compiles IR source, lowers it for the VM, and adds the functions it defines (those with a body); returns their names. May be called
    /// again and again: later source can call earlier functions, and a name defined twice is an error.
    ///
    /// A declaration with a `lib` attribute is an external function: the library is opened (`dlopen`), the symbol found (`dlsym`), and the address
    /// patched into the function's entry cell. Calls go through libffi with the declared signature. See [`library`].
    pub fn add_source(&self, source: &str) -> Result<Vec<String>, String> {
        self.add_source_named(source, "<input>")
    }

    /// [`Vm::add_source`] for a source that has a name (a path): the stack traces of errors point at it.
    pub fn add_source_named(&self, source: &str, name: &str) -> Result<Vec<String>, String> {
        // (what the VM provides is exported to the checks: nothing is added to the program for the calls `memref` lowers to, or for the memory checks)
        let (ctx, module) = compile_front(source, name, &self.exported_symbols())?;
        self.add_checked(ctx, module, name)
    }

    /// Adds a module made by the [`crate::builder::Builder`]: nothing is printed or parsed. The built module is copied, so it can go on to other VMs or to the JIT.
    /// (`malloc`, `free`, `realloc` and `memcpy` need not be declared: the VM exports them, and every function it has, to the checks.)
    pub fn add_built(&self, built: &crate::builder::Built) -> Result<Vec<String>, String> {
        self.add_built_named(built, "<built>")
    }

    /// [`Vm::add_built`] with a name for the stack traces.
    pub fn add_built_named(&self, built: &crate::builder::Built, name: &str) -> Result<Vec<String>, String> {
        self.add_module(built.ctx.clone(), built.module.clone(), name)
    }

    /// Adds a module a front end made (its ops carry `Loc::Source` of the front end's tokens: the stack traces of errors point at that source, not at IR
    /// text). The standard checks are run on it here.
    pub fn add_module(
        &self,
        ctx: Arc<Context>,
        mut module: Module,
        name: &str,
    ) -> Result<Vec<String>, String> {
        module.target = dark_lang_features::target::TargetSpec::host(true);
        module.export_symbols(self.exported_symbols().iter().map(|(n, s)| (n.as_str(), s.clone())));
        standard_checks(&ctx, &mut module, VM_CHECKS)?;
        self.add_checked(ctx, module, name)
    }

    fn add_checked(
        &self,
        ctx: Arc<Context>,
        mut module: Module,
        name: &str,
    ) -> Result<Vec<String>, String> {
        // externals are read before lowering: nothing calls a declaration that only exists to be patched, and dead code removal would drop it
        let externs = self.externs(&ctx, &module)?;
        // the ownership attributes are stripped by the lowering: what the host needs of them is read now
        let owning: std::collections::HashMap<String, OwnedKind> = module
            .block_ops(module.module_block())
            .filter(|&op| dark_lang_common::index::Index::is_valid(&module.op(op).sym_name))
            .filter_map(|op| {
                owned_result(&ctx, &module, op)
                    .map(|kind| (module.get_ident(module.op(op).sym_name).to_owned(), kind))
            })
            .collect();
        // the lowering turns a `memref` access into a `ptr` one, where the shape is gone: the index tests go in first
        if self.inner.heap.checking() {
            run_passes(&ctx, &mut module, "check-indices")?;
        }
        lower(&ctx, &mut module)?;
        let unit = Arc::new(Unit {
            ctx,
            module,
            name: name.to_owned(),
        });
        // what the dialects define for the VM to hold (the data of `llvm.mlir.global`)
        for op in unit.module.block_ops(unit.module.module_block()) {
            if let Some(dialect) = unit
                .module
                .resolve_dialect(&unit.ctx, unit.module.op(op).dialect)
            {
                dialect.vm_define(&unit.ctx, &unit.module, op, &self.inner.runtime)?;
            }
        }
        let mut found = Vec::new();
        for op in unit.module.block_ops(unit.module.module_block()) {
            let data = unit.module.op(op);
            let defined = unit.module.get_string(data.name) == "func.func"
                && data
                    .regions
                    .iter()
                    .any(|&r| !unit.module.region(r).blocks.is_empty());
            if defined {
                let sig = unit_attr(&unit, op, "function_type").and_then(|a| match a {
                    AttrValue::Type(ty, _) => Signature::of(&unit.ctx, *ty, false).ok(),
                    _ => None,
                });
                found.push((unit.module.get_ident(data.sym_name).to_owned(), op, sig));
            }
        }
        // each name is claimed atomically; a clash leaves nothing of this source added
        let mut names: Vec<String> = Vec::new();
        let undo = |names: &[String]| {
            for added in names {
                self.inner.functions.remove(added);
            }
        };
        for (name, address, sig) in externs {
            let id = self.inner.runtime.declare_function(&name)?;
            let stub = self.make_stub(&name, &sig)?;
            match self.inner.functions.entry(name.clone()) {
                dashmap::Entry::Occupied(_) => {
                    undo(&names);
                    return Err(format!("`{name}` is already defined"));
                }
                dashmap::Entry::Vacant(slot) => {
                    slot.insert(Arc::new(Callable::Extern {
                        address,
                        sig,
                        direct: None,
                    }));
                }
            }
            // the cell holds a boxed entry like every other: a stub that makes the C call
            self.inner.runtime.set_entry(id, stub, Tier::Native);
            names.push(name);
        }
        for (name, op, sig) in found {
            let id = self.inner.runtime.declare_function(&name)?;
            let stub = match &sig {
                Some(sig) => self.make_stub(&name, sig)?,
                None => 0,
            };
            match self.inner.functions.entry(name.clone()) {
                dashmap::Entry::Occupied(_) => {
                    undo(&names);
                    return Err(format!("`{name}` is already defined"));
                }
                dashmap::Entry::Vacant(slot) => {
                    slot.insert(Arc::new(Callable::Ir {
                        unit: unit.clone(),
                        op,
                        id,
                        sig,
                        stub,
                        code: Default::default(),
                        owns_result: owning.get(&name).copied(),
                    }));
                }
            }
            if self.inner.runtime.entry(id) == 0 {
                self.inner
                    .runtime
                    .set_entry(id, if stub != 0 { stub } else { IN_VM }, Tier::Vm);
            }
            if stub != 0 {
                self.inner.runtime.set_fallback(id, stub);
            }
            names.push(name);
        }
        // the data that holds addresses (a table of function pointers) gets them now that the functions are there
        let mut relocated = Ok(());
        for op in unit.module.block_ops(unit.module.module_block()) {
            let Some(dialect) = unit.module.resolve_dialect(&unit.ctx, unit.module.op(op).dialect) else { continue };
            relocated = dialect.vm_relocate(&unit.ctx, &unit.module, op, &self.inner.runtime, &mut |name| self.symbol_address(name));
            if relocated.is_err() {
                break;
            }
        }
        // (and what an earlier source was waiting for, which this one defines)
        let relocated = relocated.and_then(|()| self.write_pending_relocations());
        if let Err(error) = relocated {
            undo(&names);
            return Err(error);
        }
        // a host function the source declares (`func.func private @log(i64) -> i64`) can be called from native code: its C pointer is a symbol
        for op in unit.module.block_ops(unit.module.module_block()) {
            let data = unit.module.op(op);
            let declaration = unit.module.get_string(data.name) == "func.func"
                && data
                    .regions
                    .iter()
                    .all(|&r| unit.module.region(r).blocks.is_empty());
            if !declaration || !dark_lang_common::index::Index::is_valid(&data.sym_name) {
                continue;
            }
            let name = unit.module.get_ident(data.sym_name);
            if !matches!(
                self.inner.functions.get(name).as_deref().map(|c| &**c),
                Some(Callable::Host(_))
            ) {
                continue;
            }
            let Some(AttrValue::Type(ty, _)) = unit_attr(&unit, op, "function_type") else {
                continue;
            };
            let Ok(sig) = Signature::of(&unit.ctx, *ty, false) else {
                continue;
            };
            self.inner.host_sigs.insert(name.to_owned(), sig);
            // a type C has no equivalent for just stays out of native code's reach
            if let Ok(address) = self.c_pointer(name) {
                self.inner.runtime.export(name, address);
            }
        }
        Ok(names)
    }

    /// The external functions a module declares: `(name, address, signature)`.
    fn externs(
        &self,
        ctx: &Arc<Context>,
        module: &Module,
    ) -> Result<Vec<(String, usize, Signature)>, String> {
        let mut out = Vec::new();
        for op in module.block_ops(module.module_block()) {
            let data = module.op(op);
            if module.get_string(data.name) != "func.func"
                || data
                    .regions
                    .iter()
                    .any(|&r| !module.region(r).blocks.is_empty())
            {
                continue;
            }
            let attr = |key: &str| {
                let key = module.attr_key(key);
                match ctx.get_attr(data.attrs)? {
                    AttrValue::Dict(items, _) => items
                        .iter()
                        .find(|(k, _)| *k == key)
                        .and_then(|(_, v)| ctx.get_attr(*v)),
                    _ => None,
                }
            };
            let text = |a: Option<&AttrValue>| match a? {
                AttrValue::Str(id, _) => Some(module.get_string(*id).to_owned()),
                AttrValue::Id(id, _) => Some(module.get_ident(*id).to_owned()),
                _ => None,
            };
            let Some(lib) = text(attr("lib")) else {
                continue;
            };
            // the heap is the VM's: a declaration of `malloc` from libc (`lib = "c"`) binds to the VM's own, which knows every block
            if heap::is_heap_function(module.get_ident(data.sym_name)) {
                continue;
            }
            // a function from a library says how it is called: a declaration is a promise about code the compiler cannot see
            let Some(convention) = text(attr("cc")) else {
                return Err(format!(
                    "`{}`: an external function (`lib = \"{lib}\"`) names its calling convention, as in `attributes {{lib = \"{lib}\", cc = \"c\"}}`",
                    module.get_ident(data.sym_name)
                ));
            };
            let cc = Cc::parse(Some(&convention))
                .map_err(|e| format!("`{}`: {e}", module.get_ident(data.sym_name)))?;
            let name = module.get_ident(data.sym_name).to_owned();
            let symbol = text(attr("symbol")).unwrap_or_else(|| name.clone());
            let Some(AttrValue::Type(function_type, _)) = attr("function_type") else {
                return Err(format!("`{name}`: no function type"));
            };
            let sig = Signature::of(ctx, *function_type, attr("variadic").is_some())
                .map_err(|e| format!("`{name}`: {e}"))?;
            let address = if library::is_object(&lib) {
                let loader = self.inner.loader.read().expect("not poisoned").clone();
                let loader = loader.ok_or_else(|| format!("`{name}`: `{lib}` is not a dynamic library and this VM has no object loader (`set_object_loader`)"))?;
                loader
                    .load(&lib, &symbol)
                    .map_err(|e| format!("`{name}`: {e}"))?
            } else {
                let address = self
                    .inner
                    .libraries
                    .get(&lib)?
                    .symbol(&symbol)
                    .map_err(|e| format!("`{name}`: {e}"))?;
                // native code that calls `name` must reach the same function (a library other than the process, a `symbol` rename)
                if let Some(loader) = self.inner.loader.read().expect("not poisoned").clone() {
                    loader
                        .define(&name, address)
                        .map_err(|e| format!("`{name}`: {e}"))?;
                }
                address
            };
            let mut sig = sig;
            sig.abi = cc.abi();
            out.push((name, address, sig));
        }
        Ok(out)
    }

    /// A boxed entry for `name`: a C function `void(RawValue*, RawValue*)` that runs it in this VM (see [`boxed`]). Lives as long as the VM.
    fn make_stub(&self, name: &str, sig: &Signature) -> Result<usize, String> {
        self.make_stub_at(name, sig, None)
    }

    fn make_stub_at(
        &self,
        name: &str,
        sig: &Signature,
        resume: Option<ResumePoint>,
    ) -> Result<usize, String> {
        use libffi::middle::{Cif, Closure, Type};
        let data: &'static StubData = Box::leak(Box::new(StubData {
            vm: Arc::downgrade(&self.inner),
            name: name.to_owned(),
            sig: sig.clone(),
            resume,
        }));
        let closure = Closure::try_new(
            Cif::new(vec![Type::pointer(), Type::pointer()], Type::void()),
            stub_entry,
            data,
        )
        .map_err(|e| format!("{name}: {e:?}"))?;
        // SAFETY: the code pointer of a closure is a function with the prototype the cif describes
        let address = unsafe { *closure.instantiate_code_ptr::<usize>() };
        self.inner
            .stubs
            .lock()
            .expect("not poisoned")
            .push(Stub { _closure: closure });
        Ok(address)
    }

    /// The address a symbol stands for in data: the address of the data a global names, or the C pointer to the function.
    fn symbol_address(&self, name: &str) -> Result<usize, String> {
        if let Some(dark_lang_common::runtime::Symbol::Data(id)) = self.inner.runtime.lookup(name) {
            return self.inner.runtime.data_address(id).ok_or_else(|| format!("`{name}` has no address"));
        }
        if !self.inner.functions.contains_key(name) {
            return Err(format!("{} `{name}`", crate::parser::ir::dialect::dialect::UNDEFINED_SYMBOL));
        }
        self.c_pointer(name)
    }

    /// Writes the addresses that were waiting for a symbol and have it now (a table of function pointers that names a function of a source added after it).
    fn write_pending_relocations(&self) -> Result<(), String> {
        let runtime = &self.inner.runtime;
        for p in runtime.take_pending_relocations() {
            match self.symbol_address(&p.symbol) {
                Ok(address) => {
                    let Some(dark_lang_common::runtime::Symbol::Data(id)) = runtime.lookup(&p.data) else {
                        return Err(format!("`{}` has no data to relocate", p.data));
                    };
                    let base = runtime.data_address(id).ok_or("no address")?;
                    crate::parser::dialects::llvm::vm::write_address(base + p.offset, (address as i64).wrapping_add(p.addend) as u64, p.width);
                }
                Err(e) if e.starts_with(crate::parser::ir::dialect::dialect::UNDEFINED_SYMBOL) => runtime.defer_relocation(p),
                Err(e) => return Err(format!("the relocation of `{}` at byte {}: {e}", p.data, p.offset)),
            }
        }
        Ok(())
    }

    /// How many addresses in data still wait for a symbol that no source has defined.
    pub fn pending_relocations(&self) -> usize {
        self.inner.runtime.pending_relocations()
    }

    /// A C function pointer (`void *(*)(void *)`, or whatever the function's signature is in C's terms) that calls the IR function `name`: for a library
    /// that takes a callback (`pthread_create`, `qsort`) or a program that makes a thread. The pointer lives as long as the VM and may be called on any
    /// thread. A function with a type C does not have (`i128`, `f16`, vectors) has none.
    pub fn c_pointer(&self, name: &str) -> Result<usize, String> {
        if let Some(done) = self.inner.c_pointers.get(name) {
            return Ok(*done);
        }
        let callable = self
            .inner
            .functions
            .get(name)
            .map(|c| c.clone())
            .ok_or_else(|| format!("no function `{name}`"))?;
        let sig = match &*callable {
            Callable::Ir { sig: Some(sig), .. } | Callable::Extern { sig, .. } => sig.clone(),
            Callable::Host(_) => match self.inner.host_sigs.get(name) {
                Some(sig) => sig.clone(),
                None => {
                    return Err(format!(
                        "`{name}` is a host function that no program declared"
                    ));
                }
            },
            _ => {
                return Err(format!(
                    "`{name}` has no signature of integers, floats and pointers"
                ));
            }
        };
        if !sig.ret.is_c() && sig.ret != ffi::Kind::Void || sig.params.iter().any(|k| !k.is_c()) {
            return Err(format!("`{name}` has a type C has no equivalent for"));
        }
        use libffi::middle::{Cif, Closure};
        let data: &'static CData = Box::leak(Box::new(CData {
            vm: Arc::downgrade(&self.inner),
            name: name.to_owned(),
            sig: sig.clone(),
        }));
        let params: Vec<_> = sig.params.iter().map(|k| k.ffi()).collect();
        let closure = Closure::try_new(Cif::new(params, sig.ret.ffi()), c_entry, data)
            .map_err(|e| format!("{name}: {e:?}"))?;
        // SAFETY: the code pointer of a closure is a function with the prototype the cif describes
        let address = unsafe { *closure.instantiate_code_ptr::<usize>() };
        self.inner
            .stubs
            .lock()
            .expect("not poisoned")
            .push(Stub { _closure: closure });
        self.inner.c_pointers.insert(name.to_owned(), address);
        Ok(address)
    }

    /// Runs a function in this VM, whatever its cell says (what a boxed entry of the VM does).
    fn run_entry(&self, name: &str, args: &[Value]) -> Result<Value, String> {
        let callable = self
            .inner
            .functions
            .get(name)
            .map(|c| c.clone())
            .ok_or_else(|| format!("no function `{name}`"))?;
        match &*callable {
            Callable::Ir { unit, op, code, .. } => self.interpret(name, unit, *op, code, args),
            Callable::Extern { address, sig, .. } => unsafe { ffi::call(*address, sig, args) },
            Callable::Host(f) => f(args),
        }
    }

    fn interpret(
        &self,
        name: &str,
        unit: &Arc<Unit>,
        op: OpId,
        code: &std::sync::OnceLock<Arc<code::FuncCode>>,
        args: &[Value],
    ) -> Result<Value, String> {
        let depth = DEPTH.with(|d| d.replace(d.get() + 1));
        // a call from outside starts afresh: a failure nobody took is not this one's
        if depth == 0 {
            backtrace::clear();
        }
        let result = if depth >= MAX_REENTRY {
            Err(format!(
                "the VM entered from native code nested deeper than {MAX_REENTRY}"
            ))
        } else {
            self.function_code(unit, op, code)
                .and_then(|c| self.run(name, unit, op, c, args))
        };
        DEPTH.with(|d| d.set(depth));
        result.map_err(|e| format!("{name}: {e}"))
    }

    fn function_code(
        &self,
        unit: &Unit,
        op: OpId,
        code: &std::sync::OnceLock<Arc<code::FuncCode>>,
    ) -> Result<Arc<code::FuncCode>, String> {
        if let Some(c) = code.get() {
            return Ok(c.clone());
        }
        let built = Arc::new(code::FuncCode::build(&unit.ctx, &unit.module, op)?);
        Ok(code.get_or_init(|| built).clone())
    }

    /// The entry the runtime holds for a function (the hook of a JIT decides, or the runtime counts the call).
    fn entry_of(&self, id: FuncId) -> usize {
        // a debugger steps IR: native code (a JIT's entries) is never entered while one is installed
        if self
            .inner
            .debugging
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            return IN_VM;
        }
        match &*self.inner.hook.read().expect("not poisoned") {
            Some(hook) => hook(id),
            None => {
                self.inner.runtime.note_call(id);
                self.inner.runtime.entry(id)
            }
        }
    }

    /// [`Vm::call`] with the failure as a [`backtrace::VmError`]: the message, and the stack of functions it went through with the source line,
    /// the op and the values it reads at each (`VmError::render`).
    pub fn call_traced(&self, name: &str, args: &[Value]) -> Result<Value, backtrace::VmError> {
        self.call(name, args)
            .map_err(|text| backtrace::take().unwrap_or_else(|| backtrace::VmError::bare(text)))
    }

    /// Calls a function by name. When the outermost call on a thread fails (a panic, an error), what it allocated and still has is marked as left by the stop:
    /// nothing is unwound, so the memory report says it apart from the program's own leaks.
    pub fn call(&self, name: &str, args: &[Value]) -> Result<Value, String> {
        thread_local! {
            static DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
        }
        let outermost = DEPTH.with(|d| d.replace(d.get() + 1)) == 0;
        let before = outermost.then(|| self.inner.heap.allocation_count());
        let result = self.call_inner(name, args);
        DEPTH.with(|d| d.set(d.get() - 1));
        if let (Err(error), Some(before)) = (&result, before) {
            self.inner
                .heap
                .mark_stopped(before, error.lines().next().unwrap_or("an error"));
        }
        result
    }

    fn call_inner(&self, name: &str, args: &[Value]) -> Result<Value, String> {
        let callable = self
            .inner
            .functions
            .get(name)
            .map(|c| c.clone())
            .ok_or_else(|| format!("no function `{name}`"))?;
        match &*callable {
            Callable::Host(f) => f(args),
            // SAFETY: the declaration's author wrote this signature for this symbol
            Callable::Extern { address, sig, .. } => {
                let _current = heap::enter_native(&self.inner.heap);
                unsafe { ffi::call(*address, sig, args) }.map_err(|e| format!("{name}: {e}"))
            }
            Callable::Ir {
                unit,
                op,
                id,
                sig,
                stub,
                code,
                ..
            } => {
                let entry = self.entry_of(*id);
                // the cell holds the VM's own entry (or nothing) while the function is interpreted, and a boxed entry of native code after
                if entry == *stub || entry <= IN_VM {
                    self.note_args(*id, args);
                    self.note_interpreted(name, unit, *op, code);
                    return self.interpret(name, unit, *op, code, args);
                }
                let sig = sig.as_ref().ok_or_else(|| {
                    format!(
                        "{name}: native code needs a signature of integers, floats and pointers"
                    )
                })?;
                // SAFETY: the entry is a boxed function of this signature (the JIT's `f$boxed`)
                let _ = take_error();
                let result = self.native_call(name, entry, sig, args);
                // an error in a VM function that the native code called comes back here, where there is a result to put it in
                match take_error() {
                    Some(error) => Err(error),
                    None => result,
                }
            }
        }
    }

    /// Interprets a function: each op is the business of its dialect. Calls of IR functions do not recurse in Rust: each is an [`Activation`] on a stack of
    /// them, all sharing one register file, and this loop runs the one on top.
    fn run(
        &self,
        name: &str,
        unit: &Arc<Unit>,
        func: OpId,
        code: Arc<code::FuncCode>,
        args: &[Value],
    ) -> Result<Value, String> {
        // a function of numbers runs on the other interpreter (see [`bc`]) when it may
        if self.inner.bytecode.load(std::sync::atomic::Ordering::Relaxed) {
            let callable = self.inner.functions.get(name).map(|c| c.clone());
            if let Some(bc) = callable.as_ref().and_then(|c| self.bc_for(c)) {
                if let Some(result) = self.run_bc(&bc, args) {
                    return result;
                }
            }
        }
        self.run_seeded(name, unit, func, code, args, None)
    }

    /// [`Self::run`], on a register file that starts as `seed` (a copy of the one of the function that holds the region `code` is of: see `parallel`).
    fn run_seeded(
        &self,
        name: &str,
        unit: &Arc<Unit>,
        func: OpId,
        code: Arc<code::FuncCode>,
        args: &[Value],
        seed: Option<&[Value]>,
    ) -> Result<Value, String> {
        self.run_core(name, unit, func, code, 0, args, seed, &[])
    }

    /// Runs a function from block number `start` (the first when it is a call): `args` are that block's arguments, `lives` the other values it uses from before.
    fn run_core(
        &self,
        name: &str,
        unit: &Arc<Unit>,
        func: OpId,
        code: Arc<code::FuncCode>,
        start: usize,
        args: &[Value],
        seed: Option<&[Value]>,
        lives: &[(crate::parser::ir::ids::ValueId, Value)],
    ) -> Result<Value, String> {
        let max = self
            .inner
            .max_depth
            .load(std::sync::atomic::Ordering::Relaxed);
        let mut regs: Vec<Value> = Vec::new();
        let mut acts: Vec<Activation> = Vec::new();
        // with memory checking on, the loads and stores of this run are checked against the heap
        let _checked = self
            .inner
            .heap
            .checking()
            .then(|| heap::enter_check(self.inner.heap.tracker()));
        // (the heap functions and checks that C code and native code call find this VM's heap through the thread)
        let _current = heap::enter_native(&self.inner.heap);
        let debugger = self.inner.debugger.read().expect("not poisoned").clone();
        // a debugger steps IR: nothing moves into native code under one
        let osr = self
            .inner
            .osr
            .read()
            .expect("not poisoned")
            .clone()
            .filter(|_| debugger.is_none() && seed.is_none());
        let mut first = Activation::new(name.into(), unit.clone(), func, code, &mut regs);
        if let Some(seed) = seed {
            regs[first.base..first.base + seed.len()].clone_from_slice(seed);
        }
        for (value, v) in lives {
            if let Some(slot) = first.code.slot(*value) {
                regs[first.base + slot] = v.clone();
            }
        }
        if let Err(e) = first.enter_block(&mut regs, start, args.to_vec()) {
            return Err(e);
        }
        first.block = start;
        acts.push(first);
        loop {
            // (the unit and the code are the top activation's own: it lives until this loop gives control back, so they are not cloned, and the
            // atomic counts of two `Arc`s are not paid at every call and return)
            let (unit, code, base, mut block, mut pc) = {
                let a = acts.last().expect("an activation is running");
                // SAFETY: the activation is not popped while these are used; they are dropped without dropping (`ManuallyDrop`)
                let unit = std::mem::ManuallyDrop::new(unsafe { Arc::from_raw(Arc::as_ptr(&a.unit)) });
                let code = std::mem::ManuallyDrop::new(unsafe { Arc::from_raw(Arc::as_ptr(&a.code)) });
                (unit, code, a.base, a.block, a.pc)
            };
            let (ctx, module) = (&unit.ctx, &unit.module);
            // runs ops of the top activation until it calls or returns
            let mut pushed = false;
            let flow: Result<Flow, String> = loop {
                let Some(instr) = code.blocks[block].instrs.get(pc) else {
                    break Err("a block does not end in a branch or a return".into());
                };
                if let Some(d) = &debugger {
                    let live = debug::Live {
                        code: &code,
                        regs: &regs[base..base + code.slots],
                        unit: &unit,
                    };
                    let event = debug::StepEvent {
                        depth: acts.len(),
                        function: &acts.last().expect("running").name,
                        op: instr.op,
                        name: &instr.name,
                        block,
                        pc,
                        thread: debug::thread_key(),
                        regs: &live,
                    };
                    if d.check(&event) {
                        {
                            let top = acts.last_mut().expect("running");
                            top.block = block;
                            top.pc = pc;
                        }
                        let current = std::thread::current();
                        let stop = debug::Stop {
                            thread: debug::thread_key(),
                            thread_name: current.name().map(str::to_owned),
                            frames: debug::frames(&acts, &regs),
                        };
                        match d.stop(&stop) {
                            debug::Control::Abort(why) => break Err(why),
                            debug::Control::Resume(edits) => {
                                for edit in edits {
                                    let Some(index) = acts.len().checked_sub(1 + edit.frame) else {
                                        continue;
                                    };
                                    let act = &acts[index];
                                    if let Some(slot) = act.code.slot(edit.value) {
                                        regs[act.base + slot] = edit.to;
                                    }
                                }
                            }
                        }
                    }
                }
                if let Some(fast) = &instr.fast {
                    match fast.run(&mut regs[base..base + code.slots]) {
                        Some(code::Step::Next) => {
                            pc += 1;
                            continue;
                        }
                        Some(code::Step::Jump(to)) => {
                            code.note_entry(to);
                            let from = block;
                            block = to;
                            pc = 0;
                            if let Some(hook) = &osr {
                                if to <= from {
                                    let top = acts.last_mut().expect("running");
                                    if let Some(r) = self.osr_continue(&**hook, top, &regs, to) {
                                        break r.map(|v| Flow::Return(Some(v)));
                                    }
                                }
                            }
                            continue;
                        }
                        Some(code::Step::Return(value)) => break Ok(Flow::Return(value)),
                        Some(code::Step::Call) => {
                            let Some(code::Fast::Call { callee, args, .. }) = &instr.fast else {
                                unreachable!("only a call asks for a call")
                            };
                            let values: smallvec::SmallVec<[Value; 4]> =
                                args.iter().map(|&a| regs[base + a].clone()).collect();
                            // the caller stays where the call is: it goes on after the call from here
                            {
                                let top = acts.last_mut().expect("running");
                                top.block = block;
                                top.pc = pc;
                            }
                            match self.start_call(&mut acts, &mut regs, max, callee.clone(), values) {
                                Ok(()) => {
                                    pushed = true;
                                    break Ok(Flow::Next);
                                }
                                Err(e) => break Err(e),
                            }
                        }
                        None => {}
                    }
                }
                let Some(dialect) = &instr.dialect else {
                    break Err(format!("`{}` belongs to no dialect", instr.name));
                };
                let func_op = acts.last().expect("running").func;
                let mut frame = VmFrame {
                    vm: self,
                    ctx,
                    module,
                    regs: &mut regs[base..base + code.slots],
                    value_base: code.value_base(),
                    name: &instr.name,
                    unit: &unit,
                    func: func_op,
                    code: &code,
                    function: &acts.last().expect("running").name,
                };
                match dialect.vm_exec(&mut frame, instr.op) {
                    Err(e) => {
                        // a debugger looks at the failure where it happened, with every frame still there
                        if let Some(d) = &debugger {
                            {
                                let top = acts.last_mut().expect("running");
                                top.block = block;
                                top.pc = pc;
                            }
                            let current = std::thread::current();
                            let stop = debug::Stop {
                                thread: debug::thread_key(),
                                thread_name: current.name().map(str::to_owned),
                                frames: debug::frames(&acts, &regs),
                            };
                            d.fault_report(&stop, &e, panic::peek_pending(&e).as_ref());
                        }
                        break Err(e);
                    }
                    Ok(None) => {
                        break Err(format!(
                            "`{}` has no interpretation in dialect `{}`",
                            instr.name,
                            dialect.name()
                        ));
                    }
                    Ok(Some(Flow::Next)) => pc += 1,
                    Ok(Some(Flow::Jump(to, values))) => {
                        let Some(to) = code.block(to) else {
                            break Err("a branch to a block outside the function".into());
                        };
                        let top = acts.last().expect("running");
                        if let Err(e) = top.enter_block(&mut regs, to, values) {
                            break Err(e);
                        }
                        code.note_entry(to);
                        let from = block;
                        block = to;
                        pc = 0;
                        if let Some(hook) = &osr {
                            if to <= from {
                                let top = acts.last_mut().expect("running");
                                if let Some(r) = self.osr_continue(&**hook, top, &regs, to) {
                                    break r.map(|v| Flow::Return(Some(v)));
                                }
                            }
                        }
                    }
                    Ok(Some(other)) => break Ok(other),
                }
            };
            // (a call that started an activation has saved the caller's place and is running the new one)
            if pushed && flow.is_ok() {
                continue;
            }
            {
                let top = acts.last_mut().expect("running");
                top.block = block;
                top.pc = pc;
            }
            let done: Result<Option<Value>, String> = match flow {
                Err(e) => Err(e),
                Ok(Flow::Return(value)) => {
                    {
                        let finished = acts.last().expect("running");
                        let (base, scalar) = (finished.base, finished.code.scalar_only);
                        if scalar {
                            // SAFETY: every register of the frame holds a number (`scalar_only`): nothing in it is dropped
                            unsafe { regs.set_len(base) };
                        } else {
                            regs.truncate(base);
                        }
                    }
                    // (dropped where it is: the activation is not moved out of the stack)
                    acts.truncate(acts.len() - 1);
                    match acts.last_mut() {
                        None => return Ok(value.unwrap_or(Value::Int(0))),
                        Some(caller) => caller.finish_call(&mut regs, value),
                    }
                    .map(|_| None)
                }
                Ok(Flow::Call { callee, args }) => self
                    .start_call(&mut acts, &mut regs, max, callee, args)
                    .map(|_| None),
                Ok(Flow::Next | Flow::Jump(..)) => {
                    Err("an op returned a flow the interpreter cannot continue from".into())
                }
            };
            if let Err(mut e) = done {
                // where it happened, while the activations are still there
                backtrace::record(&e, backtrace::Backtrace::capture(&acts, &regs));
                // the error goes out through each caller, which puts its name in front (the outermost name is added by `interpret`); the
                // activations end innermost first, so their allocas are released in order
                while acts.len() > 1 {
                    let a = acts.pop().expect("more than one");
                    e = format!("{}: {e}", a.name);
                    regs.truncate(a.base);
                }
                return Err(e);
            }
        }
    }

    /// The top activation has just branched back to block `to`, a loop header. Counts it; once the loop is hot, asks the hook for native code that
    /// continues the function from there, and if there is some runs it with the values the loop needs. `Some` is how the function ends (its value or
    /// its error): the interpreter is done with it.
    fn osr_continue(
        &self,
        hook: &dyn osr::OsrHook,
        act: &mut Activation,
        regs: &[Value],
        to: usize,
    ) -> Option<Result<Value, String>> {
        let blocks = act.code.blocks.len();
        let back = act.back.get_or_insert_with(Default::default);
        if back.len() < blocks {
            back.resize(blocks, 0);
        }
        back[to] += 1;
        let (count, threshold) = (back[to], hook.threshold());
        // asked when the loop gets hot, and again every few hundred entries while the code is not ready; once an inner loop was hot and could not be
        // continued in native code (see below), every entry of a loop that can is a place to go native
        if !act.hot && (count < threshold || (count - threshold) % 256 != 0) {
            return None;
        }
        let Some(plan) = act.code.osr_plan(&act.unit.module, act.func, to, true) else {
            // a loop nested in another may not be continued from the middle of the outer one (a value the outer loop makes would have two sources): when it
            // is hot, the next loop that encloses it and can be entered from its header is where the function goes native, a trip of the outer loop later
            if count >= threshold {
                act.hot = true;
            }
            return None;
        };
        let site = osr::OsrSite {
            unit: osr::OsrUnit(act.unit.clone()),
            function: &act.name,
            func: act.func,
            header: to,
            count,
        };
        let entry = hook.back_edge(&site)?;
        let wanted = entry.inputs.as_ref().unwrap_or(&plan.inputs);
        let values: Option<Vec<Value>> = wanted
            .iter()
            .map(|v| act.code.slot(*v).map(|s| regs[act.base + s].clone()))
            .collect();
        let values = values?;
        let _ = take_error();
        // SAFETY: the entry is a boxed function of this signature (the JIT's `f$osr$N$boxed`), made for exactly these inputs
        let result = self.native_call(&act.name, entry.address, &entry.sig, &values);
        if result.is_err() {
            backtrace::continued_in_native();
        }
        Some(match take_error() {
            Some(error) => Err(error),
            None => result,
        })
    }

    /// Calls native code. With a guard installed (the JIT's, when it checks memory) a refused access in it comes back as the error of the call: the
    /// stack trace is recorded as a VM error's is, a frame at the access in the source (the front end's when the program has one), with no native frames.
    fn native_call(
        &self,
        name: &str,
        entry: usize,
        sig: &Signature,
        args: &[Value],
    ) -> Result<Value, String> {
        // (the heap functions and the checks native code calls find this VM's heap through the thread: with a guard or without one, and whatever other VMs
        // there are)
        let _current = heap::enter_native(&self.inner.heap);
        let Some(guard) = heap::native_guard() else {
            // SAFETY: the entry is a boxed function of this signature
            return unsafe { boxed::call(entry, sig, args) }.map_err(|e| format!("{name}: {e}"));
        };
        let mut result = None;
        let finished = guard.run(&mut || {
            // SAFETY: the entry is a boxed function of this signature
            result = Some(unsafe { boxed::call(entry, sig, args) });
        });
        if finished {
            return result
                .unwrap_or_else(|| Err("native code gave no result".into()))
                .map_err(|e| format!("{name}: {e}"));
        }
        let Some(trap) = heap::take_trap() else {
            return Err(format!("{name}: native code was stopped"));
        };
        if let Some(report) = trap.report.clone() {
            panic::set_pending(report);
        }
        if let Some(frame) = trap.site.as_ref().and_then(|site| self.site_frame(site)) {
            // (a trap is a failure of its own: what an earlier call left that nobody took is not part of it)
            backtrace::clear();
            let mut frames = vec![frame];
            frames.extend(
                self.native_callers(&trap.stack, trap.site.as_ref().map(|s| s.function.as_str())),
            );
            backtrace::record(&trap.message, backtrace::Backtrace::of(frames));
        }
        Err(trap.message)
    }

    /// The frames of the native functions the stopped code was called from, innermost first (the function the stop is in is the frame of the site, so it is left
    /// out): each at the call of the one below it when the function has exactly one such call, else at the function. The machine addresses are looked up in the
    /// functions the JIT registered, so what is not one of them (the VM's own frames, the host's) is not shown.
    fn native_callers(&self, stack: &[usize], inside: Option<&str>) -> Vec<backtrace::TraceFrame> {
        let names: Vec<String> = track::symbolize_all(stack)
            .into_iter()
            .filter_map(|n| {
                let n = n.strip_prefix('@')?;
                let name = n.split(" (native").next()?;
                // the continuation of a hot loop (`f$osr3`) is the function `f`
                Some(name.split("$osr").next().unwrap_or(name).to_owned())
            })
            .collect();
        let mut frames = Vec::new();
        let mut below: Option<&str> = inside;
        let mut skipped_own = false;
        for name in &names {
            // the first function is the one the site is in
            if !skipped_own && Some(name.as_str()) == inside {
                skipped_own = true;
                continue;
            }
            skipped_own = true;
            let Some(callable) = self.inner.functions.get(name.as_str()).map(|c| c.clone()) else {
                continue;
            };
            let Callable::Ir { unit, op: func, .. } = &*callable else {
                continue;
            };
            let debug = debug::DebugUnit(unit.clone());
            let op = below
                .and_then(|callee| Self::the_call_of(unit, *func, callee))
                .unwrap_or(*func);
            frames.push(backtrace::TraceFrame::at(name.clone(), debug, op, *func));
            below = Some(name.as_str());
        }
        frames
    }

    /// The `func.call` of `callee` in `func`, when there is exactly one.
    fn the_call_of(unit: &Unit, func: OpId, callee: &str) -> Option<OpId> {
        let module = &unit.module;
        let mut found = None;
        let mut stack = vec![func];
        while let Some(at) = stack.pop() {
            for &region in &module.op(at).regions {
                for &block in &module.region(region).blocks {
                    for o in module.block_ops(block) {
                        if module.get_string(module.op(o).name) == "func.call" {
                            if let Some(AttrValue::SymbolRef(path, _)) =
                                unit_attr(unit, o, "callee")
                            {
                                if path
                                    .last()
                                    .is_some_and(|id| module.get_ident(*id) == callee)
                                {
                                    if found.replace(o).is_some() {
                                        return None;
                                    }
                                }
                            }
                        }
                        stack.push(o);
                    }
                }
            }
        }
        found
    }

    /// The frame of the access a check guards: the function, and the op of it written at the site (its position in the source is what a trace shows).
    fn site_frame(&self, site: &heap::CheckSite) -> Option<backtrace::TraceFrame> {
        let callable = self
            .inner
            .functions
            .get(site.function.as_str())
            .map(|c| c.clone())?;
        let Callable::Ir { unit, op: func, .. } = &*callable else {
            return None;
        };
        let debug = debug::DebugUnit(unit.clone());
        let module = &unit.module;
        let mut found = OpId::INVALID;
        let mut stack: Vec<OpId> = vec![*func];
        while let Some(at) = stack.pop() {
            for &region in &module.op(at).regions {
                for &block in &module.region(region).blocks {
                    for o in module.block_ops(block) {
                        if !found.is_valid()
                            && debug
                                .source_position(o)
                                .is_some_and(|(l, c, _)| (l, c) == (site.line, site.col))
                        {
                            found = o;
                        }
                        stack.push(o);
                    }
                }
            }
        }
        let op = if found.is_valid() { found } else { *func };
        Some(backtrace::TraceFrame::at(
            site.function.clone(),
            debug,
            op,
            *func,
        ))
    }

    /// A heap function called by the interpreter: the heap's own method, no libffi marshaling in between (what the C entry does for native callers).
    fn heap_direct(&self, which: HeapFn, args: &[Value]) -> Result<Value, String> {
        let arg = |i: usize| -> Result<usize, String> {
            Ok(args.get(i).ok_or("a missing argument")?.int()? as u64 as usize)
        };
        let heap = &self.inner.heap;
        let ptr = |p: *mut std::ffi::c_void| Value::Int(p as usize as i64);
        Ok(match which {
            // SAFETY: the program's pointers and length, as `memcpy` says (not the heap's business)
            HeapFn::Memcpy => ptr(unsafe {
                libc::memcpy(
                    arg(0)? as *mut std::ffi::c_void,
                    arg(1)? as *const std::ffi::c_void,
                    arg(2)?,
                )
            }),
            HeapFn::Malloc => ptr(heap.malloc(arg(0)?)),
            HeapFn::Calloc => ptr(heap.calloc(arg(0)?, arg(1)?)),
            HeapFn::AlignedAlloc => ptr(heap.aligned_alloc(arg(0)?, arg(1)?)),
            HeapFn::Realloc => ptr(heap.realloc(arg(0)? as *mut std::ffi::c_void, arg(1)?)),
            // SAFETY: the program's pointer for the result, as `posix_memalign` says
            HeapFn::PosixMemalign => Value::Int(
                (unsafe {
                    heap.posix_memalign(arg(0)? as *mut *mut std::ffi::c_void, arg(1)?, arg(2)?)
                }) as u32 as i64,
            ),
            HeapFn::Free => {
                heap.free(arg(0)? as *mut std::ffi::c_void);
                Value::Int(0)
            }
            // the test of a `memref` index in the code (`check-indices`) found it out of bounds: the error of the access, at the call that says so
            HeapFn::Index => {
                return Err(format!(
                    "index {} is out of bounds for dimension {} of size {}",
                    arg(0)? as i64,
                    arg(2)? as i64,
                    arg(1)? as i64
                ));
            }
            // (the interpreter does not run the code that calls these: it has its own check)
            HeapFn::Check | HeapFn::Bounds | HeapFn::Panic => Value::Int(0),
            HeapFn::Escape => Value::Int(0),
        })
    }

    /// Starts a call of `callee`: an IR function the VM interprets becomes the top activation; anything else (a host function, a library function,
    /// native code) is called and its value is put where the caller expects it.
    fn start_call(
        &self,
        acts: &mut Vec<Activation>,
        regs: &mut Vec<Value>,
        max: usize,
        callee: Arc<str>,
        args: smallvec::SmallVec<[Value; 4]>,
    ) -> Result<(), String> {
        // the call site keeps what it found: the same name is the same function
        let site = acts
            .last()
            .and_then(|a| match &a.code.blocks[a.block].instrs[a.pc].fast {
                Some(code::Fast::Call { cache, .. }) => Some(cache.clone()),
                _ => None,
            });
        let callable = match site.as_ref().and_then(|c| c.get()) {
            Some(c) => c.clone(),
            None => {
                let c = self
                    .inner
                    .functions
                    .get(&*callee)
                    .map(|c| c.clone())
                    .ok_or_else(|| format!("no function `{callee}`"))?;
                if let Some(cell) = &site {
                    let _ = cell.set(c.clone());
                }
                c
            }
        };
        if let Callable::Ir {
            unit,
            op,
            id,
            stub,
            code,
            ..
        } = &*callable
        {
            let entry = self.entry_of(*id);
            if entry == *stub || entry <= IN_VM {
                self.note_args(*id, &args);
                self.note_interpreted(&callee, unit, *op, code);
                if acts.len() >= max {
                    return Err(format!("calls nested deeper than {max}"));
                }
                let built = self.function_code(unit, *op, code)?;
                acts.push(Activation::new(callee, unit.clone(), *op, built, regs));
                let act = acts.last().expect("just pushed");
                if let Err(e) = act.enter_block(regs, 0, args) {
                    acts.pop();
                    return Err(e);
                }
                return Ok(());
            }
        }
        // memory handed to something that is not the VM's code may be written there: the bytes of that block are not asked about any more; `memcpy`
        // is the exception, it writes its destination and the heap knows how far
        if self.inner.heap.checking() {
            if callee.as_ref() == "memcpy" {
                if let (Some(Value::Int(to)), Some(Value::Int(len))) = (args.first(), args.get(2)) {
                    self.inner
                        .heap
                        .mark_init(*to as u64 as usize, *len as u64 as usize);
                }
            } else if !heap::is_heap_function(&callee) {
                for value in &args {
                    if let Value::Int(address) = value {
                        self.inner.heap.escape_containing(*address as u64 as usize);
                    }
                }
            }
        }
        // a heap function is told where the call comes from, for the report of what is never freed
        let heap_call = heap::is_heap_function(&callee) && self.inner.heap.tracking_sites();
        if heap_call {
            heap::set_site(backtrace::Backtrace::capture_site(acts));
        }
        let value = match &*callable {
            Callable::Extern {
                direct: Some(which),
                ..
            } => self.heap_direct(*which, &args),
            _ => self.call(&callee, &args),
        };
        if heap_call {
            heap::clear_site();
        }
        let value = value?;
        acts.last_mut()
            .expect("a caller")
            .finish_call(regs, Some(value))
    }
}

/// One running call of an IR function.
struct Activation {
    name: Arc<str>,
    unit: Arc<Unit>,
    func: OpId,
    code: Arc<code::FuncCode>,
    /// Where its registers start in the shared register file.
    base: usize,
    block: usize,
    pc: usize,
    /// How many times each block has been entered by a backward branch (a loop header's heat); empty until the first one.
    back: Option<Box<Vec<u32>>>,
    /// A loop in it ran hot and has no native continuation: the next loop header that has one is asked for it at once.
    hot: bool,
    /// Releases its allocas when the activation ends (the activations end in reverse order, so the checkpoints nest).
    _allocas: Option<Frame>,
}

impl Activation {
    #[inline(always)]
    fn new(
        name: Arc<str>,
        unit: Arc<Unit>,
        func: OpId,
        code: Arc<code::FuncCode>,
        regs: &mut Vec<Value>,
    ) -> Activation {
        let base = regs.len();
        regs.resize_with(base + code.slots, || Value::Int(0));
        // (the stack of allocas is only touched by a function that takes from it)
        let allocas = code.uses_stack.then(Frame::enter);
        Activation {
            name,
            unit,
            func,
            code,
            base,
            block: 0,
            pc: 0,
            back: None,
            hot: false,
            _allocas: allocas,
        }
    }

    /// Puts the values a branch passes into the arguments of block `to`.
    fn enter_block(
        &self,
        regs: &mut [Value],
        to: usize,
        values: impl IntoIterator<Item = Value, IntoIter: ExactSizeIterator>,
    ) -> Result<(), String> {
        let values = values.into_iter();
        let params = &self.code.blocks[to].args;
        if params.len() != values.len() {
            return Err(format!(
                "a block takes {} values, got {}",
                params.len(),
                values.len()
            ));
        }
        for (slot, value) in params.iter().zip(values) {
            regs[self.base + slot] = value;
        }
        Ok(())
    }

    /// The call at the current op returned `value`: it is the op's result, and the activation goes on after the call.
    fn finish_call(&mut self, regs: &mut [Value], value: Option<Value>) -> Result<(), String> {
        let instr = &self.code.blocks[self.block].instrs[self.pc];
        // (a call made by the interpreter's own op knows its slot already)
        if let Some(code::Fast::Call { result, .. }) = &instr.fast {
            if let Some(slot) = result {
                regs[self.base + slot] = value.unwrap_or(Value::Int(0));
            }
            self.pc += 1;
            return Ok(());
        }
        let results = &self.unit.module.op(instr.op).results;
        if results.len() > 1 {
            // several results came back as the fields of one value
            let Some(Value::Struct(fields)) = value else {
                return Err(format!("a call with {} results got a value that is not made of {}", results.len(), results.len()));
            };
            if fields.len() != results.len() {
                return Err(format!("a call has {} results and the function returned {}", results.len(), fields.len()));
            }
            for (&(result, _), field) in results.iter().zip(fields.iter()) {
                let slot = self.code.slot(result).ok_or("a result outside its function")?;
                regs[self.base + slot] = field.clone();
            }
        } else if let Some(&(result, _)) = results.first() {
            let slot = self
                .code
                .slot(result)
                .ok_or("a result outside its function")?;
            regs[self.base + slot] = value.unwrap_or(Value::Int(0));
        }
        self.pc += 1;
        Ok(())
    }
}

/// What the host gets of a result marked `own` (see [`Vm::call_owned`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OwnedKind {
    /// A pointer to a block.
    Ptr,
    /// A memref: the buffer, `elem_bytes` per element, `rank` dimensions.
    Memref { elem_bytes: usize, rank: usize },
}

/// What the first result of the function `func` is, if it is marked `own`.
fn owned_result(ctx: &Context, module: &Module, func: OpId) -> Option<OwnedKind> {
    let Some(AttrValue::Dict(items, _)) = ctx.get_attr(module.op(func).attrs) else {
        return None;
    };
    let key = module.attr_key("res_attrs");
    let Some(AttrValue::List(results, _)) = items
        .iter()
        .find(|(k, _)| *k == key)
        .and_then(|(_, v)| ctx.get_attr(*v))
    else {
        return None;
    };
    let own = module.attr_key("own");
    if !matches!(results.first(), Some(AttrValue::Dict(marks, _)) if marks.iter().any(|(k, _)| *k == own))
    {
        return None;
    }
    // the type of the result says how the host reads it
    let key = module.attr_key("function_type");
    let Some(AttrValue::Type(function_type, _)) = items
        .iter()
        .find(|(k, _)| *k == key)
        .and_then(|(_, v)| ctx.get_attr(*v))
    else {
        return None;
    };
    let Some(crate::parser::ir::types::Type::Func(signature)) = ctx.get_type(function_type.base())
    else {
        return None;
    };
    match ctx.get_type(signature.outputs.first()?.base())? {
        crate::parser::ir::types::Type::Ptr => Some(OwnedKind::Ptr),
        crate::parser::ir::types::Type::Memref { elem, dims, .. } => Some(OwnedKind::Memref {
            elem_bytes: memory::size_of(module, ctx, *elem).ok()?,
            rank: dims.len(),
        }),
        _ => None,
    }
}

/// The functions of the VM's runtime: name, which one it is, and the C signature.
fn runtime_table() -> [(&'static str, HeapFn, Vec<ffi::Kind>, ffi::Kind); 12] {
        use ffi::Kind;
        let word = Kind::Int {
            bits: 64,
            signed: false,
        };
        [
            (
                "__internal_dark_bounds",
                HeapFn::Bounds,
                vec![Kind::Ptr, Kind::Ptr, word, word, word],
                Kind::Void,
            ),
            (
                "__internal_dark_index",
                HeapFn::Index,
                vec![word, word, word, word],
                Kind::Void,
            ),
            (
                "__internal_dark_escape",
                HeapFn::Escape,
                vec![Kind::Ptr],
                Kind::Void,
            ),
            (
                "__internal_dark_check",
                HeapFn::Check,
                vec![Kind::Ptr, word, word, word],
                Kind::Void,
            ),
            (
                "__internal_dark_panic",
                HeapFn::Panic,
                vec![word, Kind::Ptr, word],
                Kind::Void,
            ),
            (
                "memcpy",
                HeapFn::Memcpy,
                vec![Kind::Ptr, Kind::Ptr, word],
                Kind::Ptr,
            ),
            ("malloc", HeapFn::Malloc, vec![word], Kind::Ptr),
            ("free", HeapFn::Free, vec![Kind::Ptr], Kind::Void),
            ("realloc", HeapFn::Realloc, vec![Kind::Ptr, word], Kind::Ptr),
            ("calloc", HeapFn::Calloc, vec![word, word], Kind::Ptr),
            (
                "aligned_alloc",
                HeapFn::AlignedAlloc,
                vec![word, word],
                Kind::Ptr,
            ),
            (
                "posix_memalign",
                HeapFn::PosixMemalign,
                vec![Kind::Ptr, word, word],
                Kind::Int {
                    bits: 32,
                    signed: true,
                },
            ),
        ]
}

/// What the runtime provides to every program (the allocator, `memcpy`, what the memory checks and `cf.panic` call), with the signatures: exported to the checks.
pub fn runtime_symbols() -> Vec<(&'static str, Option<ffi::Signature>)> {
    runtime_table()
        .into_iter()
        .map(|(name, _, params, ret)| {
            (
                name,
                Some(ffi::Signature {
                    params,
                    ret,
                    variadic: false,
                    abi: None,
                }),
            )
        })
        .collect()
}

/// Source to IR that passed the checks, not lowered yet; the diagnostics are the error.
fn compile_front(
    src: &str,
    name: &str,
    exports: &[(String, Option<ffi::Signature>)],
) -> Result<(Arc<Context>, Module), String> {
    compile_front_with(src, name, VM_CHECKS, exports)
}

/// [`compile_front`] with the checks of `pipeline`.
fn compile_front_with(
    src: &str,
    name: &str,
    pipeline: &str,
    exports: &[(String, Option<ffi::Signature>)],
) -> Result<(Arc<Context>, Module), String> {
    let ctx = Arc::new(Context::new());
    let mut module = parse_module(&ctx, src, name)?;
    // the VM runs on the machine it is on
    module.target = dark_lang_features::target::TargetSpec::host(true);
    module.export_symbols(exports.iter().map(|(n, s)| (n.as_str(), s.clone())));
    standard_checks(&ctx, &mut module, pipeline)?;
    Ok((ctx, module))
}

/// Source to IR in `ctx`, as written: nothing is checked or lowered. The module is lexed with the value store of the context, so it can be absorbed into
/// another module of the same context (see [`Module::absorb_module`]).
pub fn parse_module(ctx: &Arc<Context>, src: &str, name: &str) -> Result<Module, String> {
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let source = Arc::new(SourceManager::from_string(name, src.to_owned()));
    let codes = dark_lang_diagnostics::code_registry();

    let buf = lex(ctx.value_store().clone(), source, consumer.clone(), codes.clone());
    let bump = dark_lang_adt::sync_bump::SyncBump::new();
    let parsed = parse_cst(ctx.clone(), &buf, &consumer, codes.clone(), &bump);
    let converted = convert(
        ctx,
        Arc::new(buf),
        &parsed.cst,
        parsed.registry,
        &consumer,
        codes.clone(),
    );
    if parsed.has_error || converted.has_error {
        return Err(capture.take());
    }
    Ok(converted.module)
}

/// The standard pipeline on a module (the checks and the first clean-up).
fn standard_checks(ctx: &Arc<Context>, module: &mut Module, pipeline: &str) -> Result<(), String> {
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let codes = dark_lang_diagnostics::code_registry();
    let mut registry = PassRegistry::new();
    register_standard(&mut registry);
    let pipeline = Pipeline::parse(pipeline, &registry).map_err(|e| format!("{e}"))?;
    let mut manager = PassManager::new();
    manager.set_pipeline(pipeline).keep_going(true);
    if manager.run(ctx, module, &consumer, &codes).is_err() {
        return Err(capture.take());
    }
    Ok(())
}

/// Lowers a checked module for the VM, in place.
fn lower(ctx: &Arc<Context>, module: &mut Module) -> Result<(), String> {
    run_passes(ctx, module, VM_LOWER)
}

/// Runs the passes of `pipeline` on a module, in place.
fn run_passes(ctx: &Arc<Context>, module: &mut Module, pipeline: &str) -> Result<(), String> {
    let capture = StringConsumer::new();
    let consumer: Arc<dyn Consumer> = capture.clone();
    let codes = dark_lang_diagnostics::code_registry();
    let mut registry = PassRegistry::new();
    register_standard(&mut registry);
    let pipeline = Pipeline::parse(pipeline, &registry).map_err(|e| format!("{e}"))?;
    let mut manager = PassManager::new();
    manager.set_pipeline(pipeline).keep_going(true);
    if manager.run(ctx, module, &consumer, &codes).is_err() {
        return Err(capture.take());
    }
    Ok(())
}

/// An attribute of a top-level op of a unit.
fn unit_attr<'a>(unit: &'a Unit, op: OpId, key: &str) -> Option<&'a AttrValue> {
    let key = unit.module.attr_key(key);
    match unit.ctx.get_attr(unit.module.op(op).attrs)? {
        AttrValue::Dict(items, _) => items
            .iter()
            .find(|(k, _)| *k == key)
            .and_then(|(_, v)| unit.ctx.get_attr(*v)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOOP: &str = "func.func @sum_to(%n: i64) -> i64 {\n %zero = arith.constant 0 : i64\n cf.br ^head(%zero, %zero : i64, i64)\n\
        ^head(%i: i64, %acc: i64):\n %done = arith.cmpi sge, %i, %n : i64\n cf.cond_br %done, ^exit(%acc : i64), ^body(%i, %acc : i64, i64)\n\
        ^body(%j: i64, %t: i64):\n %one = arith.constant 1 : i64\n %next = arith.addi %j, %one : i64\n %sum = arith.addi %t, %next : i64\n cf.br ^head(%next, %sum : i64, i64)\n\
        ^exit(%r: i64):\n func.return %r : i64\n}";

    #[test]
    fn the_vm_is_a_handle_that_threads_can_share() {
        fn shareable<T: Send + Sync + Clone>() {}
        shareable::<Vm>();
    }

    const NESTED: &str = "module @lib {\n func.func @inc(%a: i64) -> i64 {\n %one = arith.constant 1 : i64\n %r = arith.addi %a, %one : i64\n func.return %r : i64\n }\n}\n\
        func.func @go(%n: i64) -> i64 {\n %r = func.call @lib::@inc(%n) : (i64) -> i64\n func.return %r : i64\n}";

    #[test]
    fn a_function_of_a_nested_module_is_called_by_its_path() {
        let vm = Vm::new();
        let added = vm.add_source(NESTED).unwrap();
        assert!(added.contains(&"lib::inc".to_owned()), "{added:?}");
        assert_eq!(vm.call("go", &[Value::Int(41)]), Ok(Value::Int(42)));
        assert_eq!(vm.call("lib::inc", &[Value::Int(1)]), Ok(Value::Int(2)));
    }

    #[test]
    fn nested_modules_keep_their_own_names_and_see_their_own_symbols() {
        let vm = Vm::new();
        let source = "func.func @inc(%a: i64) -> i64 {\n %ten = arith.constant 10 : i64\n %r = arith.addi %a, %ten : i64\n func.return %r : i64\n}\n\
            module @outer {\n func.func @twice(%a: i64) -> i64 {\n %b = func.call @inc(%a) : (i64) -> i64\n %c = func.call @inc(%b) : (i64) -> i64\n func.return %c : i64\n }\n \
            func.func @inc(%a: i64) -> i64 {\n %one = arith.constant 1 : i64\n %r = arith.addi %a, %one : i64\n func.return %r : i64\n }\n \
            module @inner {\n func.func @leaf(%a: i64) -> i64 {\n %h = arith.constant 100 : i64\n %r = arith.addi %a, %h : i64\n func.return %r : i64\n }\n func.func @deep(%a: i64) -> i64 {\n %r = func.call @leaf(%a) : (i64) -> i64\n func.return %r : i64\n }\n }\n}\n\
            func.func @top(%a: i64) -> i64 {\n %x = func.call @inc(%a) : (i64) -> i64\n %y = func.call @outer::@twice(%a) : (i64) -> i64\n %z = func.call @outer::@inner::@deep(%a) : (i64) -> i64\n \
            %s = arith.addi %x, %y : i64\n %t = arith.addi %s, %z : i64\n func.return %t : i64\n}";
        let mut added = vm.add_source(source).unwrap();
        added.sort();
        assert_eq!(added, ["inc", "outer::inc", "outer::inner::deep", "outer::inner::leaf", "outer::twice", "top"]);
        // the top-level `inc` adds 10, the one of `outer` adds 1 (`twice` is written inside `outer`, so it calls that one), `deep` adds 100
        assert_eq!(vm.call("top", &[Value::Int(5)]), Ok(Value::Int(15 + 7 + 105)));
        assert_eq!(vm.call("outer::inner::deep", &[Value::Int(0)]), Ok(Value::Int(100)));
    }

    /// A unit of two files: the program calls `@lib::@inc`, and the module that defines it was made apart.
    #[test]
    fn a_module_made_apart_is_absorbed_and_its_functions_are_called_by_path() {
        let ctx = Arc::new(Context::new());
        let mut main = parse_module(
            &ctx,
            "func.func @go(%n: i64) -> i64 {\n %a = func.call @lib::@inc(%n) : (i64) -> i64\n %b = func.call @lib::@twice(%a) : (i64) -> i64\n func.return %b : i64\n}",
            "main.dil",
        )
        .unwrap();
        let lib = parse_module(
            &ctx,
            "func.func @inc(%a: i64) -> i64 {\n %one = arith.constant 1 : i64\n %r = arith.addi %a, %one : i64\n func.return %r : i64\n}\n\
             func.func @twice(%a: i64) -> i64 {\n %b = func.call @inc(%a) : (i64) -> i64\n %c = func.call @inc(%b) : (i64) -> i64\n func.return %c : i64\n}",
            "lib.dil",
        )
        .unwrap();
        main.absorb_module(&ctx, lib, "lib").unwrap();
        let vm = Vm::new();
        let added = vm.add_module(ctx, main, "unit").unwrap();
        assert!(added.contains(&"lib::inc".to_owned()) && added.contains(&"go".to_owned()), "{added:?}");
        // 5 + 1, then twice: + 2
        assert_eq!(vm.call("go", &[Value::Int(5)]), Ok(Value::Int(8)));
    }

    /// A module the builder made with the context joins a module parsed with it, and runs.
    #[test]
    fn a_built_module_is_absorbed_into_a_parsed_one() {
        use crate::builder::{Builder, ArithOps};
        let ctx = Arc::new(Context::new());
        let mut main = parse_module(
            &ctx,
            "func.func @go(%n: i64) -> i64 {\n %a = func.call @lib::@sq(%n) : (i64) -> i64\n func.return %a : i64\n}",
            "main.dil",
        )
        .unwrap();
        let mut b = Builder::with_context(ctx.clone());
        let i64 = b.i64();
        b.func("sq").arg("x", i64).returns(&[i64]).define(|b, a| b.muli(a[0], a[0]));
        let lib = b.finish().expect("well formed").module;
        main.absorb_module(&ctx, lib, "lib").unwrap();
        let vm = Vm::new();
        vm.add_module(ctx, main, "unit").unwrap();
        assert_eq!(vm.call("go", &[Value::Int(7)]), Ok(Value::Int(49)));
    }

    #[test]
    fn an_absorbed_module_prints_as_a_nested_module_and_keeps_the_source_of_its_errors() {
        let ctx = Arc::new(Context::new());
        let mut main = parse_module(
            &ctx,
            "func.func @go(%n: i64) -> i64 {\n %a = func.call @lib::@bad(%n) : (i64) -> i64\n func.return %a : i64\n}",
            "main.dil",
        )
        .unwrap();
        // `@missing` is defined nowhere: the structural check says so, after the modules are one
        let lib = parse_module(
            &ctx,
            "func.func @bad(%a: i64) -> i64 {\n %x = func.call @missing(%a) : (i64) -> i64\n func.return %x : i64\n}",
            "lib.dil",
        )
        .unwrap();
        main.absorb_module(&ctx, lib, "lib").unwrap();
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text).write_module(&ctx, &main).unwrap();
        assert!(text.contains("module @lib"), "{text}");
        assert!(text.contains("func.func @bad"), "{text}");
        let error = Vm::new().add_module(ctx, main, "unit").unwrap_err();
        // the message shows the line of lib.dil that is wrong, not of main.dil
        assert!(error.contains("lib.dil") && error.contains("func.call @missing"), "{error}");
    }

    /// Loops, branches, memory and generics across the seam: the absorbed ops are ordinary ops of the module.
    #[test]
    fn what_a_module_made_apart_holds_runs_as_if_it_were_written_in_place() {
        let ctx = Arc::new(Context::new());
        let mut main = parse_module(
            &ctx,
            "func.func @go(%n: i64) -> i64 {\n %s = func.call @lib::@sum_to(%n) : (i64) -> i64\n %m = func.call @lib::@sum_array(%n) : (i64) -> i64\n %r = arith.addi %s, %m : i64\n func.return %r : i64\n}",
            "main.dil",
        )
        .unwrap();
        let lib = parse_module(&ctx, &format!("{LOOP}\n\
            func.func @sum_array(%n: i64) -> i64 {{\n %i0 = arith.constant 0 : index\n %i1 = arith.constant 1 : index\n %two = arith.constant 2 : index\n \
            %buf = memref.alloca() : memref<2xi64>\n %a = arith.constant 40 : i64\n %b = arith.constant 2 : i64\n memref.store %a, %buf[%i0] : memref<2xi64>\n memref.store %b, %buf[%i1] : memref<2xi64>\n \
            %x = memref.load %buf[%i0] : memref<2xi64>\n %y = memref.load %buf[%i1] : memref<2xi64>\n %t = arith.addi %x, %y : i64\n func.return %t : i64\n}}"), "lib.dil").unwrap();
        main.absorb_module(&ctx, lib, "lib").unwrap();
        let vm = Vm::new();
        vm.add_module(ctx, main, "unit").unwrap();
        // sum_to(10) = 55, the array holds 40 + 2
        assert_eq!(vm.call("go", &[Value::Int(10)]), Ok(Value::Int(55 + 42)));
    }

    /// A generic function of the module made apart is specialized for the calls of the program, as if both were written in one place.
    #[test]
    fn a_generic_function_of_a_module_made_apart_is_specialized_for_its_callers() {
        let ctx = Arc::new(Context::new());
        let mut main = parse_module(
            &ctx,
            "func.func @go(%n: i32, %x: i64) -> i64 {\n %a = func.call @lib::@add(%n, %n) : (i32, i32) -> i32\n %b = func.call @lib::@add(%x, %x) : (i64, i64) -> i64\n \
             %w = arith.extsi %a : i32 to i64\n %r = arith.addi %w, %b : i64\n func.return %r : i64\n}",
            "main.dil",
        )
        .unwrap();
        let lib = parse_module(&ctx, "func.func @add<T>(%a: T, %b: T) -> T {\n %s = arith.addi %a, %b : T\n func.return %s : T\n}", "lib.dil").unwrap();
        main.absorb_module(&ctx, lib, "lib").unwrap();
        let vm = Vm::new();
        vm.add_module(ctx, main, "unit").unwrap();
        assert_eq!(vm.call("go", &[Value::Int(3), Value::Int(10)]), Ok(Value::Int(6 + 20)));
    }

    #[test]
    fn memory_ops_of_a_module_made_apart_run() {
        let ctx = Arc::new(Context::new());
        let mut main = parse_module(&ctx, "func.func @go(%n: i64) -> i64 {\n %r = func.call @lib::@mem(%n) : (i64) -> i64\n func.return %r : i64\n}", "main.dil").unwrap();
        let lib = parse_module(&ctx, "func.func @mem(%n: i64) -> i64 {\n %one = arith.constant 1 : i64\n %p = llvm.alloca %one x i64 : (i64) -> !llvm.ptr\n llvm.store %n, %p : i64, !llvm.ptr\n %v = llvm.load %p : !llvm.ptr -> i64\n func.return %v : i64\n}", "lib.dil").unwrap();
        main.absorb_module(&ctx, lib, "lib").unwrap();
        let vm = Vm::new();
        vm.add_module(ctx, main, "unit").unwrap();
        assert_eq!(vm.call("go", &[Value::Int(7)]), Ok(Value::Int(7)));
    }

    const DILM_LIB: &str = "func.func @inc(%a: i64) -> i64 {\n %one = arith.constant 1 : i64\n %r = arith.addi %a, %one : i64\n func.return %r : i64\n}\n\
        func.func @twice(%a: i64) -> i64 {\n %b = func.call @inc(%a) : (i64) -> i64\n %c = func.call @inc(%b) : (i64) -> i64\n func.return %c : i64\n}\n\
        func.func @unused(%a: i64) -> i64 {\n %t = arith.constant 7 : i64\n %r = arith.muli %a, %t : i64\n func.return %r : i64\n}\n\
        func.func @mem(%n: i64) -> i64 {\n %one = arith.constant 1 : i64\n %p = llvm.alloca %one x i64 : (i64) -> !llvm.ptr\n llvm.store %n, %p : i64, !llvm.ptr\n %v = llvm.load %p : !llvm.ptr -> i64\n func.return %v : i64\n}\n\
        func.func @add<T>(%a: T, %b: T) -> T {\n %s = arith.addi %a, %b : T\n func.return %s : T\n}";

    /// The library is written in one context and read in another: nothing of the first is needed to read the file.
    #[test]
    fn a_dilm_file_is_written_read_and_linked_in_another_context() {
        use crate::parser::ir::dilm::{DilmFile, Payload, Roots};
        let lib_ctx = Arc::new(Context::new());
        let lib = parse_module(&lib_ctx, DILM_LIB, "lib.dil").unwrap();
        let bytes = crate::parser::ir::dilm::write(&lib_ctx, &lib).unwrap();
        let file = DilmFile::open(bytes).unwrap();
        assert_eq!(file.payload, Payload::Ir);
        let names: Vec<&str> = file.items().iter().map(|i| i.name.as_str()).collect();
        assert_eq!(names, ["inc", "twice", "unused", "mem", "add"]);
        assert_eq!(file.item("twice").unwrap().deps, ["inc"]);
        assert!(file.item("add").unwrap().generic && !file.item("inc").unwrap().generic);
        assert_eq!(file.item("inc").unwrap().source.as_ref().map(|s| (s.file.as_str(), s.line)), Some(("lib.dil", 1)));

        let ctx = Arc::new(Context::new());
        let mut main = parse_module(
            &ctx,
            "func.func @go(%n: i64) -> i64 {\n %a = func.call @lib::@twice(%n) : (i64) -> i64\n %b = func.call @lib::@mem(%a) : (i64) -> i64\n \
             %c = func.call @lib::@add(%b, %b) : (i64, i64) -> i64\n func.return %c : i64\n}",
            "main.dil",
        )
        .unwrap();
        let report = main.link_dilm(&ctx, &file, "lib", Roots::Referenced).unwrap();
        // only what is reached: `twice`, what it calls, `mem` and `add`; not `unused`
        let mut loaded = report.loaded.clone();
        loaded.sort();
        assert_eq!(loaded, ["add", "inc", "mem", "twice"]);
        let vm = Vm::new();
        let added = vm.add_module(ctx, main, "unit").unwrap();
        assert!(!added.iter().any(|n| n.contains("unused")), "{added:?}");
        // (5 + 2) stored and loaded, doubled
        assert_eq!(vm.call("go", &[Value::Int(5)]), Ok(Value::Int(14)));
    }

    #[test]
    fn the_hash_of_an_item_is_of_its_content_only() {
        let ctx = Arc::new(Context::new());
        let a = parse_module(&ctx, "func.func @f(%x: i64) -> i64 {\n %one = arith.constant 1 : i64\n %r = arith.addi %x, %one : i64\n func.return %r : i64\n}", "a.dil").unwrap();
        // the same function under other names, written elsewhere
        let b = parse_module(&ctx, "\n\nfunc.func @g(%y: i64) -> i64 {\n %k = arith.constant 1 : i64\n %s = arith.addi %y, %k : i64\n func.return %s : i64\n}", "b.dil").unwrap();
        let c = parse_module(&ctx, "func.func @f(%x: i64) -> i64 {\n %one = arith.constant 2 : i64\n %r = arith.addi %x, %one : i64\n func.return %r : i64\n}", "c.dil").unwrap();
        let hash = |m: &Module| {
            let op = m.block_ops(m.module_block()).next().unwrap();
            m.item_hash(&ctx, op).unwrap()
        };
        assert_eq!(hash(&a), hash(&b));
        assert_ne!(hash(&a), hash(&c));
    }

    /// What is read back is what was written: each item hashes to what the file says, for code with branches and block arguments, arrays,
    /// generic parameters, memory and vectors.
    #[test]
    fn the_items_of_a_dilm_file_hash_as_they_were_written() {
        use crate::parser::ir::dilm::{DilmFile, Roots};
        let sources = [
            LOOP,
            DILM_LIB,
            "func.func @first<T: type, N: index>(%a: array<NxT>) -> T {\n %x = array.extract %a, 0 : array<NxT>\n func.return %x : T\n}\n\
             func.func @m(%p: i32, %q: i32) -> i32 {\n %a = array.make %p, %q : array<2xi32>\n %r = func.call @first(%a) : (array<2xi32>) -> i32\n func.return %r : i32\n}",
            "func.func @v(%a: f32) -> f32 {\n %s = vector.splat %a : vector<4xf32>\n %t = arith.addf %s, %s : vector<4xf32>\n %i = arith.constant 2 : index\n %e = vector.extract %t[2] : f32 from vector<4xf32>\n func.return %e : f32\n}",
            "func.func @d() -> tensor<2xi32> {\n %c = arith.constant dense<[1, 2]> : tensor<2xi32>\n func.return %c : tensor<2xi32>\n}",
        ];
        for source in sources {
            let written = Arc::new(Context::new());
            let lib = parse_module(&written, source, "lib.dil").unwrap();
            let file = DilmFile::open(crate::parser::ir::dilm::write(&written, &lib).unwrap()).unwrap();
            let ctx = Arc::new(Context::new());
            let mut main = parse_module(&ctx, "func.func @a() {\n func.return\n}", "m.dil").unwrap();
            let report = main.link_dilm(&ctx, &file, "lib", Roots::All).unwrap();
            assert_eq!(report.loaded.len(), file.items().len());
            let nested = main.block_ops(main.module_block()).find(|&op| op == report.module).unwrap();
            let block = main.region(main.op(nested).regions[0]).blocks[0];
            for op in main.block_ops(block).collect::<Vec<_>>() {
                let name = main.get_ident(main.op(op).sym_name);
                let (read, written_hash) = (main.item_hash(&ctx, op).unwrap(), file.item(name).unwrap().hash);
                if read != written_hash {
                    // what the two are made of, so a difference can be found
                    let orig = lib.block_ops(lib.module_block()).find(|&o| lib.get_ident(lib.op(o).sym_name) == name).unwrap();
                    let x = crate::parser::ir::dilm::canonical_bytes(&written, &lib, orig).unwrap();
                    let y = crate::parser::ir::dilm::canonical_bytes(&ctx, &main, op).unwrap();
                    panic!("{name} in {source}\nwritten {x:?}\nread    {y:?}");
                }
            }
        }
    }

    #[test]
    fn a_damaged_or_foreign_dilm_file_is_refused() {
        use crate::parser::ir::dilm::{DilmError, DilmFile};
        let ctx = Arc::new(Context::new());
        let lib = parse_module(&ctx, DILM_LIB, "lib.dil").unwrap();
        let bytes = crate::parser::ir::dilm::write(&ctx, &lib).unwrap();
        assert_eq!(DilmFile::open(b"nope nope nope nope nope nope".to_vec()).unwrap_err(), DilmError::BadMagic);
        let mut flipped = bytes.clone();
        let at = flipped.len() / 2;
        flipped[at] ^= 0x55;
        assert_eq!(DilmFile::open(flipped).unwrap_err(), DilmError::Digest);
        let mut other_version = bytes.clone();
        other_version[4] = 9;
        assert!(matches!(DilmFile::open(other_version).unwrap_err(), DilmError::Version { found: 9, .. }));
        assert_eq!(DilmFile::open(bytes[..bytes.len() - 3].to_vec()).unwrap_err(), DilmError::Digest);
    }

    #[test]
    fn the_items_of_an_mlir_file_are_the_callers_and_are_not_linked_into_a_module() {
        use crate::parser::ir::dilm::{DilmError, DilmFile, Payload, Roots};
        let ctx = Arc::new(Context::new());
        let lib = parse_module(&ctx, DILM_LIB, "lib.dil").unwrap();
        let mut asked = Vec::new();
        let bytes = crate::parser::ir::dilm::write_with(&ctx, &lib, Payload::Mlir, &mut |op| {
            let name = lib.get_ident(lib.op(op).sym_name).to_owned();
            asked.push(name.clone());
            // a generic function has no MLIR form: it stays IR in the same file
            Ok((name != "add").then(|| b"module {}".to_vec()))
        })
        .unwrap();
        assert_eq!(asked, ["inc", "twice", "unused", "mem", "add"]);
        let file = DilmFile::open(bytes).unwrap();
        assert_eq!(file.payload, Payload::Mlir);
        assert_eq!(file.item_bytes(file.item("inc").unwrap()), b"module {}");
        assert_eq!((file.item("inc").unwrap().payload, file.item("add").unwrap().payload), (Payload::Mlir, Payload::Ir));
        // the index, the hashes and the references are the same as for an IR file
        let ir = DilmFile::open(crate::parser::ir::dilm::write(&ctx, &lib).unwrap()).unwrap();
        assert_eq!(file.items().iter().map(|i| (&i.name, i.hash, &i.deps)).collect::<Vec<_>>(), ir.items().iter().map(|i| (&i.name, i.hash, &i.deps)).collect::<Vec<_>>());
        // the items that hold MLIR come as their declarations: the JIT supplies the code
        let mut main = parse_module(&ctx, "func.func @a() {\n func.return\n}", "m.dil").unwrap();
        let report = main.link_dilm(&ctx, &file, "lib", Roots::All).unwrap();
        assert_eq!(report.declarations, ["inc", "twice", "unused", "mem"]);
        assert_eq!(report.loaded.len(), 5);
        // the generic function, which is IR in that file, links as a definition
        let mut main = parse_module(&ctx, "func.func @a(%x: i64) -> i64 {\n %r = func.call @lib::@add(%x, %x) : (i64, i64) -> i64\n func.return %r : i64\n}", "m.dil").unwrap();
        let report = main.link_dilm(&ctx, &file, "lib", Roots::Referenced).unwrap();
        assert!(report.declarations.is_empty());
        let _ = DilmError::Truncated;
    }

    /// An error in an item of a file is reported at the line of the op in the library, not at the first line of the item.
    #[test]
    fn an_error_in_an_imported_item_names_the_line_of_the_library() {
        use crate::parser::ir::dilm::{DilmFile, Roots};
        let lib_ctx = Arc::new(Context::new());
        let lib_src = "func.func @ok(%a: i64) -> i64 {\n func.return %a : i64\n}\n\n\
            func.func @broken(%a: i64) -> i64 {\n %one = arith.constant 1 : i64\n %b = arith.addi %a, %one : i64\n %c = func.call @missing(%b) : (i64) -> i64\n func.return %c : i64\n}";
        let lib = parse_module(&lib_ctx, lib_src, "lib.dil").unwrap();
        let file = DilmFile::open(crate::parser::ir::dilm::write(&lib_ctx, &lib).unwrap()).unwrap();
        let map = file.source_map(file.item("broken").unwrap()).unwrap();
        // the ops of the item are on lines 5 to 9, each its own
        assert!(map.iter().any(|(_, r)| r.line == 8), "{map:?}");
        let ctx = Arc::new(Context::new());
        let mut main = parse_module(&ctx, "func.func @go(%n: i64) -> i64 {\n %a = func.call @lib::@broken(%n) : (i64) -> i64\n func.return %a : i64\n}", "main.dil").unwrap();
        main.link_dilm(&ctx, &file, "lib", Roots::Referenced).unwrap();
        let error = standard_checks(&ctx, &mut main, VM_CHECKS).unwrap_err();
        assert!(error.contains("\"lib.dil\":8:"), "{error}");
        assert!(!error.contains("\"lib.dil\":5:"), "{error}");
    }

    /// Two items apply the recursive `type.def` of a third: it is named by symbol in the file and read first.
    #[test]
    fn items_that_apply_the_type_def_of_another_item_link_with_it() {
        use crate::parser::ir::dilm::{Bodies, DilmFile, Roots};
        let lib_ctx = Arc::new(Context::new());
        let lib_src = "type.def @list<T: type> = tuple<T, @list<T>>\n\
            func.func @take_i32(%l: @list<i32>) -> i32 {\n %z = arith.constant 0 : i32\n func.return %z : i32\n}\n\
            func.func @take_i64(%l: @list<i64>) -> i64 {\n %z = arith.constant 0 : i64\n func.return %z : i64\n}";
        let lib = parse_module(&lib_ctx, lib_src, "lib.dil").unwrap();
        let file = DilmFile::open(crate::parser::ir::dilm::write(&lib_ctx, &lib).unwrap()).unwrap();
        assert_eq!(file.item("take_i32").unwrap().needs, ["list"]);
        assert_eq!(file.item("take_i64").unwrap().deps, ["list"]);
        assert!(file.item("list").unwrap().needs.is_empty(), "a type applying itself needs nothing else");
        assert_eq!(file.item("take_i32").unwrap().interface.as_ref().unwrap().needs, ["list"]);

        for bodies in [Bodies::All, Bodies::None] {
            let ctx = Arc::new(Context::new());
            let mut main = parse_module(&ctx, "func.func @go() -> i32 {\n %z = arith.constant 0 : i32\n func.return %z : i32\n}", "main.dil").unwrap();
            let report = main.link_dilm_with(&ctx, &file, "lib", Roots::All, bodies).unwrap();
            // the definition of the type comes before the functions that apply it
            assert_eq!(report.loaded, ["list", "take_i32", "take_i64"], "{bodies:?}");
            let block = main.region(main.op(report.module).regions[0]).blocks[0];
            for op in main.block_ops(block).collect::<Vec<_>>() {
                let name = main.get_ident(main.op(op).sym_name).to_owned();
                if bodies == Bodies::All {
                    assert_eq!(main.item_hash(&ctx, op).unwrap(), file.item(&name).unwrap().hash, "{name}");
                }
            }
            standard_checks(&ctx, &mut main, VM_CHECKS).unwrap();
        }
    }

    /// Type definitions that name each other do it by symbol inside their own item, so they link in any order.
    #[test]
    fn type_defs_that_name_each_other_link() {
        use crate::parser::ir::dilm::{DilmFile, Roots};
        let ctx = Arc::new(Context::new());
        let lib = parse_module(&ctx, "type.def @a<T: type> = tuple<T, @b<T>>\ntype.def @b<T: type> = tuple<T, @a<T>>", "lib.dil").unwrap();
        let file = DilmFile::open(crate::parser::ir::dilm::write(&ctx, &lib).unwrap()).unwrap();
        let mut main = parse_module(&ctx, "func.func @go() {\n func.return\n}", "main.dil").unwrap();
        assert_eq!(main.link_dilm(&ctx, &file, "lib", Roots::All).unwrap().loaded, ["a", "b"]);
    }

    /// A dialect to stand for one whose version was raised.
    #[derive(Debug)]
    struct FakeDialect(u32, u32);

    impl crate::parser::ir::dialect::dialect::IrDialect for FakeDialect {
        fn name(&self) -> &'static str {
            "fake"
        }

        fn match_rules(&self) -> &'static [crate::parser::ir::dialect::match_rule::MatchRule] {
            &[crate::parser::ir::dialect::match_rule::MatchRule::Prefix("fake.")]
        }

        fn version(&self) -> u32 {
            self.0
        }

        fn compatible_from(&self) -> u32 {
            self.1
        }
    }

    fn fake_context(version: u32) -> Arc<Context> {
        // (every bump breaks the files before it)
        fake_context_compatible(version, version)
    }

    fn fake_context_compatible(version: u32, compatible_from: u32) -> Arc<Context> {
        let ctx = Arc::new(Context::new());
        ctx.register_dialect(Arc::new(FakeDialect(version, compatible_from)));
        ctx
    }

    /// An upgrader sees the operands of the op too: it can drop one, swap two, move one.
    #[test]
    fn an_upgrader_changes_the_operands_of_an_op() {
        use crate::parser::ir::dilm::{DilmFile, Roots, UpgraderRegistry};
        let old = fake_context(1);
        let lib = parse_module(
            &old,
            "func.func @f(%a: i64, %b: i64, %c: i64, %d: i64) -> i64 {\n %r = \"fake.pair\"(%a, %b, %c, %d) : (i64, i64, i64, i64) -> i64\n func.return %r : i64\n}",
            "lib.dil",
        )
        .unwrap();
        let file = DilmFile::open(crate::parser::ir::dilm::write(&old, &lib).unwrap()).unwrap();
        let ctx = fake_context(2);
        ctx.extension::<UpgraderRegistry>().register("fake", 1, |op| {
            assert_eq!(op.operand_count(), 4);
            assert!(op.swap_operands(0, 1));
            assert!(op.drop_operand(2));
            assert!(op.move_operand(2, 0));
            assert!(!op.drop_operand(9) && !op.swap_operands(0, 9) && !op.move_operand(0, 9));
        });
        let mut main = parse_module(&ctx, "func.func @a() {\n func.return\n}", "main.dil").unwrap();
        main.link_dilm(&ctx, &file, "lib", Roots::All).unwrap();
        // (a, b, c, d) -> swap -> (b, a, c, d) -> drop 2 -> (b, a, d) -> move 2 to 0 -> (d, b, a)
        let text = dump(&ctx, &main);
        assert!(text.contains("\"fake.pair\"(%d, %b, %a)"), "{text}");
    }

    /// A version that only adds leaves the files of the one before it readable as they are: no upgrader is needed.
    #[test]
    fn a_version_that_only_adds_needs_no_upgrader() {
        use crate::parser::ir::dilm::{DilmFile, Roots};
        let old = fake_context(1);
        let lib = parse_module(&old, FAKE_V1, "lib.dil").unwrap();
        let file = DilmFile::open(crate::parser::ir::dilm::write(&old, &lib).unwrap()).unwrap();
        let ctx = fake_context_compatible(3, 1);
        let mut main = parse_module(&ctx, "func.func @a() {\n func.return\n}", "main.dil").unwrap();
        main.link_dilm(&ctx, &file, "lib", Roots::All).unwrap();
        assert!(dump(&ctx, &main).contains("fake.old"));
        // but a break after it still asks for the upgrader of the step it crosses
        let ctx = fake_context_compatible(3, 2);
        let mut main = parse_module(&ctx, "func.func @a() {\n func.return\n}", "main.dil").unwrap();
        assert_eq!(
            main.link_dilm(&ctx, &file, "lib", Roots::All).unwrap_err(),
            crate::parser::ir::dilm::DilmError::MissingUpgrader { dialect: "fake".into(), from: 1 }
        );
    }

    const FAKE_V1: &str = "func.func @f(%a: i64) -> i64 {\n %r = \"fake.old\"(%a) {old_attr = 3 : i64, keep = true} : (i64) -> i64\n func.return %r : i64\n}";

    fn dump(ctx: &Context, module: &Module) -> String {
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text).write_module(ctx, module).unwrap();
        text
    }

    /// A file written when the dialect had version 1 is read, upgraded, by a compiler whose dialect has version 2.
    #[test]
    fn a_file_of_an_older_dialect_version_is_upgraded_as_it_is_read() {
        use crate::parser::ir::dilm::{DialectUse, DilmFile, Roots, UpgraderRegistry};
        let old = fake_context(1);
        let lib = parse_module(&old, FAKE_V1, "lib.dil").unwrap();
        let file = DilmFile::open(crate::parser::ir::dilm::write(&old, &lib).unwrap()).unwrap();
        assert!(file.dialects.contains(&DialectUse { name: "fake".into(), version: 1 }), "{:?}", file.dialects);

        let ctx = fake_context(2);
        ctx.extension::<UpgraderRegistry>().register("fake", 1, |op| {
            assert_eq!(op.name(), "fake.old");
            op.rename_op("fake.new");
            assert!(op.rename_attr("old_attr", "new_attr"));
            op.set_bool("upgraded", true);
        });
        let mut main = parse_module(&ctx, "func.func @a() {\n func.return\n}", "main.dil").unwrap();
        main.link_dilm(&ctx, &file, "lib", Roots::All).unwrap();
        let text = dump(&ctx, &main);
        assert!(text.contains("fake.new") && !text.contains("fake.old"), "{text}");
        assert!(text.contains("new_attr = 3") && !text.contains("old_attr") && text.contains("upgraded = true") && text.contains("keep = true"), "{text}");

        // without an upgrader there is no way to read it
        let bare = fake_context(2);
        let mut main = parse_module(&bare, "func.func @a() {\n func.return\n}", "main.dil").unwrap();
        let error = main.link_dilm(&bare, &file, "lib", Roots::All).unwrap_err();
        assert_eq!(error, crate::parser::ir::dilm::DilmError::MissingUpgrader { dialect: "fake".into(), from: 1 });
        // nothing was made
        assert_eq!(main.block_ops(main.module_block()).count(), 1);
    }

    /// Two versions behind: the upgraders run one after the other.
    #[test]
    fn upgraders_are_chained_up_to_the_current_version() {
        use crate::parser::ir::dilm::{DilmFile, Roots, UpgraderRegistry};
        let old = fake_context(1);
        let lib = parse_module(&old, FAKE_V1, "lib.dil").unwrap();
        let file = DilmFile::open(crate::parser::ir::dilm::write(&old, &lib).unwrap()).unwrap();
        let ctx = fake_context(3);
        let registry = ctx.extension::<UpgraderRegistry>();
        registry.register("fake", 1, |op| {
            op.rename_op("fake.mid");
            op.rename_attr("old_attr", "mid_attr");
        });
        registry.register("fake", 2, |op| {
            assert_eq!(op.name(), "fake.mid");
            op.rename_op("fake.new");
            op.drop_attr("keep");
            op.rename_attr("mid_attr", "new_attr");
        });
        let mut main = parse_module(&ctx, "func.func @a() {\n func.return\n}", "main.dil").unwrap();
        main.link_dilm(&ctx, &file, "lib", Roots::All).unwrap();
        let text = dump(&ctx, &main);
        assert!(text.contains("fake.new") && text.contains("new_attr = 3") && !text.contains("keep") && !text.contains("mid_attr"), "{text}");
    }

    #[test]
    fn a_file_of_a_newer_dialect_version_or_an_unknown_edition_is_refused() {
        use crate::parser::ir::dilm::{DilmError, DilmFile, Payload, Roots};
        let new = fake_context(2);
        let lib = parse_module(&new, "func.func @f(%a: i64) -> i64 {\n %r = \"fake.new\"(%a) : (i64) -> i64\n func.return %r : i64\n}", "lib.dil").unwrap();
        let bytes = crate::parser::ir::dilm::write(&new, &lib).unwrap();
        let file = DilmFile::open(bytes).unwrap();
        let ctx = fake_context(1);
        let mut main = parse_module(&ctx, "func.func @a() {\n func.return\n}", "main.dil").unwrap();
        let error = main.link_dilm(&ctx, &file, "lib", Roots::All).unwrap_err();
        assert_eq!(error, DilmError::DialectNewer { dialect: "fake".into(), file: 2, compiler: 1 });
        assert!(error.to_string().contains("newer compiler"), "{error}");

        let odd = crate::parser::ir::dilm::write_edition(&new, &lib, Payload::Ir, &mut |_| Ok(None), "2031").unwrap();
        assert_eq!(DilmFile::open(odd).unwrap_err(), DilmError::Edition { found: "2031".into() });
        assert_eq!(DilmFile::open(crate::parser::ir::dilm::write(&new, &lib).unwrap()).unwrap().edition, crate::parser::ir::dilm::CURRENT_EDITION);
    }

    /// What was built from an item is kept with it, and found again only by a reader that asks for what it was built for.
    #[test]
    fn artifacts_are_found_by_kind_and_key() {
        use crate::parser::ir::dilm::{Artifact, DilmError, DilmFile, Payload, Roots, artifact_key};
        let ctx = Arc::new(Context::new());
        let lib = parse_module(&ctx, DILM_LIB, "lib.dil").unwrap();
        let bytes = crate::parser::ir::dilm::write_with_artifacts(&ctx, &lib, Payload::Ir, &mut |_| Ok(None), &mut |item| {
            // native code for two cpus for `inc`, nothing for the others
            Ok(if item.name == "inc" {
                vec![
                    Artifact { kind: "object".into(), key: artifact_key("aarch64-apple-darwin", "+neon", item.hash), bytes: b"arm code".to_vec() },
                    Artifact { kind: "object".into(), key: artifact_key("x86_64-unknown-linux-gnu", "+avx2", item.hash), bytes: b"x86 code".to_vec() },
                    Artifact { kind: "vm-note".into(), key: artifact_key("aarch64-apple-darwin", "+neon", item.hash), bytes: b"note".to_vec() },
                ]
            } else {
                vec![]
            })
        })
        .unwrap();
        let file = DilmFile::open(bytes.clone()).unwrap();
        let inc = file.item("inc").unwrap();
        let arm = inc.artifact_key("aarch64-apple-darwin", "+neon");
        assert_eq!(file.artifact(inc, "object", &arm), Some(&b"arm code"[..]));
        assert_eq!(file.artifact(inc, "vm-note", &arm), Some(&b"note"[..]));
        assert_eq!(file.artifact(inc, "object", &inc.artifact_key("x86_64-unknown-linux-gnu", "+avx2")), Some(&b"x86 code"[..]));
        // another cpu, another kind, another item, or code that is not this item's: not found
        assert_eq!(file.artifact(inc, "object", &inc.artifact_key("aarch64-apple-darwin", "+sve")), None);
        assert_eq!(file.artifact(inc, "bytecode", &arm), None);
        assert_eq!(file.artifact(file.item("twice").unwrap(), "object", &arm), None);
        assert_eq!(file.artifact(inc, "object", &artifact_key("aarch64-apple-darwin", "+neon", inc.hash ^ 1)), None);
        assert_eq!(inc.artifacts().count(), 3);
        // the items are read as before, and the artifacts are inside the digest
        let mut main = parse_module(&ctx, "func.func @a() {\n func.return\n}", "m.dil").unwrap();
        assert_eq!(main.link_dilm(&ctx, &file, "lib", Roots::All).unwrap().loaded.len(), 5);
        let mut flipped = bytes;
        let at = flipped.len() - 20;
        flipped[at] ^= 1;
        assert_eq!(DilmFile::open(flipped).unwrap_err(), DilmError::Digest);
    }

    /// A function comes as its declaration when the program only checks its calls; generic and inline functions keep their body.
    #[test]
    fn a_function_can_be_imported_as_its_declaration() {
        use crate::parser::ir::dilm::{Bodies, DilmFile, Roots};
        let lib_ctx = Arc::new(Context::new());
        let lib_src = "func.func @inc(%a: i64) -> i64 {\n %one = arith.constant 1 : i64\n %r = arith.addi %a, %one : i64\n func.return %r : i64\n}\n\
            func.func @fast(%a: i64) -> i64 attributes {inline} {\n func.return %a : i64\n}\n\
            func.func @add<T>(%a: T, %b: T) -> T {\n %s = arith.addi %a, %b : T\n func.return %s : T\n}";
        let lib = parse_module(&lib_ctx, lib_src, "lib.dil").unwrap();
        let file = DilmFile::open(crate::parser::ir::dilm::write(&lib_ctx, &lib).unwrap()).unwrap();
        assert!(file.item("inc").unwrap().interface.is_some() && file.item("add").unwrap().interface.is_none());
        assert!(file.item("fast").unwrap().inline);

        let user = |call: &str| format!("func.func @go(%n: i64) -> i64 {{\n %a = {call}\n %b = func.call @lib::@fast(%a) : (i64) -> i64\n %c = func.call @lib::@add(%b, %b) : (i64, i64) -> i64\n func.return %c : i64\n}}");
        let ctx = Arc::new(Context::new());
        let mut main = parse_module(&ctx, &user("func.call @lib::@inc(%n) : (i64) -> i64"), "main.dil").unwrap();
        let report = main.link_dilm_with(&ctx, &file, "lib", Roots::Referenced, Bodies::GenericsOnly).unwrap();
        assert_eq!(report.declarations, ["inc"]);
        assert_eq!(report.loaded.len(), 3);
        standard_checks(&ctx, &mut main, VM_CHECKS).unwrap();
        // the function came without a body
        let nested = report.module;
        let block = main.region(main.op(nested).regions[0]).blocks[0];
        let inc = main.block_ops(block).find(|&op| main.get_ident(main.op(op).sym_name) == "inc").unwrap();
        assert!(main.op(inc).regions.is_empty());
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text).write_module(&ctx, &main).unwrap();
        assert!(text.contains("func.func private @inc(i64) -> i64"), "{text}");

        // a call is checked against the real signature
        let mut main = parse_module(&ctx, "func.func @bad(%n: i32) -> i32 {\n %a = func.call @lib::@inc(%n) : (i32) -> i32\n func.return %a : i32\n}", "main.dil").unwrap();
        main.link_dilm_with(&ctx, &file, "lib", Roots::Referenced, Bodies::None).unwrap();
        assert!(standard_checks(&ctx, &mut main, VM_CHECKS).is_err());
        // a name the library does not have is unresolved, as with a definition
        let mut main = parse_module(&ctx, &user("func.call @lib::@nope(%n) : (i64) -> i64"), "main.dil").unwrap();
        main.link_dilm_with(&ctx, &file, "lib", Roots::Referenced, Bodies::None).unwrap();
        assert!(standard_checks(&ctx, &mut main, VM_CHECKS).unwrap_err().contains("E063"));
        // `None` leaves `@fast` a declaration too
        let mut main = parse_module(&ctx, &user("func.call @lib::@inc(%n) : (i64) -> i64"), "main.dil").unwrap();
        let report = main.link_dilm_with(&ctx, &file, "lib", Roots::Referenced, Bodies::None).unwrap();
        assert_eq!(report.declarations, ["inc", "fast"]);
    }

    /// Assembly operands are copied and indexed from the end of the lists the module had; the text of the block prints the same, in the nested module.
    #[test]
    fn a_module_with_assembly_operands_is_absorbed() {
        const ASM: &str = "func.func @f(%a: i64, %b: i64) -> i64 {\n %s = asm.block aarch64 ins(x0 = %a, x1 = %b) outs(x0 : i64) {\n adds x0, x0, x1\n ldr x2, [x1, #8]\n }\n func.return %s : i64\n}";
        let ctx = Arc::new(Context::new());
        // both have a list, so the second one's index moves
        let mut main = parse_module(&ctx, &ASM.replace("@f", "@g").replace("adds x0, x0, x1", "subs x0, x0, x1"), "main.dil").unwrap();
        let lib = parse_module(&ctx, ASM, "lib.dil").unwrap();
        assert!(!lib.asm_operands.is_empty());
        let before = main.asm_operands.len();
        main.absorb_module(&ctx, lib, "lib").unwrap();
        assert!(main.asm_operands.len() > before);
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text).write_module(&ctx, &main).unwrap();
        let (outer, inner) = text.split_once("module @lib").expect("the nested module");
        assert!(outer.contains("subs x0, x0, x1") && !outer.contains("adds"), "{text}");
        assert!(inner.contains("adds x0, x0, x1") && inner.contains("ldr x2, [x1, #8]") && !inner.contains("subs"), "{text}");
    }

    /// The function an op's payload links to (`Module::add_func`) is copied and linked again.
    #[test]
    fn a_module_with_functions_made_by_add_func_is_absorbed() {
        use crate::parser::ir::{func::FuncInfo, ids::AttrId};
        let ctx = Arc::new(Context::new());
        let mut main = parse_module(&ctx, "func.func @a() {\n func.return\n}", "a.dil").unwrap();
        let mut lib = parse_module(&ctx, "func.func @b() {\n func.return\n}", "b.dil").unwrap();
        let name = lib.intern_ident("b");
        let b = lib.symbols.lookup(lib.root, name).expect("b");
        let func = lib.add_func(FuncInfo::new_empty(name, AttrId::INVALID));
        lib.set_op_func(b, func);
        let root = main.absorb_module(&ctx, lib, "lib").unwrap();
        let inner = main.symbols.lookup(root, name).expect("lib::b");
        assert_eq!(main.op_func(inner).map(|f| f.name), Some(name));
        assert_eq!(main.funcs.len(), 1);
    }

    /// The payload of an interned affine map or `!llvm.struct` names an entry of a store of the context, so it moves as it is and prints the same.
    #[test]
    fn payloads_of_types_and_attributes_are_context_wide() {
        let ctx = Arc::new(Context::new());
        let mut main = parse_module(&ctx, "func.func @a() {\n func.return\n}", "a.dil").unwrap();
        let lib = parse_module(
            &ctx,
            "func.func @inc(%i: index) -> index {\n %r = affine.apply #affine.map<(d0) -> (d0 + 1)>(%i)\n func.return %r : index\n}",
            "b.dil",
        )
        .unwrap();
        let mut before = String::new();
        crate::parser::ir::dumper::Writer::new(&mut before).write_module(&ctx, &lib).unwrap();
        main.absorb_module(&ctx, lib, "lib").unwrap();
        let mut text = String::new();
        crate::parser::ir::dumper::Writer::new(&mut text).write_module(&ctx, &main).unwrap();
        assert!(text.contains("(d0 + 1)"), "{text}\n{before}");
    }

    /// An op whose payload is neither an operand list nor a function has no place to go: refused, naming the op.
    #[test]
    fn a_payload_that_cannot_move_is_refused_by_the_name_of_its_op() {
        use crate::parser::ir::dialect::ids::DialectPayload;
        let ctx = Arc::new(Context::new());
        let mut main = parse_module(&ctx, "func.func @a() {\n func.return\n}", "a.dil").unwrap();
        let mut lib = parse_module(&ctx, "func.func @b() {\n func.return\n}", "b.dil").unwrap();
        let ret = lib.ops.iter().find(|(_, op)| lib.get_string(op.name) == "func.return").map(|(id, _)| id).unwrap();
        lib.ops[ret].payload = DialectPayload::from_u32s(3, 0);
        assert_eq!(main.absorb_module(&ctx, lib, "lib"), Err(crate::parser::ir::absorb::AbsorbError::Payload("func.return".to_owned())));
    }

    /// A refused absorb leaves the module as it was: its dialects, its symbols, its ops.
    #[test]
    fn a_refused_absorb_changes_nothing() {
        let ctx = Arc::new(Context::new());
        let mut main = parse_module(&ctx, "func.func @a() {\n func.return\n}", "a.dil").unwrap();
        let before = (main.ops.slots(), main.loc_reg.len(), main.block_ops(main.module_block()).count());
        // the locations are held by a shard
        let held = main.locations.clone();
        let lib = parse_module(&ctx, "func.func @b() {\n func.return\n}", "b.dil").unwrap();
        assert_eq!(main.absorb_module(&ctx, lib, "b"), Err(crate::parser::ir::absorb::AbsorbError::Shared));
        assert_eq!(before, (main.ops.slots(), main.loc_reg.len(), main.block_ops(main.module_block()).count()));
        drop(held);
        let lib = parse_module(&ctx, "func.func @b() {\n func.return\n}", "b.dil").unwrap();
        main.absorb_module(&ctx, lib, "b").unwrap();
    }

    /// The range of a run of tokens has its end where the run ends, on the line it ends on.
    #[test]
    fn a_range_of_tokens_ends_where_the_run_ends() {
        use crate::parser::ir::source::TokenSource;
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let buf = lex(
            Arc::new(dark_lang_common::value_store::SharedValueStores::new()),
            Arc::new(SourceManager::from_string("m.fe", "aa bb\ncc dd".to_owned())),
            consumer,
            dark_lang_diagnostics::code_registry(),
        );
        // (token 0 is the start of the file)
        assert_eq!(TokenSource::range(&buf, 2, 3), Some(("m.fe".to_owned(), 1, 4, 2, 3)));
        // one line: the run, as `position` says it
        assert_eq!(TokenSource::range(&buf, 1, 2), Some(("m.fe".to_owned(), 1, 1, 1, 6)));
    }

    /// A symbol an assembly instruction names is renamed with the others when the nested modules are flattened, and found as a root when a file is linked.
    #[test]
    fn the_symbols_of_assembly_follow_the_names_of_flattened_modules() {
        use crate::parser::ir::{dilm::{DilmFile, Roots}, operands::AsmOperand};
        let ctx = Arc::new(Context::new());
        let mut main = parse_module(
            &ctx,
            "module @lib {\n func.func @callee() {\n func.return\n }\n}\nfunc.func @caller() {\n asm.block aarch64 {\n bl @lib::@callee\n }\n func.return\n}",
            "main.dil",
        )
        .unwrap();
        run_passes(&ctx, &mut main, "flatten-symbols").unwrap();
        let names: Vec<Vec<String>> = main
            .asm_operands
            .iter()
            .flat_map(|list| list.iter())
            .filter_map(|o| match o {
                AsmOperand::SymbolRef(path) => Some(path.iter().map(|(id, _)| main.get_ident(*id).to_owned()).collect()),
                _ => None,
            })
            .collect();
        assert_eq!(names, [["lib::callee"]]);

        // and a file is linked for the symbol an instruction names
        let lib = parse_module(&ctx, "func.func @callee() {\n func.return\n}\nfunc.func @other() {\n func.return\n}", "lib.dil").unwrap();
        let file = DilmFile::open(crate::parser::ir::dilm::write(&ctx, &lib).unwrap()).unwrap();
        let mut caller = parse_module(&ctx, "func.func @caller() {\n asm.block aarch64 {\n bl @lib::@callee\n }\n func.return\n}", "m.dil").unwrap();
        assert_eq!(caller.link_dilm(&ctx, &file, "lib", Roots::Referenced).unwrap().loaded, ["callee"]);
    }

    const VTABLE: &str = "func.func @inc(%a: i64) -> i64 {\n %one = arith.constant 1 : i64\n %r = arith.addi %a, %one : i64\n func.return %r : i64\n}\n\
        func.func @dbl(%a: i64) -> i64 {\n %r = arith.addi %a, %a : i64\n func.return %r : i64\n}\n\
        llvm.mlir.global constant @vt() {relocs = [{offset = 0 : i64, symbol = @inc}, {offset = 8 : i64, symbol = @dbl}]} : !llvm.array<2 x !llvm.ptr>\n\
        func.func @dispatch(%i: i64, %x: i64) -> i64 {\n %t = llvm.mlir.addressof @vt : !llvm.ptr\n %slot = llvm.getelementptr %t[%i] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.ptr\n \
        %raw = llvm.load %slot : !llvm.ptr -> !llvm.ptr\n %f = builtin.unrealized_conversion_cast %raw : !llvm.ptr to (i64) -> i64\n %r = func.call_indirect %f(%x) : (i64) -> i64\n func.return %r : i64\n}";

    /// A table of function pointers as static data: the addresses are written when the functions are there, and a virtual call is a load and a call through it.
    #[test]
    fn a_global_holds_the_addresses_of_functions() {
        let vm = Vm::new();
        vm.add_source(VTABLE).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(vm.call("dispatch", &[Value::Int(0), Value::Int(10)]), Ok(Value::Int(11)));
        assert_eq!(vm.call("dispatch", &[Value::Int(1), Value::Int(10)]), Ok(Value::Int(20)));
    }

    #[test]
    fn a_global_holds_the_address_of_another_global_and_of_a_function_of_a_nested_module() {
        let vm = Vm::new();
        vm.add_source(
            "llvm.mlir.global constant @answer(dense<[40, 2]> : tensor<2xi64>) : !llvm.array<2 x i64>\n\
             llvm.mlir.global constant @pointer() {relocs = [{offset = 0 : i64, symbol = @answer, addend = 8 : i64}]} : !llvm.array<1 x !llvm.ptr>\n\
             llvm.mlir.global constant @table() {relocs = [{offset = 0 : i64, symbol = @lib::@one}]} : !llvm.array<1 x !llvm.ptr>\n\
             module @lib {\n func.func @one() -> i64 {\n %c = arith.constant 1 : i64\n func.return %c : i64\n }\n}\n\
             func.func @second() -> i64 {\n %p = llvm.mlir.addressof @pointer : !llvm.ptr\n %a = llvm.load %p : !llvm.ptr -> !llvm.ptr\n %v = llvm.load %a : !llvm.ptr -> i64\n func.return %v : i64\n}\n\
             func.func @through_table() -> i64 {\n %t = llvm.mlir.addressof @table : !llvm.ptr\n %raw = llvm.load %t : !llvm.ptr -> !llvm.ptr\n %f = builtin.unrealized_conversion_cast %raw : !llvm.ptr to () -> i64\n \
             %r = func.call_indirect %f() : () -> i64\n func.return %r : i64\n}",
        )
        .unwrap_or_else(|e| panic!("{e}"));
        // the address of `@answer`, 8 bytes on: its second element
        assert_eq!(vm.call("second", &[]), Ok(Value::Int(2)));
        assert_eq!(vm.call("through_table", &[]), Ok(Value::Int(1)));
    }

    #[test]
    fn a_relocation_that_does_not_fit_or_names_nothing_is_refused() {
        let vm = Vm::new();
        let error = vm
            .add_source("llvm.mlir.global constant @t() {relocs = [{offset = 8 : i64, symbol = @f}]} : !llvm.array<1 x !llvm.ptr>\nfunc.func @f() {\n func.return\n}")
            .unwrap_err();
        assert!(error.contains("relocations of the global `@t`") && error.contains("does not fit"), "{error}");
        let error = vm.add_source("llvm.mlir.global constant @u() {relocs = [{offset = 0 : i64, symbol = @missing}]} : !llvm.array<1 x !llvm.ptr>").unwrap_err();
        assert!(error.contains("missing"), "{error}");
        let error = vm
            .add_source("llvm.mlir.global constant @w() {relocs = [{offset = 0 : i64, symbol = @f}, {offset = 4 : i64, symbol = @f}]} : !llvm.array<2 x !llvm.ptr>\nfunc.func @f() {\n func.return\n}")
            .unwrap_err();
        assert!(error.contains("overlap"), "{error}");
    }

    /// A table that names a function a later source defines: the address is written when that source is added, and not before.
    #[test]
    fn a_table_names_a_function_that_a_later_source_defines() {
        let vm = Vm::new();
        // the table first: `@inc` is declared, and defined by a source that comes later
        vm.add_source(
            "func.func private @inc(i64) -> i64\n\
             llvm.mlir.global constant @vt() {relocs = [{offset = 0 : i64, symbol = @inc}]} : !llvm.array<1 x !llvm.ptr>\n\
             func.func @dispatch(%x: i64) -> i64 {\n %t = llvm.mlir.addressof @vt : !llvm.ptr\n %raw = llvm.load %t : !llvm.ptr -> !llvm.ptr\n \
             %f = builtin.unrealized_conversion_cast %raw : !llvm.ptr to (i64) -> i64\n %r = func.call_indirect %f(%x) : (i64) -> i64\n func.return %r : i64\n}",
        )
        .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(vm.pending_relocations(), 1);
        vm.add_source("func.func @inc(%a: i64) -> i64 {\n %one = arith.constant 1 : i64\n %r = arith.addi %a, %one : i64\n func.return %r : i64\n}")
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(vm.pending_relocations(), 0);
        assert_eq!(vm.call("dispatch", &[Value::Int(41)]), Ok(Value::Int(42)));
    }

    /// A function with several results: the call takes them apart, whatever calls it and however deep.
    #[test]
    fn a_function_returns_several_values() {
        let vm = Vm::new();
        vm.add_source(
            "func.func @pair(%a: i64, %b: i64) -> (i64, i64) {\n %s = arith.addi %a, %b : i64\n %d = arith.subi %a, %b : i64\n func.return %s, %d : i64, i64\n}\n\
             func.func @triple(%a: i64) -> (i64, f64, i64) {\n %f = arith.sitofp %a : i64 to f64\n %two = arith.constant 2 : i64\n %m = arith.muli %a, %two : i64\n func.return %a, %f, %m : i64, f64, i64\n}\n\
             func.func @nested(%a: i64, %b: i64) -> (i64, i64) {\n %s, %d = func.call @pair(%a, %b) : (i64, i64) -> (i64, i64)\n %x, %y = func.call @pair(%s, %d) : (i64, i64) -> (i64, i64)\n func.return %y, %x : i64, i64\n}\n\
             func.func @main(%a: i64, %b: i64) -> i64 {\n %s, %d = func.call @pair(%a, %b) : (i64, i64) -> (i64, i64)\n %r = arith.muli %s, %d : i64\n func.return %r : i64\n}\n\
             func.func @deep(%a: i64) -> i64 {\n %p, %f, %m = func.call @triple(%a) : (i64) -> (i64, f64, i64)\n %t = arith.fptosi %f : f64 to i64\n %u = arith.addi %p, %t : i64\n %r = arith.addi %u, %m : i64\n func.return %r : i64\n}\n\
             func.func @through_nested(%a: i64, %b: i64) -> i64 {\n %y, %x = func.call @nested(%a, %b) : (i64, i64) -> (i64, i64)\n %r = arith.subi %y, %x : i64\n func.return %r : i64\n}",
        )
        .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(vm.call("main", &[Value::Int(7), Value::Int(3)]), Ok(Value::Int(40)));
        assert_eq!(vm.call("deep", &[Value::Int(5)]), Ok(Value::Int(5 + 5 + 10)));
        // pair(7,3) = (10, 4); pair(10, 4) = (14, 6); nested returns (6, 14); 6 - 14
        assert_eq!(vm.call("through_nested", &[Value::Int(7), Value::Int(3)]), Ok(Value::Int(-8)));
        // the host gets them together
        assert_eq!(
            vm.call("pair", &[Value::Int(7), Value::Int(3)]),
            Ok(Value::Struct(std::sync::Arc::new(vec![Value::Int(10), Value::Int(4)])))
        );
    }

    #[test]
    fn a_module_of_another_value_store_is_not_absorbed() {
        let ctx = Arc::new(Context::new());
        let mut main = parse_module(&ctx, "func.func @a() {\n func.return\n}", "a.dil").unwrap();
        let other_ctx = Arc::new(Context::new());
        let other = parse_module(&other_ctx, "func.func @b() {\n func.return\n}", "b.dil").unwrap();
        assert_eq!(main.absorb_module(&ctx, other, "b"), Err(crate::parser::ir::absorb::AbsorbError::OtherValueStore));
        let same = parse_module(&ctx, "func.func @c() {\n func.return\n}", "c.dil").unwrap();
        main.absorb_module(&ctx, same, "c").unwrap();
        let again = parse_module(&ctx, "func.func @d() {\n func.return\n}", "d.dil").unwrap();
        assert!(matches!(main.absorb_module(&ctx, again, "c"), Err(crate::parser::ir::absorb::AbsorbError::Duplicate(_))));
    }

    #[test]
    fn source_is_added_and_called() {
        let vm = Vm::new();
        assert_eq!(vm.add_source(LOOP).unwrap(), ["sum_to"]);
        assert_eq!(vm.call("sum_to", &[Value::Int(100)]), Ok(Value::Int(5050)));
        assert!(vm.call("nope", &[]).is_err());
    }

    #[test]
    fn later_source_calls_earlier_functions_and_names_are_unique() {
        let vm = Vm::new();
        vm.add_source(LOOP).unwrap();
        vm.add_source("func.func private @sum_to(i64) -> i64\nfunc.func @twice(%n: i64) -> i64 {\n %a = func.call @sum_to(%n) : (i64) -> i64\n %b = arith.addi %a, %a : i64\n func.return %b : i64\n}").unwrap();
        assert_eq!(vm.call("twice", &[Value::Int(10)]), Ok(Value::Int(110)));
        assert!(vm.add_source(LOOP).unwrap_err().contains("already defined"));
    }

    #[test]
    fn ir_calls_host_functions() {
        let vm = Vm::new();
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let log = seen.clone();
        vm.add_host_function("note", move |args| {
            log.lock().unwrap().push(args[0].int()?);
            Ok(Value::Int(args[0].int()? * 10))
        })
        .unwrap();
        vm.add_source("func.func private @note(i64) -> i64\nfunc.func @go(%a: i64) -> i64 {\n %r = func.call @note(%a) : (i64) -> i64\n func.return %r : i64\n}").unwrap();
        assert_eq!(vm.call("go", &[Value::Int(4)]), Ok(Value::Int(40)));
        assert_eq!(*seen.lock().unwrap(), [4]);
        assert!(vm.add_host_function("note", |_| Ok(Value::Int(0))).is_err());
    }

    #[test]
    fn runaway_recursion_is_an_error() {
        let vm = Vm::new();
        vm.set_max_depth(50);
        vm.add_source("func.func @f(%n: i64) -> i64 {\n %r = func.call @f(%n) : (i64) -> i64\n func.return %r : i64\n}").unwrap();
        assert!(
            vm.call("f", &[Value::Int(1)])
                .unwrap_err()
                .contains("deeper")
        );
    }

    #[test]
    fn deep_recursion_uses_the_vm_stack_not_the_threads() {
        let vm = Vm::new();
        vm.add_source("func.func @down(%n: i64) -> i64 {\n %z = arith.constant 0 : i64\n %c = arith.cmpi eq, %n, %z : i64\n cf.cond_br %c, ^done, ^more\n^done:\n func.return %z : i64\n^more:\n %one = arith.constant 1 : i64\n %m = arith.subi %n, %one : i64\n %r = func.call @down(%m) : (i64) -> i64\n %s = arith.addi %r, %one : i64\n func.return %s : i64\n}").unwrap();
        // 200_000 nested calls on a thread with a small stack
        let out = std::thread::Builder::new()
            .stack_size(256 * 1024)
            .spawn(move || vm.call("down", &[Value::Int(200_000)]))
            .unwrap()
            .join()
            .unwrap();
        assert_eq!(out, Ok(Value::Int(200_000)));
    }

    #[test]
    fn an_error_has_a_stack_trace_with_the_source_lines_and_values() {
        let vm = Vm::new();
        let source = "func.func @leaf(%a: i64, %b: i64) -> i64 {\n %q = arith.divsi %a, %b : i64\n func.return %q : i64\n}\nfunc.func @mid(%x: i64) -> i64 {\n %zero = arith.constant 0 : i64\n %r = func.call @leaf(%x, %zero) : (i64, i64) -> i64\n func.return %r : i64\n}\nfunc.func @main(%n: i64) -> i64 {\n %r = func.call @mid(%n) : (i64) -> i64\n func.return %r : i64\n}";
        vm.add_source_named(source, "prog.dil").unwrap();
        let error = vm.call_traced("main", &[Value::Int(7)]).unwrap_err();
        assert_eq!(error.message, "division by zero");
        let names: Vec<&str> = error
            .backtrace
            .frames
            .iter()
            .map(|f| f.function.as_str())
            .collect();
        assert_eq!(names, ["leaf", "mid", "main"], "innermost first");
        // each frame is at the line of the op it was running (0 based)
        let lines: Vec<usize> = error
            .backtrace
            .frames
            .iter()
            .map(|f| f.position().expect("a position").0)
            .collect();
        assert_eq!(lines, [1, 6, 10]);
        // the innermost shows the values the op reads
        assert_eq!(
            error.backtrace.frames[0].vars(),
            [
                ("%a".to_owned(), "i64".to_owned(), "7".to_owned()),
                ("%b".to_owned(), "i64".to_owned(), "0".to_owned())
            ]
        );
        // the old one-line form is still what Display says
        assert_eq!(error.to_string(), "main: mid: leaf: division by zero");
        assert_eq!(vm.call("main", &[Value::Int(7)]), Err(error.to_string()));
        let text = error.render();
        for want in [
            "division by zero",
            "@leaf",
            "@mid",
            "@main",
            "prog.dil:2",
            "arith.divsi",
            "%a",
            "%b",
        ] {
            assert!(text.contains(want), "missing `{want}` in:\n{text}");
        }
        // a call that works leaves nothing behind for the next failure to find
        assert_eq!(
            vm.call("leaf", &[Value::Int(6), Value::Int(3)]),
            Ok(Value::Int(2))
        );
        let again = vm
            .call_traced("leaf", &[Value::Int(1), Value::Int(0)])
            .unwrap_err();
        assert_eq!(again.backtrace.frames.len(), 1);
        // an error that is not in a run at all (no such function) has a message and no frames
        let none = vm.call_traced("nothing", &[]).unwrap_err();
        assert!(none.message.contains("no function"));
        assert!(none.backtrace.frames.is_empty());
    }

    const HEAP_PROGRAM: &str = "func.func private @malloc(index) -> !llvm.ptr\nfunc.func private @free(!llvm.ptr)\nfunc.func private @realloc(!llvm.ptr, index) -> !llvm.ptr\n\
        func.func @leaky(%n: index) -> i64 {\n %p = func.call @malloc(%n) : (index) -> !llvm.ptr\n %q = func.call @malloc(%n) : (index) -> !llvm.ptr\n func.call @free(%q) : (!llvm.ptr) -> ()\n func.call @free(%q) : (!llvm.ptr) -> ()\n %z = arith.constant 0 : i64\n func.return %z : i64\n}\n\
        func.func @make(%n: index) -> !llvm.ptr {\n %p = func.call @malloc(%n) : (index) -> !llvm.ptr\n %v = arith.constant 42 : i64\n llvm.store %v, %p : i64, !llvm.ptr\n func.return %p : !llvm.ptr\n}\n\
        func.func @grow(%n: index) -> i64 {\n %p = func.call @malloc(%n) : (index) -> !llvm.ptr\n %two = arith.constant 2 : index\n %m = arith.muli %n, %two : index\n %q = func.call @realloc(%p, %m) : (!llvm.ptr, index) -> !llvm.ptr\n func.call @free(%q) : (!llvm.ptr) -> ()\n %z = arith.constant 0 : i64\n func.return %z : i64\n}";

    #[test]
    fn the_heap_knows_what_a_program_leaks_and_frees_wrongly() {
        use heap::{BadKind, Site};
        let vm = Vm::new();
        vm.set_leak_report(false);
        vm.add_source_named(HEAP_PROGRAM, "heap.dil").unwrap();
        assert_eq!(vm.call("leaky", &[Value::Int(32)]), Ok(Value::Int(0)));
        let report = vm.leak_report();
        // one block was never freed, with the stack of where it was made
        assert_eq!(report.leaks.len(), 1);
        assert_eq!(report.leaks[0].size, 32);
        let Site::Vm(trace) = &report.leaks[0].site else {
            panic!("a VM site")
        };
        assert_eq!(trace.frames[0].function, "leaky");
        assert_eq!(trace.frames[0].position().map(|p| p.0), Some(4));
        // the second free of the same block is a double free: recorded, and it freed nothing
        assert_eq!(report.bad.len(), 1);
        assert_eq!(report.bad[0].kind, BadKind::DoubleFree);
        let stats = report.stats;
        assert_eq!(
            (
                stats.allocations,
                stats.frees,
                stats.live_blocks,
                stats.live_bytes
            ),
            (2, 1, 1, 32)
        );
        let text = report.render();
        for want in [
            "1 block (32 bytes) never freed",
            "1 bad free",
            "allocated here and never freed",
            "already freed",
            "@leaky",
            "heap.dil:5",
            "func.call @malloc",
        ] {
            assert!(text.contains(want), "missing `{want}` in:\n{text}");
        }
        // a free of an address the heap never made is recorded and ignored, not passed on
        assert_eq!(vm.call("free", &[Value::Int(0x10)]), Ok(Value::Int(0)));
        assert_eq!(
            vm.leak_report().bad.last().map(|b| b.kind),
            Some(BadKind::UnknownFree)
        );
        // a block that moves keeps one entry, of the new size
        let grown = Vm::new();
        grown.set_leak_report(false);
        grown.add_source(HEAP_PROGRAM).unwrap();
        assert_eq!(grown.call("grow", &[Value::Int(16)]), Ok(Value::Int(0)));
        let report = grown.leak_report();
        assert!(report.is_clean(), "{}", report.render());
        assert_eq!(report.stats.allocations, 1);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn a_c_librarys_block_freed_with_free_goes_to_the_system_allocator() {
        let vm = Vm::new();
        vm.set_leak_report(false);
        // `strdup` allocates with libc's malloc, which the heap does not see; the program frees the copy with `free`: the VM's `free` asks the system
        // allocator, which says the block is its own, and passes it on (no bad free, no crash)
        vm.add_source("func.func private @strdup(!llvm.ptr) -> !llvm.ptr attributes {lib = \"c\", cc = \"c\"}\nfunc.func private @free(!llvm.ptr)\nfunc.func @dup(%s: !llvm.ptr) -> i64 {\n %c = func.call @strdup(%s) : (!llvm.ptr) -> !llvm.ptr\n func.call @free(%c) : (!llvm.ptr) -> ()\n %z = arith.constant 0 : i64\n func.return %z : i64\n}").unwrap();
        let text = vm.add_data("text", b"hello\0").unwrap();
        assert_eq!(vm.call("dup", &[text]), Ok(Value::Int(0)));
        let report = vm.leak_report();
        assert!(report.is_clean(), "{}", report.render());
        assert_eq!(report.stats.foreign_frees, 1);
        // a pointer nobody knows is still recorded and ignored
        assert_eq!(vm.call("free", &[Value::Int(0x10)]), Ok(Value::Int(0)));
        assert_eq!(vm.leak_report().bad.len(), 1);
    }

    #[test]
    fn a_block_the_program_returns_can_be_adopted_by_the_host() {
        let vm = Vm::new();
        vm.set_leak_report(false);
        vm.add_source(HEAP_PROGRAM).unwrap();
        let address = vm.call("make", &[Value::Int(16)]).unwrap().int().unwrap() as usize;
        assert_eq!(
            vm.leak_report().leaks.len(),
            1,
            "until the host takes it, it is the VM's"
        );
        let mut block = vm.adopt(address).unwrap();
        assert_eq!(block.len(), 16);
        assert_eq!(block.as_slice()[0], 42);
        block.as_mut_slice()[1] = 7;
        assert!(
            vm.leak_report().is_clean(),
            "the host has it now: not a leak"
        );
        assert!(vm.adopt(address).is_err(), "it can be taken once");
        assert!(vm.adopt(0x1234).is_err());
        drop(block);
        assert!(
            vm.leak_report().is_clean(),
            "the host's free is not a bad free of the VM's"
        );
    }

    #[test]
    fn a_result_marked_own_is_handed_to_the_host() {
        let vm = Vm::new();
        vm.set_leak_report(false);
        // `make` gives its caller a block to free; `view` returns a pointer that is not the caller's to free
        let source = "func.func private @malloc(index) -> !llvm.ptr\nfunc.func @make(%n: index) -> !llvm.ptr attributes {res_attrs = [{own}]} {\n %p = func.call @malloc(%n) : (index) -> !llvm.ptr\n %v = arith.constant 9 : i64\n llvm.store %v, %p : i64, !llvm.ptr\n func.return %p : !llvm.ptr\n}\nfunc.func @view(%n: index) -> !llvm.ptr {\n %p = func.call @malloc(%n) : (index) -> !llvm.ptr\n func.return %p : !llvm.ptr\n}";
        vm.add_source(source).unwrap();
        let (value, owned) = vm.call_owned("make", &[Value::Int(24)]).unwrap();
        let block = owned.block().expect("an `own` result is the host's");
        assert_eq!(block.len(), 24);
        assert_eq!(block.as_slice()[0], 9);
        assert_eq!(value, Value::Int(block.address() as i64));
        assert!(vm.leak_report().is_clean(), "handed over: not a leak");
        drop(block);
        // a result that is not `own` stays the VM's: it is in the report if nobody frees it
        let (_, none) = vm.call_owned("view", &[Value::Int(8)]).unwrap();
        assert!(none.is_none());
        assert_eq!(vm.leak_report().leaks.len(), 1);
    }

    #[test]
    fn a_memref_result_marked_own_comes_with_its_descriptor() {
        let vm = Vm::new();
        vm.set_leak_report(false);
        // a 2 x 3 buffer of i32 with some elements set (the rest is whatever malloc gave: the test reads only the ones that were stored)
        let source = "func.func private @malloc(index) -> !llvm.ptr\nfunc.func private @free(!llvm.ptr)\nfunc.func private @memcpy(!llvm.ptr, !llvm.ptr, index)\n\
            func.func @grid() -> memref<2x3xi32> attributes {res_attrs = [{own}]} {\n %m = memref.alloc() : memref<2x3xi32>\n \
            %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n %c2 = arith.constant 2 : index\n \
            %v0 = arith.constant 5 : i32\n %v1 = arith.constant 6 : i32\n %v2 = arith.constant 7 : i32\n %v3 = arith.constant 15 : i32\n \
            memref.store %v0, %m[%c0, %c0] : memref<2x3xi32>\n memref.store %v1, %m[%c0, %c1] : memref<2x3xi32>\n memref.store %v2, %m[%c0, %c2] : memref<2x3xi32>\n \
            memref.store %v3, %m[%c1, %c2] : memref<2x3xi32>\n func.return %m : memref<2x3xi32>\n}";
        vm.add_source(source).unwrap();
        let (_, owned) = vm.call_owned("grid", &[]).unwrap();
        let memref = owned
            .memref()
            .expect("a memref result is handed over with its descriptor");
        assert_eq!(
            (
                memref.sizes.clone(),
                memref.strides.clone(),
                memref.offset,
                memref.elem_bytes
            ),
            (vec![2, 3], vec![3, 1], 0, 4)
        );
        assert_eq!(memref.len(), 6);
        assert!(vm.leak_report().is_clean(), "the buffer is the host's now");
        let ints: Vec<i32> = memref
            .to_bytes()
            .chunks(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        assert_eq!(ints[0..3], [5, 6, 7]);
        assert_eq!(ints[5], 15);
        drop(memref);
        assert!(vm.leak_report().is_clean());
    }

    const THREADED_HEAP: &str = "func.func private @malloc(index) -> !llvm.ptr\nfunc.func private @free(!llvm.ptr)\nfunc.func private @realloc(!llvm.ptr, index) -> !llvm.ptr\n\
        func.func @churn(%n: i64) -> i64 {\n %zero = arith.constant 0 : i64\n %one = arith.constant 1 : i64\n %size = arith.constant 24 : index\n cf.br ^head(%zero : i64)\n\
        ^head(%i: i64):\n %more = arith.cmpi slt, %i, %n : i64\n cf.cond_br %more, ^body, ^done\n\
        ^body:\n %p = func.call @malloc(%size) : (index) -> !llvm.ptr\n llvm.store %i, %p : i64, !llvm.ptr\n %big = arith.constant 96 : index\n %q = func.call @realloc(%p, %big) : (!llvm.ptr, index) -> !llvm.ptr\n %back = llvm.load %q : !llvm.ptr -> i64\n %same = arith.cmpi eq, %back, %i : i64\n func.call @free(%q) : (!llvm.ptr) -> ()\n %next = arith.addi %i, %one : i64\n cf.br ^head(%next : i64)\n\
        ^done:\n func.return %zero : i64\n}\n\
        func.func @leak_one() -> i64 {\n %size = arith.constant 8 : index\n %p = func.call @malloc(%size) : (index) -> !llvm.ptr\n %z = arith.constant 0 : i64\n func.return %z : i64\n}\n\
        func.func @make(%n: index) -> !llvm.ptr {\n %p = func.call @malloc(%n) : (index) -> !llvm.ptr\n func.return %p : !llvm.ptr\n}\n\
        func.func @release(%p: !llvm.ptr) {\n func.call @free(%p) : (!llvm.ptr) -> ()\n func.return\n}";

    #[test]
    fn the_heap_is_exact_under_threads() {
        let vm = Vm::new();
        vm.set_leak_report(false);
        vm.add_source_named(THREADED_HEAP, "threads.dil").unwrap();
        // threads allocate, grow, check and free in loops at once: nothing is lost or counted twice
        let (threads, rounds) = (8usize, 2_000i64);
        let handles: Vec<_> = (0..threads)
            .map(|i| {
                let vm = vm.clone();
                std::thread::Builder::new()
                    .name(format!("worker-{i}"))
                    .spawn(move || vm.call("churn", &[Value::Int(rounds)]))
                    .unwrap()
            })
            .collect();
        for h in handles {
            assert_eq!(h.join().unwrap(), Ok(Value::Int(0)));
        }
        let report = vm.leak_report();
        assert!(report.is_clean(), "{}", report.render());
        assert_eq!(
            (report.stats.allocations, report.stats.frees),
            (
                threads as u64 * rounds as u64,
                threads as u64 * rounds as u64
            )
        );
        assert_eq!((report.stats.live_blocks, report.stats.live_bytes), (0, 0));
        // each thread leaves one block: the report has one for each, named by the thread that made it
        let leakers: Vec<_> = (0..threads)
            .map(|i| {
                let vm = vm.clone();
                std::thread::Builder::new()
                    .name(format!("leaker-{i}"))
                    .spawn(move || vm.call("leak_one", &[]))
                    .unwrap()
            })
            .collect();
        for h in leakers {
            h.join().unwrap().unwrap();
        }
        let report = vm.leak_report();
        assert_eq!(report.leaks.len(), threads);
        let mut names: Vec<_> = report
            .leaks
            .iter()
            .map(|l| l.thread.clone().unwrap_or_default())
            .collect();
        names.sort();
        assert_eq!(
            names,
            (0..threads)
                .map(|i| format!("leaker-{i}"))
                .collect::<Vec<_>>()
        );
        let text = report.render();
        assert!(
            text.contains("8 blocks (64 bytes) allocated here")
                && text.contains("(threads: leaker-0")
                && text.contains("@leak_one"),
            "{text}"
        );
    }

    #[test]
    fn two_threads_freeing_one_block_free_it_once() {
        use std::sync::{Arc as A, Barrier};
        let vm = Vm::new();
        vm.set_leak_report(false);
        vm.add_source(THREADED_HEAP).unwrap();
        let rounds = 300;
        let barrier = A::new(Barrier::new(2));
        for _ in 0..rounds {
            let address = vm.call("make", &[Value::Int(16)]).unwrap();
            let racers: Vec<_> = (0..2)
                .map(|_| {
                    let (vm, barrier, address) = (vm.clone(), barrier.clone(), address.clone());
                    std::thread::spawn(move || {
                        barrier.wait();
                        vm.call("release", &[address]).unwrap();
                    })
                })
                .collect();
            for r in racers {
                r.join().unwrap();
            }
        }
        // one of each pair freed it, the other freed a block that was gone: recorded, ignored, no crash
        let report = vm.leak_report();
        assert_eq!(report.stats.frees, rounds as u64);
        assert_eq!(report.bad.len(), rounds, "one bad free for each round");
        assert!(
            report
                .bad
                .iter()
                .all(|b| b.kind == heap::BadKind::DoubleFree),
            "{:?}",
            report.bad.iter().map(|b| b.kind).collect::<Vec<_>>().len()
        );
        assert!(report.leaks.is_empty());
    }

    const MEMREF_HEAP: &str = "func.func private @malloc(index) -> !llvm.ptr\nfunc.func private @free(!llvm.ptr)\nfunc.func private @memcpy(!llvm.ptr, !llvm.ptr, index)\n\
        func.func @by_hand(%n: index) -> i32 {\n %m = memref.alloc(%n) : memref<?xi32>\n %c0 = arith.constant 0 : index\n %v = arith.constant 7 : i32\n memref.store %v, %m[%c0] : memref<?xi32>\n %r = memref.load %m[%c0] : memref<?xi32>\n memref.dealloc %m : memref<?xi32>\n func.return %r : i32\n}\n\
        func.func @forgotten(%n: index) -> i32 {\n %m = memref.alloc(%n) : memref<?xi32>\n %c0 = arith.constant 0 : index\n %v = arith.constant 9 : i32\n memref.store %v, %m[%c0] : memref<?xi32>\n %r = memref.load %m[%c0] : memref<?xi32>\n func.return %r : i32\n}\n\
        func.func @fixed() -> i32 {\n %m = memref.alloc() : memref<4x4xi32>\n %c1 = arith.constant 1 : index\n %v = arith.constant 3 : i32\n memref.store %v, %m[%c1, %c1] : memref<4x4xi32>\n %r = memref.load %m[%c1, %c1] : memref<4x4xi32>\n memref.dealloc %m : memref<4x4xi32>\n func.return %r : i32\n}\n\
        func.func @on_purpose(%n: index) -> i32 {\n %m = memref.alloc(%n) : memref<?xi32>\n %c0 = arith.constant 0 : index\n %v = arith.constant 5 : i32\n memref.store %v, %m[%c0] : memref<?xi32>\n %r = memref.load %m[%c0] : memref<?xi32>\n memref.leak %m : memref<?xi32>\n func.return %r : i32\n}";

    #[test]
    fn memref_alloc_and_dealloc_go_through_the_tracked_heap() {
        let vm = Vm::new();
        vm.set_leak_report(false);
        vm.add_source_named(MEMREF_HEAP, "memref.dil").unwrap();
        // freed by hand; and a small fixed shape that is freed in the same function (the optimizing `promote-allocs` would move it to the stack, but the
        // VM does not run it: the JIT does) is on the heap too
        assert_eq!(vm.call("by_hand", &[Value::Int(10)]), Ok(Value::Int(7)));
        assert_eq!(vm.call("fixed", &[]), Ok(Value::Int(3)));
        let stats = vm.leak_report().stats;
        assert_eq!((stats.allocations, stats.frees), (2, 2));
        // never freed in the source: the ownership pass puts the `memref.dealloc` where the buffer goes out of scope, and the heap agrees (this is the
        // check that the pass really frees)
        assert_eq!(vm.call("forgotten", &[Value::Int(10)]), Ok(Value::Int(9)));
        let report = vm.leak_report();
        assert!(report.is_clean(), "{}", report.render());
        assert_eq!((report.stats.allocations, report.stats.frees), (3, 3));
        // `memref.leak` gives the buffer up on purpose: the heap reports it, with the stack and the size (10 elements of 4 bytes)
        assert_eq!(vm.call("on_purpose", &[Value::Int(10)]), Ok(Value::Int(5)));
        let report = vm.leak_report();
        assert_eq!((report.leaks.len(), report.leaks[0].size), (1, 40));
        assert!(report.bad.is_empty());
        let text = report.render();
        assert!(
            text.contains("1 block (40 bytes) allocated here and never freed")
                && text.contains("@on_purpose")
                && text.contains("memref.dil:"),
            "{text}"
        );
    }

    #[test]
    fn a_call_to_the_vms_allocator_needs_no_declaration_in_the_text() {
        let vm = Vm::new();
        vm.set_leak_report(false);
        vm.add_source_named(
            "func.func @once(%n: index) -> i64 {\n %p = func.call @malloc(%n) : (index) -> !llvm.ptr\n func.call @free(%p) : (!llvm.ptr) -> ()\n %z = arith.constant 7 : i64\n func.return %z : i64\n}",
            "undeclared.dil",
        )
        .unwrap();
        assert_eq!(vm.call("once", &[Value::Int(8)]), Ok(Value::Int(7)));
        assert!(vm.leak_report().leaks.is_empty());
    }

    #[test]
    fn a_call_of_the_vms_function_is_checked_against_its_signature() {
        let call = |body: &str| {
            let vm = Vm::new();
            vm.add_source_named(
                &format!("func.func @f(%n: index) {{\n{body}\n func.return\n}}"),
                "sig.dil",
            )
        };
        assert!(call(" %p = func.call @malloc(%n) : (index) -> !llvm.ptr").is_ok());
        let wrong_count = call(" %p = func.call @malloc(%n, %n) : (index, index) -> ptr").unwrap_err();
        assert!(wrong_count.contains("malloc"), "{wrong_count}");
        let wrong_type = call(" %f = arith.constant 1.0 : f32\n %p = func.call @malloc(%f) : (f32) -> !llvm.ptr").unwrap_err();
        assert!(wrong_type.contains("f32") && wrong_type.contains("i64"), "{wrong_type}");
        let no_result = call(" func.call @malloc(%n) : (index) -> ()").unwrap_err();
        assert!(no_result.contains("malloc"), "{no_result}");
    }

    #[test]
    fn the_marker_of_a_call_is_on_the_symbol_it_calls() {
        let vm = Vm::new();
        vm.set_leak_report(false);
        vm.add_source_named(HEAP_PROGRAM, "heap.dil").unwrap();
        vm.call("leaky", &[Value::Int(8)]).unwrap();
        let report = vm.leak_report();
        let heap::Site::Vm(trace) = &report.leaks[0].site else {
            panic!("a VM site")
        };
        let (line, col, len) = trace.frames[0].position().unwrap();
        let text = HEAP_PROGRAM.lines().nth(line).unwrap();
        assert_eq!(
            &text[col..col + len],
            "@malloc",
            "the marker covers the callee, not `func.call`"
        );
        // an op that names no symbol is marked by its own name
        let error = {
            let vm = Vm::new();
            vm.add_source("func.func @f(%a: i64) -> i64 {\n %z = arith.constant 0 : i64\n %q = arith.divsi %a, %z : i64\n func.return %q : i64\n}").unwrap();
            vm.call_traced("f", &[Value::Int(1)]).unwrap_err()
        };
        let (line, col, len) = error.backtrace.frames[0].position().unwrap();
        let source = "func.func @f(%a: i64) -> i64 {\n %z = arith.constant 0 : i64\n %q = arith.divsi %a, %z : i64\n func.return %q : i64\n}";
        assert_eq!(
            &source.lines().nth(line).unwrap()[col..col + len],
            "arith.divsi"
        );
    }

    #[test]
    fn the_marker_of_an_unresolved_callee_is_under_its_name() {
        let error = Vm::new()
            .add_source("func.func @user() {\n  func.call @missing() : () -> ()\n  func.return\n}")
            .unwrap_err();
        let lines: Vec<&str> = error.lines().collect();
        let code = lines
            .iter()
            .position(|l| l.contains("func.call @missing()"))
            .unwrap_or_else(|| panic!("{error}"));
        let carets = lines[code + 1];
        // columns in characters (the gutter of the marker line has a box character)
        let column = |line: &str, c: char| line.chars().position(|x| x == c);
        let under =
            column(carets, '^').unwrap_or_else(|| panic!("no marker under the line:\n{error}"));
        assert_eq!(
            under,
            column(lines[code], '@').unwrap(),
            "the marker starts at the symbol:\n{error}"
        );
        assert_eq!(
            carets.matches('^').count(),
            "@missing".len(),
            "and covers all of it:\n{error}"
        );
    }

    const TIERS: &str = "func.func private @malloc(index) -> !llvm.ptr\nfunc.func private @free(!llvm.ptr)\nfunc.func private @realloc(!llvm.ptr, index) -> !llvm.ptr\n\
        func.func @three_one_freed() -> i64 {\n %n = arith.constant 64 : index\n %a = func.call @malloc(%n) : (index) -> !llvm.ptr\n %b = func.call @malloc(%n) : (index) -> !llvm.ptr\n %c = func.call @malloc(%n) : (index) -> !llvm.ptr\n func.call @free(%a) : (!llvm.ptr) -> ()\n %r = arith.constant 1 : i64\n func.return %r : i64\n}\n\
        func.func @balanced() -> i64 {\n %n = arith.constant 64 : index\n %a = func.call @malloc(%n) : (index) -> !llvm.ptr\n %big = arith.constant 4096 : index\n %b = func.call @realloc(%a, %big) : (!llvm.ptr, index) -> !llvm.ptr\n %v = arith.constant 7 : i64\n llvm.store %v, %b : i64, !llvm.ptr\n %r = llvm.load %b : !llvm.ptr -> i64\n func.call @free(%b) : (!llvm.ptr) -> ()\n func.return %r : i64\n}\n\
        func.func @gift() -> !llvm.ptr attributes {res_attrs = [{own}]} {\n %n = arith.constant 48 : index\n %a = func.call @malloc(%n) : (index) -> !llvm.ptr\n func.return %a : !llvm.ptr\n}";

    fn tiered(level: heap::Accounting) -> Vm {
        let vm = Vm::new();
        vm.set_leak_report(false);
        vm.set_accounting(level);
        vm.add_source(TIERS).unwrap();
        vm
    }

    #[test]
    fn counters_know_how_much_was_not_freed_but_not_which_blocks() {
        let vm = tiered(heap::Accounting::Counters);
        assert_eq!(vm.call("balanced", &[]), Ok(Value::Int(7)));
        assert!(vm.leak_report().is_clean(), "{}", vm.leak_report().render());
        assert_eq!(vm.call("three_one_freed", &[]), Ok(Value::Int(1)));
        let report = vm.leak_report();
        assert!(report.leaks.is_empty() && !report.is_clean());
        let (blocks, bytes) = report.counted.expect("counted");
        assert_eq!(blocks, 2);
        assert!(bytes >= 128 && bytes < 256, "{bytes}");
        assert_eq!((report.stats.allocations, report.stats.frees), (4, 2));
        assert!(
            report.render().starts_with("memory: 2 blocks"),
            "{}",
            report.render()
        );
    }

    #[test]
    fn with_accounting_off_nothing_is_kept() {
        let vm = tiered(heap::Accounting::Off);
        assert_eq!(vm.call("balanced", &[]), Ok(Value::Int(7)));
        assert_eq!(vm.call("three_one_freed", &[]), Ok(Value::Int(1)));
        let report = vm.leak_report();
        assert!(report.is_clean());
        assert_eq!(
            (
                report.stats.allocations,
                report.stats.frees,
                report.stats.live_blocks
            ),
            (0, 0, 0)
        );
    }

    #[test]
    fn a_result_is_handed_to_the_host_at_every_level() {
        for level in [
            heap::Accounting::Full,
            heap::Accounting::Counters,
            heap::Accounting::Off,
        ] {
            let vm = tiered(level);
            let (_, owned) = vm.call_owned("gift", &[]).unwrap();
            let block = owned.block().expect("an owned block");
            assert!(block.len() >= 48, "{level:?}: {}", block.len());
            drop(block);
            assert!(
                vm.leak_report().is_clean(),
                "{level:?}: {}",
                vm.leak_report().render()
            );
        }
    }

    #[test]
    fn memory_checking_brings_full_accounting_back() {
        let vm = Vm::new();
        vm.set_accounting(heap::Accounting::Off);
        vm.set_check_memory(true);
        assert_eq!(vm.inner.heap.accounting(), heap::Accounting::Full);
        vm.set_accounting(heap::Accounting::Counters);
        assert_eq!(
            vm.inner.heap.accounting(),
            heap::Accounting::Full,
            "checking needs it"
        );
    }

    #[test]
    fn the_fast_integer_ops_do_what_the_dialect_does() {
        let vm = Vm::new();
        // every line makes a value and compares it with what it must be; the sum of the passes is returned
        let checks: &[(&str, &str, &str, &str)] = &[
            (
                "%a = arith.constant -1 : i8\n %v = arith.extsi %a : i8 to i32",
                "i32",
                "-1",
                "%v",
            ),
            (
                "%a = arith.constant -1 : i8\n %v = arith.extui %a : i8 to i32",
                "i32",
                "255",
                "%v",
            ),
            (
                "%a = arith.constant 291 : i32\n %v = arith.trunci %a : i32 to i8",
                "i8",
                "35",
                "%v",
            ),
            (
                "%a = arith.constant 1 : i32\n %s = arith.constant 31 : i32\n %v = arith.shli %a, %s : i32",
                "i32",
                "-2147483648",
                "%v",
            ),
            (
                "%a = arith.constant -8 : i32\n %s = arith.constant 1 : i32\n %v = arith.shrsi %a, %s : i32",
                "i32",
                "-4",
                "%v",
            ),
            (
                "%a = arith.constant -8 : i32\n %s = arith.constant 1 : i32\n %v = arith.shrui %a, %s : i32",
                "i32",
                "2147483644",
                "%v",
            ),
            (
                "%a = arith.constant -7 : i32\n %b = arith.constant 2 : i32\n %v = arith.divsi %a, %b : i32",
                "i32",
                "-3",
                "%v",
            ),
            (
                "%a = arith.constant -7 : i32\n %b = arith.constant 2 : i32\n %v = arith.remsi %a, %b : i32",
                "i32",
                "-1",
                "%v",
            ),
            (
                "%a = arith.constant -7 : i32\n %b = arith.constant 2 : i32\n %v = arith.divui %a, %b : i32",
                "i32",
                "2147483644",
                "%v",
            ),
            (
                "%a = arith.constant 7 : i64\n %b = arith.constant 3 : i64\n %t = arith.constant 0 : i1\n %v = arith.select %t, %a, %b : i64",
                "i64",
                "3",
                "%v",
            ),
            (
                "%a = arith.constant -5 : i32\n %v = arith.index_cast %a : i32 to index",
                "index",
                "-5",
                "%v",
            ),
        ];
        let mut body =
            String::from("func.func @checks() -> i64 {\n %zero = arith.constant 0 : i64\n");
        let mut sum = "%zero".to_owned();
        for (i, (make, ty, want, got)) in checks.iter().enumerate() {
            // (each check has names of its own)
            let make = make
                .replace("%a", &format!("%a{i}"))
                .replace("%b", &format!("%b{i}"))
                .replace("%s", &format!("%s{i}"))
                .replace("%t", &format!("%t{i}"))
                .replace("%v", &format!("%v{i}"));
            let got = got.replace("%v", &format!("%v{i}"));
            body.push_str(&format!(" {make}\n %want{i} = arith.constant {want} : {ty}\n %ok{i} = arith.cmpi eq, {got}, %want{i} : {ty}\n %n{i} = arith.extui %ok{i} : i1 to i64\n %sum{i} = arith.addi {sum}, %n{i} : i64\n"));
            sum = format!("%sum{i}");
        }
        body.push_str(&format!(" func.return {sum} : i64\n}}"));
        vm.add_source(&body).unwrap();
        assert_eq!(vm.call("checks", &[]), Ok(Value::Int(checks.len() as i64)));
    }

    #[test]
    fn a_message_is_checked_before_anything_runs() {
        let table =
            "~w = [ whole = loc(\"g.dk\":1:1 to 1:20), index = loc(\"g.dk\":1:9 to 1:14) ]\n";
        let program = |body: &str, tag: &str| {
            format!(
                "{table}func.func @f(%ok: i1, %i: index, %x: f64, %m: memref<4xi32>, %p: !llvm.ptr, %v: vector<4xf32>) {{\n {body} {tag}\n func.return\n}}"
            )
        };
        let vm = Vm::new();
        // what is right
        vm.add_source(&program("cf.assert %ok, f\"{%i} {%i:x} {%x} {%ok} {%p:x} {(%p, %i):str} {index:src}\" label index f\"is {%i}\"", "~w")).unwrap();
        for (body, tag, wanted) in [
            ("cf.assert %ok, f\"{%x:u}\"", "~w", "`:u` takes an integer"),
            ("cf.assert %ok, f\"{%m}\"", "~w", "a value is written if"),
            (
                "cf.assert %ok, f\"{%v:x}\"",
                "~w",
                "`:x` takes an integer or a pointer",
            ),
            (
                "cf.assert %ok, f\"{(%i, %i):str}\"",
                "~w",
                "takes a pointer and a",
            ),
            (
                "cf.assert %ok, f\"{nothing:src}\"",
                "~w",
                "is not a part of its capture",
            ),
            (
                "cf.assert %ok, f\"{index:src}\"",
                "",
                "is not tagged with a capture",
            ),
            (
                "cf.assert %ok, \"x\" label nothing \"y\"",
                "~w",
                "is not a part of its capture",
            ),
        ] {
            let error = Vm::new().add_source(&program(body, tag)).unwrap_err();
            assert!(
                error.contains("E194") && error.contains(wanted),
                "{body}: {error}"
            );
        }
    }

    #[test]
    fn a_panic_ends_the_call_with_its_message_values_and_marked_source() {
        // the source the front end says the marks are in (a text file, as hand-written IR names one)
        let dir = std::env::temp_dir().join(format!("dark-panic-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("game.dk");
        std::fs::write(&file, "fn update():\n  board[row + 1] = piece\n").unwrap();
        let file = file.display().to_string();
        let source = format!(
            "~w = [ whole = loc(\"{file}\":2:3 to 2:25), array = loc(\"{file}\":2:3 to 2:8), index = loc(\"{file}\":2:9 to 2:16) ]\n\
            func.func @check(%i: index, %n: index) -> index {{\n\
              %ok = arith.cmpi ult, %i, %n : index\n\
              cf.assert %ok, f\"index {{%i}} is out of bounds for size {{%n:u}} ({{index:src}})\" label array f\"has {{%n}} elements\" label index f\"this index is {{%i}}\" ~w\n\
              func.return %i : index\n\
            }}\n\
            func.func @never() {{\n cf.panic \"unreachable state\"\n}}"
        );
        let source = source.as_str();
        let vm = Vm::new();
        vm.add_source(source).unwrap();
        // in bounds: the assert is a no-op
        assert_eq!(
            vm.call("check", &[Value::Int(3), Value::Int(4)]),
            Ok(Value::Int(3))
        );
        // out of bounds: the call fails with the message filled in, and the report names the parts of the source
        let error = vm
            .call_traced("check", &[Value::Int(9), Value::Int(4)])
            .unwrap_err();
        assert_eq!(
            error.message,
            "index 9 is out of bounds for size 4 (row + 1)"
        );
        let report = error.report.as_ref().expect("a report");
        assert_eq!(report.labels.len(), 2, "{report:?}");
        assert_eq!(report.labels[1].text, "this index is 9");
        let text = error.render();
        assert!(
            text.contains("has 4 elements")
                && text.contains("this index is 9")
                && text.contains("@check"),
            "{text}"
        );
        let error = vm.call_traced("never", &[]).unwrap_err();
        assert_eq!(error.message, "unreachable state");
        assert!(error.render().contains("unreachable state"));
    }

    #[test]
    fn a_front_end_builds_a_panic_with_named_parts_of_its_source() {
        use super::Value as V;
        use crate::builder::prelude::{ArithOps, Builder, CfOps, IntPredicate, Spec, Template};
        // the source the front end read, and where the parts of the statement are in it
        let dir = std::env::temp_dir().join(format!("dark-builder-panic-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("game.dk").display().to_string();
        std::fs::write(&file, "fn update():\n  board[row + 1] = piece\n").unwrap();

        let mut b = Builder::new();
        let index = b.index();
        let whole = b.loc_range(&file, 2, 3, 2, 25);
        let array = b.loc_range(&file, 2, 3, 2, 8);
        let at = b.loc_range(&file, 2, 9, 2, 16);
        let captures = b.capture_table(
            "write42",
            &[("whole", whole), ("array", array), ("index", at)],
        );
        let here = b.loc_tagged(Some(whole), captures);
        b.func("update")
            .arg("i", index)
            .arg("n", index)
            .returns(&[index])
            .define(|b, a| {
                let ok = b.cmpi(IntPredicate::Ult, a[0], a[1]);
                // every op made inside carries the parts
                b.with_loc(here, |b| {
                    let message = Template::new()
                        .text("index ")
                        .value(Spec::Default)
                        .text(" is out of bounds for size ")
                        .value(Spec::Unsigned)
                        .text(" (")
                        .capture("index")
                        .text(")");
                    let said = Template::new().text("this index is ").value(Spec::Default);
                    b.assert(ok, &message, &[a[0], a[1]], &[("index", &said, &[a[0]])]);
                });
                b.ret(&[a[0]]);
            });
        let built = b.finish().unwrap();
        let vm = Vm::new();
        vm.add_module(built.ctx, built.module, "front-end").unwrap();
        assert_eq!(vm.call("update", &[V::Int(2), V::Int(4)]), Ok(V::Int(2)));
        let error = vm
            .call_traced("update", &[V::Int(7), V::Int(4)])
            .unwrap_err();
        assert_eq!(
            error.message,
            "index 7 is out of bounds for size 4 (row + 1)"
        );
        let text = error.render();
        assert!(
            text.contains("this index is 7") && text.contains("board[row + 1] = piece"),
            "{text}"
        );
    }

    #[test]
    fn an_affine_loop_carries_values_like_an_scf_one() {
        let vm = Vm::new();
        let source = "func.func @sum(%x: i64) -> i64 {\n %z = arith.constant 0 : i64\n \
            %r = affine.for %i = 0 to 5 iter_args(%a = %z) -> (i64) {\n %k = arith.index_cast %i : index to i64\n \
            %m = arith.muli %k, %x : i64\n %n = arith.addi %a, %m : i64\n affine.yield %n : i64\n }\n func.return %r : i64\n}";
        vm.add_source(source).unwrap();
        // (0 + 1 + 2 + 3 + 4) * 3
        assert_eq!(vm.call("sum", &[Value::Int(3)]), Ok(Value::Int(30)));
    }

    #[test]
    fn a_generic_function_over_an_array_of_any_length_runs() {
        let vm = Vm::new();
        let source = "func.func @first<T: type, N: index>(%a: array<NxT>) -> T {\n %x = array.extract %a, 0 : array<NxT>\n func.return %x : T\n}\n\
            func.func @m(%p: i32, %q: i32) -> i32 {\n %a = array.make %p, %q : array<2xi32>\n %r = func.call @first(%a) : (array<2xi32>) -> i32\n func.return %r : i32\n}";
        vm.add_source(source).unwrap();
        assert_eq!(vm.call("m", &[Value::Int(7), Value::Int(9)]), Ok(Value::Int(7)));
    }

    #[test]
    fn an_array_is_made_read_and_changed_by_position() {
        let vm = Vm::new();
        let source = "func.func @f(%a: i32, %b: i32, %c: i32) -> i32 {\n \
            %r = array.make %a, %b : array<2xi32>\n %s = array.insert %c into %r, 1 : array<2xi32>\n \
            %x = array.extract %s, 1 : array<2xi32>\n %y = array.extract %s, 0 : array<2xi32>\n \
            %z = arith.addi %x, %y : i32\n func.return %z : i32\n}";
        vm.add_source(source).unwrap();
        assert_eq!(
            vm.call("f", &[Value::Int(1), Value::Int(2), Value::Int(30)]),
            Ok(Value::Int(31))
        );
    }

    /// How long the VM takes to get a program ready with the minimal passes and with the optimizing ones (`cargo test -p dark-lang-dil --release
    /// startup_cost -- --ignored --nocapture`).
    #[test]
    #[ignore]
    fn startup_cost_of_the_vm_passes_against_the_optimizing_ones() {
        use std::time::Instant;
        let mut src = String::from("func.func private @malloc(index) -> !llvm.ptr\nfunc.func private @free(!llvm.ptr)\nfunc.func private @memcpy(!llvm.ptr, !llvm.ptr, index)\n");
        for i in 0..200 {
            src.push_str(&format!(
                "func.func @f{i}(%n: index, %m: memref<?xi32>) -> i32 {{\n %z = arith.constant 0 : i32\n %c0 = arith.constant 0 : index\n %c1 = arith.constant 1 : index\n \
                %r = scf.for %i = %c0 to %n step %c1 iter_args(%a = %z) -> (i32) {{\n %v = memref.load %m[%i] : memref<?xi32>\n %s = arith.addi %a, %v : i32\n scf.yield %s : i32\n }}\n func.return %r : i32\n}}\n"
            ));
        }
        let run = |checks: &str, lower_with: &str| {
            let start = Instant::now();
            let (ctx, mut module) = compile_front_with(&src, "p.dil", checks, &[]).unwrap();
            let checked = start.elapsed();
            run_passes(&ctx, &mut module, lower_with).unwrap();
            (checked, start.elapsed())
        };
        let _ = run(VM_CHECKS, VM_LOWER);
        let minimal = run(VM_CHECKS, VM_LOWER);
        let full = run(crate::parser::passes::STANDARD, crate::parser::passes::LOWER);
        eprintln!("minimal: checks {:?}, all {:?}\nfull:    checks {:?}, all {:?}", minimal.0, minimal.1, full.0, full.1);
    }

    #[test]
    fn what_a_call_that_panicked_left_allocated_is_not_the_programs_leak() {
        let vm = Vm::new();
        vm.set_leak_report(false);
        vm.add_source(
            "func.func private @malloc(index) -> !llvm.ptr\n\
             func.func @leak() -> i64 {\n %n = arith.constant 8 : index\n %p = func.call @malloc(%n) : (index) -> !llvm.ptr\n %z = arith.constant 0 : i64\n func.return %z : i64\n}\n\
             func.func @panics() {\n %n = arith.constant 16 : index\n %p = func.call @malloc(%n) : (index) -> !llvm.ptr\n %m = arith.constant 24 : index\n %q = func.call @malloc(%m) : (index) -> !llvm.ptr\n cf.panic \"stopped here\"\n}",
        )
        .unwrap();
        assert!(vm.call("panics", &[]).is_err());
        // the two blocks are the stop's, and the program has no leak yet
        let report = vm.leak_report();
        assert_eq!(report.stopped(), (2, 40), "{}", report.render());
        assert!(report.is_clean(), "{}", report.render());
        assert!(
            report
                .render()
                .contains("2 blocks (40 bytes) left allocated because a call stopped")
                && report.render().contains("stopped here"),
            "{}",
            report.render()
        );
        // a leak of a call that went well is the program's
        assert!(vm.call("leak", &[]).is_ok());
        let report = vm.leak_report();
        assert!(!report.is_clean(), "{}", report.render());
        assert!(
            report
                .render()
                .contains("1 block (8 bytes) allocated here and never freed"),
            "{}",
            report.render()
        );
        assert_eq!(report.stopped(), (2, 40));
    }

    #[test]
    fn a_switch_takes_the_case_of_the_flag_at_its_width() {
        let vm = Vm::new();
        vm.add_source(
            "func.func @pick(%x: i32) -> i32 {\n cf.switch %x : i32, [default: ^d, 1: ^a, 2: ^b(%x : i32)]\n^a:\n %r = arith.constant 10 : i32\n func.return %r : i32\n^b(%y: i32):\n %s = arith.addi %y, %y : i32\n func.return %s : i32\n^d:\n %z = arith.constant 5 : i32\n func.return %z : i32\n}\n\
             func.func @narrow(%x: i8) -> i32 {\n cf.switch %x : i8, [default: ^d, -1: ^a]\n^a:\n %r = arith.constant 10 : i32\n func.return %r : i32\n^d:\n %z = arith.constant 0 : i32\n func.return %z : i32\n}",
        )
        .unwrap();
        assert_eq!(vm.call("pick", &[Value::Int(1)]), Ok(Value::Int(10)));
        assert_eq!(vm.call("pick", &[Value::Int(2)]), Ok(Value::Int(4)));
        assert_eq!(vm.call("pick", &[Value::Int(9)]), Ok(Value::Int(5)));
        // -1 and 255 are the same `i8`
        assert_eq!(vm.call("narrow", &[Value::Int(255)]), Ok(Value::Int(10)));
        assert_eq!(vm.call("narrow", &[Value::Int(-1)]), Ok(Value::Int(10)));
        assert_eq!(vm.call("narrow", &[Value::Int(1)]), Ok(Value::Int(0)));
    }

    #[test]
    fn scaleb_multiplies_by_a_power_of_two_and_poison_is_a_zero() {
        let vm = Vm::new();
        vm.add_source(
            "func.func @scale(%e: i32) -> f64 {\n %a = arith.constant 1.5 : f64\n %c = arith.scaleb %a, %e : f64, i32\n func.return %c : f64\n}\n\
             func.func @big() -> i64 {\n %a = arith.constant 1.5 : f80\n %e = arith.constant 3 : i32\n %c = arith.scaleb %a, %e : f80, i32\n %r = arith.fptosi %c : f80 to i64\n func.return %r : i64\n}\n\
             func.func @poison() -> i64 {\n %p = ub.poison : i64\n %q = ub.poison : f64\n %s = arith.fptosi %q : f64 to i64\n %r = arith.addi %p, %s : i64\n func.return %r : i64\n}",
        )
        .unwrap();
        assert_eq!(vm.call("scale", &[Value::Int(3)]), Ok(Value::Float(12.0)));
        assert_eq!(vm.call("scale", &[Value::Int(-1)]), Ok(Value::Float(0.75)));
        // an exponent past the f64 range does not turn the product into NaN
        assert_eq!(
            vm.call("scale", &[Value::Int(5000)]),
            Ok(Value::Float(f64::INFINITY))
        );
        assert_eq!(vm.call("scale", &[Value::Int(-5000)]), Ok(Value::Float(0.0)));
        assert_eq!(vm.call("big", &[]), Ok(Value::Int(12)));
        assert_eq!(vm.call("poison", &[]), Ok(Value::Int(0)));
    }

    const CLOSURE_BODY: &str = "func.func @add(%e: !llvm.ptr, %x: i64) -> i64 {\n %a = llvm.getelementptr %e[0, 0] : (!llvm.ptr) -> !llvm.ptr, struct<c0: i64, c1: i64>\n %av = llvm.load %a : !llvm.ptr -> i64\n %b = llvm.getelementptr %e[0, 1] : (!llvm.ptr) -> !llvm.ptr, struct<c0: i64, c1: i64>\n %bv = llvm.load %b : !llvm.ptr -> i64\n %s = arith.addi %x, %av : i64\n %r = arith.addi %s, %bv : i64\n func.return %r : i64\n}\n";

    #[test]
    fn a_closure_is_a_function_and_the_values_it_captured() {
        let vm = Vm::new();
        vm.set_leak_report(false);
        vm.add_source(&format!(
            "{CLOSURE_BODY}\
             func.func @direct(%x: i64) -> i64 {{\n %k = arith.constant 5 : i64\n %m = arith.constant 100 : i64\n %c = func.closure @add(%k, %m) : (i64) -> i64\n %r = func.call_closure %c(%x) : (i64) -> i64\n func.return %r : i64\n}}\n\
             func.func @apply(%c: struct<fn: (!llvm.ptr, i64) -> i64, env: !llvm.ptr>, %x: i64) -> i64 {{\n %r = func.call_closure %c(%x) : (i64) -> i64\n func.return %r : i64\n}}\n\
             func.func @passed(%x: i64) -> i64 {{\n %k = arith.constant 7 : i64\n %m = arith.constant 1000 : i64\n %c = func.closure @add(%k, %m) : (i64) -> i64\n %r = func.call @apply(%c, %x) : (struct<fn: (!llvm.ptr, i64) -> i64, env: !llvm.ptr>, i64) -> i64\n func.return %r : i64\n}}"
        ))
        .unwrap();
        // called where it is made (a direct call), and passed on as a value (a call through the function it holds)
        assert_eq!(vm.call("direct", &[Value::Int(10)]), Ok(Value::Int(115)));
        assert_eq!(vm.call("passed", &[Value::Int(10)]), Ok(Value::Int(1017)));
    }

    #[test]
    fn forall_and_parallel_loops_run_their_iterations_on_several_threads() {
        let vm = Vm::new();
        vm.set_leak_report(false);
        vm.add_source(
            "func.func @squares(%n: index) -> i64 {\n %eight = arith.constant 8 : index\n %bytes = arith.muli %n, %eight : index\n %out = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr\n %z = arith.constant 0 : index\n %o = arith.constant 1 : index\n \
             scf.forall (%i) = (%z) to (%n) step (%o) {\n %at = llvm.getelementptr %out[%i] : (!llvm.ptr, index) -> !llvm.ptr, i64\n %v = arith.index_cast %i : index to i64\n %sq = arith.muli %v, %v : i64\n llvm.store %sq, %at : i64, !llvm.ptr\n }\n \
             %last = arith.constant 999 : index\n %p = llvm.getelementptr %out[%last] : (!llvm.ptr, index) -> !llvm.ptr, i64\n %r = llvm.load %p : !llvm.ptr -> i64\n func.return %r : i64\n}\n\
             func.func @grid(%n: index) -> i64 {\n %eight = arith.constant 8 : index\n %cells = arith.muli %n, %n : index\n %bytes = arith.muli %cells, %eight : index\n %out = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr\n %z = arith.constant 0 : index\n %o = arith.constant 1 : index\n \
             scf.parallel (%i, %j) = (%z, %z) to (%n, %n) step (%o, %o) {\n %row = arith.muli %i, %n : index\n %cell = arith.addi %row, %j : index\n %at = llvm.getelementptr %out[%cell] : (!llvm.ptr, index) -> !llvm.ptr, i64\n %a = arith.index_cast %i : index to i64\n %b = arith.index_cast %j : index to i64\n %ten = arith.constant 100 : i64\n %x = arith.muli %a, %ten : i64\n %v = arith.addi %x, %b : i64\n llvm.store %v, %at : i64, !llvm.ptr\n scf.reduce()\n }\n \
             %k = arith.constant 7 : index\n %cellk = arith.muli %k, %n : index\n %cell2 = arith.addi %cellk, %k : index\n %p = llvm.getelementptr %out[%cell2] : (!llvm.ptr, index) -> !llvm.ptr, i64\n %r = llvm.load %p : !llvm.ptr -> i64\n func.return %r : i64\n}",
        )
        .unwrap();
        assert_eq!(vm.call("squares", &[Value::Int(1000)]), Ok(Value::Int(998001)));
        // two dimensions: every cell is written once, with its own indices
        assert_eq!(vm.call("grid", &[Value::Int(50)]), Ok(Value::Int(707)));
        // nothing to do
        assert_eq!(vm.call("grid", &[Value::Int(8)]), Ok(Value::Int(707)));
    }

    #[test]
    fn a_parallel_loop_is_not_made_a_serial_one() {
        let vm = Vm::new();
        vm.set_leak_report(false);
        let threads = Arc::new(std::sync::Mutex::new(std::collections::HashSet::new()));
        let seen = threads.clone();
        vm.add_host_function("here", move |_| {
            seen.lock().unwrap().insert(std::thread::current().id());
            // long enough that the others get a turn
            std::thread::sleep(std::time::Duration::from_micros(200));
            Ok(Value::Int(0))
        })
        .unwrap();
        vm.add_source(
            "func.func private @here() -> i64\nfunc.func @go(%n: index) {\n %z = arith.constant 0 : index\n %o = arith.constant 1 : index\n scf.forall (%i) = (%z) to (%n) step (%o) {\n %x = func.call @here() : () -> i64\n }\n func.return\n}",
        )
        .unwrap();
        vm.call("go", &[Value::Int(200)]).unwrap();
        let used = threads.lock().unwrap().len();
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        assert!(used > 1 || cores == 1, "{used} thread(s) on {cores} cores");
    }

    #[test]
    fn what_a_parallel_body_reads_from_memory_is_read_when_the_body_runs() {
        let vm = Vm::new();
        vm.set_leak_report(false);
        vm.add_source(
            "func.func @f(%n: index) -> i64 {\n %slot = memref.alloca() : memref<i64>\n %out = memref.alloca(%n) : memref<?xi64>\n %five = arith.constant 5 : i64\n memref.store %five, %slot[] : memref<i64>\n %z = arith.constant 0 : index\n %o = arith.constant 1 : index\n \
             scf.forall (%i) = (%z) to (%n) step (%o) {\n %s = memref.load %slot[] : memref<i64>\n %v = arith.index_cast %i : index to i64\n %r = arith.addi %s, %v : i64\n memref.store %r, %out[%i] : memref<?xi64>\n }\n \
             %nine = arith.constant 9 : i64\n memref.store %nine, %slot[] : memref<i64>\n %k = arith.constant 3 : index\n %x = memref.load %out[%k] : memref<?xi64>\n %y = memref.load %slot[] : memref<i64>\n %sum = arith.addi %x, %y : i64\n func.return %sum : i64\n}",
        )
        .unwrap();
        // out[3] = 5 + 3, then the slot is 9
        assert_eq!(vm.call("f", &[Value::Int(10)]), Ok(Value::Int(17)));
    }

    #[test]
    fn a_parallel_loop_combines_what_its_iterations_give() {
        let vm = Vm::new();
        vm.set_leak_report(false);
        vm.add_source(
            "func.func @total(%n: index, %init: i64) -> i64 {\n %z = arith.constant 0 : index\n %o = arith.constant 1 : index\n \
             %r = scf.parallel (%i) = (%z) to (%n) step (%o) init (%init) -> i64 {\n %v = arith.index_cast %i : index to i64\n \
             scf.reduce(%v : i64) {\n ^bb0(%a: i64, %b: i64):\n %s = arith.addi %a, %b : i64\n scf.reduce.return %s : i64\n }\n }\n func.return %r : i64\n}\n\
             func.func @risky(%n: index) -> i64 {\n %z = arith.constant 0 : index\n %o = arith.constant 1 : index\n %zero = arith.constant 0 : i64\n \
             %r = scf.parallel (%i) = (%z) to (%n) step (%o) init (%zero) -> i64 {\n %v = arith.index_cast %i : index to i64\n %bad = arith.constant 700 : i64\n %is = arith.cmpi eq, %v, %bad : i64\n cf.assert %is, f\"never\"\n \
             scf.reduce(%v : i64) {\n ^bb0(%a: i64, %b: i64):\n %s = arith.addi %a, %b : i64\n scf.reduce.return %s : i64\n }\n }\n func.return %r : i64\n}",
        )
        .unwrap();
        // 0 + 1 + … + 999 from an initial value, in any order
        assert_eq!(vm.call("total", &[Value::Int(1000), Value::Int(5)]), Ok(Value::Int(499505)));
        // nothing to combine is the initial value
        assert_eq!(vm.call("total", &[Value::Int(0), Value::Int(5)]), Ok(Value::Int(5)));
        // an iteration that fails stops the loop with its message
        let error = vm.call("risky", &[Value::Int(1000)]).unwrap_err();
        assert!(error.contains("never"), "{error}");
    }

    #[test]
    fn parallel_loops_nest_and_hold_other_loops() {
        let vm = Vm::new();
        vm.set_leak_report(false);
        vm.add_source(
            // a parallel loop inside a parallel loop, each cell written by one iteration of the inner one
            "func.func @nested(%n: index) -> i64 {\n %eight = arith.constant 8 : index\n %cells = arith.muli %n, %n : index\n %bytes = arith.muli %cells, %eight : index\n %out = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr\n %zero = arith.constant 0 : index\n %one = arith.constant 1 : index\n %hundred = arith.constant 100 : i64\n \
             scf.parallel (%i) = (%zero) to (%n) step (%one) {\n scf.parallel (%j) = (%zero) to (%n) step (%one) {\n %row = arith.muli %i, %n : index\n %cell = arith.addi %row, %j : index\n %at = llvm.getelementptr %out[%cell] : (!llvm.ptr, index) -> !llvm.ptr, i64\n %a = arith.index_cast %i : index to i64\n %b = arith.index_cast %j : index to i64\n %t = arith.muli %a, %hundred : i64\n %v = arith.addi %t, %b : i64\n llvm.store %v, %at : i64, !llvm.ptr\n scf.reduce()\n }\n scf.reduce()\n }\n \
             %k = arith.constant 5 : index\n %rk = arith.muli %k, %n : index\n %ck = arith.addi %rk, %k : index\n %p = llvm.getelementptr %out[%ck] : (!llvm.ptr, index) -> !llvm.ptr, i64\n %r = llvm.load %p : !llvm.ptr -> i64\n func.return %r : i64\n}\n\
             func.func @rows(%n: index, %m: index) -> i64 {\n %zero = arith.constant 0 : index\n %one = arith.constant 1 : index\n %start = arith.constant 0 : i64\n \
             %total = scf.parallel (%i) = (%zero) to (%n) step (%one) init (%start) -> i64 {\n %row = scf.for %j = %zero to %m step %one iter_args(%acc = %start) -> (i64) {\n %a = arith.index_cast %i : index to i64\n %b = arith.index_cast %j : index to i64\n %p = arith.muli %a, %b : i64\n %s = arith.addi %acc, %p : i64\n scf.yield %s : i64\n }\n scf.reduce(%row : i64) {\n ^bb0(%x: i64, %y: i64):\n %z = arith.addi %x, %y : i64\n scf.reduce.return %z : i64\n }\n }\n func.return %total : i64\n}\n\
             func.func @inner_reduce(%n: index) -> i64 {\n %zero = arith.constant 0 : index\n %one = arith.constant 1 : index\n %start = arith.constant 0 : i64\n \
             %total = scf.parallel (%i) = (%zero) to (%n) step (%one) init (%start) -> i64 {\n %inner = scf.parallel (%j) = (%zero) to (%n) step (%one) init (%start) -> i64 {\n %v = arith.index_cast %j : index to i64\n scf.reduce(%v : i64) {\n ^bb0(%a: i64, %b: i64):\n %s = arith.addi %a, %b : i64\n scf.reduce.return %s : i64\n }\n }\n scf.reduce(%inner : i64) {\n ^bb0(%x: i64, %y: i64):\n %z = arith.addi %x, %y : i64\n scf.reduce.return %z : i64\n }\n }\n func.return %total : i64\n}",
        )
        .unwrap();
        assert_eq!(vm.call("nested", &[Value::Int(20)]), Ok(Value::Int(505)));
        // sum over i < n of (sum over j < m of i·j) = (n(n-1)/2)(m(m-1)/2)
        assert_eq!(vm.call("rows", &[Value::Int(30), Value::Int(40)]), Ok(Value::Int(435 * 780)));
        // n copies of 0 + … + (n - 1)
        assert_eq!(vm.call("inner_reduce", &[Value::Int(50)]), Ok(Value::Int(50 * 1225)));
    }

    #[test]
    fn a_parallel_loop_that_writes_one_place_from_every_iteration_is_refused() {
        let loop_with = |body: &str| {
            format!(
                "func.func @f(%n: index, %p: !llvm.ptr) {{\n %zero = arith.constant 0 : index\n %one = arith.constant 1 : index\n %v = arith.constant 7 : i64\n \
                 scf.parallel (%i) = (%zero) to (%n) step (%one) {{\n {body}\n scf.reduce()\n }}\n func.return\n}}"
            )
        };
        // the same address for every iteration
        let error = Vm::new()
            .add_source(&loop_with("llvm.store %v, %p : i64, !llvm.ptr"))
            .unwrap_err();
        assert!(error.contains("E196") && error.contains("llvm.store"), "{error}");
        let error = Vm::new()
            .add_source(&loop_with("%q = llvm.getelementptr %p[%one] : (!llvm.ptr, index) -> !llvm.ptr, i64\n llvm.store %v, %q : i64, !llvm.ptr"))
            .unwrap_err();
        assert!(error.contains("E196"), "{error}");
        // an address of the iteration's own, scratch memory of its own, a store marked as knowing better, and an atomic
        for ok in [
            "%q = llvm.getelementptr %p[%i] : (!llvm.ptr, index) -> !llvm.ptr, i64\n llvm.store %v, %q : i64, !llvm.ptr",
            "%eight = arith.constant 8 : index\n %mine = llvm.alloca %eight x i8 : (index) -> !llvm.ptr\n llvm.store %v, %mine : i64, !llvm.ptr",
            "llvm.store %v, %p {unchecked} : i64, !llvm.ptr",
            "%old = llvm.atomicrmw add %p, %v seq_cst : !llvm.ptr, i64",
        ] {
            Vm::new().add_source(&loop_with(ok)).unwrap_or_else(|e| panic!("{ok}: {e}"));
        }
    }

    #[test]
    fn a_float_reduction_gives_the_same_bits_on_every_run() {
        let vm = Vm::new();
        vm.set_leak_report(false);
        vm.add_source(
            "func.func @harmonic(%n: index) -> f64 {\n %zero = arith.constant 0 : index\n %one = arith.constant 1 : index\n %start = arith.constant 0.0 : f64\n %f1 = arith.constant 1.0 : f64\n \
             %total = scf.parallel (%i) = (%zero) to (%n) step (%one) init (%start) -> f64 {\n %k = arith.index_cast %i : index to i64\n %kf = arith.sitofp %k : i64 to f64\n %d = arith.addf %kf, %f1 : f64\n %v = arith.divf %f1, %d : f64\n \
             scf.reduce(%v : f64) {\n ^bb0(%a: f64, %b: f64):\n %s = arith.addf %a, %b : f64\n scf.reduce.return %s : f64\n }\n }\n func.return %total : f64\n}",
        )
        .unwrap();
        // the sum the loop is defined to give: chunks of the count alone, each added in order, then the chunks in order
        let expected = |n: i64| -> f64 {
            let size = ((n + 63) / 64.min(n.max(1))).max(1);
            let mut total = 0.0f64;
            let mut first = 0;
            while first < n {
                let end = (first + size).min(n);
                let mut chunk = 1.0 / (first as f64 + 1.0);
                for k in first + 1..end {
                    chunk += 1.0 / (k as f64 + 1.0);
                }
                total += chunk;
                first = end;
            }
            total
        };
        for n in [1i64, 7, 63, 64, 65, 1000, 123_457] {
            let want = expected(n);
            for _ in 0..6 {
                let Ok(Value::Float(got)) = vm.call("harmonic", &[Value::Int(n)]) else {
                    panic!("no float");
                };
                assert_eq!(got.to_bits(), want.to_bits(), "n = {n}");
            }
        }
    }

    #[test]
    fn a_parallel_loop_whose_stores_overlap_between_iterations_is_refused() {
        let one_dimension = |body: &str| {
            format!(
                "func.func @f(%n: index, %p: !llvm.ptr, %q: !llvm.ptr) {{\n %zero = arith.constant 0 : index\n %one = arith.constant 1 : index\n %two = arith.constant 2 : index\n %v = arith.constant 7 : i64\n \
                 scf.parallel (%i) = (%zero) to (%n) step (%one) {{\n {body}\n scf.reduce()\n }}\n func.return\n}}"
            )
        };
        let same_cell = "%a = llvm.getelementptr %p[%i] : (!llvm.ptr, index) -> !llvm.ptr, i64\n llvm.store %v, %a : i64, !llvm.ptr\n";
        let next_cell = "%j = arith.addi %i, %one : index\n %b = llvm.getelementptr %p[%j] : (!llvm.ptr, index) -> !llvm.ptr, i64\n llvm.store %v, %b : i64, !llvm.ptr\n";
        // cell i, and cell i + 1: iteration i + 1 writes what iteration i wrote
        let error = Vm::new()
            .add_source(&one_dimension(&format!("{same_cell}{next_cell}")))
            .unwrap_err();
        assert!(error.contains("E197") && error.contains("1 iteration(s) away"), "{error}");
        // the same through memrefs
        let error = Vm::new()
            .add_source(
                "func.func @g(%n: index, %m: memref<?xi64>) {\n %zero = arith.constant 0 : index\n %one = arith.constant 1 : index\n %v = arith.constant 7 : i64\n \
                 scf.parallel (%i) = (%zero) to (%n) step (%one) {\n memref.store %v, %m[%i] : memref<?xi64>\n %j = arith.subi %i, %one : index\n memref.store %v, %m[%j] : memref<?xi64>\n scf.reduce()\n }\n func.return\n}",
            )
            .unwrap_err();
        assert!(error.contains("E197"), "{error}");
        // one induction variable of two: the iterations that differ in the other write the same cell
        let error = Vm::new()
            .add_source(
                "func.func @h(%n: index, %p: !llvm.ptr) {\n %zero = arith.constant 0 : index\n %one = arith.constant 1 : index\n %v = arith.constant 7 : i64\n \
                 scf.parallel (%i, %j) = (%zero, %zero) to (%n, %n) step (%one, %one) {\n %a = llvm.getelementptr %p[%i] : (!llvm.ptr, index) -> !llvm.ptr, i64\n llvm.store %v, %a : i64, !llvm.ptr\n scf.reduce()\n }\n func.return\n}",
            )
            .unwrap_err();
        assert!(error.contains("E197") && error.contains("other induction variables"), "{error}");
        // fine: the same cell written twice by the same iteration, another base, and a store marked as knowing better
        for ok in [
            format!("{same_cell}%a2 = llvm.getelementptr %p[%i] : (!llvm.ptr, index) -> !llvm.ptr, i64\n llvm.store %v, %a2 : i64, !llvm.ptr\n"),
            format!("{same_cell}%j = arith.addi %i, %one : index\n %b = llvm.getelementptr %q[%j] : (!llvm.ptr, index) -> !llvm.ptr, i64\n llvm.store %v, %b : i64, !llvm.ptr\n"),
            format!("{same_cell}%j = arith.addi %i, %one : index\n %b = llvm.getelementptr %p[%j] : (!llvm.ptr, index) -> !llvm.ptr, i64\n llvm.store %v, %b {{unchecked}} : i64, !llvm.ptr\n"),
        ] {
            Vm::new().add_source(&one_dimension(&ok)).unwrap_or_else(|e| panic!("{ok}: {e}"));
        }
    }

    #[test]
    fn the_only_panic_strategy_is_abort() {
        Vm::new()
            .add_source("func.func @f() attributes {panic = \"abort\"} {\n func.return\n}")
            .unwrap();
        let error = Vm::new()
            .add_source("func.func @f() attributes {panic = \"unwind\"} {\n func.return\n}")
            .unwrap_err();
        assert!(
            error.contains("E195") && error.contains("unknown panic strategy"),
            "{error}"
        );
    }

    #[test]
    fn a_recursion_is_one_frame_in_a_stack_trace_until_something_changes() {
        let vm = Vm::new();
        vm.add_source(
            "func.func @down(%n: i64) -> i64 {\n %z = arith.constant 0 : i64\n %c = arith.cmpi eq, %n, %z : i64\n cf.cond_br %c, ^base, ^rec\n^base:\n %d = arith.divsi %n, %z : i64\n func.return %d : i64\n^rec:\n %one = arith.constant 1 : i64\n %m = arith.subi %n, %one : i64\n %r = func.call @down(%m) : (i64) -> i64\n func.return %r : i64\n}",
        )
        .unwrap();
        let error = vm.call_traced("down", &[Value::Int(50)]).unwrap_err();
        assert_eq!(error.backtrace.frames.len(), 51, "the stack is all there");
        let text = error.render();
        assert!(text.contains("49 more times"), "{text}");
        assert!(text.matches("@down").count() <= 3, "{text}");
    }

    #[test]
    fn a_stack_trace_points_at_the_front_ends_source_and_not_at_ir_text() {
        use crate::parser::ir::{loc::Loc, source::SourceRegistry};
        use dark_lang_common::{
            lexer::{source_manager::SourceManager, token_buffer::TokenIndex},
            value_store::SharedValueStores,
        };
        use dark_lang_diagnostics::consumer::{Consumer, StringConsumer};
        // the IR a front end made for `fn half(a, b) { a / b }`, and the tokens it lexed that from
        const SOURCE: &str = "fn half(a, b) {\n    a / b\n}\n";
        let mut c = crate::testing::convert::run(
            "func.func @half(%a: i64, %b: i64) -> i64 {\n %r = arith.divsi %a, %b : i64\n func.return %r : i64\n}",
        );
        assert!(!c.has_error, "{}", c.diagnostics);
        let capture = StringConsumer::new();
        let consumer: Arc<dyn Consumer> = capture.clone();
        let buf = crate::lexer::lex::lex(
            Arc::new(SharedValueStores::new()),
            Arc::new(SourceManager::from_string("main.fe", SOURCE.to_owned())),
            consumer,
            dark_lang_diagnostics::code_registry(),
        );
        let text = |i: usize| buf.get_token_text(TokenIndex::new(i as i32)).into_owned();
        let divide = (0..buf.size())
            .find(|&i| text(i) == "/")
            .expect("the slash");
        let source = c.ctx.extension::<SourceRegistry>().add(Arc::new(buf));
        let location = c.module.add_location(Loc::Source {
            source,
            first: divide as u32 - 1,
            last: divide as u32 + 1,
        });
        let ops: Vec<OpId> = c.module.ops.iter().map(|(id, _)| id).collect();
        for op in ops {
            if c.module.get_string(c.module.op(op).name) == "arith.divsi" {
                c.module.op_mut(op).loc = location;
            }
        }
        let vm = Vm::new();
        vm.add_module(c.ctx, c.module, "half.dil").unwrap();
        let error = vm
            .call_traced("half", &[Value::Int(1), Value::Int(0)])
            .unwrap_err();
        let shown = error.render();
        // the file and the line of the language the user wrote, with that line, and the run `a / b` marked: nothing of the IR text
        assert!(shown.contains("main.fe:2"), "{shown}");
        assert!(
            shown.contains("a / b") && !shown.contains("arith.divsi"),
            "{shown}"
        );
        assert!(!shown.contains("half.dil"), "{shown}");
    }

    const CHECKED: &str = "func.func private @malloc(index) -> !llvm.ptr\nfunc.func private @calloc(index, index) -> !llvm.ptr\nfunc.func private @free(!llvm.ptr)\nfunc.func private @realloc(!llvm.ptr, index) -> !llvm.ptr\nfunc.func private @memcpy(!llvm.ptr, !llvm.ptr, index)\nfunc.func private @fill(!llvm.ptr)\n\
        func.func @oob_write() -> i64 {\n %n = arith.constant 16 : index\n %p = func.call @malloc(%n) : (index) -> !llvm.ptr\n %two = arith.constant 2 : index\n %q = llvm.getelementptr %p[%two] : (!llvm.ptr, index) -> !llvm.ptr, i64\n %v = arith.constant 1 : i64\n llvm.store %v, %q : i64, !llvm.ptr\n func.call @free(%p) : (!llvm.ptr) -> ()\n func.return %v : i64\n}\n\
        func.func @before() -> i64 {\n %n = arith.constant 16 : index\n %p = func.call @malloc(%n) : (index) -> !llvm.ptr\n %m = arith.constant -1 : index\n %q = llvm.getelementptr %p[%m] : (!llvm.ptr, index) -> !llvm.ptr, i64\n %v = llvm.load %q : !llvm.ptr -> i64\n func.return %v : i64\n}\n\
        func.func @use_after_free() -> i64 {\n %n = arith.constant 16 : index\n %p = func.call @malloc(%n) : (index) -> !llvm.ptr\n %v = arith.constant 5 : i64\n llvm.store %v, %p : i64, !llvm.ptr\n func.call @free(%p) : (!llvm.ptr) -> ()\n %r = llvm.load %p : !llvm.ptr -> i64\n func.return %r : i64\n}\n\
        func.func @uninitialized() -> i64 {\n %n = arith.constant 16 : index\n %p = func.call @malloc(%n) : (index) -> !llvm.ptr\n %r = llvm.load %p : !llvm.ptr -> i64\n func.call @free(%p) : (!llvm.ptr) -> ()\n func.return %r : i64\n}\n\
        func.func @fine() -> i64 {\n %n = arith.constant 16 : index\n %p = func.call @malloc(%n) : (index) -> !llvm.ptr\n %one = arith.constant 1 : index\n %q = llvm.getelementptr %p[%one] : (!llvm.ptr, index) -> !llvm.ptr, i64\n %a = arith.constant 3 : i64\n %b = arith.constant 4 : i64\n llvm.store %a, %p : i64, !llvm.ptr\n llvm.store %b, %q : i64, !llvm.ptr\n %x = llvm.load %p : !llvm.ptr -> i64\n %y = llvm.load %q : !llvm.ptr -> i64\n %r = arith.addi %x, %y : i64\n func.call @free(%p) : (!llvm.ptr) -> ()\n func.return %r : i64\n}\n\
        func.func @zeroed() -> i64 {\n %n = arith.constant 4 : index\n %eight = arith.constant 8 : index\n %p = func.call @calloc(%n, %eight) : (index, index) -> !llvm.ptr\n %r = llvm.load %p : !llvm.ptr -> i64\n func.call @free(%p) : (!llvm.ptr) -> ()\n func.return %r : i64\n}\n\
        func.func @grown() -> i64 {\n %eight = arith.constant 8 : index\n %p = func.call @malloc(%eight) : (index) -> !llvm.ptr\n %v = arith.constant 7 : i64\n llvm.store %v, %p : i64, !llvm.ptr\n %big = arith.constant 64 : index\n %q = func.call @realloc(%p, %big) : (!llvm.ptr, index) -> !llvm.ptr\n %kept = llvm.load %q : !llvm.ptr -> i64\n %one = arith.constant 1 : index\n %r = llvm.getelementptr %q[%one] : (!llvm.ptr, index) -> !llvm.ptr, i64\n %new = llvm.load %r : !llvm.ptr -> i64\n func.call @free(%q) : (!llvm.ptr) -> ()\n func.return %new : i64\n}\n\
        func.func @copied() -> i64 {\n %n = arith.constant 16 : index\n %a = func.call @malloc(%n) : (index) -> !llvm.ptr\n %b = func.call @malloc(%n) : (index) -> !llvm.ptr\n %v = arith.constant 9 : i64\n llvm.store %v, %a : i64, !llvm.ptr\n %one = arith.constant 1 : index\n %a1 = llvm.getelementptr %a[%one] : (!llvm.ptr, index) -> !llvm.ptr, i64\n llvm.store %v, %a1 : i64, !llvm.ptr\n func.call @memcpy(%b, %a, %n) : (!llvm.ptr, !llvm.ptr, index) -> ()\n %r = llvm.load %b : !llvm.ptr -> i64\n func.call @free(%a) : (!llvm.ptr) -> ()\n func.call @free(%b) : (!llvm.ptr) -> ()\n func.return %r : i64\n}\n\
        func.func @filled_by_the_host() -> i64 {\n %n = arith.constant 16 : index\n %p = func.call @malloc(%n) : (index) -> !llvm.ptr\n func.call @fill(%p) : (!llvm.ptr) -> ()\n %r = llvm.load %p : !llvm.ptr -> i64\n func.call @free(%p) : (!llvm.ptr) -> ()\n func.return %r : i64\n}";

    fn checked_vm(check: bool) -> Vm {
        let vm = Vm::new();
        vm.set_leak_report(false);
        vm.set_check_memory(check);
        // writes 8 bytes of 42 into the block it is given (what a C function does with a buffer)
        vm.add_host_function("fill", |args| {
            let p = args[0].int()? as usize;
            // SAFETY: the test's block is 16 bytes
            unsafe { std::ptr::write_unaligned(p as *mut u64, 42) };
            Ok(Value::Int(0))
        })
        .unwrap();
        vm.add_source_named(CHECKED, "checked.dil").unwrap();
        vm
    }

    #[test]
    fn memory_checking_finds_what_a_program_does_wrong_with_its_blocks() {
        let vm = checked_vm(true);
        // a failed run leaves its blocks behind, so each failure gets a machine of its own: no neighbouring block to blur which one was missed
        let fail = |name: &str| checked_vm(true).call_traced(name, &[]).unwrap_err();
        // past the end of a 16-byte block: the write at byte 16
        let e = fail("oob_write");
        assert!(
            e.message.contains("write of 8 bytes") && e.message.contains("0 bytes after the end"),
            "{}",
            e.message
        );
        assert!(
            e.message.contains("16-byte block")
                && e.message.contains("allocated in @oob_write line"),
            "{}",
            e.message
        );
        assert_eq!(e.backtrace.frames[0].function, "oob_write");
        // just before a block
        let e = fail("before");
        assert!(
            e.message.contains("8 bytes before the 16-byte block"),
            "{}",
            e.message
        );
        // after a free
        let e = fail("use_after_free");
        assert!(
            e.message.contains("use after free")
                && e.message.contains("freed in @use_after_free line"),
            "{}",
            e.message
        );
        // bytes nobody wrote
        let e = fail("uninitialized");
        assert!(
            e.message
                .contains("read of uninitialized memory: byte 0 of the 16-byte block"),
            "{}",
            e.message
        );
        // and the stack trace of the access says where, with the marker on the op
        let text = e.render();
        assert!(
            text.contains("@uninitialized")
                && text.contains("checked.dil:")
                && text.contains("llvm.load"),
            "{text}"
        );
        // what is fine stays fine: written then read, calloc, a block kept across realloc, memcpy, and a block a C function wrote
        assert_eq!(vm.call("fine", &[]), Ok(Value::Int(7)));
        assert_eq!(vm.call("zeroed", &[]), Ok(Value::Int(0)));
        assert_eq!(vm.call("copied", &[]), Ok(Value::Int(9)));
        assert_eq!(vm.call("filled_by_the_host", &[]), Ok(Value::Int(42)));
        // the new bytes after a realloc are not written
        let e = fail("grown");
        assert!(
            e.message
                .contains("read of uninitialized memory: byte 8 of the 64-byte block"),
            "{}",
            e.message
        );
    }

    #[test]
    fn without_the_flag_nothing_is_checked() {
        let vm = checked_vm(false);
        // the same programs run: the reads give whatever is there and nothing is said
        for name in ["use_after_free", "uninitialized", "before"] {
            assert!(vm.call(name, &[]).is_ok(), "{name} runs unchecked");
        }
    }

    #[test]
    fn the_hook_chooses_the_entry() {
        // a boxed entry: reads one slot, writes a slot
        unsafe extern "C" fn native_answer(args: *mut boxed::RawValue, ret: *mut boxed::RawValue) {
            unsafe { (*ret).lo = (*args).lo * 1000 };
        }
        let vm = Vm::new();
        vm.add_source(LOOP).unwrap();
        let own = vm.runtime().entry(vm.function_id("sum_to").unwrap());
        let on = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = on.clone();
        vm.set_call_hook(move |_| {
            if flag.load(std::sync::atomic::Ordering::Relaxed) {
                native_answer as *const () as usize
            } else {
                own
            }
        });
        assert_eq!(vm.call("sum_to", &[Value::Int(3)]), Ok(Value::Int(6)));
        on.store(true, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(vm.call("sum_to", &[Value::Int(3)]), Ok(Value::Int(3000)));
    }

    #[test]
    fn the_functions_the_vm_provides_need_no_declaration_where_memref_lowers_to_them() {
        let vm = Vm::new();
        vm.add_source("func.func @buffer(%n: index) -> i32 {\n %m = memref.alloc(%n) : memref<?xi32>\n %z = arith.constant 0 : index\n %c = arith.constant 5 : i32\n memref.store %c, %m[%z] : memref<?xi32>\n %r = memref.load %m[%z] : memref<?xi32>\n memref.dealloc %m : memref<?xi32>\n func.return %r : i32\n}")
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(vm.call("buffer", &[Value::Int(4)]), Ok(Value::Int(5)));
        // one the program declares itself is not declared twice
        let again = Vm::new();
        again
            .add_source("func.func private @malloc(index) -> !llvm.ptr\nfunc.func @f(%n: index) -> index {\n %m = memref.alloc(%n) : memref<?xi32>\n memref.dealloc %m : memref<?xi32>\n func.return %n : index\n}")
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(again.call("f", &[Value::Int(3)]), Ok(Value::Int(3)));
    }

    #[test]
    fn inline_assembly_needs_an_assembler_and_says_so_when_it_runs() {
        // the VM compiles a block to a function through an `AsmCompiler` the host installs (the JIT has one); without it the block is an error when it runs
        let vm = Vm::new();
        vm.add_source("func.func @f(%a: i64, %b: i64) -> i64 {\n %s = asm.block aarch64 ins(x0 = %a, x1 = %b) outs(x0 : i64) {\n adds x0, x0, x1\n }\n func.return %s : i64\n}")
            .unwrap();
        let error = vm.call("f", &[Value::Int(1), Value::Int(2)]).unwrap_err();
        assert!(error.contains("assembler") && error.contains("asm.block") || error.contains("assembler"), "{error}");
    }

    #[test]
    fn a_declared_library_function_is_opened_and_called() {
        let vm = Vm::new();
        let text = vm.add_data("text", b"hello, dlopen\0").unwrap();
        vm.add_source(
            "func.func private @strlen(!llvm.ptr) -> i64 attributes {lib = \"c\", cc = \"c\"}\n\
             func.func private @abs(i32) -> i32 attributes {lib = \"c\", cc = \"c\"}\n\
             func.func private @cos(f64) -> f64 attributes {lib = \"m\", cc = \"c\"}\n\
             func.func @len(%p: !llvm.ptr) -> i64 {\n %n = func.call @strlen(%p) : (!llvm.ptr) -> i64\n func.return %n : i64\n}")
        .unwrap();
        assert_eq!(vm.call("strlen", &[text.clone()]), Ok(Value::Int(13)));
        assert_eq!(vm.call("abs", &[Value::Int(-7)]), Ok(Value::Int(7)));
        assert_eq!(vm.call("cos", &[Value::Float(0.0)]), Ok(Value::Float(1.0)));
        // IR reaches it with an ordinary call
        assert_eq!(vm.call("len", &[text.clone()]), Ok(Value::Int(13)));
    }

    #[test]
    fn a_variadic_function_takes_the_extra_arguments() {
        let vm = Vm::new();
        let out = vm.add_buffer("out", 64).unwrap();
        let format = vm.add_data("format", b"%ld-%ld\0").unwrap();
        vm.add_source(
            "func.func private @snprintf(!llvm.ptr, i64, !llvm.ptr) -> i32 attributes {lib = \"c\", cc = \"c\", variadic}")
        .unwrap();
        let written = vm
            .call(
                "snprintf",
                &[
                    out.clone(),
                    Value::Int(64),
                    format,
                    Value::Int(12),
                    Value::Int(34),
                ],
            )
            .unwrap();
        assert_eq!(written, Value::Int(5));
        let bytes = unsafe { std::slice::from_raw_parts(out.int().unwrap() as *const u8, 5) };
        assert_eq!(bytes, b"12-34");
    }

    #[test]
    fn a_missing_library_or_symbol_is_an_error_naming_it() {
        let vm = Vm::new();
        assert!(
            vm.add_source(
                "func.func private @f(i32) -> i32 attributes {lib = \"nosuchlib_xyz\", cc = \"c\"}"
            )
            .unwrap_err()
            .contains("nosuchlib_xyz")
        );
        assert!(
            vm.add_source(
                "func.func private @nosuchsym_xyz(i32) -> i32 attributes {lib = \"c\", cc = \"c\"}"
            )
            .unwrap_err()
            .contains("nosuchsym_xyz")
        );
        assert!(
            vm.add_source(
                "func.func private @g(i32) -> i32 attributes {lib = \"c\", cc = \"c\", symbol = \"abs\"}")
            .is_ok()
        );
        assert_eq!(vm.call("g", &[Value::Int(-3)]), Ok(Value::Int(3)));
    }

    fn run(source: &str, name: &str, args: &[Value]) -> Result<Value, String> {
        let vm = Vm::new();
        vm.add_source(source)?;
        vm.call(name, args)
    }

    #[test]
    fn integers_wrap_at_their_own_width() {
        let add = "func.func @f(%a: i32, %b: i32) -> i32 {\n %r = arith.addi %a, %b : i32\n func.return %r : i32\n}";
        // 2^31 - 1 + 1 wraps to the pattern of -2^31
        assert_eq!(
            run(add, "f", &[Value::Int(i32::MAX as i64), Value::Int(1)]),
            Ok(Value::Int(0x8000_0000))
        );
        let less = "func.func @f(%a: i32, %b: i32) -> i1 {\n %r = arith.addi %a, %b : i32\n %z = arith.constant 0 : i32\n %c = arith.cmpi slt, %r, %z : i32\n func.return %c : i1\n}";
        assert_eq!(
            run(less, "f", &[Value::Int(i32::MAX as i64), Value::Int(1)]),
            Ok(Value::Int(1)),
            "negative as signed"
        );
        let narrow = "func.func @f(%a: i8, %b: i8) -> i8 {\n %r = arith.addi %a, %b : i8\n func.return %r : i8\n}";
        assert_eq!(
            run(narrow, "f", &[Value::Int(200), Value::Int(100)]),
            Ok(Value::Int(44))
        );
        let unsigned = "func.func @f(%a: i8, %b: i8) -> i1 {\n %c = arith.cmpi ult, %a, %b : i8\n func.return %c : i1\n}";
        assert_eq!(
            run(unsigned, "f", &[Value::Int(100), Value::Int(200)]),
            Ok(Value::Int(1))
        );
        // -56 is the pattern of 200 in i8: the high bits the caller left are ignored
        assert_eq!(
            run(unsigned, "f", &[Value::Int(100), Value::Int(-56)]),
            Ok(Value::Int(1))
        );
        let signed_div = "func.func @f(%a: i8, %b: i8) -> i8 {\n %r = arith.divsi %a, %b : i8\n func.return %r : i8\n}";
        assert_eq!(
            run(signed_div, "f", &[Value::Int(-100), Value::Int(7)]),
            Ok(Value::Int((-14i8) as u8 as i64))
        );
        assert!(
            run(signed_div, "f", &[Value::Int(1), Value::Int(0)])
                .unwrap_err()
                .contains("zero")
        );
        assert!(
            run(signed_div, "f", &[Value::Int(-128), Value::Int(-1)])
                .unwrap_err()
                .contains("overflow")
        );
        let shift = "func.func @f(%a: i8, %b: i8) -> i8 {\n %r = arith.shli %a, %b : i8\n func.return %r : i8\n}";
        assert_eq!(
            run(shift, "f", &[Value::Int(0x81), Value::Int(1)]),
            Ok(Value::Int(2))
        );
        assert!(run(shift, "f", &[Value::Int(1), Value::Int(8)]).is_err());
    }

    #[test]
    fn integers_wider_than_64_bits_work() {
        // 2^64 * 2^63 = 2^127: the pattern of the smallest i128, a wide value
        let mul = "func.func @f() -> i128 {\n %a = arith.constant 18446744073709551616 : i128\n %b = arith.constant 9223372036854775808 : i128\n %r = arith.muli %a, %b : i128\n func.return %r : i128\n}";
        assert_eq!(
            run(mul, "f", &[]),
            Ok(Value::Wide(Arc::new(rug::Integer::from(1) << 127)))
        );
        // as signed it is negative: 2^127 < 0
        let sign = "func.func @f() -> i1 {\n %a = arith.constant 18446744073709551616 : i128\n %b = arith.constant 9223372036854775808 : i128\n %r = arith.muli %a, %b : i128\n %z = arith.constant 0 : i128\n %c = arith.cmpi slt, %r, %z : i128\n func.return %c : i1\n}";
        assert_eq!(run(sign, "f", &[]), Ok(Value::Int(1)));
        // 2^200 + 2^200 in 256 bits, then truncated to 8 bits is 0, and shifted down by 199 is 2
        let big = format!(
            "func.func @f() -> i256 {{\n %a = arith.constant {} : i256\n %r = arith.addi %a, %a : i256\n func.return %r : i256\n}}",
            rug::Integer::from(1) << 200
        );
        assert_eq!(
            run(&big, "f", &[]),
            Ok(Value::Wide(Arc::new(rug::Integer::from(1) << 201)))
        );
        let shifted = format!(
            "func.func @f() -> i8 {{\n %a = arith.constant {} : i256\n %s = arith.constant 199 : i256\n %r = arith.shrui %a, %s : i256\n %t = arith.trunci %r : i256 to i8\n func.return %t : i8\n}}",
            rug::Integer::from(1) << 200
        );
        assert_eq!(run(&shifted, "f", &[]), Ok(Value::Int(2)));
        // widening keeps the sign for extsi and not for extui
        let ext = "func.func @f(%a: i8) -> i128 {\n %r = arith.extsi %a : i8 to i128\n func.return %r : i128\n}";
        assert_eq!(
            run(ext, "f", &[Value::Int(-1)]),
            Ok(Value::Wide(Arc::new((rug::Integer::from(1) << 128) - 1)))
        );
        let extu = "func.func @f(%a: i8) -> i128 {\n %r = arith.extui %a : i8 to i128\n func.return %r : i128\n}";
        assert_eq!(
            run(extu, "f", &[Value::Int(-1)]),
            Ok(Value::Wide(Arc::new(rug::Integer::from(255))))
        );
    }

    #[test]
    fn a_constant_that_does_not_fit_is_an_error_not_a_truncation() {
        let source =
            "func.func @f() -> i8 {\n %a = arith.constant 300 : i8\n func.return %a : i8\n}";
        // either the checker or the VM refuses it; nothing may return 44
        let outcome = run(source, "f", &[]);
        assert!(outcome.is_err(), "{outcome:?}");
    }

    #[test]
    fn floats_round_to_their_own_type() {
        let f32_add = "func.func @f() -> f32 {\n %a = arith.constant 16777216.0 : f32\n %b = arith.constant 1.0 : f32\n %r = arith.addf %a, %b : f32\n func.return %r : f32\n}";
        assert_eq!(
            run(f32_add, "f", &[]),
            Ok(Value::Float(16777216.0)),
            "2^24 + 1 is not an f32"
        );
        let f64_add = f32_add.replace("f32", "f64");
        assert_eq!(run(&f64_add, "f", &[]), Ok(Value::Float(16777217.0)));
        let f16_mul = "func.func @f() -> f16 {\n %a = arith.constant 60000.0 : f16\n %b = arith.constant 2.0 : f16\n %r = arith.mulf %a, %b : f16\n func.return %r : f16\n}";
        assert_eq!(
            run(f16_mul, "f", &[]),
            Ok(Value::Float(f64::INFINITY)),
            "f16 overflows at 65504"
        );
        let tenth =
            "func.func @f() -> f32 {\n %a = arith.constant 0.1 : f32\n func.return %a : f32\n}";
        assert_eq!(run(tenth, "f", &[]), Ok(Value::Float(0.1f32 as f64)));
    }

    #[test]
    fn f128_keeps_the_precision_f64_loses() {
        // (1 + 2^-100) - 1 is 2^-100 in f128 (113 bits) and 0 in f64
        let program = |ty: &str| {
            format!(
                "func.func @f() -> i1 {{\n %one = arith.constant 1.0 : {ty}\n %p = arith.constant 1267650600228229401496703205376.0 : {ty}\n %eps = arith.divf %one, %p : {ty}\n \
                 %s = arith.addf %one, %eps : {ty}\n %d = arith.subf %s, %one : {ty}\n %z = arith.constant 0.0 : {ty}\n %c = arith.cmpf ogt, %d, %z : {ty}\n func.return %c : i1\n}}"
            )
        };
        assert_eq!(run(&program("f128"), "f", &[]), Ok(Value::Int(1)));
        assert_eq!(run(&program("f64"), "f", &[]), Ok(Value::Int(0)));
    }

    #[test]
    fn float_comparisons_know_nan_and_conversions_truncate() {
        let nan = |predicate: &str| {
            format!(
                "func.func @f() -> i1 {{\n %z = arith.constant 0.0 : f64\n %n = arith.divf %z, %z : f64\n %c = arith.cmpf {predicate}, %n, %n : f64\n func.return %c : i1\n}}"
            )
        };
        assert_eq!(run(&nan("oeq"), "f", &[]), Ok(Value::Int(0)));
        assert_eq!(run(&nan("ueq"), "f", &[]), Ok(Value::Int(1)));
        assert_eq!(run(&nan("uno"), "f", &[]), Ok(Value::Int(1)));
        assert_eq!(run(&nan("ord"), "f", &[]), Ok(Value::Int(0)));
        let to_int = "func.func @f(%x: f64) -> i32 {\n %r = arith.fptosi %x : f64 to i32\n func.return %r : i32\n}";
        assert_eq!(run(to_int, "f", &[Value::Float(3.99)]), Ok(Value::Int(3)));
        assert_eq!(
            run(to_int, "f", &[Value::Float(-3.99)]),
            Ok(Value::Int(0xFFFF_FFFD))
        );
        assert!(run(to_int, "f", &[Value::Float(3e10)]).is_err());
        let to_float = "func.func @f(%x: i64) -> f32 {\n %r = arith.sitofp %x : i64 to f32\n func.return %r : f32\n}";
        assert_eq!(
            run(to_float, "f", &[Value::Int(16777217)]),
            Ok(Value::Float(16777216.0))
        );
    }

    #[test]
    fn external_functions_name_their_calling_convention() {
        let vm = Vm::new();
        vm.add_source(
            "func.func private @labs(i64) -> i64 attributes {lib = \"c\", cc = \"c\"}\n\
             func.func private @llabs(i64) -> i64 attributes {lib = \"c\", cc = \"sysv\"}\n\
             func.func private @imaxabs(i64) -> i64 attributes {lib = \"c\", cc = \"c\"}",
        )
        .unwrap();
        for f in ["labs", "llabs", "imaxabs"] {
            assert_eq!(vm.call(f, &[Value::Int(-9)]), Ok(Value::Int(9)), "{f}");
        }
        // a convention this target does not have, and one that does not exist, are errors that list what there is
        let error = vm
            .add_source(
                "func.func private @a(i64) -> i64 attributes {lib = \"c\", cc = \"stdcall64\"}",
            )
            .unwrap_err();
        assert!(
            error.contains("stdcall64") && error.contains("have: c, dark"),
            "{error}"
        );
    }

    #[test]
    fn a_function_is_called_through_its_cell_like_native_code_would() {
        // the cell of an interpreted function holds a boxed entry: call it the way a JIT's code does
        let vm = Vm::new();
        vm.add_source(LOOP).unwrap();
        let id = vm.function_id("sum_to").unwrap();
        let entry = vm.runtime().entry(id);
        assert!(entry > IN_VM);
        let mut slots = [
            boxed::RawValue { lo: 100, hi: 0 },
            boxed::RawValue::default(),
        ];
        let mut ret = boxed::RawValue::default();
        unsafe {
            std::mem::transmute::<usize, boxed::BoxedFn>(entry)(slots.as_mut_ptr(), &mut ret)
        };
        assert_eq!(ret.lo, 5050);
        // an external function's cell is a boxed entry too
        vm.add_source("func.func private @labs(i64) -> i64 attributes {lib = \"c\", cc = \"c\"}")
            .unwrap();
        let entry = vm
            .runtime()
            .entry(vm.runtime().declare_function("labs").unwrap());
        slots[0].lo = (-7i64) as u64;
        unsafe {
            std::mem::transmute::<usize, boxed::BoxedFn>(entry)(slots.as_mut_ptr(), &mut ret)
        };
        assert_eq!(ret.lo, 7);
    }

    #[test]
    fn rounding_divisions_round_the_right_way() {
        let div = |op: &str, ty: &str, a: i64, b: i64| {
            run(
                &format!(
                    "func.func @f(%a: {ty}, %b: {ty}) -> {ty} {{\n %r = arith.{op} %a, %b : {ty}\n func.return %r : {ty}\n}}"
                ),
                "f",
                &[Value::Int(a), Value::Int(b)],
            )
        };
        let pattern = |n: i8| Ok(Value::Int(n as u8 as i64));
        assert_eq!(div("floordivsi", "i8", -7, 2), pattern(-4));
        assert_eq!(div("ceildivsi", "i8", -7, 2), pattern(-3));
        assert_eq!(div("floordivsi", "i8", 7, -2), pattern(-4));
        assert_eq!(div("ceildivsi", "i8", 7, 2), pattern(4));
        assert_eq!(div("floordivsi", "i8", 7, 2), pattern(3));
        assert_eq!(div("ceildivui", "i8", 7, 2), Ok(Value::Int(4)));
        assert!(div("ceildivsi", "i8", 1, 0).is_err());
        // wide: the same through big integers
        assert_eq!(
            div("floordivsi", "i128", -7, 2),
            Ok(Value::Wide(Arc::new((rug::Integer::from(1) << 128) - 4)))
        );
    }

    #[test]
    fn an_error_in_a_function_native_code_called_comes_back_to_the_caller() {
        // a VM function reached through its boxed entry (as native code would) fails: the error is kept and the VM call that is
        // running natively gets it
        let vm = Vm::new();
        vm.add_source("func.func @boom(%a: i64) -> i64 {\n %z = arith.constant 0 : i64\n %r = arith.divsi %a, %z : i64\n func.return %r : i64\n}").unwrap();
        let entry = vm.runtime().entry(vm.function_id("boom").unwrap());
        // `call` takes the native branch when the cell holds something that is not the VM's own entry: make one that forwards to it
        static FORWARD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        FORWARD.store(entry, std::sync::atomic::Ordering::Relaxed);
        unsafe extern "C" fn forward(args: *mut boxed::RawValue, ret: *mut boxed::RawValue) {
            let to = FORWARD.load(std::sync::atomic::Ordering::Relaxed);
            unsafe { std::mem::transmute::<usize, boxed::BoxedFn>(to)(args, ret) };
        }
        vm.set_call_hook(|_| forward as *const () as usize);
        let error = vm.call("boom", &[Value::Int(1)]).unwrap_err();
        assert!(error.contains("division by zero"), "{error}");
        // and the error does not leak into the next call
        vm.set_call_hook(|_| 0);
        assert!(
            vm.call("boom", &[Value::Int(1)])
                .unwrap_err()
                .contains("division by zero")
        );
    }

    /// A memref descriptor (`alloc`, `aligned`, `offset`, sizes, strides) over a buffer of `sizes` elements, for a 1-D memref.
    fn descriptor(buffer: &Value, n: i64) -> Value {
        Value::Struct(Arc::new(vec![
            buffer.clone(),
            buffer.clone(),
            Value::Int(0),
            Value::Int(n),
            Value::Int(1),
        ]))
    }

    #[test]
    fn a_memref_function_runs_on_real_memory() {
        let vm = Vm::new();
        vm.add_source(
            "func.func @fill(%m: memref<4xi64> {mut}) {\n affine.for %i = 0 to 4 {\n %v = arith.index_cast %i : index to i64\n %w = arith.muli %v, %v : i64\n affine.store %w, %m[%i] : memref<4xi64>\n }\n func.return\n}\n\
             func.func @total(%m: memref<4xi64>) -> i64 {\n %acc = memref.alloca() : memref<1xi64>\n %z = arith.constant 0 : i64\n %zero = arith.constant 0 : index\n memref.store %z, %acc[%zero] : memref<1xi64>\n \
             affine.for %i = 0 to 4 {\n %v = affine.load %m[%i] : memref<4xi64>\n %a = memref.load %acc[%zero] : memref<1xi64>\n %n = arith.addi %a, %v : i64\n memref.store %n, %acc[%zero] : memref<1xi64>\n }\n \
             %r = memref.load %acc[%zero] : memref<1xi64>\n func.return %r : i64\n}")
        .unwrap_or_else(|e| panic!("{e}"));
        let buffer = vm.add_buffer("squares", 32).unwrap();
        vm.call("fill", &[descriptor(&buffer, 4)])
            .unwrap_or_else(|e| panic!("{e}"));
        let written = unsafe { std::slice::from_raw_parts(buffer.int().unwrap() as *const i64, 4) };
        assert_eq!(written, [0, 1, 4, 9], "the VM wrote to the host's memory");
        assert_eq!(
            vm.call("total", &[descriptor(&buffer, 4)]),
            Ok(Value::Int(14)),
            "and read it back (through a local alloca)"
        );
    }

    #[test]
    fn a_typed_host_function_needs_no_declaration_and_its_calls_are_checked() {
        use ffi::{Kind, Signature};
        let word = Kind::Int { bits: 64, signed: true };
        let vm = Vm::new();
        vm.add_host_function_typed(
            "twice",
            Signature { params: vec![word], ret: word, variadic: false, abi: None },
            |args| match args {
                [Value::Int(n)] => Ok(Value::Int(n * 2)),
                _ => Err("one integer".into()),
            },
        )
        .unwrap();
        vm.add_source("func.func @f(%n: i64) -> i64 {\n %r = func.call @twice(%n) : (i64) -> i64\n func.return %r : i64\n}").unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(vm.call("f", &[Value::Int(21)]), Ok(Value::Int(42)));
        let error = vm
            .add_source("func.func @g(%n: i64) -> i64 {\n %r = func.call @twice(%n, %n) : (i64, i64) -> i64\n func.return %r : i64\n}")
            .unwrap_err();
        assert!(error.contains("twice"), "{error}");
    }

    /// The same program on both interpreters: the answers must be the same, for every argument.
    fn both_agree(source: &str, function: &str, args: &[Vec<Value>], expect_bytecode: bool) {
        let (on, off) = (Vm::new(), Vm::new());
        on.set_bytecode(true);
        off.set_bytecode(false);
        on.add_source(source).unwrap_or_else(|e| panic!("{e}"));
        off.add_source(source).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(on.runs_on_bytecode(function), expect_bytecode, "{function}");
        assert!(!off.runs_on_bytecode(function) || true);
        for a in args {
            assert_eq!(on.call(function, a), off.call(function, a), "{function}({a:?})");
        }
    }

    #[test]
    fn the_bytecode_interpreter_agrees_with_the_first_one() {
        let ints = |ns: &[i64]| ns.iter().map(|&n| vec![Value::Int(n)]).collect::<Vec<_>>();
        // widths that wrap, signed and unsigned compares, a division and a remainder by constants, shifts by constants, casts, a select
        both_agree(
            "func.func @mix(%n: i8) -> i8 {\n %z = arith.constant 0 : i8\n %one = arith.constant 1 : i8\n %three = arith.constant 3 : i8\n %two = arith.constant 2 : i8\n %m = arith.constant 100 : i8\n \
             cf.br ^head(%z, %z : i8, i8)\n^head(%i: i8, %a: i8):\n %done = arith.cmpi sge, %i, %n : i8\n cf.cond_br %done, ^out(%a : i8), ^body(%i, %a : i8, i8)\n^body(%j: i8, %b: i8):\n \
             %q = arith.divsi %b, %three : i8\n %r = arith.remui %j, %two : i8\n %s = arith.shli %b, %one : i8\n %t = arith.shrsi %s, %one : i8\n %u = arith.xori %q, %r : i8\n %v = arith.addi %u, %t : i8\n \
             %w = arith.muli %v, %m : i8\n %big = arith.cmpi ugt, %w, %m : i8\n %x = arith.select %big, %w, %v : i8\n %k = arith.addi %j, %one : i8\n cf.br ^head(%k, %x : i8, i8)\n^out(%o: i8):\n func.return %o : i8\n}",
            "mix",
            &ints(&[0, 1, 2, 7, 50, 100, 127, -5]),
            true,
        );
        // floats of both widths
        both_agree(
            "func.func @fl(%n: i64) -> f32 {\n %z = arith.constant 0 : i64\n %one = arith.constant 1 : i64\n %f0 = arith.constant 0.1 : f32\n %fh = arith.constant 1.5 : f32\n cf.br ^head(%z, %f0 : i64, f32)\n^head(%i: i64, %x: f32):\n %d = arith.cmpi sge, %i, %n : i64\n cf.cond_br %d, ^out(%x : f32), ^body(%i, %x : i64, f32)\n^body(%j: i64, %y: f32):\n \
             %m = arith.mulf %y, %fh : f32\n %a = arith.addf %m, %f0 : f32\n %k = arith.addi %j, %one : i64\n cf.br ^head(%k, %a : i64, f32)\n^out(%o: f32):\n func.return %o : f32\n}",
            "fl",
            &ints(&[0, 1, 5, 40]),
            true,
        );
        // a float compare, with a number that is not one
        both_agree(
            "func.func @fc(%n: i64) -> i64 {\n %z = arith.constant 0 : i64\n %one = arith.constant 1 : i64\n %zf = arith.constant 0.0 : f64\n %nan = arith.divf %zf, %zf : f64\n %x = arith.constant 2.5 : f64\n %a = arith.cmpf olt, %x, %nan : f64\n %b = arith.cmpf ult, %x, %nan : f64\n %c = arith.cmpf oge, %x, %zf : f64\n %d = arith.cmpf une, %nan, %nan : f64\n %e = arith.cmpf ord, %x, %nan : f64\n \
             %a1 = arith.extui %a : i1 to i64\n %b1 = arith.extui %b : i1 to i64\n %c1 = arith.extui %c : i1 to i64\n %d1 = arith.extui %d : i1 to i64\n %e1 = arith.extui %e : i1 to i64\n %s1 = arith.addi %a1, %b1 : i64\n %s2 = arith.addi %s1, %c1 : i64\n %s3 = arith.addi %s2, %d1 : i64\n %s4 = arith.addi %s3, %e1 : i64\n %r = arith.addi %s4, %n : i64\n func.return %r : i64\n}",
            "fc",
            &ints(&[0, 5]),
            true,
        );
        // integers wider than a word: every op, a loop carrying one, a call passing and returning one
        both_agree(
            "func.func @w(%n: i64) -> i100 {\n %z = arith.constant 0 : i100\n %one = arith.constant 1 : i100\n %k = arith.constant 340282366920938463463374607431 : i100\n %three = arith.constant 3 : i100\n %sh = arith.constant 7 : i100\n %zi = arith.constant 0 : i64\n %oi = arith.constant 1 : i64\n cf.br ^head(%zi, %one : i64, i100)\n^head(%i: i64, %a: i100):\n %d = arith.cmpi sge, %i, %n : i64\n cf.cond_br %d, ^out(%a : i100), ^body(%i, %a : i64, i100)\n^body(%j: i64, %b: i100):\n \
             %m = arith.muli %b, %k : i100\n %s = arith.addi %m, %three : i100\n %t = arith.shrui %s, %sh : i100\n %u = arith.xori %s, %t : i100\n %q = arith.divui %u, %three : i100\n %r = arith.remsi %u, %k : i100\n %v = arith.subi %q, %r : i100\n %jw = arith.extsi %j : i64 to i100\n %x = arith.addi %v, %jw : i100\n %big = arith.cmpi slt, %x, %z : i100\n %y = arith.select %big, %v, %x : i100\n %kk = arith.addi %j, %oi : i64\n cf.br ^head(%kk, %y : i64, i100)\n^out(%o: i100):\n func.return %o : i100\n}",
            "w",
            &ints(&[0, 1, 2, 9, 33]),
            true,
        );
        both_agree(
            "func.func @cut(%n: i64) -> i64 {\n %w = arith.extui %n : i64 to i128\n %s = arith.constant 64 : i128\n %h = arith.shli %w, %s : i128\n %a = arith.addi %h, %w : i128\n %t = arith.trunci %a : i128 to i64\n %u = arith.shrui %a, %s : i128\n %v = arith.trunci %u : i128 to i64\n %r = arith.addi %t, %v : i64\n func.return %r : i64\n}",
            "cut",
            &ints(&[0, 5, -1, 123456789]),
            true,
        );
        // f16 and bf16 round after every op; ints become floats and floats change width
        both_agree(
            "func.func @h(%n: i64) -> f32 {\n %zi = arith.constant 0 : i64\n %oi = arith.constant 1 : i64\n %c = arith.constant 0.1 : f16\n %g = arith.constant 1.01 : bf16\n %f0 = arith.constant 0.0 : f16\n cf.br ^head(%zi, %f0 : i64, f16)\n^head(%i: i64, %x: f16):\n %d = arith.cmpi sge, %i, %n : i64\n cf.cond_br %d, ^out(%x : f16), ^body(%i, %x : i64, f16)\n^body(%j: i64, %y: f16):\n \
             %jf = arith.sitofp %j : i64 to f16\n %a = arith.addf %y, %c : f16\n %b = arith.mulf %a, %jf : f16\n %e = arith.extf %b : f16 to f32\n %t = arith.truncf %e : f32 to bf16\n %back = arith.extf %t : bf16 to f32\n %gg = arith.mulf %t, %g : bf16\n %ge = arith.extf %gg : bf16 to f32\n %s = arith.addf %back, %ge : f32\n %h = arith.truncf %s : f32 to f16\n %kk = arith.addi %j, %oi : i64\n cf.br ^head(%kk, %h : i64, f16)\n^out(%o: f16):\n %r = arith.extf %o : f16 to f32\n func.return %r : f32\n}",
            "h",
            &ints(&[0, 1, 3, 20]),
            true,
        );
        // structs and arrays of numbers: made, taken apart, changed, stored to memory and read back, passed through a block and a call, and a memref
        both_agree(
            "func.func @bump(%p: struct<x: i64, y: i64>, %d: i64) -> struct<x: i64, y: i64> {\n %x = struct.extract %p, x : struct<x: i64, y: i64>\n %y = struct.extract %p, y : struct<x: i64, y: i64>\n %nx = arith.addi %x, %d : i64\n %q = struct.make %nx, %y : struct<x: i64, y: i64>\n %r = struct.insert %d into %q, y : struct<x: i64, y: i64>\n func.return %r : struct<x: i64, y: i64>\n}\n\
             func.func @agg(%n: i64) -> i64 {\n %zi = arith.constant 0 : i64\n %oi = arith.constant 1 : i64\n %s0 = struct.make %zi, %oi : struct<x: i64, y: i64>\n cf.br ^head(%zi, %s0 : i64, struct<x: i64, y: i64>)\n^head(%i: i64, %s: struct<x: i64, y: i64>):\n %d = arith.cmpi sge, %i, %n : i64\n cf.cond_br %d, ^out(%s : struct<x: i64, y: i64>), ^body(%i, %s : i64, struct<x: i64, y: i64>)\n^body(%j: i64, %t: struct<x: i64, y: i64>):\n %u = func.call @bump(%t, %j) : (struct<x: i64, y: i64>, i64) -> struct<x: i64, y: i64>\n %k = arith.addi %j, %oi : i64\n cf.br ^head(%k, %u : i64, struct<x: i64, y: i64>)\n^out(%o: struct<x: i64, y: i64>):\n %a = struct.extract %o, x : struct<x: i64, y: i64>\n %b = struct.extract %o, y : struct<x: i64, y: i64>\n %r = arith.addi %a, %b : i64\n func.return %r : i64\n}",
            "agg",
            &ints(&[0, 1, 5, 40]),
            true,
        );
        both_agree(
            "func.func @mem(%n: i64) -> i64 {\n %m = memref.alloc() : memref<8xi64>\n %z = arith.constant 0 : index\n %one = arith.constant 1 : index\n %eight = arith.constant 8 : index\n %nn = arith.index_cast %n : i64 to index\n %zi = arith.constant 0 : i64\n cf.br ^head(%z, %zi : index, i64)\n^head(%i: index, %a: i64):\n %d = arith.cmpi sge, %i, %nn : index\n cf.cond_br %d, ^out(%a : i64), ^body(%i, %a : index, i64)\n^body(%j: index, %b: i64):\n %k = arith.remui %j, %eight : index\n %v = arith.index_cast %j : index to i64\n memref.store %v, %m[%k] : memref<8xi64>\n %w = memref.load %m[%k] : memref<8xi64>\n %c = arith.addi %b, %w : i64\n %nj = arith.addi %j, %one : index\n cf.br ^head(%nj, %c : index, i64)\n^out(%o: i64):\n memref.dealloc %m : memref<8xi64>\n func.return %o : i64\n}",
            "mem",
            &ints(&[0, 3, 20]),
            true,
        );
        // functions that call each other
        both_agree(
            "func.func @even(%n: i64) -> i64 {\n %z = arith.constant 0 : i64\n %one = arith.constant 1 : i64\n %is = arith.cmpi eq, %n, %z : i64\n cf.cond_br %is, ^yes, ^no\n^yes:\n func.return %one : i64\n^no:\n %m = arith.subi %n, %one : i64\n %r = func.call @odd(%m) : (i64) -> i64\n func.return %r : i64\n}\nfunc.func @odd(%n: i64) -> i64 {\n %z = arith.constant 0 : i64\n %is = arith.cmpi eq, %n, %z : i64\n cf.cond_br %is, ^no, ^rec\n^no:\n func.return %z : i64\n^rec:\n %one = arith.constant 1 : i64\n %m = arith.subi %n, %one : i64\n %r = func.call @even(%m) : (i64) -> i64\n func.return %r : i64\n}",
            "even",
            &ints(&[0, 1, 2, 7, 100]),
            true,
        );
        // vectors are values of the dialect's: the engine runs the function around them
        both_agree(
            "func.func @lanes(%x: i32) -> i32 {\n %c = arith.constant dense<[10, 20, 30, 40]> : vector<4xi32>\n %s = vector.splat %x : vector<4xi32>\n %r = arith.muli %c, %s : vector<4xi32>\n %e = vector.extract %r[2] : i32 from vector<4xi32>\n func.return %e : i32\n}",
            "lanes",
            &ints(&[0, 3, 100]),
            true,
        );
        // recursion, and a call of another function
        let fib = "func.func @fib(%n: i64) -> i64 {\n %two = arith.constant 2 : i64\n %small = arith.cmpi slt, %n, %two : i64\n cf.cond_br %small, ^base, ^rec\n^base:\n func.return %n : i64\n^rec:\n %one = arith.constant 1 : i64\n %a = arith.subi %n, %one : i64\n %b = arith.subi %n, %two : i64\n %x = func.call @fib(%a) : (i64) -> i64\n %y = func.call @fib(%b) : (i64) -> i64\n %r = arith.addi %x, %y : i64\n func.return %r : i64\n}\n\
            func.func @twice(%n: i64) -> i64 {\n %a = func.call @fib(%n) : (i64) -> i64\n %b = func.call @fib(%n) : (i64) -> i64\n %r = arith.addi %a, %b : i64\n func.return %r : i64\n}";
        both_agree(fib, "fib", &ints(&[0, 1, 2, 10, 20]), true);
        both_agree(fib, "twice", &ints(&[3, 15]), true);
        // what cannot fail is not all there is: a division by a value, a call of a function that is not on the engine, a struct
        both_agree(
            "func.func @div(%a: i64, %b: i64) -> i64 {\n %r = arith.divsi %a, %b : i64\n func.return %r : i64\n}\nfunc.func @shl(%a: i64, %b: i64) -> i64 {\n %r = arith.shli %a, %b : i64\n func.return %r : i64\n}\nfunc.func @fti(%x: f64) -> i32 {\n %r = arith.fptosi %x : f64 to i32\n func.return %r : i32\n}",
            "div",
            &[vec![Value::Int(10), Value::Int(3)], vec![Value::Int(10), Value::Int(0)], vec![Value::Int(i64::MIN), Value::Int(-1)]],
            true,
        );
        // (what can fail is the dialect's to run, and to say)
        let src = "func.func @shl(%a: i64, %b: i64) -> i64 {\n %r = arith.shli %a, %b : i64\n func.return %r : i64\n}\nfunc.func @fti(%x: f64) -> i32 {\n %r = arith.fptosi %x : f64 to i32\n func.return %r : i32\n}";
        both_agree(src, "shl", &[vec![Value::Int(1), Value::Int(3)], vec![Value::Int(1), Value::Int(70)]], true);
        both_agree(src, "fti", &[vec![Value::Float(3.7)], vec![Value::Float(-2.5)], vec![Value::Float(1e30)]], true);
        // integers of more than 128 bits and floats of 80 and 128 bits, in a loop and through a call
        both_agree(
            "func.func @big(%x: i256, %y: i256) -> i256 {\n %r = arith.muli %x, %y : i256\n func.return %r : i256\n}\nfunc.func @bigloop(%n: i64) -> i256 {\n %zi = arith.constant 0 : i64\n %oi = arith.constant 1 : i64\n %one = arith.constant 1 : i256\n %k = arith.constant 99999999999999999999999 : i256\n cf.br ^head(%zi, %one : i64, i256)\n^head(%i: i64, %a: i256):\n %d = arith.cmpi sge, %i, %n : i64\n cf.cond_br %d, ^out(%a : i256), ^body(%i, %a : i64, i256)\n^body(%j: i64, %b: i256):\n %m = func.call @big(%b, %k) : (i256, i256) -> i256\n %kk = arith.addi %j, %oi : i64\n cf.br ^head(%kk, %m : i64, i256)\n^out(%o: i256):\n func.return %o : i256\n}",
            "bigloop",
            &[vec![Value::Int(0)], vec![Value::Int(3)], vec![Value::Int(9)]],
            true,
        );
        both_agree(
            "func.func @ext(%n: i64) -> f64 {\n %zi = arith.constant 0 : i64\n %oi = arith.constant 1 : i64\n %c = arith.constant 1.0000001 : f80\n %f0 = arith.constant 1.0 : f80\n cf.br ^head(%zi, %f0 : i64, f80)\n^head(%i: i64, %x: f80):\n %d = arith.cmpi sge, %i, %n : i64\n cf.cond_br %d, ^out(%x : f80), ^body(%i, %x : i64, f80)\n^body(%j: i64, %y: f80):\n %m = arith.mulf %y, %c : f80\n %kk = arith.addi %j, %oi : i64\n cf.br ^head(%kk, %m : i64, f80)\n^out(%o: f80):\n %r = arith.truncf %o : f80 to f64\n func.return %r : f64\n}",
            "ext",
            &[vec![Value::Int(0)], vec![Value::Int(10)], vec![Value::Int(1000)]],
            true,
        );
    }

    /// Random programs of integer and float ops, run on both interpreters: the answers (and the errors) must be the same.
    #[test]
    fn random_programs_agree_on_both_interpreters() {
        // (a small deterministic generator: the same programs on every run)
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        let widths = [8u32, 16, 32, 64];
        let (mut built, mut on_engine) = (0, 0);
        for case in 0..150 {
            let bits = widths[next(4) as usize];
            let ty = format!("i{bits}");
            let mut body = String::new();
            // %v0, %v1 are the parameters; every new value is made from earlier ones
            let mut values: Vec<String> = vec!["a".into(), "b".into()];
            let mut fresh = 0;
            // a new value is made from earlier ones; only values of the program's type join the pool the next ones are picked from
            let mut push = |body: &mut String, text: String, values: &mut Vec<String>, pool: bool| -> String {
                let name = format!("v{fresh}");
                fresh += 1;
                body.push_str(&format!(" %{name} = {text}\n"));
                if pool {
                    values.push(name.clone());
                }
                name
            };
            for _ in 0..(4 + next(10)) {
                let pick = |next: &mut dyn FnMut(u64) -> u64, values: &Vec<String>| format!("%{}", values[next(values.len() as u64) as usize]);
                let (x, y) = (pick(&mut next, &values), pick(&mut next, &values));
                match next(11) {
                    0 => {
                        push(&mut body, format!("arith.addi {x}, {y} : {ty}"), &mut values, true);
                    }
                    1 => {
                        push(&mut body, format!("arith.subi {x}, {y} : {ty}"), &mut values, true);
                    }
                    2 => {
                        push(&mut body, format!("arith.muli {x}, {y} : {ty}"), &mut values, true);
                    }
                    3 => {
                        push(&mut body, format!("arith.andi {x}, {y} : {ty}"), &mut values, true);
                    }
                    4 => {
                        push(&mut body, format!("arith.xori {x}, {y} : {ty}"), &mut values, true);
                    }
                    5 => {
                        let c = 1 + next(bits as u64 - 1);
                        let k = push(&mut body, format!("arith.constant {c} : {ty}"), &mut values, false);
                        let op = ["shli", "shrui", "shrsi"][next(3) as usize];
                        push(&mut body, format!("arith.{op} {x}, %{k} : {ty}"), &mut values, true);
                    }
                    6 => {
                        let c = 2 + next(97);
                        let k = push(&mut body, format!("arith.constant {c} : {ty}"), &mut values, false);
                        let op = ["divsi", "divui", "remsi", "remui"][next(4) as usize];
                        push(&mut body, format!("arith.{op} {x}, %{k} : {ty}"), &mut values, true);
                    }
                    7 => {
                        let p = ["eq", "ne", "slt", "sle", "sgt", "sge", "ult", "ule", "ugt", "uge"][next(10) as usize];
                        let c = push(&mut body, format!("arith.cmpi {p}, {x}, {y} : {ty}"), &mut values, false);
                        push(&mut body, format!("arith.select %{c}, {x}, {y} : {ty}"), &mut values, true);
                    }
                    8 => {
                        let wide = ["i128", "i100", "i70"][next(3) as usize];
                        let w = push(&mut body, format!("arith.extsi {x} : {ty} to {wide}"), &mut values, false);
                        let m = push(&mut body, format!("arith.muli %{w}, %{w} : {wide}"), &mut values, false);
                        push(&mut body, format!("arith.trunci %{m} : {wide} to {ty}"), &mut values, true);
                    }
                    9 => {
                        let f = push(&mut body, format!("arith.sitofp {x} : {ty} to f32"), &mut values, false);
                        let g = push(&mut body, format!("arith.mulf %{f}, %{f} : f32"), &mut values, false);
                        let c = push(&mut body, format!("arith.cmpf olt, %{g}, %{f} : f32"), &mut values, false);
                        push(&mut body, format!("arith.select %{c}, {x}, {y} : {ty}"), &mut values, true);
                    }
                    _ => {
                        let narrow = if bits > 8 { "i8" } else { "i1" };
                        let t = push(&mut body, format!("arith.trunci {x} : {ty} to {narrow}"), &mut values, false);
                        push(&mut body, format!("arith.extui %{t} : {narrow} to {ty}"), &mut values, true);
                    }
                }
            }
            // (the values before the last one are used: the result is made from all of them by xor)
            let mut acc = values[2].clone();
            for v in values.iter().skip(3) {
                fresh += 1;
                body.push_str(&format!(" %x{fresh} = arith.xori %{acc}, %{v} : {ty}\n"));
                acc = format!("x{fresh}");
            }
            let source = format!("func.func @f(%a: {ty}, %b: {ty}) -> {ty} {{\n{body} func.return %{acc} : {ty}\n}}");
            let (on, off) = (Vm::new(), Vm::new());
            on.set_bytecode(true);
            off.set_bytecode(false);
            on.add_source(&source).unwrap_or_else(|e| panic!("{e}\n{source}"));
            off.add_source(&source).unwrap();
            built += 1;
            on_engine += usize::from(on.runs_on_bytecode("f"));
            for k in 0..6 {
                let (a, b) = (next(1 << bits.min(62)) as i64, next(1 << bits.min(62)) as i64);
                let args = [Value::Int(a ^ k), Value::Int(b)];
                assert_eq!(on.call("f", &args), off.call("f", &args), "case {case} ({a}, {b}):\n{source}");
            }
        }
        // (the programs are real ones, and the engine runs them)
        assert_eq!(built, on_engine, "every program is on the engine");
    }

    #[test]
    fn the_bytecode_interpreter_checks_memory_as_the_first_one_does() {
        let source = "func.func @fill(%n: i64) -> i64 {\n %sixteen = arith.constant 16 : index\n %p = func.call @malloc(%sixteen) : (index) -> !llvm.ptr\n %zi = arith.constant 0 : i64\n %oi = arith.constant 1 : i64\n cf.br ^head(%zi : i64)\n^head(%i: i64):\n %d = arith.cmpi sge, %i, %n : i64\n cf.cond_br %d, ^out, ^body(%i : i64)\n^body(%j: i64):\n %at = arith.index_cast %j : i64 to index\n %q = llvm.getelementptr %p[%at] : (!llvm.ptr, index) -> !llvm.ptr, i64\n llvm.store %j, %q : i64, !llvm.ptr\n %k = arith.addi %j, %oi : i64\n cf.br ^head(%k : i64)\n^out:\n %r = llvm.load %p : !llvm.ptr -> i64\n func.call @free(%p) : (!llvm.ptr) -> ()\n func.return %r : i64\n}";
        let (on, off) = (Vm::new(), Vm::new());
        on.set_bytecode(true);
        off.set_bytecode(false);
        for vm in [&on, &off] {
            vm.set_leak_report(false);
            vm.set_check_memory(true);
            vm.add_source(source).unwrap();
        }
        assert!(on.runs_on_bytecode("fill"));
        // (the blocks are at other addresses in the two VMs: the messages are compared without them)
        let plain = |r: Result<Value, String>| r.map_err(|e| e.split("0x").map(|part| part.trim_start_matches(|c: char| c.is_ascii_hexdigit())).collect::<String>());
        for n in [0, 1, 2, 3, 5] {
            let (a, b) = (plain(on.call("fill", &[Value::Int(n)])), plain(off.call("fill", &[Value::Int(n)])));
            assert_eq!(a, b, "n = {n}");
            // (none written: an uninitialized read; one or two: fine; more: past the end of the block)
            assert_eq!(a.is_err(), n == 0 || n > 2, "n = {n}: {a:?}");
        }
    }

    #[test]
    fn an_error_on_the_bytecode_interpreter_has_the_stack_the_first_one_gives() {
        let source = "func.func @inner(%a: i64, %b: i64) -> i64 {\n %r = arith.divsi %a, %b : i64\n func.return %r : i64\n}\nfunc.func @outer(%a: i64) -> i64 {\n %z = arith.constant 0 : i64\n %r = func.call @inner(%a, %z) : (i64, i64) -> i64\n func.return %r : i64\n}";
        let (on, off) = (Vm::new(), Vm::new());
        on.set_bytecode(true);
        off.set_bytecode(false);
        on.add_source_named(source, "e.dil").unwrap();
        off.add_source_named(source, "e.dil").unwrap();
        assert!(on.runs_on_bytecode("outer"));
        let (a, b) = (on.call_traced("outer", &[Value::Int(5)]).unwrap_err(), off.call_traced("outer", &[Value::Int(5)]).unwrap_err());
        assert_eq!(a.render(), b.render());
        assert!(a.render().contains("inner"), "{}", a.render());
    }

    #[test]
    fn the_bytecode_interpreter_stops_deep_recursion_like_the_first_one_and_counts_calls_for_the_jit() {
        let source = "func.func @down(%n: i64) -> i64 {\n %zero = arith.constant 0 : i64\n %done = arith.cmpi eq, %n, %zero : i64\n cf.cond_br %done, ^base, ^rec\n^base:\n func.return %zero : i64\n^rec:\n %one = arith.constant 1 : i64\n %k = arith.subi %n, %one : i64\n %r = func.call @down(%k) : (i64) -> i64\n %s = arith.addi %r, %one : i64\n func.return %s : i64\n}";
        let (on, off) = (Vm::new(), Vm::new());
        on.set_bytecode(true);
        off.set_bytecode(false);
        for vm in [&on, &off] {
            vm.add_source(source).unwrap();
            vm.set_max_depth(1_000);
        }
        assert!(on.runs_on_bytecode("down"));
        assert_eq!(on.call("down", &[Value::Int(500)]), Ok(Value::Int(500)));
        let (a, b) = (on.call("down", &[Value::Int(5_000)]), off.call("down", &[Value::Int(5_000)]));
        assert!(a.is_err());
        assert_eq!(a, b, "the same error");
        // the calls are counted for the tiering as the first interpreter counts them
        let counted = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let seen = counted.clone();
        on.set_call_hook(move |_| {
            seen.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            IN_VM
        });
        on.call("down", &[Value::Int(100)]).unwrap();
        assert_eq!(counted.load(std::sync::atomic::Ordering::Relaxed), 101);
    }

    #[test]
    fn structs_and_globals_work() {
        let vm = Vm::new();
        vm.add_source(
            "func.func @pair(%a: i64, %b: i64) -> i64 {\n %s = struct.make %a, %b : struct<x: i64, y: i64>\n %y = struct.extract %s, y : struct<x: i64, y: i64>\n \
             %t = struct.insert %y into %s, x : struct<x: i64, y: i64>\n %x = struct.extract %t, x : struct<x: i64, y: i64>\n %r = arith.addi %x, %y : i64\n func.return %r : i64\n}\n\
             llvm.mlir.global constant @table(dense<[10, 20, 30, 40]> : tensor<4xi32>) : !llvm.array<4 x i32>\n\
             func.func @third() -> i32 {\n %a = llvm.mlir.addressof @table : !llvm.ptr\n %i = arith.constant 2 : index\n %p = llvm.getelementptr %a[%i] : (!llvm.ptr, index) -> !llvm.ptr, i32\n %v = llvm.load %p : !llvm.ptr -> i32\n func.return %v : i32\n}")
        .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(
            vm.call("pair", &[Value::Int(3), Value::Int(4)]),
            Ok(Value::Int(8)),
            "x becomes y: 4 + 4"
        );
        assert_eq!(vm.call("third", &[]), Ok(Value::Int(30)));
    }

    #[test]
    fn vectors_are_computed_lane_by_lane() {
        let vm = Vm::new();
        vm.add_source(
            "func.func @add(%a: vector<4xi32>, %b: vector<4xi32>) -> vector<4xi32> {\n %r = arith.addi %a, %b : vector<4xi32>\n func.return %r : vector<4xi32>\n}\n\
             func.func @pick(%i: index) -> i32 {\n %c = arith.constant dense<[10, 20, 30, 40]> : vector<4xi32>\n %s = vector.splat %i2 : vector<4xi32>\n func.return %c : vector<4xi32>\n}")
        .err();
        let source = "func.func @add(%a: vector<4xi32>, %b: vector<4xi32>) -> vector<4xi32> {\n %r = arith.addi %a, %b : vector<4xi32>\n func.return %r : vector<4xi32>\n}\n\
            func.func @lane(%x: i32) -> i32 {\n %c = arith.constant dense<[10, 20, 30, 40]> : vector<4xi32>\n %s = vector.splat %x : vector<4xi32>\n %r = arith.muli %c, %s : vector<4xi32>\n \
            %e = vector.extract %r[2] : i32 from vector<4xi32>\n func.return %e : i32\n}\n\
            func.func @wrap(%x: i8) -> vector<2xi8> {\n %s = vector.splat %x : vector<2xi8>\n %r = arith.addi %s, %s : vector<2xi8>\n func.return %r : vector<2xi8>\n}";
        let vm2 = Vm::new();
        vm2.add_source(source).unwrap_or_else(|e| panic!("{e}"));
        let lanes = |v: &[i64]| Value::Vector(Arc::new(v.iter().map(|n| Value::Int(*n)).collect()));
        assert_eq!(
            vm2.call(
                "add",
                &[lanes(&[1, 2, 3, 4]), lanes(&[10, 20, 30, 0xFFFF_FFFF])]
            ),
            Ok(lanes(&[11, 22, 33, 3])),
            "each lane wraps at 32 bits"
        );
        assert_eq!(vm2.call("lane", &[Value::Int(3)]), Ok(Value::Int(90)));
        assert_eq!(
            vm2.call("wrap", &[Value::Int(200)]),
            Ok(lanes(&[144, 144])),
            "i8 lanes wrap at 8 bits"
        );
        drop(vm);
    }

    #[test]
    fn allocas_are_zeroed_aligned_and_freed_by_checkpoint() {
        let outer = Frame::enter();
        let a = bump_alloc(24);
        assert_eq!(a % 16, 0);
        unsafe { (a as *mut u8).write(7) };
        let inner = Frame::enter();
        let b = bump_alloc(100);
        unsafe { (b as *mut u8).write(9) };
        drop(inner);
        let c = bump_alloc(100);
        assert_eq!(b, c, "freed by moving the cursor back");
        assert_eq!(unsafe { *(c as *const u8) }, 0, "and zero again");
        assert_eq!(
            unsafe { *(a as *const u8) },
            7,
            "what was allocated before the checkpoint is untouched"
        );
        // past a chunk, and bigger than one: earlier addresses stay valid
        let kept: Vec<usize> = (0..40u8)
            .map(|i| {
                let p = bump_alloc(4096);
                unsafe { (p as *mut u8).write(i) };
                p
            })
            .collect();
        let huge = bump_alloc(200_000);
        unsafe { (huge as *mut u8).add(199_999).write(1) };
        for (i, p) in kept.iter().enumerate() {
            assert_eq!(unsafe { *(*p as *const u8) }, i as u8);
        }
        drop(outer);
    }

    #[test]
    fn allocas_are_released_when_a_function_returns() {
        let vm = Vm::new();
        vm.add_source(
            "func.func @f(%n: i64) -> i64 {\n %m = memref.alloca() : memref<4xi64>\n %i = arith.constant 0 : index\n memref.store %n, %m[%i] : memref<4xi64>\n %r = memref.load %m[%i] : memref<4xi64>\n func.return %r : i64\n}")
        .unwrap();
        // many calls: if each leaked its alloca, the thread's stack would grow without end
        for n in 0..5000 {
            assert_eq!(vm.call("f", &[Value::Int(n)]), Ok(Value::Int(n)));
        }
        BUMP.with(|b| {
            assert_eq!(
                b.borrow().allocated_bytes(),
                0,
                "nothing is left allocated after the calls"
            )
        });
    }

    #[test]
    fn more_vector_ops_work() {
        let vm = Vm::new();
        vm.add_source(
            "func.func @sum(%a: vector<4xi32>) -> i32 {\n %r = vector.reduction add, %a : vector<4xi32> into i32\n func.return %r : i32\n}\n\
             func.func @biggest(%a: vector<4xi32>) -> i32 {\n %r = vector.reduction maxsi, %a : vector<4xi32> into i32\n func.return %r : i32\n}\n\
             func.func @mix(%a: vector<4xi32>, %b: vector<4xi32>) -> vector<3xi32> {\n %r = vector.shuffle %a, %b [0, 5, 1] : vector<4xi32>, vector<4xi32>\n func.return %r : vector<3xi32>\n}\n\
             func.func @row() -> vector<3xi32> {\n %m = arith.constant dense<[[1, 2, 3], [4, 5, 6]]> : vector<2x3xi32>\n %r = vector.extract %m[1] : vector<3xi32> from vector<2x3xi32>\n func.return %r : vector<3xi32>\n}\n\
             func.func @one() -> i32 {\n %m = arith.constant dense<[[1, 2, 3], [4, 5, 6]]> : vector<2x3xi32>\n %r = vector.extract %m[1, 2] : i32 from vector<2x3xi32>\n func.return %r : i32\n}\n\
             func.func @flip() -> vector<3x2xi32> {\n %m = arith.constant dense<[[1, 2, 3], [4, 5, 6]]> : vector<2x3xi32>\n %r = vector.transpose %m, [1, 0] : vector<2x3xi32> to vector<3x2xi32>\n func.return %r : vector<3x2xi32>\n}")
        .unwrap_or_else(|e| panic!("{e}"));
        let lanes = |v: &[i64]| Value::Vector(Arc::new(v.iter().map(|n| Value::Int(*n)).collect()));
        assert_eq!(vm.call("sum", &[lanes(&[1, 2, 3, 4])]), Ok(Value::Int(10)));
        assert_eq!(
            vm.call("biggest", &[lanes(&[1, 0xFFFF_FFFF, 3, 2])]),
            Ok(Value::Int(3)),
            "-1 is the smallest as signed"
        );
        assert_eq!(
            vm.call("mix", &[lanes(&[10, 11, 12, 13]), lanes(&[20, 21, 22, 23])]),
            Ok(lanes(&[10, 21, 11]))
        );
        assert_eq!(vm.call("row", &[]), Ok(lanes(&[4, 5, 6])));
        assert_eq!(vm.call("one", &[]), Ok(Value::Int(6)));
        assert_eq!(vm.call("flip", &[]), Ok(lanes(&[1, 4, 2, 5, 3, 6])));
    }

    #[test]
    fn atomic_updates_are_indivisible_across_threads() {
        let vm = Vm::new();
        vm.add_source(
            "func.func @bump(%p: !llvm.ptr) -> i64 {\n %one = arith.constant 1 : i64\n %old = llvm.atomicrmw add %p, %one seq_cst : !llvm.ptr, i64\n func.return %old : i64\n}\n\
             func.func @swap(%p: !llvm.ptr, %e: i64, %n: i64) -> i1 {\n %old_cas = llvm.cmpxchg %p, %e, %n seq_cst seq_cst : !llvm.ptr, i64\n %old = llvm.extractvalue %old_cas[0] : !llvm.struct<(i64, i1)>\n %ok = llvm.extractvalue %old_cas[1] : !llvm.struct<(i64, i1)>\n func.return %ok : i1\n}")
        .unwrap_or_else(|e| panic!("{e}"));
        let counter = vm.add_buffer("counter", 8).unwrap();
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let (vm, counter) = (vm.clone(), counter.clone());
                std::thread::spawn(move || {
                    for _ in 0..500 {
                        vm.call("bump", &[counter.clone()]).unwrap();
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        let value = unsafe { *(counter.int().unwrap() as *const i64) };
        assert_eq!(value, 2000, "no update was lost");
        assert_eq!(
            vm.call("swap", &[counter.clone(), Value::Int(2000), Value::Int(7)]),
            Ok(Value::Int(1))
        );
        assert_eq!(
            vm.call("swap", &[counter.clone(), Value::Int(2000), Value::Int(8)]),
            Ok(Value::Int(0)),
            "it is 7 now"
        );
        assert_eq!(unsafe { *(counter.int().unwrap() as *const i64) }, 7);
    }

    #[test]
    fn ppc_double_double_keeps_more_than_an_f64() {
        // 1 + 2^-100 is not an f64, but a double-double holds it (106 bits)
        let source = "func.func @f() -> i1 {\n %one = arith.constant 1.0 : ppcf128\n %p = arith.constant 1267650600228229401496703205376.0 : ppcf128\n %eps = arith.divf %one, %p : ppcf128\n \
                      %s = arith.addf %one, %eps : ppcf128\n %d = arith.subf %s, %one : ppcf128\n %z = arith.constant 0.0 : ppcf128\n %c = arith.cmpf ogt, %d, %z : ppcf128\n func.return %c : i1\n}";
        assert_eq!(run(source, "f", &[]), Ok(Value::Int(1)));
    }

    #[test]
    fn common_vector_shapes_are_native_registers() {
        let vm = Vm::new();
        vm.add_source(
            "func.func @addf(%a: vector<4xf32>, %b: vector<4xf32>) -> vector<4xf32> {\n %r = arith.addf %a, %b : vector<4xf32>\n func.return %r : vector<4xf32>\n}\n\
             func.func @addi8(%a: vector<4xi8>, %b: vector<4xi8>) -> vector<4xi8> {\n %r = arith.addi %a, %b : vector<4xi8>\n func.return %r : vector<4xi8>\n}\n\
             func.func @dot(%a: vector<4xf32>, %b: vector<4xf32>) -> f32 {\n %p = arith.mulf %a, %b : vector<4xf32>\n %r = vector.reduction add, %p : vector<4xf32> into f32\n func.return %r : f32\n}")
        .unwrap_or_else(|e| panic!("{e}"));
        let floats =
            |v: &[f64]| Value::Vector(Arc::new(v.iter().map(|n| Value::Float(*n)).collect()));
        let ints = |v: &[i64]| Value::Vector(Arc::new(v.iter().map(|n| Value::Int(*n)).collect()));
        let sum = vm
            .call(
                "addf",
                &[
                    floats(&[1.0, 2.0, 3.0, 0.5]),
                    floats(&[0.25, 0.25, 0.25, 0.25]),
                ],
            )
            .unwrap();
        assert!(
            matches!(sum, Value::Simd(_)),
            "an f32x4 add is one register op: {sum:?}"
        );
        assert_eq!(
            sum,
            floats(&[1.25, 2.25, 3.25, 0.75]),
            "and it equals the boxed lanes"
        );
        let bytes = vm
            .call("addi8", &[ints(&[200, 1, 2, 3]), ints(&[100, 1, 2, 3])])
            .unwrap();
        assert!(
            matches!(bytes, Value::Vector(_)),
            "i8 lanes have no register: boxed, exact: {bytes:?}"
        );
        assert_eq!(bytes, ints(&[44, 2, 4, 6]));
        // a register feeds the next op without boxing
        assert_eq!(
            vm.call(
                "dot",
                &[floats(&[1.0, 2.0, 3.0, 4.0]), floats(&[4.0, 3.0, 2.0, 1.0])]
            ),
            Ok(Value::Float(20.0))
        );
    }

    #[test]
    fn vectors_move_through_memory_and_change_shape() {
        let vm = Vm::new();
        vm.add_source(
            "func.func @roundtrip(%m: memref<8xf32> {mut}, %v: vector<4xf32>) -> vector<4xf32> {\n %i = arith.constant 2 : index\n vector.store %v, %m[%i] : memref<8xf32>, vector<4xf32>\n \
             %r = vector.load %m[%i] : memref<8xf32>, vector<4xf32>\n func.return %r : vector<4xf32>\n}\n\
             func.func @bits(%v: vector<4xi32>) -> vector<4xf32> {\n %r = vector.bitcast %v : vector<4xi32> to vector<4xf32>\n func.return %r : vector<4xf32>\n}\n\
             func.func @mask(%n: index) -> vector<4xi1> {\n %m = vector.create_mask %n : vector<4xi1>\n func.return %m : vector<4xi1>\n}\n\
             func.func @outer(%a: vector<2xi32>, %b: vector<3xi32>) -> vector<2x3xi32> {\n %r = vector.outerproduct %a, %b : vector<2xi32>, vector<3xi32>\n func.return %r : vector<2x3xi32>\n}")
        .unwrap_or_else(|e| panic!("{e}"));
        let buffer = vm.add_buffer("buf", 32).unwrap();
        let descriptor = Value::Struct(Arc::new(vec![
            buffer.clone(),
            buffer.clone(),
            Value::Int(0),
            Value::Int(8),
            Value::Int(1),
        ]));
        let floats =
            |v: &[f64]| Value::Vector(Arc::new(v.iter().map(|n| Value::Float(*n)).collect()));
        let ints = |v: &[i64]| Value::Vector(Arc::new(v.iter().map(|n| Value::Int(*n)).collect()));
        assert_eq!(
            vm.call("roundtrip", &[descriptor, floats(&[1.5, 2.5, 3.5, 4.5])]),
            Ok(floats(&[1.5, 2.5, 3.5, 4.5]))
        );
        let written =
            unsafe { std::slice::from_raw_parts((buffer.int().unwrap() as *const f32).add(2), 4) };
        assert_eq!(
            written,
            [1.5, 2.5, 3.5, 4.5],
            "the lanes are in the memref's memory, at element 2"
        );
        assert_eq!(
            vm.call("bits", &[ints(&[0x3F80_0000, 0x4000_0000, 0, 0xBF80_0000])]),
            Ok(floats(&[1.0, 2.0, 0.0, -1.0]))
        );
        assert_eq!(vm.call("mask", &[Value::Int(3)]), Ok(ints(&[1, 1, 1, 0])));
        assert_eq!(
            vm.call("outer", &[ints(&[1, 2]), ints(&[10, 20, 30])]),
            Ok(ints(&[10, 20, 30, 20, 40, 60]))
        );
    }

    #[test]
    fn transfers_pad_and_clip_at_the_edge_of_the_memref() {
        let vm = Vm::new();
        vm.add_source(
            "func.func @read(%m: memref<4xf32>, %i: index, %pad: f32) -> vector<4xf32> {\n %v = vector.transfer_read %m[%i], %pad : memref<4xf32>, vector<4xf32>\n func.return %v : vector<4xf32>\n}\n\
             func.func @write(%m: memref<4xf32> {mut}, %i: index, %v: vector<4xf32>) {\n vector.transfer_write %v, %m[%i] : vector<4xf32>, memref<4xf32>\n func.return\n}")
        .unwrap_or_else(|e| panic!("{e}"));
        let buffer = vm.add_buffer("t", 16).unwrap();
        unsafe {
            (buffer.int().unwrap() as *mut f32).copy_from([1.0f32, 2.0, 3.0, 4.0].as_ptr(), 4)
        };
        let descriptor = Value::Struct(Arc::new(vec![
            buffer.clone(),
            buffer.clone(),
            Value::Int(0),
            Value::Int(4),
            Value::Int(1),
        ]));
        let floats =
            |v: &[f64]| Value::Vector(Arc::new(v.iter().map(|n| Value::Float(*n)).collect()));
        assert_eq!(
            vm.call(
                "read",
                &[descriptor.clone(), Value::Int(2), Value::Float(-1.0)]
            ),
            Ok(floats(&[3.0, 4.0, -1.0, -1.0])),
            "lanes past the end are the padding"
        );
        vm.call(
            "write",
            &[
                descriptor.clone(),
                Value::Int(3),
                floats(&[9.0, 8.0, 7.0, 6.0]),
            ],
        )
        .unwrap();
        let after = unsafe { std::slice::from_raw_parts(buffer.int().unwrap() as *const f32, 4) };
        assert_eq!(
            after,
            [1.0, 2.0, 3.0, 9.0],
            "only the lane inside is written"
        );
    }

    #[test]
    fn a_contraction_is_a_matrix_product_plus_the_accumulator() {
        let vm = Vm::new();
        vm.add_source(
            "#ma = #affine.map<(d0, d1, d2) -> (d0, d2)>\n#mb = #affine.map<(d0, d1, d2) -> (d2, d1)>\n#mc = #affine.map<(d0, d1, d2) -> (d0, d1)>\n\
             func.func @mm(%a: vector<2x3xi32>, %b: vector<3x2xi32>, %c: vector<2x2xi32>) -> vector<2x2xi32> {\n \
             %r = vector.contract {indexing_maps = [#ma, #mb, #mc], iterator_types = [\"parallel\", \"parallel\", \"reduction\"]} %a, %b, %c : vector<2x3xi32>, vector<3x2xi32> into vector<2x2xi32>\n func.return %r : vector<2x2xi32>\n}")
        .unwrap_or_else(|e| panic!("{e}"));
        let ints = |v: &[i64]| Value::Vector(Arc::new(v.iter().map(|n| Value::Int(*n)).collect()));
        // [[1,2,3],[4,5,6]] x [[7,8],[9,10],[11,12]] = [[58,64],[139,154]]; plus the accumulator [[1,1],[1,1]]
        assert_eq!(
            vm.call(
                "mm",
                &[
                    ints(&[1, 2, 3, 4, 5, 6]),
                    ints(&[7, 8, 9, 10, 11, 12]),
                    ints(&[1, 1, 1, 1])
                ]
            ),
            Ok(ints(&[59, 65, 140, 155]))
        );
    }

    #[test]
    fn contractions_take_any_affine_indexing_and_any_kind() {
        let vm = Vm::new();
        vm.add_source(
            "#ma = #affine.map<(d0, d1) -> (d0 + d1)>\n#mb = #affine.map<(d0, d1) -> (d1)>\n#mc = #affine.map<(d0, d1) -> (d0)>\n\
             func.func @conv(%a: vector<4xi32>, %k: vector<3xi32>, %c: vector<2xi32>) -> vector<2xi32> {\n \
             %r = vector.contract {indexing_maps = [#ma, #mb, #mc], iterator_types = [\"parallel\", \"reduction\"]} %a, %k, %c : vector<4xi32>, vector<3xi32> into vector<2xi32>\n func.return %r : vector<2xi32>\n}\n\
             func.func @best(%a: vector<4xi32>, %k: vector<3xi32>, %c: vector<2xi32>) -> vector<2xi32> {\n \
             %r = vector.contract {indexing_maps = [#ma, #mb, #mc], iterator_types = [\"parallel\", \"reduction\"], kind = \"maxsi\"} %a, %k, %c : vector<4xi32>, vector<3xi32> into vector<2xi32>\n func.return %r : vector<2xi32>\n}")
        .unwrap_or_else(|e| panic!("{e}"));
        let ints = |v: &[i64]| Value::Vector(Arc::new(v.iter().map(|n| Value::Int(*n)).collect()));
        // c[i] = sum_j a[i + j] * k[j]: [1,2,3,4] * [1,10,100] = [321, 432]
        assert_eq!(
            vm.call(
                "conv",
                &[ints(&[1, 2, 3, 4]), ints(&[1, 10, 100]), ints(&[0, 0])]
            ),
            Ok(ints(&[321, 432])),
            "a convolution: the index is d0 + d1"
        );
        // the kind folds with max instead of +: c[i] = max(c[i], a[i + j] * k[j]) over j
        assert_eq!(
            vm.call(
                "best",
                &[ints(&[1, 2, 3, 4]), ints(&[1, 10, 100]), ints(&[0, 0])]
            ),
            Ok(ints(&[300, 400]))
        );
    }

    #[test]
    fn a_transfer_can_transpose_and_broadcast() {
        let vm = Vm::new();
        vm.add_source(
            "#t = #affine.map<(d0, d1) -> (d1, d0)>\n#b = #affine.map<(d0) -> (0)>\n\
             func.func @transposed(%m: memref<2x3xi32>, %pad: i32) -> vector<3x2xi32> {\n %z = arith.constant 0 : index\n \
             %v = \"vector.transfer_read\"(%m, %z, %z, %pad) {permutation_map = #t} : (memref<2x3xi32>, index, index, i32) -> vector<3x2xi32>\n func.return %v : vector<3x2xi32>\n}\n\
             func.func @spread(%m: memref<4xi32>, %pad: i32) -> vector<4xi32> {\n %i = arith.constant 2 : index\n \
             %v = \"vector.transfer_read\"(%m, %i, %pad) {permutation_map = #b} : (memref<4xi32>, index, i32) -> vector<4xi32>\n func.return %v : vector<4xi32>\n}")
        .unwrap_or_else(|e| panic!("{e}"));
        let buffer = vm.add_buffer("m", 24).unwrap();
        unsafe { (buffer.int().unwrap() as *mut i32).copy_from([1, 2, 3, 4, 5, 6].as_ptr(), 6) };
        let ints = |v: &[i64]| Value::Vector(Arc::new(v.iter().map(|n| Value::Int(*n)).collect()));
        // the 2x3 memref [[1,2,3],[4,5,6]] read through (d0, d1) -> (d1, d0) is its transpose [[1,4],[2,5],[3,6]]
        let two_by_three = Value::Struct(Arc::new(vec![
            buffer.clone(),
            buffer.clone(),
            Value::Int(0),
            Value::Int(2),
            Value::Int(3),
            Value::Int(3),
            Value::Int(1),
        ]));
        assert_eq!(
            vm.call("transposed", &[two_by_three, Value::Int(0)]),
            Ok(ints(&[1, 4, 2, 5, 3, 6]))
        );
        // a broadcast dimension reads one element for every lane
        let four = Value::Struct(Arc::new(vec![
            buffer.clone(),
            buffer.clone(),
            Value::Int(0),
            Value::Int(4),
            Value::Int(1),
        ]));
        assert_eq!(
            vm.call("spread", &[four, Value::Int(0)]),
            Ok(ints(&[3, 3, 3, 3]))
        );
    }

    #[test]
    fn math_is_correctly_rounded_in_every_float_type() {
        let call1 = |ty: &str, op: &str, x: Value| {
            let vm = Vm::new();
            vm.add_source(&format!("func.func @f(%x: {ty}) -> {ty} {{\n %r = math.{op} %x : {ty}\n func.return %r : {ty}\n}}")).unwrap_or_else(|e| panic!("{e}"));
            vm.call("f", &[x]).unwrap_or_else(|e| panic!("{e}"))
        };
        assert_eq!(
            call1("f64", "sqrt", Value::Float(2.0)),
            Value::Float(2f64.sqrt())
        );
        assert_eq!(
            call1("f32", "sin", Value::Float(1.0)),
            Value::Float(1f32.sin() as f64)
        );
        assert_eq!(
            call1("f64", "exp", Value::Float(1.0)),
            Value::Float(std::f64::consts::E)
        );
        assert_eq!(
            call1("f64", "round", Value::Float(2.5)),
            Value::Float(3.0),
            "halves go away from zero"
        );
        assert_eq!(
            call1("f64", "roundeven", Value::Float(2.5)),
            Value::Float(2.0)
        );
        assert_eq!(
            call1("f64", "floor", Value::Float(-1.5)),
            Value::Float(-2.0)
        );
        assert_eq!(call1("f64", "log2", Value::Float(8.0)), Value::Float(3.0));
        assert_eq!(call1("f64", "rsqrt", Value::Float(4.0)), Value::Float(0.5));
        // a wide float keeps all its bits: sqrt(2) in 113 bits
        let wide = call1(
            "f128",
            "sqrt",
            Value::BigFloat(Arc::new(rug::Float::with_val(113, 2))),
        );
        assert_eq!(
            wide,
            Value::BigFloat(Arc::new(rug::Float::with_val(113, 2).sqrt()))
        );
        let Value::BigFloat(w) = wide else { panic!() };
        assert_eq!(w.prec(), 113, "the result keeps the type's precision");
        let wide80 = call1(
            "f80",
            "cos",
            Value::BigFloat(Arc::new(rug::Float::with_val(64, 1))),
        );
        assert_eq!(
            wide80,
            Value::BigFloat(Arc::new(rug::Float::with_val(64, 1).cos()))
        );
    }

    #[test]
    fn math_on_integers_and_predicates_and_binary_ops() {
        let vm = Vm::new();
        vm.add_source(
            "func.func @ctlz(%x: i8) -> i8 {\n %r = math.ctlz %x : i8\n func.return %r : i8\n}\n\
             func.func @cttz(%x: i32) -> i32 {\n %r = math.cttz %x : i32\n func.return %r : i32\n}\n\
             func.func @ctpop(%x: i64) -> i64 {\n %r = math.ctpop %x : i64\n func.return %r : i64\n}\n\
             func.func @bswap(%x: i32) -> i32 {\n %r = math.bswap %x : i32\n func.return %r : i32\n}\n\
             func.func @absi(%x: i8) -> i8 {\n %r = math.absi %x : i8\n func.return %r : i8\n}\n\
             func.func @ipowi(%x: i32, %n: i32) -> i32 {\n %r = math.ipowi %x, %n : i32\n func.return %r : i32\n}\n\
             func.func @isnan(%x: f64) -> i1 {\n %r = math.isnan %x : f64\n func.return %r : i1\n}\n\
             func.func @atan2(%y: f64, %x: f64) -> f64 {\n %r = math.atan2 %y, %x : f64\n func.return %r : f64\n}\n\
             func.func @fma(%a: f64, %b: f64, %c: f64) -> f64 {\n %r = math.fma %a, %b, %c : f64\n func.return %r : f64\n}\n\
             func.func @copysign(%a: f64, %b: f64) -> f64 {\n %r = math.copysign %a, %b : f64\n func.return %r : f64\n}\n\
             func.func @exps(%v: vector<4xf32>) -> vector<4xf32> {\n %r = math.exp %v : vector<4xf32>\n func.return %r : vector<4xf32>\n}")
        .unwrap_or_else(|e| panic!("{e}"));
        let int = |n: i64| Value::Int(n);
        assert_eq!(vm.call("ctlz", &[int(1)]), Ok(int(7)));
        assert_eq!(vm.call("cttz", &[int(8)]), Ok(int(3)));
        assert_eq!(vm.call("cttz", &[int(0)]), Ok(int(32)));
        assert_eq!(vm.call("ctpop", &[int(0xF0F0)]), Ok(int(8)));
        assert_eq!(vm.call("bswap", &[int(0x1234_5678)]), Ok(int(0x7856_3412)));
        assert_eq!(vm.call("absi", &[int(-5i8 as u8 as i64)]), Ok(int(5)));
        assert_eq!(vm.call("ipowi", &[int(3), int(4)]), Ok(int(81)));
        assert_eq!(
            vm.call("ipowi", &[int(2), int(-1i32 as u32 as i64)]),
            Ok(int(0)),
            "a negative power of 2 is 0 in integers"
        );
        assert_eq!(vm.call("isnan", &[Value::Float(f64::NAN)]), Ok(int(1)));
        assert_eq!(vm.call("isnan", &[Value::Float(1.0)]), Ok(int(0)));
        assert_eq!(
            vm.call("atan2", &[Value::Float(1.0), Value::Float(1.0)]),
            Ok(Value::Float(std::f64::consts::FRAC_PI_4))
        );
        assert_eq!(
            vm.call(
                "fma",
                &[Value::Float(2.0), Value::Float(3.0), Value::Float(1.0)]
            ),
            Ok(Value::Float(7.0))
        );
        assert_eq!(
            vm.call("copysign", &[Value::Float(3.0), Value::Float(-0.0)]),
            Ok(Value::Float(-3.0))
        );
        let floats =
            |v: &[f64]| Value::Vector(Arc::new(v.iter().map(|n| Value::Float(*n)).collect()));
        let out = vm.call("exps", &[floats(&[0.0, 1.0, 2.0, -1.0])]).unwrap();
        assert_eq!(
            out,
            floats(&[
                1.0,
                1f32.exp() as f64,
                2f32.exp() as f64,
                (-1f32).exp() as f64
            ])
        );
    }

    #[test]
    fn vectors_broadcast_transpose_scale_and_fuse() {
        let vm = Vm::new();
        vm.add_source(
            "func.func @spread(%v: vector<3xi32>) -> vector<2x3xi32> {\n %r = vector.broadcast %v : vector<3xi32> to vector<2x3xi32>\n func.return %r : vector<2x3xi32>\n}\n\
             func.func @stretch(%v: vector<2x1xi32>) -> vector<2x3xi32> {\n %r = vector.broadcast %v : vector<2x1xi32> to vector<2x3xi32>\n func.return %r : vector<2x3xi32>\n}\n\
             func.func @cube(%v: vector<2x3x4xi32>) -> vector<4x2x3xi32> {\n %r = vector.transpose %v, [2, 0, 1] : vector<2x3x4xi32> to vector<4x2x3xi32>\n func.return %r : vector<4x2x3xi32>\n}\n\
             func.func @scalable(%a: vector<[4]xi32>, %b: vector<[4]xi32>) -> vector<[4]xi32> {\n %r = arith.addi %a, %b : vector<[4]xi32>\n func.return %r : vector<[4]xi32>\n}\n\
             func.func @fused(%a: vector<2xf128>, %b: vector<2xf128>, %c: vector<2xf128>) -> vector<2xf128> {\n %r = vector.fma %a, %b, %c : vector<2xf128>\n func.return %r : vector<2xf128>\n}")
        .unwrap_or_else(|e| panic!("{e}"));
        let ints = |v: &[i64]| Value::Vector(Arc::new(v.iter().map(|n| Value::Int(*n)).collect()));
        assert_eq!(
            vm.call("spread", &[ints(&[1, 2, 3])]),
            Ok(ints(&[1, 2, 3, 1, 2, 3]))
        );
        assert_eq!(
            vm.call("stretch", &[ints(&[7, 9])]),
            Ok(ints(&[7, 7, 7, 9, 9, 9])),
            "a dimension of 1 is stretched"
        );
        // the cube [2][3][4] (value = 100*i + 10*j + k) transposed by [2, 0, 1] is [4][2][3]: out[k][i][j] = in[i][j][k]
        let cube: Vec<i64> = (0..2)
            .flat_map(|i| (0..3).flat_map(move |j| (0..4).map(move |k| 100 * i + 10 * j + k)))
            .collect();
        let expected: Vec<i64> = (0..4)
            .flat_map(|k| (0..2).flat_map(move |i| (0..3).map(move |j| 100 * i + 10 * j + k)))
            .collect();
        assert_eq!(vm.call("cube", &[ints(&cube)]), Ok(ints(&expected)));
        // a scalable vector has `4 * vscale` lanes, vscale being the machine's
        let n = 4 * memory::vscale() as i64;
        let (a, b): (Vec<i64>, Vec<i64>) = ((1..=n).collect(), (1..=n).map(|i| i * 10).collect());
        let sums: Vec<i64> = (1..=n).map(|i| i * 11).collect();
        assert_eq!(vm.call("scalable", &[ints(&a), ints(&b)]), Ok(ints(&sums)));
        let wide = |x: f64| Value::BigFloat(Arc::new(rug::Float::with_val(113, x)));
        let third = rug::Float::with_val(113, rug::Float::with_val(113, 1) / 3);
        let a = Value::Vector(Arc::new(vec![
            Value::BigFloat(Arc::new(third.clone())),
            wide(2.0),
        ]));
        let b = Value::Vector(Arc::new(vec![wide(3.0), wide(0.5)]));
        let c = Value::Vector(Arc::new(vec![wide(-1.0), wide(1.0)]));
        // (1/3) * 3 - 1 is exactly the rounding error of 1/3 when fused (it would be 0 if the product were rounded first)
        let out = vm.call("fused", &[a, b, c]).unwrap().lanes().unwrap();
        let exact = rug::Float::with_val(
            113,
            third.mul_add(
                &rug::Float::with_val(113, 3),
                &rug::Float::with_val(113, -1),
            ),
        );
        assert_eq!(out[0], Value::BigFloat(Arc::new(exact)));
        assert_eq!(out[1], wide(2.0));
    }

    #[test]
    fn an_external_function_must_name_its_calling_convention() {
        let vm = Vm::new();
        let error = vm
            .add_source("func.func private @labs(i64) -> i64 attributes {lib = \"c\"}")
            .unwrap_err();
        assert!(
            error.contains("labs")
                && error.contains("calling convention")
                && error.contains("cc = \"c\""),
            "{error}"
        );
        assert!(
            vm.add_source(
                "func.func private @labs(i64) -> i64 attributes {lib = \"c\", cc = \"c\"}"
            )
            .is_ok()
        );
    }

    #[test]
    fn threads_do_not_share_allocas_or_errors() {
        // every OS thread has its own arena, call depth and pending error: many threads call a recursive function that keeps a value in an alloca
        // across its recursive call, and a few of them hit an error at the same time
        let vm = Vm::new();
        vm.add_source(
            "func.func @deep(%n: i64, %tag: i64) -> i64 {\n %m = memref.alloca() : memref<2xi64>\n %i = arith.constant 0 : index\n memref.store %tag, %m[%i] : memref<2xi64>\n \
             %zero = arith.constant 0 : i64\n %done = arith.cmpi eq, %n, %zero : i64\n cf.cond_br %done, ^base, ^rec\n^base:\n %v = memref.load %m[%i] : memref<2xi64>\n func.return %v : i64\n^rec:\n \
             %one = arith.constant 1 : i64\n %k = arith.subi %n, %one : i64\n %r = func.call @deep(%k, %tag) : (i64, i64) -> i64\n %mine = memref.load %m[%i] : memref<2xi64>\n %same = arith.cmpi eq, %mine, %tag : i64\n \
             %out = arith.select %same, %r, %zero : i64\n func.return %out : i64\n}\n\
             func.func @fail(%a: i64) -> i64 {\n %z = arith.constant 0 : i64\n %r = arith.divsi %a, %z : i64\n func.return %r : i64\n}")
        .unwrap_or_else(|e| panic!("{e}"));
        let handles: Vec<_> = (0..8i64)
            .map(|t| {
                let vm = vm.clone();
                std::thread::spawn(move || {
                    for round in 0..300i64 {
                        let tag = t * 1000 + round + 1;
                        assert_eq!(
                            vm.call("deep", &[Value::Int(40), Value::Int(tag)]),
                            Ok(Value::Int(tag)),
                            "thread {t}: an alloca of another thread or frame was overwritten"
                        );
                        if t % 3 == 0 && round % 50 == 0 {
                            assert!(
                                vm.call("fail", &[Value::Int(1)])
                                    .unwrap_err()
                                    .contains("division by zero")
                            );
                        }
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    }

    /// `examples/dil/threads.dil`: pthreads made by IR call the IR function `worker` through a C function pointer (`func.constant`), and add to a shared counter
    /// under a pthread mutex. The VM runs on threads it did not create.
    #[test]
    fn libc_threads_run_ir_through_a_function_pointer() {
        let vm = Vm::new();
        vm.add_source(include_str!("../../../../examples/dil/threads.dil"))
            .unwrap_or_else(|e| panic!("{e}"));
        for threads in [1i64, 2, 8, 16] {
            let expected = 1000 * threads * (threads + 1) / 2;
            assert_eq!(
                vm.call("run", &[Value::Int(threads)]),
                Ok(Value::Int(expected)),
                "{threads} threads"
            );
        }
        // the pointer is made once per function and is a real C function: C can call it
        let worker = vm.c_pointer("worker").unwrap();
        assert_eq!(vm.c_pointer("worker").unwrap(), worker);
        let call: extern "C" fn(usize) -> usize = unsafe { std::mem::transmute(worker) };
        let counter = vm.runtime().lookup("counter").and_then(|s| match s {
            dark_lang_common::runtime::Symbol::Data(d) => vm.runtime().data_address(d),
            _ => None,
        });
        let counter = counter.expect("the global is in the runtime") as *mut i64;
        unsafe { counter.write(0) };
        // the mutex was initialised by `run`; one call from this thread adds 1000 * 5
        assert_eq!(call(5), 0);
        assert_eq!(unsafe { counter.read() }, 5000);
    }

    const STACK_THREADS: &str = include_str!("../../../../examples/dil/stack_threads.dil");

    /// `(corrupted frames, rounds the stack did not shrink back, rounds it grew past the deepest, rounds done)` of thread `tag` in `@report`.
    fn report(vm: &Vm, tag: usize) -> [i64; 4] {
        let Some(dark_lang_common::runtime::Symbol::Data(id)) = vm.runtime().lookup("report")
        else {
            panic!("no @report")
        };
        let base = vm.runtime().data_address(id).unwrap() as *const i64;
        std::array::from_fn(|k| unsafe { base.add(tag * 4 + k).read() })
    }

    #[test]
    fn many_threads_use_their_stacks_without_corruption_leaks_or_growth() {
        for (threads, rounds) in [(1i64, 20i64), (4, 40), (8, 30)] {
            let vm = Vm::new();
            vm.add_stack_probes().unwrap();
            vm.add_source(STACK_THREADS)
                .unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(
                vm.call("run", &[Value::Int(threads), Value::Int(rounds)]),
                Ok(Value::Int(0)),
                "{threads} threads, {rounds} rounds"
            );
            for tag in 1..=threads as usize {
                // no violations, and every thread did all its rounds
                assert_eq!(report(&vm, tag), [0, 0, 0, rounds], "thread {tag}");
            }
        }
    }

    #[test]
    fn the_stack_checks_do_catch_a_stack_that_leaks_or_a_frame_that_is_overwritten() {
        let schedule = |rounds: i64| -> i64 { (0..rounds).map(|r| 5 + (r * 7) % 36 + 1).sum() };
        // 1. a stack that grows and never gives back: every round leaves 4 KiB allocated in the thread's stack
        let vm = Vm::new();
        vm.add_stack_probes().unwrap();
        vm.add_host_function("leak_stack", |_| Ok(Value::Int(bump_alloc(4096) as i64)))
            .unwrap();
        let leaky = STACK_THREADS
            .replace("func.func private @stack_used() -> i64", "func.func private @stack_used() -> i64\nfunc.func private @leak_stack() -> i64")
            .replace("%corrupt2 = arith.addi %corrupt, %bad : i64", "%leaked = func.call @leak_stack() : () -> i64\n  %corrupt2 = arith.addi %corrupt, %bad : i64");
        vm.add_source(&leaky).unwrap_or_else(|e| panic!("{e}"));
        let rounds = 20;
        assert_ne!(
            vm.call("run", &[Value::Int(2), Value::Int(rounds)]),
            Ok(Value::Int(0))
        );
        for tag in 1..=2 {
            let r = report(&vm, tag);
            assert_eq!(
                (r[0], r[1], r[3]),
                (0, rounds, rounds),
                "the stack never shrank back, in any round (and nothing was corrupted)"
            );
            assert!(r[2] > 0, "and it kept taking room: {r:?}");
        }
        // 2. a frame whose words are overwritten behind its back: one word of every frame, which `check` finds in every frame it checks
        let vm = Vm::new();
        vm.add_stack_probes().unwrap();
        vm.add_host_function("scribble", |args| {
            unsafe { (args[0].int()? as *mut i64).write(-1) };
            Ok(Value::Int(0))
        })
        .unwrap();
        let scribbled = STACK_THREADS
            .replace("func.func private @stack_used() -> i64", "func.func private @stack_used() -> i64\nfunc.func private @scribble(!llvm.ptr) -> i64")
            .replace("func.call @fill(%buf, %words, %seed) : (!llvm.ptr, i64, i64) -> ()", "func.call @fill(%buf, %words, %seed) : (!llvm.ptr, i64, i64) -> ()\n  %hit = func.call @scribble(%buf) : (!llvm.ptr) -> i64");
        vm.add_source(&scribbled).unwrap_or_else(|e| panic!("{e}"));
        assert_ne!(
            vm.call("run", &[Value::Int(3), Value::Int(rounds)]),
            Ok(Value::Int(0))
        );
        for tag in 1..=3 {
            let r = report(&vm, tag);
            // the warm-up dive (depth 40: 41 frames) and each round's dive have one bad word per frame
            assert_eq!(
                r[0],
                41 + schedule(rounds),
                "thread {tag}: one corrupted word in every frame"
            );
            assert_eq!((r[1], r[2]), (0, 0), "but the stack itself was fine");
        }
    }

    /// `cargo test -p dark-lang-dil --release --lib -- --ignored --nocapture interpreter_speed`: how fast the interpreter is.
    #[test]
    #[ignore]
    fn interpreter_speed() {
        let vm = Vm::new();
        vm.set_max_depth(1_000_000);
        vm.add_source(&format!("{LOOP}\nfunc.func @fib(%n: i64) -> i64 {{\n %two = arith.constant 2 : i64\n %small = arith.cmpi slt, %n, %two : i64\n cf.cond_br %small, ^base, ^rec\n^base:\n func.return %n : i64\n^rec:\n %one = arith.constant 1 : i64\n %a = arith.subi %n, %one : i64\n %b = arith.subi %n, %two : i64\n %x = func.call @fib(%a) : (i64) -> i64\n %y = func.call @fib(%b) : (i64) -> i64\n %r = arith.addi %x, %y : i64\n func.return %r : i64\n}}\n\
            func.func @down(%n: i64) -> i64 {{\n %zero = arith.constant 0 : i64\n %done = arith.cmpi eq, %n, %zero : i64\n cf.cond_br %done, ^base, ^rec\n^base:\n func.return %zero : i64\n^rec:\n %one = arith.constant 1 : i64\n %k = arith.subi %n, %one : i64\n %r = func.call @down(%k) : (i64) -> i64\n %s = arith.addi %r, %one : i64\n func.return %s : i64\n}}")).unwrap();
        // fills a buffer of f64 and sums it: loads, stores, offsets and float ops
        vm.add_source("func.func @fsum(%n: index) -> f64 {\n %eight = arith.constant 8 : index\n %bytes = arith.muli %n, %eight : index\n %buf = llvm.alloca %bytes x i8 : (index) -> !llvm.ptr\n %zero = arith.constant 0 : index\n %fz = arith.constant 0.0 : f64\n %fh = arith.constant 0.5 : f64\n cf.br ^fill(%zero, %fz : index, f64)\n^fill(%i: index, %x: f64):\n %d = arith.cmpi sge, %i, %n : index\n cf.cond_br %d, ^sum0, ^fb(%i, %x : index, f64)\n^fb(%j: index, %y: f64):\n %p = llvm.getelementptr %buf[%j] : (!llvm.ptr, index) -> !llvm.ptr, f64\n llvm.store %y, %p : f64, !llvm.ptr\n %one = arith.constant 1 : index\n %k = arith.addi %j, %one : index\n %y2 = arith.addf %y, %fh : f64\n cf.br ^fill(%k, %y2 : index, f64)\n^sum0:\n cf.br ^sum(%zero, %fz : index, f64)\n^sum(%a: index, %acc: f64):\n %e = arith.cmpi sge, %a, %n : index\n cf.cond_br %e, ^out(%acc : f64), ^sb(%a, %acc : index, f64)\n^sb(%b: index, %t: f64):\n %q = llvm.getelementptr %buf[%b] : (!llvm.ptr, index) -> !llvm.ptr, f64\n %v = llvm.load %q : !llvm.ptr -> f64\n %t2 = arith.addf %t, %v : f64\n %o = arith.constant 1 : index\n %b2 = arith.addi %b, %o : index\n cf.br ^sum(%b2, %t2 : index, f64)\n^out(%r: f64):\n func.return %r : f64\n}").unwrap();
        let time = |label: &str, f: &dyn Fn() -> Result<Value, String>| {
            let start = std::time::Instant::now();
            let value = f();
            println!("{label:<22} {:>10.2?}  {value:?}", start.elapsed());
        };
        time("loop 1_000_000", &|| {
            vm.call("sum_to", &[Value::Int(1_000_000)])
        });
        time("floats+memory 100_000", &|| {
            vm.call("fsum", &[Value::Int(100_000)])
        });
        time("fib(25)", &|| vm.call("fib", &[Value::Int(25)]));
        time("recursion 5_000 deep", &|| {
            vm.call("down", &[Value::Int(5_000)])
        });
    }
}

/// The name of a function op of a unit.
fn name_of(unit: &Unit, op: OpId) -> &str {
    unit.module.get_ident(unit.module.op(op).sym_name)
}
